"""Business logic, workflow state machine, risk-ranked review, batch ops, geometry transforms, and QA/QC service."""

from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import replace
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence
import uuid

from n1_02b.config import AppConfig
from n1_02b.contract import (
    QuatWXYZ,
    Vec3,
    box_global_to_lidar,
    box_lidar_to_global,
    quat_from_yaw,
    quat_normalize,
    wrap_angle_rad,
    yaw_from_quat,
)
from n1_02b.io_formats import (
    build_export_payload,
    ingest_nuscenes_into_store,
    parse_prelabel_payload,
    reimport_export_into_store,
    resolve_category_lossless,
    resolve_prelabel_box_global,
)
from n1_02b.metrics import oriented_bev_iou
from n1_02b.nuscenes_mini import read_pcd_bin_xyz
from n1_02b.frame_support import frame_support, prioritize_frames
from n1_02b.review import check_coverage, warning_state
from n1_02b.production_contract import (
    TAXONOMY_VERSION,
    VISIBILITY_STATES,
    CanonicalBoxState,
    CategoryRecord,
    ProvenanceRecord,
    SegmentRiskSummary,
    UncertaintyRecord,
    compute_prediction_version_id,
    elapsed_seconds_from_start,
)
from n1_02b.propagate import (
    BOUNDED_EXTRAPOLATION_METHOD,
    SUPPORTED_CURVE_MODES,
    compute_bounded_extrapolation,
    compute_track_interpolation,
)
from n1_02b.quality import run_auto_qc
from n1_02b.sample_data import generate_sample_dataset
from n1_02b.store import (
    AbsenceIntervalRecord,
    AuditEventRecord,
    BoxRecord,
    QaIssueRecord,
    SceneRecord,
    StoredFrame,
    StudioStore,
    utc_now_iso,
)
from n1_02b import taxonomy as _taxonomy
from n1_02b.taxonomy import (
    ISSUE_SEVERITIES,
    ISSUE_STATUSES,
    ISSUE_TYPES,
    ROLES,
    taxonomy_payload,
)

EDITABLE_STATUSES = frozenset({"todo", "pre_labeled", "in_labeling", "rework"})
LOCKED_STATUSES = frozenset({"in_qa", "approved", "exported"})
MIN_DIM_M = 0.05
MAX_DIM_M = 40.0
_US_TO_S = 1_000_000.0

_VISIBILITY_TO_OCCLUSION = {
    "full": "none",
    "partial": "partial",
    "heavy": "heavy",
    "unknown": "unknown",
    "absent": "absent",
}
_OCCLUSION_TO_VISIBILITY = {
    "none": "full",
    "full": "full",
    "partial": "partial",
    "heavy": "heavy",
    "unknown": "unknown",
    "absent": "absent",
}


class ApiError(Exception):
    """Structured HTTP-mapped business error."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.extra = dict(extra or {})
        super().__init__(f"{code}: {message}")

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"error": self.code, "message": self.message}
        payload.update(self.extra)
        return payload


class BadRequestError(ApiError):
    def __init__(self, code: str, message: str, *, extra: dict[str, Any] | None = None) -> None:
        super().__init__(400, code, message, extra=extra)


class ForbiddenError(ApiError):
    def __init__(self, code: str, message: str, *, extra: dict[str, Any] | None = None) -> None:
        super().__init__(403, code, message, extra=extra)


class NotFoundError(ApiError):
    def __init__(self, code: str, message: str, *, extra: dict[str, Any] | None = None) -> None:
        super().__init__(404, code, message, extra=extra)


class ConflictError(ApiError):
    def __init__(self, code: str, message: str, *, extra: dict[str, Any] | None = None) -> None:
        super().__init__(409, code, message, extra=extra)


def _is_finite(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _parse_utc(ts: str) -> datetime:
    text = ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_actor_role(actor: object, role: object, *, default_role: str = "labeler") -> tuple[str, str]:
    a = str(actor or "").strip() or "operator"
    r = str(role or default_role).strip().lower()
    if r not in ROLES:
        raise BadRequestError("invalid_role", f"Unsupported role: {r!r}")
    return a, r


def _safe_class_spec(category_or_class: str) -> Any:
    getter = getattr(_taxonomy, "get_native_class_spec", None)
    if callable(getter):
        return getter(category_or_class)
    try:
        return _taxonomy.get_class_spec(category_or_class)
    except Exception:
        return _taxonomy.ClassSpec(
            name=str(category_or_class or "custom"),
            label=str(category_or_class or "Custom"),
            nuscenes_category=str(category_or_class or "custom"),
            default_size_wlh=(1.2, 1.8, 1.5),
            rigid=False,
            max_speed_mps=20.0,
            color="#cbd5e1",
        )


def _categories_compatible(cat_a: str, cat_b: str) -> bool:
    fn = getattr(_taxonomy, "are_categories_compatible", None)
    if callable(fn):
        try:
            return bool(fn(cat_a, cat_b))
        except Exception:
            pass
    ra = resolve_category_lossless(cat_a)
    rb = resolve_category_lossless(cat_b)
    if ra.granularity == "class_agnostic" or rb.granularity == "class_agnostic":
        return True
    if ra.native_category == rb.native_category or ra.project_class == rb.project_class:
        return True
    return False


def _compute_review_summary(boxes: Sequence[BoxRecord]) -> dict[str, int]:
    counts: dict[str, int] = {
        "confirmed": 0,
        "reviewed_accepted": 0,
        "unreviewed_draft": 0,
        "needs_categorization": 0,
        "rejected": 0,
        "absent": 0,
        "reviewed_total": 0,
        "draft_total": 0,
    }
    for b in boxes:
        rs = b.review_state
        if rs in counts:
            counts[rs] += 1
        if rs in ("confirmed", "reviewed_accepted"):
            counts["reviewed_total"] += 1
        elif rs in ("unreviewed_draft", "needs_categorization"):
            counts["draft_total"] += 1
    return counts


def _class_counts_unique_tracks(boxes: Sequence[BoxRecord]) -> dict[str, int]:
    """Count unique track IDs per native category across the scene."""
    by_cat: dict[str, set[str]] = {}
    for b in boxes:
        by_cat.setdefault(b.nuscenes_category, set()).add(b.track_id)
    return {cat: len(tids) for cat, tids in sorted(by_cat.items())}


def _visible_counts_for_boxes(boxes: Sequence[BoxRecord]) -> dict[str, int]:
    """Count visible boxes per native category on a single frame."""
    counts: dict[str, int] = {}
    for b in boxes:
        if b.visibility == "absent":
            continue
        counts[b.nuscenes_category] = counts.get(b.nuscenes_category, 0) + 1
    return dict(sorted(counts.items()))


def _box_to_canonical(box: BoxRecord) -> CanonicalBoxState:
    cat = CategoryRecord(
        native_category=box.nuscenes_category,
        project_class=box.class_name,
        granularity=box.granularity,
        needs_categorization=box.needs_categorization,
        parent_coarse_label=box.attributes.get("parent_coarse_label"),
    )
    prov_d = box.provenance
    prov = ProvenanceRecord(
        source_kind=str(prov_d.get("source_kind") or "confirmed_anchor"),
        review_state=box.review_state,
        detector_track_id=box.detector_track_id,
        model_id=prov_d.get("model_id"),
        checkpoint_sha256=prov_d.get("checkpoint_sha256"),
        input_sha256=prov_d.get("input_sha256"),
        taxonomy_version=str(prov_d.get("taxonomy_version") or TAXONOMY_VERSION),
        method_requested=str(prov_d.get("method_requested") or box.method_used),
        method_used=str(prov_d.get("method_used") or box.method_used),
        fallback_reason=prov_d.get("fallback_reason"),
        anchor_frame_indices=tuple(int(i) for i in prov_d.get("anchor_frame_indices", box.source_anchors)),
        anchor_timestamps_us=tuple(int(t) for t in prov_d.get("anchor_timestamps_us", ())),
        prediction_version_id=prov_d.get("prediction_version_id"),
    )
    unc_d = box.uncertainty
    unc = UncertaintyRecord.from_dict(unc_d) if unc_d else UncertaintyRecord()
    return CanonicalBoxState(
        scene_token=box.scene_token,
        sample_token=box.sample_token,
        frame_index=box.frame_index,
        timestamp_us=box.timestamp_us,
        track_id=box.track_id,
        category=cat,
        center_xyz=box.center_xyz,
        size_wlh=box.size_wlh,
        rotation_wxyz=quat_normalize(box.rotation_wxyz),
        confirmed_anchor=(box.source == "keyframe"),
        score=box.score,
        visibility=box.visibility,
        provenance=prov,
        uncertainty=unc,
        attributes=dict(box.attributes),
    )


def _fallback_estimate_segment_uncertainty(
    left_box: BoxRecord,
    right_box: BoxRecord,
    seg_boxes: Sequence[BoxRecord],
    *,
    has_sensor_coverage: bool,
) -> UncertaintyRecord:
    """Observable label-free fallback uncertainty estimate used if gap_calibration is not yet loaded."""
    span_s = max(0.0, (right_box.timestamp_us - left_box.timestamp_us) / _US_TO_S)
    spec = _safe_class_spec(left_box.nuscenes_category or left_box.class_name)
    family = getattr(spec, "family", "other")
    if family == "stationary":
        rec_gap = 10.0
    elif family == "road_vehicle":
        rec_gap = 4.0
    elif family == "vru":
        rec_gap = 2.0
    else:
        rec_gap = 2.0

    dyaw_deg = abs(
        math.degrees(
            wrap_angle_rad(
                yaw_from_quat(right_box.rotation_wxyz) - yaw_from_quat(left_box.rotation_wxyz)
            )
        )
    )
    disp_m = math.hypot(
        right_box.center_xyz[0] - left_box.center_xyz[0],
        right_box.center_xyz[1] - left_box.center_xyz[1],
    )
    speed = disp_m / span_s if span_s > 1e-3 else 0.0

    risk = 0.08
    reasons: list[str] = []
    if not has_sensor_coverage:
        risk = max(risk, 0.78)
        reasons.append("coverage_gap_no_sensor")
    if span_s > rec_gap:
        risk = max(risk, min(0.92, 0.35 + 0.08 * (span_s - rec_gap)))
        reasons.append(f"span_exceeds_recommended_gap_{rec_gap:.1f}s")
    if dyaw_deg > 18.0:
        risk = max(risk, min(0.88, 0.30 + dyaw_deg / 120.0))
        reasons.append(f"heading_change_{dyaw_deg:.0f}deg")
    if speed > 0.75 * float(spec.max_speed_mps):
        risk = max(risk, 0.65)
        reasons.append("high_speed")

    anchors = [b for b in seg_boxes if b.source == "keyframe"]
    if not anchors:
        risk = max(risk, 0.62)
        reasons.append("no_confirmed_anchors")

    if any(b.needs_categorization for b in seg_boxes):
        risk = max(risk, 0.88)
        reasons.append("needs_categorization")
    if any(b.visibility == "unknown" for b in seg_boxes):
        risk = max(risk, 0.72)
        reasons.append("unknown_visibility")
    if any(b.granularity == "detector_coarse" and b.review_state != "confirmed" for b in seg_boxes):
        risk = max(risk, 0.52)
        reasons.append("unconfirmed_coarse_class")

    drafts = [b for b in seg_boxes if b.source != "keyframe"]
    if not drafts:
        risk = min(risk, 0.15) if has_sensor_coverage and not any(b.visibility == "unknown" for b in seg_boxes) else risk

    est_prob: float | None = max(0.05, min(0.99, 1.0 - 0.85 * risk)) if has_sensor_coverage else None
    if not has_sensor_coverage:
        cal_support = "no_sensor_support"
    elif family == "other" or left_box.granularity in ("class_agnostic", "custom_unknown"):
        cal_support = "insufficient_evidence"
    elif risk >= 0.55:
        cal_support = "high_risk"
    else:
        cal_support = "calibrated"

    # Pick highest-value suggested review frame inside segment
    suggested: int | None = None
    unk = [b.frame_index for b in seg_boxes if b.visibility == "unknown"]
    nc = [b.frame_index for b in seg_boxes if b.needs_categorization]
    unrev = [b.frame_index for b in seg_boxes if b.review_state in ("unreviewed_draft", "needs_categorization")]
    if nc:
        suggested = nc[len(nc) // 2]
    elif unk:
        suggested = unk[0]
    elif unrev:
        suggested = unrev[len(unrev) // 2]
    elif seg_boxes:
        suggested = seg_boxes[len(seg_boxes) // 2].frame_index

    return UncertaintyRecord(
        est_pass_prob_095=round(est_prob, 4) if est_prob is not None else None,
        calibration_support=cal_support,
        risk_score=round(max(0.0, min(1.0, risk)), 4),
        risk_reasons=tuple(dict.fromkeys(reasons)),
        recommended_max_gap_s=rec_gap,
        suggested_review_frame=suggested,
    )


def _fallback_cluster_lidar_proposals(
    frame: StoredFrame,
    pcd_path: Path,
    existing_boxes: Sequence[BoxRecord],
    *,
    ground_z_offset: float = -1.55,
    voxel_m: float = 0.55,
    min_points: int = 8,
    max_proposals: int = 40,
) -> dict[str, Any]:
    """Pure-stdlib 3D grid connected-component foreground clusterer fallback."""
    pts = read_pcd_bin_xyz(pcd_path, stride=1)
    fg_pts: list[Vec3] = []
    cells: dict[tuple[int, int], list[Vec3]] = {}
    for x, y, z in pts:
        if z < ground_z_offset or z > 2.8:
            continue
        r = math.hypot(x, y)
        if r < 2.2 or r > 65.0:
            continue
        fg_pts.append((x, y, z))
        key = (int(math.floor(x / voxel_m)), int(math.floor(y / voxel_m)))
        cells.setdefault(key, []).append((x, y, z))

    visited: set[tuple[int, int]] = set()
    clusters: list[list[Vec3]] = []
    for cell in cells:
        if cell in visited:
            continue
        stack = [cell]
        visited.add(cell)
        comp: list[Vec3] = []
        while stack:
            cx, cy = stack.pop()
            comp.extend(cells[(cx, cy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in cells and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        clusters.append(comp)

    existing_lidar: list[tuple[Vec3, Vec3, QuatWXYZ]] = []
    for eb in existing_boxes:
        c_l, q_l = box_global_to_lidar(eb.center_xyz, eb.rotation_wxyz, frame.lidar_calib, frame.lidar_ego_pose)
        existing_lidar.append((c_l, eb.size_wlh, q_l))

    proposals: list[CanonicalBoxState] = []
    sparse_count = 0
    dup_suppressed = 0
    merged_candidates = 0

    for idx_c, comp in enumerate(sorted(clusters, key=len, reverse=True)):
        if len(comp) < min_points:
            sparse_count += 1
            continue
        xs = [p[0] for p in comp]
        ys = [p[1] for p in comp]
        zs = [p[2] for p in comp]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        min_z, max_z = min(zs), max(zs)
        lx = max(0.45, max_x - min_x)
        ly = max(0.45, max_y - min_y)
        lz = max(0.45, max_z - min_z)
        if lx > 16.0 or ly > 16.0 or lz > 5.0:
            merged_candidates += 1
            continue
        c_l: Vec3 = (0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.5 * (min_z + max_z))
        # Align length along larger horizontal axis
        if lx >= ly:
            size_wlh: Vec3 = (ly, lx, lz)
            yaw_l = 0.0
        else:
            size_wlh = (lx, ly, lz)
            yaw_l = 0.5 * math.pi
        q_l = quat_from_yaw(yaw_l)

        overlaps_existing = False
        for ec, es, eq in existing_lidar:
            dist = math.hypot(c_l[0] - ec[0], c_l[1] - ec[1])
            if dist <= 1.2 or oriented_bev_iou(c_l, size_wlh, q_l, ec, es, eq) >= 0.15:
                overlaps_existing = True
                break
        if overlaps_existing:
            dup_suppressed += 1
            continue

        prop = CanonicalBoxState.from_lidar_pose(
            scene_token=frame.scene_token,
            sample_token=frame.sample_token,
            frame_index=frame.frame_index,
            timestamp_us=frame.timestamp_us,
            track_id=f"prop-f{frame.frame_index:03d}-{idx_c:02d}",
            category=CategoryRecord(
                native_category="proposal.class_agnostic",
                project_class="unknown_object",
                granularity="class_agnostic",
                needs_categorization=True,
                parent_coarse_label=None,
            ),
            center_lidar_xyz=c_l,
            size_wlh=size_wlh,
            rotation_lidar_wxyz=q_l,
            calibrated_sensor=frame.lidar_calib,
            ego_pose=frame.lidar_ego_pose,
            confirmed_anchor=False,
            score=min(0.95, 0.35 + 0.01 * len(comp)),
            visibility="full",
            provenance=ProvenanceRecord(
                source_kind="lidar_proposal",
                review_state="needs_categorization",
                method_requested="class_agnostic_grid_cluster",
                method_used="class_agnostic_grid_cluster",
            ),
            uncertainty=UncertaintyRecord(
                est_pass_prob_095=None,
                calibration_support="insufficient_evidence",
                risk_score=0.88,
                risk_reasons=("needs_categorization", "class_agnostic_lidar_proposal"),
                suggested_review_frame=frame.frame_index,
                lidar_point_count=len(comp),
            ),
            attributes={
                "granularity": "class_agnostic",
                "needs_categorization": True,
                "review_state": "needs_categorization",
                "lidar_point_count": len(comp),
            },
        )
        proposals.append(prop)
        if len(proposals) >= max_proposals:
            break

    return {
        "proposals": proposals,
        "diagnostics": {
            "points_processed": len(pts),
            "foreground_points": len(fg_pts),
            "point_sparsity_count": sparse_count,
            "merged_cluster_candidates": merged_candidates,
            "duplicate_suppressed_count": dup_suppressed,
            "proposal_count": len(proposals),
        },
    }


def compute_scene_metrics(
    events: Sequence[AuditEventRecord],
    boxes: Sequence[BoxRecord],
    issues: Sequence[QaIssueRecord],
    *,
    idle_gap_s: float = 60.0,
) -> dict[str, Any]:
    """Compute box source breakdown, review counts, open issues, and role-split active working time."""
    tracks: set[str] = set()
    by_source = {"keyframe": 0, "interpolated": 0, "propagated": 0, "prelabel": 0}
    for b in boxes:
        tracks.add(b.track_id)
        if b.source in by_source:
            by_source[b.source] += 1

    total = len(boxes)
    open_issues = sum(1 for i in issues if i.status == "open")
    open_blockers = sum(1 for i in issues if i.status == "open" and i.severity == "blocker")
    rev_summary = _compute_review_summary(boxes)

    work_events = [e for e in events if e.role in ("labeler", "reviewer")]
    ordered = sorted(work_events, key=lambda e: (_parse_utc(e.timestamp_utc), e.event_id))

    elapsed_s = 0.0
    active_s = 0.0
    labeler_active_s = 0.0
    reviewer_active_s = 0.0
    labeler_events = sum(1 for e in ordered if e.role == "labeler")
    reviewer_events = sum(1 for e in ordered if e.role == "reviewer")

    if len(ordered) >= 2:
        stamps = [_parse_utc(e.timestamp_utc) for e in ordered]
        elapsed_s = max(0.0, (stamps[-1] - stamps[0]).total_seconds())
        for idx in range(1, len(ordered)):
            gap = max(0.0, (stamps[idx] - stamps[idx - 1]).total_seconds())
            if gap <= idle_gap_s:
                active_s += gap
                if ordered[idx].role == "labeler":
                    labeler_active_s += gap
                elif ordered[idx].role == "reviewer":
                    reviewer_active_s += gap

    return {
        "total_boxes": total,
        "track_count": len(tracks),
        "keyframe_count": by_source["keyframe"],
        "interpolated_count": by_source["interpolated"],
        "propagated_count": by_source["propagated"],
        "prelabel_count": by_source["prelabel"],
        "reviewed_accepted_count": rev_summary["reviewed_accepted"],
        "unreviewed_draft_count": rev_summary["unreviewed_draft"],
        "needs_categorization_count": rev_summary["needs_categorization"],
        "keyframe_ratio": round(by_source["keyframe"] / total, 4) if total > 0 else 0.0,
        "open_issues": open_issues,
        "open_blockers": open_blockers,
        "elapsed_s": round(elapsed_s, 3),
        "active_s": round(active_s, 3),
        "labeler_active_s": round(labeler_active_s, 3),
        "reviewer_active_s": round(reviewer_active_s, 3),
        "labeler_events": labeler_events,
        "reviewer_events": reviewer_events,
    }


class StudioService:
    """Pure-stdlib production 3D labeling, risk-ranked review, batch ops, and QA/QC service."""

    def __init__(self, store: StudioStore, config: AppConfig) -> None:
        self.store = store
        self.config = config
        self._support_cache = {}

    def close(self) -> None:
        self.store.close()

    def _require_scene(self, scene_token_or_name: str) -> SceneRecord:
        scene = self.store.resolve_scene(scene_token_or_name)
        if scene is None:
            raise NotFoundError("scene_not_found", f"Scene not found: {scene_token_or_name!r}")
        return scene

    def _require_frame(self, scene_token: str, frame_index: int) -> StoredFrame:
        if isinstance(frame_index, bool) or not isinstance(frame_index, int):
            raise BadRequestError("invalid_frame_index", f"Invalid frame index: {frame_index!r}")
        frame = self.store.get_frame(scene_token, frame_index)
        if frame is None:
            raise NotFoundError("frame_not_found", f"Frame F{frame_index} not found")
        return frame

    def _check_revision(self, scene: SceneRecord, base_revision: object) -> int:
        if base_revision is None:
            raise BadRequestError("missing_base_revision", "base_revision is required")
        if isinstance(base_revision, bool) or not isinstance(base_revision, int) or base_revision < 1:
            raise BadRequestError("invalid_base_revision", f"Invalid base_revision: {base_revision!r}")
        if base_revision != scene.revision:
            raise ConflictError(
                "revision_conflict",
                f"Expected revision {base_revision}, current revision is {scene.revision}",
                extra={"current_revision": scene.revision},
            )
        return base_revision

    def _require_editable(self, scene: SceneRecord) -> None:
        if scene.status not in EDITABLE_STATUSES:
            raise ConflictError(
                "scene_locked_in_status",
                f"Scene cannot be edited in status {scene.status!r}",
                extra={"status": scene.status},
            )

    @staticmethod
    def _frame_sensor_available(scene: SceneRecord, frame: StoredFrame) -> bool:
        if not scene.dataroot or not frame.lidar_filename:
            return False
        return (Path(scene.dataroot) / frame.lidar_filename).is_file()

    def _serialize_box_for_frame(self, box: BoxRecord, frame: StoredFrame) -> dict[str, Any]:
        c_lidar, q_lidar = box_global_to_lidar(
            box.center_xyz,
            box.rotation_wxyz,
            frame.lidar_calib,
            frame.lidar_ego_pose,
        )
        rs = box.review_state
        return {
            "box_id": box.box_id,
            "scene_token": box.scene_token,
            "sample_token": box.sample_token,
            "frame_index": box.frame_index,
            "timestamp_us": box.timestamp_us,
            "track_id": box.track_id,
            "class_name": box.class_name,
            "nuscenes_category": box.nuscenes_category,
            "granularity": box.granularity,
            "needs_categorization": box.needs_categorization,
            "source": box.source,
            "review_state": rs,
            "is_reviewed": rs in ("confirmed", "reviewed_accepted"),
            "visibility": box.visibility,
            "detector_track_id": box.detector_track_id,
            "method_used": box.method_used,
            "center_xyz": [float(v) for v in box.center_xyz],
            "size_wlh": [float(v) for v in box.size_wlh],
            "rotation_wxyz": [float(v) for v in box.rotation_wxyz],
            "center_lidar_xyz": [float(v) for v in c_lidar],
            "rotation_lidar_wxyz": [float(v) for v in q_lidar],
            "yaw_lidar_deg": round(math.degrees(yaw_from_quat(q_lidar)), 4),
            "score": box.score,
            "provenance": box.provenance,
            "uncertainty": box.uncertainty,
            "attributes": dict(box.attributes),
            "source_anchors": list(box.source_anchors),
            "updated_by": box.updated_by,
            "updated_at_utc": box.updated_at_utc,
        }

    def _frame_previews(
        self,
        frame: StoredFrame,
        all_boxes: Sequence[BoxRecord],
        stored_tracks: set[str],
        absences: Sequence[AbsenceIntervalRecord],
    ) -> list[dict[str, Any]]:
        anchors: dict[str, BoxRecord] = {}
        for box in all_boxes:
            if (
                box.track_id in stored_tracks
                or box.frame_index >= frame.frame_index
                or box.source != "keyframe"
                or box.review_state != "confirmed"
            ):
                continue
            previous = anchors.get(box.track_id)
            if previous is None or previous.frame_index < box.frame_index:
                anchors[box.track_id] = box

        previews = []
        for track_id, anchor in sorted(anchors.items()):
            if any(
                ab.track_id == track_id
                and ab.start_frame <= frame.frame_index
                and ab.end_frame >= anchor.frame_index
                for ab in absences
            ):
                continue
            # SQLite already stores the anchor in world coordinates. Hold that
            # pose and project it through the target frame's ego and LiDAR poses.
            preview = self._serialize_box_for_frame(anchor, frame)
            preview.update(
                box_id=None,
                sample_token=frame.sample_token,
                frame_index=frame.frame_index,
                timestamp_us=frame.timestamp_us,
                source="preview",
                review_state="unreviewed_draft",
                is_reviewed=False,
                method_used="hold",
                score=None,
                provenance={"source_kind": "ego_pose_preview"},
                uncertainty={},
                attributes={},
                source_anchors=[anchor.frame_index],
                updated_by=None,
                updated_at_utc=None,
            )
            previews.append(preview)
        return previews

    def _sync_track_predictions(
        self,
        scene: SceneRecord,
        frames: Sequence[StoredFrame],
        track_id: str,
        actor: str,
        *,
        edited_frame_index: int | None = None,
        extrapolation_end: int | None = None,
    ) -> list[int]:
        tboxes = self.store.list_track_boxes(scene.scene_token, track_id)
        if not scene.auto_interpolate:
            return [i for kind in ("interpolated", "propagated")
                    for i in self._withdraw_predictions(scene.scene_token, track_id, tboxes, kind)]
        absences = self.store.list_absence_intervals(scene.scene_token, track_id=track_id)
        to_upsert, to_delete = compute_track_interpolation(
            frames,
            tboxes,
            curve_mode=scene.curve_mode,
            overwrite_prelabels=True,
            absence_intervals=absences,
            edited_frame_index=edited_frame_index,
        )
        # Deleting the last anchor can turn former interior frames into a tail.
        # Ignore the drafts scheduled for deletion when testing occupancy.
        remaining = [b for b in tboxes if b.frame_index not in to_delete]
        extrapolated = compute_bounded_extrapolation(frames, remaining, absences, end_frame=extrapolation_end)
        predicted = {spec.frame_index for spec in extrapolated}
        previous = {
            b.frame_index: b for b in tboxes
            if b.source == "propagated"
        }
        stale = sorted(previous.keys() - predicted)
        changed: list[int] = list(stale)
        if stale:
            self.store.delete_track_boxes(scene.scene_token, track_id, frame_indices=stale, source_filter="propagated")
        if to_delete:
            self.store.delete_track_boxes(
                scene.scene_token, track_id, frame_indices=to_delete, source_filter="interpolated"
            )
            changed.extend(to_delete)
        for spec in extrapolated:
            old = previous.get(spec.frame_index)
            if old is None or (
                old.center_xyz, old.size_wlh, old.rotation_wxyz, old.source_anchors,
                old.class_name, old.nuscenes_category, old.visibility,
            ) != (
                spec.center_xyz, spec.size_wlh, spec.rotation_wxyz, spec.source_anchors,
                spec.class_name, spec.nuscenes_category, spec.attributes["visibility"],
            ):
                to_upsert.append(spec)
        for spec in to_upsert:
            self.store.upsert_box(
                scene_token=spec.scene_token,
                sample_token=spec.sample_token,
                frame_index=spec.frame_index,
                timestamp_us=spec.timestamp_us,
                track_id=spec.track_id,
                class_name=spec.class_name,
                nuscenes_category=spec.nuscenes_category,
                source=spec.source,
                method_used=spec.method_used,
                center_xyz=spec.center_xyz,
                size_wlh=spec.size_wlh,
                rotation_wxyz=spec.rotation_wxyz,
                score=spec.score,
                attributes=dict(spec.attributes, qc_revision=scene.revision + 1),
                source_anchors=spec.source_anchors,
                updated_by=actor,
            )
            changed.append(spec.frame_index)
        return sorted(set(changed))

    def _withdraw_predictions(self, token, track_id, boxes, kind):
        indices = [b.frame_index for b in boxes if b.source == kind]
        if indices:
            self.store.delete_track_boxes(token, track_id, frame_indices=indices, source_filter=kind)
        return indices

    def _auto_claim_if_needed(self, scene: SceneRecord, actor: str) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if scene.status in ("todo", "pre_labeled"):
            updates["status"] = "in_labeling"
        if not scene.assignee:
            updates["assignee"] = actor
        return updates

    def _allocate_track_id(self, scene_token: str, class_name: str) -> str:
        existing = self.store.assigned_track_ids(scene_token)
        base = str(class_name or "obj").split(".")[-1].split("_")[0].lower()
        prefix = "".join(ch for ch in base if ch.isalnum()) or "obj"
        idx = 1
        while f"{prefix}-{idx:03d}" in existing:
            idx += 1
        return f"{prefix}-{idx:03d}"

    # ---- Health & Metadata ----

    def health(self) -> dict[str, Any]:
        scenes = self.store.list_scenes_with_stats()
        return {
            "status": "ok",
            "db_path": str(self.config.db_path),
            "schema_version": self.store.get_schema_version(),
            "scene_count": len(scenes),
            "supported_curve_modes": list(SUPPORTED_CURVE_MODES),
        }

    def get_taxonomy(self) -> dict[str, Any]:
        return taxonomy_payload()

    def list_batches(self) -> dict[str, Any]:
        return {"batches": self.store.list_batches_with_stats()}

    def list_scenes(
        self,
        *,
        status: str | None = None,
        batch_id: str | None = None,
        assignee: str | None = None,
        query: str | None = None,
    ) -> dict[str, Any]:
        scenes = self.store.list_scenes_with_stats(
            status=status, batch_id=batch_id, assignee=assignee, query=query
        )
        return {"scenes": scenes, "batches": self.store.list_batches_with_stats()}

    # ---- Ingest ----

    def ingest_nuscenes(
        self,
        dataroot: str | Path,
        *,
        version: str = "v1.0-mini",
        batch_name: str | None = None,
        scene_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        root = Path(dataroot).expanduser().resolve()
        if self.config.allowed_ingest_roots:
            if not any(root.is_relative_to(allowed) for allowed in self.config.allowed_ingest_roots):
                raise ForbiddenError(
                    "ingest_root_forbidden",
                    f"Dataroot {root} is outside N1_ALLOWED_INGEST_ROOTS",
                )
        try:
            return ingest_nuscenes_into_store(
                self.store,
                root,
                version=version,
                batch_name=batch_name,
                scene_names=scene_names,
                source_type="nuscenes",
            )
        except FileNotFoundError as exc:
            raise NotFoundError("dataroot_not_found", str(exc)) from exc
        except ValueError as exc:
            raise BadRequestError("invalid_nuscenes_data", str(exc)) from exc

    def ingest_sample(self, *, force: bool = False) -> dict[str, Any]:
        sample_info = generate_sample_dataset(self.config.sample_dir, force=force)
        ingest_res = ingest_nuscenes_into_store(
            self.store,
            sample_info["dataroot"],
            version=sample_info["version"],
            batch_name="Urban Sample Batch",
            source_type="sample",
        )
        prelabel_res: dict[str, Any] = {"imported": 0, "scenes": []}
        ingested_names = {item["name"] for item in ingest_res["ingested"]}
        if ingested_names:
            pre_path = Path(sample_info["prelabels_path"])
            if pre_path.is_file():
                payload = json.loads(pre_path.read_text(encoding="utf-8"))
                filtered = {
                    "scenes": {
                        sname: items
                        for sname, items in payload.get("scenes", {}).items()
                        if sname in ingested_names
                    }
                }
                if filtered["scenes"]:
                    prelabel_res = self.import_prelabels(
                        None,
                        {"prelabels": filtered, "mode": "merge", "actor": "detector-v1", "role": "system"},
                    )
        return {
            "sample": sample_info,
            "ingest": ingest_res,
            "prelabels": prelabel_res,
        }

    # ---- Scene Details & Settings ----

    def get_scene(self, scene_token_or_name: str) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        frames = self.store.list_frames(scene.scene_token)
        boxes = self.store.list_boxes(scene.scene_token)
        issues = self.store.list_issues(scene.scene_token)
        events = self.store.list_events(scene.scene_token)
        absences = self.store.list_absence_intervals(scene.scene_token)
        metrics = compute_scene_metrics(events, boxes, issues)
        review_summary = _compute_review_summary(boxes)

        scene_start_ts = frames[0].timestamp_us if frames else 0
        scene_end_ts = frames[-1].timestamp_us if frames else 0
        scene_duration_s = round(elapsed_seconds_from_start(scene_end_ts, scene_start_ts), 4) if frames else 0.0
        frames_by_idx = {f.frame_index: f for f in frames}

        absences_by_track: dict[str, list[dict[str, Any]]] = {}
        for ab in absences:
            absences_by_track.setdefault(ab.track_id, []).append(ab.to_dict())

        tracks_map: dict[str, dict[str, Any]] = {}
        for b in boxes:
            t = tracks_map.setdefault(
                b.track_id,
                {
                    "track_id": b.track_id,
                    "class_name": b.class_name,
                    "nuscenes_category": b.nuscenes_category,
                    "granularity": b.granularity,
                    "needs_categorization": b.needs_categorization,
                    "detector_track_ids": [],
                    "first_frame": b.frame_index,
                    "last_frame": b.frame_index,
                    "box_count": 0,
                    "keyframe_count": 0,
                    "interpolated_count": 0,
                    "propagated_count": 0,
                    "prelabel_count": 0,
                    "reviewed_count": 0,
                    "draft_count": 0,
                    "needs_categorization_count": 0,
                    "unknown_visibility_count": 0,
                    "keyframe_frames": [],
                    "absence_intervals": absences_by_track.get(b.track_id, []),
                    "open_issues": 0,
                },
            )
            t["first_frame"] = min(t["first_frame"], b.frame_index)
            t["last_frame"] = max(t["last_frame"], b.frame_index)
            t["box_count"] += 1
            key = f"{b.source}_count"
            if key in t:
                t[key] += 1
            if b.source == "keyframe":
                t["keyframe_frames"].append(b.frame_index)
            if b.review_state in ("confirmed", "reviewed_accepted"):
                t["reviewed_count"] += 1
            else:
                t["draft_count"] += 1
            if b.needs_categorization:
                t["needs_categorization"] = True
                t["needs_categorization_count"] += 1
            if b.visibility == "unknown":
                t["unknown_visibility_count"] += 1
            if b.detector_track_id and b.detector_track_id not in t["detector_track_ids"]:
                t["detector_track_ids"].append(b.detector_track_id)

        for tr in tracks_map.values():
            f_first = frames_by_idx.get(tr["first_frame"])
            f_last = frames_by_idx.get(tr["last_frame"])
            tr["first_elapsed_s"] = (
                round(elapsed_seconds_from_start(f_first.timestamp_us, scene_start_ts), 4)
                if f_first is not None
                else 0.0
            )
            tr["last_elapsed_s"] = (
                round(elapsed_seconds_from_start(f_last.timestamp_us, scene_start_ts), 4)
                if f_last is not None
                else 0.0
            )
            tr["span_s"] = round(max(0.0, tr["last_elapsed_s"] - tr["first_elapsed_s"]), 4)
            if tr["needs_categorization_count"] > 0:
                tr["review_state"] = "needs_categorization"
            elif tr["draft_count"] == 0 and tr["keyframe_count"] == tr["box_count"]:
                tr["review_state"] = "confirmed"
            elif tr["draft_count"] == 0:
                tr["review_state"] = "reviewed_accepted"
            else:
                tr["review_state"] = "unreviewed_draft"

        for iss in issues:
            if iss.status == "open" and iss.track_id and iss.track_id in tracks_map:
                tracks_map[iss.track_id]["open_issues"] += 1

        frame_summaries: list[dict[str, Any]] = []
        boxes_by_frame: dict[int, list[BoxRecord]] = {}
        issues_per_frame: dict[int, int] = {}
        for b in boxes:
            boxes_by_frame.setdefault(b.frame_index, []).append(b)
        for iss in issues:
            if iss.status == "open":
                issues_per_frame[iss.frame_index] = issues_per_frame.get(iss.frame_index, 0) + 1

        support = {}
        missing_sensor_frames: list[int] = []
        for fr in frames:
            fs = fr.to_summary_dict()
            fboxes = boxes_by_frame.get(fr.frame_index, [])
            sensor_avail = self._frame_sensor_available(scene, fr)
            for row in frame_support(fr, fboxes, Path(scene.dataroot) if sensor_avail else None,
                                     self._support_cache):
                support.setdefault(row["track_id"], []).append(row)
            if not sensor_avail:
                missing_sensor_frames.append(fr.frame_index)
            fs["elapsed_s"] = round(elapsed_seconds_from_start(fr.timestamp_us, scene_start_ts), 4)
            fs["sensor_available"] = sensor_avail
            fs["box_count"] = len(fboxes)
            fs["visible_counts_frame"] = _visible_counts_for_boxes(fboxes)
            fs["open_issues"] = issues_per_frame.get(fr.frame_index, 0)
            frame_summaries.append(fs)

        prioritize_frames(support, boxes, frames)
        warnings, decisions = warning_state(support, boxes, events)
        coverage = check_coverage(scene, boxes, absences, warnings, issues)
        for track_id, track in tracks_map.items():
            track.update(coverage["lifetimes"][track_id])
        interpolation = {}
        for track_id, rows in support.items():
            interior = [row for row in rows if row["source"] == "interpolated"]
            if interior:
                interpolation[track_id] = interior

        return {
            "scene": scene.to_dict(),
            "elapsed_s": scene_duration_s,
            "frames": frame_summaries,
            "tracks": sorted(tracks_map.values(), key=lambda item: (item["first_frame"], item["track_id"])),
            "issues": [iss.to_dict() for iss in issues],
            "metrics": metrics,
            "class_counts_scene": _class_counts_unique_tracks(boxes),
            "absence_intervals": [ab.to_dict() for ab in absences],
            "missing_sensor_frames": missing_sensor_frames,
            "interpolation_qc": interpolation,
            "point_support": support,
            "point_warnings": warnings,
            "point_history": decisions,
            "coverage": coverage,
            "review_summary": review_summary,
            "undo_available": self.store.count_undo(scene.scene_token) > 0,
            "supported_curve_modes": list(SUPPORTED_CURVE_MODES),
        }

    def review_warning(self, token: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self.store.tx():
            scene = self._require_scene(token)
            self._check_revision(scene, payload.get("base_revision"))
            self._require_editable(scene)
            actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"))
            warnings = self.get_scene(token)["point_warnings"]
            current = next((w for w in warnings if w["warning_id"] == payload.get("warning_id")), None)
            if current is None:
                raise ConflictError("stale_warning", "Cảnh báo đã thay đổi. Hãy mở lại QC.")
            state = payload.get("state")
            if state not in ("acknowledged", "resolved", "unread"):
                raise BadRequestError("invalid_decision", "Trạng thái QC không hợp lệ.")
            decision = dict(warning_id=current["warning_id"], state=state, points=current["points"],
                            reasons=current["reasons"], source=current["source"],
                            note=str(payload.get("note") or "").strip()[:500])
            if isinstance(payload.get("client_time_ms"), int):
                decision["client_time_ms"] = payload["client_time_ms"]
            revision = scene.revision + 1
            self.store.update_scene_fields(scene.scene_token, revision=revision)
            self.store.append_event(scene_token=scene.scene_token, revision=revision, role=role,
                actor=actor, action="point_review", track_id=current["track_id"], frame_index=current["frame"],
                summary=f"QC {current['track_id']} F{current['frame']} · {state}", payload=decision)
            return {"revision": revision, **decision}

    def update_scene_settings(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self.store.tx():
            return self._apply_scene_settings(scene_token_or_name, payload)

    def _apply_scene_settings(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"))
        if "base_revision" in payload and payload["base_revision"] is not None:
            self._check_revision(scene, payload["base_revision"])

        updates: dict[str, Any] = {}
        if "auto_interpolate" in payload:
            if not isinstance(payload["auto_interpolate"], bool):
                raise BadRequestError("invalid_auto_interpolate", "Expected a boolean")
            updates["auto_interpolate"] = payload["auto_interpolate"]
        if "curve_mode" in payload:
            cm = str(payload["curve_mode"]).strip().lower()
            if cm not in SUPPORTED_CURVE_MODES:
                raise BadRequestError("invalid_curve_mode", f"Invalid curve_mode: {cm!r}")
            updates["curve_mode"] = cm
        if "assignee" in payload:
            raw_a = payload["assignee"]
            updates["assignee"] = str(raw_a).strip() if raw_a else None
        if "priority" in payload:
            pr = payload["priority"]
            if isinstance(pr, bool) or not isinstance(pr, int) or pr < 1 or pr > 3:
                raise BadRequestError("invalid_priority", f"Priority must be 1..3, got {pr!r}")
            updates["priority"] = pr

        if not updates:
            return {"scene": scene.to_dict(), "revision": scene.revision}

        new_rev = scene.revision + 1
        previous = {k: getattr(scene, k) for k in ("auto_interpolate", "curve_mode")
                    if k in updates and updates[k] != getattr(scene, k)}
        if previous:
            self._require_editable(scene)
            self._check_revision(scene, payload.get("base_revision"))
            boxes = self.store.list_boxes(scene.scene_token)
            tracks = sorted({b.track_id for b in boxes if b.source in ("keyframe", "interpolated", "propagated")})
            self.store.push_undo(
                scene_token=scene.scene_token, revision_before=scene.revision,
                revision_after=new_rev, action="prediction_settings", track_ids=tracks,
                boxes_before=[b for b in boxes if b.track_id in tracks], settings_before=previous,
            )
            frames = self.store.list_frames(scene.scene_token)
            settings = replace(scene, **updates)
            for tid in tracks:
                self._sync_track_predictions(settings, frames, tid, actor)
        updates["revision"] = new_rev
        updated = self.store.update_scene_fields(scene.scene_token, **updates)
        self.store.append_event(
            scene_token=scene.scene_token,
            revision=new_rev,
            role=role,
            actor=actor,
            action="update_settings",
            summary="Updated scene workspace settings",
            payload={k: v for k, v in updates.items() if k != "revision"},
        )
        return {"scene": updated.to_dict(), "revision": new_rev}

    # ---- Workflow State Machine ----

    def transition_workflow(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        action = str(payload.get("action") or "").strip().lower()
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"))
        self._check_revision(scene, payload.get("base_revision"))
        reason = str(payload.get("reason") or "").strip()

        issues = self.store.list_issues(scene.scene_token)
        open_blockers = [i for i in issues if i.status == "open" and i.severity == "blocker"]
        open_issues = [i for i in issues if i.status == "open"]
        boxes = self.store.list_boxes(scene.scene_token)

        new_rev = scene.revision + 1
        updates: dict[str, Any] = {"revision": new_rev}
        summary = ""

        if action in ("submit_qa", "approve") and not self.get_scene(scene.scene_token)["coverage"]["ready_for_qa"]:
            raise ConflictError("incomplete_scene", "Hãy kiểm tra phạm vi, nhãn nháp và cảnh báo trong mục Xuất nhãn.")
        if action == "claim":
            if scene.status not in ("todo", "pre_labeled", "rework"):
                raise ConflictError(
                    "invalid_transition",
                    f"Cannot claim scene in status {scene.status!r}",
                )
            updates["status"] = "in_labeling"
            updates["assignee"] = actor
            summary = f"Claimed by {actor}"

        elif action == "unclaim":
            if scene.status != "in_labeling":
                raise ConflictError(
                    "invalid_transition",
                    f"Cannot unclaim scene in status {scene.status!r}",
                )
            has_prelabels = any(b.source == "prelabel" for b in boxes)
            updates["status"] = "pre_labeled" if has_prelabels and not any(b.source == "keyframe" for b in boxes) else "todo"
            updates["assignee"] = None
            summary = f"Unclaimed by {actor}"

        elif action == "submit_qa":
            if scene.status not in ("in_labeling", "rework"):
                raise ConflictError(
                    "invalid_transition",
                    f"Cannot submit to QA from status {scene.status!r}",
                )
            if scene.status == "rework" and open_blockers:
                raise ConflictError(
                    "open_blocker_issues",
                    f"Resolve {len(open_blockers)} open blocker QA issue(s) before resubmitting",
                )
            updates["status"] = "in_qa"
            updates["submitted_at_utc"] = utc_now_iso()
            summary = f"Submitted to QA by {actor}"

        elif action == "approve":
            if role not in ("reviewer", "admin"):
                raise ForbiddenError("reviewer_role_required", "Only reviewer or admin can approve")
            if scene.status != "in_qa":
                raise ConflictError(
                    "invalid_transition",
                    f"Cannot approve scene in status {scene.status!r}",
                )
            if open_blockers:
                raise ConflictError(
                    "open_blocker_issues",
                    f"Cannot approve with {len(open_blockers)} open blocker issue(s)",
                )
            updates["status"] = "approved"
            updates["reviewer"] = actor
            updates["approved_at_utc"] = utc_now_iso()
            summary = f"Approved by {actor}"

        elif action == "request_rework":
            if role not in ("reviewer", "admin"):
                raise ForbiddenError("reviewer_role_required", "Only reviewer or admin can request rework")
            if scene.status != "in_qa":
                raise ConflictError(
                    "invalid_transition",
                    f"Cannot request rework from status {scene.status!r}",
                )
            if not open_issues and not reason:
                raise BadRequestError(
                    "rework_reason_required",
                    "Provide a rework reason or log at least one open QA issue",
                )
            if reason and not open_issues:
                frames = self.store.list_frames(scene.scene_token)
                f0 = frames[0]
                self.store.insert_issue(
                    scene_token=scene.scene_token,
                    frame_index=f0.frame_index,
                    sample_token=f0.sample_token,
                    track_id=None,
                    issue_type="other",
                    severity="blocker",
                    comment=reason,
                    pin_lidar_x=None,
                    pin_lidar_y=None,
                    created_by=actor,
                )
            updates["status"] = "rework"
            updates["reviewer"] = actor
            updates["rework_count"] = scene.rework_count + 1
            summary = f"Sent back for rework by {actor}" + (f": {reason}" if reason else "")

        elif action == "reopen":
            if role not in ("reviewer", "admin"):
                raise ForbiddenError("reviewer_role_required", "Only reviewer or admin can reopen")
            if scene.status not in ("approved", "exported"):
                raise ConflictError(
                    "invalid_transition",
                    f"Cannot reopen scene in status {scene.status!r}",
                )
            if not reason:
                raise BadRequestError("reopen_reason_required", "Reopening requires a reason")
            updates["status"] = "rework"
            updates["rework_count"] = scene.rework_count + 1
            summary = f"Reopened by {actor}: {reason}"

        else:
            raise BadRequestError("unknown_workflow_action", f"Unknown workflow action: {action!r}")

        updated = self.store.update_scene_fields(scene.scene_token, **updates)
        self.store.append_event(
            scene_token=scene.scene_token,
            revision=new_rev,
            role=role,
            actor=actor,
            action=f"workflow_{action}",
            summary=summary,
            payload={"from_status": scene.status, "to_status": updated.status, "reason": reason},
        )
        return {"scene": updated.to_dict(), "revision": new_rev, "status": updated.status}

    # ---- Frame, LiDAR, and Camera Data ----

    def get_frame(
        self,
        scene_token_or_name: str,
        frame_index: int,
        *,
        stride: int | None = None,
        include_points: bool = True,
    ) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        frame = self._require_frame(scene.scene_token, frame_index)
        eff_stride = stride if stride is not None else self.config.default_stride
        if eff_stride < 1 or eff_stride > 1000:
            raise BadRequestError("invalid_stride", f"stride must be in [1, 1000], got {eff_stride}")

        all_frames = self.store.list_frames(scene.scene_token)
        scene_start_ts = all_frames[0].timestamp_us if all_frames else frame.timestamp_us
        elapsed_s = round(elapsed_seconds_from_start(frame.timestamp_us, scene_start_ts), 4)
        sensor_avail = self._frame_sensor_available(scene, frame)

        all_boxes = self.store.list_boxes(scene.scene_token)
        frame_boxes = [box for box in all_boxes if box.frame_index == frame_index]
        all_issues = self.store.list_issues(scene.scene_token)
        absences = self.store.list_absence_intervals(scene.scene_token)
        frame_issues = [i.to_dict() for i in all_issues if i.frame_index == frame_index]
        frame_absences = [ab.to_dict() for ab in absences if ab.contains(frame_index)]

        trajectories: dict[str, list[dict[str, Any]]] = {}
        for b in all_boxes:
            c_l, q_l = box_global_to_lidar(
                b.center_xyz, b.rotation_wxyz, frame.lidar_calib, frame.lidar_ego_pose
            )
            trajectories.setdefault(b.track_id, []).append(
                {
                    "frame_index": b.frame_index,
                    "elapsed_s": round(elapsed_seconds_from_start(b.timestamp_us, scene_start_ts), 4),
                    "x_lidar": round(c_l[0], 3),
                    "y_lidar": round(c_l[1], 3),
                    "z_lidar": round(c_l[2], 3),
                    "yaw_lidar_deg": round(math.degrees(yaw_from_quat(q_l)), 2),
                    "source": b.source,
                    "review_state": b.review_state,
                    "method_used": b.method_used,
                    "visibility": b.visibility,
                }
            )

        points_xyz: list[list[float]] = []
        if include_points and sensor_avail:
            pcd_path = Path(scene.dataroot) / frame.lidar_filename
            pts = read_pcd_bin_xyz(
                pcd_path,
                stride=eff_stride,
                max_points=self.config.max_points_3d,
            )
            # Keep float32 sensor precision. Rounding here can change QC counts
            # for points on a face of the selected cuboid.
            points_xyz = [list(xyz) for xyz in pts]

        frame_dict = frame.to_summary_dict()
        frame_dict["camera_models"] = {
            channel: {
                "calibration": camera.get("calibrated_sensor"),
                "pose": camera.get("ego_pose"),
                "timestamp_us": camera.get("timestamp_us"),
                "sample_data_token": camera.get("sample_data_token"),
                "width": camera.get("width"),
                "height": camera.get("height"),
            }
            for channel, camera in frame.cameras.items()
        }
        frame_dict["lidar_transforms"] = [
            {"translation": pose.translation_xyz, "rotation": pose.rotation_wxyz}
            for pose in (frame.lidar_calib, frame.lidar_ego_pose)
        ]
        frame_dict["elapsed_s"] = elapsed_s
        frame_dict["sensor_available"] = sensor_avail
        frame_dict["scene_start_timestamp_us"] = scene_start_ts

        return {
            "scene": {
                "scene_token": scene.scene_token,
                "name": scene.name,
                "status": scene.status,
                "revision": scene.revision,
                "frame_count": scene.frame_count,
                "auto_interpolate": scene.auto_interpolate,
                "curve_mode": scene.curve_mode,
            },
            "elapsed_s": elapsed_s,
            "sensor_available": sensor_avail,
            "frame": frame_dict,
            "boxes": [self._serialize_box_for_frame(b, frame) for b in frame_boxes],
            "previews": self._frame_previews(frame, all_boxes, {b.track_id for b in frame_boxes}, absences),
            "trajectories": trajectories,
            "issues": frame_issues,
            "absence_intervals": [ab.to_dict() for ab in absences],
            "frame_absences": frame_absences,
            "class_counts_scene": _class_counts_unique_tracks(all_boxes),
            "visible_counts_frame": _visible_counts_for_boxes(frame_boxes),
            "visible_box_count": len(frame_boxes),
            "unique_scene_track_count": len({b.track_id for b in all_boxes}),
            "review_summary": _compute_review_summary(all_boxes),
            "frame_review_summary": _compute_review_summary(frame_boxes),
            "points_xyz": points_xyz,
        }

    def get_frame_points3d(
        self,
        scene_token_or_name: str,
        frame_index: int,
        *,
        stride: int | None = None,
        max_points: int | None = None,
    ) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        frame = self._require_frame(scene.scene_token, frame_index)
        eff_stride = stride if stride is not None else self.config.default_stride
        eff_max = max_points if max_points is not None else self.config.max_points_3d
        if eff_stride < 1 or eff_stride > 1000:
            raise BadRequestError("invalid_stride", f"stride must be in [1, 1000], got {eff_stride}")
        if eff_max < 100 or eff_max > 200000:
            raise BadRequestError("invalid_max_points", f"max_points out of range: {eff_max}")

        flat: list[float] = []
        sensor_avail = self._frame_sensor_available(scene, frame)
        if sensor_avail:
            pcd_path = Path(scene.dataroot) / frame.lidar_filename
            pts = read_pcd_bin_xyz(pcd_path, stride=eff_stride, max_points=eff_max)
            for x, y, z in pts:
                flat.extend((x, y, z))
        return {
            "scene_token": scene.scene_token,
            "frame_index": frame_index,
            "sample_token": frame.sample_token,
            "sensor_available": sensor_avail,
            "point_count": len(flat) // 3,
            "points_xyz": flat,
        }

    def get_frame_camera_image(
        self, scene_token_or_name: str, frame_index: int, channel: str
    ) -> tuple[bytes, str]:
        scene = self._require_scene(scene_token_or_name)
        frame = self._require_frame(scene.scene_token, frame_index)
        cam = frame.cameras.get(channel)
        if not cam:
            raise NotFoundError("camera_not_available", f"No {channel} image for F{frame_index}")
        root = Path(scene.dataroot).resolve()
        target = (root / str(cam["filename"])).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise NotFoundError("camera_file_missing", f"Camera file missing on disk for {channel}")
        suffix = target.suffix.lower()
        ctype = "image/png" if suffix == ".png" else "image/jpeg"
        return target.read_bytes(), ctype

    # ---- Risk-Ranked Segment Review & Scoped Batch Approval ----

    def _compute_segment_uncertainty(
        self,
        left_box: BoxRecord,
        right_box: BoxRecord,
        seg_boxes: Sequence[BoxRecord],
        *,
        has_sensor_coverage: bool,
    ) -> UncertaintyRecord:
        try:
            from n1_02b import gap_calibration  # type: ignore[attr-defined]

            est_fn = getattr(gap_calibration, "estimate_segment_uncertainty", None)
            if callable(est_fn):
                left_c = _box_to_canonical(left_box)
                right_c = _box_to_canonical(right_box)
                drafts_c = [_box_to_canonical(b) for b in seg_boxes if b.source != "keyframe"]
                unc = est_fn(
                    left_c,
                    right_c,
                    drafts_c,
                    category_name=left_box.nuscenes_category or left_box.class_name,
                    has_sensor_coverage=has_sensor_coverage,
                )
                if isinstance(unc, UncertaintyRecord):
                    # Layer explicit Studio review triggers (needs_categorization / unknown_visibility / coarse / unanchored)
                    risk = float(unc.risk_score)
                    reasons = list(unc.risk_reasons)
                    suggested = unc.suggested_review_frame
                    if any(b.needs_categorization for b in seg_boxes):
                        risk = max(risk, 0.88)
                        if "needs_categorization" not in reasons:
                            reasons.append("needs_categorization")
                    if any(b.visibility == "unknown" for b in seg_boxes):
                        risk = max(risk, 0.72)
                        if "unknown_visibility" not in reasons:
                            reasons.append("unknown_visibility")
                        if suggested is None:
                            suggested = next(b.frame_index for b in seg_boxes if b.visibility == "unknown")
                    if any(b.granularity == "detector_coarse" and b.review_state != "confirmed" for b in seg_boxes):
                        risk = max(risk, 0.52)
                        if "unconfirmed_coarse_class" not in reasons:
                            reasons.append("unconfirmed_coarse_class")
                    if not any(b.source == "keyframe" for b in seg_boxes):
                        risk = max(risk, 0.62)
                        if "no_confirmed_anchors" not in reasons:
                            reasons.append("no_confirmed_anchors")
                    if suggested is None and seg_boxes:
                        unrev = [b.frame_index for b in seg_boxes if b.review_state in ("unreviewed_draft", "needs_categorization")]
                        suggested = unrev[len(unrev) // 2] if unrev else seg_boxes[len(seg_boxes) // 2].frame_index
                    return UncertaintyRecord(
                        est_pass_prob_095=unc.est_pass_prob_095,
                        calibration_support=unc.calibration_support,
                        risk_score=round(min(1.0, max(0.0, risk)), 4),
                        risk_reasons=tuple(dict.fromkeys(reasons)),
                        recommended_max_gap_s=unc.recommended_max_gap_s,
                        suggested_review_frame=suggested,
                        sensor_residual_m=unc.sensor_residual_m,
                        lidar_point_count=unc.lidar_point_count,
                        association_margin=unc.association_margin,
                    )
        except Exception:
            pass

        return _fallback_estimate_segment_uncertainty(
            left_box,
            right_box,
            seg_boxes,
            has_sensor_coverage=has_sensor_coverage,
        )

    def _compute_reid_candidates(
        self,
        by_track: Mapping[str, list[BoxRecord]],
    ) -> list[dict[str, Any]]:
        """Detect plausible Re-ID fragments (temporary occlusion) and crossing-track ambiguities."""
        candidates: list[dict[str, Any]] = []
        track_ids = sorted(by_track.keys())

        # Track resolved keep_separate pairs from box attributes
        resolved_separate: set[tuple[str, str]] = set()
        for tid, tboxes in by_track.items():
            for b in tboxes:
                sep = b.attributes.get("reid_resolved_separate")
                if isinstance(sep, list):
                    for other in sep:
                        pair = (min(tid, str(other)), max(tid, str(other)))
                        resolved_separate.add(pair)

        # 1. Temporal re-entry / fragment pairs (track A ends before track B starts)
        for i, tid_a in enumerate(track_ids):
            boxes_a = by_track[tid_a]
            if not boxes_a:
                continue
            last_a = boxes_a[-1]
            prev_a = boxes_a[-2] if len(boxes_a) >= 2 else None
            vx_a, vy_a = 0.0, 0.0
            if prev_a is not None:
                dt_a = (last_a.timestamp_us - prev_a.timestamp_us) / _US_TO_S
                if dt_a > 1e-3:
                    vx_a = (last_a.center_xyz[0] - prev_a.center_xyz[0]) / dt_a
                    vy_a = (last_a.center_xyz[1] - prev_a.center_xyz[1]) / dt_a

            for j, tid_b in enumerate(track_ids):
                if i == j:
                    continue
                boxes_b = by_track[tid_b]
                if not boxes_b:
                    continue
                first_b = boxes_b[0]
                if first_b.frame_index <= last_a.frame_index:
                    continue
                gap_s = (first_b.timestamp_us - last_a.timestamp_us) / _US_TO_S
                if gap_s <= 0.0 or gap_s > 5.0:
                    continue
                pair_key = (min(tid_a, tid_b), max(tid_a, tid_b))
                if pair_key in resolved_separate:
                    continue
                if not _categories_compatible(last_a.nuscenes_category, first_b.nuscenes_category):
                    continue
                pred_x = last_a.center_xyz[0] + vx_a * gap_s
                pred_y = last_a.center_xyz[1] + vy_a * gap_s
                dist_m = math.hypot(first_b.center_xyz[0] - pred_x, first_b.center_xyz[1] - pred_y)
                gate_m = max(5.0, 2.5 * gap_s)
                if dist_m <= gate_m:
                    candidates.append(
                        {
                            "candidate_id": f"reentry:{tid_a}->{tid_b}",
                            "kind": "reentry_fragment",
                            "track_id": tid_a,
                            "target_track_id": tid_b,
                            "frame_index": first_b.frame_index,
                            "gap_frames": first_b.frame_index - last_a.frame_index - 1,
                            "gap_s": round(gap_s, 3),
                            "distance_m": round(dist_m, 3),
                            "class_a": last_a.nuscenes_category,
                            "class_b": first_b.nuscenes_category,
                            "recommended_action": "merge",
                            "reason": (
                                f"{tid_a} ended at F{last_a.frame_index} and {tid_b} started at F{first_b.frame_index} "
                                f"(Δt={gap_s:.1f}s, projected distance {dist_m:.2f} m)."
                            ),
                        }
                    )

        # 2. Same-class crossing-track proximity ambiguities
        by_frame: dict[int, list[BoxRecord]] = {}
        for tboxes in by_track.values():
            for b in tboxes:
                by_frame.setdefault(b.frame_index, []).append(b)
        crossing_best: dict[tuple[str, str], dict[str, Any]] = {}
        for fidx, fboxes in sorted(by_frame.items()):
            for i in range(len(fboxes)):
                a = fboxes[i]
                for j in range(i + 1, len(fboxes)):
                    b = fboxes[j]
                    pair_key = (min(a.track_id, b.track_id), max(a.track_id, b.track_id))
                    if pair_key in resolved_separate:
                        continue
                    if not _categories_compatible(a.nuscenes_category, b.nuscenes_category):
                        continue
                    dist_m = math.hypot(a.center_xyz[0] - b.center_xyz[0], a.center_xyz[1] - b.center_xyz[1])
                    if dist_m <= 6.5:
                        prev = crossing_best.get(pair_key)
                        if prev is None or dist_m < prev["distance_m"]:
                            crossing_best[pair_key] = {
                                "candidate_id": f"crossing:{pair_key[0]}<->{pair_key[1]}",
                                "kind": "crossing_ambiguity",
                                "track_id": pair_key[0],
                                "target_track_id": pair_key[1],
                                "frame_index": fidx,
                                "gap_frames": 0,
                                "gap_s": 0.0,
                                "distance_m": round(dist_m, 3),
                                "class_a": a.nuscenes_category,
                                "class_b": b.nuscenes_category,
                                "recommended_action": "keep_separate",
                                "reason": (
                                    f"Same-class tracks {pair_key[0]} and {pair_key[1]} pass within "
                                    f"{dist_m:.2f} m at F{fidx}; verify no ID swap."
                                ),
                            }
        candidates.extend(crossing_best.values())
        candidates.sort(key=lambda c: (0 if c["kind"] == "reentry_fragment" else 1, c["distance_m"], c["candidate_id"]))
        return candidates

    def get_scene_segments(self, scene_token_or_name: str) -> dict[str, Any]:
        """Return risk-ranked continuous track segments, intermediate proposals, and Re-ID candidates."""
        scene = self._require_scene(scene_token_or_name)
        frames = self.store.list_frames(scene.scene_token)
        boxes = self.store.list_boxes(scene.scene_token)
        absences = self.store.list_absence_intervals(scene.scene_token)

        frames_by_idx = {f.frame_index: f for f in frames}
        scene_start_ts = frames[0].timestamp_us if frames else 0
        sensor_avail = {f.frame_index: self._frame_sensor_available(scene, f) for f in frames}

        by_track: dict[str, list[BoxRecord]] = {}
        for b in boxes:
            by_track.setdefault(b.track_id, []).append(b)
        for tlist in by_track.values():
            tlist.sort(key=lambda b: b.frame_index)

        abs_frames_by_track: dict[str, set[int]] = {}
        for ab in absences:
            s = abs_frames_by_track.setdefault(ab.track_id, set())
            for f in range(ab.start_frame, ab.end_frame + 1):
                s.add(f)

        segments: list[dict[str, Any]] = []
        intermediate_proposals: list[dict[str, Any]] = []
        global_min_f = frames[0].frame_index if frames else 0
        global_max_f = frames[-1].frame_index if frames else 0

        for track_id, tboxes in sorted(by_track.items()):
            if not tboxes:
                continue
            absent_set = abs_frames_by_track.get(track_id, set())

            # Partition boxes into continuous visible sub-chains separated by absence intervals
            visible_chains: list[list[BoxRecord]] = [[tboxes[0]]]
            for b in tboxes[1:]:
                prev = visible_chains[-1][-1]
                if any(f in absent_set for f in range(prev.frame_index + 1, b.frame_index)):
                    visible_chains.append([b])
                else:
                    visible_chains[-1].append(b)

            # Flag pure unanchored tracks strictly between scene endpoints (or class-agnostic proposals)
            has_any_anchor = any(b.source == "keyframe" for b in tboxes)
            if (not has_any_anchor and tboxes[0].frame_index > global_min_f and tboxes[-1].frame_index < global_max_f) or any(
                b.needs_categorization for b in tboxes
            ):
                intermediate_proposals.append(
                    {
                        "track_id": track_id,
                        "class_name": tboxes[0].class_name,
                        "nuscenes_category": tboxes[0].nuscenes_category,
                        "granularity": tboxes[0].granularity,
                        "needs_categorization": any(b.needs_categorization for b in tboxes),
                        "first_frame": tboxes[0].frame_index,
                        "last_frame": tboxes[-1].frame_index,
                        "box_count": len(tboxes),
                        "elapsed_s": round(elapsed_seconds_from_start(tboxes[0].timestamp_us, scene_start_ts), 4),
                    }
                )

            for chain in visible_chains:
                kf_positions = [i for i, b in enumerate(chain) if b.source == "keyframe"]
                spans: list[list[BoxRecord]] = []
                if len(kf_positions) >= 2:
                    if kf_positions[0] > 0:
                        spans.append(chain[: kf_positions[0] + 1])
                    for p0, p1 in zip(kf_positions, kf_positions[1:]):
                        spans.append(chain[p0 : p1 + 1])
                    if kf_positions[-1] < len(chain) - 1:
                        spans.append(chain[kf_positions[-1] :])
                else:
                    spans.append(chain)

                for seg_boxes in spans:
                    if not seg_boxes:
                        continue
                    left_b = seg_boxes[0]
                    right_b = seg_boxes[-1]
                    start_f = left_b.frame_index
                    end_f = right_b.frame_index
                    span_s = max(0.0, (right_b.timestamp_us - left_b.timestamp_us) / _US_TO_S)
                    elapsed_s = round(elapsed_seconds_from_start(left_b.timestamp_us, scene_start_ts), 4)
                    end_elapsed_s = round(elapsed_seconds_from_start(right_b.timestamp_us, scene_start_ts), 4)

                    anchor_frames = tuple(b.frame_index for b in seg_boxes if b.source == "keyframe")
                    draft_frames = tuple(
                        b.frame_index
                        for b in seg_boxes
                        if b.review_state in ("unreviewed_draft", "needs_categorization")
                    )
                    reviewed_frames = tuple(
                        b.frame_index
                        for b in seg_boxes
                        if b.review_state in ("confirmed", "reviewed_accepted")
                    )
                    missing_sensor = tuple(
                        f for f in range(start_f, end_f + 1)
                        if f in frames_by_idx and not sensor_avail.get(f, False)
                    )
                    has_sensor = len(missing_sensor) == 0

                    if any(b.needs_categorization for b in seg_boxes):
                        seg_review_state = "needs_categorization"
                    elif not draft_frames and all(b.review_state == "confirmed" for b in seg_boxes):
                        seg_review_state = "confirmed"
                    elif not draft_frames:
                        seg_review_state = "reviewed_accepted"
                    else:
                        seg_review_state = "unreviewed_draft"

                    unc = self._compute_segment_uncertainty(
                        left_b, right_b, seg_boxes, has_sensor_coverage=has_sensor
                    )
                    dep_rec: dict[str, Any] = {
                        "action": "request_keyframe",
                        "recommend_interval": False,
                        "request_keyframe": True,
                        "est_all_pass_prob_095": None,
                        "recommended_max_gap_s": unc.recommended_max_gap_s,
                        "suggested_review_frame": unc.suggested_review_frame,
                        "reasons": list(unc.risk_reasons),
                    }
                    try:
                        from n1_02b.gap_calibration import recommend_deployable_interval

                        dep_rec = recommend_deployable_interval(
                            _box_to_canonical(left_b),
                            _box_to_canonical(right_b),
                            [_box_to_canonical(b) for b in seg_boxes if b.source != "keyframe"],
                            category_name=left_b.nuscenes_category or left_b.class_name,
                            has_sensor_coverage=has_sensor,
                            require_sensor_coverage=True,
                        )
                    except Exception:
                        pass
                    methods_used = sorted({b.method_used for b in seg_boxes if b.source != "keyframe"})
                    primary_method = methods_used[0] if methods_used else left_b.method_used
                    det_ids = sorted({b.detector_track_id for b in seg_boxes if b.detector_track_id})
                    source_kinds = sorted({b.provenance.get("source_kind", "") for b in seg_boxes if b.provenance.get("source_kind")})

                    seg_id = f"{track_id}:F{start_f}-F{end_f}"
                    summary_obj = SegmentRiskSummary(
                        segment_id=seg_id,
                        scene_token=scene.scene_token,
                        track_id=track_id,
                        native_category=left_b.nuscenes_category,
                        project_class=left_b.class_name,
                        granularity=left_b.granularity,
                        start_frame=start_f,
                        end_frame=end_f,
                        start_timestamp_us=left_b.timestamp_us,
                        end_timestamp_us=right_b.timestamp_us,
                        span_s=span_s,
                        anchor_frames=anchor_frames,
                        draft_frames=draft_frames,
                        reviewed_frames=reviewed_frames,
                        method_used=primary_method,
                        review_state=seg_review_state,
                        uncertainty=unc,
                        has_sensor_coverage=has_sensor,
                        missing_sensor_frames=missing_sensor,
                    )
                    d = summary_obj.to_dict()
                    d.update(
                        {
                            "class_name": left_b.class_name,
                            "nuscenes_category": left_b.nuscenes_category,
                            "elapsed_s": elapsed_s,
                            "end_elapsed_s": end_elapsed_s,
                            "est_pass_prob_095": unc.est_pass_prob_095,
                            "est_all_pass_prob_095": dep_rec.get("est_all_pass_prob_095"),
                            "interval_recommendation": dep_rec.get("action"),
                            "recommend_interval": bool(dep_rec.get("recommend_interval")),
                            "recommendation_reasons": list(dep_rec.get("reasons") or ()),
                            "calibration_support": unc.calibration_support,
                            "risk_score": round(float(unc.risk_score), 6),
                            "risk_reasons": list(unc.risk_reasons),
                            "recommended_max_gap_s": dep_rec.get("recommended_max_gap_s", unc.recommended_max_gap_s),
                            "suggested_review_frame": unc.suggested_review_frame,
                            "provenance": {
                                "source_kinds": source_kinds,
                                "method_used": primary_method,
                                "detector_track_ids": det_ids,
                                "anchor_frames": list(anchor_frames),
                            },
                            "box_count": len(seg_boxes),
                            "draft_count": len(draft_frames),
                            "reviewed_count": len(reviewed_frames),
                            "needs_review": len(draft_frames) > 0,
                            "needs_categorization": any(b.needs_categorization for b in seg_boxes),
                        }
                    )
                    segments.append(d)

        reid_candidates = self._compute_reid_candidates(by_track)

        # Elevate risk on segments involved in unresolved crossing/reentry ambiguities
        reid_tracks = {c["track_id"] for c in reid_candidates} | {c["target_track_id"] for c in reid_candidates}
        for seg in segments:
            if seg["track_id"] in reid_tracks:
                if "ambiguous_reid_candidate" not in seg["risk_reasons"]:
                    seg["risk_reasons"].append("ambiguous_reid_candidate")
                    seg["risk_score"] = round(max(float(seg["risk_score"]), 0.65), 6)
                    seg["uncertainty"]["risk_score"] = seg["risk_score"]
                    seg["uncertainty"]["risk_reasons"] = list(seg["risk_reasons"])

        segments.sort(
            key=lambda s: (
                -float(s["risk_score"]),
                0 if s["needs_review"] else 1,
                -float(s["span_s"]),
                s["track_id"],
                int(s["start_frame"]),
            )
        )

        return {
            "scene_token": scene.scene_token,
            "revision": scene.revision,
            "segments": segments,
            "summary": {
                "total_segments": len(segments),
                "unreviewed_segments": sum(1 for s in segments if s["needs_review"]),
                "high_risk_segments": sum(1 for s in segments if float(s["risk_score"]) >= 0.5),
                "needs_categorization_segments": sum(1 for s in segments if s["needs_categorization"]),
                "no_sensor_segments": sum(1 for s in segments if not s["has_sensor_coverage"]),
            },
            "intermediate_proposals": intermediate_proposals,
            "reid_candidates": reid_candidates,
        }

    def batch_review_segments(
        self, scene_token_or_name: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Preview or transactionally apply scoped batch approval/rejection across segments."""
        scene = self._require_scene(scene_token_or_name)
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"))
        preview = bool(payload.get("preview", True))
        action = str(payload.get("action") or "approve").strip().lower()
        if action not in ("approve", "reject"):
            raise BadRequestError("invalid_batch_action", f"action must be 'approve' or 'reject', got {action!r}")

        if not preview:
            self._require_editable(scene)
            self._check_revision(scene, payload.get("base_revision"))

        seg_report = self.get_scene_segments(scene.scene_token)
        all_segments = seg_report["segments"]

        segment_ids_filter = (
            {str(s) for s in payload["segment_ids"]}
            if payload.get("segment_ids") is not None
            else None
        )
        class_names_filter = (
            {str(c).strip().lower() for c in payload["class_names"] if str(c).strip()}
            if payload.get("class_names") is not None
            else None
        )
        track_ids_filter = (
            {str(t).strip() for t in payload["track_ids"] if str(t).strip()}
            if payload.get("track_ids") is not None
            else None
        )
        max_risk = (
            float(payload["max_risk_score"])
            if payload.get("max_risk_score") is not None and _is_finite(payload["max_risk_score"])
            else None
        )
        min_pass_prob = (
            float(payload["min_pass_prob"])
            if payload.get("min_pass_prob") is not None and _is_finite(payload["min_pass_prob"])
            else None
        )
        frame_range_raw = payload.get("frame_range")
        frame_lo: int | None = None
        frame_hi: int | None = None
        if frame_range_raw is not None:
            if not isinstance(frame_range_raw, (list, tuple)) or len(frame_range_raw) != 2:
                raise BadRequestError("invalid_frame_range", "frame_range must be [start_frame, end_frame]")
            frame_lo, frame_hi = int(frame_range_raw[0]), int(frame_range_raw[1])
            if frame_hi < frame_lo:
                raise BadRequestError("invalid_frame_range", "frame_range end < start")

        include_needs_cat = bool(payload.get("include_needs_categorization", action == "reject"))

        matched_segments: list[dict[str, Any]] = []
        for seg in all_segments:
            if segment_ids_filter is not None and seg["segment_id"] not in segment_ids_filter:
                continue
            if track_ids_filter is not None and seg["track_id"] not in track_ids_filter:
                continue
            if class_names_filter is not None:
                if (
                    seg["native_category"].lower() not in class_names_filter
                    and seg["project_class"].lower() not in class_names_filter
                ):
                    continue
            if max_risk is not None and float(seg["risk_score"]) > max_risk:
                continue
            if min_pass_prob is not None:
                ep = seg.get("est_pass_prob_095")
                if ep is None or float(ep) < min_pass_prob:
                    continue
            if frame_lo is not None and frame_hi is not None:
                if int(seg["end_frame"]) < frame_lo or int(seg["start_frame"]) > frame_hi:
                    continue
            matched_segments.append(seg)

        all_boxes = self.store.list_boxes(scene.scene_token)
        boxes_by_track: dict[str, list[BoxRecord]] = {}
        for b in all_boxes:
            boxes_by_track.setdefault(b.track_id, []).append(b)

        target_boxes_map: dict[tuple[str, int], BoxRecord] = {}
        preserved_kf_keys: set[tuple[str, int]] = set()
        skipped_nc_keys: set[tuple[str, int]] = set()

        for seg in matched_segments:
            tid = seg["track_id"]
            sf, ef = int(seg["start_frame"]), int(seg["end_frame"])
            for b in boxes_by_track.get(tid, ()):
                if not (sf <= b.frame_index <= ef):
                    continue
                if frame_lo is not None and frame_hi is not None:
                    if not (frame_lo <= b.frame_index <= frame_hi):
                        continue
                key = (b.track_id, b.frame_index)
                if b.source == "keyframe":
                    preserved_kf_keys.add(key)
                    continue
                if action == "approve" and b.needs_categorization and not include_needs_cat:
                    skipped_nc_keys.add(key)
                    continue
                if action == "approve" and b.review_state == "reviewed_accepted":
                    continue
                target_boxes_map[key] = b

        target_boxes = sorted(target_boxes_map.values(), key=lambda b: (b.track_id, b.frame_index))
        affected_track_ids = sorted({b.track_id for b in target_boxes})
        affected_frames = sorted({b.frame_index for b in target_boxes})
        matched_segment_ids = [s["segment_id"] for s in matched_segments]

        result: dict[str, Any] = {
            "preview": preview,
            "action": action,
            "scene_token": scene.scene_token,
            "revision": scene.revision,
            "status": scene.status,
            "matched_segment_ids": matched_segment_ids,
            "affected_track_ids": affected_track_ids,
            "affected_box_count": len(target_boxes),
            "affected_frames": affected_frames,
            "preserved_keyframe_count": len(preserved_kf_keys),
            "skipped_needs_categorization_count": len(skipped_nc_keys),
            "segments": matched_segments,
            "undo_available": self.store.count_undo(scene.scene_token) > 0,
        }

        if preview or not target_boxes:
            return result

        new_rev = scene.revision + 1
        before_snap = [b for b in all_boxes if b.track_id in set(affected_track_ids)]
        self.store.push_undo(
            scene_token=scene.scene_token,
            revision_before=scene.revision,
            revision_after=new_rev,
            action=f"batch_review_{action}",
            track_ids=affected_track_ids,
            boxes_before=before_snap,
        )

        if action == "approve":
            for b in target_boxes:
                attrs = dict(b.attributes)
                attrs["review_state"] = "reviewed_accepted"
                attrs["granularity"] = b.granularity
                attrs["needs_categorization"] = b.needs_categorization
                attrs["visibility"] = b.visibility
                prov = dict(b.provenance)
                prov["source_kind"] = "accepted_segment"
                prov["review_state"] = "reviewed_accepted"
                prov["reviewed_by"] = actor
                attrs["provenance"] = prov
                self.store.upsert_box(
                    scene_token=b.scene_token,
                    sample_token=b.sample_token,
                    frame_index=b.frame_index,
                    timestamp_us=b.timestamp_us,
                    track_id=b.track_id,
                    class_name=b.class_name,
                    nuscenes_category=b.nuscenes_category,
                    source=b.source,
                    method_used=b.method_used,
                    center_xyz=b.center_xyz,
                    size_wlh=b.size_wlh,
                    rotation_wxyz=b.rotation_wxyz,
                    score=b.score,
                    attributes=attrs,
                    source_anchors=b.source_anchors,
                    updated_by=actor,
                )
        else:
            for b in target_boxes:
                self.store.delete_box(scene.scene_token, b.frame_index, b.track_id)

        # Strictly preserve workflow status on batch review!
        updated = self.store.update_scene_fields(scene.scene_token, revision=new_rev)
        self.store.append_event(
            scene_token=scene.scene_token,
            revision=new_rev,
            role=role,
            actor=actor,
            action=f"batch_review_{action}",
            summary=(
                f"Batch {action} on {len(target_boxes)} draft box(es) across "
                f"{len(affected_track_ids)} track(s)"
            ),
            payload={
                "action": action,
                "matched_segment_ids": matched_segment_ids,
                "affected_track_ids": affected_track_ids,
                "affected_box_count": len(target_boxes),
                "affected_frames": affected_frames,
            },
        )
        result["revision"] = new_rev
        result["status"] = updated.status
        result["undo_available"] = self.store.count_undo(scene.scene_token) > 0
        return result

    # ---- Box & Track Mutations ----

    def _parse_box_geometry(
        self,
        payload: dict[str, Any],
        frame: StoredFrame,
        *,
        default_size: Vec3,
    ) -> tuple[Vec3, Vec3, QuatWXYZ]:
        coord_frame = str(payload.get("frame") or "lidar").strip().lower()
        if coord_frame not in ("lidar", "global"):
            raise BadRequestError("invalid_coordinate_frame", f"Unsupported frame: {coord_frame!r}")

        center = payload.get("center_xyz")
        if not isinstance(center, (list, tuple)) or len(center) != 3 or not all(_is_finite(v) for v in center):
            raise BadRequestError("invalid_center_xyz", f"center_xyz must be 3 finite floats, got {center!r}")
        c_xyz: Vec3 = (float(center[0]), float(center[1]), float(center[2]))

        size_raw = payload.get("size_wlh")
        if size_raw is None:
            s_wlh = default_size
        else:
            if not isinstance(size_raw, (list, tuple)) or len(size_raw) != 3 or not all(_is_finite(v) for v in size_raw):
                raise BadRequestError("invalid_size_wlh", f"size_wlh must be 3 finite floats, got {size_raw!r}")
            s_wlh = (float(size_raw[0]), float(size_raw[1]), float(size_raw[2]))
            if any(v < MIN_DIM_M or v > MAX_DIM_M for v in s_wlh):
                raise BadRequestError(
                    "invalid_size_bounds",
                    f"Each box dimension must be in [{MIN_DIM_M}, {MAX_DIM_M}] m, got {s_wlh}",
                )

        if payload.get("rotation_wxyz") is not None:
            rot_raw = payload["rotation_wxyz"]
            if not isinstance(rot_raw, (list, tuple)) or len(rot_raw) != 4 or not all(_is_finite(v) for v in rot_raw):
                raise BadRequestError("invalid_rotation", f"Invalid rotation_wxyz: {rot_raw!r}")
            try:
                q_in = quat_normalize((float(rot_raw[0]), float(rot_raw[1]), float(rot_raw[2]), float(rot_raw[3])))
            except Exception as exc:
                raise BadRequestError("invalid_rotation", str(exc)) from exc
        elif payload.get("yaw_deg") is not None:
            if not _is_finite(payload["yaw_deg"]):
                raise BadRequestError("invalid_yaw", f"Invalid yaw_deg: {payload['yaw_deg']!r}")
            q_in = quat_from_yaw(math.radians(float(payload["yaw_deg"])))
        elif payload.get("yaw_rad") is not None:
            if not _is_finite(payload["yaw_rad"]):
                raise BadRequestError("invalid_yaw", f"Invalid yaw_rad: {payload['yaw_rad']!r}")
            q_in = quat_from_yaw(float(payload["yaw_rad"]))
        else:
            raise BadRequestError("missing_orientation", "Provide rotation_wxyz, yaw_deg, or yaw_rad")

        if coord_frame == "lidar":
            c_g, q_g = box_lidar_to_global(c_xyz, q_in, frame.lidar_calib, frame.lidar_ego_pose)
            return c_g, s_wlh, q_g
        return c_xyz, s_wlh, q_in

    def upsert_box(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self.store.tx():
            return self._upsert_box(scene_token_or_name, payload)

    def _upsert_box(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        self._require_editable(scene)
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"))
        self._check_revision(scene, payload.get("base_revision"))

        fidx = payload.get("frame_index")
        frame = self._require_frame(scene.scene_token, fidx)

        raw_cat = payload.get("nuscenes_category") or payload.get("category_name") or payload.get("class_name")
        track_id_raw = str(payload.get("track_id") or "").strip()

        existing_track_boxes: list[BoxRecord] = (
            self.store.list_track_boxes(scene.scene_token, track_id_raw) if track_id_raw else []
        )

        if raw_cat is not None:
            raw_cat_s = str(raw_cat).strip()
            if not raw_cat_s:
                raise BadRequestError("invalid_class_name", "Category/class_name must be non-empty")
            try:
                cat_rec = resolve_category_lossless(raw_cat_s, confirmed_fine=True)
            except ValueError as exc:
                raise BadRequestError("invalid_class_name", str(exc)) from exc
            class_name = cat_rec.project_class
            nuscenes_cat = cat_rec.native_category
            granularity = cat_rec.granularity
            needs_cat = cat_rec.needs_categorization
            parent_coarse = cat_rec.parent_coarse_label
        elif existing_track_boxes:
            lead = existing_track_boxes[0]
            class_name = lead.class_name
            nuscenes_cat = lead.nuscenes_category
            granularity = lead.granularity
            needs_cat = lead.needs_categorization
            parent_coarse = lead.attributes.get("parent_coarse_label")
        else:
            cat_rec = resolve_category_lossless("vehicle.car", confirmed_fine=True)
            class_name = cat_rec.project_class
            nuscenes_cat = cat_rec.native_category
            granularity = cat_rec.granularity
            needs_cat = cat_rec.needs_categorization
            parent_coarse = cat_rec.parent_coarse_label

        track_id = track_id_raw or self._allocate_track_id(scene.scene_token, class_name)
        if track_id_raw and not existing_track_boxes and track_id in self.store.assigned_track_ids(scene.scene_token):
            raise ConflictError("retired_track", "ID đã dùng cho vật thể đã xóa. Hãy tạo vật thể mới.")
        if any(a.contains(frame.frame_index) for a in self.store.list_absence_intervals(
            scene.scene_token, track_id=track_id
        )):
            raise ConflictError("track_outside", "Khung nằm ngoài phạm vi. Mở lại track trước khi đặt mốc.")
        if not track_id_raw:
            existing_track_boxes = []

        spec = _safe_class_spec(nuscenes_cat or class_name)
        existing_here = next((b for b in existing_track_boxes if b.frame_index == frame.frame_index), None)
        default_size = (
            existing_here.size_wlh
            if existing_here is not None
            else (existing_track_boxes[0].size_wlh if existing_track_boxes else spec.default_size_wlh)
        )

        c_global, s_wlh, q_global = self._parse_box_geometry(payload, frame, default_size=default_size)

        attrs = dict(existing_here.attributes if existing_here else {})
        if isinstance(payload.get("attributes"), dict):
            attrs.update(payload["attributes"])
        attrs["auto_extrapolate"] = payload.get("auto_extrapolate", True) is not False

        # Normalize visibility & legacy occlusion cleanly
        raw_vis = payload.get("visibility") or attrs.get("visibility")
        if raw_vis is not None:
            vis_s = str(raw_vis).strip().lower()
            if vis_s not in VISIBILITY_STATES:
                raise BadRequestError("invalid_visibility", f"Unsupported visibility: {raw_vis!r}")
            attrs["visibility"] = vis_s
            attrs["occlusion"] = _VISIBILITY_TO_OCCLUSION.get(vis_s, "none")
        elif "occlusion" in attrs:
            occ = str(attrs["occlusion"]).strip().lower()
            attrs["visibility"] = _OCCLUSION_TO_VISIBILITY.get(occ, "full")
        else:
            attrs["visibility"] = "full"
            attrs.setdefault("occlusion", "none")

        attrs["granularity"] = granularity
        attrs["needs_categorization"] = needs_cat
        if parent_coarse is not None:
            attrs["parent_coarse_label"] = parent_coarse
        else:
            attrs.pop("parent_coarse_label", None)
        review_state = "needs_categorization" if needs_cat else "confirmed"
        attrs["review_state"] = review_state
        det_tid = attrs.get("detector_track_id") or (existing_here.detector_track_id if existing_here else None)
        if det_tid:
            attrs["detector_track_id"] = str(det_tid)
        attrs["qc_revision"] = scene.revision + 1
        attrs["human_edited"] = actor != "demo-reference"
        attrs["provenance"] = {
            "source_kind": "confirmed_anchor",
            "review_state": review_state,
            "detector_track_id": str(det_tid) if det_tid else None,
            "taxonomy_version": TAXONOMY_VERSION,
            "method_requested": "manual",
            "method_used": "manual",
            "anchor_frame_indices": [frame.frame_index],
            "anchor_timestamps_us": [frame.timestamp_us],
        }

        new_rev = scene.revision + 1
        self.store.push_undo(
            scene_token=scene.scene_token,
            revision_before=scene.revision,
            revision_after=new_rev,
            action="upsert_box",
            track_ids=[track_id],
            boxes_before=existing_track_boxes,
        )

        saved = self.store.upsert_box(
            scene_token=scene.scene_token,
            sample_token=frame.sample_token,
            frame_index=frame.frame_index,
            timestamp_us=frame.timestamp_us,
            track_id=track_id,
            class_name=class_name,
            nuscenes_category=nuscenes_cat,
            source="keyframe",
            method_used="manual",
            center_xyz=c_global,
            size_wlh=s_wlh,
            rotation_wxyz=q_global,
            score=None,
            attributes=attrs,
            source_anchors=(frame.frame_index,),
            updated_by=actor,
        )

        # Keep track class & native category consistent if user changed class on a keyframe
        for tb in existing_track_boxes:
            if tb.frame_index != frame.frame_index and (
                tb.class_name != class_name or tb.nuscenes_category != nuscenes_cat
            ):
                tb_attrs = dict(tb.attributes)
                tb_attrs["granularity"] = granularity
                tb_attrs["needs_categorization"] = needs_cat
                if not needs_cat and tb_attrs.get("review_state") == "needs_categorization":
                    tb_attrs["review_state"] = "confirmed" if tb.source == "keyframe" else "unreviewed_draft"
                self.store.upsert_box(
                    scene_token=tb.scene_token,
                    sample_token=tb.sample_token,
                    frame_index=tb.frame_index,
                    timestamp_us=tb.timestamp_us,
                    track_id=tb.track_id,
                    class_name=class_name,
                    nuscenes_category=nuscenes_cat,
                    source=tb.source,
                    method_used=tb.method_used,
                    center_xyz=tb.center_xyz,
                    size_wlh=tb.size_wlh,
                    rotation_wxyz=tb.rotation_wxyz,
                    score=tb.score,
                    attributes=tb_attrs,
                    source_anchors=tb.source_anchors,
                    updated_by=actor,
                )

        frames = self.store.list_frames(scene.scene_token)
        changed_frames = self._sync_track_predictions(
            scene, frames, track_id, actor, edited_frame_index=frame.frame_index
        )
        if frame.frame_index not in changed_frames:
            changed_frames.append(frame.frame_index)
            changed_frames.sort()

        scene_updates = {"revision": new_rev, **self._auto_claim_if_needed(scene, actor)}
        updated_scene = self.store.update_scene_fields(scene.scene_token, **scene_updates)
        self.store.append_event(
            scene_token=scene.scene_token,
            revision=new_rev,
            role=role,
            actor=actor,
            action="upsert_keyframe",
            frame_index=frame.frame_index,
            track_id=track_id,
            summary=f"Keyframe {track_id} ({nuscenes_cat}) at F{frame.frame_index}",
            payload={"changed_frames": changed_frames, "nuscenes_category": nuscenes_cat},
        )
        return {
            "revision": new_rev,
            "status": updated_scene.status,
            "box": self._serialize_box_for_frame(saved, frame),
            "changed_frames": changed_frames,
            "undo_available": self.store.count_undo(scene.scene_token) > 0,
        }

    def delete_box(
        self, scene_token_or_name: str, frame_index: int, track_id: str, **options
    ) -> dict[str, Any]:
        with self.store.tx():
            return self._delete_box(scene_token_or_name, frame_index, track_id, **options)

    def _delete_box(
        self,
        scene_token_or_name: str,
        frame_index: int,
        track_id: str,
        *,
        base_revision: object,
        actor: object = "labeler",
        role: object = "labeler",
    ) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        self._require_editable(scene)
        actor_s, role_s = _validate_actor_role(actor, role)
        self._check_revision(scene, base_revision)
        frame = self._require_frame(scene.scene_token, frame_index)

        tboxes = self.store.list_track_boxes(scene.scene_token, track_id)
        target = next((b for b in tboxes if b.frame_index == frame.frame_index), None)
        if target is None:
            raise NotFoundError("box_not_found", f"Box {track_id} not found at F{frame_index}")
        self._guard_last_anchor(target, tboxes)

        new_rev = scene.revision + 1
        self.store.push_undo(
            scene_token=scene.scene_token,
            revision_before=scene.revision,
            revision_after=new_rev,
            action="delete_box",
            track_ids=[track_id],
            boxes_before=tboxes,
        )
        self.store.delete_box(scene.scene_token, frame.frame_index, track_id)

        frames = self.store.list_frames(scene.scene_token)
        changed_frames = self._sync_track_predictions(
            scene, frames, track_id, actor_s, edited_frame_index=frame.frame_index
        )
        if frame.frame_index not in changed_frames:
            changed_frames.append(frame.frame_index)
            changed_frames.sort()

        scene_updates = {"revision": new_rev, **self._auto_claim_if_needed(scene, actor_s)}
        updated_scene = self.store.update_scene_fields(scene.scene_token, **scene_updates)
        self.store.append_event(
            scene_token=scene.scene_token,
            revision=new_rev,
            role=role_s,
            actor=actor_s,
            action="delete_box",
            frame_index=frame.frame_index,
            track_id=track_id,
            summary=f"Deleted box {track_id} at F{frame.frame_index}",
            payload={"changed_frames": changed_frames},
        )
        return {
            "revision": new_rev,
            "status": updated_scene.status,
            "deleted": True,
            "changed_frames": changed_frames,
            "undo_available": self.store.count_undo(scene.scene_token) > 0,
        }

    @staticmethod
    def _guard_last_anchor(target, boxes):
        if target.source == "keyframe" and sum(b.source == "keyframe" for b in boxes) == 1:
            raise ConflictError("last_anchor", "Đây là mốc cuối. Chọn Xóa vật thể nếu muốn xóa cả track.")

    def apply_track_op(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self.store.tx():
            return self._apply_track_op(scene_token_or_name, payload)

    def _apply_track_op(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        self._require_editable(scene)
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"))
        self._check_revision(scene, payload.get("base_revision"))

        op = str(payload.get("op") or "").strip().lower()
        track_id = str(payload.get("track_id") or "").strip()
        frames = self.store.list_frames(scene.scene_token)
        frames_by_idx = {f.frame_index: f for f in frames}

        new_rev = scene.revision + 1
        changed_frames: list[int] = []
        affected_tracks: list[str] = []
        extra_response: dict[str, Any] = {}
        summary = ""

        if op == "accept_prelabels":
            scope = str(payload.get("scope") or "scene").strip().lower()
            if scope not in ("track", "frame", "scene"):
                raise BadRequestError("invalid_scope", f"scope must be track|frame|scene, got {scope!r}")
            stride = payload.get("keyframe_stride", 1)
            if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
                raise BadRequestError("invalid_keyframe_stride", f"Invalid keyframe_stride: {stride!r}")

            all_boxes = self.store.list_boxes(scene.scene_token)
            if scope == "track":
                if not track_id:
                    raise BadRequestError("missing_track_id", "track_id required for scope='track'")
                targets = [b for b in all_boxes if b.track_id == track_id and b.source == "prelabel"]
            elif scope == "frame":
                fidx = payload.get("frame_index")
                self._require_frame(scene.scene_token, fidx)
                targets = [b for b in all_boxes if b.frame_index == fidx and b.source == "prelabel"]
            else:
                targets = [b for b in all_boxes if b.source == "prelabel"]

            if not targets:
                return {
                    "revision": scene.revision,
                    "status": scene.status,
                    "op": op,
                    "promoted_count": 0,
                    "changed_frames": [],
                    "undo_available": self.store.count_undo(scene.scene_token) > 0,
                }

            affected_tracks = sorted({b.track_id for b in targets})
            before_snap = [b for b in all_boxes if b.track_id in set(affected_tracks)]
            self.store.push_undo(
                scene_token=scene.scene_token,
                revision_before=scene.revision,
                revision_after=new_rev,
                action=f"track_{op}",
                track_ids=affected_tracks,
                boxes_before=before_snap,
            )

            by_t: dict[str, list[BoxRecord]] = {}
            for b in targets:
                by_t.setdefault(b.track_id, []).append(b)

            promoted = 0
            for tid, tlist in by_t.items():
                tlist.sort(key=lambda b: b.frame_index)
                last_idx = len(tlist) - 1
                for i, b in enumerate(tlist):
                    if stride == 1 or i % stride == 0 or i == last_idx:
                        attrs = dict(b.attributes)
                        attrs["review_state"] = "needs_categorization" if b.needs_categorization else "confirmed"
                        self.store.upsert_box(
                            scene_token=b.scene_token,
                            sample_token=b.sample_token,
                            frame_index=b.frame_index,
                            timestamp_us=b.timestamp_us,
                            track_id=b.track_id,
                            class_name=b.class_name,
                            nuscenes_category=b.nuscenes_category,
                            source="keyframe",
                            method_used="accepted_prelabel",
                            center_xyz=b.center_xyz,
                            size_wlh=b.size_wlh,
                            rotation_wxyz=b.rotation_wxyz,
                            score=b.score,
                            attributes=attrs,
                            source_anchors=(b.frame_index,),
                            updated_by=actor,
                        )
                        promoted += 1
                        changed_frames.append(b.frame_index)
                if stride > 1:
                    changed_frames.extend(self._sync_track_predictions(scene, frames, tid, actor))

            extra_response["promoted_count"] = promoted
            summary = f"Accepted {promoted} pre-label(s) (scope={scope}, stride={stride})"

        elif op == "discover_intermediate":
            # Scan intermediate sensor frames using class-agnostic LiDAR proposals + multi-frame association
            req_frames = payload.get("frame_indices")
            if req_frames is not None:
                scan_frames = [self._require_frame(scene.scene_token, int(fi)) for fi in req_frames]
            else:
                scan_frames = list(frames)

            all_boxes = self.store.list_boxes(scene.scene_token)
            boxes_by_frame: dict[int, list[BoxRecord]] = {}
            for b in all_boxes:
                boxes_by_frame.setdefault(b.frame_index, []).append(b)

            root = Path(scene.dataroot) if scene.dataroot else None
            proposals_by_frame: dict[int, list[CanonicalBoxState]] = {}
            frame_diagnostics: dict[int, dict[str, Any]] = {}
            missing_sensor_frames: list[int] = []

            gen_fn = None
            try:
                from n1_02b import detection_ingest  # type: ignore[attr-defined]

                gen_fn = getattr(detection_ingest, "generate_class_agnostic_lidar_proposals", None)
            except ImportError:
                gen_fn = None

            ground_z_offset = float(payload.get("ground_z_offset", -1.55))
            voxel_m = float(payload.get("voxel_m", 0.55))
            min_points = int(payload.get("min_points", 8))
            max_proposals = int(payload.get("max_proposals", 40))

            for fr in scan_frames:
                pcd_path = (root / fr.lidar_filename) if (root and fr.lidar_filename) else None
                if pcd_path is None or not pcd_path.is_file():
                    missing_sensor_frames.append(fr.frame_index)
                    continue
                existing_here = boxes_by_frame.get(fr.frame_index, [])
                if callable(gen_fn):
                    existing_canon = [_box_to_canonical(b) for b in existing_here]
                    res = gen_fn(
                        fr,
                        pcd_path,
                        existing_boxes=existing_canon,
                        ground_z_offset=ground_z_offset,
                        voxel_m=voxel_m,
                        min_points=min_points,
                        max_proposals=max_proposals,
                    )
                else:
                    res = _fallback_cluster_lidar_proposals(
                        fr,
                        pcd_path,
                        existing_here,
                        ground_z_offset=ground_z_offset,
                        voxel_m=voxel_m,
                        min_points=min_points,
                        max_proposals=max_proposals,
                    )
                props = list(res.get("proposals") or [])
                if props:
                    proposals_by_frame[fr.frame_index] = props
                frame_diagnostics[fr.frame_index] = dict(res.get("diagnostics") or {})

            # Associate discovered proposals across frames using WP2 track_lifecycle when available
            associated_boxes: list[CanonicalBoxState] = []
            assoc_events: dict[str, Any] = {}
            if proposals_by_frame:
                assoc_fn = None
                try:
                    from n1_02b import track_lifecycle  # type: ignore[attr-defined]

                    assoc_fn = getattr(track_lifecycle, "associate_proposals_across_frames", None)
                except ImportError:
                    assoc_fn = None

                if callable(assoc_fn):
                    existing_canon_all = [_box_to_canonical(b) for b in all_boxes]
                    sensor_map = {f.frame_index: self._frame_sensor_available(scene, f) for f in frames}
                    anchor_frames_set = sorted({b.frame_index for b in all_boxes if b.source == "keyframe"})
                    assoc_res = assoc_fn(
                        frames,
                        proposals_by_frame,
                        existing_tracks=existing_canon_all,
                        absence_intervals=[ab.to_contract() for ab in self.store.list_absence_intervals(scene.scene_token)],
                        sensor_available_by_frame=sensor_map,
                        anchor_frame_indices=anchor_frames_set or None,
                    )
                    assoc_events = {
                        k: v
                        for k, v in assoc_res.items()
                        if k not in ("all_boxes", "boxes", "tracks", "boxes_by_frame", "associated_boxes")
                    }
                    # Extract newly proposed/associated boxes that don't collide with existing track_ids
                    existing_keys = {(b.frame_index, b.track_id) for b in all_boxes}
                    cand_boxes = (
                        assoc_res.get("all_boxes")
                        or assoc_res.get("associated_boxes")
                        or assoc_res.get("boxes")
                        or [p for plist in proposals_by_frame.values() for p in plist]
                    )
                    for cb in cand_boxes:
                        if isinstance(cb, CanonicalBoxState) and (cb.frame_index, cb.track_id) not in existing_keys:
                            if cb.category.granularity == "class_agnostic" or cb.provenance.source_kind == "lidar_proposal":
                                associated_boxes.append(cb)
                else:
                    # Simple greedy nearest-neighbor temporal chaining fallback for discovered clusters
                    active_chains: list[tuple[str, CanonicalBoxState]] = []
                    chain_counter = 1
                    existing_tids = {b.track_id for b in all_boxes}
                    for fidx in sorted(proposals_by_frame):
                        new_active: list[tuple[str, CanonicalBoxState]] = []
                        used_chains: set[int] = set()
                        for prop in proposals_by_frame[fidx]:
                            best_ci = -1
                            best_dist = 3.5
                            for ci, (cid, prev_b) in enumerate(active_chains):
                                if ci in used_chains:
                                    continue
                                if fidx - prev_b.frame_index > 2:
                                    continue
                                d = math.hypot(
                                    prop.center_xyz[0] - prev_b.center_xyz[0],
                                    prop.center_xyz[1] - prev_b.center_xyz[1],
                                )
                                if d < best_dist:
                                    best_dist = d
                                    best_ci = ci
                            if best_ci >= 0:
                                cid = active_chains[best_ci][0]
                                used_chains.add(best_ci)
                            else:
                                while f"proposal-{chain_counter:03d}" in existing_tids:
                                    chain_counter += 1
                                cid = f"proposal-{chain_counter:03d}"
                                existing_tids.add(cid)
                                chain_counter += 1
                            linked = CanonicalBoxState(
                                scene_token=prop.scene_token,
                                sample_token=prop.sample_token,
                                frame_index=prop.frame_index,
                                timestamp_us=prop.timestamp_us,
                                track_id=cid,
                                category=prop.category,
                                center_xyz=prop.center_xyz,
                                size_wlh=prop.size_wlh,
                                rotation_wxyz=prop.rotation_wxyz,
                                confirmed_anchor=False,
                                score=prop.score,
                                visibility=prop.visibility,
                                provenance=prop.provenance,
                                uncertainty=prop.uncertainty,
                                attributes=dict(prop.attributes),
                            )
                            associated_boxes.append(linked)
                            new_active.append((cid, linked))
                        for ci, item in enumerate(active_chains):
                            if ci not in used_chains and fidx - item[1].frame_index <= 2:
                                new_active.append(item)
                        active_chains = new_active

            if not associated_boxes:
                return {
                    "revision": scene.revision,
                    "status": scene.status,
                    "op": op,
                    "discovered_tracks": [],
                    "discovered_boxes": 0,
                    "missing_sensor_frames": missing_sensor_frames,
                    "diagnostics": frame_diagnostics,
                    "changed_frames": [],
                    "undo_available": self.store.count_undo(scene.scene_token) > 0,
                }

            affected_tracks = sorted({cb.track_id for cb in associated_boxes})
            self.store.push_undo(
                scene_token=scene.scene_token,
                revision_before=scene.revision,
                revision_after=new_rev,
                action="track_discover_intermediate",
                track_ids=affected_tracks,
                boxes_before=[],
            )
            for cb in associated_boxes:
                attrs = dict(cb.attributes)
                attrs["granularity"] = cb.category.granularity
                attrs["needs_categorization"] = True
                attrs["review_state"] = "needs_categorization"
                attrs["visibility"] = cb.visibility
                attrs["provenance"] = cb.provenance.to_dict()
                attrs["uncertainty"] = cb.uncertainty.to_dict()
                self.store.upsert_box(
                    scene_token=cb.scene_token,
                    sample_token=cb.sample_token,
                    frame_index=cb.frame_index,
                    timestamp_us=cb.timestamp_us,
                    track_id=cb.track_id,
                    class_name=cb.category.project_class,
                    nuscenes_category=cb.category.native_category,
                    source="prelabel",
                    method_used=cb.provenance.method_used or "lidar_proposal",
                    center_xyz=cb.center_xyz,
                    size_wlh=cb.size_wlh,
                    rotation_wxyz=cb.rotation_wxyz,
                    score=cb.score,
                    attributes=attrs,
                    source_anchors=(),
                    updated_by=actor,
                )
                changed_frames.append(cb.frame_index)

            extra_response.update(
                {
                    "discovered_tracks": affected_tracks,
                    "discovered_boxes": len(associated_boxes),
                    "missing_sensor_frames": missing_sensor_frames,
                    "diagnostics": frame_diagnostics,
                    "association_events": assoc_events,
                }
            )
            summary = (
                f"Discovered {len(associated_boxes)} intermediate LiDAR proposal(s) "
                f"across {len(affected_tracks)} track(s)"
            )

        else:
            if not track_id:
                raise BadRequestError("missing_track_id", "track_id is required")
            tboxes = self.store.list_track_boxes(scene.scene_token, track_id)
            if not tboxes and op != "clear_absence":
                raise NotFoundError("track_not_found", f"Track {track_id!r} not found")
            affected_tracks = [track_id]
            track_absences = self.store.list_absence_intervals(scene.scene_token, track_id=track_id)

            if op == "confirm_keyframe":
                fidx = payload.get("frame_index")
                self._require_frame(scene.scene_token, fidx)
                if any(a.contains(fidx) for a in track_absences):
                    raise ConflictError("track_outside", "Mở lại track trước khi đặt mốc ngoài phạm vi.")
                target = next((b for b in tboxes if b.frame_index == fidx), None)
                if target is None:
                    raise NotFoundError("box_not_found", f"Box {track_id} not found at F{fidx}")
                raw_cat = payload.get("nuscenes_category") or payload.get("category_name") or payload.get("class_name")
                if raw_cat and str(raw_cat).strip():
                    try:
                        cat_rec = resolve_category_lossless(str(raw_cat).strip(), confirmed_fine=True)
                    except ValueError as exc:
                        raise BadRequestError("invalid_class_name", str(exc)) from exc
                    cls_name = cat_rec.project_class
                    nus_cat = cat_rec.native_category
                    granularity = cat_rec.granularity
                    needs_cat = cat_rec.needs_categorization
                    parent_coarse = cat_rec.parent_coarse_label
                else:
                    # Confirm exact category without promoting ambiguous coarse labels
                    cat_rec = resolve_category_lossless(
                        target.nuscenes_category or target.class_name,
                        confirmed_fine=(target.nuscenes_category not in ("pedestrian", "bus", "proposal.class_agnostic")),
                    )
                    cls_name = cat_rec.project_class
                    nus_cat = cat_rec.native_category
                    granularity = cat_rec.granularity
                    needs_cat = cat_rec.needs_categorization
                    parent_coarse = cat_rec.parent_coarse_label

                attrs = dict(target.attributes)
                attrs["auto_extrapolate"] = payload.get("auto_extrapolate", True) is not False
                attrs["granularity"] = granularity
                attrs["needs_categorization"] = needs_cat
                if parent_coarse is not None:
                    attrs["parent_coarse_label"] = parent_coarse
                review_state = "needs_categorization" if needs_cat else "confirmed"
                attrs["review_state"] = review_state
                attrs["visibility"] = target.visibility
                attrs["qc_revision"] = new_rev
                attrs["human_edited"] = True
                if target.detector_track_id:
                    attrs["detector_track_id"] = target.detector_track_id
                attrs["provenance"] = {
                    "source_kind": "confirmed_anchor",
                    "review_state": review_state,
                    "detector_track_id": target.detector_track_id,
                    "taxonomy_version": TAXONOMY_VERSION,
                    "method_requested": "manual",
                    "method_used": "manual",
                    "anchor_frame_indices": [fidx],
                    "anchor_timestamps_us": [target.timestamp_us],
                }
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action="track_confirm_keyframe",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                )
                saved = self.store.upsert_box(
                    scene_token=target.scene_token,
                    sample_token=target.sample_token,
                    frame_index=target.frame_index,
                    timestamp_us=target.timestamp_us,
                    track_id=track_id,
                    class_name=cls_name,
                    nuscenes_category=nus_cat,
                    source="keyframe",
                    method_used="manual",
                    center_xyz=target.center_xyz,
                    size_wlh=target.size_wlh,
                    rotation_wxyz=target.rotation_wxyz,
                    score=None,
                    attributes=attrs,
                    source_anchors=(fidx,),
                    updated_by=actor,
                )
                changed_frames.append(fidx)
                changed_frames.extend(
                    self._sync_track_predictions(scene, frames, track_id, actor, edited_frame_index=fidx)
                )
                extra_response["box"] = self._serialize_box_for_frame(saved, frames_by_idx[fidx])
                summary = f"Confirmed keyframe {track_id} ({nus_cat}) at F{fidx}"

            elif op == "propagate":
                fidx = payload.get("frame_index")
                self._require_frame(scene.scene_token, fidx)
                direction = str(payload.get("direction") or "forward").strip().lower()
                steps = payload.get("steps", 2)
                anchors = [b for b in tboxes if b.source == "keyframe" and b.review_state == "confirmed"]
                if len(anchors) < 2 or fidx != anchors[-1].frame_index or direction != "forward":
                    raise BadRequestError("unbounded_source", "Chỉ ngoại suy từ mốc cuối khi cùng track có ít nhất hai mốc.")
                if type(steps) is not int or steps < 1 or steps > anchors[-1].frame_index - anchors[-2].frame_index:
                    raise BadRequestError("unbounded_steps", "Số bước vượt khoảng cách giữa hai mốc cuối.")
                occupied = {box.frame_index for box in tboxes}
                specs = [spec for spec in compute_bounded_extrapolation(
                    frames, tboxes, track_absences, end_frame=fidx + steps
                ) if spec.frame_index not in occupied]
                if not specs:
                    raise ConflictError("no_targets", "Đã đủ dự đoán trong phạm vi của hai mốc cuối.")

                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action=f"track_{op}",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                )
                for spec in specs:
                    self.store.upsert_box(
                        scene_token=spec.scene_token,
                        sample_token=spec.sample_token,
                        frame_index=spec.frame_index,
                        timestamp_us=spec.timestamp_us,
                        track_id=spec.track_id,
                        class_name=spec.class_name,
                        nuscenes_category=spec.nuscenes_category,
                        source=spec.source,
                        method_used=spec.method_used,
                        center_xyz=spec.center_xyz,
                        size_wlh=spec.size_wlh,
                        rotation_wxyz=spec.rotation_wxyz,
                        score=spec.score,
                        attributes=dict(spec.attributes, qc_revision=scene.revision + 1),
                        source_anchors=spec.source_anchors,
                        updated_by=actor,
                    )
                    changed_frames.append(spec.frame_index)
                summary = f"Propagated {track_id} {direction} {steps} frame(s) from F{fidx} ({len(specs)} created)"

            elif op == "interpolate":
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action=f"track_{op}",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                )
                to_upsert, to_delete = compute_track_interpolation(
                    frames,
                    tboxes,
                    curve_mode=scene.curve_mode,
                    overwrite_prelabels=True,
                    absence_intervals=track_absences,
                )
                if to_delete:
                    self.store.delete_track_boxes(
                        scene.scene_token, track_id, frame_indices=to_delete, source_filter="interpolated"
                    )
                    changed_frames.extend(to_delete)
                for spec in to_upsert:
                    self.store.upsert_box(
                        scene_token=spec.scene_token,
                        sample_token=spec.sample_token,
                        frame_index=spec.frame_index,
                        timestamp_us=spec.timestamp_us,
                        track_id=spec.track_id,
                        class_name=spec.class_name,
                        nuscenes_category=spec.nuscenes_category,
                        source=spec.source,
                        method_used=spec.method_used,
                        center_xyz=spec.center_xyz,
                        size_wlh=spec.size_wlh,
                        rotation_wxyz=spec.rotation_wxyz,
                        score=spec.score,
                        attributes=dict(spec.attributes, qc_revision=scene.revision + 1),
                        source_anchors=spec.source_anchors,
                        updated_by=actor,
                    )
                    changed_frames.append(spec.frame_index)
                summary = f"Interpolated {track_id} ({len(to_upsert)} frames updated)"

            elif op == "accept_segment":
                sf = int(payload["start_frame"]) if payload.get("start_frame") is not None else tboxes[0].frame_index
                ef = int(payload["end_frame"]) if payload.get("end_frame") is not None else tboxes[-1].frame_index
                if ef < sf:
                    raise BadRequestError("invalid_frame_range", f"end_frame {ef} < start_frame {sf}")
                targets = [
                    b for b in tboxes
                    if sf <= b.frame_index <= ef and b.source != "keyframe" and not b.needs_categorization
                ]
                if not targets:
                    return {
                        "revision": scene.revision,
                        "status": scene.status,
                        "op": op,
                        "accepted_count": 0,
                        "affected_tracks": [track_id],
                        "changed_frames": [],
                        "undo_available": self.store.count_undo(scene.scene_token) > 0,
                    }
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action="track_accept_segment",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                )
                for b in targets:
                    attrs = dict(b.attributes)
                    attrs["review_state"] = "reviewed_accepted"
                    attrs["granularity"] = b.granularity
                    attrs["needs_categorization"] = b.needs_categorization
                    attrs["visibility"] = b.visibility
                    prov = dict(b.provenance)
                    prov["source_kind"] = "accepted_segment"
                    prov["review_state"] = "reviewed_accepted"
                    prov["reviewed_by"] = actor
                    attrs["provenance"] = prov
                    self.store.upsert_box(
                        scene_token=b.scene_token,
                        sample_token=b.sample_token,
                        frame_index=b.frame_index,
                        timestamp_us=b.timestamp_us,
                        track_id=b.track_id,
                        class_name=b.class_name,
                        nuscenes_category=b.nuscenes_category,
                        source=b.source,
                        method_used=b.method_used,
                        center_xyz=b.center_xyz,
                        size_wlh=b.size_wlh,
                        rotation_wxyz=b.rotation_wxyz,
                        score=b.score,
                        attributes=attrs,
                        source_anchors=b.source_anchors,
                        updated_by=actor,
                    )
                    changed_frames.append(b.frame_index)
                extra_response["accepted_count"] = len(targets)
                summary = f"Accepted segment {track_id} F{sf}–F{ef} ({len(targets)} draft(s))"

            elif op == "reject_box":
                fidx = payload.get("frame_index")
                self._require_frame(scene.scene_token, fidx)
                target = next((b for b in tboxes if b.frame_index == fidx), None)
                if target is None:
                    raise NotFoundError("box_not_found", f"Box {track_id} not found at F{fidx}")
                self._guard_last_anchor(target, tboxes)
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action="track_reject_box",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                )
                self.store.delete_box(scene.scene_token, fidx, track_id)
                changed_frames.append(fidx)
                if target.source == "keyframe":
                    changed_frames.extend(
                        self._sync_track_predictions(scene, frames, track_id, actor, edited_frame_index=fidx)
                    )
                extra_response["rejected_count"] = 1
                summary = f"Rejected box {track_id} at F{fidx}"

            elif op == "reject_segment":
                sf = int(payload["start_frame"]) if payload.get("start_frame") is not None else tboxes[0].frame_index
                ef = int(payload["end_frame"]) if payload.get("end_frame") is not None else tboxes[-1].frame_index
                if ef < sf:
                    raise BadRequestError("invalid_frame_range", f"end_frame {ef} < start_frame {sf}")
                include_kfs = bool(payload.get("include_keyframes", False))
                to_reject = [
                    b for b in tboxes
                    if sf <= b.frame_index <= ef and (include_kfs or b.source != "keyframe")
                ]
                if not to_reject:
                    return {
                        "revision": scene.revision,
                        "status": scene.status,
                        "op": op,
                        "rejected_count": 0,
                        "affected_tracks": [track_id],
                        "changed_frames": [],
                        "undo_available": self.store.count_undo(scene.scene_token) > 0,
                    }
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action="track_reject_segment",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                )
                rej_frames = [b.frame_index for b in to_reject]
                self.store.delete_track_boxes(scene.scene_token, track_id, frame_indices=rej_frames)
                changed_frames.extend(rej_frames)
                if any(b.source == "keyframe" for b in to_reject):
                    changed_frames.extend(self._sync_track_predictions(scene, frames, track_id, actor))
                extra_response["rejected_count"] = len(to_reject)
                summary = f"Rejected segment {track_id} F{sf}–F{ef} ({len(to_reject)} box(es))"

            elif op == "mark_absence":
                sf = int(payload.get("start_frame", payload.get("frame_index", -1)))
                ef = int(payload.get("end_frame", sf))
                if sf not in frames_by_idx or ef not in frames_by_idx or ef < sf:
                    raise BadRequestError("invalid_absence_range", f"Invalid absence frame range [{sf}, {ef}]")
                reason = str(payload.get("reason") or "occluded").strip() or "occluded"
                note = str(payload.get("note") or "").strip()
                delete_drafts = bool(payload.get("delete_drafts", True))
                delete_all = bool(payload.get("delete_all", False))
                if any(sf <= b.frame_index <= ef and b.source == "keyframe" for b in tboxes):
                    raise ConflictError("anchor_conflict", "Khoảng vắng chứa mốc đã xác nhận. Hãy xử lý mốc trước.")
                if reason == "exited_scene" and (ef != frames[-1].frame_index or sf <= tboxes[0].frame_index):
                    raise BadRequestError("invalid_end", "Phạm vi kết thúc track không hợp lệ.")
                if reason == "exited_scene":
                    delete_drafts = True

                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action="track_mark_absence",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                    absences_before=track_absences,
                )
                ab_rec = self.store.upsert_absence_interval(
                    scene_token=scene.scene_token,
                    track_id=track_id,
                    start_frame=sf,
                    end_frame=ef,
                    reason=reason,
                    note=note,
                    created_by=actor,
                )
                if delete_all or delete_drafts:
                    to_del = [
                        b.frame_index
                        for b in tboxes
                        if sf <= b.frame_index <= ef and (delete_all or b.source != "keyframe")
                    ]
                    if to_del:
                        self.store.delete_track_boxes(scene.scene_token, track_id, frame_indices=to_del)
                        changed_frames.extend(to_del)
                changed_frames.extend(self._sync_track_predictions(scene, frames, track_id, actor))
                changed_frames.extend(range(sf, ef + 1))
                extra_response["absence_interval"] = ab_rec.to_dict()
                summary = f"Marked {track_id} absent F{sf}–F{ef} ({reason})"

            elif op == "clear_absence":
                sf = int(payload["start_frame"]) if payload.get("start_frame") is not None else None
                ef = int(payload["end_frame"]) if payload.get("end_frame") is not None else None
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action="track_clear_absence",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                    absences_before=track_absences,
                )
                cleared = self.store.delete_absence_intervals(
                    scene.scene_token, track_id, start_frame=sf, end_frame=ef
                )
                if tboxes:
                    changed_frames.extend(self._sync_track_predictions(scene, frames, track_id, actor))
                extra_response["cleared_count"] = cleared
                summary = f"Cleared {cleared} absence interval(s) on {track_id}"

            elif op == "resolve_reid":
                reid_action = str(payload.get("action") or "").strip().lower()
                other_id = str(payload.get("target_track_id") or "").strip()
                if reid_action not in ("merge", "keep_separate"):
                    raise BadRequestError("invalid_reid_action", f"action must be merge|keep_separate, got {reid_action!r}")
                if not other_id or other_id == track_id:
                    raise BadRequestError("invalid_target_track_id", "Provide a distinct target_track_id")
                other_boxes = self.store.list_track_boxes(scene.scene_token, other_id)
                if not other_boxes:
                    raise NotFoundError("track_not_found", f"Target track {other_id!r} not found")
                affected_tracks = [track_id, other_id]
                other_abs = self.store.list_absence_intervals(scene.scene_token, track_id=other_id)

                if reid_action == "merge":
                    frames_a = {b.frame_index for b in tboxes}
                    frames_b = {b.frame_index for b in other_boxes}
                    conflicts = sorted(frames_a & frames_b)
                    if conflicts:
                        raise ConflictError(
                            "merge_frame_collision",
                            f"Tracks {track_id} and {other_id} both occupy frame(s) {conflicts}",
                            extra={"conflict_frames": conflicts},
                        )
                    self.store.push_undo(
                        scene_token=scene.scene_token,
                        revision_before=scene.revision,
                        revision_after=new_rev,
                        action="track_resolve_reid_merge",
                        track_ids=affected_tracks,
                        boxes_before=[*tboxes, *other_boxes],
                        absences_before=[*track_absences, *other_abs],
                    )
                    self.store.delete_track_boxes(scene.scene_token, other_id)
                    lead_class = tboxes[0].class_name
                    lead_cat = tboxes[0].nuscenes_category
                    lead_gran = tboxes[0].granularity
                    lead_nc = tboxes[0].needs_categorization
                    for b in other_boxes:
                        attrs = dict(b.attributes)
                        attrs["granularity"] = lead_gran
                        attrs["needs_categorization"] = lead_nc
                        if b.detector_track_id:
                            attrs["detector_track_id"] = b.detector_track_id
                        attrs["merged_from_track_id"] = other_id
                        self.store.upsert_box(
                            scene_token=b.scene_token,
                            sample_token=b.sample_token,
                            frame_index=b.frame_index,
                            timestamp_us=b.timestamp_us,
                            track_id=track_id,
                            class_name=lead_class,
                            nuscenes_category=lead_cat,
                            source=b.source,
                            method_used=b.method_used,
                            center_xyz=b.center_xyz,
                            size_wlh=b.size_wlh,
                            rotation_wxyz=b.rotation_wxyz,
                            score=b.score,
                            attributes=attrs,
                            source_anchors=b.source_anchors,
                            updated_by=actor,
                        )
                        changed_frames.append(b.frame_index)
                    # Migrate absence intervals from other_id to track_id
                    if other_abs:
                        self.store.delete_absence_intervals(scene.scene_token, other_id)
                        for ab in other_abs:
                            self.store.upsert_absence_interval(
                                scene_token=scene.scene_token,
                                track_id=track_id,
                                start_frame=ab.start_frame,
                                end_frame=ab.end_frame,
                                reason=ab.reason,
                                note=ab.note,
                                created_by=actor,
                            )
                    changed_frames.extend(self._sync_track_predictions(scene, frames, track_id, actor))
                    extra_response["reid_action"] = "merge"
                    summary = f"Resolved Re-ID by merging {other_id} into {track_id}"
                else:
                    self.store.push_undo(
                        scene_token=scene.scene_token,
                        revision_before=scene.revision,
                        revision_after=new_rev,
                        action="track_resolve_reid_keep_separate",
                        track_ids=affected_tracks,
                        boxes_before=[*tboxes, *other_boxes],
                    )
                    for b_list, partner in ((tboxes, other_id), (other_boxes, track_id)):
                        b0 = b_list[0]
                        attrs = dict(b0.attributes)
                        sep_list = list(attrs.get("reid_resolved_separate") or [])
                        if partner not in sep_list:
                            sep_list.append(partner)
                        attrs["reid_resolved_separate"] = sorted(set(sep_list))
                        self.store.upsert_box(
                            scene_token=b0.scene_token,
                            sample_token=b0.sample_token,
                            frame_index=b0.frame_index,
                            timestamp_us=b0.timestamp_us,
                            track_id=b0.track_id,
                            class_name=b0.class_name,
                            nuscenes_category=b0.nuscenes_category,
                            source=b0.source,
                            method_used=b0.method_used,
                            center_xyz=b0.center_xyz,
                            size_wlh=b0.size_wlh,
                            rotation_wxyz=b0.rotation_wxyz,
                            score=b0.score,
                            attributes=attrs,
                            source_anchors=b0.source_anchors,
                            updated_by=actor,
                        )
                        changed_frames.append(b0.frame_index)
                    extra_response["reid_action"] = "keep_separate"
                    summary = f"Resolved Re-ID keeping {track_id} and {other_id} separate"

            elif op == "sync_size":
                ref_size: Vec3
                if payload.get("size_wlh") is not None:
                    raw_s = payload["size_wlh"]
                    if not isinstance(raw_s, (list, tuple)) or len(raw_s) != 3 or not all(_is_finite(v) for v in raw_s):
                        raise BadRequestError("invalid_size_wlh", f"Invalid size_wlh: {raw_s!r}")
                    ref_size = (float(raw_s[0]), float(raw_s[1]), float(raw_s[2]))
                elif payload.get("frame_index") is not None:
                    fidx = int(payload["frame_index"])
                    ref_box = next((b for b in tboxes if b.frame_index == fidx), None)
                    if ref_box is None:
                        raise NotFoundError("box_not_found", f"No box for {track_id} at F{fidx}")
                    ref_size = ref_box.size_wlh
                else:
                    ref_size = (
                        round(median(b.size_wlh[0] for b in tboxes), 4),
                        round(median(b.size_wlh[1] for b in tboxes), 4),
                        round(median(b.size_wlh[2] for b in tboxes), 4),
                    )
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action=f"track_{op}",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                )
                for b in tboxes:
                    self.store.upsert_box(
                        scene_token=b.scene_token,
                        sample_token=b.sample_token,
                        frame_index=b.frame_index,
                        timestamp_us=b.timestamp_us,
                        track_id=b.track_id,
                        class_name=b.class_name,
                        nuscenes_category=b.nuscenes_category,
                        source=b.source,
                        method_used=b.method_used,
                        center_xyz=b.center_xyz,
                        size_wlh=ref_size,
                        rotation_wxyz=b.rotation_wxyz,
                        score=b.score,
                        attributes=b.attributes,
                        source_anchors=b.source_anchors,
                        updated_by=actor,
                    )
                    changed_frames.append(b.frame_index)
                summary = f"Synced size of {track_id} to [{ref_size[0]:.2f}, {ref_size[1]:.2f}, {ref_size[2]:.2f}]"

            elif op == "set_class":
                raw_cls = payload.get("nuscenes_category") or payload.get("category_name") or payload.get("class_name")
                if not raw_cls or not str(raw_cls).strip():
                    raise BadRequestError("missing_class_name", "class_name or nuscenes_category is required")
                try:
                    cat_rec = resolve_category_lossless(str(raw_cls).strip(), confirmed_fine=True)
                except ValueError as exc:
                    raise BadRequestError("invalid_class_name", str(exc)) from exc
                cls_name = cat_rec.project_class
                nus_cat = cat_rec.native_category
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action=f"track_{op}",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                )
                for b in tboxes:
                    attrs = dict(b.attributes)
                    attrs["granularity"] = cat_rec.granularity
                    attrs["needs_categorization"] = cat_rec.needs_categorization
                    if not cat_rec.needs_categorization and attrs.get("review_state") == "needs_categorization":
                        attrs["review_state"] = "confirmed" if b.source == "keyframe" else "unreviewed_draft"
                    self.store.upsert_box(
                        scene_token=b.scene_token,
                        sample_token=b.sample_token,
                        frame_index=b.frame_index,
                        timestamp_us=b.timestamp_us,
                        track_id=b.track_id,
                        class_name=cls_name,
                        nuscenes_category=nus_cat,
                        source=b.source,
                        method_used=b.method_used,
                        center_xyz=b.center_xyz,
                        size_wlh=b.size_wlh,
                        rotation_wxyz=b.rotation_wxyz,
                        score=b.score,
                        attributes=attrs,
                        source_anchors=b.source_anchors,
                        updated_by=actor,
                    )
                    changed_frames.append(b.frame_index)
                summary = f"Set class of {track_id} to {nus_cat}"

            elif op == "truncate":
                fidx = payload.get("frame_index")
                self._require_frame(scene.scene_token, fidx)
                direction = str(payload.get("direction") or "after").strip().lower()
                if direction not in ("after", "before"):
                    raise BadRequestError("invalid_direction", f"direction must be after|before, got {direction!r}")
                to_remove = [
                    b.frame_index
                    for b in tboxes
                    if (b.frame_index > fidx if direction == "after" else b.frame_index < fidx)
                ]
                if any(b.source == "keyframe" and b.frame_index in to_remove for b in tboxes):
                    raise ConflictError("anchor_conflict", "Không thể cắt qua mốc đã xác nhận. Hãy xử lý mốc trước.")
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action=f"track_{op}",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                )
                if to_remove:
                    self.store.delete_track_boxes(scene.scene_token, track_id, frame_indices=to_remove)
                    changed_frames.extend(to_remove)
                changed_frames.extend(self._sync_track_predictions(
                    scene, frames, track_id, actor, extrapolation_end=fidx if direction == "after" else None,
                ))
                summary = f"Truncated {track_id} {direction} F{fidx} ({len(to_remove)} boxes removed)"

            elif op == "split":
                fidx = payload.get("frame_index")
                self._require_frame(scene.scene_token, fidx)
                new_tid = str(payload.get("new_track_id") or "").strip() or self._allocate_track_id(
                    scene.scene_token, tboxes[0].class_name
                )
                if new_tid == track_id:
                    raise BadRequestError("invalid_new_track_id", "new_track_id must differ from track_id")
                if self.store.list_track_boxes(scene.scene_token, new_tid):
                    raise ConflictError("track_already_exists", f"Target track {new_tid!r} already exists")
                tail = [b for b in tboxes if b.frame_index >= fidx]
                if not tail:
                    raise BadRequestError("empty_split", f"Track {track_id} has no boxes at or after F{fidx}")
                affected_tracks = [track_id, new_tid]
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action=f"track_{op}",
                    track_ids=affected_tracks,
                    boxes_before=tboxes,
                )
                self.store.delete_track_boxes(
                    scene.scene_token, track_id, frame_indices=[b.frame_index for b in tail]
                )
                head = [b for b in tboxes if b.frame_index < fidx]
                if head and head[-1].source != "keyframe":
                    last_head = head[-1]
                    lh_attrs = dict(last_head.attributes)
                    lh_attrs["review_state"] = "confirmed"
                    self.store.upsert_box(
                        scene_token=last_head.scene_token,
                        sample_token=last_head.sample_token,
                        frame_index=last_head.frame_index,
                        timestamp_us=last_head.timestamp_us,
                        track_id=track_id,
                        class_name=last_head.class_name,
                        nuscenes_category=last_head.nuscenes_category,
                        source="keyframe",
                        method_used="split_boundary",
                        center_xyz=last_head.center_xyz,
                        size_wlh=last_head.size_wlh,
                        rotation_wxyz=last_head.rotation_wxyz,
                        score=last_head.score,
                        attributes=lh_attrs,
                        source_anchors=(last_head.frame_index,),
                        updated_by=actor,
                    )
                    changed_frames.append(last_head.frame_index)
                for idx_t, b in enumerate(tail):
                    b_attrs = dict(b.attributes)
                    if idx_t == 0:
                        b_attrs["review_state"] = "confirmed"
                    self.store.upsert_box(
                        scene_token=b.scene_token,
                        sample_token=b.sample_token,
                        frame_index=b.frame_index,
                        timestamp_us=b.timestamp_us,
                        track_id=new_tid,
                        class_name=b.class_name,
                        nuscenes_category=b.nuscenes_category,
                        source="keyframe" if idx_t == 0 else b.source,
                        method_used=b.method_used,
                        center_xyz=b.center_xyz,
                        size_wlh=b.size_wlh,
                        rotation_wxyz=b.rotation_wxyz,
                        score=b.score,
                        attributes=b_attrs,
                        source_anchors=b.source_anchors,
                        updated_by=actor,
                    )
                    changed_frames.append(b.frame_index)
                changed_frames.extend(self._sync_track_predictions(
                    scene, frames, track_id, actor, extrapolation_end=fidx - 1,
                ))
                changed_frames.extend(self._sync_track_predictions(scene, frames, new_tid, actor))
                summary = f"Split {track_id} at F{fidx} into {new_tid}"

            elif op == "merge":
                other_id = str(payload.get("target_track_id") or "").strip()
                if not other_id or other_id == track_id:
                    raise BadRequestError("invalid_target_track_id", "Provide a distinct target_track_id")
                other_boxes = self.store.list_track_boxes(scene.scene_token, other_id)
                if not other_boxes:
                    raise NotFoundError("track_not_found", f"Target track {other_id!r} not found")
                frames_a = {b.frame_index for b in tboxes}
                frames_b = {b.frame_index for b in other_boxes}
                conflicts = sorted(frames_a & frames_b)
                if conflicts:
                    raise ConflictError(
                        "merge_frame_collision",
                        f"Tracks {track_id} and {other_id} both occupy frame(s) {conflicts}",
                        extra={"conflict_frames": conflicts},
                    )
                affected_tracks = [track_id, other_id]
                other_abs = self.store.list_absence_intervals(scene.scene_token, track_id=other_id)
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action=f"track_{op}",
                    track_ids=affected_tracks,
                    boxes_before=[*tboxes, *other_boxes],
                    absences_before=[*track_absences, *other_abs],
                )
                self.store.delete_track_boxes(scene.scene_token, other_id)
                lead_class = tboxes[0].class_name
                lead_cat = tboxes[0].nuscenes_category
                for b in other_boxes:
                    self.store.upsert_box(
                        scene_token=b.scene_token,
                        sample_token=b.sample_token,
                        frame_index=b.frame_index,
                        timestamp_us=b.timestamp_us,
                        track_id=track_id,
                        class_name=lead_class,
                        nuscenes_category=lead_cat,
                        source=b.source,
                        method_used=b.method_used,
                        center_xyz=b.center_xyz,
                        size_wlh=b.size_wlh,
                        rotation_wxyz=b.rotation_wxyz,
                        score=b.score,
                        attributes=b.attributes,
                        source_anchors=b.source_anchors,
                        updated_by=actor,
                    )
                    changed_frames.append(b.frame_index)
                if other_abs:
                    self.store.delete_absence_intervals(scene.scene_token, other_id)
                    for ab in other_abs:
                        self.store.upsert_absence_interval(
                            scene_token=scene.scene_token,
                            track_id=track_id,
                            start_frame=ab.start_frame,
                            end_frame=ab.end_frame,
                            reason=ab.reason,
                            note=ab.note,
                            created_by=actor,
                        )
                changed_frames.extend(self._sync_track_predictions(scene, frames, track_id, actor))
                summary = f"Merged {other_id} into {track_id}"

            elif op == "delete_track":
                self.store.push_undo(
                    scene_token=scene.scene_token,
                    revision_before=scene.revision,
                    revision_after=new_rev,
                    action=f"track_{op}",
                    track_ids=[track_id],
                    boxes_before=tboxes,
                    absences_before=track_absences,
                )
                changed_frames = [b.frame_index for b in tboxes]
                self.store.delete_track_boxes(scene.scene_token, track_id)
                self.store.delete_absence_intervals(scene.scene_token, track_id)
                summary = f"Deleted entire track {track_id} ({len(tboxes)} boxes)"

            else:
                raise BadRequestError("unknown_track_op", f"Unknown track op: {op!r}")

        scene_updates = {"revision": new_rev, **self._auto_claim_if_needed(scene, actor)}
        updated_scene = self.store.update_scene_fields(scene.scene_token, **scene_updates)
        self.store.append_event(
            scene_token=scene.scene_token,
            revision=new_rev,
            role=role,
            actor=actor,
            action=f"track_{op}",
            frame_index=payload.get("frame_index") if isinstance(payload.get("frame_index"), int) else None,
            track_id=track_id or None,
            summary=summary,
            payload={"affected_tracks": affected_tracks, "changed_frames": sorted(set(changed_frames))},
        )
        res_out: dict[str, Any] = {
            "revision": new_rev,
            "status": updated_scene.status,
            "op": op,
            "affected_tracks": affected_tracks,
            "changed_frames": sorted(set(changed_frames)),
            "undo_available": self.store.count_undo(scene.scene_token) > 0,
        }
        res_out.update(extra_response)
        return res_out

    def undo(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self.store.tx():
            return self._restore_undo(scene_token_or_name, payload)

    def _restore_undo(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        self._require_editable(scene)
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"))
        self._check_revision(scene, payload.get("base_revision"))

        snap = self.store.pop_undo(scene.scene_token)
        if snap is None:
            raise ConflictError("nothing_to_undo", "No undo snapshots available for this scene")

        self.store.replace_tracks_from_snapshots(
            scene.scene_token,
            snap["track_ids"],
            snap["boxes_before"],
            absences_before=snap.get("absences_before"),
        )
        new_rev = scene.revision + 1
        updated = self.store.update_scene_fields(scene.scene_token, revision=new_rev, **snap["settings_before"])
        self.store.append_event(
            scene_token=scene.scene_token,
            revision=new_rev,
            role=role,
            actor=actor,
            action="undo",
            summary=f"Undid {snap['action']}",
            payload={"reverted_action": snap["action"], "track_ids": snap["track_ids"]},
        )
        return {
            "revision": new_rev,
            "status": updated.status,
            "reverted_action": snap["action"],
            "track_ids": snap["track_ids"],
            "undo_available": self.store.count_undo(scene.scene_token) > 0,
        }

    # ---- Pre-label Batch Import & Idempotent Detection Replay ----

    @staticmethod
    def _is_protected_box(box: BoxRecord) -> bool:
        if box.source in ("keyframe", "interpolated", "propagated"):
            return True
        if box.review_state in ("confirmed", "reviewed_accepted"):
            return True
        if bool(box.attributes.get("human_edited")):
            return True
        return False

    def _associate_and_upsert_incoming_detections(
        self,
        sc: SceneRecord,
        frames: Sequence[StoredFrame],
        incoming_boxes: Sequence[CanonicalBoxState],
        *,
        actor: str,
        model_id: str | None,
        replace_unreviewed_detector_prelabels: bool,
        associate_untracked: bool = True,
    ) -> tuple[int, int, dict[str, Any]]:
        """Associate untracked per-frame detections into persistent tracks while preserving human edits."""
        existing_boxes = self.store.list_boxes(sc.scene_token)
        absences = self.store.list_absence_intervals(sc.scene_token)
        sensor_avail = {f.frame_index: self._frame_sensor_available(sc, f) for f in frames}

        protected_boxes: list[BoxRecord] = []
        replaceable_prelabels: list[BoxRecord] = []
        preserved_other_prelabels: list[BoxRecord] = []

        for b in existing_boxes:
            if self._is_protected_box(b):
                protected_boxes.append(b)
                continue
            prov_model = (b.provenance or {}).get("model_id")
            is_same_det_source = (
                b.source == "prelabel"
                and b.method_used == "detector_import"
                and (
                    model_id is None
                    or prov_model == model_id
                    or b.track_id.startswith("det-")
                )
            )
            if replace_unreviewed_detector_prelabels and is_same_det_source:
                replaceable_prelabels.append(b)
            else:
                preserved_other_prelabels.append(b)

        protected_keys: set[tuple[int, str]] = {(b.frame_index, b.track_id) for b in protected_boxes}
        protected_by_frame: dict[int, list[BoxRecord]] = {}
        protected_det_ids_by_frame: dict[int, set[str]] = {}
        for b in protected_boxes:
            protected_by_frame.setdefault(b.frame_index, []).append(b)
            if b.detector_track_id:
                protected_det_ids_by_frame.setdefault(b.frame_index, set()).add(b.detector_track_id)

        # Also prevent duplicates against kept unreviewed detector prelabels when not replacing
        kept_det_prelabels_by_frame: dict[int, list[BoxRecord]] = {}
        kept_det_ids_by_frame: dict[int, set[str]] = {}
        for b in preserved_other_prelabels:
            if b.method_used == "detector_import":
                kept_det_prelabels_by_frame.setdefault(b.frame_index, []).append(b)
                if b.detector_track_id:
                    kept_det_ids_by_frame.setdefault(b.frame_index, set()).add(b.detector_track_id)

        # Compute keyframe-bracketed interior spans owned by Studio interpolation per track
        abs_frames_by_track: dict[str, set[int]] = {}
        for ab in absences:
            s = abs_frames_by_track.setdefault(ab.track_id, set())
            for f in range(ab.start_frame, ab.end_frame + 1):
                s.add(f)

        kfs_by_track: dict[str, list[int]] = {}
        for b in protected_boxes:
            if b.source == "keyframe":
                kfs_by_track.setdefault(b.track_id, []).append(b.frame_index)
        interpolated_owned_keys: set[tuple[int, str]] = set()
        if sc.auto_interpolate:
            for tid, klist in kfs_by_track.items():
                k_sorted = sorted(set(klist))
                abs_set = abs_frames_by_track.get(tid, set())
                for kf0, kf1 in zip(k_sorted, k_sorted[1:]):
                    if any(f in abs_set for f in range(kf0 + 1, kf1)):
                        continue
                    for f in range(kf0 + 1, kf1):
                        interpolated_owned_keys.add((f, tid))

        # Determine if incoming detections lack multi-frame tracking IDs
        incoming_tid_frames: dict[str, set[int]] = {}
        for cb in incoming_boxes:
            incoming_tid_frames.setdefault(cb.track_id, set()).add(cb.frame_index)
        has_untracked = any(not bool(cb.attributes.get("has_native_tracking_id", True)) for cb in incoming_boxes)
        all_synthetic_det = bool(incoming_boxes) and all(
            cb.track_id.startswith("det-") and len(incoming_tid_frames.get(cb.track_id, ())) == 1
            for cb in incoming_boxes
        )
        needs_association = bool(associate_untracked and (has_untracked or all_synthetic_det))

        # Pre-filter incoming boxes that already duplicate protected boxes or kept detector prelabels
        filtered_incoming: list[CanonicalBoxState] = []
        skipped_here = 0
        for cb in incoming_boxes:
            det_id = cb.provenance.detector_track_id or cb.track_id
            if det_id and det_id in protected_det_ids_by_frame.get(cb.frame_index, set()):
                skipped_here += 1
                continue
            if det_id and det_id in kept_det_ids_by_frame.get(cb.frame_index, set()):
                skipped_here += 1
                continue

            dup_existing = False
            for eb in protected_by_frame.get(cb.frame_index, ()):
                if not _categories_compatible(eb.nuscenes_category, cb.category.native_category):
                    continue
                if (
                    oriented_bev_iou(
                        eb.center_xyz,
                        eb.size_wlh,
                        eb.rotation_wxyz,
                        cb.center_xyz,
                        cb.size_wlh,
                        cb.rotation_wxyz,
                    )
                    >= 0.70
                ):
                    dup_existing = True
                    break
            if not dup_existing:
                for eb in kept_det_prelabels_by_frame.get(cb.frame_index, ()):
                    if not _categories_compatible(eb.nuscenes_category, cb.category.native_category):
                        continue
                    if (
                        oriented_bev_iou(
                            eb.center_xyz,
                            eb.size_wlh,
                            eb.rotation_wxyz,
                            cb.center_xyz,
                            cb.size_wlh,
                            cb.rotation_wxyz,
                        )
                        >= 0.75
                    ):
                        dup_existing = True
                        break
            if dup_existing:
                skipped_here += 1
                continue
            filtered_incoming.append(cb)

        assoc_summary: dict[str, Any] = {
            "associated": False,
            "input_boxes": len(incoming_boxes),
            "filtered_boxes": len(filtered_incoming),
            "replaced_legacy_prelabels": len(replaceable_prelabels),
        }

        boxes_to_write: list[CanonicalBoxState] = []
        if needs_association:
            from n1_02b.track_lifecycle import associate_proposals_across_frames

            props_by_frame: dict[int, list[CanonicalBoxState]] = {}
            for cb in filtered_incoming:
                props_by_frame.setdefault(cb.frame_index, []).append(cb)

            # Seed tracker with protected boxes (human keyframes, reviewed boxes, interpolated tracks)
            # AND reserve any preserved non-detector track IDs so new IDs never collide.
            seed_canonical: list[CanonicalBoxState] = [_box_to_canonical(b) for b in protected_boxes]
            assoc_res = associate_proposals_across_frames(
                frames,
                props_by_frame,
                existing_tracks=seed_canonical,
                absence_intervals=absences,
                sensor_available_by_frame=sensor_avail,
            )

            reserved_ids = {b.track_id for b in preserved_other_prelabels}
            id_remap: dict[str, str] = {}
            used_all_ids = {b.track_id for b in protected_boxes} | reserved_ids | set(assoc_res["tracks"].keys())

            for cb in assoc_res["all_boxes"]:
                # Skip seed boxes (already stored and protected in SQLite)
                if (cb.frame_index, cb.track_id) in protected_keys:
                    continue
                # Skip interior frames owned by keyframe interpolation on a human-anchored track
                if (cb.frame_index, cb.track_id) in interpolated_owned_keys:
                    skipped_here += 1
                    continue
                tid = cb.track_id
                if tid in reserved_ids and tid not in {b.track_id for b in protected_boxes}:
                    if tid not in id_remap:
                        suffix = 1
                        while f"{tid}-d{suffix}" in used_all_ids:
                            suffix += 1
                        new_tid = f"{tid}-d{suffix}"
                        id_remap[tid] = new_tid
                        used_all_ids.add(new_tid)
                    tid = id_remap[tid]
                if tid != cb.track_id:
                    attrs_r = dict(cb.attributes)
                    attrs_r["associated_by"] = "track_lifecycle_v2"
                    cb = CanonicalBoxState(
                        scene_token=cb.scene_token,
                        sample_token=cb.sample_token,
                        frame_index=cb.frame_index,
                        timestamp_us=cb.timestamp_us,
                        track_id=tid,
                        category=cb.category,
                        center_xyz=cb.center_xyz,
                        size_wlh=cb.size_wlh,
                        rotation_wxyz=cb.rotation_wxyz,
                        confirmed_anchor=cb.confirmed_anchor,
                        score=cb.score,
                        visibility=cb.visibility,
                        provenance=cb.provenance,
                        uncertainty=cb.uncertainty,
                        attributes=attrs_r,
                    )
                else:
                    cb.attributes["associated_by"] = "track_lifecycle_v2"
                boxes_to_write.append(cb)

            assoc_summary.update(
                {
                    "associated": True,
                    "persistent_tracks_created_or_updated": len({b.track_id for b in boxes_to_write}),
                    "duplicate_suppressions": len(assoc_res.get("duplicate_suppressions", ())),
                    "crossing_ambiguities": len(assoc_res.get("crossing_ambiguities", ())),
                    "reentry_candidates": len(assoc_res.get("reentry_candidates", ())),
                    "intermediate_births": len(assoc_res.get("intermediate_births", ())),
                }
            )
        else:
            for cb in filtered_incoming:
                if (cb.frame_index, cb.track_id) in protected_keys or (cb.frame_index, cb.track_id) in interpolated_owned_keys:
                    skipped_here += 1
                    continue
                boxes_to_write.append(cb)

        # Delete replaceable legacy / old-model unreviewed prelabels before writing fresh associated ones
        for old_b in replaceable_prelabels:
            self.store.delete_box(sc.scene_token, old_b.frame_index, old_b.track_id)

        imported_here = 0
        for cb in boxes_to_write:
            attrs = dict(cb.attributes)
            attrs["granularity"] = cb.category.granularity
            attrs["needs_categorization"] = cb.category.needs_categorization
            attrs["review_state"] = cb.provenance.review_state
            attrs["visibility"] = cb.visibility
            if cb.provenance.detector_track_id:
                attrs["detector_track_id"] = cb.provenance.detector_track_id
            attrs["provenance"] = cb.provenance.to_dict()
            attrs["uncertainty"] = cb.uncertainty.to_dict()
            self.store.upsert_box(
                scene_token=sc.scene_token,
                sample_token=cb.sample_token,
                frame_index=cb.frame_index,
                timestamp_us=cb.timestamp_us,
                track_id=cb.track_id,
                class_name=cb.category.project_class,
                nuscenes_category=cb.category.native_category,
                source="prelabel",
                method_used="detector_import",
                center_xyz=cb.center_xyz,
                size_wlh=cb.size_wlh,
                rotation_wxyz=cb.rotation_wxyz,
                score=cb.score,
                attributes=attrs,
                source_anchors=(),
                updated_by=actor,
            )
            imported_here += 1

        return imported_here, skipped_here, assoc_summary

    def import_prelabels(
        self,
        scene_token_or_name: str | None,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"), default_role="system")
        mode = str(payload.get("mode") or "merge").strip().lower()
        if mode not in ("merge", "replace_prelabels", "replace_all"):
            raise BadRequestError("invalid_import_mode", f"Invalid prelabel import mode: {mode!r}")

        min_score_raw = payload.get("min_score", 0.0)
        if not _is_finite(min_score_raw):
            raise BadRequestError("invalid_min_score", f"Invalid min_score: {min_score_raw!r}")
        min_score = float(min_score_raw)
        associate_untracked = bool(payload.get("associate_untracked", True))

        raw_pre = payload.get("prelabels") if "prelabels" in payload else payload
        target_scene = self._require_scene(scene_token_or_name) if scene_token_or_name else None

        try:
            parsed = parse_prelabel_payload(
                raw_pre,
                default_scene_name=target_scene.name if target_scene else None,
            )
        except ValueError as exc:
            raise BadRequestError("invalid_prelabels_payload", str(exc)) from exc

        # Optional idempotence via import_ledger when model_id / prediction_version_id is supplied
        model_id = str(payload.get("model_id") or "").strip() or None
        checkpoint_sha = str(payload.get("checkpoint_sha256") or "").strip() or None
        input_sha = str(payload.get("input_sha256") or "").strip() or None
        pred_version_id = str(payload.get("prediction_version_id") or "").strip() or None
        if model_id and not pred_version_id:
            if not input_sha:
                canon = json.dumps(raw_pre, sort_keys=True, separators=(",", ":")).encode("utf-8")
                input_sha = hashlib.sha256(canon).hexdigest()
            pred_version_id = compute_prediction_version_id(
                model_id=model_id,
                checkpoint_sha256=checkpoint_sha,
                input_sha256=input_sha,
                taxonomy_version=TAXONOMY_VERSION,
            )

        items_by_scene: dict[str, list[dict[str, Any]]] = {}
        for skey, items in parsed["by_scene"].items():
            sc = self.store.resolve_scene(skey)
            if sc is None:
                continue
            if target_scene and sc.scene_token != target_scene.scene_token:
                continue
            items_by_scene.setdefault(sc.scene_token, []).extend(items)

        if parsed["by_sample_token"]:
            candidates = [target_scene] if target_scene else [
                self._require_scene(s["scene_token"]) for s in self.store.list_scenes_with_stats()
            ]
            sample_to_scene: dict[str, tuple[str, StoredFrame]] = {}
            for sc in candidates:
                for fr in self.store.list_frames(sc.scene_token):
                    sample_to_scene[fr.sample_token] = (sc.scene_token, fr)
            for stoken, items in parsed["by_sample_token"].items():
                if stoken not in sample_to_scene:
                    continue
                st_scene_token, _fr = sample_to_scene[stoken]
                items_by_scene.setdefault(st_scene_token, []).extend(items)

        total_imported = 0
        total_skipped = 0
        idempotent_skips = 0
        scene_reports: list[dict[str, Any]] = []

        for stoken, raw_items in items_by_scene.items():
            sc = self._require_scene(stoken)
            self._require_editable(sc)

            if pred_version_id and not payload.get("force", False):
                existing_ledger = self.store.get_import_ledger_entry(sc.scene_token, pred_version_id)
                if existing_ledger is not None:
                    idempotent_skips += 1
                    scene_reports.append(
                        {
                            "scene_token": sc.scene_token,
                            "name": sc.name,
                            "revision": sc.revision,
                            "status": sc.status,
                            "imported": 0,
                            "skipped": len(raw_items),
                            "idempotent_skip": True,
                            "prediction_version_id": pred_version_id,
                            "ledger_entry": existing_ledger.to_dict(),
                        }
                    )
                    total_skipped += len(raw_items)
                    continue

            frames = self.store.list_frames(sc.scene_token)
            by_idx = {f.frame_index: f for f in frames}
            by_sample = {f.sample_token: f for f in frames}

            if mode == "replace_all":
                self.store.delete_scene_boxes(sc.scene_token)
            elif mode == "replace_prelabels":
                self.store.delete_scene_boxes(sc.scene_token, source_filter="prelabel")

            canon_items: list[CanonicalBoxState] = []
            skipped_pre = 0
            for item in raw_items:
                if item["score"] is not None and item["score"] < min_score:
                    skipped_pre += 1
                    continue
                fr = None
                if item["sample_token"] and item["sample_token"] in by_sample:
                    fr = by_sample[item["sample_token"]]
                elif item["frame_index"] is not None and item["frame_index"] in by_idx:
                    fr = by_idx[item["frame_index"]]
                if fr is None:
                    skipped_pre += 1
                    continue

                c_global, q_global = resolve_prelabel_box_global(item, fr)
                attrs = dict(item["attributes"])
                prov_raw = dict(attrs.get("provenance") or {})
                det_tid = str(attrs.get("detector_track_id") or prov_raw.get("detector_track_id") or item["track_id"])
                src_kind = str(
                    prov_raw.get("source_kind")
                    or ("lidar_proposal" if item.get("granularity") == "class_agnostic" else "detector_prelabel")
                )
                rev_state = str(
                    prov_raw.get("review_state")
                    or attrs.get("review_state")
                    or ("needs_categorization" if item.get("needs_categorization") else "unreviewed_draft")
                )
                cat_rec = CategoryRecord(
                    native_category=item["nuscenes_category"],
                    project_class=item["class_name"],
                    granularity=item["granularity"],
                    needs_categorization=bool(item["needs_categorization"]),
                    parent_coarse_label=attrs.get("parent_coarse_label"),
                )
                prov_obj = ProvenanceRecord(
                    source_kind=src_kind,
                    review_state=rev_state,
                    detector_track_id=det_tid,
                    model_id=model_id or prov_raw.get("model_id"),
                    checkpoint_sha256=checkpoint_sha or prov_raw.get("checkpoint_sha256"),
                    input_sha256=input_sha or prov_raw.get("input_sha256"),
                    taxonomy_version=str(prov_raw.get("taxonomy_version") or TAXONOMY_VERSION),
                    method_requested=str(prov_raw.get("method_requested") or "detector_import"),
                    method_used=str(prov_raw.get("method_used") or "detector_import"),
                    prediction_version_id=pred_version_id or prov_raw.get("prediction_version_id"),
                )
                unc_raw = attrs.get("uncertainty")
                unc_obj = UncertaintyRecord.from_dict(unc_raw) if isinstance(unc_raw, Mapping) else UncertaintyRecord()
                canon_items.append(
                    CanonicalBoxState(
                        scene_token=sc.scene_token,
                        sample_token=fr.sample_token,
                        frame_index=fr.frame_index,
                        timestamp_us=fr.timestamp_us,
                        track_id=item["track_id"],
                        category=cat_rec,
                        center_xyz=c_global,
                        size_wlh=item["size_wlh"],
                        rotation_wxyz=q_global,
                        confirmed_anchor=False,
                        score=item["score"],
                        visibility=str(attrs.get("visibility") or "full"),
                        provenance=prov_obj,
                        uncertainty=unc_obj,
                        attributes=attrs,
                    )
                )

            imported_here, skipped_assoc, assoc_summary = self._associate_and_upsert_incoming_detections(
                sc,
                frames,
                canon_items,
                actor=actor,
                model_id=model_id,
                replace_unreviewed_detector_prelabels=bool(payload.get("force", False) or mode == "replace_prelabels"),
                associate_untracked=associate_untracked,
            )
            skipped_here = skipped_pre + skipped_assoc

            if pred_version_id and model_id:
                self.store.record_import_ledger(
                    scene_token=sc.scene_token,
                    prediction_version_id=pred_version_id,
                    model_id=model_id,
                    checkpoint_sha256=checkpoint_sha,
                    input_sha256=input_sha or "",
                    taxonomy_version=TAXONOMY_VERSION,
                    imported_count=imported_here,
                )

            new_rev = sc.revision + 1
            new_status = "pre_labeled" if (sc.status == "todo" and imported_here > 0) else sc.status
            self.store.update_scene_fields(sc.scene_token, revision=new_rev, status=new_status)
            self.store.append_event(
                scene_token=sc.scene_token,
                revision=new_rev,
                role=role,
                actor=actor,
                action="import_prelabels",
                summary=f"Imported {imported_here} pre-label box(es) (mode={mode})",
                payload={
                    "imported": imported_here,
                    "skipped": skipped_here,
                    "mode": mode,
                    "prediction_version_id": pred_version_id,
                    "association": assoc_summary,
                },
            )
            total_imported += imported_here
            total_skipped += skipped_here
            scene_reports.append(
                {
                    "scene_token": sc.scene_token,
                    "name": sc.name,
                    "revision": new_rev,
                    "status": new_status,
                    "imported": imported_here,
                    "skipped": skipped_here,
                    "idempotent_skip": False,
                    "prediction_version_id": pred_version_id,
                    "association": assoc_summary,
                }
            )

        return {
            "imported": total_imported,
            "skipped": total_skipped,
            "idempotent_skips": idempotent_skips,
            "prediction_version_id": pred_version_id,
            "scenes": scene_reports,
        }

    def import_detections(
        self,
        scene_token_or_name: str | None,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Idempotently import versioned detector predictions (.json or .json.gz) using import_ledger."""
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"), default_role="system")
        model_id = str(payload.get("model_id") or "").strip()
        if not model_id:
            raise BadRequestError("missing_model_id", "model_id is required for import_detections")
        checkpoint_sha = str(payload.get("checkpoint_sha256") or "").strip() or None
        min_score = float(payload.get("min_score", 0.05))
        source_frame = str(payload.get("source_frame") or "global").strip().lower()
        deduplicate = bool(payload.get("deduplicate", True))
        force = bool(payload.get("force", False))

        det_file = payload.get("file") or payload.get("det_path")
        raw_payload = payload.get("detections") or payload.get("prelabels")
        if det_file is None and raw_payload is None:
            raise BadRequestError("missing_detections", "Provide 'file' path or 'detections' payload")

        target_scenes: list[SceneRecord] = (
            [self._require_scene(scene_token_or_name)]
            if scene_token_or_name
            else [self._require_scene(s["scene_token"]) for s in self.store.list_scenes_with_stats()]
        )
        if not target_scenes:
            raise NotFoundError("no_scenes_in_db", "No ingested scenes available for detection import")

        audit_fn = None
        try:
            from n1_02b import detection_ingest  # type: ignore[attr-defined]

            audit_fn = getattr(detection_ingest, "load_and_audit_detections", None)
        except ImportError:
            audit_fn = None

        if det_file is not None:
            det_path = Path(str(det_file)).expanduser().resolve()
            if not det_path.is_file():
                raise NotFoundError("detection_file_not_found", f"Detection file not found: {det_path}")
            input_sha = hashlib.sha256(det_path.read_bytes()).hexdigest()
        else:
            det_path = None
            canon = json.dumps(raw_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            input_sha = hashlib.sha256(canon).hexdigest()

        pred_version_id = compute_prediction_version_id(
            model_id=model_id,
            checkpoint_sha256=checkpoint_sha,
            input_sha256=input_sha,
            taxonomy_version=TAXONOMY_VERSION,
        )

        # If WP1 detection_ingest.load_and_audit_detections is available and we have a file path, use it!
        if callable(audit_fn) and det_path is not None:
            total_imported = 0
            total_skipped = 0
            idempotent_skips = 0
            scene_reports: list[dict[str, Any]] = []

            for sc in target_scenes:
                frames = self.store.list_frames(sc.scene_token)
                audit_res = audit_fn(
                    det_path,
                    frames,
                    model_id=model_id,
                    checkpoint_sha256=checkpoint_sha,
                    min_score=min_score,
                    source_frame=source_frame,
                    deduplicate=deduplicate,
                )
                eff_pvid = str(audit_res.get("prediction_version_id") or pred_version_id)
                eff_input_sha = str(
                    audit_res.get("input_sha256")
                    or (audit_res.get("audit") or {}).get("input_sha256")
                    or input_sha
                )
                canon_boxes: list[CanonicalBoxState] = []
                if isinstance(audit_res.get("boxes"), list):
                    canon_boxes.extend(audit_res["boxes"])
                elif isinstance(audit_res.get("boxes_by_scene_frame"), Mapping):
                    for flist in audit_res["boxes_by_scene_frame"].values():
                        canon_boxes.extend(flist)
                elif isinstance(audit_res.get("boxes_by_frame"), Mapping):
                    for flist in audit_res["boxes_by_frame"].values():
                        canon_boxes.extend(flist)

                if not canon_boxes:
                    continue

                self._require_editable(sc)
                existing_ledger = self.store.get_import_ledger_entry(sc.scene_token, eff_pvid)
                if existing_ledger is not None and not force:
                    idempotent_skips += 1
                    total_skipped += len(canon_boxes)
                    scene_reports.append(
                        {
                            "scene_token": sc.scene_token,
                            "name": sc.name,
                            "revision": sc.revision,
                            "status": sc.status,
                            "imported": 0,
                            "skipped": len(canon_boxes),
                            "duplicates_created": 0,
                            "idempotent_skip": True,
                            "prediction_version_id": eff_pvid,
                            "ledger_entry": existing_ledger.to_dict(),
                        }
                    )
                    continue

                associate_untracked = bool(payload.get("associate_untracked", True))
                imported_here, skipped_here, assoc_summary = self._associate_and_upsert_incoming_detections(
                    sc,
                    frames,
                    canon_boxes,
                    actor=actor,
                    model_id=model_id,
                    replace_unreviewed_detector_prelabels=bool(force),
                    associate_untracked=associate_untracked,
                )

                ledger_rec = self.store.record_import_ledger(
                    scene_token=sc.scene_token,
                    prediction_version_id=eff_pvid,
                    model_id=model_id,
                    checkpoint_sha256=checkpoint_sha,
                    input_sha256=eff_input_sha,
                    taxonomy_version=TAXONOMY_VERSION,
                    imported_count=imported_here,
                )
                new_rev = sc.revision + 1
                new_status = "pre_labeled" if (sc.status == "todo" and imported_here > 0) else sc.status
                self.store.update_scene_fields(sc.scene_token, revision=new_rev, status=new_status)
                self.store.append_event(
                    scene_token=sc.scene_token,
                    revision=new_rev,
                    role=role,
                    actor=actor,
                    action="import_detections",
                    summary=f"Imported {imported_here} detection(s) from {model_id} (ver={eff_pvid[:10]})",
                    payload={
                        "model_id": model_id,
                        "checkpoint_sha256": checkpoint_sha,
                        "prediction_version_id": eff_pvid,
                        "imported": imported_here,
                        "skipped": skipped_here,
                        "association": assoc_summary,
                    },
                )
                total_imported += imported_here
                total_skipped += skipped_here
                scene_reports.append(
                    {
                        "scene_token": sc.scene_token,
                        "name": sc.name,
                        "revision": new_rev,
                        "status": new_status,
                        "imported": imported_here,
                        "skipped": skipped_here,
                        "duplicates_created": 0,
                        "idempotent_skip": False,
                        "prediction_version_id": eff_pvid,
                        "ledger_entry": ledger_rec.to_dict(),
                        "audit": audit_res.get("audit") or {},
                        "association": assoc_summary,
                    }
                )

            return {
                "model_id": model_id,
                "checkpoint_sha256": checkpoint_sha,
                "input_sha256": input_sha,
                "prediction_version_id": pred_version_id,
                "imported": total_imported,
                "skipped": total_skipped,
                "duplicates_created": 0,
                "idempotent_skips": idempotent_skips,
                "scenes": scene_reports,
            }

        # Fallback path reading .json or .json.gz directly and delegating to idempotent import_prelabels
        if det_path is not None:
            if det_path.suffix == ".gz":
                with gzip.open(det_path, "rt", encoding="utf-8") as fh:
                    loaded = json.load(fh)
            else:
                loaded = json.loads(det_path.read_text(encoding="utf-8"))
        else:
            loaded = raw_payload

        res = self.import_prelabels(
            scene_token_or_name,
            {
                "prelabels": loaded,
                "mode": "merge",
                "min_score": min_score,
                "actor": actor,
                "role": role,
                "model_id": model_id,
                "checkpoint_sha256": checkpoint_sha,
                "input_sha256": input_sha,
                "prediction_version_id": pred_version_id,
                "force": force,
            },
        )
        res.update(
            {
                "model_id": model_id,
                "checkpoint_sha256": checkpoint_sha,
                "input_sha256": input_sha,
                "duplicates_created": 0,
            }
        )
        return res

    def reimport_export(
        self,
        scene_token_or_name: str | None,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Re-import an exported scene JSON into SQLite with exact fidelity."""
        actor, _role = _validate_actor_role(payload.get("actor"), payload.get("role"), default_role="system")
        export_data = payload.get("export") or payload.get("payload") or payload
        if not isinstance(export_data, Mapping):
            raise BadRequestError("invalid_export_payload", "Export payload must be a JSON object")
        if scene_token_or_name:
            # Verify token matches if caller targeted a specific scene URL
            sc_meta = export_data.get("scene") if isinstance(export_data.get("scene"), Mapping) else {}
            exp_tok = str(sc_meta.get("scene_token") or export_data.get("scene_token") or "").strip()
            exp_name = str(sc_meta.get("name") or export_data.get("scene_name") or "").strip()
            if exp_tok and scene_token_or_name not in (exp_tok, exp_name):
                raise BadRequestError(
                    "scene_token_mismatch",
                    f"URL scene {scene_token_or_name!r} does not match export scene {exp_tok!r}",
                )
        try:
            return reimport_export_into_store(
                self.store,
                export_data,
                dataroot=payload.get("dataroot"),
                version=payload.get("version"),
                actor=actor,
                replace_existing=bool(payload.get("replace_existing", True)),
            )
        except ValueError as exc:
            raise BadRequestError("invalid_export_payload", str(exc)) from exc

    # ---- Auto-QC & QA Issues ----

    def run_qc(self, scene_token_or_name: str, *, check_points: bool = False) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        frames = self.store.list_frames(scene.scene_token)
        boxes = self.store.list_boxes(scene.scene_token)
        absences = self.store.list_absence_intervals(scene.scene_token)
        qc = run_auto_qc(
            scene,
            frames,
            boxes,
            check_points=check_points,
            absence_intervals=absences,
        )
        qc["scene_token"] = scene.scene_token
        qc["revision"] = scene.revision
        return qc

    def list_issues(self, scene_token_or_name: str, *, status: str | None = None) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        issues = self.store.list_issues(scene.scene_token, status=status)
        return {"issues": [i.to_dict() for i in issues]}

    def create_issue(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"), default_role="reviewer")
        if "base_revision" in payload and payload["base_revision"] is not None:
            self._check_revision(scene, payload["base_revision"])

        fidx = payload.get("frame_index")
        frame = self._require_frame(scene.scene_token, fidx)
        issue_type = str(payload.get("issue_type") or "other").strip().lower()
        if issue_type not in ISSUE_TYPES:
            raise BadRequestError("invalid_issue_type", f"Unsupported issue_type: {issue_type!r}")
        severity = str(payload.get("severity") or "blocker").strip().lower()
        if severity not in ISSUE_SEVERITIES:
            raise BadRequestError("invalid_severity", f"Unsupported severity: {severity!r}")
        comment = str(payload.get("comment") or "").strip()
        if not comment:
            raise BadRequestError("empty_comment", "Issue comment is required")

        track_id = str(payload.get("track_id") or "").strip() or None
        px = payload.get("pin_lidar_x")
        py = payload.get("pin_lidar_y")
        pin_x = float(px) if _is_finite(px) else None
        pin_y = float(py) if _is_finite(py) else None

        issue = self.store.insert_issue(
            scene_token=scene.scene_token,
            frame_index=frame.frame_index,
            sample_token=frame.sample_token,
            track_id=track_id,
            issue_type=issue_type,
            severity=severity,
            comment=comment,
            pin_lidar_x=pin_x,
            pin_lidar_y=pin_y,
            created_by=actor,
        )
        new_rev = scene.revision + 1
        self.store.update_scene_fields(scene.scene_token, revision=new_rev)
        self.store.append_event(
            scene_token=scene.scene_token,
            revision=new_rev,
            role=role,
            actor=actor,
            action="create_issue",
            frame_index=frame.frame_index,
            track_id=track_id,
            summary=f"QA issue #{issue.issue_id} [{severity}/{issue_type}] at F{frame.frame_index}",
            payload={"issue_id": issue.issue_id, "comment": comment},
        )
        return {"revision": new_rev, "issue": issue.to_dict()}

    def update_issue(
        self, scene_token_or_name: str, issue_id: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"))
        if "base_revision" in payload and payload["base_revision"] is not None:
            self._check_revision(scene, payload["base_revision"])

        existing = self.store.get_issue(scene.scene_token, issue_id)
        if existing is None:
            raise NotFoundError("issue_not_found", f"QA issue #{issue_id} not found")

        status = str(payload.get("status") or "").strip().lower()
        if status not in ISSUE_STATUSES:
            raise BadRequestError("invalid_issue_status", f"Unsupported status: {status!r}")
        note = str(payload.get("resolution_note") or "").strip() or None

        updated = self.store.update_issue(
            scene_token=scene.scene_token,
            issue_id=issue_id,
            status=status,
            actor=actor,
            resolution_note=note,
        )
        new_rev = scene.revision + 1
        self.store.update_scene_fields(scene.scene_token, revision=new_rev)
        self.store.append_event(
            scene_token=scene.scene_token,
            revision=new_rev,
            role=role,
            actor=actor,
            action="update_issue",
            frame_index=updated.frame_index,
            track_id=updated.track_id,
            summary=f"QA issue #{issue_id} -> {status}",
            payload={"issue_id": issue_id, "status": status, "resolution_note": note},
        )
        return {"revision": new_rev, "issue": updated.to_dict()}

    # ---- Audit Events & Export / Release ----

    def list_events(self, scene_token_or_name: str, *, limit: int = 100) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        events = self.store.list_events(scene.scene_token, limit=limit, ascending=False)
        return {"events": [e.to_dict() for e in events]}

    def export_scene(
        self, scene_token_or_name: str, *, fmt: str = "standard"
    ) -> tuple[dict[str, Any], str]:
        scene = self._require_scene(scene_token_or_name)
        if fmt not in ("standard", "nuscenes", "audit"):
            raise BadRequestError("invalid_export_format", f"Unsupported export format: {fmt!r}")
        frames = self.store.list_frames(scene.scene_token)
        boxes = self.store.list_boxes(scene.scene_token)
        issues = self.store.list_issues(scene.scene_token)
        events = self.store.list_events(scene.scene_token, ascending=True)
        absences = self.store.list_absence_intervals(scene.scene_token)
        metrics = compute_scene_metrics(events, boxes, issues)
        details = self.get_scene(scene.scene_token)
        coverage = details["coverage"]
        if coverage["duplicate_pairs"] or coverage["invalid_pairs"]:
            raise ConflictError("invalid_labels", "Có nhãn trùng hoặc ngoài phạm vi, cần xử lý trước khi xuất.")
        export, _ = build_export_payload(
            scene,
            frames,
            boxes,
            issues,
            events,
            metrics,
            fmt=fmt,
            absence_intervals=absences,
        )
        export.update(coverage=coverage, point_warnings=details["point_warnings"],
                      point_history=details["point_history"],
                      release_ready=export["release_ready"] and coverage["ready_for_qa"])
        if fmt == "standard":
            for track in export["tracks"]:
                track.update(coverage["lifetimes"][track["track_id"]])
        canonical = json.dumps(export, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return export, hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def release_scene(self, scene_token_or_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        scene = self._require_scene(scene_token_or_name)
        actor, role = _validate_actor_role(payload.get("actor"), payload.get("role"), default_role="reviewer")
        if role not in ("reviewer", "admin"):
            raise ForbiddenError("reviewer_role_required", "Only reviewer or admin can release an export")
        self._check_revision(scene, payload.get("base_revision"))
        if scene.status not in ("approved", "exported"):
            raise ConflictError(
                "scene_not_approved",
                f"Scene must be approved before release (current status: {scene.status!r})",
            )

        issues = self.store.list_issues(scene.scene_token)
        open_blockers = [i for i in issues if i.status == "open" and i.severity == "blocker"]
        if open_blockers:
            raise ConflictError(
                "open_blocker_issues",
                f"Cannot release with {len(open_blockers)} open blocker issue(s)",
            )

        fmt = str(payload.get("format") or "standard").strip().lower()
        export_payload, sha = self.export_scene(scene.scene_token, fmt=fmt)
        if not export_payload["release_ready"]:
            raise ConflictError("incomplete_scene", "Cảnh chưa đủ điều kiện phát hành.")
        boxes = self.store.list_boxes(scene.scene_token)
        track_count = len({b.track_id for b in boxes})

        new_rev = scene.revision + 1
        now = utc_now_iso()
        updated = self.store.update_scene_fields(
            scene.scene_token,
            status="exported",
            revision=new_rev,
            exported_at_utc=now,
        )
        export_rec = self.store.insert_export(
            export_id=f"exp_{uuid.uuid4().hex[:12]}",
            scene_token=scene.scene_token,
            batch_id=scene.batch_id,
            fmt=fmt,
            scene_revision=new_rev,
            box_count=len(boxes),
            track_count=track_count,
            sha256=sha,
            exported_by=actor,
        )
        self.store.append_event(
            scene_token=scene.scene_token,
            revision=new_rev,
            role=role,
            actor=actor,
            action="release_export",
            summary=f"Released {fmt} export ({len(boxes)} boxes, sha256={sha[:12]})",
            payload={"export_id": export_rec.export_id, "format": fmt, "sha256": sha},
        )
        return {
            "revision": new_rev,
            "status": updated.status,
            "export": export_rec.to_dict(),
            "sha256": sha,
            "payload": export_payload,
        }
