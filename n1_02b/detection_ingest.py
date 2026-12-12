"""Pure-stdlib, label-free 3D detection ingestion, audit, Khoa replay parity, and class-agnostic LiDAR proposals."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from n1_02b.contract import (
    PoseTransform,
    QuatWXYZ,
    Vec3,
    box_global_to_lidar,
    box_lidar_to_global,
    quat_conj,
    quat_from_yaw,
    quat_mul,
    quat_normalize,
    quat_rotate_vec,
    yaw_from_quat,
)
from n1_02b.nuscenes_mini import load_scene_sensor_records, read_pcd_bin_xyz
from n1_02b.production_contract import (
    TAXONOMY_VERSION,
    CanonicalBoxState,
    ProvenanceRecord,
    UncertaintyRecord,
    compute_prediction_version_id,
)
from n1_02b.taxonomy import CLASS_AGNOSTIC_CATEGORY, resolve_category

_EPS = 1e-12

KHOA_MODEL_ID = "centerpoint_voxel0075_second_secfpn_head-dcn-circlenms_8xb4-cyclic-20e_nus-3d"
KHOA_CHECKPOINT_SHA256 = "657f67e049c40d6b3c293133bed0e29693aad4095938904fb4d83dc57dc9aca0"
KHOA_EXPECTED_SPLITS: dict[str, dict[str, Any]] = {
    "mini_val": {
        "filename": "mini_val_car_dets.json.gz",
        "sha256": "13b269a6cc155bce1a79122d2843a6e30592193b0444659a4a1d82970f9a732b",
        "expected_samples": 81,
        "expected_boxes": 3370,
    },
    "mini_train": {
        "filename": "mini_train_car_dets.json.gz",
        "sha256": "3ed20cdb6a455ca2f6b34aeae867dfea37949a1997790e56922e42028b379b6f",
        "expected_samples": 323,
        "expected_boxes": 6298,
    },
}


@dataclass(frozen=True)
class _NormalizedFrame:
    """Internal normalized frame view accepting FrameRecord, StoredFrame, or sensor dict."""

    scene_token: str
    sample_token: str
    frame_index: int
    timestamp_us: int
    lidar_calib: PoseTransform
    lidar_ego_pose: PoseTransform
    lidar_filename: str = ""


def sha256_file(path: str | Path) -> str:
    """Compute lowercase hex SHA-256 of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_finite_real(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _to_pose_transform(obj: Any) -> PoseTransform:
    if isinstance(obj, PoseTransform):
        return obj
    if isinstance(obj, Mapping):
        trans = obj.get("translation_xyz") or obj.get("translation")
        rot = obj.get("rotation_wxyz") or obj.get("rotation")
        return PoseTransform(
            translation_xyz=(float(trans[0]), float(trans[1]), float(trans[2])),
            rotation_wxyz=quat_normalize((float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]))),
        )
    raise TypeError(f"Unsupported pose transform representation: {type(obj).__name__}")


def _normalize_single_frame(item: Any, fallback_scene_token: str = "") -> _NormalizedFrame:
    if isinstance(item, _NormalizedFrame):
        return item
    if isinstance(item, Mapping):
        calib_raw = item.get("lidar_calibrated_sensor") or item.get("lidar_calib")
        ego_raw = item.get("lidar_ego_pose") or item.get("ego_pose")
        return _NormalizedFrame(
            scene_token=str(item.get("scene_token") or fallback_scene_token),
            sample_token=str(item["sample_token"]),
            frame_index=int(item["frame_index"]),
            timestamp_us=int(item["timestamp_us"]),
            lidar_calib=_to_pose_transform(calib_raw),
            lidar_ego_pose=_to_pose_transform(ego_raw),
            lidar_filename=str(item.get("lidar_filename", "")),
        )
    calib = getattr(item, "lidar_calibrated_sensor", None) or getattr(item, "lidar_calib", None)
    ego = getattr(item, "lidar_ego_pose", None) or getattr(item, "ego_pose", None)
    if calib is None or ego is None:
        raise TypeError(f"Frame object {type(item).__name__} is missing calibration or ego pose")
    return _NormalizedFrame(
        scene_token=str(getattr(item, "scene_token", fallback_scene_token)),
        sample_token=str(getattr(item, "sample_token")),
        frame_index=int(getattr(item, "frame_index")),
        timestamp_us=int(getattr(item, "timestamp_us")),
        lidar_calib=_to_pose_transform(calib),
        lidar_ego_pose=_to_pose_transform(ego),
        lidar_filename=str(getattr(item, "lidar_filename", "")),
    )


def _normalize_frame_index(frames: Any) -> dict[str, _NormalizedFrame]:
    """Build `{sample_token: _NormalizedFrame}` from frames, timelines, sensor records, or datasets."""
    items: list[_NormalizedFrame] = []
    if hasattr(frames, "all_scenes") and callable(frames.all_scenes):
        for sc in frames.all_scenes():
            for fr in sc.frames:
                items.append(_normalize_single_frame(fr, sc.scene_token))
    elif hasattr(frames, "frames") and not isinstance(frames, Mapping):
        sc_tok = str(getattr(frames, "scene_token", ""))
        for fr in frames.frames:
            items.append(_normalize_single_frame(fr, sc_tok))
    elif isinstance(frames, Mapping):
        if "frames" in frames and isinstance(frames["frames"], Sequence):
            sc_tok = str(frames.get("scene_token", ""))
            for fr in frames["frames"]:
                items.append(_normalize_single_frame(fr, sc_tok))
        elif "sample_token" in frames:
            items.append(_normalize_single_frame(frames))
        else:
            for val in frames.values():
                items.append(_normalize_single_frame(val))
    else:
        for entry in frames:
            if hasattr(entry, "frames") and not isinstance(entry, Mapping):
                sc_tok = str(getattr(entry, "scene_token", ""))
                for fr in entry.frames:
                    items.append(_normalize_single_frame(fr, sc_tok))
            elif isinstance(entry, Mapping) and "frames" in entry and isinstance(entry["frames"], Sequence):
                sc_tok = str(entry.get("scene_token", ""))
                for fr in entry["frames"]:
                    items.append(_normalize_single_frame(fr, sc_tok))
            else:
                items.append(_normalize_single_frame(entry))
    return {f.sample_token: f for f in items}


def _read_json_or_gz(path: Path) -> Any:
    if path.suffix == ".gz" or path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def _box_bev_corners_xy(
    center_xyz: Vec3,
    size_wlh: Vec3,
    rotation_wxyz: QuatWXYZ,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return 4 CCW corner (x, y) vertices in Global XY using nuScenes (w, l, h) convention."""
    cx, cy = float(center_xyz[0]), float(center_xyz[1])
    w, l = float(size_wlh[0]), float(size_wlh[1])
    hl = 0.5 * l
    hw = 0.5 * w
    yaw = yaw_from_quat(rotation_wxyz)
    c = math.cos(yaw)
    s = math.sin(yaw)
    return (
        (cx + hl * c - hw * s, cy + hl * s + hw * c),
        (cx - hl * c - hw * s, cy - hl * s + hw * c),
        (cx - hl * c + hw * s, cy - hl * s - hw * c),
        (cx + hl * c + hw * s, cy + hl * s - hw * c),
    )


def _poly_area(poly: Sequence[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * abs(total)


def _clip_convex_polygon(
    subject: Sequence[tuple[float, float]],
    clip: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman convex polygon clipping (both CCW)."""
    output = list(subject)
    n_clip = len(clip)
    for i in range(n_clip):
        if not output:
            return []
        edge_a = clip[i]
        edge_b = clip[(i + 1) % n_clip]
        ex = edge_b[0] - edge_a[0]
        ey = edge_b[1] - edge_a[1]

        def _inside(pt: tuple[float, float]) -> bool:
            return (ex * (pt[1] - edge_a[1]) - ey * (pt[0] - edge_a[0])) >= -_EPS

        def _intersect(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            denom = dx * ey - dy * ex
            if abs(denom) < _EPS:
                return p2
            t = ((edge_a[0] - p1[0]) * ey - (edge_a[1] - p1[1]) * ex) / denom
            return (p1[0] + t * dx, p1[1] + t * dy)

        inp = output
        output = []
        s_pt = inp[-1]
        for e_pt in inp:
            e_in = _inside(e_pt)
            s_in = _inside(s_pt)
            if e_in:
                if not s_in:
                    output.append(_intersect(s_pt, e_pt))
                output.append(e_pt)
            elif s_in:
                output.append(_intersect(s_pt, e_pt))
            s_pt = e_pt
    return output


def _oriented_bev_overlap_metrics(
    c1: Vec3,
    s1: Vec3,
    q1: QuatWXYZ,
    c2: Vec3,
    s2: Vec3,
    q2: QuatWXYZ,
) -> tuple[float, float]:
    """Return (bev_iou, containment_in_box2 = inter_area / area1)."""
    r1 = 0.5 * math.hypot(s1[0], s1[1])
    r2 = 0.5 * math.hypot(s2[0], s2[1])
    if math.hypot(c1[0] - c2[0], c1[1] - c2[1]) >= (r1 + r2):
        return 0.0, 0.0
    area1 = max(0.0, float(s1[0]) * float(s1[1]))
    area2 = max(0.0, float(s2[0]) * float(s2[1]))
    if area1 <= _EPS or area2 <= _EPS:
        return 0.0, 0.0
    poly1 = _box_bev_corners_xy(c1, s1, q1)
    poly2 = _box_bev_corners_xy(c2, s2, q2)
    inter = _poly_area(_clip_convex_polygon(poly1, poly2))
    if inter <= _EPS:
        return 0.0, 0.0
    union = area1 + area2 - inter
    iou = 0.0 if union <= _EPS else min(1.0, max(0.0, inter / union))
    containment = min(1.0, max(0.0, inter / area1))
    return iou, containment


def _oriented_bev_iou(
    c1: Vec3,
    s1: Vec3,
    q1: QuatWXYZ,
    c2: Vec3,
    s2: Vec3,
    q2: QuatWXYZ,
) -> float:
    """Fast pure-stdlib oriented 2D BEV IoU with bounding-circle early rejection."""
    return _oriented_bev_overlap_metrics(c1, s1, q1, c2, s2, q2)[0]


def _z_overlap_ratio(c1: Vec3, s1: Vec3, c2: Vec3, s2: Vec3) -> float:
    z1_lo, z1_hi = c1[2] - 0.5 * s1[2], c1[2] + 0.5 * s1[2]
    z2_lo, z2_hi = c2[2] - 0.5 * s2[2], c2[2] + 0.5 * s2[2]
    inter = max(0.0, min(z1_hi, z2_hi) - max(z1_lo, z2_lo))
    min_h = min(float(s1[2]), float(s2[2]))
    return 0.0 if min_h <= _EPS else min(1.0, inter / min_h)


def _ego_to_global(
    center_ego: Vec3,
    rot_ego: QuatWXYZ,
    ego_pose: PoseTransform,
) -> tuple[Vec3, QuatWXYZ]:
    q_ep = quat_normalize(ego_pose.rotation_wxyz)
    rx, ry, rz = quat_rotate_vec(q_ep, center_ego)
    tx, ty, tz = ego_pose.translation_xyz
    return (rx + tx, ry + ty, rz + tz), quat_normalize(quat_mul(q_ep, quat_normalize(rot_ego)))


def _global_to_ego(
    center_global: Vec3,
    rot_global: QuatWXYZ,
    ego_pose: PoseTransform,
) -> tuple[Vec3, QuatWXYZ]:
    q_ep_inv = quat_conj(quat_normalize(ego_pose.rotation_wxyz))
    tx, ty, tz = ego_pose.translation_xyz
    c_ego = quat_rotate_vec(q_ep_inv, (center_global[0] - tx, center_global[1] - ty, center_global[2] - tz))
    r_ego = quat_normalize(quat_mul(q_ep_inv, quat_normalize(rot_global)))
    return c_ego, r_ego


def _vec3_dist(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _extract_box_geom(box: Any) -> tuple[Vec3, Vec3, QuatWXYZ] | None:
    if isinstance(box, Mapping):
        c = box.get("center_xyz") or box.get("translation")
        s = box.get("size_wlh") or box.get("size")
        q = box.get("rotation_wxyz") or box.get("rotation")
    else:
        c = getattr(box, "center_xyz", None)
        s = getattr(box, "size_wlh", None)
        q = getattr(box, "rotation_wxyz", None)
    if c is None or s is None or q is None:
        return None
    if len(c) != 3 or len(s) != 3 or len(q) != 4:
        return None
    return (
        (float(c[0]), float(c[1]), float(c[2])),
        (float(s[0]), float(s[1]), float(s[2])),
        quat_normalize((float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
    )


def load_and_audit_detections(
    det_path: str | Path,
    frames: Any,
    *,
    model_id: str,
    checkpoint_sha256: str | None = None,
    min_score: float = 0.05,
    source_frame: str = "global",
    deduplicate: bool = True,
    dedup_iou_threshold: float = 0.75,
    allowed_categories: Iterable[str] | None = None,
    taxonomy_version: str = TAXONOMY_VERSION,
) -> dict[str, Any]:
    """Load and audit 3D detections (.json or .json.gz) into CanonicalBoxState records.

    Supports Khoa's ``{sample_token: [det, ...]}`` format and unfiltered nuScenes
    ``{"meta": ..., "results": {sample_token: [det, ...]}}`` files. Performs full
    coordinate-transform round-trip checks, ``[w, l, h]`` finiteness/positivity audits,
    quaternion normalization checks, microsecond timestamp matching, duplicate suppression,
    missing-frame reporting, and deterministic ``prediction_version_id`` hashing.
    """
    if source_frame not in ("global", "lidar", "ego", "auto"):
        raise ValueError(f"Unsupported source_frame {source_frame!r}; expected global, lidar, ego, or auto")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")

    path = Path(det_path)
    if not path.is_file():
        raise FileNotFoundError(f"Detection file not found: {path}")

    input_sha256 = sha256_file(path)
    prediction_version_id = compute_prediction_version_id(
        model_id=model_id.strip(),
        checkpoint_sha256=checkpoint_sha256,
        input_sha256=input_sha256,
        taxonomy_version=taxonomy_version,
    )

    raw_payload = _read_json_or_gz(path)
    if not isinstance(raw_payload, Mapping):
        raise ValueError(f"Expected JSON object in {path}, got {type(raw_payload).__name__}")
    raw_meta = raw_payload.get("meta") if isinstance(raw_payload.get("meta"), Mapping) else None
    if "results" in raw_payload and isinstance(raw_payload["results"], Mapping):
        by_sample_raw = raw_payload["results"]
    else:
        by_sample_raw = raw_payload

    frame_by_sample = _normalize_frame_index(frames)
    allowed_set = (
        {str(c).strip().lower() for c in allowed_categories}
        if allowed_categories is not None
        else None
    )

    total_raw = 0
    filtered_below_min_score = 0
    filtered_by_category = 0
    duplicate_suppressed_count = 0
    invalid_size_count = 0
    invalid_center_count = 0
    invalid_quaternion_count = 0
    invalid_score_count = 0
    invalid_label_count = 0
    sample_token_mismatches = 0
    timestamp_mismatches = 0
    quaternions_renormalized_count = 0
    max_quat_norm_drift = 0.0
    max_transform_roundtrip_err_m = 0.0
    empty_detection_frames = 0

    unknown_samples: list[str] = []
    seen_expected_samples: set[str] = set()

    all_boxes: list[CanonicalBoxState] = []
    boxes_by_scene_frame: dict[str, dict[int, list[CanonicalBoxState]]] = {}
    boxes_by_sample: dict[str, list[CanonicalBoxState]] = {}
    counts_by_native: dict[str, int] = {}
    counts_by_raw: dict[str, int] = {}

    model_tag = "".join(ch if ch.isalnum() else "_" for ch in model_id.strip())[:16].strip("_") or "det"

    for sample_token_raw, det_list in by_sample_raw.items():
        sample_token = str(sample_token_raw)
        frame = frame_by_sample.get(sample_token)
        if frame is None:
            unknown_samples.append(sample_token)
            continue
        seen_expected_samples.add(sample_token)

        if not isinstance(det_list, Sequence) or isinstance(det_list, (str, bytes)):
            invalid_center_count += 1
            continue
        if len(det_list) == 0:
            empty_detection_frames += 1
            boxes_by_sample.setdefault(sample_token, [])
            continue

        # Parse and validate all candidate detections for this frame
        parsed_candidates: list[dict[str, Any]] = []
        for det in det_list:
            total_raw += 1
            if not isinstance(det, Mapping):
                invalid_center_count += 1
                continue

            inner_tok = det.get("sample_token")
            if inner_tok is not None and str(inner_tok) != sample_token:
                sample_token_mismatches += 1
                continue

            det_ts = det.get("timestamp_us")
            if det_ts is None:
                det_ts = det.get("timestamp")
            if det_ts is not None:
                if isinstance(det_ts, bool) or not isinstance(det_ts, (int, float)) or int(det_ts) != frame.timestamp_us:
                    timestamp_mismatches += 1
                    continue

            raw_label = (
                det.get("detection_name")
                or det.get("tracking_name")
                or det.get("category_name")
                or det.get("class_name")
            )
            if not isinstance(raw_label, str) or not raw_label.strip():
                invalid_label_count += 1
                continue
            raw_label_clean = raw_label.strip()
            cat_rec = resolve_category(raw_label_clean, confirmed_fine=False)

            if allowed_set is not None:
                candidates_keys = {
                    raw_label_clean.lower(),
                    cat_rec.native_category.lower(),
                    cat_rec.project_class.lower(),
                }
                if cat_rec.parent_coarse_label:
                    candidates_keys.add(cat_rec.parent_coarse_label.lower())
                if not (candidates_keys & allowed_set):
                    filtered_by_category += 1
                    continue

            score_raw = det.get("detection_score")
            if score_raw is None:
                score_raw = det.get("tracking_score")
            if score_raw is None:
                score_raw = det.get("score")
            if not _is_finite_real(score_raw):
                invalid_score_count += 1
                continue
            score = float(score_raw)
            if score < float(min_score):
                filtered_below_min_score += 1
                continue

            center_raw = det.get("translation") if det.get("translation") is not None else det.get("center_xyz")
            if (
                not isinstance(center_raw, Sequence)
                or isinstance(center_raw, (str, bytes))
                or len(center_raw) != 3
                or not all(_is_finite_real(v) for v in center_raw)
            ):
                invalid_center_count += 1
                continue
            center_in: Vec3 = (float(center_raw[0]), float(center_raw[1]), float(center_raw[2]))

            size_raw = det.get("size") if det.get("size") is not None else det.get("size_wlh")
            if (
                not isinstance(size_raw, Sequence)
                or isinstance(size_raw, (str, bytes))
                or len(size_raw) != 3
                or not all(_is_finite_real(v) for v in size_raw)
                or any(float(v) <= 0.0 for v in size_raw)
            ):
                invalid_size_count += 1
                continue
            size_wlh: Vec3 = (float(size_raw[0]), float(size_raw[1]), float(size_raw[2]))

            rot_raw = det.get("rotation") if det.get("rotation") is not None else det.get("rotation_wxyz")
            if rot_raw is None and _is_finite_real(det.get("yaw_rad")):
                rot_raw = quat_from_yaw(float(det["yaw_rad"]))
            elif rot_raw is None and _is_finite_real(det.get("yaw_deg")):
                rot_raw = quat_from_yaw(math.radians(float(det["yaw_deg"])))
            if (
                not isinstance(rot_raw, Sequence)
                or isinstance(rot_raw, (str, bytes))
                or len(rot_raw) != 4
                or not all(_is_finite_real(v) for v in rot_raw)
            ):
                invalid_quaternion_count += 1
                continue
            q_vals = (float(rot_raw[0]), float(rot_raw[1]), float(rot_raw[2]), float(rot_raw[3]))
            q_norm = math.sqrt(sum(v * v for v in q_vals))
            if q_norm <= _EPS:
                invalid_quaternion_count += 1
                continue
            norm_drift = abs(q_norm - 1.0)
            if norm_drift > max_quat_norm_drift:
                max_quat_norm_drift = norm_drift
            if norm_drift > 1e-6:
                quaternions_renormalized_count += 1
            rot_in = quat_normalize(q_vals)

            det_frame = source_frame
            if source_frame == "auto":
                det_frame = str(det.get("frame") or "global").strip().lower()
                if det_frame not in ("global", "lidar", "ego"):
                    det_frame = "global"

            if det_frame == "lidar":
                center_g, rot_g = box_lidar_to_global(center_in, rot_in, frame.lidar_calib, frame.lidar_ego_pose)
                c_rt, _ = box_global_to_lidar(center_g, rot_g, frame.lidar_calib, frame.lidar_ego_pose)
                rt_err = _vec3_dist(center_in, c_rt)
            elif det_frame == "ego":
                center_g, rot_g = _ego_to_global(center_in, rot_in, frame.lidar_ego_pose)
                c_rt, _ = _global_to_ego(center_g, rot_g, frame.lidar_ego_pose)
                rt_err = _vec3_dist(center_in, c_rt)
            else:
                center_g, rot_g = center_in, rot_in
                c_l, q_l = box_global_to_lidar(center_g, rot_g, frame.lidar_calib, frame.lidar_ego_pose)
                c_rt, _ = box_lidar_to_global(c_l, q_l, frame.lidar_calib, frame.lidar_ego_pose)
                rt_err = _vec3_dist(center_g, c_rt)
            if rt_err > max_transform_roundtrip_err_m:
                max_transform_roundtrip_err_m = rt_err

            vel_raw = det.get("velocity")
            if (
                isinstance(vel_raw, Sequence)
                and not isinstance(vel_raw, (str, bytes))
                and len(vel_raw) >= 2
                and _is_finite_real(vel_raw[0])
                and _is_finite_real(vel_raw[1])
            ):
                vel_xy = [float(vel_raw[0]), float(vel_raw[1])]
            else:
                vel_xy = [0.0, 0.0]

            tracking_id = det.get("tracking_id") or det.get("track_id")
            parsed_candidates.append(
                {
                    "raw_label": raw_label_clean,
                    "category": cat_rec,
                    "score": score,
                    "center_xyz": center_g,
                    "size_wlh": size_wlh,
                    "rotation_wxyz": rot_g,
                    "velocity_xy": vel_xy,
                    "tracking_id": str(tracking_id).strip() if tracking_id else None,
                    "source_frame": det_frame,
                }
            )

        parsed_candidates.sort(
            key=lambda d: (
                -d["score"],
                d["category"].native_category,
                d["center_xyz"][0],
                d["center_xyz"][1],
                d["center_xyz"][2],
                d["size_wlh"][0],
                d["size_wlh"][1],
            )
        )

        accepted_candidates: list[dict[str, Any]] = []
        if deduplicate:
            for cand in parsed_candidates:
                is_dup = False
                for kept in accepted_candidates:
                    same_cat = (
                        cand["category"].native_category == kept["category"].native_category
                        or (
                            cand["category"].parent_coarse_label is not None
                            and cand["category"].parent_coarse_label == kept["category"].parent_coarse_label
                        )
                    )
                    if not same_cat:
                        continue
                    if _z_overlap_ratio(cand["center_xyz"], cand["size_wlh"], kept["center_xyz"], kept["size_wlh"]) < 0.5:
                        continue
                    iou_bev = _oriented_bev_iou(
                        cand["center_xyz"],
                        cand["size_wlh"],
                        cand["rotation_wxyz"],
                        kept["center_xyz"],
                        kept["size_wlh"],
                        kept["rotation_wxyz"],
                    )
                    if iou_bev >= float(dedup_iou_threshold):
                        is_dup = True
                        break
                if is_dup:
                    duplicate_suppressed_count += 1
                else:
                    accepted_candidates.append(cand)
        else:
            accepted_candidates = parsed_candidates

        frame_boxes: list[CanonicalBoxState] = []
        for idx, cand in enumerate(accepted_candidates):
            cat_rec = cand["category"]
            det_track_id = cand["tracking_id"] or f"det-{model_tag}-f{frame.frame_index:04d}-{idx:04d}"
            review_state = "needs_categorization" if cat_rec.needs_categorization else "unreviewed_draft"
            risk_score = round(min(0.95, max(0.05, 1.0 - float(cand["score"]))), 6)
            box = CanonicalBoxState(
                scene_token=frame.scene_token,
                sample_token=frame.sample_token,
                frame_index=frame.frame_index,
                timestamp_us=frame.timestamp_us,
                track_id=det_track_id,
                category=cat_rec,
                center_xyz=cand["center_xyz"],
                size_wlh=cand["size_wlh"],
                rotation_wxyz=cand["rotation_wxyz"],
                confirmed_anchor=False,
                score=float(cand["score"]),
                visibility="full",
                provenance=ProvenanceRecord(
                    source_kind="detector_prelabel",
                    review_state=review_state,
                    detector_track_id=det_track_id,
                    model_id=model_id.strip(),
                    checkpoint_sha256=checkpoint_sha256,
                    input_sha256=input_sha256,
                    taxonomy_version=taxonomy_version,
                    method_requested=f"detector:{model_id.strip()}",
                    method_used=f"detector:{model_id.strip()}",
                    prediction_version_id=prediction_version_id,
                ),
                uncertainty=UncertaintyRecord(
                    est_pass_prob_095=None,
                    calibration_support="insufficient_evidence",
                    risk_score=risk_score,
                    risk_reasons=("coarse_parent_label",) if cat_rec.granularity == "detector_coarse" else (),
                ),
                attributes={
                    "raw_detection_name": cand["raw_label"],
                    "velocity_xy": cand["velocity_xy"],
                    "source_frame": cand["source_frame"],
                    "detection_index": idx,
                    "prediction_version_id": prediction_version_id,
                    "has_native_tracking_id": bool(cand["tracking_id"]),
                },
            )
            frame_boxes.append(box)
            all_boxes.append(box)
            counts_by_native[cat_rec.native_category] = counts_by_native.get(cat_rec.native_category, 0) + 1
            counts_by_raw[cand["raw_label"]] = counts_by_raw.get(cand["raw_label"], 0) + 1

        boxes_by_sample[sample_token] = frame_boxes
        boxes_by_scene_frame.setdefault(frame.scene_token, {})[frame.frame_index] = frame_boxes

    missing_samples = sorted(set(frame_by_sample.keys()) - seen_expected_samples)
    unknown_samples.sort()
    invalid_geometry_count = (
        invalid_size_count
        + invalid_center_count
        + invalid_quaternion_count
        + invalid_score_count
        + invalid_label_count
    )

    return {
        "prediction_version_id": prediction_version_id,
        "model_id": model_id.strip(),
        "checkpoint_sha256": checkpoint_sha256,
        "input_sha256": input_sha256,
        "taxonomy_version": taxonomy_version,
        "source_path": str(path),
        "source_frame": source_frame,
        "min_score": float(min_score),
        "raw_meta": dict(raw_meta) if raw_meta is not None else None,
        "boxes": all_boxes,
        "boxes_by_scene_frame": boxes_by_scene_frame,
        "boxes_by_sample": boxes_by_sample,
        "counts_by_native_category": dict(sorted(counts_by_native.items())),
        "counts_by_raw_category": dict(sorted(counts_by_raw.items())),
        "audit": {
            "total_raw_detections": total_raw,
            "total_kept_detections": len(all_boxes),
            "filtered_below_min_score": filtered_below_min_score,
            "filtered_by_category": filtered_by_category,
            "duplicate_suppressed_count": duplicate_suppressed_count,
            "invalid_geometry_count": invalid_geometry_count,
            "invalid_size_count": invalid_size_count,
            "invalid_center_count": invalid_center_count,
            "invalid_quaternion_count": invalid_quaternion_count,
            "invalid_score_count": invalid_score_count,
            "invalid_label_count": invalid_label_count,
            "sample_token_mismatches": sample_token_mismatches,
            "timestamp_mismatches": timestamp_mismatches,
            "quaternions_renormalized_count": quaternions_renormalized_count,
            "max_quat_norm_drift": round(max_quat_norm_drift, 12),
            "max_transform_roundtrip_err_m": round(max_transform_roundtrip_err_m, 12),
            "matched_frames_count": len(seen_expected_samples),
            "total_expected_frames": len(frame_by_sample),
            "missing_frame_count": len(missing_samples),
            "missing_frame_sample_tokens": missing_samples,
            "unknown_sample_token_count": len(unknown_samples),
            "unknown_sample_tokens": unknown_samples[:50],
            "empty_detection_frame_count": empty_detection_frames,
            "passed": bool(
                invalid_geometry_count == 0
                and sample_token_mismatches == 0
                and timestamp_mismatches == 0
                and max_transform_roundtrip_err_m < 1e-6
            ),
        },
    }


def verify_khoa_car_replay_parity(
    det_dir: str | Path,
    mini_dataroot: str | Path,
) -> dict[str, Any]:
    """Verify Khoa CenterPoint car detection files against SHA-256 and exact sample/box counts.

    Uses pure sensor/pose tables only (zero annotation file access).
    """
    det_root = Path(det_dir)
    mini_root = Path(mini_dataroot)

    scene_records = load_scene_sensor_records(mini_root, version="v1.0-mini")
    mini_val_names = {"scene-0103", "scene-0916"}
    split_records = {
        "mini_val": [sc for sc in scene_records if sc["name"] in mini_val_names],
        "mini_train": [sc for sc in scene_records if sc["name"] not in mini_val_names],
    }

    provenance_path = det_root / "provenance.json"
    provenance_data: dict[str, Any] | None = None
    provenance_checkpoint_match: bool | None = None
    if provenance_path.is_file():
        provenance_data = json.loads(provenance_path.read_text(encoding="utf-8"))
        provenance_checkpoint_match = (
            str(provenance_data.get("checkpoint_sha256", "")) == KHOA_CHECKPOINT_SHA256
        )

    unfiltered_candidates = list(det_root.glob("*results_nusc*")) + list(det_root.glob("*allclass*"))
    splits_report: dict[str, Any] = {}
    all_passed = True
    total_samples = 0
    total_car_boxes = 0

    for split_name, expected in KHOA_EXPECTED_SPLITS.items():
        fpath = det_root / expected["filename"]
        if not fpath.is_file():
            splits_report[split_name] = {
                "path": str(fpath),
                "exists": False,
                "passed": False,
            }
            all_passed = False
            continue

        actual_sha = sha256_file(fpath)
        sha_match = actual_sha == expected["sha256"]

        raw_audit = load_and_audit_detections(
            fpath,
            split_records[split_name],
            model_id=KHOA_MODEL_ID,
            checkpoint_sha256=KHOA_CHECKPOINT_SHA256,
            min_score=0.05,
            source_frame="global",
            deduplicate=False,
        )
        dedup_audit = load_and_audit_detections(
            fpath,
            split_records[split_name],
            model_id=KHOA_MODEL_ID,
            checkpoint_sha256=KHOA_CHECKPOINT_SHA256,
            min_score=0.05,
            source_frame="global",
            deduplicate=True,
        )

        sample_count = int(raw_audit["audit"]["matched_frames_count"])
        car_box_count = int(raw_audit["counts_by_native_category"].get("vehicle.car", 0))
        sample_match = sample_count == int(expected["expected_samples"])
        box_match = car_box_count == int(expected["expected_boxes"])
        missing_ok = int(raw_audit["audit"]["missing_frame_count"]) == 0
        split_passed = bool(sha_match and sample_match and box_match and missing_ok and raw_audit["audit"]["passed"])
        if not split_passed:
            all_passed = False

        total_samples += sample_count
        total_car_boxes += car_box_count

        splits_report[split_name] = {
            "path": str(fpath),
            "exists": True,
            "sha256": actual_sha,
            "expected_sha256": expected["sha256"],
            "sha256_match": sha_match,
            "sample_count": sample_count,
            "expected_sample_count": expected["expected_samples"],
            "sample_count_match": sample_match,
            "car_box_count": car_box_count,
            "expected_car_box_count": expected["expected_boxes"],
            "box_count_match": box_match,
            "deduplicated_box_count": len(dedup_audit["boxes"]),
            "duplicate_suppressed_count": int(dedup_audit["audit"]["duplicate_suppressed_count"]),
            "missing_frame_count": int(raw_audit["audit"]["missing_frame_count"]),
            "prediction_version_id": raw_audit["prediction_version_id"],
            "audit": raw_audit["audit"],
            "passed": split_passed,
        }

    if provenance_checkpoint_match is False:
        all_passed = False

    return {
        "passed": all_passed,
        "model_id": KHOA_MODEL_ID,
        "checkpoint_sha256": KHOA_CHECKPOINT_SHA256,
        "provenance_present": provenance_data is not None,
        "provenance_checkpoint_match": provenance_checkpoint_match,
        "det_dir": str(det_root),
        "mini_dataroot": str(mini_root),
        "splits": splits_report,
        "total_samples": total_samples,
        "total_car_boxes": total_car_boxes,
        "unfiltered_results_present_locally": len(unfiltered_candidates) > 0,
    }


def _fit_oriented_cluster_lidar(
    pts: Sequence[Vec3],
) -> tuple[Vec3, Vec3, QuatWXYZ]:
    """Fit a minimal-area PCA-oriented 3D bounding box (center, size_wlh, rot_wxyz) in LiDAR frame."""
    n = len(pts)
    inv_n = 1.0 / n
    mx = sum(p[0] for p in pts) * inv_n
    my = sum(p[1] for p in pts) * inv_n
    cxx = 0.0
    cxy = 0.0
    cyy = 0.0
    z_min = pts[0][2]
    z_max = pts[0][2]
    for x, y, z in pts:
        dx = x - mx
        dy = y - my
        cxx += dx * dx
        cxy += dx * dy
        cyy += dy * dy
        if z < z_min:
            z_min = z
        if z > z_max:
            z_max = z

    yaw = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)

    u_min = float("inf")
    u_max = float("-inf")
    v_min = float("inf")
    v_max = float("-inf")
    for x, y, _z in pts:
        dx = x - mx
        dy = y - my
        u = dx * cos_y + dy * sin_y
        v = -dx * sin_y + dy * cos_y
        if u < u_min:
            u_min = u
        if u > u_max:
            u_max = u
        if v < v_min:
            v_min = v
        if v > v_max:
            v_max = v

    cu = 0.5 * (u_min + u_max)
    cv = 0.5 * (v_min + v_max)
    cx = mx + cu * cos_y - cv * sin_y
    cy = my + cu * sin_y + cv * cos_y
    cz = 0.5 * (z_min + z_max)

    length = max(0.45, u_max - u_min)
    width = max(0.35, v_max - v_min)
    height = max(0.40, z_max - z_min)
    if width > length:
        width, length = length, width
        yaw = math.remainder(yaw + 0.5 * math.pi, 2.0 * math.pi)

    return (cx, cy, cz), (width, length, height), quat_from_yaw(yaw)


def generate_class_agnostic_lidar_proposals(
    frame: Any,
    pcd_path: str | Path,
    existing_boxes: Sequence[Any] = (),
    *,
    ground_z_offset: float = -1.55,
    voxel_m: float = 0.55,
    min_points: int = 8,
    max_proposals: int = 40,
    max_range_m: float = 55.0,
    min_range_m: float = 2.0,
    max_z_m: float = 4.0,
    existing_iou_suppress: float = 0.20,
    existing_center_suppress_m: float = 1.5,
) -> dict[str, Any]:
    """Pure-stdlib 3D voxel connected-component foreground clusterer on a real .pcd.bin file.

    Returns class-agnostic ``CanonicalBoxState`` proposals (``native_category="proposal.class_agnostic"``,
    ``granularity="class_agnostic"``, ``needs_categorization=True``) along with sparsity,
    merged-cluster, and duplicate-suppression diagnostics. Zero GT access.
    """
    norm_frame = _normalize_single_frame(frame)
    path = Path(pcd_path)
    if not path.is_file():
        raise FileNotFoundError(f"LiDAR point cloud not found: {path}")
    if voxel_m <= 0.0:
        raise ValueError(f"voxel_m must be positive, got {voxel_m}")
    if min_points < 1:
        raise ValueError(f"min_points must be >= 1, got {min_points}")

    pcd_sha = sha256_file(path)
    pred_ver = compute_prediction_version_id(
        model_id="lidar_cc_v1_stdlib",
        checkpoint_sha256=None,
        input_sha256=pcd_sha,
        taxonomy_version=TAXONOMY_VERSION,
    )

    all_pts = read_pcd_bin_xyz(path, stride=1)
    points_processed = len(all_pts)

    r_min_sq = float(min_range_m) ** 2
    r_max_sq = float(max_range_m) ** 2
    inv_voxel = 1.0 / float(voxel_m)

    # Outlier-safe local 5m x 5m ground estimation so sloped roads/ramps (e.g., Boston Seaport)
    # retain downhill objects and reject uphill road rings while honoring ground_z_offset on flat ground.
    cell_size = 5.0
    inv_cell = 1.0 / cell_size
    g_lo = ground_z_offset - 1.8
    g_hi = ground_z_offset + 1.6
    clearance = max(0.24, ground_z_offset + 1.84) if ground_z_offset < -0.5 else 0.28
    cell_zs: dict[tuple[int, int], list[float]] = {}
    in_range_pts: list[Vec3] = []
    for x, y, z in all_pts:
        r_sq = x * x + y * y
        if r_sq < r_min_sq or r_sq > r_max_sq or z >= max_z_m or z < g_lo:
            continue
        in_range_pts.append((x, y, z))
        if z <= g_hi:
            ck = (math.floor(x * inv_cell), math.floor(y * inv_cell))
            cell_zs.setdefault(ck, []).append(z)

    cell_ground_thresh: dict[tuple[int, int], float] = {}
    if ground_z_offset < -0.5:
        for ck, zs in cell_zs.items():
            if len(zs) >= 4:
                zs.sort()
                # 10th percentile avoids multipath outliers below the road surface
                g_est = zs[max(0, int(0.10 * len(zs)))]
                cell_ground_thresh[ck] = g_est + clearance

    voxels: dict[tuple[int, int, int], list[Vec3]] = {}
    fg_count = 0
    for x, y, z in in_range_pts:
        ck = (math.floor(x * inv_cell), math.floor(y * inv_cell))
        z_thresh = cell_ground_thresh.get(ck, ground_z_offset)
        if z <= z_thresh:
            continue
        fg_count += 1
        key = (
            math.floor(x * inv_voxel),
            math.floor(y * inv_voxel),
            math.floor(z * inv_voxel),
        )
        voxels.setdefault(key, []).append((x, y, z))

    neighbors_26 = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    visited: set[tuple[int, int, int]] = set()
    raw_clusters = 0
    point_sparsity_count = 0
    merged_cluster_candidates = 0
    background_wall_filtered_count = 0
    candidates: list[dict[str, Any]] = []

    for start_key in voxels:
        if start_key in visited:
            continue
        raw_clusters += 1
        visited.add(start_key)
        queue: deque[tuple[int, int, int]] = deque([start_key])
        comp_pts: list[Vec3] = []
        comp_voxels = 0
        while queue:
            vx, vy, vz = queue.popleft()
            comp_voxels += 1
            comp_pts.extend(voxels[(vx, vy, vz)])
            for dx, dy, dz in neighbors_26:
                nk = (vx + dx, vy + dy, vz + dz)
                if nk in voxels and nk not in visited:
                    visited.add(nk)
                    queue.append(nk)

        n_pts = len(comp_pts)
        if n_pts < min_points:
            if n_pts >= 2:
                point_sparsity_count += 1
            continue

        c_l, s_wlh, q_l = _fit_oriented_cluster_lidar(comp_pts)
        w, l, h = s_wlh
        # Filter flat road patches
        if h < 0.25 and max(w, l) > 3.0:
            background_wall_filtered_count += 1
            continue

        is_merged = (l > 8.5) or (w > 4.2 and l > 4.2)
        if is_merged:
            merged_cluster_candidates += 1
        # Filter huge building walls / facades (> 16m span)
        if l > 16.0 or w > 12.0:
            background_wall_filtered_count += 1
            continue

        c_g, q_g = box_lidar_to_global(c_l, q_l, norm_frame.lidar_calib, norm_frame.lidar_ego_pose)
        candidates.append(
            {
                "center_xyz": c_g,
                "size_wlh": s_wlh,
                "rotation_wxyz": q_g,
                "n_pts": n_pts,
                "n_voxels": comp_voxels,
                "is_merged": is_merged,
            }
        )

    candidates.sort(
        key=lambda c: (
            -c["n_pts"],
            c["center_xyz"][0],
            c["center_xyz"][1],
            c["center_xyz"][2],
        )
    )

    existing_geoms = [g for g in (_extract_box_geom(b) for b in existing_boxes) if g is not None]
    duplicate_suppressed_count = 0
    kept_candidates: list[dict[str, Any]] = []

    for cand in candidates:
        c_g = cand["center_xyz"]
        s_g = cand["size_wlh"]
        q_g = cand["rotation_wxyz"]

        suppressed = False
        for ec, es, eq in existing_geoms:
            if _z_overlap_ratio(c_g, s_g, ec, es) > 0.15:
                dist_xy = math.hypot(c_g[0] - ec[0], c_g[1] - ec[1])
                if dist_xy <= existing_center_suppress_m:
                    suppressed = True
                    break
                bev_iou, containment = _oriented_bev_overlap_metrics(c_g, s_g, q_g, ec, es, eq)
                if bev_iou >= existing_iou_suppress or containment >= 0.50:
                    suppressed = True
                    break
        if suppressed:
            duplicate_suppressed_count += 1
            continue

        for prev in kept_candidates:
            if _z_overlap_ratio(c_g, s_g, prev["center_xyz"], prev["size_wlh"]) > 0.20:
                if _oriented_bev_iou(c_g, s_g, q_g, prev["center_xyz"], prev["size_wlh"], prev["rotation_wxyz"]) >= 0.40:
                    suppressed = True
                    break
        if suppressed:
            duplicate_suppressed_count += 1
            continue

        kept_candidates.append(cand)
        if len(kept_candidates) >= int(max_proposals):
            break

    cat_rec = resolve_category(CLASS_AGNOSTIC_CATEGORY)
    proposals: list[CanonicalBoxState] = []
    for idx, cand in enumerate(kept_candidates):
        n_pts = int(cand["n_pts"])
        score = round(min(0.95, 0.25 + 0.70 * (1.0 - math.exp(-n_pts / 40.0))), 4)
        reasons: list[str] = ["needs_categorization"]
        if n_pts < 20:
            reasons.append("sparse_lidar_points")
        if cand["is_merged"]:
            reasons.append("merged_cluster_candidate")
        risk = round(min(0.95, max(0.30, 0.85 - 0.45 * score + (0.15 if cand["is_merged"] else 0.0))), 6)
        tid = f"lidar-prop-f{norm_frame.frame_index:04d}-{idx + 1:03d}"
        proposals.append(
            CanonicalBoxState(
                scene_token=norm_frame.scene_token,
                sample_token=norm_frame.sample_token,
                frame_index=norm_frame.frame_index,
                timestamp_us=norm_frame.timestamp_us,
                track_id=tid,
                category=cat_rec,
                center_xyz=cand["center_xyz"],
                size_wlh=cand["size_wlh"],
                rotation_wxyz=cand["rotation_wxyz"],
                confirmed_anchor=False,
                score=score,
                visibility="partial" if n_pts < 20 else "full",
                provenance=ProvenanceRecord(
                    source_kind="lidar_proposal",
                    review_state="needs_categorization",
                    detector_track_id=tid,
                    model_id="lidar_cc_v1_stdlib",
                    checkpoint_sha256=None,
                    input_sha256=pcd_sha,
                    taxonomy_version=TAXONOMY_VERSION,
                    method_requested="lidar_class_agnostic_cc",
                    method_used="lidar_class_agnostic_cc",
                    prediction_version_id=pred_ver,
                ),
                uncertainty=UncertaintyRecord(
                    est_pass_prob_095=None,
                    calibration_support="insufficient_evidence",
                    risk_score=risk,
                    risk_reasons=tuple(reasons),
                    lidar_point_count=n_pts,
                ),
                attributes={
                    "lidar_point_count": n_pts,
                    "cluster_voxel_count": int(cand["n_voxels"]),
                    "is_merged_candidate": bool(cand["is_merged"]),
                    "source_pcd": path.name,
                    "prediction_version_id": pred_ver,
                },
            )
        )

    diagnostics = {
        "points_processed": points_processed,
        "foreground_points": fg_count,
        "occupied_voxels": len(voxels),
        "raw_clusters": raw_clusters,
        "point_sparsity_count": point_sparsity_count,
        "merged_cluster_candidates": merged_cluster_candidates,
        "duplicate_suppressed_count": duplicate_suppressed_count,
        "background_wall_filtered_count": background_wall_filtered_count,
        "proposals_returned": len(proposals),
    }
    return {
        "proposals": proposals,
        "prediction_version_id": pred_ver,
        "input_sha256": pcd_sha,
        "diagnostics": diagnostics,
        "points_processed": points_processed,
        "point_sparsity_count": point_sparsity_count,
        "merged_cluster_candidates": merged_cluster_candidates,
        "duplicate_suppressed_count": duplicate_suppressed_count,
    }
