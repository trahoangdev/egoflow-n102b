"""NuScenes ingest, lossless pre-label parsing, full-precision export, re-import, and offline eval."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

from n1_02b.contract import (
    QuatWXYZ,
    Vec3,
    box_global_to_lidar,
    box_lidar_to_global,
    quat_from_yaw,
    quat_normalize,
    yaw_from_quat,
)
from n1_02b.metrics import box_3d_iou, oriented_bev_iou
from n1_02b.nuscenes_mini import NuScenesMiniDataset, load_scene_sensor_records
from n1_02b.production_contract import (
    CATEGORY_GRANULARITIES,
    CONTRACT_VERSION,
    REVIEW_STATES,
    TAXONOMY_VERSION,
    VISIBILITY_STATES,
    CategoryRecord,
    elapsed_seconds_from_start,
)
from n1_02b.store import (
    AbsenceIntervalRecord,
    AuditEventRecord,
    BoxRecord,
    QaIssueRecord,
    SceneRecord,
    StoredFrame,
    StudioStore,
)
from n1_02b import taxonomy as _taxonomy
from n1_02b.taxonomy import CLASSES, normalize_class_name, try_normalize_class_name

DEFAULT_EVAL_IOU_GATES: dict[str, float] = {
    "car": 0.7,
    "truck": 0.7,
    "bus": 0.7,
    "pedestrian": 0.5,
    "motorcycle": 0.5,
    "bicycle": 0.5,
    "barrier": 0.5,
    "traffic_cone": 0.5,
}

_ALL_23_NATIVE_CATEGORIES: frozenset[str] = frozenset(
    {
        "animal",
        "human.pedestrian.adult",
        "human.pedestrian.child",
        "human.pedestrian.construction_worker",
        "human.pedestrian.personal_mobility",
        "human.pedestrian.police_officer",
        "human.pedestrian.stroller",
        "human.pedestrian.wheelchair",
        "movable_object.barrier",
        "movable_object.debris",
        "movable_object.pushable_pullable",
        "movable_object.trafficcone",
        "static_object.bicycle_rack",
        "vehicle.bicycle",
        "vehicle.bus.bendy",
        "vehicle.bus.rigid",
        "vehicle.car",
        "vehicle.construction",
        "vehicle.emergency.ambulance",
        "vehicle.emergency.police",
        "vehicle.motorcycle",
        "vehicle.trailer",
        "vehicle.truck",
    }
)

_AMBIGUOUS_COARSE_PARENTS: frozenset[str] = frozenset({"pedestrian", "bus"})
_COARSE_TO_PROJECT: dict[str, str] = {
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "trailer": "truck",
    "construction_vehicle": "truck",
    "pedestrian": "pedestrian",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "traffic_cone": "traffic_cone",
    "barrier": "barrier",
}
_COARSE_UNAMBIGUOUS_TO_NATIVE: dict[str, str] = {
    "car": "vehicle.car",
    "truck": "vehicle.truck",
    "trailer": "vehicle.trailer",
    "construction_vehicle": "vehicle.construction",
    "motorcycle": "vehicle.motorcycle",
    "bicycle": "vehicle.bicycle",
    "traffic_cone": "movable_object.trafficcone",
    "trafficcone": "movable_object.trafficcone",
    "cone": "movable_object.trafficcone",
    "barrier": "movable_object.barrier",
    "sedan": "vehicle.car",
    "suv": "vehicle.car",
    "moto": "vehicle.motorcycle",
    "motorbike": "vehicle.motorcycle",
    "bike": "vehicle.bicycle",
    "cyclist": "vehicle.bicycle",
}


def resolve_category_lossless(
    raw_category: str,
    *,
    confirmed_fine: bool = False,
    explicit_granularity: str | None = None,
) -> CategoryRecord:
    """Resolve any native 23-class, coarse parent, class-agnostic, or custom category losslessly.

    Delegates to ``n1_02b.taxonomy.resolve_category`` once WP1 exports it, with an identical
    contract-compliant fallback. NEVER promotes coarse ``pedestrian`` or ``bus`` to an invented
    fine subtype.
    """
    raw = str(raw_category or "").strip()
    if not raw:
        raise ValueError(f"Category must be non-empty, got {raw_category!r}")

    low = raw.lower()
    # Hard guard: ambiguous coarse parent labels must never be promoted to fine subtypes
    if low in _AMBIGUOUS_COARSE_PARENTS and not confirmed_fine:
        return CategoryRecord(
            native_category=low,
            project_class=low,
            granularity="detector_coarse",
            needs_categorization=False,
            parent_coarse_label=low,
        )

    wp1_resolver = getattr(_taxonomy, "resolve_category", None)
    if callable(wp1_resolver):
        rec = wp1_resolver(raw, confirmed_fine=confirmed_fine)
        if explicit_granularity and explicit_granularity in CATEGORY_GRANULARITIES:
            # Preserve explicit granularity unless it would contradict coarse/agnostic safety
            if rec.native_category not in _AMBIGUOUS_COARSE_PARENTS and rec.granularity != "class_agnostic":
                return CategoryRecord(
                    native_category=rec.native_category,
                    project_class=rec.project_class,
                    granularity=explicit_granularity,
                    needs_categorization=(explicit_granularity == "class_agnostic"),
                    parent_coarse_label=rec.parent_coarse_label,
                )
        return rec

    if low in ("proposal.class_agnostic", "unknown_object", "class_agnostic"):
        return CategoryRecord(
            native_category="proposal.class_agnostic",
            project_class="custom",
            granularity="class_agnostic",
            needs_categorization=True,
            parent_coarse_label=None,
        )

    if low in _ALL_23_NATIVE_CATEGORIES:
        proj = try_normalize_class_name(low)
        if proj is None:
            if low == "animal":
                proj = "animal"
            elif low == "static_object.bicycle_rack":
                proj = "bicycle_rack"
            else:
                proj = "custom"
        parent = None
        if low.startswith("human.pedestrian."):
            parent = "pedestrian"
        elif low.startswith("vehicle.bus."):
            parent = "bus"
        elif proj in _COARSE_TO_PROJECT:
            parent = proj
        return CategoryRecord(
            native_category=low,
            project_class=proj,
            granularity="fine_confirmed",
            needs_categorization=False,
            parent_coarse_label=parent,
        )

    if low in ("ped", "person") and not confirmed_fine:
        return CategoryRecord(
            native_category="pedestrian",
            project_class="pedestrian",
            granularity="detector_coarse",
            needs_categorization=False,
            parent_coarse_label="pedestrian",
        )

    if low in _COARSE_UNAMBIGUOUS_TO_NATIVE:
        native = _COARSE_UNAMBIGUOUS_TO_NATIVE[low]
        proj = try_normalize_class_name(low) or try_normalize_class_name(native) or "custom"
        gran = (
            explicit_granularity
            if explicit_granularity in CATEGORY_GRANULARITIES
            else ("fine_confirmed" if confirmed_fine else "detector_coarse")
        )
        return CategoryRecord(
            native_category=native,
            project_class=proj,
            granularity=gran,
            needs_categorization=False,
            parent_coarse_label=_COARSE_TO_PROJECT.get(low, proj),
        )

    # Arbitrary unknown / future category preserved losslessly
    gran = (
        explicit_granularity
        if explicit_granularity in CATEGORY_GRANULARITIES
        else "custom_unknown"
    )
    proj = try_normalize_class_name(raw) or "custom"
    return CategoryRecord(
        native_category=raw,
        project_class=proj,
        granularity=gran,
        needs_categorization=(gran == "class_agnostic"),
        parent_coarse_label=None,
    )


def ingest_nuscenes_into_store(
    store: StudioStore,
    dataroot: str | Path,
    *,
    version: str = "v1.0-mini",
    batch_name: str | None = None,
    scene_names: Sequence[str] | None = None,
    source_type: str = "nuscenes",
) -> dict[str, Any]:
    """Ingest nuScenes sensor/pose tables into SQLite without loading sample_annotation.json."""
    root = Path(dataroot).expanduser().resolve()
    records = load_scene_sensor_records(root, version=version, scene_names=scene_names)
    if not records:
        return {"batch_id": None, "ingested": [], "skipped": []}

    pending = [sc for sc in records if store.get_scene(sc["scene_token"]) is None]
    skipped = [
        {"scene_token": sc["scene_token"], "name": sc["name"]}
        for sc in records
        if store.get_scene(sc["scene_token"]) is not None
    ]

    batch_id: str | None = None
    ingested: list[dict[str, Any]] = []
    if pending:
        batch_id = f"batch_{uuid.uuid4().hex[:10]}"
        bname = batch_name or f"{root.name} ({version})"
        store.insert_batch(
            batch_id=batch_id,
            name=bname,
            source_type=source_type,
            source_path=str(root),
        )
        for sc in pending:
            if store.get_scene_by_name(sc["name"]) is not None:
                skipped.append({"scene_token": sc["scene_token"], "name": sc["name"]})
                continue
            scene_rec = store.insert_scene_with_frames(
                scene_token=sc["scene_token"],
                batch_id=batch_id,
                name=sc["name"],
                description=sc["description"],
                dataroot=str(root),
                frames=sc["frames"],
                status="todo",
            )
            store.append_event(
                scene_token=scene_rec.scene_token,
                revision=1,
                role="system",
                actor="system",
                action="ingest",
                summary=f"Ingested {scene_rec.name} ({scene_rec.frame_count} frames)",
                payload={"source_type": source_type, "version": version},
            )
            ingested.append({"scene_token": scene_rec.scene_token, "name": scene_rec.name})

    return {"batch_id": batch_id, "ingested": ingested, "skipped": skipped}


def _extract_rotation_wxyz(item: Mapping[str, Any]) -> QuatWXYZ:
    if "rotation_wxyz" in item and item["rotation_wxyz"] is not None:
        q = item["rotation_wxyz"]
        return quat_normalize((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
    if "rotation" in item and item["rotation"] is not None:
        q = item["rotation"]
        return quat_normalize((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
    if "yaw_rad" in item and item["yaw_rad"] is not None:
        return quat_from_yaw(float(item["yaw_rad"]))
    if "yaw_deg" in item and item["yaw_deg"] is not None:
        return quat_from_yaw(math.radians(float(item["yaw_deg"])))
    raise ValueError("Pre-label item missing rotation_wxyz, rotation, yaw_rad, or yaw_deg")


def _normalize_standard_item(item: Mapping[str, Any]) -> dict[str, Any]:
    raw_native = item.get("nuscenes_category") or item.get("category_name")
    raw_class = item.get("class_name") or item.get("name")
    raw_cat = raw_native or raw_class
    if not raw_cat:
        raise ValueError("Pre-label item missing class_name or category_name")

    raw_attrs = dict(item.get("attributes") or {})
    explicit_gran = item.get("granularity") or raw_attrs.get("granularity")
    cat_rec = resolve_category_lossless(
        str(raw_cat),
        confirmed_fine=(explicit_gran == "fine_confirmed"),
        explicit_granularity=str(explicit_gran) if explicit_gran else None,
    )

    center = item.get("center_xyz") if item.get("center_xyz") is not None else item.get("translation")
    size = item.get("size_wlh") if item.get("size_wlh") is not None else item.get("size")
    if not isinstance(center, (list, tuple)) or len(center) != 3:
        raise ValueError(f"Invalid center_xyz/translation: {center!r}")
    if not isinstance(size, (list, tuple)) or len(size) != 3:
        raise ValueError(f"Invalid size_wlh/size: {size!r}")
    c_xyz = (float(center[0]), float(center[1]), float(center[2]))
    s_wlh = (float(size[0]), float(size[1]), float(size[2]))
    if not all(math.isfinite(v) for v in (*c_xyz, *s_wlh)) or any(v <= 0.0 for v in s_wlh):
        raise ValueError(f"Non-finite center or non-positive size in pre-label item: {item!r}")

    track_id = str(item.get("track_id") or item.get("tracking_id") or item.get("instance_token") or "").strip()
    if not track_id:
        raise ValueError("Pre-label item missing track_id")

    coord_frame = str(item.get("frame") or item.get("coordinate_frame") or "global").strip().lower()
    if coord_frame not in ("global", "lidar"):
        raise ValueError(f"Unsupported pre-label coordinate frame: {coord_frame!r}")

    score_raw = item.get("score")
    if score_raw is None:
        score_raw = item.get("tracking_score", item.get("detection_score"))
    score = float(score_raw) if score_raw is not None else None
    if score is not None and not math.isfinite(score):
        raise ValueError(f"Non-finite pre-label score: {score_raw!r}")

    # Enrich attributes losslessly with granularity, visibility, detector_track_id, review_state
    raw_attrs["granularity"] = cat_rec.granularity
    raw_attrs["needs_categorization"] = cat_rec.needs_categorization
    if cat_rec.parent_coarse_label is not None:
        raw_attrs.setdefault("parent_coarse_label", cat_rec.parent_coarse_label)
    if item.get("detector_track_id"):
        raw_attrs["detector_track_id"] = str(item["detector_track_id"])
    elif "detector_track_id" not in raw_attrs and item.get("tracking_id"):
        raw_attrs["detector_track_id"] = str(item["tracking_id"])
    vis = item.get("visibility") or raw_attrs.get("visibility")
    if isinstance(vis, str) and vis in VISIBILITY_STATES:
        raw_attrs["visibility"] = vis
    review_state = item.get("review_state") or raw_attrs.get("review_state")
    if isinstance(review_state, str) and review_state in REVIEW_STATES:
        raw_attrs["review_state"] = review_state
    else:
        raw_attrs["review_state"] = (
            "needs_categorization" if cat_rec.needs_categorization else "unreviewed_draft"
        )
    if isinstance(item.get("provenance"), Mapping):
        raw_attrs["provenance"] = dict(item["provenance"])
    if isinstance(item.get("uncertainty"), Mapping):
        raw_attrs["uncertainty"] = dict(item["uncertainty"])

    return {
        "sample_token": str(item["sample_token"]) if item.get("sample_token") else None,
        "frame_index": int(item["frame_index"]) if item.get("frame_index") is not None else None,
        "track_id": track_id,
        "class_name": cat_rec.project_class,
        "nuscenes_category": cat_rec.native_category,
        "granularity": cat_rec.granularity,
        "needs_categorization": cat_rec.needs_categorization,
        "frame": coord_frame,
        "center_xyz": c_xyz,
        "size_wlh": s_wlh,
        "rotation_wxyz": _extract_rotation_wxyz(item),
        "score": score,
        "attributes": raw_attrs,
    }


def parse_prelabel_payload(
    payload: Any,
    *,
    default_scene_name: str | None = None,
) -> dict[str, Any]:
    """Parse Format A (standard scenes/annotations) or Format B (nuScenes results) pre-labels."""
    by_scene: dict[str, list[dict[str, Any]]] = {}
    by_sample_token: dict[str, list[dict[str, Any]]] = {}

    if isinstance(payload, dict) and isinstance(payload.get("results"), dict):
        for stoken, items in payload["results"].items():
            if not isinstance(items, list):
                raise ValueError(f"Expected list under results[{stoken!r}]")
            for idx, raw in enumerate(items):
                if not isinstance(raw, dict):
                    raise ValueError(f"Expected dict at results[{stoken!r}][{idx}]")
                enriched = dict(raw)
                enriched.setdefault("sample_token", stoken)
                native_tid = (
                    raw.get("track_id")
                    or raw.get("tracking_id")
                    or raw.get("instance_token")
                )
                det_tid = str(native_tid).strip() if native_tid else f"det-{stoken[:8]}-{idx}"
                if "track_id" not in enriched:
                    enriched["track_id"] = det_tid
                enriched.setdefault("detector_track_id", det_tid)
                attrs_in = dict(enriched.get("attributes") or {})
                attrs_in.setdefault("has_native_tracking_id", bool(native_tid))
                if raw.get("velocity") is not None and "velocity_xy" not in attrs_in:
                    vel_raw = raw.get("velocity")
                    if isinstance(vel_raw, (list, tuple)) and len(vel_raw) >= 2:
                        try:
                            vx, vy = float(vel_raw[0]), float(vel_raw[1])
                            if math.isfinite(vx) and math.isfinite(vy):
                                attrs_in["velocity_xy"] = [vx, vy]
                        except (TypeError, ValueError):
                            pass
                enriched["attributes"] = attrs_in
                if "category_name" not in enriched and "nuscenes_category" not in enriched:
                    det_name = raw.get("tracking_name") or raw.get("detection_name") or raw.get("class_name")
                    if det_name:
                        enriched["category_name"] = det_name
                norm = _normalize_standard_item(enriched)
                by_sample_token.setdefault(stoken, []).append(norm)
        return {
            "format": "nuscenes_results",
            "by_scene": by_scene,
            "by_sample_token": by_sample_token,
        }

    if isinstance(payload, dict) and isinstance(payload.get("scenes"), dict):
        for scene_key, items in payload["scenes"].items():
            if not isinstance(items, list):
                raise ValueError(f"Expected list under scenes[{scene_key!r}]")
            out_list: list[dict[str, Any]] = []
            for raw in items:
                if not isinstance(raw, dict):
                    raise ValueError(f"Expected dict in scenes[{scene_key!r}]")
                out_list.append(_normalize_standard_item(raw))
            by_scene[str(scene_key)] = out_list
        return {
            "format": "standard",
            "by_scene": by_scene,
            "by_sample_token": by_sample_token,
        }

    raw_list: list[Any] | None = None
    if isinstance(payload, dict) and isinstance(payload.get("annotations"), list):
        raw_list = payload["annotations"]
    elif isinstance(payload, list):
        raw_list = payload

    if raw_list is not None:
        for raw in raw_list:
            if not isinstance(raw, dict):
                raise ValueError("Pre-label annotation item must be an object")
            norm = _normalize_standard_item(raw)
            scene_key = (
                raw.get("scene_name")
                or raw.get("scene_token")
                or default_scene_name
            )
            if scene_key:
                by_scene.setdefault(str(scene_key), []).append(norm)
            elif norm["sample_token"]:
                by_sample_token.setdefault(norm["sample_token"], []).append(norm)
            else:
                raise ValueError("Pre-label item needs scene_name/scene_token or default_scene_name")
        return {
            "format": "standard",
            "by_scene": by_scene,
            "by_sample_token": by_sample_token,
        }

    raise ValueError("Unrecognized pre-label JSON structure (expected 'scenes', 'annotations', 'results', or list)")


def resolve_prelabel_box_global(
    item: dict[str, Any],
    frame: StoredFrame,
) -> tuple[Vec3, QuatWXYZ]:
    """Convert a parsed pre-label box into nuScenes Global coordinates."""
    if item["frame"] == "lidar":
        return box_lidar_to_global(
            item["center_xyz"],
            item["rotation_wxyz"],
            frame.lidar_calib,
            frame.lidar_ego_pose,
        )
    return item["center_xyz"], quat_normalize(item["rotation_wxyz"])


def _review_summary(boxes: Sequence[BoxRecord]) -> dict[str, int]:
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


def _serialize_frame_pose_meta(fr: StoredFrame, scene_start_ts: int) -> dict[str, Any]:
    return {
        "frame_index": fr.frame_index,
        "sample_token": fr.sample_token,
        "timestamp_us": fr.timestamp_us,
        "elapsed_s": round(elapsed_seconds_from_start(fr.timestamp_us, scene_start_ts), 6),
        "lidar_filename": fr.lidar_filename,
        "lidar_calib": {
            "translation": [float(v) for v in fr.lidar_calib.translation_xyz],
            "rotation": [float(v) for v in fr.lidar_calib.rotation_wxyz],
        },
        "lidar_ego_pose": {
            "translation": [float(v) for v in fr.lidar_ego_pose.translation_xyz],
            "rotation": [float(v) for v in fr.lidar_ego_pose.rotation_wxyz],
        },
        "cameras": dict(fr.cameras),
    }


def build_export_payload(
    scene: SceneRecord,
    frames: Sequence[StoredFrame],
    boxes: Sequence[BoxRecord],
    issues: Sequence[QaIssueRecord],
    events: Sequence[AuditEventRecord],
    metrics: dict[str, Any],
    *,
    fmt: str = "standard",
    absence_intervals: Sequence[AbsenceIntervalRecord] = (),
) -> tuple[dict[str, Any], str]:
    """Serialize scene annotations into full-precision lossless 'standard', 'nuscenes', or 'audit' format + SHA-256."""
    if fmt not in ("standard", "nuscenes", "audit"):
        raise ValueError(f"Unsupported export format: {fmt!r}")

    open_blockers = sum(1 for iss in issues if iss.status == "open" and iss.severity == "blocker")
    release_ready = scene.status in ("approved", "exported") and open_blockers == 0
    ordered_frames = sorted(frames, key=lambda f: f.frame_index)
    scene_start_ts = ordered_frames[0].timestamp_us if ordered_frames else 0
    absences_list = [ab.to_dict() for ab in sorted(absence_intervals, key=lambda a: (a.track_id, a.start_frame, a.end_frame))]
    rev_summary = _review_summary(boxes)

    if fmt == "audit":
        payload: dict[str, Any] = {
            "schema_version": "audit-1.0",
            "format_version": "2.0",
            "contract_version": CONTRACT_VERSION,
            "taxonomy_version": TAXONOMY_VERSION,
            "release_ready": release_ready,
            "scene": scene.to_dict(),
            "metrics": metrics,
            "review_summary": rev_summary,
            "absence_intervals": absences_list,
            "issues": [iss.to_dict() for iss in issues],
            "events": [ev.to_dict() for ev in events],
        }
    elif fmt == "nuscenes":
        tracks_seen: dict[str, dict[str, Any]] = {}
        sorted_boxes = sorted(boxes, key=lambda b: (b.frame_index, b.track_id))
        sample_annotations: list[dict[str, Any]] = []
        for b in sorted_boxes:
            tracks_seen.setdefault(
                b.track_id,
                {
                    "instance_token": b.track_id,
                    "track_id": b.track_id,
                    "category_name": b.nuscenes_category,
                    "class_name": b.class_name,
                    "granularity": b.granularity,
                    "needs_categorization": b.needs_categorization,
                },
            )
            q_norm = quat_normalize(b.rotation_wxyz)
            rs = b.review_state
            sample_annotations.append(
                {
                    "token": f"{b.scene_token[:8]}-{b.frame_index:04d}-{b.track_id}",
                    "sample_token": b.sample_token,
                    "frame_index": b.frame_index,
                    "timestamp_us": b.timestamp_us,
                    "instance_token": b.track_id,
                    "track_id": b.track_id,
                    "category_name": b.nuscenes_category,
                    "class_name": b.class_name,
                    "nuscenes_category": b.nuscenes_category,
                    "granularity": b.granularity,
                    "needs_categorization": b.needs_categorization,
                    "translation": [float(v) for v in b.center_xyz],
                    "size": [float(v) for v in b.size_wlh],
                    "rotation": [float(v) for v in q_norm],
                    "source": b.source,
                    "review_state": rs,
                    "is_reviewed": rs in ("confirmed", "reviewed_accepted"),
                    "method_used": b.method_used,
                    "source_anchors": list(b.source_anchors),
                    "score": b.score,
                    "visibility": b.visibility,
                    "detector_track_id": b.detector_track_id,
                    "provenance": b.provenance,
                    "uncertainty": b.uncertainty,
                    "attributes": dict(b.attributes),
                }
            )
        payload = {
            "schema_version": "nuscenes-compat-1.0",
            "format_version": "2.0",
            "contract_version": CONTRACT_VERSION,
            "taxonomy_version": TAXONOMY_VERSION,
            "release_ready": release_ready,
            "scene_token": scene.scene_token,
            "scene_name": scene.name,
            "scene": scene.to_dict(),
            "revision": scene.revision,
            "review_summary": rev_summary,
            "frames": [_serialize_frame_pose_meta(fr, scene_start_ts) for fr in ordered_frames],
            "absence_intervals": absences_list,
            "instances": [tracks_seen[tid] for tid in sorted(tracks_seen)],
            "sample_annotations": sample_annotations,
        }
    else:
        boxes_by_frame: dict[int, list[BoxRecord]] = {}
        absences_by_track: dict[str, list[dict[str, Any]]] = {}
        for ab_d in absences_list:
            absences_by_track.setdefault(ab_d["track_id"], []).append(ab_d)

        tracks_meta: dict[str, dict[str, Any]] = {}
        for b in sorted(boxes, key=lambda item: (item.frame_index, item.track_id)):
            boxes_by_frame.setdefault(b.frame_index, []).append(b)
            t = tracks_meta.setdefault(
                b.track_id,
                {
                    "track_id": b.track_id,
                    "class_name": b.class_name,
                    "nuscenes_category": b.nuscenes_category,
                    "granularity": b.granularity,
                    "needs_categorization": b.needs_categorization,
                    "detector_track_ids": [],
                    "frame_count": 0,
                    "keyframe_count": 0,
                    "reviewed_count": 0,
                    "draft_count": 0,
                    "first_frame": b.frame_index,
                    "last_frame": b.frame_index,
                    "absence_intervals": absences_by_track.get(b.track_id, []),
                },
            )
            t["frame_count"] += 1
            if b.source == "keyframe":
                t["keyframe_count"] += 1
            if b.review_state in ("confirmed", "reviewed_accepted"):
                t["reviewed_count"] += 1
            elif b.review_state in ("unreviewed_draft", "needs_categorization"):
                t["draft_count"] += 1
            if b.detector_track_id and b.detector_track_id not in t["detector_track_ids"]:
                t["detector_track_ids"].append(b.detector_track_id)
            t["last_frame"] = max(t["last_frame"], b.frame_index)

        frame_entries: list[dict[str, Any]] = []
        for fr in ordered_frames:
            f_boxes: list[dict[str, Any]] = []
            for b in boxes_by_frame.get(fr.frame_index, []):
                q_norm = quat_normalize(b.rotation_wxyz)
                c_lidar, q_lidar = box_global_to_lidar(
                    b.center_xyz, q_norm, fr.lidar_calib, fr.lidar_ego_pose
                )
                rs = b.review_state
                f_boxes.append(
                    {
                        "track_id": b.track_id,
                        "frame_index": b.frame_index,
                        "sample_token": b.sample_token,
                        "timestamp_us": b.timestamp_us,
                        "class_name": b.class_name,
                        "nuscenes_category": b.nuscenes_category,
                        "granularity": b.granularity,
                        "needs_categorization": b.needs_categorization,
                        "source": b.source,
                        "review_state": rs,
                        "is_reviewed": rs in ("confirmed", "reviewed_accepted"),
                        "method_used": b.method_used,
                        "source_anchors": list(b.source_anchors),
                        "center_xyz": [float(v) for v in b.center_xyz],
                        "size_wlh": [float(v) for v in b.size_wlh],
                        "rotation_wxyz": [float(v) for v in q_norm],
                        "center_lidar_xyz": [float(v) for v in c_lidar],
                        "rotation_lidar_wxyz": [float(v) for v in q_lidar],
                        "yaw_lidar_deg": float(math.degrees(yaw_from_quat(q_lidar))),
                        "score": b.score,
                        "visibility": b.visibility,
                        "detector_track_id": b.detector_track_id,
                        "provenance": b.provenance,
                        "uncertainty": b.uncertainty,
                        "attributes": dict(b.attributes),
                        "updated_by": b.updated_by,
                        "updated_at_utc": b.updated_at_utc,
                    }
                )
            fr_entry = _serialize_frame_pose_meta(fr, scene_start_ts)
            fr_entry["boxes"] = f_boxes
            frame_entries.append(fr_entry)

        payload = {
            "schema_version": "1.0",
            "format_version": "2.0",
            "contract_version": CONTRACT_VERSION,
            "taxonomy_version": TAXONOMY_VERSION,
            "release_ready": release_ready,
            "scene": scene.to_dict(),
            "metrics": metrics,
            "review_summary": rev_summary,
            "absence_intervals": absences_list,
            "tracks": sorted(tracks_meta.values(), key=lambda t: t["track_id"]),
            "frames": frame_entries,
        }

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload, sha


def _find_nuscenes_version_dir(root: Path, preferred_version: str | None = None) -> str | None:
    if preferred_version and (root / preferred_version / "scene.json").is_file():
        return preferred_version
    for cand in ("v1.0-mini", "v1.0-acceptance", "v1.0-scale100", "v1.0-trainval"):
        if (root / cand / "scene.json").is_file():
            return cand
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "scene.json").is_file():
                return child.name
    return None


def reimport_export_into_store(
    store: StudioStore,
    export_payload: Mapping[str, Any],
    *,
    dataroot: str | Path | None = None,
    version: str | None = None,
    actor: str = "reimport",
    replace_existing: bool = True,
) -> dict[str, Any]:
    """Re-import a 'standard' or 'nuscenes' export payload losslessly into a clean or existing SQLite DB.

    Preserves exact scene/frame/timestamp assignment, full float geometry (< 1e-9 / 3D IoU == 1.0),
    all 23 native + coarse + class-agnostic + custom categories, track IDs, review states,
    provenance, uncertainty, and absence intervals.
    """
    is_standard = isinstance(export_payload.get("frames"), list) and (
        "sample_annotations" not in export_payload
    )
    is_nuscenes = isinstance(export_payload.get("sample_annotations"), list)
    if not is_standard and not is_nuscenes:
        raise ValueError("Export payload must contain 'frames' (standard) or 'sample_annotations' (nuscenes)")

    scene_meta = export_payload.get("scene") if isinstance(export_payload.get("scene"), Mapping) else {}
    scene_token = str(
        scene_meta.get("scene_token") or export_payload.get("scene_token") or ""
    ).strip()
    scene_name = str(
        scene_meta.get("name") or export_payload.get("scene_name") or scene_token
    ).strip()
    if not scene_token:
        raise ValueError("Export payload missing scene_token")
    description = str(scene_meta.get("description") or "")
    resolved_dataroot = str(
        Path(dataroot).expanduser().resolve()
        if dataroot is not None
        else (scene_meta.get("dataroot") or "")
    )

    # Extract raw frames specification from export or dataroot
    raw_frames: list[dict[str, Any]] = []
    export_frames = export_payload.get("frames") if isinstance(export_payload.get("frames"), list) else []
    has_embedded_poses = bool(export_frames) and all(
        isinstance(f, Mapping) and "lidar_calib" in f and "lidar_ego_pose" in f
        for f in export_frames
    )

    if has_embedded_poses:
        for f in export_frames:
            raw_frames.append(
                {
                    "sample_token": str(f["sample_token"]),
                    "frame_index": int(f["frame_index"]),
                    "timestamp_us": int(f["timestamp_us"]),
                    "lidar_filename": str(f.get("lidar_filename") or ""),
                    "lidar_calib": {
                        "translation": [float(v) for v in f["lidar_calib"]["translation"]],
                        "rotation": [float(v) for v in f["lidar_calib"]["rotation"]],
                    },
                    "lidar_ego_pose": {
                        "translation": [float(v) for v in f["lidar_ego_pose"]["translation"]],
                        "rotation": [float(v) for v in f["lidar_ego_pose"]["rotation"]],
                    },
                    "cameras": dict(f.get("cameras") or {}),
                }
            )
    elif resolved_dataroot and Path(resolved_dataroot).is_dir():
        ver = _find_nuscenes_version_dir(Path(resolved_dataroot), version)
        if ver is not None:
            recs = load_scene_sensor_records(Path(resolved_dataroot), version=ver)
            match = next(
                (r for r in recs if r["scene_token"] == scene_token or r["name"] == scene_name),
                None,
            )
            if match is not None:
                raw_frames = list(match["frames"])

    if not raw_frames:
        # Synthesize minimal frames from export's frame headers or sample_annotations
        seen_samples: dict[str, dict[str, Any]] = {}
        if export_frames:
            for f in export_frames:
                st = str(f["sample_token"])
                seen_samples[st] = {
                    "sample_token": st,
                    "frame_index": int(f["frame_index"]),
                    "timestamp_us": int(f["timestamp_us"]),
                    "lidar_filename": str(f.get("lidar_filename") or ""),
                    "lidar_calib": {"translation": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]},
                    "lidar_ego_pose": {"translation": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]},
                    "cameras": {},
                }
        elif is_nuscenes:
            for idx_ann, ann in enumerate(export_payload["sample_annotations"]):
                st = str(ann["sample_token"])
                if st not in seen_samples:
                    seen_samples[st] = {
                        "sample_token": st,
                        "frame_index": int(ann.get("frame_index", len(seen_samples))),
                        "timestamp_us": int(ann.get("timestamp_us", idx_ann * 500_000)),
                        "lidar_filename": "",
                        "lidar_calib": {"translation": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]},
                        "lidar_ego_pose": {"translation": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]},
                        "cameras": {},
                    }
        raw_frames = sorted(seen_samples.values(), key=lambda x: x["frame_index"])

    existing_scene = store.get_scene(scene_token)
    if existing_scene is None:
        batch_id = f"reimport_{uuid.uuid4().hex[:10]}"
        store.insert_batch(
            batch_id=batch_id,
            name=f"Re-import {scene_name}",
            source_type="reimport",
            source_path=resolved_dataroot or "export_json",
        )
        scene_rec = store.insert_scene_with_frames(
            scene_token=scene_token,
            batch_id=batch_id,
            name=scene_name,
            description=description,
            dataroot=resolved_dataroot,
            frames=raw_frames,
            status=str(scene_meta.get("status") or "in_labeling"),
        )
        settings_patch: dict[str, Any] = {}
        if "curve_mode" in scene_meta and scene_meta["curve_mode"]:
            settings_patch["curve_mode"] = str(scene_meta["curve_mode"])
        if "auto_interpolate" in scene_meta:
            settings_patch["auto_interpolate"] = bool(scene_meta["auto_interpolate"])
        if "priority" in scene_meta and isinstance(scene_meta["priority"], int):
            settings_patch["priority"] = int(scene_meta["priority"])
        if settings_patch:
            scene_rec = store.update_scene_fields(scene_rec.scene_token, **settings_patch)
    else:
        scene_rec = existing_scene
        if replace_existing:
            store.delete_scene_boxes(scene_rec.scene_token)

    stored_frames = store.list_frames(scene_rec.scene_token)
    by_sample = {fr.sample_token: fr for fr in stored_frames}
    by_idx = {fr.frame_index: fr for fr in stored_frames}

    # Build unified raw box entries
    flat_boxes: list[dict[str, Any]] = []
    if is_standard:
        for fr_entry in export_payload["frames"]:
            fidx = int(fr_entry["frame_index"])
            stoken = str(fr_entry["sample_token"])
            ts_us = int(fr_entry["timestamp_us"])
            for bx in fr_entry.get("boxes", []):
                row = dict(bx)
                row.setdefault("frame_index", fidx)
                row.setdefault("sample_token", stoken)
                row.setdefault("timestamp_us", ts_us)
                flat_boxes.append(row)
    else:
        for ann in export_payload["sample_annotations"]:
            row = dict(ann)
            row.setdefault("track_id", ann.get("instance_token"))
            row.setdefault("center_xyz", ann.get("translation"))
            row.setdefault("size_wlh", ann.get("size"))
            row.setdefault("rotation_wxyz", ann.get("rotation"))
            row.setdefault("nuscenes_category", ann.get("category_name"))
            flat_boxes.append(row)

    tracks_seen: set[str] = set()
    categories_seen: set[str] = set()
    review_counts: dict[str, int] = {}
    imported_boxes = 0

    for raw in flat_boxes:
        stoken = str(raw.get("sample_token") or "")
        fr = by_sample.get(stoken)
        if fr is None and raw.get("frame_index") is not None:
            fr = by_idx.get(int(raw["frame_index"]))
        if fr is None:
            raise ValueError(
                f"Cannot assign box track={raw.get('track_id')!r} to scene frame "
                f"(sample_token={stoken!r}, frame_index={raw.get('frame_index')!r})"
            )
        if raw.get("timestamp_us") is not None and int(raw["timestamp_us"]) != fr.timestamp_us:
            raise ValueError(
                f"Timestamp mismatch at F{fr.frame_index}: export={raw['timestamp_us']} vs frame={fr.timestamp_us}"
            )
        if raw.get("frame_index") is not None and int(raw["frame_index"]) != fr.frame_index:
            raise ValueError(
                f"Frame index mismatch for sample {fr.sample_token}: export={raw['frame_index']} vs frame={fr.frame_index}"
            )

        raw_native = raw.get("nuscenes_category") or raw.get("category_name") or raw.get("class_name")
        if not raw_native:
            raise ValueError(f"Box missing category/class: {raw!r}")
        raw_attrs = dict(raw.get("attributes") or {})
        explicit_gran = raw.get("granularity") or raw_attrs.get("granularity")
        cat_rec = resolve_category_lossless(
            str(raw_native),
            confirmed_fine=(explicit_gran == "fine_confirmed"),
            explicit_granularity=str(explicit_gran) if explicit_gran else None,
        )
        proj_class = str(raw.get("class_name") or cat_rec.project_class)

        c = raw["center_xyz"]
        s = raw["size_wlh"]
        q = raw["rotation_wxyz"]
        c_xyz: Vec3 = (float(c[0]), float(c[1]), float(c[2]))
        s_wlh: Vec3 = (float(s[0]), float(s[1]), float(s[2]))
        q_wxyz: QuatWXYZ = quat_normalize((float(q[0]), float(q[1]), float(q[2]), float(q[3])))

        source = str(raw.get("source") or "keyframe")
        method_used = str(raw.get("method_used") or "reimport")
        track_id = str(raw["track_id"]).strip()
        source_anchors = tuple(int(a) for a in (raw.get("source_anchors") or ()))

        raw_attrs["granularity"] = cat_rec.granularity
        raw_attrs["needs_categorization"] = bool(
            raw.get("needs_categorization", cat_rec.needs_categorization)
        )
        rs = raw.get("review_state") or raw_attrs.get("review_state")
        if not isinstance(rs, str) or rs not in REVIEW_STATES:
            rs = (
                "needs_categorization"
                if raw_attrs["needs_categorization"]
                else ("confirmed" if source == "keyframe" else "unreviewed_draft")
            )
        raw_attrs["review_state"] = rs
        vis = raw.get("visibility") or raw_attrs.get("visibility")
        if isinstance(vis, str) and vis in VISIBILITY_STATES:
            raw_attrs["visibility"] = vis
        if raw.get("detector_track_id"):
            raw_attrs["detector_track_id"] = str(raw["detector_track_id"])
        if isinstance(raw.get("provenance"), Mapping):
            prov = dict(raw["provenance"])
            prov["review_state"] = rs
            raw_attrs["provenance"] = prov
        if isinstance(raw.get("uncertainty"), Mapping) and raw["uncertainty"]:
            raw_attrs["uncertainty"] = dict(raw["uncertainty"])

        store.upsert_box(
            scene_token=scene_rec.scene_token,
            sample_token=fr.sample_token,
            frame_index=fr.frame_index,
            timestamp_us=fr.timestamp_us,
            track_id=track_id,
            class_name=proj_class,
            nuscenes_category=cat_rec.native_category,
            source=source,
            method_used=method_used,
            center_xyz=c_xyz,
            size_wlh=s_wlh,
            rotation_wxyz=q_wxyz,
            score=float(raw["score"]) if raw.get("score") is not None else None,
            attributes=raw_attrs,
            source_anchors=source_anchors,
            updated_by=str(raw.get("updated_by") or actor),
            updated_at_utc=str(raw["updated_at_utc"]) if raw.get("updated_at_utc") else None,
        )
        imported_boxes += 1
        tracks_seen.add(track_id)
        categories_seen.add(cat_rec.native_category)
        review_counts[rs] = review_counts.get(rs, 0) + 1

    # Restore absence intervals
    imported_absences = 0
    if isinstance(export_payload.get("absence_intervals"), list):
        for ab in export_payload["absence_intervals"]:
            if not isinstance(ab, Mapping):
                continue
            store.upsert_absence_interval(
                scene_token=scene_rec.scene_token,
                track_id=str(ab["track_id"]),
                start_frame=int(ab["start_frame"]),
                end_frame=int(ab["end_frame"]),
                reason=str(ab.get("reason") or "occluded"),
                note=str(ab.get("note") or ""),
                created_by=str(ab.get("created_by") or actor),
                created_at_utc=str(ab["created_at_utc"]) if ab.get("created_at_utc") else None,
            )
            imported_absences += 1

    new_rev = scene_rec.revision + 1
    store.update_scene_fields(scene_rec.scene_token, revision=new_rev)
    store.append_event(
        scene_token=scene_rec.scene_token,
        revision=new_rev,
        role="system",
        actor=actor,
        action="reimport_export",
        summary=f"Re-imported {imported_boxes} box(es), {imported_absences} absence interval(s)",
        payload={
            "format": "standard" if is_standard else "nuscenes",
            "imported_boxes": imported_boxes,
            "imported_tracks": len(tracks_seen),
            "imported_absences": imported_absences,
        },
    )

    return {
        "scene_token": scene_rec.scene_token,
        "scene_name": scene_rec.name,
        "revision": new_rev,
        "format": "standard" if is_standard else "nuscenes",
        "frame_count": len(stored_frames),
        "imported_boxes": imported_boxes,
        "imported_tracks": len(tracks_seen),
        "imported_absences": imported_absences,
        "categories": sorted(categories_seen),
        "review_state_counts": review_counts,
    }


def evaluate_export_against_nuscenes(
    export_payload: dict[str, Any],
    dataroot: str | Path,
    *,
    version: str = "v1.0-mini",
    iou_gate: float | None = None,
) -> dict[str, Any]:
    """Offline CLI evaluation of exported boxes against nuScenes reference annotations."""
    dataset = NuScenesMiniDataset(
        dataroot=dataroot,
        version=version,
        category_name=None,
        require_annotations=True,
    )
    gt_store = dataset.ground_truth_store()

    if "scene" in export_payload and isinstance(export_payload["scene"], dict):
        scene_name = export_payload["scene"].get("name")
        scene_token = export_payload["scene"].get("scene_token")
    else:
        scene_name = export_payload.get("scene_name")
        scene_token = export_payload.get("scene_token")

    scene = None
    if scene_name:
        try:
            scene = dataset.scene(str(scene_name))
        except KeyError:
            scene = None
    if scene is None and scene_token:
        for cand in dataset.all_scenes():
            if cand.scene_token == scene_token:
                scene = cand
                break
    if scene is None:
        raise KeyError(f"Scene not found in {dataroot} ({version}): name={scene_name!r} token={scene_token!r}")

    preds_by_frame: dict[int, list[dict[str, Any]]] = {}
    if "frames" in export_payload and "sample_annotations" not in export_payload:
        for fr in export_payload["frames"]:
            fidx = int(fr["frame_index"])
            for bx in fr.get("boxes", []):
                cls = try_normalize_class_name(str(bx.get("class_name") or bx.get("nuscenes_category")))
                if cls is None:
                    continue
                preds_by_frame.setdefault(fidx, []).append(
                    {
                        "track_id": str(bx["track_id"]),
                        "class_name": cls,
                        "center_xyz": (float(bx["center_xyz"][0]), float(bx["center_xyz"][1]), float(bx["center_xyz"][2])),
                        "size_wlh": (float(bx["size_wlh"][0]), float(bx["size_wlh"][1]), float(bx["size_wlh"][2])),
                        "rotation_wxyz": (
                            float(bx["rotation_wxyz"][0]),
                            float(bx["rotation_wxyz"][1]),
                            float(bx["rotation_wxyz"][2]),
                            float(bx["rotation_wxyz"][3]),
                        ),
                    }
                )
    elif "sample_annotations" in export_payload:
        idx_by_sample = {fr.sample_token: fr.frame_index for fr in scene.frames}
        for ann in export_payload["sample_annotations"]:
            stoken = ann["sample_token"]
            if stoken not in idx_by_sample:
                continue
            fidx = idx_by_sample[stoken]
            cls = try_normalize_class_name(str(ann["category_name"]))
            if cls is None:
                continue
            preds_by_frame.setdefault(fidx, []).append(
                {
                    "track_id": str(ann["instance_token"]),
                    "class_name": cls,
                    "center_xyz": (float(ann["translation"][0]), float(ann["translation"][1]), float(ann["translation"][2])),
                    "size_wlh": (float(ann["size"][0]), float(ann["size"][1]), float(ann["size"][2])),
                    "rotation_wxyz": (
                        float(ann["rotation"][0]),
                        float(ann["rotation"][1]),
                        float(ann["rotation"][2]),
                        float(ann["rotation"][3]),
                    ),
                }
            )
    else:
        raise ValueError("Export payload must be 'standard' ('frames') or 'nuscenes' ('sample_annotations')")

    class_stats: dict[str, dict[str, Any]] = {
        c.name: {"tp": 0, "fp": 0, "fn": 0, "bev_ious": [], "iou_3ds": []}
        for c in CLASSES
    }
    pred_to_gt: dict[str, set[str]] = {}
    gt_to_pred: dict[str, set[str]] = {}

    for fr in scene.frames:
        fidx = fr.frame_index
        gt_map = gt_store.frame_tracks(scene.scene_token, fidx)
        gts = sorted(gt_map.values(), key=lambda g: g.track_id)
        preds = sorted(preds_by_frame.get(fidx, []), key=lambda p: p["track_id"])

        for cls_spec in CLASSES:
            cls = cls_spec.name
            cls_preds = [p for p in preds if p["class_name"] == cls]
            cls_gts = [g for g in gts if try_normalize_class_name(g.category_name) == cls]
            gate = float(iou_gate) if iou_gate is not None else DEFAULT_EVAL_IOU_GATES[cls]

            candidates: list[tuple[float, int, int]] = []
            for pi, p in enumerate(cls_preds):
                for gi, g in enumerate(cls_gts):
                    bev = oriented_bev_iou(
                        p["center_xyz"],
                        p["size_wlh"],
                        p["rotation_wxyz"],
                        g.center_xyz,
                        g.size_wlh,
                        g.rotation_wxyz,
                    )
                    if bev >= gate:
                        candidates.append((bev, pi, gi))
            candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

            used_p: set[int] = set()
            used_g: set[int] = set()
            for bev, pi, gi in candidates:
                if pi in used_p or gi in used_g:
                    continue
                used_p.add(pi)
                used_g.add(gi)
                p = cls_preds[pi]
                g = cls_gts[gi]
                i3d = box_3d_iou(
                    p["center_xyz"],
                    p["size_wlh"],
                    p["rotation_wxyz"],
                    g.center_xyz,
                    g.size_wlh,
                    g.rotation_wxyz,
                )
                class_stats[cls]["tp"] += 1
                class_stats[cls]["bev_ious"].append(bev)
                class_stats[cls]["iou_3ds"].append(i3d)
                pred_to_gt.setdefault(p["track_id"], set()).add(g.track_id)
                gt_to_pred.setdefault(g.track_id, set()).add(p["track_id"])

            class_stats[cls]["fp"] += len(cls_preds) - len(used_p)
            class_stats[cls]["fn"] += len(cls_gts) - len(used_g)

    per_class: dict[str, dict[str, Any]] = {}
    total_tp = total_fp = total_fn = 0
    all_bev: list[float] = []
    all_3d: list[float] = []

    for cls, st in class_stats.items():
        tp, fp, fn = st["tp"], st["fp"], st["fn"]
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "mean_bev_iou": round(sum(st["bev_ious"]) / len(st["bev_ious"]), 4) if st["bev_ious"] else None,
            "mean_3d_iou": round(sum(st["iou_3ds"]) / len(st["iou_3ds"]), 4) if st["iou_3ds"] else None,
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_bev.extend(st["bev_ious"])
        all_3d.extend(st["iou_3ds"])

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "scene_name": scene.scene_name,
        "scene_token": scene.scene_token,
        "overall": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "mean_bev_iou": round(sum(all_bev) / len(all_bev), 4) if all_bev else None,
            "mean_3d_iou": round(sum(all_3d) / len(all_3d), 4) if all_3d else None,
            "id_switches": sum(1 for gids in pred_to_gt.values() if len(gids) > 1),
            "track_breaks": sum(1 for pids in gt_to_pred.values() if len(pids) > 1),
        },
        "per_class": per_class,
    }
