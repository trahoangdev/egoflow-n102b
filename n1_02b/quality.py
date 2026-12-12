"""Label-free Auto-QC geometry, temporal consistency, taxonomy, sensor-coverage, and point-support checks."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import median
from typing import Any, Sequence

from n1_02b.contract import (
    QuatWXYZ,
    Vec3,
    box_global_to_lidar,
    quat_conj,
    quat_normalize,
    quat_rotate_vec,
    wrap_angle_rad,
    yaw_from_quat,
)
from n1_02b.metrics import oriented_bev_iou
from n1_02b.nuscenes_mini import read_pcd_bin_xyz
from n1_02b.store import AbsenceIntervalRecord, BoxRecord, SceneRecord, StoredFrame
from n1_02b import taxonomy as _taxonomy

_US_TO_S = 1_000_000.0
MAX_YAW_RATE_DEG_S = 75.0
MAX_RIGID_SIZE_DRIFT_M = 0.35
MAX_SAME_FRAME_BEV_IOU = 0.30
MIN_LIDAR_POINT_SUPPORT = 3


def _safe_native_class_spec(category_or_class: str) -> Any:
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
            default_size_wlh=(1.0, 1.0, 1.5),
            rigid=False,
            max_speed_mps=30.0,
            color="#94a3b8",
        )


def count_points_in_lidar_box(
    points_xyz: Sequence[Vec3],
    center_lidar_xyz: Vec3,
    size_wlh: Vec3,
    rot_lidar_wxyz: QuatWXYZ,
) -> int:
    """Count points on or inside the OBB, with 10 µm for float32 face rounding."""
    cx, cy, cz = center_lidar_xyz
    eps = 1e-5
    hw = 0.5 * float(size_wlh[0]) + eps
    hl = 0.5 * float(size_wlh[1]) + eps
    hh = 0.5 * float(size_wlh[2]) + eps
    # The horizontal radius alone rejects valid corners of tilted cuboids.
    radius_sq = hw * hw + hl * hl + hh * hh + 1e-6
    q_inv = quat_conj(quat_normalize(rot_lidar_wxyz))

    count = 0
    for px, py, pz in points_xyz:
        dx = px - cx
        dy = py - cy
        dz = pz - cz
        if dx * dx + dy * dy + dz * dz > radius_sq:
            continue
        lx, ly, lz = quat_rotate_vec(q_inv, (dx, dy, dz))
        if abs(lx) <= hl and abs(ly) <= hw and abs(lz) <= hh:
            count += 1
    return count


def run_auto_qc(
    scene: SceneRecord,
    frames: Sequence[StoredFrame],
    boxes: Sequence[BoxRecord],
    *,
    check_points: bool = False,
    dataroot: Path | None = None,
    absence_intervals: Sequence[AbsenceIntervalRecord] = (),
) -> dict[str, Any]:
    """Run deterministic label-free quality checks across a scene's boxes and sensor files."""
    warnings: list[dict[str, Any]] = []
    by_track: dict[str, list[BoxRecord]] = {}
    by_frame: dict[int, list[BoxRecord]] = {}

    for b in boxes:
        by_track.setdefault(b.track_id, []).append(b)
        by_frame.setdefault(b.frame_index, []).append(b)

    root = Path(dataroot) if dataroot is not None else (Path(scene.dataroot) if scene.dataroot else None)
    missing_sensor_frames: list[int] = []
    for fr in sorted(frames, key=lambda f: f.frame_index):
        has_sensor = bool(root and fr.lidar_filename and (root / fr.lidar_filename).is_file())
        if not has_sensor:
            missing_sensor_frames.append(fr.frame_index)
            warnings.append(
                {
                    "code": "coverage_gap_no_sensor",
                    "severity": "warning",
                    "frame_index": fr.frame_index,
                    "track_id": None,
                    "message": (
                        f"Frame F{fr.frame_index} has no LiDAR sensor file on disk "
                        f"({fr.lidar_filename or 'missing'}); sensor verification unavailable."
                    ),
                }
            )

    absences_by_track: dict[str, list[AbsenceIntervalRecord]] = {}
    for ab in absence_intervals:
        absences_by_track.setdefault(ab.track_id, []).append(ab)

    for track_id, tboxes in sorted(by_track.items()):
        tboxes.sort(key=lambda b: b.frame_index)
        lead = tboxes[0]
        spec = _safe_native_class_spec(lead.nuscenes_category or lead.class_name)

        if len(tboxes) == 1 and scene.frame_count >= 4:
            b0 = tboxes[0]
            warnings.append(
                {
                    "code": "short_track",
                    "severity": "info",
                    "frame_index": b0.frame_index,
                    "track_id": track_id,
                    "message": f"Single-frame track ({b0.nuscenes_category}) at F{b0.frame_index}; verify not a false positive.",
                }
            )

        prelabels = [b for b in tboxes if b.source == "prelabel"]
        if prelabels:
            warnings.append(
                {
                    "code": "unreviewed_prelabel",
                    "severity": "info",
                    "frame_index": prelabels[0].frame_index,
                    "track_id": track_id,
                    "message": f"{len(prelabels)} unreviewed pre-label box(es) starting at F{prelabels[0].frame_index}.",
                }
            )

        needs_cat_boxes = [
            b for b in tboxes
            if b.needs_categorization or b.granularity == "class_agnostic" or b.review_state == "needs_categorization"
        ]
        if needs_cat_boxes:
            warnings.append(
                {
                    "code": "needs_categorization",
                    "severity": "warning",
                    "frame_index": needs_cat_boxes[0].frame_index,
                    "track_id": track_id,
                    "message": (
                        f"Track {track_id} has {len(needs_cat_boxes)} class-agnostic proposal box(es) "
                        f"needing categorization (starting at F{needs_cat_boxes[0].frame_index})."
                    ),
                }
            )

        coarse_boxes = [
            b for b in tboxes
            if b.granularity == "detector_coarse" and b.review_state != "confirmed"
        ]
        if coarse_boxes:
            warnings.append(
                {
                    "code": "unconfirmed_coarse_class",
                    "severity": "warning",
                    "frame_index": coarse_boxes[0].frame_index,
                    "track_id": track_id,
                    "message": (
                        f"Track {track_id} carries coarse detector label '{coarse_boxes[0].nuscenes_category}' "
                        f"({len(coarse_boxes)} box(es)); refine or confirm exact class."
                    ),
                }
            )

        unknown_vis_boxes = [b for b in tboxes if b.visibility == "unknown"]
        for ub in unknown_vis_boxes:
            warnings.append(
                {
                    "code": "unknown_visibility",
                    "severity": "warning",
                    "frame_index": ub.frame_index,
                    "track_id": track_id,
                    "message": f"Box {track_id} at F{ub.frame_index} has unknown visibility and requires review.",
                }
            )

        if spec.rigid and len(tboxes) >= 2:
            med_w = median(b.size_wlh[0] for b in tboxes)
            med_l = median(b.size_wlh[1] for b in tboxes)
            med_h = median(b.size_wlh[2] for b in tboxes)
            for b in tboxes:
                dw = abs(b.size_wlh[0] - med_w)
                dl = abs(b.size_wlh[1] - med_l)
                dh = abs(b.size_wlh[2] - med_h)
                max_diff = max(dw, dl, dh)
                if max_diff > MAX_RIGID_SIZE_DRIFT_M:
                    warnings.append(
                        {
                            "code": "size_drift",
                            "severity": "warning",
                            "frame_index": b.frame_index,
                            "track_id": track_id,
                            "message": (
                                f"Size at F{b.frame_index} differs from track median by {max_diff:.2f} m "
                                f"(rigid class {spec.name})."
                            ),
                        }
                    )

        track_abs = absences_by_track.get(track_id, ())
        for prev_b, curr_b in zip(tboxes, tboxes[1:]):
            dt_s = (curr_b.timestamp_us - prev_b.timestamp_us) / _US_TO_S
            if dt_s <= 1e-4:
                continue
            spans_absence = any(
                ab.start_frame > prev_b.frame_index and ab.end_frame < curr_b.frame_index
                for ab in track_abs
            )
            dist_xy = math.hypot(
                curr_b.center_xyz[0] - prev_b.center_xyz[0],
                curr_b.center_xyz[1] - prev_b.center_xyz[1],
            )
            speed_mps = dist_xy / dt_s
            if speed_mps > 1.5 * spec.max_speed_mps:
                warnings.append(
                    {
                        "code": "speed_jump",
                        "severity": "error",
                        "frame_index": curr_b.frame_index,
                        "track_id": track_id,
                        "message": (
                            f"Implausible jump {speed_mps:.1f} m/s from F{prev_b.frame_index} to F{curr_b.frame_index} "
                            f"(limit {spec.max_speed_mps:.1f} m/s)."
                        ),
                    }
                )
            elif speed_mps > spec.max_speed_mps:
                warnings.append(
                    {
                        "code": "speed_jump",
                        "severity": "warning",
                        "frame_index": curr_b.frame_index,
                        "track_id": track_id,
                        "message": (
                            f"High speed {speed_mps:.1f} m/s from F{prev_b.frame_index} to F{curr_b.frame_index} "
                            f"(class limit {spec.max_speed_mps:.1f} m/s)."
                        ),
                    }
                )

            if not spans_absence:
                yaw1 = yaw_from_quat(prev_b.rotation_wxyz)
                yaw2 = yaw_from_quat(curr_b.rotation_wxyz)
                dyaw_deg = abs(math.degrees(wrap_angle_rad(yaw2 - yaw1)))
                yaw_rate = dyaw_deg / dt_s
                if yaw_rate > MAX_YAW_RATE_DEG_S:
                    warnings.append(
                        {
                            "code": "yaw_jump",
                            "severity": "warning",
                            "frame_index": curr_b.frame_index,
                            "track_id": track_id,
                            "message": (
                                f"Heading jumped {dyaw_deg:.1f} deg ({yaw_rate:.1f} deg/s) between "
                                f"F{prev_b.frame_index} and F{curr_b.frame_index}."
                            ),
                        }
                    )

    for fidx, fboxes in sorted(by_frame.items()):
        n = len(fboxes)
        for i in range(n):
            a = fboxes[i]
            diag_a = math.hypot(a.size_wlh[0], a.size_wlh[1])
            for j in range(i + 1, n):
                b = fboxes[j]
                diag_b = math.hypot(b.size_wlh[0], b.size_wlh[1])
                dist = math.hypot(
                    a.center_xyz[0] - b.center_xyz[0],
                    a.center_xyz[1] - b.center_xyz[1],
                )
                if dist > 0.5 * (diag_a + diag_b):
                    continue
                iou = oriented_bev_iou(
                    a.center_xyz,
                    a.size_wlh,
                    a.rotation_wxyz,
                    b.center_xyz,
                    b.size_wlh,
                    b.rotation_wxyz,
                )
                if iou > MAX_SAME_FRAME_BEV_IOU:
                    warnings.append(
                        {
                            "code": "box_overlap",
                            "severity": "error",
                            "frame_index": fidx,
                            "track_id": a.track_id,
                            "other_track_id": b.track_id,
                            "message": (
                                f"Tracks {a.track_id} and {b.track_id} overlap at F{fidx} "
                                f"(BEV IoU {iou:.2f})."
                            ),
                        }
                    )

    checked_points = False
    if check_points and root is not None:
        frames_by_idx = {f.frame_index: f for f in frames}
        for fidx, fboxes in sorted(by_frame.items()):
            fr = frames_by_idx.get(fidx)
            if fr is None or not fr.lidar_filename:
                continue
            pcd_path = root / fr.lidar_filename
            if not pcd_path.is_file():
                continue
            checked_points = True
            pts = read_pcd_bin_xyz(pcd_path, stride=1)
            for b in fboxes:
                c_lidar, q_lidar = box_global_to_lidar(
                    b.center_xyz,
                    b.rotation_wxyz,
                    fr.lidar_calib,
                    fr.lidar_ego_pose,
                )
                n_pts = count_points_in_lidar_box(pts, c_lidar, b.size_wlh, q_lidar)
                if n_pts < MIN_LIDAR_POINT_SUPPORT:
                    warnings.append(
                        {
                            "code": "low_lidar_points",
                            "severity": "info",
                            "frame_index": fidx,
                            "track_id": b.track_id,
                            "point_count": n_pts,
                            "message": f"Box {b.track_id} at F{fidx} contains only {n_pts} LiDAR point(s).",
                        }
                    )

    sev_rank = {"error": 0, "warning": 1, "info": 2}
    warnings.sort(key=lambda w: (sev_rank.get(w["severity"], 3), w["frame_index"], str(w.get("track_id") or "")))
    counts = {"error": 0, "warning": 0, "info": 0}
    for w in warnings:
        s = w["severity"]
        if s in counts:
            counts[s] += 1

    return {
        "warnings": warnings,
        "summary": {
            "total": len(warnings),
            "error": counts["error"],
            "warning": counts["warning"],
            "info": counts["info"],
            "checked_points": checked_points,
            "missing_sensor_frames": missing_sensor_frames,
        },
    }
