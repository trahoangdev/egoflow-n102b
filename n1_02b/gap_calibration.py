"""Calibrated label-free segment uncertainty (P(3D IoU >= 0.95)) & active anchor bisection policy.

Strictly adheres to WP2 production rules:
- 100% Python 3.10+ standard library + internal `n1_02b` imports only (ZERO numpy/scipy/sklearn/torch).
- ZERO ground-truth leakage at inference or active-selection time.
- Lookup parameters are calibrated strictly on open development scenes (`mini_train`, 8 scenes;
  NEVER on `mini_val` or `official_val` GT), stratified separately by class family
  (`stationary`, `road_vehicle`, `vru`).
- Explicitly reports `calibration_support` (`calibrated` | `high_risk` | `insufficient_evidence` |
  `no_sensor_support`) and never infers pedestrian/bicycle quality from car calibration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from n1_02b.contract import Vec3, wrap_angle_rad, yaw_from_quat
from n1_02b.production_contract import SegmentRiskSummary, UncertaintyRecord
from n1_02b.track_lifecycle import (
    classify_category_family,
    is_narrow_vru_category,
    is_rigid_category,
)

_US_TO_S = 1_000_000.0
MIN_CALIBRATION_SUPPORT_N = 15

GAP_BUCKET_ORDER: tuple[tuple[str, float], ...] = (
    ("1s", 1.0),
    ("2s", 2.0),
    ("4s", 4.0),
    ("6s", 6.0),
    ("8s+", 8.0),
)

MINI_TRAIN_CALIBRATION_SCENES: tuple[str, ...] = (
    "scene-0061",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-1077",
    "scene-1094",
    "scene-1100",
)

# Empirically calibrated strictly on open `mini_train` (8 scenes, 0 mini_val / 0 official_val exposure)
# using auto_hermite / class-aware baseline at exact unrounded 3D IoU >= 0.95.
# Format: (class_family, motion_bucket, gap_bucket) -> (pass_095_count, total_boxes)
MINI_TRAIN_CALIBRATION_TABLE: dict[tuple[str, str, str], tuple[int, int]] = {
    # Road vehicles (car, truck, bus.*, trailer, construction, emergency.*)
    ("road_vehicle", "exact_static", "1s"): (487, 491),
    ("road_vehicle", "exact_static", "2s"): (548, 558),
    ("road_vehicle", "exact_static", "4s"): (417, 420),
    ("road_vehicle", "exact_static", "6s"): (328, 341),
    ("road_vehicle", "exact_static", "8s+"): (271, 285),
    ("road_vehicle", "jitter_static", "1s"): (1051, 1241),
    ("road_vehicle", "jitter_static", "2s"): (1235, 1746),
    ("road_vehicle", "jitter_static", "4s"): (838, 1638),
    ("road_vehicle", "jitter_static", "6s"): (606, 1309),
    ("road_vehicle", "jitter_static", "8s+"): (331, 960),
    ("road_vehicle", "moving_straight", "1s"): (456, 1008),
    ("road_vehicle", "moving_straight", "2s"): (276, 1380),
    ("road_vehicle", "moving_straight", "4s"): (81, 1288),
    ("road_vehicle", "moving_straight", "6s"): (126, 1133),
    ("road_vehicle", "moving_straight", "8s+"): (72, 840),
    ("road_vehicle", "turn", "1s"): (32, 81),
    ("road_vehicle", "turn", "2s"): (9, 186),
    ("road_vehicle", "turn", "4s"): (2, 231),
    ("road_vehicle", "turn", "6s"): (0, 308),
    ("road_vehicle", "turn", "8s+"): (0, 315),
    # Stationary / movable static classes (barrier, trafficcone, debris, pushable_pullable, bicycle_rack)
    ("stationary", "exact_static", "1s"): (494, 508),
    ("stationary", "exact_static", "2s"): (585, 615),
    ("stationary", "exact_static", "4s"): (573, 602),
    ("stationary", "exact_static", "6s"): (484, 495),
    ("stationary", "exact_static", "8s+"): (333, 345),
    ("stationary", "jitter_static", "1s"): (761, 1174),
    ("stationary", "jitter_static", "2s"): (736, 1656),
    ("stationary", "jitter_static", "4s"): (346, 1442),
    ("stationary", "jitter_static", "6s"): (276, 1298),
    ("stationary", "jitter_static", "8s+"): (187, 1035),
    ("stationary", "moving_straight", "1s"): (5, 26),
    ("stationary", "moving_straight", "2s"): (0, 36),
    ("stationary", "moving_straight", "4s"): (6, 70),
    ("stationary", "moving_straight", "6s"): (1, 77),
    ("stationary", "moving_straight", "8s+"): (0, 15),
    ("stationary", "turn", "1s"): (1, 1),
    ("stationary", "turn", "2s"): (0, 3),
    ("stationary", "turn", "4s"): (0, 21),
    ("stationary", "turn", "6s"): (0, 22),
    ("stationary", "turn", "8s+"): (0, 30),
    # Vulnerable road users (pedestrian.*, bicycle, motorcycle, animal) — strictly separate from cars!
    ("vru", "exact_static", "1s"): (89, 92),
    ("vru", "exact_static", "2s"): (78, 81),
    ("vru", "exact_static", "4s"): (7, 7),
    ("vru", "exact_static", "6s"): (3, 11),
    ("vru", "exact_static", "8s+"): (5, 15),
    ("vru", "jitter_static", "1s"): (282, 388),
    ("vru", "jitter_static", "2s"): (240, 552),
    ("vru", "jitter_static", "4s"): (145, 525),
    ("vru", "jitter_static", "6s"): (108, 484),
    ("vru", "jitter_static", "8s+"): (49, 345),
    ("vru", "moving_straight", "1s"): (502, 1277),
    ("vru", "moving_straight", "2s"): (268, 1635),
    ("vru", "moving_straight", "4s"): (41, 1428),
    ("vru", "moving_straight", "6s"): (8, 1188),
    ("vru", "moving_straight", "8s+"): (1, 915),
    ("vru", "turn", "1s"): (19, 136),
    ("vru", "turn", "2s"): (14, 381),
    ("vru", "turn", "4s"): (7, 595),
    ("vru", "turn", "6s"): (10, 748),
    ("vru", "turn", "8s+"): (0, 750),
}


# Window-level all-intermediate-frames-pass (`min intermediate 3D IoU >= 0.95`) lookup table
# calibrated strictly on open `mini_train` (8 scenes, 0 mini_val / 0 val_113 exposure) under
# Studio's default pure 2-anchor `auto_hermite` (`curve_mode="auto"`).
# Format: (class_family, motion_bucket, gap_bucket) -> (all_pass_windows, total_windows)
MINI_TRAIN_WINDOW_CALIBRATION_TABLE: dict[tuple[str, str, str], tuple[int, int]] = {
    ("road_vehicle", "exact_static", "1s"): (962, 977),
    ("road_vehicle", "exact_static", "2s"): (352, 361),
    ("road_vehicle", "exact_static", "4s"): (118, 122),
    ("road_vehicle", "exact_static", "6s"): (51, 55),
    ("road_vehicle", "exact_static", "8s+"): (36, 39),
    ("road_vehicle", "jitter_static", "1s"): (2062, 2445),
    ("road_vehicle", "jitter_static", "2s"): (663, 1157),
    ("road_vehicle", "jitter_static", "4s"): (148, 471),
    ("road_vehicle", "jitter_static", "6s"): (40, 239),
    ("road_vehicle", "jitter_static", "8s+"): (17, 139),
    ("road_vehicle", "moving_straight", "1s"): (892, 1988),
    ("road_vehicle", "moving_straight", "2s"): (116, 925),
    ("road_vehicle", "moving_straight", "4s"): (12, 399),
    ("road_vehicle", "moving_straight", "6s"): (8, 223),
    ("road_vehicle", "moving_straight", "8s+"): (2, 133),
    ("road_vehicle", "turn", "1s"): (49, 159),
    ("road_vehicle", "turn", "2s"): (2, 120),
    ("road_vehicle", "turn", "4s"): (0, 71),
    ("road_vehicle", "turn", "6s"): (0, 50),
    ("road_vehicle", "turn", "8s+"): (0, 33),
    ("stationary", "exact_static", "1s"): (980, 1027),
    ("stationary", "exact_static", "2s"): (375, 402),
    ("stationary", "exact_static", "4s"): (151, 162),
    ("stationary", "exact_static", "6s"): (79, 83),
    ("stationary", "exact_static", "8s+"): (50, 52),
    ("stationary", "jitter_static", "1s"): (1448, 2277),
    ("stationary", "jitter_static", "2s"): (366, 1109),
    ("stationary", "jitter_static", "4s"): (48, 457),
    ("stationary", "jitter_static", "6s"): (12, 239),
    ("stationary", "jitter_static", "8s+"): (8, 143),
    ("stationary", "moving_straight", "1s"): (12, 49),
    ("stationary", "moving_straight", "2s"): (0, 29),
    ("stationary", "moving_straight", "4s"): (0, 18),
    ("stationary", "moving_straight", "6s"): (0, 16),
    ("stationary", "moving_straight", "8s+"): (0, 14),
    ("stationary", "turn", "1s"): (1, 2),
    ("stationary", "turn", "2s"): (0, 3),
    ("stationary", "turn", "4s"): (0, 5),
    ("stationary", "turn", "6s"): (0, 2),
    ("stationary", "turn", "8s+"): (0, 3),
    ("vru", "exact_static", "1s"): (169, 174),
    ("vru", "exact_static", "2s"): (47, 52),
    ("vru", "exact_static", "4s"): (1, 1),
    ("vru", "exact_static", "6s"): (0, 3),
    ("vru", "exact_static", "8s+"): (0, 1),
    ("vru", "jitter_static", "1s"): (554, 770),
    ("vru", "jitter_static", "2s"): (132, 355),
    ("vru", "jitter_static", "4s"): (24, 148),
    ("vru", "jitter_static", "6s"): (9, 76),
    ("vru", "jitter_static", "8s+"): (4, 38),
    ("vru", "moving_straight", "1s"): (1001, 2521),
    ("vru", "moving_straight", "2s"): (133, 1089),
    ("vru", "moving_straight", "4s"): (3, 425),
    ("vru", "moving_straight", "6s"): (0, 217),
    ("vru", "moving_straight", "8s+"): (0, 125),
    ("vru", "turn", "1s"): (37, 271),
    ("vru", "turn", "2s"): (7, 244),
    ("vru", "turn", "4s"): (1, 172),
    ("vru", "turn", "6s"): (0, 120),
    ("vru", "turn", "8s+"): (0, 87),
}


def gap_s_to_bucket(span_s: float) -> str:
    """Map anchor span in seconds to canonical calibration gap bucket."""
    dt = max(0.0, float(span_s))
    if dt <= 1.35:
        return "1s"
    if dt <= 2.60:
        return "2s"
    if dt <= 4.60:
        return "4s"
    if dt <= 6.60:
        return "6s"
    return "8s+"


def classify_observable_motion_bucket(d_xy_m: float, dz_m: float, abs_dyaw_deg: float) -> str:
    """Strictly label-free endpoint motion regime classifier."""
    if d_xy_m <= 0.02 and dz_m <= 0.02 and abs_dyaw_deg <= 1.0:
        return "exact_static"
    if d_xy_m < 0.25 and abs_dyaw_deg < 10.0:
        return "jitter_static"
    if abs_dyaw_deg >= 10.0:
        return "turn"
    return "moving_straight"


def calibrate_lookup_table_from_observations(
    observations: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str, str], tuple[int, int]]:
    """Calibrate `(class_family, motion_bucket, gap_bucket) -> (pass_095, total)` on dev data."""
    counts: dict[tuple[str, str, str], list[int]] = {}
    for obs in observations:
        fam = str(obs["class_family"])
        mb = str(obs["motion_bucket"])
        gb = str(obs["gap_bucket"])
        passed = 1 if bool(obs["pass_iou_095"]) else 0
        key = (fam, mb, gb)
        if key not in counts:
            counts[key] = [0, 0]
        counts[key][0] += passed
        counts[key][1] += 1
    return {k: (v[0], v[1]) for k, v in sorted(counts.items())}


def _extract_pose_ts_frame(box: Any) -> tuple[int, int, Vec3, Vec3, tuple[float, float, float, float]]:
    if isinstance(box, Mapping):
        fidx = int(box["frame_index"])
        ts = int(box["timestamp_us"])
        c = box["center_xyz"]
        s = box["size_wlh"]
        q = box["rotation_wxyz"]
        return (
            fidx,
            ts,
            (float(c[0]), float(c[1]), float(c[2])),
            (float(s[0]), float(s[1]), float(s[2])),
            (float(q[0]), float(q[1]), float(q[2]), float(q[3])),
        )
    c = getattr(box, "center_xyz")
    s = getattr(box, "size_wlh")
    q = getattr(box, "rotation_wxyz")
    return (
        int(getattr(box, "frame_index")),
        int(getattr(box, "timestamp_us")),
        (float(c[0]), float(c[1]), float(c[2])),
        (float(s[0]), float(s[1]), float(s[2])),
        (float(q[0]), float(q[1]), float(q[2]), float(q[3])),
    )


def _recommended_max_gap_for_stratum(
    class_family: str,
    motion_bucket: str,
    table: Mapping[tuple[str, str, str], tuple[int, int]],
    *,
    target_prob: float = 0.95,
    min_support_n: int = MIN_CALIBRATION_SUPPORT_N,
) -> float | None:
    """Monotone prefix rule: largest gap G where every shorter bin has adequate support & p >= target."""
    if class_family not in ("stationary", "road_vehicle", "vru"):
        return None
    best_gap: float | None = None
    first_bin_supported = False
    for bname, g_sec in GAP_BUCKET_ORDER:
        rec = table.get((class_family, motion_bucket, bname))
        if rec is None or rec[1] < min_support_n:
            break
        if bname == "1s":
            first_bin_supported = True
        p_emp = rec[0] / rec[1]
        if p_emp >= target_prob:
            best_gap = g_sec
        else:
            break
    if best_gap is not None:
        return best_gap
    return 0.5 if first_bin_supported else None


def _pick_suggested_review_frame(
    left_frame: int,
    right_frame: int,
    left_ts: int,
    right_ts: int,
    draft_boxes: Sequence[Any],
    *,
    sensor_residuals: Sequence[float | None] | None,
    lidar_counts: Sequence[int | None] | None,
    association_margins: Sequence[float | None] | None,
) -> int | None:
    """Choose the highest-value interior frame for human review / bisection."""
    if not draft_boxes:
        if right_frame - left_frame > 1:
            return (left_frame + right_frame) // 2
        return None

    t_mid = 0.5 * (left_ts + right_ts)
    dt_span = max(1.0, float(right_ts - left_ts))

    scored: list[tuple[float, float, int]] = []
    for idx, db in enumerate(draft_boxes):
        if isinstance(db, Mapping):
            fidx = int(db["frame_index"])
            ts = int(db["timestamp_us"])
        else:
            fidx = int(getattr(db, "frame_index"))
            ts = int(getattr(db, "timestamp_us"))
        if fidx <= left_frame or fidx >= right_frame:
            continue
        u = (ts - left_ts) / dt_span
        # Centrality bonus favors balanced bisection [0.25, 0.75]
        centrality = max(0.0, 1.0 - 2.0 * abs(u - 0.5))
        sig = 0.35 * centrality

        if association_margins is not None and idx < len(association_margins):
            m = association_margins[idx]
            if m is not None and m < 0.65:
                sig += 1.5 * (1.0 - max(0.0, m) / 0.65)
        if sensor_residuals is not None and idx < len(sensor_residuals):
            r = sensor_residuals[idx]
            if r is not None and r > 0.12:
                sig += 1.2 * min(1.0, (r - 0.12) / 0.35)
        if lidar_counts is not None and idx < len(lidar_counts):
            cnt = lidar_counts[idx]
            if cnt is not None and cnt < 8:
                sig += 0.6 * (1.0 - max(0, cnt) / 8.0)

        # Also check any box-level needs_review / unknown visibility hint
        if isinstance(db, Mapping):
            vis = str(db.get("visibility") or (db.get("attributes") or {}).get("visibility") or "full")
            nr = bool(db.get("needs_review") or (db.get("attributes") or {}).get("needs_review", False))
        else:
            vis = str(getattr(db, "visibility", "full"))
            attrs = getattr(db, "attributes", None) or {}
            nr = bool(getattr(db, "needs_review", False) or attrs.get("needs_review", False))
        if vis == "unknown":
            sig += 1.25
        if nr:
            sig += 0.55

        scored.append((sig, -abs(ts - t_mid), -fidx))

    if not scored:
        return ((left_frame + right_frame) // 2) if (right_frame - left_frame > 1) else None
    best = max(scored)
    return -best[2]


def estimate_segment_uncertainty(
    left_box: Any,
    right_box: Any,
    draft_boxes: Sequence[Any],
    *,
    category_name: str = "vehicle.car",
    sensor_residuals: Sequence[float | None] | None = None,
    lidar_counts: Sequence[int | None] | None = None,
    association_margins: Sequence[float | None] | None = None,
    has_sensor_coverage: bool = True,
    left_adjacent: Any | None = None,
    right_adjacent: Any | None = None,
    calibration_table: Mapping[tuple[str, str, str], tuple[int, int]] | None = None,
) -> UncertaintyRecord:
    """Estimate calibrated label-free P(3D IoU >= 0.95), risk score, max gap, and review frame."""
    table = MINI_TRAIN_CALIBRATION_TABLE if calibration_table is None else calibration_table
    lf, l_ts, lc, ls, lq = _extract_pose_ts_frame(left_box)
    rf, r_ts, rc, rs, rq = _extract_pose_ts_frame(right_box)
    span_s = max(0.0, (r_ts - l_ts) / _US_TO_S)

    dx = rc[0] - lc[0]
    dy = rc[1] - lc[1]
    dz = abs(rc[2] - lc[2])
    d_xy = math.hypot(dx, dy)
    v_chord = d_xy / max(span_s, 1e-3)
    yaw_l = yaw_from_quat(lq)
    yaw_r = yaw_from_quat(rq)
    abs_dyaw_deg = abs(math.degrees(wrap_angle_rad(yaw_r - yaw_l)))

    # Heading-to-chord misalignment (label-free turn/maneuver observability signal)
    max_misalign_deg = 0.0
    if d_xy >= 0.25:
        cyaw = math.atan2(dy, dx)
        max_misalign_deg = max(
            abs(math.degrees(wrap_angle_rad(yaw_l - cyaw))),
            abs(math.degrees(wrap_angle_rad(yaw_r - cyaw))),
        )

    # Acceleration proxy from adjacent confirmed anchors if provided
    accel_proxy = 0.0
    if left_adjacent is not None:
        _, la_ts, la_c, _, _ = _extract_pose_ts_frame(left_adjacent)
        dt_l = (l_ts - la_ts) / _US_TO_S
        if 1e-3 <= dt_l <= 18.0:
            v_l = math.hypot(lc[0] - la_c[0], lc[1] - la_c[1]) / dt_l
            accel_proxy = max(accel_proxy, abs(v_chord - v_l) / max(0.5 * (dt_l + span_s), 0.25))
    if right_adjacent is not None:
        _, ra_ts, ra_c, _, _ = _extract_pose_ts_frame(right_adjacent)
        dt_r = (ra_ts - r_ts) / _US_TO_S
        if 1e-3 <= dt_r <= 18.0:
            v_r = math.hypot(ra_c[0] - rc[0], ra_c[1] - rc[1]) / dt_r
            accel_proxy = max(accel_proxy, abs(v_r - v_chord) / max(0.5 * (span_s + dt_r), 0.25))

    # Aggregate observable sensor & association metrics
    valid_res = [float(v) for v in (sensor_residuals or ()) if v is not None and math.isfinite(float(v))]
    agg_resid = (sum(valid_res) / len(valid_res)) if valid_res else None
    max_resid = max(valid_res) if valid_res else None

    valid_pts = [int(v) for v in (lidar_counts or ()) if v is not None]
    min_pts = min(valid_pts) if valid_pts else None
    mean_pts = (sum(valid_pts) / len(valid_pts)) if valid_pts else None

    valid_margins = [float(v) for v in (association_margins or ()) if v is not None and math.isfinite(float(v))]
    min_margin = min(valid_margins) if valid_margins else None

    suggested_frame = _pick_suggested_review_frame(
        lf,
        rf,
        l_ts,
        r_ts,
        draft_boxes,
        sensor_residuals=sensor_residuals,
        lidar_counts=lidar_counts,
        association_margins=association_margins,
    )

    class_family = classify_category_family(category_name)
    motion_bucket = classify_observable_motion_bucket(d_xy, dz, abs_dyaw_deg)
    gap_bucket = gap_s_to_bucket(span_s)

    reasons: list[str] = []

    # 1. Explicit no-sensor-coverage guard
    if not has_sensor_coverage:
        reasons.append("coverage_gap_no_sensor")
        if motion_bucket in ("moving_straight", "turn"):
            reasons.append(f"motion_{motion_bucket}")
        base_risk = 0.85 if motion_bucket != "exact_static" else 0.65
        return UncertaintyRecord(
            est_pass_prob_095=None,
            calibration_support="no_sensor_support",
            risk_score=round(min(1.0, base_risk), 6),
            risk_reasons=tuple(reasons),
            recommended_max_gap_s=None,
            suggested_review_frame=suggested_frame,
            sensor_residual_m=round(agg_resid, 6) if agg_resid is not None else None,
            lidar_point_count=min_pts,
            association_margin=round(min_margin, 6) if min_margin is not None else None,
        )

    # 2. Check calibration support strictly within the matching class family (NEVER borrow car stats for VRU!)
    stratum_rec = table.get((class_family, motion_bucket, gap_bucket))
    has_support = (
        class_family in ("stationary", "road_vehicle", "vru")
        and stratum_rec is not None
        and stratum_rec[1] >= MIN_CALIBRATION_SUPPORT_N
    )
    rec_max_gap = _recommended_max_gap_for_stratum(class_family, motion_bucket, table)

    if not has_support:
        reasons.append("insufficient_calibration_support")
        if class_family not in ("stationary", "road_vehicle", "vru"):
            reasons.append("uncalibrated_category_family")
        if motion_bucket == "turn":
            reasons.append("turning_maneuver")
        if is_narrow_vru_category(category_name):
            reasons.append("narrow_footprint_vru")
        if min_margin is not None and min_margin < 0.65:
            reasons.append("ambiguous_association")
        if max_resid is not None and max_resid > 0.25:
            reasons.append("high_sensor_residual")
        if min_pts is not None and min_pts < 5:
            reasons.append("sparse_lidar_support")

        risk_uncal = 0.55 + 0.15 * min(1.0, span_s / 4.0)
        if motion_bucket in ("moving_straight", "turn"):
            risk_uncal += 0.20
        if min_margin is not None and min_margin < 0.65:
            risk_uncal += 0.12
        return UncertaintyRecord(
            est_pass_prob_095=None,
            calibration_support="insufficient_evidence",
            risk_score=round(min(1.0, max(0.0, risk_uncal)), 6),
            risk_reasons=tuple(reasons),
            recommended_max_gap_s=rec_max_gap,
            suggested_review_frame=suggested_frame,
            sensor_residual_m=round(agg_resid, 6) if agg_resid is not None else None,
            lidar_point_count=min_pts,
            association_margin=round(min_margin, 6) if min_margin is not None else None,
        )

    # 3. Calibrated Laplace-smoothed empirical base P(3D IoU >= 0.95) on mini_train
    assert stratum_rec is not None
    n_pass, n_tot = stratum_rec
    p_base = (n_pass + 0.5) / (n_tot + 1.0)

    # Observable adjustments in log-odds space (bounded, monotone, strictly label-free)
    p_clamped = max(1e-4, min(1.0 - 1e-4, p_base))
    logit = math.log(p_clamped / (1.0 - p_clamped))

    # Motion / maneuver observables
    if motion_bucket == "turn":
        reasons.append("turning_maneuver")
        if abs_dyaw_deg >= 30.0:
            logit -= 0.45 * min(2.0, (abs_dyaw_deg - 30.0) / 30.0)
            reasons.append("sharp_turn_yaw_change")
    elif motion_bucket == "moving_straight":
        reasons.append("moving_segment")
    elif motion_bucket == "jitter_static":
        reasons.append("endpoint_pose_drift")

    if max_misalign_deg >= 15.0:
        logit -= 0.40 * min(2.0, (max_misalign_deg - 15.0) / 20.0)
        reasons.append("heading_chord_misalignment")

    if accel_proxy >= 1.2:
        logit -= 0.35 * min(2.0, (accel_proxy - 1.2) / 1.8)
        reasons.append("speed_change_acceleration")

    if span_s > 4.0 and motion_bucket != "exact_static":
        logit -= 0.20 * min(2.0, (span_s - 4.0) / 4.0)
        reasons.append("long_anchor_span")

    # Sensor residual observable
    if max_resid is not None and max_resid > 0.18:
        pen = 0.85 * min(2.0, (max_resid - 0.18) / 0.25)
        logit -= pen
        reasons.append("high_sensor_residual")
    elif agg_resid is not None and agg_resid <= 0.10 and mean_pts is not None and mean_pts >= 20:
        logit += 0.15

    # LiDAR density observable
    if min_pts is not None:
        if min_pts == 0:
            logit -= 0.70
            reasons.append("zero_lidar_points")
        elif min_pts < 5:
            logit -= 0.35
            reasons.append("sparse_lidar_support")

    # Association ambiguity observable
    if min_margin is not None and min_margin < 0.65:
        logit -= 0.90 * (1.0 - max(0.0, min_margin) / 0.65)
        reasons.append("ambiguous_association")

    # VRU & narrow footprint observability notices
    if class_family == "vru":
        if is_narrow_vru_category(category_name) and (motion_bucket != "exact_static" or abs_dyaw_deg >= 8.0):
            reasons.append("narrow_footprint_vru")
        elif not is_rigid_category(category_name) and motion_bucket != "exact_static":
            reasons.append("nonrigid_vru_articulation")

    # Check if any draft box carries unknown visibility or needs_review
    for db in draft_boxes:
        if isinstance(db, Mapping):
            vis = str(db.get("visibility") or (db.get("attributes") or {}).get("visibility") or "full")
        else:
            vis = str(getattr(db, "visibility", "full"))
        if vis == "unknown":
            logit -= 0.65
            if "unknown_visibility" not in reasons:
                reasons.append("unknown_visibility")
            break

    logit_c = max(-12.0, min(12.0, logit))
    est_prob = 1.0 / (1.0 + math.exp(-logit_c))
    risk_score = max(0.0, min(1.0, 1.0 - est_prob))

    # Boost risk slightly when ambiguity or unknown visibility triggers even on slow tracks
    if "ambiguous_association" in reasons or "unknown_visibility" in reasons:
        risk_score = max(risk_score, 0.60)

    cal_support = "high_risk" if (est_prob < 0.75 or risk_score >= 0.55) else "calibrated"
    return UncertaintyRecord(
        est_pass_prob_095=round(est_prob, 6),
        calibration_support=cal_support,
        risk_score=round(risk_score, 6),
        risk_reasons=tuple(reasons),
        recommended_max_gap_s=rec_max_gap,
        suggested_review_frame=suggested_frame,
        sensor_residual_m=round(agg_resid, 6) if agg_resid is not None else None,
        lidar_point_count=min_pts,
        association_margin=round(min_margin, 6) if min_margin is not None else None,
    )


# ---------------------------------------------------------------------------
# Pure-Stdlib Active Review Frame Selection (Kinematic + Ambiguity + Residual Bisection)
# ---------------------------------------------------------------------------


@dataclass
class _ActiveSegState:
    segment_id: str
    scene_token: str
    track_id: str
    category: str
    start_frame: int
    end_frame: int
    span_s: float
    risk_score: float
    est_pass_prob_095: float | None
    calibration_support: str
    risk_reasons: tuple[str, ...]
    suggested_review_frame: int | None
    sensor_residual_m: float | None
    association_margin: float | None
    lidar_point_count: int | None
    has_sensor_coverage: bool
    disagreement_by_frame: dict[int, float]
    residual_by_frame: dict[int, float]
    margin_by_frame: dict[int, float]
    frame_timestamps_us: dict[int, int]
    bisect_depth: int = 0

    def interior_frames(self) -> list[int]:
        return list(range(self.start_frame + 1, self.end_frame))

    def _inferred_motion_bucket(self) -> str:
        if "turning_maneuver" in self.risk_reasons or "sharp_turn_yaw_change" in self.risk_reasons:
            return "turn"
        if "moving_segment" in self.risk_reasons:
            return "moving_straight"
        if "endpoint_pose_drift" in self.risk_reasons:
            return "jitter_static"
        if self.est_pass_prob_095 is not None and self.est_pass_prob_095 >= 0.90:
            return "exact_static"
        return "jitter_static"

    def _calibrated_prob_at_span(self, span_s: float) -> float | None:
        fam = classify_category_family(self.category)
        mb = self._inferred_motion_bucket()
        gb = gap_s_to_bucket(span_s)
        rec = MINI_TRAIN_CALIBRATION_TABLE.get((fam, mb, gb))
        if rec is not None and rec[1] >= MIN_CALIBRATION_SUPPORT_N:
            return (rec[0] + 0.5) / (rec[1] + 1.0)
        return None

    def priority(self) -> float:
        inter = self.end_frame - self.start_frame - 1
        if inter <= 0:
            return -1.0

        # Expected Value of Information (EVOI): expected extra boxes passing IoU >= 0.95
        # from confirming 1 midpoint anchor, strictly using label-free mini_train calibration!
        p_cur = (
            float(self.est_pass_prob_095)
            if self.est_pass_prob_095 is not None
            else max(0.05, min(0.95, 1.0 - float(self.risk_score)))
        )
        p_half_cal = self._calibrated_prob_at_span(0.5 * self.span_s)
        if p_half_cal is not None:
            # Anchor calibrated lift relative to current p_cur
            p_cur_cal = self._calibrated_prob_at_span(self.span_s)
            if p_cur_cal is not None:
                lift = max(0.0, p_half_cal - p_cur_cal)
            else:
                lift = max(0.0, p_half_cal - p_cur)
        else:
            # Conservative monotone fallback lift when stratum lacks support
            lift = max(0.0, 0.25 * (1.0 - p_cur))

        # Expected rescued boxes = clicked anchor (1 - p_cur) + remaining (inter - 1) * lift
        evoi = (1.0 - p_cur) + float(inter - 1) * lift

        # Safety/review priority boost for explicit observable anomalies (ambiguity, residual, no-sensor)
        safety_bonus = 0.0
        if self.association_margin is not None and self.association_margin < 0.65:
            safety_bonus += 1.25 * (1.0 - max(0.0, self.association_margin) / 0.65)
        if self.sensor_residual_m is not None and self.sensor_residual_m > 0.18:
            safety_bonus += 0.90 * min(1.5, (self.sensor_residual_m - 0.18) / 0.25)
        if self.lidar_point_count is not None and self.lidar_point_count < 5:
            safety_bonus += 0.35 * (1.0 - max(0, self.lidar_point_count) / 5.0)
        if not self.has_sensor_coverage:
            safety_bonus += 0.75
        if "unknown_visibility" in self.risk_reasons or "ambiguous_association" in self.risk_reasons:
            safety_bonus += 0.95

        max_dis = max(
            (self.disagreement_by_frame.get(f, 0.0) for f in range(self.start_frame + 1, self.end_frame)),
            default=0.0,
        )
        if max_dis >= 0.15:
            safety_bonus += 0.35 * min(1.5, max_dis)

        return evoi + safety_bonus

    def choose_frame(self) -> int:
        cands = self.interior_frames()
        if len(cands) == 1:
            return cands[0]

        # If caller supplied an explicit suggested_review_frame inside central band on depth 0, consider it
        n_span = float(self.end_frame - self.start_frame)
        central = [f for f in cands if 0.25 <= (f - self.start_frame) / n_span <= 0.75]
        pool = central if central else cands

        mid_f = 0.5 * (self.start_frame + self.end_frame)
        best_f = pool[0]
        best_key = (-1e9, -1e9, -10**9)

        for f in pool:
            sig = 0.0
            m = self.margin_by_frame.get(f)
            if m is not None and m < 0.65:
                sig += 1.8 * (1.0 - max(0.0, m) / 0.65)
            r = self.residual_by_frame.get(f)
            if r is not None and r > 0.12:
                sig += 1.4 * min(1.5, (r - 0.12) / 0.25)
            d = self.disagreement_by_frame.get(f, 0.0)
            if d >= 0.08:
                sig += 1.2 * min(2.0, d)
            if self.bisect_depth == 0 and self.suggested_review_frame == f:
                sig += 0.35
            # Balanced midpoint tie-breaker
            cent = 1.0 - 2.0 * abs((f - self.start_frame) / n_span - 0.5)
            score = sig + 0.40 * cent
            key = (round(score, 9), -abs(f - mid_f), -f)
            if key > best_key:
                best_key = key
                best_f = f
        return best_f


def _coerce_segment_state(seg: SegmentRiskSummary | Mapping[str, Any], idx: int) -> _ActiveSegState:
    if isinstance(seg, SegmentRiskSummary):
        u = seg.uncertainty
        return _ActiveSegState(
            segment_id=seg.segment_id,
            scene_token=seg.scene_token,
            track_id=seg.track_id,
            category=seg.native_category,
            start_frame=seg.start_frame,
            end_frame=seg.end_frame,
            span_s=float(seg.span_s),
            risk_score=float(u.risk_score),
            est_pass_prob_095=u.est_pass_prob_095,
            calibration_support=u.calibration_support,
            risk_reasons=u.risk_reasons,
            suggested_review_frame=u.suggested_review_frame,
            sensor_residual_m=u.sensor_residual_m,
            association_margin=u.association_margin,
            lidar_point_count=u.lidar_point_count,
            has_sensor_coverage=bool(seg.has_sensor_coverage),
            disagreement_by_frame={},
            residual_by_frame={},
            margin_by_frame={},
            frame_timestamps_us={},
        )

    unc = seg.get("uncertainty")
    if isinstance(unc, UncertaintyRecord):
        risk_score = float(unc.risk_score)
        est_p = unc.est_pass_prob_095
        cal_sup = unc.calibration_support
        reasons = tuple(unc.risk_reasons)
        sug_f = unc.suggested_review_frame
        s_res = unc.sensor_residual_m
        a_mar = unc.association_margin
        l_pts = unc.lidar_point_count
    elif isinstance(unc, Mapping):
        risk_score = float(unc.get("risk_score", seg.get("risk_score", 0.5)))
        est_p = float(unc["est_pass_prob_095"]) if unc.get("est_pass_prob_095") is not None else None
        cal_sup = str(unc.get("calibration_support", "insufficient_evidence"))
        reasons = tuple(str(r) for r in unc.get("risk_reasons", ()))
        sug_f = int(unc["suggested_review_frame"]) if unc.get("suggested_review_frame") is not None else None
        s_res = float(unc["sensor_residual_m"]) if unc.get("sensor_residual_m") is not None else None
        a_mar = float(unc["association_margin"]) if unc.get("association_margin") is not None else None
        l_pts = int(unc["lidar_point_count"]) if unc.get("lidar_point_count") is not None else None
    else:
        risk_score = float(seg.get("risk_score", 0.5))
        est_p = float(seg["est_pass_prob_095"]) if seg.get("est_pass_prob_095") is not None else None
        cal_sup = str(seg.get("calibration_support", "insufficient_evidence"))
        reasons = tuple(str(r) for r in seg.get("risk_reasons", ()))
        sug_f = int(seg["suggested_review_frame"]) if seg.get("suggested_review_frame") is not None else None
        s_res = float(seg["sensor_residual_m"]) if seg.get("sensor_residual_m") is not None else None
        a_mar = float(seg["association_margin"]) if seg.get("association_margin") is not None else None
        l_pts = int(seg["lidar_point_count"]) if seg.get("lidar_point_count") is not None else None

    sf = int(seg["start_frame"])
    ef = int(seg["end_frame"])
    span_s = float(seg.get("span_s", max(0.0, (ef - sf) * 0.5)))
    return _ActiveSegState(
        segment_id=str(seg.get("segment_id") or f"seg_{idx:04d}"),
        scene_token=str(seg.get("scene_token") or "scene"),
        track_id=str(seg.get("track_id") or f"trk_{idx:04d}"),
        category=str(seg.get("native_category") or seg.get("category_name") or "vehicle.car"),
        start_frame=sf,
        end_frame=ef,
        span_s=span_s,
        risk_score=risk_score,
        est_pass_prob_095=est_p,
        calibration_support=cal_sup,
        risk_reasons=reasons,
        suggested_review_frame=sug_f,
        sensor_residual_m=s_res,
        association_margin=a_mar,
        lidar_point_count=l_pts,
        has_sensor_coverage=bool(seg.get("has_sensor_coverage", True)),
        disagreement_by_frame={int(k): float(v) for k, v in (seg.get("disagreement_by_frame") or {}).items()},
        residual_by_frame={int(k): float(v) for k, v in (seg.get("residual_by_frame") or {}).items()},
        margin_by_frame={int(k): float(v) for k, v in (seg.get("margin_by_frame") or {}).items()},
        frame_timestamps_us={int(k): int(v) for k, v in (seg.get("frame_timestamps_us") or {}).items()},
    )


def select_active_review_frames(
    segments: Sequence[SegmentRiskSummary | Mapping[str, Any]],
    budget_k: int,
) -> list[dict[str, Any]]:
    """Pure-stdlib kinematic + ambiguity + sensor-residual bisection ranker.

    Iteratively chooses up to ``budget_k`` highest-value extra human anchor frames, dynamically
    bisecting each selected segment so subsequent budget clicks spread across the highest-risk
    unsplit spans rather than clustering inside one interval.
    """
    k_budget = max(0, int(budget_k))
    if k_budget == 0 or not segments:
        return []

    pool: list[_ActiveSegState] = [
        st for st in (_coerce_segment_state(s, i) for i, s in enumerate(segments)) if (st.end_frame - st.start_frame) > 1
    ]
    selected: list[dict[str, Any]] = []

    for rank in range(1, k_budget + 1):
        if not pool:
            break
        best_idx = max(
            range(len(pool)),
            key=lambda i: (
                round(pool[i].priority(), 9),
                pool[i].span_s,
                pool[i].scene_token,
                pool[i].track_id,
                -pool[i].start_frame,
            ),
        )
        seg = pool.pop(best_idx)
        prio = seg.priority()
        if prio <= 0.0:
            break
        chosen_f = seg.choose_frame()
        total_df = max(1, seg.end_frame - seg.start_frame)
        frac_l = (chosen_f - seg.start_frame) / total_df
        frac_r = (seg.end_frame - chosen_f) / total_df

        selected.append(
            {
                "rank": rank,
                "segment_id": seg.segment_id,
                "scene_token": seg.scene_token,
                "track_id": seg.track_id,
                "category": seg.category,
                "frame_index": chosen_f,
                "left_frame": seg.start_frame,
                "right_frame": seg.end_frame,
                "span_s": round(seg.span_s, 4),
                "priority_score": round(prio, 6),
                "expected_risk_reduction": round(prio * 0.55, 6),
                "reasons": list(seg.risk_reasons) if seg.risk_reasons else ["high_segment_uncertainty"],
            }
        )

        # Dynamically bisect segment into [start_frame, chosen_f] and [chosen_f, end_frame]
        for sub_sf, sub_ef, sub_frac in ((seg.start_frame, chosen_f, frac_l), (chosen_f, seg.end_frame, frac_r)):
            if sub_ef - sub_sf <= 1:
                continue
            sub_span = seg.span_s * sub_frac
            # Halving span reduces kinematic interpolation risk quadratically/sublinearly
            risk_decay = max(0.25, sub_frac ** 1.15)
            sub_risk = max(0.05, min(1.0, seg.risk_score * risk_decay))
            sub_prob = (
                min(0.99, 1.0 - (1.0 - seg.est_pass_prob_095) * risk_decay)
                if seg.est_pass_prob_095 is not None
                else None
            )
            sub_res_vals = [v for f, v in seg.residual_by_frame.items() if sub_sf < f < sub_ef]
            sub_mar_vals = [v for f, v in seg.margin_by_frame.items() if sub_sf < f < sub_ef]
            # Once the peak ambiguous/residual frame is confirmed, clear resolved point anomalies on child spans
            sub_res = (
                (sum(sub_res_vals) / len(sub_res_vals))
                if sub_res_vals
                else (None if seg.residual_by_frame else (seg.sensor_residual_m * 0.5 if seg.sensor_residual_m is not None else None))
            )
            sub_mar = (
                min(sub_mar_vals)
                if sub_mar_vals
                else (None if seg.margin_by_frame else None)
            )
            sub_reasons = tuple(
                r
                for r in seg.risk_reasons
                if not (
                    (r == "ambiguous_association" and (sub_mar is None or sub_mar >= 0.65))
                    or (r == "high_sensor_residual" and (sub_res is None or sub_res <= 0.18))
                )
            )
            pool.append(
                _ActiveSegState(
                    segment_id=f"{seg.segment_id}:F{sub_sf}-F{sub_ef}",
                    scene_token=seg.scene_token,
                    track_id=seg.track_id,
                    category=seg.category,
                    start_frame=sub_sf,
                    end_frame=sub_ef,
                    span_s=sub_span,
                    risk_score=sub_risk,
                    est_pass_prob_095=sub_prob,
                    calibration_support=seg.calibration_support,
                    risk_reasons=sub_reasons,
                    suggested_review_frame=None,
                    sensor_residual_m=sub_res,
                    association_margin=sub_mar,
                    lidar_point_count=seg.lidar_point_count,
                    has_sensor_coverage=seg.has_sensor_coverage,
                    disagreement_by_frame={f: v for f, v in seg.disagreement_by_frame.items() if sub_sf < f < sub_ef},
                    residual_by_frame={f: v for f, v in seg.residual_by_frame.items() if sub_sf < f < sub_ef},
                    margin_by_frame={f: v for f, v in seg.margin_by_frame.items() if sub_sf < f < sub_ef},
                    frame_timestamps_us=seg.frame_timestamps_us,
                    bisect_depth=seg.bisect_depth + 1,
                )
            )

    return selected


def recommend_deployable_interval(
    left_box: Any,
    right_box: Any,
    draft_boxes: Sequence[Any] = (),
    *,
    category_name: str = "vehicle.car",
    sensor_residuals: Sequence[float | None] | None = None,
    lidar_counts: Sequence[int | None] | None = None,
    association_margins: Sequence[float | None] | None = None,
    has_sensor_coverage: bool = True,
    require_sensor_coverage: bool = False,
    target_all_pass_prob: float = 0.95,
    window_calibration_table: Mapping[tuple[str, str, str], tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Deployable label-free Studio decision: recommend accepting an interval OR request another keyframe.

    Uses ONLY endpoint keyframes, optional label-free sensor/association observables, and the
    `mini_train`-calibrated window all-pass (`min intermediate 3D IoU >= 0.95`) lookup table.
    ZERO intermediate ground truth is ever accessed.
    """
    wtable = MINI_TRAIN_WINDOW_CALIBRATION_TABLE if window_calibration_table is None else window_calibration_table
    lf, l_ts, lc, ls, lq = _extract_pose_ts_frame(left_box)
    rf, r_ts, rc, rs, rq = _extract_pose_ts_frame(right_box)
    span_s = max(0.0, (r_ts - l_ts) / _US_TO_S)
    inter_frames = max(0, rf - lf - 1)

    dx = rc[0] - lc[0]
    dy = rc[1] - lc[1]
    dz = abs(rc[2] - lc[2])
    d_xy = math.hypot(dx, dy)
    abs_dyaw_deg = abs(math.degrees(wrap_angle_rad(yaw_from_quat(rq) - yaw_from_quat(lq))))
    max_size_diff_m = max(abs(ls[0] - rs[0]), abs(ls[1] - rs[1]), abs(ls[2] - rs[2]))

    class_family = classify_category_family(category_name)
    motion_bucket = classify_observable_motion_bucket(d_xy, dz, abs_dyaw_deg)
    gap_bucket = gap_s_to_bucket(span_s)

    suggested = _pick_suggested_review_frame(
        lf,
        rf,
        l_ts,
        r_ts,
        draft_boxes,
        sensor_residuals=sensor_residuals,
        lidar_counts=lidar_counts,
        association_margins=association_margins,
    )

    # No intermediate frames -> nothing to interpolate
    if inter_frames <= 0:
        return {
            "action": "no_intermediate_frames",
            "recommend_interval": False,
            "request_keyframe": False,
            "est_all_pass_prob_095": None,
            "recommended_max_gap_s": None,
            "suggested_review_frame": None,
            "class_family": class_family,
            "motion_bucket": motion_bucket,
            "gap_bucket": gap_bucket,
            "span_s": round(span_s, 6),
            "reasons": ["adjacent_frames_no_interior"],
        }

    reasons: list[str] = []
    if require_sensor_coverage and not has_sensor_coverage:
        return {
            "action": "request_keyframe",
            "recommend_interval": False,
            "request_keyframe": True,
            "est_all_pass_prob_095": None,
            "recommended_max_gap_s": None,
            "suggested_review_frame": suggested,
            "class_family": class_family,
            "motion_bucket": motion_bucket,
            "gap_bucket": gap_bucket,
            "span_s": round(span_s, 6),
            "reasons": ["coverage_gap_no_sensor"],
        }

    rec = wtable.get((class_family, motion_bucket, gap_bucket))
    rec_max_gap = _recommended_max_gap_for_stratum(
        class_family,
        motion_bucket,
        wtable,
        target_prob=target_all_pass_prob,
    )
    if class_family not in ("stationary", "road_vehicle", "vru") or rec is None or rec[1] < MIN_CALIBRATION_SUPPORT_N:
        return {
            "action": "request_keyframe",
            "recommend_interval": False,
            "request_keyframe": True,
            "est_all_pass_prob_095": None,
            "recommended_max_gap_s": rec_max_gap,
            "suggested_review_frame": suggested,
            "class_family": class_family,
            "motion_bucket": motion_bucket,
            "gap_bucket": gap_bucket,
            "span_s": round(span_s, 6),
            "reasons": ["insufficient_window_calibration_support"],
        }

    p_win = (rec[0] + 0.5) / (rec[1] + 1.0)
    # Observable safety vetoes (100% label-free)
    if max_size_diff_m > 0.03:
        reasons.append("endpoint_size_mismatch")
    valid_res = [float(v) for v in (sensor_residuals or ()) if v is not None and math.isfinite(float(v))]
    if valid_res and max(valid_res) > 0.18:
        reasons.append("high_sensor_residual")
    valid_pts = [int(v) for v in (lidar_counts or ()) if v is not None]
    if valid_pts and min(valid_pts) == 0:
        reasons.append("zero_lidar_points_in_interior")
    valid_mar = [float(v) for v in (association_margins or ()) if v is not None and math.isfinite(float(v))]
    if valid_mar and min(valid_mar) < 0.65:
        reasons.append("ambiguous_association")
    for db in draft_boxes:
        vis = str(db.get("visibility") if isinstance(db, Mapping) else getattr(db, "visibility", "full"))
        if vis == "unknown":
            reasons.append("unknown_visibility")
            break

    # Monotone calibrated window-all-pass rule: recommend accepting interval ONLY when
    # stratum meets target_all_pass_prob across all shorter buckets up to span_s AND zero safety vetoes fire.
    gap_cap_ok = rec_max_gap is not None and rec_max_gap >= 1.0 and span_s <= (rec_max_gap + 0.60)
    prob_ok = p_win >= target_all_pass_prob
    if gap_cap_ok and prob_ok and not reasons:
        return {
            "action": "accept_interval",
            "recommend_interval": True,
            "request_keyframe": False,
            "est_all_pass_prob_095": round(p_win, 6),
            "recommended_max_gap_s": rec_max_gap,
            "suggested_review_frame": suggested,
            "class_family": class_family,
            "motion_bucket": motion_bucket,
            "gap_bucket": gap_bucket,
            "span_s": round(span_s, 6),
            "reasons": ["calibrated_all_pass_supported"],
        }

    if not prob_ok or not gap_cap_ok:
        reasons.append(f"window_all_pass_below_target:{motion_bucket}:{gap_bucket}")
    return {
        "action": "request_keyframe",
        "recommend_interval": False,
        "request_keyframe": True,
        "est_all_pass_prob_095": round(p_win, 6),
        "recommended_max_gap_s": rec_max_gap,
        "suggested_review_frame": suggested,
        "class_family": class_family,
        "motion_bucket": motion_bucket,
        "gap_bucket": gap_bucket,
        "span_s": round(span_s, 6),
        "reasons": list(dict.fromkeys(reasons)),
    }
