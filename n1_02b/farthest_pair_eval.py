"""Offline Farthest Valid Keyframe Pair Evaluator (`min intermediate 3D IoU >= 0.95`)
and Held-Out Deployable Label-Free Studio Interval Recommendation Evaluator.

STRICTLY OFFLINE EVALUATION MODULE (uses ground truth strictly for scoring; NEVER imported by
Studio runtime, detection import, tracking, interpolation, or deployable recommendation).
100% pure Python 3.10+ standard library + internal `n1_02b` modules.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from n1_02b.contract import (
    AnchorBox,
    TargetQuery,
    box_global_to_lidar,
    quat_normalize,
    wrap_angle_rad,
    yaw_from_quat,
)
from n1_02b.gap_calibration import recommend_deployable_interval
from n1_02b.independent_scorer import (
    ALL_23_NUSCENES_CATEGORIES,
    ScorerBox,
    box_3d_iou_auto,
    upright_box_3d_iou,
)
from n1_02b.motion_adapters import predict_segment_boxes
from n1_02b.track_lifecycle import classify_category_family

_US_TO_S = 1_000_000.0
PRIMARY_IOU_THRESHOLD = 0.95


def _gt_to_anchor(g: ScorerBox) -> AnchorBox:
    return AnchorBox(
        scene_token=g.scene_token,
        frame_index=g.frame_index,
        sample_token=g.sample_token,
        timestamp_us=g.timestamp_us,
        track_id=g.track_id,
        center_xyz=g.center_xyz,
        size_wlh=g.size_wlh,
        rotation_wxyz=quat_normalize(g.rotation_wxyz),
        confirmed=True,
    )


def _gt_to_query(g: ScorerBox) -> TargetQuery:
    return TargetQuery(
        scene_token=g.scene_token,
        frame_index=g.frame_index,
        sample_token=g.sample_token,
        timestamp_us=g.timestamp_us,
        track_id=g.track_id,
    )


def _is_valid_gt_box(g: ScorerBox) -> bool:
    return (
        all(math.isfinite(v) for v in g.center_xyz)
        and all(math.isfinite(v) and v > 0.0 for v in g.size_wlh)
        and all(math.isfinite(v) for v in g.rotation_wxyz)
        and sum(v * v for v in g.rotation_wxyz) > 1e-12
    )


def _is_upright_gt(g: ScorerBox) -> bool:
    return abs(g.rotation_wxyz[1]) < 1e-6 and abs(g.rotation_wxyz[2]) < 1e-6


def _fast_exact_iou_3d(pred: Any, gt: ScorerBox) -> float:
    """Use exact upright 3D IoU when both boxes are upright (verified < 3e-15 vs full 3D), else full 3D."""
    pq = pred.rotation_wxyz
    if abs(pq[1]) < 1e-6 and abs(pq[2]) < 1e-6 and _is_upright_gt(gt):
        return float(upright_box_3d_iou(pred, gt))
    val, _ = box_3d_iou_auto(pred, gt)
    return float(val)


def classify_track_motion_scenario_offline(track_boxes: Sequence[ScorerBox]) -> str:
    """Offline motion scenario classification for benchmark stratification ONLY (never fed to Studio)."""
    ordered = sorted(track_boxes, key=lambda b: b.frame_index)
    if len(ordered) < 2:
        return "insufficient_span"

    # Compute displacements, per-step speeds, yaw changes, and accelerations
    first = ordered[0]
    last = ordered[-1]
    max_disp_from_start = max(
        math.hypot(b.center_xyz[0] - first.center_xyz[0], b.center_xyz[1] - first.center_xyz[1])
        for b in ordered
    )
    max_dz = max(abs(b.center_xyz[2] - first.center_xyz[2]) for b in ordered)

    yaws = [yaw_from_quat(b.rotation_wxyz) for b in ordered]
    max_yaw_from_start_deg = max(abs(math.degrees(wrap_angle_rad(y - yaws[0]))) for y in yaws)
    cum_yaw_deg = 0.0
    speeds: list[float] = []
    step_dts: list[float] = []
    for a, b in zip(ordered, ordered[1:]):
        if b.frame_index != a.frame_index + 1:
            continue
        dt = (b.timestamp_us - a.timestamp_us) / _US_TO_S
        if dt <= 1e-3:
            continue
        dxy = math.hypot(b.center_xyz[0] - a.center_xyz[0], b.center_xyz[1] - a.center_xyz[1])
        speeds.append(dxy / dt)
        step_dts.append(dt)
        dy = abs(math.degrees(wrap_angle_rad(yaw_from_quat(b.rotation_wxyz) - yaw_from_quat(a.rotation_wxyz))))
        cum_yaw_deg += dy

    max_spd = max(speeds) if speeds else 0.0
    min_spd = min(speeds) if speeds else 0.0
    max_accel = 0.0
    for k in range(1, len(speeds)):
        dt_avg = 0.5 * (step_dts[k] + step_dts[k - 1])
        if dt_avg > 1e-3:
            max_accel = max(max_accel, abs(speeds[k] - speeds[k - 1]) / dt_avg)

    if max_disp_from_start <= 0.05 and max_dz <= 0.05 and max_yaw_from_start_deg <= 1.0:
        return "exact_stationary"
    if max_disp_from_start < 0.80 and max_spd < 0.60 and max_yaw_from_start_deg < 10.0:
        return "jitter_stationary"

    eff_yaw_deg = max(max_yaw_from_start_deg, cum_yaw_deg if max_disp_from_start >= 1.5 else max_yaw_from_start_deg)
    has_speed_change = max_accel >= 1.5 and (max_spd - min_spd) >= 1.5
    has_stop_and_go = min_spd < 0.30 and max_spd >= 1.50

    if eff_yaw_deg >= 15.0 and has_speed_change:
        return "turn_with_speed_change"
    if eff_yaw_deg >= 45.0:
        return "sharp_turn"
    if eff_yaw_deg >= 15.0:
        return "ordinary_turn"
    if has_stop_and_go:
        return "stop_and_go"
    if has_speed_change:
        return "accel_or_brake"
    return "steady_straight"


def evaluate_single_interval(
    track_by_frame: Mapping[int, ScorerBox],
    left_frame: int,
    right_frame: int,
    *,
    curve_mode: str = "auto",
    left_adjacent_frame: int | None = None,
    right_adjacent_frame: int | None = None,
    iou_threshold: float = PRIMARY_IOU_THRESHOLD,
    early_abort_below: float | None = None,
) -> dict[str, Any]:
    """Evaluate a single candidate endpoint pair (left_frame, right_frame) under exact rules.

    - Endpoints are strictly excluded from scoring.
    - Requires >= 1 intermediate frame and valid reference GT on EVERY expected intermediate frame
      `f in range(left_frame + 1, right_frame)` (discontinuous intervals are explicitly excluded).
    - Discloses any additional outer anchors used by multi-anchor modes.
    """
    if right_frame - left_frame < 2:
        return {
            "status": "missing_evidence_no_intermediate_frame",
            "left_frame": left_frame,
            "right_frame": right_frame,
            "intermediate_count": 0,
            "pass_iou_095": False,
        }
    if left_frame not in track_by_frame or right_frame not in track_by_frame:
        return {
            "status": "missing_evidence_endpoint_absent",
            "left_frame": left_frame,
            "right_frame": right_frame,
            "intermediate_count": right_frame - left_frame - 1,
            "pass_iou_095": False,
        }

    gl = track_by_frame[left_frame]
    gr = track_by_frame[right_frame]
    if not (_is_valid_gt_box(gl) and _is_valid_gt_box(gr)):
        return {
            "status": "missing_evidence_invalid_endpoint",
            "left_frame": left_frame,
            "right_frame": right_frame,
            "intermediate_count": right_frame - left_frame - 1,
            "pass_iou_095": False,
        }

    missing_inter = [
        f for f in range(left_frame + 1, right_frame)
        if f not in track_by_frame or not _is_valid_gt_box(track_by_frame[f])
    ]
    elapsed_s = (gr.timestamp_us - gl.timestamp_us) / _US_TO_S
    if missing_inter:
        return {
            "status": "excluded_discontinuous",
            "left_frame": left_frame,
            "right_frame": right_frame,
            "elapsed_s": round(elapsed_s, 6),
            "expected_intermediate_count": right_frame - left_frame - 1,
            "missing_intermediate_frames": missing_inter,
            "pass_iou_095": False,
        }

    la = _gt_to_anchor(gl)
    ra = _gt_to_anchor(gr)
    la_adj = _gt_to_anchor(track_by_frame[left_adjacent_frame]) if left_adjacent_frame is not None and left_adjacent_frame in track_by_frame else None
    ra_adj = _gt_to_anchor(track_by_frame[right_adjacent_frame]) if right_adjacent_frame is not None and right_adjacent_frame in track_by_frame else None
    additional_anchors: list[int] = []
    if la_adj is not None:
        additional_anchors.append(int(left_adjacent_frame))  # type: ignore[arg-type]
    if ra_adj is not None:
        additional_anchors.append(int(right_adjacent_frame))  # type: ignore[arg-type]

    queries = [_gt_to_query(track_by_frame[f]) for f in range(left_frame + 1, right_frame)]
    # Exact mathematically equivalent midpoint pre-screen for point-wise 2-anchor modes:
    # Since min_f IoU(f) <= IoU(mid), if IoU(mid) < early_abort_below the interval cannot satisfy >= early_abort_below.
    if (
        early_abort_below is not None
        and len(queries) >= 3
        and curve_mode in ("auto", "linear", "c09_2a")
    ):
        mid_q = queries[len(queries) // 2]
        mid_pred = predict_segment_boxes(
            la,
            ra,
            [mid_q],
            curve_mode=curve_mode,
            category_name=gl.native_category,
            left_adjacent=la_adj,
            right_adjacent=ra_adj,
        )[0]
        mid_iou = _fast_exact_iou_3d(mid_pred, track_by_frame[mid_q.frame_index])
        if mid_iou < early_abort_below:
            return {
                "status": "early_aborted",
                "left_frame": left_frame,
                "right_frame": right_frame,
                "elapsed_s": round(elapsed_s, 6),
                "intermediate_frame_count": len(queries),
                "min_iou_3d": round(mid_iou, 6),
                "worst_frame": mid_q.frame_index,
                "pass_iou_095": False,
                "additional_anchors_used": additional_anchors,
            }

    preds = predict_segment_boxes(
        la,
        ra,
        queries,
        curve_mode=curve_mode,
        category_name=gl.native_category,
        left_adjacent=la_adj,
        right_adjacent=ra_adj,
    )

    n_inter = len(preds)
    min_iou = 2.0
    worst_frame = -1
    worst_xyz = 0.0
    worst_yaw = 0.0
    sum_iou = 0.0
    strict_pass_all = True
    n_pass_095_boxes = 0
    methods_used: set[str] = set()

    for pred in preds:
        fidx = pred.frame_index
        # Hard guard: endpoints must NEVER enter interior scoring
        assert left_frame < fidx < right_frame, f"Endpoint leaked into interior scoring: {fidx}"
        gt = track_by_frame[fidx]
        iou = _fast_exact_iou_3d(pred, gt)
        if early_abort_below is not None and iou < early_abort_below:
            return {
                "status": "early_aborted",
                "left_frame": left_frame,
                "right_frame": right_frame,
                "elapsed_s": round(elapsed_s, 6),
                "intermediate_frame_count": n_inter,
                "min_iou_3d": round(iou, 6),
                "worst_frame": fidx,
                "pass_iou_095": False,
                "additional_anchors_used": additional_anchors,
            }
        xyz_err = math.dist(pred.center_xyz, gt.center_xyz)
        yaw_err = abs(math.degrees(wrap_angle_rad(yaw_from_quat(pred.rotation_wxyz) - yaw_from_quat(gt.rotation_wxyz))))
        if not (xyz_err <= 0.30 and yaw_err <= 5.0 and iou >= 0.70):
            strict_pass_all = False
        if iou >= iou_threshold:
            n_pass_095_boxes += 1
        sum_iou += iou
        methods_used.add(pred.method_used)
        if iou < min_iou:
            min_iou = iou
            worst_frame = fidx
            worst_xyz = xyz_err
            worst_yaw = yaw_err

    n_inter = len(preds)
    passed = (n_inter >= 1) and (min_iou >= iou_threshold)
    return {
        "status": "evaluated",
        "scene_name": gl.scene_name,
        "scene_token": gl.scene_token,
        "track_id": gl.track_id,
        "native_category": gl.native_category,
        "class_family": classify_category_family(gl.native_category),
        "curve_mode": curve_mode,
        "methods_used": sorted(methods_used),
        "additional_anchors_used": additional_anchors,
        "left_frame": left_frame,
        "right_frame": right_frame,
        "left_timestamp_us": gl.timestamp_us,
        "right_timestamp_us": gr.timestamp_us,
        "elapsed_s": round(elapsed_s, 6),
        "intermediate_frame_count": n_inter,
        "min_iou_3d": round(min_iou, 6),
        "mean_iou_3d": round(sum_iou / n_inter, 6) if n_inter else 0.0,
        "worst_frame": worst_frame,
        "worst_xyz_err_m": round(worst_xyz, 5),
        "worst_yaw_err_deg": round(worst_yaw, 4),
        "interior_boxes_passing_095": n_pass_095_boxes,
        "pass_iou_095": passed,
        "historical_strict_pass_all": strict_pass_all,
    }


def find_farthest_valid_pair_for_track(
    track_boxes: Sequence[ScorerBox],
    *,
    curve_mode: str = "auto",
    iou_threshold: float = PRIMARY_IOU_THRESHOLD,
) -> dict[str, Any]:
    """Find the farthest continuous valid keyframe pair (i, j) in descending actual elapsed time.

    Pure 2-anchor modes (`auto`, `linear`, `c09_2a`) use ONLY `(i, j)` with 0 outer anchors.
    Discontinuous intervals (missing >= 1 intermediate reference annotation) are excluded and
    tallied separately. Tracks lacking any contiguous >= 3-frame span are marked missing evidence.
    """
    valid_boxes = sorted((b for b in track_boxes if _is_valid_gt_box(b)), key=lambda b: b.frame_index)
    invalid_count = len(track_boxes) - len(valid_boxes)
    if not valid_boxes:
        return {
            "eligible": False,
            "missing_evidence_reason": "no_valid_gt_boxes",
            "invalid_gt_boxes": invalid_count,
        }

    lead = valid_boxes[0]
    by_frame: dict[int, ScorerBox] = {b.frame_index: b for b in valid_boxes}
    fkeys = sorted(by_frame.keys())
    scenario = classify_track_motion_scenario_offline(valid_boxes)
    fam = classify_category_family(lead.native_category)

    # Enumerate all endpoint pairs (i, j) with j - i >= 2
    continuous_pairs: list[tuple[float, int, int]] = []
    discontinuous_pairs_excluded = 0
    for a_idx in range(len(fkeys)):
        fi = fkeys[a_idx]
        ts_i = by_frame[fi].timestamp_us
        for b_idx in range(a_idx + 1, len(fkeys)):
            fj = fkeys[b_idx]
            if fj - fi < 2:
                continue
            # Check strict continuity across expected scene frames (fi+1 .. fj-1)
            is_cont = (b_idx - a_idx) == (fj - fi)
            if not is_cont:
                discontinuous_pairs_excluded += 1
                continue
            elapsed_s = (by_frame[fj].timestamp_us - ts_i) / _US_TO_S
            continuous_pairs.append((elapsed_s, fi, fj))

    total_span_s = round((by_frame[fkeys[-1]].timestamp_us - by_frame[fkeys[0]].timestamp_us) / _US_TO_S, 6)

    if not continuous_pairs:
        reason = "fewer_than_3_frames" if len(fkeys) < 3 else "no_contiguous_3frame_span"
        return {
            "scene_name": lead.scene_name,
            "scene_token": lead.scene_token,
            "track_id": lead.track_id,
            "native_category": lead.native_category,
            "class_family": fam,
            "motion_scenario": scenario,
            "curve_mode": curve_mode,
            "additional_anchors_disclosed": False,
            "total_gt_frames": len(fkeys),
            "invalid_gt_boxes": invalid_count,
            "observed_span_s": total_span_s,
            "eligible": False,
            "missing_evidence_reason": reason,
            "continuous_pairs_count": 0,
            "discontinuous_pairs_excluded": discontinuous_pairs_excluded,
            "pairs_evaluated": 0,
            "has_passing_pair": None,
            "left_frame": None,
            "right_frame": None,
            "elapsed_s": None,
            "intermediate_frame_count": None,
            "min_iou_3d": None,
            "worst_frame": None,
            "worst_xyz_err_m": None,
            "worst_yaw_err_deg": None,
            "best_failed_min_iou_3d": None,
            "best_failed_pair": None,
            "best_failed_worst_frame": None,
        }

    # Sort strictly descending by actual elapsed time, deterministic tie-breaking
    continuous_pairs.sort(key=lambda t: (-t[0], -(t[2] - t[1]), t[1], t[2]))

    is_multi_anchor = curve_mode in ("dynamic", "c09_ma", "c07_ma")
    pairs_evaluated = 0

    def _adj_frames(fi: int, fj: int) -> tuple[int | None, int | None]:
        if not is_multi_anchor:
            return None, None
        step = fj - fi
        la_f: int | None = None
        ra_f: int | None = None
        if (fi - step) in by_frame:
            la_f = fi - step
        else:
            prevs = [f for f in fkeys if f < fi]
            if prevs:
                la_f = prevs[-1]
        if (fj + step) in by_frame:
            ra_f = fj + step
        else:
            nexts = [f for f in fkeys if f > fj]
            if nexts:
                ra_f = nexts[0]
        return la_f, ra_f

    for _elapsed_s, fi, fj in continuous_pairs:
        pairs_evaluated += 1
        la_f, ra_f = _adj_frames(fi, fj)
        res = evaluate_single_interval(
            by_frame,
            fi,
            fj,
            curve_mode=curve_mode,
            left_adjacent_frame=la_f,
            right_adjacent_frame=ra_f,
            iou_threshold=iou_threshold,
            early_abort_below=iou_threshold,
        )
        if res.get("pass_iou_095"):
            return {
                "scene_name": lead.scene_name,
                "scene_token": lead.scene_token,
                "track_id": lead.track_id,
                "native_category": lead.native_category,
                "class_family": fam,
                "motion_scenario": scenario,
                "curve_mode": curve_mode,
                "additional_anchors_disclosed": bool(res.get("additional_anchors_used")),
                "additional_anchors_used": res.get("additional_anchors_used", []),
                "total_gt_frames": len(fkeys),
                "invalid_gt_boxes": invalid_count,
                "observed_span_s": total_span_s,
                "eligible": True,
                "missing_evidence_reason": None,
                "continuous_pairs_count": len(continuous_pairs),
                "discontinuous_pairs_excluded": discontinuous_pairs_excluded,
                "pairs_evaluated": pairs_evaluated,
                "has_passing_pair": True,
                "left_frame": res["left_frame"],
                "right_frame": res["right_frame"],
                "elapsed_s": res["elapsed_s"],
                "intermediate_frame_count": res["intermediate_frame_count"],
                "min_iou_3d": res["min_iou_3d"],
                "worst_frame": res["worst_frame"],
                "worst_xyz_err_m": res["worst_xyz_err_m"],
                "worst_yaw_err_deg": res["worst_yaw_err_deg"],
                "best_failed_min_iou_3d": None,
                "best_failed_pair": None,
                "best_failed_worst_frame": None,
            }

    # No passing pair exists for this track: find exact best failing interval using exact branch-and-bound
    # (shortest spans first so the cutoff rises rapidly; any interval with an interior frame < current_best cannot beat it).
    best_failed: dict[str, Any] | None = None
    best_cutoff: float | None = None
    for _elapsed_s, fi, fj in reversed(continuous_pairs):
        la_f, ra_f = _adj_frames(fi, fj)
        res = evaluate_single_interval(
            by_frame,
            fi,
            fj,
            curve_mode=curve_mode,
            left_adjacent_frame=la_f,
            right_adjacent_frame=ra_f,
            iou_threshold=iou_threshold,
            early_abort_below=best_cutoff,
        )
        if res.get("status") != "evaluated":
            continue
        if best_failed is None or res["min_iou_3d"] > best_failed["min_iou_3d"]:
            best_failed = res
            best_cutoff = float(res["min_iou_3d"])

    assert best_failed is not None
    return {
        "scene_name": lead.scene_name,
        "scene_token": lead.scene_token,
        "track_id": lead.track_id,
        "native_category": lead.native_category,
        "class_family": fam,
        "motion_scenario": scenario,
        "curve_mode": curve_mode,
        "additional_anchors_disclosed": is_multi_anchor,
        "additional_anchors_used": best_failed.get("additional_anchors_used", []),
        "total_gt_frames": len(fkeys),
        "invalid_gt_boxes": invalid_count,
        "observed_span_s": total_span_s,
        "eligible": True,
        "missing_evidence_reason": None,
        "continuous_pairs_count": len(continuous_pairs),
        "discontinuous_pairs_excluded": discontinuous_pairs_excluded,
        "pairs_evaluated": pairs_evaluated,
        "has_passing_pair": False,
        "left_frame": None,
        "right_frame": None,
        "elapsed_s": None,
        "intermediate_frame_count": None,
        "min_iou_3d": None,
        "worst_frame": None,
        "worst_xyz_err_m": None,
        "worst_yaw_err_deg": None,
        "best_failed_min_iou_3d": best_failed["min_iou_3d"],
        "best_failed_pair": f"F{best_failed['left_frame']}-F{best_failed['right_frame']}",
        "best_failed_worst_frame": best_failed["worst_frame"],
    }


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 4)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 4)


def summarize_farthest_pair_results(
    per_track_rows: Sequence[Mapping[str, Any]],
    *,
    group_key: str,
    expected_groups: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate per-track farthest-pair results by class or motion scenario with sample counts."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in per_track_rows:
        grouped[str(row[group_key])].append(row)

    keys = list(expected_groups) if expected_groups is not None else sorted(grouped.keys())
    for k in sorted(grouped.keys()):
        if k not in keys:
            keys.append(k)

    out: list[dict[str, Any]] = []
    for k in keys:
        rows = grouped.get(k, [])
        eligible = [r for r in rows if r.get("eligible")]
        missing = [r for r in rows if not r.get("eligible")]
        passing = [r for r in eligible if r.get("has_passing_pair")]
        failing = [r for r in eligible if not r.get("has_passing_pair")]

        pass_dt = [float(r["elapsed_s"]) for r in passing if r["elapsed_s"] is not None]
        all_elig_dt = [
            float(r["elapsed_s"]) if (r.get("has_passing_pair") and r["elapsed_s"] is not None) else 0.0
            for r in eligible
        ]
        pass_inter = [int(r["intermediate_frame_count"]) for r in passing if r["intermediate_frame_count"] is not None]
        discont = sum(int(r.get("discontinuous_pairs_excluded") or 0) for r in rows)
        scenes = len({r["scene_name"] for r in eligible})

        out.append(
            {
                group_key: k,
                "n_total_tracks": len(rows),
                "n_missing_evidence_tracks": len(missing),
                "n_eligible_tracks": len(eligible),
                "n_eligible_scenes": scenes,
                "n_passing_tracks": len(passing),
                "n_no_passing_pair_tracks": len(failing),
                "pass_track_rate": round(len(passing) / len(eligible), 4) if eligible else None,
                "discontinuous_pairs_excluded": discont,
                "median_elapsed_s_passing": _quantile(pass_dt, 0.50),
                "mean_elapsed_s_passing": round(sum(pass_dt) / len(pass_dt), 4) if pass_dt else None,
                "p90_elapsed_s_passing": _quantile(pass_dt, 0.90),
                "max_elapsed_s_passing": round(max(pass_dt), 4) if pass_dt else None,
                "median_elapsed_s_all_eligible": _quantile(all_elig_dt, 0.50),
                "p90_elapsed_s_all_eligible": _quantile(all_elig_dt, 0.90),
                "median_inter_frames_passing": _quantile([float(x) for x in pass_inter], 0.50),
                "max_inter_frames_passing": max(pass_inter) if pass_inter else None,
                "zero_evidence_in_split": len(eligible) == 0,
            }
        )
    return out


def _lidar_points_support_and_residual(
    box: Any,
    frame_obj: Any,
    lidar_points_xyz: Sequence[tuple[float, float, float]],
) -> tuple[int, float | None]:
    """Label-free ground-trimmed LiDAR point count inside box and 5-face shell residual (m)."""
    c_l, q_l = box_global_to_lidar(
        box.center_xyz,
        box.rotation_wxyz,
        frame_obj.lidar_calibrated_sensor,
        frame_obj.lidar_ego_pose,
    )
    yaw = yaw_from_quat(q_l)
    cy = math.cos(-yaw)
    sy = math.sin(-yaw)
    w, l, h = box.size_wlh
    hw = 0.5 * w
    hl = 0.5 * l
    hh = 0.5 * h
    z_trim = -hh + min(0.25, 0.25 * h)
    margin = 0.25
    r_xy_sq = (hw + margin) ** 2 + (hl + margin) ** 2
    in_count = 0
    surf_dists: list[float] = []
    cx, cy0, cz = c_l
    for px, py, pz in lidar_points_xyz:
        lz = pz - cz
        if lz < z_trim or lz > hh + margin:
            continue
        dx = px - cx
        dy = py - cy0
        if dx * dx + dy * dy > r_xy_sq:
            continue
        lx = dx * cy - dy * sy
        ly = dx * sy + dy * cy
        if abs(lx) <= hl + margin and abs(ly) <= hw + margin:
            if abs(lx) <= hl and abs(ly) <= hw and lz <= hh:
                in_count += 1
            # Distance to nearest of the 5 above-ground cuboid faces (front/back/left/right/roof)
            dx_face = abs(abs(lx) - hl)
            dy_face = abs(abs(ly) - hw)
            dz_roof = abs(lz - hh)
            surf_dists.append(min(dx_face, dy_face, dz_roof))
    if not surf_dists:
        return in_count, None
    surf_dists.sort()
    mid = len(surf_dists) // 2
    return in_count, float(surf_dists[mid])


def evaluate_deployable_recommendation_heldout(
    gt_boxes: Sequence[ScorerBox],
    *,
    split_name: str,
    strides: Sequence[int] = (2, 4, 8, 12),
    include_full_span: bool = True,
    target_all_pass_prob: float = 0.95,
    curve_mode: str = "auto",
    sensor_frames_by_scene: Mapping[str, Mapping[int, tuple[Any, Sequence[tuple[float, float, float]]]]] | None = None,
) -> dict[str, Any]:
    """Evaluate Studio's deployable label-free interval recommendation on held-out scenes.

    ZERO intermediate GT is passed to `recommend_deployable_interval`. Offline GT is used ONLY
    after the recommender commits its decision to measure whether all intermediate boxes pass
    unrounded `3D IoU >= 0.95`.
    """
    by_track: dict[tuple[str, str], dict[int, ScorerBox]] = defaultdict(dict)
    for g in gt_boxes:
        if _is_valid_gt_box(g):
            by_track[(g.scene_name, g.track_id)][g.frame_index] = g

    def _empty_bucket() -> dict[str, int]:
        return {
            "n_intervals": 0,
            "n_recommended": 0,
            "n_recommended_all_pass_095": 0,
            "n_recommended_failed_095": 0,
            "n_request_keyframe": 0,
            "n_request_keyframe_true_failure": 0,
            "n_request_keyframe_false_alarm": 0,
            "n_overall_all_pass_095": 0,
        }

    overall = _empty_bucket()
    by_stride: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_family: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_class: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_motion_bucket: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    recommended_examples: list[dict[str, Any]] = []
    request_examples: list[dict[str, Any]] = []

    def _record(bucket: dict[str, int], rec_accept: bool, all_pass: bool) -> None:
        bucket["n_intervals"] += 1
        if all_pass:
            bucket["n_overall_all_pass_095"] += 1
        if rec_accept:
            bucket["n_recommended"] += 1
            if all_pass:
                bucket["n_recommended_all_pass_095"] += 1
            else:
                bucket["n_recommended_failed_095"] += 1
        else:
            bucket["n_request_keyframe"] += 1
            if not all_pass:
                bucket["n_request_keyframe_true_failure"] += 1
            else:
                bucket["n_request_keyframe_false_alarm"] += 1

    for (sname, tid), fmap in sorted(by_track.items()):
        fkeys = sorted(fmap.keys())
        if len(fkeys) < 3:
            continue
        cat = fmap[fkeys[0]].native_category
        fam = classify_category_family(cat)
        sc_sensors = sensor_frames_by_scene.get(sname) if sensor_frames_by_scene else None

        candidate_specs: list[tuple[str, int, int]] = []
        for s in strides:
            idx = 0
            while idx < len(fkeys):
                lf = fkeys[idx]
                rf = lf + s
                if rf in fmap and all(f in fmap for f in range(lf + 1, rf)):
                    candidate_specs.append((f"stride_{s}", lf, rf))
                    # Non-overlapping step
                    while idx < len(fkeys) and fkeys[idx] < rf:
                        idx += 1
                else:
                    idx += 1
        if include_full_span:
            lf, rf = fkeys[0], fkeys[-1]
            if rf - lf >= 2 and all(f in fmap for f in range(lf + 1, rf)):
                candidate_specs.append(("full_track_span", lf, rf))

        for sched_label, lf, rf in candidate_specs:
            gl, gr = fmap[lf], fmap[rf]
            la, ra = _gt_to_anchor(gl), _gt_to_anchor(gr)
            qs = [_gt_to_query(fmap[f]) for f in range(lf + 1, rf)]
            # Generate Studio's interpolated draft boxes using ONLY endpoints (lf, rf)
            preds = predict_segment_boxes(la, ra, qs, curve_mode=curve_mode, category_name=cat)

            # Optional label-free LiDAR sensor support/residual on sensor-backed scenes
            lidar_counts: list[int | None] | None = None
            sensor_residuals: list[float | None] | None = None
            has_sensor = True
            if sc_sensors is not None:
                lidar_counts = []
                sensor_residuals = []
                for p in preds:
                    sf_pair = sc_sensors.get(p.frame_index)
                    if sf_pair is None:
                        has_sensor = False
                        lidar_counts.append(None)
                        sensor_residuals.append(None)
                    else:
                        fr_obj, pts_xyz = sf_pair
                        cnt, res_m = _lidar_points_support_and_residual(p, fr_obj, pts_xyz)
                        lidar_counts.append(cnt)
                        sensor_residuals.append(res_m)

            # Deployable label-free recommendation (ZERO intermediate GT!)
            rec = recommend_deployable_interval(
                la,
                ra,
                preds,
                category_name=cat,
                sensor_residuals=sensor_residuals,
                lidar_counts=lidar_counts,
                has_sensor_coverage=has_sensor,
                require_sensor_coverage=(sc_sensors is not None),
                target_all_pass_prob=target_all_pass_prob,
            )

            # Offline GT scoring (strictly after decision!)
            min_iou = min(_fast_exact_iou_3d(p, fmap[p.frame_index]) for p in preds)
            all_pass = bool(min_iou >= PRIMARY_IOU_THRESHOLD)
            rec_accept = bool(rec["recommend_interval"])

            _record(overall, rec_accept, all_pass)
            _record(by_stride[sched_label], rec_accept, all_pass)
            _record(by_family[fam], rec_accept, all_pass)
            _record(by_class[cat], rec_accept, all_pass)
            _record(by_motion_bucket[rec["motion_bucket"]], rec_accept, all_pass)

            if rec_accept and len(recommended_examples) < 12:
                recommended_examples.append(
                    {
                        "scene_name": sname,
                        "track_id": tid,
                        "native_category": cat,
                        "schedule": sched_label,
                        "frames": [lf, rf],
                        "span_s": rec["span_s"],
                        "motion_bucket": rec["motion_bucket"],
                        "est_all_pass_prob_095": rec["est_all_pass_prob_095"],
                        "actual_min_iou_3d": round(min_iou, 6),
                        "actual_all_pass_095": all_pass,
                    }
                )
            elif (not rec_accept) and len(request_examples) < 12:
                request_examples.append(
                    {
                        "scene_name": sname,
                        "track_id": tid,
                        "native_category": cat,
                        "schedule": sched_label,
                        "frames": [lf, rf],
                        "span_s": rec["span_s"],
                        "motion_bucket": rec["motion_bucket"],
                        "suggested_review_frame": rec["suggested_review_frame"],
                        "reasons": rec["reasons"],
                        "actual_min_iou_3d": round(min_iou, 6),
                        "actual_all_pass_095": all_pass,
                    }
                )

    def _finalize(b: dict[str, int]) -> dict[str, Any]:
        n = b["n_intervals"]
        n_rec = b["n_recommended"]
        n_req = b["n_request_keyframe"]
        return {
            **b,
            "recommend_rate": round(n_rec / n, 4) if n else None,
            "recommended_all_pass_095_precision": round(b["n_recommended_all_pass_095"] / n_rec, 4) if n_rec else None,
            "request_keyframe_rate": round(n_req / n, 4) if n else None,
            "request_keyframe_true_failure_rate": round(b["n_request_keyframe_true_failure"] / n_req, 4) if n_req else None,
            "baseline_all_pass_095_rate": round(b["n_overall_all_pass_095"] / n, 4) if n else None,
        }

    return {
        "split": split_name,
        "calibration_source": "mini_train_only (8 scenes; 0 held-out exposure)",
        "sensor_observables_used": sensor_frames_by_scene is not None,
        "target_all_pass_prob": target_all_pass_prob,
        "curve_mode": curve_mode,
        "overall": _finalize(overall),
        "by_schedule": {k: _finalize(v) for k, v in sorted(by_stride.items())},
        "by_family": {k: _finalize(v) for k, v in sorted(by_family.items())},
        "by_motion_bucket": {k: _finalize(v) for k, v in sorted(by_motion_bucket.items())},
        "by_class": {cat: _finalize(by_class[cat]) for cat in ALL_23_NUSCENES_CATEGORIES if cat in by_class},
        "recommended_examples": recommended_examples,
        "request_keyframe_examples": request_examples,
    }
