"""Oriented 2D BEV / 3D IoU geometry, motion slicing, and benchmark runners for N1-02B."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

from n1_02b.contract import (
    AnchorBox,
    ProposalBox,
    QuatWXYZ,
    TargetQuery,
    Vec3,
    wrap_angle_rad,
    yaw_from_quat,
)
from n1_02b.nuscenes_mini import (
    GroundTruthBox,
    GroundTruthStore,
    NuScenesMiniDataset,
    SceneTimeline,
)

_EPS = 1e-12
_US_TO_S = 1_000_000.0


@dataclass(frozen=True)
class BoxEvalRecord:
    """Per-proposal evaluation record paired with GT (or marked missing_gt=True)."""

    scene_token: str
    scene_name: str
    frame_index: int
    sample_token: str
    track_id: str
    branch: str
    method_requested: str
    method_used: str
    fallback_reason: str | None
    motion_slice: str
    turn_direction: str | None
    anchor_frame_indices: tuple[int, ...]
    anchor_gap_s: float | None
    horizon_s: float | None
    horizon_step: int | None
    has_two_anchors: bool
    missing_gt: bool
    xy_err_m: float | None = None
    z_err_m: float | None = None
    yaw_err_deg: float | None = None
    bev_iou: float | None = None
    iou_3d: float | None = None
    pass_bev_05: bool | None = None
    pass_bev_07: bool | None = None
    pass_xy_05: bool | None = None
    gt_late_turn: bool = False
    gt_braking: bool = False


def box_bev_corners_xy(
    center_xyz: Vec3,
    size_wlh: Vec3,
    rotation_wxyz: QuatWXYZ,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return 4 CCW corner (x, y) vertices in global XY for a nuScenes box (w, l, h).

    In nuScenes conventions, length `l` lies along local +X (heading vector rotated
    from (1, 0, 0) by `rotation_wxyz`), and width `w` lies along local +Y.
    """
    cx, cy, _ = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
    w, l, _ = float(size_wlh[0]), float(size_wlh[1]), float(size_wlh[2])
    hl = 0.5 * l
    hw = 0.5 * w
    yaw = yaw_from_quat(rotation_wxyz)
    c = math.cos(yaw)
    s = math.sin(yaw)
    # Local +X = (c, s), Local +Y = (-s, c). Order: (+l,+w), (-l,+w), (-l,-w), (+l,-w) is CCW.
    return (
        (cx + hl * c - hw * s, cy + hl * s + hw * c),
        (cx - hl * c - hw * s, cy - hl * s + hw * c),
        (cx - hl * c + hw * s, cy - hl * s - hw * c),
        (cx + hl * c + hw * s, cy + hl * s - hw * c),
    )


def polygon_area(poly: Sequence[tuple[float, float]]) -> float:
    """Compute area of a simple polygon via the shoelace formula."""
    n = len(poly)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * abs(total)


def _is_inside_edge(
    pt: tuple[float, float],
    edge_a: tuple[float, float],
    edge_b: tuple[float, float],
) -> bool:
    cross = (edge_b[0] - edge_a[0]) * (pt[1] - edge_a[1]) - (edge_b[1] - edge_a[1]) * (
        pt[0] - edge_a[0]
    )
    return cross >= -_EPS


def _line_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    edge_a: tuple[float, float],
    edge_b: tuple[float, float],
) -> tuple[float, float]:
    dx_p = p2[0] - p1[0]
    dy_p = p2[1] - p1[1]
    dx_e = edge_b[0] - edge_a[0]
    dy_e = edge_b[1] - edge_a[1]
    denom = dx_p * dy_e - dy_p * dx_e
    if abs(denom) <= _EPS:
        return (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
    num = (edge_a[0] - p1[0]) * dy_e - (edge_a[1] - p1[1]) * dx_e
    t = num / denom
    return (p1[0] + t * dx_p, p1[1] + t * dy_p)


def clip_convex_polygons(
    subject_poly: Sequence[tuple[float, float]],
    clip_poly_ccw: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clipping of a convex polygon by a CCW convex clip polygon."""
    output = list(subject_poly)
    n_clip = len(clip_poly_ccw)
    if n_clip < 3 or len(output) < 3:
        return []
    for i in range(n_clip):
        edge_a = clip_poly_ccw[i]
        edge_b = clip_poly_ccw[(i + 1) % n_clip]
        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            e_in = _is_inside_edge(e, edge_a, edge_b)
            s_in = _is_inside_edge(s, edge_a, edge_b)
            if e_in:
                if not s_in:
                    output.append(_line_intersection(s, e, edge_a, edge_b))
                output.append(e)
            elif s_in:
                output.append(_line_intersection(s, e, edge_a, edge_b))
            s = e
    return output


def oriented_bev_intersection_area(
    center_a: Vec3,
    size_a: Vec3,
    rot_a: QuatWXYZ,
    center_b: Vec3,
    size_b: Vec3,
    rot_b: QuatWXYZ,
) -> float:
    """Compute exact 2D intersection area of two oriented boxes in global XY."""
    poly_a = box_bev_corners_xy(center_a, size_a, rot_a)
    poly_b = box_bev_corners_xy(center_b, size_b, rot_b)
    inter_poly = clip_convex_polygons(poly_a, poly_b)
    return polygon_area(inter_poly)


def oriented_bev_iou(
    center_a: Vec3,
    size_a: Vec3,
    rot_a: QuatWXYZ,
    center_b: Vec3,
    size_b: Vec3,
    rot_b: QuatWXYZ,
) -> float:
    """Compute exact oriented 2D BEV IoU in global XY via Sutherland-Hodgman clipping."""
    area_a = float(size_a[0]) * float(size_a[1])
    area_b = float(size_b[0]) * float(size_b[1])
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    inter = oriented_bev_intersection_area(center_a, size_a, rot_a, center_b, size_b, rot_b)
    union = area_a + area_b - inter
    if union <= _EPS:
        return 0.0
    return max(0.0, min(1.0, inter / union))


def box_3d_iou(
    center_a: Vec3,
    size_a: Vec3,
    rot_a: QuatWXYZ,
    center_b: Vec3,
    size_b: Vec3,
    rot_b: QuatWXYZ,
) -> float:
    """Compute exact 3D IoU assuming upright boxes (oriented XY BEV overlap * Z overlap)."""
    vol_a = float(size_a[0]) * float(size_a[1]) * float(size_a[2])
    vol_b = float(size_b[0]) * float(size_b[1]) * float(size_b[2])
    if vol_a <= 0.0 or vol_b <= 0.0:
        return 0.0
    inter_xy = oriented_bev_intersection_area(center_a, size_a, rot_a, center_b, size_b, rot_b)
    if inter_xy <= 0.0:
        return 0.0
    za_min = float(center_a[2]) - 0.5 * float(size_a[2])
    za_max = float(center_a[2]) + 0.5 * float(size_a[2])
    zb_min = float(center_b[2]) - 0.5 * float(size_b[2])
    zb_max = float(center_b[2]) + 0.5 * float(size_b[2])
    z_overlap = max(0.0, min(za_max, zb_max) - max(za_min, zb_min))
    if z_overlap <= 0.0:
        return 0.0
    inter_vol = inter_xy * z_overlap
    union_vol = vol_a + vol_b - inter_vol
    if union_vol <= _EPS:
        return 0.0
    return max(0.0, min(1.0, inter_vol / union_vol))


def classify_anchor_motion(
    anchor_a: AnchorBox,
    anchor_b: AnchorBox,
    *,
    min_displacement_m: float = 0.25,
    min_yaw_deg: float = 10.0,
) -> tuple[str, str | None, float, float]:
    """Deterministically classify anchor pair motion into (slice, turn_dir, d_xy, dyaw_deg)."""
    dx = float(anchor_b.center_xyz[0]) - float(anchor_a.center_xyz[0])
    dy = float(anchor_b.center_xyz[1]) - float(anchor_a.center_xyz[1])
    d_xy = math.hypot(dx, dy)
    yaw_a = yaw_from_quat(anchor_a.rotation_wxyz)
    yaw_b = yaw_from_quat(anchor_b.rotation_wxyz)
    dyaw_deg = math.degrees(wrap_angle_rad(yaw_b - yaw_a))

    if d_xy < min_displacement_m:
        return ("parked", None, d_xy, dyaw_deg)
    if abs(dyaw_deg) < min_yaw_deg:
        return ("straight", None, d_xy, dyaw_deg)
    turn_dir = "left" if dyaw_deg > 0.0 else "right"
    return ("turn", turn_dir, d_xy, dyaw_deg)


def _quantile(sorted_vals: Sequence[float], q: float) -> float | None:
    """Compute quantile in [0, 1] using standard linear interpolation."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _mean(vals: Sequence[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def summarize_records(records: Sequence[BoxEvalRecord]) -> dict[str, Any]:
    """Aggregate accuracy, QA pass rates, coverage, and fallback tallies over BoxEvalRecords."""
    total = len(records)
    evaluated = [r for r in records if not r.missing_gt]
    missing = [r for r in records if r.missing_gt]
    n_eval = len(evaluated)

    xy_errs = sorted(float(r.xy_err_m) for r in evaluated if r.xy_err_m is not None)
    yaw_errs = sorted(float(r.yaw_err_deg) for r in evaluated if r.yaw_err_deg is not None)
    bev_ious = sorted(float(r.bev_iou) for r in evaluated if r.bev_iou is not None)
    ious_3d = sorted(float(r.iou_3d) for r in evaluated if r.iou_3d is not None)

    method_used_counts = dict(sorted(Counter(r.method_used for r in records).items()))
    fallback_counts = dict(
        sorted(Counter(r.fallback_reason or "none" for r in records).items())
    )

    def _rate(flag_vals: Sequence[bool | None]) -> float | None:
        valid = [v for v in flag_vals if v is not None]
        if not valid:
            return None
        return sum(1 for v in valid if v) / len(valid)

    return {
        "n_proposals": total,
        "n_evaluated": n_eval,
        "n_missing_gt": len(missing),
        "coverage": (n_eval / total) if total > 0 else 0.0,
        "xy_err_mean_m": _mean(xy_errs),
        "xy_err_median_m": _quantile(xy_errs, 0.5),
        "xy_err_p90_m": _quantile(xy_errs, 0.9),
        "yaw_err_mean_deg": _mean(yaw_errs),
        "yaw_err_median_deg": _quantile(yaw_errs, 0.5),
        "yaw_err_p90_deg": _quantile(yaw_errs, 0.9),
        "bev_iou_mean": _mean(bev_ious),
        "bev_iou_median": _quantile(bev_ious, 0.5),
        "iou_3d_mean": _mean(ious_3d),
        "iou_3d_median": _quantile(ious_3d, 0.5),
        "pass_rate_bev_05": _rate([r.pass_bev_05 for r in evaluated]),
        "pass_rate_bev_07": _rate([r.pass_bev_07 for r in evaluated]),
        "pass_rate_xy_05": _rate([r.pass_xy_05 for r in evaluated]),
        "method_used_counts": method_used_counts,
        "fallback_reason_counts": fallback_counts,
    }


def _evaluate_proposal(
    proposal: ProposalBox,
    scene_name: str,
    gt: GroundTruthBox | None,
    *,
    motion_slice: str,
    turn_direction: str | None,
    horizon_step: int | None,
    has_two_anchors: bool,
    gt_late_turn: bool = False,
    gt_braking: bool = False,
) -> BoxEvalRecord:
    if gt is None:
        return BoxEvalRecord(
            scene_token=proposal.scene_token,
            scene_name=scene_name,
            frame_index=proposal.frame_index,
            sample_token=proposal.sample_token,
            track_id=proposal.track_id,
            branch=proposal.branch,
            method_requested=proposal.method_requested,
            method_used=proposal.method_used,
            fallback_reason=proposal.fallback_reason,
            motion_slice=motion_slice,
            turn_direction=turn_direction,
            anchor_frame_indices=proposal.anchor_frame_indices,
            anchor_gap_s=proposal.anchor_gap_s,
            horizon_s=proposal.horizon_s,
            horizon_step=horizon_step,
            has_two_anchors=has_two_anchors,
            missing_gt=True,
            gt_late_turn=gt_late_turn,
            gt_braking=gt_braking,
        )

    xy_err = math.hypot(
        float(proposal.center_xyz[0]) - float(gt.center_xyz[0]),
        float(proposal.center_xyz[1]) - float(gt.center_xyz[1]),
    )
    z_err = abs(float(proposal.center_xyz[2]) - float(gt.center_xyz[2]))
    pred_yaw = yaw_from_quat(proposal.rotation_wxyz)
    gt_yaw = yaw_from_quat(gt.rotation_wxyz)
    yaw_err_deg = math.degrees(abs(wrap_angle_rad(pred_yaw - gt_yaw)))
    bev_iou = oriented_bev_iou(
        proposal.center_xyz,
        proposal.size_wlh,
        proposal.rotation_wxyz,
        gt.center_xyz,
        gt.size_wlh,
        gt.rotation_wxyz,
    )
    iou_3d = box_3d_iou(
        proposal.center_xyz,
        proposal.size_wlh,
        proposal.rotation_wxyz,
        gt.center_xyz,
        gt.size_wlh,
        gt.rotation_wxyz,
    )
    return BoxEvalRecord(
        scene_token=proposal.scene_token,
        scene_name=scene_name,
        frame_index=proposal.frame_index,
        sample_token=proposal.sample_token,
        track_id=proposal.track_id,
        branch=proposal.branch,
        method_requested=proposal.method_requested,
        method_used=proposal.method_used,
        fallback_reason=proposal.fallback_reason,
        motion_slice=motion_slice,
        turn_direction=turn_direction,
        anchor_frame_indices=proposal.anchor_frame_indices,
        anchor_gap_s=proposal.anchor_gap_s,
        horizon_s=proposal.horizon_s,
        horizon_step=horizon_step,
        has_two_anchors=has_two_anchors,
        missing_gt=False,
        xy_err_m=xy_err,
        z_err_m=z_err,
        yaw_err_deg=yaw_err_deg,
        bev_iou=bev_iou,
        iou_3d=iou_3d,
        pass_bev_05=bev_iou >= 0.5,
        pass_bev_07=bev_iou >= 0.7,
        pass_xy_05=xy_err <= 0.5,
        gt_late_turn=gt_late_turn,
        gt_braking=gt_braking,
    )


def _compare_paired(
    baseline_records: Sequence[BoxEvalRecord],
    ext_records: Sequence[BoxEvalRecord],
) -> dict[str, Any]:
    return {
        "baseline": summarize_records(baseline_records),
        "extension": summarize_records(ext_records),
    }


def _diagnose_interval_gt(
    left: AnchorBox,
    right: AnchorBox,
    intermediate_gts: Sequence[GroundTruthBox | None],
    motion_slice: str,
) -> tuple[bool, bool]:
    """Diagnose late-turn and braking in GT for secondary subgroup reporting."""
    valid_boxes: list[tuple[int, float, float, float]] = [
        (left.frame_index, left.timestamp_us / _US_TO_S, left.center_xyz[0], left.center_xyz[1])
    ]
    valid_yaws: list[tuple[float, float]] = [
        (left.timestamp_us / _US_TO_S, yaw_from_quat(left.rotation_wxyz))
    ]
    for gt in intermediate_gts:
        if gt is None:
            continue
        t_s = gt.timestamp_us / _US_TO_S
        valid_boxes.append((gt.frame_index, t_s, gt.center_xyz[0], gt.center_xyz[1]))
        valid_yaws.append((t_s, yaw_from_quat(gt.rotation_wxyz)))
    valid_boxes.append(
        (right.frame_index, right.timestamp_us / _US_TO_S, right.center_xyz[0], right.center_xyz[1])
    )
    valid_yaws.append((right.timestamp_us / _US_TO_S, yaw_from_quat(right.rotation_wxyz)))

    if len(valid_boxes) < 3:
        return (False, False)

    speeds: list[float] = []
    for i in range(len(valid_boxes) - 1):
        _, t0, x0, y0 = valid_boxes[i]
        _, t1, x1, y1 = valid_boxes[i + 1]
        dt = t1 - t0
        if dt > 1e-6:
            speeds.append(math.hypot(x1 - x0, y1 - y0) / dt)

    gt_braking = False
    if len(speeds) >= 2 and speeds[0] >= 1.5:
        # Braking if speed drops by at least 30% and at least 1.0 m/s from start to end.
        if speeds[-1] <= 0.7 * speeds[0] and (speeds[0] - speeds[-1]) >= 1.0:
            gt_braking = True

    t_mid = 0.5 * (valid_yaws[0][0] + valid_yaws[-1][0])
    # Closest sample to midpoint
    mid_idx = min(range(len(valid_yaws)), key=lambda idx: abs(valid_yaws[idx][0] - t_mid))
    dyaw_first = abs(math.degrees(wrap_angle_rad(valid_yaws[mid_idx][1] - valid_yaws[0][1])))
    dyaw_second = abs(math.degrees(wrap_angle_rad(valid_yaws[-1][1] - valid_yaws[mid_idx][1])))
    total_dyaw = abs(math.degrees(wrap_angle_rad(valid_yaws[-1][1] - valid_yaws[0][1])))

    gt_late_turn = False
    if motion_slice != "parked":
        if total_dyaw >= 10.0 and dyaw_first < 5.0 and dyaw_second >= 0.65 * total_dyaw:
            gt_late_turn = True
        elif total_dyaw < 10.0 and max(dyaw_first, dyaw_second) >= 10.0:
            # S-bend or late turn masked by endpoints
            gt_late_turn = True

    return (gt_late_turn, gt_braking)


ForwardPredictorFn = Callable[
    [Sequence[AnchorBox], Sequence[TargetQuery], str, int | None],
    list[ProposalBox],
]
InterpPredictorFn = Callable[
    [AnchorBox, AnchorBox, Sequence[TargetQuery], str, Any],
    list[ProposalBox],
]


def evaluate_forward_split(
    dataset: NuScenesMiniDataset,
    split: str,
    predict_forward_fn: ForwardPredictorFn,
    *,
    gt_store: GroundTruthStore | None = None,
    max_horizon_steps: int = 2,
) -> dict[str, Any]:
    """Evaluate Global Hold vs Constant Velocity XY across canonical anchor cutoffs."""
    scenes = dataset.split_scenes(split)
    gt_lookup = gt_store if gt_store is not None else dataset.ground_truth_store()

    hold_two_anchor: list[BoxEvalRecord] = []
    cv_two_anchor: list[BoxEvalRecord] = []
    cv_single_anchor: list[BoxEvalRecord] = []
    hold_single_anchor: list[BoxEvalRecord] = []
    missing_refs: list[dict[str, Any]] = []

    for scene in scenes:
        anchor_table = dataset.build_anchor_table_for_scene(scene)
        canonical = scene.canonical_anchor_indices
        num_frames = len(scene.frames)

        # Track confirmed anchor history strictly at canonical anchor frames up to cutoff.
        confirmed_history: dict[str, list[AnchorBox]] = {}
        for anchor_idx in canonical:
            cutoff_frame = scene.frames[anchor_idx]
            tracks_at_cutoff = anchor_table.get(anchor_idx, {})
            for track_id, anchor_box in tracks_at_cutoff.items():
                confirmed_history.setdefault(track_id, []).append(anchor_box)

            target_frames = [
                (step, scene.frames[anchor_idx + step])
                for step in range(1, max_horizon_steps + 1)
                if anchor_idx + step < num_frames
            ]
            if not target_frames:
                continue

            for track_id, last_anchor in sorted(tracks_at_cutoff.items()):
                history = confirmed_history[track_id]
                has_two = len(history) >= 2
                if has_two:
                    prev_anchor = history[-2]
                    motion_slice, turn_dir, _, _ = classify_anchor_motion(prev_anchor, last_anchor)
                    anchor_seq: list[AnchorBox] = list(history)
                else:
                    motion_slice = "single_anchor"
                    turn_dir = None
                    anchor_seq = [last_anchor]

                queries = [
                    dataset.make_target_query(target_frame, track_id)
                    for _, target_frame in target_frames
                ]
                hold_props = predict_forward_fn(
                    anchor_seq, queries, "hold", cutoff_frame.timestamp_us
                )
                cv_props = predict_forward_fn(
                    anchor_seq, queries, "cv", cutoff_frame.timestamp_us
                )

                for (step, target_frame), hold_p, cv_p in zip(target_frames, hold_props, cv_props):
                    gt = gt_lookup.get(scene.scene_token, target_frame.frame_index, track_id)
                    if gt is None:
                        missing_refs.append(
                            {
                                "scene_name": scene.scene_name,
                                "cutoff_frame_index": anchor_idx,
                                "target_frame_index": target_frame.frame_index,
                                "horizon_step": step,
                                "horizon_s": cv_p.horizon_s,
                                "sample_token": target_frame.sample_token,
                                "track_id": track_id,
                                "has_two_anchors": has_two,
                            }
                        )

                    hold_rec = _evaluate_proposal(
                        hold_p,
                        scene.scene_name,
                        gt,
                        motion_slice=motion_slice,
                        turn_direction=turn_dir,
                        horizon_step=step,
                        has_two_anchors=has_two,
                    )
                    cv_rec = _evaluate_proposal(
                        cv_p,
                        scene.scene_name,
                        gt,
                        motion_slice=motion_slice,
                        turn_direction=turn_dir,
                        horizon_step=step,
                        has_two_anchors=has_two,
                    )
                    if has_two:
                        hold_two_anchor.append(hold_rec)
                        cv_two_anchor.append(cv_rec)
                    else:
                        hold_single_anchor.append(hold_rec)
                        cv_single_anchor.append(cv_rec)

    # Breakdowns on identical 2-anchor eligible set
    by_horizon: dict[str, Any] = {}
    for step in range(1, max_horizon_steps + 1):
        h_sub = [r for r in hold_two_anchor if r.horizon_step == step]
        c_sub = [r for r in cv_two_anchor if r.horizon_step == step]
        horizons = [float(r.horizon_s) for r in c_sub if r.horizon_s is not None]
        by_horizon[f"F+{step}"] = {
            "horizon_s_mean": _mean(horizons),
            "horizon_s_min": min(horizons) if horizons else None,
            "horizon_s_max": max(horizons) if horizons else None,
            **_compare_paired(h_sub, c_sub),
        }

    by_motion_slice: dict[str, Any] = {}
    for slice_name in ("parked", "straight", "turn"):
        h_sub = [r for r in hold_two_anchor if r.motion_slice == slice_name]
        c_sub = [r for r in cv_two_anchor if r.motion_slice == slice_name]
        by_motion_slice[slice_name] = _compare_paired(h_sub, c_sub)

    for turn_dir in ("left", "right"):
        h_sub = [
            r for r in hold_two_anchor if r.motion_slice == "turn" and r.turn_direction == turn_dir
        ]
        c_sub = [
            r for r in cv_two_anchor if r.motion_slice == "turn" and r.turn_direction == turn_dir
        ]
        by_motion_slice[f"turn_{turn_dir}"] = _compare_paired(h_sub, c_sub)

    by_anchor_gap: dict[str, Any] = {
        "dt_le_2.5s": _compare_paired(
            [
                h_r
                for h_r, c_r in zip(hold_two_anchor, cv_two_anchor)
                if c_r.anchor_gap_s is not None and c_r.anchor_gap_s <= 2.5
            ],
            [
                c_r
                for c_r in cv_two_anchor
                if c_r.anchor_gap_s is not None and c_r.anchor_gap_s <= 2.5
            ],
        ),
        "dt_gt_2.5s": _compare_paired(
            [
                h_r
                for h_r, c_r in zip(hold_two_anchor, cv_two_anchor)
                if c_r.anchor_gap_s is not None and c_r.anchor_gap_s > 2.5
            ],
            [
                c_r
                for c_r in cv_two_anchor
                if c_r.anchor_gap_s is not None and c_r.anchor_gap_s > 2.5
            ],
        ),
    }

    return {
        "split": split,
        "scenes": [s.scene_name for s in scenes],
        "n_scenes": len(scenes),
        "two_anchor_eligible": _compare_paired(hold_two_anchor, cv_two_anchor),
        "by_horizon": by_horizon,
        "by_motion_slice": by_motion_slice,
        "by_anchor_gap": by_anchor_gap,
        "single_anchor_insufficient_history": _compare_paired(
            hold_single_anchor, cv_single_anchor
        ),
        "missing_reference_count": len(missing_refs),
        "missing_references": missing_refs,
        "records": {
            "two_anchor_hold": hold_two_anchor,
            "two_anchor_cv": cv_two_anchor,
            "single_anchor_cv": cv_single_anchor,
        },
    }


def evaluate_interpolation_split(
    dataset: NuScenesMiniDataset,
    split: str,
    predict_interp_fn: InterpPredictorFn,
    config: Any,
    *,
    gt_store: GroundTruthStore | None = None,
) -> dict[str, Any]:
    """Evaluate Linear vs Gated Hermite XY across consecutive canonical anchor intervals."""
    scenes = dataset.split_scenes(split)
    gt_lookup = gt_store if gt_store is not None else dataset.ground_truth_store()

    lin_records: list[BoxEvalRecord] = []
    herm_records: list[BoxEvalRecord] = []
    window_summaries: list[dict[str, Any]] = []
    missing_refs: list[dict[str, Any]] = []

    min_disp = float(getattr(config, "min_displacement_m", 0.25))
    min_yaw = float(getattr(config, "min_yaw_change_deg", 10.0))

    for scene in scenes:
        anchor_table = dataset.build_anchor_table_for_scene(scene)
        canonical = scene.canonical_anchor_indices
        for idx in range(len(canonical) - 1):
            a_idx = canonical[idx]
            b_idx = canonical[idx + 1]
            if b_idx <= a_idx + 1:
                continue
            left_tracks = anchor_table.get(a_idx, {})
            right_tracks = anchor_table.get(b_idx, {})
            common_tracks = sorted(set(left_tracks).intersection(right_tracks))
            intermediate_frames = [scene.frames[k] for k in range(a_idx + 1, b_idx)]

            for track_id in common_tracks:
                left_anchor = left_tracks[track_id]
                right_anchor = right_tracks[track_id]
                motion_slice, turn_dir, d_xy, dyaw_deg = classify_anchor_motion(
                    left_anchor,
                    right_anchor,
                    min_displacement_m=min_disp,
                    min_yaw_deg=min_yaw,
                )
                queries = [
                    dataset.make_target_query(frame, track_id) for frame in intermediate_frames
                ]
                lin_props = predict_interp_fn(left_anchor, right_anchor, queries, "linear", config)
                herm_props = predict_interp_fn(
                    left_anchor, right_anchor, queries, "hermite", config
                )

                inter_gts = [
                    gt_lookup.get(scene.scene_token, frame.frame_index, track_id)
                    for frame in intermediate_frames
                ]
                gt_late_turn, gt_braking = _diagnose_interval_gt(
                    left_anchor, right_anchor, inter_gts, motion_slice
                )

                window_method = herm_props[0].method_used if herm_props else "linear"
                window_reason = herm_props[0].fallback_reason if herm_props else None
                win_lin: list[BoxEvalRecord] = []
                win_herm: list[BoxEvalRecord] = []

                for frame, gt, lin_p, herm_p in zip(
                    intermediate_frames, inter_gts, lin_props, herm_props
                ):
                    if gt is None:
                        missing_refs.append(
                            {
                                "scene_name": scene.scene_name,
                                "left_frame_index": a_idx,
                                "right_frame_index": b_idx,
                                "target_frame_index": frame.frame_index,
                                "sample_token": frame.sample_token,
                                "track_id": track_id,
                            }
                        )
                    l_rec = _evaluate_proposal(
                        lin_p,
                        scene.scene_name,
                        gt,
                        motion_slice=motion_slice,
                        turn_direction=turn_dir,
                        horizon_step=None,
                        has_two_anchors=True,
                        gt_late_turn=gt_late_turn,
                        gt_braking=gt_braking,
                    )
                    h_rec = _evaluate_proposal(
                        herm_p,
                        scene.scene_name,
                        gt,
                        motion_slice=motion_slice,
                        turn_direction=turn_dir,
                        horizon_step=None,
                        has_two_anchors=True,
                        gt_late_turn=gt_late_turn,
                        gt_braking=gt_braking,
                    )
                    lin_records.append(l_rec)
                    herm_records.append(h_rec)
                    win_lin.append(l_rec)
                    win_herm.append(h_rec)

                win_lin_eval = [r for r in win_lin if not r.missing_gt and r.xy_err_m is not None]
                win_herm_eval = [r for r in win_herm if not r.missing_gt and r.xy_err_m is not None]
                mean_xy_lin = _mean([float(r.xy_err_m) for r in win_lin_eval])
                mean_xy_herm = _mean([float(r.xy_err_m) for r in win_herm_eval])
                mean_iou_lin = _mean([float(r.bev_iou) for r in win_lin_eval if r.bev_iou is not None])
                mean_iou_herm = _mean([float(r.bev_iou) for r in win_herm_eval if r.bev_iou is not None])

                window_summaries.append(
                    {
                        "scene_name": scene.scene_name,
                        "left_frame_index": a_idx,
                        "right_frame_index": b_idx,
                        "track_id": track_id,
                        "motion_slice": motion_slice,
                        "turn_direction": turn_dir,
                        "d_xy_m": d_xy,
                        "dyaw_deg": dyaw_deg,
                        "method_used": window_method,
                        "fallback_reason": window_reason,
                        "gt_late_turn": gt_late_turn,
                        "gt_braking": gt_braking,
                        "n_targets": len(intermediate_frames),
                        "n_evaluated": len(win_herm_eval),
                        "mean_xy_err_linear_m": mean_xy_lin,
                        "mean_xy_err_hermite_m": mean_xy_herm,
                        "mean_bev_iou_linear": mean_iou_lin,
                        "mean_bev_iou_hermite": mean_iou_herm,
                    }
                )

    by_motion_slice: dict[str, Any] = {}
    for slice_name in ("parked", "straight", "turn"):
        l_sub = [r for r in lin_records if r.motion_slice == slice_name]
        h_sub = [r for r in herm_records if r.motion_slice == slice_name]
        by_motion_slice[slice_name] = _compare_paired(l_sub, h_sub)

    for turn_dir in ("left", "right"):
        l_sub = [r for r in lin_records if r.motion_slice == "turn" and r.turn_direction == turn_dir]
        h_sub = [r for r in herm_records if r.motion_slice == "turn" and r.turn_direction == turn_dir]
        by_motion_slice[f"turn_{turn_dir}"] = _compare_paired(l_sub, h_sub)

    by_motion_slice["gt_late_turn"] = _compare_paired(
        [r for r in lin_records if r.gt_late_turn],
        [r for r in herm_records if r.gt_late_turn],
    )
    by_motion_slice["gt_braking"] = _compare_paired(
        [r for r in lin_records if r.gt_braking],
        [r for r in herm_records if r.gt_braking],
    )

    activated_indices = [i for i, r in enumerate(herm_records) if r.method_used == "hermite"]
    fallback_indices = [i for i, r in enumerate(herm_records) if r.method_used != "hermite"]

    window_fallback_counts = dict(
        sorted(Counter(w["fallback_reason"] or "none" for w in window_summaries).items())
    )
    n_windows = len(window_summaries)
    n_hermite_windows = sum(1 for w in window_summaries if w["method_used"] == "hermite")

    return {
        "split": split,
        "scenes": [s.scene_name for s in scenes],
        "n_scenes": len(scenes),
        "n_windows": n_windows,
        "n_hermite_activated_windows": n_hermite_windows,
        "hermite_window_activation_rate": (n_hermite_windows / n_windows) if n_windows > 0 else 0.0,
        "window_fallback_reason_counts": window_fallback_counts,
        "overall": _compare_paired(lin_records, herm_records),
        "hermite_activated_only": _compare_paired(
            [lin_records[i] for i in activated_indices],
            [herm_records[i] for i in activated_indices],
        ),
        "hermite_fallback_only": _compare_paired(
            [lin_records[i] for i in fallback_indices],
            [herm_records[i] for i in fallback_indices],
        ),
        "by_motion_slice": by_motion_slice,
        "missing_reference_count": len(missing_refs),
        "missing_references": missing_refs,
        "windows": window_summaries,
        "records": {
            "linear": lin_records,
            "hermite": herm_records,
        },
    }
