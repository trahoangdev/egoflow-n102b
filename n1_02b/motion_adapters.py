"""Class-aware multi-mode 3D motion adapters (auto/linear/dynamic/C09/C07) & pure-stdlib LiDAR refiner.

Strictly adheres to WP2 production rules:
- 100% Python 3.10+ standard library + internal `n1_02b` imports only (ZERO numpy/scipy/sklearn/torch).
- ZERO imports outside this worktree (self-contained ports of C09 JSON GBDT4D inference,
  C09 2A clothoid base, and C07 unified kinematic multi-anchor predictor).
- ZERO ground-truth leakage at runtime.
- Keeps `"auto"` (`auto_hermite`) as the default curve mode.
- Enforces explicit per-class-family kinematics & observability rules (`stationary`, `road_vehicle`, `vru`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Any

from n1_02b.contract import (
    AnchorBox,
    InvalidSegmentError,
    PoseTransform,
    ProposalBox,
    QuatWXYZ,
    TargetQuery,
    Vec3,
    box_global_to_lidar,
    quat_conj,
    quat_from_yaw,
    quat_mul,
    quat_normalize,
    quat_rotate_vec,
    validate_anchor_box,
    wrap_angle_rad,
    yaw_from_quat,
)
from n1_02b.curve import (
    HermiteConfig,
    _check_hermite_gates,
    _eval_hermite_xy,
    _eval_linear_xy,
    _extract_heading_yaw,
    interpolate_shared_attributes,
    predict_interpolation,
)
from n1_02b.dynamic_curve import (
    DEFAULT_DYNAMIC_CONFIG,
    _GL_NODES_01,
    _GL_WEIGHTS_01,
    _clamp_short_gap_weights,
    _eval_monotone_time_warp,
    _tvd_accel_limiter,
    eval_dubins_uturn_xy_yaw,
    predict_ackermann_clothoid_window,
    try_plan_dubins_uturn,
)
from n1_02b.nuscenes_mini import read_pcd_bin_xyz
from n1_02b.track_lifecycle import (
    classify_category_family,
    is_narrow_vru_category,
    is_rigid_category,
)

_US_TO_S = 1_000_000.0
_MODELS_DIR = Path(__file__).resolve().parent / "data" / "models"
_C09_2A_MODEL_PATH = _MODELS_DIR / "c09_pooled_2a_gbdt4d_gated.json"
_C09_MA_MODEL_PATH = _MODELS_DIR / "c09_pooled_ma_gbdt4d_gated.json"

SUPPORTED_CURVE_MODES: tuple[str, ...] = (
    "auto",
    "linear",
    "dynamic",
    "c09_2a",
    "c09_ma",
    "c07_ma",
)
DEFAULT_CURVE_MODE: str = "auto"
TWO_ANCHOR_CURVE_MODES: frozenset[str] = frozenset({"auto", "linear", "c09_2a"})
MULTI_ANCHOR_CURVE_MODES: frozenset[str] = frozenset({"dynamic", "c09_ma", "c07_ma"})

_C09_CKPT_CACHE: dict[str, dict[str, Any]] = {}


def affected_anchor_window_span(
    keyframe_indices: Sequence[int],
    edited_frame_index: int,
    curve_mode: str = DEFAULT_CURVE_MODE,
) -> tuple[int, int]:
    """Return exact inclusive recomputation frame span affected by editing ``edited_frame_index``.

    - For 2-anchor modes (``auto``, ``linear``, ``c09_2a``): ``[prev_kf, next_kf]``.
    - For multi-anchor 4A modes (``dynamic``, ``c09_ma``, ``c07_ma``): ``[prev2_kf, next2_kf]``.

    Human anchor frames remain immutable; windows strictly outside this span are unaffected.
    """
    if curve_mode not in SUPPORTED_CURVE_MODES:
        raise ValueError(f"Unsupported curve_mode {curve_mode!r}; expected one of {SUPPORTED_CURVE_MODES}")

    kfs = sorted({int(i) for i in keyframe_indices})
    ef = int(edited_frame_index)
    if not kfs:
        return (ef, ef)

    hops = 2 if curve_mode in MULTI_ANCHOR_CURVE_MODES else 1

    if ef in kfs:
        pos = kfs.index(ef)
        lo_idx = max(0, pos - hops)
        hi_idx = min(len(kfs) - 1, pos + hops)
        return (kfs[lo_idx], kfs[hi_idx])

    # Edited frame is not in kfs (e.g. deleted anchor): locate bracketing keyframes
    left_kfs = [k for k in kfs if k < ef]
    right_kfs = [k for k in kfs if k > ef]
    if left_kfs:
        lo = left_kfs[max(0, len(left_kfs) - hops)]
    else:
        lo = ef
    if right_kfs:
        hi = right_kfs[min(len(right_kfs) - 1, hops - 1)]
    else:
        hi = ef
    return (min(lo, hi), max(lo, hi))


# ---------------------------------------------------------------------------
# Shared Pure-Stdlib Geometry Helpers
# ---------------------------------------------------------------------------


def _apply_yaw_to_quat(q_slerp: QuatWXYZ, target_yaw_rad: float) -> QuatWXYZ:
    if abs(q_slerp[1]) <= 1e-9 and abs(q_slerp[2]) <= 1e-9:
        return quat_from_yaw(target_yaw_rad)
    dyaw = wrap_angle_rad(target_yaw_rad - yaw_from_quat(q_slerp))
    return quat_normalize(quat_mul(quat_from_yaw(dyaw), q_slerp))


def _target_fractions(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
) -> list[float]:
    dt_us = right.timestamp_us - left.timestamp_us
    out: list[float] = []
    for tq in targets:
        if tq.timestamp_us == left.timestamp_us:
            out.append(0.0)
        elif tq.timestamp_us == right.timestamp_us:
            out.append(1.0)
        else:
            out.append((tq.timestamp_us - left.timestamp_us) / dt_us)
    return out


def _validate_segment_inputs(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
) -> None:
    validate_anchor_box(left)
    validate_anchor_box(right)
    if left.scene_token != right.scene_token:
        raise InvalidSegmentError("mismatched_scene", f"left={left.scene_token!r} right={right.scene_token!r}")
    if left.track_id != right.track_id:
        raise InvalidSegmentError("mismatched_track_id", f"left={left.track_id!r} right={right.track_id!r}")
    if right.timestamp_us == left.timestamp_us:
        raise InvalidSegmentError("duplicate_anchor_timestamp", f"timestamp_us={left.timestamp_us}")
    if right.timestamp_us < left.timestamp_us:
        raise InvalidSegmentError(
            "invalid_anchor_timestamps", f"left={left.timestamp_us} right={right.timestamp_us}"
        )
    for idx, tq in enumerate(targets):
        if tq.scene_token != left.scene_token:
            raise InvalidSegmentError("mismatched_scene", f"target[{idx}] scene mismatch")
        if tq.track_id != left.track_id:
            raise InvalidSegmentError("mismatched_track_id", f"target[{idx}] track mismatch")
        if isinstance(tq.timestamp_us, bool) or not isinstance(tq.timestamp_us, int):
            raise InvalidSegmentError("invalid_target_timestamp", f"target[{idx}] invalid ts")
        if tq.timestamp_us < left.timestamp_us or tq.timestamp_us > right.timestamp_us:
            raise InvalidSegmentError(
                "target_outside_anchor_interval",
                f"target[{idx}].timestamp_us={tq.timestamp_us} not in [{left.timestamp_us}, {right.timestamp_us}]",
            )


def _secant_arc_tangent_scale(dyaw_rad: float, *, k_max: float = 1.50) -> float:
    quarter = 0.25 * min(abs(float(dyaw_rad)), math.pi - 1e-6)
    c = math.cos(quarter)
    if c <= 1e-6:
        return float(k_max)
    return min(float(k_max), 1.0 / (c * c))


def _solve_g1_clothoid_c1(
    phi_0: float,
    dyaw: float,
    alpha_l_r: float,
    alpha_r_r: float,
    *,
    c1_limit: float | None = None,
    newton_iters: int = 5,
) -> float:
    c1 = 3.0 * (alpha_l_r - alpha_r_r)
    lim = max(0.0, float(c1_limit)) if c1_limit is not None else None
    if lim is not None:
        c1 = max(-lim, min(lim, c1))
    for _ in range(max(1, int(newton_iters))):
        f_val = 0.0
        df_val = 0.0
        for xi, wi in zip(_GL_NODES_01, _GL_WEIGHTS_01):
            b1 = xi * (1.0 - xi)
            ph = phi_0 + dyaw * xi + c1 * b1
            f_val += wi * math.sin(ph)
            df_val += wi * math.cos(ph) * b1
        if abs(f_val) <= 1e-12 or abs(df_val) <= 1e-9:
            break
        step = f_val / df_val
        c1 -= step
        if lim is not None:
            c1 = max(-lim, min(lim, c1))
        if abs(step) <= 1e-11:
            break
    return c1


def _eval_clothoid_2a_xy_yaw(
    u: float,
    *,
    rl_xy: tuple[float, float],
    er_xy: tuple[float, float],
    d_rear: float,
    chord_yaw_r: float,
    delta_r: float,
    phi_0: float,
    dyaw: float,
    c1_yaw: float,
    ix_1: float,
    iy_1: float,
) -> tuple[float, float, float]:
    ix_u = 0.0
    iy_u = 0.0
    for xi, wi in zip(_GL_NODES_01, _GL_WEIGHTS_01):
        tau = u * xi
        b1 = tau * (1.0 - tau)
        ph = phi_0 + dyaw * tau + c1_yaw * b1
        wt = u * wi
        ix_u += wt * math.cos(ph)
        iy_u += wt * math.sin(ph)
    frac_x = ix_u / ix_1
    scale_s = d_rear / ix_1
    x_ch = d_rear * frac_x
    y_ch = scale_s * (iy_u - frac_x * iy_1)
    nr_x, nr_y = -er_xy[1], er_xy[0]
    rear_ux = rl_xy[0] + x_ch * er_xy[0] + y_ch * nr_x
    rear_uy = rl_xy[1] + x_ch * er_xy[1] + y_ch * nr_y
    b1_u = u * (1.0 - u)
    theta_u = chord_yaw_r + (phi_0 + dyaw * u + c1_yaw * b1_u)
    cx = rear_ux + delta_r * math.cos(theta_u)
    cy = rear_uy + delta_r * math.sin(theta_u)
    return cx, cy, theta_u


@dataclass(frozen=True)
class _Dubins2AGeom:
    left_xy: tuple[float, float]
    yaw_left: float
    hl: tuple[float, float]
    nl: tuple[float, float]
    turn_sign: float
    turn_angle_rad: float
    radius_m: float
    l_in_m: float
    l_arc_m: float
    l_out_m: float
    total_length_m: float


def _solve_dubins_2a_geom(
    left: AnchorBox,
    right: AnchorBox,
    *,
    min_dyaw_deg: float = 135.0,
    min_radius_m: float = 2.0,
    max_radius_m: float = 14.0,
    min_dt_s: float = 1.5,
    max_speed_mps: float = 15.0,
    max_lat_offset_m: float = 28.0,
    lat_accel_mps2: float = 2.5,
    require_heading_chord_mismatch: bool = False,
) -> _Dubins2AGeom | None:
    dt_s = (right.timestamp_us - left.timestamp_us) / _US_TO_S
    if dt_s < min_dt_s:
        return None
    yaw_l = _extract_heading_yaw(left.rotation_wxyz)
    yaw_r = _extract_heading_yaw(right.rotation_wxyz)
    if yaw_l is None or yaw_r is None:
        return None
    lx, ly = float(left.center_xyz[0]), float(left.center_xyz[1])
    rx, ry = float(right.center_xyz[0]), float(right.center_xyz[1])
    dx, dy = rx - lx, ry - ly
    d = math.hypot(dx, dy)
    if d < 1.0:
        return None
    hlx, hly = math.cos(yaw_l), math.sin(yaw_l)
    hrx, hry = math.cos(yaw_r), math.sin(yaw_r)
    nlx, nly = -hly, hlx
    dot_l = (dx * hlx + dy * hly) / d
    dot_r = (dx * hrx + dy * hry) / d
    if require_heading_chord_mismatch and (dot_l > 0.0 and dot_r > 0.0):
        return None
    dyaw_wrap = wrap_angle_rad(yaw_r - yaw_l)
    abs_dyaw_deg = abs(math.degrees(dyaw_wrap))
    if abs_dyaw_deg < min_dyaw_deg:
        return None
    s_along = dx * hlx + dy * hly
    s_lat = dx * nlx + dy * nly
    if abs(s_lat) > max_lat_offset_m:
        return None
    if abs(s_lat) < min_radius_m * (1.0 - math.cos(math.radians(min_dyaw_deg))):
        return None
    turn_sign = 1.0 if s_lat > 0.0 else -1.0
    y_sigma = turn_sign * s_lat
    if abs_dyaw_deg <= 175.0:
        if turn_sign * dyaw_wrap <= 0.0:
            return None
        theta = abs(dyaw_wrap)
    else:
        if turn_sign * dyaw_wrap >= 0.0 or abs(abs_dyaw_deg - 180.0) <= 1e-6:
            theta = abs(dyaw_wrap)
        else:
            theta = 2.0 * math.pi - abs(dyaw_wrap)
            if theta > math.radians(185.0):
                return None
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    one_minus_cos = 1.0 - cos_t
    if one_minus_cos <= 1e-9:
        return None

    def _l_est(radius_ref: float) -> float:
        v_p = min(max_speed_mps, math.sqrt(lat_accel_mps2 * max(min_radius_m, radius_ref)))
        return v_p * dt_s

    if abs(theta - math.pi) <= 1e-6:
        radius = 0.5 * y_sigma
        if radius < min_radius_m - 1e-9 or radius > max_radius_m + 1e-9:
            return None
        l_est = _l_est(radius)
        l_in = max(0.0, s_along, 0.5 * (l_est - math.pi * radius + s_along))
        l_out = max(0.0, l_in - s_along)
        l_arc = math.pi * radius
        total_len = l_in + l_arc + l_out
    else:
        cot_half = sin_t / one_minus_cos
        delta_l_net = s_along - y_sigma * cot_half
        l_out_lo = max(0.0, -delta_l_net)
        l_out_hi = float("inf")
        if sin_t > 0.0:
            l_out_lo = max(l_out_lo, (y_sigma - max_radius_m * one_minus_cos) / sin_t)
            l_out_hi = min(l_out_hi, (y_sigma - min_radius_m * one_minus_cos) / sin_t)
        else:
            abs_sin = -sin_t
            l_out_lo = max(l_out_lo, (min_radius_m * one_minus_cos - y_sigma) / abs_sin)
            l_out_hi = min(l_out_hi, (max_radius_m * one_minus_cos - y_sigma) / abs_sin)
        if l_out_lo > l_out_hi + 1e-9:
            return None
        l_out_hi = max(l_out_lo, l_out_hi)
        r_ref = (y_sigma - l_out_lo * sin_t) / one_minus_cos
        l_est = _l_est(r_ref)
        l_zero = delta_l_net + (y_sigma * theta) / one_minus_cos
        dl_dlout = 2.0 - theta * cot_half
        if dl_dlout <= 1e-6:
            return None
        l_out = max(l_out_lo, min(l_out_hi, (l_est - l_zero) / dl_dlout))
        l_in = max(0.0, l_out + delta_l_net)
        radius = (y_sigma - l_out * sin_t) / one_minus_cos
        if radius < min_radius_m - 1e-6 or radius > max_radius_m + 1e-6:
            return None
        l_arc = radius * theta
        total_len = l_in + l_arc + l_out

    if total_len <= 1e-6 or (total_len / dt_s) > max_speed_mps:
        return None
    return _Dubins2AGeom(
        left_xy=(lx, ly),
        yaw_left=yaw_l,
        hl=(hlx, hly),
        nl=(nlx, nly),
        turn_sign=turn_sign,
        turn_angle_rad=theta,
        radius_m=radius,
        l_in_m=l_in,
        l_arc_m=l_arc,
        l_out_m=l_out,
        total_length_m=total_len,
    )


def _eval_dubins_2a_pose(geom: _Dubins2AGeom, u: float) -> tuple[float, float, float]:
    s = max(0.0, min(1.0, float(u))) * geom.total_length_m
    if s <= geom.l_in_m:
        x_loc, y_loc, yaw_u = s, 0.0, geom.yaw_left
    elif s <= geom.l_in_m + geom.l_arc_m:
        phi = (s - geom.l_in_m) / geom.radius_m
        x_loc = geom.l_in_m + geom.radius_m * math.sin(phi)
        y_loc = geom.turn_sign * geom.radius_m * (1.0 - math.cos(phi))
        yaw_u = geom.yaw_left + geom.turn_sign * phi
    else:
        s_out = s - (geom.l_in_m + geom.l_arc_m)
        th = geom.turn_angle_rad
        x_loc = geom.l_in_m + geom.radius_m * math.sin(th) + s_out * math.cos(th)
        y_loc = geom.turn_sign * (geom.radius_m * (1.0 - math.cos(th)) + s_out * math.sin(th))
        yaw_u = geom.yaw_left + geom.turn_sign * th
    gx = geom.left_xy[0] + x_loc * geom.hl[0] + y_loc * geom.nl[0]
    gy = geom.left_xy[1] + x_loc * geom.hl[1] + y_loc * geom.nl[1]
    return gx, gy, wrap_angle_rad(yaw_u)


def _predict_ackermann_g1_clothoid_2a(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
    *,
    method_requested: str = "ackermann_g1_clothoid_uturn_2a",
) -> tuple[list[ProposalBox], dict[str, Any]]:
    """Exact pure-stdlib port of `AckermannG1ClothoidUTurn2APredictor` (strictly two_anchor)."""
    _validate_segment_inputs(left, right, targets)
    dt_us = right.timestamp_us - left.timestamp_us
    dt_lr = dt_us / _US_TO_S
    anchor_tokens = (left.sample_token, right.sample_token)
    anchor_indices = (left.frame_index, right.frame_index)
    lx, ly = float(left.center_xyz[0]), float(left.center_xyz[1])
    rx, ry = float(right.center_xyz[0]), float(right.center_xyz[1])
    dx, dy = rx - lx, ry - ly
    d = math.hypot(dx, dy)
    target_us = _target_fractions(left, right, targets)

    def _finish_linear(reason: str, needs_review: bool) -> tuple[list[ProposalBox], dict[str, Any]]:
        props: list[ProposalBox] = []
        for tq, u in zip(targets, target_us):
            px, py = _eval_linear_xy((lx, ly), (rx, ry), u)
            pz, psize, prot = interpolate_shared_attributes(left, right, u)
            props.append(
                ProposalBox(
                    scene_token=tq.scene_token,
                    frame_index=tq.frame_index,
                    sample_token=tq.sample_token,
                    timestamp_us=tq.timestamp_us,
                    track_id=tq.track_id,
                    center_xyz=(px, py, pz),
                    size_wlh=psize,
                    rotation_wxyz=prot,
                    branch="interpolation",
                    method_requested=method_requested,
                    method_used="linear",
                    fallback_reason=reason,
                    anchor_sample_tokens=anchor_tokens,
                    anchor_frame_indices=anchor_indices,
                    horizon_s=None,
                    anchor_gap_s=dt_lr,
                    approved=False,
                    needs_review=needs_review,
                )
            )
        return props, {"method_used": "linear", "fallback_reason": reason, "dt_lr_s": dt_lr}

    if d <= 0.0 or d < 0.25:
        return _finish_linear("short_displacement", False)
    yaw_l = _extract_heading_yaw(left.rotation_wxyz)
    yaw_r = _extract_heading_yaw(right.rotation_wxyz)
    if yaw_l is None or yaw_r is None:
        return _finish_linear("degenerate_heading", True)

    ex, ey = dx / d, dy / d
    hl = (math.cos(yaw_l), math.sin(yaw_l))
    hr = (math.cos(yaw_r), math.sin(yaw_r))
    dyaw = wrap_angle_rad(yaw_r - yaw_l)
    abs_dyaw_deg = abs(math.degrees(dyaw))
    dot_l = hl[0] * ex + hl[1] * ey
    dot_r = hr[0] * ex + hr[1] * ey

    if abs_dyaw_deg >= 135.0:
        ug = _solve_dubins_2a_geom(left, right)
        if ug is not None:
            props_u: list[ProposalBox] = []
            for tq, u in zip(targets, target_us):
                pz, psize, prot_slerp = interpolate_shared_attributes(left, right, u)
                if u == 0.0:
                    px, py, prot = lx, ly, prot_slerp
                elif u == 1.0:
                    px, py, prot = rx, ry, prot_slerp
                else:
                    px, py, yaw_u = _eval_dubins_2a_pose(ug, u)
                    prot = _apply_yaw_to_quat(prot_slerp, yaw_u)
                props_u.append(
                    ProposalBox(
                        scene_token=tq.scene_token,
                        frame_index=tq.frame_index,
                        sample_token=tq.sample_token,
                        timestamp_us=tq.timestamp_us,
                        track_id=tq.track_id,
                        center_xyz=(px, py, pz),
                        size_wlh=psize,
                        rotation_wxyz=prot,
                        branch="interpolation",
                        method_requested=method_requested,
                        method_used="dubins_uturn",
                        fallback_reason=None,
                        anchor_sample_tokens=anchor_tokens,
                        anchor_frame_indices=anchor_indices,
                        horizon_s=None,
                        anchor_gap_s=dt_lr,
                        approved=False,
                        needs_review=True,
                    )
                )
            return props_u, {"method_used": "dubins_uturn", "branch": "dubins_uturn", "dt_lr_s": dt_lr}

    is_nominal_turn = abs_dyaw_deg >= 10.0
    if is_nominal_turn and (dot_l <= 0.0 or dot_r <= 0.0):
        return _finish_linear("heading_chord_mismatch", True)

    use_short_herm = is_nominal_turn and dt_lr < 2.50
    use_long_herm = is_nominal_turn and dt_lr >= 9.5
    if use_short_herm or use_long_herm:
        k_eff = _secant_arc_tangent_scale(dyaw, k_max=1.50) if use_short_herm else 1.0
        h_cfg = HermiteConfig(tangent_scale_k=k_eff)
        m_left, m_right, fb_h, rev_h = _check_hermite_gates(left, right, target_us, h_cfg)
        if fb_h is not None:
            return _finish_linear(fb_h, rev_h)
        assert m_left is not None and m_right is not None
        method_h = "secant_arc_hermite" if use_short_herm else "hermite"
        props_h: list[ProposalBox] = []
        for tq, u in zip(targets, target_us):
            px, py = _eval_hermite_xy((lx, ly), (rx, ry), m_left, m_right, u)
            pz, psize, prot = interpolate_shared_attributes(left, right, u)
            props_h.append(
                ProposalBox(
                    scene_token=tq.scene_token,
                    frame_index=tq.frame_index,
                    sample_token=tq.sample_token,
                    timestamp_us=tq.timestamp_us,
                    track_id=tq.track_id,
                    center_xyz=(px, py, pz),
                    size_wlh=psize,
                    rotation_wxyz=prot,
                    branch="interpolation",
                    method_requested=method_requested,
                    method_used=method_h,
                    fallback_reason=None,
                    anchor_sample_tokens=anchor_tokens,
                    anchor_frame_indices=anchor_indices,
                    horizon_s=None,
                    anchor_gap_s=dt_lr,
                    approved=False,
                    needs_review=False,
                )
            )
        return props_h, {"method_used": method_h, "tangent_scale_k": k_eff, "dt_lr_s": dt_lr}

    avg_len = 0.5 * (float(left.size_wlh[1]) + float(right.size_wlh[1]))
    delta_r = (0.28 * avg_len) if (dt_lr > 1.30 and abs_dyaw_deg >= 2.0) else 0.0
    rl_x, rl_y = lx - delta_r * hl[0], ly - delta_r * hl[1]
    rr_x, rr_y = rx - delta_r * hr[0], ry - delta_r * hr[1]
    dr_x, dr_y = rr_x - rl_x, rr_y - rl_y
    d_rear = math.hypot(dr_x, dr_y)
    chord_yaw_c = math.atan2(dy, dx)
    alpha_l_c = wrap_angle_rad(chord_yaw_c - yaw_l)
    alpha_r_c = wrap_angle_rad(yaw_r - chord_yaw_c)
    if d_rear > 0.20:
        er_x, er_y = dr_x / d_rear, dr_y / d_rear
        chord_yaw_r = math.atan2(dr_y, dr_x)
        alpha_l_r = wrap_angle_rad(chord_yaw_r - yaw_l)
        alpha_r_r = wrap_angle_rad(yaw_r - chord_yaw_r)
        dot_lr = hl[0] * er_x + hl[1] * er_y
        dot_rr = hr[0] * er_x + hr[1] * er_y
    else:
        er_x, er_y = ex, ey
        chord_yaw_r = chord_yaw_c
        alpha_l_r, alpha_r_r = alpha_l_c, alpha_r_c
        dot_lr, dot_rr = dot_l, dot_r

    sagitta_est = 0.5 * d * math.tan(0.25 * min(abs(dyaw), math.pi))
    c_convex_c = alpha_l_c * dyaw > 0.0 and alpha_r_c * dyaw > 0.0
    c_convex_r = alpha_l_r * dyaw > 0.0 and alpha_r_r * dyaw > 0.0
    c_convex = c_convex_c or c_convex_r
    is_gentle_c = (not is_nominal_turn) and sagitta_est >= 0.06 and abs_dyaw_deg >= 2.0 and c_convex

    if not (is_nominal_turn or is_gentle_c):
        return _finish_linear("small_yaw_change", False)
    if dot_l <= 0.0 or dot_r <= 0.0 or dot_lr <= 0.0 or dot_rr <= 0.0 or d_rear <= 0.20:
        return _finish_linear("heading_chord_mismatch", True)
    if not c_convex:
        return _finish_linear("non_convex_turn", False)

    phi_0 = -alpha_l_r
    abs_dy = abs(dyaw)
    min_cone_rad = math.radians(1.2)
    in_strict_cone = (
        is_nominal_turn
        and alpha_l_r * dyaw > 0.0
        and alpha_r_r * dyaw > 0.0
        and min(abs(alpha_l_r), abs(alpha_r_r)) >= min_cone_rad
        and min(abs(alpha_l_c), abs(alpha_r_c)) >= 0.5 * min_cone_rad
    )
    if dt_lr >= 2.50 and in_strict_cone and dt_lr < 9.5:
        c1_est = _solve_g1_clothoid_c1(phi_0, dyaw, alpha_l_r, alpha_r_r, c1_limit=0.85 * abs_dy)
        c1_yaw = 0.75 * c1_est
        apply_clothoid_yaw = True
    else:
        c1_yaw = 0.0
        apply_clothoid_yaw = False

    ix_1 = 0.0
    iy_1 = 0.0
    for xi, wi in zip(_GL_NODES_01, _GL_WEIGHTS_01):
        ph = phi_0 + dyaw * xi + c1_yaw * xi * (1.0 - xi)
        ix_1 += wi * math.cos(ph)
        iy_1 += wi * math.sin(ph)
    if ix_1 <= 0.10:
        return _finish_linear("chord_bounds_violation", True)

    nx_c, ny_c = -ey, ex
    tol = 1e-6
    max_lat = 0.50 * d + tol
    prev_proj = 0.0
    for gi in range(1, 20):
        ug = gi / 20.0
        gx, gy, _ = _eval_clothoid_2a_xy_yaw(
            ug,
            rl_xy=(rl_x, rl_y),
            er_xy=(er_x, er_y),
            d_rear=d_rear,
            chord_yaw_r=chord_yaw_r,
            delta_r=delta_r,
            phi_0=phi_0,
            dyaw=dyaw,
            c1_yaw=c1_yaw,
            ix_1=ix_1,
            iy_1=iy_1,
        )
        rx_rel, ry_rel = gx - lx, gy - ly
        s_proj = rx_rel * ex + ry_rel * ey
        lat_off = rx_rel * nx_c + ry_rel * ny_c
        if s_proj < -tol or s_proj > d + tol:
            return _finish_linear("chord_bounds_violation", True)
        if s_proj < prev_proj - tol:
            return _finish_linear("non_monotonic_chord_progress", True)
        if s_proj > prev_proj:
            prev_proj = s_proj
        if abs(lat_off) > max_lat:
            return _finish_linear("excessive_lateral_deviation", True)

    props_out: list[ProposalBox] = []
    for tq, u in zip(targets, target_us):
        pz, psize, prot_slerp = interpolate_shared_attributes(left, right, u)
        if u == 0.0:
            px, py, prot = lx, ly, prot_slerp
        elif u == 1.0:
            px, py, prot = rx, ry, prot_slerp
        else:
            px, py, theta_u = _eval_clothoid_2a_xy_yaw(
                u,
                rl_xy=(rl_x, rl_y),
                er_xy=(er_x, er_y),
                d_rear=d_rear,
                chord_yaw_r=chord_yaw_r,
                delta_r=delta_r,
                phi_0=phi_0,
                dyaw=dyaw,
                c1_yaw=c1_yaw,
                ix_1=ix_1,
                iy_1=iy_1,
            )
            prot = _apply_yaw_to_quat(prot_slerp, theta_u) if apply_clothoid_yaw else prot_slerp
        props_out.append(
            ProposalBox(
                scene_token=tq.scene_token,
                frame_index=tq.frame_index,
                sample_token=tq.sample_token,
                timestamp_us=tq.timestamp_us,
                track_id=tq.track_id,
                center_xyz=(px, py, pz),
                size_wlh=psize,
                rotation_wxyz=prot,
                branch="interpolation",
                method_requested=method_requested,
                method_used="ackermann_clothoid",
                fallback_reason=None,
                anchor_sample_tokens=anchor_tokens,
                anchor_frame_indices=anchor_indices,
                horizon_s=None,
                anchor_gap_s=dt_lr,
                approved=False,
                needs_review=False,
            )
        )
    return props_out, {"method_used": "ackermann_clothoid", "c1_yaw_rad": c1_yaw, "dt_lr_s": dt_lr}


# ---------------------------------------------------------------------------
# Pure-Stdlib C09 GBDT4D + Calibrated Logistic Gate Evaluator
# ---------------------------------------------------------------------------

_C09_FEATURE_NAMES_58: tuple[str, ...] = (
    "u", "one_minus_u", "b1_u_1mu", "b2_antisym", "u_sq", "one_minus_u_sq",
    "gap_s", "gap_frames", "dt_left_s", "dt_right_s",
    "chord_m", "speed_chord", "heading_change_rad", "abs_heading_change", "turn_rate_rad_s",
    "yaw_chord_dev_left", "yaw_chord_dev_right", "alpha_sum", "alpha_diff", "alpha_prod",
    "dz_lr", "z_slope_mps",
    "w", "l", "h", "aspect_ratio",
    "has_ol", "has_or", "adj_sides", "dt_ol_s", "dt_or_s", "v_ol", "v_or",
    "v_ol_ratio", "v_or_ratio", "speed_diff", "a_left_est", "a_right_est",
    "accel_sign_disagree", "accel_proxy_mag", "omega_ol", "omega_or", "omega_diff",
    "ma_signed_lat_offset", "ma_lon_shift_from_linear", "ma_yaw_offset_from_slerp",
    "ma_w_l", "ma_w_r", "ma_w_diff", "ma_c1_yaw", "ma_c2_yaw", "ma_pchip_clamped",
    "ma_is_linear_fallback", "ma_is_dynamic_hermite", "ma_is_ackermann_clothoid",
    "ma_is_dubins_uturn", "ma_l_stat", "ma_r_stat",
)
_C09_FIDX: dict[str, int] = {name: i for i, name in enumerate(_C09_FEATURE_NAMES_58)}
_C09_ODD: frozenset[str] = frozenset(
    {
        "heading_change_rad", "turn_rate_rad_s", "yaw_chord_dev_left", "yaw_chord_dev_right",
        "alpha_sum", "alpha_diff", "omega_ol", "omega_or", "omega_diff",
        "ma_signed_lat_offset", "ma_yaw_offset_from_slerp", "ma_c1_yaw", "ma_c2_yaw",
    }
)
_C09_MIRROR_SIGN_58: tuple[float, ...] = tuple(
    -1.0 if name in _C09_ODD else 1.0 for name in _C09_FEATURE_NAMES_58
)
_C09_BOUNDS_4D: tuple[float, float, float, float] = (0.60, 0.60, 0.30, 0.25)
_C09_MIRROR_Y_4D: tuple[float, float, float, float] = (1.0, -1.0, 1.0, -1.0)


def _load_c09_checkpoint(mode_key: str) -> dict[str, Any]:
    if mode_key not in _C09_CKPT_CACHE:
        path = _C09_2A_MODEL_PATH if mode_key == "c09_2a" else _C09_MA_MODEL_PATH
        _C09_CKPT_CACHE[mode_key] = json.loads(path.read_text(encoding="utf-8"))
    return _C09_CKPT_CACHE[mode_key]


def _c09_taper(u: float) -> float:
    uf = float(u)
    if uf <= 0.0 or uf >= 1.0:
        return 0.0
    v = 4.0 * uf * (1.0 - uf)
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _c09_sigmoid(z: float) -> float:
    zc = -35.0 if z < -35.0 else (35.0 if z > 35.0 else z)
    return 1.0 / (1.0 + math.exp(-zc))


def _c09_eval_tree(row: Sequence[float], tree: Mapping[str, Any]) -> float:
    feat = tree["f"]
    thresh = tree["t"]
    left_arr = tree["l"]
    right_arr = tree["r"]
    val = tree["v"]
    node = 0
    while True:
        f = int(feat[node])
        if f < 0:
            return float(val[node])
        if float(row[f]) <= float(thresh[node]):
            node = int(left_arr[node])
        else:
            node = int(right_arr[node])


def _c09_standardize_row(row: Sequence[float], scaler: Mapping[str, Any]) -> list[float]:
    means = scaler["mean"]
    scales = scaler["scale"]
    f_idx = scaler["feature_indices"]
    cz = float(scaler.get("clip_z", 8.0))
    out: list[float] = []
    for pos, fi in enumerate(f_idx):
        val = float(row[fi])
        if not math.isfinite(val):
            z = 0.0
        else:
            z = (val - float(means[pos])) / float(scales[pos])
            if not math.isfinite(z):
                z = 0.0
            elif cz > 0.0:
                if z > cz:
                    z = cz
                elif z < -cz:
                    z = -cz
        out.append(z)
    return out


def _c09_extract_features_58(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
    left_adjacent: AnchorBox | None,
    right_adjacent: AnchorBox | None,
    proposals: Sequence[ProposalBox],
    diag: Mapping[str, Any],
) -> list[list[float]]:
    dt_us = right.timestamp_us - left.timestamp_us
    gap_s = dt_us / _US_TO_S
    gap_frames = float(right.frame_index - left.frame_index)
    lx, ly, lz = float(left.center_xyz[0]), float(left.center_xyz[1]), float(left.center_xyz[2])
    rx, ry, rz = float(right.center_xyz[0]), float(right.center_xyz[1]), float(right.center_xyz[2])
    dx, dy, dz_lr = rx - lx, ry - ly, rz - lz
    chord_m = math.hypot(dx, dy)
    speed_chord = chord_m / max(gap_s, 1e-6)
    z_slope_mps = dz_lr / max(gap_s, 1e-6)

    yaw_l = yaw_from_quat(left.rotation_wxyz)
    yaw_r = yaw_from_quat(right.rotation_wxyz)
    heading_change_rad = wrap_angle_rad(yaw_r - yaw_l)
    abs_heading_change = abs(heading_change_rad)
    turn_rate_rad_s = heading_change_rad / max(gap_s, 1e-6)

    if chord_m > 1e-6:
        ex, ey = dx / chord_m, dy / chord_m
        chord_yaw = math.atan2(dy, dx)
        alpha_l = wrap_angle_rad(chord_yaw - yaw_l)
        alpha_r = wrap_angle_rad(yaw_r - chord_yaw)
    else:
        ex, ey = math.cos(yaw_l), math.sin(yaw_l)
        alpha_l, alpha_r = 0.0, 0.0
    nx, ny = -ey, ex
    alpha_sum = alpha_l + alpha_r
    alpha_diff = alpha_l - alpha_r
    alpha_prod = alpha_l * alpha_r

    has_ol = 1.0 if left_adjacent is not None else 0.0
    has_or = 1.0 if right_adjacent is not None else 0.0
    adj_sides = float(diag.get("adj_sides", 0))

    if left_adjacent is not None:
        dt_ol_s = max((left.timestamp_us - left_adjacent.timestamp_us) / _US_TO_S, 1e-6)
        d_ol = math.hypot(lx - float(left_adjacent.center_xyz[0]), ly - float(left_adjacent.center_xyz[1]))
        v_ol = d_ol / dt_ol_s
        v_ol_ratio = v_ol / max(speed_chord, 0.5)
        a_left_est = (speed_chord - v_ol) / max(0.5 * (dt_ol_s + gap_s), 1e-6)
        omega_ol = wrap_angle_rad(yaw_l - yaw_from_quat(left_adjacent.rotation_wxyz)) / dt_ol_s
    else:
        dt_ol_s = v_ol = v_ol_ratio = a_left_est = omega_ol = 0.0

    if right_adjacent is not None:
        dt_or_s = max((right_adjacent.timestamp_us - right.timestamp_us) / _US_TO_S, 1e-6)
        d_or = math.hypot(float(right_adjacent.center_xyz[0]) - rx, float(right_adjacent.center_xyz[1]) - ry)
        v_or = d_or / dt_or_s
        v_or_ratio = v_or / max(speed_chord, 0.5)
        a_right_est = (v_or - speed_chord) / max(0.5 * (gap_s + dt_or_s), 1e-6)
        omega_or = wrap_angle_rad(yaw_from_quat(right_adjacent.rotation_wxyz) - yaw_r) / dt_or_s
    else:
        dt_or_s = v_or = v_or_ratio = a_right_est = omega_or = 0.0

    if left_adjacent is not None and right_adjacent is not None:
        speed_diff = v_or - v_ol
        accel_sign_disagree = 1.0 if (a_left_est * a_right_est <= 0.0) else 0.0
        accel_proxy_mag = 0.5 * (abs(a_left_est) + abs(a_right_est))
        omega_diff = omega_or - omega_ol
    elif right_adjacent is not None:
        speed_diff = accel_sign_disagree = omega_diff = 0.0
        accel_proxy_mag = abs(a_right_est)
    elif left_adjacent is not None:
        speed_diff = accel_sign_disagree = omega_diff = 0.0
        accel_proxy_mag = abs(a_left_est)
    else:
        speed_diff = accel_sign_disagree = accel_proxy_mag = omega_diff = 0.0

    def _diag_w(k: str) -> float:
        if k in diag and diag[k] is not None:
            return float(diag[k])
        up = diag.get("uturn_plan")
        if isinstance(up, Mapping) and k in up and up[k] is not None:
            return float(up[k])
        return 1.0

    method_used = str(diag.get("method_used", proposals[0].method_used if proposals else "linear"))
    ma_w_l = _diag_w("w_l")
    ma_w_r = _diag_w("w_r")
    ma_w_diff = ma_w_r - ma_w_l
    ma_c1_yaw = float(diag.get("c1_yaw_rad", 0.0))
    ma_c2_yaw = float(diag.get("c2_yaw_rad", 0.0))
    ma_pchip_clamped = 1.0 if bool(diag.get("pchip_clamped", False)) else 0.0
    ma_is_lin = 1.0 if method_used == "linear" else 0.0
    ma_is_dh = 1.0 if method_used == "dynamic_hermite" else 0.0
    ma_is_ac = 1.0 if method_used == "ackermann_clothoid" else 0.0
    ma_is_du = 1.0 if method_used == "dubins_uturn" else 0.0
    ma_l_stat = 1.0 if diag.get("l_stat") == "reliable" else 0.0
    ma_r_stat = 1.0 if diag.get("r_stat") == "reliable" else 0.0

    lw, ll, lh = float(left.size_wlh[0]), float(left.size_wlh[1]), float(left.size_wlh[2])
    rw, rl, rh = float(right.size_wlh[0]), float(right.size_wlh[1]), float(right.size_wlh[2])

    rows: list[list[float]] = []
    for tq, prop in zip(targets, proposals):
        if tq.timestamp_us == left.timestamp_us:
            u = 0.0
        elif tq.timestamp_us == right.timestamp_us:
            u = 1.0
        else:
            u = (tq.timestamp_us - left.timestamp_us) / dt_us
        om_u = 1.0 - u
        b1 = u * om_u
        b2 = b1 * (1.0 - 2.0 * u)
        w_u = om_u * lw + u * rw
        l_u = om_u * ll + u * rl
        h_u = om_u * lh + u * rh
        px, py = float(prop.center_xyz[0]), float(prop.center_xyz[1])
        sdx = px - (lx + u * dx)
        sdy = py - (ly + u * dy)
        yaw_ma = yaw_from_quat(prop.rotation_wxyz)
        yaw_slerp = wrap_angle_rad(yaw_l + u * heading_change_rad)
        rows.append(
            [
                u, om_u, b1, b2, u * u, om_u * om_u, gap_s, gap_frames, u * gap_s, om_u * gap_s,
                chord_m, speed_chord, heading_change_rad, abs_heading_change, turn_rate_rad_s,
                alpha_l, alpha_r, alpha_sum, alpha_diff, alpha_prod, dz_lr, z_slope_mps,
                w_u, l_u, h_u, l_u / max(w_u, 1e-3),
                has_ol, has_or, adj_sides, dt_ol_s, dt_or_s, v_ol, v_or, v_ol_ratio, v_or_ratio,
                speed_diff, a_left_est, a_right_est, accel_sign_disagree, accel_proxy_mag,
                omega_ol, omega_or, omega_diff,
                sdx * nx + sdy * ny, sdx * ex + sdy * ey, wrap_angle_rad(yaw_ma - yaw_slerp),
                ma_w_l, ma_w_r, ma_w_diff, ma_c1_yaw, ma_c2_yaw, ma_pchip_clamped,
                ma_is_lin, ma_is_dh, ma_is_ac, ma_is_du, ma_l_stat, ma_r_stat,
            ]
        )
    return rows


def _predict_c09_gbdt4d(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
    *,
    mode_key: str,
    left_adjacent: AnchorBox | None = None,
    right_adjacent: AnchorBox | None = None,
) -> tuple[list[ProposalBox], dict[str, Any]]:
    """Pure-stdlib C09 GBDT4D + calibrated confidence gate evaluation."""
    ckpt = _load_c09_checkpoint(mode_key)
    if mode_key == "c09_2a":
        # Strictly ignore outer adjacent anchors -> guaranteed 0.0m neighbor coupling!
        base_props, base_diag = _predict_ackermann_g1_clothoid_2a(
            left, right, targets, method_requested="c09_2a"
        )
        rows_58 = _c09_extract_features_58(left, right, targets, None, None, base_props, base_diag)
    else:
        base_props, base_diag = predict_ackermann_clothoid_window(
            left,
            right,
            targets,
            left_adjacent=left_adjacent,
            right_adjacent=right_adjacent,
            config=DEFAULT_DYNAMIC_CONFIG,
            method_requested="c09_ma",
        )
        rows_58 = _c09_extract_features_58(
            left, right, targets, left_adjacent, right_adjacent, base_props, base_diag
        )

    model = ckpt.get("model")
    gate = ckpt.get("gate")
    if model is None or not base_props:
        return base_props, {**base_diag, "residual_applied": False}

    lr = float(model["learning_rate"])
    inits = model["init_values"]
    trees = model["trees"]
    mirror_eq = bool(model.get("mirror_equivariant", True))
    use_taper = bool(ckpt.get("use_taper", True))
    bounds = tuple(float(v) for v in (ckpt.get("bounds") or _C09_BOUNDS_4D))

    out_props: list[ProposalBox] = []
    gate_scales: list[float] = []

    for row, box in zip(rows_58, base_props):
        # Raw 4D GBDT prediction (with L/R mirror equivariance)
        delta_r = [float(inits[d]) + sum(lr * _c09_eval_tree(row, t) for t in trees[d]) for d in range(4)]
        if mirror_eq:
            row_m = [v * s for v, s in zip(row, _C09_MIRROR_SIGN_58)]
            delta_m = [float(inits[d]) + sum(lr * _c09_eval_tree(row_m, t) for t in trees[d]) for d in range(4)]
            delta = [0.5 * (a + b * s) for a, b, s in zip(delta_r, delta_m, _C09_MIRROR_Y_4D)]
        else:
            delta = delta_r

        # Confidence gate evaluation
        gs = 1.0
        if gate is not None:
            g_row = [abs(v) if s < 0.0 else v for v, s in zip(row, _C09_MIRROR_SIGN_58)]
            d_clip = [max(-b, min(b, (dv if math.isfinite(dv) else 0.0))) for dv, b in zip(delta, bounds)]
            abs_dx, abs_dy, abs_dz, abs_dyaw = abs(d_clip[0]), abs(d_clip[1]), abs(d_clip[2]), abs(d_clip[3])
            xy_mag = math.hypot(abs_dx, abs_dy)
            rel_norm = math.sqrt(sum((dv / max(b, 1e-6)) ** 2 for dv, b in zip(d_clip, bounds)) / 4.0)
            taper_v = _c09_taper(row[_C09_FIDX["u"]])
            g_row.extend([abs_dx, abs_dy, abs_dz, abs_dyaw, xy_mag, rel_norm, taper_v])
            z = _c09_standardize_row(g_row, gate["scaler"])
            gcfg = gate["guard_config"]

            v_chord = row[_C09_FIDX["speed_chord"]]
            chord = row[_C09_FIDX["chord_m"]]
            has_ol = row[_C09_FIDX["has_ol"]] > 0.5
            has_or = row[_C09_FIDX["has_or"]] > 0.5
            v_ol = row[_C09_FIDX["v_ol"]]
            v_or = row[_C09_FIDX["v_or"]]
            is_lin = row[_C09_FIDX["ma_is_linear_fallback"]] > 0.5
            v_th = float(gcfg["static_speed_th_mps"])
            c_th = float(gcfg["static_chord_th_m"])
            near_static = (
                v_chord < v_th
                and chord < c_th
                and ((not has_ol) or v_ol < v_th)
                and ((not has_or) or v_or < v_th)
            )
            if near_static or (is_lin and chord < 0.25):
                guard = 0.0
            else:
                guard = 1.0
                if bool(gcfg.get("duration_guard_enabled", True)):
                    gap_s = row[_C09_FIDX["gap_s"]]
                    excess = max(0.0, float(gcfg["min_gap_full_s"]) - gap_s) + max(0.0, gap_s - float(gcfg["max_gap_full_s"]))
                    guard *= math.exp(-excess / max(float(gcfg["duration_decay_s"]), 0.1))
                if bool(gcfg.get("ood_guard_enabled", True)):
                    z_rms = math.sqrt(sum(v * v for v in z) / max(len(z), 1))
                    span = max(float(gcfg["ood_z_rms_full"]) - float(gcfg["ood_z_rms_start"]), 0.5)
                    guard *= max(0.0, min(1.0, 1.0 - (z_rms - float(gcfg["ood_z_rms_start"])) / span))

            tau = float(gate["tau"])
            backend = gate["backend"]
            if tau >= 0.9999:
                gs = 0.0
            elif backend == "guards_only":
                gs = guard
            else:
                if backend == "logistic":
                    logit = float(gate["b_lr"]) + sum(zv * float(wv) for zv, wv in zip(z, gate["w_lr"]))
                else:
                    glr = float(gate["gbdt_lr"])
                    logit = float(gate["gbdt_init"]) + sum(glr * _c09_eval_tree(z, t) for t in gate["gbdt_trees"])
                prob = _c09_sigmoid(float(gate.get("platt_a", 1.0)) * logit + float(gate.get("platt_b", 0.0)))
                if bool(gcfg.get("soft_ramp", True)):
                    p_scale = max(0.0, min(1.0, (prob - tau) / max(float(gcfg.get("ramp_width", 0.15)), 1e-3)))
                else:
                    p_scale = 1.0 if prob >= tau else 0.0
                gs = guard * p_scale

        gate_scales.append(gs)
        taper = _c09_taper(row[_C09_FIDX["u"]]) if use_taper else 1.0
        scale = taper * max(0.0, min(1.0, gs))
        eff = [
            max(-b, min(b, max(-b, min(b, dv if math.isfinite(dv) else 0.0)) * scale))
            for dv, b in zip(delta, bounds)
        ]
        if all(v == 0.0 for v in eff):
            out_props.append(replace(box, method_requested=mode_key))
            continue
        dx_l, dy_l, dz_l, dyaw = eff
        rot_norm = quat_normalize(box.rotation_wxyz)
        yaw = yaw_from_quat(rot_norm)
        c, s = math.cos(yaw), math.sin(yaw)
        new_center: Vec3 = (
            float(box.center_xyz[0]) + c * dx_l - s * dy_l,
            float(box.center_xyz[1]) + s * dx_l + c * dy_l,
            float(box.center_xyz[2]) + dz_l,
        )
        new_rot = quat_normalize(quat_mul(quat_from_yaw(dyaw), rot_norm)) if dyaw != 0.0 else rot_norm
        new_method = f"{box.method_used}+c09res" if "c09res" not in box.method_used else box.method_used
        out_props.append(
            replace(
                box,
                center_xyz=new_center,
                rotation_wxyz=new_rot,
                method_requested=mode_key,
                method_used=new_method,
            )
        )

    return out_props, {
        **base_diag,
        "residual_applied": any(g > 0.0 for g in gate_scales),
        "mean_gate_scale": (sum(gate_scales) / len(gate_scales)) if gate_scales else 0.0,
        "checkpoint_id": ckpt.get("checkpoint_id"),
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib C07 Unified Kinematic Multi-Anchor Predictor (`c07_ma`)
# ---------------------------------------------------------------------------


def _c07_eval_cubic_warp_deriv(u: float, w_l: float, w_r: float) -> float:
    u2 = u * u
    return (3.0 * u2 - 4.0 * u + 1.0) * w_l + (-6.0 * u2 + 6.0 * u) + (3.0 * u2 - 2.0 * u) * w_r


def _c07_min_cubic_deriv(w_l: float, w_r: float) -> float:
    m = min(w_l, w_r)
    a = 3.0 * (w_l + w_r - 2.0)
    b = 6.0 - 4.0 * w_l - 2.0 * w_r
    if a > 1e-12:
        u_star = -b / (2.0 * a)
        if 0.0 < u_star < 1.0:
            val = a * u_star * u_star + b * u_star + w_l
            if val < m:
                m = val
    return m


def _c07_project_monotone(w_l: float, w_r: float) -> tuple[float, float, bool]:
    wl = max(0.0, float(w_l))
    wr = max(0.0, float(w_r))
    clamped = (wl != w_l) or (wr != w_r)
    rad = math.hypot(wl, wr)
    if rad > 3.0:
        sc = 3.0 / rad
        wl *= sc
        wr *= sc
        clamped = True
    if _c07_min_cubic_deriv(wl, wr) < -1e-12:
        lo, hi = 0.0, 1.0
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            if _c07_min_cubic_deriv(1.0 + mid * (wl - 1.0), 1.0 + mid * (wr - 1.0)) >= 0.0:
                lo = mid
            else:
                hi = mid
        wl = 1.0 + lo * (wl - 1.0)
        wr = 1.0 + lo * (wr - 1.0)
        clamped = True
    return wl, wr, clamped


def _c07_cap_phys_accel(
    w_l: float, w_r: float, v_base: float, dt_lr: float, a_brake: float = 6.5, a_accel: float = 4.5
) -> tuple[float, float, bool]:
    if v_base <= 1e-12 or dt_lr <= 1e-9:
        return w_l, w_r, False
    dw_l, dw_r = w_l - 1.0, w_r - 1.0
    if abs(dw_l) <= 1e-12 and abs(dw_r) <= 1e-12:
        return w_l, w_r, False
    fac = v_base / dt_lr
    vals = (fac * (-4.0 * dw_l - 2.0 * dw_r), fac * (2.0 * dw_l + 4.0 * dw_r), fac * (dw_r - dw_l))
    ratio = 1.0
    for val in vals:
        if val > a_accel:
            ratio = min(ratio, a_accel / val)
        elif val < -a_brake:
            ratio = min(ratio, a_brake / (-val))
    if ratio < 1.0:
        ratio = max(0.0, ratio)
        return 1.0 + ratio * dw_l, 1.0 + ratio * dw_r, True
    return w_l, w_r, False


def _c07_lagrange4_sb(
    dt_pl: float, v_pl: float, dt_lr: float, v_lr: float, dt_nr: float, v_nr: float
) -> tuple[float, float]:
    h0, h1, h2 = max(dt_pl, 1e-9), max(dt_lr, 1e-9), max(dt_nr, 1e-9)
    if v_lr <= 1e-12:
        return 0.0, 0.0
    d012 = (v_lr - v_pl) / (h0 + h1)
    d123 = (v_nr - v_lr) / (h1 + h2)
    d0123 = (d123 - d012) / (h0 + h1 + h2)
    v0 = (h1 * v_pl + h0 * v_lr) / (h0 + h1) - d0123 * h0 * h1
    v1 = (h2 * v_lr + h1 * v_nr) / (h1 + h2) - d0123 * h1 * h2
    v0 = max(0.0, min(v0, 2.0 * max(0.0, v_pl))) if v_pl < v_lr else max(0.0, v0)
    v1 = max(0.0, min(v1, 2.0 * max(0.0, v_nr))) if v_nr < v_lr else max(0.0, v1)
    return v0, v1


@dataclass(frozen=True)
class _StopDwellBVP:
    mode: str
    u_start: float
    u_end: float

    def eval_tau(self, u: float) -> float:
        if u <= 0.0:
            return 0.0
        if u >= 1.0:
            return 1.0
        if self.mode == "brake_dwell":
            if u >= self.u_end:
                return 1.0
            s = u / max(self.u_end, 1e-9)
            return max(0.0, min(1.0, 2.0 * s - s * s))
        if u <= self.u_start:
            return 0.0
        s = (u - self.u_start) / max(1e-6, self.u_end - self.u_start)
        return max(0.0, min(1.0, s * s))

    def eval_active_frac(self, u: float) -> float:
        if self.mode == "brake_dwell":
            return max(0.0, min(1.0, u / max(self.u_end, 1e-9)))
        return max(0.0, min(1.0, (u - self.u_start) / max(1e-6, self.u_end - self.u_start)))

    def eval_canon_w(self, r: float) -> float:
        return (2.0 * (1.0 - r)) if self.mode == "brake_dwell" else (2.0 * r)


def _predict_c07_unified_kinematic_ma(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
    *,
    left_adjacent: AnchorBox | None = None,
    right_adjacent: AnchorBox | None = None,
    method_requested: str = "c07_ma",
) -> tuple[list[ProposalBox], dict[str, Any]]:
    """Exact pure-stdlib port of frozen `c07_unified_kinematic_ma` (Cycle 2 5-fold CV winner)."""
    _validate_segment_inputs(left, right, targets)
    dt_us = right.timestamp_us - left.timestamp_us
    dt_lr = dt_us / _US_TO_S
    lx, ly = float(left.center_xyz[0]), float(left.center_xyz[1])
    rx, ry = float(right.center_xyz[0]), float(right.center_xyz[1])
    dx, dy = rx - lx, ry - ly
    d = math.hypot(dx, dy)
    v_chord = d / dt_lr
    target_us = _target_fractions(left, right, targets)
    anchor_tokens = (left.sample_token, right.sample_token)
    anchor_indices = (left.frame_index, right.frame_index)

    # 2-sided TVD Z curvature
    az_eff = 0.0
    if left_adjacent is not None and right_adjacent is not None:
        dt_pl_z = (left.timestamp_us - left_adjacent.timestamp_us) / _US_TO_S
        dt_nr_z = (right_adjacent.timestamp_us - right.timestamp_us) / _US_TO_S
        if 1e-3 <= dt_pl_z <= min(18.0, 1.6 * dt_lr) and 1e-3 <= dt_nr_z <= min(18.0, 1.6 * dt_lr):
            z_l, z_r = float(left.center_xyz[2]), float(right.center_xyz[2])
            vz_pl = (z_l - float(left_adjacent.center_xyz[2])) / dt_pl_z
            vz_lr = (z_r - z_l) / dt_lr
            vz_nr = (float(right_adjacent.center_xyz[2]) - z_r) / dt_nr_z
            if max(abs(vz_pl), abs(vz_lr), abs(vz_nr)) <= 5.0:
                az_l = (vz_lr - vz_pl) / (0.5 * (dt_pl_z + dt_lr))
                az_r = (vz_nr - vz_lr) / (0.5 * (dt_lr + dt_nr_z))
                if az_l * az_r > 0.0:
                    az_eff = max(-1.5, min(1.5, _tvd_accel_limiter(az_l, az_r, "minmod")))

    def _interp_z_s_r(u: float) -> tuple[float, Vec3, QuatWXYZ]:
        pz_lin, psize, prot = interpolate_shared_attributes(left, right, u)
        pz = (pz_lin - 0.5 * az_eff * dt_lr * dt_lr * u * (1.0 - u)) if (0.0 < u < 1.0 and az_eff != 0.0) else pz_lin
        return pz, psize, prot

    def _fb_linear(reason: str, review: bool) -> tuple[list[ProposalBox], dict[str, Any]]:
        out: list[ProposalBox] = []
        for tq, u in zip(targets, target_us):
            px, py = _eval_linear_xy((lx, ly), (rx, ry), u)
            pz, psize, prot = _interp_z_s_r(u)
            out.append(
                ProposalBox(
                    scene_token=tq.scene_token,
                    frame_index=tq.frame_index,
                    sample_token=tq.sample_token,
                    timestamp_us=tq.timestamp_us,
                    track_id=tq.track_id,
                    center_xyz=(px, py, pz),
                    size_wlh=psize,
                    rotation_wxyz=prot,
                    branch="interpolation",
                    method_requested=method_requested,
                    method_used="linear",
                    fallback_reason=reason,
                    anchor_sample_tokens=anchor_tokens,
                    anchor_frame_indices=anchor_indices,
                    horizon_s=None,
                    anchor_gap_s=dt_lr,
                    approved=False,
                    needs_review=review,
                )
            )
        return out, {"method_used": "linear", "fallback_reason": reason}

    if d <= 0.0 or d < 0.25:
        return _fb_linear("short_displacement", False)
    yaw_l = _extract_heading_yaw(left.rotation_wxyz)
    yaw_r = _extract_heading_yaw(right.rotation_wxyz)
    if yaw_l is None or yaw_r is None:
        return _fb_linear("degenerate_heading", True)

    ex, ey = dx / d, dy / d
    hl = (math.cos(yaw_l), math.sin(yaw_l))
    hr = (math.cos(yaw_r), math.sin(yaw_r))
    dyaw = wrap_angle_rad(yaw_r - yaw_l)
    abs_dyaw_deg = abs(math.degrees(dyaw))
    is_nominal_turn = abs_dyaw_deg >= 10.0
    dot_l = hl[0] * ex + hl[1] * ey
    dot_r = hr[0] * ex + hr[1] * ey

    if is_nominal_turn and (dot_l <= 0.0 or dot_r <= 0.0):
        uplan = try_plan_dubins_uturn(
            left, right, left_adjacent, right_adjacent, yaw_l=yaw_l, yaw_r=yaw_r, dt_lr=dt_lr
        )
        if uplan is not None:
            props_u: list[ProposalBox] = []
            for tq, u in zip(targets, target_us):
                if u == 0.0:
                    px, py = lx, ly
                    pz, psize, prot = interpolate_shared_attributes(left, right, 0.0)
                elif u == 1.0:
                    px, py = rx, ry
                    pz, psize, prot = interpolate_shared_attributes(left, right, 1.0)
                else:
                    px, py, theta_u = eval_dubins_uturn_xy_yaw((lx, ly), yaw_l, uplan, u)
                    pz, psize, prot_slerp = _interp_z_s_r(u)
                    prot = _apply_yaw_to_quat(prot_slerp, theta_u)
                props_u.append(
                    ProposalBox(
                        scene_token=tq.scene_token, frame_index=tq.frame_index, sample_token=tq.sample_token,
                        timestamp_us=tq.timestamp_us, track_id=tq.track_id, center_xyz=(px, py, pz),
                        size_wlh=psize, rotation_wxyz=prot, branch="interpolation",
                        method_requested=method_requested, method_used="dubins_uturn", fallback_reason=None,
                        anchor_sample_tokens=anchor_tokens, anchor_frame_indices=anchor_indices,
                        horizon_s=None, anchor_gap_s=dt_lr, approved=False, needs_review=True,
                    )
                )
            return props_u, {"method_used": "dubins_uturn", "uturn_triggered": True}
        return _fb_linear("heading_chord_mismatch", True)

    avg_len = 0.5 * (float(left.size_wlh[1]) + float(right.size_wlh[1]))

    def _rear_geom(d_r: float) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
        rlx, rly = lx - d_r * hl[0], ly - d_r * hl[1]
        rrx, rry = rx - d_r * hr[0], ry - d_r * hr[1]
        drx, dry = rrx - rlx, rry - rly
        drn = math.hypot(drx, dry)
        cy_c = math.atan2(dy, dx)
        al_c = wrap_angle_rad(cy_c - yaw_l)
        ar_c = wrap_angle_rad(yaw_r - cy_c)
        if drn > 0.20:
            erx, ery = drx / drn, dry / drn
            cy_r = math.atan2(dry, drx)
            return rlx, rly, rrx, rry, drn, erx, ery, cy_r, wrap_angle_rad(cy_r - yaw_l), wrap_angle_rad(yaw_r - cy_r), hl[0] * erx + hl[1] * ery, hr[0] * erx + hr[1] * ery
        return rlx, rly, rrx, rry, drn, ex, ey, cy_c, al_c, ar_c, dot_l, dot_r

    chord_yaw_c = math.atan2(dy, dx)
    alpha_l_c = wrap_angle_rad(chord_yaw_c - yaw_l)
    alpha_r_c = wrap_angle_rad(yaw_r - chord_yaw_c)
    delta_r = 0.28 * avg_len if abs_dyaw_deg >= 2.0 else 0.0
    rl_x, rl_y, rr_x, rr_y, d_rear, er_x, er_y, chord_yaw_r, alpha_l_r, alpha_r_r, dot_lr, dot_rr = _rear_geom(delta_r)

    sagitta_est = 0.5 * d * math.tan(0.25 * min(abs(dyaw), math.pi))
    c_convex = (alpha_l_c * dyaw > 0.0 and alpha_r_c * dyaw > 0.0) or (alpha_l_r * dyaw > 0.0 and alpha_r_r * dyaw > 0.0)
    is_gentle_c = (not is_nominal_turn) and sagitta_est >= 0.06 and abs_dyaw_deg >= 2.0 and c_convex
    use_curve = (
        (is_nominal_turn or is_gentle_c)
        and dot_l > 0.0 and dot_r > 0.0 and dot_lr > 0.0 and dot_rr > 0.0 and d_rear > 0.20 and c_convex
    )
    if not use_curve and d < 1.0:
        return _fb_linear("small_yaw_change", False)

    def _assess_adj(adj: AnchorBox | None, ep: AnchorBox, is_left: bool, rear_ep: tuple[float, float], yaw_ep: float, h_ep: tuple[float, float]) -> tuple[str, float | None, float | None, float | None]:
        if adj is None:
            return "absent", None, None, None
        dt_a = ((ep.timestamp_us - adj.timestamp_us) if is_left else (adj.timestamp_us - ep.timestamp_us)) / _US_TO_S
        if dt_a < 1e-3:
            return "tiny_dt", None, None, None
        if dt_a > 18.0 or dt_a > 1.6 * dt_lr:
            return "stale", None, None, None
        dx_a = (float(ep.center_xyz[0]) - float(adj.center_xyz[0])) if is_left else (float(adj.center_xyz[0]) - float(ep.center_xyz[0]))
        dy_a = (float(ep.center_xyz[1]) - float(adj.center_xyz[1])) if is_left else (float(adj.center_xyz[1]) - float(ep.center_xyz[1]))
        d_a = math.hypot(dx_a, dy_a)
        v_raw = d_a / dt_a
        if not math.isfinite(v_raw) or v_raw > 40.0:
            return "implausible_speed", None, None, None
        if d_a >= 0.25:
            ux, uy = dx_a / d_a, dy_a / d_a
            min_cos = 0.25 if is_nominal_turn else 0.50
            if (ux * ex + uy * ey) <= min_cos or (ux * h_ep[0] + uy * h_ep[1]) <= 0.0:
                return "direction_mismatch", None, None, None
        yaw_a = _extract_heading_yaw(adj.rotation_wxyz)
        omega_a = None
        d_eff = d_a
        if yaw_a is not None:
            dyaw_a = wrap_angle_rad(yaw_ep - yaw_a) if is_left else wrap_angle_rad(yaw_a - yaw_ep)
            if abs(math.degrees(dyaw_a)) <= 135.0:
                omega_a = dyaw_a / dt_a
            if use_curve and delta_r > 0.0:
                ra_x = float(adj.center_xyz[0]) - delta_r * math.cos(yaw_a)
                ra_y = float(adj.center_xyz[1]) - delta_r * math.sin(yaw_a)
                d_eff = math.hypot(rear_ep[0] - ra_x, rear_ep[1] - ra_y)
            if use_curve and 0.01 < abs(dyaw_a) < 0.85 * math.pi:
                ha = 0.5 * abs(dyaw_a)
                d_eff *= ha / math.sin(ha)
        return "reliable", d_eff / dt_a, dt_a, omega_a

    l_stat, v_pl, dt_pl, omega_pl = _assess_adj(left_adjacent, left, True, (rl_x, rl_y), yaw_l, hl if use_curve else (ex, ey))
    r_stat, v_nr, dt_nr, omega_nr = _assess_adj(right_adjacent, right, False, (rr_x, rr_y), yaw_r, hr if use_curve else (ex, ey))
    adj_sides = (1 if l_stat == "reliable" else 0) + (1 if r_stat == "reliable" else 0)
    adj_issue = any(st in ("tiny_dt", "implausible_speed", "direction_mismatch") for st in (l_stat, r_stat))

    # Flag #5: Degraded 2-anchor < 2.50s Secant-Arc Hermite Sync
    if adj_sides == 0 and is_nominal_turn and dt_lr < 2.50:
        k_eff = _secant_arc_tangent_scale(dyaw, k_max=1.50)
        m_left_h, m_right_h, fb_h, rev_h = _check_hermite_gates(left, right, target_us, HermiteConfig(tangent_scale_k=k_eff))
        if fb_h is not None:
            return _fb_linear(fb_h, rev_h)
        assert m_left_h is not None and m_right_h is not None
        props_2a: list[ProposalBox] = []
        for tq, u in zip(targets, target_us):
            pz, psize, prot = interpolate_shared_attributes(left, right, u)
            px, py = (lx, ly) if u == 0.0 else ((rx, ry) if u == 1.0 else _eval_hermite_xy((lx, ly), (rx, ry), m_left_h, m_right_h, u))
            props_2a.append(
                ProposalBox(
                    scene_token=tq.scene_token, frame_index=tq.frame_index, sample_token=tq.sample_token,
                    timestamp_us=tq.timestamp_us, track_id=tq.track_id, center_xyz=(px, py, pz),
                    size_wlh=psize, rotation_wxyz=prot, branch="interpolation",
                    method_requested=method_requested, method_used="secant_arc_hermite", fallback_reason=None,
                    anchor_sample_tokens=anchor_tokens, anchor_frame_indices=anchor_indices,
                    horizon_s=None, anchor_gap_s=dt_lr, approved=False, needs_review=adj_issue,
                )
            )
        return props_2a, {"method_used": "secant_arc_hermite", "adj_sides": 0}

    if adj_sides == 0 and dt_lr <= 1.30 and delta_r > 0.0:
        delta_r = 0.0
        rl_x, rl_y, rr_x, rr_y, d_rear, er_x, er_y, chord_yaw_r, alpha_l_r, alpha_r_r, dot_lr, dot_rr = _rear_geom(0.0)

    if adj_sides == 0 and not use_curve:
        return _fb_linear("unreliable_adjacent_anchor" if adj_issue else "no_reliable_adjacent_anchor", adj_issue)

    if use_curve:
        half_lr = 0.5 * min(abs(dyaw), math.pi - 1e-3)
        v_base = (d_rear / dt_lr) * (half_lr / math.sin(half_lr) if half_lr > 0.01 else 1.0)
    else:
        v_base = v_chord

    # H3: Stop-Dwell & Launch-from-Rest BVP
    stop_dwell: _StopDwellBVP | None = None
    if (
        d >= 1.0 and v_base >= 0.20 and dt_lr > 1.30
        and l_stat == "reliable" and r_stat == "reliable"
        and v_pl is not None and dt_pl is not None and v_nr is not None and dt_nr is not None
    ):
        L_eff = v_base * dt_lr
        if v_nr <= 0.35 and v_pl > max(0.35, v_base):
            v_l_est = (dt_lr * v_pl + dt_pl * v_base) / (dt_pl + dt_lr)
            if v_l_est >= 2.0 * v_base - 1e-6:
                v_l_eff = min(v_l_est, math.sqrt(2.0 * 6.5 * L_eff))
                if v_l_eff > 1e-6:
                    u_stop = max(0.30, min(1.0, (2.0 * L_eff) / (v_l_eff * dt_lr)))
                    stop_dwell = _StopDwellBVP("brake_dwell", 0.0, u_stop)
        elif v_pl <= 0.35 and v_nr > max(0.35, v_base):
            v_r_est = (dt_nr * v_base + dt_lr * v_nr) / (dt_nr + dt_lr)
            if v_r_est >= 2.0 * v_base - 1e-6:
                v_r_eff = min(v_r_est, math.sqrt(2.0 * 4.5 * L_eff))
                if v_r_eff > 1e-6:
                    u_move = max(0.30, min(1.0, (2.0 * L_eff) / (v_r_eff * dt_lr)))
                    stop_dwell = _StopDwellBVP("dwell_launch", 1.0 - u_move, 1.0)

    # Smooth schedules (frozen C07: b1=0.65/0.65/0.35)
    def _b1(dt_a: float) -> float:
        if dt_lr <= 1.30 or dt_a > 18.0:
            return 0.0
        if dt_lr <= 2.4:
            return 0.65 * ((dt_lr - 1.30) / 0.30) if dt_lr < 1.60 else 0.65
        if dt_lr <= 3.5:
            return 0.65
        if dt_lr <= 5.0:
            return 0.65 if dt_a <= 5.5 else 0.325
        if dt_lr <= 7.0:
            frac = (dt_lr - 5.0) / 2.0
            return (1.0 - frac) * 0.65 + frac * 0.35
        return 0.35

    def _alpha2() -> float:
        if dt_lr <= 1.30:
            return 0.65
        if dt_lr < 1.65:
            return 0.65 + 0.35 * ((dt_lr - 1.30) / 0.35)
        return 1.0

    w_l, w_r = 1.0, 1.0
    if stop_dwell is None and adj_sides > 0 and v_base > 1e-12:
        a_l = ((v_base - v_pl) / (0.5 * (dt_pl + dt_lr))) if (v_pl is not None and dt_pl is not None) else None
        a_r = ((v_nr - v_base) / (0.5 * (dt_lr + dt_nr))) if (v_nr is not None and dt_nr is not None) else None
        if a_l is not None and a_r is not None:
            v0_sb, v1_sb = _c07_lagrange4_sb(dt_pl, v_pl, dt_lr, v_base, dt_nr, v_nr)  # type: ignore[arg-type]
            a2 = _alpha2()
            wl_t = 1.0 + a2 * (v0_sb / v_base - 1.0)
            wr_t = 1.0 + a2 * (v1_sb / v_base - 1.0)
            wl_t, wr_t, _ = _c07_project_monotone(wl_t, wr_t)
            wl_t, wr_t, _ = _c07_cap_phys_accel(wl_t, wr_t, v_base, dt_lr, 6.5, 4.5)
            wl_t, wr_t, _ = _clamp_short_gap_weights(wl_t, wr_t, d, dt_lr, 1.30, 0.14)
            if use_curve and dt_lr <= 1.30:
                wl_t = 1.0 + 0.40 * (wl_t - 1.0)
                wr_t = 1.0 + 0.40 * (wr_t - 1.0)
            w_l, w_r, _ = _c07_project_monotone(wl_t, wr_t)
        else:
            if a_l is not None and dt_pl is not None:
                a_eff = _b1(dt_pl) * a_l
            elif a_r is not None and dt_nr is not None:
                a_eff = _b1(dt_nr) * a_r
            else:
                a_eff = 0.0
            a_eff = max(-6.5, min(4.5, a_eff))
            dv = 0.5 * a_eff * dt_lr
            if dt_lr <= 1.30:
                max_dv_s = 4.0 * 0.14 / max(dt_lr, 1e-3)
                if abs(dv) > max_dv_s:
                    dv = math.copysign(max_dv_s, dv)
            max_dv = 0.95 * v_base
            if abs(dv) > max_dv:
                dv = math.copysign(max_dv, dv)
            wl_tvd = (v_base - dv) / v_base
            wr_tvd = (v_base + dv) / v_base
            if use_curve and abs_dyaw_deg > 10.0:
                gamma = 0.5 * min(1.0, max(0.0, (abs_dyaw_deg - 10.0) / 8.0))
                if dt_lr <= 1.30:
                    gamma *= 0.40
                vl_c = ((dt_lr * v_pl + dt_pl * v_base) / (dt_pl + dt_lr)) if (v_pl is not None and dt_pl is not None) else v_base
                vr_c = ((dt_nr * v_base + dt_lr * v_nr) / (dt_nr + dt_lr)) if (v_nr is not None and dt_nr is not None) else v_base
                wl_c = max(0.05, min(2.0, vl_c / v_base))
                wr_c = max(0.05, min(2.0, vr_c / v_base))
                if wl_c + wr_c > 3.0:
                    sc = 3.0 / (wl_c + wr_c)
                    wl_c *= sc
                    wr_c *= sc
                w_l = (1.0 - gamma) * wl_tvd + gamma * wl_c
                w_r = (1.0 - gamma) * wr_tvd + gamma * wr_c
            else:
                w_l, w_r = wl_tvd, wr_tvd

    if not use_curve:
        if stop_dwell is not None:
            props_sd: list[ProposalBox] = []
            for tq, u in zip(targets, target_us):
                if u == 0.0:
                    px, py = lx, ly
                    pz, psize, prot = interpolate_shared_attributes(left, right, 0.0)
                elif u == 1.0:
                    px, py = rx, ry
                    pz, psize, prot = interpolate_shared_attributes(left, right, 1.0)
                else:
                    tau = stop_dwell.eval_tau(u)
                    px, py = lx + tau * dx, ly + tau * dy
                    pz, psize, prot = interpolate_shared_attributes(left, right, stop_dwell.eval_active_frac(u))
                props_sd.append(
                    ProposalBox(
                        scene_token=tq.scene_token, frame_index=tq.frame_index, sample_token=tq.sample_token,
                        timestamp_us=tq.timestamp_us, track_id=tq.track_id, center_xyz=(px, py, pz),
                        size_wlh=psize, rotation_wxyz=prot, branch="interpolation",
                        method_requested=method_requested, method_used=f"stop_dwell_{stop_dwell.mode}",
                        fallback_reason=None, anchor_sample_tokens=anchor_tokens, anchor_frame_indices=anchor_indices,
                        horizon_s=None, anchor_gap_s=dt_lr, approved=False, needs_review=adj_issue,
                    )
                )
            return props_sd, {"method_used": f"stop_dwell_{stop_dwell.mode}", "adj_sides": adj_sides}

        m_l_s, m_r_s = w_l * d, w_r * d
        prev_s = 0.0
        for gi in range(21):
            ug = gi / 20.0
            s_g = (ug * ug * ug - 2.0 * ug * ug + ug) * m_l_s + (-2.0 * ug * ug * ug + 3.0 * ug * ug) * d + (ug * ug * ug - ug * ug) * m_r_s
            if s_g < -1e-6 or s_g > d + 1e-6:
                return _fb_linear("chord_bounds_violation", True)
            if s_g < prev_s - 1e-6:
                return _fb_linear("non_monotonic_chord_progress", True)
            if s_g > prev_s:
                prev_s = s_g

        props_st: list[ProposalBox] = []
        for tq, u in zip(targets, target_us):
            if u == 0.0:
                px, py = lx, ly
                pz, psize, prot = interpolate_shared_attributes(left, right, 0.0)
            elif u == 1.0:
                px, py = rx, ry
                pz, psize, prot = interpolate_shared_attributes(left, right, 1.0)
            else:
                u2 = u * u
                u3 = u2 * u
                s_u = (u3 - 2.0 * u2 + u) * m_l_s + (-2.0 * u3 + 3.0 * u2) * d + (u3 - u2) * m_r_s
                px, py = lx + s_u * ex, ly + s_u * ey
                pz, psize, prot = _interp_z_s_r(u)
            props_st.append(
                ProposalBox(
                    scene_token=tq.scene_token, frame_index=tq.frame_index, sample_token=tq.sample_token,
                    timestamp_us=tq.timestamp_us, track_id=tq.track_id, center_xyz=(px, py, pz),
                    size_wlh=psize, rotation_wxyz=prot, branch="interpolation",
                    method_requested=method_requested, method_used="dynamic_hermite", fallback_reason=None,
                    anchor_sample_tokens=anchor_tokens, anchor_frame_indices=anchor_indices,
                    horizon_s=None, anchor_gap_s=dt_lr, approved=False, needs_review=adj_issue,
                )
            )
        return props_st, {"method_used": "dynamic_hermite", "adj_sides": adj_sides, "w_l": w_l, "w_r": w_r}

    # Curved clothoid integration
    def _eval_w_act(r: float) -> float:
        return stop_dwell.eval_canon_w(r) if stop_dwell is not None else _c07_eval_cubic_warp_deriv(r, w_l, w_r)

    phi_0 = -alpha_l_r
    abs_dy = abs(dyaw)
    sgn_dy = 1.0 if dyaw >= 0.0 else -1.0
    min_yaw_dt = 2.50 if adj_sides == 0 else 1.35
    long_gap_2a_guarded = adj_sides == 0 and dt_lr >= 9.5 and abs_dyaw_deg >= 70.0
    strict_yaw_cone = (
        not long_gap_2a_guarded
        and dt_lr >= min_yaw_dt
        and is_nominal_turn
        and alpha_l_r * dyaw > 0.0
        and alpha_r_r * dyaw > 0.0
        and min(abs(alpha_l_r), abs(alpha_r_r)) >= math.radians(1.2)
        and min(abs(alpha_l_c), abs(alpha_r_c)) >= 0.5 * math.radians(1.2)
    )
    if not strict_yaw_cone:
        c1_yaw, c2_yaw = 0.0, 0.0
    else:
        omega_lr = dyaw / dt_lr
        om_l = ((dt_lr * omega_pl + dt_pl * omega_lr) / (dt_pl + dt_lr)) if (omega_pl is not None and dt_pl is not None and omega_pl * omega_lr > 0.0) else (0.0 if omega_pl is not None else omega_lr)
        om_r = ((dt_nr * omega_lr + dt_lr * omega_nr) / (dt_nr + dt_lr)) if (omega_nr is not None and dt_nr is not None and omega_nr * omega_lr > 0.0) else (0.0 if omega_nr is not None else omega_lr)
        dw_l = sgn_dy * max(0.0, min(2.0 * abs_dy, sgn_dy * om_l * dt_lr))
        dw_r = sgn_dy * max(0.0, min(2.0 * abs_dy, sgn_dy * om_r * dt_lr))
        c2_yaw = max(-0.75 * abs_dy, min(0.75 * abs_dy, 0.70 * (0.5 * (dw_l + dw_r) - dyaw))) if (omega_pl is not None or omega_nr is not None) else 0.0
        c1_lim = max(0.0, min(0.85 * abs_dy, abs_dy + sgn_dy * c2_yaw))
        c1_est = max(-c1_lim, min(c1_lim, 3.0 * (alpha_l_r - alpha_r_r)))
        for _ in range(3):
            f_val = df_val = 0.0
            for xi, wi in zip(_GL_NODES_01, _GL_WEIGHTS_01):
                w_xi = _eval_w_act(xi)
                b1 = xi * (1.0 - xi)
                ph = phi_0 + dyaw * xi + c1_est * b1 + c2_yaw * b1 * (1.0 - 2.0 * xi)
                f_val += wi * w_xi * math.sin(ph)
                df_val += wi * w_xi * math.cos(ph) * b1
            if abs(df_val) > 1e-9:
                c1_est = max(-c1_lim, min(c1_lim, c1_est - f_val / df_val))
        c_omega = max(-c1_lim, min(c1_lim, 0.5 * (dw_l - dw_r)))
        c1_yaw = 0.75 * (0.70 * c1_est + 0.30 * c_omega) if (omega_pl is not None or omega_nr is not None) else 0.75 * c1_est

    def _eval_phi(r: float) -> float:
        b1 = r * (1.0 - r)
        return phi_0 + dyaw * r + c1_yaw * b1 + c2_yaw * b1 * (1.0 - 2.0 * r)

    ix_1 = iy_1 = 0.0
    for xi, wi in zip(_GL_NODES_01, _GL_WEIGHTS_01):
        w_xi = _eval_w_act(xi)
        ph = _eval_phi(xi)
        ix_1 += wi * w_xi * math.cos(ph)
        iy_1 += wi * w_xi * math.sin(ph)
    if ix_1 <= 0.1:
        return _fb_linear("chord_bounds_violation", True)

    scale_s = d_rear / ix_1
    nr_x, nr_y = -er_y, er_x
    nx_c, ny_c = -ey, ex

    def _eval_clothoid(u: float) -> tuple[float, float, float, float]:
        r = stop_dwell.eval_active_frac(u) if stop_dwell is not None else u
        if r <= 0.0:
            return lx, ly, yaw_l, 0.0
        if r >= 1.0:
            return rx, ry, yaw_r, 1.0
        ix_r = iy_r = 0.0
        for xi, wi in zip(_GL_NODES_01, _GL_WEIGHTS_01):
            tq_i = r * xi
            wt = r * wi * _eval_w_act(tq_i)
            ph = _eval_phi(tq_i)
            ix_r += wt * math.cos(ph)
            iy_r += wt * math.sin(ph)
        frac_x = ix_r / ix_1
        x_ch = d_rear * frac_x
        y_ch = scale_s * (iy_r - frac_x * iy_1)
        rear_ux = rl_x + x_ch * er_x + y_ch * nr_x
        rear_uy = rl_y + x_ch * er_y + y_ch * nr_y
        theta_r = chord_yaw_r + _eval_phi(r)
        return rear_ux + delta_r * math.cos(theta_r), rear_uy + delta_r * math.sin(theta_r), theta_r, r

    prev_proj = 0.0
    max_lat = 0.50 * d + 1e-6
    for gi in range(1, 20):
        gx, gy, _, _ = _eval_clothoid(gi / 20.0)
        rx_rel, ry_rel = gx - lx, gy - ly
        s_proj = rx_rel * ex + ry_rel * ey
        lat_off = rx_rel * nx_c + ry_rel * ny_c
        if s_proj < -1e-6 or s_proj > d + 1e-6:
            return _fb_linear("chord_bounds_violation", True)
        if s_proj < prev_proj - 1e-6:
            return _fb_linear("non_monotonic_chord_progress", True)
        if s_proj > prev_proj:
            prev_proj = s_proj
        if abs(lat_off) > max_lat:
            return _fb_linear("excessive_lateral_deviation", True)

    used_label = f"ackermann_clothoid_{stop_dwell.mode}" if stop_dwell is not None else "ackermann_clothoid"
    props_out: list[ProposalBox] = []
    for tq, u in zip(targets, target_us):
        if u == 0.0:
            px, py = lx, ly
            pz, psize, prot = interpolate_shared_attributes(left, right, 0.0)
        elif u == 1.0:
            px, py = rx, ry
            pz, psize, prot = interpolate_shared_attributes(left, right, 1.0)
        else:
            px, py, theta_u, r_act = _eval_clothoid(u)
            pz, psize, prot_slerp = interpolate_shared_attributes(left, right, r_act) if stop_dwell is not None else _interp_z_s_r(u)
            if strict_yaw_cone:
                dyaw_corr = wrap_angle_rad(theta_u - yaw_from_quat(prot_slerp))
                prot = quat_normalize(quat_mul(quat_from_yaw(dyaw_corr), prot_slerp))
            else:
                prot = prot_slerp
        props_out.append(
            ProposalBox(
                scene_token=tq.scene_token, frame_index=tq.frame_index, sample_token=tq.sample_token,
                timestamp_us=tq.timestamp_us, track_id=tq.track_id, center_xyz=(px, py, pz),
                size_wlh=psize, rotation_wxyz=prot, branch="interpolation",
                method_requested=method_requested, method_used=used_label, fallback_reason=None,
                anchor_sample_tokens=anchor_tokens, anchor_frame_indices=anchor_indices,
                horizon_s=None, anchor_gap_s=dt_lr, approved=False, needs_review=adj_issue,
            )
        )
    return props_out, {"method_used": used_label, "adj_sides": adj_sides, "w_l": w_l, "w_r": w_r, "c1_yaw_rad": c1_yaw, "c2_yaw_rad": c2_yaw}


# ---------------------------------------------------------------------------
# Class-Aware Public Prediction Entry Points
# ---------------------------------------------------------------------------


def _predict_linear_with_policy(
    left: AnchorBox,
    right: AnchorBox,
    queries: Sequence[TargetQuery],
    *,
    method_requested: str,
    method_used: str,
    fallback_reason: str | None,
    needs_review: bool,
    hold_stationary: bool = False,
    rigid_lock_size: bool = False,
) -> list[ProposalBox]:
    dt_us = right.timestamp_us - left.timestamp_us
    dt_lr = dt_us / _US_TO_S
    lx, ly, lz = float(left.center_xyz[0]), float(left.center_xyz[1]), float(left.center_xyz[2])
    rx, ry, rz = float(right.center_xyz[0]), float(right.center_xyz[1]), float(right.center_xyz[2])
    mid_c = (0.5 * (lx + rx), 0.5 * (ly + ry), 0.5 * (lz + rz))
    mid_s: Vec3 = (
        0.5 * (float(left.size_wlh[0]) + float(right.size_wlh[0])),
        0.5 * (float(left.size_wlh[1]) + float(right.size_wlh[1])),
        0.5 * (float(left.size_wlh[2]) + float(right.size_wlh[2])),
    )
    _, _, mid_rot = interpolate_shared_attributes(left, right, 0.5)
    anchor_tokens = (left.sample_token, right.sample_token)
    anchor_indices = (left.frame_index, right.frame_index)

    out: list[ProposalBox] = []
    for tq, u in zip(queries, _target_fractions(left, right, queries)):
        if u == 0.0:
            center = (lx, ly, lz)
            _, size_wlh, rot = interpolate_shared_attributes(left, right, 0.0)
        elif u == 1.0:
            center = (rx, ry, rz)
            _, size_wlh, rot = interpolate_shared_attributes(left, right, 1.0)
        elif hold_stationary:
            center = mid_c
            size_wlh = mid_s
            rot = mid_rot
        else:
            px, py = _eval_linear_xy((lx, ly), (rx, ry), u)
            pz, size_lin, rot = interpolate_shared_attributes(left, right, u)
            center = (px, py, pz)
            size_wlh = mid_s if rigid_lock_size else size_lin
        out.append(
            ProposalBox(
                scene_token=tq.scene_token,
                frame_index=tq.frame_index,
                sample_token=tq.sample_token,
                timestamp_us=tq.timestamp_us,
                track_id=tq.track_id,
                center_xyz=center,
                size_wlh=size_wlh,
                rotation_wxyz=rot,
                branch="interpolation",
                method_requested=method_requested,
                method_used=method_used,
                fallback_reason=fallback_reason,
                anchor_sample_tokens=anchor_tokens,
                anchor_frame_indices=anchor_indices,
                horizon_s=None,
                anchor_gap_s=dt_lr,
                approved=False,
                needs_review=needs_review,
            )
        )
    return out


def predict_segment_boxes_with_diagnostics(
    left_anchor: AnchorBox,
    right_anchor: AnchorBox,
    queries: Sequence[TargetQuery],
    *,
    curve_mode: str = DEFAULT_CURVE_MODE,
    category_name: str = "vehicle.car",
    left_adjacent: AnchorBox | None = None,
    right_adjacent: AnchorBox | None = None,
) -> tuple[list[ProposalBox], dict[str, Any]]:
    """Predict interior segment boxes with explicit per-class-family kinematics & diagnostics."""
    if curve_mode not in SUPPORTED_CURVE_MODES:
        raise ValueError(f"Unsupported curve_mode {curve_mode!r}; expected one of {SUPPORTED_CURVE_MODES}")
    _validate_segment_inputs(left_anchor, right_anchor, queries)

    family = classify_category_family(category_name)
    rigid = is_rigid_category(category_name)
    narrow_vru = is_narrow_vru_category(category_name)
    dt_lr = (right_anchor.timestamp_us - left_anchor.timestamp_us) / _US_TO_S
    d_xy = math.hypot(
        float(right_anchor.center_xyz[0]) - float(left_anchor.center_xyz[0]),
        float(right_anchor.center_xyz[1]) - float(left_anchor.center_xyz[1]),
    )
    dz = abs(float(right_anchor.center_xyz[2]) - float(left_anchor.center_xyz[2]))
    dyaw_deg = abs(
        math.degrees(
            wrap_angle_rad(yaw_from_quat(right_anchor.rotation_wxyz) - yaw_from_quat(left_anchor.rotation_wxyz))
        )
    )

    # 1. Stationary / static classes: stationary hold unless displacement > noise floor (never car priors)
    if family == "stationary":
        within_noise_floor = (d_xy <= 0.03 and dz <= 0.03 and dyaw_deg <= 1.5)
        if within_noise_floor:
            props = _predict_linear_with_policy(
                left_anchor,
                right_anchor,
                queries,
                method_requested=curve_mode,
                method_used="stationary_hold",
                fallback_reason=None,
                needs_review=False,
                hold_stationary=True,
                rigid_lock_size=True,
            )
            return props, {
                "class_family": family,
                "category_name": category_name,
                "rigid_size_lock": True,
                "car_prior_applied": False,
                "method_used": "stationary_hold",
                "d_xy_m": d_xy,
                "observability_warnings": [],
            }
        # Displaced above noise floor (e.g. pushed barrier / SLAM drift): safe linear + SLERP, never car clothoid
        props = _predict_linear_with_policy(
            left_anchor,
            right_anchor,
            queries,
            method_requested=curve_mode,
            method_used="stationary_linear",
            fallback_reason="stationary_displacement_above_noise_floor",
            needs_review=(d_xy > 0.25 or dyaw_deg > 10.0),
            hold_stationary=False,
            rigid_lock_size=True,
        )
        return props, {
            "class_family": family,
            "category_name": category_name,
            "rigid_size_lock": True,
            "car_prior_applied": False,
            "method_used": "stationary_linear",
            "d_xy_m": d_xy,
            "observability_warnings": ["stationary_object_displaced"] if d_xy > 0.25 else [],
        }

    # 2. Vulnerable Road Users (VRU): NEVER apply car turning-radius priors or car-trained C09 models!
    if family == "vru":
        if not rigid:
            # Pedestrians & animals: smooth linear/SLERP center & allow size interpolation
            fb = None if curve_mode == "linear" else "vru_nonrigid_no_car_prior"
            needs_rev = (dt_lr >= 2.0 and d_xy >= 1.0) or (dyaw_deg >= 25.0)
            props = _predict_linear_with_policy(
                left_anchor,
                right_anchor,
                queries,
                method_requested=curve_mode,
                method_used="vru_linear_slerp",
                fallback_reason=fb,
                needs_review=needs_rev,
                hold_stationary=False,
                rigid_lock_size=False,
            )
            return props, {
                "class_family": family,
                "category_name": category_name,
                "rigid_size_lock": False,
                "car_prior_applied": False,
                "method_used": "vru_linear_slerp",
                "observability_warnings": ["nonrigid_size_and_yaw_observability"],
            }
        # Rigid narrow-footprint two-wheelers (bicycle, motorcycle): rigid size lock + observability warning
        fb = None if curve_mode == "linear" else "vru_narrow_footprint_no_car_prior"
        obs_warn = ["narrow_footprint_yaw_observability"]
        needs_rev = (dyaw_deg >= 10.0) or (dt_lr >= 2.0 and d_xy >= 0.5)
        props = _predict_linear_with_policy(
            left_anchor,
            right_anchor,
            queries,
            method_requested=curve_mode,
            method_used="vru_narrow_rigid_linear",
            fallback_reason=fb,
            needs_review=needs_rev,
            hold_stationary=False,
            rigid_lock_size=True,
        )
        return props, {
            "class_family": family,
            "category_name": category_name,
            "rigid_size_lock": True,
            "car_prior_applied": False,
            "narrow_vru": narrow_vru,
            "method_used": "vru_narrow_rigid_linear",
            "observability_warnings": obs_warn,
        }

    # 3. Unknown / class-agnostic / custom categories: safe linear + SLERP with review flag
    if family != "road_vehicle":
        props = _predict_linear_with_policy(
            left_anchor,
            right_anchor,
            queries,
            method_requested=curve_mode,
            method_used="linear",
            fallback_reason="unsupported_category_linear_fallback",
            needs_review=True,
            hold_stationary=False,
            rigid_lock_size=False,
        )
        return props, {
            "class_family": family,
            "category_name": category_name,
            "rigid_size_lock": False,
            "car_prior_applied": False,
            "method_used": "linear",
            "observability_warnings": ["uncalibrated_category_family"],
        }

    # 4. Road vehicles (`car`, `truck`, `bus.*`, `trailer`, `construction`, `emergency.*`): rigid size lock
    #    Full support for auto / linear / dynamic / c09_2a / c09_ma / c07_ma
    if curve_mode == "auto":
        props = predict_interpolation(left_anchor, right_anchor, queries, method="hermite")
        diag = {"method_used": props[0].method_used if props else "linear", "neighbor_coupled": False}
    elif curve_mode == "linear":
        props = predict_interpolation(left_anchor, right_anchor, queries, method="linear")
        diag = {"method_used": "linear", "neighbor_coupled": False}
    elif curve_mode == "dynamic":
        props, diag = predict_ackermann_clothoid_window(
            left_anchor,
            right_anchor,
            queries,
            left_adjacent=left_adjacent,
            right_adjacent=right_adjacent,
            config=DEFAULT_DYNAMIC_CONFIG,
            method_requested="dynamic",
        )
        diag["neighbor_coupled"] = (left_adjacent is not None or right_adjacent is not None)
    elif curve_mode == "c09_2a":
        props, diag = _predict_c09_gbdt4d(
            left_anchor,
            right_anchor,
            queries,
            mode_key="c09_2a",
            left_adjacent=None,
            right_adjacent=None,
        )
        diag["neighbor_coupled"] = False
    elif curve_mode == "c09_ma":
        props, diag = _predict_c09_gbdt4d(
            left_anchor,
            right_anchor,
            queries,
            mode_key="c09_ma",
            left_adjacent=left_adjacent,
            right_adjacent=right_adjacent,
        )
        diag["neighbor_coupled"] = (left_adjacent is not None or right_adjacent is not None)
    elif curve_mode == "c07_ma":
        props, diag = _predict_c07_unified_kinematic_ma(
            left_anchor,
            right_anchor,
            queries,
            left_adjacent=left_adjacent,
            right_adjacent=right_adjacent,
            method_requested="c07_ma",
        )
        diag["neighbor_coupled"] = (left_adjacent is not None or right_adjacent is not None)
    else:
        raise ValueError(f"Unsupported curve_mode: {curve_mode!r}")

    diag.update(
        {
            "class_family": family,
            "category_name": category_name,
            "rigid_size_lock": True,
            "car_prior_applied": curve_mode != "linear",
            "observability_warnings": (
                ["non_car_road_vehicle_c09_ood_guarded"]
                if (curve_mode in ("c09_2a", "c09_ma") and category_name.strip().lower() not in ("vehicle.car", "car"))
                else []
            ),
        }
    )
    return props, diag


def predict_segment_boxes(
    left_anchor: AnchorBox,
    right_anchor: AnchorBox,
    queries: Sequence[TargetQuery],
    *,
    curve_mode: str = DEFAULT_CURVE_MODE,
    category_name: str = "vehicle.car",
    left_adjacent: AnchorBox | None = None,
    right_adjacent: AnchorBox | None = None,
) -> list[ProposalBox]:
    """Predict interior segment boxes for any supported curve mode and class family."""
    proposals, _diag = predict_segment_boxes_with_diagnostics(
        left_anchor,
        right_anchor,
        queries,
        curve_mode=curve_mode,
        category_name=category_name,
        left_adjacent=left_adjacent,
        right_adjacent=right_adjacent,
    )
    return proposals


# ---------------------------------------------------------------------------
# Pure-Stdlib Multi-Frame LiDAR Foreground Alignment & Decomposed Box Refinement
# ---------------------------------------------------------------------------


def _extract_frame_pose_and_pcd(frame_obj: Any, dataroot: Path) -> tuple[PoseTransform, PoseTransform, Path] | None:
    if frame_obj is None:
        return None
    if isinstance(frame_obj, Mapping):
        lfn = frame_obj.get("lidar_filename")
        if not lfn:
            return None
        cs_d = frame_obj.get("lidar_calib") or frame_obj.get("lidar_calibrated_sensor")
        ep_d = frame_obj.get("lidar_ego_pose")
        if cs_d is None or ep_d is None:
            return None
        cs = (
            cs_d
            if isinstance(cs_d, PoseTransform)
            else PoseTransform(
                translation_xyz=tuple(float(v) for v in cs_d["translation"]),  # type: ignore[arg-type]
                rotation_wxyz=tuple(float(v) for v in cs_d["rotation"]),  # type: ignore[arg-type]
            )
        )
        ep = (
            ep_d
            if isinstance(ep_d, PoseTransform)
            else PoseTransform(
                translation_xyz=tuple(float(v) for v in ep_d["translation"]),  # type: ignore[arg-type]
                rotation_wxyz=tuple(float(v) for v in ep_d["rotation"]),  # type: ignore[arg-type]
            )
        )
        return cs, ep, dataroot / str(lfn)

    lfn = getattr(frame_obj, "lidar_filename", None)
    cs = getattr(frame_obj, "lidar_calibrated_sensor", None) or getattr(frame_obj, "lidar_calib", None)
    ep = getattr(frame_obj, "lidar_ego_pose", None)
    if not lfn or cs is None or ep is None:
        return None
    return cs, ep, dataroot / str(lfn)


def _load_local_foreground_points_box_frame(
    box_center_g: Vec3,
    box_size_wlh: Vec3,
    box_rot_g: QuatWXYZ,
    cs: PoseTransform,
    ep: PoseTransform,
    pcd_path: Path,
    *,
    search_margin_xy: float = 1.25,
    search_margin_z: float = 0.45,
    ground_trim_m: float = 0.16,
    pcd_cache: dict[str, list[Vec3]] | None = None,
) -> tuple[list[Vec3], bool]:
    """Return foreground points transformed into box-local coordinates (fast LIDAR-frame prefilter)."""
    if not pcd_path.is_file():
        return [], False
    key = str(pcd_path)
    if pcd_cache is not None and key in pcd_cache:
        pts_lidar = pcd_cache[key]
    else:
        pts_lidar = read_pcd_bin_xyz(pcd_path, stride=1)
        if pcd_cache is not None:
            pcd_cache[key] = pts_lidar

    c_l, q_l = box_global_to_lidar(box_center_g, box_rot_g, cs, ep)
    w, l, h = float(box_size_wlh[0]), float(box_size_wlh[1]), float(box_size_wlh[2])
    r_xy = 0.5 * math.hypot(w, l) + search_margin_xy
    r_xy_sq = r_xy * r_xy
    half_h = 0.5 * h
    z_lo = c_l[2] - half_h + min(ground_trim_m, 0.25 * h)
    z_hi = c_l[2] + half_h + search_margin_z

    q_l_inv = quat_conj(quat_normalize(q_l))
    clx, cly, clz = c_l
    local_pts: list[Vec3] = []
    hx_lim = 0.5 * l + search_margin_xy
    hy_lim = 0.5 * w + search_margin_xy

    for px, py, pz in pts_lidar:
        if pz < z_lo or pz > z_hi:
            continue
        dx = px - clx
        dy = py - cly
        if dx * dx + dy * dy > r_xy_sq:
            continue
        lx, ly, lz = quat_rotate_vec(q_l_inv, (dx, dy, pz - clz))
        if abs(lx) <= hx_lim and abs(ly) <= hy_lim and lz >= -half_h + min(ground_trim_m, 0.25 * h):
            local_pts.append((lx, ly, lz))
    return local_pts, True


def _build_anchor_voxel_template(
    anchor: AnchorBox,
    frame_obj: Any,
    dataroot: Path,
    *,
    voxel_m: float = 0.22,
    pcd_cache: dict[str, list[Vec3]] | None = None,
) -> tuple[set[tuple[int, int]], int]:
    """Extract 2D box-local foreground voxel template from a confirmed human anchor."""
    info = _extract_frame_pose_and_pcd(frame_obj, dataroot)
    if info is None:
        return set(), 0
    cs, ep, pcd_path = info
    pts, ok = _load_local_foreground_points_box_frame(
        anchor.center_xyz,
        anchor.size_wlh,
        anchor.rotation_wxyz,
        cs,
        ep,
        pcd_path,
        search_margin_xy=0.12,
        search_margin_z=0.10,
        pcd_cache=pcd_cache,
    )
    if not ok or not pts:
        return set(), 0
    hw = 0.5 * float(anchor.size_wlh[0]) + 0.05
    hl = 0.5 * float(anchor.size_wlh[1]) + 0.05
    hh = 0.5 * float(anchor.size_wlh[2]) + 0.05
    voxels: set[tuple[int, int]] = set()
    inside = 0
    for lx, ly, lz in pts:
        if abs(lx) <= hl and abs(ly) <= hw and abs(lz) <= hh:
            inside += 1
            voxels.add((int(math.floor(lx / voxel_m)), int(math.floor(ly / voxel_m))))
    return voxels, inside


def _score_lidar_candidate(
    local_pts: Sequence[Vec3],
    size_wlh: Vec3,
    dx: float,
    dy: float,
    dz: float,
    dyaw: float,
    template_voxels: set[tuple[int, int]],
    *,
    voxel_m: float = 0.22,
    prior_xy_weight: float = 2.4,
    prior_z_weight: float = 4.0,
    prior_yaw_weight: float = 8.0,
) -> tuple[float, int, float]:
    """Score shifted/rotated box hypothesis against local foreground points and confirmed template.

    Returns ``(objective_score, inside_point_count, mean_shell_residual_m)``.
    """
    w, l, h = float(size_wlh[0]), float(size_wlh[1]), float(size_wlh[2])
    hl, hw, hh = 0.5 * l, 0.5 * w, 0.5 * h
    c = math.cos(-dyaw)
    s = math.sin(-dyaw)
    collar = 0.45

    inside_pts = 0
    occ_voxels: set[tuple[int, int]] = set()
    template_hits: set[tuple[int, int]] = set()
    shell_bonus = 0.0
    collar_pen = 0.0
    resid_sum = 0.0

    for px, py, pz in local_pts:
        tx = px - dx
        ty = py - dy
        tz = pz - dz
        rx = c * tx - s * ty
        ry = s * tx + c * ty
        ax = abs(rx)
        ay = abs(ry)
        az = abs(tz)
        if ax <= hl and ay <= hw and az <= hh:
            inside_pts += 1
            vx = int(math.floor(rx / voxel_m))
            vy = int(math.floor(ry / voxel_m))
            occ_voxels.add((vx, vy))
            if template_voxels and (vx, vy) in template_voxels:
                template_hits.add((vx, vy))
            # Distance to nearest vertical box wall (surface shell alignment)
            d_wall = min(hl - ax, hw - ay)
            if d_wall <= 0.22:
                shell_bonus += 1.0 - (d_wall / 0.22)
            resid_sum += d_wall
        elif ax <= hl + collar and ay <= hw + collar and az <= hh + 0.20:
            # Immediate exterior halo penalty prevents drifting over object edges or neighbor clutter
            out_d = max(ax - hl, ay - hw, 0.0)
            collar_pen += 1.0 - (out_d / collar)

    prior_pen = (
        prior_xy_weight * (dx * dx + dy * dy)
        + prior_z_weight * (dz * dz)
        + prior_yaw_weight * (dyaw * dyaw)
    )
    score = (
        1.8 * len(occ_voxels)
        + 2.4 * len(template_hits)
        + 0.25 * inside_pts
        + 0.35 * shell_bonus
        - 0.55 * collar_pen
        - prior_pen
    )
    mean_resid = (resid_sum / inside_pts) if inside_pts > 0 else 0.50
    return score, inside_pts, mean_resid


def refine_segment_with_lidar(
    anchor_left: AnchorBox,
    anchor_right: AnchorBox,
    draft_boxes: Sequence[ProposalBox],
    frames_by_idx: Mapping[int, Any],
    dataroot: str | Path,
    *,
    category_name: str = "vehicle.car",
    enable_size_check: bool = True,
    pcd_cache: dict[str, list[Vec3]] | None = None,
) -> dict[str, Any]:
    """Pure-stdlib multi-frame LiDAR foreground alignment decomposing center, orientation, and size.

    Builds a foreground template from confirmed anchors ``anchor_left`` and ``anchor_right``, then
    performs bounded coarse-to-fine coordinate search over ``(dx, dy, dz, dyaw)`` with conservative
    acceptance gating and a separate size check. Returns refined boxes plus decomposed ablations
    (``center_only_boxes``, ``orientation_only_boxes``, ``size_only_boxes``) and diagnostics.
    """
    root = Path(dataroot)
    family = classify_category_family(category_name)
    rigid = is_rigid_category(category_name)
    voxel_m = 0.22 if family == "road_vehicle" else 0.14
    min_pts = 8 if family == "road_vehicle" else 5

    # Build foreground voxel template from confirmed endpoints
    tpl_l, n_l = _build_anchor_voxel_template(
        anchor_left, frames_by_idx.get(anchor_left.frame_index), root, voxel_m=voxel_m, pcd_cache=pcd_cache
    )
    tpl_r, n_r = _build_anchor_voxel_template(
        anchor_right, frames_by_idx.get(anchor_right.frame_index), root, voxel_m=voxel_m, pcd_cache=pcd_cache
    )
    template_voxels = tpl_l | tpl_r
    template_pts_total = n_l + n_r

    d_seg = math.hypot(
        float(anchor_right.center_xyz[0]) - float(anchor_left.center_xyz[0]),
        float(anchor_right.center_xyz[1]) - float(anchor_left.center_xyz[1]),
    )
    is_stationary_seg = (family == "stationary") or (d_seg < 0.25)

    refined_boxes: list[ProposalBox] = []
    center_only_boxes: list[ProposalBox] = []
    orientation_only_boxes: list[ProposalBox] = []
    size_only_boxes: list[ProposalBox] = []
    diags: list[dict[str, Any]] = []

    n_refined = 0
    n_sensor_missing = 0

    for box in draft_boxes:
        f_info = _extract_frame_pose_and_pcd(frames_by_idx.get(box.frame_index), root)
        if f_info is None:
            n_sensor_missing += 1
            refined_boxes.append(box)
            center_only_boxes.append(box)
            orientation_only_boxes.append(box)
            size_only_boxes.append(box)
            diags.append(
                {
                    "frame_index": box.frame_index,
                    "delta_center_m": 0.0,
                    "delta_xyz_m": [0.0, 0.0, 0.0],
                    "delta_yaw_deg": 0.0,
                    "delta_size_m": [0.0, 0.0, 0.0],
                    "point_support": 0,
                    "template_points": template_pts_total,
                    "sensor_residual_m": None,
                    "accepted": False,
                    "abstain_reason": "missing_sensor_file",
                }
            )
            continue

        cs, ep, pcd_path = f_info
        local_pts, ok = _load_local_foreground_points_box_frame(
            box.center_xyz,
            box.size_wlh,
            box.rotation_wxyz,
            cs,
            ep,
            pcd_path,
            search_margin_xy=1.10 if family == "road_vehicle" else 0.70,
            search_margin_z=0.35,
            pcd_cache=pcd_cache,
        )
        if not ok:
            n_sensor_missing += 1
            refined_boxes.append(box)
            center_only_boxes.append(box)
            orientation_only_boxes.append(box)
            size_only_boxes.append(box)
            diags.append(
                {
                    "frame_index": box.frame_index,
                    "delta_center_m": 0.0,
                    "delta_xyz_m": [0.0, 0.0, 0.0],
                    "delta_yaw_deg": 0.0,
                    "delta_size_m": [0.0, 0.0, 0.0],
                    "point_support": 0,
                    "template_points": template_pts_total,
                    "sensor_residual_m": None,
                    "accepted": False,
                    "abstain_reason": "missing_sensor_file",
                }
            )
            continue

        base_score, base_pts, base_resid = _score_lidar_candidate(
            local_pts, box.size_wlh, 0.0, 0.0, 0.0, 0.0, template_voxels, voxel_m=voxel_m
        )

        # Conservative abstention on stationary segments or sparse LiDAR support
        if is_stationary_seg or len(local_pts) < min_pts:
            refined_boxes.append(box)
            center_only_boxes.append(box)
            orientation_only_boxes.append(box)
            size_only_boxes.append(box)
            diags.append(
                {
                    "frame_index": box.frame_index,
                    "delta_center_m": 0.0,
                    "delta_xyz_m": [0.0, 0.0, 0.0],
                    "delta_yaw_deg": 0.0,
                    "delta_size_m": [0.0, 0.0, 0.0],
                    "point_support": base_pts,
                    "template_points": template_pts_total,
                    "sensor_residual_m": round(base_resid, 6) if base_pts > 0 else None,
                    "accepted": False,
                    "abstain_reason": "stationary_segment" if is_stationary_seg else "sparse_point_support",
                }
            )
            continue

        # Bounded coarse-to-fine coordinate search over (dx, dy, dz, dyaw) in box-local frame
        best_dx, best_dy, best_dz, best_dyaw = 0.0, 0.0, 0.0, 0.0
        best_score = base_score
        best_pts = base_pts
        best_resid = base_resid

        max_xy = 0.65 if family == "road_vehicle" else 0.40
        max_z = 0.16
        max_yaw = math.radians(6.5) if family == "road_vehicle" else math.radians(8.0)

        # Stage 1: Coarse XY sweep
        xy_steps = (-0.54, -0.36, -0.18, 0.0, 0.18, 0.36, 0.54) if family == "road_vehicle" else (-0.32, -0.16, 0.0, 0.16, 0.32)
        for cand_dx in xy_steps:
            for cand_dy in xy_steps:
                sc, n_in, res = _score_lidar_candidate(
                    local_pts, box.size_wlh, cand_dx, cand_dy, 0.0, 0.0, template_voxels, voxel_m=voxel_m
                )
                if sc > best_score:
                    best_score, best_pts, best_resid = sc, n_in, res
                    best_dx, best_dy = cand_dx, cand_dy

        # Stage 2: Yaw + Z coordinate search around coarse XY (yaw strictly gated to turning/high-support)
        base_yaw_score = best_score
        seg_dyaw_deg = abs(
            math.degrees(
                wrap_angle_rad(
                    yaw_from_quat(anchor_right.rotation_wxyz) - yaw_from_quat(anchor_left.rotation_wxyz)
                )
            )
        )
        cand_best_yaw = 0.0
        cand_best_yaw_score = best_score
        cand_best_yaw_pts = best_pts
        cand_best_yaw_resid = best_resid
        if seg_dyaw_deg >= 8.0 and best_pts >= 20:
            for deg in (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0):
                cand_yaw = math.radians(deg)
                sc, n_in, res = _score_lidar_candidate(
                    local_pts, box.size_wlh, best_dx, best_dy, best_dz, cand_yaw, template_voxels, voxel_m=voxel_m
                )
                if sc > cand_best_yaw_score:
                    cand_best_yaw_score, cand_best_yaw_pts, cand_best_yaw_resid = sc, n_in, res
                    cand_best_yaw = cand_yaw
        # Require substantial pure-yaw evidence before overriding SLERP/clothoid heading
        if (cand_best_yaw_score - base_yaw_score) >= 3.2 and cand_best_yaw_pts >= best_pts + 2:
            best_score, best_pts, best_resid = cand_best_yaw_score, cand_best_yaw_pts, cand_best_yaw_resid
            best_dyaw = cand_best_yaw

        for cand_dz in (-0.12, -0.06, 0.0, 0.06, 0.12):
            sc, n_in, res = _score_lidar_candidate(
                local_pts, box.size_wlh, best_dx, best_dy, cand_dz, best_dyaw, template_voxels, voxel_m=voxel_m
            )
            if sc > best_score + 0.35:
                best_score, best_pts, best_resid = sc, n_in, res
                best_dz = cand_dz

        # Stage 3: Fine polish around best pose (XY+Z, plus yaw only if yaw gate opened)
        allow_fine_yaw = abs(best_dyaw) > 1e-6
        for step_xy, step_yaw in ((0.06, math.radians(1.0)), (0.03, math.radians(0.5))):
            improved = True
            while improved:
                improved = False
                moves = [
                    (step_xy, 0.0, 0.0, 0.0),
                    (-step_xy, 0.0, 0.0, 0.0),
                    (0.0, step_xy, 0.0, 0.0),
                    (0.0, -step_xy, 0.0, 0.0),
                    (0.0, 0.0, 0.03, 0.0),
                    (0.0, 0.0, -0.03, 0.0),
                ]
                if allow_fine_yaw:
                    moves.extend([(0.0, 0.0, 0.0, step_yaw), (0.0, 0.0, 0.0, -step_yaw)])
                for ddx, ddy, ddz, ddyaw in moves:
                    nx = max(-max_xy, min(max_xy, best_dx + ddx))
                    ny = max(-max_xy, min(max_xy, best_dy + ddy))
                    nz = max(-max_z, min(max_z, best_dz + ddz))
                    nyaw = max(-max_yaw, min(max_yaw, best_dyaw + ddyaw))
                    sc, n_in, res = _score_lidar_candidate(
                        local_pts, box.size_wlh, nx, ny, nz, nyaw, template_voxels, voxel_m=voxel_m
                    )
                    if sc > best_score + 1e-4:
                        best_score, best_pts, best_resid = sc, n_in, res
                        best_dx, best_dy, best_dz, best_dyaw = nx, ny, nz, nyaw
                        improved = True

        # Conservative abstention gate: do NOT perturb draft boxes that already capture the foreground cluster!
        dt_seg_s = (anchor_right.timestamp_us - anchor_left.timestamp_us) / _US_TO_S
        score_gain = best_score - base_score
        min_gain = 4.5 if dt_seg_s < 2.6 else 3.2
        min_new_pts = max(3, int(math.ceil(0.18 * base_pts)))
        pts_gained = best_pts - base_pts
        shift_xy = math.hypot(best_dx, best_dy)
        # Accept only when the shift recovers genuinely missed foreground points with clear objective gain
        accepted = (
            score_gain >= min_gain
            and best_pts >= min_pts
            and pts_gained >= min_new_pts
            and shift_xy >= 0.08
        )

        # Separate size check: measure observed foreground extent inside aligned box
        delta_size = [0.0, 0.0, 0.0]
        if enable_size_check and best_pts >= max(min_pts, 12):
            c_rot = math.cos(-best_dyaw if accepted else 0.0)
            s_rot = math.sin(-best_dyaw if accepted else 0.0)
            sdx_u = best_dx if accepted else 0.0
            sdy_u = best_dy if accepted else 0.0
            sdz_u = best_dz if accepted else 0.0
            w, l, h = box.size_wlh
            hl, hw, hh = 0.5 * l, 0.5 * w, 0.5 * h
            xs_in, ys_in, zs_in = [], [], []
            for px, py, pz in local_pts:
                rx = c_rot * (px - sdx_u) - s_rot * (py - sdy_u)
                ry = s_rot * (px - sdx_u) + c_rot * (py - sdy_u)
                rz = pz - sdz_u
                if abs(rx) <= hl + 0.12 and abs(ry) <= hw + 0.12 and abs(rz) <= hh + 0.10:
                    xs_in.append(rx)
                    ys_in.append(ry)
                    zs_in.append(rz)
            if len(xs_in) >= 12:
                obs_l = max(xs_in) - min(xs_in)
                obs_w = max(ys_in) - min(ys_in)
                obs_h = max(zs_in) - min(zs_in)
                # Rigid classes keep strict size lock on main refined output (only non-rigid VRU allows bounded nudge)
                if not rigid:
                    dw = max(-0.08, min(0.08, 0.25 * (obs_w - w))) if obs_w > 0.65 * w else 0.0
                    dl = max(-0.08, min(0.08, 0.25 * (obs_l - l))) if obs_l > 0.65 * l else 0.0
                    dh = max(-0.08, min(0.08, 0.25 * (obs_h - h))) if obs_h > 0.65 * h else 0.0
                    delta_size = [dw, dl, dh]
                else:
                    # Compute size-only ablation delta strictly for diagnostic decomposition (NOT applied to rigid refined box)
                    dw = max(-0.10, min(0.10, 0.30 * (obs_w - w))) if obs_w > 0.75 * w else 0.0
                    dl = max(-0.15, min(0.15, 0.30 * (obs_l - l))) if obs_l > 0.75 * l else 0.0
                    dh = max(-0.08, min(0.08, 0.30 * (obs_h - h))) if obs_h > 0.75 * h else 0.0
                    delta_size = [dw, dl, dh]

        rot_norm = quat_normalize(box.rotation_wxyz)
        yaw0 = yaw_from_quat(rot_norm)
        cy, sy = math.cos(yaw0), math.sin(yaw0)

        if accepted:
            n_refined += 1
            dx_g = cy * best_dx - sy * best_dy
            dy_g = sy * best_dx + cy * best_dy
            dz_g = best_dz
            new_center: Vec3 = (
                float(box.center_xyz[0]) + dx_g,
                float(box.center_xyz[1]) + dy_g,
                float(box.center_xyz[2]) + dz_g,
            )
            new_rot = quat_normalize(quat_mul(quat_from_yaw(best_dyaw), rot_norm)) if abs(best_dyaw) > 1e-9 else rot_norm
            new_size_refined: Vec3 = (
                (
                    max(0.2, float(box.size_wlh[0]) + delta_size[0]),
                    max(0.2, float(box.size_wlh[1]) + delta_size[1]),
                    max(0.2, float(box.size_wlh[2]) + delta_size[2]),
                )
                if (not rigid and enable_size_check)
                else box.size_wlh
            )
            new_size_only: Vec3 = (
                max(0.2, float(box.size_wlh[0]) + delta_size[0]),
                max(0.2, float(box.size_wlh[1]) + delta_size[1]),
                max(0.2, float(box.size_wlh[2]) + delta_size[2]),
            )

            refined_boxes.append(
                replace(
                    box,
                    center_xyz=new_center,
                    size_wlh=new_size_refined,
                    rotation_wxyz=new_rot,
                    method_used=f"{box.method_used}+lidar_refine",
                )
            )
            center_only_boxes.append(replace(box, center_xyz=new_center))
            orientation_only_boxes.append(replace(box, rotation_wxyz=new_rot))
            size_only_boxes.append(replace(box, size_wlh=new_size_only))
            applied_dsize = delta_size if (not rigid and enable_size_check) else [0.0, 0.0, 0.0]
            diags.append(
                {
                    "frame_index": box.frame_index,
                    "delta_center_m": round(math.sqrt(dx_g * dx_g + dy_g * dy_g + dz_g * dz_g), 6),
                    "delta_xyz_m": [round(dx_g, 6), round(dy_g, 6), round(dz_g, 6)],
                    "delta_yaw_deg": round(math.degrees(best_dyaw), 6),
                    "delta_size_m": [round(v, 6) for v in applied_dsize],
                    "size_check_diagnostic_m": [round(v, 6) for v in delta_size],
                    "point_support": best_pts,
                    "template_points": template_pts_total,
                    "sensor_residual_m": round(best_resid, 6),
                    "score_gain": round(score_gain, 6),
                    "accepted": True,
                    "abstain_reason": None,
                }
            )
        else:
            refined_boxes.append(box)
            center_only_boxes.append(box)
            orientation_only_boxes.append(box)
            new_size_only = (
                max(0.2, float(box.size_wlh[0]) + delta_size[0]),
                max(0.2, float(box.size_wlh[1]) + delta_size[1]),
                max(0.2, float(box.size_wlh[2]) + delta_size[2]),
            )
            size_only_boxes.append(replace(box, size_wlh=new_size_only))
            diags.append(
                {
                    "frame_index": box.frame_index,
                    "delta_center_m": 0.0,
                    "delta_xyz_m": [0.0, 0.0, 0.0],
                    "delta_yaw_deg": 0.0,
                    "delta_size_m": [0.0, 0.0, 0.0],
                    "size_check_diagnostic_m": [round(v, 6) for v in delta_size],
                    "point_support": base_pts,
                    "template_points": template_pts_total,
                    "sensor_residual_m": round(base_resid, 6) if base_pts > 0 else None,
                    "score_gain": round(score_gain, 6),
                    "accepted": False,
                    "abstain_reason": "insufficient_gain_or_support",
                }
            )

    n_b = max(1, len(diags))
    return {
        "refined_boxes": refined_boxes,
        "center_only_boxes": center_only_boxes,
        "orientation_only_boxes": orientation_only_boxes,
        "size_only_boxes": size_only_boxes,
        "per_box_diagnostics": diags,
        "summary": {
            "n_boxes": len(diags),
            "n_refined": n_refined,
            "n_sensor_missing": n_sensor_missing,
            "mean_delta_center_m": round(sum(d["delta_center_m"] for d in diags) / n_b, 6),
            "mean_delta_yaw_deg": round(sum(abs(d["delta_yaw_deg"]) for d in diags) / n_b, 6),
            "mean_delta_size_m": round(
                sum(sum(abs(v) for v in d["delta_size_m"]) / 3.0 for d in diags) / n_b, 6
            ),
            "mean_point_support": round(sum(d["point_support"] for d in diags) / n_b, 3),
            "template_point_count": template_pts_total,
        },
    }
