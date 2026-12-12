"""Production multi-anchor Ackermann clothoid + 3D TVD + Dubins U-turn interpolation for N1-02B.

100% pure Python 3.10+ stdlib + internal `n1_02b.contract` and `n1_02b.curve` imports only.
Zero third-party dependencies and zero imports from `research.*`.

Ported verbatim from the frozen primary multi-anchor equal-budget kinematic winner
(`ackermann_clothoid_tvd3d_ma`, `ParsimoniousMultiAnchorConfig(b1_weight=0.30)`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

from n1_02b.contract import (
    AnchorBox,
    InvalidSegmentError,
    ProposalBox,
    QuatWXYZ,
    TargetQuery,
    Vec3,
    quat_from_yaw,
    quat_mul,
    quat_normalize,
    validate_anchor_box,
    wrap_angle_rad,
    yaw_from_quat,
)
from n1_02b.curve import (
    _eval_linear_xy,
    _extract_heading_yaw,
    interpolate_shared_attributes,
)

_US_TO_S = 1_000_000.0
_EPS = 1e-12

# 16-point Gauss-Legendre quadrature nodes and weights on [0, 1]
_GL16_X_POS: tuple[float, ...] = (
    0.09501250983763744,
    0.2816035507792589,
    0.45801677765722737,
    0.6178762444026438,
    0.755404408355003,
    0.8656312023878318,
    0.9445750230732326,
    0.9894009349916499,
)
_GL16_W_POS: tuple[float, ...] = (
    0.1894506104550685,
    0.18260341504492358,
    0.16915651939500254,
    0.14959598881657673,
    0.12462897125553387,
    0.09515851168249278,
    0.062253523938647894,
    0.027152459411754095,
)
_GL_NODES_01: tuple[float, ...] = tuple(
    [0.5 * (1.0 - x) for x in reversed(_GL16_X_POS)] + [0.5 * (1.0 + x) for x in _GL16_X_POS]
)
_GL_WEIGHTS_01: tuple[float, ...] = tuple(
    [0.5 * w for w in reversed(_GL16_W_POS)] + [0.5 * w for w in _GL16_W_POS]
)


def _tvd_accel_limiter(a_left: float, a_right: float, mode: str) -> float:
    """Symmetric TVD slope limiter on endpoint accelerations (returns 0 on sign disagreement)."""
    if a_left * a_right <= 0.0:
        return 0.0
    sgn = 1.0 if a_left > 0.0 else -1.0
    al, ar = abs(a_left), abs(a_right)
    if mode == "minmod":
        return sgn * min(al, ar)
    if mode == "van_leer":
        return sgn * (2.0 * al * ar) / (al + ar)
    if mode == "mc":
        return sgn * min(2.0 * al, 2.0 * ar, 0.5 * (al + ar))
    return 0.5 * (a_left + a_right)


def _pchip_harmonic_speed(
    v_a: float,
    dt_a: float,
    v_b: float,
    dt_b: float,
) -> float:
    """Fritsch-Carlson (1980) non-uniform weighted harmonic mean speed (exact 0 at stops)."""
    if v_a <= 1e-6 or v_b <= 1e-6:
        return 0.0
    w1 = 2.0 * dt_b + dt_a
    w2 = dt_b + 2.0 * dt_a
    return (w1 + w2) / (w1 / v_a + w2 / v_b)


def _eval_monotone_time_warp(u: float, alpha_left: float, alpha_right: float) -> float:
    """Evaluate normalized monotone cubic Hermite time-warp tau(u) in [0, 1]."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    u2 = u * u
    u3 = u2 * u
    tau = (u3 - 2.0 * u2 + u) * alpha_left + (-2.0 * u3 + 3.0 * u2) + (u3 - u2) * alpha_right
    return max(0.0, min(1.0, tau))


def _clamp_short_gap_weights(
    w_l: float,
    w_r: float,
    d: float,
    dt_lr: float,
    short_gap_max_dt_s: float,
    max_short_lon_shift_m: float,
) -> tuple[float, float, bool]:
    """Bound worst-case longitudinal shift on short gaps to <= max_short_lon_shift_m."""
    if dt_lr > short_gap_max_dt_s or d <= 1e-9:
        return w_l, w_r, False
    # Worst-case |tau(u) - u| * d bound for cubic Hermite warp with endpoint slopes (w_l, w_r):
    # tau(u) - u = u(1-u) * [0.5*(w_l - w_r) + 0.5*(w_l + w_r - 2)*(1 - 2u)]
    # Exact peak bounds: 0.125*|w_l - w_r| + 0.096225*|w_l + w_r - 2|
    shift_est = (0.125 * abs(w_l - w_r) + 0.096225 * abs(w_l + w_r - 2.0)) * d
    if shift_est <= max_short_lon_shift_m or shift_est <= 1e-12:
        return w_l, w_r, False
    scale = max_short_lon_shift_m / shift_est
    return 1.0 + scale * (w_l - 1.0), 1.0 + scale * (w_r - 1.0), True


# =============================================================================
# Speed-Aware Dubins Line-Arc-Line U-Turn Solver (135 deg - 180 deg)
# =============================================================================


@dataclass(frozen=True)
class DubinsUTurnPlan:
    """Resolved geometric Line-Arc-Line U-turn plan with guaranteed l_in >= 0, l_out >= 0."""

    turn_sign: float  # +1.0 left, -1.0 right
    delta_rad: float  # positive total turn angle in [135 deg, 180 deg]
    radius_m: float
    l_in: float
    l_arc: float
    l_out: float
    total_len: float
    w_l: float
    w_r: float
    used_neighbor_speed: bool


def _assess_uturn_neighbor_speed(
    adj: AnchorBox | None,
    endpoint: AnchorBox,
    *,
    is_left: bool,
    dt_lr: float,
    h_endpoint: tuple[float, float],
    max_adj_gap_s: float,
    max_adj_gap_ratio: float,
    max_speed_mps: float,
) -> float | None:
    """Extract heading-aligned approach/departure speed for a U-turn window (ignoring chord cos)."""
    if adj is None:
        return None
    dt_us = (
        (endpoint.timestamp_us - adj.timestamp_us)
        if is_left
        else (adj.timestamp_us - endpoint.timestamp_us)
    )
    dt_adj = dt_us / _US_TO_S
    if dt_adj < 1e-3 or dt_adj > max_adj_gap_s or dt_adj > max_adj_gap_ratio * dt_lr:
        return None
    if is_left:
        dx_a = float(endpoint.center_xyz[0]) - float(adj.center_xyz[0])
        dy_a = float(endpoint.center_xyz[1]) - float(adj.center_xyz[1])
    else:
        dx_a = float(adj.center_xyz[0]) - float(endpoint.center_xyz[0])
        dy_a = float(adj.center_xyz[1]) - float(endpoint.center_xyz[1])
    d_adj = math.hypot(dx_a, dy_a)
    v_adj = d_adj / dt_adj
    if not math.isfinite(v_adj) or v_adj > max_speed_mps:
        return None
    if d_adj >= 0.25:
        cos_head = (dx_a * h_endpoint[0] + dy_a * h_endpoint[1]) / d_adj
        if cos_head <= 0.35:
            return None
    return v_adj


def try_plan_dubins_uturn(
    left: AnchorBox,
    right: AnchorBox,
    left_adjacent: AnchorBox | None,
    right_adjacent: AnchorBox | None,
    *,
    yaw_l: float,
    yaw_r: float,
    dt_lr: float,
    max_adj_gap_s: float = 18.0,
    max_adj_gap_ratio: float = 1.6,
    max_speed_mps: float = 40.0,
    min_turn_deg: float = 135.0,
    min_radius_m: float = 2.0,
    max_radius_m: float = 14.0,
    max_chord_m: float = 30.0,
    min_dt_s: float = 1.5,
    max_dt_s: float = 12.5,
    min_lat_ratio: float = 0.35,
    prior_lat_accel_mps2: float = 2.8,
) -> DubinsUTurnPlan | None:
    """Attempt to plan a Speed-Aware Line-Arc-Line Dubins U-turn.

    Guarantees:
    - `l_in >= 0.0` AND `l_out >= 0.0` ALWAYS (fixing negative exit leg when `s_along > 0`:
      `l_in = max(0.0, s_along, 0.5 * (L_est - pi * R + s_along))`, `l_out = l_in - s_along`).
    - Exact symmetry for left/right turns and continuous handling across `+/- pi`.
    - Zero activation on straight reversals or collinear 180-deg ambiguous pairs (`|s_lat|/d < 0.35`
      or `R < min_radius_m`).
    - Zero false positives on multi-corner wide tracks (`R > max_radius_m` or `dt_lr > max_dt_s`
      or `d > max_chord_m`).
    """
    if dt_lr < min_dt_s or dt_lr > max_dt_s:
        return None

    lx, ly = float(left.center_xyz[0]), float(left.center_xyz[1])
    rx, ry = float(right.center_xyz[0]), float(right.center_xyz[1])
    dx, dy = rx - lx, ry - ly
    d = math.hypot(dx, dy)
    if d < 2.5 or d > max_chord_m:
        return None

    dyaw = wrap_angle_rad(yaw_r - yaw_l)
    delta_rad = abs(dyaw)
    delta_deg = math.degrees(delta_rad)
    if delta_deg < min_turn_deg:
        return None

    hl = (math.cos(yaw_l), math.sin(yaw_l))
    hr = (math.cos(yaw_r), math.sin(yaw_r))
    # Left normal to entry heading h_l
    nl = (-hl[1], hl[0])

    # Chord expressed in entry heading frame (h_l, n_l)
    s_along = dx * hl[0] + dy * hl[1]
    s_lat = dx * nl[0] + dy * nl[1]

    # Guard against straight reversals and collinear 180-deg turn-direction ambiguity
    if abs(s_lat) < 2.0 * min_radius_m - 0.5:
        return None
    if abs(s_lat) / d < min_lat_ratio:
        return None

    # Disambiguate turn direction cleanly across +/- pi
    if delta_deg >= 175.0:
        turn_sign = 1.0 if s_lat >= 0.0 else -1.0
    else:
        turn_sign = 1.0 if dyaw >= 0.0 else -1.0
        if turn_sign * s_lat <= 0.0:
            return None

    s_lat_pos = turn_sign * s_lat

    # Optional speed measurement from heading-aligned adjacent anchors (multi-anchor equal budget)
    v_pl = _assess_uturn_neighbor_speed(
        left_adjacent,
        left,
        is_left=True,
        dt_lr=dt_lr,
        h_endpoint=hl,
        max_adj_gap_s=max_adj_gap_s,
        max_adj_gap_ratio=max_adj_gap_ratio,
        max_speed_mps=max_speed_mps,
    )
    v_nr = _assess_uturn_neighbor_speed(
        right_adjacent,
        right,
        is_left=False,
        dt_lr=dt_lr,
        h_endpoint=hr,
        max_adj_gap_s=max_adj_gap_s,
        max_adj_gap_ratio=max_adj_gap_ratio,
        max_speed_mps=max_speed_mps,
    )
    used_neighbor = (v_pl is not None) or (v_nr is not None)
    v_meas: float | None = None
    if v_pl is not None and v_nr is not None:
        v_meas = 0.5 * (v_pl + v_nr)
    elif v_pl is not None:
        v_meas = v_pl
    elif v_nr is not None:
        v_meas = v_nr

    sin_d = math.sin(delta_rad)
    cos_d = math.cos(delta_rad)

    if sin_d < 1e-3:
        # Exact 180-deg antiparallel Dubins L-C-L U-turn
        R = 0.5 * s_lat_pos
        if R < min_radius_m or R > max_radius_m:
            return None
        delta_use = math.pi
        if v_meas is not None:
            l_est = v_meas * dt_lr
        else:
            # Physics lateral-accel speed prior for comfort passenger-car U-turn
            v_prior = math.sqrt(prior_lat_accel_mps2 * R)
            l_est = v_prior * dt_lr

        # Critical non-negative leg invariant: l_in >= max(0, s_along) => l_out = l_in - s_along >= 0 ALWAYS
        l_in = max(0.0, s_along, 0.5 * (l_est - math.pi * R + s_along))
        l_out = max(0.0, l_in - s_along)
        l_arc = math.pi * R
        total_len = l_in + l_arc + l_out
    else:
        # Generalized non-180-deg (135 deg <= delta < 180 deg) exact Line-Arc-Line geometry
        # l_out(R) = (s_lat_pos - R*(1 - cos_d)) / sin_d
        # l_in(R)  = (s_along - s_lat_pos*cos_d/sin_d) - R*(1 - cos_d)/sin_d
        one_minus_cos = 1.0 - cos_d
        tan_half = one_minus_cos / sin_d
        r_out_lim = s_lat_pos / one_minus_cos
        r_in_lim = (s_along * sin_d - s_lat_pos * cos_d) / one_minus_cos
        r_max = min(r_out_lim, r_in_lim, max_radius_m)
        if r_max < min_radius_m:
            return None

        l_0 = (s_along * sin_d + s_lat_pos * one_minus_cos) / sin_d
        slope = 2.0 * tan_half - delta_rad  # strictly > 0 for delta in (0, pi)
        if slope <= 1e-9:
            return None

        if v_meas is not None:
            l_est = v_meas * dt_lr
            r_raw = (l_0 - l_est) / slope
            R = max(min_radius_m, min(r_max, r_raw))
        else:
            # Solve L(R) = sqrt(a_lat * R) * dt_lr monotonically on [min_radius_m, r_max]
            lo, hi = min_radius_m, r_max
            f_lo = (l_0 - slope * lo) - math.sqrt(prior_lat_accel_mps2 * lo) * dt_lr
            f_hi = (l_0 - slope * hi) - math.sqrt(prior_lat_accel_mps2 * hi) * dt_lr
            if f_hi >= 0.0:
                R = hi
            elif f_lo <= 0.0:
                R = lo
            else:
                for _ in range(24):
                    mid = 0.5 * (lo + hi)
                    f_mid = (l_0 - slope * mid) - math.sqrt(prior_lat_accel_mps2 * mid) * dt_lr
                    if f_mid > 0.0:
                        lo = mid
                    else:
                        hi = mid
                R = 0.5 * (lo + hi)

        delta_use = delta_rad
        l_out = max(0.0, (s_lat_pos - R * one_minus_cos) / sin_d)
        l_in = max(0.0, (s_along - s_lat_pos * (cos_d / sin_d)) - R * tan_half)
        l_arc = R * delta_use
        total_len = l_in + l_arc + l_out

    if total_len <= 1e-6:
        return None
    v_avg = total_len / dt_lr
    if v_avg > 18.0:
        return None

    # Optional smooth endpoint speed modulation if both neighbors agree cleanly
    w_l, w_r = 1.0, 1.0
    if v_pl is not None and v_nr is not None and v_avg > 0.5:
        w_l = max(0.3, min(1.8, v_pl / v_avg))
        w_r = max(0.3, min(1.8, v_nr / v_avg))
        if w_l + w_r > 2.8:
            sc = 2.8 / (w_l + w_r)
            w_l *= sc
            w_r *= sc

    return DubinsUTurnPlan(
        turn_sign=turn_sign,
        delta_rad=delta_use,
        radius_m=R,
        l_in=l_in,
        l_arc=l_arc,
        l_out=l_out,
        total_len=total_len,
        w_l=w_l,
        w_r=w_r,
        used_neighbor_speed=used_neighbor,
    )


def eval_dubins_uturn_xy_yaw(
    left_xy: tuple[float, float],
    yaw_l: float,
    plan: DubinsUTurnPlan,
    u: float,
) -> tuple[float, float, float]:
    """Evaluate (x, y, yaw_rad) along a resolved Dubins Line-Arc-Line U-turn plan."""
    tau = _eval_monotone_time_warp(u, plan.w_l, plan.w_r)
    s = tau * plan.total_len
    sgn = plan.turn_sign
    R = plan.radius_m

    if s <= plan.l_in:
        lx_loc = s
        ly_loc = 0.0
        phi = 0.0
    elif s <= plan.l_in + plan.l_arc:
        ang = (s - plan.l_in) / R
        lx_loc = plan.l_in + R * math.sin(ang)
        ly_loc = sgn * R * (1.0 - math.cos(ang))
        phi = sgn * ang
    else:
        s_out = s - (plan.l_in + plan.l_arc)
        d_rad = plan.delta_rad
        lx_loc = plan.l_in + R * math.sin(d_rad) + s_out * math.cos(d_rad)
        ly_loc = sgn * (R * (1.0 - math.cos(d_rad)) + s_out * math.sin(d_rad))
        phi = sgn * d_rad

    c0 = math.cos(yaw_l)
    s0 = math.sin(yaw_l)
    gx = left_xy[0] + lx_loc * c0 - ly_loc * s0
    gy = left_xy[1] + lx_loc * s0 + ly_loc * c0
    yaw_u = wrap_angle_rad(yaw_l + phi)
    return gx, gy, yaw_u


# =============================================================================
# Unified Ackermann Rear-Axle Clothoid + 3D TVD + Dubins U-Turn Engine
# =============================================================================


@dataclass(frozen=True)
class AckermannClothoidTVD3DConfig:
    """Unified H-B3 configuration supporting H2 (FROZEN_V2), M1 (PCHIP Hybrid),
    Parsimonious_Clean (~15 active fields), and component ablations.
    """

    # Core geometric gates (matching baseline n1_02b/curve.py)
    min_displacement_m: float = 0.25
    min_yaw_change_deg: float = 10.0
    min_heading_chord_cos: float = 0.0
    max_perp_deviation_ratio: float = 0.50
    grid_steps: int = 20
    monotonic_tol_m: float = 1e-6

    # Longitudinal speed modulation
    enable_speed_modulation: bool = True
    enable_straight_speed_hermite: bool = True
    min_straight_displacement_m: float = 1.0

    # Adjacent-anchor reliability gates
    min_adj_dt_s: float = 1e-3
    max_adj_gap_s: float = 18.0
    max_adj_gap_ratio: float = 1.6
    max_speed_mps: float = 40.0
    min_adj_chord_cos: float = 0.50
    min_adj_turn_chord_cos: float = 0.25
    min_adj_heading_cos: float = 0.0

    # Endpoint speed estimation, TVD/PCHIP & gap schedule
    tangent_blend_alpha: float = 1.0
    max_endpoint_speed_ratio: float = 2.0
    clamp_monotonic_pchip: bool = True
    straight_limiter: str = "van_leer"  # "van_leer", "minmod", "mc", "none"
    pchip_hybrid: bool = False  # If True, uses Fritsch-Carlson PCHIP harmonic mean on asymmetric/sign-change transitions
    b1_at_2s: float = 0.25
    b1_at_4s: float = 0.30
    b1_at_8s: float = 0.15
    long_2side_alpha_8s: float = 1.0
    max_accel_mps2: float = 6.0
    turn_speed_transition_deg: float = 18.0

    # Short-gap (1s) protection
    enable_short_gap_clamp: bool = True
    short_gap_max_dt_s: float = 1.30
    short_straight_alpha: float = 0.65
    max_short_lon_shift_m: float = 0.14
    min_clothoid_yaw_dt_s: float = 1.35
    short_turn_speed_alpha: float = 0.40

    # Phase 1 fixes & information-regime guards (adj_sides == 0 vs 1 vs 2)
    guard_2a_short_rear_axle: bool = True  # rear_axle_ratio = 0.0 when adj_sides == 0 and dt_lr <= 1.30 s
    min_clothoid_yaw_dt_2a_s: float = 2.50  # Require dt >= 2.50 s for unregularized 2-anchor clothoid yaw (adj_sides == 0)
    damp_one_sided_turn_speed: bool = True  # Scale turn-speed blend proportionally by 0.5 when adj_sides == 1
    guard_2a_long_gap: bool = True  # Guard clothoid c1 on extreme 2-anchor long gaps (SLID O20/O24)
    long_gap_2a_min_dt_s: float = 9.5
    long_gap_2a_min_dyaw_deg: float = 70.0
    clean_needs_review: bool = True  # Do NOT flag benign "stale" track-boundary remainder neighbors

    # 2-sided TVD vertical Z(u) curvature interpolation
    enable_tvd_z: bool = True
    z_tvd_mode: str = "minmod"
    z_tvd_gain: float = 1.0
    max_z_accel_mps2: float = 1.5
    max_z_speed_mps: float = 5.0

    # Ackermann rear-axle clothoid XY & coupled non-holonomic yaw
    enable_ackermann_clothoid: bool = True
    c_turn_gate: bool = True
    gentle_sagitta_m: float = 0.06
    rear_axle_ratio: float = 0.28
    yaw_mode: str = "cubic_clothoid"  # "slerp", "quad_clothoid", "cubic_clothoid"
    yaw_c1_gain: float = 0.75
    yaw_c2_gain: float = 0.70
    min_yaw_cone_deg: float = 1.2

    # Speed-Aware Dubins U-turn branch
    enable_dubins_uturn: bool = True


@dataclass(frozen=True)
class ParsimoniousMultiAnchorConfig:
    """16-exposed-knob configuration surface over the 54-field AckermannClothoidTVD3DConfig.

    The remaining 38 fields of `AckermannClothoidTVD3DConfig` are held at fixed internal
    physics/guard constants (`to_full_config()`). `b1_weight` sets `b1_at_2s = b1_at_4s = b1_weight`
    and caps the sparse-gap 1-sided weight at `b1_at_8s = min(b1_weight, 0.15)`.
    """

    # 1. Context & gap schedule (5 exposed knobs)
    max_adj_gap_s: float = 18.0
    max_adj_gap_ratio: float = 1.6
    b1_weight: float = 0.25  # sets b1_at_2s = b1_at_4s = b1_weight, caps b1_at_8s = min(b1_weight, 0.15)
    short_straight_alpha: float = 0.65
    max_short_lon_shift_m: float = 0.14

    # 2. Longitudinal & vertical TVD/PCHIP (4 params)
    pchip_hybrid: bool = False
    turn_speed_transition_deg: float = 18.0
    z_tvd_mode: str = "minmod"  # "minmod", "van_leer", "none"
    max_accel_mps2: float = 6.0

    # 3. Ackermann clothoid geometry & yaw (4 params)
    rear_axle_ratio: float = 0.28
    c_turn_gate: bool = True
    yaw_c1_gain: float = 0.75
    yaw_c2_gain: float = 0.70

    # 4. Degraded 2-anchor & U-turn safety guards (3 params) -> total 16 fields
    guard_2a_short_rear_axle: bool = True
    guard_2a_long_gap: bool = True
    enable_dubins_uturn: bool = True

    def to_full_config(self) -> AckermannClothoidTVD3DConfig:
        return AckermannClothoidTVD3DConfig(
            max_adj_gap_s=self.max_adj_gap_s,
            max_adj_gap_ratio=self.max_adj_gap_ratio,
            b1_at_2s=self.b1_weight,
            b1_at_4s=self.b1_weight,
            b1_at_8s=min(self.b1_weight, 0.15),
            short_straight_alpha=self.short_straight_alpha,
            max_short_lon_shift_m=self.max_short_lon_shift_m,
            pchip_hybrid=self.pchip_hybrid,
            turn_speed_transition_deg=self.turn_speed_transition_deg,
            enable_tvd_z=(self.z_tvd_mode != "none"),
            z_tvd_mode=self.z_tvd_mode,
            max_accel_mps2=self.max_accel_mps2,
            rear_axle_ratio=self.rear_axle_ratio,
            c_turn_gate=self.c_turn_gate,
            yaw_c1_gain=self.yaw_c1_gain,
            yaw_c2_gain=self.yaw_c2_gain,
            guard_2a_short_rear_axle=self.guard_2a_short_rear_axle,
            min_clothoid_yaw_dt_2a_s=2.50,
            damp_one_sided_turn_speed=True,
            guard_2a_long_gap=self.guard_2a_long_gap,
            enable_dubins_uturn=self.enable_dubins_uturn,
            clean_needs_review=True,
        )


DEFAULT_DYNAMIC_PARSIMONIOUS_CONFIG = ParsimoniousMultiAnchorConfig(b1_weight=0.30)
DEFAULT_DYNAMIC_CONFIG = DEFAULT_DYNAMIC_PARSIMONIOUS_CONFIG.to_full_config()


def _estimate_tvd_z_curvature(
    left: AnchorBox,
    right: AnchorBox,
    left_adj: AnchorBox | None,
    right_adj: AnchorBox | None,
    dt_lr: float,
    config: AckermannClothoidTVD3DConfig,
) -> float:
    """Compute 2-sided TVD vertical second derivative az_eff (0.0 if absent, stale, or non-convex)."""
    if (
        not config.enable_tvd_z
        or config.z_tvd_mode == "none"
        or left_adj is None
        or right_adj is None
    ):
        return 0.0

    dt_pl = (left.timestamp_us - left_adj.timestamp_us) / _US_TO_S
    dt_nr = (right_adj.timestamp_us - right.timestamp_us) / _US_TO_S
    if (
        dt_pl < config.min_adj_dt_s
        or dt_pl > config.max_adj_gap_s
        or dt_pl > config.max_adj_gap_ratio * dt_lr
    ):
        return 0.0
    if (
        dt_nr < config.min_adj_dt_s
        or dt_nr > config.max_adj_gap_s
        or dt_nr > config.max_adj_gap_ratio * dt_lr
    ):
        return 0.0

    z_l = float(left.center_xyz[2])
    z_r = float(right.center_xyz[2])
    vz_pl = (z_l - float(left_adj.center_xyz[2])) / dt_pl
    vz_lr = (z_r - z_l) / dt_lr
    vz_nr = (float(right_adj.center_xyz[2]) - z_r) / dt_nr
    if (
        abs(vz_pl) > config.max_z_speed_mps
        or abs(vz_lr) > config.max_z_speed_mps
        or abs(vz_nr) > config.max_z_speed_mps
    ):
        return 0.0

    az_l = (vz_lr - vz_pl) / (0.5 * (dt_pl + dt_lr))
    az_r = (vz_nr - vz_lr) / (0.5 * (dt_lr + dt_nr))
    if az_l * az_r <= 0.0:
        return 0.0

    az_raw = _tvd_accel_limiter(az_l, az_r, config.z_tvd_mode)
    return max(
        -config.max_z_accel_mps2,
        min(config.max_z_accel_mps2, config.z_tvd_gain * az_raw),
    )


def _smooth_b1_schedule(dt_lr: float, dt_adj: float, config: AckermannClothoidTVD3DConfig) -> float:
    """Smooth piecewise-linear 1-sided acceleration weight across keyframe gap budgets."""
    if config.enable_short_gap_clamp and dt_lr <= config.short_gap_max_dt_s:
        return 0.0
    if dt_adj > config.max_adj_gap_s:
        return 0.0
    if dt_lr <= 2.4:
        if config.enable_short_gap_clamp and dt_lr < 1.60:
            span = max(1e-3, 1.60 - config.short_gap_max_dt_s)
            return config.b1_at_2s * ((dt_lr - config.short_gap_max_dt_s) / span)
        return config.b1_at_2s
    if dt_lr <= 3.5:
        frac = (dt_lr - 2.4) / 1.1
        return (1.0 - frac) * config.b1_at_2s + frac * config.b1_at_4s
    if dt_lr <= 5.0:
        return config.b1_at_4s if dt_adj <= 5.5 else 0.5 * config.b1_at_4s
    if dt_lr <= 7.0:
        frac = (dt_lr - 5.0) / 2.0
        return (1.0 - frac) * config.b1_at_4s + frac * config.b1_at_8s
    return config.b1_at_8s


def _smooth_2side_alpha(dt_lr: float, config: AckermannClothoidTVD3DConfig) -> float:
    """Smooth 2-sided longitudinal acceleration scale across [1s, 2-5s, 8s+]."""
    if config.enable_short_gap_clamp:
        if dt_lr <= config.short_gap_max_dt_s:
            return config.short_straight_alpha
        if dt_lr < 1.65:
            span = max(1e-3, 1.65 - config.short_gap_max_dt_s)
            frac = (dt_lr - config.short_gap_max_dt_s) / span
            return (1.0 - frac) * config.short_straight_alpha + frac * 1.0
    if dt_lr <= 5.0:
        return 1.0
    if dt_lr < 7.5:
        frac = (dt_lr - 5.0) / 2.5
        return (1.0 - frac) * 1.0 + frac * config.long_2side_alpha_8s
    return config.long_2side_alpha_8s


def _assess_adjacent_anchor_ackermann(
    adj: AnchorBox | None,
    endpoint: AnchorBox,
    *,
    is_left: bool,
    dt_lr: float,
    e_chord: tuple[float, float],
    h_endpoint: tuple[float, float],
    rear_endpoint_xy: tuple[float, float],
    delta_r: float,
    use_curve: bool,
    is_nominal_turn: bool,
    yaw_endpoint: float,
    config: AckermannClothoidTVD3DConfig,
) -> tuple[str, float | None, float | None, float | None]:
    """Assess adjacent confirmed anchor and return (status, v_adj_mps, dt_adj_s, omega_adj_rad_s)."""
    if adj is None:
        return "absent", None, None, None

    dt_us = (
        (endpoint.timestamp_us - adj.timestamp_us)
        if is_left
        else (adj.timestamp_us - endpoint.timestamp_us)
    )
    dt_adj = dt_us / _US_TO_S
    if dt_adj < config.min_adj_dt_s:
        return "tiny_dt", None, None, None
    if dt_adj > config.max_adj_gap_s or dt_adj > config.max_adj_gap_ratio * dt_lr:
        return "stale", None, None, None

    if is_left:
        dx_a = float(endpoint.center_xyz[0]) - float(adj.center_xyz[0])
        dy_a = float(endpoint.center_xyz[1]) - float(adj.center_xyz[1])
    else:
        dx_a = float(adj.center_xyz[0]) - float(endpoint.center_xyz[0])
        dy_a = float(adj.center_xyz[1]) - float(endpoint.center_xyz[1])
    d_adj = math.hypot(dx_a, dy_a)
    v_raw = d_adj / dt_adj
    if not math.isfinite(v_raw) or v_raw > config.max_speed_mps:
        return "implausible_speed", None, None, None

    if d_adj >= config.min_displacement_m:
        ux = dx_a / d_adj
        uy = dy_a / d_adj
        min_cos = config.min_adj_turn_chord_cos if is_nominal_turn else config.min_adj_chord_cos
        cos_chord = ux * e_chord[0] + uy * e_chord[1]
        cos_head = ux * h_endpoint[0] + uy * h_endpoint[1]
        if cos_chord <= min_cos or cos_head <= config.min_adj_heading_cos:
            return "direction_mismatch", None, None, None

    yaw_adj = _extract_heading_yaw(adj.rotation_wxyz)
    omega_adj: float | None = None
    d_eff = d_adj
    if yaw_adj is not None:
        dyaw_a = (
            wrap_angle_rad(yaw_endpoint - yaw_adj)
            if is_left
            else wrap_angle_rad(yaw_adj - yaw_endpoint)
        )
        if abs(math.degrees(dyaw_a)) <= 135.0:
            omega_adj = dyaw_a / dt_adj
        if use_curve and delta_r > 0.0:
            ha_x = math.cos(yaw_adj)
            ha_y = math.sin(yaw_adj)
            ra_x = float(adj.center_xyz[0]) - delta_r * ha_x
            ra_y = float(adj.center_xyz[1]) - delta_r * ha_y
            d_eff = math.hypot(rear_endpoint_xy[0] - ra_x, rear_endpoint_xy[1] - ra_y)
        if use_curve and 0.01 < abs(dyaw_a) < 0.85 * math.pi:
            half_a = 0.5 * abs(dyaw_a)
            d_eff *= half_a / math.sin(half_a)

    return "reliable", d_eff / dt_adj, dt_adj, omega_adj


def predict_ackermann_clothoid_window(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
    *,
    left_adjacent: AnchorBox | None = None,
    right_adjacent: AnchorBox | None = None,
    config: AckermannClothoidTVD3DConfig = DEFAULT_DYNAMIC_CONFIG,
    method_requested: str = "ackermann_clothoid_tvd3d_ma",
    delta_a_override: float | None = None,
    force_curve_gate: bool | None = None,
) -> tuple[list[ProposalBox], dict[str, Any]]:
    """Core pure-stdlib H-B3 kinematic interpolation engine returning (proposals, diagnostics)."""
    validate_anchor_box(left)
    validate_anchor_box(right)

    dt_us = right.timestamp_us - left.timestamp_us
    if dt_us <= 0:
        raise InvalidSegmentError("invalid_anchor_timestamps", f"left={left.timestamp_us} right={right.timestamp_us}")
    dt_lr = dt_us / _US_TO_S
    lx, ly = float(left.center_xyz[0]), float(left.center_xyz[1])
    rx, ry = float(right.center_xyz[0]), float(right.center_xyz[1])
    dx, dy = rx - lx, ry - ly
    d = math.hypot(dx, dy)
    v_chord = d / dt_lr

    az_eff = _estimate_tvd_z_curvature(left, right, left_adjacent, right_adjacent, dt_lr, config)
    anchor_tokens = (left.sample_token, right.sample_token)
    anchor_indices = (left.frame_index, right.frame_index)

    def _interp_z_size_rot(u: float) -> tuple[float, Vec3, QuatWXYZ]:
        pz_lin, psize, prot = interpolate_shared_attributes(left, right, u)
        if 0.0 < u < 1.0 and az_eff != 0.0:
            pz = pz_lin - 0.5 * az_eff * (dt_lr * dt_lr) * u * (1.0 - u)
        else:
            pz = pz_lin
        return pz, psize, prot

    def _fallback_linear(
        reason: str,
        review: bool,
        *,
        is_turn: bool = False,
        adj_sides: int = 0,
        l_stat: str = "not_checked",
        r_stat: str = "not_checked",
        w_l: float = 1.0,
        w_r: float = 1.0,
    ) -> tuple[list[ProposalBox], dict[str, Any]]:
        out: list[ProposalBox] = []
        for tq in targets:
            u = (
                0.0
                if tq.timestamp_us == left.timestamp_us
                else (
                    1.0
                    if tq.timestamp_us == right.timestamp_us
                    else (tq.timestamp_us - left.timestamp_us) / dt_us
                )
            )
            px, py = _eval_linear_xy((lx, ly), (rx, ry), u)
            pz, psize, prot = _interp_z_size_rot(u)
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
        return out, {
            "method_used": "linear",
            "fallback_reason": reason,
            "needs_review": review,
            "is_turn": is_turn,
            "adj_sides": adj_sides,
            "l_stat": l_stat,
            "r_stat": r_stat,
            "w_l": w_l,
            "w_r": w_r,
            "az_eff": az_eff,
            "uturn_triggered": False,
        }

    if d <= 0.0 or d < config.min_displacement_m:
        return _fallback_linear("short_displacement", False)

    yaw_l = _extract_heading_yaw(left.rotation_wxyz)
    yaw_r = _extract_heading_yaw(right.rotation_wxyz)
    if yaw_l is None or yaw_r is None:
        return _fallback_linear("degenerate_heading", True)

    ex, ey = dx / d, dy / d
    hl = (math.cos(yaw_l), math.sin(yaw_l))
    hr = (math.cos(yaw_r), math.sin(yaw_r))
    dyaw = wrap_angle_rad(yaw_r - yaw_l)
    abs_dyaw_deg = abs(math.degrees(dyaw))
    is_nominal_turn = abs_dyaw_deg >= config.min_yaw_change_deg

    dot_l = hl[0] * ex + hl[1] * ey
    dot_r = hr[0] * ex + hr[1] * ey

    # Speed-Aware Dubins U-turn check when heading_chord_mismatch would otherwise fall back to linear
    if is_nominal_turn and (
        dot_l <= config.min_heading_chord_cos or dot_r <= config.min_heading_chord_cos
    ):
        if config.enable_dubins_uturn:
            uplan = try_plan_dubins_uturn(
                left,
                right,
                left_adjacent,
                right_adjacent,
                yaw_l=yaw_l,
                yaw_r=yaw_r,
                dt_lr=dt_lr,
                max_adj_gap_s=config.max_adj_gap_s,
                max_adj_gap_ratio=config.max_adj_gap_ratio,
                max_speed_mps=config.max_speed_mps,
            )
            if uplan is not None:
                props_u: list[ProposalBox] = []
                for tq in targets:
                    if tq.timestamp_us == left.timestamp_us:
                        px, py = lx, ly
                        pz, psize, prot = interpolate_shared_attributes(left, right, 0.0)
                    elif tq.timestamp_us == right.timestamp_us:
                        px, py = rx, ry
                        pz, psize, prot = interpolate_shared_attributes(left, right, 1.0)
                    else:
                        u = (tq.timestamp_us - left.timestamp_us) / dt_us
                        px, py, theta_u = eval_dubins_uturn_xy_yaw((lx, ly), yaw_l, uplan, u)
                        pz, psize, prot_slerp = _interp_z_size_rot(u)
                        dyaw_corr = wrap_angle_rad(theta_u - yaw_from_quat(prot_slerp))
                        prot = quat_normalize(quat_mul(quat_from_yaw(dyaw_corr), prot_slerp))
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
                return props_u, {
                    "method_used": "dubins_uturn",
                    "fallback_reason": None,
                    "needs_review": True,
                    "is_turn": True,
                    "uturn_triggered": True,
                    "uturn_plan": asdict(uplan),
                    "az_eff": az_eff,
                }
        return _fallback_linear("heading_chord_mismatch", True, is_turn=True)

    avg_len = 0.5 * (float(left.size_wlh[1]) + float(right.size_wlh[1]))
    use_ackermann = config.enable_ackermann_clothoid

    def _build_rear_geometry(d_r: float) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
        rlx = lx - d_r * hl[0]
        rly = ly - d_r * hl[1]
        rrx = rx - d_r * hr[0]
        rry = ry - d_r * hr[1]
        drx = rrx - rlx
        dry = rry - rly
        dr_norm = math.hypot(drx, dry)
        cy_c = math.atan2(dy, dx)
        al_c = wrap_angle_rad(cy_c - yaw_l)
        ar_c = wrap_angle_rad(yaw_r - cy_c)
        if dr_norm > 0.20:
            erx, ery = drx / dr_norm, dry / dr_norm
            cy_r = math.atan2(dry, drx)
            al_r = wrap_angle_rad(cy_r - yaw_l)
            ar_r = wrap_angle_rad(yaw_r - cy_r)
            dl_r = hl[0] * erx + hl[1] * ery
            dr_r = hr[0] * erx + hr[1] * ery
        else:
            erx, ery = ex, ey
            cy_r = cy_c
            al_r, ar_r = al_c, ar_c
            dl_r, dr_r = dot_l, dot_r
        return rlx, rly, rrx, rry, dr_norm, erx, ery, cy_r, al_r, ar_r, dl_r, dr_r

    chord_yaw_c = math.atan2(dy, dx)
    alpha_l_c = wrap_angle_rad(chord_yaw_c - yaw_l)
    alpha_r_c = wrap_angle_rad(yaw_r - chord_yaw_c)

    delta_r = config.rear_axle_ratio * avg_len if (use_ackermann and abs_dyaw_deg >= 2.0) else 0.0
    (
        rl_x, rl_y, rr_x, rr_y, d_rear, er_x, er_y,
        chord_yaw_r, alpha_l_r, alpha_r_r, dot_lr, dot_rr,
    ) = _build_rear_geometry(delta_r)

    sagitta_est = 0.5 * d * math.tan(0.25 * min(abs(dyaw), math.pi))
    c_convex_c = alpha_l_c * dyaw > 0.0 and alpha_r_c * dyaw > 0.0
    c_convex_r = alpha_l_r * dyaw > 0.0 and alpha_r_r * dyaw > 0.0
    c_convex = c_convex_c or c_convex_r

    is_gentle_c = (
        use_ackermann
        and not is_nominal_turn
        and sagitta_est >= config.gentle_sagitta_m
        and abs_dyaw_deg >= 2.0
        and c_convex
    )

    if is_nominal_turn or is_gentle_c:
        if (
            dot_l <= config.min_heading_chord_cos
            or dot_r <= config.min_heading_chord_cos
            or dot_lr <= config.min_heading_chord_cos
            or dot_rr <= config.min_heading_chord_cos
            or d_rear <= 0.20
        ):
            use_curve = False
        elif config.c_turn_gate and not c_convex:
            use_curve = False
        else:
            use_curve = True
    else:
        use_curve = False

    if force_curve_gate is not None:
        use_curve = bool(force_curve_gate) and (
            dot_l > config.min_heading_chord_cos
            and dot_r > config.min_heading_chord_cos
            and dot_lr > config.min_heading_chord_cos
            and dot_rr > config.min_heading_chord_cos
            and d_rear > 0.20
        )

    if not use_curve and (
        not config.enable_speed_modulation
        or not config.enable_straight_speed_hermite
        or d < config.min_straight_displacement_m
    ):
        return _fallback_linear("small_yaw_change", False, is_turn=is_nominal_turn)

    h_l_check = hl if use_curve else (ex, ey)
    h_r_check = hr if use_curve else (ex, ey)
    l_stat, v_pl, dt_pl, omega_pl = _assess_adjacent_anchor_ackermann(
        left_adjacent,
        left,
        is_left=True,
        dt_lr=dt_lr,
        e_chord=(ex, ey),
        h_endpoint=h_l_check,
        rear_endpoint_xy=(rl_x, rl_y),
        delta_r=delta_r,
        use_curve=use_curve,
        is_nominal_turn=is_nominal_turn,
        yaw_endpoint=yaw_l,
        config=config,
    )
    r_stat, v_nr, dt_nr, omega_nr = _assess_adjacent_anchor_ackermann(
        right_adjacent,
        right,
        is_left=False,
        dt_lr=dt_lr,
        e_chord=(ex, ey),
        h_endpoint=h_r_check,
        rear_endpoint_xy=(rr_x, rr_y),
        delta_r=delta_r,
        use_curve=use_curve,
        is_nominal_turn=is_nominal_turn,
        yaw_endpoint=yaw_r,
        config=config,
    )
    adj_sides = (1 if l_stat == "reliable" else 0) + (1 if r_stat == "reliable" else 0)

    # Critical Finding #5: Do NOT flag benign "stale" track-boundary remainder neighbors
    if config.clean_needs_review:
        adj_issue = any(
            st in ("tiny_dt", "implausible_speed", "direction_mismatch")
            for st in (l_stat, r_stat)
        )
    else:
        adj_issue = any(
            st in ("tiny_dt", "stale", "implausible_speed", "direction_mismatch")
            for st in (l_stat, r_stat)
        )

    # Critical Finding #2: Guard rear_axle_ratio = 0.0 when adj_sides == 0 and dt_lr <= 1.30 s
    # Eliminates the -6.90 pp turn_right failure on Chat 2's SLID O02 (2-anchor degraded mode).
    if (
        config.guard_2a_short_rear_axle
        and config.enable_short_gap_clamp
        and adj_sides == 0
        and dt_lr <= config.short_gap_max_dt_s
        and delta_r > 0.0
    ):
        delta_r = 0.0
        (
            rl_x, rl_y, rr_x, rr_y, d_rear, er_x, er_y,
            chord_yaw_r, alpha_l_r, alpha_r_r, dot_lr, dot_rr,
        ) = _build_rear_geometry(0.0)

    if adj_sides == 0 and not use_curve:
        reason_0 = "unreliable_adjacent_anchor" if adj_issue else "no_reliable_adjacent_anchor"
        return _fallback_linear(
            reason_0,
            adj_issue,
            is_turn=is_nominal_turn,
            adj_sides=0,
            l_stat=l_stat,
            r_stat=r_stat,
        )

    if use_curve:
        half_lr = 0.5 * min(abs(dyaw), math.pi - 1e-3)
        base_d = d_rear if use_ackermann else d
        v_base = (base_d / dt_lr) * (half_lr / math.sin(half_lr) if half_lr > 0.01 else 1.0)
    else:
        v_base = v_chord

    # Longitudinal speed weights (w_l, w_r)
    clamped = False

    def _compute_speed_weights() -> tuple[float, float, bool]:
        if not config.enable_speed_modulation or (v_pl is None and v_nr is None) or v_base <= 1e-12:
            return 1.0, 1.0, False

        if config.straight_limiter == "none":
            vl_est = ((dt_lr * v_pl + dt_pl * v_base) / (dt_pl + dt_lr)) if (v_pl is not None and dt_pl is not None) else v_base
            vr_est = ((dt_nr * v_base + dt_lr * v_nr) / (dt_nr + dt_lr)) if (v_nr is not None and dt_nr is not None) else v_base
            vl_b = v_base + config.tangent_blend_alpha * (vl_est - v_base)
            vr_b = v_base + config.tangent_blend_alpha * (vr_est - v_base)
            v_cap = config.max_endpoint_speed_ratio * v_base
            vl_b = max(0.0, min(v_cap, vl_b))
            vr_b = max(0.0, min(v_cap, vr_b))
            wl = vl_b / v_base
            wr = vr_b / v_base
            was_clamped = False
            if config.clamp_monotonic_pchip and wl + wr > 3.0:
                sc = 3.0 / (wl + wr)
                wl *= sc
                wr *= sc
                was_clamped = True
            return wl, wr, was_clamped

        a_l = ((v_base - v_pl) / (0.5 * (dt_pl + dt_lr))) if (v_pl is not None and dt_pl is not None) else None
        a_r = ((v_nr - v_base) / (0.5 * (dt_lr + dt_nr))) if (v_nr is not None and dt_nr is not None) else None

        # M1 PCHIP Hybrid: when 2-sided neighbors have sign disagreement or stop-and-go asymmetry,
        # use Fritsch-Carlson weighted harmonic mean instead of zeroing out TVD.
        if config.pchip_hybrid and a_l is not None and a_r is not None and a_l * a_r <= 0.0:
            vl_p = _pchip_harmonic_speed(v_pl, dt_pl, v_base, dt_lr)
            vr_p = _pchip_harmonic_speed(v_base, dt_lr, v_nr, dt_nr)
            alpha_2 = _smooth_2side_alpha(dt_lr, config) * config.tangent_blend_alpha
            wl = 1.0 + alpha_2 * (vl_p / v_base - 1.0)
            wr = 1.0 + alpha_2 * (vr_p / v_base - 1.0)
            wl = max(0.05, min(config.max_endpoint_speed_ratio, wl))
            wr = max(0.05, min(config.max_endpoint_speed_ratio, wr))
            was_clamped = False
            if config.clamp_monotonic_pchip and wl + wr > 3.0:
                sc = 3.0 / (wl + wr)
                wl *= sc
                wr *= sc
                was_clamped = True
            if config.enable_short_gap_clamp:
                wl, wr, c_s = _clamp_short_gap_weights(
                    wl, wr, d, dt_lr, config.short_gap_max_dt_s, config.max_short_lon_shift_m
                )
                was_clamped = was_clamped or c_s
            return wl, wr, was_clamped

        if a_l is not None and a_r is not None:
            a_lim = _tvd_accel_limiter(a_l, a_r, config.straight_limiter)
            a_eff = _smooth_2side_alpha(dt_lr, config) * a_lim
        elif a_l is not None and dt_pl is not None:
            a_eff = _smooth_b1_schedule(dt_lr, dt_pl, config) * a_l
        elif a_r is not None and dt_nr is not None:
            a_eff = _smooth_b1_schedule(dt_lr, dt_nr, config) * a_r
        else:
            a_eff = 0.0

        a_eff *= config.tangent_blend_alpha
        was_clamped = False
        if abs(a_eff) > config.max_accel_mps2:
            a_eff = math.copysign(config.max_accel_mps2, a_eff)
            was_clamped = True
        dv = 0.5 * a_eff * dt_lr
        if config.enable_short_gap_clamp and dt_lr <= config.short_gap_max_dt_s:
            max_dv_short = 4.0 * config.max_short_lon_shift_m / max(dt_lr, 1e-3)
            if abs(dv) > max_dv_short:
                dv = math.copysign(max_dv_short, dv)
                was_clamped = True
        max_dv = min(0.95 * v_base, (config.max_endpoint_speed_ratio - 1.0) * v_base)
        if abs(dv) > max_dv and max_dv >= 0.0:
            dv = math.copysign(max_dv, dv)
            was_clamped = True
        return (v_base - dv) / v_base, (v_base + dv) / v_base, was_clamped

    wl_tvd, wr_tvd, clamped_tvd = _compute_speed_weights()
    clamped = clamped_tvd

    if config.enable_speed_modulation and use_curve and abs_dyaw_deg > 10.0 and adj_sides > 0:
        span = max(1e-3, config.turn_speed_transition_deg - 10.0)
        gamma = min(1.0, max(0.0, (abs_dyaw_deg - 10.0) / span))
        if config.damp_one_sided_turn_speed and adj_sides == 1:
            gamma *= 0.5
        if config.enable_short_gap_clamp and dt_lr <= config.short_gap_max_dt_s:
            gamma *= config.short_turn_speed_alpha
        elif dt_lr >= 6.5:
            gamma *= config.long_2side_alpha_8s
        if config.pchip_hybrid:
            vl_c = _pchip_harmonic_speed(v_pl, dt_pl, v_base, dt_lr) if (v_pl is not None and dt_pl is not None) else v_base
            vr_c = _pchip_harmonic_speed(v_base, dt_lr, v_nr, dt_nr) if (v_nr is not None and dt_nr is not None) else v_base
        else:
            vl_c = ((dt_lr * v_pl + dt_pl * v_base) / (dt_pl + dt_lr)) if (v_pl is not None and dt_pl is not None) else v_base
            vr_c = ((dt_nr * v_base + dt_lr * v_nr) / (dt_nr + dt_lr)) if (v_nr is not None and dt_nr is not None) else v_base
        v_cap = config.max_endpoint_speed_ratio * v_base
        vl_c = max(0.05 * v_base, min(v_cap, v_base + config.tangent_blend_alpha * (vl_c - v_base)))
        vr_c = max(0.05 * v_base, min(v_cap, v_base + config.tangent_blend_alpha * (vr_c - v_base)))
        wl_c, wr_c = vl_c / v_base, vr_c / v_base
        if config.clamp_monotonic_pchip and wl_c + wr_c > 3.0:
            sc = 3.0 / (wl_c + wr_c)
            wl_c *= sc
            wr_c *= sc
            clamped = True
        w_l = (1.0 - gamma) * wl_tvd + gamma * wl_c
        w_r = (1.0 - gamma) * wr_tvd + gamma * wr_c
    else:
        w_l, w_r = wl_tvd, wr_tvd

    # Optional residual acceleration override
    if delta_a_override is not None and abs(delta_a_override) > 1e-12:
        w_l = max(0.05, min(config.max_endpoint_speed_ratio, w_l - delta_a_override))
        w_r = max(0.05, min(config.max_endpoint_speed_ratio, w_r + delta_a_override))
        if config.clamp_monotonic_pchip and w_l + w_r > 3.0:
            sc = 3.0 / (w_l + w_r)
            w_l *= sc
            w_r *= sc
        if config.enable_short_gap_clamp:
            w_l, w_r, _ = _clamp_short_gap_weights(
                w_l, w_r, d, dt_lr, config.short_gap_max_dt_s, config.max_short_lon_shift_m
            )

    # Branch 1: Straight / non-curved longitudinal interpolation along chord
    if not use_curve:
        m_l_s = w_l * d
        m_r_s = w_r * d
        tol = config.monotonic_tol_m
        prev_s = 0.0
        for gi in range(config.grid_steps + 1):
            ug = gi / config.grid_steps
            ug2 = ug * ug
            ug3 = ug2 * ug
            s_g = (ug3 - 2.0 * ug2 + ug) * m_l_s + (-2.0 * ug3 + 3.0 * ug2) * d + (ug3 - ug2) * m_r_s
            if s_g < -tol or s_g > d + tol:
                return _fallback_linear(
                    "chord_bounds_violation", True,
                    is_turn=is_nominal_turn, adj_sides=adj_sides, l_stat=l_stat, r_stat=r_stat, w_l=w_l, w_r=w_r,
                )
            if s_g < prev_s - tol:
                return _fallback_linear(
                    "non_monotonic_chord_progress", True,
                    is_turn=is_nominal_turn, adj_sides=adj_sides, l_stat=l_stat, r_stat=r_stat, w_l=w_l, w_r=w_r,
                )
            if s_g > prev_s:
                prev_s = s_g

        proposals_st: list[ProposalBox] = []
        for tq in targets:
            if tq.timestamp_us == left.timestamp_us:
                px, py = lx, ly
                pz, psize, prot = interpolate_shared_attributes(left, right, 0.0)
            elif tq.timestamp_us == right.timestamp_us:
                px, py = rx, ry
                pz, psize, prot = interpolate_shared_attributes(left, right, 1.0)
            else:
                u = (tq.timestamp_us - left.timestamp_us) / dt_us
                u2 = u * u
                u3 = u2 * u
                s_u = (u3 - 2.0 * u2 + u) * m_l_s + (-2.0 * u3 + 3.0 * u2) * d + (u3 - u2) * m_r_s
                px = lx + s_u * ex
                py = ly + s_u * ey
                pz, psize, prot = _interp_z_size_rot(u)
            proposals_st.append(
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
                    method_used="dynamic_hermite",
                    fallback_reason=None,
                    anchor_sample_tokens=anchor_tokens,
                    anchor_frame_indices=anchor_indices,
                    horizon_s=None,
                    anchor_gap_s=dt_lr,
                    approved=False,
                    needs_review=adj_issue,
                )
            )
        return proposals_st, {
            "method_used": "dynamic_hermite",
            "fallback_reason": None,
            "needs_review": adj_issue,
            "is_turn": is_nominal_turn,
            "adj_sides": adj_sides,
            "l_stat": l_stat,
            "r_stat": r_stat,
            "w_l": w_l,
            "w_r": w_r,
            "az_eff": az_eff,
            "uturn_triggered": False,
        }

    # Branch 2: Curved segment — Ackermann Rear-Axle Non-Holonomic Cubic Clothoid Integration
    def _eval_w(u: float) -> float:
        u2 = u * u
        return (3.0 * u2 - 4.0 * u + 1.0) * w_l + (-6.0 * u2 + 6.0 * u) + (3.0 * u2 - 2.0 * u) * w_r

    phi_0 = -alpha_l_r
    abs_dy = abs(dyaw)
    sgn_dy = 1.0 if dyaw >= 0.0 else -1.0
    min_cone_rad = math.radians(config.min_yaw_cone_deg)
    if config.enable_short_gap_clamp:
        min_yaw_dt = config.min_clothoid_yaw_dt_2a_s if adj_sides == 0 else config.min_clothoid_yaw_dt_s
    else:
        min_yaw_dt = 0.0

    # Long-gap extreme-turn 2-anchor guard (SLID O20/O24 on multi-corner tracks)
    long_gap_2a_guarded = (
        config.guard_2a_long_gap
        and adj_sides == 0
        and dt_lr >= config.long_gap_2a_min_dt_s
        and abs_dyaw_deg >= config.long_gap_2a_min_dyaw_deg
    )

    strict_yaw_cone = (
        use_ackermann
        and not long_gap_2a_guarded
        and dt_lr >= min_yaw_dt
        and is_nominal_turn
        and alpha_l_r * dyaw > 0.0
        and alpha_r_r * dyaw > 0.0
        and min(abs(alpha_l_r), abs(alpha_r_r)) >= min_cone_rad
        and min(abs(alpha_l_c), abs(alpha_r_c)) >= 0.5 * min_cone_rad
    )

    if config.yaw_mode == "slerp" or not strict_yaw_cone:
        c1_yaw = 0.0
        c2_yaw = 0.0
    else:
        omega_lr = dyaw / dt_lr
        if omega_pl is not None:
            om_l = (
                (dt_lr * omega_pl + dt_pl * omega_lr) / (dt_pl + dt_lr)
                if (dt_pl is not None and omega_pl * omega_lr > 0.0)
                else 0.0
            )
        else:
            om_l = omega_lr
        if omega_nr is not None:
            om_r = (
                (dt_nr * omega_lr + dt_lr * omega_nr) / (dt_nr + dt_lr)
                if (dt_nr is not None and omega_nr * omega_lr > 0.0)
                else 0.0
            )
        else:
            om_r = omega_lr

        dw_l = sgn_dy * max(0.0, min(2.0 * abs_dy, sgn_dy * om_l * dt_lr))
        dw_r = sgn_dy * max(0.0, min(2.0 * abs_dy, sgn_dy * om_r * dt_lr))

        if config.yaw_mode == "cubic_clothoid" and (omega_pl is not None or omega_nr is not None):
            c2_raw = 0.5 * (dw_l + dw_r) - dyaw
            c2_lim = 0.75 * abs_dy
            c2_yaw = max(-c2_lim, min(c2_lim, config.yaw_c2_gain * c2_raw))
        else:
            c2_yaw = 0.0

        c1_lim = max(0.0, min(0.85 * abs_dy, abs_dy + sgn_dy * c2_yaw))
        c1_est = max(-c1_lim, min(c1_lim, 3.0 * (alpha_l_r - alpha_r_r)))
        for _ in range(3):
            f_val = 0.0
            df_val = 0.0
            for xi, wi in zip(_GL_NODES_01, _GL_WEIGHTS_01):
                w_xi = _eval_w(xi)
                b1 = xi * (1.0 - xi)
                b2 = b1 * (1.0 - 2.0 * xi)
                ph = phi_0 + dyaw * xi + c1_est * b1 + c2_yaw * b2
                f_val += wi * w_xi * math.sin(ph)
                df_val += wi * w_xi * math.cos(ph) * b1
            if abs(df_val) > 1e-9:
                c1_est = max(-c1_lim, min(c1_lim, c1_est - f_val / df_val))

        c_omega = max(-c1_lim, min(c1_lim, 0.5 * (dw_l - dw_r)))
        if omega_pl is not None or omega_nr is not None:
            c1_yaw = config.yaw_c1_gain * (0.70 * c1_est + 0.30 * c_omega)
        else:
            c1_yaw = config.yaw_c1_gain * c1_est

    def _eval_phi(u: float) -> float:
        b1 = u * (1.0 - u)
        return phi_0 + dyaw * u + c1_yaw * b1 + c2_yaw * b1 * (1.0 - 2.0 * u)

    ix_1 = 0.0
    iy_1 = 0.0
    for xi, wi in zip(_GL_NODES_01, _GL_WEIGHTS_01):
        w_xi = _eval_w(xi)
        ph = _eval_phi(xi)
        ix_1 += wi * w_xi * math.cos(ph)
        iy_1 += wi * w_xi * math.sin(ph)

    if ix_1 <= 0.1:
        return _fallback_linear(
            "chord_bounds_violation", True,
            is_turn=is_nominal_turn, adj_sides=adj_sides, l_stat=l_stat, r_stat=r_stat, w_l=w_l, w_r=w_r,
        )

    scale_s = d_rear / ix_1
    nr_x, nr_y = -er_y, er_x
    nx_c, ny_c = -ey, ex

    def _eval_clothoid_center_xy_yaw(u: float) -> tuple[float, float, float]:
        ix_u = 0.0
        iy_u = 0.0
        for xi, wi in zip(_GL_NODES_01, _GL_WEIGHTS_01):
            tau = u * xi
            wt = u * wi * _eval_w(tau)
            ph = _eval_phi(tau)
            ix_u += wt * math.cos(ph)
            iy_u += wt * math.sin(ph)
        frac_x = ix_u / ix_1
        x_ch = d_rear * frac_x
        y_ch = scale_s * (iy_u - frac_x * iy_1)
        rear_ux = rl_x + x_ch * er_x + y_ch * nr_x
        rear_uy = rl_y + x_ch * er_y + y_ch * nr_y
        theta_u = chord_yaw_r + _eval_phi(u)
        cx = rear_ux + delta_r * math.cos(theta_u)
        cy = rear_uy + delta_r * math.sin(theta_u)
        return cx, cy, theta_u

    tol = config.monotonic_tol_m
    max_lat = config.max_perp_deviation_ratio * d + tol
    prev_proj = 0.0
    for gi in range(1, config.grid_steps):
        ug = gi / config.grid_steps
        gx, gy, _ = _eval_clothoid_center_xy_yaw(ug)
        rx_rel = gx - lx
        ry_rel = gy - ly
        s_proj = rx_rel * ex + ry_rel * ey
        lat_off = rx_rel * nx_c + ry_rel * ny_c
        if s_proj < -tol or s_proj > d + tol:
            return _fallback_linear(
                "chord_bounds_violation", True,
                is_turn=is_nominal_turn, adj_sides=adj_sides, l_stat=l_stat, r_stat=r_stat, w_l=w_l, w_r=w_r,
            )
        if s_proj < prev_proj - tol:
            return _fallback_linear(
                "non_monotonic_chord_progress", True,
                is_turn=is_nominal_turn, adj_sides=adj_sides, l_stat=l_stat, r_stat=r_stat, w_l=w_l, w_r=w_r,
            )
        if s_proj > prev_proj:
            prev_proj = s_proj
        if abs(lat_off) > max_lat:
            return _fallback_linear(
                "excessive_lateral_deviation", True,
                is_turn=is_nominal_turn, adj_sides=adj_sides, l_stat=l_stat, r_stat=r_stat, w_l=w_l, w_r=w_r,
            )

    used_label = "ackermann_clothoid"
    proposals_out: list[ProposalBox] = []
    for tq in targets:
        if tq.timestamp_us == left.timestamp_us:
            px, py = lx, ly
            pz, psize, prot = interpolate_shared_attributes(left, right, 0.0)
        elif tq.timestamp_us == right.timestamp_us:
            px, py = rx, ry
            pz, psize, prot = interpolate_shared_attributes(left, right, 1.0)
        else:
            u = (tq.timestamp_us - left.timestamp_us) / dt_us
            px, py, theta_u = _eval_clothoid_center_xy_yaw(u)
            pz, psize, prot_slerp = _interp_z_size_rot(u)
            if strict_yaw_cone and config.yaw_mode != "slerp":
                dyaw_corr = wrap_angle_rad(theta_u - yaw_from_quat(prot_slerp))
                prot = quat_normalize(quat_mul(quat_from_yaw(dyaw_corr), prot_slerp))
            else:
                prot = prot_slerp
        proposals_out.append(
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
                method_used=used_label,
                fallback_reason=None,
                anchor_sample_tokens=anchor_tokens,
                anchor_frame_indices=anchor_indices,
                horizon_s=None,
                anchor_gap_s=dt_lr,
                approved=False,
                needs_review=adj_issue,
            )
        )

    return proposals_out, {
        "method_used": used_label,
        "fallback_reason": None,
        "needs_review": adj_issue,
        "is_turn": is_nominal_turn,
        "adj_sides": adj_sides,
        "l_stat": l_stat,
        "r_stat": r_stat,
        "w_l": w_l,
        "w_r": w_r,
        "c1_yaw_rad": c1_yaw,
        "c2_yaw_rad": c2_yaw,
        "az_eff": az_eff,
        "pchip_clamped": clamped,
        "long_gap_2a_guarded": long_gap_2a_guarded,
        "uturn_triggered": False,
    }
