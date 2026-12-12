"""Linear and gated cubic Hermite XY interpolation for N1-02B."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from n1_02b.contract import (
    AnchorBox,
    InvalidSegmentError,
    ProposalBox,
    QuatWXYZ,
    TargetQuery,
    Vec3,
    quat_normalize,
    quat_rotate_vec,
    quat_slerp_shortest,
    validate_anchor_box,
    wrap_angle_rad,
)

_US_TO_S = 1_000_000.0
_MIN_HEADING_XY_NORM = 1e-6


@dataclass(frozen=True)
class HermiteConfig:
    """Pilot configuration for gated cubic Hermite XY interpolation."""

    tangent_scale_k: float = 1.0
    min_displacement_m: float = 0.25
    min_yaw_change_deg: float = 10.0
    min_heading_chord_cos: float = 0.0
    max_perp_deviation_ratio: float = 0.5
    grid_steps: int = 20
    monotonic_tol_m: float = 1e-6


def _is_finite_real(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_config(config: HermiteConfig) -> None:
    if not _is_finite_real(config.tangent_scale_k) or float(config.tangent_scale_k) < 0.0:
        raise InvalidSegmentError(
            "invalid_config",
            f"tangent_scale_k={config.tangent_scale_k!r}",
        )
    if not _is_finite_real(config.min_displacement_m) or float(config.min_displacement_m) < 0.0:
        raise InvalidSegmentError(
            "invalid_config",
            f"min_displacement_m={config.min_displacement_m!r}",
        )
    if not _is_finite_real(config.min_yaw_change_deg) or float(config.min_yaw_change_deg) < 0.0:
        raise InvalidSegmentError(
            "invalid_config",
            f"min_yaw_change_deg={config.min_yaw_change_deg!r}",
        )
    if not _is_finite_real(config.min_heading_chord_cos):
        raise InvalidSegmentError(
            "invalid_config",
            f"min_heading_chord_cos={config.min_heading_chord_cos!r}",
        )
    if (
        not _is_finite_real(config.max_perp_deviation_ratio)
        or float(config.max_perp_deviation_ratio) < 0.0
    ):
        raise InvalidSegmentError(
            "invalid_config",
            f"max_perp_deviation_ratio={config.max_perp_deviation_ratio!r}",
        )
    if isinstance(config.grid_steps, bool) or not isinstance(config.grid_steps, int) or config.grid_steps < 1:
        raise InvalidSegmentError(
            "invalid_config",
            f"grid_steps={config.grid_steps!r}",
        )
    if not _is_finite_real(config.monotonic_tol_m) or float(config.monotonic_tol_m) < 0.0:
        raise InvalidSegmentError(
            "invalid_config",
            f"monotonic_tol_m={config.monotonic_tol_m!r}",
        )


def _validate_inputs(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
    method: str,
    config: HermiteConfig,
) -> None:
    if method not in ("linear", "hermite"):
        raise InvalidSegmentError("unsupported_method", f"method={method!r}")
    _validate_config(config)

    validate_anchor_box(left)
    validate_anchor_box(right)

    if left.scene_token != right.scene_token:
        raise InvalidSegmentError(
            "mismatched_scene",
            f"left={left.scene_token!r} right={right.scene_token!r}",
        )
    if left.track_id != right.track_id:
        raise InvalidSegmentError(
            "mismatched_track_id",
            f"left={left.track_id!r} right={right.track_id!r}",
        )
    if right.timestamp_us == left.timestamp_us:
        raise InvalidSegmentError(
            "duplicate_anchor_timestamp",
            f"timestamp_us={left.timestamp_us}",
        )
    if right.timestamp_us < left.timestamp_us:
        raise InvalidSegmentError(
            "invalid_anchor_timestamps",
            f"left={left.timestamp_us} right={right.timestamp_us}",
        )

    for idx, target in enumerate(targets):
        if target.scene_token != left.scene_token:
            raise InvalidSegmentError(
                "mismatched_scene",
                f"expected={left.scene_token!r} got={target.scene_token!r} at target[{idx}]",
            )
        if target.track_id != left.track_id:
            raise InvalidSegmentError(
                "mismatched_track_id",
                f"expected={left.track_id!r} got={target.track_id!r} at target[{idx}]",
            )
        if isinstance(target.timestamp_us, bool) or not isinstance(target.timestamp_us, int):
            raise InvalidSegmentError(
                "invalid_target_timestamp",
                f"target[{idx}].timestamp_us={target.timestamp_us!r}",
            )
        if target.timestamp_us < left.timestamp_us or target.timestamp_us > right.timestamp_us:
            raise InvalidSegmentError(
                "target_outside_anchor_interval",
                f"target[{idx}].timestamp_us={target.timestamp_us} not in "
                f"[{left.timestamp_us}, {right.timestamp_us}]",
            )


def interpolate_shared_attributes(
    left: AnchorBox,
    right: AnchorBox,
    u: float,
) -> tuple[float, Vec3, QuatWXYZ]:
    """Interpolate Z, size_wlh, and shortest-path quaternion SLERP identically for linear & Hermite."""
    if not _is_finite_real(u):
        raise InvalidSegmentError("invalid_interpolation_fraction", f"u={u!r}")
    t = float(u)
    if t < 0.0 or t > 1.0:
        raise InvalidSegmentError("invalid_interpolation_fraction", f"u={t} not in [0, 1]")

    if t == 0.0:
        return (
            float(left.center_xyz[2]),
            (float(left.size_wlh[0]), float(left.size_wlh[1]), float(left.size_wlh[2])),
            quat_normalize(left.rotation_wxyz),
        )
    if t == 1.0:
        return (
            float(right.center_xyz[2]),
            (float(right.size_wlh[0]), float(right.size_wlh[1]), float(right.size_wlh[2])),
            quat_normalize(right.rotation_wxyz),
        )

    one_minus_t = 1.0 - t
    z = one_minus_t * float(left.center_xyz[2]) + t * float(right.center_xyz[2])
    size_wlh: Vec3 = (
        one_minus_t * float(left.size_wlh[0]) + t * float(right.size_wlh[0]),
        one_minus_t * float(left.size_wlh[1]) + t * float(right.size_wlh[1]),
        one_minus_t * float(left.size_wlh[2]) + t * float(right.size_wlh[2]),
    )
    rotation_wxyz = quat_slerp_shortest(left.rotation_wxyz, right.rotation_wxyz, t)
    return z, size_wlh, rotation_wxyz


def _eval_linear_xy(
    left_xy: tuple[float, float],
    right_xy: tuple[float, float],
    u: float,
) -> tuple[float, float]:
    if u == 0.0:
        return left_xy
    if u == 1.0:
        return right_xy
    one_minus_u = 1.0 - u
    return (
        one_minus_u * left_xy[0] + u * right_xy[0],
        one_minus_u * left_xy[1] + u * right_xy[1],
    )


def _eval_hermite_xy(
    left_xy: tuple[float, float],
    right_xy: tuple[float, float],
    m_left: tuple[float, float],
    m_right: tuple[float, float],
    u: float,
) -> tuple[float, float]:
    if u == 0.0:
        return left_xy
    if u == 1.0:
        return right_xy
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return (
        h00 * left_xy[0] + h10 * m_left[0] + h01 * right_xy[0] + h11 * m_right[0],
        h00 * left_xy[1] + h10 * m_left[1] + h01 * right_xy[1] + h11 * m_right[1],
    )


def _extract_heading_yaw(q_wxyz: QuatWXYZ) -> float | None:
    """Extract horizontal heading yaw (rad) from rotated +X, or None if XY projection is degenerate."""
    vx, vy, _ = quat_rotate_vec(q_wxyz, (1.0, 0.0, 0.0))
    if math.hypot(vx, vy) <= _MIN_HEADING_XY_NORM:
        return None
    return math.atan2(vy, vx)


def _quadratic_roots_in_unit_interval(a: float, b: float, c: float) -> list[float]:
    """Return real roots of a*u^2 + b*u + c = 0 strictly inside (0, 1)."""
    lin_tol = 1e-12 * max(abs(b), abs(c), 1e-12)
    if abs(a) <= lin_tol:
        if abs(b) > 1e-12 * max(abs(c), 1e-12):
            root = -c / b
            if 0.0 < root < 1.0:
                return [root]
        return []

    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return []
    if disc == 0.0:
        root = -b / (2.0 * a)
        return [root] if 0.0 < root < 1.0 else []

    sqrt_disc = math.sqrt(disc)
    q = -0.5 * (b + (sqrt_disc if b >= 0.0 else -sqrt_disc))
    roots: list[float] = []
    r1 = q / a
    if 0.0 < r1 < 1.0:
        roots.append(r1)
    r2 = (c / q) if q != 0.0 else (-b / a)
    if 0.0 < r2 < 1.0:
        roots.append(r2)
    return roots


def _check_hermite_gates(
    left: AnchorBox,
    right: AnchorBox,
    target_us: Sequence[float],
    config: HermiteConfig,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None, str | None, bool]:
    """Evaluate Hermite pre-gates and curve sanity gates for the entire anchor window.

    Returns (m_left, m_right, fallback_reason, needs_review).
    If fallback_reason is not None, the caller must fall back to linear for the entire window.
    """
    left_xy = (float(left.center_xyz[0]), float(left.center_xyz[1]))
    right_xy = (float(right.center_xyz[0]), float(right.center_xyz[1]))
    dx = right_xy[0] - left_xy[0]
    dy = right_xy[1] - left_xy[1]
    d = math.hypot(dx, dy)

    if d <= 0.0 or d < config.min_displacement_m:
        return None, None, "short_displacement", False

    yaw_left = _extract_heading_yaw(left.rotation_wxyz)
    yaw_right = _extract_heading_yaw(right.rotation_wxyz)
    if yaw_left is None or yaw_right is None:
        return None, None, "degenerate_heading", True

    dyaw = wrap_angle_rad(yaw_right - yaw_left)
    if abs(dyaw) < math.radians(config.min_yaw_change_deg):
        return None, None, "small_yaw_change", False

    ex = dx / d
    ey = dy / d
    hl_x = math.cos(yaw_left)
    hl_y = math.sin(yaw_left)
    hr_x = math.cos(yaw_right)
    hr_y = math.sin(yaw_right)

    dot_left = hl_x * ex + hl_y * ey
    dot_right = hr_x * ex + hr_y * ey
    if dot_left <= config.min_heading_chord_cos or dot_right <= config.min_heading_chord_cos:
        return None, None, "heading_chord_mismatch", True

    scale = config.tangent_scale_k * d
    # For a near-symmetric turn, use the circular cubic Bezier tangent
    # length 4R*tan(theta/4) converted to a multiple of the chord.
    # Preserve the original gates and custom tangent overrides.
    bisector_error = wrap_angle_rad(math.atan2(dy, dx) - yaw_left - dyaw / 2)
    if (config.tangent_scale_k == 1.0 and abs(bisector_error) <= math.radians(3)
            and math.radians(10) <= abs(dyaw) <= math.pi / 2 + 1e-8):
        scale /= math.cos(dyaw / 4) ** 2
    m_left = (scale * hl_x, scale * hl_y)
    m_right = (scale * hr_x, scale * hr_y)

    nx = -ey
    ny = ex
    c_left = scale * dot_left
    c_right = scale * dot_right
    l_left = m_left[0] * nx + m_left[1] * ny
    l_right = m_right[0] * nx + m_right[1] * ny

    # Sorted union of fixed grid [0, 1], requested target fractions, and analytical extrema
    # of chord projection s(u) and lateral deviation lat(u).
    grid_samples = {
        0.0 if i == 0 else (1.0 if i == config.grid_steps else i / config.grid_steps)
        for i in range(config.grid_steps + 1)
    }
    grid_samples.update(target_us)
    grid_samples.update(
        _quadratic_roots_in_unit_interval(
            3.0 * (c_left + c_right - 2.0 * d),
            2.0 * (3.0 * d - 2.0 * c_left - c_right),
            c_left,
        )
    )
    grid_samples.update(
        _quadratic_roots_in_unit_interval(
            3.0 * (l_left + l_right),
            -2.0 * (2.0 * l_left + l_right),
            l_left,
        )
    )
    u_samples = sorted(grid_samples)

    tol = config.monotonic_tol_m
    max_lat = config.max_perp_deviation_ratio * d + tol

    chord_projs: list[float] = []
    lat_offsets: list[float] = []
    for u in u_samples:
        hx, hy = _eval_hermite_xy(left_xy, right_xy, m_left, m_right, u)
        rx = hx - left_xy[0]
        ry = hy - left_xy[1]
        chord_projs.append(rx * ex + ry * ey)
        lat_offsets.append(rx * nx + ry * ny)

    for s in chord_projs:
        if s < -tol or s > d + tol:
            return None, None, "chord_bounds_violation", True

    max_chord_proj = chord_projs[0]
    for s in chord_projs[1:]:
        if s < max_chord_proj - tol:
            return None, None, "non_monotonic_chord_progress", True
        if s > max_chord_proj:
            max_chord_proj = s

    for lat in lat_offsets:
        if abs(lat) > max_lat:
            return None, None, "excessive_lateral_deviation", True

    return m_left, m_right, None, False


def predict_interpolation(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
    method: str = "hermite",
    config: HermiteConfig = HermiteConfig(),
) -> list[ProposalBox]:
    """Interpolate target frames strictly within [left.timestamp_us, right.timestamp_us].

    Both `linear` and `hermite` share identical Z, size_wlh, and shortest-path quaternion SLERP.
    When `method="hermite"` triggers any pre-gate or curve sanity violation, the ENTIRE window
    falls back consistently to `linear` with explicit `fallback_reason`.
    """
    _validate_inputs(left, right, targets, method, config)

    dt_us = right.timestamp_us - left.timestamp_us
    anchor_gap_s = dt_us / _US_TO_S
    anchor_sample_tokens = (left.sample_token, right.sample_token)
    anchor_frame_indices = (left.frame_index, right.frame_index)

    left_xy = (float(left.center_xyz[0]), float(left.center_xyz[1]))
    right_xy = (float(right.center_xyz[0]), float(right.center_xyz[1]))

    target_us: list[float] = []
    for target in targets:
        if target.timestamp_us == left.timestamp_us:
            target_us.append(0.0)
        elif target.timestamp_us == right.timestamp_us:
            target_us.append(1.0)
        else:
            target_us.append((target.timestamp_us - left.timestamp_us) / dt_us)

    method_used = "linear"
    fallback_reason: str | None = None
    needs_review = False
    m_left: tuple[float, float] | None = None
    m_right: tuple[float, float] | None = None

    if method == "hermite":
        m_left, m_right, fallback_reason, needs_review = _check_hermite_gates(
            left,
            right,
            target_us,
            config,
        )
        if fallback_reason is None:
            method_used = "hermite"

    proposals: list[ProposalBox] = []
    for target, u in zip(targets, target_us):
        if method_used == "hermite":
            assert m_left is not None and m_right is not None
            pred_x, pred_y = _eval_hermite_xy(left_xy, right_xy, m_left, m_right, u)
        else:
            pred_x, pred_y = _eval_linear_xy(left_xy, right_xy, u)

        pred_z, pred_size_wlh, pred_rot_wxyz = interpolate_shared_attributes(left, right, u)
        proposals.append(
            ProposalBox(
                scene_token=target.scene_token,
                frame_index=target.frame_index,
                sample_token=target.sample_token,
                timestamp_us=target.timestamp_us,
                track_id=target.track_id,
                center_xyz=(pred_x, pred_y, pred_z),
                size_wlh=pred_size_wlh,
                rotation_wxyz=pred_rot_wxyz,
                branch="interpolation",
                method_requested=method,
                method_used=method_used,
                fallback_reason=fallback_reason,
                anchor_sample_tokens=anchor_sample_tokens,
                anchor_frame_indices=anchor_frame_indices,
                horizon_s=None,
                anchor_gap_s=anchor_gap_s,
                approved=False,
                needs_review=needs_review,
            )
        )
    return proposals


def interpolate_linear(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
) -> list[ProposalBox]:
    """Convenience wrapper for linear XY + shared Z/size/SLERP interpolation."""
    return predict_interpolation(left, right, targets, method="linear")


def interpolate_hermite(
    left: AnchorBox,
    right: AnchorBox,
    targets: Sequence[TargetQuery],
    config: HermiteConfig = HermiteConfig(),
) -> list[ProposalBox]:
    """Convenience wrapper for gated cubic Hermite XY + shared Z/size/SLERP interpolation."""
    return predict_interpolation(left, right, targets, method="hermite", config=config)
