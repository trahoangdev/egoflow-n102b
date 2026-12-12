"""Shared data contracts, validation, quaternion math, and coordinate transforms for N1-02B."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


Vec3 = tuple[float, float, float]
QuatWXYZ = tuple[float, float, float, float]
ProposalKey = tuple[str, int, str]


class InvalidSegmentError(ValueError):
    """Raised when anchor/target inputs violate geometric or temporal invariants."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else f"{reason}: invalid input")


@dataclass(frozen=True)
class AnchorBox:
    """User-confirmed 3D bounding box at a canonical keyframe in nuScenes Global frame."""

    scene_token: str
    frame_index: int
    sample_token: str
    timestamp_us: int
    track_id: str
    center_xyz: Vec3
    size_wlh: Vec3
    rotation_wxyz: QuatWXYZ
    confirmed: bool = True


@dataclass(frozen=True)
class TargetQuery:
    """Target frame descriptor passed to predictors without any ground-truth annotation fields."""

    scene_token: str
    frame_index: int
    sample_token: str
    timestamp_us: int
    track_id: str


@dataclass(frozen=True)
class ProposalBox:
    """Draft 3D bounding box predicted in nuScenes Global frame with provenance metadata."""

    scene_token: str
    frame_index: int
    sample_token: str
    timestamp_us: int
    track_id: str
    center_xyz: Vec3
    size_wlh: Vec3
    rotation_wxyz: QuatWXYZ
    branch: str
    method_requested: str
    method_used: str
    fallback_reason: str | None
    anchor_sample_tokens: tuple[str, ...]
    anchor_frame_indices: tuple[int, ...]
    horizon_s: float | None = None
    anchor_gap_s: float | None = None
    approved: bool = False
    needs_review: bool = False


@dataclass(frozen=True)
class PoseTransform:
    """Rigid 3D transform defined by translation [x, y, z] and unit quaternion (w, x, y, z)."""

    translation_xyz: Vec3
    rotation_wxyz: QuatWXYZ


def _is_finite_real(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_anchor_box(box: AnchorBox) -> None:
    """Validate that an anchor box is confirmed, finite, positively sized, and validly oriented."""
    if not box.confirmed:
        raise InvalidSegmentError(
            "unconfirmed_anchor",
            f"track={box.track_id} frame={box.frame_index}",
        )
    if isinstance(box.timestamp_us, bool) or not isinstance(box.timestamp_us, int):
        raise InvalidSegmentError(
            "invalid_timestamp",
            f"track={box.track_id} timestamp_us={box.timestamp_us!r}",
        )
    if len(box.center_xyz) != 3 or not all(_is_finite_real(v) for v in box.center_xyz):
        raise InvalidSegmentError(
            "non_finite_coordinate",
            f"track={box.track_id} center_xyz={box.center_xyz!r}",
        )
    if len(box.size_wlh) != 3 or not all(_is_finite_real(v) for v in box.size_wlh):
        raise InvalidSegmentError(
            "non_finite_size",
            f"track={box.track_id} size_wlh={box.size_wlh!r}",
        )
    if any(float(v) <= 0.0 for v in box.size_wlh):
        raise InvalidSegmentError(
            "non_positive_size",
            f"track={box.track_id} size_wlh={box.size_wlh!r}",
        )
    if len(box.rotation_wxyz) != 4 or not all(_is_finite_real(v) for v in box.rotation_wxyz):
        raise InvalidSegmentError(
            "non_finite_quaternion",
            f"track={box.track_id} rotation_wxyz={box.rotation_wxyz!r}",
        )
    norm_sq = sum(float(v) * float(v) for v in box.rotation_wxyz)
    if norm_sq <= 1e-24:
        raise InvalidSegmentError(
            "zero_norm_quaternion",
            f"track={box.track_id} rotation_wxyz={box.rotation_wxyz!r}",
        )


def quat_normalize(q_wxyz: Sequence[float]) -> QuatWXYZ:
    """Return unit quaternion in (w, x, y, z) order."""
    if len(q_wxyz) != 4 or not all(_is_finite_real(v) for v in q_wxyz):
        raise InvalidSegmentError("non_finite_quaternion", f"q={q_wxyz!r}")
    w, x, y, z = (float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]))
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        raise InvalidSegmentError("zero_norm_quaternion", f"q={q_wxyz!r}")
    inv = 1.0 / norm
    return (w * inv, x * inv, y * inv, z * inv)


def quat_mul(q1_wxyz: Sequence[float], q2_wxyz: Sequence[float]) -> QuatWXYZ:
    """Hamilton product of two (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = (float(q1_wxyz[0]), float(q1_wxyz[1]), float(q1_wxyz[2]), float(q1_wxyz[3]))
    w2, x2, y2, z2 = (float(q2_wxyz[0]), float(q2_wxyz[1]), float(q2_wxyz[2]), float(q2_wxyz[3]))
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def quat_conj(q_wxyz: Sequence[float]) -> QuatWXYZ:
    """Quaternion conjugate (inverse for unit quaternions) in (w, x, y, z) order."""
    return (float(q_wxyz[0]), -float(q_wxyz[1]), -float(q_wxyz[2]), -float(q_wxyz[3]))


def quat_rotate_vec(q_wxyz: Sequence[float], v_xyz: Sequence[float]) -> Vec3:
    """Rotate a 3D vector by a (w, x, y, z) quaternion."""
    w, qx, qy, qz = quat_normalize(q_wxyz)
    vx, vy, vz = float(v_xyz[0]), float(v_xyz[1]), float(v_xyz[2])
    # t = 2 * cross(q_vec, v)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    # v' = v + w * t + cross(q_vec, t)
    rx = vx + w * tx + (qy * tz - qz * ty)
    ry = vy + w * ty + (qz * tx - qx * tz)
    rz = vz + w * tz + (qx * ty - qy * tx)
    return (rx, ry, rz)


def yaw_from_quat(q_wxyz: Sequence[float]) -> float:
    """Extract yaw in radians by rotating +X (1, 0, 0) and taking atan2(vy, vx)."""
    vx, vy, _ = quat_rotate_vec(q_wxyz, (1.0, 0.0, 0.0))
    return math.atan2(vy, vx)


def quat_from_yaw(yaw_rad: float) -> QuatWXYZ:
    """Construct pure Z-rotation unit quaternion (w, x, y, z) from yaw in radians."""
    half = 0.5 * float(yaw_rad)
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def wrap_angle_rad(angle_rad: float) -> float:
    """Wrap angle in radians to [-pi, pi] so 179 deg -> -179 deg yields +2 deg."""
    return math.remainder(float(angle_rad), 2.0 * math.pi)


def quat_slerp_shortest(
    q0_wxyz: Sequence[float],
    q1_wxyz: Sequence[float],
    u: float,
) -> QuatWXYZ:
    """Shortest-path spherical linear interpolation between two (w, x, y, z) quaternions."""
    q0 = quat_normalize(q0_wxyz)
    q1 = quat_normalize(q1_wxyz)
    t = float(u)
    dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3]
    if dot < 0.0:
        q1 = (-q1[0], -q1[1], -q1[2], -q1[3])
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        return quat_normalize(
            (
                (1.0 - t) * q0[0] + t * q1[0],
                (1.0 - t) * q0[1] + t * q1[1],
                (1.0 - t) * q0[2] + t * q1[2],
                (1.0 - t) * q0[3] + t * q1[3],
            )
        )
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    s0 = math.sin((1.0 - t) * theta_0) / sin_theta_0
    s1 = math.sin(t * theta_0) / sin_theta_0
    return quat_normalize(
        (
            s0 * q0[0] + s1 * q1[0],
            s0 * q0[1] + s1 * q1[1],
            s0 * q0[2] + s1 * q1[2],
            s0 * q0[3] + s1 * q1[3],
        )
    )


def _add_vec3(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (float(a[0]) + float(b[0]), float(a[1]) + float(b[1]), float(a[2]) + float(b[2]))


def _sub_vec3(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (float(a[0]) - float(b[0]), float(a[1]) - float(b[1]), float(a[2]) - float(b[2]))


def box_lidar_to_global(
    center_xyz: Sequence[float],
    rotation_wxyz: Sequence[float],
    calibrated_sensor: PoseTransform,
    ego_pose: PoseTransform,
) -> tuple[Vec3, QuatWXYZ]:
    """Transform box center and orientation from LIDAR_TOP -> ego -> nuScenes Global."""
    q_cs = quat_normalize(calibrated_sensor.rotation_wxyz)
    q_ep = quat_normalize(ego_pose.rotation_wxyz)
    q_box = quat_normalize(rotation_wxyz)

    center_ego = _add_vec3(quat_rotate_vec(q_cs, center_xyz), calibrated_sensor.translation_xyz)
    center_global = _add_vec3(quat_rotate_vec(q_ep, center_ego), ego_pose.translation_xyz)

    rot_ego = quat_mul(q_cs, q_box)
    rot_global = quat_normalize(quat_mul(q_ep, rot_ego))
    return center_global, rot_global


def box_global_to_lidar(
    center_xyz: Sequence[float],
    rotation_wxyz: Sequence[float],
    calibrated_sensor: PoseTransform,
    ego_pose: PoseTransform,
) -> tuple[Vec3, QuatWXYZ]:
    """Transform box center and orientation from nuScenes Global -> ego -> LIDAR_TOP."""
    q_cs_inv = quat_conj(quat_normalize(calibrated_sensor.rotation_wxyz))
    q_ep_inv = quat_conj(quat_normalize(ego_pose.rotation_wxyz))
    q_box = quat_normalize(rotation_wxyz)

    center_ego = quat_rotate_vec(q_ep_inv, _sub_vec3(center_xyz, ego_pose.translation_xyz))
    center_lidar = quat_rotate_vec(q_cs_inv, _sub_vec3(center_ego, calibrated_sensor.translation_xyz))

    rot_ego = quat_mul(q_ep_inv, q_box)
    rot_lidar = quat_normalize(quat_mul(q_cs_inv, rot_ego))
    return center_lidar, rot_lidar


def points_lidar_to_global(
    points_xyz: Sequence[Sequence[float]],
    calibrated_sensor: PoseTransform,
    ego_pose: PoseTransform,
) -> list[Vec3]:
    """Transform 3D points (or N-tuples starting with xyz) from LIDAR_TOP -> ego -> Global."""
    q_cs = quat_normalize(calibrated_sensor.rotation_wxyz)
    q_ep = quat_normalize(ego_pose.rotation_wxyz)
    t_cs = calibrated_sensor.translation_xyz
    t_ep = ego_pose.translation_xyz

    out: list[Vec3] = []
    for pt in points_xyz:
        p_ego = _add_vec3(quat_rotate_vec(q_cs, (pt[0], pt[1], pt[2])), t_cs)
        p_global = _add_vec3(quat_rotate_vec(q_ep, p_ego), t_ep)
        out.append(p_global)
    return out


def points_global_to_lidar(
    points_xyz: Sequence[Sequence[float]],
    calibrated_sensor: PoseTransform,
    ego_pose: PoseTransform,
) -> list[Vec3]:
    """Transform 3D points (or N-tuples starting with xyz) from Global -> ego -> LIDAR_TOP."""
    q_cs_inv = quat_conj(quat_normalize(calibrated_sensor.rotation_wxyz))
    q_ep_inv = quat_conj(quat_normalize(ego_pose.rotation_wxyz))
    t_cs = calibrated_sensor.translation_xyz
    t_ep = ego_pose.translation_xyz

    out: list[Vec3] = []
    for pt in points_xyz:
        p_ego = quat_rotate_vec(q_ep_inv, _sub_vec3((pt[0], pt[1], pt[2]), t_ep))
        p_lidar = quat_rotate_vec(q_cs_inv, _sub_vec3(p_ego, t_cs))
        out.append(p_lidar)
    return out


def proposal_key(item: AnchorBox | ProposalBox | TargetQuery) -> ProposalKey:
    """Canonical storage key (scene_token, frame_index, track_id) for rerun merging."""
    return (item.scene_token, item.frame_index, item.track_id)


def merge_proposals_preserving_approved(
    existing_by_key: Mapping[ProposalKey, AnchorBox | ProposalBox],
    proposals: Sequence[ProposalBox],
) -> dict[ProposalKey, AnchorBox | ProposalBox]:
    """Merge new proposals into existing store without overwriting confirmed anchors or approved boxes."""
    merged: dict[ProposalKey, AnchorBox | ProposalBox] = dict(existing_by_key)
    for proposal in proposals:
        key = proposal_key(proposal)
        existing = merged.get(key)
        if isinstance(existing, AnchorBox) and existing.confirmed:
            continue
        if isinstance(existing, ProposalBox) and existing.approved:
            continue
        merged[key] = proposal
    return merged
