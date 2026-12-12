"""Independent offline 3D IoU >= 0.95 scorer, optimal 1-to-1 matcher, and 4-tier evaluator.

STRICT ARCHITECTURAL BOUNDARIES:
- Pure Python 3.10+ stdlib ONLY (zero top-level numpy, scipy, sklearn, torch, mmdet3d imports).
- Offline evaluation ONLY: may read nuScenes GT offline strictly for scoring, and must NEVER
  feed GT annotations, GT-derived scenario IDs, or successful window membership back into
  runtime predictors, association, or active anchor selection.
- Primary per-box pass event is unrounded 3D volume IoU >= 0.95 (`pass_iou_095_gte`).
  Historical `IoU > 0.95` (`pass_iou_095_gt`), Frozen C10 Strict (`pass_c10_strict`),
  and BEV@0.70 (`pass_bev_070`) are strictly separately named and tracked.
- Manual human anchors are STRICTLY excluded from interior interpolation scores.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any

from n1_02b.contract import QuatWXYZ, Vec3, wrap_angle_rad, yaw_from_quat

# ---------------------------------------------------------------------------
# Frozen Constants & Taxonomy Definitions
# ---------------------------------------------------------------------------

PRIMARY_IOU_3D_THRESHOLD: float = 0.95
C10_STRICT_XYZ_MAX_M: float = 0.30
C10_STRICT_YAW_MAX_DEG: float = 5.0
C10_STRICT_IOU_3D_MIN: float = 0.70
BEV_RECALL_IOU_MIN: float = 0.70

WRONG_CLASS_IOU_MIN: float = 0.50
DUPLICATE_IOU_MIN: float = 0.50
DIAGNOSTIC_MATCH_IOU_MIN: float = 0.50

DEFAULT_BOOTSTRAP_SEED: int = 20261208
DEFAULT_BOOTSTRAP_RESAMPLES: int = 2000
SMALL_CLUSTER_WARNING_THRESHOLD: int = 20

# C10 broad support rules (gap_policy.json / PROTOCOL.md §6.2)
SUPPORT_MIN_BOXES: int = 30
SUPPORT_MIN_TRACKS: int = 5
SUPPORT_MIN_SCENES: int = 3
SUPPORT_MIN_WINDOWS: int = 10

_EPS_GEOM: float = 1e-12
_EPS_PLANE: float = 1e-11
_EPS_DEDUP: float = 1e-9
_IOU_INT_SCALE: int = 10**15

ALL_23_NUSCENES_CATEGORIES: tuple[str, ...] = (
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
)

CATEGORY_FAMILY_MAP: dict[str, str] = {
    "animal": "vru",
    "human.pedestrian.adult": "vru",
    "human.pedestrian.child": "vru",
    "human.pedestrian.construction_worker": "vru",
    "human.pedestrian.personal_mobility": "vru",
    "human.pedestrian.police_officer": "vru",
    "human.pedestrian.stroller": "vru",
    "human.pedestrian.wheelchair": "vru",
    "movable_object.barrier": "stationary",
    "movable_object.debris": "stationary",
    "movable_object.pushable_pullable": "stationary",
    "movable_object.trafficcone": "stationary",
    "static_object.bicycle_rack": "stationary",
    "vehicle.bicycle": "vru",
    "vehicle.bus.bendy": "road_vehicle",
    "vehicle.bus.rigid": "road_vehicle",
    "vehicle.car": "road_vehicle",
    "vehicle.construction": "road_vehicle",
    "vehicle.emergency.ambulance": "road_vehicle",
    "vehicle.emergency.police": "road_vehicle",
    "vehicle.motorcycle": "vru",
    "vehicle.trailer": "road_vehicle",
    "vehicle.truck": "road_vehicle",
}

COARSE_PARENT_TO_FINE_CHILDREN: dict[str, frozenset[str]] = {
    "pedestrian": frozenset(
        {
            "human.pedestrian.adult",
            "human.pedestrian.child",
            "human.pedestrian.construction_worker",
            "human.pedestrian.personal_mobility",
            "human.pedestrian.police_officer",
            "human.pedestrian.stroller",
            "human.pedestrian.wheelchair",
        }
    ),
    "bus": frozenset(
        {
            "vehicle.bus.bendy",
            "vehicle.bus.rigid",
        }
    ),
    "car": frozenset({"vehicle.car"}),
    "truck": frozenset({"vehicle.truck"}),
    "trailer": frozenset({"vehicle.trailer"}),
    "construction_vehicle": frozenset({"vehicle.construction"}),
    "motorcycle": frozenset({"vehicle.motorcycle"}),
    "bicycle": frozenset({"vehicle.bicycle"}),
    "traffic_cone": frozenset({"movable_object.trafficcone"}),
    "barrier": frozenset({"movable_object.barrier"}),
}

AMBIGUOUS_COARSE_LABELS: frozenset[str] = frozenset({"pedestrian", "bus"})
CLASS_AGNOSTIC_LABELS: frozenset[str] = frozenset({"proposal.class_agnostic", "unknown_object"})

EVALUATION_TIERS: tuple[str, ...] = (
    "automatic_proposals",
    "accepted_automatic_output",
    "human_assisted_export",
    "anchor_conditioned_interpolation",
)

DATASET_SPLIT_DISCLOSURES: dict[str, dict[str, Any]] = {
    "mini_val": {
        "split": "mini_val",
        "dataset_version": "v1.0-mini",
        "n_scenes_expected": 2,
        "scenes": ["scene-0103", "scene-0916"],
        "sensor_backed": True,
        "exposure_classification": "retrospective_historical_confirmation_only",
        "untouched_local_scenes_remaining": 0,
        "centerpoint_657f67e0_exposure": (
            "Official nuScenes val split (0/2 scenes in CenterPoint-Voxel 657f67e0 train-700); "
            "previously evaluated in Phase B/C and Khoa Track 2 (historical confirmation only, k=2 scenes)."
        ),
        "small_cluster_warning": True,
    },
    "mini_train": {
        "split": "mini_train",
        "dataset_version": "v1.0-mini",
        "n_scenes_expected": 8,
        "scenes": [
            "scene-0061",
            "scene-0553",
            "scene-0655",
            "scene-0757",
            "scene-0796",
            "scene-1077",
            "scene-1094",
            "scene-1100",
        ],
        "sensor_backed": True,
        "exposure_classification": "open_development_split",
        "untouched_local_scenes_remaining": 0,
        "centerpoint_657f67e0_exposure": (
            "6/8 (75.0%) mini_train scenes (scene-0061, scene-0655, scene-0757, scene-1077, "
            "scene-1094, scene-1100) overlap CenterPoint-Voxel 657f67e0 official train-700 pretraining."
        ),
        "small_cluster_warning": True,
    },
    "val_113": {
        "split": "confirm_val_113",
        "dataset_version": "v1.0-trainval",
        "n_scenes_expected": 113,
        "sensor_backed": False,
        "metadata_only": True,
        "log_disjoint_from_mini": True,
        "exposure_classification": "retrospective_historical_confirmation_only",
        "untouched_local_scenes_remaining": 0,
        "centerpoint_657f67e0_exposure": (
            "0/113 scenes overlap CenterPoint-Voxel 657f67e0 official train-700; metadata-only "
            "(0 local LiDAR .pcd.bin files); log-disjoint from v1.0-mini (excludes 33 mini-log val scenes); "
            "previously opened in Phase B/C C12 confirmation (retrospective historical confirmation only)."
        ),
        "small_cluster_warning": False,
    },
    "val_146": {
        "split": "confirm_val_146",
        "dataset_version": "v1.0-trainval",
        "n_scenes_expected": 146,
        "sensor_backed": False,
        "metadata_only": True,
        "log_disjoint_from_mini": False,
        "val_146_scenes_sharing_mini_logs": 33,
        "exposure_classification": "retrospective_historical_confirmation_only",
        "untouched_local_scenes_remaining": 0,
        "centerpoint_657f67e0_exposure": (
            "0/146 scenes overlap CenterPoint-Voxel 657f67e0 official train-700; metadata-only; "
            "33/146 scenes share logs with v1.0-mini; retrospective historical confirmation only."
        ),
        "small_cluster_warning": False,
    },
}


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScorerBox:
    """Canonical box representation consumed by the independent offline scorer."""

    scene_token: str
    scene_name: str
    frame_index: int
    sample_token: str
    timestamp_us: int
    track_id: str
    native_category: str
    center_xyz: Vec3
    size_wlh: Vec3
    rotation_wxyz: QuatWXYZ
    granularity: str = "fine_confirmed"
    confirmed_anchor: bool = False
    source_kind: str = "unknown"
    score: float | None = None
    box_id: str = ""


@dataclass(frozen=True)
class PairBoxScore:
    """Exact unrounded per-box comparison metrics between one predicted box and one GT box."""

    xy_err_m: float
    z_err_m: float
    xyz_err_m: float
    yaw_err_deg: float
    bev_iou: float
    iou_3d: float
    scorer_used: str
    pass_iou_095_gte: bool
    pass_iou_095_gt: bool
    pass_c10_strict: bool
    pass_bev_070: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "xy_err_m": self.xy_err_m,
            "z_err_m": self.z_err_m,
            "xyz_err_m": self.xyz_err_m,
            "yaw_err_deg": self.yaw_err_deg,
            "bev_iou": self.bev_iou,
            "iou_3d": self.iou_3d,
            "scorer_used": self.scorer_used,
            "pass_iou_095_gte": self.pass_iou_095_gte,
            "pass_iou_095_gt": self.pass_iou_095_gt,
            "pass_c10_strict": self.pass_c10_strict,
            "pass_bev_070": self.pass_bev_070,
        }


@dataclass(frozen=True)
class MatchedPair:
    """One optimally matched (pred_index, gt_index) pair within a frame."""

    pred_index: int
    gt_index: int
    pred_track_id: str
    gt_track_id: str
    score: PairBoxScore


@dataclass(frozen=True)
class MatchResult:
    """Output of deterministic optimal 1-to-1 bipartite matching."""

    matches: tuple[MatchedPair, ...]
    unmatched_pred_indices: tuple[int, ...]
    unmatched_gt_indices: tuple[int, ...]
    iou_threshold: float


@dataclass(frozen=True)
class InterpolationWindowInput:
    """One anchor-conditioned interpolation window to score strictly on interior frames."""

    scene_token: str
    scene_name: str
    track_id: str
    native_category: str
    left_anchor_frame: int
    right_anchor_frame: int
    anchor_frame_indices: tuple[int, ...]
    gap_s: float
    pred_boxes: tuple[ScorerBox, ...]
    gt_boxes: tuple[ScorerBox, ...]
    method_requested: str = "auto"
    method_used: str = "auto"


# ---------------------------------------------------------------------------
# Box Geometry Extraction, Quaternion Math & Roll/Pitch Verification
# ---------------------------------------------------------------------------


def _is_finite_real(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _extract_box_geometry(box: Any) -> tuple[Vec3, Vec3, QuatWXYZ] | None:
    """Safely extract (center_xyz, size_wlh, unit_rotation_wxyz); returns None if degenerate."""
    center: Any
    size: Any
    rot: Any
    if isinstance(box, tuple) and len(box) == 3 and not hasattr(box, "_fields"):
        center, size, rot = box
    elif isinstance(box, Mapping):
        center = box.get("center_xyz", box.get("translation"))
        size = box.get("size_wlh", box.get("size"))
        rot = box.get("rotation_wxyz", box.get("rotation"))
    else:
        center = getattr(box, "center_xyz", None)
        size = getattr(box, "size_wlh", None)
        rot = getattr(box, "rotation_wxyz", None)

    if center is None or size is None or rot is None:
        return None
    if len(center) != 3 or len(size) != 3 or len(rot) != 4:
        return None
    if not (
        all(_is_finite_real(v) for v in center)
        and all(_is_finite_real(v) for v in size)
        and all(_is_finite_real(v) for v in rot)
    ):
        return None

    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    w, l, h = float(size[0]), float(size[1]), float(size[2])
    if w <= 0.0 or l <= 0.0 or h <= 0.0:
        return None

    qw, qx, qy, qz = float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if not math.isfinite(norm) or norm <= _EPS_GEOM:
        return None
    inv = 1.0 / norm
    return (cx, cy, cz), (w, l, h), (qw * inv, qx * inv, qy * inv, qz * inv)


def quat_to_rot_matrix(q_wxyz: QuatWXYZ) -> tuple[Vec3, Vec3, Vec3]:
    """Convert unit quaternion (w, x, y, z) to 3x3 rotation matrix rows."""
    w, x, y, z = q_wxyz
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def roll_pitch_yaw_deg_from_quat(q_wxyz: Sequence[float]) -> tuple[float, float, float]:
    """Return intrinsic Z-Y-X (roll_deg, pitch_deg, yaw_deg) from quaternion (w, x, y, z)."""
    if len(q_wxyz) != 4 or not all(_is_finite_real(v) for v in q_wxyz):
        raise ValueError(f"Invalid quaternion: {q_wxyz!r}")
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= _EPS_GEOM:
        raise ValueError(f"Zero-norm quaternion: {q_wxyz!r}")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if sinp >= 1.0:
        pitch = 0.5 * math.pi
    elif sinp <= -1.0:
        pitch = -0.5 * math.pi
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def quat_from_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> QuatWXYZ:
    """Construct unit quaternion (w, x, y, z) from intrinsic Z-Y-X (yaw, pitch, roll) in degrees."""
    hr = 0.5 * math.radians(float(roll_deg))
    hp = 0.5 * math.radians(float(pitch_deg))
    hy = 0.5 * math.radians(float(yaw_deg))
    cr, sr = math.cos(hr), math.sin(hr)
    cp, sp = math.cos(hp), math.sin(hp)
    cy, sy = math.cos(hy), math.sin(hy)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / norm, x / norm, y / norm, z / norm)


def _has_nonzero_roll_pitch(q_wxyz: QuatWXYZ, tol_deg: float = 1e-6) -> bool:
    # Fast exact shortcut for pure-yaw quaternions (qx == 0 and qy == 0)
    if q_wxyz[1] == 0.0 and q_wxyz[2] == 0.0:
        return False
    roll_deg, pitch_deg, _ = roll_pitch_yaw_deg_from_quat(q_wxyz)
    return abs(roll_deg) > tol_deg or abs(pitch_deg) > tol_deg


def verify_roll_pitch_convention(
    boxes: Iterable[Any],
    *,
    tol_deg: float = 1e-6,
) -> dict[str, Any]:
    """Audit roll/pitch magnitudes across boxes and determine upright vs full 3D scorer routing."""
    n_boxes = 0
    n_invalid = 0
    max_abs_roll_deg = 0.0
    max_abs_pitch_deg = 0.0
    nonzero_count = 0

    for bx in boxes:
        geom = _extract_box_geometry(bx)
        if geom is None:
            n_invalid += 1
            continue
        n_boxes += 1
        _, _, q = geom
        if q[1] == 0.0 and q[2] == 0.0:
            continue
        r_deg, p_deg, _ = roll_pitch_yaw_deg_from_quat(q)
        ar = abs(r_deg)
        ap = abs(p_deg)
        if ar > max_abs_roll_deg:
            max_abs_roll_deg = ar
        if ap > max_abs_pitch_deg:
            max_abs_pitch_deg = ap
        if ar > tol_deg or ap > tol_deg:
            nonzero_count += 1

    upright_valid = nonzero_count == 0
    return {
        "n_boxes": n_boxes,
        "n_invalid_boxes": n_invalid,
        "tol_deg": float(tol_deg),
        "max_abs_roll_deg": max_abs_roll_deg,
        "max_abs_pitch_deg": max_abs_pitch_deg,
        "nonzero_count": nonzero_count,
        "upright_scorer_valid": upright_valid,
        "routed_scorer": "upright_box_3d_iou" if upright_valid else "full_oriented_box_3d_iou",
        "geometry_convention": (
            "nuScenes Global right-handed Cartesian frame; size_wlh = [w, l, h] with "
            "length l along local +X (heading), width w along local +Y, height h along local +Z; "
            "rotation_wxyz = unit quaternion (w, x, y, z)."
        ),
    }


# ---------------------------------------------------------------------------
# Exact Upright 2D BEV & 3D IoU (Sutherland-Hodgman)
# ---------------------------------------------------------------------------


def _upright_bev_corners_xy(
    center: Vec3,
    size_wlh: Vec3,
    q_wxyz: QuatWXYZ,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    cx, cy, _ = center
    w, l, _ = size_wlh
    hl = 0.5 * l
    hw = 0.5 * w
    yaw = yaw_from_quat(q_wxyz)
    c = math.cos(yaw)
    s = math.sin(yaw)
    # Local +X = (c, s), Local +Y = (-s, c). CCW order: (+hl,+hw), (-hl,+hw), (-hl,-hw), (+hl,-hw)
    return (
        (cx + hl * c - hw * s, cy + hl * s + hw * c),
        (cx - hl * c - hw * s, cy - hl * s + hw * c),
        (cx - hl * c + hw * s, cy - hl * s - hw * c),
        (cx + hl * c + hw * s, cy + hl * s - hw * c),
    )


def _polygon_area_2d(poly: Sequence[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * abs(total)


def _clip_convex_polygon_2d(
    subject_poly: Sequence[tuple[float, float]],
    clip_poly_ccw: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    output = list(subject_poly)
    n_clip = len(clip_poly_ccw)
    if n_clip < 3 or len(output) < 3:
        return []
    for i in range(n_clip):
        ax, ay = clip_poly_ccw[i]
        bx, by = clip_poly_ccw[(i + 1) % n_clip]
        ex = bx - ax
        ey = by - ay
        inp = output
        output = []
        if not inp:
            break
        sx, sy = inp[-1]
        s_in = (ex * (sy - ay) - ey * (sx - ax)) >= -_EPS_GEOM
        for px, py in inp:
            p_in = (ex * (py - ay) - ey * (px - ax)) >= -_EPS_GEOM
            if p_in:
                if not s_in:
                    dx = px - sx
                    dy = py - sy
                    denom = dx * ey - dy * ex
                    if abs(denom) <= _EPS_GEOM:
                        output.append((0.5 * (sx + px), 0.5 * (sy + py)))
                    else:
                        t = ((ax - sx) * ey - (ay - sy) * ex) / denom
                        output.append((sx + t * dx, sy + t * dy))
                output.append((px, py))
            elif s_in:
                dx = px - sx
                dy = py - sy
                denom = dx * ey - dy * ex
                if abs(denom) <= _EPS_GEOM:
                    output.append((0.5 * (sx + px), 0.5 * (sy + py)))
                else:
                    t = ((ax - sx) * ey - (ay - sy) * ex) / denom
                    output.append((sx + t * dx, sy + t * dy))
            sx, sy, s_in = px, py, p_in
    return output


def upright_bev_iou(box_a: Any, box_b: Any) -> float:
    """Compute exact oriented 2D BEV IoU in global XY; returns 0.0 on degenerate boxes."""
    ga = _extract_box_geometry(box_a)
    gb = _extract_box_geometry(box_b)
    if ga is None or gb is None:
        return 0.0
    ca, sa, qa = ga
    cb, sb, qb = gb
    area_a = sa[0] * sa[1]
    area_b = sb[0] * sb[1]
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    # Fast 2D bounding-circle rejection
    ra = 0.5 * math.hypot(sa[0], sa[1])
    rb = 0.5 * math.hypot(sb[0], sb[1])
    # Shift into box_b's centered XY frame to avoid shoelace catastrophic cancellation at global coords
    dx = ca[0] - cb[0]
    dy = ca[1] - cb[1]
    if math.hypot(dx, dy) > ra + rb + 1e-9:
        return 0.0
    poly_a = _upright_bev_corners_xy((dx, dy, 0.0), sa, qa)
    poly_b = _upright_bev_corners_xy((0.0, 0.0, 0.0), sb, qb)
    inter = _polygon_area_2d(_clip_convex_polygon_2d(poly_a, poly_b))
    if inter <= 0.0:
        return 0.0
    union = area_a + area_b - inter
    if union <= _EPS_GEOM:
        return 0.0
    val = inter / union
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def upright_box_3d_iou(box_a: Any, box_b: Any) -> float:
    """Exact upright 3D IoU: Sutherland-Hodgman BEV intersection * Z-overlap / union.

    Safely handles degenerate, zero, negative, or non-finite boxes by returning 0.0.
    """
    ga = _extract_box_geometry(box_a)
    gb = _extract_box_geometry(box_b)
    if ga is None or gb is None:
        return 0.0
    ca, sa, qa = ga
    cb, sb, qb = gb

    vol_a = sa[0] * sa[1] * sa[2]
    vol_b = sb[0] * sb[1] * sb[2]
    if vol_a <= 0.0 or vol_b <= 0.0:
        return 0.0

    dz = ca[2] - cb[2]
    za_min = dz - 0.5 * sa[2]
    za_max = dz + 0.5 * sa[2]
    zb_min = -0.5 * sb[2]
    zb_max = 0.5 * sb[2]
    z_overlap = min(za_max, zb_max) - max(za_min, zb_min)
    if z_overlap <= 0.0:
        return 0.0

    # Fast 2D bounding-circle rejection + shift into box_b's centered XY frame
    # to eliminate shoelace catastrophic cancellation at large nuScenes Global coordinates
    ra = 0.5 * math.hypot(sa[0], sa[1])
    rb = 0.5 * math.hypot(sb[0], sb[1])
    dx = ca[0] - cb[0]
    dy = ca[1] - cb[1]
    if math.hypot(dx, dy) > ra + rb + 1e-9:
        return 0.0

    poly_a = _upright_bev_corners_xy((dx, dy, 0.0), sa, qa)
    poly_b = _upright_bev_corners_xy((0.0, 0.0, 0.0), sb, qb)
    inter_xy = _polygon_area_2d(_clip_convex_polygon_2d(poly_a, poly_b))
    if inter_xy <= 0.0:
        return 0.0

    inter_vol = inter_xy * z_overlap
    union_vol = vol_a + vol_b - inter_vol
    if union_vol <= _EPS_GEOM:
        return 0.0
    val = inter_vol / union_vol
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


# ---------------------------------------------------------------------------
# Exact Full Oriented 3D Cuboid IoU (Arbitrary Roll, Pitch, Yaw Quaternions)
# ---------------------------------------------------------------------------


def _cuboid_faces_in_other_local(
    ca: Vec3,
    sa: Vec3,
    qa: QuatWXYZ,
    cb: Vec3,
    qb: QuatWXYZ,
) -> list[list[Vec3]]:
    """Return 6 CCW outward-normal faces of cuboid A expressed in cuboid B's local frame."""
    ra = quat_to_rot_matrix(qa)
    rb = quat_to_rot_matrix(qb)
    # Transform p_global -> p_b_local = R_b^T * (p_global - c_b)
    # For cuboid A local point v = (lx, ly, lz), p_global = c_a + R_a * v.
    # Therefore p_b_local = R_b^T * (c_a - c_b) + (R_b^T * R_a) * v.
    dcx = ca[0] - cb[0]
    dcy = ca[1] - cb[1]
    dcz = ca[2] - cb[2]

    # Columns of R_b are rows of R_b^T
    t0 = rb[0][0] * dcx + rb[1][0] * dcy + rb[2][0] * dcz
    t1 = rb[0][1] * dcx + rb[1][1] * dcy + rb[2][1] * dcz
    t2 = rb[0][2] * dcx + rb[1][2] * dcy + rb[2][2] * dcz

    # M = R_b^T * R_a
    m = [
        [
            rb[0][r] * ra[0][c] + rb[1][r] * ra[1][c] + rb[2][r] * ra[2][c]
            for c in range(3)
        ]
        for r in range(3)
    ]

    hw = 0.5 * sa[0]  # local Y
    hl = 0.5 * sa[1]  # local X
    hh = 0.5 * sa[2]  # local Z

    local_corners: tuple[Vec3, ...] = (
        (-hl, -hw, -hh),  # 0: ---
        (+hl, -hw, -hh),  # 1: +--
        (+hl, +hw, -hh),  # 2: ++-
        (-hl, +hw, -hh),  # 3: -+-
        (-hl, -hw, +hh),  # 4: --+
        (+hl, -hw, +hh),  # 5: +-+
        (+hl, +hw, +hh),  # 6: +++
        (-hl, +hw, +hh),  # 7: -++
    )
    verts: list[Vec3] = [
        (
            t0 + m[0][0] * vx + m[0][1] * vy + m[0][2] * vz,
            t1 + m[1][0] * vx + m[1][1] * vy + m[1][2] * vz,
            t2 + m[2][0] * vx + m[2][1] * vy + m[2][2] * vz,
        )
        for (vx, vy, vz) in local_corners
    ]

    # 6 faces ordered CCW when viewed from OUTSIDE the cuboid (outward normals):
    # -Z (0,3,2,1), +Z (4,5,6,7), +X (1,2,6,5), -X (0,4,7,3), +Y (3,7,6,2), -Y (0,1,5,4)
    face_indices = (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (1, 2, 6, 5),
        (0, 4, 7, 3),
        (3, 7, 6, 2),
        (0, 1, 5, 4),
    )
    return [[verts[i] for i in idxs] for idxs in face_indices]


def _dedup_3d_points(pts: Sequence[Vec3], tol: float) -> list[Vec3]:
    tol_sq = tol * tol
    unique: list[Vec3] = []
    for px, py, pz in pts:
        found = False
        for ux, uy, uz in unique:
            dx = px - ux
            dy = py - uy
            dz = pz - uz
            if dx * dx + dy * dy + dz * dz <= tol_sq:
                found = True
                break
        if not found:
            unique.append((px, py, pz))
    return unique


def _clip_polyhedron_by_axis_halfspace(
    faces: list[list[Vec3]],
    axis: int,
    sign: float,
    limit: float,
    u_idx: int,
    v_idx: int,
    scale: float,
) -> list[list[Vec3]]:
    """Clip a closed convex polyhedron by half-space `sign * p[axis] <= limit`.

    Outward normal of the cutting plane is `+sign * e_axis`.
    `(u_idx, v_idx)` are the coordinate indices such that `e_{u_idx} x e_{v_idx} = +sign * e_axis`,
    guaranteeing the reconstructed capping polygon is strictly CCW outward-normal oriented.
    """
    eps_p = _EPS_PLANE * scale
    eps_d = _EPS_DEDUP * scale
    new_faces: list[list[Vec3]] = []
    cap_pts: list[Vec3] = []

    for poly in faces:
        if len(poly) < 3:
            continue
        dists = [limit - sign * pt[axis] for pt in poly]
        # Skip faces completely outside the half-space
        if all(d < -eps_p for d in dists):
            continue
        # Any face entirely coplanar on this cut plane is replaced by the unified cap polygon
        # so coplanar faces are never double-counted.
        if all(abs(d) <= eps_p for d in dists):
            cap_pts.extend(poly)
            continue

        clipped: list[Vec3] = []
        n = len(poly)
        s = poly[-1]
        ds = dists[-1]
        s_in = ds >= -eps_p
        for idx in range(n):
            e = poly[idx]
            de = dists[idx]
            e_in = de >= -eps_p
            if e_in:
                if not s_in:
                    denom = ds - de
                    t = ds / denom if abs(denom) > _EPS_GEOM else 0.5
                    inter = (
                        s[0] + t * (e[0] - s[0]),
                        s[1] + t * (e[1] - s[1]),
                        s[2] + t * (e[2] - s[2]),
                    )
                    clipped.append(inter)
                    cap_pts.append(inter)
                clipped.append(e)
                if abs(de) <= eps_p:
                    cap_pts.append(e)
            elif s_in:
                denom = ds - de
                t = ds / denom if abs(denom) > _EPS_GEOM else 0.5
                inter = (
                    s[0] + t * (e[0] - s[0]),
                    s[1] + t * (e[1] - s[1]),
                    s[2] + t * (e[2] - s[2]),
                )
                clipped.append(inter)
                cap_pts.append(inter)
            s, ds, s_in = e, de, e_in

        cleaned = _dedup_3d_points(clipped, eps_d)
        if len(cleaned) >= 3:
            new_faces.append(cleaned)

    # Reconstruct single CCW capping polygon on the cut plane if >= 3 unique coplanar vertices exist
    if len(cap_pts) >= 3:
        uniq_cap = _dedup_3d_points(cap_pts, eps_d)
        if len(uniq_cap) >= 3:
            cu = sum(pt[u_idx] for pt in uniq_cap) / len(uniq_cap)
            cv = sum(pt[v_idx] for pt in uniq_cap) / len(uniq_cap)
            uniq_cap.sort(key=lambda pt: math.atan2(pt[v_idx] - cv, pt[u_idx] - cu))
            # Check non-degenerate 2D area on the cut plane
            area2d = _polygon_area_2d([(pt[u_idx], pt[v_idx]) for pt in uniq_cap])
            if area2d > 1e-15 * scale * scale:
                new_faces.append(uniq_cap)

    return new_faces


def _closed_polyhedron_volume(faces: Sequence[Sequence[Vec3]]) -> float:
    """Compute exact volume of a closed convex polyhedron via signed tetrahedron summation."""
    if len(faces) < 4:
        return 0.0
    sx = sy = sz = 0.0
    count = 0
    for poly in faces:
        for px, py, pz in poly:
            sx += px
            sy += py
            sz += pz
            count += 1
    if count < 4:
        return 0.0
    ox = sx / count
    oy = sy / count
    oz = sz / count

    vol6 = 0.0
    for poly in faces:
        if len(poly) < 3:
            continue
        v0 = poly[0]
        ax = v0[0] - ox
        ay = v0[1] - oy
        az = v0[2] - oz
        for i in range(1, len(poly) - 1):
            v1 = poly[i]
            v2 = poly[i + 1]
            bx = v1[0] - ox
            by = v1[1] - oy
            bz = v1[2] - oz
            cx = v2[0] - ox
            cy = v2[1] - oy
            cz = v2[2] - oz
            # Scalar triple product a . (b x c)
            vol6 += (
                ax * (by * cz - bz * cy)
                + ay * (bz * cx - bx * cz)
                + az * (bx * cy - by * cx)
            )
    vol = vol6 / 6.0
    return vol if vol > 0.0 else 0.0


def full_oriented_box_3d_intersection_volume(box_a: Any, box_b: Any) -> float:
    """Exact 3D intersection volume of two arbitrarily oriented cuboids (full roll/pitch/yaw)."""
    ga = _extract_box_geometry(box_a)
    gb = _extract_box_geometry(box_b)
    if ga is None or gb is None:
        return 0.0
    ca, sa, qa = ga
    cb, sb, qb = gb

    # Fast 3D bounding-sphere rejection
    ra = 0.5 * math.sqrt(sa[0] * sa[0] + sa[1] * sa[1] + sa[2] * sa[2])
    rb = 0.5 * math.sqrt(sb[0] * sb[0] + sb[1] * sb[1] + sb[2] * sb[2])
    dist = math.sqrt(
        (ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2 + (ca[2] - cb[2]) ** 2
    )
    if dist > ra + rb + 1e-9:
        return 0.0

    faces = _cuboid_faces_in_other_local(ca, sa, qa, cb, qb)
    hw_b = 0.5 * sb[0]  # B local Y
    hl_b = 0.5 * sb[1]  # B local X
    hh_b = 0.5 * sb[2]  # B local Z
    scale = max(1.0, sa[0], sa[1], sa[2], sb[0], sb[1], sb[2])

    # 6 inward-facing half-spaces of B: (axis, sign, limit, u_idx, v_idx)
    # e_u x e_v = +sign * e_axis
    planes = (
        (0, +1.0, hl_b, 1, 2),  # x <= +hl_b, outward +X = Y x Z
        (0, -1.0, hl_b, 2, 1),  # -x <= +hl_b, outward -X = Z x Y
        (1, +1.0, hw_b, 2, 0),  # y <= +hw_b, outward +Y = Z x X
        (1, -1.0, hw_b, 0, 2),  # -y <= +hw_b, outward -Y = X x Z
        (2, +1.0, hh_b, 0, 1),  # z <= +hh_b, outward +Z = X x Y
        (2, -1.0, hh_b, 1, 0),  # -z <= +hh_b, outward -Z = Y x X
    )
    for axis, sign, limit, u_idx, v_idx in planes:
        faces = _clip_polyhedron_by_axis_halfspace(faces, axis, sign, limit, u_idx, v_idx, scale)
        if not faces:
            return 0.0

    return _closed_polyhedron_volume(faces)


def full_oriented_box_3d_iou(box_a: Any, box_b: Any) -> float:
    """Exact full 3D IoU for arbitrarily oriented cuboids (roll, pitch, yaw quaternions).

    Uses 3D half-space clipping of cuboid A's 6 faces against cuboid B's 6 inward-facing
    planes with exact capping-polygon reconstruction and signed tetrahedron summation.
    Returns 0.0 safely for degenerate, zero, negative, or non-finite boxes.
    """
    ga = _extract_box_geometry(box_a)
    gb = _extract_box_geometry(box_b)
    if ga is None or gb is None:
        return 0.0
    _, sa, _ = ga
    _, sb, _ = gb
    vol_a = sa[0] * sa[1] * sa[2]
    vol_b = sb[0] * sb[1] * sb[2]
    if vol_a <= 0.0 or vol_b <= 0.0:
        return 0.0
    inter_vol = full_oriented_box_3d_intersection_volume(ga, gb)
    if inter_vol <= 0.0:
        return 0.0
    union_vol = vol_a + vol_b - inter_vol
    if union_vol <= _EPS_GEOM:
        return 0.0
    val = inter_vol / union_vol
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def box_3d_iou_auto(
    box_a: Any,
    box_b: Any,
    *,
    tol_deg: float = 1e-6,
    force_full_3d: bool = False,
) -> tuple[float, str]:
    """Compute exact 3D IoU, automatically routing to full 3D whenever |roll| or |pitch| > tol."""
    ga = _extract_box_geometry(box_a)
    gb = _extract_box_geometry(box_b)
    if ga is None or gb is None:
        return (0.0, "degenerate")
    if force_full_3d or _has_nonzero_roll_pitch(ga[2], tol_deg) or _has_nonzero_roll_pitch(gb[2], tol_deg):
        return (full_oriented_box_3d_iou(ga, gb), "full_oriented_box_3d_iou")
    return (upright_box_3d_iou(ga, gb), "upright_box_3d_iou")


# ---------------------------------------------------------------------------
# Per-Box Pair Scoring (Primary & Secondary Pass Events Strictly Separated)
# ---------------------------------------------------------------------------


def score_box_pair(
    pred_box: Any,
    gt_box: Any,
    *,
    tol_deg: float = 1e-6,
    force_full_3d: bool = False,
) -> PairBoxScore:
    """Score one predicted box against one GT box using unrounded float64 comparisons."""
    gp = _extract_box_geometry(pred_box)
    gg = _extract_box_geometry(gt_box)
    if gp is None or gg is None:
        return PairBoxScore(
            xy_err_m=float("inf"),
            z_err_m=float("inf"),
            xyz_err_m=float("inf"),
            yaw_err_deg=180.0,
            bev_iou=0.0,
            iou_3d=0.0,
            scorer_used="degenerate",
            pass_iou_095_gte=False,
            pass_iou_095_gt=False,
            pass_c10_strict=False,
            pass_bev_070=False,
        )
    cp, sp, qp = gp
    cg, sg, qg = gg

    dx = cp[0] - cg[0]
    dy = cp[1] - cg[1]
    dz = cp[2] - cg[2]
    xy_err = math.hypot(dx, dy)
    z_err = abs(dz)
    xyz_err = math.sqrt(dx * dx + dy * dy + dz * dz)
    yaw_err_deg = math.degrees(abs(wrap_angle_rad(yaw_from_quat(qp) - yaw_from_quat(qg))))

    bev = upright_bev_iou(gp, gg)
    iou_3d, scorer_used = box_3d_iou_auto(gp, gg, tol_deg=tol_deg, force_full_3d=force_full_3d)

    # Strictly unrounded float comparisons!
    pass_iou_095_gte = iou_3d >= PRIMARY_IOU_3D_THRESHOLD
    pass_iou_095_gt = iou_3d > PRIMARY_IOU_3D_THRESHOLD
    pass_c10_strict = (
        xyz_err <= C10_STRICT_XYZ_MAX_M
        and yaw_err_deg <= C10_STRICT_YAW_MAX_DEG
        and iou_3d >= C10_STRICT_IOU_3D_MIN
    )
    pass_bev_070 = bev >= BEV_RECALL_IOU_MIN

    return PairBoxScore(
        xy_err_m=xy_err,
        z_err_m=z_err,
        xyz_err_m=xyz_err,
        yaw_err_deg=yaw_err_deg,
        bev_iou=bev,
        iou_3d=iou_3d,
        scorer_used=scorer_used,
        pass_iou_095_gte=pass_iou_095_gte,
        pass_iou_095_gt=pass_iou_095_gt,
        pass_c10_strict=pass_c10_strict,
        pass_bev_070=pass_bev_070,
    )


# ---------------------------------------------------------------------------
# Pure-Stdlib Exact-Integer Hungarian (Kuhn-Munkres) & Optimal 1-to-1 Matching
# ---------------------------------------------------------------------------


def hungarian_min_cost_int(cost: Sequence[Sequence[int]]) -> list[int]:
    """Exact-integer Kuhn-Munkres (Hungarian) min-cost assignment for R x C matrix (R <= C).

    Uses arbitrary-precision Python ints so lexicographic tie-breaking suffers zero float drift.
    Returns list `assignment` of length R where row `i` is assigned to column `assignment[i]`.
    """
    n_rows = len(cost)
    if n_rows == 0:
        return []
    n_cols = len(cost[0])
    if n_cols < n_rows:
        raise ValueError(f"hungarian_min_cost_int requires n_cols >= n_rows, got {n_rows}x{n_cols}")

    max_abs = 1
    for row in cost:
        for val in row:
            av = abs(val)
            if av > max_abs:
                max_abs = av
    inf = (max_abs + 1) * (n_rows + n_cols + 10) * 10

    u = [0] * (n_rows + 1)
    v = [0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_i0 = cost[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * n_rows
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            assignment[p[j] - 1] = j - 1
    return assignment


def _box_sort_key(box: ScorerBox, orig_idx: int) -> tuple[str, str, int]:
    return (str(box.track_id), str(box.box_id), orig_idx)


def optimal_one_to_one_match(
    pred_boxes: Sequence[ScorerBox],
    gt_boxes: Sequence[ScorerBox],
    *,
    iou_threshold: float = PRIMARY_IOU_3D_THRESHOLD,
    tol_deg: float = 1e-6,
    force_full_3d: bool = False,
) -> MatchResult:
    """Deterministic maximum-cardinality optimal 1-to-1 matching at `IoU >= iou_threshold`.

    Lexicographic optimality order (exact integer Kuhn-Munkres):
      1. Maximize number of valid matches (`iou_3d >= iou_threshold`, unrounded).
      2. Maximize sum of unrounded 3D IoU among valid matches.
      3. Deterministic canonical `(track_id, box_id, original_index)` order.
    """
    n_p = len(pred_boxes)
    n_g = len(gt_boxes)
    if n_p == 0 or n_g == 0:
        return MatchResult(
            matches=(),
            unmatched_pred_indices=tuple(range(n_p)),
            unmatched_gt_indices=tuple(range(n_g)),
            iou_threshold=float(iou_threshold),
        )

    # Canonical deterministic ordering for tie-breaking
    p_order = sorted(range(n_p), key=lambda i: _box_sort_key(pred_boxes[i], i))
    g_order = sorted(range(n_g), key=lambda j: _box_sort_key(gt_boxes[j], j))

    # Pre-extract bounding spheres to avoid unnecessary clipping on distant boxes
    p_geoms = [_extract_box_geometry(pred_boxes[i]) for i in p_order]
    g_geoms = [_extract_box_geometry(gt_boxes[j]) for j in g_order]
    p_radii = [
        0.5 * math.sqrt(g[1][0] ** 2 + g[1][1] ** 2 + g[1][2] ** 2) if g is not None else -1.0
        for g in p_geoms
    ]
    g_radii = [
        0.5 * math.sqrt(g[1][0] ** 2 + g[1][1] ** 2 + g[1][2] ** 2) if g is not None else -1.0
        for g in g_geoms
    ]

    # Collect valid edges (pi_ord, gi_ord) -> PairBoxScore
    valid_edges: dict[tuple[int, int], PairBoxScore] = {}
    adj_p: dict[int, list[int]] = defaultdict(list)
    adj_g: dict[int, list[int]] = defaultdict(list)

    for pi_ord in range(n_p):
        gp = p_geoms[pi_ord]
        if gp is None:
            continue
        cp = gp[0]
        rp = p_radii[pi_ord]
        for gi_ord in range(n_g):
            gg = g_geoms[gi_ord]
            if gg is None:
                continue
            cg = gg[0]
            rg = g_radii[gi_ord]
            dx = cp[0] - cg[0]
            dy = cp[1] - cg[1]
            dz = cp[2] - cg[2]
            if dx * dx + dy * dy + dz * dz > (rp + rg + 1e-6) ** 2:
                continue
            pair_sc = score_box_pair(
                gp,
                gg,
                tol_deg=tol_deg,
                force_full_3d=force_full_3d,
            )
            if pair_sc.iou_3d >= iou_threshold:
                valid_edges[(pi_ord, gi_ord)] = pair_sc
                adj_p[pi_ord].append(gi_ord)
                adj_g[gi_ord].append(pi_ord)

    if not valid_edges:
        return MatchResult(
            matches=(),
            unmatched_pred_indices=tuple(range(n_p)),
            unmatched_gt_indices=tuple(range(n_g)),
            iou_threshold=float(iou_threshold),
        )

    # Solve exact Kuhn-Munkres independently per bipartite connected component
    visited_p: set[int] = set()
    visited_g: set[int] = set()
    matched_pairs: list[MatchedPair] = []
    matched_p_orig: set[int] = set()
    matched_g_orig: set[int] = set()

    for start_p in sorted(adj_p.keys()):
        if start_p in visited_p:
            continue
        comp_p: list[int] = []
        comp_g: list[int] = []
        stack: list[tuple[bool, int]] = [(True, start_p)]
        visited_p.add(start_p)
        while stack:
            is_p, node = stack.pop()
            if is_p:
                comp_p.append(node)
                for nb_g in adj_p[node]:
                    if nb_g not in visited_g:
                        visited_g.add(nb_g)
                        stack.append((False, nb_g))
            else:
                comp_g.append(node)
                for nb_p in adj_g[node]:
                    if nb_p not in visited_p:
                        visited_p.add(nb_p)
                        stack.append((True, nb_p))

        comp_p.sort()
        comp_g.sort()
        m = len(comp_p)
        n = len(comp_g)

        # Fast path for trivial 1-to-1 connected components
        if m == 1 and n == 1:
            pi_ord = comp_p[0]
            gi_ord = comp_g[0]
            po = p_order[pi_ord]
            go = g_order[gi_ord]
            matched_pairs.append(
                MatchedPair(
                    pred_index=po,
                    gt_index=go,
                    pred_track_id=pred_boxes[po].track_id,
                    gt_track_id=gt_boxes[go].track_id,
                    score=valid_edges[(pi_ord, gi_ord)],
                )
            )
            matched_p_orig.add(po)
            matched_g_orig.add(go)
            continue

        # Exact lexicographic integer weights for component (m x (n + m))
        # Minimizing cost = -card * B_card - sum(iou_int) * B_tie + sum(tie_idx)
        k_max = min(m, n)
        max_tie_sum = k_max * (m * n) + 1
        b_tie = max_tie_sum + 1
        b_card = (k_max + 1) * (_IOU_INT_SCALE + 1) * b_tie

        # Build cost matrix of shape m x (n + m):
        # cols 0..n-1 are GT nodes; cols n..n+m-1 are dummy "unmatched" slots (cost 0)
        n_cols = n + m
        cost_matrix: list[list[int]] = []
        for r, pi_ord in enumerate(comp_p):
            row = [0] * n_cols
            for c, gi_ord in enumerate(comp_g):
                sc = valid_edges.get((pi_ord, gi_ord))
                if sc is not None:
                    iou_int = int(round(sc.iou_3d * _IOU_INT_SCALE))
                    tie_pen = r * n + c
                    row[c] = -(b_card + iou_int * b_tie - tie_pen)
                else:
                    row[c] = 1  # strictly worse than dummy unmatched column (cost 0)
            cost_matrix.append(row)

        assign = hungarian_min_cost_int(cost_matrix)
        for r, c in enumerate(assign):
            if 0 <= c < n:
                pi_ord = comp_p[r]
                gi_ord = comp_g[c]
                sc = valid_edges.get((pi_ord, gi_ord))
                if sc is not None:
                    po = p_order[pi_ord]
                    go = g_order[gi_ord]
                    matched_pairs.append(
                        MatchedPair(
                            pred_index=po,
                            gt_index=go,
                            pred_track_id=pred_boxes[po].track_id,
                            gt_track_id=gt_boxes[go].track_id,
                            score=sc,
                        )
                    )
                    matched_p_orig.add(po)
                    matched_g_orig.add(go)

    matched_pairs.sort(key=lambda mp: (mp.pred_track_id, mp.gt_track_id, mp.pred_index, mp.gt_index))
    unmatched_p = tuple(i for i in range(n_p) if i not in matched_p_orig)
    unmatched_g = tuple(j for j in range(n_g) if j not in matched_g_orig)
    return MatchResult(
        matches=tuple(matched_pairs),
        unmatched_pred_indices=unmatched_p,
        unmatched_gt_indices=unmatched_g,
        iou_threshold=float(iou_threshold),
    )


# ---------------------------------------------------------------------------
# Quantiles, Support Flags & Deterministic Scene-Clustered Bootstrap
# ---------------------------------------------------------------------------


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float | None:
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


def _support_flags(
    *,
    n_boxes: int,
    n_tracks: int,
    n_scenes: int,
    n_windows: int | None = None,
) -> dict[str, Any]:
    zero_support = n_boxes == 0
    if zero_support:
        rare_support = False
        support_status = "zero_support"
    else:
        win_ok = True if n_windows is None else (n_windows >= SUPPORT_MIN_WINDOWS)
        adequate = (
            n_boxes >= SUPPORT_MIN_BOXES
            and n_tracks >= SUPPORT_MIN_TRACKS
            and n_scenes >= SUPPORT_MIN_SCENES
            and win_ok
        )
        rare_support = not adequate
        support_status = "adequate_support" if adequate else "rare_support"
    small_cluster_warning = n_scenes < SMALL_CLUSTER_WARNING_THRESHOLD
    return {
        "zero_support": zero_support,
        "rare_support": rare_support,
        "small_cluster_warning": small_cluster_warning,
        "support_status": support_status,
        "support_thresholds": {
            "n_boxes_min": SUPPORT_MIN_BOXES,
            "n_tracks_min": SUPPORT_MIN_TRACKS,
            "n_scenes_min": SUPPORT_MIN_SCENES,
            "n_windows_min": SUPPORT_MIN_WINDOWS if n_windows is not None else None,
            "small_cluster_warning_threshold": SMALL_CLUSTER_WARNING_THRESHOLD,
        },
    }


def scene_clustered_ratio_bootstrap(
    scene_num_den: Mapping[str, tuple[float, float]],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Deterministic scene-clustered percentile 95% CI for ratio sum(num) / sum(den)."""
    keys = sorted(scene_num_den.keys())
    n_clusters = len(keys)
    nums = [float(scene_num_den[k][0]) for k in keys]
    dens = [float(scene_num_den[k][1]) for k in keys]
    total_num = sum(nums)
    total_den = sum(dens)
    point = (total_num / total_den) if total_den > 0.0 else None
    small_warning = n_clusters < SMALL_CLUSTER_WARNING_THRESHOLD

    if n_clusters == 0 or total_den <= 0.0 or n_resamples <= 0:
        return {
            "point": point,
            "ci95_low": None,
            "ci95_high": None,
            "n_clusters": n_clusters,
            "n_resamples": n_resamples,
            "seed": seed,
            "small_cluster_warning": small_warning,
        }

    rng = random.Random(seed)
    randrange = rng.randrange
    boot_vals: list[float] = []
    for _ in range(n_resamples):
        s_num = 0.0
        s_den = 0.0
        for _ in range(n_clusters):
            idx = randrange(n_clusters)
            s_num += nums[idx]
            s_den += dens[idx]
        if s_den > 0.0:
            boot_vals.append(s_num / s_den)

    boot_vals.sort()
    return {
        "point": point,
        "ci95_low": _quantile_sorted(boot_vals, 0.025),
        "ci95_high": _quantile_sorted(boot_vals, 0.975),
        "n_clusters": n_clusters,
        "n_resamples": n_resamples,
        "valid_resamples": len(boot_vals),
        "seed": seed,
        "small_cluster_warning": small_warning,
    }


def _category_kind(box: ScorerBox) -> str:
    """Classify a submitted box into fine_exact | detector_coarse | class_agnostic.

    Unambiguous 1-to-1 detector leaf labels resolved to an exact nuScenes 23-class name
    (e.g. ``vehicle.car``) are evaluated as ``fine_exact``. Ambiguous coarse parent labels
    (``pedestrian``, ``bus``, or any ``detector_coarse`` label not matching a leaf category)
    are routed strictly to ``detector_coarse`` and NEVER counted as exact fine-class TP.
    """
    if box.granularity == "class_agnostic" or box.native_category in CLASS_AGNOSTIC_LABELS:
        return "class_agnostic"
    if box.native_category in AMBIGUOUS_COARSE_LABELS:
        return "detector_coarse"
    if box.granularity == "detector_coarse" and box.native_category not in ALL_23_NUSCENES_CATEGORIES:
        return "detector_coarse"
    return "fine_exact"


def _coarse_matches_fine(coarse_label: str, fine_gt_category: str) -> bool:
    children = COARSE_PARENT_TO_FINE_CHILDREN.get(coarse_label.strip().lower())
    if children is None:
        return False
    return fine_gt_category in children


def _compute_lifecycle_metrics(
    gt_track_frames: Mapping[tuple[str, str], list[int]],
    pred_track_frames: Mapping[tuple[str, str], list[int]],
    matched_gt_history: Mapping[tuple[str, str], list[tuple[int, str]]],
    matched_pred_history: Mapping[tuple[str, str], list[tuple[int, str]]],
) -> dict[str, Any]:
    """Compute ID switches, fragmentation (track breaks), birth errors, and exit errors."""
    id_switches = 0
    pred_id_switches = 0
    fragmentation = 0
    birth_error_count = 0
    exit_error_count = 0
    late_births = 0
    early_pred_births = 0
    premature_exits = 0
    lingering_pred_exits = 0
    never_matched_gt_tracks = 0
    birth_delays: list[int] = []
    exit_earlies: list[int] = []
    id_switch_examples: list[dict[str, Any]] = []

    for key, gt_frames_raw in sorted(gt_track_frames.items()):
        scene_token, gt_tid = key
        gt_frames = sorted(set(gt_frames_raw))
        if not gt_frames:
            continue
        hist = sorted(matched_gt_history.get(key, ()), key=lambda item: item[0])
        if not hist:
            never_matched_gt_tracks += 1
            continue

        matched_frame_map = {f: pid for f, pid in hist}
        matched_frames_sorted = [f for f, _ in hist]

        # ID switches along GT track
        prev_pid: str | None = None
        prev_f: int | None = None
        for f, pid in hist:
            if prev_pid is not None and pid != prev_pid:
                id_switches += 1
                if len(id_switch_examples) < 25:
                    id_switch_examples.append(
                        {
                            "scene_token": scene_token,
                            "gt_track_id": gt_tid,
                            "from_frame": prev_f,
                            "to_frame": f,
                            "from_pred_track_id": prev_pid,
                            "to_pred_track_id": pid,
                        }
                    )
            prev_pid = pid
            prev_f = f

        # Fragmentation: number of unmatched runs strictly between first matched & last matched frame
        first_m = matched_frames_sorted[0]
        last_m = matched_frames_sorted[-1]
        in_gap = False
        for gf in gt_frames:
            if gf < first_m or gf > last_m:
                continue
            if gf in matched_frame_map:
                if in_gap:
                    fragmentation += 1
                    in_gap = False
            else:
                in_gap = True

        # Birth & exit errors
        gt_first = gt_frames[0]
        gt_last = gt_frames[-1]
        first_pid = hist[0][1]
        last_pid = hist[-1][1]
        pred_first_frames = pred_track_frames.get((scene_token, first_pid), [first_m])
        pred_last_frames = pred_track_frames.get((scene_token, last_pid), [last_m])
        pred_first = min(pred_first_frames)
        pred_last = max(pred_last_frames)

        birth_delay = first_m - gt_first
        birth_delays.append(birth_delay)
        early_birth = max(0, gt_first - pred_first)
        if birth_delay > 0:
            late_births += 1
        if early_birth > 0:
            early_pred_births += 1
        if birth_delay != 0 or early_birth > 0:
            birth_error_count += 1

        exit_early = gt_last - last_m
        exit_earlies.append(exit_early)
        lingering = max(0, pred_last - gt_last)
        if exit_early > 0:
            premature_exits += 1
        if lingering > 0:
            lingering_pred_exits += 1
        if exit_early != 0 or lingering > 0:
            exit_error_count += 1

    # Predicted-track-side ID switches (one pred track hopping between different GT tracks)
    for key, phist_raw in sorted(matched_pred_history.items()):
        phist = sorted(phist_raw, key=lambda item: item[0])
        prev_gid: str | None = None
        for _, gid in phist:
            if prev_gid is not None and gid != prev_gid:
                pred_id_switches += 1
            prev_gid = gid

    n_gt_tracks = len(gt_track_frames)
    n_matched_tracks = n_gt_tracks - never_matched_gt_tracks
    return {
        "n_gt_tracks": n_gt_tracks,
        "n_matched_gt_tracks": n_matched_tracks,
        "n_never_matched_gt_tracks": never_matched_gt_tracks,
        "id_switches": id_switches,
        "pred_id_switches": pred_id_switches,
        "fragmentation": fragmentation,
        "birth_errors": birth_error_count,
        "exit_errors": exit_error_count,
        "n_late_births": late_births,
        "n_early_pred_births": early_pred_births,
        "n_premature_exits": premature_exits,
        "n_lingering_pred_exits": lingering_pred_exits,
        "mean_birth_delay_frames": (sum(birth_delays) / len(birth_delays)) if birth_delays else None,
        "max_birth_delay_frames": max(birth_delays) if birth_delays else None,
        "mean_exit_early_frames": (sum(exit_earlies) / len(exit_earlies)) if exit_earlies else None,
        "max_exit_early_frames": max(exit_earlies) if exit_earlies else None,
        "id_switch_examples": id_switch_examples[:10],
    }


# ---------------------------------------------------------------------------
# Tiers 1-3: Whole-Scene / Per-Class Detection, Association & Export Evaluator
# ---------------------------------------------------------------------------


def evaluate_detection_and_tracking_tier(
    submitted_boxes: Sequence[ScorerBox],
    gt_boxes: Sequence[ScorerBox],
    *,
    tier: str,
    split_name: str,
    iou_threshold: float = PRIMARY_IOU_3D_THRESHOLD,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    extra_disclosure: Mapping[str, Any] | None = None,
    force_full_3d: bool = False,
    max_examples: int = 20,
) -> dict[str, Any]:
    """Evaluate Tiers 1 (`automatic_proposals`), 2 (`accepted_automatic_output`), or 3 (`human_assisted_export`).

    Performs deterministic optimal 1-to-1 matching per `(scene, frame, native_class)` at
    unrounded `IoU >= 0.95`, tracking all 23 native nuScenes categories, misses, extras,
    wrong-class, duplicates, coarse parent matches (NEVER counted as exact fine TP),
    class-agnostic geometric matches, lifecycle errors, and scene-clustered bootstrap CIs.
    """
    if tier not in ("automatic_proposals", "accepted_automatic_output", "human_assisted_export"):
        raise ValueError(
            f"Expected tier in ('automatic_proposals', 'accepted_automatic_output', "
            f"'human_assisted_export'), got {tier!r}"
        )

    gt_rp_audit = verify_roll_pitch_convention(gt_boxes)
    sub_rp_audit = verify_roll_pitch_convention(submitted_boxes)
    use_full_3d = force_full_3d or (not gt_rp_audit["upright_scorer_valid"]) or (not sub_rp_audit["upright_scorer_valid"])

    # Determine full category inventory: always include all 23 nuScenes categories + any custom fine classes
    extra_cats = sorted(
        {
            b.native_category
            for b in gt_boxes
            if b.native_category not in ALL_23_NUSCENES_CATEGORIES
        }
        | {
            b.native_category
            for b in submitted_boxes
            if _category_kind(b) == "fine_exact" and b.native_category not in ALL_23_NUSCENES_CATEGORIES
        }
    )
    all_categories: tuple[str, ...] = ALL_23_NUSCENES_CATEGORIES + tuple(extra_cats)

    # Index boxes by (scene_token, frame_index)
    gt_by_sf: dict[tuple[str, int], list[ScorerBox]] = defaultdict(list)
    sub_by_sf: dict[tuple[str, int], list[ScorerBox]] = defaultdict(list)
    scene_name_by_token: dict[str, str] = {}

    for g in gt_boxes:
        gt_by_sf[(g.scene_token, g.frame_index)].append(g)
        scene_name_by_token[g.scene_token] = g.scene_name
    for p in submitted_boxes:
        sub_by_sf[(p.scene_token, p.frame_index)].append(p)
        scene_name_by_token.setdefault(p.scene_token, p.scene_name)

    all_sfs = sorted(set(gt_by_sf.keys()) | set(sub_by_sf.keys()))
    all_scene_tokens = sorted(scene_name_by_token.keys())

    # Per-class accumulators
    cls_acc: dict[str, dict[str, Any]] = {}
    for cat in all_categories:
        cls_acc[cat] = {
            "eligible_gt": 0,
            "submitted_boxes": 0,
            "matched_at_095": 0,
            "matched_gt_095": 0,
            "matched_c10_strict": 0,
            "matched_bev_070": 0,
            "matched_at_050_diag": 0,
            "misses": 0,
            "extras": 0,
            "duplicates_at_050": 0,
            "duplicates_at_095": 0,
            "wrong_class_at_050": 0,
            "wrong_class_at_095": 0,
            "low_iou_same_class_at_050": 0,
            "pure_background_fp": 0,
            "matched_ious_3d": [],
            "matched_bev_ious": [],
            "matched_xyz_errs": [],
            "matched_yaw_errs": [],
            "gt_tracks": set(),
            "sub_tracks": set(),
            "gt_scenes": set(),
            "sub_scenes": set(),
            "scene_recall_nd": defaultdict(lambda: [0.0, 0.0]),
            "scene_prec_nd": defaultdict(lambda: [0.0, 0.0]),
            "gt_track_frames": defaultdict(list),
            "pred_track_frames": defaultdict(list),
            "matched_gt_hist_095": defaultdict(list),
            "matched_pred_hist_095": defaultdict(list),
            "matched_gt_hist_050": defaultdict(list),
            "matched_pred_hist_050": defaultdict(list),
        }

    # Global accumulators
    agg_scene_recall_nd: dict[str, list[float]] = {st: [0.0, 0.0] for st in all_scene_tokens}
    agg_scene_prec_nd: dict[str, list[float]] = {st: [0.0, 0.0] for st in all_scene_tokens}
    agg_gt_track_frames: dict[tuple[str, str], list[int]] = defaultdict(list)
    agg_pred_track_frames: dict[tuple[str, str], list[int]] = defaultdict(list)
    agg_matched_gt_hist_095: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    agg_matched_pred_hist_095: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    agg_matched_gt_hist_050: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    agg_matched_pred_hist_050: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)

    # Separate tracking for detector_coarse and class_agnostic (NEVER counted as fine TP!)
    coarse_submitted_total = 0
    coarse_matches_095_total = 0
    coarse_matches_050_total = 0
    coarse_by_label: dict[str, dict[str, int]] = defaultdict(
        lambda: {"submitted": 0, "matches_at_095": 0, "matches_at_050": 0}
    )
    agnostic_submitted_total = 0
    agnostic_matches_095_total = 0
    agnostic_matches_050_total = 0

    success_examples: list[dict[str, Any]] = []
    failure_examples: list[dict[str, Any]] = []

    for stoken, fidx in all_sfs:
        sname = scene_name_by_token[stoken]
        frame_gts = gt_by_sf.get((stoken, fidx), [])
        frame_subs = sub_by_sf.get((stoken, fidx), [])

        # Partition submitted boxes into fine_exact, detector_coarse, class_agnostic
        fine_subs_by_cat: dict[str, list[ScorerBox]] = defaultdict(list)
        coarse_subs_by_label: dict[str, list[ScorerBox]] = defaultdict(list)
        agnostic_subs: list[ScorerBox] = []

        for p in frame_subs:
            kind = _category_kind(p)
            agg_pred_track_frames[(stoken, p.track_id)].append(fidx)
            agg_scene_prec_nd[stoken][1] += 1.0
            if kind == "fine_exact":
                fine_subs_by_cat[p.native_category].append(p)
            elif kind == "detector_coarse":
                coarse_subs_by_label[p.native_category].append(p)
                coarse_submitted_total += 1
                coarse_by_label[p.native_category]["submitted"] += 1
            else:
                agnostic_subs.append(p)
                agnostic_submitted_total += 1

        gts_by_cat: dict[str, list[ScorerBox]] = defaultdict(list)
        for g in frame_gts:
            gts_by_cat[g.native_category].append(g)
            agg_gt_track_frames[(stoken, g.track_id)].append(fidx)
            agg_scene_recall_nd[stoken][1] += 1.0

        # Track matched GT boxes per class so we can diagnose duplicates vs wrong_class
        matched_gt_boxes_by_cat: dict[str, list[ScorerBox]] = defaultdict(list)
        unmatched_gt_boxes_by_cat: dict[str, list[ScorerBox]] = defaultdict(list)
        unmatched_fine_preds: list[ScorerBox] = []

        active_cats = sorted(set(gts_by_cat.keys()) | set(fine_subs_by_cat.keys()))
        for cat in active_cats:
            c_acc = cls_acc[cat]
            c_gts = gts_by_cat.get(cat, [])
            c_subs = fine_subs_by_cat.get(cat, [])

            c_acc["eligible_gt"] += len(c_gts)
            c_acc["submitted_boxes"] += len(c_subs)
            c_acc["scene_recall_nd"][stoken][1] += float(len(c_gts))
            c_acc["scene_prec_nd"][stoken][1] += float(len(c_subs))

            for g in c_gts:
                c_acc["gt_tracks"].add((stoken, g.track_id))
                c_acc["gt_scenes"].add(stoken)
                c_acc["gt_track_frames"][(stoken, g.track_id)].append(fidx)
            for p in c_subs:
                c_acc["sub_tracks"].add((stoken, p.track_id))
                c_acc["sub_scenes"].add(stoken)
                c_acc["pred_track_frames"][(stoken, p.track_id)].append(fidx)

            # Primary optimal 1-to-1 matching at IoU >= 0.95 (unrounded)
            m095 = optimal_one_to_one_match(
                c_subs,
                c_gts,
                iou_threshold=iou_threshold,
                force_full_3d=use_full_3d,
            )
            n_tp = len(m095.matches)
            c_acc["matched_at_095"] += n_tp
            c_acc["misses"] += len(m095.unmatched_gt_indices)
            c_acc["extras"] += len(m095.unmatched_pred_indices)
            c_acc["scene_recall_nd"][stoken][0] += float(n_tp)
            c_acc["scene_prec_nd"][stoken][0] += float(n_tp)
            agg_scene_recall_nd[stoken][0] += float(n_tp)
            agg_scene_prec_nd[stoken][0] += float(n_tp)

            for mp in m095.matches:
                sc = mp.score
                if sc.pass_iou_095_gt:
                    c_acc["matched_gt_095"] += 1
                if sc.pass_c10_strict:
                    c_acc["matched_c10_strict"] += 1
                if sc.pass_bev_070:
                    c_acc["matched_bev_070"] += 1
                c_acc["matched_ious_3d"].append(sc.iou_3d)
                c_acc["matched_bev_ious"].append(sc.bev_iou)
                c_acc["matched_xyz_errs"].append(sc.xyz_err_m)
                c_acc["matched_yaw_errs"].append(sc.yaw_err_deg)
                c_acc["matched_gt_hist_095"][(stoken, mp.gt_track_id)].append((fidx, mp.pred_track_id))
                c_acc["matched_pred_hist_095"][(stoken, mp.pred_track_id)].append((fidx, mp.gt_track_id))
                agg_matched_gt_hist_095[(stoken, mp.gt_track_id)].append((fidx, mp.pred_track_id))
                agg_matched_pred_hist_095[(stoken, mp.pred_track_id)].append((fidx, mp.gt_track_id))
                matched_gt_boxes_by_cat[cat].append(c_gts[mp.gt_index])

                if len(success_examples) < max_examples * 3:
                    success_examples.append(
                        {
                            "scene_name": sname,
                            "frame_index": fidx,
                            "native_category": cat,
                            "gt_track_id": mp.gt_track_id,
                            "pred_track_id": mp.pred_track_id,
                            "iou_3d": sc.iou_3d,
                            "xyz_err_m": sc.xyz_err_m,
                            "yaw_err_deg": sc.yaw_err_deg,
                            "tier": tier,
                        }
                    )

            for gi in m095.unmatched_gt_indices:
                unmatched_gt_boxes_by_cat[cat].append(c_gts[gi])
            for pi in m095.unmatched_pred_indices:
                unmatched_fine_preds.append(c_subs[pi])

            # Diagnostic matching at IoU >= 0.50 (for localization & lifecycle tracking visibility)
            if c_subs and c_gts:
                m050 = optimal_one_to_one_match(
                    c_subs,
                    c_gts,
                    iou_threshold=DIAGNOSTIC_MATCH_IOU_MIN,
                    force_full_3d=use_full_3d,
                )
                c_acc["matched_at_050_diag"] += len(m050.matches)
                for mp in m050.matches:
                    c_acc["matched_gt_hist_050"][(stoken, mp.gt_track_id)].append((fidx, mp.pred_track_id))
                    c_acc["matched_pred_hist_050"][(stoken, mp.pred_track_id)].append((fidx, mp.gt_track_id))
                    agg_matched_gt_hist_050[(stoken, mp.gt_track_id)].append((fidx, mp.pred_track_id))
                    agg_matched_pred_hist_050[(stoken, mp.pred_track_id)].append((fidx, mp.gt_track_id))

        # Diagnose every unmatched fine submitted box: duplicate vs wrong_class vs low_iou_same_class vs background FP
        for p in unmatched_fine_preds:
            c_acc = cls_acc[p.native_category]
            # 1. Duplicate: overlaps an already-matched GT of same native class
            best_dup_iou = 0.0
            best_dup_gt: ScorerBox | None = None
            for mg in matched_gt_boxes_by_cat.get(p.native_category, ()):
                iou_v, _ = box_3d_iou_auto(p, mg, force_full_3d=use_full_3d)
                if iou_v > best_dup_iou:
                    best_dup_iou = iou_v
                    best_dup_gt = mg

            if best_dup_iou >= DUPLICATE_IOU_MIN:
                c_acc["duplicates_at_050"] += 1
                if best_dup_iou >= iou_threshold:
                    c_acc["duplicates_at_095"] += 1
                if len(failure_examples) < max_examples * 4:
                    failure_examples.append(
                        {
                            "failure_type": "duplicate",
                            "scene_name": sname,
                            "frame_index": fidx,
                            "native_category": p.native_category,
                            "pred_track_id": p.track_id,
                            "gt_track_id": best_dup_gt.track_id if best_dup_gt else None,
                            "iou_3d": best_dup_iou,
                            "tier": tier,
                        }
                    )
                continue

            # 2. Wrong-class: overlaps a DIFFERENT-class GT box at IoU >= 0.50 (or >= 0.95)
            best_wc_iou = 0.0
            best_wc_gt: ScorerBox | None = None
            for g in frame_gts:
                if g.native_category == p.native_category:
                    continue
                iou_v, _ = box_3d_iou_auto(p, g, force_full_3d=use_full_3d)
                if iou_v > best_wc_iou:
                    best_wc_iou = iou_v
                    best_wc_gt = g

            # 3. Low-IoU same-class: overlaps an unmatched same-class GT box at 0.50 <= IoU < 0.95
            best_same_iou = 0.0
            best_same_gt: ScorerBox | None = None
            for ug in unmatched_gt_boxes_by_cat.get(p.native_category, ()):
                iou_v, _ = box_3d_iou_auto(p, ug, force_full_3d=use_full_3d)
                if iou_v > best_same_iou:
                    best_same_iou = iou_v
                    best_same_gt = ug

            if best_wc_iou >= WRONG_CLASS_IOU_MIN and best_wc_iou >= best_same_iou:
                c_acc["wrong_class_at_050"] += 1
                if best_wc_iou >= iou_threshold:
                    c_acc["wrong_class_at_095"] += 1
                if len(failure_examples) < max_examples * 4:
                    failure_examples.append(
                        {
                            "failure_type": "wrong_class",
                            "scene_name": sname,
                            "frame_index": fidx,
                            "pred_category": p.native_category,
                            "gt_category": best_wc_gt.native_category if best_wc_gt else None,
                            "pred_track_id": p.track_id,
                            "gt_track_id": best_wc_gt.track_id if best_wc_gt else None,
                            "iou_3d": best_wc_iou,
                            "tier": tier,
                        }
                    )
            elif best_same_iou >= DIAGNOSTIC_MATCH_IOU_MIN:
                c_acc["low_iou_same_class_at_050"] += 1
                if len(failure_examples) < max_examples * 4:
                    failure_examples.append(
                        {
                            "failure_type": "localization_below_095",
                            "scene_name": sname,
                            "frame_index": fidx,
                            "native_category": p.native_category,
                            "pred_track_id": p.track_id,
                            "gt_track_id": best_same_gt.track_id if best_same_gt else None,
                            "iou_3d": best_same_iou,
                            "tier": tier,
                        }
                    )
            else:
                c_acc["pure_background_fp"] += 1

        # Separate coarse parent match evaluation (NEVER added to exact fine-class TP!)
        for coarse_lbl, c_boxes in sorted(coarse_subs_by_label.items()):
            compatible_gts = [g for g in frame_gts if _coarse_matches_fine(coarse_lbl, g.native_category)]
            if not compatible_gts:
                continue
            cm095 = optimal_one_to_one_match(
                c_boxes, compatible_gts, iou_threshold=iou_threshold, force_full_3d=use_full_3d
            )
            cm050 = optimal_one_to_one_match(
                c_boxes, compatible_gts, iou_threshold=DIAGNOSTIC_MATCH_IOU_MIN, force_full_3d=use_full_3d
            )
            coarse_matches_095_total += len(cm095.matches)
            coarse_matches_050_total += len(cm050.matches)
            coarse_by_label[coarse_lbl]["matches_at_095"] += len(cm095.matches)
            coarse_by_label[coarse_lbl]["matches_at_050"] += len(cm050.matches)

        # Separate class-agnostic geometric match evaluation (NEVER added to exact fine-class TP!)
        if agnostic_subs and frame_gts:
            am095 = optimal_one_to_one_match(
                agnostic_subs, frame_gts, iou_threshold=iou_threshold, force_full_3d=use_full_3d
            )
            am050 = optimal_one_to_one_match(
                agnostic_subs, frame_gts, iou_threshold=DIAGNOSTIC_MATCH_IOU_MIN, force_full_3d=use_full_3d
            )
            agnostic_matches_095_total += len(am095.matches)
            agnostic_matches_050_total += len(am050.matches)

    # Summarize per-class results across all 23 categories (+ any custom)
    per_class: dict[str, dict[str, Any]] = {}
    unsupported_classes: list[str] = []
    zero_support_classes: list[str] = []
    rare_support_classes: list[str] = []

    tot_gt = 0
    tot_fine_sub = 0
    tot_tp_095 = 0
    tot_tp_gt_095 = 0
    tot_tp_c10 = 0
    tot_tp_bev070 = 0
    tot_tp_050_diag = 0
    tot_misses = 0
    tot_extras_fine = 0
    tot_dup_050 = 0
    tot_dup_095 = 0
    tot_wc_050 = 0
    tot_wc_095 = 0
    tot_low_iou = 0
    tot_bg_fp = 0

    for cat in all_categories:
        c = cls_acc[cat]
        n_gt = c["eligible_gt"]
        n_sub = c["submitted_boxes"]
        tp = c["matched_at_095"]
        rec = (tp / n_gt) if n_gt > 0 else None
        prec = (tp / n_sub) if n_sub > 0 else None
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0.0) else (0.0 if (prec is not None and rec is not None) else None)

        n_gt_tracks = len(c["gt_tracks"])
        n_gt_scenes = len(c["gt_scenes"])
        sflags = _support_flags(n_boxes=n_gt, n_tracks=n_gt_tracks, n_scenes=n_gt_scenes)
        unsupported = n_gt > 0 and n_sub == 0
        if unsupported:
            unsupported_classes.append(cat)
        if sflags["zero_support"]:
            zero_support_classes.append(cat)
        elif sflags["rare_support"]:
            rare_support_classes.append(cat)

        lc_095 = _compute_lifecycle_metrics(
            c["gt_track_frames"],
            c["pred_track_frames"],
            c["matched_gt_hist_095"],
            c["matched_pred_hist_095"],
        )
        lc_050 = _compute_lifecycle_metrics(
            c["gt_track_frames"],
            c["pred_track_frames"],
            c["matched_gt_hist_050"],
            c["matched_pred_hist_050"],
        )

        rec_ci = scene_clustered_ratio_bootstrap(
            {k: (v[0], v[1]) for k, v in c["scene_recall_nd"].items()},
            seed=bootstrap_seed,
            n_resamples=bootstrap_resamples,
        )
        prec_ci = scene_clustered_ratio_bootstrap(
            {k: (v[0], v[1]) for k, v in c["scene_prec_nd"].items()},
            seed=bootstrap_seed,
            n_resamples=bootstrap_resamples,
        )

        ious_sorted = sorted(c["matched_ious_3d"])
        per_class[cat] = {
            "native_category": cat,
            "family": CATEGORY_FAMILY_MAP.get(cat, "other"),
            "eligible_gt": n_gt,
            "submitted_boxes": n_sub,
            "unique_class_matched_gt_at_095": tp,
            "recall_at_095": rec,
            "precision_at_095": prec,
            "f1_at_095": f1,
            "recall_at_095_scene_ci95": {
                "ci95_low": rec_ci["ci95_low"],
                "ci95_high": rec_ci["ci95_high"],
                "n_clusters": rec_ci["n_clusters"],
                "small_cluster_warning": rec_ci["small_cluster_warning"],
            },
            "precision_at_095_scene_ci95": {
                "ci95_low": prec_ci["ci95_low"],
                "ci95_high": prec_ci["ci95_high"],
                "n_clusters": prec_ci["n_clusters"],
                "small_cluster_warning": prec_ci["small_cluster_warning"],
            },
            "matched_pass_iou_095_gt": c["matched_gt_095"],
            "matched_pass_c10_strict": c["matched_c10_strict"],
            "matched_pass_bev_070": c["matched_bev_070"],
            "diagnostic_matched_at_050": c["matched_at_050_diag"],
            "diagnostic_recall_at_050": (c["matched_at_050_diag"] / n_gt) if n_gt > 0 else None,
            "misses": c["misses"],
            "extras": c["extras"],
            "duplicates_at_050": c["duplicates_at_050"],
            "duplicates_at_095": c["duplicates_at_095"],
            "wrong_class_at_050": c["wrong_class_at_050"],
            "wrong_class_at_095": c["wrong_class_at_095"],
            "low_iou_same_class_at_050": c["low_iou_same_class_at_050"],
            "pure_background_fp": c["pure_background_fp"],
            "mean_matched_iou_3d": (sum(ious_sorted) / len(ious_sorted)) if ious_sorted else None,
            "median_matched_iou_3d": _quantile_sorted(ious_sorted, 0.5),
            "sample_sizes": {
                "n_gt_boxes": n_gt,
                "n_gt_tracks": n_gt_tracks,
                "n_gt_scenes": n_gt_scenes,
                "n_submitted_boxes": n_sub,
                "n_submitted_tracks": len(c["sub_tracks"]),
            },
            "unsupported_by_submission": unsupported,
            **sflags,
            "lifecycle_at_095": lc_095,
            "lifecycle_at_050_diagnostic": lc_050,
        }

        tot_gt += n_gt
        tot_fine_sub += n_sub
        tot_tp_095 += tp
        tot_tp_gt_095 += c["matched_gt_095"]
        tot_tp_c10 += c["matched_c10_strict"]
        tot_tp_bev070 += c["matched_bev_070"]
        tot_tp_050_diag += c["matched_at_050_diag"]
        tot_misses += c["misses"]
        tot_extras_fine += c["extras"]
        tot_dup_050 += c["duplicates_at_050"]
        tot_dup_095 += c["duplicates_at_095"]
        tot_wc_050 += c["wrong_class_at_050"]
        tot_wc_095 += c["wrong_class_at_095"]
        tot_low_iou += c["low_iou_same_class_at_050"]
        tot_bg_fp += c["pure_background_fp"]

    tot_all_sub = tot_fine_sub + coarse_submitted_total + agnostic_submitted_total
    tot_extras_all = tot_extras_fine + coarse_submitted_total + agnostic_submitted_total
    agg_rec = (tot_tp_095 / tot_gt) if tot_gt > 0 else None
    agg_prec = (tot_tp_095 / tot_all_sub) if tot_all_sub > 0 else None
    agg_f1 = (
        (2.0 * agg_prec * agg_rec / (agg_prec + agg_rec))
        if (agg_prec is not None and agg_rec is not None and (agg_prec + agg_rec) > 0.0)
        else (0.0 if (agg_prec is not None and agg_rec is not None) else None)
    )

    agg_rec_ci = scene_clustered_ratio_bootstrap(
        {k: (v[0], v[1]) for k, v in agg_scene_recall_nd.items()},
        seed=bootstrap_seed,
        n_resamples=bootstrap_resamples,
    )
    agg_prec_ci = scene_clustered_ratio_bootstrap(
        {k: (v[0], v[1]) for k, v in agg_scene_prec_nd.items()},
        seed=bootstrap_seed,
        n_resamples=bootstrap_resamples,
    )

    agg_lc_095 = _compute_lifecycle_metrics(
        agg_gt_track_frames,
        agg_pred_track_frames,
        agg_matched_gt_hist_095,
        agg_matched_pred_hist_095,
    )
    agg_lc_050 = _compute_lifecycle_metrics(
        agg_gt_track_frames,
        agg_pred_track_frames,
        agg_matched_gt_hist_050,
        agg_matched_pred_hist_050,
    )

    agg_support = _support_flags(
        n_boxes=tot_gt,
        n_tracks=len(agg_gt_track_frames),
        n_scenes=len({g.scene_token for g in gt_boxes}),
    )

    # Sort examples deterministically for reporting
    success_examples.sort(key=lambda e: (-float(e["iou_3d"]), e["scene_name"], e["frame_index"]))
    failure_examples.sort(key=lambda e: (e["failure_type"], -float(e["iou_3d"]), e["scene_name"], e["frame_index"]))

    disclosure = dict(DATASET_SPLIT_DISCLOSURES.get(split_name, {"split": split_name}))
    if extra_disclosure:
        disclosure.update(extra_disclosure)

    return {
        "evaluation_tier": tier,
        "split": split_name,
        "primary_threshold": {
            "metric": "pass_iou_095_gte",
            "comparison": "iou_3d >= 0.95 (unrounded float64)",
            "value": float(iou_threshold),
        },
        "roll_pitch_audit": {
            "gt": gt_rp_audit,
            "submitted": sub_rp_audit,
            "scorer_used": "full_oriented_box_3d_iou" if use_full_3d else "upright_box_3d_iou",
        },
        "disclosure": disclosure,
        "aggregate": {
            "eligible_gt": tot_gt,
            "all_submitted_boxes": tot_all_sub,
            "exact_fine_submitted_boxes": tot_fine_sub,
            "unique_class_matched_gt_at_095": tot_tp_095,
            "recall_at_095": agg_rec,
            "precision_at_095": agg_prec,
            "f1_at_095": agg_f1,
            "recall_at_095_scene_ci95": agg_rec_ci,
            "precision_at_095_scene_ci95": agg_prec_ci,
            "matched_pass_iou_095_gt": tot_tp_gt_095,
            "matched_pass_c10_strict": tot_tp_c10,
            "matched_pass_bev_070": tot_tp_bev070,
            "diagnostic_matched_at_050": tot_tp_050_diag,
            "diagnostic_recall_at_050": (tot_tp_050_diag / tot_gt) if tot_gt > 0 else None,
            "misses": tot_misses,
            "extras": tot_extras_all,
            "extras_fine_only": tot_extras_fine,
            "duplicates_at_050": tot_dup_050,
            "duplicates_at_095": tot_dup_095,
            "wrong_class_at_050": tot_wc_050,
            "wrong_class_at_095": tot_wc_095,
            "low_iou_same_class_at_050": tot_low_iou,
            "pure_background_fp": tot_bg_fp,
            "coarse_parent_matches": {
                "note": "NEVER counted as exact fine-class TP in recall_at_095 or precision_at_095.",
                "submitted_coarse_boxes": coarse_submitted_total,
                "matches_at_095": coarse_matches_095_total,
                "matches_at_050": coarse_matches_050_total,
                "by_coarse_label": dict(sorted(coarse_by_label.items())),
            },
            "class_agnostic_geometric_matches": {
                "note": "NEVER counted as exact fine-class TP; requires human categorization.",
                "submitted_class_agnostic_boxes": agnostic_submitted_total,
                "matches_at_095": agnostic_matches_095_total,
                "matches_at_050": agnostic_matches_050_total,
            },
            "lifecycle_at_095": agg_lc_095,
            "lifecycle_at_050_diagnostic": agg_lc_050,
            "unsupported_classes": unsupported_classes,
            "unsupported_classes_count": len(unsupported_classes),
            "zero_support_classes": zero_support_classes,
            "rare_support_classes": rare_support_classes,
            "sample_sizes": {
                "n_gt_boxes": tot_gt,
                "n_gt_tracks": len(agg_gt_track_frames),
                "n_gt_scenes": len({g.scene_token for g in gt_boxes}),
                "n_submitted_boxes": tot_all_sub,
            },
            **agg_support,
        },
        "per_class": per_class,
        "selected_examples": {
            "successes": success_examples[:max_examples],
            "failures": failure_examples[:max_examples],
        },
    }


# ---------------------------------------------------------------------------
# Tier 4: Anchor-Conditioned Interpolation Evaluator (STRICT Anchor Exclusion)
# ---------------------------------------------------------------------------


def _is_manual_anchor_box(box: ScorerBox, excluded_frames: set[int]) -> bool:
    if box.frame_index in excluded_frames:
        return True
    if box.confirmed_anchor:
        return True
    if box.source_kind in ("confirmed_anchor", "keyframe"):
        return True
    return False


def evaluate_anchor_conditioned_interpolation(
    windows: Sequence[InterpolationWindowInput],
    *,
    split_name: str,
    predictor_name: str,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    extra_disclosure: Mapping[str, Any] | None = None,
    force_full_3d: bool = False,
    strict_reject_anchor_inputs: bool = False,
    max_examples: int = 20,
) -> dict[str, Any]:
    """Evaluate Tier 4 (`anchor_conditioned_interpolation`) strictly excluding manual anchors.

    Reports BOTH `all_interior_frames_pass` window pass rates AND `per_box` fractions at:
      - Primary: `pass_iou_095_gte` (`iou_3d >= 0.95`, unrounded)
      - Historical: `pass_iou_095_gt` (`iou_3d > 0.95`, unrounded)
      - Frozen C10 Strict: `pass_c10_strict` (`xyz_err <= 0.30 and yaw_err_deg <= 5.0 and iou_3d >= 0.70`)
      - BEV@0.70: `pass_bev_070` (`bev_iou >= 0.70`)
    along with `[n_boxes, n_windows, n_tracks, n_scenes]`, scene-clustered bootstrap 95% CIs
    (`seed=20261208`, `B=2000`), and explicit `zero_support` / `rare_support` / `small_cluster_warning`.
    """
    extra_cats = sorted(
        {
            w.native_category
            for w in windows
            if w.native_category not in ALL_23_NUSCENES_CATEGORIES
        }
    )
    all_categories: tuple[str, ...] = ALL_23_NUSCENES_CATEGORIES + tuple(extra_cats)

    def _new_bucket() -> dict[str, Any]:
        return {
            "n_boxes": 0,
            "n_missing_preds": 0,
            "n_windows": 0,
            "tracks": set(),
            "scenes": set(),
            "box_pass_095_gte": 0,
            "box_pass_095_gt": 0,
            "box_pass_c10_strict": 0,
            "box_pass_bev_070": 0,
            "win_all_pass_095_gte": 0,
            "win_all_pass_095_gt": 0,
            "win_all_pass_c10_strict": 0,
            "win_all_pass_bev_070": 0,
            "ious_3d": [],
            "bev_ious": [],
            "xyz_errs": [],
            "yaw_errs": [],
            "gaps_s": [],
            "scene_box_095_gte": defaultdict(lambda: [0.0, 0.0]),
            "scene_box_095_gt": defaultdict(lambda: [0.0, 0.0]),
            "scene_box_c10": defaultdict(lambda: [0.0, 0.0]),
            "scene_box_bev070": defaultdict(lambda: [0.0, 0.0]),
            "scene_win_095_gte": defaultdict(lambda: [0.0, 0.0]),
            "scene_win_095_gt": defaultdict(lambda: [0.0, 0.0]),
            "scene_win_c10": defaultdict(lambda: [0.0, 0.0]),
            "scene_win_bev070": defaultdict(lambda: [0.0, 0.0]),
        }

    overall_bucket = _new_bucket()
    by_class: dict[str, dict[str, Any]] = {cat: _new_bucket() for cat in all_categories}
    by_family: dict[str, dict[str, Any]] = {
        fam: _new_bucket() for fam in ("stationary", "road_vehicle", "vru", "other")
    }

    excluded_pred_anchors = 0
    excluded_gt_anchors = 0
    scored_interior_frames_checked = 0
    roll_pitch_boxes_gt: list[ScorerBox] = []
    roll_pitch_boxes_pred: list[ScorerBox] = []

    window_success_examples: list[dict[str, Any]] = []
    window_failure_examples: list[dict[str, Any]] = []

    for win in windows:
        excluded_frames = set(win.anchor_frame_indices) | {
            int(win.left_anchor_frame),
            int(win.right_anchor_frame),
        }

        interior_gts: list[ScorerBox] = []
        for g in win.gt_boxes:
            if g.frame_index in excluded_frames or g.confirmed_anchor:
                if strict_reject_anchor_inputs:
                    raise ValueError(
                        f"Anchor frame {g.frame_index} passed in gt_boxes for window "
                        f"{win.scene_name}/{win.track_id} [{win.left_anchor_frame}..{win.right_anchor_frame}]"
                    )
                excluded_gt_anchors += 1
                continue
            if not (win.left_anchor_frame < g.frame_index < win.right_anchor_frame):
                excluded_gt_anchors += 1
                continue
            interior_gts.append(g)

        interior_preds_by_frame: dict[int, ScorerBox] = {}
        for p in win.pred_boxes:
            if _is_manual_anchor_box(p, excluded_frames):
                if strict_reject_anchor_inputs:
                    raise ValueError(
                        f"Manual anchor frame {p.frame_index} passed in pred_boxes for window "
                        f"{win.scene_name}/{win.track_id}"
                    )
                excluded_pred_anchors += 1
                continue
            if not (win.left_anchor_frame < p.frame_index < win.right_anchor_frame):
                excluded_pred_anchors += 1
                continue
            interior_preds_by_frame[p.frame_index] = p

        if not interior_gts:
            continue

        interior_gts.sort(key=lambda g: g.frame_index)
        cat = win.native_category
        fam = CATEGORY_FAMILY_MAP.get(cat, "other")
        targets = (overall_bucket, by_class[cat], by_family[fam])

        win_all_095_gte = True
        win_all_095_gt = True
        win_all_c10 = True
        win_all_bev070 = True
        win_min_iou = 1.0
        win_sum_iou = 0.0
        win_worst_frame: int | None = None
        win_worst_xyz = 0.0
        win_worst_yaw = 0.0

        for g in interior_gts:
            # Hard invariant guard: manual anchors can NEVER enter interior score denominator
            assert g.frame_index not in excluded_frames, "Anchor frame leaked into interior scoring"
            scored_interior_frames_checked += 1
            roll_pitch_boxes_gt.append(g)

            p = interior_preds_by_frame.get(g.frame_index)
            if p is None:
                sc = PairBoxScore(
                    xy_err_m=float("inf"),
                    z_err_m=float("inf"),
                    xyz_err_m=float("inf"),
                    yaw_err_deg=180.0,
                    bev_iou=0.0,
                    iou_3d=0.0,
                    scorer_used="missing_prediction",
                    pass_iou_095_gte=False,
                    pass_iou_095_gt=False,
                    pass_c10_strict=False,
                    pass_bev_070=False,
                )
                for b in targets:
                    b["n_missing_preds"] += 1
            else:
                assert not p.confirmed_anchor, "Confirmed anchor prediction leaked into interior scoring"
                roll_pitch_boxes_pred.append(p)
                sc = score_box_pair(p, g, force_full_3d=force_full_3d)

            win_all_095_gte = win_all_095_gte and sc.pass_iou_095_gte
            win_all_095_gt = win_all_095_gt and sc.pass_iou_095_gt
            win_all_c10 = win_all_c10 and sc.pass_c10_strict
            win_all_bev070 = win_all_bev070 and sc.pass_bev_070

            win_sum_iou += sc.iou_3d
            if sc.iou_3d <= win_min_iou:
                win_min_iou = sc.iou_3d
                win_worst_frame = g.frame_index
                win_worst_xyz = sc.xyz_err_m
                win_worst_yaw = sc.yaw_err_deg

            for b in targets:
                b["n_boxes"] += 1
                if sc.pass_iou_095_gte:
                    b["box_pass_095_gte"] += 1
                    b["scene_box_095_gte"][win.scene_token][0] += 1.0
                if sc.pass_iou_095_gt:
                    b["box_pass_095_gt"] += 1
                    b["scene_box_095_gt"][win.scene_token][0] += 1.0
                if sc.pass_c10_strict:
                    b["box_pass_c10_strict"] += 1
                    b["scene_box_c10"][win.scene_token][0] += 1.0
                if sc.pass_bev_070:
                    b["box_pass_bev_070"] += 1
                    b["scene_box_bev070"][win.scene_token][0] += 1.0

                b["scene_box_095_gte"][win.scene_token][1] += 1.0
                b["scene_box_095_gt"][win.scene_token][1] += 1.0
                b["scene_box_c10"][win.scene_token][1] += 1.0
                b["scene_box_bev070"][win.scene_token][1] += 1.0
                b["ious_3d"].append(sc.iou_3d)
                b["bev_ious"].append(sc.bev_iou)
                if math.isfinite(sc.xyz_err_m):
                    b["xyz_errs"].append(sc.xyz_err_m)
                if math.isfinite(sc.yaw_err_deg):
                    b["yaw_errs"].append(sc.yaw_err_deg)

        for b in targets:
            b["n_windows"] += 1
            b["tracks"].add((win.scene_token, win.track_id))
            b["scenes"].add(win.scene_token)
            b["gaps_s"].append(float(win.gap_s))
            if win_all_095_gte:
                b["win_all_pass_095_gte"] += 1
                b["scene_win_095_gte"][win.scene_token][0] += 1.0
            if win_all_095_gt:
                b["win_all_pass_095_gt"] += 1
                b["scene_win_095_gt"][win.scene_token][0] += 1.0
            if win_all_c10:
                b["win_all_pass_c10_strict"] += 1
                b["scene_win_c10"][win.scene_token][0] += 1.0
            if win_all_bev070:
                b["win_all_pass_bev_070"] += 1
                b["scene_win_bev070"][win.scene_token][0] += 1.0

            b["scene_win_095_gte"][win.scene_token][1] += 1.0
            b["scene_win_095_gt"][win.scene_token][1] += 1.0
            b["scene_win_c10"][win.scene_token][1] += 1.0
            b["scene_win_bev070"][win.scene_token][1] += 1.0

        win_mean_iou = win_sum_iou / len(interior_gts)
        ex = {
            "scene_name": win.scene_name,
            "track_id": win.track_id,
            "native_category": cat,
            "family": fam,
            "left_anchor_frame": win.left_anchor_frame,
            "right_anchor_frame": win.right_anchor_frame,
            "gap_s": round(float(win.gap_s), 4),
            "n_interior_frames": len(interior_gts),
            "min_iou_3d": win_min_iou,
            "mean_iou_3d": win_mean_iou,
            "worst_frame_index": win_worst_frame,
            "worst_xyz_err_m": win_worst_xyz if math.isfinite(win_worst_xyz) else None,
            "worst_yaw_err_deg": win_worst_yaw,
            "all_interior_pass_095_gte": win_all_095_gte,
            "all_interior_pass_c10_strict": win_all_c10,
            "method_used": win.method_used,
            "predictor": predictor_name,
        }
        if win_all_095_gte:
            window_success_examples.append(ex)
        else:
            window_failure_examples.append(ex)

    def _summarize_bucket(b: dict[str, Any], *, label: str, family: str | None = None) -> dict[str, Any]:
        nb = b["n_boxes"]
        nw = b["n_windows"]
        nt = len(b["tracks"])
        ns = len(b["scenes"])
        sflags = _support_flags(n_boxes=nb, n_tracks=nt, n_scenes=ns, n_windows=nw)

        ious_s = sorted(b["ious_3d"])
        bevs_s = sorted(b["bev_ious"])
        xyz_s = sorted(b["xyz_errs"])
        yaw_s = sorted(b["yaw_errs"])
        gaps_s = sorted(b["gaps_s"])

        def _ci(m: Mapping[str, list[float]]) -> dict[str, Any]:
            return scene_clustered_ratio_bootstrap(
                {k: (v[0], v[1]) for k, v in m.items()},
                seed=bootstrap_seed,
                n_resamples=bootstrap_resamples,
            )

        out: dict[str, Any] = {
            "label": label,
            "sample_sizes": {
                "n_boxes": nb,
                "n_windows": nw,
                "n_tracks": nt,
                "n_scenes": ns,
                "n_missing_preds": b["n_missing_preds"],
            },
            "per_box": {
                "pass_iou_095_gte_count": b["box_pass_095_gte"],
                "pass_iou_095_gte_rate": (b["box_pass_095_gte"] / nb) if nb > 0 else None,
                "pass_iou_095_gte_scene_ci95": _ci(b["scene_box_095_gte"]),
                "pass_iou_095_gt_count": b["box_pass_095_gt"],
                "pass_iou_095_gt_rate": (b["box_pass_095_gt"] / nb) if nb > 0 else None,
                "pass_iou_095_gt_scene_ci95": _ci(b["scene_box_095_gt"]),
                "pass_c10_strict_count": b["box_pass_c10_strict"],
                "pass_c10_strict_rate": (b["box_pass_c10_strict"] / nb) if nb > 0 else None,
                "pass_c10_strict_scene_ci95": _ci(b["scene_box_c10"]),
                "pass_bev_070_count": b["box_pass_bev_070"],
                "pass_bev_070_rate": (b["box_pass_bev_070"] / nb) if nb > 0 else None,
                "pass_bev_070_scene_ci95": _ci(b["scene_box_bev070"]),
                "mean_iou_3d": (sum(ious_s) / len(ious_s)) if ious_s else None,
                "median_iou_3d": _quantile_sorted(ious_s, 0.5),
                "p10_iou_3d": _quantile_sorted(ious_s, 0.1),
                "mean_bev_iou": (sum(bevs_s) / len(bevs_s)) if bevs_s else None,
                "mean_xyz_err_m": (sum(xyz_s) / len(xyz_s)) if xyz_s else None,
                "median_xyz_err_m": _quantile_sorted(xyz_s, 0.5),
                "p95_xyz_err_m": _quantile_sorted(xyz_s, 0.95),
                "mean_yaw_err_deg": (sum(yaw_s) / len(yaw_s)) if yaw_s else None,
                "median_yaw_err_deg": _quantile_sorted(yaw_s, 0.5),
                "p95_yaw_err_deg": _quantile_sorted(yaw_s, 0.95),
            },
            "all_interior_frames_pass": {
                "pass_iou_095_gte_windows": b["win_all_pass_095_gte"],
                "pass_iou_095_gte_rate": (b["win_all_pass_095_gte"] / nw) if nw > 0 else None,
                "pass_iou_095_gte_scene_ci95": _ci(b["scene_win_095_gte"]),
                "pass_iou_095_gt_windows": b["win_all_pass_095_gt"],
                "pass_iou_095_gt_rate": (b["win_all_pass_095_gt"] / nw) if nw > 0 else None,
                "pass_iou_095_gt_scene_ci95": _ci(b["scene_win_095_gt"]),
                "pass_c10_strict_windows": b["win_all_pass_c10_strict"],
                "pass_c10_strict_rate": (b["win_all_pass_c10_strict"] / nw) if nw > 0 else None,
                "pass_c10_strict_scene_ci95": _ci(b["scene_win_c10"]),
                "pass_bev_070_windows": b["win_all_pass_bev_070"],
                "pass_bev_070_rate": (b["win_all_pass_bev_070"] / nw) if nw > 0 else None,
                "pass_bev_070_scene_ci95": _ci(b["scene_win_bev070"]),
            },
            "gap_s_summary": {
                "min": gaps_s[0] if gaps_s else None,
                "median": _quantile_sorted(gaps_s, 0.5),
                "mean": (sum(gaps_s) / len(gaps_s)) if gaps_s else None,
                "max": gaps_s[-1] if gaps_s else None,
            },
            **sflags,
        }
        if family is not None:
            out["family"] = family
        return out

    # Rank successes (longest gap & highest min_iou) and failures (worst min_iou with finite gaps)
    window_success_examples.sort(
        key=lambda e: (-float(e["gap_s"]), -float(e["min_iou_3d"]), e["scene_name"], e["track_id"])
    )
    window_failure_examples.sort(
        key=lambda e: (float(e["min_iou_3d"]), -float(e["gap_s"]), e["scene_name"], e["track_id"])
    )

    disclosure = dict(DATASET_SPLIT_DISCLOSURES.get(split_name, {"split": split_name}))
    if extra_disclosure:
        disclosure.update(extra_disclosure)

    return {
        "evaluation_tier": "anchor_conditioned_interpolation",
        "split": split_name,
        "predictor": predictor_name,
        "manual_anchors_strictly_excluded": True,
        "excluded_manual_anchor_pred_boxes": excluded_pred_anchors,
        "excluded_manual_anchor_gt_boxes": excluded_gt_anchors,
        "scored_interior_boxes_total": scored_interior_frames_checked,
        "primary_threshold": {
            "metric": "pass_iou_095_gte",
            "comparison": "iou_3d >= 0.95 (unrounded float64)",
            "value": PRIMARY_IOU_3D_THRESHOLD,
        },
        "secondary_thresholds_separately_named": {
            "historical_iou_095_gt": "iou_3d > 0.95 (unrounded float64)",
            "c10_strict": "xyz_err_m <= 0.30 and yaw_err_deg <= 5.0 and iou_3d >= 0.70",
            "bev_070": "bev_iou >= 0.70",
        },
        "roll_pitch_audit": {
            "gt_interior": verify_roll_pitch_convention(roll_pitch_boxes_gt),
            "pred_interior": verify_roll_pitch_convention(roll_pitch_boxes_pred),
        },
        "disclosure": disclosure,
        "overall": _summarize_bucket(overall_bucket, label="overall"),
        "by_family": {
            fam: _summarize_bucket(by_family[fam], label=fam, family=fam)
            for fam in ("stationary", "road_vehicle", "vru", "other")
        },
        "per_class": {
            cat: _summarize_bucket(
                by_class[cat],
                label=cat,
                family=CATEGORY_FAMILY_MAP.get(cat, "other"),
            )
            for cat in all_categories
        },
        "selected_examples": {
            "successes": window_success_examples[:max_examples],
            "failures": window_failure_examples[:max_examples],
        },
    }


# ---------------------------------------------------------------------------
# Offline NuScenes All-23-Category GT Loader (STRICTLY Offline Scoring Only)
# ---------------------------------------------------------------------------


def load_nuscenes_all23_gt_offline(
    dataroot: str | Path,
    *,
    version: str = "v1.0-mini",
    scene_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read nuScenes GT offline for ALL 23 native categories (strictly for offline scoring).

    Does NOT load sample_data.json or ego_pose.json so v1.0-trainval loads rapidly (~2-3s).
    """
    table_dir = Path(dataroot).expanduser().resolve() / version
    if not (table_dir / "scene.json").is_file():
        raise FileNotFoundError(f"Missing nuScenes tables at {table_dir}")

    scenes_raw = json.loads((table_dir / "scene.json").read_text(encoding="utf-8"))
    samples_raw = json.loads((table_dir / "sample.json").read_text(encoding="utf-8"))
    categories_raw = json.loads((table_dir / "category.json").read_text(encoding="utf-8"))
    instances_raw = json.loads((table_dir / "instance.json").read_text(encoding="utf-8"))
    annotations_raw = json.loads((table_dir / "sample_annotation.json").read_text(encoding="utf-8"))

    sample_by_token = {row["token"]: row for row in samples_raw}
    cat_name_by_token = {row["token"]: str(row["name"]) for row in categories_raw}
    inst_cat_by_token = {
        row["token"]: cat_name_by_token.get(row["category_token"], "unknown")
        for row in instances_raw
    }

    wanted = set(scene_names) if scene_names is not None else None
    selected_scenes: list[dict[str, Any]] = []
    sample_meta: dict[str, tuple[str, str, int, int]] = {}  # sample_token -> (scene_token, scene_name, fidx, ts_us)
    scene_timelines: dict[str, list[dict[str, Any]]] = {}

    for sc in scenes_raw:
        sname = str(sc["name"])
        if wanted is not None and sname not in wanted:
            continue
        stoken = str(sc["token"])
        selected_scenes.append(sc)
        frames: list[dict[str, Any]] = []
        cur = sc["first_sample_token"]
        seen: set[str] = set()
        fidx = 0
        while cur:
            if cur in seen:
                raise ValueError(f"Sample cycle in {sname}")
            seen.add(cur)
            srow = sample_by_token[cur]
            ts_us = int(srow["timestamp"])
            sample_meta[cur] = (stoken, sname, fidx, ts_us)
            frames.append(
                {
                    "scene_token": stoken,
                    "scene_name": sname,
                    "frame_index": fidx,
                    "sample_token": cur,
                    "timestamp_us": ts_us,
                }
            )
            cur = srow.get("next", "")
            fidx += 1
        scene_timelines[stoken] = frames

    gt_boxes: list[ScorerBox] = []
    category_counts: Counter[str] = Counter()
    for ann in annotations_raw:
        meta = sample_meta.get(ann["sample_token"])
        if meta is None:
            continue
        stoken, sname, fidx, ts_us = meta
        inst_tok = str(ann["instance_token"])
        cat_name = inst_cat_by_token.get(inst_tok, "unknown")
        t = ann["translation"]
        s = ann["size"]
        r = ann["rotation"]
        gt_boxes.append(
            ScorerBox(
                scene_token=stoken,
                scene_name=sname,
                frame_index=fidx,
                sample_token=str(ann["sample_token"]),
                timestamp_us=ts_us,
                track_id=inst_tok,
                native_category=cat_name,
                center_xyz=(float(t[0]), float(t[1]), float(t[2])),
                size_wlh=(float(s[0]), float(s[1]), float(s[2])),
                rotation_wxyz=(float(r[0]), float(r[1]), float(r[2]), float(r[3])),
                granularity="fine_confirmed",
                confirmed_anchor=False,
                source_kind="offline_nuscenes_gt",
                box_id=str(ann["token"]),
            )
        )
        category_counts[cat_name] += 1

    return {
        "dataroot": str(Path(dataroot).expanduser().resolve()),
        "version": version,
        "n_scenes": len(selected_scenes),
        "scene_names": sorted(str(s["name"]) for s in selected_scenes),
        "declared_categories": sorted(cat_name_by_token.values()),
        "category_counts": dict(sorted(category_counts.items())),
        "scene_timelines": scene_timelines,
        "gt_boxes": gt_boxes,
        "roll_pitch_audit": verify_roll_pitch_convention(gt_boxes),
    }


def audit_dataset_roll_pitch_offline(
    dataroot: str | Path,
    *,
    version: str = "v1.0-mini",
) -> dict[str, Any]:
    """Fast streaming audit of roll/pitch across every annotation in sample_annotation.json."""
    ann_path = Path(dataroot).expanduser().resolve() / version / "sample_annotation.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"Missing sample_annotation.json at {ann_path}")
    anns = json.loads(ann_path.read_text(encoding="utf-8"))
    n_boxes = len(anns)
    max_abs_roll_deg = 0.0
    max_abs_pitch_deg = 0.0
    nonzero_count = 0
    for ann in anns:
        r = ann["rotation"]
        w, x, y, z = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        if x == 0.0 and y == 0.0:
            continue
        r_deg, p_deg, _ = roll_pitch_yaw_deg_from_quat((w, x, y, z))
        ar = abs(r_deg)
        ap = abs(p_deg)
        if ar > max_abs_roll_deg:
            max_abs_roll_deg = ar
        if ap > max_abs_pitch_deg:
            max_abs_pitch_deg = ap
        if ar > 1e-6 or ap > 1e-6:
            nonzero_count += 1
    return {
        "dataroot": str(Path(dataroot).expanduser().resolve()),
        "version": version,
        "n_boxes": n_boxes,
        "max_abs_roll_deg": max_abs_roll_deg,
        "max_abs_pitch_deg": max_abs_pitch_deg,
        "nonzero_count": nonzero_count,
        "upright_scorer_valid": nonzero_count == 0,
        "routed_scorer": "upright_box_3d_iou" if nonzero_count == 0 else "full_oriented_box_3d_iou",
    }
