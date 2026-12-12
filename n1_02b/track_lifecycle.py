"""Pure-stdlib multi-frame 3D track lifecycle, association, occlusion, and ambiguity handling.

Strictly adheres to WP2 production rules:
- 100% Python 3.10+ standard library + internal `n1_02b` contract/metrics imports only.
- ZERO third-party dependencies (no numpy/scipy/sklearn/torch).
- ZERO ground-truth leakage (never reads ground-truth annotation tables or instance tables).
- Operates in nuScenes Global coordinates with timestamp-aware constant-velocity motion,
  explicit class compatibility, exact min-cost bipartite assignment (Hungarian / Jonker-Volgenant)
  with unmatched birth/coast threshold, and strict separation of persistent `track_id` from
  mutable `detector_track_id`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any

from n1_02b.contract import (
    QuatWXYZ,
    Vec3,
    quat_normalize,
    wrap_angle_rad,
    yaw_from_quat,
)
from n1_02b.metrics import oriented_bev_iou
from n1_02b.production_contract import (
    AbsenceInterval,
    CanonicalBoxState,
    CategoryRecord,
    ProvenanceRecord,
    UncertaintyRecord,
)

_US_TO_S = 1_000_000.0
_INF = 1e18

# ---------------------------------------------------------------------------
# Class family, rigidity, speed bounds & compatibility matrix (All-23 + Coarse + Custom)
# ---------------------------------------------------------------------------

CLASS_AGNOSTIC_CATEGORY = "proposal.class_agnostic"

_STATIONARY_CATEGORIES: frozenset[str] = frozenset(
    {
        "movable_object.barrier",
        "movable_object.debris",
        "movable_object.pushable_pullable",
        "movable_object.trafficcone",
        "static_object.bicycle_rack",
        "barrier",
        "traffic_cone",
        "trafficcone",
        "cone",
        "debris",
        "pushable_pullable",
        "bicycle_rack",
    }
)

_ROAD_VEHICLE_CATEGORIES: frozenset[str] = frozenset(
    {
        "vehicle.car",
        "vehicle.truck",
        "vehicle.bus.rigid",
        "vehicle.bus.bendy",
        "vehicle.trailer",
        "vehicle.construction",
        "vehicle.emergency.ambulance",
        "vehicle.emergency.police",
        "car",
        "truck",
        "bus",
        "trailer",
        "construction_vehicle",
        "construction",
        "emergency",
    }
)

_NONRIGID_VRU_CATEGORIES: frozenset[str] = frozenset(
    {
        "animal",
        "human.pedestrian.adult",
        "human.pedestrian.child",
        "human.pedestrian.construction_worker",
        "human.pedestrian.personal_mobility",
        "human.pedestrian.police_officer",
        "human.pedestrian.stroller",
        "human.pedestrian.wheelchair",
        "pedestrian",
        "person",
        "ped",
    }
)

_RIGID_VRU_CATEGORIES: frozenset[str] = frozenset(
    {
        "vehicle.bicycle",
        "vehicle.motorcycle",
        "bicycle",
        "motorcycle",
        "bike",
        "cyclist",
        "moto",
        "motorbike",
    }
)

_CLASS_AGNOSTIC_ALIASES: frozenset[str] = frozenset(
    {
        "proposal.class_agnostic",
        "unknown_object",
        "class_agnostic",
        "unknown",
    }
)

# Maps fine native categories AND coarse labels to their canonical coarse parent group
# used strictly for compatibility checking (never for promoting coarse -> fine!).
_COARSE_PARENT_MAP: dict[str, str] = {
    "vehicle.car": "car",
    "car": "car",
    "vehicle.truck": "truck",
    "truck": "truck",
    "vehicle.emergency.ambulance": "truck",
    "vehicle.emergency.police": "truck",
    "vehicle.bus.rigid": "bus",
    "vehicle.bus.bendy": "bus",
    "bus": "bus",
    "vehicle.trailer": "trailer",
    "trailer": "trailer",
    "vehicle.construction": "construction_vehicle",
    "construction_vehicle": "construction_vehicle",
    "construction": "construction_vehicle",
    "vehicle.bicycle": "bicycle",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "cyclist": "bicycle",
    "vehicle.motorcycle": "motorcycle",
    "motorcycle": "motorcycle",
    "moto": "motorcycle",
    "motorbike": "motorcycle",
    "movable_object.barrier": "barrier",
    "barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone",
    "traffic_cone": "traffic_cone",
    "trafficcone": "traffic_cone",
    "cone": "traffic_cone",
    "movable_object.debris": "debris",
    "debris": "debris",
    "movable_object.pushable_pullable": "pushable_pullable",
    "pushable_pullable": "pushable_pullable",
    "static_object.bicycle_rack": "bicycle_rack",
    "bicycle_rack": "bicycle_rack",
    "animal": "animal",
    "pedestrian": "pedestrian",
    "person": "pedestrian",
    "ped": "pedestrian",
}

_COARSE_ONLY_LABELS: frozenset[str] = frozenset(
    {
        "car",
        "truck",
        "bus",
        "trailer",
        "construction_vehicle",
        "pedestrian",
        "motorcycle",
        "bicycle",
        "traffic_cone",
        "barrier",
    }
)


def classify_category_family(category_name: str) -> str:
    """Classify a native, coarse, class-agnostic, or custom category into a kinematics family.

    Returns one of: ``'stationary'``, ``'road_vehicle'``, ``'vru'``, ``'class_agnostic'``, ``'other'``.
    """
    key = str(category_name or "").strip().lower()
    if not key or key in _CLASS_AGNOSTIC_ALIASES:
        return "class_agnostic"
    if key in _STATIONARY_CATEGORIES or key.startswith("movable_object.") or key.startswith("static_object."):
        return "stationary"
    if key in _NONRIGID_VRU_CATEGORIES or key.startswith("human.pedestrian.") or key in _RIGID_VRU_CATEGORIES:
        return "vru"
    if key in _ROAD_VEHICLE_CATEGORIES or key.startswith("vehicle."):
        return "road_vehicle"
    return "other"


def is_rigid_category(category_name: str) -> bool:
    """Return True if the category has rigid 3D box dimensions across a track."""
    key = str(category_name or "").strip().lower()
    if key in _NONRIGID_VRU_CATEGORIES or key.startswith("human.pedestrian."):
        return False
    if key in _CLASS_AGNOSTIC_ALIASES:
        return False
    return True


def is_narrow_vru_category(category_name: str) -> bool:
    """Return True for rigid narrow-footprint VRUs (bicycle, motorcycle)."""
    key = str(category_name or "").strip().lower()
    return key in _RIGID_VRU_CATEGORIES


def category_max_speed_mps(category_name: str) -> float:
    """Physical upper bound speed (m/s) used for motion gating (never overrides observed kinematics)."""
    key = str(category_name or "").strip().lower()
    fam = classify_category_family(key)
    if fam == "stationary":
        return 2.5
    if fam == "vru":
        if key in ("vehicle.motorcycle", "motorcycle", "moto", "motorbike"):
            return 35.0
        if key in ("vehicle.bicycle", "bicycle", "bike", "cyclist"):
            return 16.0
        return 9.0
    if fam == "road_vehicle":
        if "bus" in key or "truck" in key or "trailer" in key or "construction" in key:
            return 32.0
        return 40.0
    return 25.0


def _coarse_parent_of(native_category: str, parent_coarse_label: str | None = None) -> str | None:
    key = str(native_category or "").strip().lower()
    if key in _COARSE_PARENT_MAP:
        return _COARSE_PARENT_MAP[key]
    if key.startswith("human.pedestrian."):
        return "pedestrian"
    if key.startswith("vehicle.bus."):
        return "bus"
    if key.startswith("vehicle.emergency."):
        return "truck"
    if parent_coarse_label:
        return str(parent_coarse_label).strip().lower()
    return None


def _is_coarse_label(cat: CategoryRecord) -> bool:
    if cat.granularity == "detector_coarse":
        return True
    key = cat.native_category.strip().lower()
    return key in _COARSE_ONLY_LABELS and "." not in key


def _is_class_agnostic(cat: CategoryRecord) -> bool:
    if cat.granularity == "class_agnostic":
        return True
    return cat.native_category.strip().lower() in _CLASS_AGNOSTIC_ALIASES


def are_categories_compatible(cat_a: CategoryRecord | str, cat_b: CategoryRecord | str) -> tuple[bool, float]:
    """Check whether two category records may be associated into the same persistent track.

    Returns ``(is_compatible, class_cost_penalty)``:
    - Exact fine==fine or coarse==coarse match -> ``(True, 0.0)``
    - Coarse parent compatible with fine child (e.g. ``pedestrian`` <-> ``human.pedestrian.adult``,
      ``bus`` <-> ``vehicle.bus.rigid``) -> ``(True, 0.15)``
    - Class-agnostic proposal compatible with any category -> ``(True, 0.35)``
    - Cross-family merges (e.g. ``road_vehicle`` <-> ``vru``, ``vehicle.car`` <-> ``human.pedestrian.*``,
      ``stationary`` <-> moving vehicle/VRU) and distinct fine classes are strictly forbidden -> ``(False, inf)``.
    """
    rec_a = cat_a if isinstance(cat_a, CategoryRecord) else _category_from_raw(cat_a)
    rec_b = cat_b if isinstance(cat_b, CategoryRecord) else _category_from_raw(cat_b)

    # 1. Class-agnostic proposals can link to any track (with mild preference for typed matches)
    if _is_class_agnostic(rec_a) or _is_class_agnostic(rec_b):
        if _is_class_agnostic(rec_a) and _is_class_agnostic(rec_b):
            return True, 0.05
        return True, 0.35

    na = rec_a.native_category.strip().lower()
    nb = rec_b.native_category.strip().lower()

    # 2. Exact match
    if na == nb:
        return True, 0.0

    # 3. Family gate: never merge across stationary / road_vehicle / vru / other
    fam_a = classify_category_family(na)
    fam_b = classify_category_family(nb)
    if fam_a != fam_b:
        return False, _INF

    # 4. Coarse parent <-> fine child compatibility (same coarse parent)
    pa = _coarse_parent_of(na, rec_a.parent_coarse_label)
    pb = _coarse_parent_of(nb, rec_b.parent_coarse_label)
    if pa is not None and pb is not None and pa == pb:
        coarse_a = _is_coarse_label(rec_a)
        coarse_b = _is_coarse_label(rec_b)
        if coarse_a or coarse_b:
            return True, 0.15
        # Two distinct fine siblings (e.g. adult vs child, bus.rigid vs bus.bendy):
        # keep distinct fine categories separate unless one is coarse.
        return False, _INF

    return False, _INF


def _category_from_raw(
    raw_category: str,
    *,
    project_class: str | None = None,
    granularity: str | None = None,
    parent_coarse_label: str | None = None,
) -> CategoryRecord:
    raw = str(raw_category or "").strip() or CLASS_AGNOSTIC_CATEGORY
    key = raw.lower()
    if key in _CLASS_AGNOSTIC_ALIASES:
        return CategoryRecord(
            native_category=CLASS_AGNOSTIC_CATEGORY,
            project_class="unknown",
            granularity="class_agnostic",
            needs_categorization=True,
            parent_coarse_label=None,
        )
    parent = _coarse_parent_of(key, parent_coarse_label)
    if granularity is None:
        if key in _COARSE_ONLY_LABELS and "." not in key:
            gran = "detector_coarse"
        elif "." in key or key == "animal":
            fam = classify_category_family(key)
            gran = "fine_confirmed" if fam != "other" else "custom_unknown"
        else:
            gran = "custom_unknown"
    else:
        gran = granularity
    if project_class:
        pcls = str(project_class).strip()
    elif parent in ("car", "truck", "bus", "pedestrian", "motorcycle", "bicycle", "barrier", "traffic_cone"):
        pcls = parent
    elif parent in ("trailer", "construction_vehicle"):
        pcls = "truck"
    elif parent in ("debris", "pushable_pullable", "bicycle_rack"):
        pcls = "barrier"
    else:
        pcls = "custom"
    return CategoryRecord(
        native_category=raw,
        project_class=pcls,
        granularity=gran,
        needs_categorization=(gran == "class_agnostic"),
        parent_coarse_label=parent,
    )


def _merge_category_specificity(existing: CategoryRecord, incoming: CategoryRecord) -> CategoryRecord:
    """Prefer more specific category without inventing a fine subtype from a coarse label."""
    if _is_class_agnostic(existing) and not _is_class_agnostic(incoming):
        return incoming
    if _is_class_agnostic(incoming):
        return existing
    if _is_coarse_label(existing) and not _is_coarse_label(incoming):
        return incoming
    return existing


# ---------------------------------------------------------------------------
# Pure-Stdlib Hungarian / Jonker-Volgenant Min-Cost Bipartite Assignment
# ---------------------------------------------------------------------------


def _hungarian_square_min_cost(mat: list[list[float]]) -> list[int]:
    """Exact O(N^3) Hungarian / Jonker-Volgenant shortest-augmenting-path solver on NxN matrix.

    Returns ``row_to_col`` of length N minimizing ``sum_i mat[i][row_to_col[i]]``.
    """
    n = len(mat)
    if n == 0:
        return []
    # 1-indexed arrays following classic potential-based Kuhn-Munkres / JV formulation
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        row_i = mat[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_i0 = mat[i0 - 1]
            ui0 = u[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - ui0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n + 1):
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

    row_to_col = [-1] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            row_to_col[p[j] - 1] = j - 1
    return row_to_col


def linear_sum_assignment_min_cost(
    cost_matrix: Sequence[Sequence[float]],
    *,
    unmatched_cost: float | None = None,
) -> tuple[list[tuple[int, int]], list[int], list[int], float]:
    """Pure-stdlib exact min-cost bipartite assignment with optional unmatched birth/coast threshold.

    Parameters
    ----------
    cost_matrix:
        2D matrix of shape ``(n_rows, n_cols)``. Forbidden edges may use ``float('inf')`` or
        a very large finite sentinel. ``NaN`` raises ``ValueError``.
    unmatched_cost:
        Optional finite threshold ``T``. When supplied, any pair with ``cost > T`` is disallowed,
        and the assignment minimizes ``sum_{(i,j) matched} cost[i][j] + (# unmatched rows) * T``
        (equivalently maximizing total savings ``sum (T - cost[i][j])`` over all valid 1-to-1 matchings).

    Returns
    -------
    ``(matches, unmatched_rows, unmatched_cols, total_matched_cost)``
    """
    n_rows = len(cost_matrix)
    if n_rows == 0:
        return [], [], [], 0.0
    n_cols = len(cost_matrix[0])
    if n_cols == 0:
        return [], list(range(n_rows)), [], 0.0

    for r in range(n_rows):
        if len(cost_matrix[r]) != n_cols:
            raise ValueError(f"Ragged cost_matrix at row {r}: expected {n_cols}, got {len(cost_matrix[r])}")
        for c in range(n_cols):
            val = float(cost_matrix[r][c])
            if math.isnan(val):
                raise ValueError(f"NaN cost at ({r}, {c})")

    if unmatched_cost is not None:
        thresh = float(unmatched_cost)
        if not math.isfinite(thresh):
            raise ValueError(f"unmatched_cost must be finite, got {unmatched_cost!r}")
        dummy = thresh + 1e-9
        dim = max(n_rows, n_cols)
        sq: list[list[float]] = [[dummy] * dim for _ in range(dim)]
        for r in range(n_rows):
            row_src = cost_matrix[r]
            row_dst = sq[r]
            for c in range(n_cols):
                val = float(row_src[c])
                if val <= thresh:
                    row_dst[c] = val
        row_to_col = _hungarian_square_min_cost(sq)
        matches: list[tuple[int, int]] = []
        matched_rows: set[int] = set()
        matched_cols: set[int] = set()
        total_cost = 0.0
        for r in range(n_rows):
            c = row_to_col[r]
            if 0 <= c < n_cols:
                val = float(cost_matrix[r][c])
                if val <= thresh:
                    matches.append((r, c))
                    matched_rows.add(r)
                    matched_cols.add(c)
                    total_cost += val
        unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
        unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
        return matches, unmatched_rows, unmatched_cols, total_cost

    # Without unmatched threshold: match min(n_rows, n_cols) pairs minimizing sum of finite costs.
    transposed = False
    if n_rows > n_cols:
        transposed = True
        work_rows, work_cols = n_cols, n_rows
        work = [[float(cost_matrix[c][r]) for c in range(n_rows)] for r in range(n_cols)]
    else:
        work_rows, work_cols = n_rows, n_cols
        work = [[float(cost_matrix[r][c]) for c in range(n_cols)] for r in range(n_rows)]

    # Replace inf with large finite penalty so Hungarian stays numerically well-conditioned
    finite_vals = [v for row in work for v in row if math.isfinite(v)]
    big = (max(abs(v) for v in finite_vals) + 1.0) * (work_cols + 2) * 1e4 if finite_vals else 1e12
    sq_w: list[list[float]] = [[0.0] * work_cols for _ in range(work_cols)]
    for r in range(work_rows):
        for c in range(work_cols):
            v = work[r][c]
            sq_w[r][c] = v if math.isfinite(v) else big

    row_to_col = _hungarian_square_min_cost(sq_w)
    matches = []
    matched_rows = set()
    matched_cols = set()
    total_cost = 0.0
    for r in range(work_rows):
        c = row_to_col[r]
        if 0 <= c < work_cols:
            orig_r, orig_c = (c, r) if transposed else (r, c)
            val = float(cost_matrix[orig_r][orig_c])
            if math.isfinite(val):
                matches.append((orig_r, orig_c))
                matched_rows.add(orig_r)
                matched_cols.add(orig_c)
                total_cost += val
    matches.sort()
    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols, total_cost


# ---------------------------------------------------------------------------
# Internal Frame & Box Normalization Adapters (duck-typed for WP1/WP2/WP3/WP4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FrameInfo:
    scene_token: str
    sample_token: str
    frame_index: int
    timestamp_us: int


def _normalize_frame(fr: Any) -> _FrameInfo:
    if isinstance(fr, Mapping):
        return _FrameInfo(
            scene_token=str(fr.get("scene_token", "scene")),
            sample_token=str(fr.get("sample_token", f"sample_{fr['frame_index']}")),
            frame_index=int(fr["frame_index"]),
            timestamp_us=int(fr["timestamp_us"]),
        )
    return _FrameInfo(
        scene_token=str(getattr(fr, "scene_token", "scene")),
        sample_token=str(getattr(fr, "sample_token", f"sample_{getattr(fr, 'frame_index', 0)}")),
        frame_index=int(getattr(fr, "frame_index")),
        timestamp_us=int(getattr(fr, "timestamp_us")),
    )


def _normalize_absence(item: AbsenceInterval | Mapping[str, Any]) -> AbsenceInterval:
    if isinstance(item, AbsenceInterval):
        return item
    return AbsenceInterval.from_dict(item)


def _normalize_box(
    item: Any,
    *,
    default_frame: _FrameInfo | None = None,
    default_source_kind: str = "detector_prelabel",
) -> CanonicalBoxState:
    if isinstance(item, CanonicalBoxState):
        return item

    if isinstance(item, Mapping):
        scene_token = str(item.get("scene_token") or (default_frame.scene_token if default_frame else "scene"))
        frame_index = int(item.get("frame_index", default_frame.frame_index if default_frame else 0))
        sample_token = str(item.get("sample_token") or (default_frame.sample_token if default_frame else f"sample_{frame_index}"))
        timestamp_us = int(item.get("timestamp_us", default_frame.timestamp_us if default_frame else frame_index * 500_000))
        track_id = str(item.get("track_id") or "")
        attrs = dict(item.get("attributes") or {})
        cat_obj = item.get("category")
        if isinstance(cat_obj, CategoryRecord):
            cat = cat_obj
        elif isinstance(cat_obj, Mapping):
            cat = CategoryRecord.from_dict(cat_obj)
        else:
            raw_cat = str(item.get("nuscenes_category") or item.get("category_name") or item.get("class_name") or CLASS_AGNOSTIC_CATEGORY)
            cat = _category_from_raw(
                raw_cat,
                project_class=item.get("class_name"),
                granularity=attrs.get("granularity") or item.get("granularity"),
                parent_coarse_label=attrs.get("parent_coarse_label"),
            )
        c = item["center_xyz"]
        s = item["size_wlh"]
        q = item["rotation_wxyz"]
        confirmed = bool(item.get("confirmed_anchor", item.get("source") == "keyframe"))
        score = float(item["score"]) if item.get("score") is not None else None
        vis = str(item.get("visibility") or attrs.get("visibility") or "full")
        prov_obj = item.get("provenance")
        if isinstance(prov_obj, ProvenanceRecord):
            prov = prov_obj
        elif isinstance(prov_obj, Mapping):
            prov = ProvenanceRecord.from_dict(prov_obj)
        else:
            det_tid = item.get("detector_track_id") or attrs.get("detector_track_id") or (track_id if not confirmed and track_id else None)
            src_kind = "confirmed_anchor" if confirmed else str(item.get("source_kind") or default_source_kind)
            if cat.granularity == "class_agnostic" and src_kind == "detector_prelabel":
                src_kind = "lidar_proposal"
            rev_state = "confirmed" if confirmed else ("needs_categorization" if cat.needs_categorization else "unreviewed_draft")
            prov = ProvenanceRecord(
                source_kind=src_kind,
                review_state=rev_state,
                detector_track_id=str(det_tid) if det_tid else None,
                method_requested=str(item.get("method_used") or "association"),
                method_used=str(item.get("method_used") or "association"),
            )
        unc_obj = item.get("uncertainty")
        if isinstance(unc_obj, UncertaintyRecord):
            unc = unc_obj
        elif isinstance(unc_obj, Mapping):
            unc = UncertaintyRecord.from_dict(unc_obj)
        else:
            unc = UncertaintyRecord()
        return CanonicalBoxState(
            scene_token=scene_token,
            sample_token=sample_token,
            frame_index=frame_index,
            timestamp_us=timestamp_us,
            track_id=track_id,
            category=cat,
            center_xyz=(float(c[0]), float(c[1]), float(c[2])),
            size_wlh=(float(s[0]), float(s[1]), float(s[2])),
            rotation_wxyz=quat_normalize((float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
            confirmed_anchor=confirmed,
            score=score,
            visibility=vis,
            provenance=prov,
            uncertainty=unc,
            attributes=attrs,
        )

    # Duck-typed BoxRecord / AnchorBox-like object
    scene_token = str(getattr(item, "scene_token", default_frame.scene_token if default_frame else "scene"))
    frame_index = int(getattr(item, "frame_index", default_frame.frame_index if default_frame else 0))
    sample_token = str(getattr(item, "sample_token", default_frame.sample_token if default_frame else f"sample_{frame_index}"))
    timestamp_us = int(getattr(item, "timestamp_us", default_frame.timestamp_us if default_frame else frame_index * 500_000))
    track_id = str(getattr(item, "track_id", ""))
    attrs = dict(getattr(item, "attributes", {}) or {})
    raw_cat = str(
        getattr(item, "nuscenes_category", None)
        or getattr(item, "category_name", None)
        or getattr(item, "class_name", None)
        or CLASS_AGNOSTIC_CATEGORY
    )
    cat = _category_from_raw(
        raw_cat,
        project_class=getattr(item, "class_name", None),
        granularity=attrs.get("granularity") or getattr(item, "granularity", None),
        parent_coarse_label=attrs.get("parent_coarse_label"),
    )
    src = str(getattr(item, "source", ""))
    confirmed = bool(getattr(item, "confirmed_anchor", getattr(item, "confirmed", src == "keyframe")))
    vis = str(getattr(item, "visibility", None) or attrs.get("visibility") or "full")
    det_tid = getattr(item, "detector_track_id", None) or attrs.get("detector_track_id")
    src_kind = "confirmed_anchor" if confirmed else default_source_kind
    if cat.granularity == "class_agnostic" and not confirmed:
        src_kind = "lidar_proposal"
    prov = ProvenanceRecord(
        source_kind=src_kind,
        review_state="confirmed" if confirmed else ("needs_categorization" if cat.needs_categorization else "unreviewed_draft"),
        detector_track_id=str(det_tid) if det_tid else None,
        method_requested=str(getattr(item, "method_used", "association") or "association"),
        method_used=str(getattr(item, "method_used", "association") or "association"),
    )
    return CanonicalBoxState(
        scene_token=scene_token,
        sample_token=sample_token,
        frame_index=frame_index,
        timestamp_us=timestamp_us,
        track_id=track_id,
        category=cat,
        center_xyz=tuple(float(v) for v in getattr(item, "center_xyz")),  # type: ignore[arg-type]
        size_wlh=tuple(float(v) for v in getattr(item, "size_wlh")),  # type: ignore[arg-type]
        rotation_wxyz=quat_normalize(getattr(item, "rotation_wxyz")),
        confirmed_anchor=confirmed,
        score=getattr(item, "score", None),
        visibility=vis,
        provenance=prov,
        uncertainty=UncertaintyRecord(),
        attributes=attrs,
    )


# ---------------------------------------------------------------------------
# Internal Track State & Timestamp-Aware Constant-Velocity Motion Model
# ---------------------------------------------------------------------------


def _extract_detector_velocity_xy(box: CanonicalBoxState) -> tuple[float, float] | None:
    """Extract optional global XY velocity hint (m/s) attached by a 3D detector."""
    raw = box.attributes.get("velocity_xy")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) >= 2:
        try:
            vx = float(raw[0])
            vy = float(raw[1])
        except (TypeError, ValueError):
            return None
        if math.isfinite(vx) and math.isfinite(vy):
            return (vx, vy)
    return None


@dataclass
class _TrackState:
    track_id: str
    category: CategoryRecord
    is_existing_seed: bool
    observations: list[CanonicalBoxState] = field(default_factory=list)
    detector_track_ids: list[str] = field(default_factory=list)
    last_frame_index: int = -1
    last_timestamp_us: int = 0
    velocity_xyz: Vec3 = (0.0, 0.0, 0.0)
    velocity_from_detector: bool = False
    yaw_rate_rad_s: float = 0.0
    exited: bool = False
    exit_frame: int | None = None
    had_confirmed_anchor: bool = False
    observed_frames: set[int] = field(default_factory=set)

    @property
    def last_box(self) -> CanonicalBoxState:
        return self.observations[-1]

    def add_observation(self, box: CanonicalBoxState) -> None:
        prev = self.observations[-1] if self.observations else None
        self.observations.append(box)
        self.observations.sort(key=lambda b: (b.frame_index, b.timestamp_us))
        self.observed_frames.add(box.frame_index)
        self.category = _merge_category_specificity(self.category, box.category)
        if box.confirmed_anchor:
            self.had_confirmed_anchor = True
        det_tid = box.provenance.detector_track_id
        if det_tid and det_tid not in self.detector_track_ids:
            self.detector_track_ids.append(det_tid)
        self.last_frame_index = self.observations[-1].frame_index
        self.last_timestamp_us = self.observations[-1].timestamp_us
        self.exited = False
        self.exit_frame = None
        self._recompute_kinematics(prev)

    def _recompute_kinematics(self, _prev: CanonicalBoxState | None = None) -> None:
        fam = classify_category_family(self.category.native_category)
        if fam == "stationary":
            self.velocity_xyz = (0.0, 0.0, 0.0)
            self.velocity_from_detector = False
            self.yaw_rate_rad_s = 0.0
            return
        vmax = category_max_speed_mps(self.category.native_category)
        if len(self.observations) < 2:
            det_v = _extract_detector_velocity_xy(self.observations[0]) if self.observations else None
            if det_v is not None:
                vx, vy = det_v
                spd = math.hypot(vx, vy)
                if spd >= 0.25:
                    if spd > vmax and spd > 1e-9:
                        scale = vmax / spd
                        vx *= scale
                        vy *= scale
                    self.velocity_xyz = (vx, vy, 0.0)
                    self.velocity_from_detector = True
                    self.yaw_rate_rad_s = 0.0
                    return
            self.velocity_xyz = (0.0, 0.0, 0.0)
            self.velocity_from_detector = False
            self.yaw_rate_rad_s = 0.0
            return
        b1 = self.observations[-1]
        b0 = self.observations[-2]
        dt_s = (b1.timestamp_us - b0.timestamp_us) / _US_TO_S
        if dt_s < 1e-3 or dt_s > 4.0:
            self.velocity_xyz = (0.0, 0.0, 0.0)
            self.velocity_from_detector = False
            self.yaw_rate_rad_s = 0.0
            return
        vx = (b1.center_xyz[0] - b0.center_xyz[0]) / dt_s
        vy = (b1.center_xyz[1] - b0.center_xyz[1]) / dt_s
        vz = (b1.center_xyz[2] - b0.center_xyz[2]) / dt_s
        spd = math.hypot(vx, vy)
        if spd > vmax and spd > 1e-9:
            scale = vmax / spd
            vx *= scale
            vy *= scale
        vz = max(-3.0, min(3.0, vz))
        # Stationary-jitter zero-velocity snap: when >= 3 observations span >= 1.0 s with tiny net
        # displacement, damp single-frame detector localization jitter to zero so parked vehicles
        # do not extrapolate spuriously across occlusions.
        if len(self.observations) >= 3:
            b_win = self.observations[-min(4, len(self.observations))]
            dt_win = (b1.timestamp_us - b_win.timestamp_us) / _US_TO_S
            if dt_win >= 0.9:
                win_disp = math.hypot(
                    b1.center_xyz[0] - b_win.center_xyz[0],
                    b1.center_xyz[1] - b_win.center_xyz[1],
                )
                if win_disp <= 0.65 and (win_disp / dt_win) < 0.45:
                    self.velocity_xyz = (0.0, 0.0, 0.0)
                    self.velocity_from_detector = False
                    self.yaw_rate_rad_s = 0.0
                    return

        # Mild EMA smoothing when >= 3 observations exist, or gentle detector velocity blend on step 2
        if len(self.observations) >= 3:
            b_prev = self.observations[-3]
            dt_prev = (b0.timestamp_us - b_prev.timestamp_us) / _US_TO_S
            if 1e-3 <= dt_prev <= 3.0:
                pvx = (b0.center_xyz[0] - b_prev.center_xyz[0]) / dt_prev
                pvy = (b0.center_xyz[1] - b_prev.center_xyz[1]) / dt_prev
                vx = 0.70 * vx + 0.30 * pvx
                vy = 0.70 * vy + 0.30 * pvy
        else:
            det_v = _extract_detector_velocity_xy(b1)
            if det_v is not None:
                dvx, dvy = det_v
                dspd = math.hypot(dvx, dvy)
                if dspd > vmax and dspd > 1e-9:
                    dvx *= vmax / dspd
                    dvy *= vmax / dspd
                if (vx * dvx + vy * dvy) >= 0.0:
                    vx = 0.80 * vx + 0.20 * dvx
                    vy = 0.80 * vy + 0.20 * dvy
        self.velocity_xyz = (vx, vy, vz)
        self.velocity_from_detector = False
        dyaw = wrap_angle_rad(yaw_from_quat(b1.rotation_wxyz) - yaw_from_quat(b0.rotation_wxyz))
        self.yaw_rate_rad_s = max(-1.2, min(1.2, dyaw / dt_s))

    def predict_at(self, target_timestamp_us: int) -> tuple[Vec3, Vec3, QuatWXYZ, float, float]:
        """Predict (center_xyz, size_wlh, rot_wxyz, pred_yaw, pred_speed) at target_timestamp_us."""
        b = self.last_box
        dt_s = max(0.0, (target_timestamp_us - b.timestamp_us) / _US_TO_S)
        # Mild velocity damping over multi-second coasting to avoid runaway extrapolation
        eff_dt = dt_s if dt_s <= 1.5 else (1.5 + 0.75 * (dt_s - 1.5))
        vx, vy, vz = self.velocity_xyz
        px = b.center_xyz[0] + vx * eff_dt
        py = b.center_xyz[1] + vy * eff_dt
        pz = b.center_xyz[2] + vz * min(eff_dt, 1.5)
        base_yaw = yaw_from_quat(b.rotation_wxyz)
        pred_yaw = wrap_angle_rad(base_yaw + self.yaw_rate_rad_s * min(dt_s, 1.0))
        half = 0.5 * pred_yaw
        pred_rot: QuatWXYZ = (math.cos(half), 0.0, 0.0, math.sin(half))
        return (px, py, pz), b.size_wlh, pred_rot, pred_yaw, math.hypot(vx, vy)


def _pair_association_cost(
    track: _TrackState,
    proposal: CanonicalBoxState,
    target_timestamp_us: int,
    *,
    is_reentry_window: bool = False,
    gap_frames: int = 1,
) -> tuple[float, dict[str, float]]:
    """Compute geometric + motion + size + class compatibility cost in nuScenes Global frame."""
    compat, class_pen = are_categories_compatible(track.category, proposal.category)
    if not compat:
        return _INF, {}

    dt_s = max(0.0, (target_timestamp_us - track.last_timestamp_us) / _US_TO_S)
    pred_center, pred_size, pred_rot, pred_yaw, pred_speed = track.predict_at(target_timestamp_us)
    last_box = track.last_box

    dx_pred = proposal.center_xyz[0] - pred_center[0]
    dy_pred = proposal.center_xyz[1] - pred_center[1]
    dz_pred = abs(proposal.center_xyz[2] - pred_center[2])
    dist_pred = math.hypot(dx_pred, dy_pred)

    dist_last = math.hypot(
        proposal.center_xyz[0] - last_box.center_xyz[0],
        proposal.center_xyz[1] - last_box.center_xyz[1],
    )

    c_py = math.cos(pred_yaw)
    s_py = math.sin(pred_yaw)
    d_lon_pred = dx_pred * c_py + dy_pred * s_py
    d_lat_pred = abs(-dx_pred * s_py + dy_pred * c_py)

    prop_vel = _extract_detector_velocity_xy(proposal)
    prop_speed = math.hypot(prop_vel[0], prop_vel[1]) if prop_vel is not None else 0.0

    effective_cat = (
        proposal.category.native_category
        if _is_class_agnostic(track.category)
        else track.category.native_category
    )
    key = str(effective_cat or "").strip().lower()
    fam = classify_category_family(key)
    is_moto = key in ("vehicle.motorcycle", "motorcycle", "moto", "motorbike")
    is_bike = key in ("vehicle.bicycle", "bicycle", "bike", "cyclist")
    vmax = max(
        category_max_speed_mps(track.category.native_category),
        category_max_speed_mps(proposal.category.native_category),
    )

    # Physical speed gate against last confirmed/observed position
    foot_diag = math.hypot(pred_size[0], pred_size[1])
    max_phys_dist = vmax * max(dt_s, 0.5) + max(1.5, 0.5 * foot_diag)
    if dist_last > max_phys_dist:
        return _INF, {}
    if dz_pred > max(1.8, 0.8 * max(pred_size[2], proposal.size_wlh[2])):
        return _INF, {}

    prop_yaw = yaw_from_quat(proposal.rotation_wxyz)
    dyaw = abs(wrap_angle_rad(prop_yaw - pred_yaw))
    # Stationary/parked vehicles look 180°-symmetric in sparse LiDAR (front vs rear flip at the exact
    # same physical spot), whereas moving vehicles (>= 1.5 m/s) have unambiguous heading direction.
    is_same_spot_stationary = (
        fam == "road_vehicle"
        and pred_speed < 0.75
        and prop_speed < 0.75
        and dist_last <= min(1.65, max(1.15, 0.34 * foot_diag))
    )
    dyaw_eff = min(dyaw, abs(math.pi - dyaw)) if is_same_spot_stationary else dyaw

    # Reject opposite-heading merges for moving road vehicles (e.g. opposing lanes passing closely)
    if fam == "road_vehicle" and not _is_class_agnostic(proposal.category):
        if (pred_speed >= 1.5 or prop_speed >= 1.5) and dyaw > math.radians(95.0):
            return _INF, {}
        if is_reentry_window and dyaw_eff > math.radians(55.0):
            return _INF, {}

    # Tight kinematic gate around CV prediction (distinguishing motorized/wheeled VRUs from walking VRUs)
    # Allows modest acceleration/turn deviation while separating crossing / adjacent-lane tracks cleanly
    base_gate = 1.25 if fam == "stationary" else max(1.75, 0.58 * foot_diag)
    if fam == "stationary":
        pred_gate = 1.25
        v_init_cap = 0.0
    elif is_moto:
        pred_gate = max(2.2, 0.75 * foot_diag) + 2.20 * dt_s
        v_init_cap = 20.0
    elif is_bike:
        pred_gate = max(2.0, 0.75 * foot_diag) + 1.80 * dt_s
        v_init_cap = 10.0
    elif fam == "vru":
        pred_gate = max(1.5, 1.35 + 1.25 * dt_s)
        v_init_cap = 5.0
    elif fam == "road_vehicle":
        pred_gate = base_gate + 1.75 * dt_s
        v_init_cap = 25.0
    else:
        pred_gate = base_gate + 1.75 * dt_s
        v_init_cap = 15.0

    # Critical occlusion re-entry discipline:
    # - Stationary / parked tracks keep a tight pose gate so occluded parked cars never hijack
    #   adjacent parked cars 3-5 m away while still re-acquiring their own spot cleanly (even across
    #   a 180° sparse-LiDAR heading flip on the exact same parked car).
    # - Moving tracks keep a bounded velocity-corridor gate rather than inflating blindly to >10 m.
    is_parked_reentry = (
        is_reentry_window
        and fam == "road_vehicle"
        and pred_speed < 0.75
        and not _is_class_agnostic(proposal.category)
    )
    if is_parked_reentry:
        parked_gate = min(1.65, max(1.20, 0.34 * foot_diag))
        if dist_last > parked_gate or dyaw_eff > math.radians(35.0) or prop_speed > 3.5:
            return _INF, {}
        pred_gate = parked_gate
    elif is_reentry_window:
        if fam == "road_vehicle":
            pred_gate = min(pred_gate * 1.15, base_gate + 2.10 * min(dt_s, 2.0))
        else:
            pred_gate *= 1.35

    # First-step heading-aligned projection ONLY when velocity is truly unknown (no detector velocity_xy).
    # Prevents newly-born moving vehicles/motorcycles without velocity hints from shattering on step 1->2
    # while still rejecting laterally offset, backward, or opposite-heading false candidates.
    first_step_aligned = False
    d_lon = 0.0
    d_lat = dist_pred
    if (
        len(track.observations) == 1
        and not track.velocity_from_detector
        and not is_reentry_window
        and fam != "stationary"
        and v_init_cap > 0.0
        and not _is_class_agnostic(track.category)
        and 0.0 < dt_s <= 1.25
    ):
        yaw0 = yaw_from_quat(last_box.rotation_wxyz)
        dx_last = proposal.center_xyz[0] - last_box.center_xyz[0]
        dy_last = proposal.center_xyz[1] - last_box.center_xyz[1]
        c0 = math.cos(yaw0)
        s0 = math.sin(yaw0)
        d_lon = dx_last * c0 + dy_last * s0
        d_lat = abs(-dx_last * s0 + dy_last * c0)
        lat_gate = max(1.45, 0.72 * pred_size[0]) + 0.65 * dt_s
        max_init_lon = v_init_cap * max(dt_s, 0.5) + base_gate
        if (
            -0.75 <= d_lon <= max_init_lon
            and d_lat <= lat_gate
            and (_is_class_agnostic(proposal.category) or dyaw <= math.radians(50.0))
        ):
            first_step_aligned = True

    if not first_step_aligned and dist_pred > pred_gate and (is_reentry_window or dist_last > base_gate):
        return _INF, {}

    # Heading-frame lateral lane-corridor gate for road vehicles (prevents adjacent-lane swaps/hijacks)
    if (
        fam == "road_vehicle"
        and not first_step_aligned
        and not _is_class_agnostic(proposal.category)
    ):
        turn_relax = 0.55 * dt_s if (abs(track.yaw_rate_rad_s) >= 0.15 or dyaw >= math.radians(12.0)) else 0.0
        if is_reentry_window:
            lat_corridor = max(1.40, 0.68 * pred_size[0] + 0.35 * min(dt_s, 2.0)) + turn_relax
        else:
            lat_corridor = max(1.50, 0.74 * pred_size[0] + 0.45 * min(dt_s, 1.5)) + turn_relax
        if d_lat_pred > lat_corridor and (is_reentry_window or dist_last > max(1.35, 0.65 * pred_size[0])):
            return _INF, {}
        if is_reentry_window and pred_speed >= 0.75:
            lon_corridor = max(2.2, 0.55 * pred_size[1] + 1.75 * min(dt_s, 2.0))
            if abs(d_lon_pred) > lon_corridor:
                return _INF, {}

    # Oriented BEV IoU between CV-predicted box and proposal box
    bev_iou_pred = oriented_bev_iou(
        pred_center,
        pred_size,
        pred_rot,
        proposal.center_xyz,
        proposal.size_wlh,
        proposal.rotation_wxyz,
    )
    bev_iou_last = (
        oriented_bev_iou(
            last_box.center_xyz,
            last_box.size_wlh,
            last_box.rotation_wxyz,
            proposal.center_xyz,
            proposal.size_wlh,
            proposal.rotation_wxyz,
        )
        if (dt_s <= 0.85 or is_parked_reentry)
        else 0.0
    )
    # Prefer CV-predicted IoU (essential for crossing tracks), with dampened fallback for sudden stops/parked re-entry
    bev_iou = max(bev_iou_pred, 0.80 * bev_iou_last) if pred_speed < 1.5 else bev_iou_pred

    # Size similarity cost (fractional L1 discrepancy)
    dw = abs(pred_size[0] - proposal.size_wlh[0]) / max(pred_size[0], proposal.size_wlh[0], 0.25)
    dl = abs(pred_size[1] - proposal.size_wlh[1]) / max(pred_size[1], proposal.size_wlh[1], 0.25)
    dh = abs(pred_size[2] - proposal.size_wlh[2]) / max(pred_size[2], proposal.size_wlh[2], 0.25)
    size_err = (dw + dl + dh) / 3.0
    if is_rigid_category(track.category.native_category) and not _is_class_agnostic(proposal.category):
        if size_err > 0.55:
            return _INF, {}
        size_cost = 1.35 * size_err
    else:
        size_cost = 0.45 * size_err

    # Heading & velocity-direction consistency (crucial disambiguator for crossing same-class tracks)
    heading_cost = 0.0
    vel_dir_cost = 0.0
    if not _is_class_agnostic(proposal.category):
        if fam == "road_vehicle":
            heading_cost = 1.65 * (dyaw_eff / math.pi)
        elif fam == "vru" and is_narrow_vru_category(track.category.native_category):
            heading_cost = 1.10 * (dyaw / math.pi)
        elif fam == "vru":
            heading_cost = 0.40 * (dyaw / math.pi)
    if pred_speed >= 1.0 and dt_s > 1e-3 and dist_last >= 0.35:
        vx, vy, _ = track.velocity_xyz
        mv_x = (proposal.center_xyz[0] - last_box.center_xyz[0]) / dist_last
        mv_y = (proposal.center_xyz[1] - last_box.center_xyz[1]) / dist_last
        cos_vel = (vx * mv_x + vy * mv_y) / max(pred_speed, 1e-6)
        # Penalize sharp velocity direction reversal / perpendicular jump
        vel_dir_cost = 1.35 * max(0.0, 1.0 - cos_vel)
        if cos_vel < -0.25 and fam == "road_vehicle" and pred_speed >= 2.0:
            return _INF, {}
    if prop_vel is not None and prop_speed >= 1.5 and pred_speed >= 1.5 and fam == "road_vehicle":
        vx, vy, _ = track.velocity_xyz
        pvx, pvy = prop_vel
        vcos = (vx * pvx + vy * pvy) / max(pred_speed * prop_speed, 1e-6)
        if vcos < -0.25:
            return _INF, {}
        vel_dir_cost += 0.45 * max(0.0, 1.0 - vcos) + 0.06 * min(10.0, math.hypot(vx - pvx, vy - pvy))

    eff_dist = math.hypot(0.28 * abs(d_lon), d_lat) if first_step_aligned else dist_pred
    norm_dist = eff_dist / max(1.0, 0.55 * foot_diag + 0.50 * dt_s)
    iou_cost = 1.35 * (1.0 - bev_iou)
    z_cost = 0.40 * dz_pred
    coast_pen = (0.14 if is_parked_reentry else 0.28) * max(0, int(gap_frames) - 1)
    total = iou_cost + 1.10 * norm_dist + size_cost + heading_cost + vel_dir_cost + z_cost + class_pen + coast_pen
    return total, {
        "bev_iou": bev_iou,
        "dist_pred_m": dist_pred,
        "d_lat_pred_m": d_lat_pred,
        "size_err": size_err,
        "dyaw_deg": math.degrees(dyaw),
        "vel_dir_cost": vel_dir_cost,
        "class_pen": class_pen,
        "coast_pen": coast_pen,
    }


def _deduplicate_frame_proposals(
    proposals: Sequence[CanonicalBoxState],
    *,
    frame_index: int,
    duplicate_iou_threshold: float,
) -> tuple[list[CanonicalBoxState], list[dict[str, Any]]]:
    """Suppress same-frame high-IoU duplicate detections keeping higher-priority evidence."""
    if len(proposals) <= 1:
        return list(proposals), []

    def _priority(item: tuple[int, CanonicalBoxState]) -> tuple[int, int, float, int]:
        orig_idx, bx = item
        is_conf = 1 if bx.confirmed_anchor else 0
        is_typed = 0 if _is_class_agnostic(bx.category) else 1
        sc = float(bx.score) if bx.score is not None else 0.5
        return (is_conf, is_typed, sc, -orig_idx)

    ordered = sorted(enumerate(proposals), key=_priority, reverse=True)
    kept: list[CanonicalBoxState] = []
    suppressions: list[dict[str, Any]] = []

    for _orig_idx, cand in ordered:
        dup_of: CanonicalBoxState | None = None
        dup_iou = 0.0
        for prev in kept:
            compat, _ = are_categories_compatible(prev.category, cand.category)
            if not compat:
                continue
            iou = oriented_bev_iou(
                prev.center_xyz,
                prev.size_wlh,
                prev.rotation_wxyz,
                cand.center_xyz,
                cand.size_wlh,
                cand.rotation_wxyz,
            )
            thr = duplicate_iou_threshold
            if _is_class_agnostic(cand.category) and not _is_class_agnostic(prev.category):
                thr = min(thr, 0.45)
            if iou >= thr:
                dup_of = prev
                dup_iou = iou
                break
        if dup_of is not None:
            suppressions.append(
                {
                    "frame_index": frame_index,
                    "kept_track_id": dup_of.track_id or None,
                    "kept_detector_id": dup_of.provenance.detector_track_id,
                    "suppressed_detector_id": cand.provenance.detector_track_id or cand.track_id or None,
                    "kept_category": dup_of.category.native_category,
                    "suppressed_category": cand.category.native_category,
                    "bev_iou": round(dup_iou, 6),
                    "reason": "same_frame_duplicate_iou",
                }
            )
        else:
            kept.append(cand)
    return kept, suppressions


def _attach_box_review_metadata(
    box: CanonicalBoxState,
    *,
    persistent_track_id: str,
    category: CategoryRecord,
    detector_track_id: str | None,
    association_margin: float | None,
    extra_risk_reasons: Sequence[str] = (),
    needs_review: bool = False,
    reid_candidates: Sequence[str] = (),
) -> CanonicalBoxState:
    reasons = list(box.uncertainty.risk_reasons)
    for r in extra_risk_reasons:
        if r not in reasons:
            reasons.append(r)

    if box.visibility == "unknown":
        needs_review = True
        if "unknown_visibility" not in reasons:
            reasons.append("unknown_visibility")

    if category.needs_categorization and "needs_categorization" not in reasons:
        reasons.append("needs_categorization")

    risk = float(box.uncertainty.risk_score)
    if needs_review:
        risk = max(risk, 0.72)

    review_state = box.provenance.review_state
    if box.confirmed_anchor:
        review_state = "confirmed"
    elif category.needs_categorization:
        review_state = "needs_categorization"

    new_prov = replace(
        box.provenance,
        review_state=review_state,
        detector_track_id=detector_track_id or box.provenance.detector_track_id,
    )
    new_unc = replace(
        box.uncertainty,
        risk_score=min(1.0, max(0.0, risk)),
        risk_reasons=tuple(reasons),
        association_margin=association_margin if association_margin is not None else box.uncertainty.association_margin,
    )
    attrs = dict(box.attributes)
    attrs["needs_review"] = bool(needs_review or attrs.get("needs_review", False))
    attrs["visibility"] = box.visibility
    if detector_track_id or box.provenance.detector_track_id:
        attrs["detector_track_id"] = detector_track_id or box.provenance.detector_track_id
    if association_margin is not None:
        attrs["association_margin"] = round(float(association_margin), 6)
    if reid_candidates:
        attrs["reid_candidates"] = list(reid_candidates)

    return replace(
        box,
        track_id=persistent_track_id,
        category=category,
        provenance=new_prov,
        uncertainty=new_unc,
        attributes=attrs,
    )


# ---------------------------------------------------------------------------
# Public Multi-Frame Track Lifecycle Associator
# ---------------------------------------------------------------------------


def associate_proposals_across_frames(
    frames: Sequence[Any],
    proposals_by_frame: Mapping[int, Sequence[Any]],
    existing_tracks: Sequence[Any] | Mapping[str, Sequence[Any]] = (),
    absence_intervals: Sequence[AbsenceInterval | Mapping[str, Any]] = (),
    *,
    sensor_available_by_frame: Mapping[int, bool] | None = None,
    max_coast_s: float = 3.5,
    max_association_cost: float = 4.5,
    duplicate_iou_threshold: float = 0.65,
    ambiguity_margin_threshold: float = 0.65,
    anchor_frame_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Associate multi-frame proposals in Global frame with full lifecycle event reporting.

    Strictly separates persistent ``track_id`` from mutable ``detector_track_id`` and returns:
    - ``tracks``: ``dict[track_id, list[CanonicalBoxState]]``
    - ``boxes_by_frame``: ``dict[frame_index, list[CanonicalBoxState]]``
    - ``all_boxes``: flat chronologically sorted ``list[CanonicalBoxState]``
    - ``track_summaries``: per-track lifespan, category, detector ID history, review flags
    - ``intermediate_births``: tracks appearing ONLY between anchor frames / unexplained by existing tracks
    - ``exits``: tracks terminating or coasting out before scene end
    - ``reentry_candidates``: tracks disappearing & reappearing across occlusion/absence intervals
    - ``crossing_ambiguities``: low-margin same-class crossing associations flagged ``needs_review=True``
    - ``duplicate_suppressions``: same-frame high-IoU duplicate detections suppressed
    - ``unknown_visibility_reviews``: boxes with ``visibility == 'unknown'`` flagged ``needs_review=True``
    - ``coverage_gaps``: frames where ``sensor_available_by_frame[idx] == False``
    - ``association_margins_by_track``: ``dict[track_id, dict[frame_index, float]]``
    - ``detector_to_persistent_id_map``: mapping from mutable detector IDs to persistent track IDs
    """
    norm_frames = sorted((_normalize_frame(f) for f in frames), key=lambda f: (f.frame_index, f.timestamp_us))
    if not norm_frames:
        return {
            "tracks": {},
            "boxes_by_frame": {},
            "all_boxes": [],
            "track_summaries": [],
            "intermediate_births": [],
            "exits": [],
            "reentry_candidates": [],
            "crossing_ambiguities": [],
            "duplicate_suppressions": [],
            "unknown_visibility_reviews": [],
            "coverage_gaps": [],
            "association_margins_by_track": {},
            "detector_to_persistent_id_map": {},
        }

    frame_by_idx: dict[int, _FrameInfo] = {f.frame_index: f for f in norm_frames}
    first_frame_idx = norm_frames[0].frame_index
    last_frame_idx = norm_frames[-1].frame_index

    # Normalize absence intervals by track_id
    absences_by_track: dict[str, list[AbsenceInterval]] = {}
    for ab_raw in absence_intervals:
        ab = _normalize_absence(ab_raw)
        absences_by_track.setdefault(ab.track_id, []).append(ab)

    def _is_track_absent(tid: str, fidx: int) -> AbsenceInterval | None:
        for ab in absences_by_track.get(tid, ()):
            if ab.contains(fidx):
                return ab
        return None

    # Normalize existing seed tracks (e.g. confirmed anchors or prior human tracks)
    seed_boxes_by_frame: dict[int, list[CanonicalBoxState]] = {}
    existing_track_ids: set[str] = set()
    inferred_anchor_frames: set[int] = set()

    seed_items: list[Any] = []
    if isinstance(existing_tracks, Mapping):
        for _tid, blist in existing_tracks.items():
            seed_items.extend(blist)
    else:
        seed_items.extend(existing_tracks)

    for raw_b in seed_items:
        fidx_hint = (
            int(raw_b["frame_index"])
            if isinstance(raw_b, Mapping) and "frame_index" in raw_b
            else int(getattr(raw_b, "frame_index", first_frame_idx))
        )
        cb = _normalize_box(
            raw_b,
            default_frame=frame_by_idx.get(fidx_hint),
            default_source_kind="confirmed_anchor",
        )
        if not cb.track_id:
            continue
        existing_track_ids.add(cb.track_id)
        if cb.confirmed_anchor:
            inferred_anchor_frames.add(cb.frame_index)
        seed_boxes_by_frame.setdefault(cb.frame_index, []).append(cb)

    if anchor_frame_indices is not None:
        anchor_frame_set = {int(i) for i in anchor_frame_indices}
    elif inferred_anchor_frames:
        anchor_frame_set = set(inferred_anchor_frames)
    else:
        anchor_frame_set = {first_frame_idx, last_frame_idx}

    # Lifecycle state registries
    tracks: dict[str, _TrackState] = {}
    boxes_by_frame: dict[int, list[CanonicalBoxState]] = {f.frame_index: [] for f in norm_frames}
    duplicate_suppressions: list[dict[str, Any]] = []
    crossing_ambiguities: list[dict[str, Any]] = []
    reentry_candidates: list[dict[str, Any]] = []
    exits: list[dict[str, Any]] = []
    unknown_visibility_reviews: list[dict[str, Any]] = []
    coverage_gaps: list[dict[str, Any]] = []
    margins_by_track: dict[str, dict[int, float]] = {}
    det_to_persistent: dict[str, list[str]] = {}

    used_ids: set[str] = set(existing_track_ids)
    birth_counter = 0

    def _allocate_persistent_id(fidx: int, category: CategoryRecord) -> str:
        nonlocal birth_counter
        prefix = "prop" if _is_class_agnostic(category) else (category.project_class or "obj")
        while True:
            birth_counter += 1
            cand = f"trk-{prefix}-f{fidx:03d}-{birth_counter:03d}"
            if cand not in used_ids:
                used_ids.add(cand)
                return cand

    def _record_detector_link(det_id: str | None, persistent_id: str) -> None:
        if not det_id:
            return
        lst = det_to_persistent.setdefault(det_id, [])
        if persistent_id not in lst:
            lst.append(persistent_id)

    def _check_unknown_visibility(bx: CanonicalBoxState) -> None:
        if bx.visibility == "unknown":
            unknown_visibility_reviews.append(
                {
                    "scene_token": bx.scene_token,
                    "frame_index": bx.frame_index,
                    "sample_token": bx.sample_token,
                    "track_id": bx.track_id,
                    "category": bx.category.native_category,
                    "visibility": bx.visibility,
                    "needs_review": True,
                    "reason": "unknown_visibility_requires_review",
                }
            )

    # Track no-sensor coverage gaps across frames
    sensor_avail: dict[int, bool] = {}
    for fr in norm_frames:
        avail = True if sensor_available_by_frame is None else bool(sensor_available_by_frame.get(fr.frame_index, True))
        sensor_avail[fr.frame_index] = avail
        if not avail:
            coverage_gaps.append(
                {
                    "scene_token": fr.scene_token,
                    "frame_index": fr.frame_index,
                    "sample_token": fr.sample_token,
                    "timestamp_us": fr.timestamp_us,
                    "reason": "coverage_gap_no_sensor",
                }
            )

    # Frame-by-frame causal global-coordinate tracking
    for fr in norm_frames:
        fidx = fr.frame_index
        ts_us = fr.timestamp_us

        # 1. Place any existing seed boxes (confirmed human anchors / existing tracks) on this frame
        frame_seed_boxes = seed_boxes_by_frame.get(fidx, [])
        seeded_track_ids_this_frame: set[str] = set()
        for sb in frame_seed_boxes:
            if _is_track_absent(sb.track_id, fidx) is not None and not sb.confirmed_anchor:
                continue
            final_sb = _attach_box_review_metadata(
                sb,
                persistent_track_id=sb.track_id,
                category=sb.category,
                detector_track_id=sb.provenance.detector_track_id,
                association_margin=None,
                needs_review=(sb.visibility == "unknown"),
            )
            if sb.track_id not in tracks:
                tracks[sb.track_id] = _TrackState(
                    track_id=sb.track_id,
                    category=final_sb.category,
                    is_existing_seed=True,
                )
            else:
                prev_gap_frames = fidx - tracks[sb.track_id].last_frame_index
                prev_last = tracks[sb.track_id].last_frame_index
                if prev_gap_frames >= 2:
                    reentry_candidates.append(
                        {
                            "track_id": sb.track_id,
                            "exited_frame": prev_last,
                            "reentered_frame": fidx,
                            "gap_frames": prev_gap_frames - 1,
                            "gap_s": round((ts_us - tracks[sb.track_id].last_timestamp_us) / _US_TO_S, 4),
                            "candidate_track_id": sb.track_id,
                            "reassociated": True,
                            "via_absence_interval": any(
                                ab.start_frame <= f <= ab.end_frame
                                for ab in absences_by_track.get(sb.track_id, ())
                                for f in range(prev_last + 1, fidx)
                            ),
                            "detector_track_id_changed": False,
                            "needs_review": False,
                        }
                    )
            tracks[sb.track_id].add_observation(final_sb)
            boxes_by_frame[fidx].append(final_sb)
            seeded_track_ids_this_frame.add(sb.track_id)
            _record_detector_link(final_sb.provenance.detector_track_id, final_sb.track_id)
            _check_unknown_visibility(final_sb)

        # 2. Normalize and deduplicate incoming proposals on this frame
        raw_props = proposals_by_frame.get(fidx, ())
        norm_props: list[CanonicalBoxState] = []
        for rp in raw_props:
            cb = _normalize_box(rp, default_frame=fr, default_source_kind="detector_prelabel")
            # Preserve incoming track_id ONLY as mutable detector_track_id, NEVER as persistent track_id
            det_id = cb.provenance.detector_track_id or (cb.track_id if cb.track_id else None)
            if det_id and cb.provenance.detector_track_id is None:
                cb = replace(cb, provenance=replace(cb.provenance, detector_track_id=det_id))
            norm_props.append(cb)

        dedup_props, frame_dups = _deduplicate_frame_proposals(
            norm_props,
            frame_index=fidx,
            duplicate_iou_threshold=duplicate_iou_threshold,
        )
        duplicate_suppressions.extend(frame_dups)

        # Suppress proposals duplicating an already-present seeded box on this frame
        remaining_props: list[CanonicalBoxState] = []
        for prop in dedup_props:
            explained_by_seed: CanonicalBoxState | None = None
            best_seed_iou = 0.0
            for sb in boxes_by_frame[fidx]:
                compat, _ = are_categories_compatible(sb.category, prop.category)
                if not compat:
                    continue
                iou = oriented_bev_iou(
                    sb.center_xyz,
                    sb.size_wlh,
                    sb.rotation_wxyz,
                    prop.center_xyz,
                    prop.size_wlh,
                    prop.rotation_wxyz,
                )
                thr = 0.45 if _is_class_agnostic(prop.category) else duplicate_iou_threshold
                if iou >= thr and iou > best_seed_iou:
                    best_seed_iou = iou
                    explained_by_seed = sb
            if explained_by_seed is not None:
                _record_detector_link(prop.provenance.detector_track_id, explained_by_seed.track_id)
                duplicate_suppressions.append(
                    {
                        "frame_index": fidx,
                        "kept_track_id": explained_by_seed.track_id,
                        "kept_detector_id": explained_by_seed.provenance.detector_track_id,
                        "suppressed_detector_id": prop.provenance.detector_track_id,
                        "kept_category": explained_by_seed.category.native_category,
                        "suppressed_category": prop.category.native_category,
                        "bev_iou": round(best_seed_iou, 6),
                        "reason": "explained_by_existing_track_anchor",
                    }
                )
            else:
                remaining_props.append(prop)

        # 3. Collect eligible active & coasting tracks (respecting absence intervals and coast horizon)
        active_tracks: list[_TrackState] = []
        track_is_reentry: dict[str, bool] = {}
        track_gap_frames: dict[str, int] = {}
        track_via_absence: dict[str, bool] = {}
        for tid in sorted(tracks):
            ts_obj = tracks[tid]
            if tid in seeded_track_ids_this_frame:
                continue
            if _is_track_absent(tid, fidx) is not None:
                continue
            dt_since = (ts_us - ts_obj.last_timestamp_us) / _US_TO_S
            # Account for absence intervals & missing sensor coverage gaps between last seen and now
            gap_frames_span = list(range(ts_obj.last_frame_index + 1, fidx))
            excused_frames = sum(
                1
                for gf in gap_frames_span
                if (not sensor_avail.get(gf, True)) or (_is_track_absent(tid, gf) is not None)
            )
            has_absence_in_gap = any(_is_track_absent(tid, gf) is not None for gf in gap_frames_span)
            eff_coast_s = max(0.0, dt_since - 0.5 * excused_frames)
            tr_speed = math.hypot(ts_obj.velocity_xyz[0], ts_obj.velocity_xyz[1])
            tr_fam = classify_category_family(ts_obj.category.native_category)
            # Cap unanchored moving road-vehicle coasting horizon to avoid stale exited tracks hijacking new cars
            eff_max_coast = max_coast_s
            if (
                tr_fam == "road_vehicle"
                and tr_speed >= 1.5
                and not ts_obj.is_existing_seed
                and not has_absence_in_gap
            ):
                eff_max_coast = min(max_coast_s, 2.0)
            if eff_coast_s > eff_max_coast:
                if not ts_obj.exited:
                    ts_obj.exited = True
                    ts_obj.exit_frame = ts_obj.last_frame_index
                    exits.append(
                        {
                            "track_id": tid,
                            "last_seen_frame": ts_obj.last_frame_index,
                            "last_seen_timestamp_us": ts_obj.last_timestamp_us,
                            "detected_exit_frame": fidx,
                            "category": ts_obj.category.native_category,
                            "reason": "coast_timeout",
                        }
                    )
                continue
            active_tracks.append(ts_obj)
            gf_val = max(1, fidx - ts_obj.last_frame_index)
            track_gap_frames[tid] = gf_val
            track_is_reentry[tid] = gf_val >= 2
            track_via_absence[tid] = has_absence_in_gap

        # 4. Two-stage cascaded min-cost bipartite assignment:
        #    Stage 1 matches fresh (adjacent-frame) tracks first so stale coasting tracks
        #    never steal detections from active adjacent-frame tracks.
        #    Stage 2 matches coasting / re-entry tracks ONLY to proposals left unmatched by Stage 1.
        matches: list[tuple[int, int]] = []
        unmatched_cols: list[int] = list(range(len(remaining_props)))
        cost_matrix: list[list[float]] = []

        if active_tracks and remaining_props:
            cost_matrix = [
                [
                    _pair_association_cost(
                        tr,
                        prop,
                        ts_us,
                        is_reentry_window=track_is_reentry.get(tr.track_id, False),
                        gap_frames=track_gap_frames.get(tr.track_id, 1),
                    )[0]
                    for prop in remaining_props
                ]
                for tr in active_tracks
            ]
            fresh_row_indices = [
                r for r, tr in enumerate(active_tracks) if not track_is_reentry.get(tr.track_id, False)
            ]
            coast_row_indices = [
                r for r, tr in enumerate(active_tracks) if track_is_reentry.get(tr.track_id, False)
            ]

            matched_col_set: set[int] = set()
            if fresh_row_indices:
                sub_mat_1 = [cost_matrix[r] for r in fresh_row_indices]
                s1_matches, _, _, _ = linear_sum_assignment_min_cost(
                    sub_mat_1,
                    unmatched_cost=max_association_cost,
                )
                for sr, c_idx in s1_matches:
                    matches.append((fresh_row_indices[sr], c_idx))
                    matched_col_set.add(c_idx)

            rem_col_indices = [c for c in range(len(remaining_props)) if c not in matched_col_set]
            if coast_row_indices and rem_col_indices:
                reentry_limit = min(max_association_cost, 3.0)
                sub_mat_2 = [
                    [
                        (
                            cost_matrix[r][c]
                            if (
                                track_via_absence.get(active_tracks[r].track_id, False)
                                or active_tracks[r].is_existing_seed
                                or cost_matrix[r][c] <= reentry_limit
                            )
                            else _INF
                        )
                        for c in rem_col_indices
                    ]
                    for r in coast_row_indices
                ]
                s2_matches, _, _, _ = linear_sum_assignment_min_cost(
                    sub_mat_2,
                    unmatched_cost=max_association_cost,
                )
                for sr, sc in s2_matches:
                    r_orig = coast_row_indices[sr]
                    c_orig = rem_col_indices[sc]
                    matches.append((r_orig, c_orig))
                    matched_col_set.add(c_orig)

            matches.sort()
            unmatched_cols = [c for c in range(len(remaining_props)) if c not in matched_col_set]

        # 5. Apply matched associations, evaluate crossing ambiguity margins & re-entry events
        for r_idx, c_idx in matches:
            tr = active_tracks[r_idx]
            prop = remaining_props[c_idx]
            chosen_cost = cost_matrix[r_idx][c_idx]

            # Compute second-best compatible competitor (competing track for det c_idx OR competing det for track r_idx)
            runner_up_cost = _INF
            competing_track_ids: list[str] = []
            crossing_proximity_m: float | None = None
            for alt_r, alt_tr in enumerate(active_tracks):
                if alt_r == r_idx:
                    continue
                alt_cost = cost_matrix[alt_r][c_idx]
                if alt_cost < runner_up_cost:
                    runner_up_cost = alt_cost
                compat_alt, _ = are_categories_compatible(alt_tr.category, prop.category)
                if not compat_alt:
                    continue
                p_alt, s_alt, _, _, _ = alt_tr.predict_at(ts_us)
                d_alt = math.hypot(prop.center_xyz[0] - p_alt[0], prop.center_xyz[1] - p_alt[1])
                cross_radius = max(2.2, 0.55 * max(prop.size_wlh[1], s_alt[1]))
                if alt_cost <= max_association_cost + 1.5 or d_alt < cross_radius:
                    competing_track_ids.append(alt_tr.track_id)
                if d_alt < cross_radius:
                    if crossing_proximity_m is None or d_alt < crossing_proximity_m:
                        crossing_proximity_m = d_alt

            for alt_c in range(len(remaining_props)):
                if alt_c == c_idx:
                    continue
                alt_cost = cost_matrix[r_idx][alt_c]
                if alt_cost < runner_up_cost:
                    runner_up_cost = alt_cost

            margin = (runner_up_cost - chosen_cost) if runner_up_cost < _INF * 0.5 else max_association_cost
            margins_by_track.setdefault(tr.track_id, {})[fidx] = round(float(margin), 6)

            is_low_margin = (margin < ambiguity_margin_threshold) and bool(
                competing_track_ids or runner_up_cost < max_association_cost
            )
            is_close_crossing = (crossing_proximity_m is not None) and bool(competing_track_ids)
            is_ambiguous = is_low_margin or is_close_crossing
            extra_reasons: list[str] = []
            if is_ambiguous:
                extra_reasons.append("ambiguous_association")
                crossing_ambiguities.append(
                    {
                        "scene_token": fr.scene_token,
                        "frame_index": fidx,
                        "sample_token": fr.sample_token,
                        "track_id": tr.track_id,
                        "category": tr.category.native_category,
                        "chosen_cost": round(float(chosen_cost), 6),
                        "runner_up_cost": round(float(runner_up_cost), 6) if runner_up_cost < _INF * 0.5 else None,
                        "margin": round(float(margin), 6),
                        "crossing_proximity_m": round(float(crossing_proximity_m), 4) if crossing_proximity_m is not None else None,
                        "candidate_track_ids": sorted(set(competing_track_ids)),
                        "needs_review": True,
                        "reason": "ambiguous_association",
                    }
                )

            # Check re-entry across occlusion or explicit absence interval
            prev_last = tr.last_frame_index
            prev_ts = tr.last_timestamp_us
            gap_frames = fidx - prev_last
            prev_det_ids = set(tr.detector_track_ids)
            det_tid = prop.provenance.detector_track_id
            det_changed = bool(det_tid and prev_det_ids and det_tid not in prev_det_ids)
            if gap_frames >= 2:
                via_abs = any(
                    _is_track_absent(tr.track_id, gf) is not None for gf in range(prev_last + 1, fidx)
                )
                reentry_candidates.append(
                    {
                        "track_id": tr.track_id,
                        "exited_frame": prev_last,
                        "reentered_frame": fidx,
                        "gap_frames": gap_frames - 1,
                        "gap_s": round((ts_us - prev_ts) / _US_TO_S, 4),
                        "candidate_track_id": tr.track_id,
                        "reassociated": True,
                        "via_absence_interval": via_abs,
                        "detector_track_id_changed": det_changed,
                        "needs_review": bool(det_changed or not via_abs),
                    }
                )
                if det_changed or not via_abs:
                    extra_reasons.append("occlusion_reentry")

            merged_cat = _merge_category_specificity(tr.category, prop.category)
            updated_box = _attach_box_review_metadata(
                prop,
                persistent_track_id=tr.track_id,
                category=merged_cat,
                detector_track_id=det_tid,
                association_margin=margin,
                extra_risk_reasons=extra_reasons,
                needs_review=is_ambiguous,
                reid_candidates=sorted(set(competing_track_ids)) if is_ambiguous else (),
            )
            tr.add_observation(updated_box)
            boxes_by_frame[fidx].append(updated_box)
            _record_detector_link(det_tid, tr.track_id)
            _check_unknown_visibility(updated_box)

        # 6. Birth new persistent tracks for unmatched proposals (and check exited tracks for Re-ID candidates)
        for c_idx in unmatched_cols:
            prop = remaining_props[c_idx]
            new_tid = _allocate_persistent_id(fidx, prop.category)
            det_tid = prop.provenance.detector_track_id

            # Check if this new birth might be a long-gap re-entry of an already-exited compatible track
            reid_targets: list[str] = []
            for old_tid, old_tr in sorted(tracks.items()):
                if not old_tr.exited:
                    continue
                compat_old, _ = are_categories_compatible(old_tr.category, prop.category)
                if not compat_old:
                    continue
                dt_old = (ts_us - old_tr.last_timestamp_us) / _US_TO_S
                if 0.0 < dt_old <= max_coast_s * 2.5:
                    p_old, _, _, _, _ = old_tr.predict_at(ts_us)
                    d_old = math.hypot(prop.center_xyz[0] - p_old[0], prop.center_xyz[1] - p_old[1])
                    d_last_old = math.hypot(
                        prop.center_xyz[0] - old_tr.last_box.center_xyz[0],
                        prop.center_xyz[1] - old_tr.last_box.center_xyz[1],
                    )
                    vmax = category_max_speed_mps(old_tr.category.native_category)
                    if min(d_old, d_last_old) <= min(12.0, vmax * dt_old + 3.0):
                        reid_targets.append(old_tid)
                        reentry_candidates.append(
                            {
                                "track_id": new_tid,
                                "exited_frame": old_tr.last_frame_index,
                                "reentered_frame": fidx,
                                "gap_frames": fidx - old_tr.last_frame_index - 1,
                                "gap_s": round(dt_old, 4),
                                "candidate_track_id": old_tid,
                                "reassociated": False,
                                "via_absence_interval": False,
                                "detector_track_id_changed": True,
                                "needs_review": True,
                            }
                        )

            extra_birth_reasons: list[str] = []
            if fidx not in anchor_frame_set:
                extra_birth_reasons.append("intermediate_birth")
            if reid_targets:
                extra_birth_reasons.append("possible_reentry_candidate")

            born_box = _attach_box_review_metadata(
                prop,
                persistent_track_id=new_tid,
                category=prop.category,
                detector_track_id=det_tid,
                association_margin=None,
                extra_risk_reasons=extra_birth_reasons,
                needs_review=bool(
                    prop.category.needs_categorization
                    or prop.visibility == "unknown"
                    or reid_targets
                    or fidx not in anchor_frame_set
                ),
                reid_candidates=reid_targets,
            )
            tr_new = _TrackState(
                track_id=new_tid,
                category=born_box.category,
                is_existing_seed=False,
            )
            tr_new.add_observation(born_box)
            tracks[new_tid] = tr_new
            boxes_by_frame[fidx].append(born_box)
            _record_detector_link(det_tid, new_tid)
            _check_unknown_visibility(born_box)

    # Post-pass: classify intermediate births and end-of-scene exits
    intermediate_births: list[dict[str, Any]] = []
    track_summaries: list[dict[str, Any]] = []
    all_boxes: list[CanonicalBoxState] = []

    for tid in sorted(tracks):
        tr = tracks[tid]
        obs = sorted(tr.observations, key=lambda b: (b.frame_index, b.timestamp_us))
        all_boxes.extend(obs)
        frame_list = [b.frame_index for b in obs]
        birth_f = frame_list[0]
        end_f = frame_list[-1]
        appears_only_between_anchors = (not tr.is_existing_seed) and all(f not in anchor_frame_set for f in frame_list)
        born_between_anchors = (not tr.is_existing_seed) and (birth_f not in anchor_frame_set)

        if appears_only_between_anchors or born_between_anchors:
            intermediate_births.append(
                {
                    "track_id": tid,
                    "birth_frame": birth_f,
                    "end_frame": end_f,
                    "frames": frame_list,
                    "appears_only_between_anchors": appears_only_between_anchors,
                    "category": tr.category.native_category,
                    "granularity": tr.category.granularity,
                    "source_kind": obs[0].provenance.source_kind,
                    "needs_categorization": bool(tr.category.needs_categorization),
                    "needs_review": True,
                    "detector_track_ids": list(tr.detector_track_ids),
                }
            )

        if (not tr.exited) and end_f < last_frame_idx:
            # Did it exit while sensor coverage existed on subsequent frames?
            subsequent_with_sensor = [f for f in range(end_f + 1, last_frame_idx + 1) if sensor_avail.get(f, True)]
            if subsequent_with_sensor:
                exits.append(
                    {
                        "track_id": tid,
                        "last_seen_frame": end_f,
                        "last_seen_timestamp_us": obs[-1].timestamp_us,
                        "detected_exit_frame": subsequent_with_sensor[0],
                        "category": tr.category.native_category,
                        "reason": "track_ended_before_scene_end",
                    }
                )

        track_summaries.append(
            {
                "track_id": tid,
                "category": tr.category.to_dict(),
                "family": classify_category_family(tr.category.native_category),
                "is_existing_seed": tr.is_existing_seed,
                "birth_frame": birth_f,
                "end_frame": end_f,
                "frame_count": len(obs),
                "detector_track_ids": list(tr.detector_track_ids),
                "has_confirmed_anchor": tr.had_confirmed_anchor,
                "needs_review": any(bool(b.attributes.get("needs_review", False)) for b in obs),
            }
        )

    all_boxes.sort(key=lambda b: (b.frame_index, b.track_id))
    return {
        "tracks": {tid: sorted(tr.observations, key=lambda b: b.frame_index) for tid, tr in sorted(tracks.items())},
        "boxes_by_frame": boxes_by_frame,
        "all_boxes": all_boxes,
        "track_summaries": track_summaries,
        "intermediate_births": intermediate_births,
        "exits": exits,
        "reentry_candidates": reentry_candidates,
        "crossing_ambiguities": crossing_ambiguities,
        "duplicate_suppressions": duplicate_suppressions,
        "unknown_visibility_reviews": unknown_visibility_reviews,
        "coverage_gaps": coverage_gaps,
        "association_margins_by_track": margins_by_track,
        "detector_to_persistent_id_map": det_to_persistent,
    }
