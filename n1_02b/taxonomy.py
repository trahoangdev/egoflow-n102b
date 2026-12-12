"""All-23 nuScenes native taxonomy, 8-class project mapping, coarse detector classes, and support matrix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from n1_02b.production_contract import TAXONOMY_VERSION, CategoryRecord

Vec3 = tuple[float, float, float]

CLASS_AGNOSTIC_CATEGORY = "proposal.class_agnostic"

CATEGORY_FAMILIES: tuple[str, ...] = (
    "road_vehicle",
    "vru",
    "stationary",
    "other",
)

COARSE_DETECTOR_CATEGORIES: tuple[str, ...] = (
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
)

AMBIGUOUS_COARSE_LABELS: frozenset[str] = frozenset({"pedestrian", "bus"})


@dataclass(frozen=True)
class ClassSpec:
    """Specification for an annotation object class or native nuScenes category."""

    name: str
    label: str
    nuscenes_category: str
    default_size_wlh: Vec3
    rigid: bool
    max_speed_mps: float
    color: str
    parent_coarse_label: str | None = None
    family: str = "other"
    project_class: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "nuscenes_category": self.nuscenes_category,
            "default_size_wlh": list(self.default_size_wlh),
            "rigid": self.rigid,
            "max_speed_mps": self.max_speed_mps,
            "color": self.color,
            "parent_coarse_label": self.parent_coarse_label,
            "family": self.family,
            "project_class": self.project_class or self.name,
        }


CLASSES: tuple[ClassSpec, ...] = (
    ClassSpec(
        name="car",
        label="Car",
        nuscenes_category="vehicle.car",
        default_size_wlh=(1.92, 4.62, 1.72),
        rigid=True,
        max_speed_mps=38.0,
        color="#38bdf8",
        parent_coarse_label="car",
        family="road_vehicle",
        project_class="car",
    ),
    ClassSpec(
        name="truck",
        label="Truck",
        nuscenes_category="vehicle.truck",
        default_size_wlh=(2.50, 7.20, 2.95),
        rigid=True,
        max_speed_mps=32.0,
        color="#f59e0b",
        parent_coarse_label="truck",
        family="road_vehicle",
        project_class="truck",
    ),
    ClassSpec(
        name="bus",
        label="Bus",
        nuscenes_category="vehicle.bus.rigid",
        default_size_wlh=(2.90, 11.20, 3.35),
        rigid=True,
        max_speed_mps=28.0,
        color="#fb923c",
        parent_coarse_label="bus",
        family="road_vehicle",
        project_class="bus",
    ),
    ClassSpec(
        name="pedestrian",
        label="Pedestrian",
        nuscenes_category="human.pedestrian.adult",
        default_size_wlh=(0.68, 0.72, 1.76),
        rigid=False,
        max_speed_mps=8.5,
        color="#34d399",
        parent_coarse_label="pedestrian",
        family="vru",
        project_class="pedestrian",
    ),
    ClassSpec(
        name="motorcycle",
        label="Motorcycle",
        nuscenes_category="vehicle.motorcycle",
        default_size_wlh=(0.80, 2.15, 1.50),
        rigid=True,
        max_speed_mps=35.0,
        color="#a78bfa",
        parent_coarse_label="motorcycle",
        family="vru",
        project_class="motorcycle",
    ),
    ClassSpec(
        name="bicycle",
        label="Bicycle",
        nuscenes_category="vehicle.bicycle",
        default_size_wlh=(0.65, 1.75, 1.35),
        rigid=True,
        max_speed_mps=15.0,
        color="#f472b6",
        parent_coarse_label="bicycle",
        family="vru",
        project_class="bicycle",
    ),
    ClassSpec(
        name="barrier",
        label="Barrier",
        nuscenes_category="movable_object.barrier",
        default_size_wlh=(2.45, 0.55, 1.00),
        rigid=True,
        max_speed_mps=2.0,
        color="#94a3b8",
        parent_coarse_label="barrier",
        family="stationary",
        project_class="barrier",
    ),
    ClassSpec(
        name="traffic_cone",
        label="Traffic Cone",
        nuscenes_category="movable_object.trafficcone",
        default_size_wlh=(0.42, 0.42, 1.05),
        rigid=True,
        max_speed_mps=2.0,
        color="#facc15",
        parent_coarse_label="traffic_cone",
        family="stationary",
        project_class="traffic_cone",
    ),
)

CLASS_BY_NAME: dict[str, ClassSpec] = {c.name: c for c in CLASSES}

# All 23 native nuScenes categories (v1.0-mini and v1.0-trainval category.json)
NATIVE_CATEGORY_SPECS: dict[str, ClassSpec] = {
    "animal": ClassSpec(
        name="animal",
        label="Animal",
        nuscenes_category="animal",
        default_size_wlh=(0.35, 0.85, 0.65),
        rigid=False,
        max_speed_mps=12.0,
        color="#fb7185",
        parent_coarse_label=None,
        family="vru",
        project_class="animal",
    ),
    "human.pedestrian.adult": ClassSpec(
        name="human.pedestrian.adult",
        label="Pedestrian (Adult)",
        nuscenes_category="human.pedestrian.adult",
        default_size_wlh=(0.66, 0.72, 1.76),
        rigid=False,
        max_speed_mps=8.5,
        color="#34d399",
        parent_coarse_label="pedestrian",
        family="vru",
        project_class="pedestrian",
    ),
    "human.pedestrian.child": ClassSpec(
        name="human.pedestrian.child",
        label="Pedestrian (Child)",
        nuscenes_category="human.pedestrian.child",
        default_size_wlh=(0.48, 0.52, 1.38),
        rigid=False,
        max_speed_mps=6.5,
        color="#6ee7b7",
        parent_coarse_label="pedestrian",
        family="vru",
        project_class="pedestrian",
    ),
    "human.pedestrian.construction_worker": ClassSpec(
        name="human.pedestrian.construction_worker",
        label="Pedestrian (Construction Worker)",
        nuscenes_category="human.pedestrian.construction_worker",
        default_size_wlh=(0.68, 0.70, 1.78),
        rigid=False,
        max_speed_mps=7.5,
        color="#10b981",
        parent_coarse_label="pedestrian",
        family="vru",
        project_class="pedestrian",
    ),
    "human.pedestrian.personal_mobility": ClassSpec(
        name="human.pedestrian.personal_mobility",
        label="Personal Mobility",
        nuscenes_category="human.pedestrian.personal_mobility",
        default_size_wlh=(0.65, 1.20, 1.80),
        rigid=False,
        max_speed_mps=12.0,
        color="#2dd4bf",
        parent_coarse_label=None,
        family="vru",
        project_class="pedestrian",
    ),
    "human.pedestrian.police_officer": ClassSpec(
        name="human.pedestrian.police_officer",
        label="Pedestrian (Police Officer)",
        nuscenes_category="human.pedestrian.police_officer",
        default_size_wlh=(0.71, 0.72, 1.82),
        rigid=False,
        max_speed_mps=8.5,
        color="#059669",
        parent_coarse_label="pedestrian",
        family="vru",
        project_class="pedestrian",
    ),
    "human.pedestrian.stroller": ClassSpec(
        name="human.pedestrian.stroller",
        label="Stroller",
        nuscenes_category="human.pedestrian.stroller",
        default_size_wlh=(0.63, 0.93, 1.17),
        rigid=False,
        max_speed_mps=4.5,
        color="#a7f3d0",
        parent_coarse_label=None,
        family="vru",
        project_class="pedestrian",
    ),
    "human.pedestrian.wheelchair": ClassSpec(
        name="human.pedestrian.wheelchair",
        label="Wheelchair",
        nuscenes_category="human.pedestrian.wheelchair",
        default_size_wlh=(0.78, 1.10, 1.38),
        rigid=False,
        max_speed_mps=5.5,
        color="#5eead4",
        parent_coarse_label=None,
        family="vru",
        project_class="pedestrian",
    ),
    "movable_object.barrier": ClassSpec(
        name="movable_object.barrier",
        label="Barrier",
        nuscenes_category="movable_object.barrier",
        default_size_wlh=(2.45, 0.55, 1.00),
        rigid=True,
        max_speed_mps=2.0,
        color="#94a3b8",
        parent_coarse_label="barrier",
        family="stationary",
        project_class="barrier",
    ),
    "movable_object.debris": ClassSpec(
        name="movable_object.debris",
        label="Debris",
        nuscenes_category="movable_object.debris",
        default_size_wlh=(0.94, 0.85, 1.15),
        rigid=True,
        max_speed_mps=1.5,
        color="#64748b",
        parent_coarse_label=None,
        family="stationary",
        project_class="barrier",
    ),
    "movable_object.pushable_pullable": ClassSpec(
        name="movable_object.pushable_pullable",
        label="Pushable / Pullable",
        nuscenes_category="movable_object.pushable_pullable",
        default_size_wlh=(0.55, 0.60, 1.02),
        rigid=True,
        max_speed_mps=4.0,
        color="#9ca3af",
        parent_coarse_label=None,
        family="stationary",
        project_class="barrier",
    ),
    "movable_object.trafficcone": ClassSpec(
        name="movable_object.trafficcone",
        label="Traffic Cone",
        nuscenes_category="movable_object.trafficcone",
        default_size_wlh=(0.42, 0.42, 1.05),
        rigid=True,
        max_speed_mps=2.0,
        color="#facc15",
        parent_coarse_label="traffic_cone",
        family="stationary",
        project_class="traffic_cone",
    ),
    "static_object.bicycle_rack": ClassSpec(
        name="static_object.bicycle_rack",
        label="Bicycle Rack",
        nuscenes_category="static_object.bicycle_rack",
        default_size_wlh=(4.85, 2.15, 1.30),
        rigid=True,
        max_speed_mps=0.5,
        color="#a1a1aa",
        parent_coarse_label=None,
        family="stationary",
        project_class="bicycle_rack",
    ),
    "vehicle.bicycle": ClassSpec(
        name="vehicle.bicycle",
        label="Bicycle",
        nuscenes_category="vehicle.bicycle",
        default_size_wlh=(0.65, 1.75, 1.35),
        rigid=True,
        max_speed_mps=15.0,
        color="#f472b6",
        parent_coarse_label="bicycle",
        family="vru",
        project_class="bicycle",
    ),
    "vehicle.bus.bendy": ClassSpec(
        name="vehicle.bus.bendy",
        label="Bus (Bendy)",
        nuscenes_category="vehicle.bus.bendy",
        default_size_wlh=(2.95, 10.50, 3.45),
        rigid=True,
        max_speed_mps=26.0,
        color="#ea580c",
        parent_coarse_label="bus",
        family="road_vehicle",
        project_class="bus",
    ),
    "vehicle.bus.rigid": ClassSpec(
        name="vehicle.bus.rigid",
        label="Bus (Rigid)",
        nuscenes_category="vehicle.bus.rigid",
        default_size_wlh=(2.90, 11.80, 3.38),
        rigid=True,
        max_speed_mps=28.0,
        color="#fb923c",
        parent_coarse_label="bus",
        family="road_vehicle",
        project_class="bus",
    ),
    "vehicle.car": ClassSpec(
        name="vehicle.car",
        label="Car",
        nuscenes_category="vehicle.car",
        default_size_wlh=(1.92, 4.62, 1.72),
        rigid=True,
        max_speed_mps=38.0,
        color="#38bdf8",
        parent_coarse_label="car",
        family="road_vehicle",
        project_class="car",
    ),
    "vehicle.construction": ClassSpec(
        name="vehicle.construction",
        label="Construction Vehicle",
        nuscenes_category="vehicle.construction",
        default_size_wlh=(2.74, 6.05, 3.05),
        rigid=True,
        max_speed_mps=22.0,
        color="#d97706",
        parent_coarse_label="construction_vehicle",
        family="road_vehicle",
        project_class="truck",
    ),
    "vehicle.emergency.ambulance": ClassSpec(
        name="vehicle.emergency.ambulance",
        label="Emergency (Ambulance)",
        nuscenes_category="vehicle.emergency.ambulance",
        default_size_wlh=(2.15, 5.65, 2.45),
        rigid=True,
        max_speed_mps=38.0,
        color="#ef4444",
        parent_coarse_label=None,
        family="road_vehicle",
        project_class="truck",
    ),
    "vehicle.emergency.police": ClassSpec(
        name="vehicle.emergency.police",
        label="Emergency (Police)",
        nuscenes_category="vehicle.emergency.police",
        default_size_wlh=(2.05, 4.96, 1.82),
        rigid=True,
        max_speed_mps=42.0,
        color="#3b82f6",
        parent_coarse_label=None,
        family="road_vehicle",
        project_class="truck",
    ),
    "vehicle.motorcycle": ClassSpec(
        name="vehicle.motorcycle",
        label="Motorcycle",
        nuscenes_category="vehicle.motorcycle",
        default_size_wlh=(0.80, 2.15, 1.50),
        rigid=True,
        max_speed_mps=35.0,
        color="#a78bfa",
        parent_coarse_label="motorcycle",
        family="vru",
        project_class="motorcycle",
    ),
    "vehicle.trailer": ClassSpec(
        name="vehicle.trailer",
        label="Trailer",
        nuscenes_category="vehicle.trailer",
        default_size_wlh=(2.89, 13.25, 4.02),
        rigid=True,
        max_speed_mps=30.0,
        color="#b45309",
        parent_coarse_label="trailer",
        family="road_vehicle",
        project_class="truck",
    ),
    "vehicle.truck": ClassSpec(
        name="vehicle.truck",
        label="Truck",
        nuscenes_category="vehicle.truck",
        default_size_wlh=(2.50, 7.20, 2.95),
        rigid=True,
        max_speed_mps=32.0,
        color="#f59e0b",
        parent_coarse_label="truck",
        family="road_vehicle",
        project_class="truck",
    ),
}

ALL_NATIVE_CATEGORIES: tuple[str, ...] = tuple(sorted(NATIVE_CATEGORY_SPECS.keys()))

COARSE_TO_NATIVE_CHILDREN: dict[str, tuple[str, ...]] = {
    "car": ("vehicle.car",),
    "truck": ("vehicle.truck",),
    "bus": ("vehicle.bus.bendy", "vehicle.bus.rigid"),
    "trailer": ("vehicle.trailer",),
    "construction_vehicle": ("vehicle.construction",),
    "pedestrian": (
        "human.pedestrian.adult",
        "human.pedestrian.child",
        "human.pedestrian.construction_worker",
        "human.pedestrian.police_officer",
    ),
    "motorcycle": ("vehicle.motorcycle",),
    "bicycle": ("vehicle.bicycle",),
    "traffic_cone": ("movable_object.trafficcone",),
    "barrier": ("movable_object.barrier",),
}

_UNAMBIGUOUS_COARSE_TO_NATIVE: dict[str, tuple[str, str, str]] = {
    # alias_lower -> (native_category, project_class, parent_coarse_label)
    "car": ("vehicle.car", "car", "car"),
    "sedan": ("vehicle.car", "car", "car"),
    "suv": ("vehicle.car", "car", "car"),
    "truck": ("vehicle.truck", "truck", "truck"),
    "trailer": ("vehicle.trailer", "truck", "trailer"),
    "construction_vehicle": ("vehicle.construction", "truck", "construction_vehicle"),
    "motorcycle": ("vehicle.motorcycle", "motorcycle", "motorcycle"),
    "moto": ("vehicle.motorcycle", "motorcycle", "motorcycle"),
    "motorbike": ("vehicle.motorcycle", "motorcycle", "motorcycle"),
    "bicycle": ("vehicle.bicycle", "bicycle", "bicycle"),
    "bike": ("vehicle.bicycle", "bicycle", "bicycle"),
    "cyclist": ("vehicle.bicycle", "bicycle", "bicycle"),
    "traffic_cone": ("movable_object.trafficcone", "traffic_cone", "traffic_cone"),
    "trafficcone": ("movable_object.trafficcone", "traffic_cone", "traffic_cone"),
    "cone": ("movable_object.trafficcone", "traffic_cone", "traffic_cone"),
    "barrier": ("movable_object.barrier", "barrier", "barrier"),
}

_AMBIGUOUS_COARSE_ALIASES: dict[str, str] = {
    "pedestrian": "pedestrian",
    "ped": "pedestrian",
    "person": "pedestrian",
    "bus": "bus",
}

_CLASS_AGNOSTIC_ALIASES: frozenset[str] = frozenset(
    {
        "proposal.class_agnostic",
        "class_agnostic",
        "unknown_object",
        "lidar_proposal",
        "unclassified",
    }
)

_COARSE_ONLY_SPECS: dict[str, ClassSpec] = {
    "pedestrian": ClassSpec(
        name="pedestrian",
        label="Pedestrian (Coarse)",
        nuscenes_category="pedestrian",
        default_size_wlh=(0.68, 0.72, 1.76),
        rigid=False,
        max_speed_mps=8.5,
        color="#34d399",
        parent_coarse_label="pedestrian",
        family="vru",
        project_class="pedestrian",
    ),
    "bus": ClassSpec(
        name="bus",
        label="Bus (Coarse)",
        nuscenes_category="bus",
        default_size_wlh=(2.90, 11.20, 3.35),
        rigid=True,
        max_speed_mps=28.0,
        color="#fb923c",
        parent_coarse_label="bus",
        family="road_vehicle",
        project_class="bus",
    ),
    CLASS_AGNOSTIC_CATEGORY: ClassSpec(
        name=CLASS_AGNOSTIC_CATEGORY,
        label="Class-Agnostic Proposal",
        nuscenes_category=CLASS_AGNOSTIC_CATEGORY,
        default_size_wlh=(1.40, 2.40, 1.55),
        rigid=False,
        max_speed_mps=25.0,
        color="#cbd5e1",
        parent_coarse_label=None,
        family="other",
        project_class="unknown_object",
    ),
}

_FALLBACK_CLASS_SPEC = ClassSpec(
    name="custom",
    label="Custom Object",
    nuscenes_category="custom.unknown",
    default_size_wlh=(1.20, 1.80, 1.50),
    rigid=False,
    max_speed_mps=15.0,
    color="#e2e8f0",
    parent_coarse_label=None,
    family="other",
    project_class="custom",
)

# Categories with 0 samples in v1.0-mini (and 0 local sensor files in v1.0-trainval)
ZERO_MINI_SAMPLE_CATEGORIES: frozenset[str] = frozenset(
    {
        "animal",
        "human.pedestrian.stroller",
        "human.pedestrian.wheelchair",
        "vehicle.emergency.ambulance",
        "vehicle.emergency.police",
    }
)

WORKFLOW_STATUSES: tuple[str, ...] = (
    "todo",
    "pre_labeled",
    "in_labeling",
    "in_qa",
    "rework",
    "approved",
    "exported",
)
BOX_SOURCES: tuple[str, ...] = ("keyframe", "interpolated", "propagated", "prelabel")
ISSUE_TYPES: tuple[str, ...] = (
    "box_fit",
    "heading",
    "class_error",
    "missing_object",
    "false_positive",
    "id_switch",
    "size_drift",
    "other",
)
ISSUE_SEVERITIES: tuple[str, ...] = ("blocker", "minor")
ISSUE_STATUSES: tuple[str, ...] = ("open", "resolved", "wontfix")
ROLES: tuple[str, ...] = ("labeler", "reviewer", "admin", "system")

_EXACT_ALIASES: dict[str, str] = {
    "car": "car",
    "vehicle.car": "car",
    "sedan": "car",
    "suv": "car",
    "truck": "truck",
    "vehicle.truck": "truck",
    "vehicle.trailer": "truck",
    "vehicle.construction": "truck",
    "trailer": "truck",
    "construction_vehicle": "truck",
    "bus": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.bus.bendy": "bus",
    "pedestrian": "pedestrian",
    "ped": "pedestrian",
    "person": "pedestrian",
    "motorcycle": "motorcycle",
    "moto": "motorcycle",
    "motorbike": "motorcycle",
    "vehicle.motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "cyclist": "bicycle",
    "vehicle.bicycle": "bicycle",
    "barrier": "barrier",
    "movable_object.barrier": "barrier",
    "movable_object.debris": "barrier",
    "movable_object.pushable_pullable": "barrier",
    "traffic_cone": "traffic_cone",
    "trafficcone": "traffic_cone",
    "cone": "traffic_cone",
    "movable_object.trafficcone": "traffic_cone",
}


def normalize_class_name(raw: str) -> str:
    """Normalize a canonical 8-class name, short alias, or compatible nuScenes category string."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Unknown object class: {raw!r}")
    key = raw.strip().lower()
    if key in _EXACT_ALIASES:
        return _EXACT_ALIASES[key]
    if key.startswith("vehicle.emergency."):
        return "truck"
    if key.startswith("vehicle.bus."):
        return "bus"
    if key.startswith("human.pedestrian."):
        return "pedestrian"
    raise ValueError(f"Unknown object class: {raw!r}")


def try_normalize_class_name(raw: str) -> str | None:
    """Return canonical 8-class project name or None if outside the 8-class alias table."""
    try:
        return normalize_class_name(raw)
    except ValueError:
        return None


def to_nuscenes_category(class_name: str, original_category: str | None = None) -> str:
    """Return nuScenes category string, preserving original_category if compatible."""
    canonical = normalize_class_name(class_name)
    if original_category and isinstance(original_category, str) and original_category.strip():
        orig = original_category.strip()
        if try_normalize_class_name(orig) == canonical and "." in orig:
            return orig
    return CLASS_BY_NAME[canonical].nuscenes_category


def get_class_spec(class_name: str) -> ClassSpec:
    """Look up legacy 8-class ClassSpec from canonical name or alias."""
    return CLASS_BY_NAME[normalize_class_name(class_name)]


def resolve_category(raw_category: str, *, confirmed_fine: bool = False) -> CategoryRecord:
    """Resolve any native, coarse detector, class-agnostic, or custom category losslessly.

    Hard rules:
    - Exact native 23-class string -> ``granularity="fine_confirmed"``.
    - Ambiguous coarse parent labels (``"pedestrian"`` or ``"bus"``) NEVER invent a fine
      nuScenes subtype (never promoted to ``human.pedestrian.adult`` or ``vehicle.bus.rigid``).
    - ``"proposal.class_agnostic"`` / ``"unknown_object"`` -> ``granularity="class_agnostic"``,
      ``needs_categorization=True``.
    - Any unknown future category string (e.g., ``"custom.autonomous_delivery_bot"``) is
      preserved verbatim with ``project_class="custom"`` and ``granularity="custom_unknown"``.
    """
    if not isinstance(raw_category, str) or not raw_category.strip():
        raise ValueError(f"raw_category must be a non-empty string, got {raw_category!r}")
    cleaned = raw_category.strip()
    key = cleaned.lower()

    if key in _CLASS_AGNOSTIC_ALIASES:
        return CategoryRecord(
            native_category=CLASS_AGNOSTIC_CATEGORY,
            project_class="unknown_object",
            granularity="class_agnostic",
            needs_categorization=True,
            parent_coarse_label=None,
        )

    if key in NATIVE_CATEGORY_SPECS:
        spec = NATIVE_CATEGORY_SPECS[key]
        return CategoryRecord(
            native_category=spec.nuscenes_category,
            project_class=spec.project_class or spec.name,
            granularity="fine_confirmed",
            needs_categorization=False,
            parent_coarse_label=spec.parent_coarse_label,
        )

    if key in _AMBIGUOUS_COARSE_ALIASES:
        coarse = _AMBIGUOUS_COARSE_ALIASES[key]
        return CategoryRecord(
            native_category=coarse,
            project_class=coarse,
            granularity="detector_coarse",
            needs_categorization=False,
            parent_coarse_label=coarse,
        )

    if key in _UNAMBIGUOUS_COARSE_TO_NATIVE:
        native_cat, proj_cls, parent_coarse = _UNAMBIGUOUS_COARSE_TO_NATIVE[key]
        return CategoryRecord(
            native_category=native_cat,
            project_class=proj_cls,
            granularity="fine_confirmed" if confirmed_fine else "detector_coarse",
            needs_categorization=False,
            parent_coarse_label=parent_coarse,
        )

    return CategoryRecord(
        native_category=cleaned,
        project_class="custom",
        granularity="custom_unknown",
        needs_categorization=False,
        parent_coarse_label=None,
    )


def get_native_class_spec(category_or_class: str) -> ClassSpec:
    """Look up ClassSpec for any native, coarse, class-agnostic, or unknown category safely."""
    if not isinstance(category_or_class, str) or not category_or_class.strip():
        return _FALLBACK_CLASS_SPEC
    cleaned = category_or_class.strip()
    key = cleaned.lower()

    if key in NATIVE_CATEGORY_SPECS:
        return NATIVE_CATEGORY_SPECS[key]
    if key in _CLASS_AGNOSTIC_ALIASES:
        return _COARSE_ONLY_SPECS[CLASS_AGNOSTIC_CATEGORY]
    if key in _AMBIGUOUS_COARSE_ALIASES:
        return _COARSE_ONLY_SPECS[_AMBIGUOUS_COARSE_ALIASES[key]]
    if key in _UNAMBIGUOUS_COARSE_TO_NATIVE:
        native_cat = _UNAMBIGUOUS_COARSE_TO_NATIVE[key][0]
        return NATIVE_CATEGORY_SPECS[native_cat]
    norm = try_normalize_class_name(cleaned)
    if norm is not None and norm in CLASS_BY_NAME:
        return CLASS_BY_NAME[norm]

    label = cleaned.replace(".", " - ").replace("_", " ").title()
    return ClassSpec(
        name=cleaned,
        label=label,
        nuscenes_category=cleaned,
        default_size_wlh=_FALLBACK_CLASS_SPEC.default_size_wlh,
        rigid=False,
        max_speed_mps=_FALLBACK_CLASS_SPEC.max_speed_mps,
        color=_FALLBACK_CLASS_SPEC.color,
        parent_coarse_label=None,
        family="other",
        project_class="custom",
    )


def category_family(category_or_class: str) -> str:
    """Return kinematic family ('road_vehicle' | 'vru' | 'stationary' | 'other')."""
    return get_native_class_spec(category_or_class).family


def are_categories_compatible(cat_a: str, cat_b: str) -> bool:
    """Check whether two category labels can associate to the same physical object track.

    - Class-agnostic proposals are compatible with any category.
    - Exact native matches are compatible.
    - Coarse parent labels ('pedestrian', 'bus', etc.) are compatible with their fine children.
    - Cross-family vehicle <-> pedestrian/stationary merges are forbidden.
    """
    rec_a = resolve_category(cat_a)
    rec_b = resolve_category(cat_b)
    if rec_a.granularity == "class_agnostic" or rec_b.granularity == "class_agnostic":
        return True
    if rec_a.native_category == rec_b.native_category:
        return True
    if rec_a.granularity == "detector_coarse" and rec_a.parent_coarse_label:
        children = COARSE_TO_NATIVE_CHILDREN.get(rec_a.parent_coarse_label, ())
        if rec_b.native_category in children:
            return True
    if rec_b.granularity == "detector_coarse" and rec_b.parent_coarse_label:
        children = COARSE_TO_NATIVE_CHILDREN.get(rec_b.parent_coarse_label, ())
        if rec_a.native_category in children:
            return True
    return False


def _static_capability_for_category(native_category: str, has_mini_samples: bool | None) -> dict[str, str]:
    spec = NATIVE_CATEGORY_SPECS.get(native_category)
    if spec is None:
        return {
            "local_khoa_detector": "unsupported",
            "centerpoint_10class_capability": "manual_only",
            "class_agnostic_lidar_proposal": "supported",
            "manual_studio_support": "supported",
            "support_tier": "manual_only",
            "notes": "Arbitrary unknown/future custom category; preserved losslessly through storage, editing, and export.",
        }

    parent = spec.parent_coarse_label
    zero_mini = (
        (not has_mini_samples)
        if has_mini_samples is not None
        else (native_category in ZERO_MINI_SAMPLE_CATEGORIES)
    )

    if native_category == "vehicle.car":
        return {
            "local_khoa_detector": "supported",
            "centerpoint_10class_capability": "supported",
            "class_agnostic_lidar_proposal": "supported",
            "manual_studio_support": "supported",
            "support_tier": "supported",
            "notes": "Verified local Khoa CenterPoint car replay (3,370 mini_val / 6,298 mini_train) plus full Studio workflow.",
        }

    if parent in AMBIGUOUS_COARSE_LABELS:
        if zero_mini:
            return {
                "local_khoa_detector": "unsupported_locally_colab_required",
                "centerpoint_10class_capability": "coarse",
                "class_agnostic_lidar_proposal": "no_local_sensor_evidence",
                "manual_studio_support": "supported",
                "support_tier": "no_evidence",
                "notes": (
                    f"CenterPoint emits coarse parent '{parent}' only (never auto-promoted to {native_category}); "
                    "0 samples in v1.0-mini and 0 local trainval sensor files."
                ),
            }
        return {
            "local_khoa_detector": "unsupported_locally_colab_required",
            "centerpoint_10class_capability": "coarse",
            "class_agnostic_lidar_proposal": "supported",
            "manual_studio_support": "supported",
            "support_tier": "coarse",
            "notes": (
                f"CenterPoint checkpoint emits coarse parent '{parent}' only (requires Colab all-class run); "
                f"fine subtype {native_category} requires human confirmation."
            ),
        }

    if parent is not None:
        return {
            "local_khoa_detector": "unsupported_locally_colab_required",
            "centerpoint_10class_capability": "supported",
            "class_agnostic_lidar_proposal": "supported",
            "manual_studio_support": "supported",
            "support_tier": "supported",
            "notes": (
                f"1-to-1 CenterPoint head '{parent}' supported by pretrained checkpoint 657f67e0; "
                "absent from local car-only Khoa files until Colab all-class run is imported."
            ),
        }

    if zero_mini:
        return {
            "local_khoa_detector": "unsupported",
            "centerpoint_10class_capability": "no_evidence",
            "class_agnostic_lidar_proposal": "no_local_sensor_evidence",
            "manual_studio_support": "supported",
            "support_tier": "no_evidence",
            "notes": (
                "Not in CenterPoint 10-class head; 0 GT samples in sensor-backed v1.0-mini and "
                "0 local LiDAR/camera sensor files in v1.0-trainval; training a missing-class head is unsupported locally."
            ),
        }

    return {
        "local_khoa_detector": "unsupported",
        "centerpoint_10class_capability": "manual_only",
        "class_agnostic_lidar_proposal": "supported",
        "manual_studio_support": "supported",
        "support_tier": "manual_only",
        "notes": (
            "Not in CenterPoint 10-class head; supported via manual Studio creation/editing and "
            "class-agnostic LiDAR proposals (marked needs_categorization)."
        ),
    }


def build_class_support_matrix(
    mini_dataroot: str | Path | None = None,
    trainval_dataroot: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Build per-class capability & coverage matrix across all 23 native categories + custom.*.

    When ``mini_dataroot`` and/or ``trainval_dataroot`` are supplied, queries the offline
    dataset auditor in ``n1_02b.nuscenes_mini`` for exact box/instance counts and sensor
    availability. When called with ``None`` (e.g., Studio runtime ``/api/taxonomy``), returns
    the static capability matrix without reading any annotation files from disk.
    """
    mini_counts: dict[str, Any] | None = None
    mini_sensors: dict[str, Any] | None = None
    trainval_counts: dict[str, Any] | None = None
    trainval_sensors: dict[str, Any] | None = None

    if mini_dataroot is not None or trainval_dataroot is not None:
        from n1_02b.nuscenes_mini import (
            audit_dataset_category_counts,
            inventory_dataroot_sensors,
        )

        if mini_dataroot is not None and Path(mini_dataroot).exists():
            mini_counts = audit_dataset_category_counts(mini_dataroot, version="v1.0-mini")
            mini_sensors = inventory_dataroot_sensors(mini_dataroot, version="v1.0-mini")
        if trainval_dataroot is not None and Path(trainval_dataroot).exists():
            trainval_counts = audit_dataset_category_counts(trainval_dataroot, version="v1.0-trainval")
            trainval_sensors = inventory_dataroot_sensors(trainval_dataroot, version="v1.0-trainval")

    rows: list[dict[str, Any]] = []
    for cat_name in ALL_NATIVE_CATEGORIES:
        spec = NATIVE_CATEGORY_SPECS[cat_name]
        mini_train_boxes = None
        mini_train_instances = None
        mini_val_boxes = None
        mini_val_instances = None
        mini_total_boxes = None
        mini_total_instances = None
        has_mini_samples: bool | None = None
        if mini_counts is not None:
            mini_train_boxes = int(mini_counts["split_boxes_by_category"].get("mini_train", {}).get(cat_name, 0))
            mini_train_instances = int(
                mini_counts["split_instances_by_category"].get("mini_train", {}).get(cat_name, 0)
            )
            mini_val_boxes = int(mini_counts["split_boxes_by_category"].get("mini_val", {}).get(cat_name, 0))
            mini_val_instances = int(
                mini_counts["split_instances_by_category"].get("mini_val", {}).get(cat_name, 0)
            )
            mini_total_boxes = int(mini_counts["total_boxes_by_category"].get(cat_name, 0))
            mini_total_instances = int(mini_counts["total_instances_by_category"].get(cat_name, 0))
            has_mini_samples = mini_total_boxes > 0

        trainval_boxes = None
        trainval_instances = None
        if trainval_counts is not None:
            trainval_boxes = int(trainval_counts["total_boxes_by_category"].get(cat_name, 0))
            trainval_instances = int(trainval_counts["total_instances_by_category"].get(cat_name, 0))

        cap = _static_capability_for_category(cat_name, has_mini_samples)
        rows.append(
            {
                "native_category": cat_name,
                "label": spec.label,
                "project_class": spec.project_class or spec.name,
                "family": spec.family,
                "rigid": spec.rigid,
                "default_size_wlh": list(spec.default_size_wlh),
                "parent_coarse_label": spec.parent_coarse_label,
                "mini_train_boxes": mini_train_boxes,
                "mini_train_instances": mini_train_instances,
                "mini_val_boxes": mini_val_boxes,
                "mini_val_instances": mini_val_instances,
                "mini_total_boxes": mini_total_boxes,
                "mini_total_instances": mini_total_instances,
                "mini_lidar_keyframes_on_disk": (
                    int(mini_sensors["lidar_keyframes_on_disk"]) if mini_sensors is not None else None
                ),
                "trainval_boxes": trainval_boxes,
                "trainval_instances": trainval_instances,
                "trainval_lidar_keyframes_on_disk": (
                    int(trainval_sensors["lidar_keyframes_on_disk"]) if trainval_sensors is not None else None
                ),
                "local_khoa_detector": cap["local_khoa_detector"],
                "centerpoint_10class_capability": cap["centerpoint_10class_capability"],
                "class_agnostic_lidar_proposal": cap["class_agnostic_lidar_proposal"],
                "manual_studio_support": cap["manual_studio_support"],
                "support_tier": cap["support_tier"],
                "notes": cap["notes"],
            }
        )

    custom_cap = _static_capability_for_category("custom.*", None)
    rows.append(
        {
            "native_category": "custom.*",
            "label": "Custom / Unknown Future Category",
            "project_class": "custom",
            "family": "other",
            "rigid": False,
            "default_size_wlh": list(_FALLBACK_CLASS_SPEC.default_size_wlh),
            "parent_coarse_label": None,
            "mini_train_boxes": 0 if mini_counts is not None else None,
            "mini_train_instances": 0 if mini_counts is not None else None,
            "mini_val_boxes": 0 if mini_counts is not None else None,
            "mini_val_instances": 0 if mini_counts is not None else None,
            "mini_total_boxes": 0 if mini_counts is not None else None,
            "mini_total_instances": 0 if mini_counts is not None else None,
            "mini_lidar_keyframes_on_disk": (
                int(mini_sensors["lidar_keyframes_on_disk"]) if mini_sensors is not None else None
            ),
            "trainval_boxes": 0 if trainval_counts is not None else None,
            "trainval_instances": 0 if trainval_counts is not None else None,
            "trainval_lidar_keyframes_on_disk": (
                int(trainval_sensors["lidar_keyframes_on_disk"]) if trainval_sensors is not None else None
            ),
            "local_khoa_detector": custom_cap["local_khoa_detector"],
            "centerpoint_10class_capability": custom_cap["centerpoint_10class_capability"],
            "class_agnostic_lidar_proposal": custom_cap["class_agnostic_lidar_proposal"],
            "manual_studio_support": custom_cap["manual_studio_support"],
            "support_tier": custom_cap["support_tier"],
            "notes": custom_cap["notes"],
        }
    )
    return rows


def taxonomy_payload() -> dict[str, Any]:
    """Serializable taxonomy and workflow enum payload for GET /api/taxonomy."""
    return {
        "taxonomy_version": TAXONOMY_VERSION,
        "classes": [c.to_dict() for c in CLASSES],
        "native_categories": [NATIVE_CATEGORY_SPECS[k].to_dict() for k in ALL_NATIVE_CATEGORIES],
        "coarse_detector_classes": list(COARSE_DETECTOR_CATEGORIES),
        "class_agnostic_category": CLASS_AGNOSTIC_CATEGORY,
        "families": list(CATEGORY_FAMILIES),
        "support_matrix": build_class_support_matrix(),
        "workflow_statuses": list(WORKFLOW_STATUSES),
        "box_sources": list(BOX_SOURCES),
        "issue_types": list(ISSUE_TYPES),
        "issue_severities": list(ISSUE_SEVERITIES),
        "issue_statuses": list(ISSUE_STATUSES),
        "roles": list(ROLES),
    }
