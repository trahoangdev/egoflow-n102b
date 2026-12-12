"""Shared production contract for all-class 3D annotation, provenance, uncertainty, and lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from n1_02b.contract import (
    AnchorBox,
    PoseTransform,
    QuatWXYZ,
    Vec3,
    box_global_to_lidar,
    box_lidar_to_global,
    quat_normalize,
    yaw_from_quat,
)

CONTRACT_VERSION = "g05-studio-prod-contract-1.0"
TAXONOMY_VERSION = "nuscenes-all23-plus-custom-1.0"

CATEGORY_GRANULARITIES: tuple[str, ...] = (
    "fine_confirmed",
    "detector_coarse",
    "class_agnostic",
    "custom_unknown",
)

SOURCE_KINDS: tuple[str, ...] = (
    "confirmed_anchor",
    "accepted_segment",
    "interpolated_draft",
    "propagated_draft",
    "detector_prelabel",
    "lidar_proposal",
    "absence_marker",
)

REVIEW_STATES: tuple[str, ...] = (
    "confirmed",
    "reviewed_accepted",
    "unreviewed_draft",
    "needs_categorization",
    "rejected",
    "absent",
)

VISIBILITY_STATES: tuple[str, ...] = (
    "full",
    "partial",
    "heavy",
    "unknown",
    "absent",
)

CALIBRATION_SUPPORT_LEVELS: tuple[str, ...] = (
    "calibrated",
    "high_risk",
    "insufficient_evidence",
    "no_sensor_support",
)


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    return float(value)


def _opt_finite_float(value: object, name: str) -> float | None:
    if value is None:
        return None
    return _finite_float(value, name)


@dataclass(frozen=True)
class CategoryRecord:
    """Lossless category representation preserving native, coarse, class-agnostic, and unknown labels.

    Hard rule: Never invent a fine subtype (e.g., ``human.pedestrian.adult`` or ``vehicle.bus.rigid``)
    when the available evidence only specifies a coarse parent label (``pedestrian`` or ``bus``).
    """

    native_category: str
    project_class: str
    granularity: str = "fine_confirmed"
    needs_categorization: bool = False
    parent_coarse_label: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.native_category, str) or not self.native_category.strip():
            raise ValueError(f"native_category must be non-empty, got {self.native_category!r}")
        if not isinstance(self.project_class, str) or not self.project_class.strip():
            raise ValueError(f"project_class must be non-empty, got {self.project_class!r}")
        if self.granularity not in CATEGORY_GRANULARITIES:
            raise ValueError(f"Unsupported granularity {self.granularity!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "native_category": self.native_category,
            "project_class": self.project_class,
            "granularity": self.granularity,
            "needs_categorization": bool(self.needs_categorization),
            "parent_coarse_label": self.parent_coarse_label,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CategoryRecord":
        return cls(
            native_category=str(data["native_category"]).strip(),
            project_class=str(data["project_class"]).strip(),
            granularity=str(data.get("granularity") or "fine_confirmed").strip(),
            needs_categorization=bool(data.get("needs_categorization", False)),
            parent_coarse_label=(
                str(data["parent_coarse_label"]).strip()
                if data.get("parent_coarse_label")
                else None
            ),
        )


@dataclass(frozen=True)
class ProvenanceRecord:
    """Complete lineage distinguishing confirmed human anchors, accepted drafts, and model proposals."""

    source_kind: str = "confirmed_anchor"
    review_state: str = "confirmed"
    detector_track_id: str | None = None
    model_id: str | None = None
    checkpoint_sha256: str | None = None
    input_sha256: str | None = None
    taxonomy_version: str = TAXONOMY_VERSION
    method_requested: str = "manual"
    method_used: str = "manual"
    fallback_reason: str | None = None
    anchor_frame_indices: tuple[int, ...] = ()
    anchor_timestamps_us: tuple[int, ...] = ()
    prediction_version_id: str | None = None

    def __post_init__(self) -> None:
        if self.source_kind not in SOURCE_KINDS:
            raise ValueError(f"Unsupported source_kind {self.source_kind!r}")
        if self.review_state not in REVIEW_STATES:
            raise ValueError(f"Unsupported review_state {self.review_state!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_kind": self.source_kind,
            "review_state": self.review_state,
            "detector_track_id": self.detector_track_id,
            "model_id": self.model_id,
            "checkpoint_sha256": self.checkpoint_sha256,
            "input_sha256": self.input_sha256,
            "taxonomy_version": self.taxonomy_version,
            "method_requested": self.method_requested,
            "method_used": self.method_used,
            "fallback_reason": self.fallback_reason,
            "anchor_frame_indices": list(self.anchor_frame_indices),
            "anchor_timestamps_us": list(self.anchor_timestamps_us),
            "prediction_version_id": self.prediction_version_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProvenanceRecord":
        return cls(
            source_kind=str(data.get("source_kind") or "confirmed_anchor"),
            review_state=str(data.get("review_state") or "confirmed"),
            detector_track_id=(str(data["detector_track_id"]) if data.get("detector_track_id") else None),
            model_id=(str(data["model_id"]) if data.get("model_id") else None),
            checkpoint_sha256=(str(data["checkpoint_sha256"]) if data.get("checkpoint_sha256") else None),
            input_sha256=(str(data["input_sha256"]) if data.get("input_sha256") else None),
            taxonomy_version=str(data.get("taxonomy_version") or TAXONOMY_VERSION),
            method_requested=str(data.get("method_requested") or "manual"),
            method_used=str(data.get("method_used") or "manual"),
            fallback_reason=(str(data["fallback_reason"]) if data.get("fallback_reason") else None),
            anchor_frame_indices=tuple(int(i) for i in data.get("anchor_frame_indices", ())),
            anchor_timestamps_us=tuple(int(t) for t in data.get("anchor_timestamps_us", ())),
            prediction_version_id=(
                str(data["prediction_version_id"]) if data.get("prediction_version_id") else None
            ),
        )


@dataclass(frozen=True)
class UncertaintyRecord:
    """Observable label-free calibration & review risk metadata for a box or track segment."""

    est_pass_prob_095: float | None = None
    calibration_support: str = "insufficient_evidence"
    risk_score: float = 0.0
    risk_reasons: tuple[str, ...] = ()
    recommended_max_gap_s: float | None = None
    suggested_review_frame: int | None = None
    sensor_residual_m: float | None = None
    lidar_point_count: int | None = None
    association_margin: float | None = None

    def __post_init__(self) -> None:
        if self.calibration_support not in CALIBRATION_SUPPORT_LEVELS:
            raise ValueError(f"Unsupported calibration_support {self.calibration_support!r}")
        if self.est_pass_prob_095 is not None:
            p = _finite_float(self.est_pass_prob_095, "est_pass_prob_095")
            if p < 0.0 or p > 1.0:
                raise ValueError(f"est_pass_prob_095 must be in [0, 1], got {p}")
        r = _finite_float(self.risk_score, "risk_score")
        if r < 0.0 or r > 1.0:
            raise ValueError(f"risk_score must be in [0, 1], got {r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "est_pass_prob_095": self.est_pass_prob_095,
            "calibration_support": self.calibration_support,
            "risk_score": round(float(self.risk_score), 6),
            "risk_reasons": list(self.risk_reasons),
            "recommended_max_gap_s": self.recommended_max_gap_s,
            "suggested_review_frame": self.suggested_review_frame,
            "sensor_residual_m": self.sensor_residual_m,
            "lidar_point_count": self.lidar_point_count,
            "association_margin": self.association_margin,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UncertaintyRecord":
        return cls(
            est_pass_prob_095=_opt_finite_float(data.get("est_pass_prob_095"), "est_pass_prob_095"),
            calibration_support=str(data.get("calibration_support") or "insufficient_evidence"),
            risk_score=float(data.get("risk_score", 0.0)),
            risk_reasons=tuple(str(r) for r in data.get("risk_reasons", ())),
            recommended_max_gap_s=_opt_finite_float(data.get("recommended_max_gap_s"), "recommended_max_gap_s"),
            suggested_review_frame=(
                int(data["suggested_review_frame"])
                if data.get("suggested_review_frame") is not None
                else None
            ),
            sensor_residual_m=_opt_finite_float(data.get("sensor_residual_m"), "sensor_residual_m"),
            lidar_point_count=(
                int(data["lidar_point_count"])
                if data.get("lidar_point_count") is not None
                else None
            ),
            association_margin=_opt_finite_float(data.get("association_margin"), "association_margin"),
        )


@dataclass(frozen=True)
class AbsenceInterval:
    """Explicit track absence or occlusion interval [start_frame, end_frame] inclusive."""

    scene_token: str
    track_id: str
    start_frame: int
    end_frame: int
    reason: str = "occluded"
    note: str = ""

    def __post_init__(self) -> None:
        if self.end_frame < self.start_frame:
            raise ValueError(f"end_frame {self.end_frame} < start_frame {self.start_frame}")

    def contains(self, frame_index: int) -> bool:
        return self.start_frame <= frame_index <= self.end_frame

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_token": self.scene_token,
            "track_id": self.track_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "reason": self.reason,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AbsenceInterval":
        return cls(
            scene_token=str(data["scene_token"]),
            track_id=str(data["track_id"]),
            start_frame=int(data["start_frame"]),
            end_frame=int(data["end_frame"]),
            reason=str(data.get("reason") or "occluded"),
            note=str(data.get("note") or ""),
        )


@dataclass(frozen=True)
class CanonicalBoxState:
    """Shared cross-package 3D cuboid record in nuScenes Global coordinates."""

    scene_token: str
    sample_token: str
    frame_index: int
    timestamp_us: int
    track_id: str
    category: CategoryRecord
    center_xyz: Vec3
    size_wlh: Vec3
    rotation_wxyz: QuatWXYZ
    confirmed_anchor: bool = False
    score: float | None = None
    visibility: str = "full"
    provenance: ProvenanceRecord = field(default_factory=ProvenanceRecord)
    uncertainty: UncertaintyRecord = field(default_factory=UncertaintyRecord)
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.visibility not in VISIBILITY_STATES:
            raise ValueError(f"Unsupported visibility {self.visibility!r}")
        if any(_finite_float(v, "size_wlh") <= 0.0 for v in self.size_wlh):
            raise ValueError(f"size_wlh must be strictly positive, got {self.size_wlh!r}")
        for v in self.center_xyz:
            _finite_float(v, "center_xyz")
        quat_normalize(self.rotation_wxyz)

    def to_anchor_box(self) -> AnchorBox:
        return AnchorBox(
            scene_token=self.scene_token,
            frame_index=self.frame_index,
            sample_token=self.sample_token,
            timestamp_us=self.timestamp_us,
            track_id=self.track_id,
            center_xyz=self.center_xyz,
            size_wlh=self.size_wlh,
            rotation_wxyz=quat_normalize(self.rotation_wxyz),
            confirmed=True,
        )

    def to_lidar_pose(
        self,
        calibrated_sensor: PoseTransform,
        ego_pose: PoseTransform,
    ) -> tuple[Vec3, QuatWXYZ, float]:
        c_l, q_l = box_global_to_lidar(self.center_xyz, self.rotation_wxyz, calibrated_sensor, ego_pose)
        return c_l, q_l, math.degrees(yaw_from_quat(q_l))

    @classmethod
    def from_lidar_pose(
        cls,
        *,
        scene_token: str,
        sample_token: str,
        frame_index: int,
        timestamp_us: int,
        track_id: str,
        category: CategoryRecord,
        center_lidar_xyz: Vec3,
        size_wlh: Vec3,
        rotation_lidar_wxyz: QuatWXYZ,
        calibrated_sensor: PoseTransform,
        ego_pose: PoseTransform,
        confirmed_anchor: bool = False,
        score: float | None = None,
        visibility: str = "full",
        provenance: ProvenanceRecord | None = None,
        uncertainty: UncertaintyRecord | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> "CanonicalBoxState":
        c_g, q_g = box_lidar_to_global(center_lidar_xyz, rotation_lidar_wxyz, calibrated_sensor, ego_pose)
        return cls(
            scene_token=scene_token,
            sample_token=sample_token,
            frame_index=frame_index,
            timestamp_us=timestamp_us,
            track_id=track_id,
            category=category,
            center_xyz=c_g,
            size_wlh=size_wlh,
            rotation_wxyz=q_g,
            confirmed_anchor=confirmed_anchor,
            score=score,
            visibility=visibility,
            provenance=provenance or ProvenanceRecord(),
            uncertainty=uncertainty or UncertaintyRecord(),
            attributes=dict(attributes or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_token": self.scene_token,
            "sample_token": self.sample_token,
            "frame_index": self.frame_index,
            "timestamp_us": self.timestamp_us,
            "track_id": self.track_id,
            "category": self.category.to_dict(),
            "center_xyz": [float(v) for v in self.center_xyz],
            "size_wlh": [float(v) for v in self.size_wlh],
            "rotation_wxyz": [float(v) for v in quat_normalize(self.rotation_wxyz)],
            "confirmed_anchor": bool(self.confirmed_anchor),
            "score": self.score,
            "visibility": self.visibility,
            "provenance": self.provenance.to_dict(),
            "uncertainty": self.uncertainty.to_dict(),
            "attributes": dict(self.attributes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CanonicalBoxState":
        c = data["center_xyz"]
        s = data["size_wlh"]
        q = data["rotation_wxyz"]
        return cls(
            scene_token=str(data["scene_token"]),
            sample_token=str(data["sample_token"]),
            frame_index=int(data["frame_index"]),
            timestamp_us=int(data["timestamp_us"]),
            track_id=str(data["track_id"]),
            category=CategoryRecord.from_dict(data["category"]),
            center_xyz=(float(c[0]), float(c[1]), float(c[2])),
            size_wlh=(float(s[0]), float(s[1]), float(s[2])),
            rotation_wxyz=quat_normalize((float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
            confirmed_anchor=bool(data.get("confirmed_anchor", False)),
            score=_opt_finite_float(data.get("score"), "score"),
            visibility=str(data.get("visibility") or "full"),
            provenance=ProvenanceRecord.from_dict(data.get("provenance") or {}),
            uncertainty=UncertaintyRecord.from_dict(data.get("uncertainty") or {}),
            attributes=dict(data.get("attributes") or {}),
        )


@dataclass(frozen=True)
class SegmentRiskSummary:
    """Risk-ranked continuous track segment between anchors or draft span for Studio review."""

    segment_id: str
    scene_token: str
    track_id: str
    native_category: str
    project_class: str
    granularity: str
    start_frame: int
    end_frame: int
    start_timestamp_us: int
    end_timestamp_us: int
    span_s: float
    anchor_frames: tuple[int, ...]
    draft_frames: tuple[int, ...]
    reviewed_frames: tuple[int, ...]
    method_used: str
    review_state: str
    uncertainty: UncertaintyRecord
    has_sensor_coverage: bool = True
    missing_sensor_frames: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "scene_token": self.scene_token,
            "track_id": self.track_id,
            "native_category": self.native_category,
            "project_class": self.project_class,
            "granularity": self.granularity,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_timestamp_us": self.start_timestamp_us,
            "end_timestamp_us": self.end_timestamp_us,
            "span_s": round(float(self.span_s), 4),
            "anchor_frames": list(self.anchor_frames),
            "draft_frames": list(self.draft_frames),
            "reviewed_frames": list(self.reviewed_frames),
            "method_used": self.method_used,
            "review_state": self.review_state,
            "uncertainty": self.uncertainty.to_dict(),
            "has_sensor_coverage": bool(self.has_sensor_coverage),
            "missing_sensor_frames": list(self.missing_sensor_frames),
        }


def compute_prediction_version_id(
    *,
    model_id: str,
    checkpoint_sha256: str | None,
    input_sha256: str,
    taxonomy_version: str = TAXONOMY_VERSION,
) -> str:
    """Deterministic version hash for idempotent detector/proposal imports."""
    payload = {
        "model_id": str(model_id),
        "checkpoint_sha256": str(checkpoint_sha256 or ""),
        "input_sha256": str(input_sha256),
        "taxonomy_version": str(taxonomy_version),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def elapsed_seconds_from_start(frame_timestamp_us: int, scene_start_timestamp_us: int) -> float:
    """Elapsed seconds since scene start timestamp in microseconds."""
    return (int(frame_timestamp_us) - int(scene_start_timestamp_us)) / 1_000_000.0


def canonical_box_signature(boxes: Sequence[CanonicalBoxState]) -> str:
    """Deterministic SHA-256 digest of a sorted set of CanonicalBoxState records."""
    ordered = sorted(boxes, key=lambda b: (b.scene_token, b.frame_index, b.track_id))
    raw = json.dumps([b.to_dict() for b in ordered], sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
