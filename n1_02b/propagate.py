"""Track interpolation (all-class 2A/MA modes) and bidirectional propagation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from n1_02b.contract import (
    AnchorBox,
    QuatWXYZ,
    TargetQuery,
    Vec3,
    quat_from_yaw,
    quat_mul,
    quat_normalize,
    wrap_angle_rad,
    yaw_from_quat,
)
from n1_02b.curve import HermiteConfig, predict_interpolation
from n1_02b.forward import predict_forward
from n1_02b.production_contract import TAXONOMY_VERSION, AbsenceInterval
from n1_02b.store import AbsenceIntervalRecord, BoxRecord, StoredFrame
from n1_02b import taxonomy as _taxonomy

_US_TO_S = 1_000_000.0
MIN_PROPAGATE_SPEED_MPS = 0.15
MAX_ANCHOR_GAP_S = 6.0
BOUNDED_EXTRAPOLATION_METHOD = "bounded_cv"

SUPPORTED_CURVE_MODES: tuple[str, ...] = (
    "auto",
    "linear",
    "dynamic",
    "c09_2a",
    "c09_ma",
    "c07_ma",
)
MULTI_ANCHOR_CURVE_MODES: frozenset[str] = frozenset({"dynamic", "c09_ma", "c07_ma"})

DEFAULT_HERMITE_CONFIG = HermiteConfig(
    tangent_scale_k=1.0,
    min_displacement_m=0.25,
    min_yaw_change_deg=10.0,
    min_heading_chord_cos=0.0,
    max_perp_deviation_ratio=0.5,
    grid_steps=20,
    monotonic_tol_m=1e-6,
)


@dataclass(frozen=True)
class PropagatedBoxSpec:
    """Generated box payload ready to persist via StudioStore.upsert_box."""

    scene_token: str
    sample_token: str
    frame_index: int
    timestamp_us: int
    track_id: str
    class_name: str
    nuscenes_category: str
    source: str
    method_used: str
    center_xyz: Vec3
    size_wlh: Vec3
    rotation_wxyz: QuatWXYZ
    score: float | None
    attributes: dict[str, Any]
    source_anchors: tuple[int, ...]


def _safe_max_speed_mps(class_name: str, nuscenes_category: str) -> float:
    getter = getattr(_taxonomy, "get_native_class_spec", None)
    if callable(getter):
        try:
            spec = getter(nuscenes_category or class_name)
            return float(spec.max_speed_mps)
        except Exception:
            pass
    try:
        return float(_taxonomy.get_class_spec(class_name).max_speed_mps)
    except Exception:
        return 30.0


def _box_to_anchor(box: BoxRecord) -> AnchorBox:
    return AnchorBox(
        scene_token=box.scene_token,
        frame_index=box.frame_index,
        sample_token=box.sample_token,
        timestamp_us=box.timestamp_us,
        track_id=box.track_id,
        center_xyz=box.center_xyz,
        size_wlh=box.size_wlh,
        rotation_wxyz=quat_normalize(box.rotation_wxyz),
        confirmed=True,
    )


def _frame_to_query(frame: StoredFrame, track_id: str) -> TargetQuery:
    return TargetQuery(
        scene_token=frame.scene_token,
        frame_index=frame.frame_index,
        sample_token=frame.sample_token,
        timestamp_us=frame.timestamp_us,
        track_id=track_id,
    )


def _absent_frames_for_track(
    absence_intervals: Sequence[AbsenceInterval | AbsenceIntervalRecord | Mapping[str, Any]],
    track_id: str,
) -> set[int]:
    absent: set[int] = set()
    for iv in absence_intervals:
        if isinstance(iv, Mapping):
            tid = str(iv.get("track_id") or "")
            if tid and tid != track_id:
                continue
            sf = int(iv["start_frame"])
            ef = int(iv["end_frame"])
        else:
            if iv.track_id and iv.track_id != track_id:
                continue
            sf = int(iv.start_frame)
            ef = int(iv.end_frame)
        for f in range(sf, ef + 1):
            absent.add(f)
    return absent


def _split_visible_chains(
    keyframes: Sequence[BoxRecord],
    absent_frames: set[int],
) -> list[list[BoxRecord]]:
    """Split sorted keyframes into continuous visible sub-chains separated by absence intervals."""
    visible_kfs = [kf for kf in keyframes if kf.frame_index not in absent_frames]
    if not visible_kfs:
        return []
    chains: list[list[BoxRecord]] = [[visible_kfs[0]]]
    for kf in visible_kfs[1:]:
        prev_kf = chains[-1][-1]
        has_absence_between = any(
            f in absent_frames for f in range(prev_kf.frame_index + 1, kf.frame_index)
        )
        if has_absence_between:
            chains.append([kf])
        else:
            chains[-1].append(kf)
    return chains


def _fallback_affected_span(
    keyframe_indices: Sequence[int],
    edited_frame_index: int,
    curve_mode: str,
) -> tuple[int, int]:
    """Compute affected [start_frame, end_frame] anchor span around an edited frame."""
    kfs = sorted(set(int(i) for i in keyframe_indices))
    if not kfs:
        return (edited_frame_index, edited_frame_index)
    is_ma = curve_mode in MULTI_ANCHOR_CURVE_MODES
    reach = 2 if is_ma else 1

    before = [k for k in kfs if k < edited_frame_index]
    after = [k for k in kfs if k > edited_frame_index]

    if before:
        lo = before[-min(reach, len(before))]
    else:
        lo = kfs[0]
    if after:
        hi = after[min(reach, len(after)) - 1]
    else:
        hi = kfs[-1]
    return (min(lo, edited_frame_index), max(hi, edited_frame_index))


def affected_anchor_window_span(
    keyframe_indices: Sequence[int],
    edited_frame_index: int,
    curve_mode: str,
) -> tuple[int, int]:
    """Delegate to motion_adapters.affected_anchor_window_span when available."""
    try:
        from n1_02b import motion_adapters  # type: ignore[attr-defined]

        fn = getattr(motion_adapters, "affected_anchor_window_span", None)
        if callable(fn):
            lo, hi = fn(list(keyframe_indices), int(edited_frame_index), curve_mode)
            return int(lo), int(hi)
    except Exception:
        pass
    return _fallback_affected_span(keyframe_indices, edited_frame_index, curve_mode)


def _predict_segment(
    left_box: BoxRecord,
    right_box: BoxRecord,
    queries: Sequence[TargetQuery],
    *,
    curve_mode: str,
    left_adjacent: BoxRecord | None = None,
    right_adjacent: BoxRecord | None = None,
) -> list[Any]:
    left_anchor = _box_to_anchor(left_box)
    right_anchor = _box_to_anchor(right_box)
    left_adj_anchor = _box_to_anchor(left_adjacent) if left_adjacent is not None else None
    right_adj_anchor = _box_to_anchor(right_adjacent) if right_adjacent is not None else None

    try:
        from n1_02b import motion_adapters  # type: ignore[attr-defined]

        fn = getattr(motion_adapters, "predict_segment_boxes", None)
        if callable(fn):
            return list(
                fn(
                    left_anchor,
                    right_anchor,
                    queries,
                    curve_mode=curve_mode,
                    category_name=left_box.nuscenes_category or left_box.class_name,
                    left_adjacent=left_adj_anchor,
                    right_adjacent=right_adj_anchor,
                )
            )
    except ImportError:
        pass

    # Fallback before WP2 motion_adapters is present (preserves auto/linear/dynamic behavior)
    if curve_mode == "linear":
        return list(
            predict_interpolation(
                left_anchor,
                right_anchor,
                queries,
                method="linear",
                config=DEFAULT_HERMITE_CONFIG,
            )
        )
    if curve_mode == "dynamic":
        try:
            from n1_02b.dynamic_curve import predict_dynamic_interpolation

            return list(
                predict_dynamic_interpolation(
                    left_anchor,
                    right_anchor,
                    queries,
                    left_neighbor=left_adj_anchor,
                    right_neighbor=right_adj_anchor,
                )
            )
        except Exception:
            pass
    return list(
        predict_interpolation(
            left_anchor,
            right_anchor,
            queries,
            method="hermite",
            config=DEFAULT_HERMITE_CONFIG,
        )
    )


def _build_draft_attributes(
    template_box: BoxRecord,
    *,
    source_kind: str,
    method_requested: str,
    method_used: str,
    anchor_frames: Sequence[int],
    anchor_timestamps: Sequence[int],
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    attrs = dict(template_box.attributes)
    granularity = template_box.granularity
    needs_cat = template_box.needs_categorization
    review_state = "needs_categorization" if needs_cat else "unreviewed_draft"

    attrs["granularity"] = granularity
    attrs["needs_categorization"] = needs_cat
    attrs["review_state"] = review_state
    attrs["visibility"] = template_box.visibility
    if template_box.detector_track_id is not None:
        attrs["detector_track_id"] = template_box.detector_track_id
    attrs["provenance"] = {
        "source_kind": source_kind,
        "review_state": review_state,
        "detector_track_id": template_box.detector_track_id,
        "taxonomy_version": TAXONOMY_VERSION,
        "method_requested": method_requested,
        "method_used": method_used,
        "fallback_reason": fallback_reason,
        "anchor_frame_indices": [int(f) for f in anchor_frames],
        "anchor_timestamps_us": [int(t) for t in anchor_timestamps],
    }
    return attrs


def compute_track_interpolation(
    frames: Sequence[StoredFrame],
    track_boxes: Sequence[BoxRecord],
    *,
    curve_mode: str = "auto",
    overwrite_prelabels: bool = True,
    absence_intervals: Sequence[AbsenceInterval | AbsenceIntervalRecord | Mapping[str, Any]] = (),
    edited_frame_index: int | None = None,
) -> tuple[list[PropagatedBoxSpec], list[int]]:
    """Interpolate interior frames between consecutive keyframes of a single track.

    Returns (boxes_to_upsert, frame_indices_to_delete).
    - Never overwrites existing ``keyframe`` boxes.
    - Never interpolates across frames marked absent/occluded in ``absence_intervals``.
    - When ``edited_frame_index`` is provided, recomputes ONLY segments within the
      affected anchor dependency window (``affected_anchor_window_span``) and leaves
      unaffected draft segments untouched.
    """
    if curve_mode not in SUPPORTED_CURVE_MODES:
        raise ValueError(f"Unsupported curve_mode: {curve_mode!r}")

    if not track_boxes:
        return [], []

    track_id = track_boxes[0].track_id
    absent_frames = _absent_frames_for_track(absence_intervals, track_id)
    by_frame: dict[int, BoxRecord] = {b.frame_index: b for b in track_boxes}
    keyframes = sorted((b for b in track_boxes if b.source == "keyframe" and b.review_state == "confirmed"),
                       key=lambda b: b.frame_index)

    chains = _split_visible_chains(keyframes, absent_frames)
    valid_interp_frames: set[int] = set()
    for chain in chains:
        if len(chain) >= 2:
            for left_b, right_b in zip(chain, chain[1:]):
                for fidx in range(left_b.frame_index + 1, right_b.frame_index):
                    if fidx not in absent_frames:
                        valid_interp_frames.add(fidx)

    delete_frames = sorted(
        {
            b.frame_index
            for b in track_boxes
            if b.source == "interpolated"
            and (b.frame_index in absent_frames or b.frame_index not in valid_interp_frames)
        }
    )

    if not any(len(c) >= 2 for c in chains):
        return [], delete_frames

    frames_by_idx = {f.frame_index: f for f in frames}
    to_upsert: list[PropagatedBoxSpec] = []

    for chain in chains:
        if len(chain) < 2:
            continue
        chain_kf_indices = [b.frame_index for b in chain]
        span: tuple[int, int] | None = None
        if edited_frame_index is not None:
            # Absence intervals strictly isolate chains from each other.
            c_min, c_max = chain_kf_indices[0], chain_kf_indices[-1]
            if edited_frame_index < c_min and any(
                f in absent_frames for f in range(edited_frame_index, c_min)
            ):
                continue
            if edited_frame_index > c_max and any(
                f in absent_frames for f in range(c_max + 1, edited_frame_index + 1)
            ):
                continue
            span = affected_anchor_window_span(chain_kf_indices, edited_frame_index, curve_mode)

        for seg_idx in range(len(chain) - 1):
            left_box = chain[seg_idx]
            right_box = chain[seg_idx + 1]
            if right_box.frame_index - left_box.frame_index <= 1:
                continue

            if span is not None:
                span_lo, span_hi = span
                # Segment [left_box, right_box] is affected iff it lies within [span_lo, span_hi]
                # or overlaps edited_frame_index directly.
                if right_box.frame_index < span_lo or left_box.frame_index > span_hi:
                    continue
                if left_box.frame_index < span_lo and right_box.frame_index > span_hi:
                    # Edited frame was strictly inside this segment (e.g. a deleted anchor)
                    pass
                elif not (
                    left_box.frame_index >= span_lo and right_box.frame_index <= span_hi
                ):
                    if not (left_box.frame_index <= edited_frame_index <= right_box.frame_index):
                        continue

            left_adj = chain[seg_idx - 1] if seg_idx > 0 else None
            right_adj = chain[seg_idx + 2] if (seg_idx + 2) < len(chain) else None

            queries: list[TargetQuery] = []
            for fidx in range(left_box.frame_index + 1, right_box.frame_index):
                if fidx in absent_frames:
                    continue
                existing = by_frame.get(fidx)
                if existing is not None:
                    if existing.source == "keyframe":
                        continue
                    if existing.source == "prelabel" and not overwrite_prelabels:
                        continue
                fr = frames_by_idx.get(fidx)
                if fr is None:
                    continue
                queries.append(_frame_to_query(fr, left_box.track_id))

            if not queries:
                continue

            proposals = _predict_segment(
                left_box,
                right_box,
                queries,
                curve_mode=curve_mode,
                left_adjacent=left_adj,
                right_adjacent=right_adj,
            )

            used_anchors_boxes = [left_box, right_box]
            if curve_mode in MULTI_ANCHOR_CURVE_MODES:
                if left_adj is not None:
                    used_anchors_boxes.insert(0, left_adj)
                if right_adj is not None:
                    used_anchors_boxes.append(right_adj)
            anchor_f_tuple = tuple(b.frame_index for b in used_anchors_boxes)
            anchor_ts_tuple = tuple(b.timestamp_us for b in used_anchors_boxes)

            for prop in proposals:
                fallback_reason = getattr(prop, "fallback_reason", None)
                attrs = _build_draft_attributes(
                    left_box,
                    source_kind="interpolated_draft",
                    method_requested=curve_mode,
                    method_used=prop.method_used,
                    anchor_frames=anchor_f_tuple,
                    anchor_timestamps=anchor_ts_tuple,
                    fallback_reason=fallback_reason,
                )
                to_upsert.append(
                    PropagatedBoxSpec(
                        scene_token=prop.scene_token,
                        sample_token=prop.sample_token,
                        frame_index=prop.frame_index,
                        timestamp_us=prop.timestamp_us,
                        track_id=prop.track_id,
                        class_name=left_box.class_name,
                        nuscenes_category=left_box.nuscenes_category,
                        source="interpolated",
                        method_used=prop.method_used,
                        center_xyz=prop.center_xyz,
                        size_wlh=prop.size_wlh,
                        rotation_wxyz=prop.rotation_wxyz,
                        score=None,
                        attributes=attrs,
                        source_anchors=(left_box.frame_index, right_box.frame_index),
                    )
                )

    return to_upsert, delete_frames


def compute_bounded_extrapolation(
    frames: Sequence[StoredFrame],
    track_boxes: Sequence[BoxRecord],
    absence_intervals: Sequence[AbsenceIntervalRecord],
    *,
    end_frame: int | None = None,
) -> list[PropagatedBoxSpec]:
    """Predict the tail from the last two confirmed anchors by timestamp."""
    keyframes = sorted(
        (box for box in track_boxes if box.source == "keyframe" and box.review_state == "confirmed"),
        key=lambda box: box.frame_index,
    )
    if len(keyframes) < 2:
        return []

    previous, last = keyframes[-2:]
    if not last.attributes.get("auto_extrapolate"):
        return []
    absent = _absent_frames_for_track(absence_intervals, last.track_id)
    if any(i in absent for i in range(previous.frame_index, last.frame_index + 1)):
        return []
    dt_us = last.timestamp_us - previous.timestamp_us
    if dt_us <= 0:
        return []

    limit = last.frame_index + last.frame_index - previous.frame_index
    if end_frame is not None:
        limit = min(limit, end_frame)
    first_absent = min((i for i in absent if i > last.frame_index), default=limit + 1)
    limit = min(limit, first_absent - 1)
    occupied = {
        box.frame_index for box in track_boxes
        if box.source != "propagated" or box.method_used != BOUNDED_EXTRAPOLATION_METHOD
    }
    displacement = tuple(b - a for a, b in zip(previous.center_xyz, last.center_xyz))
    yaw_delta = wrap_angle_rad(yaw_from_quat(last.rotation_wxyz) - yaw_from_quat(previous.rotation_wxyz))
    anchor_frames = (previous.frame_index, last.frame_index)
    attrs = _build_draft_attributes(
        last,
        source_kind="propagated_draft",
        method_requested=BOUNDED_EXTRAPOLATION_METHOD,
        method_used=BOUNDED_EXTRAPOLATION_METHOD,
        anchor_frames=anchor_frames,
        anchor_timestamps=(previous.timestamp_us, last.timestamp_us),
    )
    predictions = []
    for frame in frames:
        if not last.frame_index < frame.frame_index <= limit or frame.frame_index in occupied:
            continue
        fraction = (frame.timestamp_us - last.timestamp_us) / dt_us
        if fraction <= 0:
            continue
        predictions.append(PropagatedBoxSpec(
            scene_token=frame.scene_token,
            sample_token=frame.sample_token,
            frame_index=frame.frame_index,
            timestamp_us=frame.timestamp_us,
            track_id=last.track_id,
            class_name=last.class_name,
            nuscenes_category=last.nuscenes_category,
            source="propagated",
            method_used=BOUNDED_EXTRAPOLATION_METHOD,
            center_xyz=tuple(c + fraction * d for c, d in zip(last.center_xyz, displacement)),
            size_wlh=last.size_wlh,
            rotation_wxyz=quat_normalize(quat_mul(quat_from_yaw(yaw_delta * fraction), last.rotation_wxyz)),
            score=None,
            attributes=attrs,
            source_anchors=anchor_frames,
        ))
    return predictions


def compute_track_propagation(
    frames: Sequence[StoredFrame],
    track_boxes: Sequence[BoxRecord],
    *,
    from_frame_index: int,
    direction: str = "forward",
    steps: int = 2,
    overwrite: bool = False,
    absence_intervals: Sequence[AbsenceInterval | AbsenceIntervalRecord | Mapping[str, Any]] = (),
) -> list[PropagatedBoxSpec]:
    """Extrapolate track boxes forward or backward by `steps` frames using keyframes."""
    if direction not in ("forward", "backward"):
        raise ValueError(f"Invalid propagation direction: {direction!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > 20:
        raise ValueError(f"steps must be an integer in [1, 20], got {steps!r}")

    frames_by_idx = {f.frame_index: f for f in frames}
    if from_frame_index not in frames_by_idx:
        raise ValueError(f"Invalid from_frame_index: {from_frame_index}")

    if not track_boxes:
        raise ValueError("No boxes found for track")

    track_id = track_boxes[0].track_id
    absent_frames = _absent_frames_for_track(absence_intervals, track_id)
    by_frame: dict[int, BoxRecord] = {b.frame_index: b for b in track_boxes}
    keyframes = sorted((b for b in track_boxes if b.source == "keyframe"), key=lambda b: b.frame_index)

    if direction == "forward":
        eligible = [b for b in keyframes if b.frame_index <= from_frame_index and b.frame_index not in absent_frames]
        if not eligible:
            fallback_box = by_frame.get(from_frame_index)
            if fallback_box is None:
                raise ValueError("No box or keyframe found at or before from_frame_index")
            eligible = [fallback_box]

        last = eligible[-1]
        prev = eligible[-2] if len(eligible) >= 2 else None
        if prev is not None and any(f in absent_frames for f in range(prev.frame_index + 1, last.frame_index)):
            prev = None

        max_frame = max(frames_by_idx)
        target_indices: list[int] = []
        for idx in range(from_frame_index + 1, min(max_frame, from_frame_index + steps) + 1):
            if idx in absent_frames:
                break
            if idx in frames_by_idx:
                target_indices.append(idx)

        filtered_queries: list[TargetQuery] = []
        for idx in target_indices:
            existing = by_frame.get(idx)
            if existing is not None:
                if existing.source == "keyframe" or not overwrite:
                    continue
            filtered_queries.append(_frame_to_query(frames_by_idx[idx], last.track_id))

        if not filtered_queries:
            return []

        max_speed_mps = _safe_max_speed_mps(last.class_name, last.nuscenes_category)
        use_cv = False
        if prev is not None:
            dt_s = (last.timestamp_us - prev.timestamp_us) / _US_TO_S
            if 1e-3 <= dt_s <= MAX_ANCHOR_GAP_S:
                speed = math.hypot(
                    last.center_xyz[0] - prev.center_xyz[0],
                    last.center_xyz[1] - prev.center_xyz[1],
                ) / dt_s
                if MIN_PROPAGATE_SPEED_MPS <= speed <= max_speed_mps:
                    use_cv = True

        anchors = (
            [_box_to_anchor(prev), _box_to_anchor(last)]
            if use_cv and prev is not None
            else [_box_to_anchor(last)]
        )
        method = "cv" if use_cv else "hold"
        proposals = predict_forward(
            anchors,
            filtered_queries,
            method=method,
            cutoff_timestamp_us=last.timestamp_us,
        )
        anchor_ts = [a.timestamp_us for a in anchors]
        return [
            PropagatedBoxSpec(
                scene_token=p.scene_token,
                sample_token=p.sample_token,
                frame_index=p.frame_index,
                timestamp_us=p.timestamp_us,
                track_id=p.track_id,
                class_name=last.class_name,
                nuscenes_category=last.nuscenes_category,
                source="propagated",
                method_used=p.method_used,
                center_xyz=p.center_xyz,
                size_wlh=p.size_wlh,
                rotation_wxyz=p.rotation_wxyz,
                score=None,
                attributes=_build_draft_attributes(
                    last,
                    source_kind="propagated_draft",
                    method_requested=method,
                    method_used=p.method_used,
                    anchor_frames=p.anchor_frame_indices,
                    anchor_timestamps=anchor_ts,
                ),
                source_anchors=p.anchor_frame_indices,
            )
            for p in proposals
        ]

    # Backward extrapolation
    eligible = [b for b in keyframes if b.frame_index >= from_frame_index and b.frame_index not in absent_frames]
    if not eligible:
        fallback_box = by_frame.get(from_frame_index)
        if fallback_box is None:
            raise ValueError("No box or keyframe found at or after from_frame_index")
        eligible = [fallback_box]

    first = eligible[0]
    second = eligible[1] if len(eligible) >= 2 else None
    if second is not None and any(f in absent_frames for f in range(first.frame_index + 1, second.frame_index)):
        second = None

    min_frame = min(frames_by_idx)
    target_indices_bwd: list[int] = []
    for idx in range(from_frame_index - 1, max(min_frame, from_frame_index - steps) - 1, -1):
        if idx in absent_frames:
            break
        if idx in frames_by_idx:
            target_indices_bwd.append(idx)
    target_indices_bwd.reverse()

    max_speed_mps = _safe_max_speed_mps(first.class_name, first.nuscenes_category)
    vx, vy = 0.0, 0.0
    method_used = "hold"
    source_anchors: tuple[int, ...] = (first.frame_index,)
    anchor_ts_bwd: list[int] = [first.timestamp_us]
    if second is not None:
        dt_s = (second.timestamp_us - first.timestamp_us) / _US_TO_S
        if 1e-3 <= dt_s <= MAX_ANCHOR_GAP_S:
            cand_vx = (first.center_xyz[0] - second.center_xyz[0]) / dt_s
            cand_vy = (first.center_xyz[1] - second.center_xyz[1]) / dt_s
            speed = math.hypot(cand_vx, cand_vy)
            if MIN_PROPAGATE_SPEED_MPS <= speed <= max_speed_mps:
                vx, vy = cand_vx, cand_vy
                method_used = "cv"
                source_anchors = (first.frame_index, second.frame_index)
                anchor_ts_bwd = [first.timestamp_us, second.timestamp_us]

    first_rot = quat_normalize(first.rotation_wxyz)
    out: list[PropagatedBoxSpec] = []
    for idx in target_indices_bwd:
        existing = by_frame.get(idx)
        if existing is not None:
            if existing.source == "keyframe" or not overwrite:
                continue
        fr = frames_by_idx[idx]
        horizon_s = max(0.0, (first.timestamp_us - fr.timestamp_us) / _US_TO_S)
        pred_xyz: Vec3 = (
            first.center_xyz[0] + vx * horizon_s,
            first.center_xyz[1] + vy * horizon_s,
            first.center_xyz[2],
        )
        out.append(
            PropagatedBoxSpec(
                scene_token=fr.scene_token,
                sample_token=fr.sample_token,
                frame_index=fr.frame_index,
                timestamp_us=fr.timestamp_us,
                track_id=first.track_id,
                class_name=first.class_name,
                nuscenes_category=first.nuscenes_category,
                source="propagated",
                method_used=method_used,
                center_xyz=pred_xyz,
                size_wlh=first.size_wlh,
                rotation_wxyz=first_rot,
                score=None,
                attributes=_build_draft_attributes(
                    first,
                    source_kind="propagated_draft",
                    method_requested=method_used,
                    method_used=method_used,
                    anchor_frames=source_anchors,
                    anchor_timestamps=anchor_ts_bwd,
                ),
                source_anchors=source_anchors,
            )
        )
    return out
