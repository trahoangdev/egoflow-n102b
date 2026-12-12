"""Forward extrapolation (Global Hold and Constant Velocity XY) for N1-02B."""

from __future__ import annotations

from collections.abc import Sequence

from n1_02b.contract import (
    AnchorBox,
    InvalidSegmentError,
    ProposalBox,
    TargetQuery,
    quat_normalize,
    validate_anchor_box,
)

_MIN_ANCHOR_DT_S = 1e-3
_US_TO_S = 1_000_000.0


def _validate_inputs(
    anchors: Sequence[AnchorBox],
    targets: Sequence[TargetQuery],
    method: str,
    cutoff_timestamp_us: int | None,
) -> tuple[AnchorBox, AnchorBox | None]:
    if method not in ("hold", "cv"):
        raise InvalidSegmentError("unsupported_method", f"method={method!r}")
    if not anchors:
        raise InvalidSegmentError("empty_anchors", "at least one confirmed anchor is required")

    if cutoff_timestamp_us is not None and (
        isinstance(cutoff_timestamp_us, bool) or not isinstance(cutoff_timestamp_us, int)
    ):
        raise InvalidSegmentError(
            "invalid_cutoff_timestamp",
            f"cutoff_timestamp_us={cutoff_timestamp_us!r}",
        )

    for idx, anchor in enumerate(anchors):
        if isinstance(anchor, ProposalBox):
            raise InvalidSegmentError(
                "proposal_not_confirmed_anchor",
                f"anchor[{idx}] is ProposalBox(branch={anchor.branch}, frame={anchor.frame_index})",
            )
        if not isinstance(anchor, AnchorBox):
            raise InvalidSegmentError(
                "invalid_anchor_type",
                f"anchor[{idx}] expected AnchorBox, got {type(anchor).__name__}",
            )
        validate_anchor_box(anchor)

    ref_scene = anchors[0].scene_token
    ref_track = anchors[0].track_id

    for idx, anchor in enumerate(anchors):
        if anchor.scene_token != ref_scene:
            raise InvalidSegmentError(
                "mismatched_scene",
                f"expected={ref_scene!r} got={anchor.scene_token!r} at anchor[{idx}]",
            )
        if anchor.track_id != ref_track:
            raise InvalidSegmentError(
                "mismatched_track_id",
                f"expected={ref_track!r} got={anchor.track_id!r} at anchor[{idx}]",
            )
        if cutoff_timestamp_us is not None and anchor.timestamp_us > cutoff_timestamp_us:
            raise InvalidSegmentError(
                "anchor_after_cutoff",
                f"anchor.timestamp_us={anchor.timestamp_us} > cutoff={cutoff_timestamp_us}",
            )
        if idx > 0:
            prev_ts = anchors[idx - 1].timestamp_us
            if anchor.timestamp_us == prev_ts:
                raise InvalidSegmentError(
                    "duplicate_anchor_timestamp",
                    f"timestamp_us={anchor.timestamp_us}",
                )
            if anchor.timestamp_us < prev_ts:
                raise InvalidSegmentError(
                    "unsorted_anchor_timestamps",
                    f"prev={prev_ts} curr={anchor.timestamp_us}",
                )

    last = anchors[-1]
    prev = anchors[-2] if len(anchors) >= 2 else None

    for idx, target in enumerate(targets):
        if target.scene_token != ref_scene:
            raise InvalidSegmentError(
                "mismatched_scene",
                f"expected={ref_scene!r} got={target.scene_token!r} at target[{idx}]",
            )
        if target.track_id != ref_track:
            raise InvalidSegmentError(
                "mismatched_track_id",
                f"expected={ref_track!r} got={target.track_id!r} at target[{idx}]",
            )
        if isinstance(target.timestamp_us, bool) or not isinstance(target.timestamp_us, int):
            raise InvalidSegmentError(
                "invalid_target_timestamp",
                f"target[{idx}].timestamp_us={target.timestamp_us!r}",
            )
        if target.timestamp_us <= last.timestamp_us:
            raise InvalidSegmentError(
                "target_not_after_last_anchor",
                f"target.timestamp_us={target.timestamp_us} <= last={last.timestamp_us}",
            )
        if cutoff_timestamp_us is not None and target.timestamp_us <= cutoff_timestamp_us:
            raise InvalidSegmentError(
                "target_not_after_cutoff",
                f"target.timestamp_us={target.timestamp_us} <= cutoff={cutoff_timestamp_us}",
            )

    return last, prev


def _build_hold_proposals(
    last: AnchorBox,
    targets: Sequence[TargetQuery],
    *,
    method_requested: str,
    fallback_reason: str | None,
    needs_review: bool,
    anchor_sample_tokens: tuple[str, ...],
    anchor_frame_indices: tuple[int, ...],
    anchor_gap_s: float | None,
) -> list[ProposalBox]:
    last_xyz = (float(last.center_xyz[0]), float(last.center_xyz[1]), float(last.center_xyz[2]))
    last_size = (float(last.size_wlh[0]), float(last.size_wlh[1]), float(last.size_wlh[2]))
    last_rot = quat_normalize(last.rotation_wxyz)

    proposals: list[ProposalBox] = []
    for target in targets:
        horizon_s = (target.timestamp_us - last.timestamp_us) / _US_TO_S
        proposals.append(
            ProposalBox(
                scene_token=target.scene_token,
                frame_index=target.frame_index,
                sample_token=target.sample_token,
                timestamp_us=target.timestamp_us,
                track_id=target.track_id,
                center_xyz=last_xyz,
                size_wlh=last_size,
                rotation_wxyz=last_rot,
                branch="forward",
                method_requested=method_requested,
                method_used="hold",
                fallback_reason=fallback_reason,
                anchor_sample_tokens=anchor_sample_tokens,
                anchor_frame_indices=anchor_frame_indices,
                horizon_s=horizon_s,
                anchor_gap_s=anchor_gap_s,
                approved=False,
                needs_review=needs_review,
            )
        )
    return proposals


def predict_forward(
    anchors: Sequence[AnchorBox],
    targets: Sequence[TargetQuery],
    method: str = "cv",
    cutoff_timestamp_us: int | None = None,
) -> list[ProposalBox]:
    """Extrapolate future target frames using Global Hold or Constant Velocity XY.

    Uses only confirmed anchors at or before `cutoff_timestamp_us` (if provided)
    and never reads future target labels.
    """
    last, prev = _validate_inputs(anchors, targets, method, cutoff_timestamp_us)

    if method == "hold":
        return _build_hold_proposals(
            last,
            targets,
            method_requested="hold",
            fallback_reason=None,
            needs_review=False,
            anchor_sample_tokens=(last.sample_token,),
            anchor_frame_indices=(last.frame_index,),
            anchor_gap_s=None,
        )

    if prev is None:
        return _build_hold_proposals(
            last,
            targets,
            method_requested="cv",
            fallback_reason="insufficient_history",
            needs_review=True,
            anchor_sample_tokens=(last.sample_token,),
            anchor_frame_indices=(last.frame_index,),
            anchor_gap_s=None,
        )

    dt_s = (last.timestamp_us - prev.timestamp_us) / _US_TO_S
    if dt_s < _MIN_ANCHOR_DT_S:
        return _build_hold_proposals(
            last,
            targets,
            method_requested="cv",
            fallback_reason="tiny_anchor_dt",
            needs_review=True,
            anchor_sample_tokens=(prev.sample_token, last.sample_token),
            anchor_frame_indices=(prev.frame_index, last.frame_index),
            anchor_gap_s=dt_s,
        )

    vx = (float(last.center_xyz[0]) - float(prev.center_xyz[0])) / dt_s
    vy = (float(last.center_xyz[1]) - float(prev.center_xyz[1])) / dt_s
    last_x = float(last.center_xyz[0])
    last_y = float(last.center_xyz[1])
    last_z = float(last.center_xyz[2])
    last_size = (float(last.size_wlh[0]), float(last.size_wlh[1]), float(last.size_wlh[2]))
    last_rot = quat_normalize(last.rotation_wxyz)

    proposals: list[ProposalBox] = []
    for target in targets:
        horizon_s = (target.timestamp_us - last.timestamp_us) / _US_TO_S
        pred_xyz = (last_x + vx * horizon_s, last_y + vy * horizon_s, last_z)
        proposals.append(
            ProposalBox(
                scene_token=target.scene_token,
                frame_index=target.frame_index,
                sample_token=target.sample_token,
                timestamp_us=target.timestamp_us,
                track_id=target.track_id,
                center_xyz=pred_xyz,
                size_wlh=last_size,
                rotation_wxyz=last_rot,
                branch="forward",
                method_requested="cv",
                method_used="cv",
                fallback_reason=None,
                anchor_sample_tokens=(prev.sample_token, last.sample_token),
                anchor_frame_indices=(prev.frame_index, last.frame_index),
                horizon_s=horizon_s,
                anchor_gap_s=dt_s,
                approved=False,
                needs_review=False,
            )
        )
    return proposals


def extrapolate_hold(
    last_anchor: AnchorBox,
    targets: Sequence[TargetQuery],
    cutoff_timestamp_us: int | None = None,
) -> list[ProposalBox]:
    """Convenience wrapper for Global Hold extrapolation from a single latest anchor."""
    return predict_forward(
        [last_anchor],
        targets,
        method="hold",
        cutoff_timestamp_us=cutoff_timestamp_us,
    )


def extrapolate_cv(
    anchors: Sequence[AnchorBox],
    targets: Sequence[TargetQuery],
    cutoff_timestamp_us: int | None = None,
) -> list[ProposalBox]:
    """Convenience wrapper for Constant Velocity XY extrapolation."""
    return predict_forward(
        anchors,
        targets,
        method="cv",
        cutoff_timestamp_us=cutoff_timestamp_us,
    )
