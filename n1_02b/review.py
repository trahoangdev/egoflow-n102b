"""Versioned point warnings and completeness checks shared by Studio and export."""
from hashlib import sha256
import json


def warning_state(support, boxes, events):
    # IDs must survive a stateless HTTP replay. Wall time and SQLite row IDs do not.
    by_key = {(b.track_id, b.frame_index): b for b in boxes}
    states = {}
    history = []
    for event in sorted(events, key=lambda e: e.revision):
        if event.action == "point_review":
            item = dict(event.payload, revision=event.revision, track_id=event.track_id, frame=event.frame_index)
            history.append(item)
            states[item["warning_id"]] = item["state"]
    warnings = []
    for track, rows in support.items():
        for row in rows:
            if not row["reasons"]:
                continue
            key = (track, row["frame"])
            b = by_key[key]
            identity = [b.scene_token, b.sample_token, track, row["frame"], b.source, b.nuscenes_category,
                        b.source_anchors, b.center_xyz, b.rotation_wxyz, b.size_wlh, row["points"],
                        row["reasons"], row.get("previous_points"), b.attributes.get("qc_revision")]
            uid = sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:24]
            row.update(warning_id=uid, state=states.get(uid, "unread"))
            warnings.append(row)
    current = {w["warning_id"] for w in warnings}
    for item in history:
        item["active_version"] = item["warning_id"] in current
    warnings.sort(key=lambda w: (w["state"] == "resolved", not w.get("priority"), w["frame"], w["track_id"]))
    return warnings, history


def check_coverage(scene, boxes, absences, warnings, issues):
    """Use continuous lifetimes. An unbounded tail needs labels or explicit End Track."""
    tracks = {}
    outside = {}
    ends = {}
    duplicates, invalid, drafts = [], [], 0
    for a in absences:
        outside.setdefault(a.track_id, set()).update(range(a.start_frame, a.end_frame + 1))
        if a.reason == "exited_scene" and a.end_frame == scene.frame_count - 1:
            ends[a.track_id] = min(ends.get(a.track_id, a.start_frame - 1), a.start_frame - 1)
    for b in boxes:
        frames = tracks.setdefault(b.track_id, set())
        if b.frame_index in frames:
            duplicates.append([b.track_id, b.frame_index])
        if (b.source == "preview" or not 0 <= b.frame_index < scene.frame_count
                or b.frame_index in outside.get(b.track_id, ())):
            invalid.append([b.track_id, b.frame_index])
        frames.add(b.frame_index)
        if b.review_state not in ("confirmed", "reviewed_accepted"):
            drafts += 1
    gaps = {}
    spans = {}
    for track, indices in tracks.items():
        start, end = min(indices), ends.get(track)
        spans[track] = {"start_frame": start, "end_frame": end}
        expected = set(range(start, scene.frame_count if end is None else end + 1))
        missing = sorted(expected - indices - outside.get(track, set()))
        if missing:
            gaps[track] = missing
    pending = sum(w["state"] != "resolved" for w in warnings)
    blockers = sum(i.status == "open" and i.severity == "blocker" for i in issues)
    complete = bool(tracks) and not (duplicates or invalid or gaps)
    return dict(complete=complete, ready_for_qa=complete and not (drafts or pending or blockers),
                missing=gaps, missing_count=sum(map(len, gaps.values())), lifetimes=spans,
                duplicate_pairs=duplicates, invalid_pairs=invalid, pending_warnings=pending,
                draft_count=drafts, open_blockers=blockers, saved_count=len(boxes))
