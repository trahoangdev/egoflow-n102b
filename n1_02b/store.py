"""Transactional SQLite WAL persistence for N1-02B 3D Annotation Studio."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator, Sequence

from n1_02b.contract import PoseTransform, QuatWXYZ, Vec3
from n1_02b.production_contract import (
    CATEGORY_GRANULARITIES,
    REVIEW_STATES,
    TAXONOMY_VERSION,
    VISIBILITY_STATES,
    AbsenceInterval,
)

SCHEMA_VERSION = "3"
MAX_UNDO_SNAPSHOTS_PER_SCENE = 30

_COARSE_LABELS = frozenset(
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
_OCCLUSION_TO_VISIBILITY = {
    "none": "full",
    "full": "full",
    "partial": "partial",
    "heavy": "heavy",
    "unknown": "unknown",
    "absent": "absent",
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with millisecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class BatchRecord:
    batch_id: str
    name: str
    source_type: str
    source_path: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "name": self.name,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "created_at_utc": self.created_at_utc,
        }


@dataclass(frozen=True)
class SceneRecord:
    scene_token: str
    batch_id: str
    name: str
    description: str
    frame_count: int
    status: str
    assignee: str | None
    reviewer: str | None
    priority: int
    revision: int
    rework_count: int
    auto_interpolate: bool
    curve_mode: str
    dataroot: str
    created_at_utc: str
    updated_at_utc: str
    submitted_at_utc: str | None
    approved_at_utc: str | None
    exported_at_utc: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_token": self.scene_token,
            "batch_id": self.batch_id,
            "name": self.name,
            "description": self.description,
            "frame_count": self.frame_count,
            "status": self.status,
            "assignee": self.assignee,
            "reviewer": self.reviewer,
            "priority": self.priority,
            "revision": self.revision,
            "rework_count": self.rework_count,
            "auto_interpolate": self.auto_interpolate,
            "curve_mode": self.curve_mode,
            "dataroot": self.dataroot,
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "submitted_at_utc": self.submitted_at_utc,
            "approved_at_utc": self.approved_at_utc,
            "exported_at_utc": self.exported_at_utc,
        }


@dataclass(frozen=True)
class StoredFrame:
    scene_token: str
    sample_token: str
    frame_index: int
    timestamp_us: int
    lidar_filename: str
    lidar_calib: PoseTransform
    lidar_ego_pose: PoseTransform
    cameras: dict[str, Any]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "sample_token": self.sample_token,
            "frame_index": self.frame_index,
            "timestamp_us": self.timestamp_us,
            "lidar_filename": self.lidar_filename,
            "camera_channels": sorted(self.cameras.keys()),
        }


@dataclass(frozen=True)
class BoxRecord:
    box_id: int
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
    updated_by: str
    updated_at_utc: str

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "sample_token": self.sample_token,
            "frame_index": self.frame_index,
            "timestamp_us": self.timestamp_us,
            "track_id": self.track_id,
            "class_name": self.class_name,
            "nuscenes_category": self.nuscenes_category,
            "source": self.source,
            "method_used": self.method_used,
            "center_xyz": list(self.center_xyz),
            "size_wlh": list(self.size_wlh),
            "rotation_wxyz": list(self.rotation_wxyz),
            "score": self.score,
            "attributes": dict(self.attributes),
            "source_anchors": list(self.source_anchors),
            "updated_by": self.updated_by,
            "updated_at_utc": self.updated_at_utc,
        }

    @property
    def granularity(self) -> str:
        raw = self.attributes.get("granularity")
        if isinstance(raw, str) and raw in CATEGORY_GRANULARITIES:
            return raw
        cat = self.nuscenes_category.strip()
        if cat in ("proposal.class_agnostic", "unknown_object"):
            return "class_agnostic"
        if cat in _COARSE_LABELS:
            return "detector_coarse"
        if "." in cat or cat == "animal":
            return "fine_confirmed"
        return "custom_unknown"

    @property
    def needs_categorization(self) -> bool:
        if "needs_categorization" in self.attributes:
            return bool(self.attributes["needs_categorization"])
        return self.granularity == "class_agnostic" or self.nuscenes_category in (
            "proposal.class_agnostic",
            "unknown_object",
        )

    @property
    def review_state(self) -> str:
        raw = self.attributes.get("review_state")
        if isinstance(raw, str) and raw in REVIEW_STATES:
            return raw
        prov = self.attributes.get("provenance")
        if isinstance(prov, dict):
            prov_rs = prov.get("review_state")
            if isinstance(prov_rs, str) and prov_rs in REVIEW_STATES:
                return prov_rs
        if self.needs_categorization:
            return "needs_categorization"
        if self.source == "keyframe":
            return "confirmed"
        return "unreviewed_draft"

    @property
    def detector_track_id(self) -> str | None:
        val = self.attributes.get("detector_track_id")
        if not val:
            prov = self.attributes.get("provenance")
            if isinstance(prov, dict):
                val = prov.get("detector_track_id")
        return str(val) if val else None

    @property
    def visibility(self) -> str:
        raw = self.attributes.get("visibility")
        if isinstance(raw, str) and raw in VISIBILITY_STATES:
            return raw
        occ = self.attributes.get("occlusion")
        if isinstance(occ, str) and occ.lower() in _OCCLUSION_TO_VISIBILITY:
            return _OCCLUSION_TO_VISIBILITY[occ.lower()]
        return "full"

    @property
    def provenance(self) -> dict[str, Any]:
        raw = self.attributes.get("provenance")
        base: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
        source_kind_default = {
            "keyframe": "confirmed_anchor",
            "interpolated": "interpolated_draft",
            "propagated": "propagated_draft",
            "prelabel": "lidar_proposal" if self.granularity == "class_agnostic" else "detector_prelabel",
        }.get(self.source, "confirmed_anchor")
        if self.review_state == "reviewed_accepted" and base.get("source_kind") in (
            None,
            "interpolated_draft",
            "propagated_draft",
            "detector_prelabel",
        ):
            source_kind_default = "accepted_segment"
        base.setdefault("source_kind", source_kind_default)
        base["review_state"] = self.review_state
        if self.detector_track_id is not None:
            base.setdefault("detector_track_id", self.detector_track_id)
        base.setdefault("taxonomy_version", TAXONOMY_VERSION)
        base.setdefault("method_requested", self.method_used)
        base.setdefault("method_used", self.method_used)
        base.setdefault("anchor_frame_indices", list(self.source_anchors))
        return base

    @property
    def uncertainty(self) -> dict[str, Any]:
        raw = self.attributes.get("uncertainty")
        return dict(raw) if isinstance(raw, dict) else {}


@dataclass(frozen=True)
class AbsenceIntervalRecord:
    scene_token: str
    track_id: str
    start_frame: int
    end_frame: int
    reason: str
    note: str
    created_by: str
    created_at_utc: str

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
            "created_by": self.created_by,
            "created_at_utc": self.created_at_utc,
        }

    def to_contract(self) -> AbsenceInterval:
        return AbsenceInterval(
            scene_token=self.scene_token,
            track_id=self.track_id,
            start_frame=self.start_frame,
            end_frame=self.end_frame,
            reason=self.reason,
            note=self.note,
        )


@dataclass(frozen=True)
class ImportLedgerRecord:
    scene_token: str
    prediction_version_id: str
    model_id: str
    checkpoint_sha256: str | None
    input_sha256: str
    taxonomy_version: str
    imported_count: int
    imported_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_token": self.scene_token,
            "prediction_version_id": self.prediction_version_id,
            "model_id": self.model_id,
            "checkpoint_sha256": self.checkpoint_sha256,
            "input_sha256": self.input_sha256,
            "taxonomy_version": self.taxonomy_version,
            "imported_count": self.imported_count,
            "imported_at_utc": self.imported_at_utc,
        }


@dataclass(frozen=True)
class QaIssueRecord:
    issue_id: int
    scene_token: str
    frame_index: int
    sample_token: str
    track_id: str | None
    issue_type: str
    severity: str
    status: str
    comment: str
    pin_lidar_x: float | None
    pin_lidar_y: float | None
    created_by: str
    created_at_utc: str
    resolved_by: str | None
    resolved_at_utc: str | None
    resolution_note: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue_id": self.issue_id,
            "scene_token": self.scene_token,
            "frame_index": self.frame_index,
            "sample_token": self.sample_token,
            "track_id": self.track_id,
            "issue_type": self.issue_type,
            "severity": self.severity,
            "status": self.status,
            "comment": self.comment,
            "pin_lidar_x": self.pin_lidar_x,
            "pin_lidar_y": self.pin_lidar_y,
            "created_by": self.created_by,
            "created_at_utc": self.created_at_utc,
            "resolved_by": self.resolved_by,
            "resolved_at_utc": self.resolved_at_utc,
            "resolution_note": self.resolution_note,
        }


@dataclass(frozen=True)
class AuditEventRecord:
    event_id: int
    scene_token: str
    revision: int
    role: str
    actor: str
    action: str
    frame_index: int | None
    track_id: str | None
    summary: str
    payload: dict[str, Any]
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "scene_token": self.scene_token,
            "revision": self.revision,
            "role": self.role,
            "actor": self.actor,
            "action": self.action,
            "frame_index": self.frame_index,
            "track_id": self.track_id,
            "summary": self.summary,
            "payload": dict(self.payload),
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True)
class ExportRecord:
    export_id: str
    scene_token: str | None
    batch_id: str | None
    format: str
    scene_revision: int | None
    box_count: int
    track_count: int
    sha256: str
    exported_by: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_id": self.export_id,
            "scene_token": self.scene_token,
            "batch_id": self.batch_id,
            "format": self.format,
            "scene_revision": self.scene_revision,
            "box_count": self.box_count,
            "track_count": self.track_count,
            "sha256": self.sha256,
            "exported_by": self.exported_by,
            "created_at_utc": self.created_at_utc,
        }


class StudioStore:
    """Thread-safe transactional SQLite WAL store."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._init_schema()

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_conn", None) is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS batches (
                batch_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                source_path TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scenes (
                scene_token TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL REFERENCES batches(batch_id) ON DELETE CASCADE,
                name TEXT NOT NULL UNIQUE,
                description TEXT NOT NULL DEFAULT '',
                frame_count INTEGER NOT NULL,
                status TEXT NOT NULL,
                assignee TEXT,
                reviewer TEXT,
                priority INTEGER NOT NULL DEFAULT 2,
                revision INTEGER NOT NULL DEFAULT 1,
                rework_count INTEGER NOT NULL DEFAULT 0,
                auto_interpolate INTEGER NOT NULL DEFAULT 1,
                curve_mode TEXT NOT NULL DEFAULT 'auto',
                dataroot TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                submitted_at_utc TEXT,
                approved_at_utc TEXT,
                exported_at_utc TEXT
            );

            CREATE TABLE IF NOT EXISTS frames (
                scene_token TEXT NOT NULL REFERENCES scenes(scene_token) ON DELETE CASCADE,
                sample_token TEXT NOT NULL,
                frame_index INTEGER NOT NULL,
                timestamp_us INTEGER NOT NULL,
                lidar_filename TEXT NOT NULL,
                lidar_calib_json TEXT NOT NULL,
                lidar_ego_pose_json TEXT NOT NULL,
                cameras_json TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (scene_token, sample_token),
                UNIQUE (scene_token, frame_index)
            );

            CREATE TABLE IF NOT EXISTS boxes (
                box_id INTEGER PRIMARY KEY AUTOINCREMENT,
                scene_token TEXT NOT NULL REFERENCES scenes(scene_token) ON DELETE CASCADE,
                sample_token TEXT NOT NULL,
                frame_index INTEGER NOT NULL,
                timestamp_us INTEGER NOT NULL,
                track_id TEXT NOT NULL,
                class_name TEXT NOT NULL,
                nuscenes_category TEXT NOT NULL,
                source TEXT NOT NULL,
                method_used TEXT NOT NULL DEFAULT 'manual',
                center_x REAL NOT NULL,
                center_y REAL NOT NULL,
                center_z REAL NOT NULL,
                size_w REAL NOT NULL,
                size_l REAL NOT NULL,
                size_h REAL NOT NULL,
                rot_w REAL NOT NULL,
                rot_x REAL NOT NULL,
                rot_y REAL NOT NULL,
                rot_z REAL NOT NULL,
                score REAL,
                attributes_json TEXT NOT NULL DEFAULT '{}',
                source_anchors_json TEXT NOT NULL DEFAULT '[]',
                updated_by TEXT NOT NULL DEFAULT 'system',
                updated_at_utc TEXT NOT NULL,
                UNIQUE (scene_token, sample_token, track_id)
            );

            CREATE INDEX IF NOT EXISTS idx_boxes_scene_track_frame
                ON boxes(scene_token, track_id, frame_index);
            CREATE INDEX IF NOT EXISTS idx_boxes_scene_frame
                ON boxes(scene_token, frame_index);

            CREATE TABLE IF NOT EXISTS qa_issues (
                issue_id INTEGER PRIMARY KEY AUTOINCREMENT,
                scene_token TEXT NOT NULL REFERENCES scenes(scene_token) ON DELETE CASCADE,
                frame_index INTEGER NOT NULL,
                sample_token TEXT NOT NULL,
                track_id TEXT,
                issue_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open',
                comment TEXT NOT NULL,
                pin_lidar_x REAL,
                pin_lidar_y REAL,
                created_by TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                resolved_by TEXT,
                resolved_at_utc TEXT,
                resolution_note TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_issues_scene_status
                ON qa_issues(scene_token, status, frame_index);

            CREATE TABLE IF NOT EXISTS audit_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                scene_token TEXT NOT NULL REFERENCES scenes(scene_token) ON DELETE CASCADE,
                revision INTEGER NOT NULL,
                role TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                frame_index INTEGER,
                track_id TEXT,
                summary TEXT NOT NULL,
                payload_json TEXT NOT NULL DEFAULT '{}',
                timestamp_utc TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_events_scene_id
                ON audit_events(scene_token, event_id DESC);

            CREATE TABLE IF NOT EXISTS undo_snapshots (
                snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                scene_token TEXT NOT NULL REFERENCES scenes(scene_token) ON DELETE CASCADE,
                revision_before INTEGER NOT NULL,
                revision_after INTEGER NOT NULL,
                action TEXT NOT NULL,
                track_ids_json TEXT NOT NULL,
                boxes_before_json TEXT NOT NULL,
                absences_before_json TEXT NOT NULL DEFAULT '[]',
                settings_before_json TEXT NOT NULL DEFAULT '{}',
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS assigned_track_ids (
                scene_token TEXT NOT NULL REFERENCES scenes(scene_token) ON DELETE CASCADE,
                track_id TEXT NOT NULL,
                PRIMARY KEY (scene_token, track_id)
            );
            INSERT OR IGNORE INTO assigned_track_ids
                SELECT DISTINCT scene_token, track_id FROM boxes;
            CREATE TRIGGER IF NOT EXISTS reserve_track_id AFTER INSERT ON boxes
            BEGIN
                INSERT OR IGNORE INTO assigned_track_ids VALUES (NEW.scene_token, NEW.track_id);
            END;

            CREATE TABLE IF NOT EXISTS absence_intervals (
                scene_token TEXT NOT NULL REFERENCES scenes(scene_token) ON DELETE CASCADE,
                track_id TEXT NOT NULL,
                start_frame INTEGER NOT NULL,
                end_frame INTEGER NOT NULL,
                reason TEXT NOT NULL DEFAULT 'occluded',
                note TEXT NOT NULL DEFAULT '',
                created_by TEXT NOT NULL DEFAULT 'system',
                created_at_utc TEXT NOT NULL,
                PRIMARY KEY (scene_token, track_id, start_frame, end_frame)
            );

            CREATE INDEX IF NOT EXISTS idx_absence_scene_track
                ON absence_intervals(scene_token, track_id, start_frame, end_frame);

            CREATE TABLE IF NOT EXISTS import_ledger (
                scene_token TEXT NOT NULL REFERENCES scenes(scene_token) ON DELETE CASCADE,
                prediction_version_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                checkpoint_sha256 TEXT,
                input_sha256 TEXT NOT NULL,
                taxonomy_version TEXT NOT NULL,
                imported_count INTEGER NOT NULL DEFAULT 0,
                imported_at_utc TEXT NOT NULL,
                PRIMARY KEY (scene_token, prediction_version_id)
            );

            CREATE TABLE IF NOT EXISTS exports (
                export_id TEXT PRIMARY KEY,
                scene_token TEXT REFERENCES scenes(scene_token) ON DELETE SET NULL,
                batch_id TEXT,
                format TEXT NOT NULL,
                scene_revision INTEGER,
                box_count INTEGER NOT NULL,
                track_count INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                exported_by TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );
            """
        )
        # Preserve v1 and v2 snapshots when the undo schema grows.
        undo_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(undo_snapshots)").fetchall()
        }
        if "absences_before_json" not in undo_cols:
            self._conn.execute(
                "ALTER TABLE undo_snapshots ADD COLUMN absences_before_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "settings_before_json" not in undo_cols:
            self._conn.execute(
                "ALTER TABLE undo_snapshots ADD COLUMN settings_before_json TEXT NOT NULL DEFAULT '{}'"
            )
        self._conn.execute(
            """
            INSERT INTO schema_meta(key, value) VALUES ('schema_version', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (SCHEMA_VERSION,),
        )

    def get_schema_version(self) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            return str(row["value"]) if row is not None else "1"

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """Execute a block inside a serialized BEGIN IMMEDIATE transaction."""
        with self._lock:
            in_tx = self._conn.in_transaction
            if not in_tx:
                self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                if not in_tx:
                    self._conn.execute("COMMIT")
            except BaseException:
                if not in_tx and self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_scene(row: sqlite3.Row) -> SceneRecord:
        return SceneRecord(
            scene_token=row["scene_token"],
            batch_id=row["batch_id"],
            name=row["name"],
            description=row["description"],
            frame_count=int(row["frame_count"]),
            status=row["status"],
            assignee=row["assignee"],
            reviewer=row["reviewer"],
            priority=int(row["priority"]),
            revision=int(row["revision"]),
            rework_count=int(row["rework_count"]),
            auto_interpolate=bool(row["auto_interpolate"]),
            curve_mode=row["curve_mode"],
            dataroot=row["dataroot"],
            created_at_utc=row["created_at_utc"],
            updated_at_utc=row["updated_at_utc"],
            submitted_at_utc=row["submitted_at_utc"],
            approved_at_utc=row["approved_at_utc"],
            exported_at_utc=row["exported_at_utc"],
        )

    @staticmethod
    def _row_to_frame(row: sqlite3.Row) -> StoredFrame:
        calib = json.loads(row["lidar_calib_json"])
        ep = json.loads(row["lidar_ego_pose_json"])
        cams = json.loads(row["cameras_json"] or "{}")
        return StoredFrame(
            scene_token=row["scene_token"],
            sample_token=row["sample_token"],
            frame_index=int(row["frame_index"]),
            timestamp_us=int(row["timestamp_us"]),
            lidar_filename=row["lidar_filename"],
            lidar_calib=PoseTransform(
                translation_xyz=(
                    float(calib["translation"][0]),
                    float(calib["translation"][1]),
                    float(calib["translation"][2]),
                ),
                rotation_wxyz=(
                    float(calib["rotation"][0]),
                    float(calib["rotation"][1]),
                    float(calib["rotation"][2]),
                    float(calib["rotation"][3]),
                ),
            ),
            lidar_ego_pose=PoseTransform(
                translation_xyz=(
                    float(ep["translation"][0]),
                    float(ep["translation"][1]),
                    float(ep["translation"][2]),
                ),
                rotation_wxyz=(
                    float(ep["rotation"][0]),
                    float(ep["rotation"][1]),
                    float(ep["rotation"][2]),
                    float(ep["rotation"][3]),
                ),
            ),
            cameras=cams,
        )

    @staticmethod
    def _row_to_box(row: sqlite3.Row) -> BoxRecord:
        return BoxRecord(
            box_id=int(row["box_id"]),
            scene_token=row["scene_token"],
            sample_token=row["sample_token"],
            frame_index=int(row["frame_index"]),
            timestamp_us=int(row["timestamp_us"]),
            track_id=row["track_id"],
            class_name=row["class_name"],
            nuscenes_category=row["nuscenes_category"],
            source=row["source"],
            method_used=row["method_used"],
            center_xyz=(float(row["center_x"]), float(row["center_y"]), float(row["center_z"])),
            size_wlh=(float(row["size_w"]), float(row["size_l"]), float(row["size_h"])),
            rotation_wxyz=(
                float(row["rot_w"]),
                float(row["rot_x"]),
                float(row["rot_y"]),
                float(row["rot_z"]),
            ),
            score=float(row["score"]) if row["score"] is not None else None,
            attributes=json.loads(row["attributes_json"] or "{}"),
            source_anchors=tuple(int(x) for x in json.loads(row["source_anchors_json"] or "[]")),
            updated_by=row["updated_by"],
            updated_at_utc=row["updated_at_utc"],
        )

    @staticmethod
    def _row_to_issue(row: sqlite3.Row) -> QaIssueRecord:
        return QaIssueRecord(
            issue_id=int(row["issue_id"]),
            scene_token=row["scene_token"],
            frame_index=int(row["frame_index"]),
            sample_token=row["sample_token"],
            track_id=row["track_id"],
            issue_type=row["issue_type"],
            severity=row["severity"],
            status=row["status"],
            comment=row["comment"],
            pin_lidar_x=float(row["pin_lidar_x"]) if row["pin_lidar_x"] is not None else None,
            pin_lidar_y=float(row["pin_lidar_y"]) if row["pin_lidar_y"] is not None else None,
            created_by=row["created_by"],
            created_at_utc=row["created_at_utc"],
            resolved_by=row["resolved_by"],
            resolved_at_utc=row["resolved_at_utc"],
            resolution_note=row["resolution_note"],
        )

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> AuditEventRecord:
        return AuditEventRecord(
            event_id=int(row["event_id"]),
            scene_token=row["scene_token"],
            revision=int(row["revision"]),
            role=row["role"],
            actor=row["actor"],
            action=row["action"],
            frame_index=int(row["frame_index"]) if row["frame_index"] is not None else None,
            track_id=row["track_id"],
            summary=row["summary"],
            payload=json.loads(row["payload_json"] or "{}"),
            timestamp_utc=row["timestamp_utc"],
        )

    @staticmethod
    def _row_to_absence(row: sqlite3.Row) -> AbsenceIntervalRecord:
        return AbsenceIntervalRecord(
            scene_token=row["scene_token"],
            track_id=row["track_id"],
            start_frame=int(row["start_frame"]),
            end_frame=int(row["end_frame"]),
            reason=row["reason"],
            note=row["note"],
            created_by=row["created_by"],
            created_at_utc=row["created_at_utc"],
        )

    @staticmethod
    def _row_to_import_ledger(row: sqlite3.Row) -> ImportLedgerRecord:
        return ImportLedgerRecord(
            scene_token=row["scene_token"],
            prediction_version_id=row["prediction_version_id"],
            model_id=row["model_id"],
            checkpoint_sha256=row["checkpoint_sha256"],
            input_sha256=row["input_sha256"],
            taxonomy_version=row["taxonomy_version"],
            imported_count=int(row["imported_count"]),
            imported_at_utc=row["imported_at_utc"],
        )

    @staticmethod
    def _row_to_export(row: sqlite3.Row) -> ExportRecord:
        return ExportRecord(
            export_id=row["export_id"],
            scene_token=row["scene_token"],
            batch_id=row["batch_id"],
            format=row["format"],
            scene_revision=int(row["scene_revision"]) if row["scene_revision"] is not None else None,
            box_count=int(row["box_count"]),
            track_count=int(row["track_count"]),
            sha256=row["sha256"],
            exported_by=row["exported_by"],
            created_at_utc=row["created_at_utc"],
        )

    # ---- Batches & Scenes ----

    def insert_batch(
        self,
        *,
        batch_id: str,
        name: str,
        source_type: str,
        source_path: str,
        created_at_utc: str | None = None,
    ) -> BatchRecord:
        ts = created_at_utc or utc_now_iso()
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO batches(batch_id, name, source_type, source_path, created_at_utc)
                VALUES (?, ?, ?, ?, ?)
                """,
                (batch_id, name, source_type, source_path, ts),
            )
        return BatchRecord(batch_id, name, source_type, source_path, ts)

    def insert_scene_with_frames(
        self,
        *,
        scene_token: str,
        batch_id: str,
        name: str,
        description: str,
        dataroot: str,
        frames: Sequence[dict[str, Any]],
        status: str = "todo",
    ) -> SceneRecord:
        now = utc_now_iso()
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO scenes(
                    scene_token, batch_id, name, description, frame_count,
                    status, priority, revision, rework_count, auto_interpolate,
                    curve_mode, dataroot, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 2, 1, 0, 1, 'auto', ?, ?, ?)
                """,
                (
                    scene_token,
                    batch_id,
                    name,
                    description,
                    len(frames),
                    status,
                    dataroot,
                    now,
                    now,
                ),
            )
            conn.executemany(
                """
                INSERT INTO frames(
                    scene_token, sample_token, frame_index, timestamp_us,
                    lidar_filename, lidar_calib_json, lidar_ego_pose_json, cameras_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        scene_token,
                        fr["sample_token"],
                        int(fr["frame_index"]),
                        int(fr["timestamp_us"]),
                        fr["lidar_filename"],
                        json.dumps(fr["lidar_calib"], separators=(",", ":")),
                        json.dumps(fr["lidar_ego_pose"], separators=(",", ":")),
                        json.dumps(fr.get("cameras") or {}, separators=(",", ":")),
                    )
                    for fr in frames
                ],
            )
        rec = self.get_scene(scene_token)
        assert rec is not None
        return rec

    def list_batches_with_stats(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT b.*, COUNT(s.scene_token) AS scene_count,
                       SUM(CASE WHEN s.status IN ('approved', 'exported') THEN 1 ELSE 0 END) AS done_count
                FROM batches b
                LEFT JOIN scenes s ON s.batch_id = b.batch_id
                GROUP BY b.batch_id
                ORDER BY b.created_at_utc DESC, b.name ASC
                """
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                out.append(
                    {
                        "batch_id": row["batch_id"],
                        "name": row["name"],
                        "source_type": row["source_type"],
                        "source_path": row["source_path"],
                        "created_at_utc": row["created_at_utc"],
                        "scene_count": int(row["scene_count"] or 0),
                        "done_count": int(row["done_count"] or 0),
                    }
                )
            return out

    def list_scenes_with_stats(
        self,
        *,
        status: str | None = None,
        batch_id: str | None = None,
        assignee: str | None = None,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status and status != "all":
            clauses.append("s.status = ?")
            params.append(status)
        if batch_id and batch_id != "all":
            clauses.append("s.batch_id = ?")
            params.append(batch_id)
        if assignee:
            clauses.append("s.assignee = ?")
            params.append(assignee)
        if query and query.strip():
            q = f"%{query.strip().lower()}%"
            clauses.append("(LOWER(s.name) LIKE ? OR LOWER(s.description) LIKE ? OR LOWER(s.scene_token) LIKE ?)")
            params.extend([q, q, q])
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT s.*,
                   b.name AS batch_name,
                   (SELECT COUNT(*) FROM boxes bx WHERE bx.scene_token = s.scene_token) AS box_count,
                   (SELECT COUNT(DISTINCT bx.track_id) FROM boxes bx WHERE bx.scene_token = s.scene_token) AS track_count,
                   (SELECT COUNT(*) FROM boxes bx WHERE bx.scene_token = s.scene_token AND bx.source = 'prelabel') AS prelabel_count,
                   (SELECT COUNT(*) FROM boxes bx WHERE bx.scene_token = s.scene_token AND bx.source = 'keyframe') AS keyframe_count,
                   (SELECT COUNT(*) FROM qa_issues qi WHERE qi.scene_token = s.scene_token AND qi.status = 'open') AS open_issues,
                   (SELECT COUNT(*) FROM qa_issues qi WHERE qi.scene_token = s.scene_token AND qi.status = 'open' AND qi.severity = 'blocker') AS open_blockers
            FROM scenes s
            LEFT JOIN batches b ON b.batch_id = s.batch_id
            {where_sql}
            ORDER BY s.priority ASC, s.name ASC
        """
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                d = self._row_to_scene(row).to_dict()
                d["batch_name"] = row["batch_name"] or ""
                d["box_count"] = int(row["box_count"] or 0)
                d["track_count"] = int(row["track_count"] or 0)
                d["prelabel_count"] = int(row["prelabel_count"] or 0)
                d["keyframe_count"] = int(row["keyframe_count"] or 0)
                d["open_issues"] = int(row["open_issues"] or 0)
                d["open_blockers"] = int(row["open_blockers"] or 0)
                out.append(d)
            return out

    def get_scene(self, scene_token: str) -> SceneRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM scenes WHERE scene_token = ?", (scene_token,)
            ).fetchone()
            return self._row_to_scene(row) if row is not None else None

    def get_scene_by_name(self, name: str) -> SceneRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM scenes WHERE name = ?", (name,)
            ).fetchone()
            return self._row_to_scene(row) if row is not None else None

    def resolve_scene(self, token_or_name: str) -> SceneRecord | None:
        return self.get_scene(token_or_name) or self.get_scene_by_name(token_or_name)

    def update_scene_fields(self, scene_token: str, **fields: Any) -> SceneRecord:
        allowed = {
            "status",
            "assignee",
            "reviewer",
            "priority",
            "revision",
            "rework_count",
            "auto_interpolate",
            "curve_mode",
            "updated_at_utc",
            "submitted_at_utc",
            "approved_at_utc",
            "exported_at_utc",
        }
        assignments: list[str] = []
        values: list[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                raise ValueError(f"Unsupported scene field: {k}")
            if k == "auto_interpolate":
                v = 1 if v else 0
            assignments.append(f"{k} = ?")
            values.append(v)
        if "updated_at_utc" not in fields:
            assignments.append("updated_at_utc = ?")
            values.append(utc_now_iso())
        values.append(scene_token)
        with self.tx() as conn:
            conn.execute(
                f"UPDATE scenes SET {', '.join(assignments)} WHERE scene_token = ?",
                values,
            )
        rec = self.get_scene(scene_token)
        assert rec is not None
        return rec

    # ---- Frames ----

    def list_frames(self, scene_token: str) -> list[StoredFrame]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM frames WHERE scene_token = ? ORDER BY frame_index ASC",
                (scene_token,),
            ).fetchall()
            return [self._row_to_frame(r) for r in rows]

    def get_frame(self, scene_token: str, frame_index: int) -> StoredFrame | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM frames WHERE scene_token = ? AND frame_index = ?",
                (scene_token, int(frame_index)),
            ).fetchone()
            return self._row_to_frame(row) if row is not None else None

    # ---- Boxes ----

    def list_boxes(
        self, scene_token: str, *, frame_index: int | None = None
    ) -> list[BoxRecord]:
        with self._lock:
            if frame_index is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM boxes
                    WHERE scene_token = ? AND frame_index = ?
                    ORDER BY track_id ASC
                    """,
                    (scene_token, int(frame_index)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM boxes
                    WHERE scene_token = ?
                    ORDER BY frame_index ASC, track_id ASC
                    """,
                    (scene_token,),
                ).fetchall()
            return [self._row_to_box(r) for r in rows]

    def list_track_boxes(self, scene_token: str, track_id: str) -> list[BoxRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM boxes
                WHERE scene_token = ? AND track_id = ?
                ORDER BY frame_index ASC
                """,
                (scene_token, track_id),
            ).fetchall()
            return [self._row_to_box(r) for r in rows]

    def get_box(
        self, scene_token: str, frame_index: int, track_id: str
    ) -> BoxRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM boxes
                WHERE scene_token = ? AND frame_index = ? AND track_id = ?
                """,
                (scene_token, int(frame_index), track_id),
            ).fetchone()
            return self._row_to_box(row) if row is not None else None

    def upsert_box(
        self,
        *,
        scene_token: str,
        sample_token: str,
        frame_index: int,
        timestamp_us: int,
        track_id: str,
        class_name: str,
        nuscenes_category: str,
        source: str,
        method_used: str,
        center_xyz: Vec3,
        size_wlh: Vec3,
        rotation_wxyz: QuatWXYZ,
        score: float | None = None,
        attributes: dict[str, Any] | None = None,
        source_anchors: Sequence[int] = (),
        updated_by: str = "system",
        updated_at_utc: str | None = None,
    ) -> BoxRecord:
        now = updated_at_utc or utc_now_iso()
        attrs_json = json.dumps(attributes or {}, separators=(",", ":"))
        anchors_json = json.dumps([int(a) for a in source_anchors], separators=(",", ":"))
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO boxes(
                    scene_token, sample_token, frame_index, timestamp_us, track_id,
                    class_name, nuscenes_category, source, method_used,
                    center_x, center_y, center_z,
                    size_w, size_l, size_h,
                    rot_w, rot_x, rot_y, rot_z,
                    score, attributes_json, source_anchors_json,
                    updated_by, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scene_token, sample_token, track_id) DO UPDATE SET
                    frame_index = excluded.frame_index,
                    timestamp_us = excluded.timestamp_us,
                    class_name = excluded.class_name,
                    nuscenes_category = excluded.nuscenes_category,
                    source = excluded.source,
                    method_used = excluded.method_used,
                    center_x = excluded.center_x,
                    center_y = excluded.center_y,
                    center_z = excluded.center_z,
                    size_w = excluded.size_w,
                    size_l = excluded.size_l,
                    size_h = excluded.size_h,
                    rot_w = excluded.rot_w,
                    rot_x = excluded.rot_x,
                    rot_y = excluded.rot_y,
                    rot_z = excluded.rot_z,
                    score = excluded.score,
                    attributes_json = excluded.attributes_json,
                    source_anchors_json = excluded.source_anchors_json,
                    updated_by = excluded.updated_by,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    scene_token,
                    sample_token,
                    int(frame_index),
                    int(timestamp_us),
                    track_id,
                    class_name,
                    nuscenes_category,
                    source,
                    method_used,
                    float(center_xyz[0]),
                    float(center_xyz[1]),
                    float(center_xyz[2]),
                    float(size_wlh[0]),
                    float(size_wlh[1]),
                    float(size_wlh[2]),
                    float(rotation_wxyz[0]),
                    float(rotation_wxyz[1]),
                    float(rotation_wxyz[2]),
                    float(rotation_wxyz[3]),
                    float(score) if score is not None else None,
                    attrs_json,
                    anchors_json,
                    updated_by,
                    now,
                ),
            )
        rec = self.get_box(scene_token, frame_index, track_id)
        assert rec is not None
        return rec

    def delete_box(self, scene_token: str, frame_index: int, track_id: str) -> int:
        with self.tx() as conn:
            cur = conn.execute(
                "DELETE FROM boxes WHERE scene_token = ? AND frame_index = ? AND track_id = ?",
                (scene_token, int(frame_index), track_id),
            )
            return int(cur.rowcount)

    def delete_track_boxes(
        self,
        scene_token: str,
        track_id: str,
        *,
        frame_indices: Sequence[int] | None = None,
        source_filter: str | None = None,
    ) -> int:
        with self.tx() as conn:
            sql = "DELETE FROM boxes WHERE scene_token = ? AND track_id = ?"
            params: list[Any] = [scene_token, track_id]
            if source_filter is not None:
                sql += " AND source = ?"
                params.append(source_filter)
            if frame_indices is not None:
                if not frame_indices:
                    return 0
                placeholders = ",".join("?" for _ in frame_indices)
                sql += f" AND frame_index IN ({placeholders})"
                params.extend(int(f) for f in frame_indices)
            cur = conn.execute(sql, params)
            return int(cur.rowcount)

    def delete_scene_boxes(
        self, scene_token: str, *, source_filter: str | None = None
    ) -> int:
        with self.tx() as conn:
            if source_filter is None:
                cur = conn.execute("DELETE FROM boxes WHERE scene_token = ?", (scene_token,))
            else:
                cur = conn.execute(
                    "DELETE FROM boxes WHERE scene_token = ? AND source = ?",
                    (scene_token, source_filter),
                )
            return int(cur.rowcount)

    def replace_tracks_from_snapshots(
        self,
        scene_token: str,
        track_ids: Sequence[str],
        snapshots: Sequence[dict[str, Any]],
        absences_before: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        """Delete current boxes (and optional absence intervals) for `track_ids` and insert saved snapshots."""
        with self.tx() as conn:
            if track_ids:
                placeholders = ",".join("?" for _ in track_ids)
                conn.execute(
                    f"DELETE FROM boxes WHERE scene_token = ? AND track_id IN ({placeholders})",
                    [scene_token, *track_ids],
                )
                if absences_before is not None:
                    conn.execute(
                        f"DELETE FROM absence_intervals WHERE scene_token = ? AND track_id IN ({placeholders})",
                        [scene_token, *track_ids],
                    )
            for item in snapshots:
                conn.execute(
                    """
                    INSERT INTO boxes(
                        scene_token, sample_token, frame_index, timestamp_us, track_id,
                        class_name, nuscenes_category, source, method_used,
                        center_x, center_y, center_z,
                        size_w, size_l, size_h,
                        rot_w, rot_x, rot_y, rot_z,
                        score, attributes_json, source_anchors_json,
                        updated_by, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scene_token,
                        item["sample_token"],
                        int(item["frame_index"]),
                        int(item["timestamp_us"]),
                        item["track_id"],
                        item["class_name"],
                        item["nuscenes_category"],
                        item["source"],
                        item["method_used"],
                        float(item["center_xyz"][0]),
                        float(item["center_xyz"][1]),
                        float(item["center_xyz"][2]),
                        float(item["size_wlh"][0]),
                        float(item["size_wlh"][1]),
                        float(item["size_wlh"][2]),
                        float(item["rotation_wxyz"][0]),
                        float(item["rotation_wxyz"][1]),
                        float(item["rotation_wxyz"][2]),
                        float(item["rotation_wxyz"][3]),
                        float(item["score"]) if item.get("score") is not None else None,
                        json.dumps(item.get("attributes") or {}, separators=(",", ":")),
                        json.dumps(item.get("source_anchors") or [], separators=(",", ":")),
                        item.get("updated_by", "system"),
                        item.get("updated_at_utc", utc_now_iso()),
                    ),
                )
            if absences_before is not None:
                for ab in absences_before:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO absence_intervals(
                            scene_token, track_id, start_frame, end_frame,
                            reason, note, created_by, created_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            scene_token,
                            str(ab["track_id"]),
                            int(ab["start_frame"]),
                            int(ab["end_frame"]),
                            str(ab.get("reason") or "occluded"),
                            str(ab.get("note") or ""),
                            str(ab.get("created_by") or "system"),
                            str(ab.get("created_at_utc") or utc_now_iso()),
                        ),
                    )

    # ---- Absence Intervals ----

    def assigned_track_ids(self, scene_token: str) -> set[str]:
        """Tombstones are intentionally independent of label deletion and undo."""
        with self._lock:
            return {row[0] for row in self._conn.execute(
                "SELECT track_id FROM assigned_track_ids WHERE scene_token=?", (scene_token,)
            )}

    def list_absence_intervals(
        self, scene_token: str, *, track_id: str | None = None
    ) -> list[AbsenceIntervalRecord]:
        with self._lock:
            if track_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM absence_intervals
                    WHERE scene_token = ? AND track_id = ?
                    ORDER BY start_frame ASC, end_frame ASC
                    """,
                    (scene_token, track_id),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM absence_intervals
                    WHERE scene_token = ?
                    ORDER BY track_id ASC, start_frame ASC, end_frame ASC
                    """,
                    (scene_token,),
                ).fetchall()
            return [self._row_to_absence(r) for r in rows]

    def upsert_absence_interval(
        self,
        *,
        scene_token: str,
        track_id: str,
        start_frame: int,
        end_frame: int,
        reason: str = "occluded",
        note: str = "",
        created_by: str = "system",
        created_at_utc: str | None = None,
    ) -> AbsenceIntervalRecord:
        sf = int(start_frame)
        ef = int(end_frame)
        if ef < sf:
            raise ValueError(f"end_frame {ef} < start_frame {sf}")
        now = created_at_utc or utc_now_iso()
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO absence_intervals(
                    scene_token, track_id, start_frame, end_frame,
                    reason, note, created_by, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scene_token, track_id, start_frame, end_frame) DO UPDATE SET
                    reason = excluded.reason,
                    note = excluded.note,
                    created_by = excluded.created_by,
                    created_at_utc = excluded.created_at_utc
                """,
                (scene_token, track_id, sf, ef, reason, note, created_by, now),
            )
        return AbsenceIntervalRecord(
            scene_token=scene_token,
            track_id=track_id,
            start_frame=sf,
            end_frame=ef,
            reason=reason,
            note=note,
            created_by=created_by,
            created_at_utc=now,
        )

    def delete_absence_intervals(
        self,
        scene_token: str,
        track_id: str,
        *,
        start_frame: int | None = None,
        end_frame: int | None = None,
    ) -> int:
        with self.tx() as conn:
            if start_frame is not None and end_frame is not None:
                cur = conn.execute(
                    """
                    DELETE FROM absence_intervals
                    WHERE scene_token = ? AND track_id = ?
                      AND end_frame >= ? AND start_frame <= ?
                    """,
                    (scene_token, track_id, int(start_frame), int(end_frame)),
                )
            elif start_frame is not None:
                cur = conn.execute(
                    """
                    DELETE FROM absence_intervals
                    WHERE scene_token = ? AND track_id = ? AND start_frame = ?
                    """,
                    (scene_token, track_id, int(start_frame)),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM absence_intervals WHERE scene_token = ? AND track_id = ?",
                    (scene_token, track_id),
                )
            return int(cur.rowcount)

    # ---- Import Ledger (Idempotent Detection Replay) ----

    def get_import_ledger_entry(
        self, scene_token: str, prediction_version_id: str
    ) -> ImportLedgerRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM import_ledger
                WHERE scene_token = ? AND prediction_version_id = ?
                """,
                (scene_token, prediction_version_id),
            ).fetchone()
            return self._row_to_import_ledger(row) if row is not None else None

    def record_import_ledger(
        self,
        *,
        scene_token: str,
        prediction_version_id: str,
        model_id: str,
        checkpoint_sha256: str | None,
        input_sha256: str,
        taxonomy_version: str,
        imported_count: int,
        imported_at_utc: str | None = None,
    ) -> ImportLedgerRecord:
        now = imported_at_utc or utc_now_iso()
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO import_ledger(
                    scene_token, prediction_version_id, model_id, checkpoint_sha256,
                    input_sha256, taxonomy_version, imported_count, imported_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scene_token, prediction_version_id) DO UPDATE SET
                    model_id = excluded.model_id,
                    checkpoint_sha256 = excluded.checkpoint_sha256,
                    input_sha256 = excluded.input_sha256,
                    taxonomy_version = excluded.taxonomy_version,
                    imported_count = excluded.imported_count,
                    imported_at_utc = excluded.imported_at_utc
                """,
                (
                    scene_token,
                    prediction_version_id,
                    model_id,
                    checkpoint_sha256,
                    input_sha256,
                    taxonomy_version,
                    int(imported_count),
                    now,
                ),
            )
        return ImportLedgerRecord(
            scene_token=scene_token,
            prediction_version_id=prediction_version_id,
            model_id=model_id,
            checkpoint_sha256=checkpoint_sha256,
            input_sha256=input_sha256,
            taxonomy_version=taxonomy_version,
            imported_count=int(imported_count),
            imported_at_utc=now,
        )

    def list_import_ledger(self, scene_token: str | None = None) -> list[ImportLedgerRecord]:
        with self._lock:
            if scene_token is not None:
                rows = self._conn.execute(
                    "SELECT * FROM import_ledger WHERE scene_token = ? ORDER BY imported_at_utc DESC",
                    (scene_token,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM import_ledger ORDER BY imported_at_utc DESC"
                ).fetchall()
            return [self._row_to_import_ledger(r) for r in rows]

    # ---- Undo Snapshots ----

    def push_undo(
        self,
        *,
        scene_token: str,
        revision_before: int,
        revision_after: int,
        action: str,
        track_ids: Sequence[str],
        boxes_before: Sequence[BoxRecord],
        absences_before: Sequence[AbsenceIntervalRecord] | None = None,
        settings_before: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        track_list = sorted(set(track_ids))
        snap_payload = [b.to_snapshot_dict() for b in boxes_before]
        with self.tx() as conn:
            if absences_before is None:
                if track_list:
                    placeholders = ",".join("?" for _ in track_list)
                    ab_rows = conn.execute(
                        f"""
                        SELECT * FROM absence_intervals
                        WHERE scene_token = ? AND track_id IN ({placeholders})
                        ORDER BY track_id ASC, start_frame ASC, end_frame ASC
                        """,
                        [scene_token, *track_list],
                    ).fetchall()
                    ab_payload = [self._row_to_absence(r).to_dict() for r in ab_rows]
                else:
                    ab_payload = []
            else:
                ab_payload = [a.to_dict() for a in absences_before]
            conn.execute(
                """
                INSERT INTO undo_snapshots(
                    scene_token, revision_before, revision_after, action,
                    track_ids_json, boxes_before_json, absences_before_json, settings_before_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scene_token,
                    int(revision_before),
                    int(revision_after),
                    action,
                    json.dumps(track_list, separators=(",", ":")),
                    json.dumps(snap_payload, separators=(",", ":")),
                    json.dumps(ab_payload, separators=(",", ":")),
                    json.dumps(settings_before or {}, separators=(",", ":")),
                    now,
                ),
            )
            conn.execute(
                """
                DELETE FROM undo_snapshots
                WHERE scene_token = ?
                  AND snapshot_id NOT IN (
                      SELECT snapshot_id FROM undo_snapshots
                      WHERE scene_token = ?
                      ORDER BY snapshot_id DESC
                      LIMIT ?
                  )
                """,
                (scene_token, scene_token, MAX_UNDO_SNAPSHOTS_PER_SCENE),
            )

    def pop_undo(self, scene_token: str) -> dict[str, Any] | None:
        with self.tx() as conn:
            row = conn.execute(
                """
                SELECT * FROM undo_snapshots
                WHERE scene_token = ?
                ORDER BY snapshot_id DESC
                LIMIT 1
                """,
                (scene_token,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "DELETE FROM undo_snapshots WHERE snapshot_id = ?",
                (int(row["snapshot_id"]),),
            )
            ab_raw = row["absences_before_json"] if "absences_before_json" in row.keys() else "[]"
            return {
                "snapshot_id": int(row["snapshot_id"]),
                "revision_before": int(row["revision_before"]),
                "revision_after": int(row["revision_after"]),
                "action": row["action"],
                "track_ids": json.loads(row["track_ids_json"]),
                "boxes_before": json.loads(row["boxes_before_json"]),
                "absences_before": json.loads(ab_raw or "[]"),
                "settings_before": json.loads(row["settings_before_json"] or "{}"),
            }

    def count_undo(self, scene_token: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM undo_snapshots WHERE scene_token = ?",
                (scene_token,),
            ).fetchone()
            return int(row["cnt"] or 0) if row is not None else 0

    # ---- QA Issues ----

    def list_issues(
        self, scene_token: str, *, status: str | None = None
    ) -> list[QaIssueRecord]:
        with self._lock:
            if status and status != "all":
                rows = self._conn.execute(
                    """
                    SELECT * FROM qa_issues
                    WHERE scene_token = ? AND status = ?
                    ORDER BY CASE status WHEN 'open' THEN 0 ELSE 1 END,
                             CASE severity WHEN 'blocker' THEN 0 ELSE 1 END,
                             frame_index ASC, issue_id ASC
                    """,
                    (scene_token, status),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM qa_issues
                    WHERE scene_token = ?
                    ORDER BY CASE status WHEN 'open' THEN 0 ELSE 1 END,
                             CASE severity WHEN 'blocker' THEN 0 ELSE 1 END,
                             frame_index ASC, issue_id ASC
                    """,
                    (scene_token,),
                ).fetchall()
            return [self._row_to_issue(r) for r in rows]

    def get_issue(self, scene_token: str, issue_id: int) -> QaIssueRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM qa_issues WHERE scene_token = ? AND issue_id = ?",
                (scene_token, int(issue_id)),
            ).fetchone()
            return self._row_to_issue(row) if row is not None else None

    def insert_issue(
        self,
        *,
        scene_token: str,
        frame_index: int,
        sample_token: str,
        track_id: str | None,
        issue_type: str,
        severity: str,
        comment: str,
        pin_lidar_x: float | None,
        pin_lidar_y: float | None,
        created_by: str,
    ) -> QaIssueRecord:
        now = utc_now_iso()
        with self.tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO qa_issues(
                    scene_token, frame_index, sample_token, track_id,
                    issue_type, severity, status, comment,
                    pin_lidar_x, pin_lidar_y, created_by, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?)
                """,
                (
                    scene_token,
                    int(frame_index),
                    sample_token,
                    track_id,
                    issue_type,
                    severity,
                    comment,
                    pin_lidar_x,
                    pin_lidar_y,
                    created_by,
                    now,
                ),
            )
            issue_id = int(cur.lastrowid)
        rec = self.get_issue(scene_token, issue_id)
        assert rec is not None
        return rec

    def update_issue(
        self,
        *,
        scene_token: str,
        issue_id: int,
        status: str,
        actor: str,
        resolution_note: str | None = None,
    ) -> QaIssueRecord:
        now = utc_now_iso()
        with self.tx() as conn:
            if status == "open":
                conn.execute(
                    """
                    UPDATE qa_issues
                    SET status = 'open', resolved_by = NULL, resolved_at_utc = NULL, resolution_note = ?
                    WHERE scene_token = ? AND issue_id = ?
                    """,
                    (resolution_note, scene_token, int(issue_id)),
                )
            else:
                conn.execute(
                    """
                    UPDATE qa_issues
                    SET status = ?, resolved_by = ?, resolved_at_utc = ?, resolution_note = ?
                    WHERE scene_token = ? AND issue_id = ?
                    """,
                    (status, actor, now, resolution_note, scene_token, int(issue_id)),
                )
        rec = self.get_issue(scene_token, issue_id)
        assert rec is not None
        return rec

    # ---- Audit Events ----

    def append_event(
        self,
        *,
        scene_token: str,
        revision: int,
        role: str,
        actor: str,
        action: str,
        frame_index: int | None = None,
        track_id: str | None = None,
        summary: str,
        payload: dict[str, Any] | None = None,
        timestamp_utc: str | None = None,
    ) -> AuditEventRecord:
        ts = timestamp_utc or utc_now_iso()
        payload_json = json.dumps(payload or {}, separators=(",", ":"))
        with self.tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO audit_events(
                    scene_token, revision, role, actor, action,
                    frame_index, track_id, summary, payload_json, timestamp_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scene_token,
                    int(revision),
                    role,
                    actor,
                    action,
                    int(frame_index) if frame_index is not None else None,
                    track_id,
                    summary,
                    payload_json,
                    ts,
                ),
            )
            event_id = int(cur.lastrowid)
        return AuditEventRecord(
            event_id=event_id,
            scene_token=scene_token,
            revision=int(revision),
            role=role,
            actor=actor,
            action=action,
            frame_index=int(frame_index) if frame_index is not None else None,
            track_id=track_id,
            summary=summary,
            payload=dict(payload or {}),
            timestamp_utc=ts,
        )

    def list_events(
        self, scene_token: str, *, limit: int | None = None, ascending: bool = False
    ) -> list[AuditEventRecord]:
        order = "ASC" if ascending else "DESC"
        with self._lock:
            if limit is not None:
                rows = self._conn.execute(
                    f"""
                    SELECT * FROM audit_events
                    WHERE scene_token = ?
                    ORDER BY event_id {order}
                    LIMIT ?
                    """,
                    (scene_token, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"""
                    SELECT * FROM audit_events
                    WHERE scene_token = ?
                    ORDER BY event_id {order}
                    """,
                    (scene_token,),
                ).fetchall()
            return [self._row_to_event(r) for r in rows]

    # ---- Exports ----

    def insert_export(
        self,
        *,
        export_id: str,
        scene_token: str | None,
        batch_id: str | None,
        fmt: str,
        scene_revision: int | None,
        box_count: int,
        track_count: int,
        sha256: str,
        exported_by: str,
    ) -> ExportRecord:
        now = utc_now_iso()
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO exports(
                    export_id, scene_token, batch_id, format, scene_revision,
                    box_count, track_count, sha256, exported_by, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    export_id,
                    scene_token,
                    batch_id,
                    fmt,
                    scene_revision,
                    int(box_count),
                    int(track_count),
                    sha256,
                    exported_by,
                    now,
                ),
            )
        return ExportRecord(
            export_id=export_id,
            scene_token=scene_token,
            batch_id=batch_id,
            format=fmt,
            scene_revision=scene_revision,
            box_count=int(box_count),
            track_count=int(track_count),
            sha256=sha256,
            exported_by=exported_by,
            created_at_utc=now,
        )

    def list_exports(self, scene_token: str | None = None) -> list[ExportRecord]:
        with self._lock:
            if scene_token is not None:
                rows = self._conn.execute(
                    "SELECT * FROM exports WHERE scene_token = ? ORDER BY created_at_utc DESC",
                    (scene_token,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM exports ORDER BY created_at_utc DESC"
                ).fetchall()
            return [self._row_to_export(r) for r in rows]
