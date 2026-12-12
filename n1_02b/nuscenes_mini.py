"""Pure-stdlib nuScenes loader with sensor-only ingest and optional offline GT evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Iterable, Sequence

from n1_02b.contract import (
    AnchorBox,
    PoseTransform,
    QuatWXYZ,
    TargetQuery,
    Vec3,
)
from n1_02b.taxonomy import normalize_class_name, try_normalize_class_name

REPO_LOCAL_DATAROOT = Path(__file__).resolve().parent.parent / "data" / "nuscenes-mini"
DATAROOT_ENV_VARS: tuple[str, ...] = ("NUSCENES_DATAROOT", "NUSCENES_MINI_DATAROOT")

MINI_TRAIN_SCENES: tuple[str, ...] = (
    "scene-0061",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-1077",
    "scene-1094",
    "scene-1100",
)
MINI_VAL_SCENES: tuple[str, ...] = (
    "scene-0103",
    "scene-0916",
)
SPLITS: dict[str, tuple[str, ...]] = {
    "mini_train": MINI_TRAIN_SCENES,
    "mini_val": MINI_VAL_SCENES,
    "all": MINI_TRAIN_SCENES + MINI_VAL_SCENES,
}

TARGET_CATEGORY = "vehicle.car"
CAM_CHANNELS: tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


def resolve_dataroot(dataroot: str | Path | None = None) -> Path:
    """Resolve the nuScenes dataroot path portably."""
    if dataroot is not None:
        if isinstance(dataroot, Path):
            return dataroot
        if str(dataroot).strip():
            return Path(dataroot)
    for env_var in DATAROOT_ENV_VARS:
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            return Path(env_val)
    return REPO_LOCAL_DATAROOT


@dataclass(frozen=True)
class FrameRecord:
    """Metadata and sensor/ego poses for one keyframe sample in a scene timeline."""

    scene_token: str
    scene_name: str
    frame_index: int
    sample_token: str
    timestamp_us: int
    is_canonical_anchor: bool
    lidar_sample_data_token: str
    lidar_filename: str
    lidar_calibrated_sensor: PoseTransform
    lidar_ego_pose: PoseTransform


@dataclass(frozen=True)
class GroundTruthBox:
    """Evaluator-only reference box in nuScenes Global frame (never passed to predictors)."""

    scene_token: str
    scene_name: str
    frame_index: int
    sample_token: str
    timestamp_us: int
    track_id: str
    center_xyz: Vec3
    size_wlh: Vec3
    rotation_wxyz: QuatWXYZ
    num_lidar_pts: int
    annotation_token: str
    category_name: str = TARGET_CATEGORY


@dataclass(frozen=True)
class SceneTimeline:
    """Ordered keyframe timeline for a scene with canonical anchor indices."""

    scene_token: str
    scene_name: str
    description: str
    frames: tuple[FrameRecord, ...]
    canonical_anchor_indices: tuple[int, ...]


class GroundTruthStore:
    """Isolated lookup table for reference annotations used strictly during evaluation."""

    def __init__(self, boxes: Iterable[GroundTruthBox]) -> None:
        self._by_key: dict[tuple[str, int, str], GroundTruthBox] = {}
        self._by_scene_frame: dict[tuple[str, int], dict[str, GroundTruthBox]] = {}
        for box in boxes:
            key = (box.scene_token, box.frame_index, box.track_id)
            self._by_key[key] = box
            self._by_scene_frame.setdefault((box.scene_token, box.frame_index), {})[
                box.track_id
            ] = box

    def get(self, scene_token: str, frame_index: int, track_id: str) -> GroundTruthBox | None:
        return self._by_key.get((scene_token, frame_index, track_id))

    def frame_tracks(self, scene_token: str, frame_index: int) -> dict[str, GroundTruthBox]:
        return dict(self._by_scene_frame.get((scene_token, frame_index), {}))

    def all_boxes(self) -> list[GroundTruthBox]:
        return list(self._by_key.values())

    def without_targets(
        self,
        excluded_scene_frames: set[tuple[str, int]],
    ) -> "GroundTruthStore":
        kept = [
            box
            for box in self._by_key.values()
            if (box.scene_token, box.frame_index) not in excluded_scene_frames
        ]
        return GroundTruthStore(kept)


def canonical_anchor_indices(num_frames: int, stride: int = 4) -> tuple[int, ...]:
    """Return canonical anchor indices F0, F4, F8, ... plus the final frame F_{N-1}."""
    if num_frames <= 0:
        return ()
    indices = [i for i in range(num_frames) if i % stride == 0 or i == num_frames - 1]
    return tuple(indices)


def _to_vec3(values: Sequence[float]) -> Vec3:
    return (float(values[0]), float(values[1]), float(values[2]))


def _to_quat(values: Sequence[float]) -> QuatWXYZ:
    return (float(values[0]), float(values[1]), float(values[2]), float(values[3]))


def read_pcd_bin(pcd_path: str | Path) -> list[tuple[float, float, float, float, float]]:
    """Read nuScenes .pcd.bin float32 records (x, y, z, intensity, ring)."""
    data = Path(pcd_path).read_bytes()
    if len(data) % 20 != 0:
        raise ValueError(f"Unexpected .pcd.bin byte size {len(data)} (not multiple of 20): {pcd_path}")
    return list(struct.iter_unpack("<5f", data))


def read_pcd_bin_xyz(
    pcd_path: str | Path,
    *,
    stride: int = 1,
    max_points: int | None = None,
) -> list[Vec3]:
    """Read decimated finite (x, y, z) points from a nuScenes .pcd.bin file."""
    step = max(1, int(stride))
    data = Path(pcd_path).read_bytes()
    if len(data) % 20 != 0:
        raise ValueError(f"Unexpected .pcd.bin byte size {len(data)} (not multiple of 20): {pcd_path}")
    pts: list[Vec3] = []
    for idx, rec in enumerate(struct.iter_unpack("<5f", data)):
        if idx % step != 0:
            continue
        x, y, z = float(rec[0]), float(rec[1]), float(rec[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        pts.append((x, y, z))
        if max_points is not None and len(pts) >= max_points:
            break
    return pts


def load_lidar_points_lidar(
    frame: FrameRecord, dataroot: str | Path | None = None
) -> list[tuple[float, float, float, float, float]]:
    """Load LIDAR_TOP points in the sensor's local LIDAR_TOP coordinate frame."""
    root = resolve_dataroot(dataroot)
    return read_pcd_bin(root / frame.lidar_filename)


def _load_table_required(table_dir: Path, filename: str) -> list[dict[str, Any]]:
    path = table_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing required nuScenes table: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_table_optional(table_dir: Path, filename: str) -> list[dict[str, Any]]:
    path = table_dir / filename
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_scene_sensor_records(
    dataroot: str | Path,
    *,
    version: str = "v1.0-mini",
    scene_names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Load pure sensor/pose scene records without touching sample_annotation.json."""
    root = Path(dataroot)
    table_dir = root / version
    if not (table_dir / "scene.json").is_file():
        raise FileNotFoundError(f"nuScenes table directory not found or incomplete at {table_dir}")

    scenes_raw = _load_table_required(table_dir, "scene.json")
    samples_raw = _load_table_required(table_dir, "sample.json")
    sample_data_raw = _load_table_required(table_dir, "sample_data.json")
    ego_pose_raw = _load_table_required(table_dir, "ego_pose.json")
    calib_raw = _load_table_required(table_dir, "calibrated_sensor.json")
    sensor_raw = _load_table_required(table_dir, "sensor.json")

    sample_by_token = {row["token"]: row for row in samples_raw}
    ego_pose_by_token = {row["token"]: row for row in ego_pose_raw}
    calib_by_token = {row["token"]: row for row in calib_raw}
    sensor_by_token = {row["token"]: row for row in sensor_raw}

    lidar_sd_by_sample: dict[str, dict[str, Any]] = {}
    cam_sds_by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    for sd in sample_data_raw:
        if not sd.get("is_key_frame"):
            continue
        calib = calib_by_token.get(sd["calibrated_sensor_token"])
        if calib is None:
            continue
        sensor = sensor_by_token.get(calib["sensor_token"])
        if sensor is None:
            continue
        channel = sensor.get("channel")
        if channel == "LIDAR_TOP":
            lidar_sd_by_sample[sd["sample_token"]] = sd
        elif channel in CAM_CHANNELS:
            cam_sds_by_sample.setdefault(sd["sample_token"], {})[channel] = sd

    wanted = set(scene_names) if scene_names is not None else None
    out: list[dict[str, Any]] = []
    for scene in scenes_raw:
        scene_name = str(scene["name"])
        if wanted is not None and scene_name not in wanted:
            continue
        ordered_samples: list[dict[str, Any]] = []
        cur = scene["first_sample_token"]
        seen: set[str] = set()
        while cur:
            if cur in seen:
                raise ValueError(f"Cycle detected in sample.next for {scene_name}")
            seen.add(cur)
            sample = sample_by_token[cur]
            ordered_samples.append(sample)
            cur = sample.get("next", "")

        frames: list[dict[str, Any]] = []
        for idx, sample in enumerate(ordered_samples):
            stoken = sample["token"]
            sd = lidar_sd_by_sample[stoken]
            calib = calib_by_token[sd["calibrated_sensor_token"]]
            ep = ego_pose_by_token[sd["ego_pose_token"]]
            cams_payload: dict[str, dict[str, Any]] = {}
            for ch, cam_sd in cam_sds_by_sample.get(stoken, {}).items():
                cam_calib = calib_by_token.get(cam_sd["calibrated_sensor_token"])
                cam_ep = ego_pose_by_token.get(cam_sd["ego_pose_token"])
                if cam_calib and cam_ep:
                    cams_payload[ch] = {
                        "filename": cam_sd["filename"],
                        "sample_data_token": cam_sd["token"],
                        "width": cam_sd.get("width"),
                        "height": cam_sd.get("height"),
                        "timestamp_us": int(cam_sd.get("timestamp", sample["timestamp"])),
                        "calibrated_sensor": {
                            "translation": [float(v) for v in cam_calib["translation"]],
                            "rotation": [float(v) for v in cam_calib["rotation"]],
                            "camera_intrinsic": cam_calib.get("camera_intrinsic", []),
                        },
                        "ego_pose": {
                            "translation": [float(v) for v in cam_ep["translation"]],
                            "rotation": [float(v) for v in cam_ep["rotation"]],
                        },
                    }
            frames.append(
                {
                    "sample_token": stoken,
                    "frame_index": idx,
                    "timestamp_us": int(sample["timestamp"]),
                    "lidar_filename": sd["filename"],
                    "lidar_calib": {
                        "translation": [float(v) for v in calib["translation"]],
                        "rotation": [float(v) for v in calib["rotation"]],
                    },
                    "lidar_ego_pose": {
                        "translation": [float(v) for v in ep["translation"]],
                        "rotation": [float(v) for v in ep["rotation"]],
                    },
                    "cameras": cams_payload,
                }
            )
        out.append(
            {
                "scene_token": str(scene["token"]),
                "name": scene_name,
                "description": str(scene.get("description", "")),
                "frames": frames,
            }
        )
    return out


def inventory_dataroot_sensors(
    dataroot: str | Path,
    version: str = "v1.0-mini",
) -> dict[str, Any]:
    """Audit actual sensor files (.pcd.bin, sweeps, camera .jpg, radar .pcd) on disk.

    Reads ONLY sensor/pose/sample JSON tables (never touches annotations or instances).
    Uses fast directory walks over referenced top-level folders so multi-million-row
    metadata-only dataroots (such as v1.0-trainval) complete in under a second.
    """
    root = resolve_dataroot(dataroot)
    table_dir = root / version
    if not (table_dir / "scene.json").is_file():
        raise FileNotFoundError(f"nuScenes table directory not found or incomplete at {table_dir}")

    scenes_raw = _load_table_required(table_dir, "scene.json")
    samples_raw = _load_table_required(table_dir, "sample.json")
    sample_data_raw = _load_table_required(table_dir, "sample_data.json")
    calib_raw = _load_table_required(table_dir, "calibrated_sensor.json")
    sensor_raw = _load_table_required(table_dir, "sensor.json")

    scene_name_by_token = {str(sc["token"]): str(sc["name"]) for sc in scenes_raw}
    sample_to_scene_token = {str(s["token"]): str(s["scene_token"]) for s in samples_raw}
    calib_by_token = {row["token"]: row for row in calib_raw}
    sensor_by_token = {row["token"]: row for row in sensor_raw}

    # Index existing files under referenced top-level directories once (avoids millions of stat() calls)
    top_dirs: set[str] = set()
    for sd in sample_data_raw:
        fn = str(sd.get("filename", ""))
        if "/" in fn:
            top_dirs.add(fn.split("/", 1)[0])
    on_disk_relpaths: set[str] = set()
    for top in sorted(top_dirs):
        top_path = root / top
        if not top_path.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(top_path, followlinks=True):
            rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
            for fname in filenames:
                on_disk_relpaths.add(f"{rel_dir}/{fname}")

    def _file_exists(rel_fn: str) -> bool:
        norm = rel_fn.replace("\\", "/")
        if norm in on_disk_relpaths:
            return True
        if "/" not in norm:
            return (root / norm).is_file()
        return False

    totals: dict[tuple[str, bool], list[int]] = {
        ("lidar", True): [0, 0],
        ("lidar", False): [0, 0],
        ("camera", True): [0, 0],
        ("camera", False): [0, 0],
        ("radar", True): [0, 0],
        ("radar", False): [0, 0],
    }
    channels: dict[str, dict[str, Any]] = {}
    per_scene_lidar: dict[str, dict[str, Any]] = {
        str(sc["name"]): {
            "scene_token": str(sc["token"]),
            "expected": 0,
            "on_disk": 0,
        }
        for sc in scenes_raw
    }
    missing_lidar_samples: list[str] = []

    for sd in sample_data_raw:
        calib = calib_by_token.get(sd.get("calibrated_sensor_token", ""))
        if calib is None:
            continue
        sensor = sensor_by_token.get(calib.get("sensor_token", ""))
        if sensor is None:
            continue
        channel = str(sensor.get("channel", "UNKNOWN"))
        modality = str(sensor.get("modality", "other")).lower()
        is_kf = bool(sd.get("is_key_frame", False))
        filename = str(sd.get("filename", ""))
        present = _file_exists(filename) if filename else False

        ch_entry = channels.setdefault(
            channel,
            {
                "modality": modality,
                "keyframes_expected": 0,
                "keyframes_on_disk": 0,
                "sweeps_expected": 0,
                "sweeps_on_disk": 0,
            },
        )
        if is_kf:
            ch_entry["keyframes_expected"] += 1
            if present:
                ch_entry["keyframes_on_disk"] += 1
        else:
            ch_entry["sweeps_expected"] += 1
            if present:
                ch_entry["sweeps_on_disk"] += 1

        if (modality, is_kf) in totals:
            totals[(modality, is_kf)][0] += 1
            if present:
                totals[(modality, is_kf)][1] += 1

        if channel == "LIDAR_TOP" and is_kf:
            stoken = str(sd.get("sample_token", ""))
            sc_tok = sample_to_scene_token.get(stoken, "")
            sc_name = scene_name_by_token.get(sc_tok)
            if sc_name and sc_name in per_scene_lidar:
                per_scene_lidar[sc_name]["expected"] += 1
                if present:
                    per_scene_lidar[sc_name]["on_disk"] += 1
            if not present:
                missing_lidar_samples.append(stoken)

    lidar_kf_exp, lidar_kf_disk = totals[("lidar", True)]
    lidar_sw_exp, lidar_sw_disk = totals[("lidar", False)]
    cam_kf_exp, cam_kf_disk = totals[("camera", True)]
    cam_sw_exp, cam_sw_disk = totals[("camera", False)]
    rad_kf_exp, rad_kf_disk = totals[("radar", True)]
    rad_sw_exp, rad_sw_disk = totals[("radar", False)]

    return {
        "dataroot": str(root),
        "version": version,
        "scene_count": len(scenes_raw),
        "sample_count": len(samples_raw),
        "lidar_keyframes_expected": lidar_kf_exp,
        "lidar_keyframes_on_disk": lidar_kf_disk,
        "lidar_sweeps_expected": lidar_sw_exp,
        "lidar_sweeps_on_disk": lidar_sw_disk,
        "camera_keyframes_expected": cam_kf_exp,
        "camera_keyframes_on_disk": cam_kf_disk,
        "camera_sweeps_expected": cam_sw_exp,
        "camera_sweeps_on_disk": cam_sw_disk,
        "radar_keyframes_expected": rad_kf_exp,
        "radar_keyframes_on_disk": rad_kf_disk,
        "radar_sweeps_expected": rad_sw_exp,
        "radar_sweeps_on_disk": rad_sw_disk,
        "has_all_lidar_keyframes": lidar_kf_exp > 0 and lidar_kf_disk == lidar_kf_exp,
        "has_lidar_sweeps": lidar_sw_disk > 0,
        "has_camera_keyframes": cam_kf_disk > 0,
        "has_radar_keyframes": rad_kf_disk > 0,
        "missing_lidar_keyframe_count": len(missing_lidar_samples),
        "missing_lidar_keyframe_samples": missing_lidar_samples[:50],
        "channels": dict(sorted(channels.items())),
        "per_scene_lidar_keyframes": dict(sorted(per_scene_lidar.items())),
    }


def audit_dataset_category_counts(
    dataroot: str | Path,
    version: str = "v1.0-mini",
) -> dict[str, Any]:
    """Offline dataset-audit helper counting GT boxes and instances across all declared categories.

    Used strictly for offline coverage matrix reporting (never called by runtime inference).
    """
    root = resolve_dataroot(dataroot)
    table_dir = root / version
    if not (table_dir / "scene.json").is_file():
        raise FileNotFoundError(f"nuScenes table directory not found or incomplete at {table_dir}")

    scenes_raw = _load_table_required(table_dir, "scene.json")
    samples_raw = _load_table_required(table_dir, "sample.json")
    category_raw = _load_table_optional(table_dir, "category.json")
    instance_raw = _load_table_optional(table_dir, "instance.json")
    annotations_raw = _load_table_optional(table_dir, "sample_annotation.json")

    scene_name_by_token = {str(sc["token"]): str(sc["name"]) for sc in scenes_raw}
    sample_to_scene_name = {
        str(s["token"]): scene_name_by_token.get(str(s["scene_token"]), "")
        for s in samples_raw
    }
    cat_by_token = {str(c["token"]): str(c["name"]) for c in category_raw}
    inst_cat_by_token = {
        str(i["token"]): cat_by_token.get(str(i["category_token"]), "")
        for i in instance_raw
    }

    declared = sorted(set(cat_by_token.values()))
    total_boxes: dict[str, int] = {c: 0 for c in declared}
    total_inst_sets: dict[str, set[str]] = {c: set() for c in declared}

    mini_val_set = set(MINI_VAL_SCENES)
    split_boxes: dict[str, dict[str, int]] = {
        "mini_train": {c: 0 for c in declared},
        "mini_val": {c: 0 for c in declared},
    }
    split_inst_sets: dict[str, dict[str, set[str]]] = {
        "mini_train": {c: set() for c in declared},
        "mini_val": {c: set() for c in declared},
    }

    all_inst_tokens: set[str] = set()
    for ann in annotations_raw:
        inst_tok = str(ann.get("instance_token", ""))
        cname = inst_cat_by_token.get(inst_tok, "")
        if not cname:
            continue
        if cname not in total_boxes:
            total_boxes[cname] = 0
            total_inst_sets[cname] = set()
            split_boxes["mini_train"][cname] = 0
            split_boxes["mini_val"][cname] = 0
            split_inst_sets["mini_train"][cname] = set()
            split_inst_sets["mini_val"][cname] = set()
        total_boxes[cname] += 1
        total_inst_sets[cname].add(inst_tok)
        all_inst_tokens.add(inst_tok)
        if version == "v1.0-mini":
            sc_name = sample_to_scene_name.get(str(ann.get("sample_token", "")), "")
            sp = "mini_val" if sc_name in mini_val_set else "mini_train"
            split_boxes[sp][cname] += 1
            split_inst_sets[sp][cname].add(inst_tok)

    return {
        "dataroot": str(root),
        "version": version,
        "scene_count": len(scenes_raw),
        "sample_count": len(samples_raw),
        "declared_categories": sorted(total_boxes.keys()),
        "total_boxes": sum(total_boxes.values()),
        "total_instances": len(all_inst_tokens),
        "total_boxes_by_category": dict(sorted(total_boxes.items())),
        "total_instances_by_category": {
            k: len(v) for k, v in sorted(total_inst_sets.items())
        },
        "split_boxes_by_category": {
            sp: dict(sorted(counts.items())) for sp, counts in split_boxes.items()
        }
        if version == "v1.0-mini"
        else {},
        "split_instances_by_category": {
            sp: {k: len(v) for k, v in sorted(inst_map.items())}
            for sp, inst_map in split_inst_sets.items()
        }
        if version == "v1.0-mini"
        else {},
    }


class NuScenesMiniDataset:
    """Pure-stdlib reader for nuScenes JSON tables and LIDAR_TOP point clouds."""

    def __init__(
        self,
        dataroot: str | Path | None = None,
        version: str = "v1.0-mini",
        category_name: str | None = TARGET_CATEGORY,
        require_annotations: bool = False,
        *,
        preserve_native_categories: bool = False,
        category_names: Sequence[str] | None = None,
    ) -> None:
        self.dataroot = resolve_dataroot(dataroot)
        self.version = version
        self.category_name = category_name
        self.preserve_native_categories = bool(preserve_native_categories)
        self.category_names = tuple(str(c) for c in category_names) if category_names is not None else None
        self.table_dir = self.dataroot / version

        if not (self.table_dir / "scene.json").is_file():
            raise FileNotFoundError(
                f"nuScenes table directory not found or incomplete at {self.table_dir}. "
                "Pass --dataroot / NuScenesMiniDataset(dataroot=...), set NUSCENES_DATAROOT "
                "(or NUSCENES_MINI_DATAROOT), or place/symlink v1.0-mini under "
                f"{REPO_LOCAL_DATAROOT}."
            )

        scenes_raw = _load_table_required(self.table_dir, "scene.json")
        samples_raw = _load_table_required(self.table_dir, "sample.json")
        sample_data_raw = _load_table_required(self.table_dir, "sample_data.json")
        ego_pose_raw = _load_table_required(self.table_dir, "ego_pose.json")
        calib_raw = _load_table_required(self.table_dir, "calibrated_sensor.json")
        sensor_raw = _load_table_required(self.table_dir, "sensor.json")

        if require_annotations:
            category_raw = _load_table_required(self.table_dir, "category.json")
            instance_raw = _load_table_required(self.table_dir, "instance.json")
            annotations_raw = _load_table_required(self.table_dir, "sample_annotation.json")
        else:
            category_raw = _load_table_optional(self.table_dir, "category.json")
            instance_raw = _load_table_optional(self.table_dir, "instance.json")
            annotations_raw = _load_table_optional(self.table_dir, "sample_annotation.json")

        sample_by_token = {row["token"]: row for row in samples_raw}
        ego_pose_by_token = {row["token"]: row for row in ego_pose_raw}
        calib_by_token = {row["token"]: row for row in calib_raw}
        sensor_by_token = {row["token"]: row for row in sensor_raw}
        category_by_token = {row["token"]: row for row in category_raw}
        self.declared_categories: tuple[str, ...] = tuple(
            sorted({str(row.get("name", "")) for row in category_raw if row.get("name")})
        )
        instance_by_token = {row["token"]: row for row in instance_raw}

        lidar_sd_by_sample: dict[str, dict[str, Any]] = {}
        for sd in sample_data_raw:
            if not sd.get("is_key_frame"):
                continue
            calib = calib_by_token.get(sd["calibrated_sensor_token"])
            if calib is None:
                continue
            sensor = sensor_by_token.get(calib["sensor_token"])
            if sensor is not None and sensor.get("channel") == "LIDAR_TOP":
                lidar_sd_by_sample[sd["sample_token"]] = sd

        allowed_category_set = set(self.category_names) if self.category_names is not None else None
        ann_by_sample: dict[str, list[tuple[dict[str, Any], str]]] = {}
        for ann in annotations_raw:
            inst = instance_by_token.get(ann["instance_token"])
            if inst is None:
                continue
            cat = category_by_token.get(inst["category_token"])
            if cat is None:
                continue
            raw_cat = str(cat.get("name", ""))
            if allowed_category_set is not None:
                if raw_cat not in allowed_category_set:
                    continue
                if self.preserve_native_categories:
                    resolved_cat = raw_cat
                else:
                    norm = try_normalize_class_name(raw_cat)
                    resolved_cat = raw_cat if ("." in raw_cat or norm is None) else norm
            elif self.category_name is not None:
                if raw_cat != self.category_name:
                    continue
                resolved_cat = raw_cat
            elif self.preserve_native_categories:
                if not raw_cat:
                    continue
                resolved_cat = raw_cat
            else:
                norm = try_normalize_class_name(raw_cat)
                if norm is None:
                    continue
                resolved_cat = normalize_class_name(raw_cat)
            ann_by_sample.setdefault(ann["sample_token"], []).append((ann, resolved_cat))

        self._scenes_by_name: dict[str, SceneTimeline] = {}
        self._scenes_by_token: dict[str, SceneTimeline] = {}
        gt_boxes: list[GroundTruthBox] = []

        for scene in scenes_raw:
            scene_token = scene["token"]
            scene_name = scene["name"]
            ordered_samples: list[dict[str, Any]] = []
            cur = scene["first_sample_token"]
            seen: set[str] = set()
            while cur:
                if cur in seen:
                    raise ValueError(f"Cycle detected in sample.next for {scene_name}")
                seen.add(cur)
                sample = sample_by_token[cur]
                ordered_samples.append(sample)
                cur = sample.get("next", "")

            anchor_set = set(canonical_anchor_indices(len(ordered_samples)))
            frames: list[FrameRecord] = []
            for idx, sample in enumerate(ordered_samples):
                sample_token = sample["token"]
                sd = lidar_sd_by_sample[sample_token]
                calib = calib_by_token[sd["calibrated_sensor_token"]]
                ep = ego_pose_by_token[sd["ego_pose_token"]]
                frame = FrameRecord(
                    scene_token=scene_token,
                    scene_name=scene_name,
                    frame_index=idx,
                    sample_token=sample_token,
                    timestamp_us=int(sample["timestamp"]),
                    is_canonical_anchor=idx in anchor_set,
                    lidar_sample_data_token=sd["token"],
                    lidar_filename=sd["filename"],
                    lidar_calibrated_sensor=PoseTransform(
                        translation_xyz=_to_vec3(calib["translation"]),
                        rotation_wxyz=_to_quat(calib["rotation"]),
                    ),
                    lidar_ego_pose=PoseTransform(
                        translation_xyz=_to_vec3(ep["translation"]),
                        rotation_wxyz=_to_quat(ep["rotation"]),
                    ),
                )
                frames.append(frame)

                for ann, resolved_cat in ann_by_sample.get(sample_token, []):
                    gt_boxes.append(
                        GroundTruthBox(
                            scene_token=scene_token,
                            scene_name=scene_name,
                            frame_index=idx,
                            sample_token=sample_token,
                            timestamp_us=int(sample["timestamp"]),
                            track_id=ann["instance_token"],
                            center_xyz=_to_vec3(ann["translation"]),
                            size_wlh=_to_vec3(ann["size"]),
                            rotation_wxyz=_to_quat(ann["rotation"]),
                            num_lidar_pts=int(ann.get("num_lidar_pts", 0)),
                            annotation_token=ann["token"],
                            category_name=resolved_cat,
                        )
                    )

            timeline = SceneTimeline(
                scene_token=scene_token,
                scene_name=scene_name,
                description=scene.get("description", ""),
                frames=tuple(frames),
                canonical_anchor_indices=canonical_anchor_indices(len(frames)),
            )
            self._scenes_by_name[scene_name] = timeline
            self._scenes_by_token[scene_token] = timeline

        self._ground_truth = GroundTruthStore(gt_boxes)

    def split_scenes(self, split: str = "mini_train") -> list[SceneTimeline]:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {tuple(SPLITS)}")
        return [self._scenes_by_name[name] for name in SPLITS[split] if name in self._scenes_by_name]

    def all_scenes(self) -> list[SceneTimeline]:
        return list(self._scenes_by_name.values())

    def scene(self, scene_name: str) -> SceneTimeline:
        return self._scenes_by_name[scene_name]

    def ground_truth_store(self) -> GroundTruthStore:
        return self._ground_truth

    @staticmethod
    def confirmed_anchor_from_gt(gt: GroundTruthBox) -> AnchorBox:
        return AnchorBox(
            scene_token=gt.scene_token,
            frame_index=gt.frame_index,
            sample_token=gt.sample_token,
            timestamp_us=gt.timestamp_us,
            track_id=gt.track_id,
            center_xyz=gt.center_xyz,
            size_wlh=gt.size_wlh,
            rotation_wxyz=gt.rotation_wxyz,
            confirmed=True,
        )

    @staticmethod
    def make_target_query(frame: FrameRecord, track_id: str) -> TargetQuery:
        return TargetQuery(
            scene_token=frame.scene_token,
            frame_index=frame.frame_index,
            sample_token=frame.sample_token,
            timestamp_us=frame.timestamp_us,
            track_id=track_id,
        )

    def build_anchor_table_for_scene(
        self,
        scene: SceneTimeline,
        anchor_indices: Sequence[int] | None = None,
    ) -> dict[int, dict[str, AnchorBox]]:
        indices = (
            scene.canonical_anchor_indices
            if anchor_indices is None
            else tuple(sorted(set(anchor_indices)))
        )
        out: dict[int, dict[str, AnchorBox]] = {}
        for frame_idx in indices:
            tracks = self._ground_truth.frame_tracks(scene.scene_token, frame_idx)
            out[frame_idx] = {
                track_id: self.confirmed_anchor_from_gt(gt)
                for track_id, gt in tracks.items()
            }
        return out
