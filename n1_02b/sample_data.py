"""Deterministic synthetic nuScenes-layout sample dataset with real .pcd.bin point clouds."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Any, Callable

from n1_02b.contract import (
    PoseTransform,
    QuatWXYZ,
    Vec3,
    points_global_to_lidar,
    quat_from_yaw,
    quat_rotate_vec,
)
from n1_02b.taxonomy import CLASSES, get_class_spec

_BASE_TIMESTAMP_US = 1_700_000_000_000_000
_DT_US = 500_000  # 2 Hz keyframes
_LIDAR_CALIB = PoseTransform(
    translation_xyz=(0.94, 0.0, 1.84),
    rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
)


@dataclass(frozen=True)
class _ActorGT:
    track_id: str
    class_name: str
    center_xyz: Vec3
    size_wlh: Vec3
    yaw_rad: float


def _ego_pose_fn(scene_idx: int, fidx: int) -> PoseTransform:
    t = fidx * 0.5
    if scene_idx == 0:
        # Straight approach into urban intersection
        return PoseTransform((4.0 + 4.2 * t, 0.0, 0.0), quat_from_yaw(0.0))
    if scene_idx == 1:
        # Cruising arterial road with gentle curve
        yaw = 0.03 * t
        return PoseTransform((6.5 * t, 0.4 * math.sin(0.2 * t), 0.0), quat_from_yaw(yaw))
    # Scene 2: Ego executes a 90-degree left turn in a parking lot
    frac = min(1.0, max(0.0, fidx / 11.0))
    theta = 0.5 * math.pi * frac
    radius = 14.0
    x = radius * math.sin(theta)
    y = radius * (1.0 - math.cos(theta))
    return PoseTransform((x, y, 0.0), quat_from_yaw(theta))


def _scene_actors(scene_idx: int, fidx: int) -> list[_ActorGT]:
    t = fidx * 0.5
    if scene_idx == 0:
        # sample-urban-intersection (20 frames)
        actors: list[_ActorGT] = []
        # 1. Straight-ahead car
        actors.append(
            _ActorGT(
                "car-lead-01",
                "car",
                (18.0 + 5.2 * t, -0.3, 0.86),
                get_class_spec("car").default_size_wlh,
                0.0,
            )
        )
        # 2. Left-turning car on circular arc (tests Hermite curve)
        arc_u = fidx / 19.0
        ang = 0.5 * math.pi * arc_u
        r_turn = 16.0
        turn_x = 30.0 + r_turn * math.sin(ang)
        turn_y = -6.0 + r_turn * (1.0 - math.cos(ang))
        actors.append(
            _ActorGT(
                "car-turn-02",
                "car",
                (turn_x, turn_y, 0.86),
                (1.90, 4.55, 1.70),
                ang,
            )
        )
        # 3 & 4. Two parked cars
        actors.append(
            _ActorGT(
                "car-parked-03",
                "car",
                (16.0, 7.2, 0.86),
                (1.88, 4.48, 1.65),
                0.02,
            )
        )
        actors.append(
            _ActorGT(
                "car-parked-04",
                "car",
                (26.5, -7.4, 0.86),
                (1.92, 4.60, 1.72),
                math.pi,
            )
        )
        # 5. Moving truck in oncoming lane
        actors.append(
            _ActorGT(
                "truck-01",
                "truck",
                (62.0 - 4.5 * t, 4.2, 1.48),
                get_class_spec("truck").default_size_wlh,
                math.pi,
            )
        )
        # 6. Crossing pedestrian
        actors.append(
            _ActorGT(
                "ped-cross-01",
                "pedestrian",
                (23.5, -6.5 + 1.35 * t, 0.88),
                get_class_spec("pedestrian").default_size_wlh,
                0.5 * math.pi,
            )
        )
        # 7. Bicycle along curb
        actors.append(
            _ActorGT(
                "bike-01",
                "bicycle",
                (12.0 + 3.2 * t, -5.2, 0.68),
                get_class_spec("bicycle").default_size_wlh,
                0.0,
            )
        )
        # 8 & 9. Static traffic cones
        actors.append(
            _ActorGT(
                "cone-01",
                "traffic_cone",
                (20.0, -4.6, 0.52),
                get_class_spec("traffic_cone").default_size_wlh,
                0.0,
            )
        )
        actors.append(
            _ActorGT(
                "cone-02",
                "traffic_cone",
                (21.8, -4.6, 0.52),
                get_class_spec("traffic_cone").default_size_wlh,
                0.0,
            )
        )
        return actors

    if scene_idx == 1:
        # sample-arterial-cruise (16 frames, no prelabels)
        actors = [
            _ActorGT(
                "car-lane1",
                "car",
                (14.0 + 7.0 * t, -0.2, 0.86),
                get_class_spec("car").default_size_wlh,
                0.03 * t,
            ),
            _ActorGT(
                "bus-lane2",
                "bus",
                (24.0 + 5.8 * t, 4.0, 1.68),
                get_class_spec("bus").default_size_wlh,
                0.02 * t,
            ),
            _ActorGT(
                "moto-lane1",
                "motorcycle",
                (8.0 + 8.5 * t, -2.6, 0.75),
                get_class_spec("motorcycle").default_size_wlh,
                0.0,
            ),
        ]
        # Car that exits scene after F10 (great for Truncate after demo)
        if fidx <= 10:
            actors.append(
                _ActorGT(
                    "car-exit-ramp",
                    "car",
                    (18.0 + 6.2 * t, -3.5 - 0.6 * t, 0.86),
                    (1.90, 4.50, 1.68),
                    -0.12,
                )
            )
        return actors

    # Scene 2: sample-parking-lot (12 frames, ego turns 90 deg past static cars/barriers)
    return [
        _ActorGT("car-slot-01", "car", (8.0, 5.5, 0.86), (1.90, 4.55, 1.70), 0.5 * math.pi),
        _ActorGT("car-slot-02", "car", (12.2, 5.5, 0.86), (1.90, 4.55, 1.70), 0.5 * math.pi),
        _ActorGT("car-slot-03", "car", (19.5, 12.0, 0.86), (1.92, 4.60, 1.72), 0.0),
        _ActorGT("barrier-01", "barrier", (18.2, 4.5, 0.50), get_class_spec("barrier").default_size_wlh, 0.4),
        _ActorGT("ped-lot-01", "pedestrian", (6.5 + 0.9 * t, 9.0, 0.88), get_class_spec("pedestrian").default_size_wlh, 0.0),
    ]


def _sample_box_points_global(actor: _ActorGT) -> list[Vec3]:
    """Generate realistic 3D surface points on the faces of a cuboid in Global coords."""
    cx, cy, cz = actor.center_xyz
    w, l, h = actor.size_wlh
    hw, hl, hh = 0.5 * w, 0.5 * l, 0.5 * h
    q = quat_from_yaw(actor.yaw_rad)
    local_pts: list[Vec3] = []

    # Sample side & front/back surfaces + roof edge points
    nx = 5 if l >= 3.0 else 3
    ny = 4 if w >= 1.5 else 2
    nz = 3
    for ix in range(nx):
        lx = -hl + (l * ix / max(1, nx - 1))
        for iz in range(nz):
            lz = -hh + 0.15 + ((h - 0.25) * iz / max(1, nz - 1))
            local_pts.append((lx, -hw, lz))
            local_pts.append((lx, hw, lz))
    for iy in range(ny):
        ly = -hw + (w * iy / max(1, ny - 1))
        for iz in range(nz):
            lz = -hh + 0.15 + ((h - 0.25) * iz / max(1, nz - 1))
            local_pts.append((-hl, ly, lz))
            local_pts.append((hl, ly, lz))
    # Roof perimeter
    for ix in range(nx):
        lx = -hl + (l * ix / max(1, nx - 1))
        local_pts.append((lx, -hw * 0.7, hh))
        local_pts.append((lx, hw * 0.7, hh))

    out: list[Vec3] = []
    for lp in local_pts:
        rx, ry, rz = quat_rotate_vec(q, lp)
        out.append((cx + rx, cy + ry, cz + rz))
    return out


def _generate_frame_pcd_lidar(
    ego_pose: PoseTransform,
    actors: list[_ActorGT],
    frame_idx: int,
) -> bytes:
    """Synthesize deterministic LIDAR_TOP points (x, y, z, intensity, ring) in sensor frame."""
    records: list[tuple[float, float, float, float, float]] = []

    # Ground rings around ego sensor (ground at z = -1.84 in LIDAR_TOP)
    for ring_idx, radius in enumerate((5.0, 9.0, 14.0, 20.0, 27.0, 35.0, 44.0)):
        n_az = 48 + ring_idx * 10
        for k in range(n_az):
            az = (2.0 * math.pi * k) / n_az + 0.01 * (frame_idx % 5)
            x = radius * math.cos(az)
            y = radius * math.sin(az)
            z = -1.84 + 0.02 * math.sin(3.0 * az)
            records.append((x, y, z, 18.0, float(ring_idx)))

    # Roadside curbs / walls in Global frame -> transformed to LIDAR_TOP
    env_global: list[Vec3] = []
    ex = ego_pose.translation_xyz[0]
    for gx_off in range(-28, 45, 2):
        gx = round(ex) + gx_off
        for gy in (-9.5, 9.5):
            env_global.append((float(gx), gy, 0.25))
            env_global.append((float(gx), gy, 0.90))
    env_lidar = points_global_to_lidar(env_global, _LIDAR_CALIB, ego_pose)
    for px, py, pz in env_lidar:
        if px * px + py * py <= 55.0 * 55.0:
            records.append((px, py, pz, 45.0, 12.0))

    # Object point returns
    obj_global: list[Vec3] = []
    for actor in actors:
        obj_global.extend(_sample_box_points_global(actor))
    obj_lidar = points_global_to_lidar(obj_global, _LIDAR_CALIB, ego_pose)
    for idx, (px, py, pz) in enumerate(obj_lidar):
        records.append((px, py, pz, 92.0, float(16 + (idx % 16))))

    buf = bytearray(len(records) * 20)
    offset = 0
    for rec in records:
        struct.pack_into("<5f", buf, offset, *rec)
        offset += 20
    return bytes(buf)


def _make_prelabel_entry(
    *,
    frame_index: int,
    sample_token: str,
    track_id: str,
    class_name: str,
    center_xyz: Vec3,
    size_wlh: Vec3,
    rotation_wxyz: QuatWXYZ,
    score: float,
) -> dict[str, Any]:
    return {
        "frame_index": frame_index,
        "sample_token": sample_token,
        "track_id": track_id,
        "class_name": class_name,
        "frame": "global",
        "center_xyz": [round(v, 4) for v in center_xyz],
        "size_wlh": [round(v, 4) for v in size_wlh],
        "rotation_wxyz": [round(v, 6) for v in rotation_wxyz],
        "score": round(score, 3),
        "attributes": {"occlusion": "none"},
    }


def generate_sample_dataset(out_dir: str | Path, *, force: bool = False) -> dict[str, Any]:
    """Generate a self-contained nuScenes v1.0-mini sample dataset + prelabels.json."""
    root = Path(out_dir)
    version = "v1.0-mini"
    table_dir = root / version
    lidar_dir = root / "samples" / "LIDAR_TOP"
    prelabels_path = root / "prelabels.json"

    if not force and (table_dir / "scene.json").is_file() and prelabels_path.is_file():
        scenes_existing = json.loads((table_dir / "scene.json").read_text(encoding="utf-8"))
        return {
            "dataroot": str(root),
            "version": version,
            "prelabels_path": str(prelabels_path),
            "scenes": [s["name"] for s in scenes_existing],
        }

    table_dir.mkdir(parents=True, exist_ok=True)
    lidar_dir.mkdir(parents=True, exist_ok=True)

    sensor_token = "sensor-lidar-top-sample"
    calib_token = "calib-lidar-top-sample"

    sensors_tbl = [{"token": sensor_token, "channel": "LIDAR_TOP", "modality": "lidar"}]
    calibs_tbl = [
        {
            "token": calib_token,
            "sensor_token": sensor_token,
            "translation": list(_LIDAR_CALIB.translation_xyz),
            "rotation": list(_LIDAR_CALIB.rotation_wxyz),
            "camera_intrinsic": [],
        }
    ]
    categories_tbl = [
        {"token": f"cat-{c.name}", "name": c.nuscenes_category, "description": c.label}
        for c in CLASSES
    ]
    cat_token_by_class = {c.name: f"cat-{c.name}" for c in CLASSES}

    scene_defs = [
        ("sample-scene-0001", "sample-urban-intersection", "Urban intersection with turning car, truck, crossing pedestrian, cones", 20),
        ("sample-scene-0002", "sample-arterial-cruise", "Arterial cruise with lane-changing vehicles (no pre-labels)", 16),
        ("sample-scene-0003", "sample-parking-lot", "Parking lot 90-deg ego turn proving global pose invariance", 12),
    ]

    scenes_tbl: list[dict[str, Any]] = []
    samples_tbl: list[dict[str, Any]] = []
    sample_data_tbl: list[dict[str, Any]] = []
    ego_poses_tbl: list[dict[str, Any]] = []
    instances_seen: dict[tuple[str, str], dict[str, Any]] = {}
    annotations_tbl: list[dict[str, Any]] = []
    prelabels_by_scene: dict[str, list[dict[str, Any]]] = {}

    for s_idx, (scene_token, scene_name, desc, n_frames) in enumerate(scene_defs):
        first_token = f"{scene_token}-f000"
        last_token = f"{scene_token}-f{n_frames - 1:03d}"
        scenes_tbl.append(
            {
                "token": scene_token,
                "name": scene_name,
                "description": desc,
                "nbr_samples": n_frames,
                "first_sample_token": first_token,
                "last_sample_token": last_token,
            }
        )

        if s_idx in (0, 2):
            prelabels_by_scene[scene_name] = []

        for fidx in range(n_frames):
            stoken = f"{scene_token}-f{fidx:03d}"
            prev_tok = f"{scene_token}-f{fidx - 1:03d}" if fidx > 0 else ""
            next_tok = f"{scene_token}-f{fidx + 1:03d}" if fidx + 1 < n_frames else ""
            ts_us = _BASE_TIMESTAMP_US + s_idx * 100_000_000 + fidx * _DT_US

            ego = _ego_pose_fn(s_idx, fidx)
            actors = _scene_actors(s_idx, fidx)

            samples_tbl.append(
                {
                    "token": stoken,
                    "timestamp": ts_us,
                    "scene_token": scene_token,
                    "prev": prev_tok,
                    "next": next_tok,
                }
            )
            ep_token = f"ep-{stoken}"
            ego_poses_tbl.append(
                {
                    "token": ep_token,
                    "timestamp": ts_us,
                    "translation": [round(v, 6) for v in ego.translation_xyz],
                    "rotation": [round(v, 8) for v in ego.rotation_wxyz],
                }
            )
            rel_pcd = f"samples/LIDAR_TOP/{scene_name}_f{fidx:03d}.pcd.bin"
            (root / rel_pcd).write_bytes(_generate_frame_pcd_lidar(ego, actors, fidx))

            sample_data_tbl.append(
                {
                    "token": f"sd-{stoken}",
                    "sample_token": stoken,
                    "ego_pose_token": ep_token,
                    "calibrated_sensor_token": calib_token,
                    "timestamp": ts_us,
                    "fileformat": "pcd",
                    "is_key_frame": True,
                    "filename": rel_pcd,
                }
            )

            for actor in actors:
                inst_key = (scene_token, actor.track_id)
                inst_token = f"{scene_token[:10]}-{actor.track_id}"
                if inst_key not in instances_seen:
                    instances_seen[inst_key] = {
                        "token": inst_token,
                        "category_token": cat_token_by_class[actor.class_name],
                        "nbr_annotations": 0,
                        "first_annotation_token": "",
                        "last_annotation_token": "",
                    }
                ann_token = f"ann-{stoken}-{actor.track_id}"
                inst_row = instances_seen[inst_key]
                inst_row["nbr_annotations"] += 1
                if not inst_row["first_annotation_token"]:
                    inst_row["first_annotation_token"] = ann_token
                inst_row["last_annotation_token"] = ann_token

                q_rot = quat_from_yaw(actor.yaw_rad)
                annotations_tbl.append(
                    {
                        "token": ann_token,
                        "sample_token": stoken,
                        "instance_token": inst_token,
                        "visibility_token": "4",
                        "attribute_tokens": [],
                        "translation": [round(v, 6) for v in actor.center_xyz],
                        "size": [round(v, 6) for v in actor.size_wlh],
                        "rotation": [round(v, 8) for v in q_rot],
                        "num_lidar_pts": 28,
                    }
                )

                # Deliberate detector imperfections in scene 0 prelabels
                if s_idx == 0:
                    if actor.track_id == "car-parked-04":
                        # Omitted by detector (labeler/QA must catch missing object)
                        continue
                    c_pre = actor.center_xyz
                    s_pre = actor.size_wlh
                    yaw_pre = actor.yaw_rad
                    score = 0.91 - 0.01 * (fidx % 4)
                    if actor.track_id == "car-lead-01" and fidx == 8:
                        # 180-deg heading flip -> Auto-QC yaw_jump
                        yaw_pre += math.pi
                        score = 0.62
                    if actor.track_id == "truck-01" and fidx == 12:
                        # Size drift -> Auto-QC size_drift
                        s_pre = (s_pre[0] + 0.65, s_pre[1] + 0.90, s_pre[2])
                        score = 0.68
                    if actor.track_id == "car-turn-02" and fidx % 3 == 1:
                        c_pre = (c_pre[0] + 0.25, c_pre[1] - 0.18, c_pre[2])
                    prelabels_by_scene[scene_name].append(
                        _make_prelabel_entry(
                            frame_index=fidx,
                            sample_token=stoken,
                            track_id=actor.track_id,
                            class_name=actor.class_name,
                            center_xyz=c_pre,
                            size_wlh=s_pre,
                            rotation_wxyz=quat_from_yaw(yaw_pre),
                            score=score,
                        )
                    )
                elif s_idx == 2:
                    prelabels_by_scene[scene_name].append(
                        _make_prelabel_entry(
                            frame_index=fidx,
                            sample_token=stoken,
                            track_id=actor.track_id,
                            class_name=actor.class_name,
                            center_xyz=actor.center_xyz,
                            size_wlh=actor.size_wlh,
                            rotation_wxyz=q_rot,
                            score=0.93,
                        )
                    )

            # Inject a 1-frame ghost false-positive in scene 0 at F6 (short_track + 0 lidar pts)
            if s_idx == 0 and fidx == 6:
                prelabels_by_scene[scene_name].append(
                    _make_prelabel_entry(
                        frame_index=6,
                        sample_token=stoken,
                        track_id="ghost-fp-99",
                        class_name="car",
                        center_xyz=(34.0, 12.5, 0.85),
                        size_wlh=(1.85, 4.30, 1.60),
                        rotation_wxyz=quat_from_yaw(0.2),
                        score=0.38,
                    )
                )

    tables: dict[str, Any] = {
        "scene.json": scenes_tbl,
        "sample.json": samples_tbl,
        "sample_data.json": sample_data_tbl,
        "ego_pose.json": ego_poses_tbl,
        "calibrated_sensor.json": calibs_tbl,
        "sensor.json": sensors_tbl,
        "category.json": categories_tbl,
        "instance.json": list(instances_seen.values()),
        "sample_annotation.json": annotations_tbl,
    }
    for fname, content in tables.items():
        (table_dir / fname).write_text(json.dumps(content, indent=2), encoding="utf-8")

    prelabels_path.write_text(
        json.dumps({"schema_version": "1.0", "scenes": prelabels_by_scene}, indent=2),
        encoding="utf-8",
    )

    return {
        "dataroot": str(root),
        "version": version,
        "prelabels_path": str(prelabels_path),
        "scenes": [s["name"] for s in scenes_tbl],
    }
