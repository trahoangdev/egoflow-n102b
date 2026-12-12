"""Read a user-selected G05 archive inside the browser worker, or for offline QA.

Only known byte-pinned sensor indexes / manifests are accepted. Never run
code, load a model or unpack arbitrary paths from a user-provided archive.
"""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

from n1_02b.config import load_config
from n1_02b.service import StudioService, ApiError
from n1_02b.store import StudioStore

if __package__:
    from .api.studio import DemoRequest
else:
    from studio_api import DemoRequest

BENCH = "N1-02B_benchmark/v1.0-mini/scenes/"
SCENES = {
    "scene-0553": "e6a1f73db7fe873d754a4f35bf7a5ffa286267fe0539118357044a92b0e9f1a7",
    "scene-0796": "7a70d205f452c2dd1ee920d3300c4ad9afe548ce1d45156b357ace6d88f10595",
    "scene-0916": "dd554c6001e5f4f81687d1138a8c589b4c139a219bb33ef51684d1ee5f08cb19",
    "scene-1077": "4cb32d68a0f31c3b19d5c984b4cae597bf097e53220eee5a6a15776616c904cd",
    "scene-1100": "a63270f4d5f847c52561ad593114e0f6c2ba886578258243d4296b292bef848a",
}
# Exact sensor-only manifests produced for participants by prepare_pilot.py.
BLIND_SCENES = {
    "scene-0553": "c35998923d37a1c6320f8f44aed547750473ba494ea9f8f674bc954866c81046",
    "scene-0796": "91c014b60e91c538cfa34b10628411efe6947b05963e8605f3bcb0c75e387652",
    "scene-0916": "2863e94e7263115f5778d399babf6e570cf63c3717c0c8206cd88456207523ee",
    "scene-1077": "f521b59e858f673a66e3f32e95e27fb0f51d6508673f6ee67d353058125b8071",
    "scene-1100": "e87a5fffd6a32fde63886150309c9b4894aff86fc836416ae9c5669130e5d292",
}
TEAM = "G05-EgoFlow-Research-Integrated/demo/"
RGB = "EgoFlow-G05-Dev-RGB/data/scene-0916/"
SOURCES = {
    "team": (TEAM + "demo_database/verified.sqlite3", TEAM + "sensors/",
             "5f86050fe56436f927ae2875816314cdeedb68be1cca5db249610b30b24bb41a"),
    "rgb": (RGB + "seed.sqlite3", RGB,
            "0865f8cb09c73916d418b281ff7cf75eedbdb0a5b56516543c9ee3225cd46bd6"),
}


def read_member(archive, key, limit):
    info = archive.getinfo(key)
    if not 0 < info.file_size <= limit:
        raise ValueError("Unexpected sensor file size")
    return archive.read(info)


class LocalDataset:
    def __init__(self, filename, workdir):
        self.root = Path(workdir)
        self.root.mkdir(exist_ok=True, parents=True)
        self.archive = ZipFile(filename)
        self.kind = next((k for k, spec in SOURCES.items() if spec[0] in self.archive.NameToInfo), None)
        config = load_config(db_path=self.root / "work.sqlite", data_root=self.root)
        self.studio = StudioService(StudioStore(config.db_path), config)
        self.cases = {}
        if not self.kind:
            self.kind = "benchmark"
            self.prefix = BENCH
            self._from_manifests()
            return
        index, self.prefix, expected = SOURCES[self.kind]
        raw = read_member(self.archive, index, 3_000_000)
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Different G05 sensor index")
        members = [(i.filename, i.CRC) for i in self.archive.infolist()
                   if i.filename.startswith(self.prefix + "samples/")]
        self.fingerprint = sha256(json.dumps(sorted(members)).encode()).hexdigest()[:16]
        seed = self.root / "index.sqlite"
        seed.write_bytes(raw)
        db = sqlite3.connect(seed.resolve().as_uri() + "?immutable=1&mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        try:
            self._import(db)
        finally:
            db.close()

    def _copy_sweep(self, filename):
        path = self.root / filename
        key = self.prefix + filename
        if path.exists() or key not in self.archive.NameToInfo:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        data = read_member(self.archive, key, 2_000_000)
        if len(data) % 20:
            raise ValueError("Malformed LiDAR sweep")
        path.write_bytes(data)

    def _from_manifests(self):
        # These are clean scenes. Do not open the evaluation or admin folders,
        # including labels, counts, instance tokens, or preselected windows.
        store = self.studio.store
        store.insert_batch(batch_id=self.kind, name="nuScenes · 5 cảnh",
                           source_type="nuscenes", source_path="local")
        digest = sha256()
        for name, expected in SCENES.items():
            raw = read_member(self.archive, BENCH + name + "/manifest.json", 1_000_000)
            if sha256(raw).hexdigest() not in (expected, BLIND_SCENES[name]):
                raise ValueError("Different benchmark sensor manifest")
            digest.update(raw)
            manifest = json.loads(raw)
            frames = []
            for n, row in enumerate(manifest["frames"]):
                sensors = row["sensors"]
                lidar = sensors.pop("LIDAR_TOP")
                if n != row["frame_index"] or row["timestamp_us"] != lidar["timestamp_us"]:
                    raise ValueError("Inconsistent scene")
                for sensor in [lidar,*sensors.values()]:
                    sensor["filename"] = name + "/" + sensor["filename"]
                    info = self.archive.NameToInfo.get(BENCH + sensor["filename"])
                    digest.update(str(info.CRC if info else "missing").encode()+b"|")
                    sensor.pop("source_path",None)
                self._copy_sweep(lidar["filename"])
                frames.append(dict(
                    sample_token=row["sample_token"], frame_index=n, timestamp_us=lidar["timestamp_us"],
                    lidar_filename=lidar["filename"], lidar_calib=lidar["calibrated_sensor"],
                    lidar_ego_pose=lidar["ego_pose"], cameras=sensors,
                ))
            store.insert_scene_with_frames(scene_token=name, name=name, batch_id=self.kind,
                dataroot=str(self.root), frames=frames, status="in_labeling",
                description="Cảnh trống · LiDAR và 6 camera")
            self.cases[name] = dict(name=name, frames=len(frames), anchors=[])
        self.fingerprint = digest.hexdigest()[:16]

    def _import(self, db):
        store = self.studio.store
        store.insert_batch(batch_id=self.kind, name="nuScenes · G05",
                           source_type="nuscenes", source_path="local")
        for scene in db.execute("SELECT scene_token, name FROM scenes ORDER BY name"):
            token, name = scene
            frames = []
            for row in db.execute("SELECT * FROM frames WHERE scene_token=? ORDER BY frame_index", (token,)):
                filename = row["lidar_filename"]
                self._copy_sweep(filename)
                frames.append(dict(
                    sample_token=row["sample_token"], frame_index=row["frame_index"],
                    timestamp_us=row["timestamp_us"], lidar_filename=filename,
                    lidar_calib=json.loads(row["lidar_calib_json"]),
                    lidar_ego_pose=json.loads(row["lidar_ego_pose_json"]),
                    cameras=json.loads(row["cameras_json"]),
                ))
            # Clean scenes contain no labels. Replay only explicitly provided
            # demonstration anchors in the other scenes. Never read hidden GT.
            seeded = token.startswith("research-")
            store.insert_scene_with_frames(scene_token=token, name=name, batch_id=self.kind,
                dataroot=str(self.root), frames=frames, status="in_labeling",
                description="Mốc mẫu từ nhãn tham chiếu · chỉ để minh họa" if seeded else "Cảnh trống · tự đặt mốc")
            keys = []
            if seeded:
                for row in db.execute("SELECT * FROM boxes WHERE scene_token=? AND source='keyframe' ORDER BY frame_index", (token,)):
                    b = StudioStore._row_to_box(row)
                    if frames[b.frame_index]["sample_token"] != b.sample_token:
                        raise ValueError("Anchor and sensor do not match")
                    keys.append(b.frame_index)
                    self.studio.upsert_box(token, dict(
                        frame_index=b.frame_index, frame="global", track_id=b.track_id,
                        nuscenes_category=b.nuscenes_category, size_wlh=b.size_wlh,
                        center_xyz=b.center_xyz, rotation_wxyz=b.rotation_wxyz,
                        actor="demo-reference", base_revision=len(keys), auto_extrapolate=True,
                        attributes={"demo_seed": True},
                    ))
                while store.pop_undo(token):
                    pass
            self.cases[token] = dict(name=name, frames=len(frames), anchors=keys)

    def dispatch(self, command):
        result = DemoRequest().dispatch(self.studio, command)
        if self.kind == "benchmark" and "point_support" in result and "scene" in result:
            # Keep a local copy of the first *proposed* geometry in a timed trial.
            # Final corrected boxes alone would bias the QC confusion matrix.
            token = result["scene"]["scene_token"]
            boxes = {(b.track_id,b.frame_index):b for b in self.studio.store.list_boxes(token)}
            for tid, rows in result["point_support"].items():
                for row in rows:
                    if row["source"] in ("interpolated","propagated"):
                        b = boxes[tid, row["frame"]]
                        row["proposal"] = dict(center_xyz=b.center_xyz, rotation_wxyz=b.rotation_wxyz,
                                               size_wlh=b.size_wlh, sample_token=b.sample_token)
        if "frame" in result and "points_xyz" in result:
            result["frame"]["local"] = True
        return result

    def request(self, text):
        try:
            result = self.dispatch(json.loads(text))
            return json.dumps([200, result], ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except ApiError as exc:
            return json.dumps([exc.status_code, exc.to_payload()])

    def lidar(self, scene, index):
        frame = self.studio.store.get_frame(scene, index)
        path = self.root / frame.lidar_filename
        return path.read_bytes() if path.is_file() else None

    def image(self, scene, index, channel):
        frame = self.studio.store.get_frame(scene, index)
        try:
            filename = frame.cameras[channel]["filename"]
            return read_member(self.archive, self.prefix + filename, 4_000_000)
        except (KeyError, ValueError, OSError):
            return None

    def close(self):
        self.studio.close()
        self.archive.close()
