import json
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from n1_02b.config import load_config
from n1_02b.server import StudioRequestHandler
from n1_02b.service import ApiError, StudioService
from n1_02b.store import StudioStore
from n1_02b.simulation import attach_rig


MAX_BYTES = 65536
MAX_EDITS = 48


class DemoRequest:
    actor = "demo"
    role = "labeler"
    def _inject_actor_headers(self, payload):
        return dict(payload, actor=self.actor, role=self.role)

    def _read_json_body(self, *, optional=False):
        return self.body

    def _send_json(self, status, payload):
        if isinstance(payload,dict) and "points_xyz" in payload and "frame" in payload:
            attach_rig(payload["frame"])
        self.result = payload

    def dispatch(self, studio, command):
        method, url, self.body = command
        parsed = urlsplit(url)
        route = parsed.path
        if not isinstance(self.body, dict) or not route.startswith("/api/"):
            raise ValueError()
        if method == "GET":
            StudioRequestHandler._dispatch_api_get(self, studio, route, parsed.query)
        elif method == "POST" and route.startswith("/api/scenes/") and route.endswith(
            ("/workflow", "/boxes", "/tracks/op", "/undo", "/issues", "/segments/batch-review", "/qc/review")
        ):
            StudioRequestHandler._dispatch_api_post(self, studio, route)
        elif method == "PATCH":
            StudioRequestHandler._dispatch_api_patch(self, studio, route)
        elif method == "DELETE":
            StudioRequestHandler._dispatch_api_delete(self, studio, route, parsed.query)
        else:
            raise ApiError(403, "demo_only", "Chỉ hỗ trợ gán nhãn trên dữ liệu mẫu.")
        return self.result


@lru_cache(maxsize=1)
def sample_seed():
    directory = tempfile.TemporaryDirectory()
    root = Path(directory.name)
    config = load_config(db_path=root / "sample.sqlite", sample_dir=root / "sample")
    studio = StudioService(StudioStore(config.db_path), config)
    try:
        studio.ingest_sample()
    finally:
        studio.close()
    return directory, config.db_path.read_bytes()


def run(payload):
    history = payload["history"]
    command = payload["command"]
    if not isinstance(history, list) or len(history) > MAX_EDITS:
        raise ValueError()
    if len(history) == MAX_EDITS and command[0] != "GET":
        raise ApiError(409, "demo_limit", "Đã đủ 48 thao tác. Hãy xuất nháp và mở tab mới.")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        sensors, database = sample_seed()
        config = load_config(db_path=root / "demo.sqlite", sample_dir=Path(sensors.name) / "sample")
        config.db_path.write_bytes(database)
        studio = StudioService(StudioStore(config.db_path), config)
        try:
            for prior in history:
                if prior[0] == "GET":
                    raise ValueError()
                DemoRequest().dispatch(studio, prior)
            return DemoRequest().dispatch(studio, command)
        finally:
            studio.close()


def app(environ, start_response):
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
        if environ["REQUEST_METHOD"] != "POST" or not 0 < length <= MAX_BYTES:
            raise ValueError()
        payload = json.loads(environ["wsgi.input"].read(length))
        result = run(payload)
        body = json.dumps(result, allow_nan=False, ensure_ascii=False).encode()
        status = "200 OK"
    except ApiError as error:
        status = f"{error.status_code} Request Error"
        body = json.dumps(error.to_payload()).encode()
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        status = "400 Bad Request"
        body = b'{"error":"invalid_demo_request"}'
    start_response(status, [("Content-Type", "application/json; charset=utf-8"),
                            ("Cache-Control", "private, no-store"), ("Content-Length", str(len(body)))])
    return [body]
