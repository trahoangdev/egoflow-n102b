"""Pure-stdlib ThreadingHTTPServer REST API and static asset server."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from n1_02b.config import AppConfig, load_config
from n1_02b.service import (
    ApiError,
    BadRequestError,
    ForbiddenError,
    NotFoundError,
    StudioService,
)
from n1_02b.store import StudioStore

MAX_JSON_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_WEB_DIR = Path(__file__).resolve().parent / "web"

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
    ".ico": "image/x-icon",
}


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed")


def _split_safe_segments(raw_path: str) -> list[str]:
    decoded = unquote(raw_path)
    if "\x00" in raw_path or "\x00" in decoded or "\\" in raw_path or "\\" in decoded:
        raise ForbiddenError("forbidden_path", "Invalid characters in path")
    for cand in (raw_path, decoded):
        segs = [s for s in cand.split("/") if s != ""]
        if any(s in (".", "..") for s in segs):
            raise ForbiddenError("path_traversal", "Path traversal is not allowed")
    return [s for s in decoded.split("/") if s != ""]


def _resolve_static_file(web_dir: Path, raw_path: str) -> Path | None:
    segments = _split_safe_segments(raw_path)
    root = web_dir.resolve()
    if not segments:
        target = (root / "index.html").resolve()
        if not target.is_relative_to(root):
            raise ForbiddenError("path_traversal", "Resolved path escapes static root")
        return target if target.is_file() else None
    target = root.joinpath(*segments).resolve()
    if not target.is_relative_to(root):
        raise ForbiddenError("path_traversal", "Resolved path escapes static root")
    if target.is_file():
        return target
    if target.is_dir():
        idx = (target / "index.html").resolve()
        if idx.is_relative_to(root) and idx.is_file():
            return idx
    return None


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _MIME_TYPES:
        return _MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _parse_int_segment(raw: str, name: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise BadRequestError(f"invalid_{name}", f"Expected integer for {name}, got {raw!r}") from exc


def _parse_opt_int(qs: dict[str, list[str]], name: str) -> int | None:
    if name not in qs:
        return None
    vals = qs[name]
    if len(vals) != 1 or not vals[0].strip():
        raise BadRequestError(f"invalid_{name}", f"{name} must be a single integer")
    try:
        return int(vals[0].strip())
    except ValueError as exc:
        raise BadRequestError(f"invalid_{name}", f"Invalid {name}: {vals[0]!r}") from exc


def _parse_opt_bool(qs: dict[str, list[str]], name: str, *, default: bool = False) -> bool:
    if name not in qs:
        return default
    vals = qs[name]
    if len(vals) != 1:
        raise BadRequestError(f"invalid_{name}", f"{name} must be a boolean")
    raw = vals[0].strip().lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    raise BadRequestError(f"invalid_{name}", f"Invalid boolean for {name}: {vals[0]!r}")


def _parse_opt_str(qs: dict[str, list[str]], name: str) -> str | None:
    if name not in qs:
        return None
    vals = qs[name]
    if len(vals) != 1:
        raise BadRequestError(f"invalid_{name}", f"{name} must be a single string")
    val = vals[0].strip()
    return val if val else None


class StudioHttpServer(ThreadingHTTPServer):
    """Threading HTTP server hosting the Studio REST API and static frontend."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: StudioService,
        web_dir: Path,
        *,
        quiet: bool = False,
    ) -> None:
        self.service = service
        self.web_dir = Path(web_dir)
        self.quiet = quiet
        super().__init__(server_address, StudioRequestHandler)

    def server_close(self) -> None:
        try:
            self.service.close()
        finally:
            super().server_close()


class StudioRequestHandler(BaseHTTPRequestHandler):
    """HTTP request dispatcher for /api/* and static frontend files."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        server: StudioHttpServer = self.server  # type: ignore[assignment]
        if server.quiet:
            return
        if server.service.config.log_format == "json":
            msg = format % args if args else format
            print(
                json.dumps(
                    {"client": self.address_string(), "message": msg},
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return
        super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        *,
        cache_control: str = "no-store",
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw, cache_control="no-store")

    def _send_error_json(self, exc: ApiError) -> None:
        self._send_json(exc.status_code, exc.to_payload())

    def _read_json_body(self, *, optional: bool = False) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            if optional:
                return {}
            raise BadRequestError("missing_content_length", "Content-Length header is required")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise BadRequestError("invalid_content_length", f"Invalid Content-Length: {raw_len!r}") from exc
        if length < 0:
            raise BadRequestError("invalid_content_length", f"Negative Content-Length: {length}")
        if length == 0:
            return {}
        if length > MAX_JSON_BODY_BYTES:
            raise BadRequestError("payload_too_large", f"Body exceeds {MAX_JSON_BODY_BYTES} bytes")

        body_bytes = self.rfile.read(length)
        if len(body_bytes) != length:
            raise BadRequestError("incomplete_body", "Truncated request body")
        try:
            data = json.loads(body_bytes.decode("utf-8"), parse_constant=_reject_nonfinite)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise BadRequestError("malformed_json", f"Invalid JSON body: {exc}") from exc
        if not isinstance(data, dict):
            raise BadRequestError("invalid_json_object", "JSON body must be an object")
        return data

    def _inject_actor_headers(self, payload: dict[str, Any]) -> dict[str, Any]:
        out = dict(payload)
        if not out.get("actor") and self.headers.get("X-Actor"):
            out["actor"] = self.headers.get("X-Actor", "").strip()
        if not out.get("role") and self.headers.get("X-Role"):
            out["role"] = self.headers.get("X-Role", "").strip().lower()
        return out

    def _handle_exception(self, exc: Exception) -> None:
        if isinstance(exc, ApiError):
            self._send_error_json(exc)
            return
        self._send_json(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            {"error": "internal_server_error", "message": str(exc)},
        )

    def do_GET(self) -> None:  # noqa: N802
        server: StudioHttpServer = self.server  # type: ignore[assignment]
        parsed = urlsplit(self.path)
        raw_path = parsed.path
        try:
            if raw_path == "/api" or raw_path.startswith("/api/"):
                self._dispatch_api_get(server.service, raw_path, parsed.query)
                return
            target = _resolve_static_file(server.web_dir, raw_path)
            if target is None:
                raise NotFoundError("not_found", f"Asset not found: {raw_path}")
            is_vendored = "/vendor/" in raw_path or "/assets/fonts/" in raw_path
            cache = "public, max-age=86400" if is_vendored else "no-cache"
            self._send_bytes(HTTPStatus.OK, _guess_mime(target), target.read_bytes(), cache_control=cache)
        except Exception as exc:
            self._handle_exception(exc)

    def do_POST(self) -> None:  # noqa: N802
        server: StudioHttpServer = self.server  # type: ignore[assignment]
        parsed = urlsplit(self.path)
        try:
            self._dispatch_api_post(server.service, parsed.path)
        except Exception as exc:
            self._handle_exception(exc)

    def do_PATCH(self) -> None:  # noqa: N802
        server: StudioHttpServer = self.server  # type: ignore[assignment]
        parsed = urlsplit(self.path)
        try:
            self._dispatch_api_patch(server.service, parsed.path)
        except Exception as exc:
            self._handle_exception(exc)

    def do_DELETE(self) -> None:  # noqa: N802
        server: StudioHttpServer = self.server  # type: ignore[assignment]
        parsed = urlsplit(self.path)
        try:
            self._dispatch_api_delete(server.service, parsed.path, parsed.query)
        except Exception as exc:
            self._handle_exception(exc)

    def _dispatch_api_get(self, svc: StudioService, raw_path: str, query_str: str) -> None:
        segs = _split_safe_segments(raw_path)
        qs = parse_qs(query_str, keep_blank_values=True)

        if segs == ["api", "health"]:
            self._send_json(HTTPStatus.OK, svc.health())
            return
        if segs == ["api", "taxonomy"]:
            self._send_json(HTTPStatus.OK, svc.get_taxonomy())
            return
        if segs == ["api", "batches"]:
            self._send_json(HTTPStatus.OK, svc.list_batches())
            return
        if segs == ["api", "scenes"]:
            self._send_json(
                HTTPStatus.OK,
                svc.list_scenes(
                    status=_parse_opt_str(qs, "status"),
                    batch_id=_parse_opt_str(qs, "batch_id"),
                    assignee=_parse_opt_str(qs, "assignee"),
                    query=_parse_opt_str(qs, "q"),
                ),
            )
            return

        if len(segs) >= 3 and segs[:2] == ["api", "scenes"]:
            token = segs[2]
            if len(segs) == 3:
                self._send_json(HTTPStatus.OK, svc.get_scene(token))
                return
            sub = segs[3]
            if len(segs) == 4 and sub == "qc":
                check_pts = _parse_opt_bool(qs, "check_points", default=False)
                self._send_json(HTTPStatus.OK, svc.run_qc(token, check_points=check_pts))
                return
            if len(segs) == 4 and sub == "segments":
                self._send_json(HTTPStatus.OK, svc.get_scene_segments(token))
                return
            if len(segs) == 4 and sub == "issues":
                self._send_json(HTTPStatus.OK, svc.list_issues(token, status=_parse_opt_str(qs, "status")))
                return
            if len(segs) == 4 and sub == "events":
                limit = _parse_opt_int(qs, "limit") or 100
                self._send_json(HTTPStatus.OK, svc.list_events(token, limit=limit))
                return
            if len(segs) == 4 and sub == "export":
                fmt = _parse_opt_str(qs, "format") or "standard"
                payload, sha = svc.export_scene(token, fmt=fmt)
                self._send_json(HTTPStatus.OK, {"format": fmt, "sha256": sha, "payload": payload})
                return
            if sub == "frames" and len(segs) >= 5:
                fidx = _parse_int_segment(segs[4], "frame_index")
                if len(segs) == 5:
                    stride = _parse_opt_int(qs, "stride")
                    include_pts = _parse_opt_bool(qs, "include_points", default=True)
                    self._send_json(
                        HTTPStatus.OK,
                        svc.get_frame(token, fidx, stride=stride, include_points=include_pts),
                    )
                    return
                if len(segs) == 6 and segs[5] == "points3d":
                    stride = _parse_opt_int(qs, "stride")
                    max_pts = _parse_opt_int(qs, "max_points")
                    self._send_json(
                        HTTPStatus.OK,
                        svc.get_frame_points3d(token, fidx, stride=stride, max_points=max_pts),
                    )
                    return
                if len(segs) == 7 and segs[5] == "camera":
                    body, ctype = svc.get_frame_camera_image(token, fidx, segs[6])
                    self._send_bytes(HTTPStatus.OK, ctype, body, cache_control="public, max-age=3600")
                    return

        raise NotFoundError("not_found", f"Unknown GET route: {raw_path}")

    def _dispatch_api_post(self, svc: StudioService, raw_path: str) -> None:
        segs = _split_safe_segments(raw_path)

        if segs == ["api", "ingest", "sample"]:
            body = self._read_json_body(optional=True)
            res = svc.ingest_sample(force=bool(body.get("force", False)))
            self._send_json(HTTPStatus.OK, res)
            return

        if segs == ["api", "ingest", "nuscenes"]:
            body = self._read_json_body()
            dataroot = body.get("dataroot")
            if not dataroot:
                raise BadRequestError("missing_dataroot", "dataroot is required")
            res = svc.ingest_nuscenes(
                dataroot,
                version=str(body.get("version") or "v1.0-mini"),
                batch_name=body.get("batch_name"),
                scene_names=body.get("scene_names"),
            )
            self._send_json(HTTPStatus.OK, res)
            return

        if segs == ["api", "prelabels"]:
            body = self._inject_actor_headers(self._read_json_body())
            self._send_json(HTTPStatus.OK, svc.import_prelabels(None, body))
            return

        if segs == ["api", "detections"]:
            body = self._inject_actor_headers(self._read_json_body())
            self._send_json(HTTPStatus.OK, svc.import_detections(None, body))
            return

        if segs == ["api", "reimport"]:
            body = self._inject_actor_headers(self._read_json_body())
            self._send_json(HTTPStatus.OK, svc.reimport_export(None, body))
            return

        if len(segs) >= 4 and segs[:2] == ["api", "scenes"]:
            token = segs[2]
            if segs[3:] == ["workflow"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.transition_workflow(token, body))
                return
            if segs[3:] == ["prelabels"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.import_prelabels(token, body))
                return
            if segs[3:] == ["detections"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.import_detections(token, body))
                return
            if segs[3:] == ["reimport"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.reimport_export(token, body))
                return
            if segs[3:] == ["segments", "batch-review"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.batch_review_segments(token, body))
                return
            if segs[3:] == ["boxes"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.upsert_box(token, body))
                return
            if segs[3:] == ["tracks", "op"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.apply_track_op(token, body))
                return
            if segs[3:] == ["qc", "review"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.review_warning(token, body))
                return
            if segs[3:] == ["undo"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.undo(token, body))
                return
            if segs[3:] == ["issues"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.create_issue(token, body))
                return
            if segs[3:] == ["release"]:
                body = self._inject_actor_headers(self._read_json_body())
                self._send_json(HTTPStatus.OK, svc.release_scene(token, body))
                return

        raise NotFoundError("not_found", f"Unknown POST route: {raw_path}")

    def _dispatch_api_patch(self, svc: StudioService, raw_path: str) -> None:
        segs = _split_safe_segments(raw_path)
        if len(segs) == 3 and segs[:2] == ["api", "scenes"]:
            body = self._inject_actor_headers(self._read_json_body())
            self._send_json(HTTPStatus.OK, svc.update_scene_settings(segs[2], body))
            return
        if len(segs) == 5 and segs[:2] == ["api", "scenes"] and segs[3] == "issues":
            issue_id = _parse_int_segment(segs[4], "issue_id")
            body = self._inject_actor_headers(self._read_json_body())
            self._send_json(HTTPStatus.OK, svc.update_issue(segs[2], issue_id, body))
            return
        raise NotFoundError("not_found", f"Unknown PATCH route: {raw_path}")

    def _dispatch_api_delete(self, svc: StudioService, raw_path: str, query_str: str) -> None:
        segs = _split_safe_segments(raw_path)
        qs = parse_qs(query_str, keep_blank_values=True)
        body = self._inject_actor_headers(self._read_json_body(optional=True))

        if len(segs) == 6 and segs[:2] == ["api", "scenes"] and segs[3] == "boxes":
            token = segs[2]
            fidx = _parse_int_segment(segs[4], "frame_index")
            track_id = segs[5]
            base_rev = body.get("base_revision")
            if base_rev is None:
                base_rev = _parse_opt_int(qs, "base_revision")
            actor = body.get("actor") or _parse_opt_str(qs, "actor") or "labeler"
            role = body.get("role") or _parse_opt_str(qs, "role") or "labeler"
            res = svc.delete_box(
                token,
                fidx,
                track_id,
                base_revision=base_rev,
                actor=actor,
                role=role,
            )
            self._send_json(HTTPStatus.OK, res)
            return

        raise NotFoundError("not_found", f"Unknown DELETE route: {raw_path}")


def create_server(
    config: AppConfig | None = None,
    *,
    web_dir: str | Path | None = None,
    quiet: bool = False,
) -> StudioHttpServer:
    """Create a configured StudioHttpServer backed by SQLite WAL."""
    cfg = config or load_config()
    store = StudioStore(cfg.db_path)
    service = StudioService(store, cfg)
    resolved_web = Path(web_dir) if web_dir is not None else DEFAULT_WEB_DIR
    try:
        return StudioHttpServer((cfg.host, cfg.port), service=service, web_dir=resolved_web, quiet=quiet)
    except BaseException:
        service.close()
        raise
