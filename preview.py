"""Serve the exact generated Vercel layout on loopback, without credentials."""
from pathlib import Path
import sys
from wsgiref.simple_server import make_server
from wsgiref.util import FileWrapper
import mimetypes

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from api.studio import app


def serve(env, start):
    if env["PATH_INFO"] == "/api/studio":
        return app(env, start)
    public = root / "public"
    file = (public / (env["PATH_INFO"].lstrip("/") or "index.html")).resolve()
    if not file.is_relative_to(public) or not file.is_file():
        start("404 Not Found", [])
        return [b"missing"]
    start("200 OK", [("Content-Type", mimetypes.guess_type(file.name)[0] or "application/octet-stream")])
    return FileWrapper(file.open("rb"))


if __name__ == "__main__":
    make_server("127.0.0.1", 8176, serve).serve_forever()
