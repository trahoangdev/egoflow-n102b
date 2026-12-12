"""Serve the exact generated Vercel layout on loopback, without credentials."""
from pathlib import Path
import errno
import sys
import webbrowser
from wsgiref.simple_server import make_server, WSGIServer, WSGIRequestHandler
from socketserver import ThreadingMixIn


class PreviewServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True
    request_queue_size = 64


class PreviewHandler(WSGIRequestHandler):
    def log_request(self, code="-", size="-"):
        if str(code).startswith(("4", "5")):
            super().log_request(code, size)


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


def listen(port):
    return make_server("127.0.0.1",port,serve,server_class=PreviewServer,handler_class=PreviewHandler)


if __name__ == "__main__":
    # Preserve the localStorage origin across launches when possible.
    # Never stop or reuse an existing server listening on the chosen port.
    port = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 8176
    try:
        httpd = listen(port)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE or "--open-browser" not in sys.argv:
            raise
        httpd = listen(0)
        print(f"Cổng {port} đã có người dùng. Cổng tạm có bộ nhớ riêng.")
    with httpd:
        url = "http://127.0.0.1:" + str(httpd.server_port) + "/"
        guided = url + "studio.html?example=practice#/scenes/sample-scene-0002"
        print(f"EgoFlow · {url}\nThực hành · {guided}\nMở ZIP · {url}studio.html?source=local#/\n"
              "Giữ cửa sổ này khi trình diễn. Nhấn Ctrl+C để dừng.", flush=True)
        if "--open-browser" in sys.argv:
            webbrowser.open(guided, new=2)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
