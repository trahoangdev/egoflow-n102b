"""Launch the exact static build on a loopback-only ephemeral port, then run Chrome tests.

Usage: python test_preview.py ../build [TEAM.zip] [RGB.zip]
"""
import os
from pathlib import Path
import subprocess
import sys
import threading
from preview import make_server, serve, PreviewServer, PreviewHandler


def check(cmd):
    print("Test",cmd[0],flush=True)
    subprocess.run([sys.executable,"-u","-B",*cmd,base],check=True)


if __name__ == "__main__":
    assert (Path(sys.argv[1])/"public"/"studio.html").is_file()
    with make_server("127.0.0.1",0,serve,server_class=PreviewServer,handler_class=PreviewHandler) as httpd:
        base="http://127.0.0.1:"+str(httpd.server_port)
        thread=threading.Thread(target=httpd.serve_forever,daemon=True)
        thread.start()
        try:
            only=os.getenv("EGO_ONLY","all")
            if only in ("all","dashboard"):
                check(["test_dashboard.py"])
            if only in ("all","turn"):
                check(["test_browser.py"])
            if only in ("all","journey","practice","multi"):
                check(["test_journey.py"])
            for path in sys.argv[2:]:
                check(["test_archive_browser.py",path])
        finally:
            httpd.shutdown()
            thread.join()
