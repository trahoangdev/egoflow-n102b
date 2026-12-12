"""Optional regeneration of the *synthetic* camera fixture. No real data input.

python render_simulation.py [--preview]    requires Playwright with Chromium
"""
import base64
from dataclasses import asdict
import os
from pathlib import Path
import sys
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright
from n1_02b.sample_data import _scene_actors
from n1_02b.simulation import rig, LENGTHS

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "n1_02b/web"


def handle(route):
    path = urlparse(route.request.url).path
    if path == "/":
        route.fulfill(body="<html><body></body></html>",content_type="text/html")
    elif path == "/simulation.js":
        route.fulfill(path=ROOT/"hosting/simulation.js",content_type="text/javascript")
    elif path in {"/three.module.js", "/three.core.js"}:
        route.fulfill(path=WEB/"vendor/three"/path[1:],content_type="text/javascript")
    else:
        route.abort()


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"), headless=True,
                                    args=["--enable-unsafe-swiftshader"])
        try:
            page = browser.new_page()
            page.on("console",lambda m:print(m.text[:500]) if m.type=="error" else None)
            page.route("**/*",handle)
            page.goto("http://localhost/")
            page.evaluate("async () => window.draw = (await import('/simulation.js')).render")
            previews = "--preview" in sys.argv
            target = ROOT/"artifacts" if previews else WEB/"simulation"
            target.mkdir(exist_ok=True)
            for scene, count in enumerate(LENGTHS):
                for i in ([9] if previews else range(count)):
                    models = rig(scene,i)
                    actors = [asdict(a) for a in _scene_actors(scene,i)]
                    names, blobs = list(models), page.evaluate(
                        "(args) => draw(...args)", [scene,i,actors,models,previews])
                    assert len(blobs) == len(names) == 6
                    for ch, url in zip(names,blobs):
                        name = Path(models[ch]["image_url"]).name
                        assert url.startswith("data:image/webp;base64,")
                        (target/name).write_bytes(base64.b64decode(url.split(",")[1]))
                    print(f"{scene+1} · F{i} · 6 simulated views",flush=True)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
