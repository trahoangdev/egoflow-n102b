"""Optional Chrome test with the team's own ZIP. No uploads or external requests."""
from browser_checks import camera_edit, camera_ready, trial_start, trial_file
from pathlib import Path
import json
import os
import sys
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright, expect

base = sys.argv[2] if len(sys.argv)>2 else "http://127.0.0.1:8176"
path = Path(sys.argv[1])
evidence = Path(os.getenv("EGO_EVIDENCE","artifacts"))
evidence.mkdir(exist_ok=True)
url = base + "/studio.html?source=local#/"
errors, attempts = [], []


def verify_request(route):
    r = route.request
    parsed = urlparse(r.url)
    if (parsed.scheme in ("http","https") and
        (parsed.netloc != urlparse(base).netloc or r.method != "GET" or parsed.path.startswith("/api/"))):
        attempts.append((r.method,parsed.path))
        route.abort()
    else:
        route.continue_()


def wait_camera(page):
    page.wait_for_function("""() => {
      const tiles = [...document.querySelectorAll('#rgb-grid > div')];
      return tiles.length === 6 && tiles.every(t => t.cameraImage?.naturalWidth===1600 &&
         t.cameraModel && t.querySelector('canvas').width === 1600 && t.textContent.includes('Δ'));
    }""")


def inspect(page):
    page.goto(url,wait_until="networkidle")
    page.screenshot(path=evidence/"open.png")
    page.locator("#local-zip").set_input_files(path)
    page.locator("#turn-demo").wait_for()
    print("Loaded", page.locator("#queue-title").inner_text())
    bench="203" in page.locator("#queue-title").inner_text()
    page.screenshot(path=evidence/("benchmark.png" if bench else "queue.png"))
    page.locator("#turn-demo").click()
    wait_camera(page)
    team = page.url.endswith("/research-03")
    if team:
        page.wait_for_function("() => document.querySelector('#rgb-grid').dataset.frameKey.includes('/15/')")
        wait_camera(page)
        page.wait_for_function("() => document.querySelector('#lidar-rgb-status').dataset.cameraCount==='6'")
    print("Camera", page.locator("#lidar-rgb-status").inner_text(),page.locator("#timeline-frame-label").inner_text())
    page.screenshot(path=evidence/("real.png" if team else "benchmark-scene.png" if bench else "rgb0916.png"))
    if not team:
        camera_ready(page,0,1600)
        expect(page.locator("#track-list .track-item")).to_have_count(0)
        if bench:
            page.locator("#trial-open").click()
            expect(page.locator("#trial-order")).to_be_enabled()
            page.locator("#trial-order").select_option("EF_first")
            page.locator("#trial-start").click()
            expect(page.locator("#trial-open")).to_have_attribute("data-active","true")
            page.locator("#timeline-strip .frame-cell").last.click()
            camera_ready(page,40,1600)
            page.locator("#trial-open").click()
            page.locator("#trial-stop").click()
            with page.expect_download() as log:
                page.locator("#trial-file").click()
            trial=json.loads(log.value.path().read_text())
            assert not trial["practice"] and trial["order"]=="EF_first"
            assert trial["summary"]["frame_changes"]==1 and trial["summary"]["keyframes_at_end"]==0
            page.locator("#trial-dialog [data-close-dialog]").click()
            for token,last in [("scene-0796",39),("scene-0916",40),("scene-1077",40),("scene-1100",39)]:
                page.goto(url+"scenes/"+token)
                expect(page.locator("#studio-scene-name")).to_have_text(token)
                camera_ready(page,0,1600)
                expect(page.locator("#track-list .track-item")).to_have_count(0)
                page.locator("#timeline-strip .frame-cell").last.click()
                camera_ready(page,last,1600)
                print(token,"first / last frames loaded, no labels")
        assert not attempts and not errors
        return
    print("Overlay",page.locator("#rgb-grid canvas").evaluate_all("(cs) => cs.map(c=>c.hits?.length)"))
    trial_start(page)
    camera_edit(page,15,1600,"nuscenes")
    page.locator("#track-lifetime button").filter(has_text="F8").first.click()
    camera_ready(page,8,1600)
    page.locator("#tab-qa").click()
    page.screenshot(path=evidence/"qc.png")
    row=page.locator("#notice-list .notice[data-frame='15']")
    expect(row).to_have_count(1)
    row.locator(".notice-jump").click()
    camera_ready(page,15,1600)
    expect(page.locator("#track-lifetime strong")).to_contain_text(row.get_attribute("data-track"))
    row.locator("[data-decision=acknowledged]").click()
    expect(row).to_have_attribute("data-state","acknowledged")
    print("Ack",page.locator("#notice-head").inner_text())
    assert page.locator("#point-rows button").count()==14
    row.locator("[data-decision=resolved]").click()
    expect(row).to_have_count(0)
    page.locator("#notice-all").check()
    expect(row).to_have_attribute("data-state","resolved")
    camera_ready(page,15,1600)
    trial=trial_file(page)
    assert trial["summary"]["qc_decisions"]==2 and trial["summary"]["keyframe_saves"]==0
    assert any(e["type"]=="qc_jump" and e["frame"]==15 for e in trial["events"])
    page.reload(wait_until="networkidle")
    page.locator("#local-zip").set_input_files(path)
    wait_camera(page)
    expect(page.locator("#timeline-frame-label")).to_contain_text("F15 ")
    page.locator("#tab-qa").click()
    page.locator("#notice-all").check()
    expect(row).to_have_attribute("data-state","resolved")
    page.get_by_role("button",name="Xuất nhãn",exact=True).click()
    loc = page.locator("#btn-export-download")
    expect(loc).to_be_enabled()
    with page.expect_download() as download:
        loc.click()
    out = json.loads(download.value.path().read_text())
    assert out["point_history"][-1]["state"] == "resolved"
    assert [b["frame_index"] for f in out["frames"] for b in f["boxes"] if b["source"]=="keyframe"] == [8,23]
    assert not out["release_ready"]
    page.screenshot(path=evidence/"export.png")
    print("TR-09 CAM-05", page.locator("#coverage").inner_text()[:260])
    assert not attempts, attempts
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as p:
        browser=p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"),headless=True,args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":900},service_workers="block")
        page.set_default_timeout(25000)
        expect.set_options(timeout=18000)
        page.context.route("**/*",verify_request)
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on("console",lambda m:print(m.type,m.text[:380]) if m.type=="error" else None)
        try:
            inspect(page)
        finally:
            print("Errors",errors,"unapproved network attempts",attempts)
            page.screenshot(path=evidence/"last.png")
            browser.close()
