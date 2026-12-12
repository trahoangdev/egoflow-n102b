import os
from browser_checks import camera_edit, camera_ready, trial_start, trial_file
from pathlib import Path

evidence=Path(os.getenv("EGO_EVIDENCE","artifacts"))
evidence.mkdir(exist_ok=True)
import sys
from playwright.sync_api import sync_playwright

base = sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:8176"
with sync_playwright() as p:
    browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"), headless=True, args=["--enable-unsafe-swiftshader"])
    page = browser.new_page(viewport={"width":1480,"height":940})
    page.set_default_timeout(45000)
    errors=[]
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("requestfailed",lambda request:print("REQUEST",request.url,request.failure) if request.failure!="net::ERR_ABORTED" else None)
    page.on("response",lambda r:print("ERROR",r.url,r.status) if r.status>=400 else None)
    page.on("console",lambda m: print(m.text[:140]) if m.type=="error" else None)
    try:
        page.goto(base+"/#motion",wait_until="networkidle")
        print(page.locator("#gap-note").inner_text(), page.locator("#motion-results").inner_text())
        assert "29,5" in page.locator("#gap-note").inner_text()
        assert "9/24" in page.locator("#motion-results").inner_text()
        page.locator("#motion-case").select_option("speed_change")
        assert "1/26" in page.locator("#motion-results").inner_text()
        page.goto(base+"/studio.html#/",wait_until="networkidle")
        page.locator("#turn-demo").click()
        page.wait_for_load_state("networkidle")
        print("Opened",page.url,page.locator("#timeline-frame-label").inner_text(),page.locator("#next-action").inner_text())
        page.locator("#priority-frame").wait_for(timeout=12000)
        camera_ready(page,9,896)
        page.screenshot(path=evidence/"sample.png")
        trial_start(page)
        camera_edit(page,9,896,"sample")
        page.locator("#timeline-strip .frame-cell").nth(8).click()
        camera_ready(page,8,896)
        print(page.locator("#priority-frame").inner_text())
        assert "90°" in page.locator("#priority-frame").inner_text()
        assert page.locator("#point-rows button").count()==18
        with page.expect_download() as download:
            page.locator("#point-export").click()
        print(download.value.suggested_filename)
        page.locator("#priority-frame").click()
        page.wait_for_load_state("networkidle")
        camera_ready(page,9,896)
        page.locator("#btn-confirm-keyframe").wait_for()
        page.keyboard.press("k")
        page.wait_for_function("document.querySelectorAll('#point-rows button').length === 17")
        page.wait_for_load_state("networkidle")
        print("F9 confirmed",page.locator("#workspace-save-state").inner_text())
        with page.expect_response(lambda r: r.request.method=="POST" and "/undo" in (r.request.post_data or "")) as undo:
            page.locator("#point-undo").click()
        assert undo.value.ok, undo.value.status
        print("Undo",undo.value.json().get("reverted_action"))
        page.wait_for_function("document.querySelectorAll('#point-rows button').length === 18")
        page.locator("#point-undo:enabled").wait_for()
        print("QC restored",page.locator("#point-review summary").inner_text())
        camera_ready(page,9,896)
        page.get_by_role("button",name="Xuất nhãn",exact=True).click()
        page.locator("#btn-export-download:enabled").wait_for()
        trial=trial_file(page,export=True)
        assert trial["summary"]["keyframe_saves"]==1 and trial["summary"]["keyframes_at_end"]==2
        assert not errors, errors
    finally:
        page.screenshot(path=evidence/"sample-last.png")
        print("errors",errors)
        browser.close()
