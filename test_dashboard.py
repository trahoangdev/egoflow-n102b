"""Check landing, mobile reflow, sensor fallbacks and archive errors without a personal session."""
import json
import os
import sys
from playwright.sync_api import sync_playwright, expect
from browser_checks import evidence, camera_ready

base=sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:8176"
errors=[]


def inspect_dashboard(page):
    page.goto(base+"/",wait_until="networkidle")
    page.locator("#case-group:enabled").wait_for()
    expect(page.locator("#case-takeaway")).to_contain_text("19/58")
    expect(page.locator("#case-results")).to_contain_text("4/58")
    for name,w,h in [("desktop",1440,900),("small",1280,720),("mobile",393,852)]:
        page.set_viewport_size({"width":w,"height":h})
        page.evaluate("()=>scrollTo(0,0)")
        page.evaluate("()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve(true))))")
        print(name,"width",page.evaluate("()=>document.scrollingElement.scrollWidth"))
        page.screenshot(path=evidence/(name+".png"))
        assert page.evaluate("()=>document.scrollingElement.scrollWidth<=innerWidth+1")
        expect(page.locator('.home-nav a[href="#cases"]')).to_be_visible()
        assert page.locator("#home-hero-title").bounding_box()["y"]>=page.locator("#home-topbar").bounding_box()["height"]+10
    page.set_viewport_size({"width":1440,"height":900})
    page.goto(base+"/#cases")
    page.locator("#cases").scroll_into_view_if_needed()
    page.screenshot(path=evidence/"cases.png")
    for kind in ["paired","gap2","gap4","gap6","forward1"]:
        page.locator("#case-mode").select_option(kind)
        for option in page.locator("#case-group option").evaluate_all("xs=>xs.map(x=>x.value)"):
            page.locator("#case-group").select_option(option)
            text=page.locator("#case-results").inner_text()
            assert ("IoU" in text or "Không đủ" in text) and "NaN" not in text and "undefined" not in text
    page.goto(base+"/studio.html#/",wait_until="networkidle")
    page.screenshot(path=evidence/"queue-sample.png")
    print("Dashboard · 40 combinations, desktop and mobile")
    page.goto(base+"/studio.html?source=local#/",wait_until="networkidle")
    page.locator("#local-zip").set_input_files({"name":"broken.zip","mimeType":"application/zip","buffer":b"bad data"})
    expect(page.locator("#source-state")).to_contain_text("Không mở được",timeout=30000)
    expect(page.locator("#choose-zip")).to_be_enabled()
    print("Malformed archive rejected locally")


def fallback(page):
    # Remove one channel and invalidate one calibration in the *test response*
    # while moving away from an intact frame. No stale images or overlays.
    def response(route):
        request=route.request
        body=request.post_data_json
        if "/frames/3?" not in body["command"][1] or "points3d" in body["command"][1]:
            route.continue_()
            return
        res=route.fetch()
        data=res.json()
        data["frame"]["camera_models"]["CAM_BACK_LEFT"]["calibration"]=None
        data["frame"]["camera_channels"].remove("CAM_FRONT_RIGHT")
        route.fulfill(response=res,json=data)

    page.route("**/api/studio",response)
    page.goto(base+"/studio.html?example=practice#/scenes/sample-scene-0002",wait_until="networkidle")
    camera_ready(page,0,896)
    page.locator(".frame-cell").nth(3).click()
    bad=page.locator("[data-camera=CAM_BACK_LEFT]")
    missing=page.locator("[data-camera=CAM_FRONT_RIGHT]")
    expect(bad).to_contain_text("Thiếu hiệu chuẩn")
    expect(missing).to_contain_text("Thiếu ảnh")
    page.wait_for_function("()=>document.querySelector('[data-camera=CAM_FRONT] canvas')?.width===896")
    assert bad.evaluate("t=>!t.cameraModel && !t.querySelector('canvas').hits?.length")
    assert missing.evaluate("t=>!t.cameraImage && !t.querySelector('canvas').hits?.length")
    expect(page.locator("#rgb-grid > div")).to_have_count(6)
    page.locator(".frame-cell").nth(2).click()
    camera_ready(page,2,896)
    print("CAM-04 missing image / pose, recovery OK")


if __name__=="__main__":
    with sync_playwright() as p:
        browser=p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"),headless=True,args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":900},service_workers="block")
        page.set_default_timeout(24000)
        page.on("pageerror",lambda e:errors.append(str(e)))
        try:
            inspect_dashboard(page)
            fallback(page)
            assert not errors,errors
        finally:
            print("Dashboard exceptions",errors)
            page.screenshot(path=evidence/"dashboard-last.png")
            browser.close()
