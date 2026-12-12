"""End-to-end practice run and drawing on a clean scene. No real labels or submissions."""
import json
import os
import sys
from playwright.sync_api import sync_playwright, expect
from browser_checks import camera_ready, evidence
base=sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:8176"


def frame(page,i):
    page.locator("#timeline-strip .frame-cell").nth(i).click()
    camera_ready(page,i,896)


def snapshot(page, tag):
    page.screenshot(path=evidence/(tag+".png"))


def step(page, name):
    page.locator('[data-step="'+name+'"]').click()


def ready(page):
    expect(page.locator("#workspace-save-state")).to_have_text("Đã lưu trong tab")


def get_export(page):
    button=page.locator("#btn-export-download")
    expect(button).to_be_enabled()
    with page.expect_download() as dl:
        button.click()
    doc=json.loads(dl.value.path().read_text())
    page.locator("#dialog-export [data-close-dialog]").click()
    return doc


def practice(page):
    page.goto(base+"/studio.html?example=practice#/scenes/sample-scene-0002",wait_until="networkidle")
    camera_ready(page,0,896)
    expect(page.locator(".frame-keyframe")).to_have_count(1)
    expect(page.locator(".frame-interpolated")).to_have_count(0)
    snapshot(page,"start")
    step(page,"frame4")
    camera_ready(page,4,896)
    expect(page.locator(".frame-preview")).to_have_count(1)
    page.locator(".toggle-preview").click()
    expect(page.locator(".frame-preview")).to_have_count(0)
    expect(page.locator("#three-mount [data-source=preview]")).to_have_count(0)
    page.locator(".toggle-preview").click()
    expect(page.locator(".frame-preview")).to_have_count(1)
    page.locator(".place-center").click()
    expect(page.locator("#lidar-preset")).to_have_value("top")
    canvas=page.locator("#three-mount canvas").first
    canvas.click()
    expect(page.locator("#workspace-save-state")).to_contain_text("Chỉnh thử")
    step(page,"cancel")
    expect(page.locator(".frame-keyframe")).to_have_count(1)
    step(page,"place4")
    snapshot(page,"practice")
    page.keyboard.press("k")
    expect(page.locator(".frame-keyframe")).to_have_count(2)
    ready(page)
    expect(page.locator(".frame-interpolated")).to_have_count(3)
    expect(page.locator(".frame-propagated")).to_have_count(4)
    step(page,"frame8")
    camera_ready(page,8,896)
    step(page,"frame12")
    camera_ready(page,12,896)
    expect(page.locator(".frame-preview")).to_have_count(1)
    page.get_by_role("button",name="Xuất nhãn",exact=True).click()
    first=get_export(page)
    assert first["coverage"]["saved_count"]==9 and first["coverage"]["missing"]["car-001"]==list(range(9,16))
    print("F0/4, reset center, hide, preview beyond F8, gaps and export OK")
    step(page,"frame15")
    camera_ready(page,15,896)
    step(page,"place15")
    page.keyboard.press("k")
    expect(page.locator(".frame-keyframe")).to_have_count(3)
    ready(page)
    expect(page.locator(".frame-interpolated")).to_have_count(13)
    expect(page.locator(".frame-propagated")).to_have_count(0)
    page.reload(wait_until="networkidle")
    camera_ready(page,15,896)
    expect(page.locator("#track-lifetime strong")).to_contain_text("car-001")
    expect(page.locator(".frame-keyframe")).to_have_count(3)
    # Test a complete reviewed export, never click a remote approval button.
    step(page,"qc")
    count=page.locator("#notice-list .notice").count()
    assert count>0
    for n in range(count):
        item=page.locator("#notice-list .notice").first
        destination=int(item.get_attribute("data-frame"))
        item.locator(".notice-jump").click()
        camera_ready(page,destination,896)
        item.locator("[data-decision=resolved]").click()
        expect(page.locator("#notice-list .notice")).to_have_count(count-n-1)
        ready(page)
    print("QC resolved",count)
    page.locator("[data-rail=tracks]").first.click()
    for i in [1,2,3,*range(5,15)]:
        step(page,"frame"+str(i))
        camera_ready(page,i,896)
        page.locator(".review-one").click()
        expect(page.locator(".frame-reviewed")).to_have_count(i if i<4 else i-1)
        ready(page)
    step(page,"export")
    expect(page.locator("#coverage")).to_have_attribute("data-complete","true")
    snapshot(page,"complete")
    doc=get_export(page)
    assert doc["coverage"]["ready_for_qa"] and doc["coverage"]["complete"] and not doc["release_ready"]
    labels=[box for f in doc["frames"] for box in f["boxes"]]
    assert len(labels)==16 and [b["frame_index"] for b in labels]==list(range(16))
    assert all(b["track_id"]=="car-001" for b in labels)
    assert [b["frame_index"] for b in labels if b["source"]=="keyframe"]==[0,4,15]
    print("Practice complete · 16/16 · 3 anchors · 13 draft approvals · no previews · no ID switches")
    page.get_by_role("button",name="Cài đặt và phím tắt",exact=True).click()
    with page.expect_navigation(wait_until="networkidle"):
        page.locator("#reset-progress").click()
    camera_ready(page,0,896)
    expect(page.locator(".frame-keyframe")).to_have_count(1)
    expect(page.locator(".frame-interpolated")).to_have_count(0)
    expect(page.locator("[data-step=frame4]")).to_be_visible()
    print("Practice reset, F0 and first action restored")


def multi(page):
    page.goto(base+"/studio.html#/scenes/sample-scene-0002",wait_until="networkidle")
    page.get_by_role("button",name="Nhận cảnh",exact=True).click()
    page.get_by_role("button",name="Trả cảnh",exact=True).wait_for()
    camera_ready(page,0,896)
    preset=page.locator("#lidar-preset")
    preset.select_option("top")
    for n,ratio in enumerate((.4,.53,.68),1):
        page.keyboard.press("n")
        expect(page.locator("#draw-hint")).to_be_visible()
        bounds=page.locator("#three-mount canvas").first.bounding_box()
        x=bounds["x"]+bounds["width"]*ratio
        y=bounds["y"]+bounds["height"]*.49
        page.mouse.move(x,y)
        page.mouse.down()
        page.mouse.move(x+40,y+42,steps=6)
        page.mouse.up()
        expect(page.locator("#workspace-save-state")).to_contain_text("Chỉnh thử")
        page.keyboard.press("k")
        expect(page.locator("#track-list .track-item")).to_have_count(n)
        ready(page)
    ids=page.locator("#track-list .track-item").evaluate_all("(items)=>items.map(i=>i.title)")
    assert len(set(ids))==3
    frame(page,4)
    expect(page.locator("#track-list [data-preview=true]")).to_have_count(3)
    expect(page.locator("#three-mount [data-source=preview]")).to_have_count(3)
    expect(page.locator("#track-lifetime strong")).to_contain_text(ids[2])
    snapshot(page,"multi")
    page.keyboard.press("k")
    expect(page.locator(".frame-keyframe")).to_have_count(2)
    ready(page)
    expect(page.locator("#track-list [data-preview=true]")).to_have_count(2)
    page.reload(wait_until="networkidle")
    camera_ready(page,4,896)
    expect(page.locator("#track-lifetime strong")).to_contain_text(ids[2])
    frame(page,6)
    page.locator(".end-track").click()
    expect(page.locator("#track-lifetime strong")).to_contain_text("Kết thúc F6")
    ready(page)
    frame(page,7)
    expect(page.locator(".frame-outside")).to_have_count(9)
    expect(page.locator("#three-mount [data-source=preview]")).to_have_count(2)
    page.get_by_role("button",name="Xuất nhãn",exact=True).click()
    doc=get_export(page)
    all_boxes=[b for f in doc["frames"] for b in f["boxes"]]
    assert doc["coverage"]["saved_count"]==9 and doc["coverage"]["missing_count"]==30
    assert [sum(b["track_id"]==t for b in all_boxes) for t in ids]==[1,1,7]
    print("Draw 3 tracks · independent preview · preserve selection · End Track · reload OK")


if __name__=="__main__":
    with sync_playwright() as p:
        browser=p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"),headless=True,args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":900})
        page.set_default_timeout(16000)
        expect.set_options(timeout=12000)
        page.on("dialog",lambda d:d.accept())
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on("console",lambda m:print(m.type,m.text[:350]) if m.type=="error" else None)
        try:
            if os.getenv("EGO_ONLY")!="multi":
                practice(page)
            if os.getenv("EGO_ONLY")!="practice":
                multi(page)
            assert not errors, errors
        finally:
            print("Journey",errors)
            snapshot(page,"journey-last")
            browser.close()
