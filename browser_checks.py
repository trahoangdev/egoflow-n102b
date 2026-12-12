"""Shared end-to-end checks, run in both sensor modes."""
from pathlib import Path
import json
import os
from playwright.sync_api import expect

evidence=Path(os.getenv("EGO_EVIDENCE","artifacts"))
evidence.mkdir(exist_ok=True)


def camera_ready(page, frame, width):
    page.wait_for_function("""([i,width])=>{
      const grid=document.querySelector("#rgb-grid"), tiles=[...grid.children];
      return grid.dataset.frameKey?.includes("/"+i+"/") && tiles.length===6 &&
        tiles.every(t=>t.cameraImage?.naturalWidth===width && t.cameraModel &&
          t.querySelector("canvas").width===width && t.querySelector("canvas").hits);
    }""",arg=[frame,width])
    page.wait_for_function("""i=>{
      const status=document.querySelector("#lidar-rgb-status").dataset;
      return status.frameKey?.includes("/"+i+"/") && status.cameraCount==='6';
    }""",arg=frame)


def camera_edit(page, frame, width, kind):
    camera_ready(page,frame,width)
    target=page.locator("#track-lifetime strong").inner_text().split(" · ")[0]
    canvas=page.locator("#rgb-grid [data-camera='CAM_FRONT'] canvas")

    def geometry():
        return canvas.evaluate("(c,id)=>c.hits.find(b=>b.id===id)?.segments",target)

    def position():
        return canvas.evaluate("""(c,id)=>{
          const b=c.hits.find(h=>h.id===id), rect=c.getBoundingClientRect();
          const scale=Math.min(rect.width/c.width,rect.height/c.height);
          return [rect.x+rect.width/2+scale*((b.left+b.right)/2-c.width/2),
                  rect.y+rect.height/2+scale*((b.top+b.bottom)/2-c.height/2)];
        }""",target)

    original=geometry()
    assert original and len(original)==12
    assert page.locator("#support").inner_text().split(" ")[0]+" điểm" in page.locator("#point-review summary").inner_text()
    if kind=="sample":
        page.locator("#track-list li[title='bike-01']").click()
        expect(page.locator("#track-lifetime strong")).to_contain_text("bike-01")
    page.mouse.click(*position())
    expect(page.locator("#track-lifetime strong")).to_contain_text(target)
    expect(page.locator("#camera-strip")).to_have_class("pane-source zoom")
    page.wait_for_function("()=>document.querySelector('#rgb-grid canvas').hits?.length>0")
    assert geometry()==original
    page.mouse.move(*position())
    page.mouse.wheel(0,-162)
    page.wait_for_function("()=>document.querySelector('#rgb-grid canvas').style.transform.includes('scale(1.')")
    page.mouse.down()
    x,y=position()
    page.mouse.move(x+17,y+19,steps=4)
    page.mouse.up()
    old=page.viewport_size
    page.set_viewport_size({"width":1320,"height":825})
    assert geometry()==original
    if kind=="sample":
        page.locator("#track-list li[title='bike-01']").click()
    page.mouse.click(*position())
    expect(page.locator("#track-lifetime strong")).to_contain_text(target)
    page.screenshot(path=evidence/(kind+"-zoom.png"))
    page.locator("#inspector-form details summary").first.click()
    before=original
    for key,delta in [("x",0.35),("yaw",10),("w",0.35)]:
        edit=page.locator("#insp-"+key)
        edit.fill(str(float(edit.input_value())+delta))
        shape=geometry()
        assert shape and shape!=before, (kind,key)
        assert all(x==target for x in page.locator("#pane-top canvas,#pane-front canvas,#pane-side canvas").evaluate_all("(cs)=>cs.map(c=>c.track)"))
        expect(page.locator("#track-lifetime strong")).to_contain_text(target)
        before=shape
    page.locator("#btn-cancel-draft").click()
    assert geometry()==original
    page.locator("#rgb-boxes").uncheck()
    assert not geometry()
    page.locator("#rgb-boxes").check()
    assert geometry()==original
    page.locator("#zoom-out").click()
    page.set_viewport_size(old)
    camera_ready(page,frame,width)
    assert geometry()==original
    print("CAM-03",kind,target,"pan zoom resize select edit cancel OK")


def trial_start(page):
    page.locator("#trial-open").click()
    page.locator("#trial-case").select_option("turn")
    expect(page.locator("#trial-order")).to_be_disabled()
    page.locator("#trial-start").click()
    expect(page.locator("#trial-open")).to_have_attribute("data-active","true")


def trial_file(page, export=False):
    if export:
        btn=page.locator("#trial-finish")
    else:
        page.locator("#trial-open").click()
        page.locator("#trial-stop").click()
        btn=page.locator("#trial-file")
    with page.expect_download() as file:
        btn.click()
    trial=json.loads(file.value.path().read_text())
    summary=trial["summary"]
    assert trial["practice"] and trial["scenario"]=="turn" and trial["end_reason"]=="finished"
    assert summary["total_ms"]>summary["camera_estimate_ms"]>0 and summary["manual_actions"]>0
    assert 0<summary["frame_wait_ms"]<=summary["total_ms"] and summary["frame_changes"]>=1
    assert summary["camera_failures"]==0
    if not export:
        page.locator("#trial-dialog [data-close-dialog]").click()
    print("Trial",trial["source"],"practice",summary)
    return trial
