"""Generate a private sensor-only archive, participant brief and observer sheet."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
from hosting.local_scene import LocalDataset, SCENES, BLIND_SCENES, BENCH
from evaluate_cases import ROOT, box, convert, box_global_to_lidar

TASKS = [(49,"static"),(69,"steady"),(38,"turn"),(14,"accel"),(25,"braking"),(82,"mixed"),(45,"occlusion")]


def prepare(source, output):
    output.mkdir(parents=True,exist_ok=False)
    dest=output/"EgoFlow-Sensors.zip"
    with ZipFile(source) as z, TemporaryDirectory() as path:
        ds=LocalDataset(source,path)
        raw=z.read(ROOT+"benchmark_admin/selected_edgecases.csv")
        assert sha256(raw).hexdigest()=="91fc32054e4bbbcba45507f9e30a8b15a14cb1675c6e9b5d42516324ebf905c5"
        rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        brief=["# Bài thử gán nhãn · G05", "", "Xác định xe ở khung gợi ý bằng vị trí gần đúng trên mặt phẳng LiDAR (mét). Chỉ gán nhãn 5 khung kế tiếp được chỉ định. Giữ một ID, kiểm tra ảnh và ghi kết thúc tại khung cuối của bài. Mỗi bài bắt đầu từ cảnh trống. Dùng cùng đề cho cả hai công cụ.", "",
               "| Bài | Cảnh | Lớp | Khung gợi ý | X, Y gần đúng | Khung cần gán |","|---|---|---|---|---|---|"]
        with (output/"Quan-sat.csv").open("x",encoding="utf-8-sig",newline="") as f:
            writer=csv.writer(f)
            writer.writerow("participant task scenario scene first last order tool version camera_parity total_ms actions keyframes changes edits wait_ms camera_estimate_ms qc_count qc_response_ms label_file trial_file notes".split())
            for n,(idx,kind) in enumerate(TASKS,1):
                r=rows[idx]
                t,scene=int(r["frame"]),r["scene"]
                ref=json.loads(z.read(ROOT+"benchmark_reference/"+scene+".json"))
                g={a['frame_index']:a for a in ref['annotations'] if a['instance_token']==r['instance_token']}
                assert all(j in g for j in range(t-3,t+3))
                if kind=="occlusion":
                    assert g[t]['visibility_token']=="1"
                frame=ds.studio.store.get_frame(scene,t-3)
                x,y,_=convert(box(g[t-3],frame),frame,box_global_to_lidar).center_xyz
                task=f"T{n:02}"
                brief.append(f"| {task} | {scene} | {r['category']} | F{t-3} | {round(x)}, {round(y)} | F{t-2}–F{t+2} |")
                for participant,order in [("P01","EF_first"),("P02","CVAT_first")]:
                    for tool in (["EgoFlow","CVAT"] if order=="EF_first" else ["CVAT","EgoFlow"]):
                        writer.writerow([participant,task,kind,scene,t-2,t+2,order,tool]+[""]*14)
        (output/"De-bai.md").write_text("\n".join(brief)+"\n")
        with ZipFile(dest,"x",compression=ZIP_DEFLATED,compresslevel=1) as out:
            for scene in SCENES:
                base=BENCH+scene+"/"
                m=json.loads(z.read(base+"manifest.json"))
                data={k:m[k] for k in ("scene","scene_token","frames")}
                for fr in data["frames"]:
                    for sensor in fr["sensors"].values():
                        sensor.pop("source_path",None)
                        filename=base+sensor["filename"]
                        out.writestr(filename,z.read(filename))
                clean=json.dumps(data,sort_keys=True,separators=(",",":")).encode()
                assert sha256(clean).hexdigest()==BLIND_SCENES[scene]
                out.writestr(base+"manifest.json",clean)
        with TemporaryDirectory() as other:
            check=LocalDataset(dest,other)
            assert check.cases==ds.cases
            for info in check.archive.infolist():
                if not info.filename.endswith("/manifest.json"):
                    assert info.CRC == z.getinfo(info.filename).CRC
            assert len(check.archive.namelist())==203*7+5
            assert not check.archive.testzip()
            print("203 identical frames, 5 clean scenes, 7 pilot tasks")
            check.close()
        ds.close()


if __name__=="__main__":
    prepare(sys.argv[1],Path(sys.argv[2]))
