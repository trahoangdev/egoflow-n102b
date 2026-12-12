"""Offline diagnostic on the 84 selected edge cases. Only aggregate output is publishable.

Usage: python evaluate_cases.py N1-02B_benchmark-....zip [--out path.json]
Each run gets its own clean sensor database. Only two reference endpoints serve
as idealized manual inputs. Points and predictions at the centre frame are
scored after inference. This never represents a CVAT session or annotator time.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from hosting.local_scene import LocalDataset
from n1_02b.service import StudioService
from n1_02b.store import StudioStore
from n1_02b.contract import AnchorBox, TargetQuery, box_global_to_lidar, box_lidar_to_global
from n1_02b.curve import predict_interpolation
from n1_02b.independent_scorer import score_box_pair, PRIMARY_IOU_3D_THRESHOLD

ROOT = "N1-02B_benchmark/v1.0-mini/"
KINDS = ("static_moving_ego","steady_motion","fast_yaw","acceleration","braking",
         "turn_and_speed_change","point_drop")


def box(label, frame):
    assert label["frame_index"]==frame.frame_index and label["sample_token"]==frame.sample_token
    return AnchorBox(frame.scene_token, frame.frame_index, frame.sample_token, frame.timestamp_us,
                     "object", tuple(label["translation_global"]),tuple(label["size_wlh"]),
                     tuple(label["rotation_wxyz_global"]))


def convert(item, frame, fn):
    center,rotation=fn(item.center_xyz,item.rotation_wxyz,frame.lidar_calib,frame.lidar_ego_pose)
    return replace(item,center_xyz=center,rotation_wxyz=rotation)


def estimates(empty, scene, anchors, category, target):
    """Two endpoint poses + sensors only. No case ID, motion tag or target annotation."""
    store=StudioStore(":memory:")
    empty.store._conn.backup(store._conn)
    s=StudioService(store,empty.config)
    try:
        assert not store.list_boxes(scene)
        for a in anchors:
            s.upsert_box(scene,dict(track_id="object",frame_index=a.frame_index,frame="global",
                center_xyz=a.center_xyz,rotation_wxyz=a.rotation_wxyz,size_wlh=a.size_wlh,
                nuscenes_category=category,actor="fixture",base_revision=store.get_scene(scene).revision))
        details=s.get_scene(scene)
        pred=next(b for b in store.list_track_boxes(scene,"object") if b.frame_index==target.frame_index)
        support=next(q for q in details["point_support"]["object"] if q["frame"]==target.frame_index)
        assert pred.track_id=="object" and pred.sample_token==target.sample_token
        out={"studio":pred}
        if pred.source=="interpolated":
            local=[convert(a,store.get_frame(scene,a.frame_index),box_global_to_lidar) for a in anchors]
            query=TargetQuery(scene,target.frame_index,target.sample_token,target.timestamp_us,"object")
            raw=predict_interpolation(*local,[query],method="linear")[0]
            out["linear_lidar"]=convert(raw,target,box_lidar_to_global)
            out["linear_global"]=predict_interpolation(*anchors,[query],method="linear")[0]
        else:
            assert pred.source=="propagated"
        return out,support
    finally:
        s.close()


def scenario(clean,labels,row,n,mode):
    t,scene,ident=int(row["frame"]),row["scene"],row["instance_token"]
    track=labels[scene]
    first,last=(t-n,t+n) if mode=="interior" else (t-2,t-1)
    if any((i,ident) not in track for i in range(first,max(last,t)+1)):
        return
    def frame(i):
        return clean.store.get_frame(scene,i)
    endpoints=[box(track[i,ident],frame(i)) for i in (first,last)]
    pred,qc=estimates(clean,scene,endpoints,track[first,ident]["category"],frame(t))
    ref=box(track[t,ident],frame(t))
    assert ref.sample_token==row["sample_token"]
    scores={name:score_box_pair(item,ref) for name,item in pred.items()}
    return {"kind":row["case"],"scores":scores,"qc":qc,"method":pred["studio"].method_used,
            "identity":(scene,ident,t)}


def summarise(rows):
    def metrics(key):
        s=[r["scores"][key] for r in rows]
        return dict(pass_count=sum(int(x.pass_iou_095_gte) for x in s),
            iou_3d=round(mean(x.iou_3d for x in s),5), bev_iou=round(mean(x.bev_iou for x in s),5),
            center_m=round(mean(x.xyz_err_m for x in s),5),yaw_deg=round(mean(x.yaw_err_deg for x in s),5))

    def confusion(codes=None):
        counts=dict(tp=0,tn=0,fp=0,fn=0)
        for r in rows:
            reasons=set(r["qc"]["reasons"])
            alarm=bool(reasons if codes is None else reasons.intersection(codes))
            fail=not r["scores"]["studio"].pass_iou_095_gte
            counts["tp" if alarm and fail else "fp" if alarm else "fn" if fail else "tn"]+=1
        return counts
    if not rows:
        return {"n":0}
    return dict(n=len(rows),distinct_targets=len(set(r["identity"] for r in rows)),
        scores={k:metrics(k) for k in rows[0]["scores"]},
        points=confusion({"low","drop","missing"}),all_alerts=confusion(),
        methods=dict(Counter(r["method"] for r in rows)))


def run(path):
    with TemporaryDirectory() as folder, ZipFile(path) as archive:
        ds=LocalDataset(path,folder)
        try:
            assert ds.kind=="benchmark"
            source=archive.read(ROOT+"benchmark_admin/selected_edgecases.csv")
            rows=list(csv.DictReader(StringIO(source.decode("utf-8-sig"))))
            assert len(rows)==84 and set(x["case"] for x in rows)==set(KINDS)
            labels={}
            for token in ds.cases:
                ref=json.loads(archive.read(ROOT+"benchmark_reference/"+token+".json"))
                assert ref["coordinate_system"]=="global" and ref["scene"]==token
                labels[token]={(a["frame_index"],a["instance_token"]):a for a in ref["annotations"]}
            samples={}
            for mode,r in [("interior",1),("interior",2),("interior",3),("forward",1)]:
                name="gap"+str(2*r) if mode=="interior" else "forward1"
                samples[name]={}
                for i,row in enumerate(rows):
                    result=scenario(ds.studio,labels,row,r,mode)
                    if result:
                        samples[name][i]=result
                print(name,summarise(list(samples[name].values())),flush=True)
            paired=sorted(set(samples["gap2"])&set(samples["gap4"]))
            for n in ("gap2","gap4"):
                samples["paired_"+n]={i:samples[n][i] for i in paired}
            for records in samples.values():
                # Within groups a target can only occur once for a given reason.
                assert len({(r["kind"],r["identity"]) for r in records.values()})==len(records)
            result=dict(schema=1,criterion=PRIMARY_IOU_3D_THRESHOLD,selected=len(rows),sensor_scenes=len(ds.cases),
                conditions="offline_ideal_endpoints_only",results={})
            for name,records in samples.items():
                values=list(records.values())
                distinct=list({r["identity"]:r for r in values}.values())
                result["results"][name]={"overall":summarise(distinct), "occurrences":summarise(values),
                    "groups":{k:summarise([r for r in values if r["kind"]==k]) for k in KINDS}}
            return result
        finally:
            ds.close()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("archive")
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    data=run(args.archive)
    if args.out:
        args.out.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
