"""Production CLI entrypoint for N1-02B 3D Annotation Studio & Pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
from typing import Any, Sequence

from n1_02b.config import load_config
from n1_02b.io_formats import evaluate_export_against_nuscenes, ingest_nuscenes_into_store
from n1_02b.sample_data import generate_sample_dataset
from n1_02b.server import DEFAULT_WEB_DIR, create_server
from n1_02b.service import StudioService, compute_scene_metrics
from n1_02b.store import StudioStore


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = load_config(
        host=args.host,
        port=args.port,
        db_path=args.db,
        data_root=args.dataroot,
    )
    server = create_server(cfg, web_dir=args.web_dir, quiet=args.quiet)
    try:
        if args.sample:
            res = server.service.ingest_sample(force=False)
            print(
                f"Sample dataset ready: ingested={len(res['ingest']['ingested'])}, "
                f"prelabels={res['prelabels']['imported']}",
                flush=True,
            )
        elif args.dataroot:
            res = server.service.ingest_nuscenes(args.dataroot, version=args.version)
            print(
                f"nuScenes ingest: ingested={len(res['ingested'])}, skipped={len(res['skipped'])}",
                flush=True,
            )

        bound_host, bound_port = server.server_address[:2]
        print(
            f"N1-02B Studio listening on http://{bound_host}:{bound_port} (db={cfg.db_path})",
            flush=True,
        )

        def _handle_sig(_signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, _handle_sig)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    finally:
        server.server_close()
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    cfg = load_config()
    out_dir = Path(args.out) if args.out else cfg.sample_dir
    res = generate_sample_dataset(out_dir, force=args.force)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    store = StudioStore(cfg.db_path)
    try:
        scene_names = (
            [s.strip() for s in args.scenes.split(",") if s.strip()]
            if args.scenes
            else None
        )
        res = ingest_nuscenes_into_store(
            store,
            args.dataroot,
            version=args.version,
            batch_name=args.batch_name,
            scene_names=scene_names,
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        store.close()


def _cmd_import_prelabels(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    store = StudioStore(cfg.db_path)
    svc = StudioService(store, cfg)
    try:
        raw = json.loads(Path(args.file).read_text(encoding="utf-8"))
        res = svc.import_prelabels(
            args.scene,
            {
                "prelabels": raw,
                "mode": args.mode,
                "min_score": args.min_score,
                "actor": args.actor,
                "role": "system",
            },
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        svc.close()


def _cmd_import_detections(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    store = StudioStore(cfg.db_path)
    svc = StudioService(store, cfg)
    try:
        res = svc.import_detections(
            args.scene,
            {
                "file": str(Path(args.file).expanduser().resolve()),
                "model_id": args.model_id,
                "checkpoint_sha256": args.checkpoint_sha256,
                "min_score": args.min_score,
                "source_frame": args.source_frame,
                "force": args.force,
                "actor": args.actor,
                "role": "system",
            },
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        svc.close()


def _cmd_import_export(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    store = StudioStore(cfg.db_path)
    svc = StudioService(store, cfg)
    try:
        raw = json.loads(Path(args.file).read_text(encoding="utf-8"))
        res = svc.reimport_export(
            None,
            {
                "export": raw,
                "dataroot": args.dataroot,
                "version": args.version,
                "actor": args.actor,
                "role": "system",
            },
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        svc.close()


def _cmd_export(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    store = StudioStore(cfg.db_path)
    svc = StudioService(store, cfg)
    try:
        out_path = Path(args.out)
        if args.scene:
            targets = [svc._require_scene(args.scene)]
        else:
            targets = [svc._require_scene(s["scene_token"]) for s in store.list_scenes_with_stats()]
            if args.approved_only:
                targets = [s for s in targets if s.status in ("approved", "exported")]

        if args.scene and not out_path.is_dir() and out_path.suffix == ".json":
            sc = targets[0]
            if args.release:
                rel = svc.release_scene(
                    sc.scene_token,
                    {
                        "format": args.format,
                        "base_revision": sc.revision,
                        "actor": args.actor,
                        "role": "reviewer",
                    },
                )
                payload, sha = rel["payload"], rel["sha256"]
            else:
                payload, sha = svc.export_scene(sc.scene_token, fmt=args.format)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(json.dumps({"file": str(out_path), "sha256": sha, "scene": sc.name}, indent=2))
            return 0

        out_path.mkdir(parents=True, exist_ok=True)
        written: list[dict[str, Any]] = []
        for sc in targets:
            if args.release:
                rel = svc.release_scene(
                    sc.scene_token,
                    {
                        "format": args.format,
                        "base_revision": sc.revision,
                        "actor": args.actor,
                        "role": "reviewer",
                    },
                )
                payload, sha = rel["payload"], rel["sha256"]
            else:
                payload, sha = svc.export_scene(sc.scene_token, fmt=args.format)
            dest = out_path / f"{sc.name}_{args.format}.json"
            dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            written.append({"scene": sc.name, "file": str(dest), "sha256": sha})
        print(json.dumps({"exported": written}, indent=2))
        return 0
    finally:
        svc.close()


def _cmd_eval(args: argparse.Namespace) -> int:
    export_payload = json.loads(Path(args.export).read_text(encoding="utf-8"))
    report = evaluate_export_against_nuscenes(
        export_payload,
        args.dataroot,
        version=args.version,
        iou_gate=args.iou_gate,
    )
    rendered = json.dumps(report, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    store = StudioStore(cfg.db_path)
    try:
        batches = store.list_batches_with_stats()
        scenes = store.list_scenes_with_stats()
        by_status: dict[str, int] = {}
        scene_rows: list[dict[str, Any]] = []
        for sc in scenes:
            st = sc["status"]
            by_status[st] = by_status.get(st, 0) + 1
            boxes = store.list_boxes(sc["scene_token"])
            issues = store.list_issues(sc["scene_token"])
            events = store.list_events(sc["scene_token"], ascending=True)
            metrics = compute_scene_metrics(events, boxes, issues)
            scene_rows.append(
                {
                    "name": sc["name"],
                    "status": st,
                    "rework_count": sc["rework_count"],
                    **metrics,
                }
            )
        print(
            json.dumps(
                {
                    "db_path": str(cfg.db_path),
                    "batch_count": len(batches),
                    "scene_count": len(scenes),
                    "status_counts": by_status,
                    "scenes": scene_rows,
                },
                indent=2,
            )
        )
        return 0
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m n1_02b",
        description="N1-02B 3D LiDAR Annotation Pipeline & Studio CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the production web studio & REST API server")
    p_serve.add_argument("--host", default=None, help="Bind host (default N1_HOST or 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default N1_PORT or 8080)")
    p_serve.add_argument("--db", default=None, help="SQLite DB path (default data/studio.sqlite3)")
    p_serve.add_argument("--dataroot", default=None, help="Optional nuScenes dataroot to auto-ingest")
    p_serve.add_argument("--version", default="v1.0-mini", help="nuScenes version dir (default v1.0-mini)")
    p_serve.add_argument("--web-dir", default=str(DEFAULT_WEB_DIR), help="Static web assets directory")
    p_serve.add_argument("--sample", action="store_true", help="Generate & ingest built-in sample batch")
    p_serve.add_argument("--quiet", action="store_true", help="Suppress HTTP access logs")
    p_serve.set_defaults(func=_cmd_serve)

    p_sample = sub.add_parser("sample", help="Generate deterministic sample nuScenes dataset + prelabels")
    p_sample.add_argument("--out", default=None, help="Output directory (default data/sample-nuscenes)")
    p_sample.add_argument("--force", action="store_true", help="Overwrite existing sample files")
    p_sample.set_defaults(func=_cmd_sample)

    p_ingest = sub.add_parser("ingest", help="Register nuScenes sensor/pose tables into SQLite")
    p_ingest.add_argument("--dataroot", required=True, help="Path to nuScenes dataset root")
    p_ingest.add_argument("--version", default="v1.0-mini", help="nuScenes version dir")
    p_ingest.add_argument("--batch-name", default=None, help="Human-readable batch name")
    p_ingest.add_argument("--scenes", default=None, help="Comma-separated scene names to ingest")
    p_ingest.add_argument("--db", default=None, help="SQLite DB path")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_pre = sub.add_parser("import-prelabels", help="Import detector/tracker pre-label JSON")
    p_pre.add_argument("--file", required=True, help="Path to pre-labels JSON file")
    p_pre.add_argument("--scene", default=None, help="Target scene name or token (for single-scene JSON)")
    p_pre.add_argument("--mode", choices=("merge", "replace_prelabels", "replace_all"), default="merge")
    p_pre.add_argument("--min-score", type=float, default=0.0, help="Drop predictions below score")
    p_pre.add_argument("--actor", default="detector-import", help="Actor recorded in audit log")
    p_pre.add_argument("--db", default=None, help="SQLite DB path")
    p_pre.set_defaults(func=_cmd_import_prelabels)

    p_det = sub.add_parser("import-detections", help="Idempotently import versioned detector predictions (.json/.json.gz)")
    p_det.add_argument("--file", required=True, help="Path to detections .json or .json.gz file")
    p_det.add_argument("--model-id", required=True, help="Detector model identifier")
    p_det.add_argument("--checkpoint-sha256", default=None, help="Checkpoint SHA-256 hash")
    p_det.add_argument("--scene", default=None, help="Optional single target scene name or token")
    p_det.add_argument("--min-score", type=float, default=0.05, help="Drop detections below score (default 0.05)")
    p_det.add_argument("--source-frame", choices=("global", "lidar"), default="global", help="Coordinate frame of input")
    p_det.add_argument("--force", action="store_true", help="Bypass import_ledger idempotency guard")
    p_det.add_argument("--actor", default="detector-cli", help="Actor recorded in audit log")
    p_det.add_argument("--db", default=None, help="SQLite DB path")
    p_det.set_defaults(func=_cmd_import_detections)

    p_reimp = sub.add_parser("import-export", help="Losslessly re-import an exported Studio JSON into SQLite")
    p_reimp.add_argument("--file", required=True, help="Path to exported standard or nuscenes JSON file")
    p_reimp.add_argument("--dataroot", default=None, help="Optional dataroot override for sensor lookup")
    p_reimp.add_argument("--version", default=None, help="Optional nuScenes version dir override")
    p_reimp.add_argument("--actor", default="reimport-cli", help="Actor recorded in audit log")
    p_reimp.add_argument("--db", default=None, help="SQLite DB path")
    p_reimp.set_defaults(func=_cmd_import_export)

    p_exp = sub.add_parser("export", help="Export scene annotations to JSON")
    p_exp.add_argument("--out", required=True, help="Output .json file (single scene) or directory")
    p_exp.add_argument("--scene", default=None, help="Scene name or token (omit to export all)")
    p_exp.add_argument("--format", choices=("standard", "nuscenes", "audit"), default="standard")
    p_exp.add_argument("--approved-only", action="store_true", help="Export only approved/exported scenes")
    p_exp.add_argument("--release", action="store_true", help="Transition approved scenes to exported")
    p_exp.add_argument("--actor", default="release-cli", help="Reviewer actor name for --release")
    p_exp.add_argument("--db", default=None, help="SQLite DB path")
    p_exp.set_defaults(func=_cmd_export)

    p_eval = sub.add_parser("eval", help="Offline evaluation of exported JSON against nuScenes GT")
    p_eval.add_argument("--export", required=True, help="Exported JSON file to evaluate")
    p_eval.add_argument("--dataroot", required=True, help="nuScenes dataroot containing GT tables")
    p_eval.add_argument("--version", default="v1.0-mini", help="nuScenes version dir")
    p_eval.add_argument("--iou-gate", type=float, default=None, help="Override per-class BEV IoU gate")
    p_eval.add_argument("--out", default=None, help="Optional output JSON report path")
    p_eval.set_defaults(func=_cmd_eval)

    p_stats = sub.add_parser("stats", help="Print batch and scene workflow/time metrics")
    p_stats.add_argument("--db", default=None, help="SQLite DB path")
    p_stats.set_defaults(func=_cmd_stats)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
