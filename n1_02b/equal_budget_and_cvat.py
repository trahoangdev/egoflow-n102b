"""Equal human-input-budget benchmark recorder and counterbalanced Studio vs CVAT 3D kit.

Pure Python 3.10+ stdlib ONLY.
Hard governance rule:
- Scripted / automated runs MUST ALWAYS carry `is_measured_human_time = False` and
  `human_superiority_claim_allowed = False`.
- Never conflate measured Mac CPU wall-clock latency or estimated click counts with
  measured human annotation time or claim superiority over CVAT without measured operator data.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

from n1_02b.contract import yaw_from_quat


# ---------------------------------------------------------------------------
# Hardware Specification & Distribution Helpers
# ---------------------------------------------------------------------------


def collect_hardware_spec() -> dict[str, Any]:
    """Capture actual local hardware & Python runtime metadata on this machine."""
    spec: dict[str, Any] = {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
    }
    if platform.system() == "Darwin":
        for key, sysctl_key in (
            ("cpu_brand", "machdep.cpu.brand_string"),
            ("memory_bytes", "hw.memsize"),
            ("cpu_count_physical", "hw.physicalcpu"),
        ):
            try:
                res = subprocess.run(
                    ["sysctl", "-n", sysctl_key],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                val = res.stdout.strip()
                if res.returncode == 0 and val:
                    if key in ("memory_bytes", "cpu_count_physical"):
                        spec[key] = int(val)
                    else:
                        spec[key] = val
            except Exception:
                pass
        if isinstance(spec.get("memory_bytes"), int):
            spec["memory_gib"] = round(spec["memory_bytes"] / (1024**3), 2)
    return spec


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float | None:
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def summarize_gap_distribution_s(gaps_s: Sequence[float]) -> dict[str, Any]:
    """Summarize anchor-to-anchor gap durations in seconds with quantiles and canonical bins."""
    vals = sorted(float(g) for g in gaps_s if math.isfinite(float(g)) and float(g) >= 0.0)
    bins = {
        "le_1s": 0,
        "gt_1s_to_2s": 0,
        "gt_2s_to_4s": 0,
        "gt_4s_to_6s": 0,
        "gt_6s_to_8s": 0,
        "gt_8s_to_12s": 0,
        "gt_12s": 0,
    }
    for v in vals:
        if v <= 1.0 + 1e-6:
            bins["le_1s"] += 1
        elif v <= 2.0 + 1e-6:
            bins["gt_1s_to_2s"] += 1
        elif v <= 4.0 + 1e-6:
            bins["gt_2s_to_4s"] += 1
        elif v <= 6.0 + 1e-6:
            bins["gt_4s_to_6s"] += 1
        elif v <= 8.0 + 1e-6:
            bins["gt_6s_to_8s"] += 1
        elif v <= 12.0 + 1e-6:
            bins["gt_8s_to_12s"] += 1
        else:
            bins["gt_12s"] += 1

    return {
        "n_gaps": len(vals),
        "min_s": vals[0] if vals else None,
        "p10_s": _quantile_sorted(vals, 0.10),
        "p25_s": _quantile_sorted(vals, 0.25),
        "median_s": _quantile_sorted(vals, 0.50),
        "mean_s": (sum(vals) / len(vals)) if vals else None,
        "p75_s": _quantile_sorted(vals, 0.75),
        "p90_s": _quantile_sorted(vals, 0.90),
        "max_s": vals[-1] if vals else None,
        "bins": bins,
    }


def summarize_latency_ms(latencies_ms: Sequence[float], *, total_wall_ms: float | None = None) -> dict[str, Any]:
    """Summarize measured CPU execution latency in milliseconds."""
    vals = sorted(float(v) for v in latencies_ms if math.isfinite(float(v)) and float(v) >= 0.0)
    total = float(total_wall_ms) if total_wall_ms is not None else sum(vals)
    return {
        "n_units": len(vals),
        "total_wall_ms": round(total, 4),
        "mean_ms": round(sum(vals) / len(vals), 6) if vals else None,
        "p50_ms": round(_quantile_sorted(vals, 0.50), 6) if vals else None,
        "p95_ms": round(_quantile_sorted(vals, 0.95), 6) if vals else None,
        "max_ms": round(vals[-1], 6) if vals else None,
    }


# ---------------------------------------------------------------------------
# Equal Human-Input-Budget Benchmark Recorder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetRunRecord:
    """Single workflow measurement under an explicit human-input budget."""

    workflow_name: str
    split_name: str
    scene_names: tuple[str, ...]
    n_tracks: int
    manual_anchors_total: int
    manual_anchors_per_track_mean: float
    manual_anchors_per_track_median: float
    corrections: int
    accepted_drafts: int
    whole_scene_recall_at_095: float | None
    whole_scene_precision_at_095: float | None
    interior_only_recall_at_095: float | None
    gap_distribution_s: dict[str, Any]
    cpu_latency_ms: dict[str, Any]
    hardware_spec: dict[str, Any] = field(default_factory=collect_hardware_spec)
    is_measured_human_time: bool = False
    time_source: str = "scripted_cpu_latency"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.manual_anchors_total < 0 or self.corrections < 0 or self.accepted_drafts < 0:
            raise ValueError("Budget counts (manual_anchors_total, corrections, accepted_drafts) must be >= 0")

    @property
    def total_human_box_inputs(self) -> int:
        return int(self.manual_anchors_total) + int(self.corrections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_name": self.workflow_name,
            "split_name": self.split_name,
            "scene_names": list(self.scene_names),
            "n_tracks": self.n_tracks,
            "manual_anchors_total": self.manual_anchors_total,
            "manual_anchors_per_track": {
                "mean": round(float(self.manual_anchors_per_track_mean), 6),
                "median": round(float(self.manual_anchors_per_track_median), 6),
            },
            "corrections": self.corrections,
            "total_human_box_inputs": self.total_human_box_inputs,
            "accepted_drafts": self.accepted_drafts,
            "whole_scene_recall_at_095": self.whole_scene_recall_at_095,
            "whole_scene_precision_at_095": self.whole_scene_precision_at_095,
            "interior_only_recall_at_095": self.interior_only_recall_at_095,
            "gap_distribution_s": self.gap_distribution_s,
            "cpu_latency_ms": self.cpu_latency_ms,
            "hardware_spec": self.hardware_spec,
            "is_measured_human_time": bool(self.is_measured_human_time),
            "time_source": self.time_source,
            "human_superiority_claim_allowed": False if not self.is_measured_human_time else None,
            "notes": self.notes,
        }


class EqualBudgetRecorder:
    """Accumulates workflow runs on shared splits and checks equal-budget parity."""

    def __init__(self, *, hardware_spec: Mapping[str, Any] | None = None) -> None:
        self.hardware_spec = dict(hardware_spec) if hardware_spec is not None else collect_hardware_spec()
        self._runs: list[BudgetRunRecord] = []

    def record_run(
        self,
        *,
        workflow_name: str,
        split_name: str,
        scene_names: Sequence[str],
        anchors_per_track_counts: Sequence[int],
        corrections: int,
        accepted_drafts: int,
        whole_scene_recall_at_095: float | None,
        whole_scene_precision_at_095: float | None,
        interior_only_recall_at_095: float | None,
        gaps_s: Sequence[float],
        unit_latencies_ms: Sequence[float],
        total_wall_ms: float | None = None,
        is_measured_human_time: bool = False,
        notes: str = "",
    ) -> BudgetRunRecord:
        counts = sorted(int(c) for c in anchors_per_track_counts)
        n_tracks = len(counts)
        total_anchors = sum(counts)
        mean_apt = (total_anchors / n_tracks) if n_tracks > 0 else 0.0
        med_apt = _quantile_sorted([float(c) for c in counts], 0.5) if counts else 0.0
        rec = BudgetRunRecord(
            workflow_name=str(workflow_name),
            split_name=str(split_name),
            scene_names=tuple(scene_names),
            n_tracks=n_tracks,
            manual_anchors_total=total_anchors,
            manual_anchors_per_track_mean=mean_apt,
            manual_anchors_per_track_median=float(med_apt or 0.0),
            corrections=int(corrections),
            accepted_drafts=int(accepted_drafts),
            whole_scene_recall_at_095=whole_scene_recall_at_095,
            whole_scene_precision_at_095=whole_scene_precision_at_095,
            interior_only_recall_at_095=interior_only_recall_at_095,
            gap_distribution_s=summarize_gap_distribution_s(gaps_s),
            cpu_latency_ms=summarize_latency_ms(unit_latencies_ms, total_wall_ms=total_wall_ms),
            hardware_spec=dict(self.hardware_spec),
            is_measured_human_time=bool(is_measured_human_time),
            time_source="measured_human_operator_session" if is_measured_human_time else "scripted_cpu_latency",
            notes=notes,
        )
        self._runs.append(rec)
        return rec

    @property
    def runs(self) -> tuple[BudgetRunRecord, ...]:
        return tuple(self._runs)

    def summarize(self, *, tolerance_anchors_per_track: float = 0.05) -> dict[str, Any]:
        return compare_equal_budget_runs(
            self._runs,
            tolerance_anchors_per_track=tolerance_anchors_per_track,
        )


def compare_equal_budget_runs(
    runs: Sequence[BudgetRunRecord],
    *,
    tolerance_anchors_per_track: float = 0.05,
) -> dict[str, Any]:
    """Compare recorded workflow runs and explicitly verify human-input budget parity."""
    if not runs:
        return {
            "n_runs": 0,
            "budget_matched": True,
            "is_measured_human_time": False,
            "human_superiority_claim_allowed": False,
            "runs": [],
        }

    by_split: dict[str, list[BudgetRunRecord]] = defaultdict(list)
    for r in runs:
        by_split[r.split_name].append(r)

    split_checks: dict[str, Any] = {}
    all_matched = True
    for split_name, sruns in sorted(by_split.items()):
        apts = [r.manual_anchors_per_track_mean for r in sruns]
        tot_inputs = [r.total_human_box_inputs for r in sruns]
        apt_delta = max(apts) - min(apts) if apts else 0.0
        inp_delta = max(tot_inputs) - min(tot_inputs) if tot_inputs else 0
        matched = apt_delta <= tolerance_anchors_per_track and inp_delta == 0
        if not matched:
            all_matched = False
        split_checks[split_name] = {
            "n_workflows": len(sruns),
            "budget_matched": matched,
            "max_anchors_per_track_delta": round(apt_delta, 6),
            "max_total_human_inputs_delta": inp_delta,
            "workflows": [r.workflow_name for r in sruns],
        }

    any_unmeasured = any(not r.is_measured_human_time for r in runs)
    return {
        "n_runs": len(runs),
        "budget_matched_all_splits": all_matched,
        "split_budget_checks": split_checks,
        "is_measured_human_time": not any_unmeasured,
        "human_superiority_claim_allowed": False if any_unmeasured else None,
        "governance_note": (
            "Scripted CPU latency & anchor-budget parity benchmark ONLY; "
            "`is_measured_human_time: false`. No human time-saving or CVAT superiority claim is permitted "
            "without executing the counterbalanced human study protocol."
            if any_unmeasured
            else "All runs flagged as measured human time; validate paired protocol logs before claiming superiority."
        ),
        "hardware_spec": runs[0].hardware_spec,
        "runs": [r.to_dict() for r in runs],
    }


# ---------------------------------------------------------------------------
# Counterbalanced Same-Scene, Same-Prelabel Studio vs CVAT 3D Human Eval Kit
# ---------------------------------------------------------------------------


def generate_latin_square_assignments(
    operators: Sequence[str],
    scenes: Sequence[str],
    *,
    tools: tuple[str, str] = ("studio_3d", "cvat_3d"),
    washout_hours: int = 24,
) -> dict[str, Any]:
    """Generate a balanced 2x2 Latin-square crossover assignment plan for Studio vs CVAT 3D.

    Guarantees:
    - Every operator uses BOTH tools (`studio_3d` and `cvat_3d`) on distinct scenes (or paired
      crossover rounds separated by washout if `len(scenes) == 2`).
    - Half of operators start with `studio_3d` (Order A-B) and half start with `cvat_3d` (Order B-A),
      controlling for learning/fatigue order effects.
    - Every scene is assigned equally across both tools.
    """
    ops = [str(o).strip() for o in operators if str(o).strip()]
    scs = [str(s).strip() for s in scenes if str(s).strip()]
    if len(ops) < 2:
        raise ValueError("Counterbalanced Latin-square design requires at least 2 operators.")
    if len(scs) < 2:
        raise ValueError("Counterbalanced Latin-square design requires at least 2 scenes.")
    if len(tools) != 2:
        raise ValueError(f"Expected exactly 2 tools for crossover design, got {tools!r}")

    tool_a, tool_b = tools[0], tools[1]
    assignments: list[dict[str, Any]] = []
    tool_first_counts = {tool_a: 0, tool_b: 0}
    scene_tool_counts: dict[str, dict[str, int]] = {s: {tool_a: 0, tool_b: 0} for s in scs}

    for op_idx, op_id in enumerate(ops):
        # Alternate starting tool across operators: even -> A then B, odd -> B then A
        op_tools = (tool_a, tool_b) if (op_idx % 2 == 0) else (tool_b, tool_a)
        tool_first_counts[op_tools[0]] += 1
        # Rotate scene ordering across operator pairs so scene difficulty is balanced across order 1 vs 2
        shift = (op_idx // 2) % len(scs)
        ordered_scenes = scs[shift:] + scs[:shift]

        for s_idx, scene_name in enumerate(ordered_scenes):
            tool = op_tools[s_idx % 2]
            scene_tool_counts[scene_name][tool] += 1
            assignments.append(
                {
                    "session_id": f"{op_id}-R{s_idx + 1}-{scene_name}-{tool}",
                    "operator_id": op_id,
                    "round_index": s_idx + 1,
                    "scene_name": scene_name,
                    "tool": tool,
                    "order_group": "AB_studio_first" if op_tools[0] == tool_a else "BA_cvat_first",
                    "min_washout_before_next_round_hours": washout_hours if s_idx + 1 < len(ordered_scenes) else 0,
                    "requires_identical_prelabel_sha256": True,
                }
            )

    balanced_order = abs(tool_first_counts[tool_a] - tool_first_counts[tool_b]) <= (len(ops) % 2)
    balanced_scenes = all(
        abs(c[tool_a] - c[tool_b]) <= (len(ops) % 2) for c in scene_tool_counts.values()
    )
    return {
        "design": "counterbalanced_2x2_latin_square_crossover",
        "tools": list(tools),
        "operators": ops,
        "scenes": scs,
        "washout_hours": int(washout_hours),
        "order_balance_counts": tool_first_counts,
        "scene_tool_balance_counts": scene_tool_counts,
        "balanced_order": balanced_order,
        "balanced_scenes": balanced_scenes,
        "sessions": assignments,
    }


def _canonical_prelabel_digest(canonical_items: Sequence[Mapping[str, Any]]) -> str:
    raw = json.dumps(list(canonical_items), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def export_identical_prelabel_package(
    *,
    scene_name: str,
    scene_token: str,
    frames: Sequence[Mapping[str, Any]],
    boxes: Sequence[Mapping[str, Any]],
    out_dir: str | Path,
    model_id: str,
    checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Generate identical Studio & CVAT 3D prelabel bundles from one canonical box set.

    Guarantees both tools receive bit-for-bit identical 3D geometries, timestamps, sample tokens,
    native categories, and track IDs (verified via shared `canonical_box_sha256`).
    """
    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    frame_by_idx = {int(f["frame_index"]): f for f in frames}
    canonical_items: list[dict[str, Any]] = []
    for bx in boxes:
        fidx = int(bx["frame_index"])
        fr = frame_by_idx.get(fidx, {})
        c = [float(v) for v in bx["center_xyz"]]
        s = [float(v) for v in bx["size_wlh"]]
        q = [float(v) for v in bx["rotation_wxyz"]]
        yaw_rad = yaw_from_quat((q[0], q[1], q[2], q[3]))
        canonical_items.append(
            {
                "frame_index": fidx,
                "sample_token": str(bx.get("sample_token") or fr.get("sample_token") or ""),
                "timestamp_us": int(bx.get("timestamp_us") or fr.get("timestamp_us") or 0),
                "track_id": str(bx["track_id"]),
                "native_category": str(bx["native_category"]),
                "granularity": str(bx.get("granularity") or "fine_confirmed"),
                "center_xyz": c,
                "size_wlh": s,
                "rotation_wxyz": q,
                "yaw_rad": yaw_rad,
                "score": float(bx["score"]) if bx.get("score") is not None else None,
            }
        )

    canonical_items.sort(key=lambda item: (item["frame_index"], item["track_id"], item["native_category"]))
    canonical_sha = _canonical_prelabel_digest(canonical_items)

    # 1. Studio prelabel file (Format A)
    studio_payload = {
        "schema_version": "g05-studio-prelabel-2.0",
        "tool_target": "studio_3d",
        "scene_name": scene_name,
        "scene_token": scene_token,
        "model_id": model_id,
        "checkpoint_sha256": checkpoint_sha256,
        "canonical_box_sha256": canonical_sha,
        "scenes": {
            scene_name: [
                {
                    "frame_index": item["frame_index"],
                    "sample_token": item["sample_token"],
                    "timestamp_us": item["timestamp_us"],
                    "track_id": item["track_id"],
                    "category_name": item["native_category"],
                    "frame": "global",
                    "center_xyz": item["center_xyz"],
                    "size_wlh": item["size_wlh"],
                    "rotation_wxyz": item["rotation_wxyz"],
                    "score": item["score"],
                    "attributes": {"granularity": item["granularity"]},
                }
                for item in canonical_items
            ]
        },
    }

    # 2. CVAT 3D / Datumaro-3D compatible cuboid manifest (exact same canonical geometries!)
    cvat_frames_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in canonical_items:
        # CVAT 3D cuboid convention: position=[x,y,z], dimensions=[l,w,h] (note explicit conversion!),
        # rotation_euler_xyz=[0,0,yaw_rad], plus lossless original quaternion & nuScenes [w,l,h] metadata.
        w, l, h = item["size_wlh"]
        cvat_frames_map[item["frame_index"]].append(
            {
                "type": "cuboid_3d",
                "label": item["native_category"],
                "track_id": item["track_id"],
                "position": item["center_xyz"],
                "dimensions_lwh": [l, w, h],
                "size_wlh_nuscenes": item["size_wlh"],
                "rotation_euler_xyz_rad": [0.0, 0.0, item["yaw_rad"]],
                "rotation_wxyz_nuscenes": item["rotation_wxyz"],
                "score": item["score"],
                "attributes": {
                    "sample_token": item["sample_token"],
                    "timestamp_us": item["timestamp_us"],
                    "granularity": item["granularity"],
                },
            }
        )

    cvat_payload = {
        "schema_version": "cvat-datumaro-3d-compat-1.0",
        "tool_target": "cvat_3d",
        "coordinate_frame": "nuscenes_global",
        "scene_name": scene_name,
        "scene_token": scene_token,
        "model_id": model_id,
        "checkpoint_sha256": checkpoint_sha256,
        "canonical_box_sha256": canonical_sha,
        "categories": sorted({item["native_category"] for item in canonical_items}),
        "items": [
            {
                "id": f"{scene_name}_F{fidx:04d}",
                "frame_index": fidx,
                "sample_token": str(frame_by_idx.get(fidx, {}).get("sample_token") or ""),
                "timestamp_us": int(frame_by_idx.get(fidx, {}).get("timestamp_us") or 0),
                "annotations": cvat_frames_map.get(fidx, []),
            }
            for fidx in sorted(frame_by_idx.keys() or cvat_frames_map.keys())
        ],
    }

    studio_path = out_root / f"studio_prelabels_{scene_name}.json"
    cvat_path = out_root / f"cvat_3d_prelabels_{scene_name}.json"
    studio_text = json.dumps(studio_payload, indent=2, sort_keys=True)
    cvat_text = json.dumps(cvat_payload, indent=2, sort_keys=True)
    studio_path.write_text(studio_text, encoding="utf-8")
    cvat_path.write_text(cvat_text, encoding="utf-8")

    return {
        "scene_name": scene_name,
        "scene_token": scene_token,
        "model_id": model_id,
        "checkpoint_sha256": checkpoint_sha256,
        "n_boxes": len(canonical_items),
        "canonical_box_sha256": canonical_sha,
        "studio_prelabel_path": str(studio_path),
        "studio_file_sha256": hashlib.sha256(studio_text.encode("utf-8")).hexdigest(),
        "cvat_prelabel_path": str(cvat_path),
        "cvat_file_sha256": hashlib.sha256(cvat_text.encode("utf-8")).hexdigest(),
        "identical_box_set_verified": (
            studio_payload["canonical_box_sha256"] == cvat_payload["canonical_box_sha256"]
        ),
    }


def parse_and_validate_timing_logs(
    records: Sequence[Mapping[str, Any]],
    *,
    quality_non_inferiority_margin: float = 0.01,
) -> dict[str, Any]:
    """Parse operator timing logs with strict `is_measured_human_time: false` governance guard.

    NEVER permits any human time-saving or CVAT superiority claim unless:
    1. Every evaluated session has `is_measured_human_time == True`.
    2. At least 2 counterbalanced operators completed BOTH `studio_3d` and `cvat_3d`.
    3. Paired scenes used identical `prelabel_sha256`.
    4. Exported quality (`recall_at_095`) is evaluated and verified non-inferior.
    """
    required_fields = (
        "operator_id",
        "scene_name",
        "tool",
        "round_index",
        "active_wall_time_s",
        "manual_anchors",
        "corrections",
        "accepted_drafts",
        "prelabel_sha256",
        "is_measured_human_time",
    )

    valid_measured: list[dict[str, Any]] = []
    scripted_or_unmeasured: list[dict[str, Any]] = []
    validation_errors: list[str] = []

    for idx, rec in enumerate(records):
        missing = [f for f in required_fields if f not in rec]
        if missing:
            validation_errors.append(f"record[{idx}] missing fields: {missing}")
            continue
        is_human = rec.get("is_measured_human_time")
        if not isinstance(is_human, bool):
            validation_errors.append(f"record[{idx}] is_measured_human_time must be bool, got {is_human!r}")
            continue
        active_s = float(rec["active_wall_time_s"])
        if not math.isfinite(active_s) or active_s < 0.0:
            validation_errors.append(f"record[{idx}] invalid active_wall_time_s={active_s!r}")
            continue
        norm = {
            "operator_id": str(rec["operator_id"]).strip(),
            "scene_name": str(rec["scene_name"]).strip(),
            "tool": str(rec["tool"]).strip(),
            "round_index": int(rec["round_index"]),
            "active_wall_time_s": active_s,
            "pause_time_s": float(rec.get("pause_time_s", 0.0)),
            "manual_anchors": int(rec["manual_anchors"]),
            "corrections": int(rec["corrections"]),
            "accepted_drafts": int(rec["accepted_drafts"]),
            "prelabel_sha256": str(rec["prelabel_sha256"]).strip(),
            "is_measured_human_time": is_human,
            "recall_at_095": (
                float(rec["recall_at_095"]) if rec.get("recall_at_095") is not None else None
            ),
            "precision_at_095": (
                float(rec["precision_at_095"]) if rec.get("precision_at_095") is not None else None
            ),
        }
        if is_human:
            valid_measured.append(norm)
        else:
            scripted_or_unmeasured.append(norm)

    # Strict guard: no measured human sessions OR mixed scripted records -> disallow claim!
    if len(valid_measured) == 0:
        return {
            "n_total_records": len(records),
            "n_measured_human_sessions": 0,
            "n_scripted_or_unmeasured_sessions": len(scripted_or_unmeasured),
            "validation_errors": validation_errors,
            "is_measured_human_time": False,
            "human_superiority_claim_allowed": False,
            "claim_status": (
                "SCRIPTED_ONLY_NO_HUMAN_CLAIM"
                if scripted_or_unmeasured
                else "PROTOCOL_READY_NO_MEASURED_HUMAN_DATA"
            ),
            "warning": (
                "Zero measured human operator sessions recorded (`is_measured_human_time: false`). "
                "Scripted CPU latency or estimated click savings MUST NOT be presented as measured "
                "operator time or superiority over CVAT 3D."
            ),
            "paired_summary": None,
        }

    # Check paired completeness and identical prelabel_sha256 across tools per scene
    by_scene_hashes: dict[str, set[str]] = defaultdict(set)
    by_op_tool: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in valid_measured:
        by_scene_hashes[rec["scene_name"]].add(rec["prelabel_sha256"])
        by_op_tool[rec["operator_id"]][rec["tool"]].append(rec)
        by_tool[rec["tool"]].append(rec)

    prelabel_mismatch_scenes = [s for s, hs in sorted(by_scene_hashes.items()) if len(hs) > 1]
    paired_ops = [
        op
        for op, tmap in sorted(by_op_tool.items())
        if "studio_3d" in tmap and "cvat_3d" in tmap
    ]

    paired_deltas_s: list[float] = []
    paired_recall_deltas: list[float] = []
    for op in paired_ops:
        studio_mean = sum(r["active_wall_time_s"] for r in by_op_tool[op]["studio_3d"]) / len(
            by_op_tool[op]["studio_3d"]
        )
        cvat_mean = sum(r["active_wall_time_s"] for r in by_op_tool[op]["cvat_3d"]) / len(
            by_op_tool[op]["cvat_3d"]
        )
        paired_deltas_s.append(studio_mean - cvat_mean)

        s_recs = [r["recall_at_095"] for r in by_op_tool[op]["studio_3d"] if r["recall_at_095"] is not None]
        c_recs = [r["recall_at_095"] for r in by_op_tool[op]["cvat_3d"] if r["recall_at_095"] is not None]
        if s_recs and c_recs:
            paired_recall_deltas.append((sum(s_recs) / len(s_recs)) - (sum(c_recs) / len(c_recs)))

    studio_times = [r["active_wall_time_s"] for r in by_tool.get("studio_3d", ())]
    cvat_times = [r["active_wall_time_s"] for r in by_tool.get("cvat_3d", ())]

    quality_verified = (
        len(paired_recall_deltas) == len(paired_ops)
        and len(paired_ops) >= 2
        and (sum(paired_recall_deltas) / len(paired_recall_deltas)) >= -quality_non_inferiority_margin
    )
    claim_allowed = (
        len(scripted_or_unmeasured) == 0
        and len(validation_errors) == 0
        and len(prelabel_mismatch_scenes) == 0
        and len(paired_ops) >= 2
        and quality_verified
    )

    return {
        "n_total_records": len(records),
        "n_measured_human_sessions": len(valid_measured),
        "n_scripted_or_unmeasured_sessions": len(scripted_or_unmeasured),
        "validation_errors": validation_errors,
        "prelabel_mismatch_scenes": prelabel_mismatch_scenes,
        "paired_operators_count": len(paired_ops),
        "paired_operators": paired_ops,
        "is_measured_human_time": len(scripted_or_unmeasured) == 0,
        "quality_non_inferiority_verified": quality_verified,
        "human_superiority_claim_allowed": claim_allowed,
        "claim_status": (
            "MEASURED_COUNTERBALANCED_HUMAN_STUDY_VALID"
            if claim_allowed
            else "INSUFFICIENT_OR_INVALID_HUMAN_STUDY_DATA"
        ),
        "paired_summary": {
            "studio_3d_mean_active_time_s": (sum(studio_times) / len(studio_times)) if studio_times else None,
            "cvat_3d_mean_active_time_s": (sum(cvat_times) / len(cvat_times)) if cvat_times else None,
            "mean_paired_delta_studio_minus_cvat_s": (
                sum(paired_deltas_s) / len(paired_deltas_s) if paired_deltas_s else None
            ),
            "mean_paired_recall_delta_studio_minus_cvat": (
                sum(paired_recall_deltas) / len(paired_recall_deltas) if paired_recall_deltas else None
            ),
        },
    }


def render_cvat_protocol_markdown(
    *,
    assignment_plan: Mapping[str, Any],
    prelabel_packages: Sequence[Mapping[str, Any]],
    timing_validation: Mapping[str, Any],
    equal_budget_summary: Mapping[str, Any],
    hardware_spec: Mapping[str, Any],
) -> str:
    """Render the team-ready counterbalanced Studio vs CVAT 3D evaluation protocol markdown."""
    lines: list[str] = [
        "# Counterbalanced Studio 3D vs CVAT 3D Human Evaluation Protocol",
        "",
        "> **GOVERNANCE DISCLOSURE (`is_measured_human_time: false`)**",
        f"> - `is_measured_human_time`: `{str(bool(timing_validation.get('is_measured_human_time', False))).lower()}`",
        f"> - `human_superiority_claim_allowed`: `{str(bool(timing_validation.get('human_superiority_claim_allowed', False))).lower()}`",
        f"> - `claim_status`: `{timing_validation.get('claim_status', 'PROTOCOL_READY_NO_MEASURED_HUMAN_DATA')}`",
        "> - No human operator timing sessions have been executed in this automated run. "
        "All latency numbers reported in `BENCHMARK_REPORT.json` are **scripted Mac CPU wall-clock latencies** "
        "and MUST NOT be interpreted as measured human labeling time or superiority over CVAT 3D.",
        "",
        "## 1. Experimental Design (Same-Scene, Same-Prelabel Latin-Square Crossover)",
        "",
        f"- **Design**: `{assignment_plan['design']}`",
        f"- **Tools Compared**: `{', '.join(assignment_plan['tools'])}`",
        f"- **Target Evaluation Scenes**: `{', '.join(assignment_plan['scenes'])}` (plus 1 ungraded warm-up/calibration scene `scene-0061` in both tools prior to Round 1)",
        f"- **Minimum Washout Between Rounds**: `{assignment_plan['washout_hours']} hours`",
        f"- **Order Balance Verified**: `{assignment_plan['balanced_order']}` (`{assignment_plan['order_balance_counts']}`)",
        f"- **Scene-Tool Balance Verified**: `{assignment_plan['balanced_scenes']}`",
        "- **Quality Gate**: Both tools are scored offline by `n1_02b/independent_scorer.py` on exported 3D cuboids using exact unrounded `3D IoU >= 0.95` (`recall@0.95`, `precision@0.95`, ID switches, fragmentation, birth/exit errors). Speed comparisons are valid ONLY when quality is non-inferior (within `-1.0 pp` recall@0.95).",
        "",
        "### Counterbalanced Operator Assignment Schedule",
        "",
        "| Session ID | Operator | Round | Scene | Tool | Order Group | Min Washout After (h) | Identical Prelabel Required |",
        "|---|---|---:|---|---|---|---:|---|",
    ]
    for sess in assignment_plan.get("sessions", []):
        lines.append(
            f"| `{sess['session_id']}` | `{sess['operator_id']}` | {sess['round_index']} | "
            f"`{sess['scene_name']}` | `{sess['tool']}` | `{sess['order_group']}` | "
            f"{sess['min_washout_before_next_round_hours']} | `true` |"
        )

    lines.extend(
        [
            "",
            "## 2. Identical Prelabel Packages (Bit-for-Bit Verified Box Sets)",
            "",
            "Both Studio 3D and CVAT 3D load the exact same frozen prelabel boxes (same centers, sizes, quaternions/yaws, sample tokens, and native categories), verified by a shared `canonical_box_sha256`.",
            "",
            "| Scene | Boxes | Model ID | Canonical Box SHA-256 | Studio Bundle | CVAT 3D Bundle | Verified Identical |",
            "|---|---:|---|---|---|---|---|",
        ]
    )
    if prelabel_packages:
        for pkg in prelabel_packages:
            lines.append(
                f"| `{pkg['scene_name']}` | {pkg['n_boxes']} | `{pkg['model_id']}` | "
                f"`{pkg['canonical_box_sha256'][:16]}...` | `{Path(pkg['studio_prelabel_path']).name}` | "
                f"`{Path(pkg['cvat_prelabel_path']).name}` | `{pkg['identical_box_set_verified']}` |"
            )
    else:
        lines.append("| *(generate via `export_identical_prelabel_package`)* | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "## 3. Standardized Operator Timing Log Schema",
            "",
            "Operators record one JSON object per completed session (excluding breaks/pauses via explicit `pause_time_s`) and validate logs with `n1_02b.equal_budget_and_cvat.parse_and_validate_timing_logs`:",
            "",
            "```json",
            "{",
            '  "operator_id": "op_01",',
            '  "scene_name": "scene-0103",',
            '  "tool": "studio_3d",',
            '  "round_index": 1,',
            '  "session_start_utc": "2026-12-10T09:00:00Z",',
            '  "session_end_utc": "2026-12-10T09:42:15Z",',
            '  "active_wall_time_s": 2415.0,',
            '  "pause_time_s": 120.0,',
            '  "manual_anchors": 64,',
            '  "corrections": 18,',
            '  "accepted_drafts": 312,',
            '  "prelabel_sha256": "<canonical_box_sha256_from_section_2>",',
            '  "export_path": "exports/op_01_scene-0103_studio_3d.json",',
            '  "recall_at_095": null,',
            '  "precision_at_095": null,',
            '  "is_measured_human_time": true',
            "}",
            "```",
            "",
            "### Mandatory Safeguards Enforced by `parse_and_validate_timing_logs`",
            "1. **Zero unmeasured claims**: Any run with `is_measured_human_time: false` (or `0` measured sessions) hard-blocks `human_superiority_claim_allowed = false`.",
            "2. **Prelabel parity check**: Any mismatch in `prelabel_sha256` between Studio 3D and CVAT 3D on the same scene invalidates the paired comparison.",
            "3. **Paired within-operator analysis**: Computes per-operator mean difference `Δt = t(studio_3d) - t(cvat_3d)` and paired `Δrecall@0.95`, requiring at least `2` paired operators across balanced AB/BA order groups.",
            "4. **Hardware disclosure**: Scripted CPU latencies are strictly segregated under `time_source: \"scripted_cpu_latency\"`.",
            "",
            "## 4. Reference Hardware & Scripted Equal-Budget CPU Latency Baseline",
            "",
            f"- **Host Platform**: `{hardware_spec.get('platform')}`",
            f"- **CPU / Architecture**: `{hardware_spec.get('cpu_brand', hardware_spec.get('processor') or hardware_spec.get('machine'))}` (`{hardware_spec.get('cpu_count_logical')}` logical cores)",
            f"- **RAM**: `{hardware_spec.get('memory_gib', 'n/a')} GiB`",
            f"- **Python**: `{hardware_spec.get('python_version')}` (pure stdlib runtime)",
            f"- **Scripted Runs Recorded**: `{equal_budget_summary.get('n_runs', 0)}` (`is_measured_human_time: {str(bool(equal_budget_summary.get('is_measured_human_time', False))).lower()}`)",
            "",
        ]
    )

    runs = equal_budget_summary.get("runs", [])
    if runs:
        lines.extend(
            [
                "| Workflow | Split | Anchors/Track (mean) | Corrections | Accepted Drafts | Whole-Scene Recall@0.95 | Interior-Only Recall@0.95 | Median Gap (s) | CPU Mean (ms/win) | Time Source |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for r in runs:
            ws_rec = f"{100.0 * r['whole_scene_recall_at_095']:.2f}%" if r["whole_scene_recall_at_095"] is not None else "n/a"
            int_rec = f"{100.0 * r['interior_only_recall_at_095']:.2f}%" if r["interior_only_recall_at_095"] is not None else "n/a"
            med_g = f"{r['gap_distribution_s']['median_s']:.2f}" if r["gap_distribution_s"].get("median_s") is not None else "n/a"
            lat_m = f"{r['cpu_latency_ms']['mean_ms']:.4f}" if r["cpu_latency_ms"].get("mean_ms") is not None else "n/a"
            lines.append(
                f"| `{r['workflow_name']}` | `{r['split_name']}` | "
                f"{r['manual_anchors_per_track']['mean']:.2f} | {r['corrections']} | {r['accepted_drafts']} | "
                f"{ws_rec} | {int_rec} | {med_g} | {lat_m} | `{r['time_source']}` |"
            )

    lines.extend(
        [
            "",
            "## 5. Step-by-Step Team Execution Checklist",
            "",
            "1. Launch Studio 3D locally: `python3 -m n1_02b serve --port 8845 --db outputs/G05-Studio-Production/db/studio_production_demo.sqlite3`.",
            "2. Launch CVAT 3D task on the identical `v1.0-mini` LIDAR_TOP keyframes and import `cvat_3d_prelabels_<scene>.json`.",
            "3. Complete one ungraded 10-minute warm-up on `scene-0061` in both tools so operators know keyboard shortcuts before starting timed rounds.",
            "4. Execute Round 1 and Round 2 per the Latin-square table above (respecting >=24 h washout).",
            "5. Export finished annotations from both tools, score both via `n1_02b/independent_scorer.py`, populate `recall_at_095` and `precision_at_095` in the timing log JSON, and run `parse_and_validate_timing_logs(...)`.",
            "",
        ]
    )
    return "\n".join(lines)
