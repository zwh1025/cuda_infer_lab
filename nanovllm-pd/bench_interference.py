"""Task 8 independent calibration: idle import times and active-decode interference.

Example (server, repo root):
  python nanovllm-pd/bench_interference.py --seed 0 \
      --backend cuda --slots 2 --out reports/.../calibration.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for p in (ROOT / "vllm-lab", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

import pd_common as pd  # noqa: E402
from kv_transfer.calibration import (  # noqa: E402
    fit,
    load_calibration,
    make_config_id,
    save_calibration,
)
from pd_engine import DEFAULT_MODEL, PDEngine  # noqa: E402


def read_events_tolerant(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def pct(vals, q):
    vals = sorted(float(v) for v in vals)
    if not vals:
        return None
    i = max(1, min(len(vals), int(math.ceil(q * len(vals)))))
    return vals[i - 1]


def wait_dencode_ready(engine, event_log, rids, timeout_s=120.0,
                       finished=None):
    wanted = set(rids)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for res in engine.poll():
            if finished is not None:
                finished[str(res["req_id"])] = res
        got = {
            str(e.get("rid")) for e in read_events_tolerant(event_log)
            if e.get("event") == "decode_ready" and str(e.get("rid")) in wanted
        }
        if wanted.issubset(got):
            return True
        time.sleep(0.01)
    return False


def pair_steps(recs: list[dict]) -> list[dict]:
    steps = []
    begin = None
    for e in sorted(recs, key=lambda x: x.get("ts_ns", 0)):
        if e.get("event") == "decode_step_begin":
            begin = e["ts_ns"]
        elif e.get("event") == "decode_step_end" and begin is not None:
            steps.append({
                "begin": begin,
                "end": e["ts_ns"],
                "ms": e.get("step_ms"),
            })
            begin = None
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--p-device", type=int, default=0)
    ap.add_argument("--d-device", type=int, default=1)
    ap.add_argument("--backend", choices=["torch", "cuda"], default="cuda")
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--policy", default="fifo")
    ap.add_argument("--blocks", default="1,2,4,8")
    ap.add_argument("--batches", default="0,1,2,4,8")
    ap.add_argument("--idle-repeats", type=int, default=3)
    ap.add_argument("--interference-repeats", type=int, default=2)
    ap.add_argument("--active-prompt-len", type=int, default=128)
    ap.add_argument("--active-output-len", type=int, default=256)
    ap.add_argument("--target-output-len", type=int, default=2)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--p-blocks", type=int, default=128)
    ap.add_argument("--d-blocks", type=int, default=128)
    ap.add_argument("--transfer-port", type=int, default=14950)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    event_log = out_dir / "calibration_events.jsonl"
    if event_log.exists():
        event_log.unlink()
    blocks_list = [int(x) for x in args.blocks.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]

    engine = PDEngine(
        model=args.model,
        block_size=args.block_size,
        p_blocks=args.p_blocks,
        d_blocks=args.d_blocks,
        p_batch_tokens=4096,
        max_model_len=4096,
        p_num_seqs=8,
        d_num_seqs=16,
        transfer_port=args.transfer_port,
        p_device=args.p_device,
        d_device=args.d_device,
        strict_greedy=True,
        event_log=str(event_log),
        slots=args.slots,
        policy=args.policy,
        chunk_blocks=0,
        backend=args.backend,
        transfer_timeout_s=30.0,
    )
    try:
        # warmup JIT / extension load
        w = engine.generate(
            pd.build_prompt_list([128], seed=98765, unique_first=True)[0], 2
        )
        print(f"[warmup] err={w['error']} ttft={w['ttft_ms']:.1f}", flush=True)

        p_ready, d_ready = engine.p_ready, engine.d_ready
        kv_shape = p_ready["kv_shape"]
        try:
            import torch
            dev_names = [
                torch.cuda.get_device_name(args.p_device),
                torch.cuda.get_device_name(args.d_device),
            ]
            device_name = " / ".join(dev_names)
            cap = ".".join(map(str, torch.cuda.get_device_capability(args.p_device)))
        except Exception:  # noqa: BLE001
            device_name = "unknown"
            cap = "unknown"
        meta = {
            "model": args.model,
            "kv_layout": str(list(kv_shape)),
            "dtype": str(p_ready.get("dtype")),
            "backend": args.backend,
            "slots": int(args.slots),
            "policy": args.policy,
            "device_name": device_name,
            "device_uuid": f"{p_ready.get('uuid')},{d_ready.get('uuid')}",
            "capability": cap,
            "block_bytes": int(p_ready["block_bytes"]),
            "block_size": int(args.block_size),
            "layers": int(kv_shape[1]),
            "heads": int(kv_shape[4]),
            "head_dim": int(kv_shape[5]),
            "seed": int(args.seed),
            "active_prompt_len": int(args.active_prompt_len),
            "active_output_len": int(args.active_output_len),
            "target_output_len": int(args.target_output_len),
            "blocks": blocks_list,
            "batches": batches,
            "idle_repeats": int(args.idle_repeats),
            "interference_repeats": int(args.interference_repeats),
            "measured_at_ns": time.time_ns(),
        }
        config_id = make_config_id(meta)
        meta["config_id"] = config_id
        samples: list[dict] = []
        phase_summaries: list[dict] = []

        # ---- phase 0: idle import timing for k blocks (no active decode)
        idle_targets = []
        for k in blocks_list:
            prompts = pd.build_prompt_list(
                [k * args.block_size] * args.idle_repeats,
                seed=args.seed * 1000 + 100 + k, unique_first=True,
            )
            for p in prompts:
                r = engine.generate(p, args.target_output_len)
                idle_targets.append((k, r))
                if r["error"] is None and r["import_ms"] is not None:
                    samples.append({
                        "config_id": config_id, "kind": "idle",
                        "batch": 0, "blocks": k,
                        "import_ms": float(r["import_ms"]),
                        "rid": r["req_id"],
                    })
        print(
            "[idle] " + ", ".join(
                f"k={k}: import_p50={pct([r['import_ms'] for kk, r in idle_targets if kk == k and r['import_ms'] is not None], 0.5):.2f}ms"
                for k in blocks_list
            ),
            flush=True,
        )

        # ---- phases with active decode streams
        for B in batches:
            if B <= 0:
                continue
            active_prompts = pd.build_prompt_list(
                [args.active_prompt_len] * B,
                seed=args.seed * 1000 + 1000 + B, unique_first=True,
            )
            active_rids = [engine.submit(p, args.active_output_len)
                           for p in active_prompts]
            active_results: dict[str, dict] = {}
            ok = wait_dencode_ready(
                engine, event_log, active_rids, timeout_s=120.0,
                finished=active_results,
            )
            if not ok:
                raise TimeoutError(f"active streams not ready for batch={B}")
            # baseline window before any target injection
            t_end = time.time() + 0.25
            while time.time() < t_end:
                for res in engine.poll():
                    rr = str(res["req_id"])
                    if rr in active_rids:
                        active_results[rr] = res
                time.sleep(0.002)

            target_rids: list[tuple[int, str]] = []
            target_results: dict[str, dict] = {}
            for k in blocks_list:
                prompts = pd.build_prompt_list(
                    [k * args.block_size] * args.interference_repeats,
                    seed=args.seed * 1000 + 10000 + B * 100 + k,
                    unique_first=True,
                )
                for p in prompts:
                    rid = engine.submit(p, args.target_output_len)
                    target_rids.append((k, rid))
                    deadline = time.time() + 120
                    done = None
                    while time.time() < deadline:
                        for res in engine.poll():
                            rr = str(res["req_id"])
                            if rr == rid:
                                done = res
                            elif rr in active_rids:
                                active_results[rr] = res
                            else:
                                target_results[rr] = res
                        if done is not None:
                            break
                        time.sleep(0.0005)
                    if done is None:
                        raise TimeoutError(f"target {rid} did not finish")
                    target_results[rid] = done
            # drain active streams
            deadline = time.time() + 120
            while len(active_results) < len(active_rids) and time.time() < deadline:
                for res in engine.poll():
                    rr = str(res["req_id"])
                    if rr in active_rids:
                        active_results[rr] = res
                    else:
                        target_results[rr] = res
                time.sleep(0.002)

            evs = read_events_tolerant(event_log)
            by_rid: dict[str, list[dict]] = {}
            for e in evs:
                by_rid.setdefault(str(e.get("rid")), []).append(e)
            active_steps = []
            for ar in active_rids:
                for step in pair_steps(by_rid.get(ar, [])):
                    if step["ms"] is not None:
                        active_steps.append(step)
            # target import windows: [first_ready, decode_ready]
            windows: list[tuple[int, int, int]] = []
            for k, rid in target_rids:
                recs = by_rid.get(rid, [])
                fr = [e["ts_ns"] for e in recs if e.get("event") == "first_ready"]
                dr = [e["ts_ns"] for e in recs if e.get("event") == "decode_ready"]
                if fr and dr:
                    windows.append((min(fr), max(dr), k))

            def overlaps(step, start, end):
                return step["begin"] < end and start < step["end"]

            baseline_steps = [
                s for s in active_steps
                if not any(overlaps(s, ws, we) for ws, we, _ in windows)
            ]
            if not baseline_steps:
                baseline_steps = active_steps
            base_p95 = pct([s["ms"] for s in baseline_steps], 0.95) if baseline_steps else 0.0
            if baseline_steps:
                samples.append({
                    "config_id": config_id, "kind": "baseline",
                    "batch": B, "blocks": 0,
                    "decode_step_ms": float(base_p95),
                    "n": len(baseline_steps),
                })
            phase = {
                "batch": B,
                "active_ready": len(active_rids),
                "active_done": len(active_results),
                "active_errors": {
                    rid: active_results.get(rid, {}).get("error")
                    for rid in active_rids
                },
                "baseline_steps": len(baseline_steps),
                "baseline_decode_p95_ms": base_p95,
                "blocks": {},
            }
            for k in blocks_list:
                kwindows = [(ws, we) for ws, we, kk in windows if kk == k]
                hit_steps = [
                    s for s in active_steps
                    if any(overlaps(s, ws, we) for ws, we in kwindows)
                ]
                diffs = [max(0.0, s["ms"] - base_p95) for s in hit_steps]
                for diff in diffs:
                    samples.append({
                        "config_id": config_id, "kind": "interference",
                        "batch": B, "blocks": k,
                        "interference_ms": float(diff),
                        "decode_step_ms": float(base_p95),
                    })
                for kk, rid in target_rids:
                    if kk != k:
                        continue
                    r = target_results.get(rid)
                    if r and r["error"] is None and r["import_ms"] is not None:
                        samples.append({
                            "config_id": config_id, "kind": "target_import",
                            "batch": B, "blocks": k,
                            "import_ms": float(r["import_ms"]),
                        })
                inter_p95 = pct(diffs, 0.95) if diffs else None
                imp_vals = [
                    target_results[rid]["import_ms"]
                    for kk, rid in target_rids
                    if kk == k and rid in target_results
                    and target_results[rid]["error"] is None
                    and target_results[rid]["import_ms"] is not None
                ]
                phase["blocks"][str(k)] = {
                    "steps_in_import_windows": len(hit_steps),
                    "interference_p95_ms": inter_p95,
                    "interference_p50_ms": pct(diffs, 0.5) if diffs else None,
                    "target_import_p50_ms": pct(imp_vals, 0.5) if imp_vals else None,
                    "target_import_n": len(imp_vals),
                }
            phase_summaries.append(phase)
            print(
                f"[batch={B}] baseline_p95={base_p95:.2f}ms "
                + " ".join(
                    f"k={k}: I_p95={phase['blocks'][str(k)]['interference_p95_ms']} "
                    f"n={phase['blocks'][str(k)]['steps_in_import_windows']}"
                    for k in blocks_list
                ),
                flush=True,
            )
    finally:
        engine.close()

    table = fit(samples)
    data = save_calibration(out_path, table, meta, samples)
    loaded = load_calibration(out_path, meta)
    summary_path = out_dir / "calibration_summary.json"
    summary_path.write_text(json.dumps({
        "calibration": str(out_path),
        "config_id": config_id,
        "table_id": table.get("table_id"),
        "sample_count": loaded.get("sample_count"),
        "phases": phase_summaries,
        "table": table,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "summary": str(summary_path),
        "table_id": table.get("table_id"),
        "sample_count": loaded.get("sample_count"),
        "phases": phase_summaries,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
