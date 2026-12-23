"""Task 7 V2 pipeline experiment: existing Decode streams + chunked import.

Collects events used to check:
- multiple chunks granted/writeback in flight (double buffering)
- transfer-stream writeback windows overlapping active Decode steps
- active-stream step latency with/without target transfer
"""
from __future__ import annotations

import argparse
import json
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
    if not vals:
        return None
    s = sorted(vals)
    import math
    i = max(1, min(len(s), int(math.ceil(q * len(s)))))
    return s[i - 1]


def wait_event_for(engine, event_log, rids, event, timeout_s=120.0,
                   finished=None):
    wanted = set(rids)
    deadline = time.time() + timeout_s
    seen = set()
    while time.time() < deadline:
        for res in engine.poll():
            if finished is not None:
                finished[str(res["req_id"])] = res
        seen = {
            str(e.get("rid")) for e in read_events_tolerant(event_log)
            if e.get("event") == event and str(e.get("rid")) in wanted
        }
        if wanted.issubset(seen):
            return True
        time.sleep(0.01)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--p-device", type=int, default=0)
    ap.add_argument("--d-device", type=int, default=1)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--policy", default="fifo")
    ap.add_argument("--chunk-blocks", type=int, default=2)
    ap.add_argument("--num-active", type=int, default=4)
    ap.add_argument("--active-prompt-len", type=int, default=128)
    ap.add_argument("--active-output-len", type=int, default=512)
    ap.add_argument("--targets", type=int, default=8)
    ap.add_argument("--target-prompt-len", type=int, default=448)
    ap.add_argument("--target-output-len", type=int, default=24)
    ap.add_argument("--p-blocks", type=int, default=128)
    ap.add_argument("--d-blocks", type=int, default=128)
    ap.add_argument("--transfer-port", type=int, default=14940)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    event_log = out_dir / "events.jsonl"
    if event_log.exists():
        event_log.unlink()
    engine = PDEngine(
        model=args.model,
        block_size=64,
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
        chunk_blocks=args.chunk_blocks,
        backend=args.backend,
        transfer_timeout_s=30.0,
    )
    all_results = []
    target_results = []
    active_results = {}
    active_rids = []
    target_rids = []
    try:
        # warmup (JIT paged prefill/decode + CUDA extension lazy load)
        w = engine.generate(
            pd.build_prompt_list([128], seed=999, unique_first=True)[0], 2
        )
        print(f"[warmup] err={w['error']} ttft={w['ttft_ms']:.1f}", flush=True)

        active_prompts = pd.build_prompt_list(
            [args.active_prompt_len] * args.num_active,
            seed=args.seed + 10, unique_first=True,
        )
        for p in active_prompts:
            rid = engine.submit(p, args.active_output_len)
            active_rids.append(rid)
        ok = wait_event_for(
            engine, event_log, active_rids, "decode_ready",
            timeout_s=120.0, finished=active_results,
        )
        print(f"[active] decode_ready ok={ok} "
              f"active_done={len(active_results)}", flush=True)

        # brief baseline window of active-only decode before injecting targets
        t_base = time.time() + 0.5
        while time.time() < t_base:
            for res in engine.poll():
                active_results[str(res["req_id"])] = res
            time.sleep(0.002)

        target_prompts = pd.build_prompt_list(
            [args.target_prompt_len] * args.targets,
            seed=args.seed + 100, unique_first=True,
        )
        for i, p in enumerate(target_prompts):
            rid = engine.submit(p, args.target_output_len)
            target_rids.append(rid)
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
                        all_results.append(res)
                if done is not None:
                    break
                time.sleep(0.0005)
            if done is None:
                raise TimeoutError(f"target {rid} did not finish")
            target_results.append(done)
            all_results.append(done)
            print(
                f"[target {i + 1}/{args.targets}] rid={rid} err={done['error']} "
                f"ttft={done['ttft_ms']:.1f} first_gap={done['first_gap_ms']} "
                f"import={done['import_ms']} chunks={done['chunks_done']}",
                flush=True,
            )

        # drain active streams
        deadline = time.time() + 120
        while len(active_results) < len(active_rids) and time.time() < deadline:
            for res in engine.poll():
                rr = str(res["req_id"])
                if rr in active_rids:
                    active_results[rr] = res
                else:
                    all_results.append(res)
            time.sleep(0.002)
        print(f"[drain] active done {len(active_results)}/{len(active_rids)}",
              flush=True)
    finally:
        engine.close()

    # ---------------- event analysis
    evs = read_events_tolerant(event_log)
    by_rid: dict[str, list[dict]] = {}
    for e in evs:
        by_rid.setdefault(str(e.get("rid")), []).append(e)

    # active decode step intervals [beg, end)
    # A batch decode step emits one begin/end pair per sequence in the batch.
    # Pair per request first, then deduplicate by (pid, device, begin, end)
    # so summary statistics count real D steps rather than per-request copies.
    raw_active_steps = []
    for rid in active_rids:
        recs = by_rid.get(rid, [])
        begins = {}
        for e in recs:
            if e.get("event") == "decode_step_begin":
                begins[e.get("worker")] = e["ts_ns"]
            elif e.get("event") == "decode_step_end":
                b = begins.pop(e.get("worker"), None)
                if b is not None:
                    raw_active_steps.append({
                        "rid": rid, "begin": b, "end": e["ts_ns"],
                        "ms": e.get("step_ms"),
                        "batch_size": e.get("batch_size"),
                        "pid": e.get("pid"),
                        "device_index": e.get("device_index"),
                        "worker": e.get("worker"),
                    })
    seen_steps = set()
    active_steps = []
    for s in raw_active_steps:
        key = (s.get("pid"), s.get("device_index"), s["begin"], s["end"])
        if key in seen_steps:
            continue
        seen_steps.add(key)
        active_steps.append(s)
    active_steps.sort(key=lambda x: x["begin"])

    target_rows = []
    all_transfer_windows = []
    multi_inflight = 0
    overlap_windows = 0
    overlap_steps = 0
    for rid, r in zip(target_rids, target_results):
        recs = by_rid.get(rid, [])
        grant_ts = sorted(e["ts_ns"] for e in recs if e.get("event") == "grant")
        ack_ts = sorted(e["ts_ns"] for e in recs if e.get("event") == "chunk_ack")
        in_flight_overlap = any(
            i + 1 < len(grant_ts) and grant_ts[i + 1] < ack_ts[i]
            for i in range(len(ack_ts))
        )
        if in_flight_overlap:
            multi_inflight += 1
        # transfer windows are [h2d_begin, h2d_done] (poll_ready time)
        windows = []
        begins = [e["ts_ns"] for e in recs if e.get("event") == "h2d_begin"]
        ends = [e["ts_ns"] for e in recs if e.get("event") == "h2d_done"]
        for b, e in zip(sorted(begins), sorted(ends)):
            windows.append((b, e))
            all_transfer_windows.append((b, e))
        win_overlap = 0
        for wb, we in windows:
            hit = [s for s in active_steps if s["begin"] < we and wb < s["end"]]
            if hit:
                win_overlap += 1
                overlap_steps += len(hit)
        if win_overlap:
            overlap_windows += 1
        target_rows.append({
            "rid": rid,
            "error": r["error"],
            "ttft_ms": r["ttft_ms"],
            "first_gap_ms": r["first_gap_ms"],
            "import_ms": r["import_ms"],
            "chunks_done": r["chunks_done"],
            "grants": r["grants"],
            "grant_ts": grant_ts,
            "ack_ts": ack_ts,
            "multi_inflight_overlap": in_flight_overlap,
            "transfer_windows": windows,
            "transfer_windows_overlapping_active_decode": win_overlap,
        })

    # active step distribution inside vs outside target transfer windows
    def step_in_windows(step):
        for wb, we in all_transfer_windows:
            if step["begin"] < we and wb < step["end"]:
                return True
        return False

    in_win = [s["ms"] for s in active_steps if s["ms"] is not None and step_in_windows(s)]
    out_win = [s["ms"] for s in active_steps if s["ms"] is not None and not step_in_windows(s)]

    summary = {
        "args": vars(args),
        "p_ready": engine.p_ready,
        "d_ready": engine.d_ready,
        "targets": target_rows,
        "active_rids": active_rids,
        "active_done": len(active_results),
        "active_errors": {
            rid: active_results[rid]["error"]
            for rid in active_rids if rid in active_results
        },
        "analysis": {
            "target_count": len(target_rows),
            "targets_with_multi_inflight_grants": multi_inflight,
            "transfer_windows": len(all_transfer_windows),
            "transfer_windows_overlapping_active_step": overlap_windows,
            "overlapping_active_steps": overlap_steps,
            "active_step_total": len(active_steps),
            "active_request_step_observations": len(raw_active_steps),
            "active_step_dedup_key": "pid,device_index,begin,end",
            "active_step_ms_in_transfer_window": {
                "n": len(in_win), "p50": pct(in_win, 0.5),
                "p95": pct(in_win, 0.95),
                "mean": statistics.fmean(in_win) if in_win else None,
                "max": max(in_win) if in_win else None,
            },
            "active_step_ms_outside_transfer_window": {
                "n": len(out_win), "p50": pct(out_win, 0.5),
                "p95": pct(out_win, 0.95),
                "mean": statistics.fmean(out_win) if out_win else None,
                "max": max(out_win) if out_win else None,
            },
        },
        "target_metrics": {
            "ttft_p50": pct([r["ttft_ms"] for r in target_rows], 0.5),
            "first_gap_p50": pct([r["first_gap_ms"] for r in target_rows
                                  if r["first_gap_ms"] is not None], 0.5),
            "import_p50": pct([r["import_ms"] for r in target_results
                               if r["import_ms"] is not None], 0.5),
            "errors": sum(1 for r in target_rows if r["error"] is not None),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "requests.jsonl").open("w", encoding="utf-8") as f:
        for r in target_results + [active_results[k] for k in active_rids
                                   if k in active_results]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({
        "analysis": summary["analysis"],
        "target_metrics": summary["target_metrics"],
        "active_done": summary["active_done"],
    }, indent=2, ensure_ascii=False))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
