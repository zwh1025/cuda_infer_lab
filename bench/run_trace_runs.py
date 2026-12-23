"""Run multiple fixed-arrival traces on one PDEngine configuration.

Reuses one engine startup across traces and archives each trace under
``<run-root>/runs/<tag>/<workload>-s<seed>/`` with the standard files:
config.json, metrics.json, requests.jsonl, events.jsonl, decisions.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "vllm-lab", ROOT / "nanovllm-pd"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench import pd_trace  # noqa: E402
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--policy", default="fifo")
    ap.add_argument("--chunk-blocks", type=int, default=0)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--max-inflight", type=int, default=8)
    ap.add_argument("--request-timeout", type=float, default=60.0)
    ap.add_argument("--slo-ttft-ms", type=float, default=1000.0)
    ap.add_argument("--slo-itl-ms", type=float, default=50.0)
    ap.add_argument("--p-device", type=int, default=0)
    ap.add_argument("--d-device", type=int, default=1)
    ap.add_argument("--p-blocks", type=int, default=128)
    ap.add_argument("--d-blocks", type=int, default=128)
    ap.add_argument("--p-batch-tokens", type=int, default=4096)
    ap.add_argument("--p-seqs", type=int, default=8)
    ap.add_argument("--d-seqs", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--transfer-port", type=int, default=14960)
    ap.add_argument("--warmup", type=int, default=1)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    out_base = run_root / "runs" / args.tag
    out_base.mkdir(parents=True, exist_ok=True)
    event_log = out_base / f"_all_events_{args.tag}.jsonl"
    if event_log.exists():
        event_log.unlink()
    engine = PDEngine(
        model=args.model,
        block_size=args.block_size,
        p_blocks=args.p_blocks,
        d_blocks=args.d_blocks,
        p_batch_tokens=args.p_batch_tokens,
        max_model_len=args.max_model_len,
        p_num_seqs=args.p_seqs,
        d_num_seqs=args.d_seqs,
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
    all_runs = []
    try:
        if args.warmup > 0:
            import pd_common as pd
            warm = pd.build_prompt_list(
                [128] * args.warmup, seed=777777, unique_first=True
            )
            for wp in warm:
                r = engine.generate(wp, 2)
                print(f"[warmup] rid={r['req_id']} err={r['error']} "
                      f"ttft={r['ttft_ms']:.1f}", flush=True)
        for tf in args.traces:
            tp = Path(tf)
            trace = pd_trace.read_trace(tp)
            sha = pd_trace.trace_sha256(tp)
            trace_meta = {
                "workload": trace[0].get("workload") if trace else None,
                "seed": trace[0].get("seed") if trace else None,
                "qps": trace[0].get("qps") if trace else None,
                "requests": len(trace),
            }
            wl = trace_meta["workload"] or "unknown"
            seed = trace_meta["seed"]
            run_dir = out_base / f"{wl}-s{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            result = engine.run_trace(
                trace,
                max_inflight=args.max_inflight,
                request_timeout_s=args.request_timeout,
                slo_ttft_ms=args.slo_ttft_ms,
                slo_itl_ms=args.slo_itl_ms,
            )
            results = result["results"]
            internal_rids = {str(r.get("req_id")) for r in results}
            evs = read_events_tolerant(event_log)
            run_evs = [
                e for e in evs if str(e.get("rid")) in internal_rids
            ]
            with (run_dir / "events.jsonl").open("w", encoding="utf-8") as f:
                for e in run_evs:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            with (run_dir / "requests.jsonl").open("w", encoding="utf-8") as f:
                for r in results:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            (run_dir / "decisions.jsonl").write_text("", encoding="utf-8")
            config = {
                "tag": args.tag,
                "system": "self_pd",
                "model": args.model,
                "policy": args.policy,
                "chunk_blocks": args.chunk_blocks,
                "slots": args.slots,
                "backend": args.backend,
                "max_inflight": args.max_inflight,
                "request_timeout_s": args.request_timeout,
                "slo_ttft_ms": args.slo_ttft_ms,
                "slo_itl_ms": args.slo_itl_ms,
                "warmup_requests": args.warmup,
                "warmup_included": False,
                "trace": str(tp),
                "trace_sha256": sha,
                "trace_meta": trace_meta,
                "workload": wl,
                "seed": seed,
                "qps": trace_meta["qps"],
                "block_size": args.block_size,
                "max_model_len": args.max_model_len,
                "p_blocks": args.p_blocks,
                "d_blocks": args.d_blocks,
                "p_batch_tokens": args.p_batch_tokens,
                "p_seqs": args.p_seqs,
                "d_seqs": args.d_seqs,
                "strict_greedy": True,
                "reuse_prefix": False,
                "devices": {"p": args.p_device, "d": args.d_device},
                "engine": {
                    "p_ready": engine.p_ready,
                    "d_ready": engine.d_ready,
                },
                "wall_s_runner": result.get("wall_s"),
                "elapsed_s": time.time() - t0,
                "is_baseline": False,
            }
            metrics = {k: v for k, v in result.items() if k != "results"}
            metrics["tag"] = args.tag
            metrics["system"] = "self_pd"
            metrics["trace_sha256"] = sha
            metrics["workload"] = wl
            metrics["seed"] = seed
            metrics["qps"] = trace_meta["qps"]
            (run_dir / "config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (run_dir / "metrics.json").write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            summary_row = {
                "tag": args.tag, "workload": wl, "seed": seed,
                "trace_sha256": sha,
                "planned": len(trace),
                "completed": result.get("completed"),
                "passed": result.get("slo_pass"),
                "goodput": result.get("goodput_req_s"),
                "first_gap_p50": result.get("first_gap_p50_ms"),
                "first_gap_p99": result.get("first_gap_p99_ms"),
                "steady_itl_p99": result.get("steady_itl_p99_ms"),
                "wall_s": result.get("wall_s"),
                "error_breakdown": result.get("errors"),
                "run_dir": str(run_dir),
                "elapsed_s": time.time() - t0,
            }
            all_runs.append(summary_row)
            print(json.dumps(summary_row, ensure_ascii=False), flush=True)
            time.sleep(0.2)
    finally:
        engine.close()
    (out_base / f"summary_{args.tag}.json").write_text(
        json.dumps(all_runs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"done {args.tag}: {len(all_runs)} runs", flush=True)


if __name__ == "__main__":
    main()
