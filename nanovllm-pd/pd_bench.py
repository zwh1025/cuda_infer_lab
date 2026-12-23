"""PD 引擎压测（旧 W5 入口 + 双卡研究入口 + 固定到达轨迹）。

用法（双卡固定轨迹）:
    python nanovllm-pd/pd_bench.py --tag v2b --model "$MODEL_PATH" \
        --p-device 0 --d-device 1 --strict-greedy \
        --trace reports/.../mix.jsonl \
        --policy fifo --chunk-blocks 2 --slots 2 --backend cuda \
        --max-inflight 8 --request-timeout 60 \
        --out-dir reports/dual-4090-a/<run_id>/<tag>
"""
from __future__ import annotations

import argparse
import json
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
from bench import pd_trace  # noqa: E402
from pd_engine import DEFAULT_MODEL, PDEngine  # noqa: E402

REPORTS = ROOT / "reports" / "W5"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--p-device", type=int, default=0)
    p.add_argument("--d-device", type=int, default=0)
    p.add_argument("--strict-greedy", action="store_true")
    p.add_argument("--num-requests", type=int, default=40)
    p.add_argument("--qps", type=float, default=2.0)
    p.add_argument("--input-min", type=int, default=128)
    p.add_argument("--input-max", type=int, default=512)
    p.add_argument("--input-len", type=int, default=0,
                   help=">0 时所有请求使用固定输入长度")
    p.add_argument("--output-len", type=int, default=32)
    p.add_argument("--max-inflight", type=int, default=8)
    p.add_argument("--request-timeout", type=float, default=60.0)
    p.add_argument("--p-seqs", type=int, default=8)
    p.add_argument("--d-seqs", type=int, default=8)
    p.add_argument("--p-batch-tokens", type=int, default=2048)
    p.add_argument("--p-blocks", type=int, default=128)
    p.add_argument("--d-blocks", type=int, default=128)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--slots", type=int, default=1)
    p.add_argument("--policy", choices=["fifo", "rr"], default="fifo")
    p.add_argument("--chunk-blocks", type=int, default=0,
                   help="0=整请求，否则每次授权/传输的块数上限")
    p.add_argument("--backend", choices=["torch", "cuda"], default="torch")
    p.add_argument("--transfer-timeout", type=float, default=30.0)
    p.add_argument("--reuse-prefix", action="store_true")
    p.add_argument("--transfer-port", type=int, default=14750)
    p.add_argument("--slo-ttft-ms", type=float, default=1000.0)
    p.add_argument("--slo-itl-ms", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=0,
                   help="独立预热请求数（不计入正式结果）")
    p.add_argument("--warm-prompt-len", type=int, default=128)
    p.add_argument("--event-log", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--trace", default=None,
                   help="固定到达轨迹 JSONL；启用后忽略 num-requests/qps/input-*")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else REPORTS
    out_dir.mkdir(parents=True, exist_ok=True)
    event_log = args.event_log
    if event_log is None and args.out_dir:
        event_log = str(out_dir / "events.jsonl")
    if event_log and Path(event_log).exists() and args.out_dir:
        Path(event_log).unlink()

    trace = None
    trace_sha = None
    trace_meta = {}
    if args.trace:
        trace = pd_trace.read_trace(args.trace)
        trace_sha = pd_trace.trace_sha256(args.trace)
        if trace:
            trace_meta = {
                "workload": trace[0].get("workload"),
                "seed": trace[0].get("seed"),
                "qps": trace[0].get("qps"),
                "requests": len(trace),
            }
            max_need = max(
                len(r["input_ids"]) + int(r["max_tokens"]) for r in trace
            )
            if max_need > args.max_model_len:
                raise SystemExit(
                    f"trace max input+output {max_need} > max_model_len {args.max_model_len}"
                )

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
        reuse_prefix=args.reuse_prefix,
        p_device=args.p_device,
        d_device=args.d_device,
        strict_greedy=args.strict_greedy,
        event_log=event_log,
        slots=args.slots,
        policy=args.policy,
        chunk_blocks=args.chunk_blocks,
        backend=args.backend,
        transfer_timeout_s=args.transfer_timeout,
    )
    t_start = time.time()
    try:
        if args.warmup > 0:
            print(f"warmup {args.warmup} requests...", flush=True)
            warm = pd.build_prompt_list(
                [args.warm_prompt_len] * args.warmup,
                seed=args.seed + 99991, unique_first=True,
            )
            for wp in warm:
                engine.generate(wp, 2)
        print("running workload...", flush=True)
        if trace is not None:
            result = engine.run_trace(
                trace,
                max_inflight=args.max_inflight,
                request_timeout_s=args.request_timeout,
                slo_ttft_ms=args.slo_ttft_ms,
                slo_itl_ms=args.slo_itl_ms,
            )
        else:
            import random
            rng = random.Random(args.seed)
            if args.input_len > 0:
                lens = [args.input_len] * args.num_requests
            else:
                lens = [rng.randint(args.input_min, args.input_max)
                        for _ in range(args.num_requests)]
            prompt_list = pd.build_prompt_list(lens, seed=args.seed, unique_first=True)
            result = engine.run_workload(
                prompt_list,
                max_tokens=args.output_len,
                qps=args.qps,
                max_inflight=args.max_inflight,
                slo_ttft_ms=args.slo_ttft_ms,
                slo_itl_ms=args.slo_itl_ms,
                seed=args.seed,
                request_timeout_s=args.request_timeout,
            )
    finally:
        engine.close()

    result["config"] = vars(args)
    result["trace_sha256"] = trace_sha
    result["trace_meta"] = trace_meta
    result["engine"] = {
        "p_ready": getattr(engine, "p_ready", None),
        "d_ready": getattr(engine, "d_ready", None),
    }
    result["elapsed_wall_s"] = time.time() - t_start
    if "counts" not in result:
        results_list = result.get("results", [])
        result["counts"] = {
            "planned": result.get("num_requests", len(results_list)),
            "completed": sum(1 for r in results_list if r.get("error") is None),
            "failed": sum(1 for r in results_list if r.get("error") is not None),
            "timeouts": sum(
                1 for r in results_list
                if r.get("timed_out") or "timeout" in (r.get("error") or "")
            ),
            "passed": sum(1 for r in results_list if r.get("passed")),
            "warmup_included": 0,
        }

    legacy_out = out_dir / f"{args.tag}.json"
    # Archive-friendly metrics exclude the large results list.
    metrics = {k: v for k, v in result.items() if k not in ("results", "config")}
    metrics["tag"] = args.tag
    metrics["system"] = "self_pd"
    results_only = result.get("results", [])

    config_archive = {
        "tag": args.tag,
        "system": "self_pd",
        "model": args.model,
        "devices": {"p": args.p_device, "d": args.d_device},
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
        "trace": args.trace,
        "trace_sha256": trace_sha,
        "trace_meta": trace_meta,
        "workload": trace_meta.get("workload"),
        "seed": trace_meta.get("seed"),
        "qps": trace_meta.get("qps"),
        "block_size": args.block_size,
        "max_model_len": args.max_model_len,
        "p_blocks": args.p_blocks,
        "d_blocks": args.d_blocks,
        "p_batch_tokens": args.p_batch_tokens,
        "p_seqs": args.p_seqs,
        "d_seqs": args.d_seqs,
        "strict_greedy": args.strict_greedy,
        "reuse_prefix": args.reuse_prefix,
        "event_log": event_log,
        "engine": result["engine"],
        "args": vars(args),
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_archive, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "requests.jsonl").open("w", encoding="utf-8") as f:
        for r in results_only:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "decisions.jsonl").write_text("", encoding="utf-8")
    if not Path(out_dir / "events.jsonl").exists() and event_log and Path(event_log).exists():
        (out_dir / "events.jsonl").write_bytes(Path(event_log).read_bytes())
    legacy_out.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    def fmt(v, nd=1):
        return "—" if v is None else f"{v:.{nd}f}"

    md = [
        f"# PD bench {args.tag}",
        "",
        f"- system: self_pd，trace={args.trace}，sha256={trace_sha}",
        f"- trace meta: {trace_meta}",
        f"- 请求数 {result['num_requests']}，max_inflight {result['max_inflight']}，"
        f"timeout {result['request_timeout_s']}s",
        f"- 输入/输出: " + (
            f"{config_archive['trace_meta']}" if trace is not None
            else f"{args.input_len if args.input_len > 0 else f'{args.input_min}–{args.input_max}'} / {args.output_len}"
        ),
        f"- GPU: P={args.p_device}，D={args.d_device}，slots={args.slots}，"
        f"policy={args.policy}，chunk_blocks={args.chunk_blocks}，"
        f"backend={args.backend}，strict_greedy={args.strict_greedy}",
        f"- SLO: TTFT ≤ {args.slo_ttft_ms:.0f} ms，完整 ITL ≤ {args.slo_itl_ms:.0f} ms",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| wall | {result['wall_s']:.2f} s |",
        f"| completed / failed / timeouts | {result['counts']['completed']} / "
        f"{result['counts']['failed']} / {result['counts']['timeouts']} |",
        f"| goodput@SLO | {fmt(result['goodput_req_s'], 2)} req/s "
        f"({result['slo_pass']}/{result['num_requests']}) |",
        f"| TTFT（计划到达）p50 / p99 | {fmt(result['ttft_p50_ms'])} / "
        f"{fmt(result['ttft_p99_ms'])} ms |",
        f"| 首二间隔 p50 / p99 | {fmt(result['first_gap_p50_ms'])} / "
        f"{fmt(result['first_gap_p99_ms'])} ms |",
        f"| 完整 ITL p50 / p99 / p99.9 | {fmt(result['itl_p50_ms'])} / "
        f"{fmt(result['itl_p99_ms'])} / {fmt(result['itl_p99_9_ms'])} ms |",
        f"| 稳态 ITL p50 / p99 | {fmt(result['steady_itl_p50_ms'])} / "
        f"{fmt(result['steady_itl_p99_ms'])} ms |",
        "",
        "原始数据见 config.json / metrics.json / requests.jsonl / events.jsonl。",
    ]
    (out_dir / f"{args.tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
