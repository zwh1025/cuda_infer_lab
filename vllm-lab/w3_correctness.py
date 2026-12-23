#!/usr/bin/env python3
"""W3：pinned + TCP 自研 connector 的正确性与中转开销验证。

对比 W2（ExampleConnector 磁盘中转）：
- 同样的 7 个 prompt 长度、同样的 greedy 64 token；
- D 侧使用标准 append 协议（prompt + P 首 token），验证对齐 bug 已修复；
- 从 P/D 日志解析 PTC 的 d2h / recv / inject 耗时；
- baseline 默认复用 reports/W2/w2-correctness-baseline.json（同一套 prompt）。

用法：
    python vllm-lab/w3_correctness.py --tag w3-correctness \
        --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pd_common as pd

SAVE_RE = re.compile(
    r"PTC save key=(\S+) tokens=(\d+) layers=(\d+) bytes=(\d+) "
    r"span_ms=([\d.]+) tail_ms=([\d.]+) enqueue_ms=([\d.]+)"
)
LOAD_RE = re.compile(
    r"PTC load key=(\S+) tokens=(\d+) layers=(\d+) bytes=(\d+) "
    r"recv_ms=([\d.]+) inject_ms=([\d.]+)"
)
HIT_RE = re.compile(r"PTC hit key=(\S+) tokens=(\d+)")
MISS_RE = re.compile(r"PTC load miss key=(\S+)")
SCHED_MISS_RE = re.compile(
    r"PTC miss key=(\S+) valid=(\d+) available=(\S+)"
)
RUNTIME_BINDINGS: dict = {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="w3-correctness")
    p.add_argument("--prompt-lens", default="32,100,128,1000,1024,4095,4096")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--baseline-util", type=float, default=0.55)
    p.add_argument("--pd-util", type=float, default=0.30)
    p.add_argument("--p-batch-tokens", type=int, default=4224)
    p.add_argument("--d-batch-tokens", type=int, default=2048)
    p.add_argument("--max-model-len", type=int, default=4224)
    p.add_argument("--transfer-port", type=int, default=14610)
    p.add_argument("--max-cache-bytes", type=int, default=3_000_000_000)
    p.add_argument(
        "--baseline-json",
        type=Path,
        default=pd.REPORTS / "w2-correctness-baseline.json",
    )
    p.add_argument("--debug-layers", action="store_true",
                   help="记录每层 save 的时间戳（排障用）")
    p.add_argument("--probe-bw", action="store_true",
                   help="在 P 进程内跑 D2H 带宽探针（排障用）")
    p.add_argument("--no-eager", dest="enforce_eager", action="store_false")
    p.add_argument("--baseline-gpu", type=int, default=0)
    p.add_argument("--p-gpu", type=int, default=0)
    p.add_argument("--d-gpu", type=int, default=1)
    p.add_argument("--forced-p-batch-tokens", type=int, default=512)
    p.set_defaults(enforce_eager=True)
    return p.parse_args()


def run_baseline(args: argparse.Namespace, prompts: dict[int, list[int]]) -> dict:
    if args.baseline_json.exists():
        data = json.loads(args.baseline_json.read_text())
        if set(data.keys()) >= {str(k) for k in prompts}:
            print(f"reusing baseline {args.baseline_json}", flush=True)
            return data
        print(
            f"baseline {args.baseline_json} does not cover prompt set; rerunning",
            flush=True,
        )
    print("=== [baseline] starting single instance on :8000 ===", flush=True)
    server = pd.start_server(
        port=8000,
        log_path=pd.REPORTS_W3 / f"{args.tag}-baseline-serve.log",
        gpu_util=args.baseline_util,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.p_batch_tokens,
        enforce_eager=args.enforce_eager,
        gpu_index=args.baseline_gpu,
    )
    RUNTIME_BINDINGS["baseline"] = pd.server_gpu_binding(server)
    print(f"=== [baseline] gpu binding: {RUNTIME_BINDINGS['baseline']} ===", flush=True)
    results = {}
    try:
        for length, token_ids in prompts.items():
            out = pd.generate(
                port=server.port, token_ids=token_ids, max_tokens=args.max_tokens
            )
            results[str(length)] = {
                "prompt_len": length,
                "tokens": out["tokens"],
                "elapsed_s": out["elapsed_s"],
                "finish_reason": out["finish_reason"],
            }
            print(
                f"  baseline len={length}: {len(out['tokens'])} tok "
                f"{out['elapsed_s']*1000:.1f} ms",
                flush=True,
            )
    finally:
        pd.stop_server(server)
    (pd.REPORTS_W3 / f"{args.tag}-baseline.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results


def run_pd(args: argparse.Namespace, prompts: dict[int, list[int]], baseline: dict):
    if pd.port_in_use(args.transfer_port):
        raise RuntimeError(f"transfer port {args.transfer_port} already in use")

    producer = {
        "kv_connector": "PinnedTCPConnector",
        "kv_connector_module_path": "pinned_tcp_connector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "listen_host": "127.0.0.1",
            "listen_port": args.transfer_port,
            "max_cache_bytes": args.max_cache_bytes,
            "debug_layers": args.debug_layers,
            "probe_bw": getattr(args, "probe_bw", False),
        },
    }
    consumer = {
        "kv_connector": "PinnedTCPConnector",
        "kv_connector_module_path": "pinned_tcp_connector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
            "peer_host": "127.0.0.1",
            "peer_port": args.transfer_port,
        },
    }

    attempt = {"p": 0, "d": 0}

    def start_prefill():
        attempt["p"] += 1
        print(f"=== [pd] starting prefill :8100 (attempt {attempt['p']}, gpu {args.p_gpu}) ===", flush=True)
        server = pd.start_server(
            port=8100,
            log_path=pd.REPORTS_W3 / f"{args.tag}-prefill-{attempt['p']}.log",
            kv_config=producer,
            gpu_util=args.pd_util,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.p_batch_tokens,
            enforce_eager=args.enforce_eager,
            gpu_index=args.p_gpu,
        )
        RUNTIME_BINDINGS["p"] = pd.server_gpu_binding(server)
        return server

    def start_decode():
        attempt["d"] += 1
        print(f"=== [pd] starting decode :8200 (attempt {attempt['d']}, gpu {args.d_gpu}) ===", flush=True)
        server = pd.start_server(
            port=8200,
            log_path=pd.REPORTS_W3 / f"{args.tag}-decode-{attempt['d']}.log",
            kv_config=consumer,
            gpu_util=args.pd_util,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.d_batch_tokens,
            enforce_eager=args.enforce_eager,
            gpu_index=args.d_gpu,
        )
        RUNTIME_BINDINGS["d"] = pd.server_gpu_binding(server)
        return server

    p_server = start_prefill()
    d_server = start_decode()
    print(f"=== [pd] gpu binding P={RUNTIME_BINDINGS['p']} D={RUNTIME_BINDINGS['d']} ===", flush=True)
    p_log = pd.REPORTS_W3 / f"{args.tag}-prefill-{attempt['p']}.log"
    d_log = pd.REPORTS_W3 / f"{args.tag}-decode-{attempt['d']}.log"
    cases: list[dict] = []

    try:
        for length, token_ids in prompts.items():
            case: dict = {
                "prompt_len": length,
                "max_tokens": args.max_tokens,
                "error": None,
                "match": None,
            }
            p_pos = p_server.log_size()
            d_pos = d_server.log_size()
            try:
                p_out = pd.generate(
                    port=8100,
                    token_ids=token_ids,
                    max_tokens=1,
                    kv_transfer_params={"do_remote_decode": True},
                )
                d_out = pd.generate(
                    port=8200,
                    token_ids=token_ids + p_out["tokens"],
                    max_tokens=args.max_tokens - 1,
                    kv_transfer_params={"do_remote_prefill": True},
                )
                combined = p_out["tokens"] + d_out["tokens"]
                ref = baseline.get(str(length), {}).get("tokens")
                match = ref is not None and combined == ref
                first_mismatch = None
                if not match and ref is not None:
                    for i, (a, b) in enumerate(zip(combined, ref)):
                        if a != b:
                            first_mismatch = i
                            break
                    if first_mismatch is None:
                        first_mismatch = min(len(combined), len(ref))

                with p_log.open(errors="replace") as fh:
                    fh.seek(p_pos)
                    p_text = fh.read()
                with d_log.open(errors="replace") as fh:
                    fh.seek(d_pos)
                    d_text = fh.read()

                saves = SAVE_RE.findall(p_text)
                loads = LOAD_RE.findall(d_text)
                hits = HIT_RE.findall(d_text)
                misses = MISS_RE.findall(d_text)
                sched_misses = SCHED_MISS_RE.findall(d_text)
                save = saves[-1] if saves else None
                load = loads[-1] if loads else None
                sched_miss = sched_misses[-1] if sched_misses else None

                expected_transfer = max(0, (length - 1) // 64 * 64)
                save_tokens = int(save[1]) if save else 0
                save_bytes = int(save[3]) if save else 0
                load_tokens = int(load[1]) if load else 0
                load_bytes = int(load[3]) if load else 0
                if expected_transfer == 0:
                    fallback_reason = "prefix_zero_recompute"
                    actual_transfer_ok = bool(
                        save is None and load is None and not misses
                        and not sched_misses
                    )
                elif load is not None and load_tokens == expected_transfer \
                        and save is not None and save_tokens == expected_transfer \
                        and load_bytes == save_bytes and load_bytes > 0:
                    fallback_reason = None
                    actual_transfer_ok = True
                elif load is not None:
                    fallback_reason = "load_len_or_bytes_mismatch"
                    actual_transfer_ok = False
                elif misses:
                    fallback_reason = "load_miss"
                    actual_transfer_ok = False
                elif sched_miss is not None:
                    fallback_reason = "scheduler_miss"
                    actual_transfer_ok = False
                else:
                    fallback_reason = "no_actual_load_evidence"
                    actual_transfer_ok = False

                case.update(
                    {
                        "baseline_len": len(ref) if ref else None,
                        "pd_len": len(combined),
                        "match": match,
                        "first_mismatch": first_mismatch,
                        "p_first_token": p_out["tokens"][0],
                        "d_first_token": d_out["tokens"][0],
                        "p_elapsed_ms": p_out["elapsed_s"] * 1000,
                        "d_elapsed_ms": d_out["elapsed_s"] * 1000,
                        "total_elapsed_ms": (p_out["elapsed_s"] + d_out["elapsed_s"]) * 1000,
                        "scheduler_hit_tokens": int(hits[-1][1]) if hits else 0,
                        "scheduler_miss": (
                            {
                                "key": sched_miss[0],
                                "valid": int(sched_miss[1]),
                                "available": sched_miss[2],
                            } if sched_miss else None
                        ),
                        "load_miss": bool(misses),
                        "fallback_reason": fallback_reason,
                        "expected_transfer_tokens": expected_transfer,
                        "actual_transfer_ok": actual_transfer_ok,
                        "save_key": save[0] if save else None,
                        "save_tokens": save_tokens,
                        "save_layers": int(save[2]) if save else 0,
                        "save_bytes": save_bytes,
                        "p_save_tokens": save_tokens,
                        "p_save_layers": int(save[2]) if save else 0,
                        "p_save_bytes": save_bytes,
                        "save_span_ms": float(save[4]) if save else None,
                        "save_tail_ms": float(save[5]) if save else None,
                        "save_enqueue_ms": float(save[6]) if save else None,
                        "load_tokens": load_tokens,
                        "load_layers": int(load[2]) if load else 0,
                        "load_bytes": load_bytes,
                        "d_load_tokens": load_tokens,
                        "d_load_layers": int(load[2]) if load else 0,
                        "d_load_bytes": load_bytes,
                        "recv_ms": float(load[4]) if load else None,
                        "inject_ms": float(load[5]) if load else None,
                        "pd_tokens": combined,
                    }
                )
                print(
                    f"  len={length}: match={match} "
                    f"p_save={save_tokens}tok/{save_bytes}B "
                    f"d_load={load_tokens}tok/{load_bytes}B "
                    f"evidence={actual_transfer_ok} fallback={fallback_reason} "
                    f"tail={case['save_tail_ms']}ms recv={case['recv_ms']}ms "
                    f"inject={case['inject_ms']}ms "
                    f"p={case['p_elapsed_ms']:.0f}ms d={case['d_elapsed_ms']:.0f}ms",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                case["error"] = f"{type(exc).__name__}: {exc}"
                case["match"] = False
                print(f"  len={length}: ERROR {case['error'][:200]}", flush=True)
                print("  restarting P/D after failure...", flush=True)
                pd.stop_server(d_server)
                pd.stop_server(p_server)
                p_server = start_prefill()
                d_server = start_decode()
                p_log = pd.REPORTS_W3 / f"{args.tag}-prefill-{attempt['p']}.log"
                d_log = pd.REPORTS_W3 / f"{args.tag}-decode-{attempt['d']}.log"
            cases.append(case)
    finally:
        pd.stop_server(d_server)
        pd.stop_server(p_server)

    return cases


def run_forced_fallback(args: argparse.Namespace, prompts: dict[int, list[int]],
                        baseline: dict) -> dict:
    """Force one safe fallback via a truncated P save (chunked prefill key mismatch).

    P is started with a small max_num_batched_tokens so it publishes only a
    partial-prefix key; D asks for the full aligned prefix key, sees a miss and
    must recompute locally, still matching the single-instance greedy output.
    """
    candidates = sorted(
        length for length in prompts
        if length > args.forced_p_batch_tokens and length >= 65
    )
    if not candidates:
        return {"error": "no prompt length > forced_p_batch_tokens"}
    length = candidates[0]
    token_ids = prompts[length]
    port = args.transfer_port + 1
    if pd.port_in_use(port):
        return {"error": f"transfer port {port} already in use"}
    producer = {
        "kv_connector": "PinnedTCPConnector",
        "kv_connector_module_path": "pinned_tcp_connector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "listen_host": "127.0.0.1",
            "listen_port": port,
            "max_cache_bytes": args.max_cache_bytes,
            "debug_layers": False,
            "probe_bw": False,
        },
    }
    consumer = {
        "kv_connector": "PinnedTCPConnector",
        "kv_connector_module_path": "pinned_tcp_connector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
            "peer_host": "127.0.0.1",
            "peer_port": port,
        },
    }
    p_log = pd.REPORTS_W3 / f"{args.tag}-forced-prefill.log"
    d_log = pd.REPORTS_W3 / f"{args.tag}-forced-decode.log"
    p_server = pd.start_server(
        port=8101,
        log_path=p_log,
        kv_config=producer,
        gpu_util=args.pd_util,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.forced_p_batch_tokens,
        enforce_eager=args.enforce_eager,
        gpu_index=args.p_gpu,
    )
    RUNTIME_BINDINGS["forced_p"] = pd.server_gpu_binding(p_server)
    d_server = pd.start_server(
        port=8201,
        log_path=d_log,
        kv_config=consumer,
        gpu_util=args.pd_util,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.d_batch_tokens,
        enforce_eager=args.enforce_eager,
        gpu_index=args.d_gpu,
    )
    RUNTIME_BINDINGS["forced_d"] = pd.server_gpu_binding(d_server)
    result = {
        "prompt_len": length,
        "forced_p_batch_tokens": args.forced_p_batch_tokens,
        "expected_transfer_tokens": max(0, (length - 1) // 64 * 64),
        "error": None,
        "match": False,
        "fallback_reason": None,
        "fallback_ok": False,
    }
    try:
        p_out = pd.generate(
            port=8101, token_ids=token_ids, max_tokens=1,
            kv_transfer_params={"do_remote_decode": True},
        )
        d_out = pd.generate(
            port=8201, token_ids=token_ids + p_out["tokens"],
            max_tokens=args.max_tokens - 1,
            kv_transfer_params={"do_remote_prefill": True},
        )
        combined = p_out["tokens"] + d_out["tokens"]
        ref = baseline.get(str(length), {}).get("tokens")
        match = ref is not None and combined == ref
        p_text = p_log.read_text(errors="replace")
        d_text = d_log.read_text(errors="replace")
        saves = SAVE_RE.findall(p_text)
        loads = LOAD_RE.findall(d_text)
        misses = MISS_RE.findall(d_text)
        sched_misses = SCHED_MISS_RE.findall(d_text)
        save = saves[-1] if saves else None
        load = loads[-1] if loads else None
        save_tokens = int(save[1]) if save else 0
        save_bytes = int(save[3]) if save else 0
        load_tokens = int(load[1]) if load else 0
        load_bytes = int(load[3]) if load else 0
        if load is None and sched_misses:
            fallback_reason = "chunked_prefill_key_mismatch"
        elif load is None and misses:
            fallback_reason = "load_miss"
        elif load is not None:
            fallback_reason = "unexpected_load"
        else:
            fallback_reason = "no_evidence"
        fallback_ok = bool(
            match and load is None and (sched_misses or misses)
        )
        result.update({
            "match": match,
            "pd_len": len(combined),
            "reference_len": len(ref) if ref else None,
            "p_save_tokens": save_tokens,
            "p_save_bytes": save_bytes,
            "d_load_tokens": load_tokens,
            "d_load_bytes": load_bytes,
            "scheduler_miss": (
                {
                    "key": sched_misses[-1][0],
                    "valid": int(sched_misses[-1][1]),
                    "available": sched_misses[-1][2],
                } if sched_misses else None
            ),
            "load_miss": bool(misses),
            "fallback_reason": fallback_reason,
            "fallback_ok": fallback_ok,
            "p_elapsed_ms": p_out["elapsed_s"] * 1000,
            "d_elapsed_ms": d_out["elapsed_s"] * 1000,
            "pd_tokens": combined,
            "reference_tokens": ref,
        })
        print(
            f"  forced-fallback len={length}: match={match} load={load_tokens}tok "
            f"save={save_tokens}tok reason={fallback_reason} ok={fallback_ok}",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"  forced-fallback ERROR: {result['error'][:200]}", flush=True)
    finally:
        pd.stop_server(d_server)
        pd.stop_server(p_server)
    return result


def write_report(args, baseline: dict, cases: list[dict],
                 forced: dict | None = None) -> None:
    w2 = None
    w2_path = pd.REPORTS / "w2-correctness.json"
    if w2_path.exists():
        w2 = json.loads(w2_path.read_text())
    w2_by_len = {}
    if w2 is not None:
        for c in w2["pd_cases"]:
            if c.get("error") is None:
                base_ms = w2["baseline"][str(c["prompt_len"])]["elapsed_s"] * 1000
                w2_by_len[c["prompt_len"]] = c["total_elapsed_ms"] - base_ms

    binding = RUNTIME_BINDINGS
    pb = binding.get("p", {})
    db = binding.get("d", {})
    distinct_gpu_binding = bool(
        pb.get("host_gpu_uuid") and db.get("host_gpu_uuid")
        and pb["host_gpu_uuid"] != db["host_gpu_uuid"]
    )
    case_4096 = next((c for c in cases if c.get("prompt_len") == 4096), None)
    cross_card_4096 = bool(
        distinct_gpu_binding
        and case_4096 is not None
        and case_4096.get("actual_transfer_ok")
        and case_4096.get("load_tokens") == 4032
        and case_4096.get("load_bytes") == case_4096.get("save_bytes")
        and case_4096.get("load_bytes", 0) > 0
    )
    all_output_match = bool(cases) and all(
        c.get("error") is None and c.get("match") for c in cases
    )
    all_evidence_ok = bool(cases) and all(
        c.get("actual_transfer_ok") for c in cases
    )
    payload = {
        "tag": args.tag,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "prompt_lens": sorted(int(k) for k in baseline),
            "max_tokens": args.max_tokens,
            "pd_util": args.pd_util,
            "max_model_len": args.max_model_len,
            "p_batch_tokens": args.p_batch_tokens,
            "d_batch_tokens": args.d_batch_tokens,
            "transfer_port": args.transfer_port,
            "max_cache_bytes": args.max_cache_bytes,
            "enforce_eager": args.enforce_eager,
            "baseline_gpu": args.baseline_gpu,
            "p_gpu": args.p_gpu,
            "d_gpu": args.d_gpu,
            "forced_p_batch_tokens": args.forced_p_batch_tokens,
        },
        "gpu_binding": binding,
        "distinct_gpu_binding": distinct_gpu_binding,
        "cross_card_4096_load_verified": cross_card_4096,
        "all_output_match": all_output_match,
        "all_actual_transfer_evidence_ok": all_evidence_ok,
        "forced_fallback": forced,
        "baseline": baseline,
        "pd_cases": cases,
    }
    json_path = pd.REPORTS_W3 / f"{args.tag}.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    ok_cases = [c for c in cases if c.get("error") is None]
    all_match = all_output_match
    lines = [
        f"# W3 正确性与中转开销（{args.tag}）",
        "",
        f"- 日期：{payload['date']}",
        "- 方案：自研 `PinnedTCPConnector`（GPU→pinned→TCP loopback→pinned→GPU）",
        "- 对照：单实例 greedy；同表给出 W2 磁盘方案的端到端增量",
        f"- 配置：Qwen3-0.6B fp16，max_model_len={args.max_model_len}，"
        f"P batch={args.p_batch_tokens}，D batch={args.d_batch_tokens}，"
        f"eager={args.enforce_eager}，TCP 端口 {args.transfer_port}",
        f"- GPU 绑定：baseline=GPU{args.baseline_gpu}，P=GPU{args.p_gpu}，D=GPU{args.d_gpu}；"
        f"distinct_gpu_binding={distinct_gpu_binding}",
        f"- 绑定核对：`{json.dumps(binding, ensure_ascii=False)}`",
        f"- 4096 跨卡实际加载证据：`{cross_card_4096}`；"
        f"所有用例实际传输证据：`{all_evidence_ok}`",
        "",
        "| prompt len | 对齐 | P 保存 tok/B | D 实际加载 tok/B | 证据 | 回退原因 | P 拷贝入队 (ms) | D recv (ms) | D inject (ms) | P (ms) | D (ms) | PD 合计 (ms) | baseline (ms) | 增量 (ms) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cases:
        if c.get("error") is not None:
            lines.append(
                f"| {c['prompt_len']} | ❌ ERROR | — | — | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        base_ms = baseline[str(c["prompt_len"])]["elapsed_s"] * 1000
        total = c["total_elapsed_ms"]
        delta = total - base_ms
        lines.append(
            f"| {c['prompt_len']} | {'✅' if c['match'] else '❌'} | "
            f"{c['save_tokens']}/{c['save_bytes']} | "
            f"{c['load_tokens']}/{c['load_bytes']} | "
            f"{'✅' if c['actual_transfer_ok'] else '❌'} | "
            f"{c['fallback_reason'] or '—'} | "
            f"{c['save_enqueue_ms'] if c['save_enqueue_ms'] is not None else '—'} | "
            f"{c['recv_ms'] if c['recv_ms'] is not None else '—'} | "
            f"{c['inject_ms'] if c['inject_ms'] is not None else '—'} | "
            f"{c['p_elapsed_ms']:.0f} | {c['d_elapsed_ms']:.0f} | "
            f"{total:.0f} | {base_ms:.0f} | {delta:+.0f} |"
        )
    lines += [
        "",
        f"**结论：{'所有用例 greedy 输出与单实例逐 token 一致' if all_match else '存在不一致或失败，见上表'}；"
        f"实际加载证据全部通过={all_evidence_ok}；4096 跨卡加载={cross_card_4096}**",
        "",
        f"## 强制回退：`{json.dumps(forced, ensure_ascii=False)}`",
        "",
        "读数说明：",
        "",
        "- `实际加载证据` 只认可 D 日志中真实 `PTC load` 的 token/字节数，不以调度器 `PTC hit` 代替。",
        "- prompt ≤ 64 时对齐前缀为 0，P 不保存、D 不加载，记为 `prefix_zero_recompute`。",
        "- 强制回退用 P 小 `max_num_batched_tokens` 截断 key，使 D 调度 miss 并本地重算，输出仍与 baseline 一致。",
        "- 增量 = (P + D) − baseline，包含中转全链路（但不含 P/D 流水重叠，仍是串行上界）。",
        "- 超过 1 个 block 的用例应在 P 日志出现 `PTC save`、D 日志出现 `PTC load`，且中转 token = align(prompt_len-1, 64)。",
    ]
    md_path = pd.REPORTS_W3 / f"{args.tag}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {json_path}\nwrote {md_path}")


def main() -> None:
    args = parse_args()
    pd.REPORTS_W3.mkdir(parents=True, exist_ok=True)
    lengths = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    prompts = pd.build_prompts(lengths)
    baseline = run_baseline(args, prompts)
    cases = run_pd(args, prompts, baseline)
    forced = run_forced_fallback(args, prompts, baseline)
    write_report(args, baseline, cases, forced)


if __name__ == "__main__":
    main()
