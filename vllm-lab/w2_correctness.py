#!/usr/bin/env python3
"""W2：vLLM 同卡双实例 PD 正确性验证 + 磁盘中转初测。

流程：
1. 起单实例 baseline（8000），greedy 生成 M 个 token 作为参照；
2. 起 P（8100, kv_producer）与 D（8200, kv_consumer），ExampleConnector 共享磁盘中转；
3. 对每个 prompt：P 只生成 1 个 token；D 加载中转 KV 后继续生成；
4. 与 baseline 逐 token 对齐，并用 D 侧 "External Cache Hit!" /
   "Inject KV cache of N tokens" 日志证明中转真实发生；
5. 结果写入 reports/W2/。

关于 D 的输入模式（--d-mode，默认 auto）：
- append-token：D 输入 = 原 prompt + P 的首 token（vLLM 示例的标准协议）。
  该模式在 prompt 长度为 block（实测 64）整数倍时，会触发 ExampleConnector
  的对齐 bug：命中检查按 align(len-1) 找文件夹，加载却按 align(len) 找，
  两者哈希不同 → FileNotFoundError。
- no-append-token：D 输入 = 原 prompt，自己重算尾部并生成首 token；
  绕开上述 bug，同时可验证 P/D 各自 greedy 首 token 是否一致。
- auto：非对齐长度用 append-token，64 对齐长度用 no-append-token。

用法：
    cd ~/cuda-infer-lab
    source bench/env.sh
    python vllm-lab/w2_correctness.py --tag w2-correctness \
        --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pd_common as pd

INJECT_RE = re.compile(r"Inject KV cache of (\d+) tokens")
BLOCK_SIZE = 64  # vLLM 0.34 + Qwen3-0.6B 实测值


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="w2-correctness")
    p.add_argument("--prompt-lens", default="32,100,128,1000,1024,4095,4096")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--baseline-util", type=float, default=0.55)
    p.add_argument("--pd-util", type=float, default=0.30)
    p.add_argument("--p-batch-tokens", type=int, default=4224,
                   help="P 侧 max_num_batched_tokens，必须 >= 最长 prompt，避免 chunked prefill 截断 KV")
    p.add_argument("--d-batch-tokens", type=int, default=2048,
                   help="D 侧只需要算 block 对齐尾部，默认即可")
    p.add_argument("--baseline-batch-tokens", type=int, default=4224,
                   help="baseline 与 P 保持一致，避免 chunk 方式不同带来数值差异")
    p.add_argument("--max-model-len", type=int, default=4224,
                   help="4096 prompt + 64 输出 = 4160；不要用 8192，0.30 显存装不下")
    p.add_argument("--storage", type=Path, default=pd.DEFAULT_STORAGE)
    p.add_argument("--d-mode", choices=["auto", "append-token", "no-append-token"],
                   default="auto")
    p.add_argument("--reuse-baseline", type=Path, default=None,
                   help="跳过 baseline 阶段，复用已有 json")
    p.add_argument("--no-eager", dest="enforce_eager", action="store_false",
                   help="关闭 --enforce-eager（P/D 与 baseline 的 kernel 可能不一致）")
    p.set_defaults(enforce_eager=True)
    return p.parse_args()


def pick_mode(args: argparse.Namespace, length: int) -> str:
    if args.d_mode != "auto":
        return args.d_mode
    if length >= BLOCK_SIZE and length % BLOCK_SIZE == 0:
        return "no-append-token"
    return "append-token"


def run_baseline(args: argparse.Namespace, prompts: dict[int, list[int]]):
    print("=== [baseline] starting single instance on :8000 ===", flush=True)
    server = pd.start_server(
        port=8000,
        log_path=pd.REPORTS / f"{args.tag}-baseline-serve.log",
        gpu_util=args.baseline_util,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.baseline_batch_tokens,
        enforce_eager=args.enforce_eager,
    )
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
                f"  baseline len={length}: {len(out['tokens'])} tok in "
                f"{out['elapsed_s']*1000:.1f} ms",
                flush=True,
            )
    finally:
        pd.stop_server(server)
    return results


def run_pd(args: argparse.Namespace, prompts: dict[int, list[int]], baseline):
    storage = args.storage
    pd.ensure_clean_storage(storage)
    print(f"=== [pd] storage cleaned: {storage} ===", flush=True)

    producer = {
        "kv_connector": "ExampleConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"shared_storage_path": str(storage)},
    }
    consumer = {
        "kv_connector": "ExampleConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {"shared_storage_path": str(storage)},
    }

    attempt = {"p": 0, "d": 0}

    def start_prefill():
        attempt["p"] += 1
        print(f"=== [pd] starting prefill on :8100 (attempt {attempt['p']}) ===", flush=True)
        return pd.start_server(
            port=8100,
            log_path=pd.REPORTS / f"{args.tag}-prefill-{attempt['p']}.log",
            kv_config=producer,
            gpu_util=args.pd_util,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.p_batch_tokens,
            enforce_eager=args.enforce_eager,
        )

    def start_decode():
        attempt["d"] += 1
        print(f"=== [pd] starting decode on :8200 (attempt {attempt['d']}) ===", flush=True)
        return pd.start_server(
            port=8200,
            log_path=pd.REPORTS / f"{args.tag}-decode-{attempt['d']}.log",
            kv_config=consumer,
            gpu_util=args.pd_util,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.d_batch_tokens,
            enforce_eager=args.enforce_eager,
        )

    p_server = start_prefill()
    d_server = start_decode()
    d_log = pd.REPORTS / f"{args.tag}-decode-{attempt['d']}.log"
    cases: list[dict] = []

    try:
        for length, token_ids in prompts.items():
            mode = pick_mode(args, length)
            hits_before = pd.count_log_marker(d_log, "External Cache Hit!")
            d_log_pos = d_server.log_size()
            case: dict = {
                "prompt_len": length,
                "mode": mode,
                "max_tokens": args.max_tokens,
                "match": None,
                "error": None,
            }
            try:
                p_out = pd.generate(
                    port=8100,
                    token_ids=token_ids,
                    max_tokens=1,
                    kv_transfer_params={"do_remote_decode": True},
                )
                if mode == "append-token":
                    d_input = token_ids + p_out["tokens"]
                    d_max = args.max_tokens - 1
                else:
                    d_input = token_ids
                    d_max = args.max_tokens
                d_out = pd.generate(
                    port=8200,
                    token_ids=d_input,
                    max_tokens=d_max,
                    kv_transfer_params={"do_remote_prefill": True},
                )
                if mode == "append-token":
                    combined = p_out["tokens"] + d_out["tokens"]
                    first_eq = True
                else:
                    combined = d_out["tokens"]
                    first_eq = bool(
                        p_out["tokens"] and d_out["tokens"]
                        and p_out["tokens"][0] == d_out["tokens"][0]
                    )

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

                with d_log.open(errors="replace") as fh:
                    fh.seek(d_log_pos)
                    new_log = fh.read()
                injected = [int(x) for x in INJECT_RE.findall(new_log)]
                hits_after = pd.count_log_marker(d_log, "External Cache Hit!")

                case.update(
                    {
                        "baseline_len": len(ref) if ref else None,
                        "pd_len": len(combined),
                        "match": match,
                        "first_mismatch": first_mismatch,
                        "p_first_token": p_out["tokens"][0],
                        "d_first_token": d_out["tokens"][0],
                        "p_first_equals_d_first": first_eq,
                        "p_tokens": p_out["tokens"],
                        "p_elapsed_ms": p_out["elapsed_s"] * 1000,
                        "d_elapsed_ms": d_out["elapsed_s"] * 1000,
                        "total_elapsed_ms": (p_out["elapsed_s"] + d_out["elapsed_s"]) * 1000,
                        "d_external_cache_hits_delta": hits_after - hits_before,
                        "d_inject_events": len(injected),
                        "d_inject_tokens_total": sum(injected),
                        "d_inject_tokens_per_event": injected,
                        "pd_tokens": combined,
                    }
                )
                print(
                    f"  len={length} mode={mode}: match={match} "
                    f"p={case['p_elapsed_ms']:.1f}ms d={case['d_elapsed_ms']:.1f}ms "
                    f"hits={case['d_external_cache_hits_delta']} "
                    f"inject={sum(injected)}tok first_eq={first_eq}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                case["error"] = f"{type(exc).__name__}: {exc}"
                case["match"] = False
                print(f"  len={length} mode={mode}: ERROR {case['error'][:200]}", flush=True)
                # EngineCore 崩溃后无法恢复，重启 P/D 再继续后续用例
                print("  restarting P/D after failure...", flush=True)
                pd.stop_server(d_server)
                pd.stop_server(p_server)
                p_server = start_prefill()
                d_server = start_decode()
                d_log = pd.REPORTS / f"{args.tag}-decode-{attempt['d']}.log"
            cases.append(case)
    finally:
        pd.stop_server(d_server)
        pd.stop_server(p_server)

    return cases, pd.storage_stats(storage)


def write_report(args, baseline, cases, stats) -> None:
    pd.REPORTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": args.tag,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "prompt_lens": sorted(int(x) for x in baseline.keys()),
            "max_tokens": args.max_tokens,
            "baseline_gpu_util": args.baseline_util,
            "pd_gpu_util": args.pd_util,
            "max_model_len": args.max_model_len,
            "p_batch_tokens": args.p_batch_tokens,
            "d_batch_tokens": args.d_batch_tokens,
            "baseline_batch_tokens": args.baseline_batch_tokens,
            "enforce_eager": args.enforce_eager,
            "storage": str(args.storage),
            "block_size_inferred": BLOCK_SIZE,
            "d_mode": args.d_mode,
        },
        "baseline": baseline,
        "pd_cases": cases,
        "storage": stats,
    }
    json_path = pd.REPORTS / f"{args.tag}.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    ok_cases = [c for c in cases if c.get("error") is None]
    all_match = bool(ok_cases) and all(c["match"] for c in ok_cases)
    lines = [
        f"# W2 PD 正确性验证（{args.tag}）",
        "",
        f"- 日期：{payload['date']}",
        "- 对照：单实例 greedy vs 同卡 P/D 双实例（ExampleConnector 磁盘中转）",
        f"- 配置：Qwen3-0.6B fp16，max_model_len={args.max_model_len}，"
        f"enforce_eager={args.enforce_eager}，P/D util={args.pd_util}，d_mode={args.d_mode}",
        "",
        "| prompt len | 模式 | baseline | PD | 对齐 | 首 token P=D | P 耗时 (ms) | D 耗时 (ms) | D hit | 注入 token | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cases:
        if c.get("error") is not None:
            note = "ERROR: " + c["error"][:80]
        else:
            note = "—" if c.get("first_mismatch") is None else f"首个不一致 @{c['first_mismatch']}"
        mark = "❌" if c.get("error") is not None else ("✅" if c.get("match") else "❌")
        lines.append(
            f"| {c['prompt_len']} | {c.get('mode', '—')} | "
            f"{c.get('baseline_len', '—')} | {c.get('pd_len', '—')} | {mark} | "
            f"{c.get('p_first_equals_d_first', '—')} | "
            f"{c.get('p_elapsed_ms', 0):.1f} | {c.get('d_elapsed_ms', 0):.1f} | "
            f"{c.get('d_external_cache_hits_delta', 0)} | "
            f"{c.get('d_inject_tokens_total', 0)} | {note} |"
        )
    lines += [
        "",
        f"**结论：{'所有成功用例均逐 token 一致' if all_match else '存在不一致或失败，见上表'}**",
        "",
        "## 读数说明",
        "",
        f"- vLLM 0.34 的 KV block 实测为 {BLOCK_SIZE} token。prompt 长度 ≤ {BLOCK_SIZE} "
        "时对齐后块数为 0，ExampleConnector 不会真正传输，D 侧整段重算，输出仍一致。",
        "- `append-token` 是 vLLM 示例的标准 PD 协议：P 生成首 token，D 以 "
        "「原 prompt + 首 token」为输入继续生成。",
        "- `no-append-token` 用于绕开下文的官方 connector 对齐 bug：D 以原 prompt 为"
        "输入，加载对齐前缀 KV 后自行重算尾部并产生首 token；此时额外检查 P/D 首 token 是否一致。",
        "",
        "## 已知限制 1：ExampleConnector 在 block 对齐长度上的取整 bug",
        "",
        "官方 `example_connector.py` 在 D 侧存在两套不一致的取整：",
        "",
        "1. `get_num_new_matched_tokens` / `_found_match_for_prompt` 用 "
        "`align(len(prompt)-1)` 判断命中并查找文件夹；",
        "2. `ReqMeta.make_meta` 在加载时用 `align(len(prompt))` 生成文件名。",
        "",
        f"当 prompt_len 是 {BLOCK_SIZE} 的整数倍（128 / 1024 / 4096）时，两者相差一个 block，"
        "哈希文件夹不同 → `FileNotFoundError`，EngineCore 直接崩溃。"
        "本目录 `limitations/aligned-bug-decode.log` 保留了原始崩溃日志，"
        "`no-append-token` 模式通过让 D 的输入等于 P 的 prompt 长度来规避。",
        "",
        "## 已知限制 2：chunked prefill 与 ExampleConnector 不兼容",
        "",
        "vLLM 0.34 默认 `max_num_batched_tokens=2048`。当 prompt 超过 2048 token 时，"
        "P 的 prefill 被切成多个 chunk；ExampleConnector 只在第一个 chunk 里保存了"
        "该 chunk 已分配的 block，但文件名按完整 prompt 前缀哈希，结果文件里只有 "
        "2048 行，D 却按 block 对齐后的完整前缀（如 4032 token）去注入，报 "
        "`shape mismatch: value tensor of shape [2048, 8, 256] cannot be broadcast "
        "to indexing result of shape [4032, 8, 256]`。",
        "",
        f"本次实验把 P / baseline 的 `--max-num-batched-tokens` 设为 "
        f"{args.p_batch_tokens}（≥ 最长 prompt），保证一次 prefill 完成；"
        "D 只需要计算 block 对齐尾部，保持默认 2048。",
        "",
        "## 磁盘中转产物",
        "",
        f"- 共享目录：`{args.storage}`",
        f"- prompt 文件夹数：{len(stats['folders'])}",
        f"- 文件数：{stats['file_count']}，总大小：{stats['total_bytes'] / 2**20:.2f} MiB",
        "",
        "> `External Cache Hit!` / `Inject KV cache of N tokens` 是 ExampleConnector "
        "命中并注入 KV 的日志证据；注入 token 数是去掉 block 对齐尾部后的前缀长度。",
    ]
    md_path = pd.REPORTS / f"{args.tag}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {json_path}\nwrote {md_path}")


def main() -> None:
    args = parse_args()
    pd.REPORTS.mkdir(parents=True, exist_ok=True)
    lengths = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    prompts = pd.build_prompts(lengths)

    if args.reuse_baseline is not None:
        baseline = json.loads(args.reuse_baseline.read_text())
        print(f"reusing baseline from {args.reuse_baseline}", flush=True)
    else:
        baseline = run_baseline(args, prompts)
        (pd.REPORTS / f"{args.tag}-baseline.json").write_text(
            json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    cases, stats = run_pd(args, prompts, baseline)
    write_report(args, baseline, cases, stats)


if __name__ == "__main__":
    main()
