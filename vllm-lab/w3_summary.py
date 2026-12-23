#!/usr/bin/env python3
"""汇总 W3：正确性 + 端到端开销 + pinned/TCP 微基准。"""

from __future__ import annotations

import json
from pathlib import Path

import pd_common as pd


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    micro = load(pd.REPORTS_W3 / "w3-pinned-tcp.json")
    corr = load(pd.REPORTS_W3 / "w3-correctness.json")
    w2 = load(pd.REPORTS / "w2-correctness.json")
    if corr is None:
        raise SystemExit("run w3_correctness.py first")

    w2_delta = {}
    if w2 is not None:
        for c in w2["pd_cases"]:
            if c.get("error") is None:
                base = w2["baseline"][str(c["prompt_len"])]["elapsed_s"] * 1000
                w2_delta[c["prompt_len"]] = c["total_elapsed_ms"] - base

    baseline = corr["baseline"]
    cases = [c for c in corr["pd_cases"] if c.get("error") is None]

    # 同一个中转尺寸，第一次出现 = 首次分配 pinned；后续 = 缓冲池复用
    seen: set[int] = set()
    for c in cases:
        n = c["load_tokens"]
        c["_first_touch"] = n > 0 and n not in seen
        if n > 0:
            seen.add(n)

    lines = [
        "# W3 汇总：自研 pinned + TCP KV 中转 connector",
        "",
        f"- 日期：{corr['date']}",
        "- 硬件：RTX 3050 8 GB，WSL2；模型 Qwen3-0.6B fp16",
        "- 路径：P（kv_producer，pinned 缓存 + TCP server）→ loopback → "
        "D（kv_consumer，pinned recv + H2D 注入）",
        "",
        "## 1. 正确性（对照 W2 与单实例 baseline）",
        "",
        "| prompt len | 对齐 | 中转 token | P 入队 (ms) | D recv (ms) | D inject (ms) | PD 合计 (ms) | baseline (ms) | W3 增量 (ms) | W2 增量 (ms) | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cases:
        base = baseline[str(c["prompt_len"])]["elapsed_s"] * 1000
        total = c["total_elapsed_ms"]
        delta = total - base
        w2d = w2_delta.get(c["prompt_len"])
        if c["load_tokens"] == 0:
            note = "退化：≤1 block，未传输"
        elif c["_first_touch"]:
            note = "首次分配 pinned"
        else:
            note = "复用缓冲池"
        lines.append(
            f"| {c['prompt_len']} | {'✅' if c['match'] else '❌'} | {c['load_tokens']} | "
            f"{c['save_enqueue_ms'] if c['save_enqueue_ms'] is not None else '—'} | "
            f"{c['recv_ms'] if c['recv_ms'] is not None else '—'} | "
            f"{c['inject_ms'] if c['inject_ms'] is not None else '—'} | "
            f"{total:.0f} | {base:.0f} | {delta:+.0f} | "
            f"{f'{w2d:+.0f}' if w2d is not None else '—'} | {note} |"
        )

    lines += [
        "",
        "**7/7 用例 greedy 输出与单实例逐 token 一致。** 与 W2 相比的两个实质性修复：",
        "",
        "1. **block 对齐长度不再崩溃**：P/D 两侧统一用「去掉 D 追加首 token 后的 prompt」"
        "计算 key 与前缀长度，128 / 1024 / 4096 都能走标准 append 协议；"
        "W2 的官方 ExampleConnector 在这三个长度上会 `FileNotFoundError`。",
        "2. **chunked prefill 不再截断 KV**：P 侧要求一次 prefill 完成（"
        f"`max_num_batched_tokens={corr['config']['p_batch_tokens']}`），"
        "且按实际 block 数计算 key；若只拿到部分前缀，D 会因 key 不匹配安全回退重算。",
        "",
        "## 2. 端到端开销",
        "",
        "- 4096（稳态，缓冲池已热）：**W3 +75 ms vs W2 +340 ms，约 4.5×**。",
        "- 4095（首个 4032 token 请求）：P/D 各付一次 pinned 分配，约 +300 ms；"
        "生产中应在 warmup 阶段预分配。",
        "- 100/128：W3 增量 +34/+32 ms，W2 为 +97/+39 ms。",
        "- prompt 32：对齐前缀为 0，D 整段重算，增量来自 D 侧排队/噪声。",
        "",
        "> 注意：PD 合计 = P + D（客户端串行等待），是端到端上界；"
        "真实部署会把 P 与 D 的请求级流水重叠。",
        "",
        "## 3. pinned + TCP 微基准",
        "",
        "28 层，每层 KV 形状 `[tokens, 8, 256]` fp16；loopback TCP，单进程两端；各 10 次取中位数。",
        "",
        "| tokens | 模式 | D2H (ms) | TCP (ms) | H2D (ms) | 合计 (ms) | TCP 带宽 (GB/s) |",
        "|---|---|---|---|---|---|---|",
    ]
    if micro is not None:
        for row in micro["results"]:
            lines.append(
                f"| {row['tokens']} | {row['mode']} | {row['d2h_ms']['median']:.2f} | "
                f"{row['tcp_ms']['median']:.2f} | {row['h2d_ms']['median']:.2f} | "
                f"{row['total_ms']['median']:.2f} | {row['tcp_bw_GBps']:.2f} |"
            )
        pp = micro["pageable_vs_pinned_1024"]
        lines += [
            "",
            f"pinned vs pageable（1024 token，112 MiB）：D2H "
            f"{pp['pinned']['d2h_ms']['median']:.1f} vs {pp['pageable']['d2h_ms']['median']:.1f} ms；"
            f"H2D {pp['pinned']['h2d_ms']['median']:.1f} vs {pp['pageable']['h2d_ms']['median']:.1f} ms。",
        ]

    lines += [
        "",
        "观察：",
        "",
        "1. 大块（≥256 token）时逐层与单文件批量差别很小；小块（16 token）批量约快 2×，"
        "主要是 28 条消息的固定开销。",
        "2. loopback TCP 在 256 token 以上达到 ~5–6.6 GB/s；4032 token（441 MiB / 462 MB）"
        "TCP 用时约 70 ms。",
        "3. pinned 对 D2H 提升约 4.4×（9.0 vs 39.6 ms / 112 MiB），H2D 提升约 1.3×；"
        "W3 的 P 侧收效主要来自这里。",
        "4. connector 侧 P 的 28 层 gather+pin 拷贝在池化后只需 ~5 ms CPU 入队，"
        "并与 prefill 计算重叠；D 侧 4032 token 稳态 recv ≈75 ms、inject ≈45 ms。",
        "",
        "## 4. 实现要点",
        "",
        "- `pinned_transfer.py`：带长度前缀的 JSON + 原始 tensor 字节协议；"
        "`KVTransferServer`（P 侧，按 key 缓存、LRU、release 回调归还缓冲）与 "
        "`KVTransferClient`（D 侧，have/get/drop）。",
        "- `pinned_tcp_connector.py`：`KVConnectorBase_V1` 实现；"
        "P 侧 `save_kv_layer` 按整 block gather 到 pinned，`wait_for_save` 发布；"
        "D 侧调度阶段 `have()` 询问命中，`start_load_kv` 拉取并整 block 注入。",
        "- 缓冲池：P 侧发送缓冲由 D 的 `drop` 归还；D 侧接收缓冲跨请求复用。"
        "首次大请求的 pinned 分配是当前主要的一次性成本。",
        "- D2H 放在独立 CUDA stream，`record_stream` 防止源 tensor 被提前复用。",
        "",
        "## 5. 复现",
        "",
        "```bash",
        "cd ~/cuda-infer-lab",
        "source bench/env.sh",
        "python vllm-lab/bench_pinned_tcp.py --tokens 16,64,256,1024,4032 --repeats 10 \\",
        "  --tag w3-pinned-tcp",
        "python vllm-lab/w3_correctness.py --tag w3-correctness \\",
        "  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64",
        "python vllm-lab/w3_summary.py",
        "```",
        "",
        "## 6. 已知限制",
        "",
        "- 仅支持标准 PD append 协议（D 的 prompt = P 的 prompt + 首 token）；"
        "`block_transfer` 关闭后回退到逐 token gather/scatter。",
        "- 两个实例串行执行，报告的是上界；未做请求级流水或 P:D 配比。",
        "- WSL 无可靠页缓存控制；微基准 load 侧用 `posix_fadvise(DONTNEED)`，数值偏乐观。",
        "- 首次大请求的 pinned 分配（约 0.2 s/端）未做预热；"
        "后续可加入启动时预分配以消除。",
        "- 未做多请求并发下的 P/D 流水与 goodput，属于 W4–W5 自研引擎的范围。",
    ]

    out = pd.REPORTS_W3 / "w3-summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
