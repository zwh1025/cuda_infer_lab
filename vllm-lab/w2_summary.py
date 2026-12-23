#!/usr/bin/env python3
"""汇总 W2 结果：正确性 + 端到端开销 + 磁盘 KV 中转微基准。

读取：
    reports/W2/w2-correctness.json
    reports/W2/w2-kv-disk-b{16,32,64}-microbench.json
    reports/W2/w2-kv-disk-smoke-microbench.json（无 fsync 参考）
输出：
    reports/W2/w2-summary.md
"""

from __future__ import annotations

import json
from pathlib import Path

import pd_common as pd


def load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def fmt_ms(value):
    return f"{value:.1f}" if isinstance(value, (int, float)) else "—"


def main() -> None:
    correctness = load(pd.REPORTS / "w2-correctness.json")
    if correctness is None:
        raise SystemExit("run w2_correctness.py first")
    cases = correctness["pd_cases"]
    baseline = correctness["baseline"]

    lines = [
        "# W2 汇总：同卡 PD 分离（vLLM ExampleConnector 磁盘中转）",
        "",
        f"- 日期：{correctness['date']}",
        "- 模型：Qwen3-0.6B fp16，单卡 RTX 3050 8 GB，WSL2",
        "- 协议：P（8100, kv_producer）→ 共享磁盘 → D（8200, kv_consumer）",
        "- 采样：temperature=0、ignore_eos，逐 token 与单实例 baseline 对比",
        "",
        "## 1. 正确性",
        "",
        "| prompt len | 模式 | 对齐 | 注入 token | P (ms) | D (ms) | PD 合计 (ms) | baseline (ms) | 增量 (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    ok = 0
    for c in cases:
        if c.get("error") is not None:
            lines.append(
                f"| {c['prompt_len']} | {c['mode']} | ❌ ERROR | — | — | — | — | — | — |"
            )
            continue
        base_ms = baseline[str(c["prompt_len"])]["elapsed_s"] * 1000
        total = c["total_elapsed_ms"]
        ok += int(bool(c["match"]))
        lines.append(
            f"| {c['prompt_len']} | {c['mode']} | {'✅' if c['match'] else '❌'} | "
            f"{c['d_inject_tokens_total']} | {fmt_ms(c['p_elapsed_ms'])} | "
            f"{fmt_ms(c['d_elapsed_ms'])} | {fmt_ms(total)} | {fmt_ms(base_ms)} | "
            f"{total - base_ms:+.0f} |"
        )
    lines += [
        "",
        f"**{ok}/{len(cases)} 个用例 greedy 输出与单实例逐 token 一致。**",
        "",
        "读法：",
        "",
        "- 注入 token 数是真正从磁盘加载进 D 的 KV 前缀长度，等于 `align(prompt_len-1, 64)`；"
        "prompt ≤ 64 时为 0，D 整段重算。",
        "- P 耗时包含 prefill + 把 KV 写盘；D 耗时包含读盘 + 丢弃对齐尾部的重算 + 输出解码。",
        "- PD 合计 = P + D 是「客户端串行」的上界（先等 P 完成再发 D），"
        "不是部署形态下的端到端延迟；真实系统会做请求级流水。",
        "",
        "## 2. 磁盘 KV 中转微基准",
        "",
        "28 层、每层一个 safetensors 文件（ExampleConnector 的实际粒度），"
        "各 20 次，`--fsync` 保证落盘；load 前用 `posix_fadvise(DONTNEED)` 驱逐页缓存。",
        "",
        "| block tokens | 每层大小 | 单层 save (ms) | 单层 load (ms) | 28 层 save (ms) | 28 层 load (ms) | 单文件 save (ms) | 单文件 load (ms) | 28 层有效带宽 (GB/s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for block in (16, 32, 64):
        data = load(pd.REPORTS / f"w2-kv-disk-b{block}-microbench.json")
        if data is None:
            continue
        lines.append(
            f"| {block} | {data['per_layer_bytes']/1024:.0f} KiB | "
            f"{data['save_single_layer_ms']['median']:.2f} | "
            f"{data['load_single_layer_ms']['median']:.2f} | "
            f"{data['save_all_layers_ms']['median']:.1f} | "
            f"{data['load_all_layers_ms']['median']:.1f} | "
            f"{data['save_bulk_file_ms']['median']:.2f} | "
            f"{data['load_bulk_file_ms']['median']:.2f} | "
            f"{data['effective_bw_all_layers_GBps']:.3f} |"
        )

    smoke = load(pd.REPORTS / "w2-kv-disk-smoke-microbench.json")
    if smoke is not None:
        lines += [
            "",
            f"参考（无 fsync，5 次，16 token/块）：28 层 save "
            f"{smoke['save_all_layers_ms']['median']:.1f} ms、load "
            f"{smoke['load_all_layers_ms']['median']:.1f} ms；"
            f"单文件 save {smoke['save_bulk_file_ms']['median']:.2f} ms、"
            f"load {smoke['load_bulk_file_ms']['median']:.2f} ms。",
        ]

    lines += [
        "",
        "观察：",
        "",
        "1. **fsync 是主要成本**：带 fsync 时 28 层写盘约 130 ms，且几乎与 block 大小无关——"
        "每文件一次的元数据/落盘开销压过了 64–256 KiB 的数据量。",
        "2. **逐层文件 vs 单文件批量差 5–20 倍**：同样数据量，单文件 save 5.7–9.6 ms、"
        "load 1.1–2.7 ms；ExampleConnector 的 28 文件粒度本身就很贵。",
        "3. **端到端增量远大于纯磁盘读写**：4095/4096 prompt 每次约 441 MiB（462 MB）KV，"
        "PD 合计比 baseline 多约 0.34 s，对应约 1.3 GB/s；剩余成本主要是 "
        "GPU→pageable CPU→GPU 的显式拷贝（WSL 无 pinned memory）与逐层 Python 调用。",
        "4. 这正是 W3 的动机：pinned 环形缓冲 + 批量传输 + TCP loopback，"
        "目标是把「每层一次文件 + 两次拷贝」压成一次批量拷贝。",
        "",
        "## 3. 复现",
        "",
        "```bash",
        "cd ~/cuda-infer-lab",
        "source bench/env.sh",
        "python vllm-lab/w2_correctness.py --tag w2-correctness \\",
        "  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64",
        "for b in 16 32 64; do",
        "  python vllm-lab/bench_kv_disk.py --block-tokens $b --repeats 20 --fsync \\",
        "    --tag w2-kv-disk-b$b",
        "done",
        "python vllm-lab/w2_summary.py",
        "```",
        "",
        "原始数据：`reports/W2/w2-correctness.json`、`reports/W2/*-microbench.json`；"
        "服务日志：`reports/W2/w2-correctness-*-*.log`。",
        "",
        "限制与官方 connector 的两个 bug 详见 `reports/W2/w2-correctness.md`。",
    ]
    out = pd.REPORTS / "w2-summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
