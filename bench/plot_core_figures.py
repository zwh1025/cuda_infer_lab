#!/usr/bin/env python3
"""生成项目三张核心图（DoD）：
1. chunked prefill 的 ITL p99.9 / TTFT p50 权衡（W1）
2. goodput 随 P:D 配比变化（W5）
3. KV 中转开销分解（W2 disk vs W3 pinned+TCP）

用法：
    python bench/plot_core_figures.py
输出：
    reports/core-figs/fig1_chunked_prefill_tradeoff.png
    reports/core-figs/fig2_goodput_ratio.png
    reports/core-figs/fig3_kv_transfer_breakdown.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "core-figs"

C_BLUE = "#4C72B0"
C_ORANGE = "#DD8452"
C_GREEN = "#55A868"
C_GREY = "#8C8C8C"
C_RED = "#C44E52"
GRID = "#E6E6E6"


def style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return path


# ---------------------------------------------------------------- 图 1
def fig1() -> None:
    data = json.loads((ROOT / "reports/W1/chunked-v3-summary.json").read_text())
    chunks = [r["chunk"] for r in data]
    itl = [r["p99.9_itl_ms"] for r in data]
    ttft = [r["p50_ttft_ms"] for r in data]
    x = np.arange(len(chunks))

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    colors = [C_GREEN if c == 512 else C_BLUE for c in chunks]
    bars = ax.bar(x, itl, width=0.55, color=colors, zorder=3)
    for b, v in zip(bars, itl):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 7, f"{v:.0f}",
            ha="center", va="bottom", fontsize=10,
            color=C_GREEN if v == min(itl) else C_BLUE, fontweight="bold",
        )
    ax.set_xticks(x, [str(c) for c in chunks])
    ax.set_xlabel("max_num_batched_tokens (chunk size)", fontsize=10)
    ax.set_ylabel("ITL p99.9 (ms)", fontsize=10)
    ax.set_ylim(0, max(itl) * 1.28)
    style(ax)

    ax2 = ax.twinx()
    ax2.plot(x, ttft, color=C_ORANGE, marker="o", markersize=6, linewidth=2.2, zorder=4)
    for xi, v in zip(x, ttft):
        ax2.annotate(
            f"{v:.0f}", (xi, v), textcoords="offset points", xytext=(0, 9),
            ha="center", color=C_ORANGE, fontsize=9,
        )
    ax2.set_ylabel("TTFT p50 (ms)", color=C_ORANGE, fontsize=10)
    ax2.tick_params(axis="y", colors=C_ORANGE)
    ax2.set_ylim(min(ttft) * 0.88, max(ttft) * 1.10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_ORANGE)

    handles = [
        Patch(color=C_BLUE, label="ITL p99.9"),
        Patch(color=C_GREEN, label="ITL p99.9 @ chunk=512"),
        Line2D([0], [0], color=C_ORANGE, marker="o", label="TTFT p50"),
    ]
    ax.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8.5)
    ax.set_title(
        "Chunked prefill: ITL tail vs TTFT trade-off",
        fontsize=12.5, fontweight="bold", loc="left", pad=26,
    )
    ax.text(
        0, 1.02,
        "ITL p99.9 279 → 70 ms (−75%) · TTFT p50 299 → 369 ms (+23%)",
        transform=ax.transAxes, fontsize=8.5, color=C_GREY,
    )
    fig.text(
        0.01, -0.03,
        "Qwen3-0.6B fp16 · RTX 3050 8 GB · 3072-token input · 128-token output · "
        "50 requests · 0.7 QPS",
        fontsize=8, color="#555555",
    )
    save(fig, "fig1_chunked_prefill_tradeoff.png")


# ---------------------------------------------------------------- 图 2
def fig2() -> None:
    specs = [
        ("1:1\n(8/8)", "w5-ratio-1to1.json"),
        ("1:2\n(4/16)", "w5-ratio-1to2.json"),
        ("2:1\n(16/4)", "w5-ratio-2to1.json"),
    ]
    labels, good, itl, passed = [], [], [], []
    for label, name in specs:
        d = json.loads((ROOT / "reports/W5" / name).read_text())
        labels.append(label)
        good.append(d["goodput_req_s"])
        itl.append(d["itl_p99_ms"])
        passed.append(d["slo_pass"])

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    colors = [C_GREEN if g == max(good) else C_BLUE for g in good]
    bars = ax.bar(x, good, width=0.55, color=colors, zorder=3)
    for b, v, p in zip(bars, good, passed):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 0.04,
            f"{v:.2f}\n({p}/24 SLO)", ha="center", va="bottom",
            fontsize=9.5, color=C_GREEN if v == max(good) else C_BLUE,
            fontweight="bold",
        )
    ax.set_xticks(x, labels)
    ax.set_xlabel("P:D ratio (P seqs / D seqs)", fontsize=10)
    ax.set_ylabel("goodput@SLO (req/s)", fontsize=10)
    ax.set_ylim(0, max(good) * 1.42)
    style(ax)

    ax2 = ax.twinx()
    ax2.plot(x, itl, color=C_ORANGE, marker="s", markersize=6, linewidth=2.2, zorder=4)
    for xi, v in zip(x, itl):
        ax2.annotate(
            f"{v:.1f}", (xi, v), textcoords="offset points", xytext=(0, 9),
            ha="center", color=C_ORANGE, fontsize=9,
        )
    ax2.set_ylabel("ITL p99 (ms)", color=C_ORANGE, fontsize=10)
    ax2.tick_params(axis="y", colors=C_ORANGE)
    ax2.set_ylim(min(itl) * 0.94, max(itl) * 1.08)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_ORANGE)

    handles = [
        Patch(color=C_BLUE, label="goodput@SLO"),
        Patch(color=C_GREEN, label="best goodput"),
        Line2D([0], [0], color=C_ORANGE, marker="s", label="ITL p99"),
    ]
    ax.legend(handles=handles, loc="upper right", ncol=1, frameon=False, fontsize=8.5)
    ax.set_title(
        "Goodput vs P:D ratio",
        fontsize=12.5, fontweight="bold", loc="left", pad=26,
    )
    ax.text(
        0, 1.02,
        "24 requests · qps 3 · input 128–512 · output 24 · SLO TTFT≤1 s, ITL≤50 ms",
        transform=ax.transAxes, fontsize=8.5, color=C_GREY,
    )
    fig.text(
        0.01, -0.03,
        "nano-vllm PD engine · Qwen3-0.6B bf16 · RTX 3050 8 GB · P batch=512",
        fontsize=8, color="#555555",
    )
    save(fig, "fig2_goodput_ratio.png")


# ---------------------------------------------------------------- 图 3
def fig3() -> None:
    w2 = json.loads((ROOT / "reports/W2/w2-correctness.json").read_text())
    w3 = json.loads((ROOT / "reports/W3/w3-correctness.json").read_text())

    def delta(d, length=4096):
        base = d["baseline"][str(length)]["elapsed_s"] * 1000
        case = next(
            c for c in d["pd_cases"]
            if c["prompt_len"] == length and c.get("error") is None
        )
        return case["total_elapsed_ms"] - base

    d_disk = delta(w2)
    d_pin = delta(w3)

    micro = json.loads((ROOT / "reports/W3/w3-pinned-tcp.json").read_text())
    row = next(
        r for r in micro["results"]
        if r["tokens"] == 4032 and r["mode"] == "per-layer"
    )
    d2h = row["d2h_ms"]["median"]
    tcp = row["tcp_ms"]["median"]
    h2d = row["h2d_ms"]["median"]
    total = row["total_ms"]["median"]
    bw = row["tcp_bw_GBps"]

    pp = micro["pageable_vs_pinned_1024"]
    pinned = [pp["pinned"]["d2h_ms"]["median"], pp["pinned"]["h2d_ms"]["median"]]
    pageable = [pp["pageable"]["d2h_ms"]["median"], pp["pageable"]["h2d_ms"]["median"]]

    fig, axes = plt.subplots(
        1, 3, figsize=(13.6, 4.0),
        gridspec_kw={"width_ratios": [1.0, 1.15, 1.0]},
    )

    # (a) PD overhead
    ax = axes[0]
    vals = [d_disk, d_pin]
    bars = ax.bar(
        ["Disk\n(ExampleConnector)", "Pinned + TCP\n(this work)"],
        vals, width=0.55, color=[C_GREY, C_GREEN], zorder=3,
    )
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 8, f"+{v:.0f} ms",
            ha="center", va="bottom", fontsize=10,
            color=C_GREY if v == max(vals) else C_GREEN, fontweight="bold",
        )
    ax.set_ylim(0, max(vals) * 1.32)
    ax.set_ylabel("PD overhead vs single instance (ms)", fontsize=9.5)
    ax.set_title("(a) 4096-token prompt", fontsize=11, fontweight="bold", loc="left")
    style(ax)
    ax.text(
        0.5, max(vals) * 1.14, f"{d_disk / d_pin:.1f}× lower",
        ha="center", fontsize=10, color=C_GREEN, fontweight="bold",
    )

    # (b) transfer stages
    ax = axes[1]
    stages = ["D2H", "TCP\n(loopback)", "H2D"]
    vals = [d2h, tcp, h2d]
    bars = ax.bar(
        stages, vals, width=0.6,
        color=[C_BLUE, C_ORANGE, C_GREEN], zorder=3,
    )
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )
    ax.set_ylim(0, max(vals) * 1.34)
    ax.set_ylabel("median time (ms)", fontsize=9.5)
    ax.set_title("(b) 4032 tokens / 441 MiB", fontsize=11, fontweight="bold", loc="left")
    style(ax)
    ax.text(
        0.5, max(vals) * 1.16,
        f"TCP {bw:.2f} GB/s · total {total:.0f} ms",
        ha="center", fontsize=9.5, color=C_GREY,
    )

    # (c) pinned vs pageable
    ax = axes[2]
    x = np.arange(2)
    width = 0.36
    b1 = ax.bar(x - width / 2, pinned, width, color=C_BLUE, label="pinned", zorder=3)
    b2 = ax.bar(x + width / 2, pageable, width, color=C_GREY, label="pageable", zorder=3)
    for bars in (b1, b2):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2, b.get_height() + 0.8,
                f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=9,
            )
    ax.set_xticks(x, ["D2H", "H2D"])
    ax.set_ylim(0, max(pageable) * 1.34)
    ax.set_ylabel("median time (ms / 112 MiB)", fontsize=9.5)
    ax.set_title("(c) pinned vs pageable", fontsize=11, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    style(ax)
    ax.text(
        0.5, max(pageable) * 1.16,
        f"D2H {pageable[0] / pinned[0]:.1f}× faster",
        ha="center", fontsize=9.5, color=C_GREEN, fontweight="bold",
    )

    fig.suptitle(
        "KV transfer cost breakdown: disk vs pinned memory + TCP",
        fontsize=13, fontweight="bold", x=0.01, ha="left", y=1.04,
    )
    fig.text(
        0.01, -0.02,
        "Qwen3-0.6B · RTX 3050 8 GB · WSL2 · W3 microbench: 28 layers, fp16 KV, loopback TCP",
        fontsize=8, color="#555555",
    )
    fig.tight_layout()
    save(fig, "fig3_kv_transfer_breakdown.png")


def main() -> None:
    fig1()
    fig2()
    fig3()


if __name__ == "__main__":
    main()
