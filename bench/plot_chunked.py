#!/usr/bin/env python3
"""Plot W1 chunked prefill sweep results (ITL p99.9 vs TTFT p50)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "reports" / "W1" / "chunked-v3-summary.json"
OUT = ROOT / "reports" / "W1" / "chunked-v3.png"

rows = json.loads(SUMMARY.read_text())
labels = [str(r["chunk"]) for r in rows]
x = list(range(len(rows)))
itl = [r["p99.9_itl_ms"] for r in rows]
ttft = [r["p50_ttft_ms"] for r in rows]
colors = ["#c0392b", "#e67e22", "#f1c40f", "#27ae60"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)

bars1 = ax1.bar(x, itl, color=colors, width=0.6)
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_xlabel("max_num_batched_tokens")
ax1.set_ylabel("ITL p99.9 (ms)")
ax1.set_title("Tail ITL vs chunk size")
for bar, val in zip(bars1, itl):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 5, f"{val:.0f}",
             ha="center", va="bottom", fontsize=9)
ax1.set_ylim(0, max(itl) * 1.2)
ax1.grid(axis="y", alpha=0.3)

bars2 = ax2.bar(x, ttft, color=colors, width=0.6)
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
ax2.set_xlabel("max_num_batched_tokens")
ax2.set_ylabel("TTFT p50 (ms)")
ax2.set_title("Median TTFT vs chunk size")
for bar, val in zip(bars2, ttft):
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 3, f"{val:.0f}",
             ha="center", va="bottom", fontsize=9)
ax2.set_ylim(0, max(ttft) * 1.25)
ax2.grid(axis="y", alpha=0.3)

fig.suptitle(
    "Qwen3-0.6B on RTX 3050: chunked prefill tradeoff "
    "(3072 in / 128 out, 0.7 QPS)",
    fontsize=9,
)
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print(OUT)
