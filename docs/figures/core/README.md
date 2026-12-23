# 三张核心图

对应 PLAN 的 DoD：ITL p99 对比图、goodput 随 P:D 配比变化图、KV 中转开销分解图。
全部由实测 JSON 生成，可一条命令复跑。

## 图 1：chunked prefill 的 ITL / TTFT 权衡

![Chunked prefill trade-off](fig1_chunked_prefill_tradeoff.png)

- **数据**：`reports/W1/chunked-v3-summary.json`
- **配置**：Qwen3-0.6B fp16，RTX 3050 8 GB，输入 3072、输出 128、50 请求、0.7 QPS。
- **读法**：chunk 从 16384 降到 512，ITL p99.9 从 279 ms 降到 70 ms（-75%），
  TTFT p50 从 299 ms 升到 369 ms（+23%），吞吐不变。
- **要点**：p99 会漏掉尖峰（样本占比 <1%），必须看 p99.9；chunk 大小是
  TTFT 与 ITL 的权衡。

## 图 2：goodput 随 P:D 配比变化

![Goodput vs P:D ratio](fig2_goodput_ratio.png)

- **数据**：`reports/W5/w5-ratio-1to1.json`、`w5-ratio-1to2.json`、`w5-ratio-2to1.json`
- **配置**：nano-vllm PD 引擎，Qwen3-0.6B bf16，24 请求、qps 3、输入 128–512、
  输出 24、max_inflight 8；SLO 为 TTFT ≤ 1 s、ITL ≤ 50 ms。
- **读法**：1:1（P/D 各 8 并发）goodput 最高（1.85 req/s，20/24 达标）；
  1:2 和 2:1 分别降到 1.75 / 1.66。本负载输出短、decode 压力小，向 P 倾斜
  （2:1，D 并发上限 4）反而让请求在 D 侧排队。
- **注意**：配比用两侧并发上限近似，不是多实例部署；样本 24 请求，趋势参考。

## 图 3：KV 中转开销分解

![KV transfer breakdown](fig3_kv_transfer_breakdown.png)

- **数据**：
  - `reports/W2/w2-correctness.json`、`reports/W3/w3-correctness.json`（4096 PD 增量）；
  - `reports/W3/w3-pinned-tcp.json`（4032 token 分段耗时、pinned vs pageable）。
- **读法**：
  - (a) 4096 prompt 的 PD 额外开销：磁盘 +340 ms → pinned+TCP +75 ms（4.5×）；
  - (b) 4032 token（441 MiB / 462 MB）的分段中位数：D2H 35 ms、TCP 70 ms
    （6.65 GB/s）、H2D 36 ms，合计 141 ms；
  - (c) 112 MiB 的 pinned vs pageable：D2H 9.0 vs 39.6 ms（4.4×），H2D 9.1 vs 12.2 ms。
- **注意**：4032 × 4 KiB × 28 层 = 462,422,016 B = **441 MiB = 462 MB**；
  图表统一用 MiB。单位换算错误是这类图最常见的坑。

## 复现

```bash
cd ~/cuda-infer-lab
.venv/bin/python bench/plot_core_figures.py
```

脚本只读取 `reports/` 下的 JSON，不依赖 GPU；换数据后重跑即可更新三张图。
