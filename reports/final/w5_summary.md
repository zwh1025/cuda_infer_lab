# W4–W5 汇总：nano-vllm 自研 PD 引擎

- 日期：2026-12-09
- 硬件：RTX 3050 8 GB，WSL2；模型 Qwen3-0.6B（bf16）
- 基线：上游 nano-vllm `chunked-prefill` 分支（commit 8d63a98），
  attention 后端替换为 FlashInfer paged prefill/decode
- 目录：`nanovllm-pd/`

## 1. 架构

```
父进程（调度/压测）
  ├── P 进程：ModelRunner + chunked prefill
  │     ├── 预填充（可切块）→ 采样首 token
  │     ├── 把 seq 的 paged KV 按 block gather 到 pinned host
  │     └── KVTransferServer（loopback TCP，按 key 提供）
  └── D 进程：ModelRunner + decode
        ├── 后台线程按 key 拉取 pinned KV（与 decode 重叠）
        ├── H2D 整 block 注入自己的 paged cache
        └── 继续 decode，逐 token 计时
```

- 两侧各加载一份 0.6B 模型，KV block size 64，显式 block 预算
  （`p_blocks` / `d_blocks`），避免两个进程按空闲显存互相挤占。
- P 的 `ModelRunner` 用 FlashInfer `BatchPrefillWithPagedKVCacheWrapper`
  做 chunked prefill；D 用 `BatchDecodeWithPagedKVCacheWrapper`。
- KV 复用 W3 的 pinned + TCP 原语，bf16 按 uint8 视图零拷贝收发。

## 2. 正确性

| 用例 | 结果 |
|---|---|
| PD vs 单进程参考（128 / 1000 / 2048，greedy 16 token） | 3/3 逐 token 一致 |
| chunked prefill（P batch=512，prompt 1000 / 2048） | 一致；分别切 2 / 4 块 |
| P 侧 prefix cache（重复 2048 prompt） | 一致；第二次 cached=2048，TTFT 303 → 121 ms |
| D 侧 prefix reuse（重复 1000 prompt，4 次） | 一致；15/16 block 复用，只拉 1 块，import ≈95 → 35 ms |

D 侧复用的做法：D 保留已导入的 block 并登记整块哈希；新请求先按前缀哈希匹配，
复用的 block 只增 ref_count，不重复传输；P 的 TCP server 支持 `start_block`
切片，只发送缺失的后缀块。

## 3. chunked prefill 对 PD 的影响

固定负载：24 请求、qps 3、max_inflight 8、输入 128–512、输出 24、P/D 并发上限 8/8。

| P batch tokens | TTFT p50 (ms) | TTFT p99 (ms) | ITL p99 (ms) | ITL p99.9 (ms) | goodput (req/s) | SLO 通过 |
|---|---|---|---|---|---|---|
| 1024 | 79.9 | 115.8 | 54.1 | 75.9 | 1.75 | 19/24 |
| 512 | 75.6 | 127.8 | 49.7 | 71.9 | 1.85 | 20/24 |
| 128 | 131.2 | 226.0 | 50.0 | 71.8 | 1.84 | 20/24 |

读法：

- 与 W1 的单实例结论不同，这里 P/D 是两个进程共享同一张 GPU。把 P 的 chunk
  从 1024 降到 128，ITL p99 并没有明显下降（50–54 ms 区间），但 TTFT 显著变差
  （p99 116 → 226 ms）。原因是 D 的 decode 抖动主要来自跨进程的 GPU 时间片争用
  和 WSL 调度，而不是单个 P step 的长度。
- 512 是本负载下的折中点：TTFT 与 1024 相当，ITL p99 略低，goodput 最高。

## 4. P/D 配比（用两侧并发上限近似）

同一负载，P batch=512；`p_seqs`/`d_seqs` 是 P 的 prefill batch 与 D 的 decode batch 上限。

| P:D | goodput (req/s) | TTFT p50/p99 (ms) | ITL p50/p99/p99.9 (ms) | SLO 通过 |
|---|---|---|---|---|
| 1:1 (8/8) | **1.85** | 75.6 / 127.8 | 26.1 / 49.7 / 71.9 | 20/24 |
| 1:2 (4/16) | 1.75 | 77.1 / 133.3 | 26.3 / 51.0 / 71.3 | 19/24 |
| 2:1 (16/4) | 1.66 | 78.8 / 123.2 | 26.7 / 51.5 / 73.2 | 18/24 |

- 本负载输出只有 24 token，decode 压力相对小；1:1 最优，把资源向 P 倾斜（2:1）
  反而因为 decode batch 被限到 4 而略微降低 goodput。
- 差异约 10%，在 24 请求、WSL 计时噪声下只能作为趋势参考；更大规模需要更多请求
  和重复取中位数。

## 5. 中转开销占比

上述压测中 `import_ms_mean` ≈ 136–151 ms，占每请求总时延的 **14–15%**。
这包含排队等待（D 的导入线程串行处理、与 decode 交错），不是纯网络时间；
W3 微基准给出的 4032 token 纯传输约 70 ms TCP + 35 ms D2H/H2D。

## 6. 已知限制

- 单卡上 P/D 共享 GPU，无法消除算力争用；真正的隔离需要多卡。
- 配比不是多实例部署，而是单 P + 单 D 的并发上限近似；严格的多实例配比需要
  调度层和更多显存。
- D 侧 prefix reuse 不做淘汰：复用块永久保留，混合负载会耗尽 block 预算。
  实验中靠小规模负载和固定 prompt 控制。
- P 侧即使 D 复用了前缀，仍会把完整 prompt 的 KV gather 到 pinned（网络省了，
  gather 没省）；后续可按 D 的 reuse 数跳过 gather。
- 压测样本量小（24 请求），p99 波动明显；数字用于趋势而非绝对性能。

## 7. 复现

```bash
cd ~/cuda-infer-lab/nanovllm-pd
export CUDA_HOME=~/cuda-shim
export PATH=$HOME/cuda-infer-lab/.venv/bin:$PATH
export PYTHONPATH=$PWD
export HF_HUB_OFFLINE=1

# 单进程参考（block 64）
python ref_gen.py --batch-tokens 4096 --block-size 64 --out /tmp/ref64.json

# PD 正确性 / 特性 / decode 前缀复用
python pd_smoke.py
python pd_features.py
python pd_prefix_pd.py

# 并发压测（chunk 扫描 / 配比）
python pd_bench.py --tag w5-chunk-512 --qps 3 --num-requests 24 \
  --input-min 128 --input-max 512 --output-len 24 --max-inflight 8 \
  --p-seqs 8 --d-seqs 8 --p-batch-tokens 512
```

原始数据：`reports/W5/*.json`；上游代码与许可证：`nanovllm-pd/LICENSE`。
