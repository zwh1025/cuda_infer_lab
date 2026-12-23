# cuda-infer-lab 项目总览

> **历史文档说明（2026-12-23）**：本文保留早期实验记录。7B 1P1D 早期 SLO 91/100 口径漏掉了 P→D 首二间隔；按 closeout 复算，补回首二间隔后完整流式 SLO 为 0/100。最终结论与修正口径以 [FINAL-REPORT.md](FINAL-REPORT.md) 为准。


> 单卡 RTX 3050（8 GB）上的 LLM 推理 Prefill/Decode 分离实验与自研 PD 引擎，
> 并在云端 2×RTX 4090 D 上完成 Qwen2.5-7B 1P1D 验证。
> 目标岗位：AI Infra / 大模型推理优化（vLLM、SGLang 方向）。

## 0. 一句话版本

在单卡 RTX 3050 8 GB 上，用 vLLM 0.34 打通同卡 PD 双实例，自研 pinned memory + TCP
的 KV connector（4096 prompt 的 PD 额外开销从磁盘方案的 340 ms 降到 75 ms），并基于
nano-vllm 二次开发双进程 PD 引擎，支持 chunked prefill、P/D 双侧前缀复用与 P:D 配比
压测；全部推理输出与单实例 greedy 逐 token 对齐。云端在单卡 RTX 4090 D 上复跑了
W1–W5，并在 2×RTX 4090 D 上用 Qwen2.5-7B + NixlConnector 跑通 1P1D：
ITL p99 从单实例 116.3 ms 降到 19.9 ms，goodput@SLO 从 0.05 提升到 1.61 req/s。

## 1. 项目状态（以 2026-12-21 为准）

| 阶段 | 内容 | 状态 |
|---|---|---|
| W1 | 环境、baseline、chunked prefill 消融 | ✅ |
| W2 | vLLM 同卡双实例 + ExampleConnector 磁盘中转 | ✅ |
| W3 | 自研 pinned + TCP connector | ✅ |
| W4–W5 | nano-vllm 双进程 PD 引擎、chunked prefill、前缀复用、配比/goodput | ✅（本地） |
| W6–W7 | CUDA 算子项目（GEMM + Nsight Compute） | ✅ 在 `cuda-ops-lab/`，与本项目分开 |
| W8a | 云端单卡 RTX 4090 D 复跑 W1–W5（Qwen3-0.6B） | ✅ `reports/cloud-4090d-single-20261220/` |
| W8b | 云端 2×RTX 4090 D 1P1D（Qwen2.5-7B + NIXL） | ✅ `reports/cloud-1p1d-2x4090-20261221/` |
| W8c | 云端 4×4090 配比（2P2D/1P3D/3P1D） | ⬜ 未做 |

**重要**：本地所有性能数字来自单卡 3050；云端结果来自 RTX 4090 D 裸机。
目前**只做了 2 卡 1P1D**，没有做 4 卡 2P2D/1P3D/3P1D 配比；简历与面试中不要
声称"已在 4×4090 上验证"或"验证了 4 卡配比"。云端 1P1D 使用 Qwen2.5-7B-Instruct
（bf16），单卡云端 W1–W5 复跑使用 Qwen3-0.6B。

## 2. 要解决的问题

### 2.1 Prefill 阻塞 Decode

- Prefill 一次处理整段 prompt，是 **compute-bound** 的大 GEMM；
- Decode 每步每序列只处理 1 个 token，退化为 GEMV，是 **memory-bound**；
- 两者混批时，一个长 prefill step 会独占 GPU 时间，同批 decode 只能等，
  ITL（相邻输出 token 间隔）出现与 prefill 长度正相关的尖峰。

### 2.2 PD 分离后的 KV 交接开销

把 prefill 和 decode 放到不同实例后，KV cache 需要从 P 搬到 D。3050/4090 都没有
P2P（也不在 NVLink 域），KV 必须经主机内存中转。中转路径（D2H + 网络 + H2D）
的延迟和带宽直接决定"分离是否划算"。

### 2.3 前缀复用

多请求共享 system prompt / 长前缀时，重复 prefill 浪费算力与显存。需要按 block
做前缀缓存；PD 模式下还要考虑 **D 侧复用已经收到的 KV**，避免重复传输。

### 2.4 P/D 配比

分离后 P 与 D 的负载特征不同（算力 vs 带宽/显存），需要按负载调整 P:D 配比，
在 SLO（TTFT、ITL）约束下最大化 goodput。

## 3. 硬件与软件环境

| 项 | 配置 |
|---|---|
| GPU | RTX 3050 8 GB，sm_86（Ampere），无 P2P |
| 驱动 / CUDA | 595.97 / CUDA 13.2（Windows 驱动） |
| WSL2 | Ubuntu 26.04.1，gcc 15.2，CUDA Toolkit 13.1（`/usr/local/cuda`） |
| CPU / 内存 | i5-12600KF / 32 GB（WSL 上限 15 GB） |
| Python / 框架 | Python 3.12（uv），vLLM 0.34.0，torch 2.14.0+cu130，FlashInfer 0.7.3 |
| 模型 | Qwen3-0.6B（vLLM 实验 fp16；自研引擎 bf16） |
| 磁盘 | WSL 可用约 943 GB |

云端环境（2026-12-20/21 实测）：

| 项 | 配置 |
|---|---|
| 机器 | 学校服务器 `n1`，2×RTX 4090 D 24GB（sm_89），驱动 595.91.07，CUDA 13.2 |
| 拓扑 | GPU0↔GPU1 为 SYS（无 NVLink/P2P，KV 走 host staging/PCIe）；16 CPU / 120 GiB |
| 软件 | Ubuntu kernel 5.15，Python 3.12.3，vLLM 0.34.0，torch 2.14.0+cu130，FlashInfer 0.7.3，**NIXL 1.6.0** |
| 模型 | 单卡 4090 D W1–W5：Qwen3-0.6B；2 卡 1P1D：**Qwen2.5-7B-Instruct**（bf16，约 15GB） |

能力边界（明确没做的部分）：

| 项 | 原因 |
|---|---|
| 4 卡配比（2P2D / 1P3D / 3P1D） | 目前只有 2 张 4090，只做了 1P1D |
| RDMA / NVLink | 4090 无 NVLink，2 卡拓扑为 SYS；KV 走 host staging/PCIe |
| FP8 KV Cache | 4090 支持 sm_89，但本次实验未启用；3050 不支持 |
| 本地 3050 跑 7B | 8 GB 显存只够 0.6B；7B 只在云端 2×4090 跑 1P1D |
| 4×4090 验证 + 成文 | 留到后续 W8c |

## 4. 技术路线与架构

### 4.1 W1：单实例 baseline + chunked prefill

```text
client ──> vLLM (Qwen3-0.6B, 单实例)
              └── max_num_batched_tokens 控制 chunk 大小
```

产出：TTFT/ITL/goodput 压测框架；复现"长 prefill 阻塞 decode"；扫描 chunk 大小。

### 4.2 W2：vLLM 同卡双实例（磁盘中转）

```text
client ──> P (kv_producer, :8100) ──> 共享磁盘 ──> D (kv_consumer, :8200)
```

- 两个 vLLM 实例共享一张 3050（各 `gpu_memory_utilization=0.30`）；
- 官方 `ExampleConnector` 把每层 KV 写成 safetensors 文件，D 侧按前缀哈希读取；
- 客户端先请求 P 拿首 token，再把「prompt + 首 token」发给 D。

### 4.3 W3：自研 pinned + TCP connector

```text
P: 注意力层 → gather 整 block → pinned host → TCP server（按 key 缓存，LRU）
D: 调度时 have(key) → start_load_kv 拉取 → pinned recv → H2D 注入 paged cache
```

- 每层 KV 按 block gather，整块传输（不再逐 token）；
- P/D 两侧 pinned 缓冲池，D 用完 `drop` 归还；
- 独立 CUDA stream 做 D2H，`record_stream` 防源 tensor 提前复用；
- 统一 key/前缀长度算法，修掉官方 connector 在 block 对齐长度上的 bug。

### 4.4 W4–W5：nano-vllm 双进程 PD 引擎

```text
父进程（调度/压测）
  ├── P 进程：ModelRunner + chunked prefill
  │     ├── 预填充（可切块）→ 采样首 token
  │     ├── paged KV 按 block gather 到 pinned
  │     └── KVTransferServer（loopback TCP）
  └── D 进程：ModelRunner + decode
        ├── 后台线程按 key 拉取 KV（与 decode 重叠）
        ├── H2D 整 block 注入自己的 paged cache
        └── 继续 decode，逐 token 计时
```

关键技术点：

- fork 上游 nano-vllm `chunked-prefill` 分支（commit `8d63a98`）；
- 上游依赖的 `flash_attn_with_kvcache` 在 vLLM 自带 FA 中不可用，改用 FlashInfer
  `BatchPrefillWithPagedKVCacheWrapper` / `BatchDecodeWithPagedKVCacheWrapper`；
- 两侧各加载一份 0.6B 模型，显式 KV block 预算，独立 NCCL 端口；
- D 侧后台线程拉取 + 主线程注入，网络与 decode 重叠；
- P/D 两侧前缀复用：P 侧按 block 哈希复用已算前缀，D 侧保留已导入 block，
  只拉缺失的后缀块；
- 用两侧并发上限近似 P:D 配比，跑泊松到达的并发负载与 goodput。

## 5. 指标口径

| 指标 | 定义 |
|---|---|
| TTFT | 请求发出到收到第一个 token |
| ITL / TPOT | 相邻输出 token 间隔 / 平均每 token 时间 |
| goodput@SLO | 同时满足 TTFT 与 ITL 约束的请求吞吐 |
| 中转开销 | 每请求 KV 搬运时间、有效带宽、占端到端时延比例 |

实验固定项：模型、dtype、`max_model_len`、随机种子、warmup、请求采样方式；
报告 p50/p99，必要时 p99.9；每配置尽量重复取中位数。

## 6. 关键结果

### 6.1 W1 baseline 与 chunked prefill

单实例、2 QPS、输入 1024 / 输出 256、100 请求：

| 指标 | 值 |
|---|---|
| TTFT mean / p50 / p99 | 166 / 129 / 774 ms |
| ITL mean / p50 / p99 | 18.3 / 15.3 / 103.7 ms |
| 请求吞吐 | 1.85 req/s |
| 输出吞吐 | 474 tok/s |

chunked prefill 消融（输入 3072、输出 128、50 请求、0.7 QPS）：

| chunk | TTFT p50 | TTFT p99 | ITL p99 | ITL p99.9 | 吞吐 |
|---|---|---|---|---|---|
| 16384 | 299 ms | 1126 ms | 17.0 ms | 279.4 ms | 0.68 req/s |
| 4096 | 298 ms | 1013 ms | 17.3 ms | 282.3 ms | 0.68 req/s |
| 2048 | 309 ms | 979 ms | 126.3 ms | 172.5 ms | 0.68 req/s |
| 512 | 369 ms | 1084 ms | 62.1 ms | **70.0 ms** | 0.68 req/s |

结论：chunk 512 使 ITL p99.9 从 279 ms 降到 70 ms（-75%），TTFT p50 +70 ms，
吞吐不变。**必须看 p99.9**：未切块时尖峰样本占比 <1%，p99 会漏掉。

![Chunked prefill trade-off](../reports/core-figs/fig1_chunked_prefill_tradeoff.png)

*图 1：chunk 越小，ITL p99.9 越低，但 TTFT p50 上升；这是 TTFT 与 ITL 的权衡。*

### 6.2 W2：磁盘中转

- 7/7 用例 greedy 输出与单实例一致（含 4095/4096 长 prompt）。
- 4096 prompt：PD 合计 1828 ms vs baseline 1488 ms，**增量 +340 ms**。
- 发现官方 `ExampleConnector` 两个 bug：
  1. prompt 长度为 block（64）整数倍时，命中检查与加载取整不一致 → `FileNotFoundError`；
  2. chunked prefill 下只保存第一个 chunk，却按完整前缀命名 → shape mismatch。
- 磁盘微基准：28 层逐文件写盘（fsync 落盘）约 130 ms；逐层读 8.5–11.4 ms；
  单文件批量写 5.7–9.6 ms / 读 1.1–2.7 ms。

### 6.3 W3：pinned + TCP

- 7/7 用例一致，且 128/1024/4096 在标准 append 协议下不再崩溃。
- 4096 prompt 稳态：PD 增量 **+75 ms**（W2 为 +340 ms，约 4.5×）。
- 4032 token（441 MiB / 462 MB）单次搬运：D2H 35 ms、TCP 70 ms（6.65 GB/s）、H2D 36 ms。
- pinned vs pageable（112 MiB）：D2H 9.0 vs 39.6 ms（4.4×）；H2D 9.1 vs 12.2 ms。
- 首次大请求需一次性 pinned 分配（约 0.2 s/端），缓冲池复用后消失。

![KV transfer breakdown](../reports/core-figs/fig3_kv_transfer_breakdown.png)

*图 3：(a) 磁盘 vs pinned+TCP 的 PD 额外开销；(b) 441 MiB KV 的 D2H/TCP/H2D
分段耗时；(c) pinned vs pageable。*

### 6.4 W4–W5：自研 PD 引擎

正确性：

| 用例 | 结果 |
|---|---|
| PD vs 单进程（128/1000/2048，16 token） | 3/3 逐 token 一致 |
| chunked prefill（P batch=512，1000/2048） | 一致，切 2/4 块 |
| P 侧 prefix cache（重复 2048） | 一致；cached=2048，冷启动 303 ms → 命中后 121 ms（首次复用有一次额外开销） |
| D 侧前缀复用（重复 1000） | 15/16 block 复用，import 95 → 35 ms |

并发压测（24 请求、qps 3、输入 128–512、输出 24、max_inflight 8）：

chunk 大小（P/D 8/8）：

| P batch | TTFT p50/p99 | ITL p99 | goodput | SLO |
|---|---|---|---|---|
| 1024 | 80 / 116 ms | 54.1 ms | 1.75 req/s | 19/24 |
| 512 | 76 / 128 ms | 49.7 ms | 1.85 req/s | 20/24 |
| 128 | 131 / 226 ms | 50.0 ms | 1.84 req/s | 20/24 |

P/D 配比（P batch=512）：

| P:D | goodput | TTFT p50/p99 | ITL p99 | SLO |
|---|---|---|---|---|
| 1:1 (8/8) | **1.85 req/s** | 76 / 128 ms | 49.7 ms | 20/24 |
| 1:2 (4/16) | 1.75 | 77 / 133 ms | 51.0 ms | 19/24 |
| 2:1 (16/4) | 1.66 | 79 / 123 ms | 51.5 ms | 18/24 |

KV 中转（含排队）占每请求总时延 **14–15%**。

![Goodput vs P:D ratio](../reports/core-figs/fig2_goodput_ratio.png)

*图 2：1:1 配比 goodput 最高（1.85 req/s，20/24 达标）；向 P 或 D 倾斜都会下降。*

### 6.5 云端：单卡 4090 D 复跑与 2×4090 D 1P1D（Qwen2.5-7B）

#### 6.5.1 单卡 4090 D 复跑 W1–W5（Qwen3-0.6B）

详细数据：[`reports/cloud-4090d-single-20261220/README.md`](../reports/cloud-4090d-single-20261220/README.md)。

- 硬件：1×RTX 4090 D 24GB，裸机 Linux；模型 Qwen3-0.6B；vLLM 0.34.0。
- W1：chunk 16384→512，ITL p99.9 从 27.5→10.2 ms（-63%），TTFT p50 86→110 ms（+27%），
  与 3050 同方向的权衡；绝对延迟明显低于 3050（ITL p50 2.5 ms vs 15 ms）。
- W2/W3：均 7/7 逐 token 一致；4096 prompt 的 PD 增量 W2 +2199 ms、W3 +476 ms
  （约 4.6×；云端 NFS/CPU 路径与 WSL 不同，绝对值不代表 GPU 差异）。
- W5：`pd_smoke` 3/3 一致；配比 1:1/1:2 goodput 1.86 req/s（20/24），2:1 1.77（19/24）；
  chunk 512 最优。单卡 4090 D 上 W5 ITL p99 约 80–87 ms，高于 3050 的 ~50 ms
  （小样本 + P/D 共享单卡 + 噪声，只作趋势）。
- 环境修复：缺 `python3.12-dev`、无系统 CUDA（用 venv `nvidia/cu13` 建 shim）、
  CUDA pip 包版本错配（pin 到 13.0 工具链）、补 `libcudart.so/libcuda.so` 软链、
  装 `xxhash`、修正 `nanovllm-pd` 脚本路径。

#### 6.5.2 双卡 4090 D：Qwen2.5-7B 1P1D（NixlConnector）

详细数据：[`reports/cloud-1p1d-2x4090-20261221/README.md`](../reports/cloud-1p1d-2x4090-20261221/README.md)。

配置：GPU0=P（kv_producer）、GPU1=D（kv_consumer），TP=1，bf16，
`max_model_len=8192`，`GPU_UTIL=0.85`，NIXL pull，无 P2P（SYS）。

**vLLM 0.34 NixlConnector 边界 bug 与项目内修复**：

- D 的输入 = P 的 prompt + 首 token；当 P prompt 是 block size（64）的倍数时，
  P 只有 N 个 block，D 需要 N+1 个 block（最后一个只含 D 本地计算的首 token）；
- `NixlBaseConnectorWorker._apply_prefix_caching` 断言 `len(decode_blocks) <= len(prefill_blocks)`
  失败，D 崩溃；
- 修复：在项目内 `cloud/nixl_patch/sitecustomize.py` 里把 D 多出的尾部 block 截断到
  P 的 block 数，通过 `cloud/launch_pd.sh` 的 `PYTHONPATH` 加载；不改 vLLM
  site-packages。修复后正确性 **4/4（32/128/1024/4096）逐 token 一致**，
  eager/no-eager/chunk/push 全部通过。

baseline vs 1P1D（100 请求、qps 2、input 128–4096、output 128–512；
SLO TTFT≤1s、ITL≤50ms）：

| 配置 | goodput@SLO | TTFT p50/p99 | ITL p50/p99/p99.9 | P→D d_first p50/p99 |
|---|---:|---|---|---|
| 单实例 baseline（eager） | 0.05 (3/100) | 92.3 / 447.3 ms | 18.1 / **116.3** / 211.0 ms | — |
| **1P1D pull（eager）** | **1.61 (91/100)** | 81.1 / 416.1 ms | 17.8 / **19.9** / 23.1 ms | 119.0 / 228.8 ms |
| 1P1D pull（no-eager） | 1.35 (76/100) | 75.0 / 387.4 ms | 17.4 / 19.3 / 40.8 ms | 118.7 / 461.0 ms |

核心结论：PD 分离后 **ITL p99 116.3→19.9 ms（-83%）**，p99.9 211.0→23.1 ms，
goodput 0.05→1.61 req/s（约 32×），TTFT 基本持平。eager 在本次 run 中优于
no-eager（1.61 vs 1.35），保留两组数据。

QPS 扫描（eager，60 请求、input 128–4096）：

| target QPS | goodput@SLO | TTFT p50/p99 (ms) | ITL p50/p99/p99.9 (ms) | d_first p50/p99 (ms) |
|---:|---:|---|---|---|
| 0.5 | 0.525 | 83.5/427.0 | 16.9/18.0/20.3 | 114.0/215.1 |
| 1 | 1.012 | 45.0/87.0 | 17.4/18.6/20.3 | 105.1/115.1 |
| 2 | 1.882 | 44.7/85.5 | 18.2/20.0/21.6 | 103.8/118.7 |
| 4 | 2.082 | 45.1/77.5 | 18.3/20.1/26.1 | 102.5/136.9 |

- 4 QPS 受 `--max-inflight 16` 限制（实测约 2.08 req/s）；TTFT 从实际提交开始算，
  不含被 inflight 挡住的排队等待。

输入长度扫描（eager，qps 2，60 请求）：

| 输入范围 | goodput@SLO | SLO 通过 | TTFT p50/p99 (ms) | ITL p50/p99/p99.9 (ms) |
|---|---:|---:|---|---|
| 128–512 | 1.886 | 60/60 | 44.2/75.6 | 17.1/18.4/20.0 |
| 1024–2048 | 1.875 | 60/60 | 46.8/117.5 | 18.2/19.8/21.6 |
| 2048–4096 | 1.188 | 39/60 | 132.3/343.5 | 19.6/23.3/55.3 |

- 2048–4096 输入时 ITL p99.9 55.3 ms 超过 SLO，goodput 降到 1.19（39/60）；
  128–2048 下 goodput 稳定在 1.88。

P 侧 chunked prefill（eager，qps 2，60 请求，input 128–4096）：

| P batch tokens | goodput | TTFT p50/p99 | ITL p50/p99/p99.9 | d_first p50/p99 |
|---|---:|---|---|---|
| 默认（≈8192） | 1.882 | 44.7/85.5 ms | 18.2/20.0/21.6 ms | 103.8/118.7 ms |
| 2048 | 1.881 | 118.7/424.4 ms | 18.2/19.8/21.8 ms | 126.6/252.4 ms |
| 512 | 1.880 | 118.3/435.0 ms | 18.2/20.4/21.9 ms | 129.6/252.6 ms |

- **多卡隔离后不需要为了 ITL 切小 P chunk**：D 已独占一张卡，chunk 512/2048 对
  ITL p99（均约 20 ms）无收益，反而把 TTFT p50 从 45 ms 拉到 118 ms。

NIXL pull vs push（eager，qps 2，60 请求）：

| 模式 | goodput | TTFT p50/p99 | ITL p50/p99/p99.9 | d_first p50/p99 |
|---|---:|---|---|---|
| pull | 1.882 | 44.7/85.5 ms | 18.2/20.0/21.6 ms | **103.8/118.7 ms** |
| push | 1.873 | 124.7/481.5 ms | 18.2/20.0/22.0 ms | **235.5/725.4 ms** |

- 无 P2P 的 4090 上，push 的 P→D 交接延迟 p50 约为 pull 的 2.3×、p99 约 6×，
  **pull 明显更合适**。

![2x4090 baseline vs 1P1D](../reports/cloud-1p1d-2x4090-20261221/figures/fig1_baseline_vs_1p1d.png)

*图 4：2×4090 单实例 vs 1P1D（Qwen2.5-7B，100 请求，qps 2）。1P1D 把 ITL p99
从 116.3 ms 降到 19.9 ms，goodput@SLO 从 0.05 提升到 1.61 req/s。*

## 7. 工程发现（面试里最值钱的部分）

1. **官方 connector 的 block 对齐 bug**：D 侧命中检查用 `align(len-1)`，加载用
   `align(len)`，prompt 长度为 64 倍数时哈希文件夹不同 → 崩溃。自研 connector 让
   两侧统一按「去掉 D 追加首 token 后的 prompt」取整，彻底修掉。
2. **chunked prefill 与 ExampleConnector 不兼容**：P 只保存第一个 chunk 的 block，
   但文件名按完整前缀哈希；必须让 P 一次 prefill 完（`max_num_batched_tokens ≥ prompt`）
   或按实际 block 数取 key。
3. **pinned 分配是同步点**：每层 `torch.empty(pin_memory=True)` 在 GPU 忙时会阻塞；
   缓冲池复用后 P 侧拷贝入队从 ~200 ms 降到 ~5 ms。
4. **D2H 要放独立 stream**：否则拷贝排在 forward 计算流后面，全部堆到末尾串行。
5. **"tail 指标"陷阱**：`save_kv_layer` 到 `wait_for_save` 的间隔大部分是模型
   forward 自身执行，不是中转成本；要看拷贝入队时间和 D 侧 recv/inject。
6. **PD 下 chunk 变小不一定降 ITL**：两个进程共享一张卡，decode 抖动主要来自跨进程
   GPU 争用；chunk 128 反而把 TTFT 拉长一倍。
7. **bf16 传输不能用 numpy**：`tensor.numpy()` 不支持 bfloat16，需按 uint8 视图
   零拷贝收发。
8. **云端 NixlConnector 的 block 边界问题**：vLLM 0.34 的
   `NixlBaseConnectorWorker._apply_prefix_caching` 假设 D 的 block 数 ≤ P；当
   P prompt 是 block（64）倍数、D 输入多 1 个首 token 时会多一个尾部 block，
   触发 `AssertionError`。我们在项目内用 `sitecustomize.py` 截断 D 的尾部 block，
   不改 vLLM 安装目录；修复后 4/4 正确性 + 所有扫描通过。与本地 ExampleConnector
   的 off-by-one 同源，但发生在 NIXL 的 worker 侧。
9. **多卡隔离后 chunk 变小不再降 ITL**：P/D 分到两张卡后，chunk 512/2048 的
   ITL p99 都约 20 ms，但 TTFT p50 从 45 ms 升到 118 ms；单卡共享 GPU 时
   “chunk 越小 ITL 越低”的结论不能直接搬到多卡。
10. **无 P2P 时 NIXL pull 优于 push**：4090 GPU0↔GPU1 拓扑为 SYS；
    pull 的 `d_first` p50/p99 为 103.8/118.7 ms，push 为 235.5/725.4 ms（2.3×/6×）。
11. **goodput 对 SLO 的定义非常敏感**：同一条 1P1D，ITL p99 116→20 ms 的变化
    让 100 请求的 SLO 通过数从 3/100 变成 91/100；报告 SLO 时要写清 TTFT/ITL
    阈值与样本量。

> 上游状态（截至 2026-12-09）：对齐 bug 对应 vLLM issue **#70559**；chunked 问题
> 对应 PR **#53314 / #65663**，均 open、未合并。我们做的是复现、配置规避与自研
> connector 修复，**没有提交上游 PR**；简历/面试口径见
> [VLLM-UPSTREAM-BUGS.md](VLLM-UPSTREAM-BUGS.md)。

## 8. 局限

- 单卡本地 3050 的 P/D 共享 GPU，无法消除算力争用；多卡云端用 2×4090 D 完成了
  1P1D，但没有 4 卡、没有 2P2D/1P3D/3P1D 配比实验。
- 本地只有 0.6B；云端 1P1D 用 Qwen2.5-7B，单卡云端 W1–W5 仍用 Qwen3-0.6B。
- 云端压测样本 60/100 请求、24 请求（W5）；p99/p99.9 受样本量和系统噪声影响。
- 4090 无 NVLink/P2P（拓扑 SYS），KV 走 host staging/PCIe，d_first p50 约 104 ms；
  不代表 RDMA/NVLink 性能。
- 云端 NIXL block 边界修复是项目内 monkeypatch（不改 site-packages），升级 vLLM
  后需要确认上游是否已修复。
- D 侧前缀复用不做淘汰，混合负载会耗尽 block 预算（本地 nano-vllm 引擎）。
- 云端 4×4090（W8c）尚未验证。

## 9. 目录导览

```text
cuda-infer-lab/
├── README.md
├── docs/
│   ├── PROJECT-OVERVIEW.md   # 本文
│   ├── LEARNING-PATH.md      # 从零学习路径
│   ├── INTERVIEW-PREP.md     # 简历与面试材料
│   ├── PLAN.md               # 8 周计划与验收标准
│   └── TUTORIAL-01-*.md      # W1 环境与 baseline 教程
├── bench/                    # W1 压测框架
├── vllm-lab/                 # W2/W3 vLLM 双实例与自研 connector
├── nanovllm-pd/              # W4/W5 自研 PD 引擎
├── cloud/                    # 2/4×4090 脚本（含 nixl_patch）
├── docs/                     # 总览、教程、面试材料、云端方案
└── reports/
    ├── W1/                   # baseline 与 chunked 消融
    ├── W2/                   # 磁盘中转、两个 bug 的证据
    ├── W3/                   # pinned+TCP 结果
    ├── W5/                   # PD 引擎正确性与压测
    ├── cloud-4090d-single-20261220/   # 单卡 4090 D W1–W5 云端复跑
    └── cloud-1p1d-2x4090-20261221/    # 2×4090 D 1P1D（Qwen2.5-7B）
```

## 10. 复现入口

```bash
cd ~/cuda-infer-lab
source bench/env.sh

# W1
python bench/sweep_chunked.py --input-len 3072 --range-ratio 0.0 \
  --output-len 128 --num-prompts 50 --request-rate 0.7 \
  --metric-percentiles 50,99,99.9 --tag chunked-v3

# W2 / W3
python vllm-lab/w2_correctness.py --tag w2-correctness \
  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64
python vllm-lab/w3_correctness.py --tag w3-correctness \
  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64

# W4–W5
cd nanovllm-pd
export CUDA_HOME=~/cuda-shim
export PATH=$PWD/../.venv/bin:$PATH PYTHONPATH=$PWD HF_HUB_OFFLINE=1
python pd_smoke.py && python pd_features.py && python pd_prefix_pd.py
python pd_bench.py --tag w5-ratio-1to1 --qps 3 --num-requests 24 \
  --input-min 128 --input-max 512 --output-len 24 --max-inflight 8 \
  --p-seqs 8 --d-seqs 8 --p-batch-tokens 512

# 云端 2×4090 1P1D（Qwen2.5-7B + NixlConnector）
cd ~/cuda-infer-lab/cloud
source ~/cuda-infer-lab/.venv/bin/activate
export MODEL_PATH=~/models/Qwen2.5-7B-Instruct MODEL_NAME=qwen2.5-7b
export TOKENIZER_PATH=$MODEL_PATH PYTHON=~/cuda-infer-lab/.venv/bin/python
export VLLM_BIN=~/cuda-infer-lab/.venv/bin/vllm HF_HUB_OFFLINE=1
source env.sh
./launch_baseline.sh --gpu 0
python pd_client.py baseline --url http://127.0.0.1:8000 \
  --prompt-lens 32,128,1024,4096 --max-tokens 64 --out reports/ref-64.json
python pd_client.py bench --baseline-url http://127.0.0.1:8000 \
  --tag baseline-qps2 --qps 2 --num-requests 100 --out reports/baseline-qps2.json
./stop_pd.sh
./run_experiment.sh --p-gpus 0 --d-gpus 1 --tag 1p1d-eager \
  --qps 2 --num-requests 100 --reuse-ref
```

云端 1P1D 结果与完整扫描（QPS/长度/chunk/pull-push）见
[`reports/cloud-1p1d-2x4090-20261221/README.md`](../reports/cloud-1p1d-2x4090-20261221/README.md)；
2 卡环境搭建/排错见 [`docs/CLOUD-2X4090-RUNBOOK.md`](CLOUD-2X4090-RUNBOOK.md)。

## 11. 下一步

1. **W8c**：租 4×4090，用 NixlConnector + Qwen2.5-7B 做 2P2D/1P3D/3P1D 配比
   实验，验证 2 卡 1P1D 的定性结论和本地配比趋势（步骤见
   [CLOUD-4X4090-PLAN.md](CLOUD-4X4090-PLAN.md)）；2 卡 1P1D 数据作为 1:1 基线；
2. 用 CLOUD-2X4090 的 runbook 把 1P1D 实验脚本化并补更大规模、多次重复压测；
3. 把云端 1P1D 的 NIXL block-boundary 问题整理成最小复现，确认上游状态/提交
   issue comment（不声称已修上游）；
4. 在 1P1D 基础上探索自适应 KV 传输调度/手写 CUDA Gather-Scatter（见
   `docs/superpowers/plans/2026-12-21-dual-4090-pd/README.md`）；
5. 可选：向 nano-vllm 提交 chunked prefill / PD 支持的 PR。
