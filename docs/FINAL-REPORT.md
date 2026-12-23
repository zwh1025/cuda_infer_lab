# cuda-infer-lab 项目最终结项报告

> **GitHub 公开副本说明（2026-12-23）**：本报告为最终结项报告；随仓库提交的只有本报告、精选摘要、参数清单、图与脚本。原始归档（逐请求 events/requests、nsys/sqlite、日志、快照等 199MB 数据）未纳入 Git，相关本地路径指向原研究归档，仅作文档溯源。


日期：2026-12-23  
范围：单卡 RTX 3050（本地 WSL2）、单卡/双卡 RTX 4090 D（学校服务器 `n1`）、vLLM 外部对照与自研 nano-vLLM PD 引擎  
主线：LLM 推理的 Prefill/Decode 分离（PD）、KV Cache 跨进程/跨卡交接、流式延迟与 goodput 评测

---

## 0. 一句话结论：项目算圆满了吗？

**按当前定义的结项范围，可以算“圆满结项”；但它不是一个生产级完整推理框架，也不能说所有问题都已消灭。**

- **已经完成并自洽的部分**：
  - 从 3050 单卡、4090 D 单卡复跑，到双卡 4090 D 上的 vLLM NIXL 1P1D、自研 `PinnedTCPConnector`、自研 nano-vLLM PD 引擎，形成了完整证据链；
  - 完成了正确性、生命周期/取消/超时、并发竞态、CUDA 算子、通信/计算重叠、调度解耦、性能对照和固定轨迹评测；
  - 最终按 `20261222-closeout` 清单完成 Step 1–4：源码/环境冻结、正确性与统计口径固定、vLLM 证据补齐、一轮受控性能实验、复现入口、参数清单和三张图；
  - 关键负面结果和限制都如实保留：V3 在线自适应搁置，NIXL 1P1D 在完整流式 SLO 下首二间隔超限，K3 算子加速未等比例转化为端到端收益，正式样本量因预算从 500 缩减为 60 请求/seed/load。

- **明确没有完成/不属于本轮的部分**：
  - 4×4090 配比（2P2D / 1P3D / 3P1D）未做；
  - RDMA / NVLink / 共享内存新后端、FP8 KV Cache、V3 在线自适应、GEMM 项目均不在本轮；
  - 自研 nano-vLLM 引擎只支持 Qwen3 系模型（实验用 Qwen3-0.6B）；Qwen2.5-7B 只用于 vLLM/NIXL 外部服务线；
  - 自研 `PinnedTCPConnector` 只做了 Qwen3-0.6B 正确性验证，没有进入 7B 排名；
  - 服务正式性能样本是 60 请求/seed/load（不是 500），且正式只跑混合负载，burst 只做了小样本校准；
  - 服务器是共享机，部分尾延迟受其他租户/系统负载影响；
  - 项目内 NIXL patch 是本地 monkeypatch，不是已合入上游的 PR；开源上游贡献只保留了线索和复现笔记。

**结论定位**：作为“双 4090 上 1P1D KV Cache 交接与流式延迟”的研究/工程结项，材料完整、可复现、结论有边界；作为生产系统，它仍是研究原型和工程原型，不是完整 vLLM 替代品。

---

## 1. 项目背景与要解决的问题

### 1.1 要回答的核心问题

长输入 Prefill 与正在生成的 Decode 共用一张 GPU 时，Prefill 的大 GEMM 会打断 Decode，导致相邻 token 间隔（ITL）尖峰。把 Prefill 和 Decode 拆到不同 GPU/实例（PD 分离）后：

1. 用户收到 P 产出的首 token 后，还要等多久才能收到第二个 token？
2. 在相同 GPU 预算下，哪些负载能从分离中获益？
3. KV Cache 从 P 搬到 D 要经过 host staging + 网络 + H2D，这笔交接开销能否被控制？CUDA 算子优化能省多少端到端时间？

### 1.2 技术路线

项目经历了三条相互关联但严格分开的线：

| 线 | 框架 | 模型 | 目的 |
|---|---|---|---|
| 本地单卡 3050 | vLLM + nano-vLLM | Qwen3-0.6B | 最小成本验证 PD 思路、connector、自研引擎和指标 |
| 单卡 4090 D 复跑 | vLLM + nano-vLLM | Qwen3-0.6B | 验证 GPU 提升下的可复现性与环境差异 |
| 双卡 4090 D（服务线） | vLLM + NIXL | Qwen2.5-7B | 用真实 7B 模型验证外部 PD 分离服务 |
| 双卡 4090 D（自研线/方向 A） | nano-vLLM 自研 PD 引擎 | Qwen3-0.6B | 深入 KV 交接块协议、CUDA 算子、双缓冲、调度、正确性与结项实验 |

> 注意：外部 vLLM/NIXL 和自研 nano-vLLM 的模型、客户端、计时边界不同，**不能把两边的绝对数字直接拼接排名**；它们在报告中分开呈现。

### 1.3 硬件与软件环境

- 本地：RTX 3050 8 GB（WSL2，sm_86，无 P2P），Python 3.12，vLLM 0.34.0，torch 2.14.0+cu130，FlashInfer 0.7.3。
- 服务器：2× RTX 4090 D 24 GB（`n1`，sm_89，driver 595.84，无 P2P，GPU0↔GPU1 走 host staging/PCIe），Python 3.12.3，CUDA 13.0，vLLM 0.34.0，NIXL 1.6.0。
- 模型：
  - Qwen3-0.6B bf16/fp16：用于 3050 单卡、4090 单卡、自研 nano-vLLM 双卡方向 A；
  - Qwen2.5-7B-Instruct bf16（约 15 GB）：用于双卡 vLLM/NIXL 1P1D 服务线；
- 最终结项冻结的 GPU UUID：
  - P=GPU0：`GPU-d8bd1cad-9b8b-d2ae-edbe-398c7b858ae5`
  - D=GPU1：`GPU-b44e8b04-f58a-d861-03ed-7a944c97145c`
  - 注：2026-12-22 期间服务器分配过其他 UUID，所有阶段日志均记录当次 UUID；结项 Step 1 重新冻结了当前配对。

---

## 2. 单卡 RTX 3050 阶段（W1–W5）

### 2.1 W1：单实例 baseline 与 chunked prefill

**发现的问题**

- Prefill 一次处理整段 prompt 时，长 prefill 会独占 GPU 时间，导致同批 Decode 的 ITL 出现尖峰；
- 直接把 chunk 切小可能会拉长 TTFT，存在 TTFT/ITL 权衡。

**解决方案**

- 用 `bench/pd_metrics.py` 建立 TTFT、ITL、goodput@SLO 评测口径；
- 在 vLLM 单实例上只改变 `max_num_batched_tokens` 做 chunked prefill 消融。

**结果（3050，W1）**

- 单实例 2 QPS 基线：TTFT mean/p50/p99 = 166/129/774 ms；ITL mean/p50/p99 = 18.3/15.3/103.7 ms；请求吞吐 1.85 req/s。
- 输入 3072/输出 128/50 请求/0.7 QPS：

| chunk | TTFT p50 | TTFT p99 | ITL p99 | ITL p99.9 | 吞吐 |
|---|---:|---:|---:|---:|---:|
| 16384 | 299 ms | 1126 ms | 17.0 ms | 279.4 ms | 0.68 req/s |
| 512 | 369 ms | 1084 ms | 62.1 ms | **70.0 ms** | 0.68 req/s |

- 结论：chunk 512 使 ITL p99.9 从 279 ms 降到 70 ms（-75%），代价是 TTFT p50 增加约 70 ms；必须看 p99.9，因为尖峰样本占比 <1% 时 p99 会漏掉。

### 2.2 W2：vLLM 同卡双实例 + ExampleConnector 磁盘中转

**发现的问题**

- 如何用最小改动验证 PD 同卡分离；
- 官方 `ExampleConnector` 存在两个真实 bug：
  1. P/D 在 block 对齐时命中检查与加载取整不一致，prompt 长度为 64 整数倍时出现 `FileNotFoundError`；
  2. chunked prefill 下只保存第一个 chunk，却按完整前缀命名，导致 shape mismatch；
- 磁盘逐层写盘 + fsync 的 KV 交接开销很大。

**解决方案**

- 在 3050 上启两个共享 GPU 的 vLLM 实例（P/D 各 `gpu_memory_utilization=0.30`），通过磁盘 connector 跑通；
- 记录并定位两个 connector bug（后续 W3 自研 connector 彻底修复）；
- 用 P 一次 prefill 完成的配置规避 chunked bug。

**结果（3050，W2）**

- 7/7 用例 greedy 输出与单实例逐 token 一致（含 4095/4096 长 prompt）；
- 4096 prompt：PD 合计 1828 ms vs baseline 1488 ms，**增量 +340 ms**；
- 磁盘微基准：28 层逐文件 save 约 130 ms（fsync 落盘），逐层 read 约 8.5–11.4 ms；单文件 bulk save 5.7–9.6 ms、read 1.1–2.7 ms。

### 2.3 W3：自研 pinned memory + TCP connector

**发现的问题**

- 磁盘中转延迟过高；pageable host memory 的 D2H 带宽低；
- 需要一套由自己控制的 vLLM `KVConnectorBase_V1`：块对齐 key、pinned 缓冲池、TCP 拉取、H2D 注入；
- D2H 必须与 forward 计算流解耦，否则拷贝排在计算后面串行。

**解决方案**

- 实现 `vllm-lab/pinned_tcp_connector.py` 和 `pinned_transfer.py`：
  - P：注意力层按 block gather 到 pinned buffer，请求结束后 publish 到带 LRU 的 TCP server；
  - D：调度阶段 `have(key)` 查询，加载阶段用 TCP 拉取到 pinned 缓冲池，再 H2D 注入 paged KV；
  - 独立 CUDA stream 做 D2H，`record_stream` 防止源 tensor 提前复用；
  - P/D 统一使用“去掉 D 追加首 token 后的 prompt”再按 block 对齐的 key，修掉 block 边界 bug；
  - 两侧 pinned 缓冲池跨请求复用，D 用完后 `drop` 归还。

**结果（3050，W3）**

- 7/7 用例逐 token 一致，128/1024/4096 在标准 append 协议下不再崩溃；
- 4096 prompt 稳态 PD 增量 **+75 ms**（W2 为 +340 ms，约 **4.5×** 改善）；
- 4032 token（441 MiB）单次搬运：D2H 35 ms、TCP 70 ms（6.65 GB/s）、H2D 36 ms；
- pinned vs pageable（112 MiB）：D2H 9.0 vs 39.6 ms（4.4×），H2D 9.1 vs 12.2 ms（1.3×）；
- 首次大请求有一次 pinned 分配成本，缓冲池复用后消失。

### 2.4 W4–W5：自研 nano-vLLM 双进程 PD 引擎

**发现的问题**

- vLLM connector 方案始终受 vLLM 调度器约束，想研究 chunk 协议、Prefix 复用、P:D 配比和自研调度，需要一个可控的自研 PD 引擎；
- 上游 nano-vLLM 依赖的 `flash_attn_with_kvcache` 在 vLLM 自带 FA 中不可用，需要适配 FlashInfer 的 paged prefill/decode。

**解决方案**

- 基于 nano-vLLM `chunked-prefill` 分支自研双进程 PD 引擎 `nanovllm-pd/pd_engine.py`：
  - 父进程调度/计时，P/D 两个独立进程，各加载一份模型和静态 KV block 预算；
  - 使用 FlashInfer `BatchPrefillWithPagedKVCacheWrapper` / `BatchDecodeWithPagedKVCacheWrapper`；
  - 支持 P 侧 chunked prefill、P 侧 prefix cache、D 侧前缀 block 复用；
  - 用两侧并发上限近似 P:D 配比，支持泊松到达并发压测；
  - 统一事件/指标 `bench/pd_metrics.py` 与 `bench/pd_common.py`。

**结果（3050，W4–W5）**

- 正确性：`pd_smoke` 3/3 一致（128/1000/2048，16 token）；chunked prefill 1000/2048 均一致；P 前缀命中后 cached=2048、TTFT 303→121 ms；D 侧前缀复用 15/16 block 复用，import 95→35 ms。
- 并发压测（24 请求、qps 3、输入 128–512、输出 24）：

| P batch | TTFT p50/p99 | ITL p99 | goodput@SLO | SLO 通过 |
|---|---:|---:|---:|---:|
| 1024 | 80/116 ms | 54.1 ms | 1.75 req/s | 19/24 |
| 512 | 76/128 ms | 49.7 ms | 1.85 req/s | 20/24 |
| 128 | 131/226 ms | 50.0 ms | 1.84 req/s | 20/24 |

| P:D 配比 | goodput | TTFT p50/p99 | ITL p99 | SLO |
|---|---:|---|---:|---:|
| 1:1 (8/8) | **1.85 req/s** | 76/128 ms | 49.7 ms | 20/24 |
| 1:2 (4/16) | 1.75 | 77/133 ms | 51.0 ms | 19/24 |
| 2:1 (16/4) | 1.66 | 79/123 ms | 51.5 ms | 18/24 |

- KV 中转（含排队）占每请求总时延约 14–15%；
- 局限：3050 上 P/D 共享同一张 8 GB 卡，无法消除算力争用；小模型 0.6B 是为了跑通机制与吞吐趋势。

---

## 3. 单卡 RTX 4090 D 复跑（2026-12-20）

**发现的问题**

- 本地 3050 显存只有 8 GB、WSL2 路径与驱动有差异；需要验证这些结论在裸机 24 GB 4090 D 上是否成立；
- 云端初始无 `python3.12-dev`、无系统 CUDA/nvcc、CUDA pip 包版本与 runtime 头不一致、`nanovllm-pd` 脚本有本地硬编码路径等环境坑。

**解决方案**

- 用 venv 内 `nvidia/cu13` 搭建 `~/cuda-shim`，pin CUDA 13.0 工具链，补 `libcudart.so`/`libcuda.so` 软链、安装 `xxhash`、修正脚本路径与参数；
- 在单卡 4090 D 上按同一套 Makefile/脚本复跑 W1–W5（Qwen3-0.6B）。

**结果（单卡 4090 D）**

- W1：chunk 16384→512，ITL p99.9 从 **27.5→10.2 ms（-63%）**，TTFT p50 从 86→110 ms（+27%）；绝对 ITL p50 2.5 ms（3050 约 15 ms），但 chunk 权衡方向一致；
- W2/W3：均 **7/7 逐 token 一致**；4096 prompt 的 PD 增量 W2 +2199 ms、W3 +476 ms（约 **4.6×**；服务器 NFS/CPU 路径与本地不同，绝对值不直接等于 GPU 差异）；
- W5：`pd_smoke` 3/3 一致；配比 1:1/1:2 goodput 1.86 req/s（20/24），2:1 1.77；chunk 512 最优；单卡 4090 D 上 P/D 共享单卡时 W5 ITL p99 约 80–87 ms（小样本+共享卡噪声，趋势与 3050 一致）；
- 归档：`reports/cloud-4090d-single-20261220/`。

---

## 4. 双卡 RTX 4090 D：外部 vLLM + NIXL 1P1D（Qwen2.5-7B）

**发现的问题**

- 单卡共享 GPU 无法消除 Prefill 对 Decode 的抢占；需要真正的 1P1D（P=GPU0，D=GPU1）验证 7B 服务效果；
- 4090 双卡拓扑为 SYS，无 NVLink/P2P，KV 仍走 host staging/PCIe；
- vLLM 0.34 的 `NixlConnector` 在 P prompt 长度为 block（64）整数倍时，D 输入多 1 个首 token 会多一个尾部 block，触发 `assert num_decode_blocks <= len(prefill_group)` 崩溃。

**解决方案**

- 在 `cloud/nixl_patch/sitecustomize.py` 中本地 monkeypatch `_apply_prefix_caching`：把 D 多出的尾部 block 截断到 P 的 block 数，不改 site-packages；通过 `cloud/launch_pd.sh` 的 `PYTHONPATH` 生效；
- 用 `cloud/` 脚本启动双卡 P/D（NIXL pull），统一 baseline/1P1D 的客户端和 SLO 口径（旧口径曾只看 D 侧 `itl_ms`）；
- 做 QPS 扫描、输入长度扫描、P chunk 扫描、NIXL pull vs push 对照。

**结果（双卡 4090 D，外部 vLLM 线）**

- 正确性：eager / no-eager / chunk512 / chunk2048 / push 均 **4/4 逐 token 一致**（32/128/1024/4096）；
- 旧报告的 baseline vs 1P1D（100 请求、qps 2、input 128–4096、output 128–512）：
  - 单实例 eager：ITL p99 116.3 ms，goodput@SLO 0.05（3/100）；
  - 1P1D eager：稳态 ITL p99 19.9 ms（-83%），旧 goodput@SLO 1.61（91/100），TTFT p99 447→416 ms；
- **重要修正（20261222-closeout recheck）**：
  - 旧客户端把 P 首 token 到 D 首 token 记成 `d_first_ms`，旧打分只检查后续 `itl_ms`，漏掉首二间隔；
  - 补回首二间隔后：单实例 3/100 仍为 3/100；1P1D eager **91/100 → 0/100**（最短首二间隔 82.61 ms）；no-eager **76/100 → 0/100**（最短 93.75 ms）；
  - 因此不能再宣称 1P1D 满足 50ms 完整流式 SLO；能说的是稳态 ITL 显著降低，但 P→D 首二间隔（`d_first` p50 约 119 ms）在完整口径下是主要失败点；
- 其他：
  - P 侧 chunk 512/2048 对 1P1D 稳态 ITL 无额外收益，反而把 TTFT p50 从约 45 ms 拉到约 118 ms（D 独占一张卡后无需为 ITL 切小 P chunk）；
  - NIXL pull 优于 push：d_first p50/p99 约 104/119 ms vs 236/725 ms；
  - 归档：`reports/cloud-1p1d-2x4090-20261221/`；修正说明与复算脚本：`reports/dual-4090-a/20261222-closeout/`。

---

## 5. 双卡方向 A：自研 Qwen3-0.6B PD 引擎与 KV 交接调度

这是项目后期最深入的一条线（`reports/dual-4090-a/`）。

### 5.1 任务 1–5：协议、正确性、chunk 调度与生命周期

**发现的问题**

- W5 已能跑通但只有整请求搬运；需要细粒度分块，才能和 Decode 计算重叠并控制干扰；
- 需要明确 P 授权 → P 打包 → D 接收 → 写回 → ACK 的协议，避免重复/丢块/旧请求残留。

**解决方案**

- 新增 `kv_transfer/protocol.py`：`plan_ranges`、`Grant`、`ImportState`、`range_key`；
- 新增 `kv_transfer/policy.py`：FIFO / RR 策略；`kv_transfer/pool.py`：有界 SlotPool + generation lease；
- 统一 `backend=torch|cuda`、`chunk_blocks=0/2/...`、`slots=1/2`、`policy=fifo/rr`；
- 事件日志 `kv_transfer/events.py` 贯穿 `first_ready → import_enqueue → grant → pack_begin/end → d2h_done → publish → recv_begin/end → h2d_done → scatter_done → chunk_ack → decode_ready`；
- 长请求/短请求、RR、abort + 后继请求测试。

**结果**

- 63/64/65、128、1000、2048、3072 × 输出 1/2/16 对照单进程参考全部逐 token 一致；
- 每个请求的 publish/d2h/recv/h2d/scatter 字节数严格相等；grant 区间无重叠且覆盖完整；slot reserve/release 平衡；
- FIFO/RR 的 grant 序列符合预期；长请求中途 abort 后下一长/短请求均成功，slot reserve/release 平衡；
- 10 条 448/24 小样本：chunk0 FIFO TTFT p50 69.3 ms、首二 79.7 ms、import 28.4 ms；chunk2 FIFO TTFT 50.1 ms、首二 64.5 ms、import 40.0 ms（仅路径/口径验证，不作最终排名）。

### 5.2 任务 6–7：CUDA Pack/Unpack 与双缓冲 Pipeline

**发现的问题**

- Torch `index_select` / `index_copy_` 的 pack/unpack 在多次小 chunk 下分配中间张量多、速度慢；
- D 侧写回必须和主线程 Decode 异步，但第一版虽然用了独立 stream，Nsight 显示 H2D/unpack 仍落在 Decode 步之间的 GPU 空隙里，完全没有 kernel 级重叠。

**解决方案**

- 手写 CUDA kernel（`kv_ops/csrc/kv_move.cu`）：
  - K0：标量逐字节；K1：16B int4 向量化 + 标量尾巴；K2：根据对齐和每块字节数自动分派；
  - 支持 `valid_last` 尾页清零、非对齐/越界/重复 id 校验；
- 新增 `kv_transfer/pipeline.py`：独立 transfer CUDA stream、双槽、CUDA Event 记录和 poll_ready 回收；
- Nsight Systems 证据保存在 `reports/dual-4090-a/20261221-task7-nsys-v2b/`。

**结果**

- `test_kv_ops.py` 33+ 用例、compute-sanitizer memcheck 0 errors；torch/cuda/K0/K1 输出 bytes 一致；
- 微基准（4090 D，bf16，Qwen3 shape，C=2）：torch pack 0.086 ms vs cuda 0.050 ms；C=4 torch 0.150 ms vs cuda 0.054 ms；K1 比 K0 明显快；
- 端到端双卡 0.6B：V2a/V2b 在 4 active + 8 target 场景下可跑通；但 Nsight 发现在旧提交方式下，21/21 个 unpack 与 compute stream 重叠数为 **0**，transfer 全部被排到 Decode step 之间的 1–3 ms 空隙。这成为后续“第 2 项”优化的直接动机。

### 5.3 任务 8：干扰标定与 V3 决策

**发现的问题**

- 若 chunk 写回显著拉长已有 Decode 流单步时间，就需要在线自适应预算（V3）。

**解决方案**

- `bench_interference.py` 标定 1/2/4/8 blocks 在 active batch 1/2/4/8 下的导入时间与干扰代价；
- 记录决策：`reports/dual-4090-a/20261221-task8-decision.json`。

**结果**

- 空闲导入 p50：1/2/4/8 blocks 约 10.47/15.11/17.01/28.93 ms；
- 已有 Decode 流干扰 p50 全部为 0，p95 最大仅 2.53 ms，且随 k 不单调；
- H3（最优块数随负载显著变化）缺少稳定曲线支持；
- **V3 在线自适应控制器搁置（shelved）**：保留离线控制器、replay 和单测，不伪造线上 V3 数据；任务 9–10 使用固定 V2b 配置。

### 5.4 任务 9–10：固定 trace、外部对照与首版最终报告

**发现的问题**

- 之前的对比都是单次小样本，且不同策略输入不一致，无法形成可比证据；
- 需要固定轨迹、统一指标、外部 vLLM 基线和可复算归档。

**解决方案**

- 新增 `bench/pd_trace.py`：S/L/M/B/P/P_unique 固定轨迹、SHA-256、least-inflight 轮转分发、固定到达时间；
- `bench/pd_compare.py`、`bench/run_trace_runs.py`、`cloud/pd_client.py` 支持 trace 运行与归档（`config/metrics/requests/events/decisions`）；
- 旧版本号：V0 整请求 Torch / V1a FIFO 分块 / V1b RR / V2a Torch 双槽 / V2b CUDA 双槽；V3 动态预算搁置；
- 外部 vLLM 双副本和 NIXL 1P1D 单独跑固定 trace 并单独分表。

**结果**

- 旧最终归档 `reports/dual-4090-a/20261221-final/`：30/20 请求小样本全部完成、无错误/超时；但自研 SLO 通过率很低（多数 0–4/20 或 0–4/30），V2b 未在多数种子上稳定优于 V0（仅 B-s47 相对 V0 goodput 0.087→0.172），按预设 5% 配对门槛不能宣称 V2b 通用最优；
- 外部 vLLM 双副本通过率 27–60%，NIXL 1P1D 多数 0–4/30（HTTP SSE 边界单独分表，不直接排名）；
- 样本限制：未完成 500 请求、QPS 0.5/1/2 的正式规模；`20261221-final/review.md` 已记录。

---

## 6. 20261222 审查、修复与系统优化阶段

按审查问题逐项处理，所有结果都归档在 `reports/dual-4090-a/20261222-*`。

### 6.1 KV Cache 写入位置 Bug（P0）

- **发现**：D 侧 `prepare_decode` 使用 `seq.block_table[-1]` 写新 token KV；但 D 为整个请求预分配了 `required_blocks`，`block_table` 长度大于当前逻辑块数，长输出跨块时新 KV 写到尾部预留块，而 attention 读取 `block_table[:n_pages]`。
- **解决**：新增 `sequence.slot_for_position(block_table, position, block_size)`，按 `block_idx = position // block_size` 与 `block_offset` 计算物理 slot；越界显式报错。
- **结果**：`tests/test_kv_slot_mapping.py` 4 passed；`tests/test_kv_write_regression_long.py` 覆盖 63/64/65/127/128/129/3072 × 输出 2/16/64/65/128，逐 token 与参考一致。

### 6.2 `scatter_ms=0` 计时问题（P1）

- **发现**：旧 `h2d_done`/`scatter_done` 在 poll_ready 主线程时间点打时间戳，`scatter_ms` 写死为 0，无法反映真实写回耗时。
- **解决**：在 transfer stream 上记录 start/h2d/unpack CUDA Event，用 `elapsed_time` 输出真实 `h2d_ms`/`scatter_ms`/`writeback_ms`，事件时间戳仍保持单调顺序。
- **结果**：`test_import_events.py` 校验 timing 字段非空且非负；后续测量真实 H2D p50 约 0.70 ms、unpack 约 0.024–0.026 ms。

### 6.3 通信/计算重叠与 chunk 调度解耦（第 2 项）

- **发现**：旧实现中 D 的 pipeline submit 在主线程，且 import 线程与主线程通过 `job["consumed"]` 串行；主线程每个同步 Decode step 约 20–26 ms，期间无法处理 ACK/grant；Nsight 显示 unpack 全在 Decode 间隙、0 重叠。
- **解决**：
  - Pipeline / SlotPool 增加锁，支持跨线程 submit/poll/drain 与 lease reserve/release；
  - import 线程收到 chunk 后直接在 transfer stream 提交 H2D + unpack，去掉 `consumed` 等待；
  - 新增 D scheduler 线程，独立处理 `cmd_q`（prepare/chunk_ready/abort）、pipeline 完成/ACK、lease 释放与 grant；
  - `maybe_grant()` 一次填满所有空闲接收槽（slots=2 时一次发 2 个 grant）；修正 `poll_delay_ms` 口径。
- **结果**：
  - Nsight GPU 时间线（21 个 chunk）：原实现 H2D 重叠 0/21、unpack 0/21；最终实现 H2D 重叠 **19/21**（总重叠 compute 时间约 570.4 us），unpack 2/21；
  - V2b 场景 8 targets/4 active 512out：target import p50 约 201.6→49.9 ms，first_gap p50 约 227.8→92.7 ms；单 chunk 真实写回 H2D p50 0.70 ms、scatter p50 0.026 ms、writeback p50 0.74 ms；
  - 代价：transfer 窗口内 active Decode step p50 约 +4 ms（共享 GPU 干扰），p95 在共享机偶有秒级长尾；后续需按负载权衡。

### 6.4 CUDA 算子 K3 与系统热路径（第 3 项）

- **发现**：K1 单 CTA per block 在低 C 时占用 SM 不足；同时每 chunk 创建 3 个 CUDA Event、分配 packed GPU tensor、Python 校验、P 侧两次 CPU sync 等热路径开销存在。
- **解决**：
  - 新增 K3 split-CTA 向量化 kernel：`grid=(C*2*L, split)`，split 为 ≤32 的 2 的幂并按目标约 4096 CTA 选择；尾页清零向量化；`cuda_k3` 可强制，`cuda` 自动优先 K3；
  - `get_cuda_op` 供热路径直接绑定扩展；P 复用 pack workspace、真实事件计时、去掉 pack→D2H 中间 CPU sync；D 每槽复用 event 和 GPU packed workspace，复用 `unpack_event` 作 Pipeline 完成事件（每 chunk event record 4→3）。
- **结果**：
  - `test_kv_ops.py` 35 passed；compute-sanitizer K3 smoke 0 errors；
  - 官方单次调用口径 K1/K3 相对 torch：C=2 pack 0.074→0.039 ms，C=4 0.140→0.046 ms，C=8 0.335→0.158 ms；L2-hot 批量 kernel 口径 K3 对低 C 提升约 5–19%；
  - 但同调度器 4 targets/4 active 对照：torch / cuda_k1 / cuda 的 first_gap p50 为 74.9 / 77.0 / 77.4 ms，端到端几乎相同；系统主耗时是 loopback recv 约 8–9 ms/chunk 与调度/H2D，不是算子。之前“V2b 比 V2a 慢”的观感来自跨 run 共享机负载差异，不是算子变慢；
  - 8 targets 实验：first_gap p50 约 92.7→76.6 ms（第 2→3 项结合），import p50 49.9→47.5 ms；同时保留“K3 算子加速未等比例转化为端到端”的结论。

### 6.5 Abort、并发与超时健壮性修复

按审查逐项修复：

1. **取消请求可能卡死**：原 abort 只检查 `imports`，`waiting_prepare` 和 `running` 请求不清理。
   - 解决：waiting_prepare 移除 + `admit_waiting`；running 标记 `aborted`，在 in-flight decode batch 中则等 `runner.run` 返回后安全释放页面；idle/late prepare 用 aborted tombstone 阻止；新增 `prepare_wait` 事件。
   - 结果：`test_abort_states.py` 2 passed；`abort_next` 后继两请求均返回且长度正确。
2. **pipeline `poll_ready`/`drain` 竞态**：poll 摘下任务后释放锁检查事件，drain 看不到正在检查的任务。
   - 解决：新增 `_op_lock` 串行化 poll/drain；`_checking`/`_draining` 状态；`_consume` finally 保证 lease release/clean；`pending_count/pending_tasks` 统计全状态；文档固定线程约束。
   - 结果：新增 gated-event 并发回归，本地 7 passed。
3. **已提交请求缺少 `request_timeout_s`**：原 run_trace/run_workload 只检查未提交队列。
   - 解决：跟踪 active 请求，先 poll 再按计划到达 deadline 检查，超时调用 `abort(reason="request_timeout")`，结果标记 `timed_out=True, passed=False, error="request_timeout"`；`run_trace`/`run_workload` 都覆盖；后续又修复完成结果收集时的边界漏洞（使用 `t_done_ns`/最后 token 时间判断 late completion）。
4. **P 端 `do_grant` 取消竞态**：等待 send slot 期间 release 移除 `live[rid]` 后，旧代码仍用 stale seq 继续 pack/publish。
   - 解决：`grant_still_valid()` 在等待前后、reserve 前后、成功后检查；失效则 `release_if_current(lease)` 返回；`test_p_grant_abort.py` 通过。
5. **父进程 abort 未校验 epoch**：过期 abort 会释放/pop 当前请求。
   - 解决：任何释放动作前 epoch 不匹配直接 `return None`。
6. **Pipeline 异常可能泄漏资源**：`_consume` 的 `wait_event` 异常不释放 lease、poll 异常丢任务。
   - 解决：`_consume` finally 释放 lease/清 extra/计数；poll 仅在 query 成功后推进 `processed`，异常恢复未处理任务；drain 逐任务 finally 清理。
7. **SLO 自定义阈值未生效**：`_finalize` 调 `score()` 未传 `ttft_limit_ms/itl_limit_ms`。
   - 解决：`submit()` 记录每请求 `slo_ttft_ms/slo_itl_ms`（默认 1000/50），`_finalize` 传入 `score()`；run_trace/run_workload 提交与 queue timeout 一致传阈值；真引擎 smoke 验证 `slo_ttft_ms=0.001` 时 `passed=false` 而 `error=None`。
8. **超时边界**：poll 收集的完成结果未按实际完成时间判断，可能把超过 deadline 的完成请求算成功。
   - 解决：结果增加 `t_done_ns`，`_result_done_ns` 优先 t_done_ns、回退 token_times_ns[-1]；late completion 标 `timed_out=True, passed=False, error="request_timeout"`；新增 4 个 CPU 回归测试；服务器单元测试 48 passed。

### 6.6 版本对照（20261222-versions，仅历史/探索对照）

同一对 GPU（当时 UUID 8a901ae4.../9fc4671d...）上，4 active（128/512）+ 8 target（448/24）：

| 版本 | first_gap p50 | import p50 | 说明 |
|---|---:|---:|---|
| V0 整请求 Torch | 110.9 ms | 88.5 ms | 旧 snapshot，pre-overlap 架构 |
| V1 分块 + RR | 307.4 ms | 285.4 ms | 旧架构每 chunk 等 Decode 步 |
| V2 CUDA + 双缓冲 | 199.7 ms | 178.1 ms | 有双缓冲但主线程提交节拍受限 |
| V2-Overlap | 74.4 ms | 46.7 ms | 独立 scheduler/import 线程，关闭 K3 |
| V2-K3 | 78.6 ms | 51.0 ms | 当前最新完整实现 |

- 结论：旧架构里单纯分块/双缓冲不一定变快；最大端到端收益来自独立调度与通信线程；K3 在单次 8-target 对照中与 K1 差距在噪声内；
- 注意：V0/V1/V2 使用旧 snapshot（含旧 KV 页号 bug；target 448/24 不触发该 bug，但后台长输出会触发，仅作历史性能对照）；V2-Overlap 用当前代码关闭 K3 近似，不是严格 item2 快照；共享机负载波动，不当作严格统计排名。

---

## 7. 20261223 最终结项执行（按 closeout 清单）

结项清单：`reports/dual-4090-a/20261222-closeout/README.md`；实际执行归档：`reports/dual-4090-a/20261223-closeout/`。服务器 GPU 对重新冻结为 `d8bd1cad...`（P）/`b44e8b04...`（D），driver 595.84。

### Step 1：冻结当前修复后的源码与环境

- 源码快照 `01-freeze/code_snapshot.tar.gz`（SHA-256 `2c1bcbb7815a...`，123 文件）、`MANIFEST.sha256`；
- 环境：Ubuntu 24.04.4、Python 3.12.3、torch 2.14.0+cu130、CUDA 13.0、transformers 5.22.2、flashinfer 0.7.3、vLLM 0.34.0、NIXL 1.6.0、pytest 9.2.0；GPU UUID/驱动/拓扑；
- 模型：Qwen3-0.6B 完整权重 SHA-256、Qwen2.5-7B config/tokenizer SHA 与大文件 size/mtime；运行配置、关键源码哈希、NIXL 本地补丁哈希；
- 结果：冻结基线完成，后续 Step 2/3 对实验脚本/`pd_common`/`w3` 的修改均记录新旧哈希。

### Step 2：固定正确性与统计口径

- 修复 `exp_chunk_v1.py` 取消场景：缺失后继结果不再被算成功，校验 token 长度与 missing 列表；
- 修复 `exp_v2_pipeline.py` active step 重复统计：按 `(pid, device_index, begin, end)` 去重，20261222-versions V2K3 原始 2044 条观测 → 512 真实 Decode step，保留原始请求级观测数；
- 实际 `slots=2, chunk=2, cuda` 长输出验证：
  - FIFO 14/14、RR 14/14 长输出/跨块用例逐 token 与单进程参考一致（63/64/65/127/128/129/3072 × 2/16/64/65/128）；
  - 混合长短 ok；取消后两个后继请求均返回、长度正确、无 missing；aborted slot reserve/release 4/4；
  - 默认长输出 `test_kv_write_regression_long.py` 1 passed；`test_pd_metrics.py` 7 passed；服务器单元测试 48 passed。

### Step 3：最小改动补齐 vLLM 证据

1. **GPU 绑定**：`start_server` 增加 `gpu_index` 与 `[gpu-bind]` 日志；W3 baseline 绑定 GPU0，P 绑定 GPU0，D 绑定 GPU1；用 `torch.cuda.get_device_properties(0).uuid` 在 `CUDA_VISIBLE_DEVICES=0/1` 下核对物理 UUID 分别为 `d8bd...`/`b44e...`（容器内 `nvidia-smi --query-compute-apps` 为空，因此用进程日志 + torch 探针验证）。
2. **W3 正确性与实际加载证据（Qwen3-0.6B，单列，不参加 7B 排名）**：
   - 10 个长度 32/63/64/65/100/128/1000/1024/4095/4096 全部与本次单实例 greedy 逐 token 一致；
   - 32/63/64 明确记为 `prefix_zero_recompute`（无对齐前缀，P 不保存、D 不加载）；65 起真实传输 64 tokens/7,340,032 B；
   - 1000/1024：960 tokens/110,100,480 B；4095/4096：4032 tokens/462,422,016 B；**4096 跨卡实际加载证据通过**（以 D 日志 `PTC load` 为准，非调度器 hit；调度器 hit 为 3904 不替代实际加载）；
   - 强制回退：P `max_num_batched_tokens=512` 使 len=1000 只保存 512 tokens，D 调度 miss（valid=960 available=None），实际加载 0，D 本地重算且输出与 baseline 一致（`chunked_prefill_key_mismatch`）。
3. **Qwen2.5-7B 服务对照（双副本 vs NIXL 1P1D，各用两卡，固定 M-s11 轨迹，30 请求，qps1，max_inflight=8，warmup=4）**：

| 指标 | 双副本（2×vLLM） | NIXL 1P1D |
|---|---:|---:|
| completed / errors / timeouts | 30/0/0 | 30/0/0 |
| goodput@SLO | **1.183 req/s（24/30）** | **0.049 req/s（1/30）** |
| TTFT p50/p99 | 53.5 / 365.9 ms | 50.0 / 422.6 ms |
| 首二间隔 p50/p99 | **16.9 / 29.2 ms** | **113.6 / 407.6 ms** |
| 完整 ITL p50/p99/p99.9 | 17.0/26.5/202.5 ms | 19.0/105.5/231.4 ms |
| 稳态 ITL p50/p99 | 17.0/25.5 ms | 19.0/22.1 ms |

   - 两套服务 30/30 请求输出 token 序列完全一致；
   - 结论：双副本在首二间隔和完整 SLO 上占优；NIXL 1P1D 稳态 ITL 更低，但 P→D 交接导致首二间隔 p50 113.6 ms、p99 407.6 ms，完整流式 SLO 仅 1/30；单卡 baseline 未纳入本步排名。

### Step 4：一轮受控性能实验

**样本与限制**：因时间预算，正式服务只保留混合 M 负载，实际样本 **60 请求/seed/load**（非 500）；burst 只做 20 请求校准；seeds 11/23/47；warmup=4；max_inflight=8；SLO TTFT≤1000ms、全部相邻间隔（含首二间隔）≤50ms；所有 run errors=0、timeouts=0、SSE coalesced=0。

1. **校准**（M/B × 0.5/1/2 QPS，seed=11，20 请求）：
   - replica 吞吐随 qps 增长，M q2 goodput 2.09 req/s，通过 19/20；
   - pd 稳态 ITL p99 约 20–21 ms，但完整 SLO 通过 0–2/20（首二间隔约 100–109 ms）；
   - 选 q0.5 为轻载、q2 为最高测试负载/接近服务能力边界。

2. **正式服务对照（Qwen2.5-7B，混合 M，n=60/seed/load）**：

| 负载/系统 | Goodput@SLO 均值 | SLO 通过/180 | 通过率 | TTFT p50 中位 | 首二 p50 中位 / 全样本 p95 | 稳态 ITL p50/p99 均值 |
|---|---:|---:|---:|---:|---|---:|
| replica q0.5 | **0.537 req/s** | 172 | **95.6%** | 40.5 ms | 16.5 / 29.4 ms | 16.8 / 22.4 ms |
| replica q2 | **1.728 req/s** | 146 | **81.1%** | 53.8 ms | 18.4 / 29.8 ms | 17.3 / 26.2 ms |
| pd q0.5 | **0.030 req/s** | 10 | **5.6%** | 47.3 ms | 105.9 / 218.5 ms | 18.5 / 22.0 ms |
| pd q2 | **0.024 req/s** | 2 | **1.1%** | 51.6 ms | 114.1 / 237.1 ms | 19.0 / 22.2 ms |

   - 同一 seed/load 的 replica 与 pd 输出 60/60 逐请求一致（6/6 组）；
   - pd 的完整 ITL p99 中位 61.0/108.5 ms，高于 replica 23.0/27.0 ms；失败主因是首二间隔，而非稳态 ITL。

3. **受控 nano-vLLM（Qwen3-0.6B，同代码/同 FIFO/双槽，M q2 n=60 seeds11/23/47）**：

| 配置 | chunk/backend | Goodput@SLO 均值 | SLO 通过 | 首二 p50 中位 | 稳态 ITL p99 均值 | 冷启动均值（单列） |
|---|---|---:|---|---:|---:|---:|
| whole_k1 | 0 / cuda_k1 | **0.415 req/s** | 11/10/16 | 68.7 ms | 32.7 ms | 2249.8 ms |
| chunk2_k1 | 2 / cuda_k1 | **0.201 req/s** | 6/4/9 | 73.4 ms | 34.8 ms | 2244.4 ms |
| chunk2_k3 | 2 / cuda(K3) | **0.199 req/s** | 6/6/6 | 66.6 ms | 37.0 ms | 2177.6 ms |

   - 本混合负载/当前调度器下，整请求 K1 比每次 2 块吞吐约 2.1×，首二 p50 更低（68.7 vs 73.4 ms）；分块带来的额外授权/打包/TCP/写回轮次未换来延迟收益；
   - K1 vs K3 系统端 goodput 基本持平（0.201 vs 0.199），首二 p50 73.4 vs 66.6 ms，稳态 ITL p99 34.8 vs 37.0 ms：**算子更快没有等比例改善用户体验**，瓶颈仍在 loopback recv（约 8–9 ms/chunk）、H2D 与调度；
   - 冷启动约 2.18–2.25 s 单独记录，不做正式 trace 指标；正式前有 1 次 generate + 4 并发 warmup；
   - nano 首二 p95 秒级来自共享机偶发调度暂停（load 可到 24+），仅 3 seeds ×60，不代表稳定尾部分布。

4. **GPU 时间线**：由既有 Nsight SQLite 生成 `fig3_gpu_timeline.png`，显示 14 MiB H2D（约 0.59 ms）与 D compute stream 多个 Decode kernel 重叠，unpack 约十几 us 紧随其后；全量证据为 H2D 重叠 19/21、unpack 2/21（`20261222-overlap/summary.md`）。

5. **交付物**：`04-performance/` 包含 `README.md`、`results_summary.json`、`code_params_manifest.json`、`reproduce.sh`、三张图 `figures/fig1_service_goodput_steady_itl.png`、`fig2_first_gap_distribution.png`、`fig3_gpu_timeline.png`，以及全部 calibration/formal/nano/traces 原始数据与日志。

---

## 8. 最终结论与剩余边界

### 8.1 三个核心问题的最终回答

1. **哪种负载下分离有价值？**
   - 服务线上，同一两卡预算下双副本在混合 q0.5/q2 均有高 goodput 和高完整 SLO 通过率；当前 NIXL 1P1D 稳态 ITL 更低（约 22 ms），但首二间隔主导完整 SLO（仅 1.1%–5.6% 通过）。因此按“完整流式用户体验”口径，本配置的 1P1D 还没有体现用户侧优势；它证明的是隔离 prefill 能降低稳态 ITL，但 KV 交接链路尚未压到 50 ms 以内。
   - 自研 nano 0.6B 上，整请求在该混合负载下吞吐高于每次 2 块；分块收益需要和调度/通信重叠一起设计，不能只看单个算子或单次传输。

2. **首二间隔为何超限？**
   - 主要来自 P→D 交接：P 保存/发布、D 调度/拉取、H2D/回填与 D 首步 Decode 的串行等待；pd service 的 `d_first` p50 约 106–114 ms，远超 50 ms 阈值。稳态 ITL p99 约 22 ms，说明 Decode 本身是健康的；失败集中在第一次 token 到第二次 token 的跨阶段等待。

3. **CUDA 加速为何没有等比例改变用户体验？**
   - K3/K1 在微基准上更快（低 C kernel 提升约 5–19%，单次调用 pack/unpack 也明显快于 Torch），但每 chunk 数据量仅 7–14 MB，算子 GPU 时间只有几十 us；系统主耗时是 loopback recv 约 8–9 ms/chunk、H2D 约 0.6–0.7 ms 以及调度等待。因此受控端到端 K1 vs K3 Goodput 持平。优化必须优先打通信/调度/交接链，而非只优化 kernel。

### 8.2 项目完成度评价

**优点/已闭环：**

- 3050→4090D 单卡→双卡 4090D 的场景递进完整；
- 有真实 bug 发现与修复（官方 connector block bug、NIXL block 断言、KV 写位置 bug、abort 状态机、pipeline 并发竞态、超时边界、SLO 阈值）；
- 有正确性、生命周期、abort、超时、并发、CUDA sanitizer 回归；
- 有 Nsight Systems GPU 时间线、CUDA 微基准、可控消融；
- 有可复现归档、固定 trace SHA、参数清单、复现脚本和三张最终图；
- 对负面结果保持诚实：V3 搁置、NIXL 1P1D 完整 SLO 失败、K3 系统端无显著收益、正式样本量缩减均明确记录。

**未完成/边界（不应在论文/面试中夸大）：**

- 正式服务性能样本是 60 请求/seed/load，不是 500；正式只跑混合负载，burst 只做校准；需要更大样本确认尾部；
- 共享服务器负载波动大，部分 p95/p99 受外部噪声影响；没有独占 GPU 的稳定基准；
- 只有 2 张 4090 D 的 1P1D，没有 4 卡配比（2P2D/1P3D/3P1D）；
- 没有 RDMA/NVLink/共享内存新后端、FP8 KV、V3 在线自适应、GEMM 集成；
- 自研 nano-vLLM PD 引擎是 Qwen3 架构、实验级 API，不是完整生产服务框架（无正式 HTTP 服务/SLO 控制面）；7B 只走 vLLM/NIXL 线；
- 自研 `PinnedTCPConnector` 只在 Qwen3-0.6B 做了 7/7 正确性；7B 服务对照使用 NIXL，不是自研 connector；
- NIXL patch 是项目内 monkeypatch，不是上游 PR；V3 在线数据没有编造。

**总评**：作为面试/research 项目，证据链和工程闭环已经足够完整，可以称为“按范围圆满结项”；若以生产级推理系统或覆盖全部 4 卡/高级优化为目标，仍有明确的后续空间（见下）。

### 8.3 后续可选方向（不在本轮）

- 增大正式服务样本到 500 请求/seed/load，补充 burst 正式实验和独占 GPU 复测；
- 将 0.6B 的协议/调度/CUDA 代码移植进 vLLM，或在自研引擎上支持 Qwen2.5-7B / 更大模型；
- 4×4090 的 2P2D / 1P3D / 3P1D 配比实验；
- RDMA/NVLink/共享内存后端、FP8 KV Cache；
- 在线 V3 控制器仅在正式实验证明干扰/队列阻塞足够强后再启用；
- 如有需要，将 vLLM connector/NIXL 复现材料整理为上游最小 issue/PR（目前仅保留线索，不计作已完成开源贡献）。

---

## 9. 关键交付物索引

```text
docs/PROJECT-OVERVIEW.md                         # W1–W8 总览
reports/W1, W2, W3, W5/                          # 本地 3050 阶段原始数据
reports/cloud-4090d-single-20261220/             # 单卡 4090 D W1–W5 复跑
reports/cloud-1p1d-2x4090-20261221/              # 双卡 7B vLLM/NIXL 1P1D
reports/dual-4090-a/README.md                    # 方向 A 全阶段索引
reports/dual-4090-a/20261221-final/              # 任务 9–10 首版最终归档
reports/dual-4090-a/20261222-kv-fix/             # KV 写入位置修复
reports/dual-4090-a/20261222-timing-fix/         # 真实 CUDA Event 计时
reports/dual-4090-a/20261222-overlap/            # 第 2 项重叠与调度解耦
reports/dual-4090-a/20261222-operator/           # 第 3 项 K3 与热路径优化
reports/dual-4090-a/20261222-abort-fix/          # 取消全状态清理
reports/dual-4090-a/20261222-review-fixes/       # pipeline 竞态 + 已提交超时
reports/dual-4090-a/20261222-review2/            # P grant 竞态/epoch/异常回收/SLO
reports/dual-4090-a/20261222-timeout-boundary/   # 完成结果超时边界
reports/dual-4090-a/20261222-versions/           # V0/V1/V2/V2-Overlap/V2-K3 探索对照
reports/dual-4090-a/20261222-closeout/           # 结项清单 + recheck.py
reports/dual-4090-a/20261223-closeout/
├── README.md                                    # Step 1–4 总索引
├── 01-freeze/                                   # 源码/环境/模型/GPU 冻结
├── 02-correctness/                              # 正确性与统计口径
├── 03-vllm-evidence/                            # GPU 绑定/W3/7B 服务对照
└── 04-performance/                              # 受控性能实验 + 最终报告/图/复现入口
```

核心代码入口：

- `nanovllm-pd/pd_engine.py`：自研双卡 PD 引擎；
- `nanovllm-pd/kv_transfer/`：协议、策略、池、Pipeline、事件；
- `nanovllm-pd/kv_ops/`：Torch reference + CUDA K0/K1/K3；
- `vllm-lab/pinned_tcp_connector.py`：自研 vLLM KV connector；
- `bench/pd_metrics.py`、`bench/pd_trace.py`：流式指标与固定轨迹；
- `cloud/pd_client.py`、`cloud/launch_pd.sh`：vLLM 7B 服务实验；
- `reports/dual-4090-a/20261223-closeout/04-performance/reproduce.sh`：最终性能实验复现入口。
