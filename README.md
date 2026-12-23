# cuda-infer-lab

> 双 RTX 4090 D 上的 LLM 推理 Prefill/Decode（PD）分离、KV Cache 跨卡交接与流式延迟研究。
>
> **定位**：研究/工程原型（research prototype），不是生产级推理框架。范围、样本限制和负面结果均在 [FINAL-REPORT.md](docs/FINAL-REPORT.md) 中如实记录。

## 1. 项目解决什么问题

LLM 推理的 Prefill 是 compute-bound，Decode 是 memory-bound。二者共卡时，长 Prefill 会打断 Decode，造成相邻 token 间隔（ITL）尖峰。把 Prefill 与 Decode 拆到不同 GPU/实例（PD 分离）后，KV Cache 必须从 P 搬到 D；本项目研究：

1. 单卡（RTX 3050 8GB、RTX 4090 D 24GB）上如何验证 PD 与 KV 交接链路；
2. 双 RTX 4090 D 上，用 vLLM + NIXL（Qwen2.5-7B）与自研 nano-vLLM PD 引擎（Qwen3-0.6B）分别能获得什么结果；
3. 独立调度/通信线程、双缓冲、手写 CUDA Pack/Unpack 算子与 chunk 调度，分别解决哪些瓶颈；
4. 在完整流式口径（TTFT、首二间隔、ITL）下，哪些负载能从分离中获益，哪些结论必须保留负面/边界。

## 2. 代码与核心能力

- **自研 nano-vLLM PD 引擎**（`nanovllm-pd/pd_engine.py`）
  - P/D 双进程，显式 GPU 绑定（P=GPU0，D=GPU1），Qwen3-0.6B bf16；
  - chunk 协议：`Grant / ImportState / range_key`，固定块数（0 / 2 / …），FIFO 与 RR；
  - 有界 `SlotPool` + generation lease，双槽异步 `Pipeline`，独立 transfer CUDA stream；
  - D 侧独立 import 通信线程 + scheduler 线程，避免被同步 Decode step 阻塞；
  - 手写 CUDA Pack/Unpack kernel K0/K1/K3（`kv_ops/`）：16B 向量化、split-CTA、尾页清零；
  - 事件日志、真实 CUDA Event 计时、正确性/长输出/取消/超时/并发回归测试。
- **自研 vLLM KV Connector**（`vllm-lab/pinned_tcp_connector.py`、`pinned_transfer.py`）
  - 实现 `KVConnectorBase_V1`，block 对齐前缀 key、Pinned host buffer 池、loopback TCP；
  - W3 以 Qwen3-0.6B 验证：10 个长度（32/63/64/65/100/128/1000/1024/4095/4096）逐 token 与单实例 greedy 一致；4096 输入实际跨卡加载 4032 tokens / 462,422,016 B；chunked prefill key 不匹配时安全回退本地重算。
  - 该 connector 只做了 Qwen3-0.6B 正确性验证，不参与 Qwen2.5-7B 服务排名。
- **服务对照**（`cloud/`）
  - Qwen2.5-7B-Instruct + vLLM 0.34：双副本（2×VLLM）vs NIXL 1P1D（P=GPU0，D=GPU1，NIXL pull）；
  - 固定到达轨迹、统一 max_inflight/warmup/超时与 SLO，归档 config/metrics/requests。
- **指标与固定轨迹**（`bench/`）
  - `bench/pd_metrics.py`：stream-v2 口径（TTFT 从计划到达起算，TTFT≤1000ms，所有相邻间隔含首二间隔≤50ms）；
  - `bench/pd_trace.py`：S/L/M/B/P/P_unique 固定到达轨迹与 SHA-256、least-inflight 分发。

## 3. 关键结果摘要

完整表格、方法、复算修正与限制见 [docs/FINAL-REPORT.md](docs/FINAL-REPORT.md)。以下为结项阶段（2026-12-23）的精选结果。

### 3.1 单卡阶段（3050 / 4090 D，Qwen3-0.6B）

- **W2 磁盘 connector → W3 pinned+TCP connector**：4096 prompt 的 PD 额外开销从 W2 约 +340 ms 降到 W3 约 +75 ms（3050）；单卡 4090 D 上 W2 +2199 ms → W3 +476 ms（约 4.6×）；均 7/7 逐 token 一致。
- **chunked prefill**：3050 上 chunk 512 使 ITL p99.9 从 279.4 ms 降到 70.0 ms（-75%），TTFT p50 +70 ms；单卡 4090 D 上同方向（-63% / TTFT +27%）。
- **自研 nano-vLLM 引擎**：W5 正确性 3/3；P:D=1:1 时 goodput 1.85 req/s；P/D 前缀复用、chunked prefill 全部通过。
- 注：单卡 P/D 共享同一张 GPU，仍存在算力争用，主要用于机制与正确性验证。

### 3.2 双卡 4090 D 服务对照（Qwen2.5-7B，混合 M，60 请求/seed/load，seeds 11/23/47）

> 样本因预算限制从计划的 500 缩减为 **60 请求/seed/load**；正式只跑混合负载，burst 只做小样本校准。共享机负载波动已记录。

| 负载/系统 | Goodput@SLO 均值 | 完整 SLO 通过/180 | TTFT p50 | 首二间隔 p50 / p95 | 稳态 ITL p50 / p99 均值 |
|---|---:|---:|---:|---|---:|
| 双副本 q0.5 | **0.537 req/s** | 172（95.6%） | 40.5 ms | 16.5 / 29.4 ms | 16.8 / 22.4 ms |
| 双副本 q2 | **1.728 req/s** | 146（81.1%） | 53.8 ms | 18.4 / 29.8 ms | 17.3 / 26.2 ms |
| NIXL 1P1D q0.5 | **0.030 req/s** | 10（5.6%） | 47.3 ms | 105.9 / 218.5 ms | 18.5 / 22.0 ms |
| NIXL 1P1D q2 | **0.024 req/s** | 2（1.1%） | 51.6 ms | 114.1 / 237.1 ms | 19.0 / 22.2 ms |

- 两套系统同一 seed/load 的 60 条请求输出 token 全部一致（6/6 组）。
- NIXL 1P1D 的稳态 ITL p99 更低（约 22 ms），但 P→D 首二间隔（`d_first` p50 约 106–114 ms）超过 50 ms SLO，是完整流式 SLO 失败的主因。
- 早期 `20261222-closeout` 复算修正：旧口径把 7B 1P1D 记为 91/100 时漏掉了首二间隔；补回后为 0/100，不能再用 91/100 宣称完整 SLO 达标。

### 3.3 受控 nano-vLLM 对照（Qwen3-0.6B，同代码/同 FIFO/双槽，M q2，n=60，seeds 11/23/47）

| 配置 | chunk / backend | Goodput@SLO 均值 | SLO 通过 | 首二 p50 中位 | 稳态 ITL p99 均值 | 冷启动均值（单列） |
|---|---|---:|---|---:|---:|---:|
| whole_k1 | 0 / cuda_k1 | **0.415 req/s** | 11/10/16 | 68.7 ms | 32.7 ms | 2249.8 ms |
| chunk2_k1 | 2 / cuda_k1 | **0.201 req/s** | 6/4/9 | 73.4 ms | 34.8 ms | 2244.4 ms |
| chunk2_k3 | 2 / cuda(K3) | **0.199 req/s** | 6/6/6 | 66.6 ms | 37.0 ms | 2177.6 ms |

- 本混合负载/当前调度器下，整请求 K1 吞吐约为每次 2 块的 2.1×，首二 p50 更低；
- K1 与 K3 端到端 Goodput 基本持平（0.201 vs 0.199）：每 chunk CUDA 算子仅几十 us，系统主要耗时是 loopback recv 约 8–9 ms/chunk、H2D 与调度；算子加速未等比例转化为用户体验；
- 冷启动约 2.2 s 单独记录，不混入正式 trace（正式前有 generate + 4 并发 warmup）。

### 3.4 通信/计算重叠与 GPU 时间线

- Nsight Systems（`docs/figures/performance_step4/fig3_gpu_timeline.png`）：
  - 原实现在主线程提交 transfer stream，21/21 个 H2D/unpack 都落在 Decode step 之间的 GPU 空隙，kernel 级重叠为 0；
  - 引入 import 通信线程 + 独立 scheduler 线程 + 双槽后，21 个 chunk 中 H2D 与 compute kernel 有交集 19/21（unpack 2/21），总重叠约 570 us；
  - 同时保留代价：transfer 窗口内 active Decode step p50 约增加 4 ms（共享 GPU 干扰），见 final report。

## 4. 架构简图

```text
父进程 PDEngine（调度/计时/评测）
  ├── P 进程 (GPU0): Qwen3 ModelRunner
  │     ├── chunked prefill → 首 token
  │     ├── KV block pack（CUDA K3 / K1）
  │     ├── pinned host send slots + TCP server
  │     └── 响应 D 的 Grant：按逻辑块区间打包发布
  └── D 进程 (GPU1): Qwen3 ModelRunner
        ├── scheduler 线程: cmd_q / grant / ImportState / ACK
        ├── import 通信线程: loopback TCP recv → H2D + unpack
        ├── Pipeline: 双槽 + 独立 transfer stream + CUDA Events
        └── Decode loop: 全部 KV 块 ACK 后进入生成
```

更详细的设计、实验记录和修复过程见 `docs/` 与 `docs/FINAL-REPORT.md`。

## 5. 仓库结构

```text
cuda-infer-lab/
├── nanovllm-pd/              # 自研 Qwen3 PD 引擎、KV transfer 协议/调度、CUDA kv_ops、测试
├── vllm-lab/                 # vLLM KV connector (PinnedTCPConnector)、W2/W3 实验脚本
├── bench/                    # 流式指标、固定 trace、绘图与离线分析
├── cloud/                    # 双卡 vLLM 7B/NIXL 启动、客户端与本地 nixl_patch
├── tests/                    # CPU 指标/trace/分发测试
├── docs/
│   ├── FINAL-REPORT.md       # 最终结项报告（3050/4090 单卡→双卡→review→closeout）
│   ├── PROJECT-OVERVIEW.md   # 早期总览（含历史口径说明）
│   ├── TUTORIAL-*.md         # W1–W5 教程
│   ├── VLLM-UPSTREAM-BUGS.md # 上游 bug 复现笔记
│   └── figures/              # 最终三张图 + 3050/4090/云端核心图
├── reports/final/            # 精选结果摘要、Step4 参数清单与图（非完整 199M 原始归档）
├── Makefile
└── requirements.txt
```

> 完整原始实验数据（历史 events/requests/log/nsys/sqlite/snapshot）未放入 Git 仓库；本仓库只保留精选摘要、参数清单、图与可复现脚本。原始数据请向维护者索取或从归档获取。

## 6. 快速开始

```bash
# CPU 侧（无需 GPU）
python -m pytest -q tests/test_pd_metrics.py tests/test_pd_trace.py tests/test_pd_dispatch.py

# GPU 侧（需要 2 张 CUDA GPU + 本地 Qwen3-0.6B 权重）
export MODEL_PATH="$HOME/models/Qwen3-0.6B"
export CUDA_HOME=/usr/local/cuda-13.0   # 或本机 CUDA toolkit / shim
export PYTHONPATH="$PWD:$PWD/nanovllm-pd:$PWD/vllm-lab"
python -m pytest -q nanovllm-pd/tests/test_kv_slot_mapping.py nanovllm-pd/tests/test_import_events.py
```

- 自研 PD 引擎示例：`nanovllm-pd/exp_v2_pipeline.py`、`nanovllm-pd/exp_chunk_v1.py`
- W3 connector 正确性：`vllm-lab/w3_correctness.py`（需要 vLLM 0.34 与 Qwen3-0.6B）
- 7B 服务对照：`cloud/launch_pd.sh` + `cloud/pd_client.py`
- 结项性能复现入口：`reports/final/performance_step4/reproduce.sh`

> 注意：仓库中部分教程/实验脚本保留历史路径或调用方式，运行前请按本机 `MODEL_PATH`、CUDA_HOME 和 GPU 编号调整；不要提交 `.venv`、模型权重、`vllm-lab/kv-storage`、日志或 nsys/sqlite 原始文件（见 `.gitignore`）。

## 7. 已知限制（诚实边界）

- 正式服务性能样本为 **60 请求/seed/load**（非 500），正式仅混合负载；共享服务器负载波动，尾延迟有长尾；
- 只有 2×RTX 4090 D 的 1P1D，没有 4 卡 2P2D/1P3D/3P1D 配比；
- 无 RDMA/NVLink（4090 无 P2P，走 host staging/PCIe）；未做共享内存新后端、FP8 KV、V3 在线自适应、GEMM；
- 自研 PD 引擎仅支持 Qwen3 系实验模型（Qwen3-0.6B），7B 仅用于 vLLM/NIXL 外部服务线；
- NIXL block-boundary 修复为项目内 monkeypatch（`cloud/nixl_patch/sitecustomize.py`），不是上游已合并 PR；
- 早期早期文档/面试材料中的 7B 91/100 旧 SLO 口径已由 `docs/FINAL-REPORT.md` 复算修正为 0/100。

## 8. 文档入口

- [最终结项报告（推荐先读）](docs/FINAL-REPORT.md)
- [结项执行索引](docs/closeout-index.md)
- [3050 环境复现](docs/REPRODUCE-LOCAL-3050.md)
- [W1 教程](docs/TUTORIAL-01-W1-env-and-baseline.md) · [W2 教程](docs/TUTORIAL-02-W2-vllm-dual-instance.md) · [W3 教程](docs/TUTORIAL-03-W3-pinned-tcp-connector.md) · [W4/W5 教程](docs/TUTORIAL-04-W4W5-nano-vllm-pd-engine.md)
- [上游 bug 调研笔记](docs/VLLM-UPSTREAM-BUGS.md)
- [Step 4 精选结果与参数](reports/final/performance_step4/README.md)

## 9. 许可与致谢

- `nanovllm-pd/LICENSE` 保留 nano-vLLM 上游 MIT License（Copyright (c) 2025 Xingkai Yu）。
- 本项目在 nano-vLLM 模型执行框架、vLLM `KVConnector` 接口和 NIXL 之上做了 PD 传输/调度/评测与实验；详细第三方说明见 `THIRD_PARTY_NOTICES.md`。
- 根目录 LICENSE 尚未指定；公开发布前请选择并补充项目许可证。
