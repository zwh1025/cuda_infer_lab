# cuda-infer-lab：单卡 PD 分离推理实验

在单张 RTX 3050（8 GB）上复现并自研 LLM 推理的 Prefill / Decode（PD）分离机制，量化 TTFT、ITL、goodput 等指标，最终在云端 4×RTX 4090 上完成多卡验证。

- 目标岗位：AI Infra / 大模型推理优化（vLLM、SGLang 方向）
- 参考项目：4×RTX 4090 + vLLM 多卡 PD 分离推理优化（当前先用 2×4090 跑 1P1D）
- 硬件约束：本地只有 1 张 RTX 3050，多卡部分需在云端补齐
- 当前状态：W1–W7 已完成（W2/W3/W5 报告在 `reports/` 下；W6–W7 算子项目在
  `../cuda-ops-lab/`），下一步 W8 云端验证（先 2×4090 1P1D，再 4×4090）

## 1. 项目要解决的问题

1. **Prefill 阻塞 Decode**：长 prompt 的 prefill 抢占计算资源，导致 decode 阶段 ITL 尾延迟（p99）出现尖峰。
2. **KV 交接开销**：PD 分离后，KV cache 需要从 prefill 实例转移到 decode 实例。RTX 4090/3050 均无 P2P，KV 需经主机内存中转，中转延迟和带宽直接决定分离方案是否划算。
3. **前缀复用**：多请求共享 system prompt 时，重复 prefill 浪费算力与显存，需要用前缀缓存（prefix caching）消除。
4. **P/D 配比**：分离后 prefill 与 decode 的算力/显存负载不同，需要按负载调整 P:D 配比，最大化 SLO 内的 goodput。

## 2. 硬件与软件环境（实测）

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 3050，8192 MiB，sm_86（Ampere），115 W |
| 驱动 / CUDA | 595.97 / CUDA 13.2（Windows 驱动） |
| WSL2 | Ubuntu 26.04.1 LTS，gcc 15.2，CUDA Toolkit 13.4（/usr/local/cuda） |
| CPU / 内存 | i5-12600KF（10C16T）/ 32 GB（WSL 上限 15 GB） |
| Windows 工具链 | MSVC 14.44、Nsight Compute 2026.3（供 CUDA 算子项目使用） |
| 磁盘 | WSL 可用约 943 GB |

## 3. 能力边界（明确不可行的部分）

| 参考项目要点 | 本地 3050 能否验证 | 处理方式 |
|---|---|---|
| 跨卡 PD 分离、KV 网络传输 | 否，需要 ≥2 张 GPU | 云端 4×4090 补充实验（W8） |
| NIXL / UCX / RDMA 路径 | 否，无 RDMA、双实例同卡 | 只做单卡双实例 + 自研 TCP 中转 |
| FP8 KV Cache | 否，vLLM 要求 sm_89+，3050 为 sm_86 | 不做；可延伸研究 INT8 KV |
| 7B+ 大模型、高并发 goodput | 否，8 GB 显存最多 1.5B | 只用 Qwen3-0.6B / Qwen2.5-1.5B |
| Prefill 阻塞 decode、chunked prefill | 是 | 核心实验之一 |
| 前缀复用、P/D 配比调度 | 是（单卡双实例） | 核心实验之一 |

所有性能结论统一用「同卡 baseline 的相对提升」表述，不与 4090 的绝对值做对比。

## 4. 技术路线

分三个阶段推进，每阶段都产出可复跑的数据：

1. **vLLM 同卡双实例（vllm-lab）**：在同一张 GPU 上启动 prefill / decode 两个 vLLM 实例，使用官方 `ExampleConnector`（共享存储中转）打通 PD 流程，验证正确性，建立 baseline。
2. **自研 KV 中转 connector（vllm-lab）**：参考 `example_connector` 实现自定义 connector，将 paged KV block 经 pinned memory + TCP 直接传输，替代磁盘中转，量化中转时延与有效带宽（对应参考项目「无 P2P 经锁页内存中转 KV」）。
3. **自研 PD 引擎（nanovllm-pd）**：基于 nano-vllm（约 1200 行，作者在 RTX 4070 Laptop 8 GB 上验证过 Qwen3-0.6B）二次开发，加入 chunked prefill、P/D 双进程、KV 跨进程注入、decode 侧前缀复用与 P/D 配比调度。

## 5. 目录结构

```text
cuda-infer-lab/
├── README.md            # 本文件
├── docs/
│   └── PLAN.md          # 8 周计划、实验设计、验收标准
├── bench/               # 统一压测框架：负载生成、TTFT/ITL/goodput 统计
├── vllm-lab/            # 阶段 1-2：vLLM 双实例 + 自研 connector
│   ├── pd_common.py             # 启停服务、token 级请求、健康检查
│   ├── w2_correctness.py        # W2 正确性验证（baseline vs P/D）
│   ├── bench_kv_disk.py         # W2 磁盘 KV 中转微基准
│   ├── w2_summary.py            # W2 结果汇总
│   ├── pinned_transfer.py       # W3 pinned + TCP 传输原语
│   ├── pinned_tcp_connector.py  # W3 自研 KV connector
│   ├── bench_pinned_tcp.py      # W3 传输微基准
│   ├── w3_correctness.py        # W3 正确性验证
│   └── w3_summary.py            # W3 结果汇总
├── nanovllm-pd/         # 阶段 3：nano-vllm 自研 PD 引擎
│   ├── nanovllm/        # fork 的 nano-vllm（FlashInfer paged attention）
│   ├── pd_engine.py     # P/D 双进程 + KV 中转 + 调度
│   ├── pd_smoke.py      # PD 正确性（vs 单进程）
│   ├── pd_features.py   # chunked prefill / P 侧 prefix cache
│   ├── pd_prefix_pd.py  # D 侧前缀复用
│   ├── pd_bench.py      # 并发压测 / goodput / 配比
│   └── ref_gen.py       # 单进程参考生成
├── cloud/               # W8 4×4090 启动与压测脚本
│   ├── launch_pd.sh     # 2P2D / 1P3D / 3P1D
│   ├── launch_baseline.sh
│   ├── pd_client.py     # 参考/正确性/压测
│   ├── run_experiment.sh# 一键实验
│   └── README.md
└── reports/             # 图表、实验记录、技术报告
    └── core-figs/       # 三张核心图（DoD）与复跑脚本输出
```

## 6. 指标口径

| 指标 | 定义 | 统计方式 |
|---|---|---|
| TTFT | 请求发出到收到第一个 token 的时间 | p50 / p99 |
| ITL / TPOT | 相邻输出 token 的时间间隔 | p50 / p99 |
| goodput@SLO | 同时满足 TTFT 与 ITL 约束的请求吞吐（req/s 或 tok/s） | 按 SLO 配置统计 |
| 中转开销 | 每个 KV block 的传输时延、有效带宽（GB/s） | 单独微基准 + 端到端对照 |

实验固定项：模型与 dtype、`max_model_len`、随机种子、warmup 次数、请求采样方式；每项配置至少重复 3 次取中位数。

## 7. 实验矩阵（初版）

| 维度 | 取值 | 目的 |
|---|---|---|
| chunked prefill | 关闭 / 2048 / 4096 / 8192 tokens | 验证 ITL p99 尖峰是否被消除 |
| prefix caching | 开 / 关 | 量化共享前缀下的显存与 goodput 收益 |
| PD 部署方式 | 单实例 / 双实例（磁盘中转）/ 双实例（pinned + TCP） | 量化分离收益与中转代价 |
| P:D 配比 | 1:1 / 1:2 / 2:1 | 找到 SLO 内 goodput 最优点 |
| 负载 | 输入 128–4096 混合、输出 128–512、泊松到达 | 覆盖长 prefill 与短 decode 场景 |
| 并发 | 1 / 4 / 8 / 16 | 观察排队与抢占行为 |

## 8. 里程碑

完整时间表与验收标准见 [docs/PLAN.md](docs/PLAN.md)；逐周操作教程见 docs/TUTORIAL-*.md（当前：[TUTORIAL 01：W1 环境搭建与 baseline](docs/TUTORIAL-01-W1-env-and-baseline.md)）。概要如下：

| 周次 | 里程碑 |
|---|---|
| W1 | 环境就绪 + baseline 压测 + 复现 ITL p99 尖峰 |
| W2 | vLLM 同卡双实例 PD 打通 |
| W3 | 自研 pinned + TCP connector 与中转开销模型 |
| W4–W5 | nano-vllm 自研 PD 引擎与配比实验 |
| W6–W7 | CUDA 算子项目（已完成，见 [cuda-ops-lab](../cuda-ops-lab/README.md)） |
| W8 | 云端 4×4090 验证 + 成文 |

## 9. 快速开始

```bash
cd ~/zwh/cuda-infer-lab
source bench/env.sh

# 0) 一条命令复跑全部本地实验（可选，约 30–45 分钟）
make all
# 或按阶段：make w1 / w2 / w3 / w5 / figs；make clean 清理 __pycache__

# 1) W1 chunked prefill 消融（自动启停单实例）
python bench/sweep_chunked.py --input-len 3072 --range-ratio 0.0 \
  --output-len 128 --num-prompts 50 --request-rate 0.7 \
  --metric-percentiles 50,99,99.9 --tag chunked-v3

# 2) W2 PD 正确性（baseline vs P/D，自动启停三组服务）
python vllm-lab/w2_correctness.py --tag w2-correctness \
  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64

# 3) W2 磁盘 KV 中转微基准 + 汇总
python vllm-lab/bench_kv_disk.py --block-tokens 64 --repeats 20 --fsync \
  --tag w2-kv-disk-b64
python vllm-lab/w2_summary.py

# 4) W3 pinned + TCP 传输微基准
python vllm-lab/bench_pinned_tcp.py --tokens 16,64,256,1024,4032 --repeats 10 \
  --tag w3-pinned-tcp

# 5) W3 自研 connector 正确性 + 汇总
python vllm-lab/w3_correctness.py --tag w3-correctness \
  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64
python vllm-lab/w3_summary.py

# 6) W4–W5 自研 PD 引擎（需要独立环境变量）
cd nanovllm-pd
export CUDA_HOME=~/cuda-shim
export PATH=$PWD/../.venv/bin:$PATH
export PYTHONPATH=$PWD
export HF_HUB_OFFLINE=1
python ref_gen.py --batch-tokens 4096 --block-size 64 --out /tmp/ref64.json
python pd_smoke.py          # PD vs 单进程逐 token 一致
python pd_features.py       # chunked prefill + P 侧 prefix cache
python pd_prefix_pd.py      # D 侧前缀复用
python pd_bench.py --tag w5-chunk-512 --qps 3 --num-requests 24 \
  --input-min 128 --input-max 512 --output-len 24 --max-inflight 8 \
  --p-seqs 8 --d-seqs 8 --p-batch-tokens 512
```

环境与 baseline 的完整步骤见 [docs/TUTORIAL-01](docs/TUTORIAL-01-W1-env-and-baseline.md)，
W2 结果与两个官方 connector 已知 bug 见 [reports/W2/w2-summary.md](reports/W2/w2-summary.md)，
W3 自研 connector 与端到端开销见 [reports/W3/w3-summary.md](reports/W3/w3-summary.md)，
W4–W5 PD 引擎（chunked prefill、前缀复用、goodput/配比）见
[reports/W5/w5-summary.md](reports/W5/w5-summary.md)。

## 10. 进展

- [x] W1 环境（uv + Python 3.12 + vLLM 0.34.0，CUDA 校验通过）
- [x] W1 首轮 baseline（100 请求，TTFT P99 774 ms，ITL P99 104 ms）
- [x] W1 chunked prefill 消融（ITL p99.9 279→70 ms，TTFT p50 +70 ms）
- [x] W2 vLLM 同卡双实例 PD（7/7 用例 greedy 输出与单实例逐 token 一致；
      磁盘中转单 block 时延与已知限制见 `reports/W2/`）
- [x] W3 自研 connector（pinned + TCP；4096 prompt 稳态增量 75 ms，
      对比磁盘方案 340 ms，见 `reports/W3/`）
- [x] W4–W5 nano-vllm PD 引擎（双进程 + FlashInfer + pinned/TCP KV 中转；
      chunked prefill、P/D 前缀复用、goodput 与配比数据见 `reports/W5/`）
- [x] W6–W7 CUDA 算子项目（五级 GEMM + NCU；[技术报告](../cuda-ops-lab/docs/REPORT.md) ·
      [面试材料](../cuda-ops-lab/docs/INTERVIEW-PREP.md)）
- [ ] W8 云端 4 卡验证与报告（步骤见 [docs/CLOUD-4X4090-PLAN.md](docs/CLOUD-4X4090-PLAN.md)）

## 11. 文档索引

- [项目总览](docs/PROJECT-OVERVIEW.md)：目标、三阶段架构、全部实测数据与工程发现
- [从 0 复现（本地 3050）](docs/REPRODUCE-LOCAL-3050.md)：Windows/WSL、环境、
  W1–W5 每一步命令与验收
- [从零学习路径](docs/LEARNING-PATH.md)：先修知识、逐周实验、调试实验室与自测题
- [简历与面试材料](docs/INTERVIEW-PREP.md)：简历 bullet、60 秒/3 分钟自述、Q&A 与数字速记
- 分阶段教程：
  [TUTORIAL 01：W1 环境与 baseline](docs/TUTORIAL-01-W1-env-and-baseline.md) ·
  [02：W2 双实例](docs/TUTORIAL-02-W2-vllm-dual-instance.md) ·
  [03：W3 pinned+TCP connector](docs/TUTORIAL-03-W3-pinned-tcp-connector.md) ·
  [04：W4–W5 PD 引擎](docs/TUTORIAL-04-W4W5-nano-vllm-pd-engine.md)
- [W8 云端 4×4090 执行方案](docs/CLOUD-4X4090-PLAN.md) ·
  [云端可直接运行的脚本](cloud/README.md)
- [W8 云端 2×4090 先行方案](docs/CLOUD-2X4090-PLAN.md)：1P1D、正确性、
  QPS/长度扫描、chunk/NIXL 对比
- [W8 双卡 4090 从 0 跑通手册](docs/CLOUD-2X4090-RUNBOOK.md)：环境、模型、
  baseline、1P1D、数据落盘
- 算子项目：[技术报告](../cuda-ops-lab/docs/REPORT.md) ·
  [面试材料](../cuda-ops-lab/docs/INTERVIEW-PREP.md) ·
  [核心图注](../cuda-ops-lab/reports/figures/README.md)
- [三张核心图](reports/core-figs/README.md)：chunk 权衡、goodput-配比、KV 中转分解
  （复跑：`.venv/bin/python bench/plot_core_figures.py`）
- [8 周计划与验收标准](docs/PLAN.md)
- W2/W3/W5 结果：[reports/W2/w2-summary.md](reports/W2/w2-summary.md)、
  [reports/W3/w3-summary.md](reports/W3/w3-summary.md)、
  [reports/W5/w5-summary.md](reports/W5/w5-summary.md)
- [vLLM 上游两个 connector bug：复现、根因与上游状态](docs/VLLM-UPSTREAM-BUGS.md)
  （issue #70559 / PR #53314、#65663；简历口径与“不要写什么”）

## 12. 参考资料

- vLLM Disaggregated Prefilling：<https://docs.vllm.ai/en/latest/features/disagg_prefill.html>
- vLLM 官方示例：`examples/disaggregated/example_connector/`
- nano-vllm：<https://github.com/GeeeekExplorer/nano-vllm>
- Mini-SGLang（对照实现）：<https://github.com/sgl-project/mini-sglang>

## 13. DoD 对照与收尾（2026-12-09）

| DoD | 状态 |
|---|---|
| 3050 上一条命令复跑全部实验 | ✅ `make all`（约 30–45 分钟）；也可 `make w1/w2/w3/w5/figs` |
| 三张核心图 | ✅ `reports/core-figs/`（chunk 权衡、goodput-配比、KV 中转分解） |
| 至少 1 组云端数据 | ⬜ W8：2×4090 1P1D 先行；4×4090 待资源 |
| 技术报告 + 简历 bullet | ✅ `docs/PROJECT-OVERVIEW.md`、`docs/INTERVIEW-PREP.md`；算子项目见 `../cuda-ops-lab/docs/`；云端数字待填 |

本地收尾结论：

- W1–W5 的代码、数据、报告、图表齐全，关键结论可复跑；
- 已知未完成：W8 云端验证（2×4090 可先跑 1P1D；4×4090 需资源）；W6–W7 已在
  `../cuda-ops-lab/` 完成；
- 复跑前确保端口 8000/8100/8200 空闲；首次运行的 JIT/模型加载缓存已就绪；
- 本地部分不依赖 git；云端脚本与 `cloud/README.md` 独立可用。
