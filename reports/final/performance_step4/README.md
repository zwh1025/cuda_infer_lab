# Step 4 — 只保留一轮受控性能实验

> **公开副本说明**：原始 run 目录、events/requests 与日志未随 Git 发布；本目录仅保留摘要、manifest、reproduce 脚本与三张图。文中提到的 `calibration/`、`formal/`、`nano_controlled/` 等原始目录属于本地研究归档。


日期：2026-12-23（UTC 02:45–03:38）  
服务器：`n1`，冻结 GPU 对：P=GPU0 `d8bd1cad...`，D=GPU1 `b44e8b04...`（与 Step 1 一致）  
模型：nano-vLLM 用 Qwen3-0.6B bf16；vLLM 服务对照用 Qwen2.5-7B-Instruct bf16（eager）  
所有 run 的 config/metrics/requests/events 与日志都在本目录，统一参数与哈希见 `code_params_manifest.json`。

## 0. 样本量与执行顺序（重要）

- 按 closeout 的预算受限条款：正式服务对照仅保留**混合长短（M）负载**，**实际样本量为 60 请求/seed/load**（原计划 500；因单机时间预算缩减，明示实际样本量，不冒充 500 请求结论）。
- 突发（B）轨迹只做了 0.5/1/2 QPS 小样本校准（20 请求，seed=11）。
- 正式服务执行顺序：replica q2 → pd q2 → replica q0.5 → pd q0.5（每系统每个负载连续跑 seeds 11/23/47；两套系统使用同一对 GPU，交替在负载块级进行；共享机无法同时驻留两套系统，未做每种子级切换）。
- 预热：所有服务 bench 均 `--warmup 4`，warmup 不计入归档 requests/counts；nano-vLLM 每个 config-seed 先单独记录冷启动，再跑 1 次 generate + 4 个并发 warmup 请求后执行正式 trace，冷启动不混入正式指标。
- 共享服务器负载在运行期间波动（load 约 3–30），日志保存在 `calibration/`、`formal/`、`nano_controlled/`；所有 run 均 completed 且 errors=0、timeout=0、coalesced=0。

## 1. 固定轨迹校准（服务实验选负载）

轨迹生成：`bench/pd_trace.py`，calibration 为 M/B × qps 0.5/1/2，seed=11，20 请求；两种系统、同一固定轨迹 SHA（见 `traces/calibration/` 与 `calibration/*/suite_*.log`）。

| 系统 | 轨迹/qps | req/s | goodput@SLO | SLO通过 | TTFT p50 | 首二 p50/p99 | 稳态 ITL p99 |
|---|---|---:|---:|---:|---:|---|---:|
| replica | M q0.5 | 0.64 | 0.64 | 20/20 | 51.0 | 17.3 / 36.3 | 23.0 |
| replica | M q1 | 1.24 | 1.18 | 19/20 | 41.5 | 16.3 / 19.7 | 19.9 |
| replica | M q2 | 2.20 | 2.09 | 19/20 | 52.8 | 18.6 / 24.8 | 24.1 |
| replica | B q0.5 | 0.87 | 0.87 | 20/20 | 43.4 | 16.6 / 22.5 | 25.0 |
| replica | B q1 | 1.65 | 1.65 | 20/20 | 51.3 | 16.6 / 19.1 | 21.5 |
| replica | B q2 | 4.14 | 3.93 | 19/20 | 67.9 | 17.0 / 22.8 | 23.9 |
| pd | M q0.5 | 0.64 | 0.06 | 2/20 | 48.0 | 106.8 / 481.4 | 20.0 |
| pd | M q1 | 1.22 | 0.06 | 1/20 | 46.2 | 106.9 / 119.5 | 20.2 |
| pd | M q2 | 2.17 | 0.00 | 0/20 | 45.6 | 109.0 / 126.4 | 21.1 |
| pd | B q0.5 | 0.87 | 0.09 | 2/20 | 47.1 | 100.2 / 114.5 | 19.9 |
| pd | B q1 | 1.63 | 0.16 | 2/20 | 50.4 | 108.3 / 121.8 | 20.8 |
| pd | B q2 | 3.62 | 0.18 | 1/20 | 388.6 | 109.1 / 125.4 | 21.3 |

校准结论：0.5 QPS 为轻载（吞吐随 qps 线性且稳定），2 QPS 为测试范围内最高负载/接近单 P+单 D 服务能力边界（M q2 请求吞吐约 2.17–2.20 req/s，不再随额度显著上升；B q2 因突发到达在短窗口瞬时更高）；正式混合负载选 **q0.5（轻载）** 与 **q2（高负载）**。

## 2. 正式服务对照（Qwen2.5-7B，混合 M，n=60/seed/load，seeds 11/23/47）

两套部署均使用两张 GPU：

- 双副本：vLLM :8000(GPU0) + :8001(GPU1)
- NIXL 1P1D：P :8100(GPU0) + D :8200(GPU1)，`NixlConnector` pull + `cloud/nixl_patch` 本地补丁
- 相同 trace SHA256（每 load/seed 一致）、相同 `max_inflight=8`、`warmup=4`、超时 60s、SLO TTFT≤1000ms、完整相邻间隔（含首二间隔）≤50ms

| 负载/系统 | Goodput@SLO mean（3 seeds） | SLO 通过 per seed | 通过率 | TTFT p50 median | 首二间隔 p50 median / 全样本 p95 | 稳态 ITL p50 / p99 mean | 完整 ITL p99 median | errors/timeouts |
|---|---:|---|---:|---:|---|---|---:|---:|
| replica q0.5 | **0.537 req/s** [0.490, 0.683, 0.438] | 57 / 59 / 56 | **95.6%** (172/180) | 40.5 ms | 16.5 / 29.4 ms | 16.8 / 22.4 ms | 23.0 ms | 0 / 0 |
| replica q2 | **1.728 req/s** [1.665, 2.010, 1.508] | 50 / 45 / 51 | **81.1%** (146/180) | 53.8 ms | 18.4 / 29.8 ms | 17.3 / 26.2 ms | 27.0 ms | 0 / 0 |
| pd q0.5 | **0.030 req/s** [0.017, 0.035, 0.039] | 2 / 3 / 5 | **5.6%** (10/180) | 47.3 ms | 105.9 / 218.5 ms | 18.5 / 22.0 ms | 61.0 ms | 0 / 0 |
| pd q2 | **0.024 req/s** [0.000, 0.044, 0.029] | 0 / 1 / 1 | **1.1%** (2/180) | 51.6 ms | 114.1 / 237.1 ms | 19.0 / 22.2 ms | 108.5 ms | 0 / 0 |

补充：

- 两套系统同一 seed/load 的 60 条请求输出 token **全部一致**（q0.5 与 q2 各 3 seed = 6/6 组，60/60/60/60/60/60 逐请求匹配），作为同模型 greedy 部署一致性交叉检查。
- 首二间隔全样本（3 seeds × 60 成功请求）p50/p95/p99/max：
  - replica q0.5：16.6 / 29.4 / 33.8 / 36.0 ms
  - replica q2：18.6 / 29.8 / 202.5 / 202.6 ms（含个别共享机长尾）
  - pd q0.5：106.9 / 218.5 / 295.9 / 350.2 ms
  - pd q2：114.8 / 237.1 / 326.7 / 368.7 ms
- 完整 SLO 通过率低的主因是 **P→D 交接后的首二间隔**（pd 的 `d_first` p50 ≈ 首二 p50 ≈ 106–114 ms > 50ms）；稳态 ITL p99 在 pd 侧 22ms 左右，并不差于 replica（22.4–26.2ms）。若只看稳态 ITL 会误以为分离无代价；完整流式口径下当前 NIXL 1P1D 在此负载不达标。
- 图：`figures/fig1_service_goodput_steady_itl.png`、`figures/fig2_first_gap_distribution.png`（左）。

## 3. 受控 nano-vLLM 对照（Qwen3-0.6B，同代码/同 FIFO/双槽）

同一当前代码、模型、trace（M qps=2，n=60，seeds 11/23/47，SHA 见 manifest）、`max_inflight=8`、`slots=2`、`policy=fifo`：

| 配置 | chunk/blocks | backend | Goodput@SLO mean（3 seeds） | SLO pass per seed | 首二间隔 p50 median | 首二间隔全样本 p50 / p95 | 稳态 ITL p99 mean | 冷启动 total mean（单列） | errors |
|---|---:|---|---:|---|---:|---|---:|---:|---:|
| whole_k1 | 0 | cuda_k1 | **0.415** [0.355,0.433,0.458] | 11 / 10 / 16 | 68.7 ms | 64.2 / 2082.7 ms | 32.7 ms | 2249.8 ms | 0 |
| chunk2_k1 | 2 | cuda_k1 | **0.201** [0.192,0.155,0.255] | 6 / 4 / 9 | 73.4 ms | 70.5 / 2325.2 ms | 34.8 ms | 2244.4 ms | 0 |
| chunk2_k3 | 2 | cuda（K3） | **0.199** [0.192,0.236,0.170] | 6 / 6 / 6 | 66.6 ms | 66.6 / 2349.2 ms | 37.0 ms | 2177.6 ms | 0 |

- **分块选择**：在同样 FIFO/双槽/K1 下，整请求比每次 2 块吞吐约 **2.1×**（0.415 vs 0.201 req/s），首二 p50 更低（68.7 vs 73.4 ms）；该混合负载下每次 2 块带来的额外授权/打包/TCP/写回轮次没有换来延迟收益。结论只针对本负载与当前调度器，不推广到所有负载；调度解耦收益不由本对照单独证明，仍以既有 Nsight/事件顺序证据（`20261222-overlap/`）为准。
- **K1 vs K3**：只改后端时系统端 Goodput 0.201 vs 0.199 req/s（噪声内），首二 p50 73.4 vs 66.6 ms，稳态 ITL p99 34.8 vs 37.0 ms；没有等比例用户体验提升。原因与 Step 3/operator 一致：每 chunk 算子 GPU 时间仅几十 us，系统主要耗时是 loopback recv（约 8–9 ms/chunk）+ 调度/H2D；K3 的算子级收益见 `20261222-operator/`。
- 冷启动单独记录（约 2.18–2.25 s 首次 generate），已排除在正式 trace 指标外；正式 trace 前做了 1 次 generate + 4 并发请求预热。
- 首二间隔 p95 在 nano 混合 trace 中达到秒级，来自共享服务器（load 可到 24+）的偶发调度暂停/长尾；样本仅 3 seeds × 60，不能当作稳定尾部分布。
- 图：`figures/fig2_first_gap_distribution.png`（右）。

## 4. GPU 时间线解释（Nsight Systems）

`figures/fig3_gpu_timeline.png` 由 `20261222-overlap/nsys-v2b-scheduler/v2b_pipeline.sqlite` 的实际时间线数据生成，选取一个 H2D chunk 窗口展示：

- D transfer stream 上 14 MiB H2D memcpy 约 0.59 ms，窗口内与 D compute stream 多个 decode kernel 发生重叠；
- unpack kernel 在 H2D 完成后约十几 us 运行；
- 全量归档统计：21 个 chunk 中 H2D 与 compute kernel 有交集 19/21，unpack 2/21，H2D 总重叠 compute 时间约 570 us（见 `20261222-overlap/summary.md`）。
- 由于每 chunk 的 TCP recv 约 8–9 ms，H2D/unpack 的 CUDA 加速对端到端首二间隔影响有限；这解释了“算子更快但用户体验没有等比例变化”。

## 5. 结论（回答 closeout 的三个问题）

1. **哪种负载下分离有价值**：本机 Qwen2.5-7B、混合 M 负载下，双副本（2×vLLM）在 q0.5/q2 都有高 goodput（0.54/1.73 req/s，SLO 通过率 95.6%/81.1%）；NIXL 1P1D 稳态 ITL p99 更低（22ms 级），但包含首二间隔的完整流式 SLO 通过率仅 5.6%/1.1%，当前部署形态下用户可见首二间隔是主要代价。
2. **首二间隔为何超限**：P→D 交接链（P 发布、D 调度/拉取、回填、Decode 首步）在 pd 日志中 d_first p50≈106–114ms，超过 50ms SLO；跨卡/中转等待是主因，而非稳态 Decode ITL。
3. **CUDA 加速为何没有等比例改变用户体验**：K3 算子单体更快，但每 chunk 仅几十 us，系统瓶颈在 loopback recv（约 8–9ms/chunk）、H2D 与调度等待；受控 nano 对照 K1 vs K3 的端到端 Goodput 持平，GPU 时间线显示仅部分 H2D 与稀疏 compute kernel 重叠。

## 6. 交付物与复现

- 复现入口：`reproduce.sh`（仓库根目录执行；按步骤重建轨迹、校准、正式服务对照、nano 对照、聚合与出图）
- 代码与参数清单：`code_params_manifest.json`（模型、GPU UUID、源码/脚本/轨迹 SHA-256、参数、样本量与执行顺序、注意事项）
- 结果表：`results_summary.json`（全部聚合与 per-seed 原始数值）、本 README 表格；原始数据链接：
  - 校准：`calibration/replica/`、`calibration/pd/`
  - 正式服务：`formal/replica/M-q0.5/`、`formal/replica/M-q2/`、`formal/pd/M-q0.5/`、`formal/pd/M-q2/`
  - nano：`nano_controlled/{whole_k1,chunk2_k1,chunk2_k3}/s{11,23,47}/`
  - 轨迹：`traces/calibration/`、`traces/formal/`
  - 运行日志：`calibration/*/suite_*.log`、`formal/*/suite_*.log`、`nano_controlled` 对应运行日志
- 三张图：`figures/fig1_service_goodput_steady_itl.png`、`figures/fig2_first_gap_distribution.png`、`figures/fig3_gpu_timeline.png`
- 脚本：`prepare_calibration_traces.sh`、`prepare_formal_traces.sh`、`run_7b_suite.sh`、`run_nano_controlled.py/.sh`、`run_nano_more.sh`、`analyze_step4.py`、`make_figures.py`、`make_manifest.py`
- 超出本轮（不做）：四卡配比、共享内存新后端、FP8、V3 自适应、GEMM；已有 `docs/VLLM-UPSTREAM-BUGS.md` 与本地 NIXL 补丁仅作线索，不计作上游贡献。
