# cuda-infer-lab 计划方案

单卡 RTX 3050（8 GB）上的 PD 分离推理实验：8 周计划、实验设计与验收标准。

## 0. 完成定义（DoD）

项目完成时，仓库需同时满足：

1. 在 3050 上一条命令复跑全部实验（环境脚本 + 配置化压测）。
2. 产出三张核心图：ITL p99 对比图、goodput 随 P:D 配比变化图、KV 中转开销分解图。
3. 至少 1 组云端 4×4090 多卡 PD 数据作为对照。
4. 技术报告（方法学 + 数据 + 结论）与简历 bullet（数字全部来自实测）。

## 1. 前置条件与版本锁定

| 项 | 决策 | 说明 |
|---|---|---|
| Python | 3.12（uv 管理） | WSL 自带 3.14 过新，vLLM 依赖不兼容 |
| vLLM | 安装时锁定具体版本并写入 requirements.txt | connector 接口迭代快，禁止追 main |
| 模型 | Qwen3-0.6B（PD 双实例）；Qwen2.5-1.5B（单实例对照，可选） | 0.6B fp16 约 1.2 GB，双实例可共存 |
| dtype | float16 / bfloat16（与 vLLM 默认一致） | sm_86 支持 BF16 |
| 显存预算 | 8 GB − 0.7 GB（Windows 桌面占用）≈ 7.3 GB；双实例各 `--gpu-memory-utilization 0.3` | 不足时降到 0.25 并开 `--enforce-eager` |
| 模型下载 | ModelScope | 国内网络稳定 |

## 2. 周计划

时间按每周 15–20 小时估算。

### W1 环境与 baseline（3–5 天）

任务：

- WSL2 内 `uv` 建 Python 3.12 venv，安装并锁定 vLLM 版本。
- ModelScope 下载 Qwen3-0.6B。
- 编写 `bench/` 压测框架：混合长度负载生成（泊松到达）、TTFT/ITL/goodput 统计、结果落盘 JSON + 曲线。
- 复现「长 prefill 阻塞 decode」：chunked prefill 关闭 vs 开启，扫 `--max-num-batched-tokens`（2048/4096/8192）。

产出：`bench/` 可用，`reports/W1/` 含 baseline 数据与 ITL p99 对比图。

验收：同卡、同负载下，chunked prefill 开启后 ITL p99 显著下降；脚本可重复跑出同量级结果（波动 < 10%）。

### W2 vLLM 同卡双实例 PD（1 周）

任务：

- 同一张 GPU 启动 prefill 实例（`kv_producer`）与 decode 实例（`kv_consumer`），使用官方 `ExampleConnector`（共享存储中转）。
- 打通请求流：P 产出 KV → 存储中转 → D 加载并继续解码。
- 正确性验证：与单实例推理逐 token 对齐（greedy）。

产出：PD 启动脚本 + 正确性测试 + 磁盘中转时延初测。

验收：PD 路径输出与单实例完全一致（含 4096 长 prompt、非对齐长度）；记录单 block 磁盘中转时延。

### W3 自研 KV 中转 connector（1 周）

任务：

- 阅读 `example_connector` 与 `Pipe.send_tensor/recv_tensor` 抽象，实现自定义 connector。
- KV block 经 pinned memory 环形缓冲 + TCP 直接传输，替代磁盘中转。
- 微基准：block 大小 16/32/64 tokens、单块 vs 批量传输，测时延与有效带宽。
- 端到端对比：磁盘中转 vs pinned + TCP。

产出：`vllm-lab/connector/` + 中转开销模型（时延分解：D2H、网络、H2D）。

验收：中转路径正确性不变；给出每 block 时延、有效带宽（GB/s）与端到端 TTFT 差异。

### W4–W5 nano-vllm 自研 PD 引擎（2 周）

任务：

- 通读 nano-vllm：`LLMEngine`、`Scheduler`、`BlockManager`、`ModelRunner`。
- 加入 chunked prefill（调度插入点 + 分段执行）。
- 拆 P/D 双进程：各自加载 0.6B 副本，prefill 进程只做 prefill 并导出 paged KV。
- KV 跨进程注入：按层序列化 K/V block → TCP 传输 → decode 侧写入对应 block table。
- decode 侧前缀复用（nano-vllm 已有 prefix caching，需在 PD 模式下跑通）。
- P/D 配比扫描（1:1 / 1:2 / 2:1）与 goodput 统计。

产出：可运行的 `nanovllm-pd/` + 三张核心图。

验收：greedy 输出与单进程逐 token 一致；给出 ITL p99、goodput-配比、中转开销占比三组数据。

### W6–W7 CUDA 算子项目

在 `cuda-ops-lab/` 中完成（GEMM 五级优化 + Nsight Compute 分析），见该目录后续 README。本项目的引擎侧只保留维护性工作。

### W8 云端多卡验证与成文（1 周）

任务：

- 租 4×RTX 4090（24 GB，2P+2D，每实例 TP=1），部署 vLLM + `NixlConnector` PD 分离，
  模型换 Qwen2.5-7B-Instruct（bf16）。
- 用同一套 `bench/` 回放负载，验证本地单卡结论在 4 卡下是否成立；补 P:D 2:2 / 1:3 / 3:1
  三组配比（通过重新分配 GPU 实现，单卡仍 TP=1）。
- 记录 4090 无 NVLink 条件下的 KV 传输路径（host staging / PCIe）、中转开销占比与 goodput。
- 撰写技术报告、整理 README、更新简历。详细步骤见
  [CLOUD-4X4090-PLAN.md](CLOUD-4X4090-PLAN.md)。

产出：云端数据 + 报告 + 简历 bullet。

验收：云端 4×4090 复现出与本地一致的定性结论（分离消除 ITL 尖峰、中转开销占比、配比影响）。

## 3. 实验设计细节

### 3.1 负载生成

- 输入长度：log-uniform 采样 128–4096 tokens。
- 输出长度：uniform 采样 128–512 tokens。
- 到达过程：泊松到达，QPS 扫描 0.5 / 1 / 2 / 4（按实测能力调整）。
- 并发上限：1 / 4 / 8 / 16。
- 固定随机种子；每配置 warmup 10 个请求，正式统计 ≥ 100 个请求。

### 3.2 SLO 与 goodput

- 初值：TTFT p99 ≤ 1000 ms，ITL p99 ≤ 50 ms（W1 实测后再校准）。
- goodput@SLO = 满足上述约束的请求数 / 总时长（req/s）；同时报告 tok/s。
- 所有对比实验报告 p50 / p99，不只报均值。

### 3.3 变量控制

- 单变量原则：一次只改一个维度（chunk size、connector 类型、配比）。
- 固定模型、dtype、`max_model_len`、GPU 功耗状态（预热 5 分钟后开测）。
- 每项配置重复 3 次，取中位数；记录标准差。

## 4. 各阶段技术要点

### 4.1 vLLM 双实例显存预算

| 组成 | 估算 |
|---|---|
| Windows 桌面占用 | ~0.7 GB |
| 单实例 vLLM 上下文 + 权重（0.6B fp16） | ~1.2 GB + 0.4 GB |
| 单实例 KV cache（util 0.3 → 2.4 GB 上限） | 余量按 `--gpu-memory-utilization` 分配 |
| 双实例合计 | 控制在 6.5 GB 以内，留 0.8 GB 余量 |

### 4.2 自研 connector

- 复用 `example_connector` 的骨架（scheduler connector + worker connector）。
- 传输层：pinned buffer（`torch.empty(..., pin_memory=True)`）+ length-prefix 协议；同一节点走 TCP loopback。
- 分块策略：按 layer 批量发送，支持单 block 与批量两种模式，用于量化「批量拷贝」的收益。
- 异常路径：目标 block 重叠 / 越界时回退，保证正确性优先。

### 4.3 nano-vllm 改造点

| 模块 | 改动 |
|---|---|
| `Scheduler` | 支持 chunked prefill；P/D 角色分流（prefill 只调度 prefill 请求） |
| `BlockManager` | 导出/导入 block 映射；decode 侧按收到的 block id 写入 |
| `ModelRunner` | prefill 分段执行；导出每层 K/V |
| `LLMEngine` | 双进程模式：P 进程结束即释放，D 进程等待 KV 并继续 decode |

### 4.4 正确性测试用例

- prompt 长度：32 / 128 / 1024 / 4096。
- 非 2 的幂长度与 block 边界不整除场景。
- 并发 4 请求混跑。
- 判定：greedy 解码逐 token 完全一致；否则视为回归。

## 5. 风险与预案

| 风险 | 影响 | 预案 |
|---|---|---|
| vLLM 在 Ubuntu 26.04 装不上 | 阻塞 W1 | 改用官方 Docker 镜像，或 conda 建 22.04 环境 |
| 双实例 OOM | 阻塞 W2 | 只用 0.6B；util 降到 0.25；`--enforce-eager`；关 CUDA graph |
| vLLM connector 接口变动 | W3 返工 | 锁定版本；只改 example_connector，不碰核心调度 |
| 3050 性能低、数据噪声大 | 结论不可信 | 全部用相对提升；固定功耗与 warmup；3 次取中位数 |
| WSL 下 Nsight Compute 受限 | 影响 kernel 分析 | kernel 项目在 Windows 原生做（MSVC + ncu 已就绪） |
| 时间超支 | 延期 | 砍云端实验或 P/D 配比维度，保 chunked prefill 与自研引擎 |

## 6. 交付物清单

- `bench/`：可配置压测框架与负载生成器。
- `vllm-lab/`：双实例 PD 脚本、自研 connector、对照实验数据。
- `nanovllm-pd/`：自研 PD 引擎与正确性测试。
- `reports/`：每周实验记录、三张核心图、技术报告。
- 简历 bullet（数字待实测填入）。
- 可选：向 nano-vllm 提交 PR（chunked prefill 或 PD 支持）。

## 7. 云端补充实验（W8）

| 项 | 配置 |
|---|---|
| 实例 | 4×RTX 4090 24 GB（2P+2D，TP=1；按小时计费，预算 ¥100–300） |
| 框架 | vLLM + `NixlConnector` 官方 PD 示例；4090 无 NVLink，KV 经 host staging/PCIe |
| 模型 | Qwen2.5-7B-Instruct（bf16） |
| 负载 | 与本地同一套 `bench/` 配置；QPS/并发扫描；P:D 2:2 / 1:3 / 3:1 |
| 对比项 | 官方多卡 PD vs 本地单卡自研 PD 的定性结论；跨卡中转开销占比 |
| 注意 | 提前在本地验证脚本；云端只跑最终配置，避免空转计费 |

## 8. 简历草稿（数字待填）

> **单卡 PD 分离推理引擎（自研）** · Python · CUDA · vLLM · nano-vLLM · RTX 3050 8G
> 基于 nano-vLLM 从零实现 Prefill/Decode 分离：双进程 + paged KV 块经锁页内存/TCP 跨进程传输，Qwen3-0.6B greedy 输出与单进程逐 token 一致；针对 prefill 抢占导致的 ITL p99 尖峰实现 chunked prefill，p99 由 X ms 降至 Y ms；decode 侧前缀复用 + P/D 配比调度使 SLO 内 goodput 提升 X%；并在 4×RTX 4090 上复现 vLLM NixlConnector 分离方案做对照。
