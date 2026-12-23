# 云端执行方案：2×RTX 4090 单机 PD 验证

> 目标：先用 **2×4090（24GB）** 把 Qwen2.5-7B 的 1P1D PD 分离跑通，拿到
> 正确性、TTFT/ITL、goodput 和 KV 中转数据；4 卡方案保留，等有卡再升级。
> 脚本：`cloud/`（同一套脚本支持 2 卡和 4 卡）。
> 从零安装/跑通步骤：[CLOUD-2X4090-RUNBOOK.md](CLOUD-2X4090-RUNBOOK.md)。

---

## 0. 2 卡能做什么、不能做什么

**能做：**

- 1 个 Prefill 实例（GPU0）+ 1 个 Decode 实例（GPU1），TP=1；
- 官方 `NixlConnector` 的 KV 中转（4090 无 NVLink，会走 host staging/PCIe）；
- 正确性：PD vs 单实例 baseline 逐 token 对比；
- 负载曲线：QPS / 并发 / 输入长度扫描；
- chunked prefill、NIXL pull/push、eager/性能模式对比；
- 单实例 vs 1P1D 的 TTFT/ITL/goodput 对照。

**不能做：**

- 2P2D / 1P3D / 3P1D 等 P:D 配比实验（只有两张卡，配比维度被锁死）；
- 多机/NVLink/RDMA；
- 4 卡才有的“重分配 GPU 改变配比”的结论。

> 2 卡阶段先把“**隔离 prefill/decode + KV 中转 + 负载曲线**”跑稳；
> 4 卡阶段再补“配比影响 goodput”的那条主线。

---

## 1. 推荐拓扑

```text
GPU0: P (:8100, NIXL side-channel 5601)   kv_producer
GPU1: D (:8200, NIXL side-channel 5602)   kv_consumer

client ──> P：prompt, max_tokens=1, do_remote_decode
       └─> D：prompt + 首 token, do_remote_prefill, stream
```

- 模型：`Qwen/Qwen2.5-7B-Instruct`，bf16（权重约 15GB/卡）；
- 每实例 `--tensor-parallel-size 1`，独占一张 4090；
- `GPU_UTIL=0.85`、`MAX_MODEL_LEN=8192`、`MAX_NUM_SEQS=64` 起步；
- 先 `ENFORCE_EAGER=1` 保证稳定，再 `--no-eager` 跑性能；
- `NIXL_TRANSFER_MODE=pull` 起步，稳定后对比 `push`。

---

## 2. 租机器前检查

在本地确认：

- [ ] `cloud/` 已同步到云端；
- [ ] `MODEL_PATH` 指向 Qwen2.5-7B-Instruct；
- [ ] vLLM 0.34 + `nixl` 能 import；
- [ ] 想清楚只跑哪些实验（下面 §5），不要边跑边改。

选机器：

| 项 | 要求 |
|---|---|
| GPU | 2×RTX 4090 24GB，同一台机器 |
| 驱动/CUDA | 与 vLLM wheel 匹配（驱动 ≥ 550，CUDA 12.4+） |
| 内存 | ≥ 64GB（两个实例 + 模型加载） |
| 磁盘 | ≥ 100GB（模型 ~15GB + 缓存） |
| 系统 | Ubuntu 22.04/24.04 |
| 网络 | 能访问 PyPI/HuggingFace/ModelScope |

预算：2×4090 约 ¥5–8/小时（国内）或 $0.8–1.5/小时（海外）；
环境 + 实验建议 3–5 小时。

---

## 3. 环境与自检

```bash
# 把 cloud/ 拷到服务器
cd cloud
chmod +x *.sh
source env.sh
export MODEL_PATH=/data/Qwen2.5-7B-Instruct
export MODEL_NAME=qwen2.5-7b
./check_env.sh
```

`check_env.sh` 现在接受 **2 张或 4 张** GPU；2 卡会提示配比实验不可用。
如果 NIXL import 失败，按 vLLM 0.34 文档安装 `nixl`/`nixl-cu12`。

---

## 4. 最小跑通（30–60 分钟，含模型加载）

### 4.1 单实例 baseline + 参考

```bash
source env.sh
./launch_baseline.sh --gpu 0

# 正确性参考
python pd_client.py --model "$MODEL_NAME" --tokenizer "$TOKENIZER_PATH" \
  baseline --url http://127.0.0.1:8000 \
  --prompt-lens 32,128,1024,4096 --max-tokens 64 \
  --out reports/ref-64.json

# 单实例性能基线（同一套 workload）
python pd_client.py bench --baseline-url http://127.0.0.1:8000 \
  --tag baseline-qps2 --qps 2 --num-requests 100 \
  --input-min 128 --input-max 4096 --output-min 128 --output-max 512 \
  --max-inflight 16 --out reports/baseline-qps2.json

./stop_pd.sh
```

> `bench --baseline-url` 是直接压单实例，不走 P/D；它和 PD 的 `bench`
> 用同一套到达过程/长度分布/指标，方便对照。

### 4.2 1P1D 一键

```bash
./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-eager --qps 2 --num-requests 100
```

它会：停残留 → 启动 baseline 生成参考 → 停 baseline → 启动 P/D →
正确性 → 压测 → 停 P/D。

**先看正确性**：`reports/1p1d-eager-correctness.md` 应显示逐 token 一致；
不通过不要看性能。

### 4.3 1P1D 性能（关 eager）

```bash
./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-perf --qps 2 --num-requests 100 \
  --reuse-ref --no-eager
```

---

## 5. 实验矩阵（建议只跑这些）

### 5.1 单实例 vs 1P1D

| 实验 | 命令要点 | 看什么 |
|---|---|---|
| baseline | `bench --baseline-url`，qps=2 | TTFT/ITL/goodput |
| 1P1D | `bench --p-urls 8100 --d-urls 8200`，qps=2 | TTFT/ITL/goodput、`d_first` |
| 差值 | 同 workload、同 SLO | PD 的 ITL 尾延迟是否更稳；TTFT 增量是否可接受 |

### 5.2 QPS / 并发扫描

保持 PD 运行，避免每次重启模型：

```bash
./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-correct --skip-bench --keep --reuse-ref

for q in 0.5 1 2 4; do
  python pd_client.py bench --tag "1p1d-qps${q}" --qps "$q" --num-requests 100 \
    --p-urls http://127.0.0.1:8100 --d-urls http://127.0.0.1:8200 \
    --input-min 128 --input-max 4096 --output-min 128 --output-max 512 \
    --max-inflight 16 --out "reports/1p1d-qps${q}.json"
done
./stop_pd.sh
```

重点：`goodput@SLO` 的峰值 QPS；`ITL p99` 是否在 SLO 内；`d_first p99`
（P 返回 → D 首 token，近似“传输 + D 排队”）。

### 5.3 输入长度扫描

```bash
# PD 已 --keep 时
for spec in "128 512" "1024 2048" "2048 4096"; do
  set -- $spec
  python pd_client.py bench --tag "1p1d-in$1-$2" --qps 2 --num-requests 80 \
    --p-urls http://127.0.0.1:8100 --d-urls http://127.0.0.1:8200 \
    --input-min "$1" --input-max "$2" --output-min 128 --output-max 512 \
    --max-inflight 16 --out "reports/1p1d-in$1-$2.json"
done
```

长 prompt 下 P 的 prefill 时间、`d_first`、TTFT p99 是重点；ITL 应该比
单实例混合负载更稳。

### 5.4 chunked prefill（P 侧）

`P_MAX_NUM_BATCHED_TOKENS` 同时作用于 baseline 和 P；改它要重新生成参考：

```bash
for c in 512 1024 2048; do
  P_MAX_NUM_BATCHED_TOKENS=$c ./run_experiment.sh \
    --p-gpus 0 --d-gpus 1 --tag "1p1d-chunk${c}" \
    --qps 2 --num-requests 80
done
```

看：chunk 越小，TTFT 是否上升、ITL p99 是否下降；和本地 3050 的结论对照。

### 5.5 NIXL pull vs push

```bash
NIXL_TRANSFER_MODE=pull ./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-pull --qps 2 --num-requests 80 --reuse-ref --no-eager
NIXL_TRANSFER_MODE=push ./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-push --qps 2 --num-requests 80 --reuse-ref --no-eager
```

对比 `d_first`、TTFT、goodput；4090 无 P2P，两种模式都可能走 host staging。

---

## 6. 指标怎么读

| 指标 | 含义 | 2 卡关注点 |
|---|---|---|
| TTFT p50/p99 | 提交 → 首 token | P prefill + KV 传输 + D 排队 |
| ITL p50/p99/p99.9 | 相邻 token 间隔 | 隔离 decode 后是否更稳 |
| `d_first` p50/p99 | P 返回 → D 首 token | 近似 KV 中转 + D 排队 |
| goodput@SLO | 满足 TTFT/ITL 的请求/s | 2 卡的核心产出 |
| 失败数 | 超时/HTTP/解析 | NIXL/端口/显存 |

SLO 默认 `TTFT ≤ 1000ms`、`ITL ≤ 50ms`（`env.sh` 可改）。如果 7B 在 4090
上 ITL 经常超 50ms，先把 SLO 放宽到 80–100ms 再扫，报告里写清楚。

---

## 7. 预期与解释

- **1P1D vs 单实例**：隔离后 decode 不再被长 prefill 抢占，ITL p99/p99.9
  应该更稳；TTFT 会增加 P→D 的中转和排队，增量应与 prompt 长度相关。
- **4090 无 NVLink**：NIXL 走 host staging/PCIe，`d_first` 会明显高于
  本地 3050 pinned+TCP；这是硬件差异，不是脚本问题。
- **2 卡 goodput**：不一定比单实例高——单实例能同时吃 prefill/decode，
  2 卡多了中转；2 卡的价值是**尾延迟隔离**和**可配比扩展**，报告里要
  区分“吞吐”和“SLO 内 goodput”。
- **不要外推 4 卡配比**：2 卡没有 P:D 配比维度。

---

## 8. 数据落盘

建议每次实验保留：

```text
reports/<tag>.json / .md        # 压测汇总 + 每请求明细
reports/<tag>-correctness.json  # 正确性
logs/p0.log, logs/d0.log        # vLLM 日志
logs/nvidia-smi-<tag>.csv       # 采样
```

采样：

```bash
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
  --format=csv -l 1 > logs/nvidia-smi-1p1d.csv
```

关机前确认 `nvidia-smi` 无残留进程，数据已下载/打包。

---

## 9. 2 卡专属排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 启动时报需要 4 张 GPU | 旧脚本/旧参数 | 用本仓库最新 `cloud/`；2 卡用 `--p-gpus 0 --d-gpus 1` |
| D 侧 OOM | 7B 权重 + KV + graph | 降 `GPU_UTIL` 到 0.80、`MAX_NUM_SEQS` 到 32、先 eager |
| P 健康但 D 起不来 | side-channel 端口/ NIXL | 查 `logs/d0.log`；`NIXL_BASE_PORT` 换一组 |
| 正确性不一致 | baseline/P/D dtype、max_model_len 不同 | 三者都用 bf16、同 `MAX_MODEL_LEN`；重新生成 ref |
| `d_first` 很大 | 4090 无 P2P、host staging | 正常现象；记录带宽/大小，和 4 卡对比 |
| QPS 扫描时 early error | in-flight 超过 D KV 容量 | 降 `--max-inflight`、`MAX_NUM_SEQS` |

---

## 10. 升级到 4 卡

同一套 `cloud/` 脚本，不用改代码：

```bash
# 2P2D
./run_experiment.sh --p-gpus 0,1 --d-gpus 2,3 --tag 2p2d --reuse-ref

# 1P3D
./run_experiment.sh --p-gpus 0 --d-gpus 1,2,3 --tag 1p3d --reuse-ref

# 3P1D
./run_experiment.sh --p-gpus 0,1,2 --d-gpus 3 --tag 3p1d --reuse-ref
```

4 卡阶段再补：P:D 配比 vs goodput、2P2D 的 KV 并发、跨卡 host staging 带宽。
2 卡的 1P1D 数据作为“1:1 基线”直接复用。

---

## 11. 最短执行清单

- [ ] `source env.sh`，`./check_env.sh` 通过；
- [ ] `launch_baseline.sh` + `baseline` 生成 `ref-64.json`；
- [ ] `bench --baseline-url` 拿到单实例基线；
- [ ] `run_experiment.sh --p-gpus 0 --d-gpus 1 --tag 1p1d-eager` 正确性通过；
- [ ] `--no-eager` 跑 1P1D 性能；
- [ ] `--keep` 后扫 QPS 0.5/1/2/4；
- [ ] 扫输入长度 128–512 / 1024–2048 / 2048–4096；
- [ ] 可选：chunk 512/1024/2048、NIXL pull/push；
- [ ] 落盘 JSON/MD/日志/nvidia-smi，关机。
