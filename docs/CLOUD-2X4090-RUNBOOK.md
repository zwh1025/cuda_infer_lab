# 双卡 RTX 4090 服务器跑通指南（从 0 开始）

> 目标：在一台 **2×RTX 4090 24GB** 的云服务器上，从空环境开始，跑通
> Qwen2.5-7B 的 **1P1D PD 分离**：baseline、正确性、TTFT/ITL/goodput、
> QPS/长度扫描、chunked prefill、NIXL pull/push。
>
> 适用脚本：本仓库 `cloud/`（同一套脚本也支持 4 卡）
> 方案说明：[CLOUD-2X4090-PLAN.md](CLOUD-2X4090-PLAN.md)
> 预计时间：环境 1–2 小时；实验 3–5 小时。

---

## 0. 先明确边界

2 卡只能做 **1P1D**：

```text
GPU0: P（prefill, kv_producer, :8100, side-channel 5601）
GPU1: D（decode,  kv_consumer, :8200, side-channel 5602）
```

**不能做**：2P2D、1P3D、3P1D 等 P:D 配比实验；这些需要 4 卡。
2 卡阶段的目标是：

- PD vs 单实例的正确性；
- 隔离 prefill/decode 后的 TTFT/ITL/goodput；
- 4090 无 NVLink 时 NIXL host staging 的中转成本；
- chunked prefill / NIXL pull/push 的对比。

---

## 1. 租机器/登录前检查

### 1.1 机器规格

| 项 | 要求 |
|---|---|
| GPU | 2×RTX 4090 24GB，同一台机器 |
| 驱动 | 与 vLLM wheel 匹配；建议 ≥ 550，CUDA 12.4+ |
| 内存 | ≥ 64GB |
| 磁盘 | ≥ 100GB（模型约 15GB + 环境/缓存） |
| 系统 | Ubuntu 22.04/24.04 |
| 网络 | 能访问 PyPI/HuggingFace/ModelScope |

4090 没有 NVLink/P2P；NIXL 会走 host staging/PCIe，这是预期，不是配置错误。

### 1.2 登录

```bash
ssh <user>@<server-ip>
# 或平台提供的 JupyterLab/WebShell
```

建议在 `tmux` 里跑长时间实验：

```bash
tmux new -s pd
```

### 1.3 第一次检查

```bash
nvidia-smi
nvidia-smi topo -m
df -h
free -h
nvcc --version || echo "no nvcc"
python3 --version
```

检查点：

- `nvidia-smi` 看到 2 张 4090；
- `nvidia-smi topo -m` 显示 PCIe（无 NVLink 正常）；
- 磁盘 ≥ 100GB 空闲；
- `nvcc` 有输出；没有也不一定阻塞（vLLM wheel 自带 runtime），但
  FlashInfer/NIXL 源码编译可能需要。

---

## 2. 安装系统依赖

```bash
sudo apt update
sudo apt install -y \
  build-essential \
  curl \
  git \
  ninja-build \
  python3 \
  python3-venv \
  python3-pip \
  unzip \
  tmux \
  jq
```

检查：

```bash
gcc --version
ninja --version
```

> 如果云镜像没有 sudo，先确认这些工具已预装；`uv`/vLLM 装到用户目录不需要 sudo。

---

## 3. 安装 uv 与 Python 3.12

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
# 若 uv 还找不到：
# source ~/.local/bin/env

uv --version
uv python install 3.12
uv python list | grep 3.12
```

---

## 4. 创建 venv 并安装 vLLM 0.34.0 + NIXL

```bash
mkdir -p ~/cuda-infer-lab
cd ~/cuda-infer-lab

uv venv --python 3.12 .venv
source .venv/bin/activate

export UV_HTTP_TIMEOUT=1800
export UV_HTTP_RETRIES=10
export UV_CONCURRENT_DOWNLOADS=8

uv pip install vllm==0.34.0
uv pip install nixl
uv pip install modelscope requests transformers
```

> 为什么要锁 `vllm==0.34.0`：`cloud/launch_pd.sh` 用的是 V1 `NixlConnector`
> 接口，版本间字段会变。  
> 如果 `nixl` 装不上：先看云镜像的 CUDA 版本，尝试 `nixl-cu12`（或平台
> 文档指定的 wheel）；不要混装 CUDA 12/13 的 torch。

### 4.1 验证

```bash
python - <<'PY'
import torch, vllm
print("vllm", vllm.__version__)
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("capability", torch.cuda.get_device_capability())
print("gpus", torch.cuda.device_count())
PY

python - <<'PY'
import nixl
print("nixl", getattr(nixl, "__version__", "ok"))
PY
```

期望：`cuda True`、`gpus 2`、`capability (8, 9)`（4090 是 sm_89）、nixl 可 import。

### 4.2 常见安装问题

| 现象 | 处理 |
|---|---|
| vLLM wheel 与驱动不匹配 | 按云镜像 CUDA 版本选择 vLLM wheel；不要强装 cu13 到 CUDA 12 驱动 |
| `nixl` import 失败 | 试 `nixl-cu12`；确认 `LD_LIBRARY_PATH` 含 CUDA lib；查平台文档 |
| torch 装成 CPU 版 | 重装与 vLLM 匹配的 torch；`torch.cuda.is_available()` 必须 True |
| 下载超时 | 设 `UV_HTTP_TIMEOUT=1800`；换 PyPI 镜像 |

---

## 5. 把 `cloud/` 传到服务器

### 5.1 本地 WSL 打包

```bash
cd ~/cuda-infer-lab
tar czf /tmp/cuda-infer-lab-cloud.tgz cloud
scp /tmp/cuda-infer-lab-cloud.tgz <user>@<server-ip>:/data/cuda-infer-lab-cloud.tgz
```

### 5.2 服务器解压

```bash
mkdir -p /data/cuda-infer-lab
cd /data/cuda-infer-lab
tar xzf /data/cuda-infer-lab-cloud.tgz
# 得到 /data/cuda-infer-lab/cloud
```

> 服务器只需要 `cloud/`；完整仓库留本地。  
> 也可以直接用 `rsync -avz cloud/ <user>@<server>:/data/cuda-infer-lab/cloud/`。

---

## 6. 下载 Qwen2.5-7B-Instruct

```bash
source ~/cuda-infer-lab/.venv/bin/activate

mkdir -p /data/models
modelscope download --model Qwen/Qwen2.5-7B-Instruct \
  --local_dir /data/models/Qwen2.5-7B-Instruct
```

检查：

```bash
ls -lh /data/models/Qwen2.5-7B-Instruct
du -sh /data/models/Qwen2.5-7B-Instruct
```

至少要有 `config.json`、`*.safetensors`、`tokenizer*`、`generation_config.json`。
7B bf16 约 15GB。

> 如果 ModelScope 不可用，用 HuggingFace：
> `huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir /data/models/Qwen2.5-7B-Instruct`。

---

## 7. 配置 `cloud/env.sh`

```bash
cd /data/cuda-infer-lab/cloud
chmod +x *.sh
source env.sh

export MODEL_PATH=/data/models/Qwen2.5-7B-Instruct
export MODEL_NAME=qwen2.5-7b
export TOKENIZER_PATH=$MODEL_PATH
export GPU_UTIL=0.85
export MAX_MODEL_LEN=8192
export MAX_NUM_SEQS=64
export ENFORCE_EAGER=1
```

关键变量：

| 变量 | 建议 | 说明 |
|---|---|---|
| `MODEL_PATH` | `/data/models/Qwen2.5-7B-Instruct` | 必须指向本地模型 |
| `GPU_UTIL` | 0.85 起步 | 7B 权重 ~15GB，留 KV/activation |
| `MAX_MODEL_LEN` | 8192 | 7B KV 每 token 约 56KB |
| `MAX_NUM_SEQS` | 64 起步 | OOM 降到 32 |
| `ENFORCE_EAGER` | 1 起步 | 稳定后 `--no-eager` |
| `NIXL_TRANSFER_MODE` | pull | 稳定后对比 push |
| `P_BASE_PORT` / `D_BASE_PORT` | 8100/8200 | 冲突时换 |
| `NIXL_BASE_PORT` | 5601 | 每个实例递增 |

---

## 8. 环境自检

```bash
cd /data/cuda-infer-lab/cloud
source env.sh
./check_env.sh
```

检查点：

- GPU 数量 2，4090 24GB；
- vLLM 0.34.0、nixl import 正常；
- 模型文件存在；
- 8000/8100/8200、5601/5602 端口空闲。

如果 NIXL import 失败，先解决再继续；不要带着失败跑到 `launch_pd`。

---

## 9. 单实例 baseline + 参考

### 9.1 启动 baseline

```bash
cd /data/cuda-infer-lab/cloud
source env.sh
./launch_baseline.sh --gpu 0
```

等待健康：

```bash
curl -s http://127.0.0.1:8000/health
# 200 即健康
tail -f logs/baseline.log
```

### 9.2 生成正确性参考

```bash
source env.sh
python pd_client.py --model "$MODEL_NAME" --tokenizer "$TOKENIZER_PATH" \
  baseline --url http://127.0.0.1:8000 \
  --prompt-lens 32,128,1024,4096 --max-tokens 64 \
  --out reports/ref-64.json
```

期望：4 个 prompt 长度都有 token 输出，`reports/ref-64.json` 生成。

### 9.3 单实例性能基线

```bash
python pd_client.py bench --baseline-url http://127.0.0.1:8000 \
  --tag baseline-qps2 --qps 2 --num-requests 100 \
  --input-min 128 --input-max 4096 --output-min 128 --output-max 512 \
  --max-inflight 16 --out reports/baseline-qps2.json
```

输出：

- `reports/baseline-qps2.json` / `.md`
- TTFT p50/p99、ITL p50/p99/p99.9、goodput@SLO、吞吐。

### 9.4 停 baseline

```bash
./stop_pd.sh
```

> baseline 只用 GPU0；GPU1 空闲。这是“单实例”基线，不是 1P1D。

---

## 10. 1P1D 正确性 + 性能

### 10.1 一键 1P1D（eager）

```bash
cd /data/cuda-infer-lab/cloud
source env.sh
./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-eager --qps 2 --num-requests 100 \
  --reuse-ref
```

它会：

1. 停残留；
2. 起 P（GPU0:8100）+ D（GPU1:8200），NixlConnector；
3. 用 `reports/ref-64.json` 做 4/4 正确性；
4. 跑 qps=2、100 请求的压测；
5. 落盘 `reports/1p1d-eager*.json/.md`；
6. 默认停 P/D。

**先看正确性**：`reports/1p1d-eager-correctness.md`，4/4 逐 token 一致。
不通过先别分析性能。

### 10.2 关 eager 跑性能

```bash
./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-perf --qps 2 --num-requests 100 \
  --reuse-ref --no-eager
```

如果 OOM：

- `GPU_UTIL=0.80`；
- `MAX_NUM_SEQS=32`；
- 或先保留 eager。

### 10.3 看日志

```bash
tail -n 100 logs/p0.log
tail -n 100 logs/d0.log
```

常见关键日志：

- `Creating v1 connector with name: NixlConnector`；
- side-channel 端口；
- `External Cache Hit!` / 注入 token（PD 命中）；
- NIXL transfer 日志。

---

## 11. QPS 扫描（保持 PD 运行）

不要每个 QPS 都重启模型；用 `--keep`：

```bash
cd /data/cuda-infer-lab/cloud
source env.sh

./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-correct --skip-bench --keep --reuse-ref

for q in 0.5 1 2 4; do
  python pd_client.py bench --tag "1p1d-qps${q}" --qps "$q" --num-requests 100 \
    --p-urls http://127.0.0.1:8100 \
    --d-urls http://127.0.0.1:8200 \
    --input-min 128 --input-max 4096 \
    --output-min 128 --output-max 512 \
    --max-inflight 16 \
    --out "reports/1p1d-qps${q}.json"
done

./stop_pd.sh
```

看：

- `goodput@SLO` 峰值；
- `TTFT p99`、`ITL p99`；
- `d_first p99`（P 返回 → D 首 token，近似中转 + D 排队）；
- 失败数。

---

## 12. 输入长度扫描

保持 PD 运行：

```bash
for spec in "128 512" "1024 2048" "2048 4096"; do
  set -- $spec
  python pd_client.py bench --tag "1p1d-in$1-$2" --qps 2 --num-requests 80 \
    --p-urls http://127.0.0.1:8100 --d-urls http://127.0.0.1:8200 \
    --input-min "$1" --input-max "$2" \
    --output-min 128 --output-max 512 \
    --max-inflight 16 \
    --out "reports/1p1d-in$1-$2.json"
done
```

长 prompt 重点看 P 的 prefill 时间、`d_first`、TTFT p99；ITL 应比单实例
混合负载更稳。

---

## 13. chunked prefill（P 侧）

`P_MAX_NUM_BATCHED_TOKENS` 同时作用于 baseline 和 P；改它要重新生成参考：

```bash
for c in 512 1024 2048; do
  P_MAX_NUM_BATCHED_TOKENS=$c ./run_experiment.sh \
    --p-gpus 0 --d-gpus 1 --tag "1p1d-chunk${c}" \
    --qps 2 --num-requests 80
done
```

不要加 `--reuse-ref`，否则 baseline 和 P 的 chunk 不一致，正确性会被误判。

看：

- chunk 越小，TTFT 是否上升；
- ITL p99/p99.9 是否下降；
- goodput 是否变化。

---

## 14. NIXL pull vs push

```bash
NIXL_TRANSFER_MODE=pull ./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-pull --qps 2 --num-requests 80 --reuse-ref --no-eager

NIXL_TRANSFER_MODE=push ./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-push --qps 2 --num-requests 80 --reuse-ref --no-eager
```

对比 `d_first`、TTFT、goodput。4090 无 P2P，两种模式都可能走 host staging；
以实测为准。

---

## 15. 数据落盘

每次实验保留：

```text
reports/<tag>.json / .md
reports/<tag>-correctness.json
logs/p0.log, logs/d0.log
logs/nvidia-smi-<tag>.csv
```

GPU 采样：

```bash
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
  --format=csv -l 1 > logs/nvidia-smi-1p1d.csv
```

打包下载到本地：

```bash
# 本地 WSL
scp -r <user>@<server-ip>:/data/cuda-infer-lab/cloud/reports \
  ./cloud-reports-2x4090
scp -r <user>@<server-ip>:/data/cuda-infer-lab/cloud/logs \
  ./cloud-logs-2x4090
```

关机前确认：

```bash
./stop_pd.sh
nvidia-smi
```

---

## 16. 结果怎么读

| 指标 | 含义 | 2 卡关注点 |
|---|---|---|
| TTFT p50/p99 | 提交 → 首 token | P prefill + KV 中转 + D 排队 |
| ITL p50/p99/p99.9 | 相邻 token 间隔 | 隔离 decode 后是否更稳 |
| `d_first` | P 返回 → D 首 token | 近似 KV 中转 + D 排队 |
| goodput@SLO | 满足 TTFT/ITL 的请求/s | 2 卡核心产出 |
| 失败数 | 超时/HTTP/解析 | NIXL/端口/显存 |

预期：

- 1P1D 的 ITL 尾延迟应比单实例混合负载更稳；
- TTFT 会增加 P→D 中转和 D 排队，增量与 prompt 长度相关；
- 2 卡 goodput 不一定比单实例高——单实例能同时吃 prefill/decode；
  2 卡的价值是**尾延迟隔离**和可扩展到 4 卡配比；
- 4090 无 NVLink，`d_first` 会明显高于本地 3050 pinned+TCP。

SLO 默认 `TTFT ≤ 1000ms`、`ITL ≤ 50ms`（`env.sh` 可改）。如果 7B 在 4090
上 ITL 经常超 50ms，先放宽到 80–100ms 再扫，报告里写清楚。

---

## 17. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `check_env` 报 NIXL import 失败 | nixl 安装/版本 | 装 `nixl-cu12`/匹配 wheel；确认 `LD_LIBRARY_PATH` |
| P 健康、D 起不来 | side-channel 端口/ NIXL | 查 `logs/d0.log`；换 `NIXL_BASE_PORT` |
| D 侧 OOM | 7B 权重 + KV + graph | 降 `GPU_UTIL`/`MAX_NUM_SEQS`；先 eager |
| 正确性失败 | dtype/长度/tokenizer 不一致 | baseline/P/D 都用 bf16、同 `MAX_MODEL_LEN`；重新生成 ref |
| `d_first` 很大 | 4090 无 P2P | 正常；记录 KV 大小/带宽 |
| QPS 扫描 early error | in-flight 超过 D KV | 降 `--max-inflight`/`MAX_NUM_SEQS` |
| 端口冲突 | 上次进程没退 | `./stop_pd.sh`；`pkill -f "vllm serve"` |
| 启动报需要 4 张 GPU | 旧脚本 | 用本仓库最新 `cloud/`；显式 `--p-gpus 0 --d-gpus 1` |

---

## 18. 升级到 4 卡

同一套 `cloud/`，资源到位后：

```bash
# 2P2D
./run_experiment.sh --p-gpus 0,1 --d-gpus 2,3 --tag 2p2d --reuse-ref

# 1P3D
./run_experiment.sh --p-gpus 0 --d-gpus 1,2,3 --tag 1p3d --reuse-ref

# 3P1D
./run_experiment.sh --p-gpus 0,1,2 --d-gpus 3 --tag 3p1d --reuse-ref
```

2 卡的 1P1D 数据作为“1:1 基线”直接复用；4 卡补 P:D 配比 vs goodput。

---

## 19. 时间预算

| 阶段 | 首次 | 后续 |
|---|---:|---:|
| 系统依赖 + uv/Python | 10–20 min | — |
| vLLM + NIXL 安装 | 10–30 min | — |
| 模型下载 | 5–20 min | — |
| check_env + baseline | 10–15 min | 5–10 min |
| 1P1D 正确性 | 5–10 min | 5–10 min |
| 1P1D 性能 + QPS/长度 | 30–60 min | 30–60 min |
| chunk/NIXL 对比 | 20–40 min | 20–40 min |
| 数据下载/整理 | 10 min | 10 min |

建议预留 **3–5 小时**；首次安装和模型下载另计。

---

## 20. 最短执行清单

- [ ] `nvidia-smi` 看到 2×4090；
- [ ] `uv` + Python 3.12 + vLLM 0.34.0 + nixl import 成功；
- [ ] `cloud/` 已传到 `/data/cuda-infer-lab/...`；
- [ ] `MODEL_PATH` 指向 Qwen2.5-7B-Instruct；
- [ ] `./check_env.sh` 通过；
- [ ] baseline + `ref-64.json` + `baseline-qps2`；
- [ ] `1p1d-eager` 正确性 4/4；
- [ ] `1p1d-perf --no-eager`；
- [ ] QPS 0.5/1/2/4；
- [ ] 输入长度 128–512 / 1024–2048 / 2048–4096；
- [ ] 可选 chunk 512/1024/2048、NIXL pull/push；
- [ ] reports/logs/nvidia-smi 下载；
- [ ] `./stop_pd.sh`，确认无残留进程。

---

## 21. 相关文档

- 方案与限制：[CLOUD-2X4090-PLAN.md](CLOUD-2X4090-PLAN.md)
- 云端脚本说明：[../cloud/README.md](../cloud/README.md)
- 4 卡方案：[CLOUD-4X4090-PLAN.md](CLOUD-4X4090-PLAN.md)
- 本地 3050 复现：[REPRODUCE-LOCAL-3050.md](REPRODUCE-LOCAL-3050.md)
- 指标/面试：[INTERVIEW-PREP.md](INTERVIEW-PREP.md)
