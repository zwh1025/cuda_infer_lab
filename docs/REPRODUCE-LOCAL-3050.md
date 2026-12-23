# 本地 RTX 3050 完整复现指南（从 0 开始）

> 目标：在一台 Windows + WSL2 + RTX 3050 8GB 的机器上，从空环境开始，
> 复现 `cuda-infer-lab` 的 W1–W5 全部实验、报告和核心图。
>
> 适用仓库：`~/cuda-infer-lab`  
> 模型：`~/models/Qwen3-0.6B`（路径被脚本硬编码）  
> 预计时间：首次环境 1–2 小时（含下载），全量实验 `make all` 约 30–45 分钟。  
> 如果只想快速跑通：直接看 §3、§4、§7、§9。

---

## 0. 复现前先理解目录

```text
cuda-infer-lab/
├── .venv/                 # Python 3.12 + vLLM 0.34.0（本文创建）
├── bench/
│   ├── env.sh             # 只 export CUDA_HOME=~/cuda-shim
│   ├── smoke_offline.py   # 离线冒烟
│   ├── sweep_chunked.py   # W1 chunked prefill 消融
│   └── plot_core_figures.py
├── vllm-lab/
│   ├── pd_common.py       # W2/W3 公共：启停 vLLM、token 请求
│   ├── w2_correctness.py  # W2 双实例正确性
│   ├── bench_kv_disk.py   # W2 磁盘 KV 微基准
│   ├── pinned_tcp_connector.py  # W3 connector
│   ├── bench_pinned_tcp.py      # W3 微基准
│   └── w3_correctness.py        # W3 正确性
├── nanovllm-pd/           # W4–W5 自研 PD 引擎
├── reports/               # W1/W2/W3/W5/核心图
├── Makefile               # make all / w1 / w2 / w3 / w5 / figs
└── docs/                  # 教程、报告、面试材料
```

> **路径必须一致**：`bench/sweep_chunked.py`、`vllm-lab/pd_common.py` 都硬编码了
> `~/models/Qwen3-0.6B` 和 `~/cuda-infer-lab`。想换路径要先改这些脚本。

---

## 1. 机器检查（Windows + WSL）

### 1.1 Windows 侧

在 **PowerShell（管理员）** 里：

```powershell
wsl --status
wsl -l -v
nvidia-smi
```

期望：

- `wsl --status` 正常，默认版本 2；
- `wsl -l -v` 有 Ubuntu（本项目在 `Ubuntu` 发行版里）；
- `nvidia-smi` 能看到 RTX 3050，驱动正常。

如果 WSL 还没装：

```powershell
wsl --install -d Ubuntu-22.04
wsl --update
```

装完重启，进入 Ubuntu 设置用户名/密码。本文假设 WSL 用户是 `ubuntu`，
项目在 `$HOME/cuda-infer-lab`。

### 1.2 WSL 侧

```bash
cd ~
nvidia-smi
df -h ~
free -h
```

检查点：

- `nvidia-smi` 显示 RTX 3050 8GB，Driver 正常；
- 至少 20GB 空闲磁盘（vLLM 环境约 9GB，模型 1.4GB，报告/缓存若干）；
- 内存建议 ≥ 16GB（WSL 默认可能只有一半，见 §1.3）。

### 1.3 如果 WSL 内存太小

在 Windows 用户目录建 `C:\Users\<你>\.wslconfig`：

```ini
[wsl2]
memory=12GB
processors=8
swap=8GB
```

然后 PowerShell：

```powershell
wsl --shutdown
```

重新进入 Ubuntu。不要给超过物理内存的值。

---

## 2. 安装系统依赖

在 WSL Ubuntu 里：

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
  jq
```

检查：

```bash
gcc --version
ninja --version
curl --version | head -1
```

### 2.1 CUDA toolkit

```bash
nvcc --version || echo "no nvcc"
ls /usr/local/cuda/bin/nvcc
```

本项目需要 `nvcc` 给 FlashInfer 做 JIT。若没有：

- 先在 Windows 安装与驱动匹配的 CUDA Toolkit（建议 13.x），WSL 里
  `/usr/local/cuda` 会映射进来；
- 或按 NVIDIA 官方 WSL CUDA 指南安装 toolkit；
- 只要 `nvcc --version` 有输出即可，vLLM wheel 自带 CUDA runtime。

> 本项目实测：WSL CUDA 13.1，`/usr/local/cuda` 缺 `curand.h`，用 §6 的
> shim 补齐。不要因为缺头文件就重装驱动。

---

## 3. 准备项目目录

项目不是通过 git 管理的本地项目；把现有目录放到 WSL 的固定位置：

```bash
mkdir -p ~
cd ~

# 方式 A：目录已经在（从 Windows 资源管理器/压缩包拷入）
ls cuda-infer-lab/README.md

# 方式 B：从压缩包
# unzip /mnt/c/Users/<你>/Downloads/cuda-infer-lab.zip -d ~
```

检查：

```bash
cd ~/cuda-infer-lab
ls Makefile bench/env.sh vllm-lab/pd_common.py nanovllm-pd/pd_engine.py
```

如果目录名不是 `cuda-infer-lab`，先改名，或全局替换脚本里的路径。

---

## 4. 安装 uv 与 Python 3.12

系统 Python 3.14 太新，vLLM 依赖不保证兼容；用 uv 装独立 3.12。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
# 如果 uv 还找不到：
# source ~/.local/bin/env

uv --version
uv python install 3.12
uv python list | grep 3.12
```

检查点：`uv python list` 里出现 `3.12.x`。

---

## 5. 创建 venv 并安装 vLLM 0.34.0

```bash
cd ~/cuda-infer-lab

uv venv --python 3.12 .venv
source .venv/bin/activate

export UV_HTTP_TIMEOUT=1800
export UV_HTTP_RETRIES=10
export UV_CONCURRENT_DOWNLOADS=8

uv pip install vllm==0.34.0 \
  --default-index https://mirrors.cloud.tencent.com/pypi/simple/
```

> 为什么锁 0.34.0：W2/W3 改的是 vLLM V1 KV connector 接口，版本间会变。
> `requirements.txt` 是原始环境的完整 lock（`vllm==0.34.0`、`torch==2.14.0`、
> `transformers==5.22.2`、`triton==3.8.0`）。想完全复刻可以：
>
> ```bash
> uv pip install -r requirements.txt \
>   --default-index https://mirrors.cloud.tencent.com/pypi/simple/
> ```
>
> 但完整 lock 包含很多与本项目无关的包；只跑实验用 `vllm==0.34.0` 即可。

### 5.1 验证

```bash
python -c "import torch, vllm; \
print('vllm', vllm.__version__); \
print('torch', torch.__version__); \
print('cuda', torch.cuda.is_available()); \
print('capability', torch.cuda.get_device_capability())"
```

期望：

```text
vllm 0.34.0
torch 2.14.0+cu130
cuda True
capability (8, 6)
```

### 5.2 常见安装问题

| 现象 | 处理 |
|---|---|
| 下载超时/整单回滚 | 确认 `UV_HTTP_TIMEOUT=1800`；换腾讯源；不要删 `~/.cache/uv` |
| 速度只有几百 KB/s | 降低 `UV_CONCURRENT_DOWNLOADS`；换源 |
| `uv: command not found` | `source ~/.local/bin/env` 或重开终端 |
| torch 装成 CPU 版 | 用 vLLM 索引重装；确认 `torch.cuda.is_available()` |
| 依赖解析报 Python 版本 | `which python` 必须指向 `.venv/bin/python` |

---

## 6. 下载 Qwen3-0.6B

```bash
source ~/cuda-infer-lab/.venv/bin/activate
uv pip install modelscope \
  --default-index https://mirrors.cloud.tencent.com/pypi/simple/

mkdir -p ~/models
modelscope download --model Qwen/Qwen3-0.6B \
  --local_dir ~/models/Qwen3-0.6B
```

检查：

```bash
ls -lh ~/models/Qwen3-0.6B
```

至少要有：

```text
config.json
model.safetensors（或分片）
tokenizer.json
tokenizer_config.json
generation_config.json
vocab.json
merges.txt
```

> 模型下载支持断点续传，中断后重跑同一条命令即可。

---

## 7. 修复 FlashInfer 的 `curand.h`（关键）

现象：启动 vLLM 时 EngineCore 刷 nvcc 错误，最后
`RuntimeError: Ninja build failed` / `Engine core initialization failed`。

原因：系统 `/usr/local/cuda/include` 缺 cuRAND 头；venv 里的
`nvidia/cu13/include` 有。做一个头文件 shim：

```bash
mkdir -p ~/cuda-shim/include

for f in /usr/local/cuda/include/*; do
  ln -sfn "$f" ~/cuda-shim/include/
done

for f in ~/cuda-infer-lab/.venv/lib/python3.12/site-packages/nvidia/cu13/include/*; do
  ln -sfn "$f" ~/cuda-shim/include/
done

ln -sfn /usr/local/cuda/bin ~/cuda-shim/bin
ln -sfn /usr/local/cuda/lib64 ~/cuda-shim/lib64
ln -sfn /usr/local/cuda/nvvm ~/cuda-shim/nvvm

ls -l ~/cuda-shim/include/curand.h
```

`bench/env.sh` 只做一件事：

```bash
export CUDA_HOME=$HOME/cuda-shim
```

所以每次跑 vLLM 相关命令前：

```bash
source ~/cuda-infer-lab/bench/env.sh
```

### 7.1 有 sudo 的替代方案

```bash
sudo cp ~/cuda-infer-lab/.venv/lib/python3.12/site-packages/nvidia/cu13/include/curand*.h \
  /usr/local/cuda/include/
```

### 7.2 临时绕过

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0
```

正确性/指标影响很小，但会放弃 FlashInfer 采样 kernel；优先用 shim。

---

## 8. 离线冒烟测试

先确认模型能加载、显存够、CUDA 算子能跑，再起服务。

```bash
cd ~/cuda-infer-lab
source .venv/bin/activate
source bench/env.sh

python bench/smoke_offline.py
```

期望：输出一段连贯文本（例如以 ` Paris.` 开头），不报错。

**注意**：

- 首次运行会 JIT 编译 FlashInfer，可能 30–60 秒；
- 看到 `Pinned host memory is not available on this platform` 是 WSL 限制，
  不影响 W1/W2，但 W3 的 pinned 传输要实测（见 §10）；
- 看到 `Casting torch.bfloat16 to torch.float16` 是脚本强制 fp16，正常；
- 如果 `Engine core initialization failed`：
  1. 确认 `source bench/env.sh`；
  2. 确认 `~/cuda-shim/include/curand.h` 存在；
  3. 降低 `gpu_memory_utilization`；
  4. 确认 `bench/smoke_offline.py` 有 `if __name__ == "__main__":` 守卫
     （vLLM V1 用 spawn，没有守卫会递归启动）。

---

## 9. W1：baseline + chunked prefill

### 9.1 手动起服务

```bash
cd ~/cuda-infer-lab
source .venv/bin/activate
source bench/env.sh
export HF_HUB_OFFLINE=1

vllm serve ~/models/Qwen3-0.6B \
  --served-model-name qwen3-0.6b \
  --dtype float16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.55 \
  --port 8000
```

另开一个 WSL 终端，等健康：

```bash
curl -s http://127.0.0.1:8000/health
# 返回 200/空 body 即健康
```

### 9.2 第一次压测

```bash
cd ~/cuda-infer-lab
source .venv/bin/activate
source bench/env.sh
export HF_HUB_OFFLINE=1

vllm bench serve \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --base-url http://localhost:8000 \
  --model qwen3-0.6b \
  --tokenizer ~/models/Qwen3-0.6B \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 256 \
  --num-prompts 100 \
  --request-rate 2 \
  --temperature 0 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl \
  --metric-percentiles 50,99 \
  --save-result \
  --result-dir reports/W1
```

重点看：

- `TTFT p50 / p99`；
- `ITL p50 / p99`（尾延迟）；
- `request throughput`、`output token throughput`；
- 服务端日志里的 KV cache 容量/最大并发。

按 `Ctrl+C` 停服务；关闭时看到 `EngineDeadError`/`force killing` 通常是清理竞态，
不是运行错误。

### 9.3 一键 chunked 消融

先确保 8000 端口没有残留服务：

```bash
ss -ltnp | grep :8000 || true
# 如有残留：
pkill -f "vllm serve" || true
```

然后：

```bash
cd ~/cuda-infer-lab
make w1
```

`make w1` 会：

- 依次用 `--max-num-batched-tokens 16384/4096/2048/512` 启停 vLLM；
- 每个配置跑 50 prompts、input 3072、rate 0.7、output 128；
- 结果落盘 `reports/W1/`。

时间：约 10–20 分钟（每次重启模型）。

### 9.4 验收

```bash
ls reports/W1
```

参考量级（3050，可能随驱动/热状态波动）：

- baseline：TTFT p50 ~129ms、p99 ~774ms；ITL p99 ~104ms；
- chunk 512：ITL p99.9 从 ~279ms 降到 ~70ms，TTFT p50 上升；
- chunk ≥ prompt 长度时等价于不切块（`max-num-batched-tokens=2048` 对 2048
  输入不会切）。

> 详细解释见 `docs/TUTORIAL-01-W1-env-and-baseline.md`。

---

## 10. W2：vLLM 双实例 PD + ExampleConnector

### 10.1 前置

- 端口 `8000/8100/8200` 空闲；
- 模型路径 `~/models/Qwen3-0.6B`；
- 不需要手动起服务，`make w2` 会自己启停。

```bash
cd ~/cuda-infer-lab
ss -ltnp | grep -E ':(8000|8100|8200)\b' || true
pkill -f "vllm serve" || true
```

### 10.2 一键

```bash
make w2
```

它会：

1. 起 baseline（8000），对 32/100/128/1000/1024/4095/4096 prompt 生成参考；
2. 起 P（8100，kv_producer）和 D（8200，kv_consumer），共享磁盘中转；
3. 逐 token 对比，7/7 应一致；
4. 跑磁盘 KV 微基准（block 64、fsync、20 次）；
5. 生成 `reports/W2/w2-summary.md`。

时间：约 5–10 分钟。

### 10.3 手动命令（可选）

```bash
source .venv/bin/activate

python vllm-lab/w2_correctness.py --tag w2-correctness \
  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64

python vllm-lab/bench_kv_disk.py --block-tokens 64 --repeats 20 --fsync \
  --tag w2-kv-disk-b64

python vllm-lab/w2_summary.py
```

### 10.4 已知问题

- **block 对齐 bug**：prompt 长度是 64 的倍数时，官方 ExampleConnector
  命中/加载取整不一致，会 `FileNotFoundError`；脚本的 `--d-mode auto`
  会对这些长度走 `no-append-token` 绕过。
- **chunked prefill 截断**：P 默认 2048 切块时会只保存首 chunk；脚本把
  `--p-batch-tokens`/`--baseline-batch-tokens` 设为 4224。
- 详见 `docs/VLLM-UPSTREAM-BUGS.md`；这是上游 ExampleConnector 的问题，
  不是本地环境问题。

### 10.5 验收

```bash
cat reports/W2/w2-summary.md
```

期望：7/7 一致；4096 的 PD 增量约 +340ms（磁盘中转）。

---

## 11. W3：pinned + TCP 自研 connector

### 11.1 前置

- 端口 `8100/8200` 空闲；
- WSL 的 pinned memory 可能不可用/受限；脚本会报告实际路径，数值可能
  与文档有差异。

```bash
cd ~/cuda-infer-lab
pkill -f "vllm serve" || true
```

### 11.2 一键

```bash
make w3
```

它会：

1. 跑 pinned + TCP 微基准（16/64/256/1024/4032 tokens）；
2. 起 P/D 双实例，走自研 connector；
3. 7/7 正确性；
4. 生成 `reports/W3/w3-summary.md`。

时间：约 5–10 分钟。

### 11.3 手动命令

```bash
source .venv/bin/activate

python vllm-lab/bench_pinned_tcp.py \
  --tokens 16,64,256,1024,4032 --repeats 10 --tag w3-pinned-tcp

python vllm-lab/w3_correctness.py --tag w3-correctness \
  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64

python vllm-lab/w3_summary.py
```

### 11.4 验收

```bash
cat reports/W3/w3-summary.md
```

期望：

- 7/7 一致；
- 4096 稳态 PD 增量约 +75ms（对比 W2 的 +340ms）；
- 首次大请求有 pinned 分配开销（约 0.2s/端），后续缓冲池复用。

> WSL 下 `pin_memory` 可能退化；如果数值明显不同，先看日志里的
> `pinned=True/False`，不要直接判定代码错。

---

## 12. W4–W5：自研 nano-vllm PD 引擎

### 12.1 前置

- 不需要 vLLM HTTP 服务；
- 确保没有残留 P/D 进程/端口；
- `CUDA_HOME=~/cuda-shim`、`PYTHONPATH=nanovllm-pd`、`HF_HUB_OFFLINE=1`；
- FlashInfer 已能 JIT。

```bash
cd ~/cuda-infer-lab
pkill -f "pd_engine.py" || true
pkill -f "vllm serve" || true
```

### 12.2 一键

```bash
make w5
```

它会依次：

1. `ref_gen.py` 生成单进程参考 `/tmp/ref64.json`；
2. `pd_smoke.py`：PD vs 单进程，3/3 逐 token 一致；
3. `pd_features.py`：chunked prefill + P 侧 prefix cache；
4. `pd_prefix_pd.py`：D 侧 prefix reuse；
5. `pd_bench.py` 三组配比：1:1、1:2、2:1；
6. 结果落盘 `reports/W5/`。

时间：约 10–20 分钟（首次 FlashInfer JIT 可能更久）。

### 12.3 手动命令

```bash
cd ~/cuda-infer-lab/nanovllm-pd

export CUDA_HOME=~/cuda-shim
export PATH=$PWD/../.venv/bin:$PATH
export PYTHONPATH=$PWD
export HF_HUB_OFFLINE=1

python ref_gen.py --batch-tokens 4096 --block-size 64 --out /tmp/ref64.json
python pd_smoke.py
python pd_features.py
python pd_prefix_pd.py

python pd_bench.py --tag w5-ratio-1to1 --qps 3 --num-requests 24 \
  --input-min 128 --input-max 512 --output-len 24 --max-inflight 8 \
  --p-seqs 8 --d-seqs 8 --p-batch-tokens 512

python pd_bench.py --tag w5-ratio-1to2 --qps 3 --num-requests 24 \
  --input-min 128 --input-max 512 --output-len 24 --max-inflight 8 \
  --p-seqs 4 --d-seqs 16 --p-batch-tokens 512

python pd_bench.py --tag w5-ratio-2to1 --qps 3 --num-requests 24 \
  --input-min 128 --input-max 512 --output-len 24 --max-inflight 8 \
  --p-seqs 16 --d-seqs 4 --p-batch-tokens 512
```

### 12.4 验收

```bash
ls reports/W5
cat reports/W5/w5-summary.md
```

参考量级：

- PD vs 单进程：3/3 逐 token 一致；
- P 侧 prefix cache：2048 prompt，冷 ~303ms → 热 ~121ms；
- D 侧 prefix reuse：15/16 block 复用，import ~95ms → ~35ms；
- 1:1 配比 goodput ~1.85 req/s，TTFT p99 ~128ms，ITL p99 ~49.7ms。

> 单卡 P/D 共享 GPU，P 和 D 仍有算力争用；这些数字是“同卡上界”，
> 不是多卡隔离后的结果。

---

## 13. 重画核心图

```bash
cd ~/cuda-infer-lab
make figs
```

输出：`reports/core-figs/`（chunk 权衡、goodput-配比、KV 中转分解）。

检查：

```bash
ls -lh reports/core-figs/
```

---

## 14. 一键全量

确认端口干净后：

```bash
cd ~/cuda-infer-lab
pkill -f "vllm serve" || true
pkill -f "pd_engine.py" || true
make all
```

`make all` = W1 + W2 + W3 + W5 + figs，约 30–45 分钟。

> 第一次跑建议按 W1 → W2 → W3 → W5 分开执行；全量失败时不好定位。

---

## 15. 最终验收清单

| 项 | 命令 | 期望 |
|---|---|---|
| 环境 | `python -c "import torch,vllm; print(torch.cuda.is_available())"` | True |
| 模型 | `ls ~/models/Qwen3-0.6B/*.safetensors` | 文件存在 |
| W1 | `ls reports/W1` | baseline/chunk 结果 |
| W2 | `cat reports/W2/w2-summary.md` | 7/7 一致 |
| W3 | `cat reports/W3/w3-summary.md` | 7/7 一致，4096 增量 ~75ms |
| W5 | `cat reports/W5/w5-summary.md` | 3/3 一致，配比数据 |
| 图 | `ls reports/core-figs/*.png` | 3 张图 |
| 文档 | `docs/PROJECT-OVERVIEW.md`、`docs/INTERVIEW-PREP.md` | 可读 |

---

## 16. 常见问题速查

| 现象 | 原因 | 处理 |
|---|---|---|
| `curand.h: No such file` | 系统 CUDA 头不全 | §7 shim，`source bench/env.sh` |
| `Engine core initialization failed` | shim/OOM/spawn 守卫 | 依次检查 §8 |
| 客户端卡住、服务端收不到请求 | tokenizer 去 HuggingFace 联网 | `HF_HUB_OFFLINE=1`，`--tokenizer` 指本地 |
| 端口占用 | 上次 vLLM 没退 | `ss -ltnp \| grep :8000`；`pkill -f "vllm serve"` |
| W2 `FileNotFoundError` | ExampleConnector 对齐 bug | 用脚本默认 `--d-mode auto`；见 `VLLM-UPSTREAM-BUGS.md` |
| W2 shape mismatch | chunked prefill 截断 | P/baseline 用 `--max-num-batched-tokens 4224` |
| W3 pinned 数字异常 | WSL 不支持 pinned | 看日志 `pinned=True/False`；结论以云端为准 |
| W5 端口/进程冲突 | 上次 pd_engine 残留 | `pkill -f pd_engine.py`；换 `dist_port` |
| FlashInfer 首次很慢 | JIT 编译 | 正常；缓存在 `~/.cache/flashinfer` |
| 显存 OOM | util 太高/并发太大 | 降 `GPU_UTIL`、`MAX_MODEL_LEN`、`MAX_NUM_SEQS` |
| 数值和文档不同 | 驱动/热降频/WSL | 看趋势和相对值，不要死磕绝对值 |

---

## 17. 环境变量速查

```bash
# 每次跑 vLLM / FlashInfer 前
source ~/cuda-infer-lab/.venv/bin/activate
source ~/cuda-infer-lab/bench/env.sh
export HF_HUB_OFFLINE=1

# W2/W3 可选
export TOKENIZERS_PARALLELISM=false

# W5
export CUDA_HOME=~/cuda-shim
export PATH=$PWD/../.venv/bin:$PATH
export PYTHONPATH=$PWD
```

`bench/env.sh` 目前只设置 `CUDA_HOME=$HOME/cuda-shim`；如果 WSL 用户名
不是 `ubuntu`，改这一行。

---

## 18. 时间预算

| 阶段 | 首次 | 后续 |
|---|---:|---:|
| WSL/系统依赖 | 10–20 min | — |
| uv + Python 3.12 | 2–5 min | — |
| vLLM 安装 | 10–30 min（看镜像） | — |
| 模型下载 | 2–10 min | — |
| shim + 冒烟 | 5–10 min | 1–2 min |
| W1 | 15–25 min | 10–20 min |
| W2 | 5–10 min | 5–10 min |
| W3 | 5–10 min | 5–10 min |
| W5 | 15–25 min | 10–20 min |
| 全量 `make all` | 45–75 min | 30–45 min |

---

## 19. 只给 2 小时的最短路径

```bash
# 1) 环境（假设已装好）
cd ~/cuda-infer-lab
source .venv/bin/activate
source bench/env.sh

# 2) 冒烟
python bench/smoke_offline.py

# 3) W1 一键
make w1

# 4) W2 一键（正确性 + 磁盘中转）
make w2

# 5) 看图
make figs
```

W3/W5 留到下一次；先确保 W1/W2 的数字能解释清楚。

---

## 20. 复现后怎么读结果

- W1：`reports/W1/` + `docs/TUTORIAL-01-W1-env-and-baseline.md`
- W2：`reports/W2/w2-summary.md` + `docs/TUTORIAL-02-W2-vllm-dual-instance.md`
- W3：`reports/W3/w3-summary.md` + `docs/TUTORIAL-03-W3-pinned-tcp-connector.md`
- W5：`reports/W5/w5-summary.md` + `docs/TUTORIAL-04-W4W5-nano-vllm-pd-engine.md`
- 总览：`docs/PROJECT-OVERVIEW.md`
- 面试：`docs/INTERVIEW-PREP.md`
- 上游 connector bug：`docs/VLLM-UPSTREAM-BUGS.md`

> 复现的目标不是“数字一模一样”，而是：同一套命令能跑出同一趋势，
> 你能解释每个指标为什么变。绝对数字受驱动、WSL、热降频影响，5–10% 波动正常。
