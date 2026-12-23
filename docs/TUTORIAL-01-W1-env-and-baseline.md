# TUTORIAL 01：W1 环境搭建与 baseline

> 所属项目：`cuda-infer-lab`（单卡 PD 分离推理实验）
> 本步时间盒：2–4 小时（首次下载另计 10–30 分钟；镜像不稳定时可能更久，见 §4）
> 完成后你应当能回答：为什么要做 baseline、TTFT/ITL/goodput 怎么定义、chunked prefill 为什么能消除 ITL 尖峰。

---

## 0. 这一周在做什么

W1 不是"装个环境"，而是同时打通三条线：

1. **概念线**：prefill 与 decode 的计算特征差异 → 指标定义 → 问题成因。
2. **工程线**：WSL2 环境 → vLLM 跑通 → 能稳定压测出数。
3. **证据线**：baseline 数据 → chunked prefill 消融 → 第一张 ITL p99 对比图。

后面所有优化（自研 connector、PD 引擎）都要挂在这三条线上。**概念没打通就开跑，后面只会得到一堆无法解释的数字。**

---

## 1. 概念地基（动手前先读完）

### 1.1 Prefill 与 Decode 是两种完全不同的负载

| 维度 | Prefill | Decode |
|---|---|---|
| 一次处理的 token | 整段 prompt（L 个，通常几百到几千） | 每个序列 1 个 |
| 主要计算形态 | GEMM（M = L，规模大） | GEMV / 小 GEMM（M = 1） |
| 算术强度（FLOP/Byte） | 高 | 低（约等于 1） |
| 瓶颈 | 算力（Tensor Core 利用率） | 显存带宽（权重 + KV cache 读取） |
| 对应指标 | TTFT | ITL / TPOT |

一句话记住：**prefill 吃算力，decode 吃带宽。**

这解释了为什么 3050 这种小卡上：
- prefill 慢是"算力不够"，加 chunk 只会更慢一点；
- decode 慢是"带宽不够"，优化方向是减少每步要读的字节数（更小的 KV、更少的权重读取）。

### 1.2 KV Cache 显存公式（面试高频）

```text
KV 字节/token = 2（K 和 V） × 层数 × KV 头数 × head_dim × dtype 字节数
```

以 Qwen3-0.6B 为例（28 层、8 个 KV 头、head_dim=128、fp16）：

```text
2 × 28 × 8 × 128 × 2 = 114,688 B ≈ 112 KB/token
```

- 单请求 4096 token ≈ 448 MB；
- 8 并发 × 1024 token ≈ 896 MB；
- 权重约 1.2 GB，剩下才是 KV 和 activation 的空间。

这就是为什么 8 GB 卡上只能跑 0.6B、并发上限很低的根本原因。**会推这个公式，比背任何结论都重要。**

### 1.3 四个指标，别混

| 指标 | 定义 | 说明 |
|---|---|---|
| TTFT | 请求发出 → 第一个输出 token | 受排队、prefill 长度、batch 内其他请求影响 |
| ITL | 相邻两个输出 token 的间隔 | 看 p50/p99 分布，不是均值 |
| TPOT | (总耗时 − TTFT) / (输出 token 数 − 1) | 平均每 token 时间，适合做整体对比 |
| goodput@SLO | 满足 SLO 的请求吞吐 | 例：TTFT ≤ 1 s 且 ITL p99 ≤ 50 ms 的 req/s |

**为什么必须看 p99**：线上体验由尾延迟决定。平均值 30 ms、p99 500 ms 的服务，用户会明确感到卡顿。参考项目里"ITL p99 115 → 36 ms"就是这个逻辑。

### 1.4 长 prompt 为什么会阻塞 decode

调度器按 step 推进：一个 step 里如果有长 prefill，这一步的 GPU 时间几乎全被它占掉，同批的 decode 请求只能等。表现就是 ITL 曲线上出现周期性尖峰，且尖峰高度与 prefill 长度正相关。

**chunked prefill** 的做法：把长 prefill 切成固定大小的 chunk，每个 step 只算一块，并与 decode 混合成批。这样每个 step 的计算时间可控，ITL 被摊平。

代价：
- chunk 太小 → prefill 被切碎，TTFT 变长、调度开销占比升高；
- chunk 太大 → 又回到尖峰问题。

所以 chunk size 是 **TTFT 与 ITL 的权衡**，必须按 SLO 实测扫描，不存在万能值。

### 1.5 vLLM 关键机制（一句话版）

| 机制 | 解决什么 |
|---|---|
| Continuous batching | 每个 decode step 都能插入/退出请求，短请求不被长请求拖住 |
| PagedAttention | KV 按固定 block 管理、block table 映射非连续显存，消除碎片并支持共享 |
| Prefix caching | 按 block 哈希复用相同前缀的 KV，省 prefill 算力和显存 |
| Chunked prefill | 长 prefill 切块与 decode 混批，压住 ITL 尾延迟 |
| KV connector | PD 分离时把 KV block 从 P 实例搬到 D 实例（后面 W2/W3 的主角） |

---

## 2. 你的环境现状（已检测，2026-11-14）

| 项 | 现状 | 结论 |
|---|---|---|
| WSL2 | Ubuntu 26.04.1，GPU 直通正常 | 可用 |
| GPU | RTX 3050 8 GB，sm_86，当前占用约 1.1 GB | 可用，预算按 7 GB 算 |
| CUDA toolkit | 13.1（`/usr/local/cuda`），缺 cuRAND 头 | 已用 `~/cuda-shim` 补齐，见 §6 |
| 系统 Python | 3.14.4 | **太新**，vLLM 依赖不保证兼容 |
| `~/aiinfra` | Python 3.14 venv，仅有 torch 2.14.1 | 不复用，另建 3.12 环境 |
| uv | 已安装 0.13.8 | 可用 |
| 项目 venv | Python 3.12.16（`.venv`） | 已就绪 |
| vLLM | 0.34.0 已装（torch 2.14.0+cu130、Triton 3.8.0） | import 与 CUDA 校验通过 |
| 模型 | Qwen3-0.6B 已下载（1.41 GB） | 文件完整，safetensors 与 tokenizer 校验通过 |
| PyPI 镜像 | 腾讯云（推荐） | 清华源实测不稳，见 §4 |

---

## 3. Step 1：安装 uv 与 Python 3.12

### 为什么

- vLLM 及其依赖（torch、triton、flashinfer）对 Python 版本敏感，3.12 是当前兼容性最好的区间；
- uv 自带独立 Python 发行版，不污染系统 Python，也不依赖 `apt`；
- 后续所有实验都在项目内 `.venv`，换机器可复现。

### 操作

```bash
# 1) 安装 uv（官方脚本，装到 ~/.local/bin）
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# 2) 确认安装
uv --version

# 3) 安装独立 Python 3.12
uv python install 3.12
uv python list | grep 3.12
```

### 检查点

- `uv --version` 有输出即可，版本号不必一致；
- `uv python list` 中出现 3.12.x；
- 若 `uv: command not found`，执行 `source ~/.local/bin/env` 或重开终端。

---

## 4. Step 2：创建项目 venv 并安装 vLLM

### 为什么锁版本

vLLM 迭代很快，KV connector 的接口在版本间会变。W2/W3 要改 connector，如果跟着 main 走，代码随时编译不过。**安装时记录版本号，写进 requirements.txt，后续所有实验都用这个版本。**

### 操作

> **重要：不要用清华源。** 2026-11-17 在本机实测，到清华源的 TCP 路径丢包严重（`rcv_oopack` 上万），uv 实连只有 0.25–0.5 MB/s，大 wheel 必然触发 30 秒默认超时并整单回滚。推荐 **腾讯云源**（实测 16 MB/s，且已同步 vLLM 0.34.0）；阿里云更快（22 MB/s）但 vLLM 只到 0.33.0，可作备选。

```bash
cd ~/cuda-infer-lab

# 1) 建 3.12 虚拟环境
uv venv --python 3.12 .venv
source .venv/bin/activate

# 2) 关键环境变量（三个都要设，原因见下表）
export UV_HTTP_TIMEOUT=1800          # 单请求 30 分钟，避免大 wheel 超时回滚
export UV_HTTP_RETRIES=10
export UV_CONCURRENT_DOWNLOADS=8     # 默认 50，会把带宽切碎；注意变量名不要拼错

# 3) 用腾讯云源安装 vLLM（压缩包约 2.5 GB，解压后约 9 GB）
uv pip install vllm --default-index https://mirrors.cloud.tencent.com/pypi/simple/

# 4) 锁定版本
uv pip freeze > requirements.txt
grep -E "^(vllm|torch)==" requirements.txt
```

### 为什么要设这三个变量

| uv 默认行为 | 后果 | 对策 |
|---|---|---|
| 单请求 HTTP 超时 30 秒 | torch（529 MB）、cublas（404 MB）等大文件必然超时 | `UV_HTTP_TIMEOUT=1800` |
| 安装是原子的：所有包下载完才写入 venv | 任何一个包失败 → **整单回滚，一个包都装不上** | 提高超时 + 重试（uv 会复用已下载的 wheel） |
| 并发下载默认 50 | 慢链路上每个流只剩几百 KB/s，更容易超时 | `UV_CONCURRENT_DOWNLOADS=8` |
| 环境变量写错不报错 | 拼成 `UV_CONFURRENT_DOWNLOADS` 会被静默忽略 | 用 `env` 命令核对 UV_ 开头的变量 |

### 下载慢或卡死时怎么判断、怎么救

先区分"慢"和"死"：

```bash
ps -eo pid,etime,stat,pcpu,args | grep "uv pip" | grep -v grep
du -sh ~/.cache/uv          # 隔 10 秒看两次：有增长 = 在下载或解包
ss -tnp | grep uv           # 有 ESTAB 连接 = 还在收数据
```

- 缓存持续增长、有活动连接 → 正在跑，**不要按 Ctrl+C**；
- 连续 3–5 分钟无连接、缓存不涨、`site-packages` 为空 → 已卡死：
  ```bash
  kill -TERM <pid>; sleep 3; kill -9 <pid>
  rm -rf ~/.cache/uv/.tmp*    # 只删未完成的临时解包目录
  # 用上面的命令重跑；已下载的包会从缓存复用，不会从零开始
  ```
- **不要**删 `~/.cache/uv`，也**不要**加 `--no-cache`，那会把已经下好的几 GB 全部丢掉。

### 本次实测记录（RTX 3050 机器，2026-11-17）

| 镜像 | 实测速度 | vLLM 最新版本 | 结论 |
|---|---|---|---|
| 腾讯云 | 16 MB/s | 0.34.0 | **推荐** |
| 阿里云 | 22 MB/s | 0.33.0 | 速度最快，版本略滞后 |
| 清华 | 7 MB/s（uv 实连仅 0.25–0.5 MB/s） | 0.34.0 | 不推荐，TCP 丢包严重 |
| 华为云 | 未测 | 0.34.0 未同步 | 不作为首选 |

最终安装结果（可作对照）：vLLM 0.34.0、torch 2.14.0+cu130、Triton 3.8.0、transformers 5.22.2，`requirements.txt` 共 199 个包。

### 验证

```bash
python -c "import torch, vllm; \
print('vllm', vllm.__version__); \
print('torch', torch.__version__); \
print('cuda', torch.cuda.is_available()); \
print('capability', torch.cuda.get_device_capability())"
```

期望看到 `cuda True`、`capability (8, 6)`。

### 常见报错

| 现象 | 原因 | 处理 |
|---|---|---|
| 下载几十秒后报 timeout，整单回滚 | uv 默认 30 秒超时 + 原子安装 | 设 `UV_HTTP_TIMEOUT=1800`，换腾讯源 |
| 下载速度只有几百 KB/s | 镜像 TCP 路径差 / 并发把带宽切碎 | 换源（腾讯、阿里），降低 `UV_CONCURRENT_DOWNLOADS` |
| 进程长时间无输出、无网络、无写盘 | uv 内部卡死（本次实测出现过） | kill 后删除 `.tmp*` 重跑，缓存会复用 |
| 依赖解析失败、提示 Python 版本 | 用了系统 3.14 | 确认 `which python` 指向 `.venv/bin/python` |
| torch 装成 CPU 版 | 索引里 wheel 不匹配 | 指定 `--index-url https://download.pytorch.org/whl/cu128` 重装 torch |
| `libcuda.so` 找不到 | WSL GPU 直通异常 | 回到 Windows 执行 `wsl --update`，确认 `nvidia-smi` 正常 |

---

## 5. Step 3：下载 Qwen3-0.6B

### 为什么选 0.6B

- 权重约 1.2 GB（fp16），8 GB 卡上能留出足够 KV 空间；
- 后续 PD 双实例要同时加载两份模型，0.6B 是唯一稳妥选择；
- 模型结构与 7B 同源（GQA + RoPE + SwiGLU），结论可迁移。

### 操作

```bash
uv pip install modelscope --default-index https://mirrors.cloud.tencent.com/pypi/simple/
mkdir -p ~/models
modelscope download --model Qwen/Qwen3-0.6B --local_dir ~/models/Qwen3-0.6B
```

> 说明：`uv pip install` 走 PyPI 镜像（用腾讯源），而 `modelscope download` 走魔搭自己的 CDN，两者互不影响。模型下载支持断点续传，中断后重跑同一条命令即可。

### 检查点

```bash
ls -lh ~/models/Qwen3-0.6B
```

至少应包含：`config.json`、`model.safetensors`（或分片）、`tokenizer.json`、`tokenizer_config.json`、`generation_config.json`、`vocab.json`、`merges.txt`。

---

## 6. Step 4：离线冒烟测试

### 为什么先离线再起服务

离线 API 只有一层封装，报错信息最直接，能最快确认"模型能加载、显存够、CUDA 算子能跑"。先排掉环境问题，再进入 serving，能避免把框架问题和环境问题混在一起。

### 操作

在 `bench/` 下建 `smoke_offline.py`：

```python
from vllm import LLM, SamplingParams


def main():
    llm = LLM(
        model="$HOME/models/Qwen3-0.6B",
        dtype="float16",
        max_model_len=4096,
        gpu_memory_utilization=0.60,
        enforce_eager=True,
    )

    params = SamplingParams(temperature=0.0, max_tokens=64)
    outs = llm.generate(["用三句话解释什么是 KV Cache。"], params)
    print(outs[0].outputs[0].text)


if __name__ == "__main__":
    main()
```

> **`if __name__ == "__main__":` 不能省。** vLLM V1 用 `spawn` 启动 EngineCore 子进程，子进程会重新导入主模块；没有守卫就会无限递归启动，报 `An attempt has been made to start a new process before the current process has finished its bootstrapping phase`，外层最终显示为 `RuntimeError: Engine core initialization failed`。

```bash
source bench/env.sh
python bench/smoke_offline.py
```

### 环境问题：FlashInfer JIT 报 `curand.h: No such file or directory`

现象：EngineCore 启动时刷出一大段 nvcc 编译错误，最后是 `RuntimeError: Ninja build failed`，外层仍是 `Engine core initialization failed`。

原因：系统 `/usr/local/cuda/include` 缺少 cuRAND 头文件（CUDA toolkit 安装不完整），而 vLLM 调用 FlashInfer 采样算子时需要 JIT 编译 `#include <curand.h>`。venv 里的 `nvidia/cu13/include/` 自带这些头文件，可以拿来补齐。

修复 A（推荐，无需 sudo）：做一个头文件 shim，并让 `CUDA_HOME` 指向它。

```bash
mkdir -p ~/cuda-shim/include
for f in /usr/local/cuda/include/*; do ln -sfn "$f" ~/cuda-shim/include/; done
for f in ~/cuda-infer-lab/.venv/lib/python3.12/site-packages/nvidia/cu13/include/*; do ln -sfn "$f" ~/cuda-shim/include/; done
ln -sfn /usr/local/cuda/bin ~/cuda-shim/bin
ln -sfn /usr/local/cuda/lib64 ~/cuda-shim/lib64
ln -sfn /usr/local/cuda/nvvm ~/cuda-shim/nvvm

ls -l ~/cuda-shim/include/curand.h   # 确认链接存在
source bench/env.sh                  # 里面只做 export CUDA_HOME=~/cuda-shim
```

修复 B（有 sudo 时更直接）：把 venv 里的 cuRAND 头文件拷进系统 CUDA 目录。

```bash
sudo cp ~/cuda-infer-lab/.venv/lib/python3.12/site-packages/nvidia/cu13/include/curand*.h /usr/local/cuda/include/
```

修复 C（临时绕过）：`export VLLM_USE_FLASHINFER_SAMPLER=0`，改用原生采样。对本项目的 TTFT/ITL 指标影响很小，但会放弃 FlashInfer 的采样 kernel。

### 观察点（面试也有用）

- 启动日志里的 **GPU KV cache size**：vLLM 用剩余显存换算出多少 token 的 KV 容量；
- **Maximum concurrency**：在 `max_model_len=4096` 下能同时驻留多少请求；
- 首次运行会有 FlashInfer / Triton 的 JIT 编译，耗时明显长于第二次，这是正常的。

本次实测（3050 8GB、Qwen3-0.6B、`gpu_memory_utilization=0.60`、`enforce_eager=True`）：

| 指标 | JIT 缓存后 | 首次运行 | 说明 |
|---|---|---|---|
| 启动时可用显存 | 6.98 / 8.0 GiB | 同左 | 桌面占用约 1 GB |
| 权重 + 非 torch 显存 | 1.35–1.36 GiB | 同左 | 0.6B fp16 权重约 1.2 GiB |
| 峰值激活 | 0.24 GiB | 0.53 GiB | 首次要把 FlashInfer 采样模块 JIT 编译进显存 |
| KV cache | 3.2 GiB → 27,136 tokens | 2.92 GiB → 27,136 tokens | 27,136 × 112 KB ≈ 2.9 GiB，与 §1.2 公式吻合 |
| 4096 token/请求最大并发 | 6.62 | 6.62 | 决定后续压测的 batch 上限 |
| 引擎初始化耗时 | 15.5 s | 58.5 s | 首次含 FlashInfer JIT，缓存在 `~/.cache/flashinfer` |

> 三条 warning 的正确读法：
> - `Casting torch.bfloat16 to torch.float16`：模型权重是 bf16，脚本强制 fp16，属于预期行为；想消掉就改 `dtype="bfloat16"`（sm_86 支持），不影响后续实验。
> - `Enforce eager set, disabling torch.compile, CUDAGraphs...`：冒烟阶段用 `--enforce-eager` 是为了省显存、好排错；正式 baseline 要关掉，否则测到的不是 vLLM 的最优性能。
> - `Pinned host memory is not available on this platform`：WSL 下 UVA/pinned 支持受限，对 W3「锁页内存中转 KV」有直接影响，实施前必须先实测；不行就退化为 pageable + 显式拷贝，关键结论放到云端验证。

> 另外，输出以「和LM Cache的区别」开头不是 bug：`LLM.generate` 走的是补全接口，纯文本 prompt 会被模型当作续写开头，而不是问答。想要更自然的回答，用 `llm.chat()` 或加明确指令。

---

## 7. Step 5：起服务 + 第一次压测

### 启动服务

```bash
source bench/env.sh
vllm serve ~/models/Qwen3-0.6B \
  --served-model-name qwen3-0.6b \
  --dtype float16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.55 \
  --port 8000
```

参数解释：

| 参数 | 作用 | 为什么这么设 |
|---|---|---|
| `--gpu-memory-utilization 0.55` | 允许 vLLM 使用的显存比例 | 8 GB 有约 1 GB 被桌面占用，留余量防 OOM |
| `--max-model-len 4096` | 最大上下文 | 压测够用，且避免 KV 预留过大 |
| `--served-model-name` | 对外模型名 | 压测客户端用这个名字 |
| `--enforce-eager` | 关闭 CUDA graph | 调试阶段可加；正式 baseline 不加，否则测不到 vLLM 的最优性能 |

> 不加 `--enforce-eager` 时，vLLM 会做 torch.compile + CUDA Graph 捕获：首次 `init engine` 约 83 s（编译 13.6 s、捕获 6 s），之后命中 `~/.cache/vllm` 会快很多。实测 KV cache 2.53 GiB → 19,456 tokens，4096 token/请求时最大并发 4.75（比 eager 模式少，因为 CUDA Graph 占 0.42 GiB）。

### 第一次压测（内置工具）

```bash
cd ~/cuda-infer-lab
source bench/env.sh
export HF_HUB_OFFLINE=1        # 禁止客户端去 HuggingFace 拉 tokenizer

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

四个容易踩的参数：

| 参数 | 为什么必须加 |
|---|---|
| `--endpoint /v1/chat/completions` | 0.34 的 `--endpoint` 默认是 `/v1/completions`，`openai-chat` 后端会报 `URL must end with chat/completions` |
| `--tokenizer ~/models/Qwen3-0.6B` | `--model` 是服务名，bench 会拿它去找 tokenizer；本地没有就会联网下载，表现为**客户端卡住、服务端收不到请求** |
| `HF_HUB_OFFLINE=1` | 双保险，禁止任何联网 |
| `--temperature 0 --ignore-eos` | 贪心采样 + 固定输出 256 token，保证可复现、便于对比 ITL |

> 不同版本的 `vllm bench serve` 参数可能略有差异，先跑 `vllm bench serve --help=all` 确认；核心是：随机长度、固定请求速率、输出 p50/p99。

### 本次 baseline 实测（2026-11-17）

配置：3050 8GB、Qwen3-0.6B fp16、2 QPS、100 请求、输入 1024 / 输出 256、`temperature=0`、`ignore_eos`。

| 指标 | 数值 |
|---|---|
| 成功 / 失败 | 100 / 0 |
| 压测时长 | 54.0 s |
| 请求吞吐 | 1.85 req/s |
| 输出吞吐 | 474 tok/s（峰值 801） |
| 峰值并发 | 20 |
| TTFT mean / p50 / p99 | 166 / 129 / 774 ms |
| TPOT mean / p99 | 18.3 / 24.4 ms |
| ITL mean / p50 / p99 | 18.3 / 15.3 / 103.7 ms |

解读：TTFT p99 774 ms 主要来自排队（2 QPS 到达、峰值并发 20）；ITL p99 103.7 ms 而 p50 只有 15.3 ms，说明尾延迟抖动明显——这正是 §8 要用 chunked prefill 解决的问题。这组数据就是后续所有对比的 baseline。

> 停止服务时按 Ctrl+C，可能看到 `EngineDeadError: EngineCore encountered an issue` 和 `force killing remaining process`。这是关闭阶段的清理竞态，**不是运行错误**；判断服务健康看 `/health` 是否 200、请求是否正常返回。

### 你要记录的数字

- `Mean TTFT` / `P99 TTFT`
- `Mean TPOT`（或 ITL）/ `P99 ITL`
- `Request throughput (req/s)`、`Output token throughput (tok/s)`
- 服务端日志里的 KV cache 容量与最大并发

---

## 8. Step 6：chunked prefill 消融（W1 的核心实验）

### 实验假设

关闭/放大 chunk（即一个 step 吞下很长的 prefill）时，ITL p99 出现尖峰；把 chunk 压小后，尖峰被摊平，但 TTFT 会略微变差。

### 做法（修正版）

vLLM V1 默认开启 chunked prefill，切块上限由 `--max-num-batched-tokens` 控制。关键前提：**chunk 上限必须小于 prompt 长度**，否则根本不会切块（16384 / 4096 / 2048 在 2048 token 的 prompt 上完全等价，这一轮踩过，见文末）。

负载设计：

- 输入固定 3072 token（`--random-range-ratio 0.0`）、输出 128 token；
- 为什么不是 4096：4096 + 128 会超过 `max_model_len=4096`；
- 50 请求、0.7 QPS：3072 的 prefill 在 3050 上约 0.3 s，2 QPS 会把 KV 打满并产生 400（详见 `reports/W1/attempt1-overload`）。

四组配置（脚本会自动启停服务）：

```bash
source bench/env.sh
python bench/sweep_chunked.py \
  --input-len 3072 --range-ratio 0.0 --output-len 128 \
  --num-prompts 50 --request-rate 0.7 \
  --metric-percentiles 50,99,99.9 --tag chunked-v3
```

> **指标陷阱：必须看 p99.9，不能只看 p99。** 每个请求输出 128 token，未切块时只有 1 个 ITL 样本受尖峰影响（1/128 ≈ 0.78%），低于 p99 的 1% 阈值；p99 会完全漏掉这个尖峰，甚至给出「不切块更好」的错误结论。尖峰样本占比 ≈ 每请求 chunk 数 / 输出 token 数，只有超过 1% 才会被 p99 看到。

### 本次实测（2026-11-23）

| chunk | 成功 | 请求吞吐 (req/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | ITL **p99.9** (ms) |
|---|---|---|---|---|---|---|---|
| 16384 | 50 | 0.68 | 299 | 1126 | 10.9 | 17.0 | **279.4** |
| 4096 | 50 | 0.68 | 298 | 1013 | 10.8 | 17.3 | **282.3** |
| 2048 | 50 | 0.68 | 309 | 979 | 10.8 | 126.3 | **172.5** |
| 512 | 50 | 0.68 | 369 | 1084 | 10.9 | 62.1 | **70.0** |

![chunked prefill tradeoff](../reports/W1/chunked-v3.png)

### 怎么读结果

- **16384 与 4096 完全等价**：输入只有 3072，两者都没触发切块，p99.9 都在 280 ms 左右，等于一个 3072-token prefill step 的执行时间。
- **2048**：3072 被切成 2048 + 1024 两步，p99.9 降到 172 ms。
- **512**：切成 6×512，p99.9 降到 70 ms，降幅 75%。
- **代价**：TTFT p50 从 299 → 369 ms（prefill 碎片化、调度次数变多）；吞吐不变（0.68 req/s）。
- **p99 为什么反着来**：见上面的「指标陷阱」——未切块的尖峰占比 0.78% 低于 1%，p99 看不到；2048 每请求 2 个尖峰（1.56%）反而被 p99 抓到，所以 p99 在 2048 最高。这不是 chunk 变差，是指标选错了。

### 结论（可直接口述）

> 在 RTX 3050 + Qwen3-0.6B 上，把 `max_num_batched_tokens` 从 16384 降到 512，ITL p99.9 从 279 ms 降到 70 ms（-75%），TTFT p50 从 299 ms 升到 369 ms（+23%），吞吐不变。原因是长 prefill 在单个 step 内独占计算资源，切块后单 step 时间从约 280 ms 压到约 70 ms。若 SLO 是 ITL p99.9 ≤ 100 ms，只有 512 达标；若还要求 TTFT p50 ≤ 350 ms，则需要在 2048 和 512 之间折中。

### 本轮踩过的三个坑（比结果更重要）

1. **负载过载**：3072 输入 + 2 QPS → KV 使用率 91%、Waiting 11、24 条 400；8 GB 卡上长 prompt 必须降 QPS（`attempt1-overload`）。
2. **chunk ≥ prompt 长度 = 没切块**：2048 输入下比较 16384/4096/2048，三组完全等价，只剩噪声（`attempt2-short-prompts`）。
3. **p99 看不见尖峰**：只报 p99 会得出「不切块更好」的错误结论，必须看 p99.9 或 max（`attempt3-p99-blind`）。

完整记录：`reports/W1/chunked-prefill-20261123.md`。

### 结论模板（换配置时用）

> 在 <硬件> + <模型> 上，`max_num_batched_tokens` 从 __ 降到 __，ITL p99.9 从 __ ms 降到 __ ms，TTFT p50 从 __ ms 变为 __ ms，吞吐 __。原因是单 step prefill 时间从 __ ms 降到 __ ms；代价是 prefill 碎片化导致 TTFT 变差。

---

## 9. 数据记录规范

每个实验一个目录，保证三个月后还能复现：

```text
reports/W1/
└── 20261114-chunk-512/
    ├── cmd.sh          # 完整启动 + 压测命令
    ├── meta.json       # 版本、GPU、驱动、模型、日期
    ├── result.json     # 压测原始输出
    └── notes.md        # 观察与结论（含异常）
```

`meta.json` 至少包含：

```json
{
  "date": "2026-11-14",
  "gpu": "RTX 3050 8GB",
  "driver": "595.97",
  "vllm": "记录 requirements.txt 中的版本",
  "torch": "同上",
  "model": "Qwen3-0.6B",
  "dtype": "float16",
  "config": {"max_num_batched_tokens": 512}
}
```

---

## 10. W1 验收清单

- [x] `.venv` 可用，`requirements.txt` 已锁定 vLLM/torch 版本
- [x] `smoke_offline.py` 能输出合理文本
- [x] 服务能起，日志能读到 KV cache 容量与最大并发
- [x] 4 组 `max_num_batched_tokens` 的压测数据（含 p50/p99/p99.9）
- [x] 一张 ITL p99.9 / TTFT p50 对比图（`reports/W1/chunked-v3.png`）
- [x] 一段能口述的结论（收益 + 代价 + 原因）

---

## 11. 常见坑速查

| 坑 | 表现 | 处理 |
|---|---|---|
| WDDM 下计时抖动 | 同配置两次结果差 10%+ | 预热 5 分钟、每组跑 3 次取中位数 |
| 显存碎片/OOM | 起服务时报 KV cache 不足 | 降 `gpu_memory_utilization`、降 `max_model_len` |
| CUDA graph 捕获失败 | 启动阶段报错 | 先加 `--enforce-eager` |
| 报 `Engine core initialization failed` | 脚本缺少 `if __name__ == "__main__":`，V1 用 spawn 起子进程 | 加主模块守卫（见 §6） |
| nvcc 报 `curand.h: No such file or directory` | CUDA toolkit 缺 cuRAND 头，FlashInfer 采样 JIT | 建 `~/cuda-shim` 并设 `CUDA_HOME`（见 §6），或 `VLLM_USE_FLASHINFER_SAMPLER=0` |
| `vllm bench serve` 卡住、服务端收不到请求 | 客户端用 `--model` 名去 HuggingFace 找 tokenizer | 加 `--tokenizer ~/models/Qwen3-0.6B` 和 `HF_HUB_OFFLINE=1` |
| 报 `URL must end with chat/completions` | 0.34 的 `--endpoint` 默认是 `/v1/completions` | 加 `--endpoint /v1/chat/completions` |
| Ctrl+C 后出现 `EngineDeadError` | 关闭阶段的清理竞态 | 正常现象，不影响运行期 |
| 改了 chunk 但指标没变化 | chunk 上限 ≥ prompt 长度，根本没切块 | 保证 chunk < 输入长度（见 §8） |
| ITL p99 反直觉、看不到尖峰 | 尖峰样本占比 < 1%，p99 漏掉 | 看 p99.9 / max，或增加输出长度（见 §8） |
| uv 下载超时回滚 | 装到一半报 timeout，venv 仍为空 | 见 §4：设 `UV_HTTP_TIMEOUT=1800`、换腾讯源、重跑复用缓存 |
| uv 卡死 | 无网络、无写盘超过 5 分钟，`site-packages` 为空 | kill 后删 `~/.cache/uv/.tmp*` 重跑 |
| 模型下载中断 | 文件缺失 | `modelscope download` 支持断点续传，重跑即可 |
| 压测脚本版本不匹配 | 参数报错 | 以 `--help` 为准，或自己写 client |
| WSL 内存不足 | 系统卡死 | 在 `C:\Users\<你>\.wslconfig` 里限制 memory 并重启 WSL |

---

## 12. 面试问答（本阶段必须能答）

**Q1：为什么要先建立 baseline？**
任何优化结论都是相对量。baseline 固定了模型、负载、硬件和统计口径，后续每个改动才能做单变量归因。被问"你怎么证明提升来自这个优化"时，答案就是"同卡、同负载、同口径的对照实验 + 多次重复取中位数"。

**Q2：TTFT 和 TPOT 分别由什么决定？**
TTFT = 排队时间 + prefill 计算 + 首 token 采样，受 prompt 长度和同批其他请求影响；TPOT 是每步 decode 的时间，主要由权重读取和 KV 读取的显存带宽决定，因为 decode 的算术强度很低。

**Q3：为什么说 prefill 是 compute-bound、decode 是 memory-bound？**
prefill 一次处理 L 个 token，GEMM 的 M 维很大，算术强度高，瓶颈在算力；decode 每个序列每步只处理 1 个 token，退化成 GEMV，算术强度接近 1 FLOP/Byte，远低于 roofline 拐点，瓶颈在 HBM 带宽。

**Q4：长 prompt 为什么会阻塞 decode？chunked prefill 怎么缓解？**
长 prefill 在单个调度 step 内独占计算资源，同批 decode 只能等待，ITL 出现与 prefill 长度相关的尖峰。chunked prefill 把 prefill 切成固定大小，与 decode 混批，把每个 step 的计算时间约束在预算内，从而摊平 ITL。

**Q5：chunk size 怎么选？代价是什么？**
太小会让 prefill 过度碎片化、TTFT 变长、调度开销占比升高；太大会重新出现 ITL 尖峰。经验做法是让单个 chunk 的执行时间显著小于 ITL 的 SLO 预算，然后按实测扫描确认。本质是 TTFT 与 ITL 的权衡。观测时用 p99.9 或 max，p99 可能因为尖峰样本占比不足 1% 而完全看不到（见 §8）。

**Q6：goodput 和 throughput 的区别？**
throughput 统计所有完成的请求；goodput 只统计满足 SLO（如 TTFT ≤ 1 s、ITL p99 ≤ 50 ms）的请求。高吞吐但尾延迟爆炸的配置 goodput 反而低，所以 goodput 更接近真实服务能力。

**Q7：PagedAttention 解决什么问题？**
它把 KV cache 切成固定大小的 block，用 block table 映射到非连续显存，消除"按最大长度预分配"造成的内部碎片，并支持 block 级共享（前缀复用、写时复制），从而在同样显存下支撑更大的 batch。

**Q8：continuous batching 和 static batching 的区别？**
static batching 要等一整批请求全部结束才能换批，短请求被长请求拖住；continuous batching 在每次迭代（每个 decode step）都可以插入新请求、移除已完成请求，GPU 利用率和尾延迟都更好。

**Q9：prefix caching 的命中条件是什么？收益在哪？**
以 block 为单位对前缀 token 做哈希，只有完全一致且按 block 对齐的前缀才能复用 KV。收益是省掉重复 prefill 的计算和对应 KV 显存，对共享 system prompt 的场景最明显；它不改变 decode 的每步耗时。

**Q10：为什么 FP8 KV cache 在 3050 上不可用？**
vLLM 的 FP8 KV 依赖 sm_89+（Ada）的硬件转换/存储能力，3050 是 sm_86。软件模拟需要额外的转换 kernel，vLLM 未提供。可行替代是 INT8 KV + per-head scale，但要自己写 attention kernel。

**Q11：8 GB 显存能放多长上下文、多少并发？**
先算 KV：112 KB/token（Qwen3-0.6B，fp16）。权重约 1.2 GB，扣掉 CUDA context 和 activation 后，剩余显存除以 112 KB 就是总 token 容量。例如剩 4 GB ≈ 3.6 万 token，单请求 4096 则最多约 8 个并发。

**Q12：为什么实验要固定种子、预热、重复多次？**
消除 GPU 频率/温度爬升、CUDA graph 首次捕获、Triton JIT 编译、操作系统调度等一次性开销；用多次运行的中位数抵抗离群值；报告 p50/p99 而不是均值。

**Q13：vLLM 日志里的 "GPU KV cache size" 和 "Maximum concurrency" 有什么用？**
前者是 KV 显存换算出的 token 容量，后者是给定 `max_model_len` 下可同时驻留的请求数。它们决定了 batch 上限，是解释吞吐/延迟曲线形状的关键参数。

**Q14：你这套实验的局限是什么？**
单卡无法验证真正的跨卡 PD 分离和网络传输；没有 RDMA/NIXL；模型只有 0.6B；FP8 不可用；WDDM 下计时噪声偏大。因此本地结论只做同卡相对比较，多卡结论在云端 4×4090 上补充验证。

**Q15：为什么用固定 request-rate / 泊松到达，而不是一次性打满？**
一次性打满测的是饱和吞吐；固定到达率模拟真实请求流，能观察排队、抢占和尾延迟随负载变化的拐点，也更贴近 SLO/goodput 的评估方式。

**Q16：vLLM V1 的进程架构大致是怎样的？**
每个实例分三层：Processor 负责输入处理（tokenize、多模态），EngineCore 负责调度、KV 管理和模型执行，OutputProcessor 负责反 tokenize 与流式输出。PD 分离通过 KV connector 在实例之间搬运 KV block。

---

## 13. 60 秒自述模板（面试用）

> 我在单卡 RTX 3050 8 GB 上做 PD 分离推理实验。第一步先建立可复现的 baseline：固定 Qwen3-0.6B、fp16、混合长度负载和统一口径，用 vLLM 的内置压测拿到 TTFT、ITL p99 和 goodput。观测到长 prompt 会让 ITL p99 从 __ ms 涨到 __ ms，原因是长 prefill 在单个 step 内独占计算资源；随后用 `max_num_batched_tokens` 控制 chunk 大小做消融，压到 512 时 p99 回到 __ ms，代价是 TTFT 增加 __ ms。这一步把"问题—原因—验证"闭环跑通了，后面才在这个 baseline 上做 self-built connector 和 PD 引擎。

---

## 14. 下一步

完成本清单后进入 W2：在同一张卡上起 P/D 两个 vLLM 实例，用官方 `ExampleConnector` 打通 KV 交接。届时会新增一份 `TUTORIAL 02`。
