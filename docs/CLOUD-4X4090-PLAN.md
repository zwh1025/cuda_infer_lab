# W8 云端执行方案：4×RTX 4090 多卡 PD 验证

> 目标：把本地单卡（3050 8GB / Qwen3-0.6B）的 PD 结论搬到 4×4090（24GB / Qwen2.5-7B），
> 用官方 `NixlConnector` 做多卡 KV 中转，产出可写进报告和简历的多卡数据。
> 时间：1–2 天（含环境）；预算：约 ¥100–300（按 10–20 小时计）。
>
> **如果暂时只有 2 张 4090**：先按 [CLOUD-2X4090-PLAN.md](CLOUD-2X4090-PLAN.md)
> 跑 1P1D；本方案保留给后续 4 卡资源。`cloud/` 脚本同时支持 2/4 卡。

---

## 0. 为什么是 4 张而不是 2 张

- **2 张**只能做 1P+1D，配比维度被锁死，无法验证"P:D 配比影响 goodput"；
- **4 张**可以做 2P+2D，并通过重新分配 GPU 得到 1P+3D、3P+1D 三组配比；
- 每张 4090 24GB 放得下 Qwen2.5-7B（bf16 权重约 15GB），每个实例 TP=1，
  部署简单，实验变量可控；
- 跨卡 KV 走 host staging/PCIe（4090 无 NVLink），正好验证"无 P2P 时中转成本"
  这个本地项目最关心的点。

不推荐 4 卡跑 14B + TP=2：虽然显存够，但 4 张卡只能组成 2 个实例，配比维度又没了。

---

## 1. 推荐拓扑

```text
GPU0: P0 (:8100, side-channel 5601)
GPU1: P1 (:8101, side-channel 5602)
GPU2: D0 (:8200, side-channel 5603)
GPU3: D1 (:8201, side-channel 5604)

client/proxy ──> 选一个 P → 拿 t0 + kv_transfer_params
             └──> 选一个 D → 带 prompt+t0 与 kv_transfer_params 继续 decode
```

- 每个实例 `--tensor-parallel-size 1`；
- 每个实例独占一张卡，`--gpu-memory-utilization 0.85`（先留余量，稳定后再调）；
- `--max-model-len 8192`（7B 的 KV：约 56 KB/token，8k ≈ 450MB/请求）；
- 模型：`Qwen/Qwen2.5-7B-Instruct`，bf16；
- P/D 都用 `--tokens-only`，通过 `/inference/v1/generate` 做 token 级交接；
- P 用 `kv_role=kv_producer`，D 用 `kv_role=kv_consumer`，connector 用
  `NixlConnector`。

---

## 2. 租机器前的检查清单

在本地先确认：

- [ ] 本地脚本已参数化：模型路径、P/D 端口、side-channel 端口、base URL 可配；
- [ ] 有一份能在本地跑通的 baseline/正确性脚本（可复用 `vllm-lab/pd_common.py`）；
- [ ] 想清楚要跑的实验矩阵（见 §7），只跑最终配置；
- [ ] 准备数据落盘方案（实验 JSON、日志、nvidia-smi 采样）。

选机器时确认：

| 项 | 要求 |
|---|---|
| GPU | 4×RTX 4090 24GB，同一台机器 |
| 驱动 / CUDA | 驱动 ≥ 550，CUDA 12.4+（与 vLLM wheel 匹配） |
| 内存 | ≥ 128GB（4 个实例 + 模型加载） |
| 磁盘 | ≥ 200GB（模型约 15GB + 缓存） |
| 系统 | Ubuntu 22.04/24.04 |
| 网络 | 能访问 PyPI/HuggingFace/ModelScope（或提前传模型） |
| 计费 | 按小时，支持随时关机 |

常见平台：AutoDL、Vast.ai、RunPod、阿里云/腾讯云 GPU 实例。
4×4090 大约 ¥10–15/小时（国内）或 $1.5–3/小时（海外）。

---

## 3. Step 1：环境

```bash
# 1) 基础检查
nvidia-smi
nvidia-smi topo -m          # 看 GPU 间拓扑；4090 一般显示 PCIe，无 NVLink
nvcc --version || echo "no nvcc (vLLM wheel 自带 CUDA runtime 也可以)"

# 2) Python 环境（建议 uv）
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv venv --python 3.12 .venv
source .venv/bin/activate
export UV_HTTP_TIMEOUT=1800 UV_HTTP_RETRIES=10 UV_CONCURRENT_DOWNLOADS=8

# 3) 安装与本地一致的 vLLM 版本（避免 connector 接口差异）
uv pip install vllm==0.34.0 --default-index https://mirrors.cloud.tencent.com/pypi/simple/
# 4) NIXL（vLLM 0.34 不自带；按官方文档确认包名，常见 nixl / nixl-cu12）
uv pip install nixl
# 若 wheel 与 CUDA 不匹配，按 vLLM 0.34 文档换 nixl-cu12 或从源码装
python -c "import nixl; print('nixl ok')"

# 5) 模型（二选一）
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir ~/models/Qwen2.5-7B-Instruct
# 或 modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir ~/models/Qwen2.5-7B-Instruct
```

检查点：

- `python -c "import vllm; print(vllm.__version__)"` 输出 0.34.0；
- `python -c "import nixl"` 成功；
- 模型目录有 `config.json`、`*.safetensors`、tokenizer 文件；
- 单卡起一次服务：

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve ~/models/Qwen2.5-7B-Instruct \
  --served-model-name qwen2.5-7b --dtype bfloat16 \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --port 8000
curl -s localhost:8000/health
```

---

## 4. Step 2：单实例 baseline

先在不分离的情况下跑一组数，作为后续 PD 的对照：

```bash
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
  --base-url http://localhost:8000 --model qwen2.5-7b \
  --tokenizer ~/models/Qwen2.5-7B-Instruct \
  --dataset-name random --random-input-len 1024 --random-output-len 256 \
  --num-prompts 100 --request-rate 2 --temperature 0 --ignore-eos \
  --percentile-metrics ttft,tpot,itl --metric-percentiles 50,99,99.9 \
  --save-result --result-dir ~/reports/cloud-baseline
```

记录：TTFT p50/p99、ITL p50/p99/p99.9、吞吐、峰值并发。
这组数据是后面所有 PD 结论的"同卡同负载"基线。

---

## 5. Step 3：启动 2P+2D（NixlConnector）

> 可直接运行的脚本已放在 `cloud/`：`launch_pd.sh`、`stop_pd.sh`、
> `launch_baseline.sh`、`pd_client.py`、`run_experiment.sh`。
> 用法见 `cloud/README.md`；下面是原理与命令说明。

### 5.1 启动脚本 `launch_pd.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
MODEL=${MODEL:-$HOME/models/Qwen2.5-7B-Instruct}
NAME=${NAME:-qwen2.5-7b}
UTIL=${UTIL:-0.85}
MAX_LEN=${MAX_LEN:-8192}
EAGER=${EAGER:-1}

launch() {  # $1=gpu $2=port $3=role $4=side_port $5=log
  local eager_flag=""
  [[ "$EAGER" == "1" ]] && eager_flag="--enforce-eager"
  CUDA_VISIBLE_DEVICES=$1 \
  VLLM_NIXL_SIDE_CHANNEL_HOST=${NIXL_HOST:-127.0.0.1} \
  VLLM_NIXL_SIDE_CHANNEL_PORT=$4 \
  nohup vllm serve "$MODEL" --served-model-name "$NAME" \
    --dtype bfloat16 --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$UTIL" --tokens-only $eager_flag \
    --port "$2" \
    --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$3\"}" \
    > "$5" 2>&1 &
  echo "launched gpu=$1 port=$2 role=$3 side=$4 pid=$!"
}

launch 0 8100 kv_producer 5601 /tmp/p0.log
launch 1 8101 kv_producer 5602 /tmp/p1.log
launch 2 8200 kv_consumer 5603 /tmp/d0.log
launch 3 8201 kv_consumer 5604 /tmp/d1.log
```

等待健康：

```bash
for p in 8100 8101 8200 8201; do
  until curl -sf localhost:$p/health >/dev/null; do sleep 2; done
  echo "port $p healthy"
done
```

检查点：

- 4 个端口都 200；
- 每个日志里能看到 `NixlConnector` 初始化、side-channel 端口；
- `nvidia-smi` 显示 4 张卡各有一个进程。

### 5.2 常见启动问题

| 现象 | 原因 | 处理 |
|---|---|---|
| NIXL 初始化失败 | nixl/UCX 版本或库路径 | 先 `python -c "import nixl"`；按 vLLM 版本文档装 nixl-cu12 |
| side-channel 端口冲突 | 4 个实例用了同一个端口 | 每个实例唯一 |
| OOM | 7B + KV + CUDA graph | 降 `--gpu-memory-utilization` 或 `--enforce-eager` |
| KV cache 不足 | max-model-len 太大 | 降到 8192 或降并发 |
| 4090 P2P 不可用 | 消费卡限制 | 让 UCX 走 host staging/tcp，记录路径与带宽 |

---

## 6. Step 4：客户端 / 代理

请求流与 W2/W3 相同，只是 P/D 各有多个实例：

1. 选一个 P（round-robin 或按在飞请求数）；
2. 发 prompt（`max_tokens=1`，`temperature=0`，`ignore_eos=true`，
   `kv_transfer_params={"do_remote_decode": true}`）；
3. 拿 `t0` 与 P 返回的 `kv_transfer_params`；
4. 选一个 D，发 `prompt + [t0]`（`max_tokens-1`，
   `kv_transfer_params={**p_params, "do_remote_prefill": true}`）；
5. 记录 TTFT（提交 → P 返回）和 ITL（D 的逐 token 时间）。

建议直接用 token API 的流式模式拿 ITL：

```python
payload = {
    "model": "qwen2.5-7b",
    "token_ids": prompt_ids + [t0],
    "sampling_params": {"max_tokens": max_tokens - 1, "temperature": 0,
                        "ignore_eos": True, "detokenize": False},
    "kv_transfer_params": {**p_params, "do_remote_prefill": True},
    "stream": True,
}
# POST /inference/v1/generate，逐条 SSE data 解析 choices[0].token_ids，
# 用 time.perf_counter() 记录每个 chunk 的时间
```

第一版可以固定 P0→D0、P1→D1，确认正确后再做任意配对（NIXL 的
`kv_transfer_params` 里带了对端 agent 信息，理论上任意 D 都能拉任意 P 的 KV）。

> NIXL 默认是 pull 模式（D 主动从 P 拉）。如果 P/D 之间的 side-channel 发现失败，
> 可在 `kv_connector_extra_config` 里设置 `"transfer_mode": "push"` 再试；
> push 模式需要 P 能访问 D 的 side-channel 地址。

---

## 7. Step 5：实验矩阵

每个配置都要先 warmup（10–20 个请求），再正式统计 ≥ 100 个请求，
重复 3 次取中位数；固定模型、dtype、`max_model_len`、负载和 SLO。

### 7.1 正确性

- 单实例 greedy vs PD greedy：prompt 32 / 128 / 1024 / 4096；
- 含非 block 对齐长度（如 1000、4095）；
- 逐 token 完全一致才算通过。

### 7.2 P:D 配比

通过重新分配 GPU 角色实现：

| 配比 | GPU0 | GPU1 | GPU2 | GPU3 |
|---|---|---|---|---|
| 2P:2D | P | P | D | D |
| 1P:3D | P | D | D | D |
| 3P:1D | P | P | P | D |

固定负载（如输入 1024、输出 256、QPS 2/4、并发 1/4/8/16），比较：
TTFT p50/p99、ITL p50/p99/p99.9、goodput@SLO、KV 中转占比。

### 7.3 chunked prefill

P 的 `--max-num-batched-tokens`：2048 / 4096 / 8192（或 512/1024 做更细的扫描）。
观察 TTFT 与 ITL 的权衡；注意与本地 W1 的结论对照。

### 7.4 前缀缓存

构造共享长前缀的负载（同 system prompt），开/关 prefix caching，
比较 TTFT、P 侧显存、goodput；如果时间允许，观察 D 侧复用是否生效
（日志/传输量）。

### 7.5 并发/QPS 扫描

QPS 0.5 / 1 / 2 / 4，或固定并发 1/4/8/16；记录 SLO 违约率与 goodput 拐点。

---

## 8. Step 6：数据与报告

每个配置落盘：

```text
reports/W8/<config>/
├── cmd.sh          # 完整启动/压测命令
├── meta.json       # GPU/驱动/vLLM/NIXL/模型/日期
├── result.json     # 原始结果
└── notes.md        # 观察、异常、结论
```

需要产出的表/图：

1. 单实例 baseline vs 2P2D 的 TTFT/ITL 对比；
2. goodput 随 P:D 配比变化；
3. KV 中转开销分解（D2H / 网络 / H2D / 排队），以及 4090 无 NVLink 下的路径说明；
4. chunk 大小对 TTFT/ITL 的影响；
5. 与本地 3050/0.6B 的定性对照表。

报告里必须写清：4090 无 NVLink，KV 经 host staging/PCIe；这会影响中转占比，
也是与本地 3050 结论差异的主要来源之一。

---

## 9. 预算与时间

| 项 | 估算 |
|---|---|
| 机器 | 4×4090，¥10–15/小时 |
| 环境 + 调试 | 3–5 小时 |
| 正确性 + 配比 + chunk + 前缀 + QPS | 6–10 小时 |
| 复跑/补数据 | 2–4 小时 |
| 合计 | 10–20 小时，约 ¥100–300 |

省钱原则：

- 本地先把脚本、模型路径、SLO、负载全部参数化并 dry-run；
- 云端只跑最终配置，不边写代码边跑；
- 先 `--enforce-eager` 保证稳定，确认后再关掉跑性能；
- 数据落盘后立即关机；不要开着实例写报告。

---

## 10. 风险与回退

| 风险 | 影响 | 回退 |
|---|---|---|
| NIXL 装不上/初始化失败 | 阻塞多卡 | 先用 `ExampleConnector` + 共享磁盘跑通 4 卡数据（慢但能出结论） |
| 4090 无 P2P，UCX 回退异常 | 传输慢/报错 | 显式 `UCX_TLS=tcp` 或 host staging；记录实际路径与带宽 |
| vLLM 版本与 NIXL 不匹配 | connector 报错 | 严格锁 0.34.0，按该版本文档装 nixl |
| 7B OOM / KV 不足 | 起不来 | 降 util、max-model-len、并发 |
| 模型下载慢 | 时间成本 | 用 ModelScope/HF 镜像，或提前传模型 |
| 端口/side-channel 冲突 | 实例起不来 | 每实例唯一端口，启动前 `ss -ltn` 检查 |
| 计时噪声 | 结论不稳 | 固定负载、warmup、重复 3 次取中位数 |

---

## 11. 交付物与简历写法

云端完成后补：

- `reports/W8/`：数据、图表、报告；
- README/总览里的 W8 状态与链接；
- 简历 bullet（数字待填）：

> 在 4×RTX 4090 上用 vLLM + NixlConnector 完成多卡 PD 分离验证：
> 2P+2D / 1P+3D / 3P+1D 三组配比，Qwen2.5-7B，TTFT p99 __ ms、
> ITL p99 __ ms、goodput@SLO __ req/s；量化 4090 无 NVLink 下 KV 经
> host staging 的中转开销占比 __%，并与本地单卡 0.6B 的定性结论对照。

**注意**：只有真正跑完才填数字；没跑之前不要在简历里写"4×4090 验证"。

---

## 12. 一页纸执行顺序

1. 本地参数化脚本、确定实验矩阵；
2. 租 4×4090，`nvidia-smi topo -m` 确认拓扑；
3. 装 vLLM 0.34 + nixl + Qwen2.5-7B；
4. 单实例 baseline；
5. 启动 2P+2D，健康检查；
6. 代理打通，先跑正确性（32/128/1024/4096）；
7. 跑 2P:2D → 1P:3D → 3P:1D；
8. 跑 chunk 扫描、前缀缓存、QPS 扫描；
9. 数据落盘、关机；
10. 写报告、更新简历。
