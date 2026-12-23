# cloud/：2/4×4090 PD 实验脚本

把本目录整体拷到云服务器，按下面顺序即可跑通。脚本支持 **2 卡 1P1D** 和
**4 卡 2P2D/1P3D/3P1D**；按 **vLLM 0.34.0 + NixlConnector +
Qwen2.5-7B-Instruct** 编写。如果云端版本不同，先跑 `check_env.sh` 和单实例，
再调整参数。

> 从零安装/跑通（2 卡）：[`../docs/CLOUD-2X4090-RUNBOOK.md`](../docs/CLOUD-2X4090-RUNBOOK.md)。

## 文件

| 文件 | 作用 |
|---|---|
| `env.sh` | 模型、端口、side-channel、SLO 等公共变量 |
| `check_env.sh` | GPU/拓扑/vLLM/NIXL/模型/端口/磁盘自检 |
| `launch_pd.sh` | 启动 P/D（2 卡→1P1D；4 卡→2P2D/1P3D/3P1D） |
| `stop_pd.sh` | 停止 PD 和 baseline |
| `launch_baseline.sh` | 启动单实例 baseline（无 connector） |
| `pd_client.py` | baseline 参考、单请求、正确性、并发压测 |
| `run_experiment.sh` | 一键：baseline 参考 → PD → 正确性 → 压测 |

## 0. 前置条件

- 2×RTX 4090 24GB（1P1D）或 4×RTX 4090 24GB（2P2D/1P3D/3P1D），同一台机器；
- 驱动/CUDA 与 vLLM wheel 匹配；
- Python 环境里有 `vllm==0.34.0`、`nixl`、`requests`、`transformers`；
- Qwen2.5-7B-Instruct 已下载到本地目录。

> 脚本默认用 `python` 作为解释器（`env.sh` 里的 `PYTHON`）。如果没激活 venv，
> 先 `source /path/to/venv/bin/activate`，或 `export PYTHON=/path/to/venv/bin/python`。

```bash
cd cloud
chmod +x *.sh                    # 用 scp/打包传输后可能丢执行位
source env.sh                     # 或先 export MODEL_PATH=...
./check_env.sh
```

如果 `check_env.sh` 报 NIXL import 失败，按 vLLM 0.34 文档安装 nixl
（常见 `pip install nixl`，CUDA wheel 不匹配时用 `nixl-cu12` 或源码）。

## 1. 一键跑通

```bash
cd cloud
source env.sh
export MODEL_PATH=/data/Qwen2.5-7B-Instruct   # 按实际路径
./check_env.sh

# 2 卡 1P1D（先跑这个）
./run_experiment.sh --p-gpus 0 --d-gpus 1 \
  --tag 1p1d-eager --qps 2 --num-requests 100

# 2P2D，先 eager 保证稳定
./run_experiment.sh --p-gpus 0,1 --d-gpus 2,3 \
  --tag 2p2d-eager --qps 2 --num-requests 100

# 稳定后关 eager 跑性能
./run_experiment.sh --p-gpus 0,1 --d-gpus 2,3 \
  --tag 2p2d-perf --qps 2 --num-requests 100 --reuse-ref --no-eager
```

它会：

1. 停掉残留实例；
2. 启动 baseline（GPU 0），生成 32/128/1024/4096 prompt 的参考 token；
3. 停 baseline，启动 PD；
4. 校验 PD 输出与参考逐 token 一致；
5. 跑泊松到达压测，落盘 `reports/<tag>.json/.md`；
6. 默认停止 PD（`--keep` 保留）。

## 2. 配比实验

```bash
# 2P2D
./run_experiment.sh --p-gpus 0,1 --d-gpus 2,3 --tag 2p2d --reuse-ref

# 1P3D
./run_experiment.sh --p-gpus 0 --d-gpus 1,2,3 --tag 1p3d --reuse-ref

# 3P1D
./run_experiment.sh --p-gpus 0,1,2 --d-gpus 3 --tag 3p1d --reuse-ref
```

`--reuse-ref` 复用第一次生成的 `reports/ref-64.json`；如果改了模型或
`--correct-tokens`，去掉它重新生成。

> **2 卡限制**：2 卡只能 1P1D，P:D 配比维度被锁死。2P2D/1P3D/3P1D 需要 4 卡；
> 2 卡阶段先把“隔离 prefill/decode + KV 中转 + 负载曲线”跑稳。

## 3. 手动流程

```bash
source env.sh

# 3.1 baseline + 参考
./launch_baseline.sh --gpu 0
python pd_client.py --model "$MODEL_NAME" --tokenizer "$TOKENIZER_PATH" \
  baseline --url http://127.0.0.1:8000 \
  --prompt-lens 32,128,1024,4096 --max-tokens 64 \
  --out reports/ref-64.json

# 单实例性能基线（同 workload，便于和 PD 对照）
python pd_client.py bench --baseline-url http://127.0.0.1:8000 \
  --tag baseline-qps2 --qps 2 --num-requests 100 \
  --input-min 128 --input-max 4096 --output-min 128 --output-max 512 \
  --max-inflight 16 --out reports/baseline-qps2.json

./stop_pd.sh

# 3.2 启动 PD
# 2 卡：
./launch_pd.sh --p-gpus 0 --d-gpus 1
# 4 卡：
# ./launch_pd.sh --p-gpus 0,1 --d-gpus 2,3
# 或：./launch_pd.sh --p-gpus 0 --d-gpus 1,2,3
# 或：./launch_pd.sh --p-gpus 0,1,2 --d-gpus 3

# 3.3 单个请求
python pd_client.py single \
  --p-url http://127.0.0.1:8100 --d-url http://127.0.0.1:8200 \
  --prompt-len 1024 --max-tokens 32

# 3.4 正确性（2 卡）
python pd_client.py correctness --reference reports/ref-64.json \
  --p-urls http://127.0.0.1:8100 \
  --d-urls http://127.0.0.1:8200 \
  --out reports/1p1d-correctness.json

# 3.5 压测（2 卡）
python pd_client.py bench --tag 1p1d --qps 2 --num-requests 100 \
  --p-urls http://127.0.0.1:8100 \
  --d-urls http://127.0.0.1:8200 \
  --input-min 128 --input-max 4096 --output-min 128 --output-max 512 \
  --max-inflight 16 --out reports/1p1d.json

./stop_pd.sh
```

## 4. 常用覆盖项

```bash
# 显存/序列长度
GPU_UTIL=0.90 MAX_MODEL_LEN=8192 MAX_NUM_SEQS=128 ./launch_pd.sh ...

# P 侧 chunk 大小（只影响 P）
P_MAX_NUM_BATCHED_TOKENS=2048 ./launch_pd.sh --p-gpus 0,1 --d-gpus 2,3

# NIXL 模式
NIXL_TRANSFER_MODE=push ./launch_pd.sh ...

# 端口（多组实验并行或端口冲突时）
P_BASE_PORT=9100 D_BASE_PORT=9200 NIXL_BASE_PORT=6601 ./launch_pd.sh ...
```

> 做 chunk 对比时，baseline 也要设同一个 `P_MAX_NUM_BATCHED_TOKENS`
> 再生成参考，避免数值差异干扰正确性判断。

## 5. 客户端在做什么

1. 选一个 P，发 prompt（`max_tokens=1`，`temperature=0`，
   `kv_transfer_params={"do_remote_decode": true}`）；
2. 拿首 token 和 P 返回的 `kv_transfer_params`；
3. 选一个 D，发 `prompt + [t0]`，`kv_transfer_params` 合并
   `do_remote_prefill: true`，`stream=true`；
4. 用 SSE 的逐 token 时间算 ITL；TTFT 是提交到 P 返回的时间；
5. `d_first_ms` 是 P 返回到 D 首 token 的时间，可近似看"传输 + D 排队"。

输出：

```text
reports/<tag>.json   # 完整结果 + 每请求明细
reports/<tag>.md     # 汇总表
```

指标：TTFT p50/p99、ITL p50/p99/p99.9、goodput@SLO、请求/输出吞吐、
`d_first` p50/p99、失败数。

## 6. 排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `P response has no kv_transfer_params` | P 没配 NixlConnector / role 不对 | 查 P 日志；确认 `kv_role=kv_producer` |
| NIXL 初始化失败 | nixl/UCX 版本 | `python -c "import nixl"`；按文档装 nixl-cu12 |
| 实例起不来 / OOM | 7B + KV + CUDA graph | 降 `GPU_UTIL`、`MAX_MODEL_LEN`、`MAX_NUM_SEQS`；先用 `--eager` |
| side-channel 冲突 | 多个实例用了同一端口 | 脚本已按 `NIXL_BASE_PORT` 递增；检查是否残留进程 |
| 端口占用 | 上次没退 | `./stop_pd.sh`；或换 `*_BASE_PORT` |
| 4090 无 P2P | 消费卡限制 | 不是错误；NIXL 会走 host staging/PCIe，记录路径与带宽 |
| correctness 不一致 | dtype/长度/tokenizer 不一致 | baseline 与 PD 都用 bf16、同 `MAX_MODEL_LEN`、同 tokenizer；重新生成参考 |
| 流式解析不到 token | 服务未按 SSE 返回 | 客户端会自动回退非流式；此时 ITL 不可用，检查 `/inference/v1/generate` |
| 压测 early error | in-flight 超过 D 的 KV 容量 | 降 `--max-inflight` 或增大 `GPU_UTIL` |

## 7. 结果怎么用

- **先正确性，后性能**：`correctness` 不通过就不要看压测数字；
- 配比对比要固定负载、SLO、warmup，并重复 2–3 次；
- 4090 没有 NVLink，KV 走 host staging/PCIe，`d_first` 会明显高于本地
  pinned+TCP 的 3050 数据；这是预期差异，报告里要写清楚；
- 每次实验把 `reports/*.json`、`logs/*.log` 和 `nvidia-smi` 采样一起留存。

## 8. 关闭

```bash
./stop_pd.sh
```

关机前确认 `nvidia-smi` 没有残留进程，数据已落盘。
