# nanovllm-pd：nano-vllm 双进程 PD 引擎

本目录是 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 的二次开发，
用于 W4–W5：把单进程引擎拆成 P（prefill）和 D（decode）两个进程，通过
pinned memory + TCP 交接 KV，并补上 chunked prefill、双侧前缀复用与配比压测。

- 上游基线：`chunked-prefill` 分支，commit `8d63a98`（约 1.2k 行，MIT）
- 许可证与版权：见 `LICENSE`，上游作者 Xingkai Yu
- 详细教程：[`../docs/TUTORIAL-04-W4W5-nano-vllm-pd-engine.md`](../docs/TUTORIAL-04-W4W5-nano-vllm-pd-engine.md)
- 结果报告：[`../reports/W5/w5-summary.md`](../reports/W5/w5-summary.md)

## 相对上游的改动

| 模块 | 改动 |
|---|---|
| `layers/attention.py` | 用 FlashInfer `BatchPrefillWithPagedKVCacheWrapper` / `BatchDecodeWithPagedKVCacheWrapper` 替换 flash-attn；保留 Triton `store_kvcache` |
| `utils/context.py` | 增加 `qo_indptr`、`paged_kv_indptr/indices/last_page_len`、`block_size` |
| `engine/model_runner.py` | 构造 paged attention 输入；每步 plan 一次；显式 KV block 预算；独立 NCCL 端口；`gather_kv_blocks` / `scatter_kv_blocks` |
| `config.py` | 允许 block size 64/128/256；新增 `dist_port`；显式 `num_kvcache_blocks` |
| `layers/sampler.py` | 去掉 `@torch.compile`，避免不同 batch size 触发重编译导致 ITL 尖峰 |
| `pd_engine.py`（新增） | P/D 双进程、P 侧 prefill 导出、D 侧异步导入、前缀复用、并发负载与 goodput |
| 其他脚本 | `ref_gen.py`、`pd_smoke.py`、`pd_features.py`、`pd_prefix_pd.py`、`pd_bench.py` |

## 快速开始

```bash
cd ~/cuda-infer-lab/nanovllm-pd
export CUDA_HOME=~/cuda-shim
export PATH=$PWD/../.venv/bin:$PATH
export PYTHONPATH=$PWD HF_HUB_OFFLINE=1

# 单进程参考（block size 64）
python ref_gen.py --batch-tokens 4096 --block-size 64 --out /tmp/ref64.json

# PD 正确性 vs 单进程（3/3）
python pd_smoke.py

# chunked prefill + P 侧 prefix cache
python pd_features.py

# D 侧 prefix reuse（15/16 block 复用，import 95→35 ms）
python pd_prefix_pd.py

# 并发压测（24 请求，qps 3，输入 128–512，输出 24）
python pd_bench.py --tag w5-ratio-1to1 --qps 3 --num-requests 24 \
  --input-min 128 --input-max 512 --output-len 24 --max-inflight 8 \
  --p-seqs 8 --d-seqs 8 --p-batch-tokens 512
```

## 文件

| 文件 | 作用 |
|---|---|
| `nanovllm/` | fork 的引擎包（FlashInfer attention） |
| `pd_engine.py` | P/D 双进程、KV 中转、调度、压测 |
| `pd_smoke.py` | PD vs 单进程逐 token 正确性 |
| `pd_features.py` | chunked prefill / P 侧 prefix cache |
| `pd_prefix_pd.py` | D 侧前缀复用 |
| `pd_bench.py` | 泊松到达、并发、goodput/配比 |
| `ref_gen.py` | 单进程参考生成 |
| `smoke_flashinfer.py` / `smoke_single.py` | FlashInfer/单进程冒烟 |
| `example.py` / `bench.py` | 上游示例（未改动） |

## 结果摘要

- PD vs 单进程：3/3 逐 token 一致；chunked prefill 与整段一致。
- P 侧 prefix cache：2048 prompt，冷 303 ms → 热 121 ms。
- D 侧 prefix reuse：15/16 block 复用，import 95 → 35 ms。
- 并发压测：1:1 配比 goodput 1.85 req/s、TTFT p99 128 ms、ITL p99 49.7 ms；
  KV 中转占端到端 14–15%。

## 局限

- 单卡 P/D 共享 GPU，无法消除算力争用；0.6B、24 请求的小样本。
- D 侧前缀复用不做淘汰，混合负载会耗尽 block 预算。
- 仅支持标准 append 协议（D 的 prompt = P 的 prompt + 首 token）。
- 云端 4×4090 验证在 `../cloud/`，尚未执行。
