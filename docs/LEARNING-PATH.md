# 从零学习路径

> 配套教程：`TUTORIAL-01`（W1）、`TUTORIAL-02`（W2）、`TUTORIAL-03`（W3）、
> `TUTORIAL-04`（W4–W5），都在 `docs/` 下；本文负责告诉你“按什么顺序学、练什么”。
>
> 目标：不依赖外部课程，沿着本仓库的实验顺序，把 LLM 推理与 PD 分离从概念到代码
> 完整走一遍，并能独立复现关键数字。
> 建议投入：每天 2–3 小时，2–3 周；有 PyTorch 基础可压缩到 1.5 周。

## 0. 先修知识（半天到一天）

不需要先学完所有理论，但下面这些概念要能用自己的话解释：

| 概念 | 最低要求 |
|---|---|
| Transformer 推理 | 知道 token、logits、greedy/sampling、KV cache 是什么 |
| Prefill vs Decode | 能说出两者在计算形态和瓶颈上的区别 |
| 显存 | 会算权重显存和 KV cache 显存 |
| GPU 基础 | 知道 HBM 带宽、SM、kernel、CUDA stream 的大致含义 |
| Python/PyTorch | 会读写 tensor、GPU/CPU 拷贝、`pin_memory` |
| 网络/IPC | 知道 TCP loopback、进程、队列的大致用法 |

### 自测题

1. Qwen3-0.6B（28 层、8 个 KV 头、head_dim=128、fp16）每 token 的 KV 是多少字节？
   → `2 × 28 × 8 × 128 × 2 = 114,688 B ≈ 112 KB`。
2. 4096 token 的单请求 KV 占多少显存？→ 约 448 MB。
3. 为什么 prefill 是 compute-bound、decode 是 memory-bound？
   → prefill 的 GEMM M 维很大、算术强度高；decode 每序列每步 1 个 token，
   退化成 GEMV，算术强度接近 1 FLOP/Byte，远低于 roofline 拐点。
4. TTFT、ITL、TPOT 分别怎么定义？为什么看 p99 而不是均值？

## 1. 阶段 0：环境（参考 `docs/TUTORIAL-01-W1-env-and-baseline.md`）

目标：能在一个 WSL2 里跑起 vLLM，加载 Qwen3-0.6B，理解启动日志。

要做的：

1. uv 建 Python 3.12 venv，装 vLLM（版本锁定）；
2. ModelScope 下载 Qwen3-0.6B；
3. 跑 `bench/smoke_offline.py`；
4. 起服务，读日志里的 `GPU KV cache size`、`Maximum concurrency`。

检查点：

- `torch.cuda.is_available()` 为 True，capability `(8, 6)`；
- 能解释日志里的 KV cache 容量与并发上限是怎么算出来的；
- 踩过并解决：FlashInfer JIT 缺 `curand.h`（`~/cuda-shim` 修复）。

常见坑：Python 版本太新、PyPI 镜像、`--enforce-eager` 的作用、vLLM V1 的 spawn
子进程需要 `if __name__ == "__main__"`。

## 2. 阶段 1：W1 baseline 与 chunked prefill（2–3 天）

阅读顺序：

1. `reports/W1/20261117-baseline-2qps.md`
2. `reports/W1/chunked-prefill-20261123.md`
3. `bench/sweep_chunked.py`
4. `docs/TUTORIAL-01-*.md` §1、§8

动手：

```bash
cd ~/cuda-infer-lab && source bench/env.sh
python bench/sweep_chunked.py \
  --input-len 3072 --range-ratio 0.0 --output-len 128 \
  --num-prompts 50 --request-rate 0.7 \
  --metric-percentiles 50,99,99.9 --tag chunked-v3
```

要真正理解的三件事：

1. **为什么 chunk 上限必须小于 prompt 长度**：16384/4096 在 3072 prompt 上完全等价；
2. **为什么必须看 p99.9**：每个请求 128 个输出 token，未切块时只有 1 个尖峰样本
   （0.78%），p99 会漏掉，甚至给出"不切块更好"的错误结论；
3. **TTFT 与 ITL 的权衡**：chunk 越小，单 step prefill 越短，ITL 尾延迟越好，
   但 TTFT 越差、调度开销越大。

自测：

- 用一句话解释 `max_num_batched_tokens=512` 时，3072 prompt 的 6 个 step 分别算什么；
- 如果 SLO 是 ITL p99.9 ≤ 100 ms 且 TTFT p50 ≤ 350 ms，你选哪个 chunk？为什么？

## 3. 阶段 2：W2 vLLM 同卡双实例（2–3 天）

阅读顺序：

1. `vllm-lab/pd_common.py`：token 级 API、启停服务；
2. `vllm-lab/w2_correctness.py`：baseline vs P/D 的对照流程；
3. vLLM 源码（`.venv/lib/.../vllm/distributed/kv_transfer/kv_connector/v1/example_connector.py`）：
   `get_num_new_matched_tokens`、`build_connector_meta`、`start_load_kv`、`save_kv_layer`；
4. `reports/W2/w2-correctness.md` 与 `limitations/`。

动手：

```bash
python vllm-lab/w2_correctness.py --tag w2-correctness \
  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64
```

重点实验（调试实验室）：

1. 把 `--prompt-lens` 改成 `128` 单跑，观察 D 侧 `FileNotFoundError`；
   用 `vllm-lab` 里算哈希的脚本确认"命中用 64 token、加载用 128 token"；
2. 把 P 的 `--max-num-batched-tokens` 改回 2048，跑 4096 prompt，
   观察 `shape mismatch [2048,...] vs [4032,...]`；
3. 理解 `no-append-token` 模式为什么能绕过对齐 bug。

自测：

- 画出 W2 的请求时序（client → P → disk → D）；
- 为什么 D 的输入是「prompt + 首 token」？`do_remote_prefill` 起什么作用？
- 两个 bug 的根因分别是什么？各自怎么修？

## 4. 阶段 3：W3 自研 pinned + TCP connector（3–4 天）

阅读顺序：

1. `vllm-lab/pinned_transfer.py`：协议、server/client、`start_block` 切片；
2. `vllm-lab/pinned_tcp_connector.py`：`KVConnectorBase_V1` 的两个角色、
   `save_kv_layer` / `wait_for_save` / `start_load_kv`；
3. `vllm-lab/bench_pinned_tcp.py`：D2H / TCP / H2D 分阶段计时；
4. `reports/W3/w3-summary.md`。

动手：

```bash
python vllm-lab/bench_pinned_tcp.py --tokens 16,64,256,1024,4032 --repeats 10 \
  --tag w3-pinned-tcp
python vllm-lab/w3_correctness.py --tag w3-correctness \
  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64
python vllm-lab/w3_summary.py
```

要理解的工程点：

- 为什么 D2H 需要 pinned：pageable 拷贝的实测差距（112 MiB：9.0 vs 39.6 ms）；
- 为什么按整 block 传：对齐长度总是 block 的倍数，省掉逐 token gather；
- 缓冲池为什么要 D 侧 `drop` 归还；
- 为什么 D2H 要放独立 stream，`record_stream` 解决什么；
- `tail_ms` 为什么不能当传输成本（看 `enqueue_ms`）。

自测：

- 441 MiB（462 MB）的 KV 在 loopback 上理论/实测要多久？瓶颈在哪一段？
- 如果要把 W3 的 connector 用到多卡，协议/寻址要怎么改？

## 5. 阶段 4：W4–W5 自研 PD 引擎（4–6 天）

阅读顺序（`nanovllm-pd/`）：

1. `nanovllm/engine/sequence.py`：序列状态；
2. `nanovllm/engine/block_manager.py`：block 分配、哈希链、前缀缓存；
3. `nanovllm/engine/scheduler.py`：prefill/decode 调度、chunked prefill；
4. `nanovllm/engine/model_runner.py`：`prepare_prefill/decode`、KV cache 分配、
   `gather_kv_blocks` / `scatter_kv_blocks`；
5. `nanovllm/layers/attention.py`：FlashInfer paged prefill/decode 的接入；
6. `pd_engine.py`：P/D 双进程、导入线程、前缀复用、`submit/poll/run_workload`。

动手：

```bash
cd nanovllm-pd
export CUDA_HOME=~/cuda-shim
export PATH=$PWD/../.venv/bin:$PATH PYTHONPATH=$PWD HF_HUB_OFFLINE=1

python ref_gen.py --batch-tokens 4096 --block-size 64 --out /tmp/ref64.json
python pd_smoke.py        # PD vs 单进程
python pd_features.py     # chunked prefill + P 侧 prefix cache
python pd_prefix_pd.py    # D 侧前缀复用
python pd_bench.py --tag w5-ratio-1to1 --qps 3 --num-requests 24 \
  --input-min 128 --input-max 512 --output-len 24 --max-inflight 8 \
  --p-seqs 8 --d-seqs 8 --p-batch-tokens 512
```

建议按以下顺序"改坏再修好"：

1. 把 P 的 `p_batch_tokens` 改成 128，观察 TTFT/ITL 变化；
2. 关掉 D 的异步导入（改回同步 `client.get`），观察 ITL p99；
3. 把 D 的 `d_num_seqs` 改成 2，观察 goodput 与 TTFT；
4. 打开 `reuse_prefix`，重复同一 prompt，观察 `reuse/pulled/import`。

自测：

- 为什么 W5 里 chunk 128 没有降低 ITL p99，而 W1 里可以？
- P 侧 prefix cache 与 D 侧 prefix reuse 分别省了什么？
- 如果 D 的 block 预算耗尽，系统会怎样？怎么改？

## 6. 阶段 5：总结与扩展（2–3 天）

- 把 W1/W2/W3/W5 的数字整理成三张核心图；
- 写一份 2–3 页技术报告（可直接基于 `docs/PROJECT-OVERVIEW.md`）；
- 准备 W8：在本地脚本里把模型路径、SLO、负载参数参数化，云端只跑最终配置；
- 如果时间允许，给 nano-vllm 提一个 chunked prefill 或 PD 支持的 PR。

## 7. 三周日程建议

| 天 | 内容 |
|---|---|
| D1 | 先修概念 + 自测题 |
| D2–D3 | 环境 + 离线冒烟 + 起服务 |
| D4–D5 | W1 baseline + chunk 消融 + 复现 p99 陷阱 |
| D6–D8 | W2 双实例 + 两个 bug 实验 |
| D9–D11 | W3 pinned/TCP + 微基准 + 正确性 |
| D12–D15 | nano-vllm 代码阅读 + PD 引擎 |
| D16–D18 | 特性实验（chunk/前缀/复用）+ 压测 |
| D19–D20 | 图表 + 报告 + 面试材料 |
| D21 | 查漏补缺，准备 W8 |

## 8. 学习效果检查清单

- [ ] 能不看文档写出 KV cache 显存公式并估算 3050 的并发上限
- [ ] 能解释 TTFT、ITL、TPOT、goodput 的差别，并说明为什么看分位数
- [ ] 能画出 W2/W3/W4–W5 三套架构的时序图
- [ ] 能独立复现 W1 的 279→70 ms 和 W3 的 340→75 ms
- [ ] 能解释两个官方 connector bug 的根因与修复
- [ ] 能解释 pinned memory、copy stream、缓冲池分别解决什么问题
- [ ] 能解释 P 侧 prefix cache 与 D 侧 prefix reuse 的区别
- [ ] 能根据自己的 SLO 选择 chunk 大小与 P:D 配比
- [ ] 能诚实说明项目的局限（单卡、0.6B、无 RDMA/FP8、云端未验证）
