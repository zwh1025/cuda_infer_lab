# TUTORIAL 04：W4–W5 自研 nano-vllm PD 引擎

> 所属项目：`cuda-infer-lab`
> 时间盒：4–6 天
> 完成后你应当能回答：nano-vllm 的调度器/BlockManager/ModelRunner 怎么协作？
> 为什么要把 flash-attn 换成 FlashInfer？双进程 PD 引擎怎么传 KV？前缀复用
> 在 P 侧和 D 侧分别省了什么？

---

## 0. 这一周在做什么

W2/W3 是"在 vLLM 外面接 connector"；W4–W5 是"自己写引擎"：

1. fork nano-vllm（约 1.2k 行），把 attention 后端换成 FlashInfer；
2. 拆成 P（prefill）和 D（decode）两个进程，各加载一份 0.6B；
3. 复用 W3 的 pinned + TCP 原语传 KV；
4. 补 chunked prefill、P 侧 prefix cache、D 侧 prefix reuse；
5. 做并发负载、P:D 配比与 goodput 压测。

目标：用可控的代码把 PD 的每个环节拆开，能解释每一个数字。

---

## 1. 概念地基

### 1.1 nano-vllm 的四个核心

| 模块 | 职责 |
|---|---|
| `LLMEngine` | 请求循环：add → step → 收集输出 |
| `Scheduler` | 每步调度哪些序列（prefill 或 decode），chunked prefill |
| `BlockManager` | paged KV block 分配/回收、前缀哈希链 |
| `ModelRunner` | 准备输入、分配 KV cache、执行模型、采样 |

### 1.2 Paged KV 布局

KV cache 张量：

```text
[2, num_layers, num_blocks, block_size, kv_heads, head_dim]
  K/V                       ↑ 每层视图 [num_blocks, kv_heads, block, 2*head_dim]
```

整 block 可以 `kv_cache[:, layer, block_ids]` 取出、`dst[block_ids] = src` 写回，
这就是 PD 中转的粒度。

### 1.3 FlashInfer 的 paged attention

nano-vllm 上游用 `flash_attn_with_kvcache`，但 vLLM 自带的 FA 只导出
`flash_attn_varlen_func`，没有 paged decode。FlashInfer 已随 vLLM 安装：

```python
BatchPrefillWithPagedKVCacheWrapper    # chunked prefill / prefix
BatchDecodeWithPagedKVCacheWrapper     # decode
BatchPrefillWithRaggedKVCacheWrapper   # 没有 KV cache 的 warmup
```

输入：

- `qo_indptr`：每个序列本步 query 的 token 数；
- `paged_kv_indptr/indices/last_page_len`：每个序列的 block 列表与最后一块长度；
- `q`：`[total_q, num_qo_heads, head_dim]`；paged KV 用 `(k_cache, v_cache)`。

因果对齐：FlashInfer 假设 query 是 KV 的末尾 `q_len` 个 token。所以
`kv_len = start + q_len`（已缓存前缀 + 本 chunk），而不是整个序列长度。

### 1.4 chunked prefill

- 调度时按 `max_num_batched_tokens` 预算分配；
- 非最后一块只算 KV，不采样、不追加 token；
- 最后一块才产出首 token；
- 每个请求的 `num_cached_tokens` 记录已算前缀。

### 1.5 前缀哈希链

```python
h = -1
for i in range(num_full_blocks):
    h = xxhash(block_i_tokens, prefix=h)
    hash_to_block_id[h] = block_id
```

只有完整 block 才参与哈希；P 侧命中后 `num_cached_tokens` 前移，只算后缀。
D 侧复用已导入的 block，只拉缺失后缀。

### 1.6 PD 引擎的进程模型

```text
父进程
  ├── P 进程：ModelRunner + 自有调度（prefill only）
  │      └── pinned gather + TCP server
  └── D 进程：ModelRunner + 自有调度（decode only）
         └── 后台线程 TCP 拉取 + 主线程 H2D 注入
```

KV 数据不走 multiprocessing 队列（几百 MB 会堵死），只走 TCP；
队列只传命令和状态。

---

## 2. Step 0：拿到代码与依赖

```bash
cd ~/cuda-infer-lab/nanovllm-pd
# 本仓库已把上游 chunked-prefill 分支（commit 8d63a98）的 nanovllm/ 放在这里
ls nanovllm
# 依赖：xxhash（FlashInfer 随 vLLM 已装）
uv pip install --python ../.venv/bin/python xxhash
```

为什么选 `chunked-prefill` 分支？它已经实现：
- 调度器允许第一个请求被切块；
- `BlockManager` 保留前缀缓存；
- `prepare_prefill` 用 `num_cached_tokens` 作为起点。

但它的调度器有一处需要修的细节（见 §5.1）。

---

## 3. Step 1：把 attention 换成 FlashInfer

### 3.1 要改的文件

| 文件 | 改动 |
|---|---|
| `nanovllm/utils/context.py` | 增加 `qo_indptr`、`paged_kv_*`、`block_size` |
| `nanovllm/layers/attention.py` | 用 FlashInfer wrapper 替换 flash-attn |
| `nanovllm/engine/model_runner.py` | `prepare_prefill/decode` 构造 paged 输入；每步 plan 一次 |
| `nanovllm/config.py` | 允许 block size 64/128/256；显式 block 预算 |

### 3.2 每步只 plan 一次

`plan_attention()` 在 `ModelRunner.run()` 里调用一次，28 层共用：

```python
if context.is_prefill:
    if use_ragged:
        ragged.plan(context.qo_indptr, context.cu_seqlens_k, ...)
    else:
        paged.plan(context.qo_indptr, context.paged_kv_indptr,
                   context.paged_kv_indices, context.paged_kv_last_page_len,
                   num_qo_heads, num_kv_heads, head_dim, block_size,
                   causal=True, q_data_type=dtype, kv_data_type=dtype,
                   sm_scale=head_dim ** -0.5)
else:
    decode.plan(context.paged_kv_indptr, context.paged_kv_indices,
                context.paged_kv_last_page_len, ...)
```

`Attention.forward()` 只负责 `store_kvcache`（Triton kernel）+ `run`。

### 3.3 为什么需要 ragged 路径

`ModelRunner.__init__` 的顺序是：加载权重 → warmup → 分配 KV cache。
warmup 时还没有 KV cache，必须用 `BatchPrefillWithRaggedKVCacheWrapper`
直接对 q/k/v 做 causal attention。

### 3.4 检查点

```bash
python smoke_single.py
# 输出两段连贯的 token（例如 " Paris."），说明单进程 FlashInfer 通了
```

再验证 chunked 与非 chunked 一致：

```bash
python ref_gen.py --batch-tokens 4096 --block-size 64 --out /tmp/ref64.json
python ref_gen.py --batch-tokens 512  --block-size 64 --out /tmp/ref512.json
# 两个 json 的 128/1000/2048 三个 prompt 的 token 应完全一致
```

---

## 4. Step 2：为 PD 改造 ModelRunner

### 4.1 独立 NCCL 端口

两个进程各初始化一个 world_size=1 的 process group，默认端口会冲突。
给 `Config` 加 `dist_port`，P 用 2341，D 用 2342：

```python
dist.init_process_group("nccl", f"tcp://localhost:{config.dist_port}", ...)
```

### 4.2 显式 KV block 预算

默认按"总显存 × util − 已用"算 block 数。P 先启动占了显存，D 再算就会得到
负数或很小。给 `Config.num_kvcache_blocks` 一个显式值（如 96/128），
`allocate_kv_cache` 直接用它。

### 4.3 KV 导出/注入

```python
def gather_kv_blocks(self, block_ids):
    idx = torch.tensor(block_ids, dtype=torch.long, device=self.kv_cache.device)
    out = []
    for layer in range(self.kv_cache.shape[1]):
        src = self.kv_cache[:, layer, idx]
        pinned = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
        pinned.copy_(src, non_blocking=True)
        out.append(pinned)
    torch.cuda.current_stream().synchronize()
    return out

def scatter_kv_blocks(self, block_ids, layers):
    idx = torch.tensor(block_ids, dtype=torch.long, device=self.kv_cache.device)
    for layer, tensor in layers:
        self.kv_cache[:, layer, idx] = tensor.to(self.kv_cache.device, non_blocking=True)
    torch.cuda.current_stream().synchronize()
```

---

## 5. Step 3：PD 引擎

### 5.1 P 进程：prefill + 导出

调度循环（修复了上游分支的一个细节）：

```python
while waiting:
    seq = waiting[0]
    remaining = max_num_batched_tokens - used
    if remaining == 0: break
    if not seq.block_table:
        if not bm.can_allocate(seq): break
        bm.allocate(seq)
        seq.initial_cached_tokens = seq.num_cached_tokens   # 前缀命中数
    num_tokens = max(seq.num_tokens - seq.num_cached_tokens, 1)  # allocate 之后再算
    if remaining < num_tokens and scheduled: break
    seq.num_scheduled_tokens = min(num_tokens, remaining)
    used += seq.num_scheduled_tokens
    if seq.num_scheduled_tokens == num_tokens:
        waiting.popleft()          # 最后一块：移出 waiting
    scheduled.append(seq)
```

> 两个坑：
> 1. 上游 chunked 分支在 `allocate` 之前算 `num_tokens`，前缀全命中时会多调度
>    一个 block，`block_table` 越界；
> 2. 如果最后一块不 `popleft`，同一个请求会在一个 batch 里被重复调度。

最后一块完成后：

1. `register_hashes(seq)` 登记完整 block 的哈希；
2. `runner.gather_kv_blocks(seq.block_table)` 导出到 pinned；
3. `server.publish(key, num_tokens, layers)`；
4. 给父进程回 `prefilled`（首 token、key、block 数）。

### 5.2 D 进程：导入 + decode

- 收到 `import`：创建 `Sequence(prompt + [t0])`，`num_prompt_tokens = len`，
  这样 completion 从 0 开始；`max_tokens = 总输出 − 1`；
- 从块池分配 `n_blocks` 个 block；
- 后台线程 `client.get(key)` 拉取到 pinned；
- 主线程 `scatter_kv_blocks` 注入，加入 running；
- 每个 decode step：`ensure_blocks`（跨 block 边界时补块）、`runner.run(batch, False)`、
  追加 token、记录时间戳；达到 `max_tokens` 时回 `done`。

### 5.3 父进程：并发调度

```python
submit(token_ids, max_tokens)   # 发 add 给 P
poll()                          # 非阻塞推进：prefilled → import → done
run_workload(prompts, qps, ...) # 泊松到达 + in-flight 上限
```

计时口径：

- TTFT：submit → `prefilled`（P 的排队 + prefill + 首 token）；
- import：`prefilled` → `imported`（排队 + TCP + H2D 注入）；
- decode：`imported` → `done`；
- ITL：D 进程内部逐 token 时间戳的差值。

---

## 6. Step 4：正确性与特性

```bash
export CUDA_HOME=~/cuda-shim
export PATH=$PWD/../.venv/bin:$PATH PYTHONPATH=$PWD HF_HUB_OFFLINE=1

python pd_smoke.py        # PD vs 单进程
python pd_features.py     # chunked prefill + P 侧 prefix cache
python pd_prefix_pd.py    # D 侧前缀复用
```

本次实测：

| 用例 | 结果 |
|---|---|
| PD vs 单进程（128/1000/2048，16 token） | 3/3 逐 token 一致 |
| chunked prefill（P batch=512，1000/2048） | 一致，切 2/4 块 |
| P 侧 prefix cache（重复 2048） | 冷 303 ms → 热 121 ms（cached=2048） |
| D 侧 prefix reuse（重复 1000） | 15/16 block 复用，import 95 → 35 ms |

### 6.1 D 侧复用怎么实现

- D 保留已导入的 block，按完整 block 登记哈希；
- 新请求先按前缀哈希匹配；匹配的 block 只 `ref_count += 1`，不重新分配；
- P 的 server 支持 `start_block`，只发缺失的后缀块；
- 复用块不做淘汰（固定负载实验用；混合负载会耗尽预算）。

---

## 7. Step 5：并发压测

```bash
python pd_bench.py --tag w5-ratio-1to1 --qps 3 --num-requests 24 \
  --input-min 128 --input-max 512 --output-len 24 --max-inflight 8 \
  --p-seqs 8 --d-seqs 8 --p-batch-tokens 512
```

chunk 扫描（P/D 8/8）：

| P batch | TTFT p50/p99 | ITL p99 | goodput | SLO |
|---|---|---|---|---|
| 1024 | 80 / 116 ms | 54.1 ms | 1.75 req/s | 19/24 |
| 512 | 76 / 128 ms | 49.7 ms | 1.85 req/s | 20/24 |
| 128 | 131 / 226 ms | 50.0 ms | 1.84 req/s | 20/24 |

配比（P batch=512）：

| P:D | goodput | TTFT p50/p99 | ITL p99 | SLO |
|---|---|---|---|---|
| 1:1 (8/8) | 1.85 req/s | 76 / 128 ms | 49.7 ms | 20/24 |
| 1:2 (4/16) | 1.75 | 77 / 133 ms | 51.0 ms | 19/24 |
| 2:1 (16/4) | 1.66 | 79 / 123 ms | 51.5 ms | 18/24 |

中转（含排队）占端到端 14–15%。

---

## 8. 调试实验室

### 8.1 调度器重复调度 / 越界

现象：同一个请求在一个 step 里被调度 4 次；前缀全命中时
`block_table[i]` 越界。
修复：allocate 之后算 `num_tokens`；最后一块 `waiting.popleft()`。

### 8.2 bf16 传输

`tensor.numpy()` 不支持 bfloat16 → 用 uint8 视图。W3 已修，这里直接复用。

### 8.3 Sampler 的 torch.compile 抖动

`Sampler` 上有 `@torch.compile`，不同 batch size 会触发重编译，首轮 ITL 出现
数百 ms 尖峰。Sampler 很小，去掉编译即可。

### 8.4 同步导入阻塞 decode

D 最初在主循环里 `client.get`，导入 100+ ms 时 decode 全部停住，ITL p99 飙升。
改成后台线程拉取，主线程只做 H2D 注入；导入线程在 job 被消费前不处理下一个，
避免 pinned 缓冲被覆盖。

### 8.5 block 预算

P/D 各 96–128 个 block（block=64）。并发长 prompt 时可能耗尽；
D 的 decode batch 要检查 `free_block_ids`，不足就跳过该序列，
不要直接 `free_block_ids[0]`。

---

## 9. 面试问答

**Q：为什么自己写引擎而不只用 vLLM？**

为了可控地拆开每个环节：调度、KV 布局、传输、前缀复用、配比。vLLM 的 connector
只能改"搬运"，改不了调度和 block 管理；自研引擎可以用单变量实验解释每个数字，
也更容易发现上游 bug。

**Q：FlashInfer 的接入难点？**

paged prefill 的因果对齐（query 必须是 KV 的末尾 q_len 个 token）、
每步 plan 的输入（indptr/indices/last_page_len）、warmup 时没有 KV cache
需要 ragged 路径。

**Q：PD 进程间为什么用队列 + TCP 两套通道？**

队列传小命令/状态；KV 是几百 MB 的 tensor，走队列会序列化/拷贝并堵住控制流，
所以直接点对点 TCP + pinned。

**Q：前缀复用在 P 和 D 分别省什么？**

P 省算力（只算后缀）和 TTFT；D 省网络和 H2D（只拉缺失 block）。
两者独立，可以同时生效。

**Q：为什么 1:1 配比最好？**

本负载输出只有 24 token，decode 压力小；2:1 把 decode batch 限到 4，
请求在 D 侧排队，goodput 反而下降。配比要按负载/SLO 实测。

---

## 10. 验收清单

- [ ] 单进程 nano-vllm 能在 FlashInfer 上生成连贯文本
- [ ] chunked 与整段 prefill 输出逐 token 一致
- [ ] `pd_smoke.py` 3/3 一致
- [ ] `pd_features.py` 能看到 cached_tokens 与 TTFT 下降
- [ ] `pd_prefix_pd.py` 能看到 reuse/pulled 与 import 下降
- [ ] 能跑 `pd_bench.py` 并解释 TTFT/ITL/goodput
- [ ] 能说出调度器两个坑、sampler 编译、异步导入的作用
- [ ] 能诚实说明局限：单卡共享 GPU、0.6B、样本小

---

## 11. 下一步

W8：把 PD 引擎的结论搬到云端。4×4090、Qwen2.5-7B、2P+2D、NixlConnector，
验证本地定性结论并补多卡数据。见 `CLOUD-4X4090-PLAN.md`。
