# TUTORIAL 03：W3 自研 pinned + TCP connector

> 所属项目：`cuda-infer-lab`
> 时间盒：2–3 天
> 完成后你应当能回答：为什么 pinned memory 能加速 KV 搬运？pinned+TCP 相比磁盘
> 省在哪？缓冲池、整 block 传输、独立 copy stream 分别解决什么问题？

---

## 0. 这一周在做什么

W2 证明了 PD 能跑通，但磁盘中转让 4096 prompt 的 PD 增量达到 +340 ms。
W3 把中转路径换成：

```text
P: 注意力层 → 按 block gather → pinned host buffer → TCP server
D: 调度时 have(key) → TCP 拉取到 pinned → H2D 注入 paged cache
```

目标：

1. 正确性不退化（7/7，且 128/1024/4096 不再崩）；
2. 把 4096 的 PD 增量从 340 ms 降到 100 ms 量级；
3. 给出每 block 时延、有效带宽与分段耗时；
4. 理解 pinned、整 block、缓冲池、copy stream 这些工程点。

---

## 1. 概念地基

### 1.1 pinned memory 为什么快

普通（pageable）CPU 内存在 GPU 拷贝时，驱动需要先做一次内部 staging 拷贝，
`non_blocking=True` 也会退化成同步。pinned（page-locked / cudaHostAlloc）内存
允许驱动直接 DMA，真正异步。

WSL 下 vLLM 自己的 UVA 缓冲会回退（日志里能看到
`Pinned host memory is not available...`），但 `torch.empty(..., pin_memory=True)`
本身是可用的。先验证：

```python
import torch
t = torch.empty(1 << 20, dtype=torch.uint8, pin_memory=True)
print(t.is_pinned())   # True
```

### 1.2 KV 的内存布局

Qwen3-0.6B 的每层 KV cache 是 `[num_blocks, kv_heads, block_size, 2*head_dim]`
（每个 block 内 head/维度连续）。一层的 block 可以整块取：

```python
src = kv_layer[block_ids]          # [n_blocks, H, block, C]
dst[block_ids] = src                # 写回另一个实例
```

W2 的 connector 是逐 token gather/scatter；W3 改成整 block，少一次 gather。

### 1.3 TCP 协议

最小协议：

```text
4 字节大端长度 + JSON header，随后是原始 tensor 字节
op = have: {ok, num_tokens}
op = get : {ok, num_tokens, start_block, layers:[{name, shape, dtype, nbytes}]}
           + 每层 payload
op = drop: 通知 P 回收 pinned 缓冲
```

tensor 字节用 `tensor.view(torch.uint8).reshape(-1)` 的零拷贝视图收发；
不要用 `tensor.numpy()`——numpy 不支持 bfloat16。

### 1.4 为什么需要缓冲池

每层 `torch.empty(pin_memory=True)` 的 `cudaHostAlloc` 是同步调用；GPU 正忙时
会阻塞。实测 4032 token（28 层、441 MiB / 462 MB）每层重新 pin 要 ~200 ms，复用后
CPU 入队只要 ~5 ms。做法：

- P 侧发送缓冲：D 拉完发 `drop`，server 通过 `on_release` 把 tensor 放回
  `(shape, dtype)` 池；
- D 侧接收缓冲：按 `(layer_idx, shape, dtype)` 跨请求复用。

### 1.5 独立 copy stream

默认 D2H 排在模型 forward 的计算流后面，最后一个层的拷贝会堆到末尾。
用一条独立 CUDA stream + `wait_stream` 做 D2H，让拷贝与后续层计算重叠；
`record_stream` 告诉 caching allocator 源 tensor 在另一条流上仍在使用。

---

## 2. Step 0：先量传输，再写 connector

```bash
cd ~/cuda-infer-lab
export CUDA_HOME=$HOME/cuda-shim
export PATH=$PWD/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
python vllm-lab/bench_pinned_tcp.py --tokens 16,64,256,1024,4032 \
  --repeats 10 --tag w3-pinned-tcp
```

本次实测（28 层、每层 `[tokens, 8, 256]` fp16、loopback TCP）：

| tokens | 模式 | D2H | TCP | H2D | 合计 | TCP 带宽 |
|---|---|---|---|---|---|---|
| 64 | 逐层 | 1.1 ms | 2.3 ms | 0.9 ms | 4.3 ms | 3.2 GB/s |
| 256 | 逐层 | 2.4 ms | 5.7 ms | 2.5 ms | 10.6 ms | 5.2 GB/s |
| 1024 | 逐层 | 9.1 ms | 18.5 ms | 9.3 ms | 36.9 ms | 6.4 GB/s |
| 4032 | 逐层 | 35.4 ms | 69.5 ms | 35.9 ms | 140.9 ms | 6.7 GB/s |

pinned vs pageable（1024 token，112 MiB）：

| | D2H | H2D |
|---|---|---|
| pinned | 9.0 ms | 9.1 ms |
| pageable | 39.6 ms | 12.2 ms |

结论：D2H 提升 4.4×，是 W3 的主要收益来源；H2D 提升有限。

---

## 3. Step 1：connector 的骨架

### 3.1 如何被 vLLM 加载

`--kv-transfer-config` 支持 `kv_connector_module_path`：

```json
{
  "kv_connector": "PinnedTCPConnector",
  "kv_connector_module_path": "pinned_tcp_connector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "listen_host": "127.0.0.1",
    "listen_port": 14610,
    "max_cache_bytes": 3000000000
  }
}
```

- 类名必须等于 `kv_connector`；
- 模块必须在 `PYTHONPATH` 里（`vllm-lab` 目录含连字符，不能直接当包名，
  所以把 `vllm-lab` 本身加进 `PYTHONPATH`，模块名用 `pinned_tcp_connector`）；
- 构造函数签名：`(vllm_config, role, kv_cache_config)`。

### 3.2 两类实例的分工

| 角色 | 代码位置 | 做什么 |
|---|---|---|
| producer worker | `PinnedTCPConnector.save_kv_layer` | 按 req 的 slot_mapping 取整块，pinned 缓存 |
| producer worker | `wait_for_save` | 同步流、发布到 TCP server |
| consumer scheduler | `get_num_new_matched_tokens` | `have(key)` 询问 P 是否就绪 |
| consumer worker | `start_load_kv` | `get(key)` 拉取、H2D 注入 |

### 3.3 元数据与 key

```python
@dataclass
class ReqMeta:
    key: str
    num_tokens: int
    slot_mapping: torch.Tensor
    is_store: bool
    block_ids: torch.Tensor | None = None
```

key 的取法（修复 W2 bug 的关键）：

- P 的 prompt 长度 L：`valid = (L-1)//block*block`；
- D 的 prompt 是 L+1：先去掉最后一位，再做同样的对齐；
- 两侧都对「去掉 D 追加首 token 后的 prompt」计算哈希，因此 block 对齐长度也一致；
- `block_ids` 取前 `valid/block` 个，用整 block 传输。

### 3.4 传输与注入

P 侧：

```python
src = kv_layer[block_ids]                      # [n_blocks, H, bs, C]
pinned = acquire(shape, dtype)                 # 缓冲池
pinned.copy_(src, non_blocking=True)           # 独立 stream
```

D 侧：

```python
num_tokens, layers = client.get(key, buffer_provider=provider)
for layer_name, src_cpu in layers:
    kv_cache = forward_context.no_compile_layers[layer_name].kv_cache
    kv_cache[block_ids] = src_cpu.to(device, non_blocking=True)
```

---

## 4. Step 2：跑正确性

```bash
python vllm-lab/w3_correctness.py --tag w3-correctness \
  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64
python vllm-lab/w3_summary.py
```

本次实测：

| prompt len | 对齐 | 注入 token | P 入队 (ms) | D recv (ms) | D inject (ms) | PD 合计 | baseline | 增量 |
|---|---|---|---|---|---|---|---|---|
| 32 | ✅ | 0 | — | — | — | 1177 | 1071 | +105 |
| 100 | ✅ | 64 | 11.2 | 5.3 | 2.4 | 1116 | 1083 | +34 |
| 128 | ✅ | 64 | 4.9 | 2.6 | 2.3 | 1135 | 1103 | +32 |
| 1000 | ✅ | 960 | 65.0 | 75.7 | 12.9 | 1253 | 1148 | +105 |
| 1024 | ✅ | 960 | 4.6 | 18.0 | 12.7 | 1268 | 1142 | +125 |
| 4095 | ✅ | 4032 | 204.1 | 241.3 | 47.2 | 1777 | 1473 | +303 |
| 4096 | ✅ | 4032 | 4.5 | 74.9 | 45.2 | 1563 | 1488 | **+75** |

关键读法：

- 4096 稳态 +75 ms，W2 是 +340 ms，约 **4.5×**；
- 4095/4096 是同一个尺寸：第一次要分配 441 MiB pinned（+300 ms），
  第二次复用缓冲池（+75 ms）；
- 128/1024/4096 在标准 append 协议下也能跑——对齐 bug 已修；
- P 的 `入队` 是 CPU 侧 gather + pin 拷贝，与 forward 重叠；
  日志里的 `tail_ms` 大部分是 forward 自身执行，不是中转成本。

---

## 5. Step 3：调试实验室

### 5.1 `TypeError: Got unsupported ScalarType BFloat16`

把 bf16 KV 传给 numpy。修复：用 uint8 视图收发。

```python
arr = tensor.contiguous().view(torch.uint8).reshape(-1).numpy()
```

### 5.2 自定义模块的 INFO 日志不见了

vLLM 只为 `vllm.*` logger 配 handler；自定义模块的 INFO 会落到 root 的
`lastResort`（只显示 WARNING）。给模块 logger 挂一个 StreamHandler：

```python
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False
```

### 5.3 `attn_metadata is None`

`start_load_kv` 在 pre_forward 阶段经常拿不到 attn_metadata（模型 forward 前）。
注入本身只需要 `kv_cache` + `slot_mapping`，非 MLA 模型可以忽略它；
不要因为 None 就跳过加载，否则调度器以为 KV 已就绪，输出会错。

### 5.4 带宽只有 1 GB/s？

逐层计时：`extract_ms`、`acquire_ms`、`copy_ms`、`tail_ms`。
如果 `acquire_ms` 很大，说明每层都在重新 `cudaHostAlloc`——上缓冲池。
如果 `tail_ms` 很大但 `enqueue_ms` 很小，说明拷贝没有和计算重叠——上独立 stream。
如果 `pinned=True` 但带宽仍低，检查是不是把整个 forward 的时间算进了 tail。

### 5.5 避免提前复用源 tensor

独立 stream 上使用 `src` 后要 `src.record_stream(copy_stream)`，否则 caching
allocator 会在主 stream 上提前复用这块显存，导致数据错乱。

---

## 6. 与 W2 的对照

| 项 | W2 磁盘 | W3 pinned+TCP |
|---|---|---|
| 4096 稳态增量 | +340 ms | **+75 ms** |
| 传输粒度 | 每层一个文件 | 每层一个 TCP 消息 |
| CPU 中转 | pageable `.cpu()` | pinned，异步 |
| 缓冲复用 | 无 | P/D 两侧池化 |
| 对齐 bug | 存在 | 已修 |
| chunked 截断 | 存在 | 按实际 block 数取 key，安全回退 |

---

## 7. 常见坑速查

| 坑 | 现象 | 处理 |
|---|---|---|
| 模块加载失败 | `Class ... not found` | 模块名/类名/`PYTHONPATH` 对齐 |
| TCP 端口占用 | start 失败 | 换端口或杀残留进程 |
| 注入后输出乱码 | 形状/block 顺序错 | 校验 `num_tokens`、block 数、层顺序 |
| 首次大请求很慢 | pinned 分配 | 预热/缓冲池 |
| ITL 抖动 | 拷存放在计算流上 | 独立 stream |
| 关闭报错 | 线程/server 清理 | `server.close()` + 进程组退出 |

---

## 8. 面试问答

**Q：为什么 pinned 能快 4 倍？**

pageable 内存 DMA 前要 staging 拷贝，且 non_blocking 退化为同步；pinned 允许
驱动直接异步 DMA。实测 112 MiB D2H 9.0 vs 39.6 ms。

**Q：为什么按整 block 传？**

中转长度本来就是 block 对齐的；整 block 可以直接索引，省掉逐 token gather/
scatter，也减少消息数量。

**Q：缓冲池解决什么？**

`cudaHostAlloc` 是同步点，GPU 忙时每层重新分配会把 CPU 入队拖到 ~200 ms；
池化后约 5 ms。

**Q：为什么要独立 copy stream？**

D2H 默认排在 forward 计算流后面，最后一层拷贝暴露成尾部；独立 stream 让
拷贝与后续计算重叠。

**Q：这个 connector 能直接上多卡吗？**

不能直接用。当前是 loopback + 单机 pinned 路径；多卡/多机需要 NIXL/UCX +
RDMA/PCIe P2P，或至少把地址与传输层抽象出来。W8 云端会直接验证官方 NixlConnector。

---

## 9. 验收清单

- [ ] 能解释 pinned vs pageable 的差异并复现 9.0 vs 39.6 ms
- [ ] 能画出 P/D connector 的 have/get/drop 时序
- [ ] `w3_correctness.py` 7/7，且 128/1024/4096 不崩
- [ ] 4096 稳态增量 ≈ +75 ms，能解释首次请求的额外开销
- [ ] 能定位 acquire_ms / copy_ms / tail_ms 各自含义
- [ ] 能解释整 block、缓冲池、copy stream 的作用
- [ ] 知道 bf16 不能用 numpy 传输

---

## 10. 下一步

W4–W5：不依赖 vLLM 的 connector，直接 fork nano-vllm，做双进程 PD 引擎，
补 chunked prefill、P/D 前缀复用与配比/goodput。见
`TUTORIAL-04-W4W5-nano-vllm-pd-engine.md`。
