# TUTORIAL 02：W2 vLLM 同卡双实例 PD

> 所属项目：`cuda-infer-lab`
> 时间盒：1–2 天
> 完成后你应当能回答：PD 分离后一个请求是怎样流过 P 和 D 的？ExampleConnector
> 如何判断 KV 命中？为什么 prompt 长度是 64 的倍数时会崩？

---

## 0. 这一周在做什么

W2 的目标不是"性能优化"，而是**把 PD 的数据通路跑通并证明正确**：

1. 在同一张 3050 上启动 P（prefill）和 D（decode）两个 vLLM 实例；
2. 用官方 `ExampleConnector` 做磁盘中转（先不追求快，先保证能跑）；
3. 用单实例 greedy 输出做逐 token 对照；
4. 记录磁盘中转的单 block 时延，为 W3 做对照；
5. 过程中会暴露官方 debug connector 的两个 bug——这是本周最有价值的部分。

---

## 1. 概念地基

### 1.1 PD 分离后的请求流

```text
client
  │ 1. 发 prompt 给 P（max_tokens=1）
  ▼
P：prefill 整段 prompt → 采样首 token t0 → KV 写入自己的 paged cache
  │ 2. 返回 t0（以及 kv_transfer_params）
  ▼
client
  │ 3. 把「prompt + t0」发给 D，并带上 kv_transfer_params
  ▼
D：按 prompt 前缀找到 KV → 加载/注入 → 从 t0 继续 decode
```

为什么 D 的输入要加 t0？因为 D 需要从"已生成的第一个 token"继续往下算；
D 会复用 prompt 的 KV，只计算 t0 及之后的 token。

### 1.2 vLLM V1 的 connector 角色

`--kv-transfer-config` 是一个 JSON：

```json
{
  "kv_connector": "ExampleConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {"shared_storage_path": "/path/to/kv"}
}
```

- `kv_role`：`kv_producer`（只存）、`kv_consumer`（只取）、`kv_both`；
- scheduler 侧：`get_num_new_matched_tokens()` 决定从外部加载多少 token，
  `build_connector_meta()` 生成这一步的搬运元数据；
- worker 侧：`start_load_kv()` / `save_kv_layer()` / `wait_for_save()` 执行搬运。

### 1.3 ExampleConnector 的磁盘协议

- 每层 KV 保存成一个 `safetensors` 文件；
- 文件名 = `shared_storage_path/<前缀 token 哈希>/<layer_name>.safetensors`；
- 哈希基于「block 对齐后的 prompt 前缀 token」；
- D 侧在调度时检查同哈希目录是否存在，存在就报告命中并加载。

### 1.4 一个容易忽略的事实：vLLM 0.34 的 block size 是 64

可以用 D 日志里的 `GPU KV cache size` 反推，也可以直接读存储文件形状。
后文两个 bug 都与 block 对齐有关。

---

## 2. 环境与显存预算

| 项 | 值 |
|---|---|
| GPU | RTX 3050 8 GB（sm_86） |
| vLLM | 0.34.0 |
| 模型 | Qwen3-0.6B，fp16 |
| 两个实例 | 各 `--gpu-memory-utilization 0.30` |
| `max_model_len` | **4224**（4096 prompt + 64 输出 = 4160，留余量） |
| 桌面占用 | 约 0.85–0.9 GB |

为什么不能默认 8192？0.30 显存占比下，权重 + activation 之后 KV 预算只有约
0.79 GiB，而 8192 的 `max_model_len` 需要 0.88 GiB，启动直接报
`ValueError: ... larger than the available KV cache memory`。

---

## 3. Step 1：启动 P 和 D

### 3.1 启动 P（prefill，端口 8100）

```bash
cd ~/cuda-infer-lab
source bench/env.sh
mkdir -p vllm-lab/kv-storage
.venv/bin/vllm serve $HOME/models/Qwen3-0.6B \
  --host 127.0.0.1 --served-model-name qwen3-0.6b \
  --dtype float16 --max-model-len 4224 \
  --gpu-memory-utilization 0.30 --enforce-eager --tokens-only --port 8100 \
  --kv-transfer-config '{"kv_connector":"ExampleConnector","kv_role":"kv_producer",
    "kv_connector_extra_config":{"shared_storage_path":"$HOME/cuda-infer-lab/vllm-lab/kv-storage"}}'
```

### 3.2 启动 D（decode，端口 8200）

```bash
.venv/bin/vllm serve $HOME/models/Qwen3-0.6B \
  --host 127.0.0.1 --served-model-name qwen3-0.6b \
  --dtype float16 --max-model-len 4224 \
  --gpu-memory-utilization 0.30 --enforce-eager --tokens-only --port 8200 \
  --kv-transfer-config '{"kv_connector":"ExampleConnector","kv_role":"kv_consumer",
    "kv_connector_extra_config":{"shared_storage_path":"$HOME/cuda-infer-lab/vllm-lab/kv-storage"}}'
```

### 3.3 检查点

```bash
curl -s http://127.0.0.1:8100/health   # 200
curl -s http://127.0.0.1:8200/health   # 200
nvidia-smi --query-gpu=memory.used --format=csv,noheader
```

- 两个实例都健康；
- P 日志里能看到 `Creating v1 connector with name: ExampleConnector`；
- P/D 日志里各有一条 `GPU KV cache size`（约 4608 tokens）。

### 3.4 常见错误

| 现象 | 原因 | 处理 |
|---|---|---|
| 启动报 KV cache 不足 | `max_model_len` 太大 | 改 4224 |
| `--kv-transfer-config` 解析失败 | JSON 引号/换行 | 用一行 JSON 或 Python 生成 |
| 第二个实例 OOM | 两个 0.55 util | 各 0.30，`--enforce-eager` |
| 端口冲突 | 上次实例没退 | `pkill -f "vllm serve"` |

---

## 4. Step 2：token 级请求协议

W2 用的不是 OpenAI chat，而是 vLLM 的 token-in/token-out 接口：

```http
POST http://127.0.0.1:8100/inference/v1/generate
{
  "model": "qwen3-0.6b",
  "token_ids": [ ... prompt token ids ... ],
  "sampling_params": {
    "max_tokens": 1,
    "temperature": 0.0,
    "ignore_eos": true,
    "detokenize": false
  },
  "kv_transfer_params": {"do_remote_decode": true}
}
```

P 返回 `choices[0].token_ids = [t0]`。然后向 D 发：

```json
{
  "model": "qwen3-0.6b",
  "token_ids": [...prompt..., t0],
  "sampling_params": {"max_tokens": 63, "temperature": 0.0,
                      "ignore_eos": true, "detokenize": false},
  "kv_transfer_params": {"do_remote_prefill": true}
}
```

要点：

- `--tokens-only` 才会注册 `/inference/v1/generate`；
- P 只生成 1 个 token，D 生成剩余的 63 个；
- `do_remote_prefill` 告诉 D "KV 已经由远端 prefill 好，去拿"；
- 拼接后应与单实例的 64 个 greedy token 完全一致。

封装好的实现在 `vllm-lab/pd_common.py` 的 `generate()`。

---

## 5. Step 3：正确性对照

```bash
python vllm-lab/w2_correctness.py --tag w2-correctness \
  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64
```

脚本流程：

1. 启动单实例 baseline（8000，util 0.55，无 connector），生成 64 token；
2. 清空共享目录，启动 P/D；
3. 对每个 prompt：P 生成 1 个，D 生成 63 个；
4. 拼接后与 baseline 逐 token 比较；
5. 从 D 日志统计 `External Cache Hit!` 和 `Inject KV cache of N tokens`。

本次实测：

| prompt len | 模式 | 对齐 | 注入 token | P (ms) | D (ms) | PD 合计 | baseline |
|---|---|---|---|---|---|---|---|
| 32 | append | ✅ | 0 | 31 | 1065 | 1096 | 1071 |
| 100 | append | ✅ | 64 | 63 | 1117 | 1180 | 1083 |
| 128 | no-append | ✅ | 64 | 41 | 1102 | 1143 | 1103 |
| 1000 | append | ✅ | 960 | 158 | 1125 | 1284 | 1148 |
| 1024 | no-append | ✅ | 960 | 157 | 1153 | 1311 | 1142 |
| 4095 | append | ✅ | 4032 | 654 | 1156 | 1810 | 1473 |
| 4096 | no-append | ✅ | 4032 | 656 | 1173 | 1828 | 1488 |

结论：7/7 逐 token 一致；4096 的 PD 增量约 +340 ms。

---

## 6. Step 4：两个官方 bug

### 6.1 bug 1：block 对齐长度时 `FileNotFoundError`

先复现：只跑 128。

```bash
python vllm-lab/w2_correctness.py --tag bug-align --prompt-lens 128 --max-tokens 8 \
  --baseline-json /tmp/no-such-baseline.json
```

D 日志会出现：

```text
FileNotFoundError: .../<hash>/model.layers.0.self_attn.attn.safetensors
```

根因（`example_connector.py`）：

- 命中检查：`align_to_block_size(len(prompt) - 1)`；
- 加载元数据：`ReqMeta.make_meta(len(prompt))` → `align_to_block_size(len(prompt))`；
- D 的 prompt = 原 prompt + 首 token，所以：
  - 命中检查对齐到 64（L=128 时）；
  - 加载却对齐到 128；
  - 两个哈希文件夹不同，文件不存在。

复算：

```text
L=128:
  P 存  : (128-1)//64*64 = 64 token 的哈希
  D 检查: (128-1)//64*64 = 64 token   → 命中
  D 加载: (129-1)//64*64 = 128 token  → 文件不存在
```

为什么其它长度没事？只有 `L % 64 == 0` 时，两者才会差一个 block。

**绕过**：`no-append-token` 模式——D 直接以原 prompt 为输入，自己重算尾部并
产生首 token。`w2_correctness.py --d-mode auto` 会自动对 64 的倍数用这个模式。

### 6.2 bug 2：chunked prefill 截断

把 P 的 `--max-num-batched-tokens` 改回默认 2048，跑 4095/4096：

```text
RuntimeError: shape mismatch: value tensor of shape [2048, 8, 256]
cannot be broadcast to indexing result of shape [4032, 8, 256]
```

原因：

- vLLM 默认 `max_num_batched_tokens=2048`；
- P 的 prefill 被切成多个 chunk，但 connector 只在第一个 chunk 保存了已分配的
  block（2048 行）；
- 文件名仍按完整前缀（4032 token）哈希，D 按 4032 去注入 → 形状不匹配。

**修复**：P 和 baseline 设 `--max-num-batched-tokens 4224`（≥ 最长 prompt），
保证一次 prefill 完成；D 只需要算尾部，保持默认即可。

> 这两个 bug 都保留在 `reports/W2/limitations/`，也是 W3 自研 connector 的设计输入。

---

## 7. Step 5：磁盘中转微基准

```bash
python vllm-lab/bench_kv_disk.py --block-tokens 64 --repeats 20 --fsync \
  --tag w2-kv-disk-b64
```

本次实测（28 层、每层一个文件、fsync 落盘）：

| block | 每层大小 | 单层 save | 单层 load | 28 层 save | 28 层 load | 单文件 save | 单文件 load |
|---|---|---|---|---|---|---|---|
| 16 | 64 KiB | 4.88 ms | 0.37 ms | 130 ms | 8.5 ms | 5.7 ms | 1.1 ms |
| 32 | 128 KiB | 6.45 ms | 0.51 ms | 134 ms | 9.0 ms | 8.3 ms | 1.9 ms |
| 64 | 256 KiB | 5.32 ms | 0.53 ms | 133 ms | 11.4 ms | 9.6 ms | 2.7 ms |

读法：

- fsync 是主要成本：28 次落盘约 130 ms，与数据量几乎无关；
- 逐层文件 vs 单文件批量差 5–20 倍；
- 无 fsync 时 28 层 save 仅 2.7 ms、load 5.6 ms（页缓存热）；
- 这正是 W3 要替换成 pinned + TCP + 批量传输的动机。

---

## 8. 结果怎么读

- PD 的"增量" = (P + D) − baseline，包含磁盘写 + 读 + 两次拷贝；
- 客户端是串行的：先等 P 完成，再发 D，所以这是端到端上界；
- 4096 的 PD 增量 +340 ms 是 W3 要打败的基线；
- prompt ≤ 64 时对齐前缀为 0，D 整段重算，输出仍正确。

---

## 9. 常见坑速查

| 坑 | 现象 | 处理 |
|---|---|---|
| 服务起不来 | KV cache 不足 | 降 `max_model_len` 到 4224 |
| D 报 500 | `FileNotFoundError` | prompt 长度是 64 倍数，用 no-append 或修 connector |
| shape mismatch | 2048 vs 4032 | P 的 batch tokens 提到 ≥ prompt |
| `External Cache Hit!` 不出现 | 哈希/路径不一致 | 检查两边 `shared_storage_path` |
| 关闭时 `EngineDeadError` | 清理竞态 | 正常，不影响结果 |
| 结果波动大 | WSL/WDDM 计时噪声 | 固定负载、重复取中位数 |

---

## 10. 面试问答

**Q：为什么 P 只生成 1 个 token？**

P 的职责是把 prompt 的 KV 算出来并给出第一个输出 token；后续 decode 由 D 完成。
P 多生成没有意义，反而会占用 P 的算力。

**Q：D 为什么需要 prompt + 首 token？**

D 要复用 prompt 的 KV，并从 t0 继续生成。它的输入序列是 prompt 加上 t0，
`num_cached_tokens` 覆盖 prompt，t0 的 KV 在 D 的第一 step 计算。

**Q：ExampleConnector 的命中条件？**

D 用「prompt 去掉最后一位」再 block 对齐后的 token 哈希去找文件夹；P 用完整
prompt 对齐后的哈希存文件。两者在非对齐长度下一致，在对齐长度下差一个 block。

**Q：为什么要做单实例 baseline？**

所有结论都是相对量。baseline 固定模型、负载、硬件和统计口径，后续每个改动
才能单变量归因。没有 baseline 的"优化"无法证明。

**Q：这两个 bug 说明什么？**

debug connector 是参考实现，不是生产代码；它的对齐语义和 chunked prefill
没有一起测过。做 PD 时要自己验证边界条件（block 对齐、长 prompt、chunking）。

---

## 11. 验收清单

- [ ] P/D 两个实例能同时健康启动
- [ ] 能手工发一次 token 级请求并解释 P/D 的输入输出
- [ ] `w2_correctness.py` 7/7 一致
- [ ] 能复现并解释两个 bug
- [ ] 能说出 4096 的 PD 增量（约 +340 ms）及构成
- [ ] 能用一句话解释 ExampleConnector 的哈希/文件布局
- [ ] 知道磁盘微基准里 fsync 为什么是主要成本

---

## 12. 下一步

W3：把磁盘换成 pinned memory + TCP，目标是把 4096 的增量从 340 ms 压到
100 ms 以内，并修掉 block 对齐 bug。见 `TUTORIAL-03-W3-pinned-tcp-connector.md`。
