# vLLM ExampleConnector 两个 bug：复现、根因与上游状态

> 项目：`cuda-infer-lab` W2（vLLM 0.34.0，Qwen3-0.6B，RTX 3050）  
> 查询日期：2026-12-09  
> 结论先行：**两个 bug 都真实存在，已用日志 + CPU 单测复现；但我们没有给上游提 PR，项目里的“修复”是配置绕过 + 自研 connector。上游对应 issue/PR 仍 open，直接开新 PR 会重复。**

---

## 0. 一句话版本

- **Bug A（block 对齐 off-by-one）**：D 的命中检查用 `align(len-1)`，加载用
  `align(len)`；当 D 的 prompt 长度是 `k*block_size+1` 时，两套哈希指向不同目录
  → `FileNotFoundError`。vLLM 0.34.0 必现；上游 issue **#70559** 记录了同样的
  0.34.0 + Qwen3-0.6B 复现，PR **#70715 / #53496 / #53314** 只覆盖了部分症状，
  均未合并。
- **Bug B（chunked prefill 只保存首 chunk）**：P 的 prompt > 2048 时被切块；
  `build_connector_meta` 只在 `scheduled_new_reqs` 里登记一次 store，`block_ids`
  只有首个 chunk，但文件名按完整 prompt 前缀哈希；文件里只有 2048 行，D 按 4032
  行注入 → `shape mismatch [2048,...] vs [4032,...]`。上游 PR **#53314** 和
  draft **#65663** 正在处理，均未合并。

> 因此简历/面试里可以写“发现并复现两个上游 bug、完成根因分析、用配置绕过并在
> 自研 connector 中修复”，**不要写“给 vLLM 提了两个 PR 并合并”**，除非我们真的
> 完成并合并了上游贡献。

---

## 1. Bug A：block 对齐长度 off-by-one

### 1.1 现象

W2 跑 128 / 1024 / 4096 token 的 prompt（都是 64 的整数倍）时，D 侧 500，
EngineCore 崩溃：

```text
FileNotFoundError: No such file or directory:
.../kv-storage/5f199d4e82b7db8ca44dad4a6403ad6b/model.layers.0.self_attn.attn.safetensors
```

完整 traceback：`reports/W2/limitations/aligned-bug-decode.log`。

### 1.2 根因

`example_connector.py` 里两处取整不一致（vLLM 0.34.0）：

```python
# D 侧命中检查 / get_num_new_matched_tokens
num_tokens_to_check = align_to_block_size(len(prompt_token_ids) - 1, block_size)

# ReqMeta.make_meta（加载元数据）
valid_num_tokens = align_to_block_size(len(token_ids), block_size)

def align_to_block_size(num_tokens, block_size):
    return (num_tokens - 1) // block_size * block_size
```

D 的输入是「P 的 prompt + P 生成的首 token」，所以 D 的 `len = P_len + 1`。
以 `P_len=128, block=64` 为例：

```text
P 落盘 key:  align(128) = 64
D 命中检查:  align(129-1=128) = 64   -> 命中 P 的目录
D 加载 key:  align(129) = 128        -> 另一个目录，不存在
```

只有 `P_len % block == 0` 时两者才差一个 block；其它长度不会触发。

### 1.3 CPU 复算（不依赖 GPU）

在 0.34.0 的 venv 里直接调用 `ReqMeta.make_meta` / `align_to_block_size`：

```text
bug1: P_len 128 D_len 129
  lookup key tokens: 64  load key tokens: 128
  P store key tokens: 64
```

`lookup=64`、`load=128`，与日志里的 `FileNotFoundError` 完全对应。

### 1.4 上游状态（截至 2026-12-09）

| 项 | 内容 |
|---|---|
| Issue | **#70559** “[Bug]: ExampleConnector: a prompt one token longer than a stored block-aligned prompt takes the server down…”（open，2026-11-29；复现环境就是 vLLM 0.34.0 + Qwen3-0.6B，block=16） |
| 相关 PR | **#70715** 只修 negative matched-token count（open）；**#53496** 改成 block-hash keying（open）；**#53314** 把外部命中截断到实际保存的 token 数（open）；**#53611** 只 guard 空 prompt/negative（open） |
| 合并状态 | 以上均 **未合并**（`merged_at: null`） |
| 0.35.0 | raw 代码已引入 `num_cached_tokens(..., is_store)`：store 用 `num_prompt_tokens`，load 用 `num_prompt_tokens - 1`，看起来覆盖 exact-multiple 场景；但 #70559 仍 open，需在 0.35.0 上回归确认所有边界 |

**结论**：这是一个真实的上游 bug，不是我们的 harness 造成的；但上游已有 issue 和
多个部分修复 PR，**不适合再开一个“修对齐”的新 PR**。

### 1.5 我们的处理

- 实验层面：`no-append-token` 模式，让 D 的输入等于 P 的 prompt 长度，绕开
  `k*block+1` 的取整差。
- 自研 connector：P/D 两侧统一用「去掉 D 追加首 token 后的 prompt」计算 key，
  128/1024/4096 都能走标准 append 协议，7/7 用例逐 token 一致。
- 这是**自研 connector 的修复**，不是对上游 `ExampleConnector` 的 patch。

---

## 2. Bug B：chunked prefill 只保存首个 chunk

### 2.1 现象

P 用默认 `max_num_batched_tokens=2048` 跑 4095/4096 prompt，D 注入时报：

```text
RuntimeError: shape mismatch: value tensor of shape [2048, 8, 256]
cannot be broadcast to indexing result of shape [4032, 8, 256]
```

### 2.2 根因

- `build_connector_meta` 只遍历 `scheduler_output.scheduled_new_reqs`；
- 对新请求，store 的 `token_ids` 用完整 `prompt_token_ids`，但 `block_ids`
  只有当前 step 分配的 block（首个 chunk，2048 token）；
- `ReqMeta.make_meta` 用完整 prompt 长度算 `valid_num_tokens=4032`，却只能用
  32 个 block 生成 2048 个 slot；
- `save_kv_layer` 按 2048 个 slot 抽 KV，文件名却按 4032 token 的前缀哈希；
- 后续 chunk 的请求不再出现在 `scheduled_new_reqs`，connector 不会补写；
- D 看到目录存在，按 4032 注入，文件只有 2048 行 → shape mismatch。

### 2.3 CPU 复算

```text
bug2: prompt tokens 4095 valid_num_tokens 4032 slot_mapping 2048 block slots 2048
  mismatch: True
```

`token_ids` 长度 4032、`slot_mapping` 长度 2048，正是日志里 `[4032,...]` vs
`[2048,...]` 的来源。

### 2.4 上游状态（截至 2026-12-09）

| 项 | 内容 |
|---|---|
| PR | **#53314** “[Bugfix] ExampleConnector: cap external match at the saved token count”（open，2026-08-21）：读一层 safetensors header 得到实际保存 token 数，把外部命中截断到该值，并截断 worker 注入；含 5 个 partial-save 单测 |
| Draft PR | **#65663** “[Bugfix][KV] Avoid partial ExampleConnector snapshots”（open draft，2026-11-04）：chunked prefill 下不保存不完整 snapshot，加回归测试 |
| 相关 issue | **#65255** RFC 里也提到 ExampleConnector 在第一个 scheduled step 就保存 prompt |
| 合并状态 | 均 **未合并**；0.35.0/main 的 `build_connector_meta` 仍只处理 `scheduled_new_reqs`，没有 chunked 处理 |

**结论**：这也是真实的上游兼容性 bug；上游已有更完整的方案（#53314）在 review，
我们不应重复开 PR。

### 2.5 我们的处理

- 配置层面：P / baseline 设 `--max-num-batched-tokens 4224`（≥ 最长 prompt），
  保证一次 prefill 完成；D 保持默认 2048 只算尾部。
- 自研 connector：按实际 block 数取 key；如果只拿到部分前缀，D 安全回退重算。
- 这是**配置规避 + 自研 connector 的修复**，不是上游 `ExampleConnector` 的 patch。

---

## 3. 简历/面试怎么写才真实

### 3.1 可以写

- “独立发现并复现 vLLM 0.34 `ExampleConnector` 的两个 KV connector 问题：
  block 对齐 off-by-one、chunked prefill 只保存首个 chunk。”
- “完成根因分析（哈希取整不一致 / `scheduled_new_reqs` 单次登记），用
  `no-append-token` + `max_num_batched_tokens=4224` 绕过，并在自研
  pinned+TCP connector 中修复同类问题；7/7 用例逐 token 一致。”
- “上游对应 issue #70559、PR #53314/#65663 仍 open；我的复现与上游根因描述一致。”
- 英文：*Identified and reproduced two upstream vLLM `ExampleConnector` issues
  (block-alignment off-by-one and first-chunk-only saving under chunked prefill),
  root-caused both, worked around them in experiments, and fixed the same classes
  of bugs in a custom pinned+TCP connector; the upstream issues/PRs remain open.*

### 3.2 不要写

- ❌ “给 vLLM 提了两个 PR 并合并” —— 没有。
- ❌ “修复了 vLLM 上游的两个 bug” —— 我们修的是自研 connector；上游 PR 是别人
  在跟。
- ❌ “0.34.0 的对齐 bug 是我修的” —— 0.35.0 已有 `num_cached_tokens` 相关改动，
  不是我们的贡献。
- ❌ “chunked prefill 已经支持” —— 我们的方案是配置规避/安全回退，不是让
  ExampleConnector 真正支持 chunked。

### 3.3 推荐的简历 bullet

> 定位并复现 vLLM 0.34 `ExampleConnector` 的两个上游 KV connector 问题
> （block 对齐 off-by-one、chunked prefill 只保存首 chunk），完成根因分析与
> 7/7 逐 token 回归；通过配置绕过并在自研 pinned+TCP connector 中修复；
> 上游 issue #70559 / PR #53314 仍 open。

这条 bullet 的每个动词都能被日志/源码/复算支撑，面试官追问时不会翻车。

---

## 4. 如果真要给社区做贡献

**不要开重复 PR。** 两个问题都已有 open issue/PR，直接提“另一个修复”大概率会被
要求去现有 PR 下讨论。更现实的贡献方式：

1. **在 issue #70559 下补 3050/WSL 的复现**：我们的环境（RTX 3050、WSL2、
   Qwen3-0.6B、block=64、128/1024/4096）和 issue 里的 A10G/block=16 不同，
   可以补充“exact-multiple 也会触发”的边界数据。
2. **在 PR #53314 下补回归用例**：如果它的 5 个 partial-save 测试没有覆盖
   “首 chunk 2048、完整 prompt 4032、D 按 4032 注入”的形状，可以贡献一个
   CPU-only 单测；先读 PR 的测试再决定，避免重复。
3. **在 PR #65663 下补“跳过不完整 snapshot”的边界**：draft PR 还没合并，
   可以讨论“跳过 store vs 保存 partial + cap match”哪种语义更合理。
4. **等 #53314 合并后做 0.35.0 回归**：验证 exact-multiple 和 chunked 两种场景，
   如果仍有问题再开 issue，附最小复现。

### 4.1 一个可复用的 CPU-only 复现脚本

不依赖 GPU，直接调用 0.34.0 的 `ReqMeta`：

```python
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ReqMeta, align_to_block_size,
)
B = 64
print("bug1:", align_to_block_size(129 - 1, B), align_to_block_size(129, B))
m = ReqMeta.make_meta(list(range(4095)), list(range(32)), B, True, [])
print("bug2:", len(m.token_ids), len(m.slot_mapping))
```

期望输出：

```text
bug1: 64 128
bug2: 4032 2048
```

这个脚本可以作为 issue comment 或 PR 回归测试的起点。

---

## 5. 证据索引

| 证据 | 路径 |
|---|---|
| 对齐 bug 崩溃日志 | `reports/W2/limitations/aligned-bug-decode.log` |
| W2 正确性报告（含两个 bug 描述） | `reports/W2/w2-correctness.md` |
| W2 汇总（7/7 用例） | `reports/W2/w2-summary.md` |
| W3 自研 connector 修复说明 | `reports/W3/w3-summary.md` |
| W2 harness / D 模式 | `vllm-lab/w2_correctness.py` |
| CPU-only 复现脚本 | `vllm-lab/repro_connector_bugs.py`（无需 GPU） |
| 自研 connector | `vllm-lab/pinned_tcp_connector.py` |
| 上游 issue #70559 | https://github.com/vllm-project/vllm/issues/70559 |
| 上游 PR #53314 | https://github.com/vllm-project/vllm/pull/53314 |
| 上游 draft PR #65663 | https://github.com/vllm-project/vllm/pull/65663 |
| 上游 PR #53496 | https://github.com/vllm-project/vllm/pull/53496 |
| 上游 PR #70715 | https://github.com/vllm-project/vllm/pull/70715 |

> 版本说明：项目实测是 vLLM 0.34.0；上游 0.35.0 的 `example_connector.py` 已出现
> `num_cached_tokens(..., is_store)`，但 issue/PR 仍未全部关闭。引用上游状态时
> 以“截至 2026-12-09”为准，面试前最好再确认一次。
