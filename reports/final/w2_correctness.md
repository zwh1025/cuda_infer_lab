# W2 PD 正确性验证（w2-correctness）

- 日期：2026-12-09 10:16:17
- 对照：单实例 greedy vs 同卡 P/D 双实例（ExampleConnector 磁盘中转）
- 配置：Qwen3-0.6B fp16，max_model_len=4224，enforce_eager=True，P/D util=0.3，d_mode=auto

| prompt len | 模式 | baseline | PD | 对齐 | 首 token P=D | P 耗时 (ms) | D 耗时 (ms) | D hit | 注入 token | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | append-token | 64 | 64 | ✅ | True | 31.0 | 1064.9 | 1 | 0 | — |
| 100 | append-token | 64 | 64 | ✅ | True | 62.7 | 1116.8 | 1 | 64 | — |
| 128 | no-append-token | 64 | 64 | ✅ | True | 40.5 | 1101.9 | 1 | 64 | — |
| 1000 | append-token | 64 | 64 | ✅ | True | 158.1 | 1125.4 | 1 | 960 | — |
| 1024 | no-append-token | 64 | 64 | ✅ | True | 157.2 | 1153.4 | 1 | 960 | — |
| 4095 | append-token | 64 | 64 | ✅ | True | 653.6 | 1156.0 | 1 | 4032 | — |
| 4096 | no-append-token | 64 | 64 | ✅ | True | 655.6 | 1172.8 | 1 | 4032 | — |

**结论：所有成功用例均逐 token 一致**

## 读数说明

- vLLM 0.34 的 KV block 实测为 64 token。prompt 长度 ≤ 64 时对齐后块数为 0，ExampleConnector 不会真正传输，D 侧整段重算，输出仍一致。
- `append-token` 是 vLLM 示例的标准 PD 协议：P 生成首 token，D 以 「原 prompt + 首 token」为输入继续生成。
- `no-append-token` 用于绕开下文的官方 connector 对齐 bug：D 以原 prompt 为输入，加载对齐前缀 KV 后自行重算尾部并产生首 token；此时额外检查 P/D 首 token 是否一致。

## 已知限制 1：ExampleConnector 在 block 对齐长度上的取整 bug

官方 `example_connector.py` 在 D 侧存在两套不一致的取整：

1. `get_num_new_matched_tokens` / `_found_match_for_prompt` 用 `align(len(prompt)-1)` 判断命中并查找文件夹；
2. `ReqMeta.make_meta` 在加载时用 `align(len(prompt))` 生成文件名。

当 prompt_len 是 64 的整数倍（128 / 1024 / 4096）时，两者相差一个 block，哈希文件夹不同 → `FileNotFoundError`，EngineCore 直接崩溃。本目录 `limitations/aligned-bug-decode.log` 保留了原始崩溃日志，`no-append-token` 模式通过让 D 的输入等于 P 的 prompt 长度来规避。

## 已知限制 2：chunked prefill 与 ExampleConnector 不兼容

vLLM 0.34 默认 `max_num_batched_tokens=2048`。当 prompt 超过 2048 token 时，P 的 prefill 被切成多个 chunk；ExampleConnector 只在第一个 chunk 里保存了该 chunk 已分配的 block，但文件名按完整 prompt 前缀哈希，结果文件里只有 2048 行，D 却按 block 对齐后的完整前缀（如 4032 token）去注入，报 `shape mismatch: value tensor of shape [2048, 8, 256] cannot be broadcast to indexing result of shape [4032, 8, 256]`。

本次实验把 P / baseline 的 `--max-num-batched-tokens` 设为 4224（≥ 最长 prompt），保证一次 prefill 完成；D 只需要计算 block 对齐尾部，保持默认 2048。

## 磁盘中转产物

- 共享目录：`$HOME/cuda-infer-lab/vllm-lab/kv-storage`
- prompt 文件夹数：7
- 文件数：196，总大小：1106.02 MiB

> `External Cache Hit!` / `Inject KV cache of N tokens` 是 ExampleConnector 命中并注入 KV 的日志证据；注入 token 数是去掉 block 对齐尾部后的前缀长度。
