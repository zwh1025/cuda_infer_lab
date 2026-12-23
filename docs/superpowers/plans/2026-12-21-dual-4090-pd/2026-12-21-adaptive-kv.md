# 双 RTX 4090 自适应 KV 传输调度 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在双卡 1P1D 上实现可测、可中断到块边界、可更换 CUDA 后端的 KV 传输路径，验证调度能否改善完整流式 Goodput。

**Architecture:** 两个进程各持一份模型，P 按需打包源页，D 依据可用资源发放分块授权并负责目标页写回。父进程协调控制消息与逐 token 观测。vLLM 提供独立基线，自研引擎内的版本差异用于识别因果贡献。

**Tech Stack:** Linux、Python、PyTorch、FlashInfer、CUDA C++、CUDA Stream/Event、TCP、pytest、Nsight Systems/Compute，外部对照用 vLLM 与 NIXL。

**Spec:** [A 的设计和假设](A-DESIGN.md) · [算子约定](A-CUDA.md) · [实验协议](A-EXPERIMENTS.md)

## Global Constraints

- 同机两张 RTX 4090，独立 TP=1，先用 Qwen3-0.6B、eager、64 token/块、最大上下文 4096。记录实际 dtype 和设备 UUID。
- 首版固定输出长度，确定性 greedy，关闭 D 侧前缀复用。每条输出 N 个 token 应观察到 N−1 个间隔。主 TTFT ≤ 1000 ms 且全部 ITL ≤ 50 ms，计时包含计划到达后的排队。
- 默认保留旧 CLI 和 W3 协议。新参数只在显式使用双卡实验入口时生效。所有拟新增路径相对仓库根目录，测试从根目录运行。原始归档只读。
- 同一轨迹、同一观测边界内比较。性能剖析和正式计时分轮。未通过正确性与资源回收测试的版本不进入性能榜。
- **必做**为任务 1–7、9–10。任务 8 先做离线回放，只有双卡上出现可重复的干扰或明显排队，且最合适的固定策略随负载变化时，才接入 V3 在线调度。没有这些证据时把固定策略作为最终方案，报告测量和反例。

## Review Focus

1. 首二间隔超限、合包、流中断、单 token 输出、在途上限带来的排队都能影响通过率。任务 1、9 覆盖。
2. 两个进程各自 rank=0 却实际在同一张卡、模型路径不一致、特殊长度多生成一个 token。任务 2 覆盖。
3. 最后一块不足 64、物理页乱序、目标页重复、错误区间、旧 epoch 迟到。任务 4、6 覆盖。
4. D 接收未完成就解码、缓冲提前复用、取消时死锁、显存不足导致空转。任务 3、5、7 覆盖。
5. 短任务连续插队、预算振荡、正式数据参与调参、两组到达轨迹不相同。任务 8–10 覆盖。

---

## 执行方式和文件边界

任务 1–3 先固定比较口径。4–5 建立可独立运行的 CPU 调度和双卡传输路径。6 可在 4 的布局确定后单独开发，7 再整合。9 的轨迹生成部分可提前到 3，便于固定输入。所有新脚本与参数均待实现。

| 文件组 | 责任 |
|---|---|
| `bench/pd_metrics.py`、`bench/pd_trace.py`、`bench/pd_compare.py` | 共享指标、工作负载、比较与拒绝不公平对照 |
| `nanovllm-pd/pd_engine.py`、`pd_bench.py`、`nanovllm/engine/model_runner.py` | 绑卡、事件、Worker 主循环、切换传输后端 |
| `nanovllm-pd/kv_transfer/` | 区间消息、资源生命周期、双缓冲和调度策略 |
| `nanovllm-pd/kv_ops/`、`nanovllm-pd/bench_kv_ops.py` | 内存布局、CUDA 扩展、单卡微基准 |
| `cloud/pd_client.py`、`cloud/launch_baseline.sh` | 统一流式观测、vLLM 双副本和 NIXL 对照 |

开始开发时准备好 pytest，并设置下面的测试环境。每项先写示例断言和对应夹具，以同一命令先观察预期失败，再最小实现并复跑。全部通过后记录本任务的测试结果和文件变更。若在 Git 工作副本中，每项只暂存该项的文件并独立提交；无 Git 时在实验目录保存改动文件摘要和版本说明。

```bash
export PYTHONPATH="$PWD/nanovllm-pd:$PWD/vllm-lab:$PWD"
python -m pytest --version
```

### 任务 1　用统一时间线计算完整 ITL

**文件**　新建 `bench/pd_metrics.py`、`bench/__init__.py`、`tests/test_pd_metrics.py`。修改 `cloud/pd_client.py` 的 `gen_single/gen_pd/cmd_bench` 和 `nanovllm-pd/pd_engine.py` 的 `decode_main/poll/generate/_finalize/run_workload`。

**接口**　`score(arrival_ns: int, submit_ns: int, token_ns: list[int], expected: int, error: str | None, *, ttft_limit_ms: float = 1000, itl_limit_ms: float = 50) -> dict`。由接收端按 token 序号校验并传入时刻。返回 `ttft_ms, service_ttft_ms, first_gap_ms, second_ms, itl_ms, steady_itl_ms, passed, error`。

- [ ] 写 `test_gap_and_queue`，另覆盖 N=0/1、时钟倒退、缺序号、流式降级。示例时间单位为纳秒。

```python
r = score(0, 20_000_000, [80_000_000, 170_000_000, 190_000_000], 3, None)
assert r["itl_ms"] == [90, 20] and not r["passed"]
assert r["ttft_ms"] == 80 and r["service_ttft_ms"] == 60
assert score(0, 0, [1_000_000_000], 1, None)["passed"]
assert not score(0, 0, [10], 2, None)["passed"]
```

- [ ] 运行 `python -m pytest -q tests/test_pd_metrics.py`，确认因缺少评分函数或首二间隔未计入而失败。
- [ ] 实现纯函数。在自研路径新增逐 token 消息，父进程收到时打点。同步 `generate` 与并发 `poll` 共用消息处理，不让旧的等待循环把 token 消息永久留在 stash。vLLM PD 将第一个时刻与 D 的流拼起来，保留 `d_first_ms` 作为诊断别名。
- [ ] 重跑测试，再用合成消息检查 24 个 token 产生 23 个间隔、其中 22 个稳态间隔。两条服务路径使用同一组输入时得分相同。
- [ ] 保存测试与指标版本 `stream-v2`。旧报告继续标为 legacy。

### 任务 2　真正绑定两张 GPU，并锁住推理正确性

**文件**　修改 `nanovllm-pd/pd_engine.py`、`pd_bench.py`、`pd_smoke.py`、`ref_gen.py`、`nanovllm/engine/model_runner.py`、`nanovllm/layers/sampler.py`（后五个均在 `nanovllm-pd/` 内），以及 `vllm-lab/pd_common.py`。新建 `nanovllm-pd/tests/test_devices.py`、`test_pd_tokens.py`（同目录）。

**接口**　`ModelRunner(config, rank, event, *, device_index: int | None = None)`；`PDEngine(..., p_device: int = 0, d_device: int = 0, strict_greedy: bool = False)`。双卡模式由 CLI `--p-device 0 --d-device 1 --model PATH` 显式传入，两个独立 TP=1 进程都保留 rank 0。`ready` 消息附设备身份、模型与 KV 元数据。

- [ ] 写 `test_two_uuids` 与 `test_greedy_lengths`，覆盖 63/64/65、128、1000、2048、3072 输入及 1/2/16 输出。

```python
assert ready_p["uuid"] != ready_d["uuid"]
assert ready_p["rank"] == ready_d["rank"] == 0
assert actual["tokens"] == reference_ids
assert len(actual["itl_ms"]) == len(reference_ids) - 1
```

- [ ] 运行 `python -m pytest -q nanovllm-pd/tests/test_devices.py nanovllm-pd/tests/test_pd_tokens.py`，先确认旧构造器不能独立选卡。无双卡环境只跳过硬件测试并记录缺测。
- [ ] 在 NCCL 初始化和模型分配前选本进程设备。检查默认设备、FlashInfer 缓冲与所有显式分配落点，保持两个独立 rendezvous 端口。清除相关入口写死的用户目录，通过 `Path(__file__)` 和同一 `MODEL_PATH` 定位代码、分词器与权重。
- [ ] 测试模式让单进程参考与 P/D 都用 logits 的 argmax，避免把极低温随机采样算作严格 greedy。`max_tokens=1` 直接返回 P 的结果，释放源页且不发起导入。同步和并发路径都测。
- [ ] 重跑测试并对照 [设备自检](A-EXPERIMENTS.md)。归档两个不同 UUID、参考 token、逐例长度和首次差异位置。不同框架的数值差异单独定位。

### 任务 3　把 V0 整请求传输拆成可测阶段

**文件**　新建 `nanovllm-pd/kv_transfer/__init__.py`、`events.py`、`pool.py`（后二者同目录），`nanovllm-pd/tests/test_import_events.py`。修改 `nanovllm-pd/pd_engine.py`、`nanovllm-pd/nanovllm/engine/model_runner.py` 与 `nanovllm-pd/pd_bench.py`。

**接口**　`emit(rid: str, epoch: int, event: str, ts_ns: int, **fields) -> None`。`SlotPool.reserve(nbytes: int) -> Lease | None`、`release(lease: Lease) -> None`。Lease 包含 slot_id、generation、容量和持有的缓冲引用。

- [ ] 先写 `test_one_slot_and_order`，让旧版暴露“先 Gather 后通知首 token”和池未复用的问题。

```python
assert events.index("first_ready") < events.index("pack_begin")
assert pool.reserve(1) is None  # 唯一的槽仍在使用
pool.release(lease)
assert pool.in_use_bytes == 0
```

- [ ] 运行 `python -m pytest -q nanovllm-pd/tests/test_import_events.py`，确认事件缺失会报错。
- [ ] 为 V0 明确分离 `first_ready` 和 `publish`，首 token 在 Gather 前通知。P 的发送缓冲接入有界池，取消旧的“分配新张量、只把旧张量放回列表”路径。D 队列等待、网络、写回、第一次 Decode 各自打点。事件格式见 [实验手册第 3 节](A-EXPERIMENTS.md)。
- [ ] 重跑测试，执行冷/热与 7 块对照。重复同形状请求，检查池分配次数进入平台期、没有活跃租约泄漏。保留旧 W5 和新 V0 两条时间线，不混排。
- [ ] 保存 V0 和初步归因。列出尚不能区分的原因，避免把整个 `import_ms` 写成链路耗时。

### 任务 4　让传输可以在块边界切换请求

**文件**　新建 `nanovllm-pd/kv_transfer/protocol.py`、`nanovllm-pd/kv_ops/__init__.py`、`nanovllm-pd/kv_ops/reference.py`、`nanovllm-pd/tests/test_chunk_protocol.py`。在 `nanovllm-pd/pd_engine.py` 接入现有 `vllm-lab/pinned_transfer.py` 的 publish/get/drop 接口，不修改 W3 的默认含义。

**接口**　`Grant(rid: str, epoch: int, start: int, count: int)`，`plan_ranges(total: int, chunk: int) -> list[tuple[int,int]]` 返回 (起点, 数量)，`chunk=0` 代表整请求。`ImportState.ack(grant: Grant) -> bool` 表示是否首次有效完成。算子签名与任务 6 一致。

- [ ] 写 `test_range_coverage` 和 `test_ack_once`，覆盖非整除、重复及过期 ACK、越界、目标块不足和乱序完成。

```python
assert plan_ranges(7, 2) == [(0, 2), (2, 2), (4, 2), (6, 1)]
assert plan_ranges(7, 0) == [(0, 7)]
assert state.ack(g) and not state.ack(g)
assert not state.ready  # 其余分块尚未完成
```

- [ ] 运行 `python -m pytest -q nanovllm-pd/tests/test_chunk_protocol.py`，先确认按后缀读取的旧逻辑不能独立传指定范围。
- [ ] 实现逻辑区间、每段独立键与 PyTorch 打包参考。D 保留目标页，父进程转发授权，P 收到授权后打包并发布，D 见到就绪通知才发起接收。最后一段完成后确认位图，再进入 Decode。
- [ ] 复跑单测和任务 2 的 token 测试。检查 `sum(data_bytes) == n_blocks * block_bytes`（无重试、无复用），尾页清零，P/D 页号不同仍能恢复字节。
- [ ] 保存相同布局和代码路径的整请求 FIFO 与固定分块 FIFO 两种配置。

### 任务 5　加入轮转、背压和失败回收

**文件**　新建 `nanovllm-pd/kv_transfer/policy.py`、`nanovllm-pd/tests/test_policy.py`、`nanovllm-pd/tests/test_lifecycle.py`。修改 `nanovllm-pd/pd_engine.py`、`nanovllm-pd/pd_bench.py` 和 `vllm-lab/pinned_transfer.py` 的可选超时路径。

**接口**　`choose(snapshot: Snapshot, config: PolicyConfig) -> Grant | None`。Snapshot 保存 [设计第 5 节](A-DESIGN.md) 的决策字段和每个请求的下一块偏移。`abort(rid: str, epoch: int, reason: str) -> None` 幂等。CLI `--policy fifo|rr --chunk-blocks 0|1|2|4|8 --slots 1 --backend torch`。

- [ ] 写 `test_long_then_short`，A 有 8 块、B 有 1 块，均已入队，分块上限 2。写 `test_abort_drain` 模拟中途断开、目标池满和旧 ACK。
```python
assert rr_order[:3] == ["A", "B", "A"]
assert fifo_order[:4] == ["A"] * 4
assert choose(no_free_slot, rr) is None
assert after_abort.live_leases == after_abort.reserved_pages == 0
```
- [ ] 运行 `python -m pytest -q nanovllm-pd/tests/test_policy.py nanovllm-pd/tests/test_lifecycle.py`，确认旧路径无法切换或回收。
- [ ] 在 D 主循环按空槽授权，每请求最多一个在途分块。RR 每段后移到队尾，FIFO 保持请求顺序。保守预留目标页，容量暂不足时按到达排队。为新路径显式设置可配置的读写超时，出错要释放 P 页、D 页、槽、待处理记录，拒绝迟到消息。
- [ ] 复跑，并执行 [长后短实验](A-EXPERIMENTS.md)。检查大请求最终完成、断开后下一请求仍可成功。保存 V1a/V1b 的 grant 序列与实际传输字节。

### 任务 6　实现 CUDA Pack / Unpack

**文件**　新增 `nanovllm-pd/kv_ops/csrc/bindings.cpp`、`nanovllm-pd/kv_ops/csrc/kv_move.cu`、`nanovllm-pd/bench_kv_ops.py`、`nanovllm-pd/tests/test_kv_ops.py`。修改 `nanovllm-pd/kv_ops/__init__.py`。

**接口**　`pack_into(cache: Tensor, ids: Tensor, packed: Tensor, valid_last: int, *, backend: str) -> None`；`unpack_into(packed: Tensor, ids: Tensor, cache: Tensor, *, backend: str) -> None`。连续布局、页号和尾页约束见 [CUDA 笔记](A-CUDA.md)。`--backend torch|cuda` 控制显式选择。

- [ ] 写 `test_small_mapping`、`test_tail_and_permutation`、`test_duplicate_destination`。断言按字节比较，同时覆盖错误输入不修改目标。

```python
assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
assert torch.equal(dst[:, :, untouched], before[:, :, untouched])
assert torch.count_nonzero(packed[-1, :, :, valid_last:]) == 0
```

- [ ] 运行 `python -m pytest -q nanovllm-pd/tests/test_kv_ops.py`，先验证参考实现，再确认 CUDA 后端缺失时明确失败。
- [ ] 依次实现 K0、K1，加入 `--blocks`、`--order`、`--warmup`、`--repeats` 微基准。调用方传入预分配张量，禁用悄悄回退。保留强制标量开关。
- [ ] 复跑并执行 [memcheck、NCU 和微基准命令](A-CUDA.md)。归档正确性、CUDA 工具链、每尺寸的 pack/unpack 用时和读写流量。更慢的版本也保留对照。

### 任务 7　把 CUDA 算子接进双缓冲流水线

**文件**　新增 `nanovllm-pd/kv_transfer/pipeline.py`、`nanovllm-pd/tests/test_pipeline.py`。修改 `nanovllm-pd/pd_engine.py`、`nanovllm-pd/pd_bench.py` 和 `nanovllm-pd/kv_transfer/pool.py`。

**接口**　`Pipeline.submit(grant: Grant, lease: Lease) -> None`、`poll_ready() -> list[Grant]`、`drain(epoch: int, rid: str) -> None`。CLI 将 `--slots` 扩至 2，保持任务 5 的策略接口。

- [ ] 写 `test_delayed_event` 和 `test_stale_generation`，覆盖非默认流、反序完成、取消、租约复用和 1000 轮随机压力。

```python
assert first not in pipe.poll_ready()  # 模拟写回事件未完成
assert not pool.release_if_current(stale_lease)
assert final_bytes == reference_bytes and pool.in_use_bytes == 0
```

- [ ] 运行 `python -m pytest -q nanovllm-pd/tests/test_pipeline.py`，先确认旧单槽路径无法满足两请求交错。
- [ ] 按 [两槽时序](A-CUDA.md) 实现独立传输流、事件和槽生命周期。保留单槽控制组。按槽轮询完成，禁止等待一个慢请求时停止所有 Decode。
- [ ] 复跑任务 2、4、5、6、7 的测试。用 Nsight Systems 找到同一时间段内已有流计算和下一分块搬运的证据。没有重叠时写明实际串行位置。保存 V2a、V2b 结果。

### 任务 8　实现预算与优先级，先离线验证

**文件**　新建 `nanovllm-pd/kv_transfer/calibration.py`、`nanovllm-pd/kv_transfer/adaptive.py`、`nanovllm-pd/bench_interference.py`、`nanovllm-pd/tests/test_adaptive.py`。复用任务 5 的 `choose`，按证据决定是否接入 `pd_engine.py` 和 `pd_bench.py`。

**接口**　`fit(samples: list[dict]) -> dict` 输出按配置标识、batch、块数索引的代价表。`select_count(slack_ms: float, costs: dict[int,float], cap: int, remaining: int) -> int`，0 表示暂缓。`update_cap(cap: int, p95_ms: float, low_windows: int) -> tuple[int,int]`。

- [ ] 写 `test_budget_example`、`test_hysteresis`、`test_age_override`、`test_unseen_batch` 和 `test_replay`。

```python
assert select_count(8, {1: 2, 2: 4, 4: 9, 8: 15}, 4, 7) == 2
assert update_cap(4, 51, 0) == (2, 0)
assert update_cap(2, 39, 1) == (4, 0)
assert replay(snapshot_log) == recorded_grants
```

- [ ] 运行 `python -m pytest -q nanovllm-pd/tests/test_adaptive.py`，让固定策略在预算变化案例中先失败。
- [ ] 按 [V3 决策规则](A-DESIGN.md) 实现代价估计、时限优先、强制前进、滞回反馈。以 `python nanovllm-pd/bench_interference.py --seed 0 --out "$RUN_ROOT/calibration.json"` 做独立标定。表中包含模型、缓存布局、硬件、backend、槽数和测量样本量；不匹配时拒绝加载。
- [ ] 复跑测试，确认无空槽时即便超时也不能重复授权。若 H1 或 H2 有证据且 H3 成立，再接 `--policy adaptive --calibration PATH`。保留 `--control budget|priority|both` 分开消融，budget 搭配 RR，priority 搭配固定块数。
- [ ] 记录激活或搁置的理由。若搁置，用 V2b 或最佳固定版本走任务 9–10，不编造 V3 线上数据。

### 任务 9　把同一份到达轨迹交给各个系统

**文件**　新建 `bench/pd_trace.py`、`tests/test_pd_trace.py`、`tests/test_pd_dispatch.py`。修改 `cloud/pd_client.py`、`nanovllm-pd/pd_bench.py`、`nanovllm-pd/pd_engine.py`。双副本使用现有 `cloud/launch_baseline.sh` 的隔离运行目录。

**接口**　`build_trace(workload: str, seed: int, requests: int, qps: float) -> list[dict]`、`dispatch(trace: list[dict], endpoints: list[str], max_inflight: int) -> list[dict]`。两类客户端接 `--trace PATH --out-dir DIR`。vLLM 增加 `--replica-urls URL0,URL1`，与单实例和 PD 路径互斥。

- [ ] 写 `test_fixed_arrivals` 与 `test_queue_timeout`，使慢消费者遇到背压。测试相同轨迹、合包、重复序号、失败和混合长度。

```python
assert arrivals_slow == arrivals_fast
assert len(completed) + len(failed) == len(trace)
assert queued["ttft_ms"] >= queued["service_ttft_ms"]
assert not timed_out["passed"] and not coalesced["passed"]
```

- [ ] 运行 `python -m pytest -q tests/test_pd_trace.py tests/test_pd_dispatch.py`，确认原先按提交重置时间的实现不能通过。
- [ ] 实现 [实验手册第 5 节](A-EXPERIMENTS.md) 的 S/L/M/B/P 轨迹与统一事件格式。待提交请求用原始到达时间，默认在途上限 8、每条从计划到达起 60 秒超时。双副本分配给在途较少者，同数时轮转。
- [ ] 复跑，执行 30 请求快检。输出所有请求及失败原因，核对两条路径的轨迹哈希一致。自研与 HTTP 分表，只有接收边界一致时才直接排名。

### 任务 10　产出一份可以复核的结论

**文件**　新增 `bench/pd_compare.py`、`tests/test_pd_compare.py`。报告放 `reports/dual-4090-a/<run_id>/`。

**接口**　`compare(run_dirs: list[Path]) -> dict`，CLI `--runs DIR... --out PATH`。读取 [归档清单](A-EXPERIMENTS.md) 规定的文件，按硬件资源、版本、观测边界和轨迹配对。

- [ ] 写 `test_refuse_unpaired_runs`、`test_zero_baseline`、`test_warmup_excluded`。改变模型、种子、SLO 或轨迹任意一项都要拒绝直接计算提升。

```python
assert summary["counts"]["warmup_included"] == 0
assert summary["relative_gain_if_baseline_zero"] is None
with pytest.raises(ValueError, match="trace"):
    compare([run_a, wrong_trace])
```

- [ ] 运行 `python -m pytest -q tests/test_pd_compare.py` 确认上述门槛尚未实现。
- [ ] 实现配对汇总和四张图。报告基准按训练集挑选的最强固定策略，列出所有种子及反例。对未通过正确性、丢失请求或剖析轮给出排除原因。
- [ ] 运行 `python -m pytest -q tests nanovllm-pd/tests`，在双卡机逐项检查硬件测试没有意外跳过。用 [实验手册第 6 节](A-EXPERIMENTS.md) 命令从原始记录生成报告，抽样手算一条失败和一条成功请求。
- [ ] 保存最终快照。用 [实验记录模板](LAB-NOTES.md) 回答“为什么会快、什么时候会慢、还有什么没验证”。只把有原始数据支持的结论写进简历。
