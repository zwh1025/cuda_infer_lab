# A · 从第一天到最终消融的实验手册

[路线与进度](README.md) · [执行清单](2026-12-21-adaptive-kv.md) · [单轮记录模板](LAB-NOTES.md)

所有 Bash 命令从 Linux 仓库根目录开始（CUDA 笔记里的微基准另有 cd 指令），在目标机器已配置的 Python 环境下操作。第 1 节只用标准库，可立刻运行。第 2 节用现有脚本检查双卡服务器。第 3–7 节是后续开发和实验约定。不要直接覆盖旧的 W5 文件。

## 1. 先复核旧数据，不需要 GPU

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path('reports/cloud-4090d-single-20261220/reports/W5/w5-ratio-1to1.json')
j = json.loads(p.read_text(encoding='utf-8'))
rows = {int(r['req_id']): r for r in j['results']}
for i in [7, 20]:
    r = rows[i]
    print(i, r['pulled_blocks'], round(r['import_ms'], 2),
          len(r['tokens']), len(r['itl_ms']))
good = [r for r in rows.values() if not r['error'] and
        r['ttft_ms'] <= j['slo_ttft_ms'] and
        max(r['itl_ms'], default=0) <= j['slo_itl_ms']]
share = sum(rows[i]['import_ms'] for i in range(6, 12)) / sum(r['import_ms'] for r in rows.values())
print('ratio', round(rows[7]['import_ms'] / rows[20]['import_ms'], 1))
print('share', f'{share:.1%}')
print('legacy_good', len(good), 'import_gt_limit',
      sum(r['import_ms'] > j['slo_itl_ms'] for r in good))
assert len(rows) == 24 and len(good) == j['slo_pass'] == 20
PY
```

预期看到两个请求各 7 块、1271.84 与 24.72 ms、各 24 个 token 但只有 22 个间隔。比值约 51.4，6–11 号累计占 86.3%，旧口径通过的 20 条中有 12 条导入阶段本身超过 50 ms。`import_ms` 缺少 D 的第一次实际生成与精确的用户接收时刻，不要把它直接当成首二间隔去发布“修正后 Goodput”。

## 2. 双卡服务器上的起步检查

先确认是同一台主机、当前环境确实可见两张目标卡。以下示例假设模型放在 `$HOME/models/Qwen3-0.6B`，按实际位置调整。先激活现有虚拟环境。若服务器已经分配了 CUDA_VISIBLE_DEVICES，只用分配范围内的卡，设备序号按当前进程可见列表解释。

```bash
set -o pipefail
export MODEL_PATH="$HOME/models/Qwen3-0.6B"
export TOKENIZER_PATH="$MODEL_PATH"
export MODEL_NAME=qwen3-0.6b
export MAX_MODEL_LEN=4096
export RUN_ROOT="$PWD/reports/dual-4090-a/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_ROOT"
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv | tee "$RUN_ROOT/gpu.csv"
nvidia-smi topo -m | tee "$RUN_ROOT/topology.txt"
python - <<'PY' | tee "$RUN_ROOT/torch.txt"
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.device_count())
assert torch.cuda.device_count() >= 2
for a,b in [(0,1),(1,0)]:
    print(a, torch.cuda.get_device_name(a), 'peer', b, torch.cuda.can_device_access_peer(a,b))
PY
bash cloud/check_env.sh 2>&1 | tee "$RUN_ROOT/check-env.log"
python -m pip freeze > "$RUN_ROOT/packages.txt"
```

检查每一步输出和错误，尤其是 `check_env.sh` 输出里的 `[FAIL]`，管道最后一个程序成功不等于整段通过。检查 `nvcc --version`、`nsys --version` 和 `ncu --version`，保存实际可用工具。NIXL 缺失只影响该对照组。模型路径、工具链和用户目录不要写死到源文件。

**检查通过的证据**　启动自研 1P1D 后，两个 Worker 分别上报 PID、CUDA 逻辑设备、GPU UUID、模型名、dtype、KV shape 和每块字节数。用 `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv` 交叉核对。即使支持 peer access，也单独测实际路径和带宽。当前自研路径用本机主机内存和 TCP，NIXL 以日志为准。

## 3. 统一计时，先确定“快”指什么

同机记录 `time.monotonic_ns()`，原始值保留整数。CPU、CUDA 事件、客户端接收三条时间线分开。GPU Event 只在相同设备的有效事件之间相减。父进程收到逐 token 消息是自研引擎的观察边界，vLLM HTTP 客户端收到 SSE 是另一种边界。跨框架对照最好让自研引擎也经同一客户端和流式网关，未统一前分表。

| 记号 | 计算方式 | 含义 |
|---|---|---|
| `a, s, t[i], f` | 计划到达、实际提交、观察到第 i 个 token、终态时间 | 所有请求保留原定到达，含失败和超时 |
| 主 TTFT | `t[1]-a` | 包含客户端在途上限造成的排队。另报 `t[1]-s` |
| 首二间隔 | `t[2]-t[1]` | 已出现第一个 token 后等多久，也记作 `first_gap_ms` |
| 第二 token 到达 | `t[2]-a` | 防止仅改变首 token 发送时刻造成假改进 |
| 完整 ITL | `t[i]-t[i-1]`，i=2…N | 24 个输出必须有 23 个间隔 |
| 稳态 ITL | 同上，i=3…N | 与首二间隔分列，避免掩盖迁移成本 |
| E2E | `f-a`，另记最后 token 时刻 | 包含排队和结束处理 |
| 通过条件 | 无错且输出完整，TTFT ≤ 1000 ms，完整 ITL 最大值 ≤ 50 ms | 固定输出且忽略 EOS 的首版规则，N=1 时只判 TTFT |
| Goodput | 通过请求数 / 从计划开始至全部终止的秒数 | 失败、超时保留在总数与墙钟中，另报完成率和请求吞吐 |

输出 N=0 是错误。缺 token、重复序号、非单调时钟、流中断或非流式降级均记为不可通过，单独计数。若一次 SSE 包含多个 token，只知道该组共同到达时间，记录 `event_size` 和成组率，区分事件间隔和真实逐 token 间隔。正式逐 token 对照要求一事件一 token，合包无法消除时单列事件级报告。两个客户端统一解析和缓冲策略，不用 0 ms 填充未知间隔。

**必须记录的事件**　`arrive, submit, prefill_begin, first_ready, token_received, import_enqueue, grant, pack_begin/end, d2h_done, publish, recv_begin/end, h2d_done, scatter_done, decode_ready, decode_step_begin/end, release, finish/error`。每行附 `run_id, rid, epoch, worker, clock, ts_ns, token_index, chunk_start, chunk_count, bytes, batch_size, queue_depth, slot_id`，不适用字段置空。CUDA 异步提交与完成分开。服务端得到 token 和父进程实际收到 token 分开。

**示例**　令计划到达为 0 ms，提交为 20 ms，观察到 `[80, 170, 190]` ms。主 TTFT 为 80 ms，服务 TTFT 为 60 ms，完整 ITL 为 `[90,20]`，原 D 内部 ITL 只有 `[20]`。严格服务目标应判失败。改成 `[80,130,180]` 时刚好通过。

## 4. 用最少的实验找瓶颈

1. **冷启动与预热。** 单列首次请求。依次覆盖 1/4/8 运行中序列和短、中、长样本，重复到连续三个窗口的单步中位数变化均小于 5% 或达到 10 个窗口，每窗口 32 步。未稳定要标注。预热的输入与正式轨迹不共享首块。
2. **同样的 7 块。** 固定 448 token 输入，比较空载、4 条已有流、8 条已有流。各组重复至少 30 次，分别画队列等待、接收、写回、首次解码。若形成尖峰，取一个慢请求和一个快请求的时间线。
3. **长后短。** 让一个 3072 token 请求已开始搬运，再注入 3 个 128 token 请求的导入任务。用固定导入队列回放隔离传输调度，再用真实到达序列验证。报告长请求完成时间、短请求等待、最大无服务时间。
4. **受控干扰。** 固定已有流，依次跑无注入、仅 TCP 接收、增加 H2D、增加 Scatter。用独立预分配的测试页，禁止写入活跃序列。相同 batch 下随机交替试验，保存已有流步长增量和新请求导入耗时两张表。
5. **判定。** 若只有冷启动异常，重新预热后再比较。若等待占主要时间，先做 RR。若写回抬高已有流尾延迟，继续双缓冲和 V3。若所有策略接近，保留负结果和测量误差。

## 5. 工作负载和公平对照

主模型先用 Qwen3-0.6B 验证，再按显存选择同架构更大模型。当前自研 [ModelRunner](../../../../nanovllm-pd/nanovllm/engine/model_runner.py) 构造 `Qwen3ForCausalLM`，不要直接拿 vLLM Qwen2.5-7B 对比自研 Qwen3 的绝对性能。所有正式对照固定模型权重版本、tokenizer、dtype、相同输出预算、请求到达时间、预热方式及 SLO。记录各系统可用 KV 容量和实际批量，公开不能统一的设置。

| 轨迹 | 输入 / 输出，单位 token | 检查目的 |
|---|---|---|
| S 短交互 | 128 / 64 | 控制额外调度开销 |
| L 长输入 | 3072 / 128 | 单次传输和排队上界 |
| M 长短混合 | 80% 为 128 / 64，20% 为 3072 / 128 | 检验队头阻塞和长请求公平性 |
| B 突发 | 保持 M 的内容，每 10 秒前 2 秒使用 3 倍到达率，其余 8 秒为 0.5 倍 | 检验反馈滞后与恢复 |
| P 共享前缀 | 1024 公共 + 128 独有 / 128，另跑独有输入组 | 检验缓存命中改变有效传输量时的策略 |

- 先生成 `trace.jsonl`，每条保存 `rid, arrival_ns, input_ids, max_tokens, workload, seed`，记录 SHA-256。所有策略复用同一文件，P 组外检查首块唯一，不能只重复一段短语料。每条输入加输出不超过 4096。V0 默认先用 S/L/M/B，P 组启用前完成引用计数和前缀有效性检查。
- 先以并发 1/4/8 摸底。从 0.5 QPS 倍增到 V0 出现明显积压或达标率跌破 90%，选最后一个稳定点 q，正式对照取 0.5q、q、1.25q。首档就超限则向下折半。全程不丢弃计划到达过早的请求。资源不足显式排队或超时，不能悄悄降低实际到达率。
- 快速检查每组 30 请求。正式实验先聚焦 M、B 两条轨迹，每组至少 500 请求，使用 3 个配对种子 11/23/47，各配置顺序轮换。样本有限时报告各轮值、中位数与范围，不据少数极端点宣称稳定的 p99.9 改善。
- 种子 0 和独立标定轨迹用于调整固定块数、估算代价表。正式轨迹上固定配置。先比较 V0/V1b/V2b/V3，再围绕变化最大的场景补齐 [消融版本](A-DESIGN.md)。保留表现最好的固定块数作为强对照。
- 同资源外部对照为**两张卡各一个完整 vLLM 实例**（最少在途请求优先，平局轮转）与 **vLLM NIXL 1P1D**。单实例仅作参考。`cloud/launch_baseline.sh` 默认共用 PID 文件，双副本用不同 `RUN_DIR`、`LOG_DIR` 和端口。vLLM 和自研引擎分轮独占两卡。连接器或模型不兼容时标记缺测。
- 按请求类别报告成功率、通过率、首二间隔 p50/p99、稳态 ITL p99、请求级最大 ITL 的 p99、长请求最大等待和总吞吐。区分所有 token 的合并分布和每请求分位数。分位数用排序后第 `ceil(p*n)` 个样本（从 1 起算），无样本记 null。

## 6. 完成对应任务后的命令约定

以下参数需按执行计划实现，当前脚本还不能接收它们。继续使用第 2 节的 `MODEL_PATH` 和 `RUN_ROOT`。标定文件来自任务 8，轨迹生成和整体验收命令来自任务 9–10。示例 QPS=1 只为快速检查。

```bash
export PYTHONPATH="$PWD/nanovllm-pd:$PWD/vllm-lab:$PWD"
python bench/pd_trace.py --workload M --seed 11 --requests 30 --qps 1 \
  --out "$RUN_ROOT/mix.jsonl"
python nanovllm-pd/pd_bench.py --tag v0 --model "$MODEL_PATH" --p-device 0 --d-device 1 \
  --trace "$RUN_ROOT/mix.jsonl" --policy fifo --chunk-blocks 0 --slots 1 \
  --backend torch --out-dir "$RUN_ROOT/v0"
python nanovllm-pd/pd_bench.py --tag v3 --model "$MODEL_PATH" --p-device 0 --d-device 1 \
  --trace "$RUN_ROOT/mix.jsonl" --policy adaptive --chunk-blocks 8 --slots 2 \
  --backend cuda --calibration "$RUN_ROOT/calibration.json" --out-dir "$RUN_ROOT/v3"
python bench/pd_compare.py --runs "$RUN_ROOT/v0" "$RUN_ROOT/v3" --out "$RUN_ROOT/summary.md"
```

短程定位时，给已能正常运行的基准加 [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) 前缀。确认报告包含两个 Worker 的 CUDA 上下文和 NVTX 区间。若报告只有父进程，先检查子进程采集设置。

```bash
nsys profile --trace=cuda,nvtx,osrt -o "$RUN_ROOT/v1-profile" \
  python nanovllm-pd/pd_bench.py --tag v1-profile --model "$MODEL_PATH" \
  --p-device 0 --d-device 1 --trace "$RUN_ROOT/mix.jsonl" --policy rr \
  --chunk-blocks 2 --slots 1 --backend torch --out-dir "$RUN_ROOT/v1-profile-run"
```

## 7. 归档与结论

每次实验使用独立 `reports/dual-4090-a/<run_id>/`。根目录放环境、校准、轨迹、摘要和复盘。每个版本子目录保留 `config.json`、`events.jsonl`、`requests.jsonl`、`metrics.json`、`decisions.jsonl`。记录代码快照或提交号、每条运行命令、队列上限、内存预算和错误原因。不要将性能剖析轮混进正式压测。

建议至少交付四张图：① 同请求的跨进程时序，② 固定分块大小与两类尾延迟，③ 各方案 Goodput 随 QPS 的变化，④ 长短请求各自的超限率和最大等待。标清样本数、模型、设备、吞吐单位和版本。

**预先约定判据**　先满足逐 token 正确、无重复写回、无资源泄漏和无永久饥饿。建议把“值得默认启用”定为 M/B 预先选定负载上，相比最强固定策略的配对 Goodput 提升中位数至少 5%，且长请求 p99 首二间隔与轻载吞吐各自劣化不超过 5%。单列所有种子，方向不一致就追加样本或写为不确定；基线为 0 时只报绝对差。这是建议的工程选择标准，不是实测结果或显著性检验。
