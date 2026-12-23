# A · 亲手写一对 Paged KV Gather / Scatter 算子

[返回路线](README.md) · [执行任务 6–7](2026-12-21-adaptive-kv.md) · [实验记录](LAB-NOTES.md)

**交付目标**　把分散在不同物理页的 KV 按给定逻辑顺序打包到连续 GPU 工作区，在另一张卡上按另一组物理页号写回。保持模型、注意力实现和调度策略不变，让这对算子的收益可以单独测出来。以下源码路径和命令属于后续开发。

## 1. 先在纸上走一次地址映射

现有 [ModelRunner.allocate_kv_cache](../../../../nanovllm-pd/nanovllm/engine/model_runner.py) 使用连续布局。以单个 Worker 的本地 KV head 数计算。

| 张量 | shape，按 C 连续布局 | 含义 |
|---|---|---|
| `cache` | `[2,L,N,B,H,D]` | K/V、层、物理块、块内 token、KV head、head_dim |
| `ids` | `[C]` | 当前传输片段对应的物理块号，CUDA int64 |
| `packed` | `[C,2,L,B,H,D]` | 片段内第 j 个逻辑块的全部层，按块连续 |
| `host_slot` | 和 `packed` 相同 | 页锁定主机缓冲，按实际 C 取连续视图 |

例如一个请求的 P 块表是 `[9,2,7,3]`，D 块表是 `[5,4,1,8]`。传逻辑区间 `[1,3)` 时，Gather 读 `[2,7]`，Scatter 写 `[4,1]`。两张卡之间只约定逻辑顺序和内容。不可直接把 P 页号拿给 D 使用。

令 `S=B*H*D`，`u` 为块内元素线性下标，`kv` 取 0 或 1，`l` 为层号。手算并实现下面的映射，地址乘法用 64 位。

```text
physical = ((kv * L + l) * N + ids[j]) * S + u
wire     = ((j * 2 + kv) * L + l) * S + u
```

第一版传完整物理块。最后一块只有 `valid_tokens` 个有效位置时，传输前把无效尾部清零，不能把未初始化显存发出。写回只改变目标页，未使用尾部保持为零。后续首个生成 token 写入正确偏移，不能覆盖原 Prompt 的有效 KV。基准中区分实际传输字节和有效字节。

每逻辑块字节数 `2*L*B*H*D*element_size`。旧实验 L=28、B=64、H=8、D=128、每个元素 2 B，结果为 7 MiB。8 块等于 56 MiB。一个端点两个槽，若每槽各有一份 GPU 和 host 缓冲，则每端额外需要 112 MiB 显存及 112 MiB 锁页内存。切模型时按实际 tensor 重新计算，页表、事件、模型工作区另计。

## 2. 先写参考实现，再写 Kernel

拟新增 `nanovllm-pd/kv_ops/`。先只做单卡设备内映射，测试通过再接传输线程。

| 文件 | 责任 |
|---|---|
| `reference.py` | 用 PyTorch 定义字节级语义，作为正确性和性能对照 |
| `__init__.py` | 暴露相同签名的 `pack_into`、`unpack_into`，由显式 backend 选实现 |
| `csrc/bindings.cpp` | 检查 device、dtype、shape、连续性和容量，获取当前 CUDA 流，向 Python 注册两个入口 |
| `csrc/kv_move.cu` | 实现标量和向量化 Gather / Scatter Kernel，检查启动错误 |
| `bench_kv_ops.py` | 固定输入与索引，分别测算子、复制和整条通道 |

```python
# 参考语义，最后一个块按 valid_last 清尾。生产路径的输出由调用方提前分配。
packed = cache.index_select(2, src_ids).permute(2, 0, 1, 3, 4, 5).contiguous()
if packed.shape[0] and valid_last < cache.shape[3]:
    packed[-1, :, :, valid_last:, :, :] = 0
dst.index_copy_(2, dst_ids, packed.permute(1, 2, 0, 3, 4, 5))
```

`valid_last` 是**当前分块尾页**内的有效 token 数，只有包含 Prompt 最后一页的分块才可能小于 B。整页为 B，空片段直接返回。Gather 允许重复读取，Scatter 的目标页不允许重复。先在 CPU 块表上验证范围与唯一性，再提交 GPU，避免在热路径把索引拷回 CPU。公开包装函数对不受信任的独立 GPU 索引走验证路径，基准分列检查成本。

建议用 [PyTorch C++ Extension](https://docs.pytorch.org/docs/2.14/cpp_extension.html) 提供的 `load` 先构建一个可独立导入的扩展。编译和首次加载在正式计时前完成。记录工具链、GPU 架构、编译选项、扩展构建时间和源文件摘要。不要把编译耗时算进某个策略的稳态延迟。

### 分三次手写

1. **K0 标量版。** 每个 CTA 处理一个 `(j,kv,l)` 下的一段连续元素，先用 256 线程做起点。根据 `S` 切多个 tile，连续线程访问连续的 `u`。注意 64 位地址和最后一个 tile 的边界。输入输出不得别名。
2. **K1 向量化版。** 仅当两端地址、行步长与片段边界满足 16 B 对齐时一次搬 16 B，半精度下是 8 个元素。余数、偏移视图和不满足对齐的段回退标量。逐页检查最后有效行，避免先读未初始化尾部再清零。
3. **K2 形状分派。** 用独立标定集按块数、页连续度、dtype 选择 torch / K0 / K1。测不到稳定收益就保留最简单实现。若 P 的页连续，增加连续复制基线，以免将本可省去的打包算作优化收益。

这类算子主要搬运数据。优先解释读写合并、额外显存流量与启动次数。先用 [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) 的带宽和传输分析方法验证瓶颈，再决定是否要做额外优化。

## 3. 两槽异步流水

```text
P 计算流    Prefill → record(source_ready)
P 传输流    wait(source_ready) → pack(A) → D2H(A) → record(tx_ready_A) → pack(B) …
P 网络线程  tx_ready_A 完成后发布 A，发送期间不复用 A
D 网络线程  接收 A 到 host_A，随后仅在另有空槽时接收 B
D 传输流    H2D(A) → unpack(A) → record(dst_ready_A)
D 计算流    继续现有 Decode，满足全部目标页就绪条件后才加入新请求
```

- CUDA Event 只处理本进程本设备的依赖。跨进程用消息、序号和 ACK。CPU 读 D2H 结果前检查对应事件完成，网络接收完成后才发起 H2D。
- `FREE → RESERVED → COPYING → READY → IN_USE → FREE`。每槽有独立 pinned tensor、device tensor、事件和递增 generation。引用随槽保持到最后一个消费者结束，迟到的 ACK 不得释放同名新槽。
- 对 PyTorch 非默认流，按 [CUDA 语义文档](https://docs.pytorch.org/docs/2.14/notes/cuda.html) 管理流间依赖和张量寿命。用长期持有的池或适当的 `record_stream` 防止分配器提前复用。C++ 扩展要在调用方当前设备和当前流启动。
- 首版允许同一时刻 A 在写回、B 在网络接收。若上游一直等 A 的最终 ACK 才发 B，就算分配两个槽也没有重叠。用 Nsight 时间线确认并行区间。不能靠删掉 `synchronize()` 来证明异步正确。
- 正常路径禁止每块全设备同步。测试收尾、测量边界和异常排空可以同步，显式标注。分块未全部完成时，D 仍必须能服务已经就绪的请求。

## 4. 验收与测量

| 测试 | 输入 | 应看到的结果 |
|---|---|---|
| 极小可手算 | L=2、N=10、B=3、H=1、D=5，张量填递增编号 | 每个地址与手算一致，触发标量尾部 |
| 真实形状 | 由运行时读取，C=1/2/4/8，顺序与乱序页表 | FP16、BF16 与参考逐字节一致，包含正负零及 NaN 位型 |
| 边界 | Prompt=1/63/64/65/127/128/129，C=0，最后一块不满 | 只清空有效区之外的尾部，未选页哨兵不变 |
| 非法输入 | 页号负数、越界、重复目标、错误设备、错误 dtype、非连续张量、容量不足 | 包装层拒绝且目标未改变，零块合法空操作 |
| 异步压力 | 非默认流交替槽、乱序完成、取消、旧 ACK，至少 1000 轮随机块表 | 无提前复用、无串请求、资源最终归零 |
| 模型回归 | 相同 Prompt、种子、确定性 greedy，固定输出 1/2/16/128 | 输出数量正确，报告首个不一致位置；不一致前不作性能结论 |

**任务 6–7 完成后**，在仓库根目录运行以下命令。先确认本机有相应工具，再用短样本做性能剖析。

```bash
cd nanovllm-pd
python -m pytest -q tests/test_kv_ops.py tests/test_pipeline.py
compute-sanitizer --tool memcheck --error-exitcode 1 python -m pytest -q tests/test_kv_ops.py -k small
python bench_kv_ops.py --backend torch,cuda --blocks 1,2,4,8 --order shuffled --warmup 30 --repeats 200
ncu --set full --kernel-name 'regex:.*kv_(pack|unpack).*' --launch-count 2 \
  python bench_kv_ops.py --backend cuda --blocks 4 --order shuffled --warmup 2 --repeats 3
```

以 [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) 的 memcheck 检查非法访问，以 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) 看访存、DRAM 读写量、寄存器、活跃 warp 和启动规模。若硬件计数器权限不可用，先提交事件计时和正确性，明确记录缺项。

计时分三层。第一层用同一设备、同一流上的事件测单个算子，并列出为索引准备、临时分配付出的 CPU 成本。第二层测 Pack 到 Scatter 完成的墙钟时间。第三层测完整请求和已有流。正式压测关闭 profiler，保留轻量事件。

- 单个 Pack 或 Unpack 的逻辑有效带宽按 `2 × payload_bytes / kernel_seconds / 1e9` 计算，包含一次读和一次写。实际 DRAM 字节由计数器另报。
- 端到端搬运带宽按 `payload_bytes / elapsed_seconds / 1e9` 计算。重叠区间不能把各阶段用时直接相加。
- 对 1/2/4/8 块分别画“单次启动数、耗时、有效带宽”和“真实请求 ITL”两张图。若 Kernel 提速而系统不变，检查 CPU 提交、TCP、复制和排队占比。这本身就是有价值的实验结论。
