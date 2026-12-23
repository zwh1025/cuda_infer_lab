# 20261223 closeout 执行归档

> **公开副本说明**：本索引来自本地 closeout 归档；`01-freeze/` 至 `04-performance/` 的完整原始目录未随 Git 发布，公开副本只保留 `docs/FINAL-REPORT.md` 与 `reports/final/performance_step4/` 精选结果。


对应清单：`reports/dual-4090-a/20261222-closeout/README.md`（2026-12-22 结项清单）。  
服务器：`n1`；冻结 GPU 对：GPU0 `d8bd1cad-9b8b-d2ae-edbe-398c7b858ae5`，GPU1 `b44e8b04-f58a-d861-03ed-7a944c97145c`（driver 595.84）。

| 步骤 | 目录 | 内容 |
|---|---|---|
| 1 | `01-freeze/` | 冻结源码快照（SHA-256 `2c1bcbb...`）、环境/依赖、模型/tokenizer 哈希、GPU UUID、连接器/本地补丁哈希 |
| 2 | `02-correctness/` | 取消口径修复、活跃步去重修复；slots=2/chunk=2/CUDA 的 FIFO/RR 长输出 14 组合 + 混合长短 + 取消后继，全部通过；默认长输出与 metrics 测试通过 |
| 3 | `03-vllm-evidence/` | `start_server` 进程级 GPU 绑定+日志与物理 UUID 探针；W3 Qwen3-0.6B 10 长度（含 63/64/65/4096/强制回退）实际加载证据；Qwen2.5-7B 双副本 vs NIXL 1P1D 固定轨迹服务对照 |
| 4 | `04-performance/` | 校准 + 受控性能实验；最终报告 `README.md`、`results_summary.json`、`code_params_manifest.json`、`reproduce.sh`、三张图（`figures/`） |
| 结项报告 | `FINAL-REPORT.md` | 项目完整最终结项报告：3050/4090 单卡 → 双卡 7B 服务线 → 双卡 0.6B 自研方向 A → review 修复 → closeout Step1–4，按“发现问题-解决-结果”叙述 |

说明：

- Step 3 vLLM W3 使用 Qwen3-0.6B，单列，不参加 Qwen2.5-7B 服务排名；自研 `PinnedTCPConnector` 未用于 7B 排名。
- Step 4 正式服务样本因时间预算为 **60 请求/seed/load（非 500）**，仅保留混合 M 负载；B 轨迹仅做 20 请求小样本校准；详见 `04-performance/README.md` 第 0 节。
- 四卡配比、共享内存新后端、FP8、V3 自适应、GEMM 不在本轮范围；本地 NIXL patch 不计作上游贡献。
