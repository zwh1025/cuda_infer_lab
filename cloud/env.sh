#!/usr/bin/env bash
# 云端 4×4090 PD 实验的公共环境变量。
# 用法：source env.sh   （其他脚本会自动 source）
#
# 所有变量都可以在 source 之前用环境变量覆盖，例如：
#   MODEL_PATH=/data/Qwen2.5-7B-Instruct ./launch_pd.sh ...

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- 模型 ----
export MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen2.5-7B-Instruct}"
export MODEL_NAME="${MODEL_NAME:-qwen2.5-7b}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-$MODEL_PATH}"
export DTYPE="${DTYPE:-bfloat16}"

# ---- vLLM ----
export VLLM_BIN="${VLLM_BIN:-vllm}"
export PYTHON="${PYTHON:-python}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
export GPU_UTIL="${GPU_UTIL:-0.85}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
# 首次调试建议 1（省显存、好排错）；稳定后设 0 跑性能
export ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
# 只对 P 生效；留空则用 vLLM 默认
export P_MAX_NUM_BATCHED_TOKENS="${P_MAX_NUM_BATCHED_TOKENS:-}"

# ---- 端口 ----
export P_BASE_PORT="${P_BASE_PORT:-8100}"
export D_BASE_PORT="${D_BASE_PORT:-8200}"
export BASELINE_PORT="${BASELINE_PORT:-8000}"
# 每个实例一个唯一的 side-channel 端口
export NIXL_BASE_PORT="${NIXL_BASE_PORT:-5601}"
# 单机用 127.0.0.1；多机时改成节点可被对端访问的 IP
export NIXL_HOST="${NIXL_HOST:-127.0.0.1}"
# pull（默认）或 push
export NIXL_TRANSFER_MODE="${NIXL_TRANSFER_MODE:-pull}"

# ---- 目录 ----
export LOG_DIR="${LOG_DIR:-$CLOUD_DIR/logs}"
export RUN_DIR="${RUN_DIR:-$CLOUD_DIR/run}"
export REPORT_DIR="${REPORT_DIR:-$CLOUD_DIR/reports}"
mkdir -p "$LOG_DIR" "$RUN_DIR" "$REPORT_DIR"

# ---- SLO（压测用） ----
export SLO_TTFT_MS="${SLO_TTFT_MS:-1000}"
export SLO_ITL_MS="${SLO_ITL_MS:-50}"
