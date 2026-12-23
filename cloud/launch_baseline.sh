#!/usr/bin/env bash
# 启动单实例 baseline（无 connector），用于生成正确性参考和单实例性能基线。
#
# 用法：
#   ./launch_baseline.sh                 # GPU 0, port 8000
#   ./launch_baseline.sh --gpu 1 --port 8000
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$DIR/env.sh"

GPU="${BASELINE_GPU:-0}"
PORT="$BASELINE_PORT"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    -h|--help)
      awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 && !/^#/ { exit }' "$0"
      exit 0 ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

if [[ -s "$RUN_DIR/baseline.tsv" ]]; then
  echo "baseline 已在运行（$RUN_DIR/baseline.tsv）。先 ./stop_pd.sh。" >&2
  exit 2
fi
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":$PORT$"; then
  echo "端口 $PORT 已占用" >&2
  exit 2
fi

ARGS=(serve "$MODEL_PATH"
  --host 0.0.0.0
  --served-model-name "$MODEL_NAME"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-num-seqs "$MAX_NUM_SEQS"
  --tensor-parallel-size 1
  --tokens-only
  --disable-log-requests
  --port "$PORT")
if [[ "${ENFORCE_EAGER:-1}" == "1" ]]; then
  ARGS+=(--enforce-eager)
fi
if [[ -n "${P_MAX_NUM_BATCHED_TOKENS:-}" ]]; then
  ARGS+=(--max-num-batched-tokens "$P_MAX_NUM_BATCHED_TOKENS")
fi

LOG="$LOG_DIR/baseline.log"
echo "启动 baseline: gpu=$GPU port=$PORT log=$LOG"
CUDA_VISIBLE_DEVICES="$GPU" \
  setsid nohup "$VLLM_BIN" "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
PID=$!
printf '%s\tbaseline\t%s\t%s\t-\t%s\n' "$PID" "$GPU" "$PORT" "$LOG" > "$RUN_DIR/baseline.tsv"
echo "pid=$PID"

START=$(date +%s)
while true; do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "baseline healthy: http://127.0.0.1:$PORT"
    exit 0
  fi
  if (( $(date +%s) - START >= 900 )); then
    echo "[FAIL] baseline 900s 内未健康，tail $LOG:" >&2
    tail -n 80 "$LOG" >&2 || true
    exit 1
  fi
  sleep 2
done
