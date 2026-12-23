#!/usr/bin/env bash
# 停止所有由本目录脚本启动的 vLLM 实例（P/D 与 baseline）。
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$DIR/env.sh"

stop_tsv() {
  local file="$1"
  [[ -s "$file" ]] || return 0
  while IFS=$'\t' read -r pid role gpu port side log; do
    [[ -z "${pid:-}" ]] && continue
    echo "停止 pid=$pid role=$role port=${port:-?}"
    kill -TERM -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done < "$file"
  sleep 5
  while IFS=$'\t' read -r pid role gpu port side log; do
    [[ -z "${pid:-}" ]] && continue
    kill -KILL -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  done < "$file"
  rm -f "$file"
}

stop_tsv "$RUN_DIR/pids.tsv"

if [[ -s "$RUN_DIR/baseline.tsv" ]]; then
  stop_tsv "$RUN_DIR/baseline.tsv"
fi

# 兜底：清理占用我们端口的 vllm serve
for p in "$BASELINE_PORT" "$P_BASE_PORT" "$((P_BASE_PORT + 1))" "$((P_BASE_PORT + 2))" \
         "$D_BASE_PORT" "$((D_BASE_PORT + 1))" "$((D_BASE_PORT + 2))"; do
  pkill -f "vllm serve.*--port $p" 2>/dev/null || true
done

sleep 1
echo "剩余 vllm 进程："
pgrep -af "vllm serve" || echo "  无"
echo "GPU 显存："
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null || true
