#!/usr/bin/env bash
# 启动云端 P/D 实例（NixlConnector），支持 2 卡或 4 卡。
#
# 用法：
#   ./launch_pd.sh                               # 自动：2 卡→1P1D；4 卡→2P2D
#   ./launch_pd.sh --p-gpus 0   --d-gpus 1       # 2 卡 1P1D
#   ./launch_pd.sh --p-gpus 0,1 --d-gpus 2,3     # 4 卡 2P2D
#   ./launch_pd.sh --p-gpus 0   --d-gpus 1,2,3   # 4 卡 1P3D
#   ./launch_pd.sh --p-gpus 0,1,2 --d-gpus 3     # 4 卡 3P1D
#
# 选项：
#   --eager / --no-eager   覆盖 ENFORCE_EAGER
#   --force                已有实例时强制覆盖启动
#   --help
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$DIR/env.sh"

P_GPUS="${P_GPUS:-}"
D_GPUS="${D_GPUS:-}"
FORCE=0

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 && !/^#/ { exit }' "$0"
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --p-gpus) P_GPUS="$2"; shift 2 ;;
    --d-gpus) D_GPUS="$2"; shift 2 ;;
    --eager) ENFORCE_EAGER=1; shift ;;
    --no-eager) ENFORCE_EAGER=0; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if [[ -z "$P_GPUS" && -z "$D_GPUS" ]]; then
  if [[ "$GPU_COUNT" -eq 2 ]]; then
    P_GPUS=0; D_GPUS=1
  elif [[ "$GPU_COUNT" -ge 4 ]]; then
    P_GPUS=0,1; D_GPUS=2,3
  else
    echo "错误：至少需要 2 张 GPU，当前只有 $GPU_COUNT 张" >&2
    exit 2
  fi
  echo "自动拓扑：P=$P_GPUS D=$D_GPUS（检测到 $GPU_COUNT 张 GPU）"
fi
if [[ -z "$P_GPUS" || -z "$D_GPUS" ]]; then
  echo "错误：--p-gpus 与 --d-gpus 必须同时指定" >&2
  exit 2
fi

IFS=',' read -r -a P_LIST <<< "$P_GPUS"
IFS=',' read -r -a D_LIST <<< "$D_GPUS"
ALL_GPUS=("${P_LIST[@]}" "${D_LIST[@]}")
TOTAL_GPUS="${#ALL_GPUS[@]}"
if [[ "$TOTAL_GPUS" -eq 2 ]]; then
  if [[ "${#P_LIST[@]}" -ne 1 || "${#D_LIST[@]}" -ne 1 ]]; then
    echo "错误：2 卡只支持 1P1D，当前 P=${P_GPUS} D=${D_GPUS}" >&2
    exit 2
  fi
elif [[ "$TOTAL_GPUS" -ne 4 ]]; then
  echo "错误：需要 2 张或 4 张 GPU，当前 P=${P_GPUS} D=${D_GPUS}" >&2
  exit 2
fi
DUPS=$(printf '%s\n' "${ALL_GPUS[@]}" | sort | uniq -d)
if [[ -n "$DUPS" ]]; then
  echo "错误：GPU 重复分配: $DUPS" >&2
  exit 2
fi

for g in "${ALL_GPUS[@]}"; do
  if [[ ! "$g" =~ ^[0-9]+$ ]] || (( g < 0 || g >= GPU_COUNT )); then
    echo "错误：GPU 编号 $g 不存在（共 $GPU_COUNT 张）" >&2
    exit 2
  fi
done

if [[ -s "$RUN_DIR/pids.tsv" && "$FORCE" -ne 1 ]]; then
  echo "检测到已有实例（$RUN_DIR/pids.tsv）。先 ./stop_pd.sh，或加 --force 覆盖。" >&2
  exit 2
fi
rm -f "$RUN_DIR/pids.tsv"
: > "$RUN_DIR/pids.tsv"

port_in_use() {
  ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":$1$"
}
for i in "${!P_LIST[@]}"; do
  p=$((P_BASE_PORT + i))
  if port_in_use "$p"; then
    echo "错误：端口 $p 已占用" >&2
    exit 2
  fi
done
for i in "${!D_LIST[@]}"; do
  p=$((D_BASE_PORT + i))
  if port_in_use "$p"; then
    echo "错误：端口 $p 已占用" >&2
    exit 2
  fi
done

kv_config() {
  local role="$1"
  if [[ -n "${NIXL_TRANSFER_MODE:-}" ]]; then
    printf '{"kv_connector":"NixlConnector","kv_role":"%s","kv_connector_extra_config":{"transfer_mode":"%s"}}' \
      "$role" "$NIXL_TRANSFER_MODE"
  else
    printf '{"kv_connector":"NixlConnector","kv_role":"%s"}' "$role"
  fi
}

# Project-local workaround for vLLM 0.34.0 NixlConnector block-boundary crash
# (D prompt = P prompt + first token needs one extra trailing block).
if [[ "${NIXL_TRIM_EXTRA_DECODE_BLOCKS:-1}" == "1" ]]; then
  export PYTHONPATH="$DIR/nixl_patch${PYTHONPATH:+:$PYTHONPATH}"
fi

COMMON=(serve "$MODEL_PATH"
  --host 0.0.0.0
  --served-model-name "$MODEL_NAME"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-num-seqs "$MAX_NUM_SEQS"
  --tensor-parallel-size 1
  --tokens-only
  --disable-log-requests)
[[ "${ENFORCE_EAGER:-1}" == "1" ]] && COMMON+=(--enforce-eager) || true

launch_one() {
  local role="$1" gpu="$2" port="$3" side="$4" log="$5"
  local args=("${COMMON[@]}" --port "$port" --kv-transfer-config "$(kv_config "$role")")
  if [[ "$role" == "kv_producer" && -n "${P_MAX_NUM_BATCHED_TOKENS:-}" ]]; then
    args+=(--max-num-batched-tokens "$P_MAX_NUM_BATCHED_TOKENS")
  fi
  echo "启动 role=$role gpu=$gpu port=$port side=$side log=$log"
  CUDA_VISIBLE_DEVICES="$gpu" \
  VLLM_NIXL_SIDE_CHANNEL_HOST="$NIXL_HOST" \
  VLLM_NIXL_SIDE_CHANNEL_PORT="$side" \
    setsid nohup "$VLLM_BIN" "${args[@]}" > "$log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$pid" "$role" "$gpu" "$port" "$side" "$log" >> "$RUN_DIR/pids.tsv"
  echo "  pid=$pid"
}

echo "== 模型 $MODEL_PATH =="
echo "== dtype=$DTYPE max_model_len=$MAX_MODEL_LEN util=$GPU_UTIL eager=$ENFORCE_EAGER =="
echo "== NIXL transfer_mode=$NIXL_TRANSFER_MODE side_host=$NIXL_HOST =="

SIDE="$NIXL_BASE_PORT"
for i in "${!P_LIST[@]}"; do
  launch_one kv_producer "${P_LIST[$i]}" "$((P_BASE_PORT + i))" "$SIDE" \
    "$LOG_DIR/p${i}.log"
  SIDE=$((SIDE + 1))
done
for i in "${!D_LIST[@]}"; do
  launch_one kv_consumer "${D_LIST[$i]}" "$((D_BASE_PORT + i))" "$SIDE" \
    "$LOG_DIR/d${i}.log"
  SIDE=$((SIDE + 1))
done

wait_health() {
  local port="$1" log="$2" timeout="${3:-900}" start
  start=$(date +%s)
  while true; do
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      echo "  port $port healthy"
      return 0
    fi
    if (( $(date +%s) - start >= timeout )); then
      echo "  [FAIL] port $port 在 ${timeout}s 内未健康"
      echo "  ---- tail $log ----"
      tail -n 80 "$log" || true
      return 1
    fi
    sleep 2
  done
}

echo "== 等待健康检查（首次加载模型 + NIXL 初始化可能较慢）=="
FAILED=0
for i in "${!P_LIST[@]}"; do
  wait_health "$((P_BASE_PORT + i))" "$LOG_DIR/p${i}.log" || FAILED=1
done
for i in "${!D_LIST[@]}"; do
  wait_health "$((D_BASE_PORT + i))" "$LOG_DIR/d${i}.log" || FAILED=1
done

echo
echo "== 实例清单 =="
printf '%-8s %-12s %-5s %-6s %-8s %s\n' PID ROLE GPU PORT SIDE LOG
while IFS=$'\t' read -r pid role gpu port side log; do
  printf '%-8s %-12s %-5s %-6s %-8s %s\n' "$pid" "$role" "$gpu" "$port" "$side" "$log"
done < "$RUN_DIR/pids.tsv"

if [[ "$FAILED" -ne 0 ]]; then
  echo
  echo "有实例未健康。查看 $LOG_DIR/*.log；修复后先 ./stop_pd.sh 再重启。"
  exit 1
fi
echo
echo "启动完成。P: $(for i in "${!P_LIST[@]}"; do printf 'http://127.0.0.1:%s ' "$((P_BASE_PORT + i))"; done)"
echo "          D: $(for i in "${!D_LIST[@]}"; do printf 'http://127.0.0.1:%s ' "$((D_BASE_PORT + i))"; done)"
echo "下一步：python pd_client.py single --p-url ... --d-url ..."
