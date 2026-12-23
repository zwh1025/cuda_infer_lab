#!/usr/bin/env bash
# 一键实验：baseline 参考 → 启动 PD → 正确性 → 压测 → （可选）停止。
#
# 用法：
#   ./run_experiment.sh                              # 自动：2 卡→1P1D；4 卡→2P2D
#   ./run_experiment.sh --p-gpus 0 --d-gpus 1 --tag 1p1d --qps 2 --num-requests 100
#   ./run_experiment.sh --p-gpus 0,1 --d-gpus 2,3 --tag 2p2d --qps 2 --num-requests 100
#   ./run_experiment.sh --p-gpus 0 --d-gpus 1,2,3 --tag 1p3d --reuse-ref
#   ./run_experiment.sh --p-gpus 0,1,2 --d-gpus 3 --tag 3p1d --reuse-ref --keep
#
# 选项：
#   --reuse-ref        复用已有 baseline 参考（不重启 baseline）
#   --keep             结束后保留 PD 实例（默认停止）
#   --no-eager         关闭 --enforce-eager（稳定后再用）
#   --skip-bench       只跑正确性
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$DIR/env.sh"

P_GPUS=""
D_GPUS=""
TAG=""
QPS=2
NREQ=100
IN_MIN=128
IN_MAX=4096
OUT_MIN=128
OUT_MAX=512
INFLIGHT=16
CORRECT_TOKENS=64
REUSE_REF=0
KEEP=0
SKIP_BENCH=0
BASELINE_GPU="${BASELINE_GPU:-0}"
EAGER_FLAG="--eager"

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 && !/^#/ { exit }' "$0"
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --p-gpus) P_GPUS="$2"; shift 2 ;;
    --d-gpus) D_GPUS="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --qps) QPS="$2"; shift 2 ;;
    --num-requests) NREQ="$2"; shift 2 ;;
    --input-min) IN_MIN="$2"; shift 2 ;;
    --input-max) IN_MAX="$2"; shift 2 ;;
    --output-min) OUT_MIN="$2"; shift 2 ;;
    --output-max) OUT_MAX="$2"; shift 2 ;;
    --max-inflight) INFLIGHT="$2"; shift 2 ;;
    --correct-tokens) CORRECT_TOKENS="$2"; shift 2 ;;
    --reuse-ref) REUSE_REF=1; shift ;;
    --keep) KEEP=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --no-eager) EAGER_FLAG="--no-eager"; shift ;;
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

REF="$REPORT_DIR/ref-${CORRECT_TOKENS}.json"

IFS=',' read -r -a P_ARR <<< "$P_GPUS"
IFS=',' read -r -a D_ARR <<< "$D_GPUS"
if [[ -z "$TAG" ]]; then
  TAG="${#P_ARR[@]}p${#D_ARR[@]}d"
fi
P_URLS=""
for i in "${!P_ARR[@]}"; do
  P_URLS+="${P_URLS:+,}http://127.0.0.1:$((P_BASE_PORT + i))"
done
D_URLS=""
for i in "${!D_ARR[@]}"; do
  D_URLS+="${D_URLS:+,}http://127.0.0.1:$((D_BASE_PORT + i))"
done

cleanup_on_error() {
  echo
  echo "实验失败，停止所有实例。日志在 $LOG_DIR/。" >&2
  "$DIR/stop_pd.sh" || true
}
trap cleanup_on_error ERR

echo "== 停止残留实例 =="
"$DIR/stop_pd.sh" >/dev/null 2>&1 || true

if [[ "$REUSE_REF" -eq 1 ]]; then
  [[ -f "$REF" ]] || { echo "--reuse-ref 但参考不存在: $REF" >&2; exit 2; }
  echo "复用 baseline 参考: $REF"
else
  echo "== 启动 baseline（GPU $BASELINE_GPU）=="
  "$DIR/launch_baseline.sh" --gpu "$BASELINE_GPU"
  echo "== 生成 baseline 参考 =="
  "$PYTHON" "$DIR/pd_client.py" --model "$MODEL_NAME" --tokenizer "$TOKENIZER_PATH" \
    baseline --url "http://127.0.0.1:$BASELINE_PORT" \
    --prompt-lens 32,128,1024,4096 --max-tokens "$CORRECT_TOKENS" \
    --out "$REF"
  echo "== 停止 baseline =="
  "$DIR/stop_pd.sh" >/dev/null
fi

echo "== 启动 PD: P=$P_GPUS D=$D_GPUS tag=$TAG =="
"$DIR/launch_pd.sh" --p-gpus "$P_GPUS" --d-gpus "$D_GPUS" "$EAGER_FLAG"

echo "== 正确性（PD vs baseline 参考）=="
"$PYTHON" "$DIR/pd_client.py" --model "$MODEL_NAME" --tokenizer "$TOKENIZER_PATH" \
  correctness --reference "$REF" --p-urls "$P_URLS" --d-urls "$D_URLS" \
  --out "$REPORT_DIR/${TAG}-correctness.json"

if [[ "$SKIP_BENCH" -eq 0 ]]; then
  echo "== 压测: qps=$QPS n=$NREQ inflight=$INFLIGHT =="
  "$PYTHON" "$DIR/pd_client.py" --model "$MODEL_NAME" --tokenizer "$TOKENIZER_PATH" \
    bench --tag "$TAG" --p-urls "$P_URLS" --d-urls "$D_URLS" \
    --qps "$QPS" --num-requests "$NREQ" \
    --input-min "$IN_MIN" --input-max "$IN_MAX" \
    --output-min "$OUT_MIN" --output-max "$OUT_MAX" \
    --max-inflight "$INFLIGHT" \
    --slo-ttft "${SLO_TTFT_MS}" --slo-itl "${SLO_ITL_MS}" \
    --out "$REPORT_DIR/${TAG}.json"
fi

if [[ "$KEEP" -eq 0 ]]; then
  echo "== 停止 PD =="
  "$DIR/stop_pd.sh"
else
  echo "PD 实例保留运行；停止请执行 ./stop_pd.sh"
fi
echo "完成。结果在 $REPORT_DIR/"
