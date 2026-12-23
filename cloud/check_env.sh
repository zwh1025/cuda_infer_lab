#!/usr/bin/env bash
# 云端环境自检：GPU/拓扑/vLLM/NIXL/模型/端口/磁盘。
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$DIR/env.sh"

ok()   { printf "  [OK]   %s\n" "$*"; }
warn() { printf "  [WARN] %s\n" "$*"; }
fail() { printf "  [FAIL] %s\n" "$*"; FAILED=1; }
FAILED=0

echo "== GPU =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
  if [[ "$GPU_COUNT" -ge 2 ]]; then
    ok "GPU 数量 $GPU_COUNT（2 卡可跑 1P1D）"
  else
    fail "只看到 $GPU_COUNT 张 GPU，PD 至少需要 2 张"
  fi
  if [[ "$GPU_COUNT" -lt 4 ]]; then
    warn "不足 4 张：2P2D/1P3D/3P1D 配比实验暂不可用"
  fi
  echo "-- 拓扑（确认 4090 是否有 NVLink/P2P）--"
  nvidia-smi topo -m 2>/dev/null || warn "nvidia-smi topo 不可用"
else
  fail "找不到 nvidia-smi"
fi

echo "== Python / vLLM / NIXL =="
if command -v "$PYTHON" >/dev/null 2>&1; then
  "$PYTHON" - <<'PY'
import importlib, sys
print("  python", sys.version.split()[0])
for m in ("torch", "vllm", "nixl"):
    try:
        mod = importlib.import_module(m)
        print(f"  {m} {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        print(f"  [FAIL] import {m}: {type(e).__name__}: {e}")
PY
else
  fail "找不到 python: $PYTHON"
fi

echo "== 模型 =="
if [[ -d "$MODEL_PATH" ]]; then
  for f in config.json tokenizer_config.json; do
    [[ -f "$MODEL_PATH/$f" ]] && ok "$MODEL_PATH/$f" || fail "缺少 $MODEL_PATH/$f"
  done
  ls "$MODEL_PATH"/*.safetensors >/dev/null 2>&1 && ok "safetensors 存在" || fail "没有 safetensors"
else
  fail "MODEL_PATH 不存在: $MODEL_PATH"
fi

echo "== 端口 =="
PORTS=("$BASELINE_PORT" "$P_BASE_PORT" "$((P_BASE_PORT + 1))" "$D_BASE_PORT" "$((D_BASE_PORT + 1))" \
       "$NIXL_BASE_PORT" "$((NIXL_BASE_PORT + 1))" "$((NIXL_BASE_PORT + 2))" "$((NIXL_BASE_PORT + 3))")
for p in "${PORTS[@]}"; do
  if ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":$p$"; then
    warn "端口 $p 已被占用"
  else
    ok "端口 $p 空闲"
  fi
done

echo "== 资源 =="
free -h | awk 'NR<=2'
df -h "$CLOUD_DIR" | tail -1
echo

if [[ "$FAILED" -ne 0 ]]; then
  echo "自检有 FAIL，先修好再启动。"
  exit 1
fi
echo "自检通过。提示：首次运行建议 ENFORCE_EAGER=1。"
