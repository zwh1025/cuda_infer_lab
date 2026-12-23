# 复现入口（Step 4 受控性能实验）
# 在仓库根目录、目标服务器 .venv 与两张 4090 上执行。
# 所有脚本均使用固定轨迹与归档输出目录；不覆盖历史 20261222-* 归档。
set -euo pipefail
ROOT="$HOME/cuda-infer-lab"
cd "$ROOT"
source .venv/bin/activate
export CUDA_HOME="$HOME/cuda-shim"
export PATH="$CUDA_HOME/bin:/usr/local/cuda-13.0/bin:$PATH"
export PYTHONPATH="$ROOT:$ROOT/nanovllm-pd:$ROOT/vllm-lab"
BASE="reports/dual-4090-a/20261223-closeout/04-performance"

echo "== 1. 生成校准与正式固定轨迹 =="
bash "$BASE/prepare_calibration_traces.sh"
bash "$BASE/prepare_formal_traces.sh"

echo "== 2. 7B 服务校准（M/B x qps 0.5/1/2, seed 11, n=20） =="
bash "$BASE/run_7b_suite.sh" replica \
  "$BASE/calibration_replica.tsv" "$BASE/calibration/replica"
bash "$BASE/run_7b_suite.sh" pd \
  "$BASE/calibration_pd.tsv" "$BASE/calibration/pd"

echo "== 3. 7B 正式服务对照（M only, qps 0.5/2, seeds 11/23/47, n=60） =="
bash "$BASE/run_7b_suite.sh" replica \
  "$BASE/formal_replica_q2.tsv" "$BASE/formal/replica_M_q2"
bash "$BASE/run_7b_suite.sh" pd \
  "$BASE/formal_pd_q2.tsv" "$BASE/formal/pd_M_q2"
bash "$BASE/run_7b_suite.sh" replica \
  "$BASE/formal_replica_q05.tsv" "$BASE/formal/replica_M_q05"
bash "$BASE/run_7b_suite.sh" pd \
  "$BASE/formal_pd_q05.tsv" "$BASE/formal/pd_M_q05"

echo "== 4. nano-vLLM 受控对照（whole/chunk2 x K1/K3, M qps2, n=60, seeds 11/23/47） =="
bash "$BASE/run_nano_controlled.sh"
# 若单次 9 个 config-seed 超过 560s，可分段执行：
# bash "$BASE/run_nano_more.sh" chunk2_k1 47
# bash "$BASE/run_nano_more.sh" chunk2_k3 11,23,47

echo "== 5. 聚合与出图 =="
.venv/bin/python "$BASE/analyze_step4.py" > "$BASE/analyze.log"
.venv/bin/python "$BASE/make_figures.py"

echo "== 完成：结果见 $BASE/results_summary.json 与 $BASE/figures/ =="
