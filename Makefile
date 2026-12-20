# 一键复跑本仓库的本地实验（W1 / W2 / W3 / W4–W5 / 核心图）。
#
#   make all        # 全量，3050 上约 30–45 分钟
#   make w1         # 只跑某一阶段
#   make w2 / w3 / w5
#   make figs       # 从 reports/ 的 JSON 重画三张核心图
#   make clean      # 清理 __pycache__
#
# 注意：W2/W3/W5 会自行启停 vLLM 服务，运行前确保 8000/8100/8200 端口空闲；
# W5 需要 CUDA_HOME=~/cuda-shim（脚本里已经设置）。

SHELL := /bin/bash
ROOT := $(CURDIR)
PY := $(ROOT)/.venv/bin/python
W5ENV := CUDA_HOME=$$HOME/cuda-shim PATH=$(ROOT)/.venv/bin:$$PATH PYTHONPATH=$(ROOT)/nanovllm-pd HF_HUB_OFFLINE=1

.PHONY: all w1 w2 w3 w5 figs clean

all: w1 w2 w3 w5 figs

w1:
	cd $(ROOT) && source bench/env.sh && $(PY) bench/sweep_chunked.py \
	  --input-len 3072 --range-ratio 0.0 --output-len 128 \
	  --num-prompts 50 --request-rate 0.7 \
	  --metric-percentiles 50,99,99.9 --tag chunked-v3

w2:
	cd $(ROOT) && $(PY) vllm-lab/w2_correctness.py --tag w2-correctness \
	  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64
	cd $(ROOT) && $(PY) vllm-lab/bench_kv_disk.py --block-tokens 64 \
	  --repeats 20 --fsync --tag w2-kv-disk-b64
	cd $(ROOT) && $(PY) vllm-lab/w2_summary.py

w3:
	cd $(ROOT) && $(PY) vllm-lab/bench_pinned_tcp.py \
	  --tokens 16,64,256,1024,4032 --repeats 10 --tag w3-pinned-tcp
	cd $(ROOT) && $(PY) vllm-lab/w3_correctness.py --tag w3-correctness \
	  --prompt-lens 32,100,128,1000,1024,4095,4096 --max-tokens 64
	cd $(ROOT) && $(PY) vllm-lab/w3_summary.py

w5:
	cd $(ROOT)/nanovllm-pd && $(W5ENV) $(PY) ref_gen.py \
	  --batch-tokens 4096 --block-size 64 --out /tmp/ref64.json
	cd $(ROOT)/nanovllm-pd && $(W5ENV) $(PY) pd_smoke.py
	cd $(ROOT)/nanovllm-pd && $(W5ENV) $(PY) pd_features.py
	cd $(ROOT)/nanovllm-pd && $(W5ENV) $(PY) pd_prefix_pd.py
	cd $(ROOT)/nanovllm-pd && $(W5ENV) $(PY) pd_bench.py --tag w5-ratio-1to1 \
	  --qps 3 --num-requests 24 --input-min 128 --input-max 512 \
	  --output-len 24 --max-inflight 8 --p-seqs 8 --d-seqs 8 --p-batch-tokens 512
	cd $(ROOT)/nanovllm-pd && $(W5ENV) $(PY) pd_bench.py --tag w5-ratio-1to2 \
	  --qps 3 --num-requests 24 --input-min 128 --input-max 512 \
	  --output-len 24 --max-inflight 8 --p-seqs 4 --d-seqs 16 --p-batch-tokens 512
	cd $(ROOT)/nanovllm-pd && $(W5ENV) $(PY) pd_bench.py --tag w5-ratio-2to1 \
	  --qps 3 --num-requests 24 --input-min 128 --input-max 512 \
	  --output-len 24 --max-inflight 8 --p-seqs 16 --d-seqs 4 --p-batch-tokens 512

figs:
	cd $(ROOT) && $(PY) bench/plot_core_figures.py

clean:
	find $(ROOT) -name __pycache__ -type d -not -path "$(ROOT)/.venv/*" -prune -exec rm -rf {} +
