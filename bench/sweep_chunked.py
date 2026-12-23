#!/usr/bin/env python3
"""W1 chunked prefill 消融：逐组启停 vLLM，跑同一负载，汇总指标。

用法：
    cd ~/cuda-infer-lab
    source bench/env.sh
    python bench/sweep_chunked.py [--chunks 16384,4096,2048,512] \
        [--input-len 2048] [--output-len 128] [--num-prompts 60] [--request-rate 1.0]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VLLM = ROOT / ".venv" / "bin" / "vllm"
MODEL = Path.home() / "models" / "Qwen3-0.6B"
OUT = ROOT / "reports" / "W1"
BASE_URL = "http://127.0.0.1:8000"

ENV = os.environ.copy()
ENV["CUDA_HOME"] = str(Path.home() / "cuda-shim")
ENV["HF_HUB_OFFLINE"] = "1"
ENV["TOKENIZERS_PARALLELISM"] = "false"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", default="16384,4096,2048,512")
    p.add_argument("--input-len", type=int, default=2048)
    p.add_argument("--range-ratio", default="0.8")
    p.add_argument("--output-len", type=int, default=128)
    p.add_argument("--num-prompts", type=int, default=60)
    p.add_argument("--request-rate", type=float, default=1.0)
    p.add_argument("--metric-percentiles", default="50,99")
    p.add_argument("--save-detailed", action="store_true")
    p.add_argument("--tag", default="chunked")
    return p.parse_args()


def healthy(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/health", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def wait_until(predicate, timeout_s: float, interval: float = 2.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def start_server(chunk: int, log_path: Path):
    cmd = [
        str(VLLM), "serve", str(MODEL),
        "--served-model-name", "qwen3-0.6b",
        "--dtype", "float16",
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.55",
        "--max-num-batched-tokens", str(chunk),
        "--port", "8000",
    ]
    log = log_path.open("w")
    proc = subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT, env=ENV, start_new_session=True
    )
    if not wait_until(healthy, timeout_s=300):
        proc.terminate()
        raise RuntimeError(f"server for chunk={chunk} did not become healthy")
    return proc, log


def stop_server(proc, log) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait(timeout=10)
    log.close()
    wait_until(lambda: not healthy(), timeout_s=30)


def run_bench(args, chunk: int, result_dir: Path) -> None:
    result_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(VLLM), "bench", "serve",
        "--backend", "openai-chat",
        "--endpoint", "/v1/chat/completions",
        "--base-url", BASE_URL,
        "--model", "qwen3-0.6b",
        "--tokenizer", str(MODEL),
        "--dataset-name", "random",
        "--random-input-len", str(args.input_len),
        "--random-range-ratio", str(args.range_ratio),
        "--random-output-len", str(args.output_len),
        "--num-prompts", str(args.num_prompts),
        "--request-rate", str(args.request_rate),
        "--temperature", "0",
        "--ignore-eos",
        "--percentile-metrics", "ttft,tpot,itl",
        "--metric-percentiles", args.metric_percentiles,
        "--save-result",
        "--result-dir", str(result_dir),
    ]
    if args.save_detailed:
        cmd.append("--save-detailed")
    with (result_dir / "bench.log").open("w") as log:
        subprocess.run(cmd, check=True, env=ENV, stdout=log, stderr=subprocess.STDOUT)


def latest_result(result_dir: Path) -> Path:
    files = sorted(result_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise RuntimeError(f"no result json in {result_dir}")
    return files[-1]


def summarize(args, rows) -> None:
    lines = [
        "# W1 chunked prefill 消融",
        "",
        f"固定负载：random 输入 {args.input_len}（range_ratio {args.range_ratio}）、"
        f"输出 {args.output_len}、{args.num_prompts} 请求、{args.request_rate} QPS、"
        "temperature=0、ignore_eos；只改 `--max-num-batched-tokens`。",
        "",
        "| chunk | 成功 | 请求吞吐 (req/s) | 输出吞吐 (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | ITL p99.9 (ms) | TPOT p99 (ms) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        p999 = row.get("p99.9_itl_ms")
        p999_text = f"{p999:.1f}" if isinstance(p999, (int, float)) else "—"
        lines.append(
            f"| {row['chunk']} | {row['completed']} | {row['request_throughput']:.2f} | "
            f"{row['output_throughput']:.0f} | {row['p50_ttft_ms']:.0f} | "
            f"{row['p99_ttft_ms']:.0f} | {row['p50_itl_ms']:.1f} | "
            f"{row['p99_itl_ms']:.1f} | {p999_text} | {row['p99_tpot_ms']:.1f} |"
        )
    summary_md = OUT / f"{args.tag}-summary.md"
    summary_json = OUT / f"{args.tag}-summary.json"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary_json.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n".join(lines))


def main() -> None:
    args = parse_args()
    chunks = [int(c) for c in args.chunks.split(",") if c.strip()]
    if healthy():
        sys.exit("port 8000 already has a healthy server; stop it first")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for chunk in chunks:
        result_dir = OUT / args.tag / f"chunk-{chunk}"
        result_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"=== chunk={chunk}: starting server ===", flush=True)
        proc, log = start_server(chunk, result_dir.parent / f"chunk-{chunk}-serve.log")
        try:
            print(f"=== chunk={chunk}: running bench ===", flush=True)
            run_bench(args, chunk, result_dir)
            result = json.loads(latest_result(result_dir).read_text())
            row = {"chunk": chunk}
            for key in (
                "completed", "failed", "request_throughput", "output_throughput",
                "p50_ttft_ms", "p99_ttft_ms", "p50_itl_ms", "p99_itl_ms",
                "p99.9_itl_ms", "p99_tpot_ms", "duration",
            ):
                row[key] = result.get(key)
            rows.append(row)
            print(
                f"    completed={row['completed']} failed={row['failed']} "
                f"itl_p99={row['p99_itl_ms']:.1f} "
                f"ttft_p99={row['p99_ttft_ms']:.1f}",
                flush=True,
            )
        finally:
            print(f"=== chunk={chunk}: stopping server ===", flush=True)
            stop_server(proc, log)

    summarize(args, rows)


if __name__ == "__main__":
    main()
