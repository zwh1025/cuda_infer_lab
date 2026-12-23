#!/usr/bin/env python3
"""W2 PD 实验的共用工具：启停 vLLM 服务、token 级请求、健康检查。

vLLM 0.34.0 的尺度扩展接口：
    POST /inference/v1/generate   {"token_ids": [...], "sampling_params": {...},
                                   "kv_transfer_params": {...}}
需要服务端以 --tokens-only（或 --enable-scale-out）启动。
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VLLM = ROOT / ".venv" / "bin" / "vllm"
MODEL = Path.home() / "models" / "Qwen3-0.6B"
MODEL_NAME = "qwen3-0.6b"
DEFAULT_STORAGE = ROOT / "vllm-lab" / "kv-storage"
REPORTS = ROOT / "reports" / "W2"
REPORTS_W3 = ROOT / "reports" / "W3"


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    # W1 踩过的坑：系统 CUDA toolkit 缺 curand 头，FlashInfer JIT 需要 shim。
    env["CUDA_HOME"] = str(Path.home() / "cuda-shim")
    env["HF_HUB_OFFLINE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    # 让 ninja 等 venv 内工具可见（与 W1 里 source .venv/bin/activate 的效果一致）
    env["PATH"] = str(VLLM.parent) + os.pathsep + env.get("PATH", "")
    # W3 自定义 connector 以模块名加载（vllm-lab 目录本身不能作包名，含连字符）
    env["PYTHONPATH"] = str(ROOT / "vllm-lab") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def healthy(port: int, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=timeout
        ) as resp:
            return resp.status == 200
    except Exception:
        return False


@dataclass
class Server:
    port: int
    proc: subprocess.Popen
    log_path: Path
    log: Any = field(repr=False, default=None)
    gpu_index: int | None = None
    gpu_uuid: str | None = None

    def log_size(self) -> int:
        try:
            return self.log_path.stat().st_size
        except FileNotFoundError:
            return 0


def gpu_uuid_for(index: int | None) -> str | None:
    """Host nvidia-smi UUID for a physical GPU index (before visibility mask)."""
    if index is None:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader",
             "-i", str(int(index))],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or None
    except Exception:
        return None


def process_descendants(root_pid: int) -> set[int]:
    """Return root_pid and all descendant pids via ps."""
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid="], text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        return {int(root_pid)}
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
    seen = {int(root_pid)}
    stack = [int(root_pid)]
    while stack:
        cur = stack.pop()
        for child in children.get(cur, []):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return seen


def compute_app_gpu_uuids(root_pid: int) -> list[str]:
    """Physical GPU UUIDs currently used by root_pid or its descendants."""
    pids = process_descendants(root_pid)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
             "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    found = set()
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in pids:
            found.add(parts[1])
    return sorted(found)


def server_gpu_binding(server: Server) -> dict[str, Any]:
    observed = compute_app_gpu_uuids(server.proc.pid)
    expected = server.gpu_uuid
    return {
        "requested_physical_index": server.gpu_index,
        "CUDA_VISIBLE_DEVICES": (
            None if server.gpu_index is None else str(server.gpu_index)
        ),
        "host_gpu_uuid": expected,
        "observed_compute_gpu_uuids": observed,
        "uuid_matches_expected": (
            expected in observed if observed else None
        ),
    }


_LIVE: list[Server] = []


def _cleanup_all() -> None:
    for server in list(_LIVE):
        stop_server(server)


atexit.register(_cleanup_all)


def start_server(
    *,
    port: int,
    log_path: Path,
    kv_config: dict[str, Any] | None = None,
    gpu_util: float = 0.30,
    max_model_len: int = 8192,
    max_num_batched_tokens: int | None = None,
    enforce_eager: bool = True,
    tokens_only: bool = True,
    ready_timeout_s: int = 420,
    gpu_index: int | None = None,
) -> Server:
    if port_in_use(port):
        raise RuntimeError(f"port {port} is already in use")
    env = build_env()
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))

    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(VLLM),
        "serve",
        str(MODEL),
        "--host",
        "127.0.0.1",
        "--served-model-name",
        MODEL_NAME,
        "--dtype",
        "float16",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_util),
        "--port",
        str(port),
        "--disable-log-requests",
    ]
    if enforce_eager:
        cmd.append("--enforce-eager")
    if tokens_only:
        cmd.append("--tokens-only")
    if max_num_batched_tokens is not None:
        # ExampleConnector 在 chunked prefill 下只保存第一个 chunk，
        # 长 prompt 必须一次 prefill 完，否则 P 落盘的行数和 D 期望的不一致。
        cmd += ["--max-num-batched-tokens", str(max_num_batched_tokens)]
    if kv_config is not None:
        cmd += ["--kv-transfer-config", json.dumps(kv_config, separators=(",", ":"))]

    gpu_uuid = gpu_uuid_for(gpu_index)
    log = log_path.open("w")
    log.write(
        f"[gpu-bind] requested_physical_index={gpu_index} "
        f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')} "
        f"host_gpu_uuid={gpu_uuid} port={port}\n"
    )
    log.flush()
    proc = subprocess.Popen(
        cmd,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
    )
    server = Server(
        port=port, proc=proc, log_path=log_path, log=log,
        gpu_index=gpu_index, gpu_uuid=gpu_uuid,
    )
    _LIVE.append(server)

    deadline = time.time() + ready_timeout_s
    while time.time() < deadline:
        if healthy(port):
            return server
        if proc.poll() is not None:
            break
        time.sleep(2.0)

    stop_server(server)
    tail = log_path.read_text(errors="replace").splitlines()[-40:]
    raise RuntimeError(
        f"server on port {port} failed to become healthy; tail of {log_path}:\n"
        + "\n".join(tail)
    )


def stop_server(server: Server) -> None:
    if server.proc.poll() is None:
        try:
            os.killpg(os.getpgid(server.proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            server.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(server.proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            server.proc.wait(timeout=10)
    if server.log is not None and not server.log.closed:
        server.log.close()
    if server in _LIVE:
        _LIVE.remove(server)
    deadline = time.time() + 30
    while time.time() < deadline and healthy(server.port):
        time.sleep(0.5)


def _post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def generate(
    *,
    port: int,
    token_ids: list[int],
    max_tokens: int,
    kv_transfer_params: dict[str, Any] | None = None,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Token in / token out，返回生成 token 与耗时。"""
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    payload: dict[str, Any] = {
        "model": MODEL_NAME,
        "token_ids": token_ids,
        "sampling_params": {
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "detokenize": False,
        },
    }
    if kv_transfer_params is not None:
        payload["kv_transfer_params"] = kv_transfer_params

    started = time.perf_counter()
    data = _post_json(
        f"http://127.0.0.1:{port}/inference/v1/generate", payload, timeout_s
    )
    elapsed = time.perf_counter() - started

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"empty choices in response: {data}")
    tokens = choices[0].get("token_ids") or []
    return {
        "tokens": [int(t) for t in tokens],
        "finish_reason": choices[0].get("finish_reason"),
        "elapsed_s": elapsed,
        "kv_transfer_params": data.get("kv_transfer_params"),
        "usage": data.get("usage"),
    }


def count_log_marker(log_path: Path, marker: str) -> int:
    try:
        text = log_path.read_text(errors="replace")
    except FileNotFoundError:
        return 0
    return text.count(marker)


def build_prompts(lengths: list[int]) -> dict[int, list[int]]:
    """用 Qwen3 tokenizer 从固定语料截取指定 token 长度的确定性 prompt。"""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL), local_files_only=True, trust_remote_code=True
    )
    corpus = (
        "Kernel latency, throughput and tail behavior of transformer inference "
        "under mixed prefill and decode workloads. "
        "Paged attention maps non-contiguous KV blocks through a block table. "
        "Chunked prefill bounds the compute time of a single scheduling step. "
    ) * 400
    ids = tokenizer(corpus, add_special_tokens=False).input_ids
    if len(ids) < max(lengths):
        raise RuntimeError(f"corpus too short: {len(ids)} < {max(lengths)} tokens")

    prompts: dict[int, list[int]] = {}
    offset = 0
    for length in lengths:
        window = ids[offset : offset + length]
        if len(window) < length:  # 绕回语料开头
            window = ids[:length]
        prompts[length] = window
        offset = (offset + length * 7 + 13) % max(1, len(ids) - length)
    return prompts


def build_prompt_list(
    lengths: list[int],
    *,
    seed: int = 0,
    unique_first: bool = True,
) -> list[list[int]]:
    """按给定长度列表生成 prompts；默认给每条请求一个互异首 token，避免 P/D 前缀缓存命中。"""
    prompts = build_prompts(sorted(set(lengths)))
    out: list[list[int]] = []
    used: set[int] = set()
    for i, length in enumerate(lengths):
        p = list(prompts[length])
        if unique_first:
            tok = 1000 + ((int(seed) * 1009 + i * 37) % 30000)
            while tok in used:
                tok = 1000 + ((tok - 1000 + 1) % 30000)
            used.add(tok)
            p[0] = tok
        out.append(p)
    return out


def ensure_clean_storage(storage: Path) -> None:
    storage.mkdir(parents=True, exist_ok=True)
    for child in storage.iterdir():
        if child.is_dir():
            for sub in child.rglob("*"):
                if sub.is_file():
                    sub.unlink()
            for sub in sorted(child.rglob("*"), reverse=True):
                if sub.is_dir():
                    sub.rmdir()
            child.rmdir()
        else:
            child.unlink()


def storage_stats(storage: Path) -> dict[str, Any]:
    files = [p for p in storage.rglob("*") if p.is_file()]
    return {
        "folders": sorted(p.name for p in storage.iterdir() if p.is_dir()),
        "file_count": len(files),
        "total_bytes": sum(p.stat().st_size for p in files),
    }


def main() -> None:
    print(f"ROOT={ROOT}\nvLLM={VLLM}\nmodel={MODEL}", file=sys.stderr)


if __name__ == "__main__":
    main()
