#!/usr/bin/env python3
"""W2 微基准：ExampleConnector 磁盘中转的单 block 时延与有效带宽。

ExampleConnector 的传输粒度是「每层一个 safetensors 文件」，因此这里同时测：
- 单层单 block 文件（save/load 一次）
- 一个请求的全部层（num_layers 个文件，顺序读写）
- 单文件批量（把所有层写进一个文件，作为 W3「批量传输」的对照）

注意：WSL 下无法可靠清空页缓存（需要 root drop_caches），load 侧用
posix_fadvise(DONTNEED) 尽量驱逐本文件的 page cache，数值仍偏乐观，
结论以相对比较为主。

用法：
    python vllm-lab/bench_kv_disk.py --repeats 20 --block-tokens 16 --blocks 1
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import safetensors.torch
import torch

import pd_common as pd


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def load_model_shape() -> dict:
    cfg = json.loads((pd.MODEL / "config.json").read_text())
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    layer_count = cfg["num_hidden_layers"]
    head_dim = cfg.get("head_dim") or hidden // heads
    kv_heads = cfg.get("num_key_value_heads", heads)
    is_dtype_bytes = 2  # fp16
    per_token_bytes = 2 * kv_heads * head_dim * is_dtype_bytes
    return {
        "layers": layer_count,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "per_token_bytes": per_token_bytes,
        "per_layer_token_elems": 2 * kv_heads * head_dim,
    }


def _evict(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (AttributeError, OSError):
        pass


def _save(tensors, path: Path, fsync: bool) -> float:
    start = time.perf_counter()
    safetensors.torch.save_file(tensors, str(path))
    if fsync:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return time.perf_counter() - start


def _load(path: Path, evict: bool) -> float:
    if evict:
        _evict(path)
    start = time.perf_counter()
    safetensors.torch.load_file(str(path))
    return time.perf_counter() - start


def run(args: argparse.Namespace) -> dict:
    shape = load_model_shape()
    work = args.storage / "_microbench"
    work.mkdir(parents=True, exist_ok=True)
    tok_elems = shape["per_layer_token_elems"]
    n_tokens = args.block_tokens * args.blocks

    per_file: list[float] = []
    per_request: list[float] = []
    single_batch: list[float] = []
    load_per_file: list[float] = []
    load_per_request: list[float] = []
    load_single_batch: list[float] = []

    for rep in range(args.repeats):
        layer_tensors = {
            f"layer_{i}": torch.randn(n_tokens, tok_elems, dtype=torch.float16)
            for i in range(shape["layers"])
        }
        paths = [work / f"{rep}-{i}.safetensors" for i in range(shape["layers"])]

        # 单层单文件
        per_file.append(_save({"kv_cache": layer_tensors["layer_0"]}, paths[0], args.fsync))
        load_per_file.append(_load(paths[0], args.evict))

        # 一个请求：全部层顺序写/读
        start = time.perf_counter()
        for i, p in enumerate(paths):
            safetensors.torch.save_file({"kv_cache": layer_tensors[f"layer_{i}"]}, str(p))
        if args.fsync:
            for p in paths:
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        per_request.append(time.perf_counter() - start)

        start = time.perf_counter()
        for p in paths:
            _evict(p)
            safetensors.torch.load_file(str(p))
        load_per_request.append(time.perf_counter() - start)

        # 单文件批量
        stacked = torch.stack(
            [layer_tensors[f"layer_{i}"] for i in range(shape["layers"])], dim=0
        )
        bulk_path = work / f"{rep}-bulk.safetensors"
        single_batch.append(_save({"kv_cache": stacked}, bulk_path, args.fsync))
        load_single_batch.append(_load(bulk_path, args.evict))

        if not args.keep:
            for p in paths:
                p.unlink(missing_ok=True)
            bulk_path.unlink(missing_ok=True)

    token_bytes = shape["per_token_bytes"] * n_tokens
    request_bytes = token_bytes * shape["layers"]
    bulk_bytes = request_bytes

    def stat(values_ms: list[float]) -> dict:
        return {
            "mean": statistics.mean(values_ms),
            "median": statistics.median(values_ms),
            "p99": percentile(values_ms, 0.99),
            "min": min(values_ms),
            "max": max(values_ms),
        }

    def ms(v: float) -> float:
        return v * 1000

    result = {
        "model": str(pd.MODEL),
        "layers": shape["layers"],
        "per_token_bytes": shape["per_token_bytes"],
        "block_tokens": args.block_tokens,
        "blocks": args.blocks,
        "tokens_per_transfer": n_tokens,
        "per_layer_bytes": token_bytes,
        "per_request_bytes": request_bytes,
        "repeats": args.repeats,
        "fsync": args.fsync,
        "evict_on_load": args.evict,
        "save_single_layer_ms": stat([ms(v) for v in per_file]),
        "load_single_layer_ms": stat([ms(v) for v in load_per_file]),
        "save_all_layers_ms": stat([ms(v) for v in per_request]),
        "load_all_layers_ms": stat([ms(v) for v in load_per_request]),
        "save_bulk_file_ms": stat([ms(v) for v in single_batch]),
        "load_bulk_file_ms": stat([ms(v) for v in load_single_batch]),
        "effective_bw_single_layer_GBps": token_bytes / (stat(per_file)["median"]) / 1e9
        if stat(per_file)["median"] > 0
        else float("inf"),
        "effective_bw_all_layers_GBps": request_bytes / (stat(per_request)["median"]) / 1e9
        if stat(per_request)["median"] > 0
        else float("inf"),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage", type=Path, default=pd.DEFAULT_STORAGE)
    parser.add_argument("--block-tokens", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--fsync", action="store_true", help="save 后 fsync 落盘")
    parser.add_argument("--evict", action="store_true", default=True,
                        help="load 前 fadvise 驱逐页缓存（默认开）")
    parser.add_argument("--no-evict", dest="evict", action="store_false")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--tag", default="w2-kv-disk")
    args = parser.parse_args()

    pd.REPORTS.mkdir(parents=True, exist_ok=True)
    result = run(args)
    out = pd.REPORTS / f"{args.tag}-microbench.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"layers={result['layers']} tokens/transfer={result['tokens_per_transfer']} "
        f"per-layer={result['per_layer_bytes']/1024:.1f} KiB "
        f"per-request={result['per_request_bytes']/2**20:.2f} MiB"
    )
    for key in (
        "save_single_layer_ms", "load_single_layer_ms",
        "save_all_layers_ms", "load_all_layers_ms",
        "save_bulk_file_ms", "load_bulk_file_ms",
    ):
        s = result[key]
        print(f"{key:24s} median={s['median']:7.3f}  p99={s['p99']:7.3f}  max={s['max']:7.3f}")
    print(
        f"effective BW: single-layer={result['effective_bw_single_layer_GBps']:.3f} GB/s, "
        f"all-layers={result['effective_bw_all_layers_GBps']:.3f} GB/s"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
