#!/usr/bin/env python3
"""W3 微基准：pinned memory + TCP loopback 的 KV 传输各阶段耗时。

对比：
- 逐层传输（28 个 layer，各自一条 payload）vs 单文件批量（所有层一条 payload）
- pinned vs pageable 的 D2H / H2D 拷贝
- 有效带宽：payload bytes / TCP 收发时间

用法：
    python vllm-lab/bench_pinned_tcp.py --tokens 16,64,256,1024,4032 --repeats 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import pd_common as pd
import pinned_transfer as pt

LAYERS = 28
KV_HEADS = 8
HEAD_DIM = 256  # Qwen3-0.6B: 2 * head_dim(128)
DTYPE = torch.float16
PORT = 14620


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def stat_ms(values: list[float]) -> dict:
    ms = [v * 1000 for v in values]
    return {
        "median": statistics.median(ms),
        "p99": percentile(ms, 0.99),
        "min": min(ms),
        "max": max(ms),
        "mean": statistics.mean(ms),
    }


def sync() -> None:
    torch.cuda.synchronize()


def run_per_layer(
    tokens: int,
    repeats: int,
    server: pt.KVTransferServer,
    client: pt.KVTransferClient,
    gpu_src: list[torch.Tensor],
    gpu_dst: list[torch.Tensor],
    rx_buffers: list[torch.Tensor],
) -> dict:
    key = f"per-{tokens}"
    d2h, tcp, h2d, total = [], [], [], []
    for _ in range(repeats):
        start = time.perf_counter()

        t0 = time.perf_counter()
        pinned = [pt.pinnable_copy(t) for t in gpu_src]
        sync()
        d2h.append(time.perf_counter() - t0)

        server.publish(
            key, tokens, [(f"layer_{i}", pinned[i]) for i in range(LAYERS)]
        )

        t0 = time.perf_counter()
        got = client.get(key, buffers=rx_buffers)
        tcp.append(time.perf_counter() - t0)
        if got is None:
            raise RuntimeError("client.get returned None")

        t0 = time.perf_counter()
        for i, (_, tensor) in enumerate(got[1]):
            gpu_dst[i].copy_(tensor, non_blocking=True)
        sync()
        h2d.append(time.perf_counter() - t0)

        server.drop(key)
        total.append(time.perf_counter() - start)

    payload_bytes = tokens * KV_HEADS * HEAD_DIM * DTYPE.itemsize * LAYERS
    tcp_median = statistics.median(tcp)
    total_median = statistics.median(total)
    return {
        "mode": "per-layer",
        "tokens": tokens,
        "layers": LAYERS,
        "payload_bytes": payload_bytes,
        "repeats": repeats,
        "d2h_ms": stat_ms(d2h),
        "tcp_ms": stat_ms(tcp),
        "h2d_ms": stat_ms(h2d),
        "total_ms": stat_ms(total),
        "tcp_bw_GBps": payload_bytes / tcp_median / 1e9 if tcp_median else None,
        "e2e_bw_GBps": payload_bytes / total_median / 1e9 if total_median else None,
    }


def run_bulk(
    tokens: int,
    repeats: int,
    server: pt.KVTransferServer,
    client: pt.KVTransferClient,
    gpu_bulk: torch.Tensor,
    dst_bulk: torch.Tensor,
    rx_bulk: torch.Tensor,
) -> dict:
    key = f"bulk-{tokens}"
    d2h, tcp, h2d, total = [], [], [], []
    for _ in range(repeats):
        start = time.perf_counter()

        t0 = time.perf_counter()
        pinned = pt.pinnable_copy(gpu_bulk)
        sync()
        d2h.append(time.perf_counter() - t0)

        server.publish(key, tokens, [("bulk", pinned)])

        t0 = time.perf_counter()
        got = client.get(key, buffers=[rx_bulk])
        tcp.append(time.perf_counter() - t0)
        if got is None:
            raise RuntimeError("client.get returned None")

        t0 = time.perf_counter()
        dst_bulk.copy_(got[1][0][1], non_blocking=True)
        sync()
        h2d.append(time.perf_counter() - t0)

        server.drop(key)
        total.append(time.perf_counter() - start)

    payload_bytes = tokens * KV_HEADS * HEAD_DIM * DTYPE.itemsize * LAYERS
    tcp_median = statistics.median(tcp)
    total_median = statistics.median(total)
    return {
        "mode": "bulk",
        "tokens": tokens,
        "layers": LAYERS,
        "payload_bytes": payload_bytes,
        "repeats": repeats,
        "d2h_ms": stat_ms(d2h),
        "tcp_ms": stat_ms(tcp),
        "h2d_ms": stat_ms(h2d),
        "total_ms": stat_ms(total),
        "tcp_bw_GBps": payload_bytes / tcp_median / 1e9 if tcp_median else None,
        "e2e_bw_GBps": payload_bytes / total_median / 1e9 if total_median else None,
    }


def measure_pageable_vs_pinned(tokens: int, repeats: int) -> dict:
    """同一块数据，pinned / pageable 的 D2H 与 H2D 中位数。"""
    shape = (LAYERS, tokens, KV_HEADS, HEAD_DIM)
    gpu_src = torch.randn(shape, dtype=DTYPE, device="cuda")
    gpu_dst = torch.empty_like(gpu_src)
    out = {}
    for label, pin in (("pinned", True), ("pageable", False)):
        d2h, h2d = [], []
        for _ in range(repeats):
            host = torch.empty(shape, dtype=DTYPE, pin_memory=pin)
            sync()
            t0 = time.perf_counter()
            host.copy_(gpu_src, non_blocking=pin)
            sync()
            d2h.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            gpu_dst.copy_(host, non_blocking=pin)
            sync()
            h2d.append(time.perf_counter() - t0)
        out[label] = {"d2h_ms": stat_ms(d2h), "h2d_ms": stat_ms(h2d)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="16,64,256,1024,4032")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--layers", type=int, default=LAYERS,
                        help="仅用于报告说明；模型固定 28 层")
    parser.add_argument("--tag", default="w3-pinned-tcp")
    args = parser.parse_args()

    pd.REPORTS_W3.mkdir(parents=True, exist_ok=True)
    server = pt.KVTransferServer(port=PORT, max_cache_bytes=4_000_000_000)
    server.start()
    client = pt.KVTransferClient(port=PORT)
    results = []
    try:
        for tokens in [int(x) for x in args.tokens.split(",") if x.strip()]:
            print(f"=== tokens={tokens} ===", flush=True)
            gpu_src = [
                torch.randn((tokens, KV_HEADS, HEAD_DIM), dtype=DTYPE, device="cuda")
                for _ in range(LAYERS)
            ]
            gpu_dst = [torch.empty_like(t) for t in gpu_src]
            rx_buffers = [
                torch.empty((tokens, KV_HEADS, HEAD_DIM), dtype=DTYPE, pin_memory=True)
                for _ in range(LAYERS)
            ]
            row = run_per_layer(
                tokens, args.repeats, server, client, gpu_src, gpu_dst, rx_buffers
            )
            results.append(row)
            print(
                f"  per-layer: d2h={row['d2h_ms']['median']:.2f}ms "
                f"tcp={row['tcp_ms']['median']:.2f}ms h2d={row['h2d_ms']['median']:.2f}ms "
                f"total={row['total_ms']['median']:.2f}ms "
                f"tcp_bw={row['tcp_bw_GBps']:.2f}GB/s",
                flush=True,
            )

            gpu_bulk = torch.stack(gpu_src)
            dst_bulk = torch.stack(gpu_dst)
            rx_bulk = torch.empty_like(gpu_bulk, device="cpu", pin_memory=True)
            row = run_bulk(
                tokens, args.repeats, server, client, gpu_bulk, dst_bulk, rx_bulk
            )
            results.append(row)
            print(
                f"  bulk:      d2h={row['d2h_ms']['median']:.2f}ms "
                f"tcp={row['tcp_ms']['median']:.2f}ms h2d={row['h2d_ms']['median']:.2f}ms "
                f"total={row['total_ms']['median']:.2f}ms "
                f"tcp_bw={row['tcp_bw_GBps']:.2f}GB/s",
                flush=True,
            )

            del gpu_src, gpu_dst, rx_buffers, gpu_bulk, dst_bulk, rx_bulk
            torch.cuda.empty_cache()

        pageable = measure_pageable_vs_pinned(tokens=1024, repeats=10)
    finally:
        server.close()

    payload = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "port": PORT,
        "kv_shape": [KV_HEADS, HEAD_DIM],
        "dtype": "float16",
        "layers": LAYERS,
        "pageable_vs_pinned_1024": pageable,
        "results": results,
    }
    out = pd.REPORTS_W3 / f"{args.tag}.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\npageable vs pinned (1024 tokens, 28 layers):")
    for label, data in pageable.items():
        print(
            f"  {label:9s} d2h={data['d2h_ms']['median']:.2f}ms "
            f"h2d={data['h2d_ms']['median']:.2f}ms"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
