"""Task 6 microbenchmark for Paged KV pack/unpack (torch vs CUDA K0/K1/K2).

Example:
  python nanovllm-pd/bench_kv_ops.py --backend torch,cuda,cuda_k0,cuda_k1 \
      --blocks 1,2,4,8 --order shuffled --warmup 30 --repeats 200 --out out.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kv_ops import get_cuda_ext, pack_into, unpack_into  # noqa: E402


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    idx = max(1, min(len(s), int(math.ceil(q * len(s)))))
    return s[idx - 1]


def time_op(fn, repeats: int, warmup: int, stream=None):
    """Return per-repeat GPU event ms + CPU submission ms (median/p50)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    # Warmup then measure in chunks of events per repeat for individual timing.
    ev_ms = []
    cpu_ms = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        start.record(stream)
        fn()
        end.record(stream)
        t1 = time.perf_counter_ns()
        end.synchronize()
        ev_ms.append(start.elapsed_time(end))
        cpu_ms.append((t1 - t0) / 1e6)
    return {
        "gpu_ms_median": statistics.median(ev_ms),
        "gpu_ms_mean": statistics.fmean(ev_ms),
        "gpu_ms_p50": percentile(ev_ms, 0.5),
        "gpu_ms_p95": percentile(ev_ms, 0.95),
        "gpu_ms_p99": percentile(ev_ms, 0.99),
        "cpu_submit_ms_median": statistics.median(cpu_ms),
        "n": repeats,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="torch,cuda")
    ap.add_argument("--blocks", default="1,2,4,8")
    ap.add_argument("--order", choices=["sequential", "shuffled"], default="shuffled")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"],
                    default="bfloat16")
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--num-blocks", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    dtype = getattr(torch, args.dtype)
    backends = [x.strip() for x in args.backend.split(",") if x.strip()]
    blocks_list = [int(x) for x in args.blocks.split(",") if x.strip()]
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    L, N, B, H, D = (args.layers, args.num_blocks, args.block_size,
                     args.heads, args.head_dim)
    shape = (2, L, N, B, H, D)
    cache = torch.randn(shape, device="cuda", dtype=torch.float32).to(dtype).contiguous()
    elem_size = cache.element_size()
    block_bytes = 2 * L * B * H * D * elem_size

    t_build0 = time.perf_counter()
    build_info = {}
    if any(b.startswith("cuda") for b in backends):
        t0 = time.perf_counter()
        ext = get_cuda_ext()
        build_info["cuda_ext_load_s"] = time.perf_counter() - t0
        build_info["cuda_ext_file"] = getattr(ext, "__file__", None)
    build_info["torch"] = torch.__version__
    build_info["cuda"] = torch.version.cuda
    build_info["device"] = torch.cuda.get_device_name(0)
    build_info["capability"] = list(torch.cuda.get_device_capability(0))
    csrc_dir = HERE / "kv_ops" / "csrc"
    build_info["sources_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(csrc_dir.glob("*")) if p.is_file()
    }
    build_info["total_setup_s"] = time.perf_counter() - t_build0

    rows = []
    for C in blocks_list:
        if args.order == "shuffled":
            ids = torch.randperm(N)[:C].to(torch.int64).cuda().contiguous()
        else:
            ids = torch.arange(C, dtype=torch.int64, device="cuda").contiguous()
        packed = torch.empty((C, 2, L, B, H, D), dtype=dtype, device="cuda")
        payload_bytes = C * block_bytes
        ref_packed = None
        if not args.no_check:
            ref_packed = torch.empty_like(packed)
            pack_into(cache, ids, ref_packed, valid_last=B, backend="torch")
        for backend in backends:
            # correctness against torch reference for this configuration
            match = None
            if not args.no_check:
                packed.zero_()
                pack_into(cache, ids, packed, valid_last=B, backend=backend)
                torch.cuda.synchronize()
                match = bool(torch.equal(packed.view(torch.uint8),
                                         ref_packed.view(torch.uint8)))
            pack_stats = time_op(
                lambda: pack_into(cache, ids, packed, valid_last=B,
                                  backend=backend),
                args.repeats, args.warmup,
            )
            unpack_stats = time_op(
                lambda: unpack_into(packed, ids, cache, backend=backend),
                args.repeats, args.warmup,
            )
            # round trip event time (pack then unpack) measured jointly
            def both():
                pack_into(cache, ids, packed, valid_last=B, backend=backend)
                unpack_into(packed, ids, cache, backend=backend)
            round_stats = time_op(both, max(1, args.repeats // 2),
                                  max(1, args.warmup // 2))
            pack_bw = 2 * payload_bytes / (pack_stats["gpu_ms_median"] * 1e-3) / 1e9
            unpack_bw = 2 * payload_bytes / (unpack_stats["gpu_ms_median"] * 1e-3) / 1e9
            row = {
                "backend": backend,
                "blocks": C,
                "order": args.order,
                "dtype": args.dtype,
                "payload_bytes": payload_bytes,
                "block_bytes": block_bytes,
                "match_torch": match,
                "pack": pack_stats,
                "unpack": unpack_stats,
                "pack_unpack": round_stats,
                "pack_effective_gbps": pack_bw,
                "unpack_effective_gbps": unpack_bw,
            }
            rows.append(row)
            print(
                f"{backend:8s} C={C:2d} order={args.order:10s} "
                f"pack={pack_stats['gpu_ms_median']:.3f}ms "
                f"({pack_bw:.1f} GB/s) unpack={unpack_stats['gpu_ms_median']:.3f}ms "
                f"({unpack_bw:.1f} GB/s) match={match}",
                flush=True,
            )

    result = {
        "args": vars(args),
        "shape": {"2": 2, "L": L, "N": N, "B": B, "H": H, "D": D},
        "block_bytes": block_bytes,
        "build": build_info,
        "rows": rows,
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
