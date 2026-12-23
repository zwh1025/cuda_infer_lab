"""Task 9: fixed-arrival workload traces and replica dispatch helpers."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORKLOADS = ("S", "L", "M", "B", "P", "P_unique")
_CORPUS_CACHE: dict[str, list[int]] = {}


def _model_path(model_path: str | None = None) -> str:
    return (
        model_path
        or os.environ.get("MODEL_PATH")
        or str(Path.home() / "models" / "Qwen3-0.6B")
    )


def _corpus_ids(min_len: int, model_path: str | None = None) -> list[int]:
    path = _model_path(model_path)
    min_len = max(4096, int(min_len))
    cached = _CORPUS_CACHE.get(path)
    if cached is not None and len(cached) >= min_len:
        return cached
    ids: list[int] | None = None
    if os.path.isdir(path):
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(
                path, local_files_only=True, trust_remote_code=True
            )
            text = (
                "Kernel latency, throughput and tail behavior of transformer "
                "inference under mixed prefill and decode workloads. "
                "Paged attention maps non-contiguous KV blocks through a block "
                "table. Chunked prefill bounds compute time per scheduling step. "
                "Prefix caching reuses identical prompt blocks across requests. "
            ) * 800
            ids = [int(x) for x in tok(text, add_special_tokens=False).input_ids]
        except Exception:  # noqa: BLE001
            ids = None
    if not ids:
        ids = [100 + ((i * 37 + 11) % 30000) for i in range(min_len + 64)]
    while len(ids) < min_len:
        ids = ids + ids
    _CORPUS_CACHE[path] = ids
    return ids


def _unique_first(seed: int, index: int) -> int:
    return 1000 + ((int(seed) * 1009 + int(index) * 37) % 29000)


def _arrival_ns(workload: str, count: int, qps: float, rng: random.Random) -> list[int]:
    if qps <= 0:
        return [0] * count
    arrivals: list[int] = []
    if workload == "B":
        # Non-homogeneous Poisson by thinning: 3x in first 2s of each 10s,
        # 0.5x in remaining 8s (average rate = qps).
        max_rate = 3.0 * qps
        t = 0.0
        while len(arrivals) < count:
            t += rng.expovariate(max_rate)
            factor = 3.0 if (t % 10.0) < 2.0 else 0.5
            if rng.random() < factor / 3.0:
                arrivals.append(int(round(t * 1e9)))
        return arrivals
    t = 0.0
    for _ in range(count):
        t += rng.expovariate(qps)
        arrivals.append(int(round(t * 1e9)))
    return arrivals


def build_trace(
    workload: str,
    seed: int,
    requests: int,
    qps: float,
    *,
    model_path: str | None = None,
    max_model_len: int = 4096,
) -> list[dict[str, Any]]:
    """Build a fixed-arrival trace for S/L/M/B/P/P_unique workloads."""
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload {workload!r}; expected one of {WORKLOADS}")
    requests = int(requests)
    if requests < 0:
        raise ValueError("requests must be >= 0")
    rng = random.Random(int(seed))
    corpus = _corpus_ids(max_model_len, model_path)

    specs: list[tuple[int, int, bool, str]] = []
    if workload == "S":
        specs = [(128, 64, False, "short")] * requests
    elif workload == "L":
        specs = [(3072, 128, True, "long")] * requests
    elif workload in ("M", "B"):
        n_long = int(round(requests * 0.2))
        if requests >= 2:
            n_long = max(1, min(requests - 1, n_long))
        specs = [(3072, 128, True, "long")] * n_long
        specs += [(128, 64, False, "short")] * (requests - n_long)
        rng.shuffle(specs)
    elif workload == "P":
        specs = [(1152, 128, False, "shared_prefix")] * requests
    else:  # P_unique
        specs = [(1152, 128, False, "unique")] * requests

    arrivals = _arrival_ns(workload, requests, float(qps), rng)
    common_prefix: list[int] = []
    if workload == "P":
        common_len = 1024
        prefix_start = (int(seed) * 131 + 17) % max(1, len(corpus) - common_len)
        common_prefix = list(corpus[prefix_start:prefix_start + common_len])
        if len(common_prefix) < common_len:
            common_prefix = (common_prefix * 2)[:common_len]

    trace: list[dict[str, Any]] = []
    used_first: set[int] = set()
    for i, ((in_len, max_tokens, is_long, group), arrival_ns) in enumerate(
        zip(specs, arrivals)
    ):
        if workload == "P":
            suffix_len = in_len - len(common_prefix)
            off = (int(seed) * 97 + i * 131 + 5) % max(1, len(corpus) - suffix_len)
            suffix = list(corpus[off:off + suffix_len])
            tok = _unique_first(seed + 100000, i)
            while tok in used_first:
                tok += 1
            used_first.add(tok)
            suffix[0] = tok
            input_ids = list(common_prefix) + suffix
        else:
            off = (int(seed) * 97 + i * 131 + 5) % max(1, len(corpus) - in_len)
            input_ids = list(corpus[off:off + in_len])
            tok = _unique_first(seed, i)
            while tok in used_first:
                tok += 1
            used_first.add(tok)
            input_ids[0] = tok
        if len(input_ids) != in_len:
            raise RuntimeError(f"failed to build prompt of length {in_len}")
        if in_len + max_tokens > max_model_len:
            raise ValueError(
                f"prompt {in_len} + output {max_tokens} exceeds max_model_len "
                f"{max_model_len} (workload {workload})"
            )
        trace.append({
            "rid": f"{workload}-{int(seed)}-{i:04d}",
            "index": i,
            "arrival_ns": int(arrival_ns),
            "input_ids": input_ids,
            "max_tokens": int(max_tokens),
            "input_len": int(in_len),
            "workload": workload,
            "seed": int(seed),
            "qps": float(qps),
            "is_long": bool(is_long),
            "group": group,
            "shared_prefix_len": len(common_prefix) if workload == "P" else 0,
        })
    return trace


def save_trace(trace: list[dict[str, Any]], path: str | os.PathLike) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(r, ensure_ascii=False, separators=(",", ":"))
        for r in trace
    ]
    data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    p.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    Path(str(p) + ".sha256").write_text(sha + "\n", encoding="utf-8")
    return sha


def read_trace(path: str | os.PathLike) -> list[dict[str, Any]]:
    p = Path(path)
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def trace_sha256(path: str | os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _duration_ns(item: dict[str, Any], durations_ns: Any, idx: int) -> int:
    if durations_ns is not None:
        if callable(durations_ns):
            return int(durations_ns(item, idx))
        if isinstance(durations_ns, (list, tuple)):
            return int(durations_ns[idx])
        return int(durations_ns)
    return int(item.get("service_ns", item.get("duration_ns", 0)) or 0)


def dispatch(
    trace: list[dict[str, Any]],
    endpoints: list[str],
    max_inflight: int,
    *,
    timeout_s: float = 60.0,
    durations_ns: Any = None,
) -> list[dict[str, Any]]:
    """Simulate fixed-arrival scheduling and least-inflight replica dispatch.

    The planned ``arrival_ns`` is never rewritten.  Requests wait when the
    global in-flight cap is full; unsubmitted requests time out from their
    planned arrival.  For equal in-flight counts the endpoint pointer rotates.
    """
    if not endpoints:
        raise ValueError("endpoints must not be empty")
    max_inflight = int(max_inflight)
    if max_inflight < 1:
        raise ValueError("max_inflight must be >= 1")
    n = len(trace)
    items = [
        (int(r.get("arrival_ns", 0)), i, r) for i, r in enumerate(trace)
    ]
    items.sort(key=lambda x: (x[0], x[1]))
    results: list[dict[str, Any] | None] = [None] * n
    inflight = [0] * len(endpoints)
    total_inflight = 0
    rr = 0
    timeout_ns = int(float(timeout_s) * 1e9)
    pending: list[tuple[int, int, dict]] = []  # (arrival, idx, item)
    # completion heap: (finish_ns, idx, endpoint_index)
    heap: list[tuple[int, int, int]] = []
    ptr = 0
    clock = 0

    def complete_until(now: int) -> None:
        nonlocal total_inflight
        while heap and heap[0][0] <= now:
            _, idx, ep = heapq.heappop(heap)
            inflight[ep] -= 1
            total_inflight -= 1
            res = results[idx]
            if res is not None:
                res["finish_ns"] = now
                if res.get("status") == "submitted":
                    res["status"] = "completed"

    def expire_pending(now: int) -> None:
        if not pending:
            return
        keep = []
        for arr, idx, item in pending:
            deadline = arr + timeout_ns
            if now >= deadline:
                results[idx] = {
                    "rid": item.get("rid", str(idx)),
                    "index": idx,
                    "arrival_ns": arr,
                    "planned_arrival_ns": arr,
                    "submit_ns": None,
                    "endpoint": None,
                    "endpoint_index": None,
                    "status": "queue_timeout",
                    "error": "queue_timeout",
                    "timed_out": True,
                    "queue_wait_ns": now - arr,
                    "service_ns": _duration_ns(item, durations_ns, idx),
                }
            else:
                keep.append((arr, idx, item))
        pending[:] = keep

    while ptr < len(items) or pending or heap:
        next_arrival = items[ptr][0] if ptr < len(items) else None
        next_complete = heap[0][0] if heap else None
        next_deadline = (
            min(arr + timeout_ns for arr, _, _ in pending) if pending else None
        )
        candidates = [x for x in (next_arrival, next_complete, next_deadline)
                      if x is not None]
        if not candidates:
            break
        now = min(candidates)
        clock = max(clock, now)
        complete_until(now)
        while ptr < len(items) and items[ptr][0] <= now:
            arr, idx, item = items[ptr]
            pending.append((arr, idx, item))
            ptr += 1
        expire_pending(now)
        # dispatch pending requests while global and selected endpoint capacity
        still = []
        for arr, idx, item in pending:
            if total_inflight >= max_inflight:
                still.append((arr, idx, item))
                continue
            if now - arr > timeout_ns:
                results[idx] = {
                    "rid": item.get("rid", str(idx)),
                    "index": idx,
                    "arrival_ns": arr,
                    "planned_arrival_ns": arr,
                    "submit_ns": None,
                    "endpoint": None,
                    "endpoint_index": None,
                    "status": "queue_timeout",
                    "error": "queue_timeout",
                    "timed_out": True,
                    "queue_wait_ns": now - arr,
                    "service_ns": _duration_ns(item, durations_ns, idx),
                }
                continue
            min_count = min(inflight)
            chosen = None
            for off in range(len(endpoints)):
                ep = (rr + off) % len(endpoints)
                if inflight[ep] == min_count:
                    chosen = ep
                    break
            assert chosen is not None
            rr = (chosen + 1) % len(endpoints)
            inflight[chosen] += 1
            total_inflight += 1
            dur = _duration_ns(item, durations_ns, idx)
            finish = now + max(0, dur)
            out = dict(item)
            out.update({
                "rid": item.get("rid", str(idx)),
                "index": idx,
                "arrival_ns": arr,
                "planned_arrival_ns": arr,
                "submit_ns": now,
                "endpoint": endpoints[chosen],
                "endpoint_index": chosen,
                "queue_wait_ns": now - arr,
                "service_ns": dur,
                "finish_ns": finish if dur == 0 else None,
                "status": "completed" if dur == 0 else "submitted",
                "error": None,
                "timed_out": False,
            })
            results[idx] = out
            if dur == 0:
                inflight[chosen] -= 1
                total_inflight -= 1
            else:
                heapq.heappush(heap, (finish, idx, chosen))
        pending[:] = still
        complete_until(now)
        # safety: if no progress possible (e.g. zero duration removed), break
        if (not pending and not heap and ptr < len(items)
                and items[ptr][0] == now):
            continue
    out_list = []
    for i in range(n):
        if results[i] is None:
            item = trace[i]
            out_list.append({
                "rid": item.get("rid", str(i)),
                "index": i,
                "arrival_ns": int(item.get("arrival_ns", 0)),
                "planned_arrival_ns": int(item.get("arrival_ns", 0)),
                "submit_ns": None,
                "endpoint": None,
                "endpoint_index": None,
                "status": "failed",
                "error": "unscheduled",
                "timed_out": False,
                "queue_wait_ns": None,
                "service_ns": _duration_ns(item, durations_ns, i),
            })
        else:
            out_list.append(results[i])
    return out_list


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True, choices=list(WORKLOADS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--qps", type=float, default=1.0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    trace = build_trace(
        args.workload, args.seed, args.requests, args.qps,
        model_path=args.model, max_model_len=args.max_model_len,
    )
    sha = save_trace(trace, args.out)
    print(json.dumps({
        "out": args.out,
        "workload": args.workload,
        "seed": args.seed,
        "requests": len(trace),
        "qps": args.qps,
        "trace_sha256": sha,
        "first_arrival_ns": trace[0]["arrival_ns"] if trace else None,
        "last_arrival_ns": trace[-1]["arrival_ns"] if trace else None,
        "input_len_counts": {
            str(k): sum(1 for r in trace if r["input_len"] == k)
            for k in sorted({r["input_len"] for r in trace})
        },
        "max_tokens_counts": {
            str(k): sum(1 for r in trace if r["max_tokens"] == k)
            for k in sorted({r["max_tokens"] for r in trace})
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
