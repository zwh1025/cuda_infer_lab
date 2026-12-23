"""Task 9: trace generation, hashing and fixed-arrival properties."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.pd_metrics import score
from bench.pd_trace import (
    build_trace,
    dispatch,
    read_trace,
    save_trace,
    trace_sha256,
)


def test_workload_shapes_and_determinism():
    s = build_trace("S", 11, 5, 2.0)
    assert [r["input_len"] for r in s] == [128] * 5
    assert [r["max_tokens"] for r in s] == [64] * 5
    l = build_trace("L", 11, 3, 2.0)
    assert [r["input_len"] for r in l] == [3072] * 3
    assert [r["max_tokens"] for r in l] == [128] * 3
    m = build_trace("M", 11, 10, 2.0)
    assert sum(r["is_long"] for r in m) == 2
    assert sum(r["max_tokens"] == 64 for r in m) == 8
    assert all(r["input_len"] + r["max_tokens"] <= 4096 for r in m)
    # deterministic seed
    assert [r["arrival_ns"] for r in build_trace("M", 11, 10, 2.0)] == [
        r["arrival_ns"] for r in m
    ]
    # unique first token outside shared-prefix group
    firsts = [r["input_ids"][0] for r in m]
    assert len(set(firsts)) == len(firsts)
    # arrivals non-decreasing and fixed
    assert all(
        m[i]["arrival_ns"] <= m[i + 1]["arrival_ns"] for i in range(len(m) - 1)
    )


def test_burst_arrivals_and_prefix_group():
    b = build_trace("B", 23, 40, 1.0)
    assert len(b) == 40
    assert [r["arrival_ns"] for r in b] == sorted(r["arrival_ns"] for r in b)
    assert all(r["workload"] == "B" for r in b)
    p = build_trace("P", 11, 4, 1.0)
    assert all(r["input_len"] == 1152 for r in p)
    assert all(r["shared_prefix_len"] == 1024 for r in p)
    assert len({tuple(r["input_ids"][:1024]) for r in p}) == 1
    assert len({r["input_ids"][1024] for r in p}) == 4
    pu = build_trace("P_unique", 11, 4, 1.0)
    assert len({r["input_ids"][0] for r in pu}) == 4


def test_save_hash_read_and_cli(tmp_path):
    trace = build_trace("M", 11, 5, 1.0)
    path = tmp_path / "mix.jsonl"
    sha = save_trace(trace, path)
    assert trace_sha256(path) == sha
    assert len(read_trace(path)) == 5
    assert (tmp_path / "mix.jsonl.sha256").read_text().strip() == sha
    out = tmp_path / "cli.jsonl"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "pd_trace.py"),
         "--workload", "S", "--seed", "3", "--requests", "4",
         "--qps", "2", "--out", str(out)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert trace_sha256(out) == json.loads(proc.stdout)["trace_sha256"]


def test_queue_metric_includes_queue_wait():
    # planned arrival 0, actually submitted at 20ms, first token at 80ms
    sc = score(0, 20_000_000, [80_000_000, 130_000_000], 2, None)
    assert sc["ttft_ms"] == 80.0
    assert sc["service_ttft_ms"] == 60.0
    assert sc["ttft_ms"] >= sc["service_ttft_ms"]
    timed = score(0, 0, [], 2, "queue_timeout")
    assert not timed["passed"]
    coalesced = score(0, 0, [80_000_000, 80_000_000], 2, "coalesced_events")
    assert not coalesced["passed"]
