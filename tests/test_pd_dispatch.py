"""Task 9: dispatch scheduling, fixed arrivals, backpressure and timeouts."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.pd_trace import build_trace, dispatch


def test_fixed_arrivals_slow_vs_fast():
    trace = build_trace("M", 11, 12, 2.0)
    arrivals = [r["arrival_ns"] for r in trace]
    fast = dispatch(
        trace, ["http://a", "http://b"], max_inflight=2,
        timeout_s=60.0, durations_ns=2_000_000,
    )
    slow = dispatch(
        trace, ["http://a", "http://b"], max_inflight=2,
        timeout_s=60.0, durations_ns=5_000_000_000,
    )
    assert [r["arrival_ns"] for r in fast] == arrivals
    assert [r["arrival_ns"] for r in slow] == arrivals
    assert all(r["planned_arrival_ns"] == a for r, a in zip(fast, arrivals))
    assert len(fast) == len(trace) and len(slow) == len(trace)
    completed = sum(1 for r in slow if r["status"] == "completed")
    failed = sum(1 for r in slow if r["status"] in ("failed", "queue_timeout"))
    assert completed + failed == len(trace)
    # queued requests record wait time, never rewrite arrival
    queued = [r for r in slow if (r.get("queue_wait_ns") or 0) > 0]
    if queued:
        for r in queued:
            assert r["submit_ns"] >= r["planned_arrival_ns"]
            assert r["queue_wait_ns"] == r["submit_ns"] - r["planned_arrival_ns"]


def test_queue_timeout_from_planned_arrival():
    trace = [
        {"rid": "slow", "arrival_ns": 0, "service_ns": 100_000_000_000},
        {"rid": "waiting", "arrival_ns": 1_000_000_000, "service_ns": 1_000_000},
    ]
    out = dispatch(
        trace, ["e0"], max_inflight=1, timeout_s=60.0,
    )
    assert out[0]["status"] == "completed"
    assert out[0]["submit_ns"] == 0
    assert out[1]["status"] == "queue_timeout"
    assert out[1]["timed_out"] is True
    assert out[1]["error"] == "queue_timeout"
    assert out[1]["submit_ns"] is None
    assert out[1]["planned_arrival_ns"] == 1_000_000_000
    assert out[1]["queue_wait_ns"] == 60_000_000_000
    completed = sum(1 for r in out if r["status"] == "completed")
    failed = sum(1 for r in out if r["status"] in ("failed", "queue_timeout"))
    assert completed + failed == len(trace)


def test_least_inflight_tie_rotates():
    trace = [
        {"rid": f"r{i}", "arrival_ns": 0, "service_ns": 1_000_000_000}
        for i in range(4)
    ]
    out = dispatch(trace, ["e0", "e1"], max_inflight=2)
    # capacity 2: first two go one to each endpoint (tie rotates from e0 -> e1)
    assigned = [r["endpoint"] for r in out if r["endpoint"] is not None]
    assert assigned[:2] == ["e0", "e1"]
    assert len(set(assigned[:2])) == 2


def test_invalid_endpoints_and_inflight():
    with pytest.raises(ValueError):
        dispatch([], [], max_inflight=1)
    with pytest.raises(ValueError):
        dispatch([], ["e0"], max_inflight=0)
