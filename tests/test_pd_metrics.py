"""Tests for the unified streaming metric (task 1)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.pd_metrics import percentile, score


def test_gap_and_queue():
    r = score(0, 20_000_000, [80_000_000, 170_000_000, 190_000_000], 3, None)
    assert r["itl_ms"] == [90.0, 20.0]
    assert r["steady_itl_ms"] == [20.0]
    assert not r["passed"]
    assert r["error"] is None
    assert r["ttft_ms"] == 80.0
    assert r["service_ttft_ms"] == 60.0
    assert r["first_gap_ms"] == 90.0
    assert r["second_ms"] == 170.0


def test_single_token_only_ttft():
    assert score(0, 0, [1_000_000_000], 1, None)["passed"]
    r = score(0, 0, [1_000_000_000], 1, None)
    assert r["first_gap_ms"] is None
    assert r["second_ms"] is None
    assert r["itl_ms"] == []
    assert r["steady_itl_ms"] == []
    assert not score(0, 0, [1_000_000_001], 1, None)["passed"]


def test_zero_and_missing_tokens():
    r = score(0, 0, [], 0, None)
    assert not r["passed"] and r["error"]
    r = score(0, 0, [80_000_000], 2, None)
    assert not r["passed"]
    assert r["error"].startswith("token_count_mismatch")
    r = score(0, 0, [80_000_000, 170_000_000], 2, "boom")
    assert not r["passed"] and r["error"] == "boom"


def test_clock_rollback():
    r = score(0, 10_000_000, [5_000_000, 20_000_000], 2, None)
    assert not r["passed"] and r["error"] == "token_before_submit"
    r = score(0, 0, [80_000_000, 70_000_000], 2, None)
    assert not r["passed"] and "non_monotonic" in r["error"]
    r = score(20_000_000, 10_000_000, [80_000_000], 1, None)
    assert not r["passed"] and r["error"] == "submit_before_arrival"


def test_24_tokens_23_intervals_22_steady():
    times = [1_000_000_000 + i * 20_000_000 for i in range(24)]
    r = score(0, 0, times, 24, None)
    assert len(r["itl_ms"]) == 23
    assert len(r["steady_itl_ms"]) == 22
    assert r["passed"]


def test_ttft_exact_limit_passes_and_fails_next_ns():
    assert score(0, 0, [1_000_000_000, 1_010_000_000], 2, None)["passed"]
    assert not score(0, 0, [1_000_000_001, 1_010_000_000], 2, None)["passed"]


def test_percentile_ceil_convention():
    vals = [1.0, 2.0, 3.0, 4.0]
    assert percentile(vals, 0.5) == 2.0
    assert percentile(vals, 0.99) == 4.0
    assert percentile([], 0.5) is None
    assert math.isclose(percentile(vals, 1.0), 4.0)
