"""Task 10: paired comparison gates, zero baseline, warmup exclusion."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.pd_compare import compare


def _req(rid, passed=True, is_long=False, input_len=128, ttft=50.0,
         first_gap=10.0, steady=9.0, max_itl=10.0, error=None, warmup=False,
         tokens=(1, 2)):
    return {
        "rid": rid,
        "input_len": input_len,
        "max_tokens": 64,
        "is_long": is_long,
        "passed": passed,
        "error": error,
        "ttft_ms": ttft,
        "service_ttft_ms": max(0.0, ttft - 5.0),
        "first_gap_ms": first_gap,
        "steady_itl_ms": [steady],
        "max_itl_ms": max_itl,
        "itl_ms": [first_gap, steady],
        "tokens": list(tokens),
        "total_ms": 200.0,
        "arrival_ns": 0,
        "submit_ns": 0,
        "warmup": warmup,
    }


def _make_run(
    root: Path,
    name: str,
    *,
    config_overrides=None,
    requests=None,
    wall_s=10.0,
    metrics_overrides=None,
):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    requests = list(requests or [])
    cfg = {
        "tag": name,
        "system": "self_pd",
        "model": "qwen3-0.6b",
        "seed": 11,
        "workload": "M",
        "qps": 1.0,
        "slo_ttft_ms": 1000.0,
        "slo_itl_ms": 50.0,
        "trace_sha256": "trace-abc",
        "trace_meta": {
            "workload": "M", "seed": 11, "qps": 1.0, "requests": len(requests),
        },
        "trace_requests": len(requests),
        "policy": "fifo",
        "chunk_blocks": 2,
        "slots": 2,
        "backend": "cuda",
        "max_inflight": 8,
        "warmup_included": False,
        "warmup_requests": 0,
    }
    if config_overrides:
        cfg.update(config_overrides)
    metrics = {
        "wall_s": wall_s,
        "tag": name,
        "system": cfg["system"],
        "trace_sha256": cfg["trace_sha256"],
        "slo_ttft_ms": cfg["slo_ttft_ms"],
        "slo_itl_ms": cfg["slo_itl_ms"],
        "num_requests": len(requests),
    }
    if metrics_overrides:
        metrics.update(metrics_overrides)
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    with (d / "requests.jsonl").open("w", encoding="utf-8") as f:
        for r in requests:
            f.write(json.dumps(r) + "\n")
    (d / "events.jsonl").write_text("", encoding="utf-8")
    (d / "decisions.jsonl").write_text("", encoding="utf-8")
    return d


def test_refuse_unpaired_runs(tmp_path):
    reqs = [_req("r1"), _req("r2")]
    a = _make_run(tmp_path, "a", requests=reqs)
    for key, val, match in [
        ("model", "qwen3-7b", "model"),
        ("seed", 23, "seed"),
        ("slo_ttft_ms", 500.0, "slo_ttft"),
        ("slo_itl_ms", 30.0, "slo_itl"),
        ("trace_sha256", "other-trace", "trace"),
    ]:
        b = _make_run(tmp_path, f"b_{key}", config_overrides={key: val}, requests=reqs)
        with pytest.raises(ValueError, match=match):
            compare([a, b])


def test_zero_baseline_relative_gain_is_none(tmp_path):
    base = _make_run(
        tmp_path, "base",
        requests=[_req("b1", passed=False), _req("b2", passed=False)],
        wall_s=10.0,
    )
    best = _make_run(
        tmp_path, "best",
        requests=[_req("c1"), _req("c2")],
        wall_s=10.0,
    )
    summary = compare([base, best])
    assert summary["relative_gain_if_baseline_zero"] is None
    assert summary["baseline_goodput_req_s"] == 0.0
    assert summary["best_goodput_req_s"] > 0
    assert summary["counts"]["warmup_included"] == 0


def test_warmup_excluded_and_counts(tmp_path):
    reqs = [
        _req("normal"),
        _req("warmup-0", warmup=True),
        _req("warmup-1", warmup=True),
    ]
    run = _make_run(
        tmp_path, "warmed",
        config_overrides={"trace_meta": {
            "workload": "M", "seed": 11, "qps": 1.0, "requests": 1,
        }, "trace_requests": 1},
        requests=reqs,
    )
    summary = compare([run])
    assert summary["counts"]["warmup_included"] == 0
    assert summary["counts"]["warmup_excluded"] == 2
    assert summary["runs"][0]["counts"]["warmup_included"] == 0
    assert summary["runs"][0]["requests_seen"] == 1
    assert summary["runs"][0]["planned"] == 1


def test_exclude_bad_runs(tmp_path):
    good = _make_run(tmp_path, "good", requests=[_req("r1")])
    bad_corr = _make_run(
        tmp_path, "bad_corr",
        config_overrides={"correctness_ok": False}, requests=[_req("r1")],
    )
    prof = _make_run(
        tmp_path, "prof", config_overrides={"profiling": True},
        requests=[_req("r1")],
    )
    summary = compare([good, bad_corr, prof])
    reasons = {e["tag"]: e["reason"] for e in summary["excluded"]}
    assert reasons["bad_corr"] == "correctness_failed"
    assert reasons["prof"] == "profiling_run"
    assert summary["counts"]["excluded_runs"] == 2
    assert len(summary["runs"]) == 3
    assert summary["runs"][0]["excluded_reason"] is None


def test_summary_metrics_and_comparison(tmp_path):
    long_req = _req("long", is_long=True, input_len=3072, first_gap=200.0,
                    passed=False, ttft=1200.0)
    base = _make_run(
        tmp_path, "base",
        requests=[_req("s1"), long_req],
        wall_s=10.0,
    )
    fast = _make_run(
        tmp_path, "fast",
        requests=[_req("s1", first_gap=20.0, ttft=40.0),
                  _req("long", is_long=True, input_len=3072, first_gap=60.0,
                       ttft=500.0)],
        wall_s=10.0,
    )
    summary = compare([base, fast])
    assert summary["pairing"]["trace_sha256"] == "trace-abc"
    assert summary["baseline_tag"] == "base"
    assert summary["best_tag"] == "fast"
    assert summary["relative_gain_if_baseline_zero"] is not None
    assert summary["counts"]["warmup_included"] == 0
    assert len(summary["runs"]) == 2
    assert summary["runs"][0]["long"]["n"] == 1
    assert summary["runs"][0]["short"]["n"] == 1
    assert summary["comparisons"][1]["goodput_gain_abs"] > 0
