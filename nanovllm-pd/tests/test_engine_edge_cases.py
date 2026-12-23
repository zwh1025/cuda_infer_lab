"""CPU regression: parent abort epoch check and custom SLO thresholds."""
from __future__ import annotations

import queue

from kv_transfer import events
from pd_engine import PDEngine


def _fake_parent_engine() -> PDEngine:
    eng = object.__new__(PDEngine)
    eng.policy = "fifo"
    eng.chunk_blocks = 2
    eng.backend = "torch"
    eng.slo_ttft_ms = 1000.0
    eng.slo_itl_ms = 50.0
    eng._rid = 0
    eng._pending = {}
    eng.p_cmd = queue.Queue()
    eng.d_cmd = queue.Queue()
    return eng


def _make_rec(eng: PDEngine, epoch: int = 1):
    arrival = 1_000_000
    rec = eng._new_record("1", [1, 2, 3], 3, arrival, arrival, epoch)
    rec["prefilled"] = {"first_token": 7, "n_blocks": 1}
    rec["tokens"] = [7, 8, 9]
    rec["token_times_ns"] = [
        arrival + 100_000_000,   # TTFT 100 ms
        arrival + 140_000_000,   # ITL 40 ms
        arrival + 180_000_000,   # ITL 40 ms
    ]
    rec["done"] = {"tokens": [8, 9], "itl_ms": [40.0, 40.0]}
    rec["t_done_ns"] = arrival + 180_000_000
    return rec


def test_parent_abort_stale_epoch_does_not_touch_current_request():
    eng = _fake_parent_engine()
    rec = _make_rec(eng, epoch=2)
    eng._pending["1"] = rec
    assert eng.abort("1", epoch=1, reason="stale") is None
    assert eng._pending.get("1") is rec
    assert eng.p_cmd.empty() and eng.d_cmd.empty()
    assert rec.get("error") is None
    # Matching epoch still aborts and releases normally.
    res = eng.abort("1", epoch=2, reason="real_abort")
    assert res is not None and res["error"] == "real_abort"
    assert "1" not in eng._pending
    dcmd = eng.d_cmd.get_nowait()
    assert dcmd == {
        "cmd": "abort", "req_id": "1", "epoch": 2, "reason": "real_abort",
    }
    pcmd = eng.p_cmd.get_nowait()
    assert pcmd["cmd"] == "release" and pcmd["req_id"] == "1"


def test_finalize_uses_custom_slo_thresholds():
    eng = _fake_parent_engine()
    rec = _make_rec(eng, epoch=1)
    res = eng._finalize(rec)
    assert res["error"] is None
    assert res["passed"] is True  # 100ms TTFT <= 1000, 40ms ITL <= 50
    assert res["t_done_ns"] == rec["t_done_ns"]

    rec["slo_itl_ms"] = 20.0
    res = eng._finalize(rec)
    assert res["error"] is None
    assert res["passed"] is False

    rec["slo_itl_ms"] = 50.0
    rec["slo_ttft_ms"] = 50.0
    res = eng._finalize(rec)
    assert res["error"] is None
    assert res["passed"] is False

    rec["slo_ttft_ms"] = 100.0
    res = eng._finalize(rec)
    assert res["error"] is None
    assert res["passed"] is True
