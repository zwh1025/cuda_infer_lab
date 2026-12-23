"""CPU regression: request_timeout_s must also apply to submitted requests."""
from __future__ import annotations

import time

from kv_transfer import events
from pd_engine import PDEngine


class StuckEngine(PDEngine):
    """Fake engine whose submitted requests never finish unless aborted."""

    def __init__(self):
        self.policy = "fifo"
        self.chunk_blocks = 2
        self.backend = "torch"
        self.slots = 2
        self.p_ready = True
        self.d_ready = True
        self._next = 0
        self._live: dict[str, dict] = {}
        self.aborted: list[tuple[str, str]] = []
        self.submit_thresholds: list[tuple[float, float]] = []

    def submit(self, token_ids, max_tokens, *, arrival_ns=None,
               submit_ns=None, epoch=1, slo_ttft_ms=None, slo_itl_ms=None):
        self._next += 1
        rid = str(self._next)
        self.submit_thresholds.append((
            float(1000.0 if slo_ttft_ms is None else slo_ttft_ms),
            float(50.0 if slo_itl_ms is None else slo_itl_ms),
        ))
        now = events.now_ns()
        self._live[rid] = {
            "arrival_ns": int(arrival_ns if arrival_ns is not None else now),
            "submit_ns": int(submit_ns if submit_ns is not None else now),
            "max_tokens": int(max_tokens),
            "prompt_len": len(token_ids),
        }
        return rid

    def poll(self):
        return []

    def abort(self, rid, epoch=None, reason="aborted"):
        self.aborted.append((rid, reason))
        info = self._live.pop(rid, None)
        if info is None:
            return None
        return self._timeout_result(
            req_id=rid,
            arrival_ns=info["arrival_ns"],
            now_ns=events.now_ns(),
            max_tokens=info["max_tokens"],
            prompt_len=info["prompt_len"],
            error=reason,
        )


def test_run_trace_times_out_submitted_request():
    eng = StuckEngine()
    trace = [
        {"rid": "hung-1", "arrival_ns": 0, "input_ids": [1, 2, 3],
         "max_tokens": 8},
    ]
    t0 = time.time()
    out = eng.run_trace(
        trace, max_inflight=1, request_timeout_s=0.05,
    )
    assert time.time() - t0 < 3.0
    assert out["num_requests"] == 1
    assert out["timeout_requests"] == 1
    assert out["counts"]["timeouts"] == 1
    res = out["results"][0]
    assert res["rid"] == "hung-1"
    assert res["timed_out"] is True
    assert res["passed"] is False
    assert res["error"] == "request_timeout"
    assert eng.aborted == [("1", "request_timeout")]


def test_run_trace_timeout_distinguishes_submitted_and_queued():
    eng = StuckEngine()
    trace = [
        {"rid": "submitted", "arrival_ns": 0, "input_ids": [1, 2],
         "max_tokens": 4},
        {"rid": "queued", "arrival_ns": 0, "input_ids": [3, 4],
         "max_tokens": 4},
    ]
    out = eng.run_trace(trace, max_inflight=1, request_timeout_s=0.05)
    by_rid = {r["rid"]: r for r in out["results"]}
    assert out["timeout_requests"] == 2
    assert by_rid["submitted"]["error"] == "request_timeout"
    assert by_rid["submitted"]["timed_out"] is True
    assert by_rid["queued"]["error"] == "queue_timeout"
    assert by_rid["queued"]["timed_out"] is True
    assert eng.aborted == [("1", "request_timeout")]


def test_run_workload_times_out_submitted_request():
    eng = StuckEngine()
    t0 = time.time()
    out = eng.run_workload(
        [[1, 2]], 4, qps=0.0, max_inflight=1, request_timeout_s=0.05,
    )
    assert time.time() - t0 < 3.0
    assert len(out["results"]) == 1
    res = out["results"][0]
    assert res["timed_out"] is True
    assert res["error"] == "request_timeout"
    assert out["timeout_requests"] == 1
    assert eng.aborted == [("1", "request_timeout")]


def test_slo_thresholds_propagate_to_submit():
    eng = StuckEngine()
    trace = [
        {"rid": "trace-custom", "arrival_ns": 0, "input_ids": [1, 2],
         "max_tokens": 4},
    ]
    eng.run_trace(
        trace, max_inflight=1, request_timeout_s=0.05,
        slo_ttft_ms=123.0, slo_itl_ms=17.0,
    )
    assert eng.submit_thresholds[-1] == (123.0, 17.0)
    eng2 = StuckEngine()
    eng2.run_workload(
        [[1, 2]], 4, qps=0.0, max_inflight=1, request_timeout_s=0.05,
        slo_ttft_ms=234.0, slo_itl_ms=19.0,
    )
    assert eng2.submit_thresholds[-1] == (234.0, 19.0)


class CompletingEngine(StuckEngine):
    """Fake engine that completes a request at a controllable fake time."""

    def __init__(self, offset_s: float = 0.03, include_t_done_ns: bool = True):
        super().__init__()
        self.offset_s = float(offset_s)
        self.include_t_done_ns = bool(include_t_done_ns)
        self._records: dict[str, dict] = {}

    def submit(self, token_ids, max_tokens, *, arrival_ns=None,
               submit_ns=None, epoch=1, slo_ttft_ms=None, slo_itl_ms=None):
        rid = super().submit(
            token_ids, max_tokens, arrival_ns=arrival_ns,
            submit_ns=submit_ns, epoch=epoch,
            slo_ttft_ms=slo_ttft_ms, slo_itl_ms=slo_itl_ms,
        )
        info = self._live[rid]
        rec = self._new_record(
            rid, list(token_ids), max_tokens,
            info["arrival_ns"], info["submit_ns"], 1,
        )
        rec["slo_ttft_ms"] = float(
            1000.0 if slo_ttft_ms is None else slo_ttft_ms
        )
        rec["slo_itl_ms"] = float(
            50.0 if slo_itl_ms is None else slo_itl_ms
        )
        first_ns = info["submit_ns"] + 1_000_000
        done_ns = info["submit_ns"] + int(self.offset_s * 1e9)
        rec["prefilled"] = {"first_token": 5}
        rec["tokens"] = [5, 6]
        rec["token_times_ns"] = [first_ns, done_ns]
        rec["done"] = {"tokens": [6], "itl_ms": [(done_ns - first_ns) / 1e6]}
        rec["t_done_ns"] = done_ns
        self._records[rid] = rec
        return rid

    def poll(self):
        out = []
        for rid, rec in list(self._records.items()):
            self._records.pop(rid, None)
            self._live.pop(rid, None)
            res = self._finalize(rec)
            if not self.include_t_done_ns:
                res.pop("t_done_ns", None)
            out.append(res)
        return out


def test_run_trace_late_completion_is_marked_timeout():
    eng = CompletingEngine(offset_s=0.08)
    out = eng.run_trace(
        [{"rid": "late", "arrival_ns": 0, "input_ids": [1, 2],
          "max_tokens": 2}],
        max_inflight=1, request_timeout_s=0.05,
        slo_ttft_ms=1000.0, slo_itl_ms=1000.0,
    )
    res = out["results"][0]
    assert res["timed_out"] is True
    assert res["passed"] is False
    assert res["error"] == "request_timeout"
    assert out["timeout_requests"] == 1
    assert out["completed"] == 0
    assert eng.aborted == []  # finished; no abort needed


def test_run_trace_late_completion_uses_token_time_fallback():
    eng = CompletingEngine(offset_s=0.08, include_t_done_ns=False)
    out = eng.run_trace(
        [{"rid": "late2", "arrival_ns": 0, "input_ids": [1, 2],
          "max_tokens": 2}],
        max_inflight=1, request_timeout_s=0.05,
        slo_ttft_ms=1000.0, slo_itl_ms=1000.0,
    )
    res = out["results"][0]
    assert res["timed_out"] is True
    assert res["error"] == "request_timeout"


def test_run_trace_on_time_completion_still_passes():
    eng = CompletingEngine(offset_s=0.03)
    out = eng.run_trace(
        [{"rid": "ontime", "arrival_ns": 0, "input_ids": [1, 2],
          "max_tokens": 2}],
        max_inflight=1, request_timeout_s=0.05,
        slo_ttft_ms=1000.0, slo_itl_ms=1000.0,
    )
    res = out["results"][0]
    assert res["timed_out"] is False
    assert res["error"] is None
    assert res["passed"] is True
    assert out["timeout_requests"] == 0
    assert out["completed"] == 1


def test_run_workload_late_completion_is_marked_timeout():
    eng = CompletingEngine(offset_s=0.08)
    out = eng.run_workload(
        [[1, 2]], 2, qps=0.0, max_inflight=1, request_timeout_s=0.05,
        slo_ttft_ms=1000.0, slo_itl_ms=1000.0,
    )
    res = out["results"][0]
    assert res["timed_out"] is True
    assert res["passed"] is False
    assert res["error"] == "request_timeout"
    assert out["timeout_requests"] == 1
    assert eng.aborted == []
