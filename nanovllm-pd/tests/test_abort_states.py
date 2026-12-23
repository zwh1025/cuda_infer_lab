"""Regression: abort must clean D states waiting_prepare / imports / running."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires two visible CUDA GPUs for dual-worker tests",
)

from pd_engine import PDEngine  # noqa: E402
import pd_common as pd  # noqa: E402


def _read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _wait_for(engine, path: Path, pred, timeout_s: float = 60.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        engine.poll()
        recs = _read_events(path)
        hit = pred(recs)
        if hit:
            return hit, recs
        time.sleep(0.002)
    raise AssertionError(f"timeout waiting for event condition ({timeout_s}s)")


def _events_for(recs: list[dict], rid: str, name: str) -> list[dict]:
    return [
        e for e in recs
        if str(e.get("rid")) == rid and e.get("event") == name
    ]


def _wait_result(engine, rid: str, timeout_s: float = 40.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for res in engine.poll():
            if str(res.get("req_id")) == rid:
                return res
        time.sleep(0.002)
    raise AssertionError(f"request {rid} did not finish in {timeout_s}s")


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    event_log = tmp_path_factory.mktemp("abort_states") / "events.jsonl"
    eng = PDEngine(
        p_device=0, d_device=1, strict_greedy=True,
        p_blocks=128, d_blocks=16, p_batch_tokens=4096,
        max_model_len=4096, transfer_port=14965,
        event_log=str(event_log), slots=2, chunk_blocks=2,
        backend="cuda",
    )
    try:
        eng.generate(pd.build_prompt_list([128], seed=999, unique_first=True)[0], 2)
        yield eng, Path(event_log)
    finally:
        eng.close()


def test_abort_running_stops_decode_and_frees_blocks(engine):
    eng, event_log = engine
    prompt = pd.build_prompt_list([448], seed=41, unique_first=True)[0]
    rid = eng.submit(prompt, 128)

    # Wait until the request is actively decoding on D, then abort it.
    _wait_for(
        eng, event_log,
        lambda recs: _events_for(recs, rid, "decode_step_begin"),
    )
    aborted = eng.abort(rid, reason="test_abort_running")
    assert aborted is not None and aborted["error"] == "test_abort_running"

    err, recs = _wait_for(
        eng, event_log,
        lambda recs: [
            e for e in _events_for(recs, rid, "error")
            if e.get("state") == "running"
        ],
    )
    err_ts = err[0]["ts_ns"]
    # The D worker must not keep emitting decode steps after noticing abort.
    time.sleep(0.15)
    eng.poll()
    recs = _read_events(event_log)
    assert not [
        e for e in _events_for(recs, rid, "decode_step_end")
        if e["ts_ns"] > err_ts
    ]

    # Aborted pages must be reusable by the next request.
    next_prompt = pd.build_prompt_list([448], seed=42, unique_first=True)[0]
    next_rid = eng.submit(next_prompt, 8)
    res = _wait_result(eng, next_rid, timeout_s=40.0)
    assert res["error"] is None and len(res["tokens"]) == 8


def test_abort_waiting_prepare_and_running_release_resources(engine):
    eng, event_log = engine
    holder_prompt = pd.build_prompt_list([512], seed=51, unique_first=True)[0]
    holder = eng.submit(holder_prompt, 256)
    _wait_for(
        eng, event_log,
        lambda recs: _events_for(recs, holder, "decode_step_begin"),
    )

    # d_blocks=16; holder reserves 12 blocks -> waiter needs 8 blocks and
    # must enter waiting_prepare.
    waiter_prompt = pd.build_prompt_list([448], seed=52, unique_first=True)[0]
    waiter = eng.submit(waiter_prompt, 16)
    wait_ev, _ = _wait_for(
        eng, event_log,
        lambda recs: _events_for(recs, waiter, "prepare_wait"),
        timeout_s=40.0,
    )
    assert wait_ev[0]["free_blocks"] < wait_ev[0]["required_blocks"]

    aborted_w = eng.abort(waiter, reason="abort_waiting")
    assert aborted_w is not None and aborted_w["error"] == "abort_waiting"
    _wait_for(
        eng, event_log,
        lambda recs: [
            e for e in _events_for(recs, waiter, "error")
            if e.get("state") == "waiting_prepare"
        ],
    )
    aborted_h = eng.abort(holder, reason="abort_holder")
    assert aborted_h is not None and aborted_h["error"] == "abort_holder"
    _wait_for(
        eng, event_log,
        lambda recs: [
            e for e in _events_for(recs, holder, "error")
            if e.get("state") == "running"
        ],
    )

    # Let the in-flight decode step (if any) retire; aborted waiter must never
    # start import/grant/decode afterwards.
    time.sleep(0.15)
    eng.poll()
    recs = _read_events(event_log)
    assert not _events_for(recs, waiter, "import_enqueue")
    assert not _events_for(recs, waiter, "grant")
    assert not _events_for(recs, waiter, "decode_ready")

    # All 16 D blocks must now be available: a request needing 9 blocks
    # imports and completes without hanging behind stale waiting_prepare.
    next_prompt = pd.build_prompt_list([512], seed=53, unique_first=True)[0]
    next_rid = eng.submit(next_prompt, 16)
    res = _wait_result(eng, next_rid, timeout_s=40.0)
    assert res["error"] is None and len(res["tokens"]) == 16
