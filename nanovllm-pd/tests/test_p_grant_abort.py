"""Regression: P do_grant must re-check live/epoch after waiting for a send slot."""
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


def _wait_for(engine, path: Path, pred, timeout_s: float = 45.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        engine.poll()
        recs = _read_events(path)
        hit = pred(recs)
        if hit:
            return hit
        time.sleep(0.002)
    raise AssertionError(f"timeout waiting for event condition ({timeout_s}s)")


def _wait_result(engine, rid: str, timeout_s: float = 40.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for res in engine.poll():
            if str(res.get("req_id")) == rid:
                return res
        time.sleep(0.002)
    raise AssertionError(f"request {rid} did not finish in {timeout_s}s")


def test_abort_around_grant_wait_keeps_p_alive(tmp_path):
    event_log = tmp_path / "events.jsonl"
    eng = PDEngine(
        p_device=0, d_device=1, strict_greedy=True,
        p_blocks=128, d_blocks=32, p_batch_tokens=4096,
        max_model_len=4096, transfer_port=14971,
        event_log=str(event_log), slots=1, chunk_blocks=2,
        backend="cuda",
    )
    try:
        eng.generate(pd.build_prompt_list([128], seed=801, unique_first=True)[0], 2)
        for i in range(3):
            prompt = pd.build_prompt_list([512], seed=810 + i, unique_first=True)[0]
            rid = eng.submit(prompt, 16)
            # Wait until the second chunk grant/progress (P is busy granting /
            # packing chunks under a single send slot), then cancel.
            _wait_for(
                eng, event_log,
                lambda recs, rid=rid: [
                    e for e in recs
                    if str(e.get("rid")) == rid
                    and e.get("event") == "grant"
                    and int(e.get("chunk_start", 0)) >= 2
                ],
            )
            res = eng.abort(rid, reason=f"cancel_grant_{i}")
            assert res is not None and res["error"] == f"cancel_grant_{i}"
            nxt_prompt = pd.build_prompt_list(
                [448], seed=820 + i, unique_first=True
            )[0]
            nxt = eng.submit(nxt_prompt, 8)
            done = _wait_result(eng, nxt, timeout_s=40.0)
            assert done["error"] is None and len(done["tokens"]) == 8
    finally:
        eng.close()
