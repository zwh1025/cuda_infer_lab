"""Task 2: two-GPU binding and max_tokens=1 no-import behavior."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires two visible CUDA GPUs for dual-worker tests",
)

from kv_transfer import events  # noqa: E402
from pd_engine import PDEngine  # noqa: E402


@pytest.fixture(scope="module")
def engine_ctx(tmp_path_factory):
    event_log = tmp_path_factory.mktemp("devices") / "events.jsonl"
    engine = PDEngine(
        p_device=0, d_device=1, strict_greedy=True,
        transfer_port=14910, event_log=str(event_log),
    )
    try:
        # 预热 paged prefill + decode 路径（FlashInfer 首次 JIT 不计入测试）
        engine.generate([7000 + i for i in range(128)], 2)
        yield engine, event_log
    finally:
        engine.close()


def test_two_uuids(engine_ctx):
    engine, _ = engine_ctx
    rp, rd = engine.p_ready, engine.d_ready
    assert rp["role"] == "prefill" and rd["role"] == "decode"
    assert rp["uuid"] != rd["uuid"]
    assert rp["rank"] == rd["rank"] == 0
    assert rp["device_index"] == 0 and rd["device_index"] == 1
    assert rp["model"] == rd["model"]
    assert rp["strict_greedy"] and rd["strict_greedy"]
    assert rp["kv_shape"][0] == 2
    assert rp["block_bytes"] > 0 and rd["block_bytes"] == rp["block_bytes"]


def test_greedy_one_token_no_import(engine_ctx):
    engine, event_log = engine_ctx
    prompt = [1000 + i for i in range(65)]
    r = engine.generate(prompt, 1)
    assert r["error"] is None
    assert len(r["tokens"]) == 1
    assert len(r["token_times_ns"]) == 1
    assert r["itl_ms"] == []
    assert r["first_gap_ms"] is None
    assert r["import_ms"] is None
    assert r["ttft_ms"] is not None
    rid = r["req_id"]
    evs = [e for e in events.read_events(event_log) if e["rid"] == rid]
    names = [e["event"] for e in evs]
    assert "first_ready" in names
    assert "pack_begin" not in names
    assert "grant" not in names
    assert "import_enqueue" not in names
    assert "release" in names


def test_greedy_one_token_async_path(engine_ctx):
    engine, event_log = engine_ctx
    prompt = [2000 + i for i in range(64)]
    rid = engine.submit(prompt, 1)
    results = []
    for _ in range(10000):
        results.extend(engine.poll())
        if any(r["req_id"] == rid for r in results):
            break
    assert results, "async max_tokens=1 request did not finish"
    r = results[0]
    assert r["error"] is None
    assert len(r["tokens"]) == 1
    assert r["import_ms"] is None
    evs = [e for e in events.read_events(event_log) if e["rid"] == rid]
    assert not any(e["event"] == "import_enqueue" for e in evs)
