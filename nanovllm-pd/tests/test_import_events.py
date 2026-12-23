"""Task 3: bounded send-buffer pool and V0 stage event ordering."""
from __future__ import annotations

import pytest
import torch

from kv_transfer import events
from kv_transfer.pool import SlotPool

pytestmark_hw = pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires two visible CUDA GPUs for dual-worker tests",
)


def test_slot_pool_single_slot():
    pool = SlotPool(10, nslots=1)
    lease = pool.reserve(7)
    assert lease is not None
    assert pool.in_use_bytes == 7
    assert pool.reserve(1) is None  # 唯一的槽仍在使用
    pool.release(lease)
    assert pool.in_use_bytes == 0
    assert pool.active_leases == 0
    # 复用后旧租约不得释放新占用
    lease2 = pool.reserve(4)
    assert lease2.generation > lease.generation
    pool.release(lease)
    assert pool.active_leases == 1 and pool.in_use_bytes == 4
    pool.release(lease2)
    assert pool.active_leases == 0


def test_slot_pool_bounded_allocations():
    calls = []

    def factory(slot_id, capacity):
        calls.append((slot_id, capacity))
        return f"buf-{slot_id}"

    pool = SlotPool([100, 200], buffer_factory=factory)
    assert pool.buffer_allocations == 2
    a = pool.reserve(50)
    b = pool.reserve(150)
    assert a is not None and b is not None and a.buffer != b.buffer
    assert pool.reserve(1) is None
    pool.release(a)
    c = pool.reserve(100)
    assert c.buffer == "buf-0"
    assert pool.buffer_allocations == 2
    pool.release(c)
    pool.release(b)
    assert pool.in_use_bytes == 0


def test_events_emit_order(tmp_path):
    path = tmp_path / "events.jsonl"
    events.configure(path, worker="test", clock="monotonic_ns")
    try:
        events.emit("r1", 1, "first_ready", 100)
        events.emit("r1", 1, "pack_begin", 200, n_blocks=7)
        events.emit("r1", 1, "publish", 300, bytes=123)
    finally:
        events.close()
    recs = events.read_events(path)
    assert [r["event"] for r in recs] == ["first_ready", "pack_begin", "publish"]
    assert recs[1]["n_blocks"] == 7
    assert recs[0]["worker"] == "test"
    assert recs[0]["ts_ns"] == 100


@pytestmark_hw
def test_v0_events_and_pool_reuse(tmp_path):
    from pd_engine import PDEngine

    event_log = tmp_path / "events.jsonl"
    engine = PDEngine(
        p_device=0, d_device=1, strict_greedy=True,
        p_blocks=64, d_blocks=64, p_batch_tokens=2048,
        max_model_len=4096, transfer_port=14912,
        event_log=str(event_log), slots=1,
    )
    rids = []
    results = []
    try:
        # 预热一次，不把首次 JIT 混入 3 条 V0 事件请求。
        engine.generate([2500 + i for i in range(128)], 2)
        for i in range(3):
            prompt = [3000 + i * 500 + j for j in range(448)]
            r = engine.generate(prompt, 4)
            rids.append(r["req_id"])
            results.append(r)
    finally:
        engine.close()

    for r in results:
        assert r["error"] is None
        assert len(r["tokens"]) == 4
        assert len(r["itl_ms"]) == 3
        assert r["n_blocks"] == 7
        assert r["first_gap_ms"] is not None

    evs = events.read_events(event_log)
    by_rid = {rid: [e for e in evs if e["rid"] == rid] for rid in rids}
    required = [
        "first_ready", "pack_begin", "pack_end", "d2h_done", "publish",
        "import_enqueue", "grant", "recv_begin", "recv_end",
        "h2d_done", "scatter_done", "decode_ready",
    ]
    for rid in rids:
        names = [e["event"] for e in by_rid[rid]]
        for name in required:
            assert name in names, (rid, name, names)
        ts = {}
        for e in by_rid[rid]:
            ts.setdefault(e["event"], e["ts_ns"])
        assert ts["first_ready"] <= ts["import_enqueue"] <= ts["grant"]
        assert ts["grant"] <= ts["pack_begin"]
        assert ts["pack_begin"] <= ts["pack_end"] <= ts["d2h_done"] <= ts["publish"]
        assert ts["publish"] <= ts["recv_begin"]
        assert ts["recv_begin"] <= ts["recv_end"] <= ts["h2d_done"] <= ts["scatter_done"]
        assert ts["scatter_done"] <= ts["decode_ready"]
        # Real CUDA-event stage timing: scatter_ms must not be hard-coded 0.
        h2d_evs = [e for e in by_rid[rid] if e["event"] == "h2d_done"]
        scatter_evs = [e for e in by_rid[rid] if e["event"] == "scatter_done"]
        assert h2d_evs and h2d_evs[0].get("h2d_ms") is not None
        assert scatter_evs and scatter_evs[0].get("scatter_ms") is not None
        assert scatter_evs[0]["scatter_ms"] >= 0.0
        assert scatter_evs[0].get("writeback_ms") is not None
    # 单槽按代复用：同一 slot_id，generation 递增，分配次数不随请求增长。
    rid_set = set(rids)
    reserves = [
        e for e in evs
        if e["event"] == "slot_reserve" and e["rid"] in rid_set
    ]
    releases = [
        e for e in evs
        if e["event"] == "slot_release" and e["rid"] in rid_set
    ]
    assert len(reserves) == 3
    assert len(releases) == 3
    assert [e["generation"] for e in reserves] == sorted(
        e["generation"] for e in reserves
    )
    assert len({e["slot_id"] for e in reserves}) == 1
    assert all(e["active_leases"] <= 1 for e in reserves + releases)
