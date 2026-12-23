"""Task 5: FIFO / RR chunk grant policy tests."""

from __future__ import annotations

import pytest

from kv_transfer.policy import (
    PendingRequest,
    PolicyConfig,
    Snapshot,
    apply_grant,
    choose,
)
from kv_transfer.protocol import Grant


def _run_until_done(requests: list[PendingRequest], policy: str, chunk: int):
    pending = list(requests)
    cfg = PolicyConfig(policy=policy, chunk_blocks=chunk, slots=1)
    order = []
    grants = []
    while True:
        snap = Snapshot(pending=pending, slots_free=1, outstanding=0)
        g = choose(snap, cfg)
        if g is None:
            break
        order.append(g.rid)
        grants.append((g.rid, g.start, g.count))
        assert apply_grant(pending, cfg, g) is not None
    return order, grants


def test_long_then_short():
    def reqs():
        return [
            PendingRequest("A", 1, 8, 0),
            PendingRequest("B", 1, 1, 0),
        ]

    rr_order, rr_grants = _run_until_done(reqs(), "rr", 2)
    assert rr_order[:3] == ["A", "B", "A"]
    assert rr_grants[:3] == [("A", 0, 2), ("B", 0, 1), ("A", 2, 2)]
    assert rr_order.count("A") == 4 and rr_order.count("B") == 1
    assert sum(cnt for rid, _s, cnt in rr_grants if rid == "A") == 8

    fifo_order, fifo_grants = _run_until_done(reqs(), "fifo", 2)
    assert fifo_order[:4] == ["A"] * 4
    assert fifo_order[4:] == ["B"]
    assert fifo_grants[:4] == [
        ("A", 0, 2), ("A", 2, 2), ("A", 4, 2), ("A", 6, 2)
    ]
    assert fifo_grants[4] == ("B", 0, 1)


def test_chunk_cap_values_and_whole_request():
    for chunk in (1, 2, 4, 8):
        order, grants = _run_until_done(
            [PendingRequest("A", 1, 8), PendingRequest("B", 1, 1)],
            "fifo", chunk,
        )
        assert sum(c for _, _, c in grants) == 9
        assert all(c <= chunk for _, _, c in grants)
        assert all(start % chunk == 0 for _, start, _ in grants[:-1])
    order, grants = _run_until_done(
        [PendingRequest("A", 1, 8), PendingRequest("B", 1, 1)],
        "fifo", 0,
    )
    assert order == ["A", "B"]
    assert grants == [("A", 0, 8), ("B", 0, 1)]


def test_no_free_slot_and_outstanding():
    cfg = PolicyConfig(policy="rr", chunk_blocks=2, slots=1)
    pending = [PendingRequest("A", 1, 8)]
    assert choose(Snapshot(pending=pending, slots_free=0), cfg) is None
    assert choose(Snapshot(pending=pending, slots_free=1, outstanding=1), cfg) is None
    assert choose(Snapshot(pending=[], slots_free=1), cfg) is None
    g = choose(Snapshot(pending=pending, slots_free=1, outstanding=0), cfg)
    assert g == Grant("A", 1, 0, 2)


def test_exhausted_requests_are_skipped():
    pending = [
        PendingRequest("A", 1, 2, next_block=2),
        PendingRequest("B", 1, 3, next_block=0),
    ]
    cfg = PolicyConfig(policy="fifo", chunk_blocks=2)
    g = choose(Snapshot(pending=pending, slots_free=1), cfg)
    assert g == Grant("B", 1, 0, 2)


def test_stale_epoch_grant_does_not_apply():
    pending = [PendingRequest("A", 2, 4, next_block=0)]
    cfg = PolicyConfig(policy="rr", chunk_blocks=2)
    assert apply_grant(pending, cfg, Grant("A", 1, 0, 2)) is None
    assert pending[0].next_block == 0
    with pytest.raises(ValueError):
        apply_grant(pending, cfg, Grant("A", 2, 1, 2))
