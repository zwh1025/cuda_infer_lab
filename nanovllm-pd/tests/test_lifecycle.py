"""Task 5: lifecycle / abort-drain / stale ACK tests."""

from __future__ import annotations

from kv_transfer.lifecycle import ImportCoordinator
from kv_transfer.protocol import Grant


def test_abort_drain_resources_and_idempotent():
    coord = ImportCoordinator(capacity_pages=8)
    a = coord.try_begin("A", 1, total_blocks=4, reserved_pages=8,
                        capacity_pages=8)
    assert a is not None
    assert coord.reserved_pages == 8
    # target pool full: B must wait / fail admission
    assert coord.try_begin("B", 1, total_blocks=2, reserved_pages=2,
                           capacity_pages=8) is None
    lease = coord.acquire_lease("A", 1)
    assert lease is not None and coord.live_leases == 1
    assert coord.ack("A", 1, Grant("A", 1, 0, 2), lease_id=None)
    # abort mid-way: releases lease and reserved pages; idempotent
    coord.abort("A", 1, "disconnect")
    assert coord.live_leases == 0
    assert coord.reserved_pages == 0
    assert coord.active_requests == 0
    coord.abort("A", 1, "disconnect-again")
    assert coord.live_leases == 0 and coord.reserved_pages == 0
    # stale ACK after abort is rejected
    assert not coord.ack("A", 1, Grant("A", 1, 2, 2))
    # admission succeeds after resources freed; next request works
    b = coord.try_begin("B", 1, total_blocks=2, reserved_pages=2,
                        capacity_pages=8)
    assert b is not None
    lease_b = coord.acquire_lease("B", 1)
    assert lease_b is not None
    assert coord.ack("B", 1, Grant("B", 1, 0, 1), lease_id=lease_b)
    assert coord.live_leases == 0
    assert not coord.ack("B", 1, Grant("B", 1, 0, 1))  # duplicate ACK
    lease_b2 = coord.acquire_lease("B", 1)
    assert lease_b2 is not None
    assert coord.ack("B", 1, Grant("B", 1, 1, 1), lease_id=lease_b2)
    assert coord.requests["B"].state.ready
    assert coord.finish("B", 1)
    assert coord.reserved_pages == 0 and coord.live_leases == 0


def test_stale_lease_and_wrong_epoch_rejected():
    coord = ImportCoordinator(capacity_pages=16)
    rec = coord.try_begin("A", 2, total_blocks=4, reserved_pages=4)
    assert rec is not None
    lease = coord.acquire_lease("A", 2)
    assert lease is not None
    assert coord.acquire_lease("A", 1) is None  # stale epoch
    # wrong epoch ACK rejected, lease still live
    assert not coord.ack("A", 1, Grant("A", 1, 0, 2))
    assert coord.live_leases == 1
    assert coord.ack("A", 2, Grant("A", 2, 0, 2), lease_id=lease)
    assert coord.live_leases == 0
    # releasing an already-released lease is a no-op
    assert not coord.release_lease(lease)
    assert coord.live_leases == 0


def test_abort_wrong_epoch_does_not_drop_new_epoch():
    coord = ImportCoordinator()
    coord.begin("A", 2, total_blocks=2, reserved_pages=2)
    coord.abort("A", 1, "old epoch")
    assert coord.reserved_pages == 2
    assert coord.active_requests == 1
    coord.abort("A", 2, "current")
    assert coord.reserved_pages == 0
    assert coord.active_requests == 0
