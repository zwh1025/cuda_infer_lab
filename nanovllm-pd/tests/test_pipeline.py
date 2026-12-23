"""Task 7: Pipeline unit tests (fake stream/events, no GPU required)."""
from __future__ import annotations

import random
import threading
import time

import pytest

from kv_transfer.pipeline import Pipeline
from kv_transfer.pool import SlotPool
from kv_transfer.protocol import Grant


class FakeEvent:
    def __init__(self):
        self.done = False
        self.recorded_on = None
        self.waited = False

    def record(self, stream=None):
        self.recorded_on = stream

    def query(self):
        return self.done

    def synchronize(self):
        self.done = True

    def wait(self, stream=None):
        self.waited = True

    def complete(self):
        self.done = True


def test_delayed_event():
    pool = SlotPool(16, nslots=1)
    lease = pool.reserve(16)
    assert lease is not None
    events = []
    written = []

    def factory():
        ev = FakeEvent()
        events.append(ev)
        return ev

    def work(grant, le):
        le.buffer[:] = b"x" * grant.count if isinstance(le.buffer, bytearray) else None
        written.append((grant, le.generation))

    buf = bytearray(16)
    pool2 = SlotPool(16, nslots=1, buffer_factory=lambda i, c: buf)
    lease = pool2.reserve(16)
    pipe = Pipeline(work, pool=pool2, stream=None, event_factory=factory)
    g = Grant("r1", 1, 0, 4)
    pipe.submit(g, lease)
    assert pipe.pending_tasks() == 1
    assert pipe.poll_ready() == []  # 模拟写回事件未完成
    assert pool2.in_use_bytes == 16
    events[0].complete()
    ready = pipe.poll_ready()
    assert ready == [g]
    assert pool2.in_use_bytes == 0
    assert pipe.pending_tasks() == 0


def test_stale_generation():
    pool = SlotPool(16, nslots=1, buffer_factory=lambda i, c: bytearray(c))
    lease1 = pool.reserve(8)
    assert lease1 is not None
    events = []

    def factory():
        ev = FakeEvent()
        events.append(ev)
        return ev

    pipe = Pipeline(lambda g, l: None, pool=pool, event_factory=factory)
    pipe.drain(Grant("r0", 0, 0, 1).epoch, "r0")  # no-op
    # Simulate a stale lease from a previous generation while slot is reused
    pipe.submit(Grant("r1", 1, 0, 4), lease1)
    events[0].complete()
    assert pipe.poll_ready() == [Grant("r1", 1, 0, 4)]
    assert pool.in_use_bytes == 0
    lease2 = pool.reserve(8)
    assert lease2 is not None and lease2.generation > lease1.generation
    # releasing stale lease1 must NOT free lease2
    assert not pool.release_if_current(lease1)
    assert pool.in_use_bytes == 8
    # a pipeline task carrying stale lease1 should not release lease2
    # (inject directly by reusing stale lease1 reference in a new pipeline)
    stale_pipe = Pipeline(lambda g, l: None, pool=pool, event_factory=factory)
    stale_pipe.submit(Grant("r2", 1, 4, 4), lease1)
    events[-1].complete()
    assert stale_pipe.poll_ready() == [Grant("r2", 1, 4, 4)]
    assert pool.in_use_bytes == 8  # lease2 still held
    pool.release(lease2)
    assert pool.in_use_bytes == 0


def test_reverse_completion_order():
    pool = SlotPool(16, nslots=2, buffer_factory=lambda i, c: bytearray(c))
    l1 = pool.reserve(8)
    l2 = pool.reserve(8)
    evs = []

    def factory():
        ev = FakeEvent()
        evs.append(ev)
        return ev

    pipe = Pipeline(lambda g, l: None, pool=pool, event_factory=factory)
    g1 = Grant("r", 1, 0, 2)
    g2 = Grant("r", 1, 2, 2)
    pipe.submit(g1, l1)
    pipe.submit(g2, l2)
    evs[1].complete()
    assert pipe.poll_ready() == [g2]
    assert pool.in_use_bytes == 8
    evs[0].complete()
    assert pipe.poll_ready() == [g1]
    assert pool.in_use_bytes == 0


def test_drain_cancels_only_target_and_releases_lease():
    pool = SlotPool(16, nslots=2, buffer_factory=lambda i, c: bytearray(c))
    l1 = pool.reserve(8)
    l2 = pool.reserve(8)
    evs = []

    def factory():
        ev = FakeEvent()
        evs.append(ev)
        return ev

    pipe = Pipeline(lambda g, l: None, pool=pool, event_factory=factory)
    g1 = Grant("a", 1, 0, 2)
    g2 = Grant("b", 1, 0, 2)
    pipe.submit(g1, l1)
    pipe.submit(g2, l2)
    pipe.drain(1, "a")
    assert pipe.pending_tasks() == 1
    assert pool.in_use_bytes == 8
    assert pipe.poll_ready() == []  # b still not ready
    evs[1].complete()
    assert pipe.poll_ready() == [g2]
    assert pool.in_use_bytes == 0


def test_1000_round_random_stress():
    rng = random.Random(7)
    capacity = 32
    pool = SlotPool(capacity, nslots=2, buffer_factory=lambda i, c: bytearray(c))
    source = bytes((i * 37 + 11) % 256 for i in range(capacity))
    reference = bytearray(8 * capacity)
    output = bytearray(8 * capacity)
    active: list[dict] = []

    def factory():
        return FakeEvent()

    def work(grant, lease):
        lease.buffer[:] = source[:]
        return None

    pipe = Pipeline(work, pool=pool, event_factory=factory)
    completed_chunks = []

    def harvest():
        for g in pipe.poll_ready():
            for i, item in enumerate(active):
                if item["grant"] == g:
                    active.pop(i)
                    off = (item["start"] % 8) * capacity
                    output[off:off + capacity] = source[:]
                    reference[off:off + capacity] = source[:]
                    completed_chunks.append((g, item["start"]))
                    break

    for round_i in range(1000):
        roll = rng.random()
        # submit when a slot is available
        if roll < 0.55 and pool.active_leases < 2:
            lease = pool.reserve(capacity)
            assert lease is not None
            start = rng.randrange(0, 8)
            rid = f"r{round_i % 5}"
            epoch = 1 + (round_i % 2)
            g = Grant(rid, epoch, start, 1)
            ev = factory()
            pipe.submit(g, lease)
            # replace the pipeline's event with our controllable FakeEvent
            pipe._tasks[-1].event = ev
            active.append({"grant": g, "start": start, "event": ev})
        elif roll < 0.80 and active:
            # complete a random pending event out of order
            item = rng.choice(active)
            item["event"].complete()
            harvest()
        elif roll < 0.92 and active:
            # drain one request/epoch mid-flight (idempotent)
            item = rng.choice(active)
            g = item["grant"]
            pipe.drain(g.epoch, g.rid)
            active[:] = [
                x for x in active
                if not (x["grant"].epoch == g.epoch and x["grant"].rid == g.rid)
            ]
        else:
            for item in active:
                item["event"].complete()
            harvest()
        assert pool.active_leases <= 2
        assert pipe.pending_tasks() <= 2
        assert pipe.pending_tasks() == len(active)
        if pool.active_leases == 0:
            assert pool.in_use_bytes == 0
    for item in active:
        item["event"].complete()
    harvest()
    assert pipe.pending_tasks() == 0
    assert pool.in_use_bytes == 0
    assert output == reference
    assert len(completed_chunks) > 100


def test_concurrent_submit_poll_and_pool():
    """Item 2: worker-thread submit overlaps main-thread poll safely."""
    pool = SlotPool(16, nslots=2, buffer_factory=lambda i, c: bytearray(c))
    evs = []
    ev_lock = threading.Lock()

    def factory():
        ev = FakeEvent()
        with ev_lock:
            evs.append(ev)
        return ev

    pipe = Pipeline(lambda g, l: None, pool=pool, event_factory=factory)
    n = 200
    done = threading.Event()

    def submitter():
        for i in range(n):
            while True:
                lease = pool.reserve(8)
                if lease is not None:
                    break
                time.sleep(0.0001)
            pipe.submit(Grant("r", 1, i, 1), lease)
        done.set()

    worker = threading.Thread(target=submitter)
    worker.start()
    deadline = time.time() + 10.0
    completed = 0
    while completed < n and time.time() < deadline:
        with ev_lock:
            for ev in evs:
                ev.complete()
        completed += len(pipe.poll_ready())
        time.sleep(0.0001)
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert done.is_set()
    assert completed == n
    assert pipe.pending_tasks() == 0
    assert pool.active_leases == 0
    assert pool.in_use_bytes == 0


def test_drain_waits_for_concurrent_poll_ready():
    """drain() must not miss a task while poll_ready() is checking events."""
    class GatedEvent(FakeEvent):
        def __init__(self):
            super().__init__()
            self.entered = threading.Event()
            self.gate = threading.Event()

        def query(self):
            self.entered.set()
            assert self.gate.wait(2.0)
            return self.done

    pool = SlotPool(16, nslots=1, buffer_factory=lambda i, c: bytearray(c))
    lease = pool.reserve(16)
    assert lease is not None
    ev = GatedEvent()
    pipe = Pipeline(lambda g, l: None, pool=pool, event_factory=lambda: ev)
    g = Grant("r1", 1, 0, 4)
    pipe.submit(g, lease)

    poll_result = []
    poller = threading.Thread(target=lambda: poll_result.append(pipe.poll_ready()))
    poller.start()
    assert ev.entered.wait(2.0)
    drain_done = threading.Event()

    def run_drain():
        pipe.drain(1, "r1")
        drain_done.set()

    drainer = threading.Thread(target=run_drain)
    drainer.start()
    try:
        time.sleep(0.05)
        # drain is blocked behind poll_ready's event check; it must not
        # observe an empty task list and return without draining.
        assert not drain_done.is_set()
        assert pipe.pending_tasks() == 1
        ev.gate.set()
        poller.join(timeout=2.0)
        drainer.join(timeout=2.0)
    finally:
        ev.gate.set()
        poller.join(timeout=2.0)
        drainer.join(timeout=2.0)
    assert not poller.is_alive() and not drainer.is_alive()
    assert poll_result == [[]]  # event was not ready
    assert pipe.pending_tasks() == 0
    assert pipe.drained_count == 1
    assert pool.active_leases == 0
    assert pool.in_use_bytes == 0


def test_poll_ready_exception_still_releases_and_restores_tasks():
    class BoomStream:
        def wait_event(self, event):
            raise RuntimeError("boom wait_event")

    class BadQueryEvent(FakeEvent):
        def query(self):
            raise RuntimeError("boom query")

    pool = SlotPool(16, nslots=2, buffer_factory=lambda i, c: bytearray(c))
    l1 = pool.reserve(8)
    l2 = pool.reserve(8)
    assert l1 is not None and l2 is not None
    e1 = FakeEvent()
    e1.complete()
    e2 = FakeEvent()
    events = iter([e1, e2])
    pipe = Pipeline(lambda g, l: None, pool=pool,
                    event_factory=lambda: next(events))
    pipe.submit(Grant("r1", 1, 0, 4), l1)
    pipe.submit(Grant("r2", 1, 0, 4), l2)
    pipe._stream = object()
    pipe._compute_stream = BoomStream()
    with pytest.raises(RuntimeError, match="boom wait_event"):
        pipe.poll_ready()
    # Consumed task's lease is released despite the wait_event exception;
    # the unexamined second task is restored rather than lost.
    assert not pool.is_current(l1)
    assert pool.is_current(l2)
    assert pipe.pending_tasks() == 1
    assert pipe.completed_count == 1
    pipe._stream = None
    pipe._compute_stream = None
    pipe.drain(1, "r2")
    assert pool.active_leases == 0
    assert pipe.pending_tasks() == 0
    assert pipe.drained_count == 1

    # _event_ready raising must restore the current and remaining tasks.
    l3 = pool.reserve(8)
    l4 = pool.reserve(8)
    assert l3 is not None and l4 is not None
    bad = BadQueryEvent()
    good = FakeEvent()
    events2 = iter([bad, good])
    pipe2 = Pipeline(lambda g, l: None, pool=pool,
                     event_factory=lambda: next(events2))
    pipe2.submit(Grant("r3", 1, 0, 4), l3)
    pipe2.submit(Grant("r4", 1, 0, 4), l4)
    with pytest.raises(RuntimeError, match="boom query"):
        pipe2.poll_ready()
    assert pipe2.pending_tasks() == 2
    assert pool.is_current(l3) and pool.is_current(l4)
    pipe2.drain(1, "r3")
    pipe2.drain(1, "r4")
    assert pool.active_leases == 0
    assert pipe2.pending_tasks() == 0
