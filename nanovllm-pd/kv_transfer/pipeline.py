"""Two-slot asynchronous writeback pipeline (task 7).

``Pipeline`` owns per-task CUDA events on an independent transfer stream.
``work_fn(grant, lease)`` is expected to enqueue H2D copy + unpack on the
current stream (Pipeline enters ``torch.cuda.stream(transfer_stream)`` around
it), and may return an object that must stay alive until completion.

``poll_ready()`` is non-blocking: it checks events with ``query()``, adds a
compute-stream wait on ready events, releases the lease via
``release_if_current`` and returns ready grants.  ``drain(epoch, rid)`` waits
for issued GPU work of a cancelled request and releases its leases; late or
stale generation leases cannot free a newer occupant of the same slot.

Threading contract:
- ``submit`` may be called concurrently with ``poll_ready``/``drain``.
- ``poll_ready`` and ``drain`` are serialized by an internal operation lock +
  RLock, so ``drain`` always observes tasks that a concurrent poll is checking
  (there is no detached "being inspected" task that drain can miss).
- Callers must not launch a new ``submit`` for a ``(rid, epoch)`` while
  draining/cancelling that same request; the PD engine marks the entry aborted
  under its state lock before calling ``drain``.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from kv_transfer.pool import Lease, SlotPool
from kv_transfer.protocol import Grant


@dataclass
class _Task:
    grant: Grant
    lease: Lease | None
    event: Any
    extra: Any
    submitted_ns: int


class Pipeline:
    def __init__(
        self,
        work_fn: Callable[[Grant, Lease | None], Any],
        *,
        pool: SlotPool | None = None,
        stream: Any = None,
        event_factory: Callable[[], Any] | None = None,
        compute_stream: Any = None,
        release_lease: bool = True,
    ):
        self._work_fn = work_fn
        self._pool = pool
        self._stream = stream
        self._compute_stream = compute_stream
        self._release_lease = bool(release_lease)
        if event_factory is None:
            def event_factory():
                import torch
                return torch.cuda.Event()
        self._event_factory = event_factory
        self._lock = threading.RLock()
        # Serializes poll_ready vs drain so drain cannot observe a half
        # checked task list; submit only takes _lock briefly.
        self._op_lock = threading.Lock()
        self._tasks: list[_Task] = []
        self._checking: list[_Task] = []
        self._draining: list[_Task] = []
        self.submit_count = 0
        self.completed_count = 0
        self.drained_count = 0

    def _run_on_stream(self, fn):
        if self._stream is not None:
            import torch
            with torch.cuda.stream(self._stream):
                return fn()
        return fn()

    def _record(self, event: Any) -> None:
        if not hasattr(event, "record"):
            return
        if self._stream is not None:
            event.record(self._stream)
        else:
            try:
                event.record(None)
            except TypeError:
                event.record()

    @staticmethod
    def _event_ready(event: Any) -> bool:
        if hasattr(event, "query"):
            return bool(event.query())
        return True

    def submit(
        self,
        grant: Grant,
        lease: Lease | None,
        *,
        event: Any = None,
        record_event: bool = True,
    ) -> None:
        if event is None:
            event = self._event_factory()
        extra = self._run_on_stream(lambda: self._work_fn(grant, lease))
        if record_event:
            self._record(event)
        task = _Task(
            grant=grant, lease=lease, event=event, extra=extra,
            submitted_ns=time.perf_counter_ns(),
        )
        with self._lock:
            self._tasks.append(task)
            self.submit_count += 1

    def _consume(self, task: _Task) -> None:
        event = task.event
        try:
            if self._stream is not None and self._compute_stream is not None:
                if hasattr(self._compute_stream, "wait_event"):
                    self._compute_stream.wait_event(event)
                elif hasattr(event, "wait"):
                    event.wait(self._compute_stream)
        finally:
            # Release the lease and drop the extra reference even if the
            # stream dependency registration raises: the event is already
            # ready (GPU work completed), so the host/staging buffer is safe.
            try:
                if self._pool is not None and self._release_lease and task.lease is not None:
                    self._pool.release_if_current(task.lease)
            finally:
                task.extra = None
                with self._lock:
                    self.completed_count += 1

    def poll_ready(self) -> list[Grant]:
        with self._op_lock:
            with self._lock:
                tasks = self._tasks
                self._tasks = []
                self._checking.extend(tasks)
            ready: list[Grant] = []
            keep: list[_Task] = []
            processed = 0
            try:
                for i, task in enumerate(tasks):
                    is_ready = self._event_ready(task.event)
                    processed = i + 1
                    if is_ready:
                        self._consume(task)
                        ready.append(task.grant)
                    else:
                        keep.append(task)
            finally:
                with self._lock:
                    checked_ids = {id(t) for t in tasks}
                    self._checking = [
                        t for t in self._checking if id(t) not in checked_ids
                    ]
                    # Keep not-ready tasks plus the current/unexamined task
                    # if _event_ready failed before advancing `processed`.
                    # If _consume itself failed, _consume's finally has
                    # already released its lease and cleared extra, so that
                    # task is intentionally not requeued.
                    restore = keep + tasks[processed:]
                    if restore:
                        # Preserve not-ready / unexamined tasks ahead of tasks
                        # submitted concurrently while this poll was running.
                        self._tasks = restore + self._tasks
            return ready

    def drain(self, epoch: int, rid: str) -> None:
        with self._op_lock:
            with self._lock:
                keep: list[_Task] = []
                to_drain: list[_Task] = []
                for task in self._tasks:
                    if int(task.grant.epoch) == int(epoch) and task.grant.rid == rid:
                        to_drain.append(task)
                    else:
                        keep.append(task)
                self._tasks = keep
                # With _op_lock held _checking is normally empty, but include
                # it for completeness so drain can never miss a checked task.
                if self._checking:
                    still_checking = []
                    for task in self._checking:
                        if int(task.grant.epoch) == int(epoch) and task.grant.rid == rid:
                            to_drain.append(task)
                        else:
                            still_checking.append(task)
                    self._checking = still_checking
                self._draining.extend(to_drain)
            for task in to_drain:
                try:
                    event = task.event
                    if hasattr(event, "synchronize"):
                        try:
                            event.synchronize()
                        except Exception:  # noqa: BLE001
                            pass
                    else:
                        deadline = time.time() + 30.0
                        while not self._event_ready(event) and time.time() < deadline:
                            time.sleep(0.001)
                    if self._pool is not None and self._release_lease and task.lease is not None:
                        self._pool.release_if_current(task.lease)
                finally:
                    task.extra = None
                    with self._lock:
                        if task in self._draining:
                            self._draining.remove(task)
                        self.drained_count += 1

    def pending_count(self, epoch: int | None = None,
                      rid: str | None = None) -> int:
        with self._lock:
            tasks = (
                list(self._tasks)
                + list(self._checking)
                + list(self._draining)
            )
        n = 0
        for task in tasks:
            if epoch is not None and int(task.grant.epoch) != int(epoch):
                continue
            if rid is not None and task.grant.rid != rid:
                continue
            n += 1
        return n

    def pending_tasks(self) -> int:
        with self._lock:
            return (
                len(self._tasks)
                + len(self._checking)
                + len(self._draining)
            )
