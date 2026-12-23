"""Bounded slot pool with generation-tagged leases.

A lease is valid only for the slot generation that created it.  Releasing a
stale lease (from an older request or a late ACK) is a no-op and cannot free a
newer occupant of the same slot.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Lease:
    slot_id: int
    generation: int
    capacity: int
    nbytes: int
    buffer: Any = None
    _pool: Any = field(default=None, repr=False, compare=False)

    def release(self) -> bool:
        if self._pool is None:
            return False
        return self._pool.release_if_current(self)


class SlotPool:
    def __init__(
        self,
        capacities: int | list[int],
        nslots: int | None = None,
        buffer_factory: Callable[[int, int], Any] | None = None,
    ):
        if isinstance(capacities, int):
            n = 1 if nslots is None else int(nslots)
            if n < 0:
                raise ValueError("nslots must be >= 0")
            caps = [int(capacities)] * n
        else:
            caps = [int(c) for c in capacities]
        self._lock = threading.RLock()
        self._caps = caps
        self._busy = [False] * len(caps)
        self._gen = [0] * len(caps)
        self._nbytes = [0] * len(caps)
        self._buffers: list[Any] = [None] * len(caps)
        self.buffer_allocations = 0
        if buffer_factory is not None:
            for i, cap in enumerate(caps):
                self._buffers[i] = buffer_factory(i, cap)
                self.buffer_allocations += 1

    @property
    def nslots(self) -> int:
        return len(self._caps)

    @property
    def in_use_bytes(self) -> int:
        with self._lock:
            return sum(
                n for busy, n in zip(self._busy, self._nbytes) if busy
            )

    @property
    def active_leases(self) -> int:
        with self._lock:
            return sum(1 for b in self._busy if b)

    def slot_capacity(self, slot_id: int) -> int:
        return self._caps[slot_id]

    def reserve(self, nbytes: int) -> Lease | None:
        if nbytes < 0:
            raise ValueError("nbytes must be >= 0")
        with self._lock:
            for i, cap in enumerate(self._caps):
                if not self._busy[i] and nbytes <= cap:
                    self._busy[i] = True
                    self._gen[i] += 1
                    self._nbytes[i] = nbytes
                    return Lease(
                        slot_id=i,
                        generation=self._gen[i],
                        capacity=cap,
                        nbytes=nbytes,
                        buffer=self._buffers[i],
                        _pool=self,
                    )
        return None

    def is_current(self, lease: Lease | None) -> bool:
        if lease is None:
            return False
        with self._lock:
            i = lease.slot_id
            return (
                0 <= i < len(self._caps)
                and self._busy[i]
                and self._gen[i] == lease.generation
            )

    def release_if_current(self, lease: Lease | None) -> bool:
        with self._lock:
            if not self.is_current(lease):
                return False
            i = lease.slot_id
            self._busy[i] = False
            self._nbytes[i] = 0
            return True

    def release(self, lease: Lease | None) -> None:
        self.release_if_current(lease)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "slots": len(self._caps),
                "active_leases": sum(1 for b in self._busy if b),
                "in_use_bytes": sum(
                    n for busy, n in zip(self._busy, self._nbytes) if busy
                ),
                "buffer_allocations": self.buffer_allocations,
            }
