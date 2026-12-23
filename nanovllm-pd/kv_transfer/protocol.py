"""Logical KV block range protocol (task 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class Grant:
    rid: str
    epoch: int
    start: int
    count: int


def plan_ranges(total: int, chunk: int) -> list[tuple[int, int]]:
    """Split ``total`` blocks into contiguous (start, count) ranges.

    ``chunk == 0`` means one whole-request range.  The last range may be
    smaller than ``chunk``.  Empty requests return an empty list.
    """
    total = int(total)
    chunk = int(chunk)
    if total < 0:
        raise ValueError("total must be >= 0")
    if chunk < 0:
        raise ValueError("chunk must be >= 0")
    if total == 0:
        return []
    if chunk == 0:
        return [(0, total)]
    out: list[tuple[int, int]] = []
    start = 0
    while start < total:
        count = min(chunk, total - start)
        out.append((start, count))
        start += count
    return out


def range_key(rid: str, epoch: int, start: int, count: int) -> str:
    """Independent publish/lookup key for one authorized logical range."""
    return f"r{rid}-e{int(epoch)}-b{int(start)}-n{int(count)}"


@dataclass
class ImportState:
    """D-side block completion bitmap for one request epoch.

    ``ack`` accepts out-of-order non-overlapping grants and returns True only
    for the first completion of a valid range.  Invalid, stale-epoch,
    out-of-bounds, duplicate or overlapping grants return False and leave the
    bitmap unchanged.
    """

    rid: str
    epoch: int
    total_blocks: int
    initial_done: int = 0
    done: list[bool] = field(init=False)
    completed: list[Grant] = field(default_factory=list, init=False)
    aborted: bool = field(default=False, init=False)
    abort_reason: str | None = field(default=None, init=False)

    def __post_init__(self):
        self.total_blocks = int(self.total_blocks)
        self.initial_done = int(self.initial_done)
        if self.total_blocks < 0:
            raise ValueError("total_blocks must be >= 0")
        if not (0 <= self.initial_done <= self.total_blocks):
            raise ValueError("initial_done out of range")
        self.done = [False] * self.total_blocks
        for i in range(self.initial_done):
            self.done[i] = True

    @property
    def acked_blocks(self) -> int:
        return sum(1 for x in self.done if x)

    @property
    def ready(self) -> bool:
        return self.total_blocks >= 0 and all(self.done)

    @property
    def next_missing(self) -> int | None:
        for i, ok in enumerate(self.done):
            if not ok:
                return i
        return None

    def missing_ranges(self) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        start = None
        for i, ok in enumerate(self.done):
            if not ok and start is None:
                start = i
            elif ok and start is not None:
                out.append((start, i - start))
                start = None
        if start is not None:
            out.append((start, self.total_blocks - start))
        return out

    def valid_grant(self, grant: Grant) -> bool:
        if self.aborted:
            return False
        if grant.rid != self.rid or int(grant.epoch) != int(self.epoch):
            return False
        start = int(grant.start)
        count = int(grant.count)
        if count <= 0 or start < 0 or start + count > self.total_blocks:
            return False
        return not any(self.done[start:start + count])

    def ack(self, grant: Grant) -> bool:
        if not self.valid_grant(grant):
            return False
        start = int(grant.start)
        count = int(grant.count)
        for i in range(start, start + count):
            self.done[i] = True
        self.completed.append(grant)
        return True

    def ack_range(self, start: int, count: int, epoch: int | None = None) -> bool:
        return self.ack(Grant(
            rid=self.rid,
            epoch=self.epoch if epoch is None else int(epoch),
            start=int(start),
            count=int(count),
        ))

    def abort(self, reason: str = "aborted") -> None:
        self.aborted = True
        self.abort_reason = reason
