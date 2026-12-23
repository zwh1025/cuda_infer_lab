"""Chunk grant policies (task 5): FIFO and round-robin."""

from __future__ import annotations

from dataclasses import dataclass, field

from kv_transfer.protocol import Grant


@dataclass
class PendingRequest:
    rid: str
    epoch: int
    total_blocks: int
    next_block: int = 0
    arrival_ns: int = 0
    last_service_ns: int = 0

    @property
    def remaining(self) -> int:
        return max(0, int(self.total_blocks) - int(self.next_block))


@dataclass
class Snapshot:
    """State visible to the grant policy.

    Only the fields used by FIFO/RR are required; the remaining fields are
    present to match the design's replay/adaptive decision record.
    """

    pending: list[PendingRequest] = field(default_factory=list)
    slots_free: int = 0
    outstanding: int = 0
    now_ns: int = 0
    active_count: int = 0
    earliest_due_ns: int | None = None
    slots_total: int = 1
    # aliases useful in tests / future schedulers
    free_slots: int | None = None

    def effective_slots_free(self) -> int:
        if self.free_slots is not None:
            return int(self.free_slots)
        return int(self.slots_free)


@dataclass
class PolicyConfig:
    policy: str = "fifo"       # fifo | rr
    chunk_blocks: int = 0      # 0 = whole remaining request
    slots: int = 1

    def __post_init__(self):
        if self.policy not in ("fifo", "rr"):
            raise ValueError(f"unknown policy {self.policy!r}; expected fifo or rr")
        if int(self.chunk_blocks) < 0:
            raise ValueError("chunk_blocks must be >= 0")


def choose(snapshot: Snapshot, config: PolicyConfig) -> Grant | None:
    """Choose at most one grant from the current pending order.

    FIFO serves the first pending request with remaining blocks until it has
    no remaining blocks.  RR does the same, while the caller moves a serviced
    request to the tail via :func:`apply_grant`.
    """
    if snapshot.effective_slots_free() <= 0 or int(snapshot.outstanding) > 0 and config.slots <= 1:
        return None
    for item in snapshot.pending:
        if item.remaining <= 0:
            continue
        if config.chunk_blocks == 0:
            count = item.remaining
        else:
            count = min(int(config.chunk_blocks), item.remaining)
        if count <= 0:
            continue
        return Grant(
            rid=item.rid,
            epoch=int(item.epoch),
            start=int(item.next_block),
            count=int(count),
        )
    return None


def apply_grant(
    pending: list[PendingRequest],
    config: PolicyConfig,
    grant: Grant,
) -> PendingRequest | None:
    """Advance pending order after ``grant`` was issued.

    Returns the serviced request.  Completed requests are removed; for RR
    unfinished requests move to the tail (FIFO order is preserved).
    """
    for idx, item in enumerate(pending):
        if item.rid == grant.rid and int(item.epoch) == int(grant.epoch):
            if grant.start != item.next_block:
                raise ValueError("grant does not start at request's next block")
            item.next_block += int(grant.count)
            item.last_service_ns = max(item.last_service_ns, int(grant.start))
            if item.remaining <= 0:
                pending.pop(idx)
            elif config.policy == "rr":
                pending.pop(idx)
                pending.append(item)
            return item
    return None
