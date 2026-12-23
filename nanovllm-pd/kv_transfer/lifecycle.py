"""Request/lease lifecycle and idempotent abort/drain helpers (task 5)."""

from __future__ import annotations

from dataclasses import dataclass, field

from kv_transfer.protocol import Grant, ImportState


@dataclass
class RequestLifecycle:
    rid: str
    epoch: int
    total_blocks: int
    reserved_pages: int
    state: ImportState
    leases: set[int] = field(default_factory=set)
    active: bool = True


class ImportCoordinator:
    """Tracks target-page reservations and live leases for one D replica.

    The class is intentionally independent from torch/CUDA so it can be unit
    tested with a fake clock/lease id.  ``abort`` is idempotent and releases
    both reserved target pages and any live leases held for that request.
    """

    def __init__(self, capacity_pages: int | None = None):
        self.capacity_pages = None if capacity_pages is None else int(capacity_pages)
        self.requests: dict[str, RequestLifecycle] = {}
        self.live_leases: int = 0
        self.reserved_pages: int = 0
        self._lease_owner: dict[int, str] = {}
        self._next_lease_id = 1
        self.aborted_events: list[tuple[str, int, str]] = []

    @property
    def active_requests(self) -> int:
        return sum(1 for r in self.requests.values() if r.active)

    def try_begin(
        self,
        rid: str,
        epoch: int,
        total_blocks: int,
        *,
        reserved_pages: int | None = None,
        initial_done: int = 0,
        capacity_pages: int | None = None,
    ) -> RequestLifecycle | None:
        pages = int(total_blocks if reserved_pages is None else reserved_pages)
        if pages < 0:
            raise ValueError("reserved_pages must be >= 0")
        cap = self.capacity_pages if capacity_pages is None else int(capacity_pages)
        if cap is not None and self.reserved_pages + pages > cap:
            return None
        if rid in self.requests and self.requests[rid].active:
            raise ValueError(f"request {rid!r} is already active")
        state = ImportState(
            rid=rid, epoch=int(epoch), total_blocks=int(total_blocks),
            initial_done=int(initial_done),
        )
        rec = RequestLifecycle(
            rid=rid, epoch=int(epoch), total_blocks=int(total_blocks),
            reserved_pages=pages, state=state,
        )
        self.requests[rid] = rec
        self.reserved_pages += pages
        return rec

    def begin(self, rid: str, epoch: int, total_blocks: int, **kwargs) -> RequestLifecycle:
        rec = self.try_begin(rid, epoch, total_blocks, **kwargs)
        if rec is None:
            raise RuntimeError("target pool full")
        return rec

    def acquire_lease(self, rid: str, epoch: int | None = None) -> int | None:
        rec = self.requests.get(rid)
        if rec is None or not rec.active or rec.state.aborted:
            return None
        if epoch is not None and int(epoch) != rec.epoch:
            return None
        lease_id = self._next_lease_id
        self._next_lease_id += 1
        rec.leases.add(lease_id)
        self._lease_owner[lease_id] = rid
        self.live_leases += 1
        return lease_id

    def release_lease(self, lease_id: int) -> bool:
        owner = self._lease_owner.pop(lease_id, None)
        if owner is None:
            return False
        rec = self.requests.get(owner)
        if rec is not None:
            rec.leases.discard(lease_id)
        self.live_leases = max(0, self.live_leases - 1)
        return True

    def ack(
        self,
        rid: str,
        epoch: int,
        grant: Grant,
        *,
        lease_id: int | None = None,
    ) -> bool:
        rec = self.requests.get(rid)
        if rec is None or not rec.active or rec.state.aborted:
            return False
        if int(epoch) != rec.epoch:
            return False
        ok = rec.state.ack(grant)
        if not ok:
            return False
        if lease_id is not None:
            self.release_lease(lease_id)
        return True

    def finish(self, rid: str, epoch: int | None = None) -> bool:
        rec = self.requests.get(rid)
        if rec is None or not rec.active:
            return False
        if epoch is not None and int(epoch) != rec.epoch:
            return False
        rec.active = False
        self.reserved_pages = max(0, self.reserved_pages - rec.reserved_pages)
        rec.reserved_pages = 0
        for lease_id in list(rec.leases):
            self.release_lease(lease_id)
        return True

    def abort(self, rid: str, epoch: int | None = None, reason: str = "") -> None:
        """Idempotently abort a request and release all its resources."""
        rec = self.requests.get(rid)
        if rec is None or not rec.active:
            return
        if epoch is not None and int(epoch) != rec.epoch:
            return
        rec.state.abort(reason or "aborted")
        rec.active = False
        self.reserved_pages = max(0, self.reserved_pages - rec.reserved_pages)
        rec.reserved_pages = 0
        for lease_id in list(rec.leases):
            self.release_lease(lease_id)
        self.aborted_events.append((rid, rec.epoch, reason or "aborted"))

    def sweep(self, rid: str) -> None:
        rec = self.requests.get(rid)
        if rec is not None and not rec.active:
            self.requests.pop(rid, None)
