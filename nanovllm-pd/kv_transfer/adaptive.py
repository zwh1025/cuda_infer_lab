"""Task 8: V3 budget/priority controller, offline replay friendly."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from kv_transfer.protocol import Grant

CAP_VALUES = (1, 2, 4, 8)


@dataclass
class Candidate:
    rid: str
    epoch: int = 1
    total_blocks: int = 0
    next_block: int = 0
    enqueued_ns: int = 0
    last_service_ns: int = 0
    in_flight: bool = False
    est_first_decode_ms: float | None = None

    @property
    def remaining(self) -> int:
        return max(0, int(self.total_blocks) - int(self.next_block))


@dataclass
class AdaptiveSnapshot:
    ts_ns: int = 0
    candidates: list[Candidate] = field(default_factory=list)
    active_count: int = 0
    earliest_due_ns: int | None = None
    slots_free: int = 0
    outstanding: int = 0
    cap: int = 2
    forced_rounds: int = 0
    costs: dict[int, float] = field(default_factory=dict)
    import_costs: dict[int, float] = field(default_factory=dict)
    decode_step_p95_ms: float = 0.0
    inflight_interference_ms: float = 0.0
    table_id: str = ""
    capacity_blocks: int | None = None
    control: str = "both"
    fixed_chunk: int | None = None


@dataclass
class AdaptiveConfig:
    slo_itl_ms: float = 50.0
    slo_first_gap_ms: float = 50.0
    safety_margin_ms: float = 5.0
    age_override_ms: float = 200.0
    forced_after_rounds: int = 2
    max_inflight_global: int = 2
    max_inflight_per_request: int = 1
    fixed_chunk: int = 2
    control: str = "both"


@dataclass
class Decision:
    ts_ns: int
    rid: str | None
    epoch: int | None
    pending_ids: list[str]
    pending_blocks: list[int]
    last_service_ns: int | None
    active_count: int
    earliest_due_ns: int | None
    slots_free: int
    outstanding: int
    cap: int
    budget_ms: float | None
    table_id: str
    selected_start: int | None
    selected_count: int
    reason: str
    forced_rounds: int = 0
    slack_ms: float | None = None
    control: str = "both"
    grant: Grant | None = None


def _norm_costs(costs: dict | None) -> dict[int, float]:
    out: dict[int, float] = {}
    for k, v in (costs or {}).items():
        if v is None:
            continue
        out[int(k)] = float(v)
    return out


def estimate_import_ms(remaining_blocks: int, import_costs: dict[int, float]) -> float:
    """Estimate remaining import time from calibrated block-count costs."""
    rem = int(remaining_blocks)
    if rem <= 0:
        return 0.0
    costs = _norm_costs(import_costs)
    if not costs:
        return 0.0
    if rem in costs:
        return costs[rem]
    total = 0.0
    left = rem
    for k in sorted(costs, reverse=True):
        if k <= 0:
            continue
        while left >= k:
            total += costs[k]
            left -= k
    if left > 0:
        smallest = min(k for k in costs if k > 0) if any(k > 0 for k in costs) else 1
        total += left * costs.get(smallest, 0.0) / smallest
    return total


def select_count(
    slack_ms: float,
    costs: dict[int, float],
    cap: int,
    remaining: int,
) -> int:
    """Pick the largest block count whose calibrated interference fits budget.

    Returns 0 (defer) when none fit.  Power-of-two candidates are 1/2/4/8;
    counts are bounded by ``cap`` and ``remaining``.  Missing measurement starts
    conservatively from one block.
    """
    cap = int(cap)
    remaining = int(remaining)
    if cap <= 0 or remaining <= 0:
        return 0
    valid = [k for k in CAP_VALUES if k <= cap and k <= remaining]
    if not valid:
        return 0
    cost_map = _norm_costs(costs)
    if not cost_map:
        return 1 if 1 in valid else 0
    available = [k for k in valid if k in cost_map]
    if not available:
        return 1 if 1 in valid else 0
    best = 0
    for k in available:
        if cost_map[k] <= float(slack_ms):
            best = max(best, k)
    return best


def update_cap(cap: int, p95_ms: float, low_windows: int) -> tuple[int, int]:
    """Hysteresis feedback update for the per-window block cap.

    p95 > 50 ms -> halve cap and reset low streak; p95 < 40 ms for two
    consecutive windows -> double cap (up to 8) and reset streak; otherwise
    keep cap and break the low streak.
    """
    cap = int(cap)
    low_windows = int(low_windows)
    if p95_ms > 50.0:
        return max(1, cap // 2), 0
    if p95_ms < 40.0:
        low_windows += 1
        if low_windows >= 2:
            return min(8, cap * 2), 0
        return cap, low_windows
    return cap, 0


def _make_defer(
    snapshot: AdaptiveSnapshot,
    cap: int,
    budget_ms: float | None,
    reason: str,
    control: str,
    *,
    slack_ms: float | None = None,
    cand: Candidate | None = None,
    forced_rounds: int | None = None,
) -> Decision:
    return Decision(
        ts_ns=int(snapshot.ts_ns),
        rid=None,
        epoch=None,
        pending_ids=[c.rid for c in snapshot.candidates],
        pending_blocks=[c.remaining for c in snapshot.candidates],
        last_service_ns=(cand.last_service_ns if cand is not None else None),
        active_count=int(snapshot.active_count),
        earliest_due_ns=snapshot.earliest_due_ns,
        slots_free=int(snapshot.slots_free),
        outstanding=int(snapshot.outstanding),
        cap=int(cap),
        budget_ms=budget_ms,
        table_id=snapshot.table_id,
        selected_start=None,
        selected_count=0,
        reason=reason,
        forced_rounds=int(snapshot.forced_rounds if forced_rounds is None else forced_rounds),
        slack_ms=slack_ms,
        control=control,
        grant=None,
    )


def _fixed_count(feasible: list[int], fixed: int | None) -> int:
    target = int(fixed if fixed is not None else 2)
    if target <= 0:
        return 0
    valid = [k for k in feasible if k <= target]
    if valid:
        return max(valid)
    return min(feasible) if feasible else 0


def decide(
    snapshot: AdaptiveSnapshot,
    config: AdaptiveConfig | None = None,
    *,
    control: str | None = None,
) -> Decision:
    """Make one deterministic grant/defer decision from a replayable snapshot."""
    cfg = config or AdaptiveConfig()
    ctrl = control or snapshot.control or cfg.control
    if ctrl not in ("both", "budget", "priority"):
        raise ValueError(f"unknown control {ctrl!r}")
    cap = int(snapshot.cap)
    pending_ids = [c.rid for c in snapshot.candidates]
    pending_blocks = [c.remaining for c in snapshot.candidates]

    def _slack(c: Candidate) -> float:
        waited = max(0.0, (snapshot.ts_ns - c.enqueued_ns) / 1e6)
        est_imp = estimate_import_ms(c.remaining, snapshot.import_costs)
        est_dec = (
            float(c.est_first_decode_ms)
            if c.est_first_decode_ms is not None
            else float(snapshot.decode_step_p95_ms or 0.0)
        )
        return cfg.slo_first_gap_ms - waited - est_imp - est_dec

    # Global and per-slot limits are hard: even forced progress cannot bypass.
    if snapshot.slots_free <= 0:
        return _make_defer(snapshot, cap, None, "no_free_slot", ctrl)
    if int(snapshot.outstanding) >= int(cfg.max_inflight_global):
        return _make_defer(snapshot, cap, None, "inflight_limit", ctrl)

    eligible = [
        c for c in snapshot.candidates
        if c.remaining > 0 and not c.in_flight
    ]
    if cfg.max_inflight_per_request <= 0:
        eligible = []
    if not eligible:
        return _make_defer(snapshot, cap, None, "no_pending", ctrl)

    slack_by_key = {
        (c.rid, int(c.epoch), id(c)): _slack(c) for c in eligible
    }

    def _slack_of(c: Candidate) -> float:
        return slack_by_key[(c.rid, int(c.epoch), id(c))]

    use_budget = ctrl in ("both", "budget")
    use_priority = ctrl in ("both", "priority")

    # ---- choose whom to serve
    age_candidates = [
        c for c in eligible
        if (snapshot.ts_ns - c.enqueued_ns) / 1e6 > cfg.age_override_ms
    ] if use_priority else []
    force_one = False
    reason_hint: str | None = None
    if age_candidates:
        cand = min(
            age_candidates,
            key=lambda c: (c.last_service_ns, c.enqueued_ns, c.rid),
        )
        force_one = True
        reason_hint = "age_override"
    elif use_priority:
        cand = min(
            eligible,
            key=lambda c: (_slack_of(c), c.enqueued_ns, c.rid),
        )
        reason_hint = "priority"
    else:
        # budget control is paired with RR/pending order
        order = {id(c): i for i, c in enumerate(snapshot.candidates)}
        cand = min(eligible, key=lambda c: order.get(id(c), 1 << 30))
        reason_hint = "rr"

    cap_limit = min(cap, cand.remaining)
    if snapshot.capacity_blocks is not None:
        cap_limit = min(cap_limit, int(snapshot.capacity_blocks))
    feasible = [k for k in CAP_VALUES if k <= cap_limit and k > 0]
    if not feasible:
        return _make_defer(
            snapshot, cap, None, "capacity_or_cap", ctrl,
            slack_ms=_slack_of(cand), cand=cand,
        )

    # ---- choose how many blocks
    budget_ms: float | None
    count = 0
    reason = reason_hint or "priority"
    if int(snapshot.active_count) <= 0:
        budget_ms = None
        if use_budget:
            count = 1 if force_one else max(feasible)
            reason = reason_hint if force_one else "idle_max_chunk"
        else:
            count = 1 if force_one else _fixed_count(feasible, snapshot.fixed_chunk or cfg.fixed_chunk)
            reason = "age_override" if force_one else "fixed_chunk"
    else:
        if snapshot.earliest_due_ns is None:
            budget_ms = 0.0
        else:
            budget_ms = (
                (float(snapshot.earliest_due_ns) - float(snapshot.ts_ns)) / 1e6
                - float(snapshot.decode_step_p95_ms or 0.0)
                - float(cfg.safety_margin_ms)
                - float(snapshot.inflight_interference_ms or 0.0)
            )
        if not use_budget:
            count = 1 if force_one else _fixed_count(
                feasible, snapshot.fixed_chunk or cfg.fixed_chunk
            )
            reason = "age_override" if force_one else "fixed_chunk"
        else:
            costs = _norm_costs(snapshot.costs)
            if force_one:
                c1 = costs.get(1)
                if budget_ms < 0 or (c1 is not None and budget_ms < c1):
                    count = 0
                    reason = "budget_insufficient"
                else:
                    count = 1
                    reason = "age_override"
            elif not costs:
                # unseen batch / missing measurement: start with one block
                if budget_ms >= 0 and 1 in feasible:
                    count = 1
                    reason = "unseen_batch"
                else:
                    count = 0
                    reason = "budget_insufficient"
            else:
                count = select_count(budget_ms, costs, cap_limit, cand.remaining)
                if snapshot.capacity_blocks is not None and count > snapshot.capacity_blocks:
                    valid = [k for k in feasible if k <= snapshot.capacity_blocks]
                    count = max(valid) if valid else 0
                if count > 0:
                    reason = reason_hint if force_one else "budget"
                else:
                    reason = "budget_insufficient"
            if count == 0 and snapshot.forced_rounds >= cfg.forced_after_rounds:
                if 1 in feasible:
                    oldest = min(
                        eligible,
                        key=lambda c: (c.enqueued_ns, c.last_service_ns, c.rid),
                    )
                    cand = oldest
                    count = 1
                    reason = "forced_progress"

    if count <= 0:
        return _make_defer(
            snapshot, cap, budget_ms, reason, ctrl,
            slack_ms=_slack_of(cand), cand=cand,
        )
    count = min(int(count), int(cand.remaining), int(cap))
    grant = Grant(
        rid=cand.rid,
        epoch=int(cand.epoch),
        start=int(cand.next_block),
        count=int(count),
    )
    return Decision(
        ts_ns=int(snapshot.ts_ns),
        rid=cand.rid,
        epoch=int(cand.epoch),
        pending_ids=pending_ids,
        pending_blocks=pending_blocks,
        last_service_ns=cand.last_service_ns,
        active_count=int(snapshot.active_count),
        earliest_due_ns=snapshot.earliest_due_ns,
        slots_free=int(snapshot.slots_free),
        outstanding=int(snapshot.outstanding),
        cap=cap,
        budget_ms=budget_ms,
        table_id=snapshot.table_id,
        selected_start=grant.start,
        selected_count=grant.count,
        reason=reason,
        forced_rounds=int(snapshot.forced_rounds),
        slack_ms=_slack_of(cand),
        control=ctrl,
        grant=grant,
    )


def next_forced_rounds(snapshot: AdaptiveSnapshot, decision: Decision) -> int:
    """Update consecutive no-grant-with-free-slot counter for the next round."""
    if decision.selected_count > 0:
        return 0
    if snapshot.slots_free > 0 and snapshot.outstanding < 2:
        return int(snapshot.forced_rounds) + 1
    return int(snapshot.forced_rounds)


def snapshot_to_dict(snapshot: AdaptiveSnapshot) -> dict[str, Any]:
    d = asdict(snapshot)
    d["costs"] = {str(k): v for k, v in snapshot.costs.items()}
    d["import_costs"] = {str(k): v for k, v in snapshot.import_costs.items()}
    return d


def snapshot_from_dict(data: dict[str, Any]) -> AdaptiveSnapshot:
    cands = [
        c if isinstance(c, Candidate) else Candidate(**c)
        for c in data.get("candidates", [])
    ]
    snap = AdaptiveSnapshot(
        ts_ns=int(data.get("ts_ns", 0)),
        candidates=cands,
        active_count=int(data.get("active_count", 0)),
        earliest_due_ns=(
            None if data.get("earliest_due_ns") is None
            else int(data["earliest_due_ns"])
        ),
        slots_free=int(data.get("slots_free", 0)),
        outstanding=int(data.get("outstanding", 0)),
        cap=int(data.get("cap", 2)),
        forced_rounds=int(data.get("forced_rounds", 0)),
        costs=_norm_costs(data.get("costs", {})),
        import_costs=_norm_costs(data.get("import_costs", {})),
        decode_step_p95_ms=float(data.get("decode_step_p95_ms", 0.0) or 0.0),
        inflight_interference_ms=float(data.get("inflight_interference_ms", 0.0) or 0.0),
        table_id=str(data.get("table_id", "")),
        capacity_blocks=(
            None if data.get("capacity_blocks") is None
            else int(data["capacity_blocks"])
        ),
        control=str(data.get("control", "both")),
        fixed_chunk=(
            None if data.get("fixed_chunk") is None
            else int(data["fixed_chunk"])
        ),
    )
    return snap


def decision_to_record(
    decision: Decision,
    snapshot: AdaptiveSnapshot,
) -> dict[str, Any]:
    rec = {
        "ts_ns": decision.ts_ns,
        "rid": decision.rid,
        "epoch": decision.epoch,
        "pending_ids": list(decision.pending_ids),
        "pending_blocks": list(decision.pending_blocks),
        "last_service_ns": decision.last_service_ns,
        "active_count": decision.active_count,
        "earliest_due_ns": decision.earliest_due_ns,
        "slots_free": decision.slots_free,
        "outstanding": decision.outstanding,
        "cap": decision.cap,
        "budget_ms": decision.budget_ms,
        "table_id": decision.table_id,
        "selected_start": decision.selected_start,
        "selected_count": decision.selected_count,
        "reason": decision.reason,
        "forced_rounds": decision.forced_rounds,
        "slack_ms": decision.slack_ms,
        "control": decision.control,
        "snapshot": snapshot_to_dict(snapshot),
    }
    return rec


def decision_grant(decision: Decision) -> Grant | None:
    return decision.grant


def replay(snapshot_log: list[dict | AdaptiveSnapshot]) -> list[Grant | None]:
    """Deterministically replay recorded snapshots; returns Grant or None per step."""
    out: list[Grant | None] = []
    for rec in snapshot_log:
        if isinstance(rec, AdaptiveSnapshot):
            snap = rec
        elif isinstance(rec, dict) and "snapshot" in rec:
            snap = snapshot_from_dict(rec["snapshot"])
        else:
            snap = snapshot_from_dict(rec)
        d = decide(snap)
        out.append(decision_grant(d))
    return out
