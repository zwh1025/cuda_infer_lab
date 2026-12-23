"""Task 8: V3 adaptive budget/priority controller and calibration tests."""
from __future__ import annotations

import json

import pytest

from kv_transfer.adaptive import (
    AdaptiveConfig,
    AdaptiveSnapshot,
    Candidate,
    decide,
    decision_to_record,
    estimate_import_ms,
    next_forced_rounds,
    replay,
    select_count,
    snapshot_from_dict,
    update_cap,
)
from kv_transfer.calibration import (
    fit,
    get_costs,
    get_decode_step_p95,
    load_calibration,
    make_config_id,
    save_calibration,
)
from kv_transfer.protocol import Grant


def _snap(**kw):
    defaults = dict(
        ts_ns=1_000_000_000,
        candidates=[],
        active_count=1,
        earliest_due_ns=1_031_000_000,
        slots_free=1,
        outstanding=0,
        cap=4,
        forced_rounds=0,
        costs={1: 2, 2: 4, 4: 9, 8: 15},
        import_costs={1: 2, 2: 4, 4: 8, 8: 16},
        decode_step_p95_ms=18.0,
        table_id="tbl-test",
        capacity_blocks=64,
        control="both",
        fixed_chunk=None,
    )
    defaults.update(kw)
    return AdaptiveSnapshot(**defaults)


def test_budget_example():
    # A-DESIGN hand example: due in 31ms, decode p95 18ms, margin 5ms -> 8ms.
    assert select_count(8, {1: 2, 2: 4, 4: 9, 8: 15}, 4, 7) == 2
    snap = _snap(
        ts_ns=1_000_000_000,
        earliest_due_ns=1_031_000_000,
        candidates=[Candidate("r1", 1, total_blocks=7, next_block=0,
                              enqueued_ns=1_000_000_000)],
    )
    d = decide(snap, AdaptiveConfig())
    assert d.selected_count == 2
    assert d.selected_start == 0
    assert d.budget_ms == pytest.approx(8.0)
    assert d.reason == "budget"
    assert d.grant == Grant("r1", 1, 0, 2)
    # Budget too tight -> let Decode run; after 2 rounds with a free slot,
    # forced_progress allows one block from the oldest waiter.
    tight = _snap(
        earliest_due_ns=1_000_000_000 + 24_000_000,
        candidates=[Candidate("r1", 1, total_blocks=7,
                              enqueued_ns=1_000_000_000)],
        forced_rounds=0,
    )
    d0 = decide(tight, AdaptiveConfig())
    assert d0.selected_count == 0 and d0.reason == "budget_insufficient"
    assert next_forced_rounds(tight, d0) == 1
    tight.forced_rounds = 1
    d1 = decide(tight, AdaptiveConfig())
    assert d1.selected_count == 0
    tight.forced_rounds = 2
    d2 = decide(tight, AdaptiveConfig())
    assert d2.selected_count == 1
    assert d2.reason == "forced_progress"
    assert d2.grant == Grant("r1", 1, 0, 1)


def test_hysteresis():
    assert update_cap(4, 51, 0) == (2, 0)
    assert update_cap(2, 39, 1) == (4, 0)
    assert update_cap(2, 39, 0) == (2, 1)
    assert update_cap(2, 45, 1) == (2, 0)
    assert update_cap(8, 39, 1) == (8, 0)
    assert update_cap(1, 60, 0) == (1, 0)


def test_age_override():
    now = 2_000_000_000
    snap = _snap(
        ts_ns=now,
        earliest_due_ns=now + 1_000_000_000,  # generous budget
        candidates=[
            Candidate("old", 1, total_blocks=8, next_block=0,
                      enqueued_ns=now - 250_000_000,
                      last_service_ns=now - 400_000_000),
            Candidate("new", 1, total_blocks=8, next_block=0,
                      enqueued_ns=now - 5_000_000,
                      last_service_ns=0),
        ],
    )
    d = decide(snap, AdaptiveConfig())
    assert d.rid == "old"
    assert d.selected_count == 1
    assert d.reason == "age_override"
    assert d.grant == Grant("old", 1, 0, 1)


def test_unseen_batch():
    assert select_count(8, {}, 4, 7) == 1
    snap = _snap(costs={}, active_count=4, decode_step_p95_ms=18.0,
                 earliest_due_ns=1_050_000_000,
                 candidates=[Candidate("r1", 1, 7, 0, 1_000_000_000)])
    d = decide(snap, AdaptiveConfig())
    assert d.selected_count == 1
    assert d.reason == "unseen_batch"


def test_no_free_slot_never_duplicates_grant():
    cfg = AdaptiveConfig()
    base = dict(
        candidates=[Candidate("r1", 1, 8, 0, 1_000_000_000)],
        forced_rounds=10,
        active_count=1,
        earliest_due_ns=1_001_000_000,
    )
    d = decide(_snap(slots_free=0, **base), cfg)
    assert d.selected_count == 0 and d.grant is None
    assert d.reason == "no_free_slot"
    d = decide(_snap(slots_free=1, outstanding=2, **base), cfg)
    assert d.selected_count == 0 and d.grant is None
    assert d.reason == "inflight_limit"
    # in-flight request cannot be granted again
    s = _snap(slots_free=1, outstanding=0,
              candidates=[Candidate("r1", 1, 8, 0, 1_000_000_000,
                                    in_flight=True)])
    d = decide(s, cfg)
    assert d.selected_count == 0 and d.reason == "no_pending"


def test_remaining_three_splits_two_then_one():
    assert select_count(100, {1: 2, 2: 4, 4: 9, 8: 15}, 4, 3) == 2
    assert select_count(100, {1: 2, 2: 4, 4: 9, 8: 15}, 4, 1) == 1
    # No active decode selects largest feasible chunk under cap/capacity.
    snap = _snap(active_count=0, earliest_due_ns=None,
                 candidates=[Candidate("r1", 1, 8, 0, 1_000_000_000)])
    d = decide(snap, AdaptiveConfig())
    assert d.selected_count == 4
    assert d.reason == "idle_max_chunk"


def test_replay_roundtrip_and_controls():
    now = 3_000_000_000
    snapshots = [
        _snap(ts_ns=now, candidates=[
            Candidate("a", 1, 8, 0, now),
            Candidate("b", 1, 2, 0, now + 1_000_000),
        ]),
        _snap(ts_ns=now + 5_000_000, cap=2,
              earliest_due_ns=now + 27_000_000,
              candidates=[Candidate("a", 1, 8, 2, now),
                          Candidate("b", 1, 2, 0, now + 1_000_000)]),
        _snap(ts_ns=now + 10_000_000, slots_free=0,
              candidates=[Candidate("a", 1, 8, 4, now)]),
        _snap(ts_ns=now + 15_000_000, forced_rounds=2,
              earliest_due_ns=now + 38_000_000,
              candidates=[Candidate("a", 1, 8, 4, now)]),
        _snap(ts_ns=now + 20_000_000, control="budget",
              earliest_due_ns=now + 20_000_000 + 31_000_000,
              candidates=[Candidate("a", 1, 8, 4, now), Candidate("b", 1, 2, 0, now + 1)]),
    ]
    decisions = [decide(s) for s in snapshots]
    records = [decision_to_record(d, s) for d, s in zip(decisions, snapshots)]
    # simulate JSON persistence (int keys become strings)
    records_json = json.loads(json.dumps(records))
    recorded_grants = [d.grant for d in decisions]
    assert replay(records_json) == recorded_grants
    assert replay([snapshot_from_dict(r["snapshot"]) for r in records_json]) == recorded_grants
    # budget control uses RR order (a first) while priority picks slack order
    assert decisions[4].reason == "budget"
    # priority + fixed_chunk ablation
    s = snapshots[0]
    d_fixed = decide(s, control="priority", config=AdaptiveConfig(fixed_chunk=2))
    assert d_fixed.selected_count in (1, 2)


def test_calibration_fit_load_and_mismatch(tmp_path):
    meta = {
        "model": "/models/Qwen3-0.6B",
        "kv_layout": "[2,28,128,64,8,128]",
        "dtype": "torch.bfloat16",
        "device_name": "NVIDIA GeForce RTX 4090 D",
        "device_uuid": "173d8c2f-test",
        "capability": "8.9",
        "block_bytes": 7340032,
        "block_size": 64,
        "layers": 28,
        "heads": 8,
        "head_dim": 128,
        "backend": "cuda",
        "slots": 2,
    }
    cid = make_config_id(meta)
    samples = []
    for rep in range(3):
        samples.append({"config_id": cid, "batch": 0, "blocks": 1,
                        "import_ms": 10.0 + rep})
        samples.append({"config_id": cid, "batch": 4, "blocks": 0,
                        "decode_step_ms": 18.0})
        samples.append({"config_id": cid, "batch": 4, "blocks": 2,
                        "interference_ms": 4.0 + rep})
    table = fit(samples)
    assert table["schema"] == "kv-cost-v1"
    assert get_costs(table, cid, 4) == {2: 6.0}
    assert get_costs(table, cid, 0, kind="import") == {1: 11.0}
    assert get_decode_step_p95(table, cid, 4) == 18.0
    assert estimate_import_ms(3, {1: 2, 2: 4}) == 6.0
    cal_path = tmp_path / "calibration.json"
    save_calibration(cal_path, table, meta, samples)
    loaded = load_calibration(cal_path, meta)
    assert loaded["config_id"] == cid
    assert loaded["sample_count"] == len(samples)
    # mismatch must be rejected
    for key, val in [("backend", "torch"), ("slots", 1),
                     ("model", "/models/other"), ("kv_layout", "other")]:
        bad = dict(meta)
        bad[key] = val
        with pytest.raises(ValueError, match="mismatch|missing"):
            load_calibration(cal_path, bad)
    # empty sample calibration rejected
    empty = fit([])
    p2 = tmp_path / "empty.json"
    save_calibration(p2, empty, meta, [])
    with pytest.raises(ValueError, match="zero measurement|missing"):
        load_calibration(p2, meta)
