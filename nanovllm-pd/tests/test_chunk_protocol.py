"""Task 4: logical chunk ranges, ImportState bitmap and KV pack/unpack reference."""

from __future__ import annotations

import pytest
import torch

from kv_ops import pack_into, unpack_into
from kv_ops import reference
from kv_transfer.protocol import Grant, ImportState, plan_ranges, range_key


def test_range_coverage():
    assert plan_ranges(7, 2) == [(0, 2), (2, 2), (4, 2), (6, 1)]
    assert plan_ranges(7, 0) == [(0, 7)]
    assert plan_ranges(7, 3) == [(0, 3), (3, 3), (6, 1)]
    assert plan_ranges(0, 2) == []
    assert plan_ranges(4, 8) == [(0, 4)]
    for chunk in (1, 2, 3, 4, 8):
        ranges = plan_ranges(17, chunk)
        assert ranges[0][0] == 0
        assert sum(c for _, c in ranges) == 17
        for (s, c), (ns, _) in zip(ranges, ranges[1:]):
            assert s + c == ns
    with pytest.raises(ValueError):
        plan_ranges(-1, 2)
    with pytest.raises(ValueError):
        plan_ranges(4, -1)


def test_ack_once_and_out_of_order():
    state = ImportState("r1", 1, 7)
    g1 = Grant("r1", 1, 0, 2)
    assert state.ack(g1)
    assert not state.ack(g1)  # duplicate
    assert state.acked_blocks == 2 and not state.ready
    # out-of-order chunk is accepted
    assert state.ack(Grant("r1", 1, 4, 2))
    assert not state.ready
    assert state.next_missing == 2
    assert state.missing_ranges() == [(2, 2), (6, 1)]
    # stale epoch / wrong rid / overlap / out-of-range rejected
    assert not state.ack(Grant("r1", 2, 2, 2))
    assert not state.ack(Grant("r2", 1, 2, 2))
    assert not state.ack(Grant("r1", 1, 1, 2))
    assert not state.ack(Grant("r1", 1, 6, 2))
    assert not state.ack(Grant("r1", 1, -1, 1))
    assert not state.ack(Grant("r1", 1, 2, 0))
    # finish coverage; ready only after last range
    assert state.ack(Grant("r1", 1, 6, 1))
    assert not state.ready
    assert state.ack(Grant("r1", 1, 2, 2))
    assert state.ready
    assert state.acked_blocks == 7


def test_grant_example_from_plan():
    state = ImportState("r1", 1, 4)
    g = Grant("r1", 1, 0, 2)
    assert state.ack(g) and not state.ack(g)
    assert not state.ready


def test_range_key_independent():
    keys = {
        range_key("7", 1, 0, 2),
        range_key("7", 1, 2, 2),
        range_key("7", 2, 0, 2),
        range_key("8", 1, 0, 2),
    }
    assert len(keys) == 4


def _make_cache(kind: str, n: int = 8):
    # [2, L=2, N, B=4, H=2, D=3]
    base = torch.arange(2 * 2 * n * 4 * 2 * 3, dtype=torch.float32)
    cache = base.reshape(2, 2, n, 4, 2, 3).clone()
    if kind == "cpu_fill":
        # deterministic distinguishable values
        cache = cache.to(torch.float16)
    return cache


def test_small_mapping_and_byte_equality():
    cache = _make_cache("cpu_fill", n=8)
    ids = torch.tensor([1, 5], dtype=torch.int64)
    packed = torch.empty((2, 2, 2, 4, 2, 3), dtype=cache.dtype)
    pack_into(cache, ids, packed, valid_last=4, backend="torch")
    expected = (
        cache.index_select(2, ids).permute(2, 0, 1, 3, 4, 5).contiguous()
    )
    assert torch.equal(packed.view(torch.uint8), expected.view(torch.uint8))


def test_tail_zeroing_and_no_uninit_tail():
    cache = _make_cache("cpu_fill", n=8)
    cache[..., :, :] = 7.0  # sentinel; valid part must survive, tail zeroed
    ids = torch.tensor([3], dtype=torch.int64)
    packed = torch.full((1, 2, 2, 4, 2, 3), 99.0, dtype=cache.dtype)
    pack_into(cache, ids, packed, valid_last=2, backend="torch")
    assert torch.count_nonzero(packed[-1, :, :, 2:, :, :]) == 0
    assert torch.all(packed[-1, :, :, :2, :, :] == 7.0)


def test_pack_unpack_different_physical_pages_and_untouched():
    src = _make_cache("src", n=10)
    ids_p = torch.tensor([9, 2, 7, 3], dtype=torch.int64)
    ids_d = torch.tensor([5, 4, 1, 8], dtype=torch.int64)
    # logical range [1, 3): P physical [2, 7] -> D physical [4, 1]
    packed = torch.empty((2, 2, 2, 4, 2, 3), dtype=src.dtype)
    pack_into(src, ids_p[1:3], packed, valid_last=4)
    dst = torch.full_like(src, -123.0)
    touched = set(ids_d[1:3].tolist())
    before = dst.clone()
    unpack_into(packed, ids_d[1:3], dst)
    for n in range(10):
        if n not in touched:
            assert torch.equal(dst[:, :, n].view(torch.uint8),
                               before[:, :, n].view(torch.uint8))
    # explicit piecewise verification
    assert torch.equal(dst[:, :, 4], src[:, :, 2])
    assert torch.equal(dst[:, :, 1], src[:, :, 7])
    assert torch.equal(dst[:, :, 5], before[:, :, 5])
    assert torch.equal(dst[:, :, 8], before[:, :, 8])


def test_unpack_rejects_duplicate_and_invalid_without_changing_target():
    cache = _make_cache("cpu", n=8)
    packed = torch.zeros((2, 2, 2, 4, 2, 3), dtype=cache.dtype)
    before = cache.clone()
    with pytest.raises(ValueError, match="duplicate"):
        unpack_into(packed, torch.tensor([1, 1], dtype=torch.int64), cache)
    assert torch.equal(cache.view(torch.uint8), before.view(torch.uint8))
    with pytest.raises(ValueError, match="out of range"):
        unpack_into(packed, torch.tensor([1, 99], dtype=torch.int64), cache)
    assert torch.equal(cache.view(torch.uint8), before.view(torch.uint8))
    with pytest.raises(ValueError):
        unpack_into(packed, torch.tensor([1, 2], dtype=torch.int32), cache)
    with pytest.raises(ValueError):
        pack_into(cache, torch.tensor([1], dtype=torch.int64),
                  packed, valid_last=4)
    with pytest.raises(ValueError, match="CUDA"):
        pack_into(cache, torch.tensor([1, 2], dtype=torch.int64),
                  packed, valid_last=4, backend="cuda")


def test_empty_segment_noop():
    cache = _make_cache("cpu", n=4)
    ids = torch.empty((0,), dtype=torch.int64)
    packed = torch.empty((0, 2, 2, 4, 2, 3), dtype=cache.dtype)
    before = cache.clone()
    pack_into(cache, ids, packed, valid_last=4)
    unpack_into(packed, ids, cache)
    assert torch.equal(cache.view(torch.uint8), before.view(torch.uint8))


def test_pack_gather_allows_duplicate_reads_but_scatter_not():
    cache = _make_cache("cpu", n=4)
    ids = torch.tensor([1, 1], dtype=torch.int64)
    packed = torch.empty((2, 2, 2, 4, 2, 3), dtype=cache.dtype)
    pack_into(cache, ids, packed, valid_last=4)
    assert torch.equal(packed[0].view(torch.uint8), packed[1].view(torch.uint8))
    with pytest.raises(ValueError, match="duplicate"):
        unpack_into(packed, ids, cache)
