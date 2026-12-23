"""Task 6: CUDA Pack/Unpack correctness and edge cases on real GPU."""
from __future__ import annotations

import pytest
import torch

from kv_ops import pack_into, unpack_into

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 1, reason="requires a CUDA GPU"
)

BACKENDS = ["cuda_k0", "cuda_k1", "cuda_k3", "cuda"]


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a.contiguous().view(torch.uint8),
                            b.contiguous().view(torch.uint8)))


def _make_cache(shape, dtype, device="cuda", fill=None):
    torch.manual_seed(0)
    if fill is None:
        if dtype == torch.float16 or dtype == torch.bfloat16:
            t = torch.randn(shape, device=device, dtype=torch.float32).to(dtype)
        else:
            t = torch.randn(shape, device=device, dtype=dtype)
    else:
        t = torch.full(shape, fill, device=device, dtype=dtype)
    return t.contiguous()


def test_small_mapping_hand_computable():
    # L=2, N=10, B=3, H=1, D=5 -> S=15; 16B alignment fails -> scalar fallback
    shape = (2, 2, 10, 3, 1, 5)
    cache = _make_cache(shape, torch.float16)
    ids = torch.tensor([9, 2, 1], dtype=torch.int64, device="cuda")
    c = ids.numel()
    packed = torch.empty((c,) + shape[1:2] + shape[1:], dtype=cache.dtype,
                         device="cuda") if False else torch.empty(
        (c, 2, 2, 3, 1, 5), dtype=cache.dtype, device="cuda")
    for backend in BACKENDS:
        packed.zero_()
        pack_into(cache, ids, packed, valid_last=2, backend=backend)
        # check direct index mapping for each logical block
        for j in range(c):
            is_last = (j == c - 1)
            for kv in range(2):
                for l in range(2):
                    if is_last:
                        got = packed[j, kv, l, :2]
                        want = cache[kv, l, ids[j], :2]
                        assert _bytes_equal(got, want), (backend, j, kv, l)
                        assert torch.count_nonzero(packed[j, kv, l, 2:]) == 0
                    else:
                        got = packed[j, kv, l]
                        want = cache[kv, l, ids[j]]
                        assert _bytes_equal(got, want), (backend, j, kv, l)
        # compare against torch reference for whole tensor
        ref = torch.empty_like(packed)
        pack_into(cache, ids, ref, valid_last=2, backend="torch")
        assert _bytes_equal(packed, ref), backend


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("blocks", [1, 2, 4, 8])
@pytest.mark.parametrize("order", ["sequential", "shuffled"])
def test_real_shape_pack_unpack_all_backends(dtype, blocks, order):
    L, N, B, H, D = 4, 32, 64, 4, 64  # S=16384, 2B:32KB/block -> 16B aligned
    shape = (2, L, N, B, H, D)
    cache = _make_cache(shape, dtype)
    torch.manual_seed(123 + blocks)
    perm = torch.randperm(N)[:blocks]
    ids = (perm if order == "shuffled"
           else torch.arange(blocks)).to(torch.int64).cuda().contiguous()
    # tail valid_last=17 when blocks>=2 to exercise tail zeroing; full otherwise
    valid_last = 17 if blocks >= 2 and order == "shuffled" else B
    packed_expected = None
    for backend in BACKENDS:
        packed = torch.full((blocks, 2, L, B, H, D), 3.0,
                            dtype=dtype, device="cuda")
        pack_into(cache, ids, packed, valid_last=valid_last, backend=backend)
        if packed_expected is None:
            packed_expected = torch.empty_like(packed)
            pack_into(cache, ids, packed_expected, valid_last=valid_last,
                      backend="torch")
        assert _bytes_equal(packed, packed_expected), (backend, dtype, blocks)
        if valid_last < B:
            assert torch.count_nonzero(packed[-1, :, :, valid_last:, :, :]) == 0
        # unpack into a different set of physical pages
        dst_ids = torch.tensor([N - 1 - i for i in range(blocks)],
                               dtype=torch.int64, device="cuda")
        dst = _make_cache(shape, dtype, fill=-7.0)
        before = dst.clone()
        unpack_into(packed, dst_ids, dst, backend=backend)
        touched = set(dst_ids.tolist())
        for n in range(N):
            if n not in touched:
                assert _bytes_equal(dst[:, :, n], before[:, :, n])
        # verify reconstructed bytes directly for each id
        for j in range(blocks):
            for kv in range(2):
                for l in range(L):
                    g = dst[kv, l, dst_ids[j]]
                    s = cache[kv, l, ids[j]]
                    if valid_last < B and j == blocks - 1:
                        assert _bytes_equal(g[:valid_last], s[:valid_last])
                        assert torch.count_nonzero(
                            g[valid_last:].to(torch.float32)) == 0
                    else:
                        assert _bytes_equal(g, s)


@pytest.mark.parametrize("backend", BACKENDS + ["torch"])
def test_invalid_inputs_do_not_modify_target(backend):
    L, N, B, H, D = 2, 8, 4, 2, 8
    shape = (2, L, N, B, H, D)
    cache = _make_cache(shape, torch.float16)
    ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
    packed = torch.zeros((2, 2, L, B, H, D), dtype=torch.float16, device="cuda")
    before_packed = packed.clone()
    # out of range ids on pack
    bad = torch.tensor([1, 99], dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError):
        pack_into(cache, bad, packed, valid_last=B, backend=backend)
    assert _bytes_equal(packed, before_packed)
    # wrong dtype ids
    with pytest.raises(ValueError):
        pack_into(cache, ids.to(torch.int32), packed, valid_last=B,
                  backend=backend)
    assert _bytes_equal(packed, before_packed)
    # valid_last out of range
    with pytest.raises(ValueError):
        pack_into(cache, ids, packed, valid_last=B + 1, backend=backend)
    # duplicate destination on unpack must not modify cache
    before_cache = cache.clone()
    dup = torch.tensor([3, 3], dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="duplicate"):
        unpack_into(packed, dup, cache, backend=backend)
    assert _bytes_equal(cache, before_cache)
    # wrong packed shape
    with pytest.raises(ValueError):
        unpack_into(packed[:1], ids, cache, backend=backend)
    assert _bytes_equal(cache, before_cache)
    # non-contiguous packed rejected
    nc = torch.empty((2, 2, L, H, B, D), dtype=torch.float16, device="cuda")
    nc = nc.transpose(3, 4)
    with pytest.raises(ValueError):
        pack_into(cache, ids, nc, valid_last=B, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_empty_segment_cuda(backend):
    shape = (2, 2, 4, 4, 2, 8)
    cache = _make_cache(shape, torch.float16)
    packed = torch.empty((0, 2, 2, 4, 2, 8), dtype=torch.float16, device="cuda")
    ids = torch.empty((0,), dtype=torch.int64, device="cuda")
    before = cache.clone()
    pack_into(cache, ids, packed, valid_last=4, backend=backend)
    unpack_into(packed, ids, cache, backend=backend)
    assert _bytes_equal(cache, before)


def test_cpu_tensors_rejected_for_cuda_backend():
    shape = (2, 2, 4, 4, 2, 8)
    cache = torch.zeros(shape, dtype=torch.float16)
    packed = torch.zeros((1, 2, 2, 4, 2, 8), dtype=torch.float16)
    ids = torch.tensor([1], dtype=torch.int64)
    with pytest.raises(ValueError, match="CUDA"):
        pack_into(cache, ids, packed, valid_last=4, backend="cuda")
