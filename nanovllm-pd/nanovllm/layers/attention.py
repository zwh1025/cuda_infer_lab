import torch
from torch import nn
import triton
import triton.language as tl

from flashinfer import (
    BatchDecodeWithPagedKVCacheWrapper,
    BatchPrefillWithPagedKVCacheWrapper,
    BatchPrefillWithRaggedKVCacheWrapper,
)
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key, value, k_cache, v_cache, slot_mapping):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](
        key, key.stride(0), value, value.stride(0),
        k_cache, v_cache, slot_mapping, D,
    )


# ---- FlashInfer wrappers（进程内全局复用） ----
_WORKSPACE = None
_PAGED_PREFILL = None
_RAGGED_PREFILL = None
_DECODE = None


def _get_wrappers():
    global _WORKSPACE, _PAGED_PREFILL, _RAGGED_PREFILL, _DECODE
    if _PAGED_PREFILL is None:
        _WORKSPACE = torch.empty(
            256 * 1024 * 1024, dtype=torch.uint8, device="cuda"
        )
        _PAGED_PREFILL = BatchPrefillWithPagedKVCacheWrapper(
            _WORKSPACE, kv_layout="NHD"
        )
        _RAGGED_PREFILL = BatchPrefillWithRaggedKVCacheWrapper(
            _WORKSPACE, kv_layout="NHD"
        )
        _DECODE = BatchDecodeWithPagedKVCacheWrapper(_WORKSPACE, kv_layout="NHD")
    return _PAGED_PREFILL, _RAGGED_PREFILL, _DECODE


def plan_attention(
    context,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    sm_scale: float,
    dtype: torch.dtype,
    use_ragged: bool = False,
) -> None:
    """每个 step 只 plan 一次，28 层 attention 共用。"""
    paged, ragged, decode = _get_wrappers()
    if context.is_prefill:
        if use_ragged:
            ragged.plan(
                context.qo_indptr,
                context.cu_seqlens_k,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                causal=True,
                q_data_type=dtype,
                kv_data_type=dtype,
                sm_scale=sm_scale,
            )
        else:
            paged.plan(
                context.qo_indptr,
                context.paged_kv_indptr,
                context.paged_kv_indices,
                context.paged_kv_last_page_len,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                block_size,
                causal=True,
                q_data_type=dtype,
                kv_data_type=dtype,
                sm_scale=sm_scale,
            )
    else:
        decode.plan(
            context.paged_kv_indptr,
            context.paged_kv_indices,
            context.paged_kv_last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            block_size,
            q_data_type=dtype,
            kv_data_type=dtype,
        )


class Attention(nn.Module):

    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        has_cache = k_cache.numel() and v_cache.numel()
        if has_cache:
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        paged, ragged, decode = _get_wrappers()
        if context.is_prefill:
            if has_cache:
                return paged.run(q, (k_cache, v_cache))
            return ragged.run(q, k, v)
        return decode.run(q, (k_cache, v_cache))
