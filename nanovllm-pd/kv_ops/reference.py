"""PyTorch reference implementations of Paged KV Pack / Unpack (task 4).

Layout (C-contiguous):
    cache  [2, L, N, B, H, D]
    ids    [C] int64
    packed [C, 2, L, B, H, D]
"""

from __future__ import annotations

import torch


def pack_into(
    cache: torch.Tensor,
    ids: torch.Tensor,
    packed: torch.Tensor,
    valid_last: int,
    *,
    backend: str = "torch",
) -> None:
    if backend != "torch":
        raise NotImplementedError(f"reference backend only supports torch, got {backend!r}")
    c = int(ids.numel())
    if c == 0:
        return
    gathered = cache.index_select(2, ids)              # [2,L,C,B,H,D]
    gathered = gathered.permute(2, 0, 1, 3, 4, 5)     # [C,2,L,B,H,D]
    packed.copy_(gathered)
    block_size = cache.shape[3]
    if valid_last < block_size:
        packed[-1, :, :, valid_last:, :, :] = 0


def unpack_into(
    packed: torch.Tensor,
    ids: torch.Tensor,
    cache: torch.Tensor,
    *,
    backend: str = "torch",
) -> None:
    if backend != "torch":
        raise NotImplementedError(f"reference backend only supports torch, got {backend!r}")
    if int(ids.numel()) == 0:
        return
    incoming = packed.permute(1, 2, 0, 3, 4, 5)       # [2,L,C,B,H,D]
    cache.index_copy_(2, ids, incoming)
