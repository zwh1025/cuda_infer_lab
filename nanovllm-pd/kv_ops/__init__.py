"""Paged KV Pack / Unpack operators with validation and backend dispatch."""

from __future__ import annotations

from pathlib import Path

import torch

from kv_ops import reference

_CUDA_EXT = None


def _load_cuda_ext():
    global _CUDA_EXT
    if _CUDA_EXT is None:
        from torch.utils.cpp_extension import load

        here = Path(__file__).resolve().parent
        csrc = here / "csrc"
        build_dir = here / "_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
        else:
            major, minor = 8, 9
        arch = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
        _CUDA_EXT = load(
            name="nanovllm_kv_ops",
            sources=[str(csrc / "bindings.cpp"), str(csrc / "kv_move.cu")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", arch],
            build_directory=str(build_dir),
            verbose=False,
        )
    return _CUDA_EXT


def get_cuda_ext():
    """Load (and build on first use) the PyTorch CUDA extension."""
    return _load_cuda_ext()


def get_cuda_op(backend: str):
    """Return ``(ext, mode)`` for CUDA backends or ``None`` for torch.

    Hot paths can bind this once and call ``ext.pack_cuda`` /
    ``ext.unpack_cuda`` directly, skipping per-call Python validation.
    """
    kind, mode = _parse_backend(backend)
    if kind != "cuda":
        return None
    return _load_cuda_ext(), int(mode)


def _validate(
    cache: torch.Tensor,
    ids: torch.Tensor,
    packed: torch.Tensor,
    *,
    is_unpack: bool,
    check_ids: bool = True,
) -> tuple[int, int, int, int, int, int]:
    if not (
        isinstance(cache, torch.Tensor)
        and isinstance(ids, torch.Tensor)
        and isinstance(packed, torch.Tensor)
    ):
        raise TypeError("cache, ids and packed must be torch.Tensor")
    if cache.ndim != 6:
        raise ValueError(f"cache must have shape [2,L,N,B,H,D], got {tuple(cache.shape)}")
    if cache.shape[0] != 2:
        raise ValueError("cache dim 0 must be 2 (K/V)")
    _, num_layers, num_blocks, block_size, num_heads, head_dim = cache.shape
    if ids.ndim != 1:
        raise ValueError(f"ids must be 1-D, got shape {tuple(ids.shape)}")
    if ids.dtype != torch.int64:
        raise ValueError(f"ids must be int64, got {ids.dtype}")
    c = int(ids.numel())
    expected = (c, 2, num_layers, block_size, num_heads, head_dim)
    if tuple(packed.shape) != expected:
        raise ValueError(
            f"packed shape {tuple(packed.shape)} does not match expected {expected}"
        )
    if cache.dtype != packed.dtype:
        raise ValueError(f"dtype mismatch: cache={cache.dtype}, packed={packed.dtype}")
    if ids.device != cache.device or packed.device != cache.device:
        raise ValueError(
            f"device mismatch: cache={cache.device}, ids={ids.device}, "
            f"packed={packed.device}"
        )
    if not cache.is_contiguous():
        raise ValueError("cache must be contiguous")
    if not packed.is_contiguous():
        raise ValueError("packed must be contiguous")
    if not ids.is_contiguous():
        raise ValueError("ids must be contiguous")
    if check_ids and c > 0:
        ids_cpu = ids.detach().to("cpu")
        if bool((ids_cpu < 0).any()) or bool((ids_cpu >= num_blocks).any()):
            raise ValueError(f"ids out of range [0, {num_blocks})")
        if is_unpack and int(ids_cpu.unique().numel()) != c:
            raise ValueError("duplicate destination block ids are not allowed")
    return (c, num_layers, num_blocks, block_size, num_heads, head_dim)


def _parse_backend(backend: str) -> tuple[str, int | None]:
    if backend == "torch":
        return "torch", None
    if backend in ("cuda", "cuda_auto"):
        return "cuda", 0
    if backend in ("cuda_k0", "cuda_scalar"):
        return "cuda", 1
    if backend in ("cuda_k1", "cuda_vec"):
        return "cuda", 2
    if backend in ("cuda_k3", "cuda_split"):
        return "cuda", 3
    raise ValueError(
        f"unknown backend {backend!r}; expected 'torch', 'cuda', "
        f"'cuda_k0', 'cuda_k1' or 'cuda_k3'"
    )


def pack_into(
    cache: torch.Tensor,
    ids: torch.Tensor,
    packed: torch.Tensor,
    valid_last: int,
    *,
    backend: str = "torch",
    check_ids: bool = True,
) -> None:
    """Gather logical blocks from ``cache`` into ``packed``.

    ``valid_last`` is the number of valid tokens in the last block of this
    chunk (``1..B``; equal to B for full blocks).  Invalid tail positions of
    the last block are zeroed.
    """
    kind, mode = _parse_backend(backend)
    _, _, _, block_size, _, _ = _validate(
        cache, ids, packed, is_unpack=False, check_ids=check_ids
    )
    valid_last = int(valid_last)
    if not (0 <= valid_last <= block_size):
        raise ValueError(f"valid_last={valid_last} out of range [0, {block_size}]")
    if kind == "torch":
        reference.pack_into(cache, ids, packed, valid_last, backend="torch")
        return
    if not cache.is_cuda:
        raise ValueError("cuda backend requires CUDA tensors")
    if int(ids.numel()) == 0:
        return
    _load_cuda_ext().pack_cuda(cache, ids, packed, valid_last, int(mode))


def unpack_into(
    packed: torch.Tensor,
    ids: torch.Tensor,
    cache: torch.Tensor,
    *,
    backend: str = "torch",
    check_ids: bool = True,
) -> None:
    """Scatter ``packed`` logical blocks into distinct target pages in ``cache``."""
    kind, mode = _parse_backend(backend)
    _validate(cache, ids, packed, is_unpack=True, check_ids=check_ids)
    if kind == "torch":
        reference.unpack_into(packed, ids, cache, backend="torch")
        return
    if not cache.is_cuda:
        raise ValueError("cuda backend requires CUDA tensors")
    if int(ids.numel()) == 0:
        return
    _load_cuda_ext().unpack_cuda(packed, ids, cache, int(mode))


__all__ = ["pack_into", "unpack_into", "get_cuda_ext", "get_cuda_op"]
