#!/usr/bin/env python3
"""CPU-only reproduction of two vLLM 0.34 ExampleConnector issues.

No GPU / model load is needed: it calls the connector's ReqMeta / alignment
helpers directly. Run with the project venv:

    $HOME/cuda-infer-lab/.venv/bin/python \
        vllm-lab/repro_connector_bugs.py

Expected output on vLLM 0.34.0:

    bug1: P_len=128 D_len=129 lookup=64 load=128 P_store=64
    bug2: prompt=4095 valid=4032 slots=2048 mismatch=True

Bug 1: D's lookup uses align(len-1), load uses align(len); for a prompt that
is a multiple of the block size the two hashes differ -> FileNotFoundError.

Bug 2: with chunked prefill, only the first chunk's blocks are in block_ids,
but make_meta aligns the full prompt length; token_ids and slot_mapping have
different lengths -> shape mismatch on load.
"""

from __future__ import annotations

from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ReqMeta,
    align_to_block_size,
)

BLOCK = 64


def bug1() -> None:
    p_len, d_len = 128, 129  # P prompt is block-aligned; D appends one token
    lookup = align_to_block_size(d_len - 1, BLOCK)
    load = align_to_block_size(d_len, BLOCK)
    p_store = align_to_block_size(p_len, BLOCK)
    print(
        f"bug1: P_len={p_len} D_len={d_len} lookup={lookup} "
        f"load={load} P_store={p_store}"
    )
    assert lookup != load, "expected the two alignments to differ on 0.34.0"


def bug2() -> None:
    prompt_len = 4095
    # Only the first 2048-token chunk (32 blocks) was allocated when the
    # connector registered the store.
    block_ids = list(range(32))
    meta = ReqMeta.make_meta(list(range(prompt_len)), block_ids, BLOCK, True, [])
    print(
        f"bug2: prompt={prompt_len} valid={len(meta.token_ids)} "
        f"slots={len(meta.slot_mapping)} mismatch={len(meta.token_ids) != len(meta.slot_mapping)}"
    )
    assert len(meta.token_ids) != len(meta.slot_mapping), (
        "expected token_ids and slot_mapping to have different lengths"
    )


if __name__ == "__main__":
    bug1()
    bug2()
