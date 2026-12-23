"""CPU regression tests for logical-position -> physical KV slot mapping.

The PD decode engine preallocates enough blocks for prompt + max output; the
write slot must use the logical block containing the current token position,
never the last preallocated block in ``seq.block_table``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nanovllm.engine.sequence import slot_for_position


def test_slot_mapping_examples_from_review():
    block_table = [7, 2, 9, 15]
    block_size = 4
    cases = {
        4: 31,   # token index 3 -> block 7, offset 3
        5: 8,    # token index 4 -> block 2, offset 0
        8: 11,   # token index 7 -> block 2, offset 3
        9: 36,   # token index 8 -> block 9, offset 0
        12: 39,  # token index 11 -> block 9, offset 3
        13: 60,  # token index 12 -> block 15, offset 0
    }
    for num_tokens, expected in cases.items():
        assert slot_for_position(block_table, num_tokens - 1, block_size) == expected


def test_preallocated_tail_blocks_are_not_used_early():
    # D preallocates final blocks; e.g. 3072 prompt + 128 output -> 50 blocks,
    # but the first decode token at position 3072 belongs to logical block 48.
    block_table = list(range(50))
    assert slot_for_position(block_table, 3072, 64) == 48 * 64
    assert slot_for_position(block_table, 3073, 64) == 48 * 64 + 1
    assert slot_for_position(block_table, 3136, 64) == 49 * 64
    # The old buggy formula would have used block_table[-1] = 49 here.
    assert slot_for_position(block_table, 3072, 64) != block_table[-1] * 64


def test_partial_prompt_boundary_63_plus_generated_tokens():
    # prompt 63 + first token -> position 63; preallocated 2 blocks for 16 out
    block_table = [11, 22]
    assert slot_for_position(block_table, 63, 64) == 11 * 64 + 63
    assert slot_for_position(block_table, 64, 64) == 22 * 64 + 0
    assert slot_for_position(block_table, 78, 64) == 22 * 64 + 14


def test_invalid_position_raises():
    with pytest.raises(ValueError):
        slot_for_position([1, 2], -1, 4)
    with pytest.raises(ValueError):
        slot_for_position([1, 2], 8, 4)  # would need logical block 2
