"""Task 2: strict-greedy token correctness against the single-process reference."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires two visible CUDA GPUs for dual-worker tests",
)

from pd_engine import PDEngine  # noqa: E402

LENGTHS = [63, 64, 65, 128, 1000, 2048, 3072]
OUTPUT_LENS = [1, 2, 16]


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    out = tmp_path_factory.mktemp("ref") / "ref.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(HERE), str(ROOT / "vllm-lab"), env.get("PYTHONPATH", "")]
    )
    cmd = [
        sys.executable, str(HERE / "ref_gen.py"),
        "--lengths", ",".join(str(x) for x in LENGTHS),
        "--output-len", str(max(OUTPUT_LENS)),
        "--strict-greedy", "--out", str(out),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"ref_gen failed:\n{proc.stdout}\n{proc.stderr}"
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    event_log = tmp_path_factory.mktemp("tokens") / "events.jsonl"
    eng = PDEngine(
        p_device=0, d_device=1, strict_greedy=True,
        p_blocks=128, d_blocks=128, p_batch_tokens=4096,
        max_model_len=4096, transfer_port=14911,
        event_log=str(event_log),
    )
    try:
        # 预热 paged prefill + decode 路径，避免把首次 JIT 计入测试时间。
        eng.generate([8000 + i for i in range(128)], 2)
        yield eng
    finally:
        eng.close()


def test_greedy_lengths(reference, engine):
    items = reference["prompts"]
    assert [item["length"] for item in items] == LENGTHS
    for item in items:
        length = item["length"]
        prompt = item["prompt"]
        ref_tokens = item["token_ids"]
        for out_len in OUTPUT_LENS:
            r = engine.generate(prompt, out_len)
            expected = ref_tokens[:out_len]
            assert r["error"] is None, (length, out_len, r["error"])
            assert r["tokens"] == expected, (
                length, out_len, r["tokens"][:8], expected[:8],
            )
            assert len(r["itl_ms"]) == len(r["tokens"]) - 1
            assert len(r["token_times_ns"]) == len(r["tokens"])
            assert len(r["steady_itl_ms"]) == max(0, len(r["tokens"]) - 2)
            if out_len > 1:
                assert r["first_gap_ms"] is not None
