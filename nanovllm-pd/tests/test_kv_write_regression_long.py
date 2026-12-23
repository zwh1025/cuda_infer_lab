"""GPU regression test for long-output / cross-block KV correctness.

Requires two CUDA GPUs and the local Qwen3-0.6B weights.  Covers the
preallocated-block bug case: prompt + output crosses a block boundary while
D has already reserved extra tail blocks.  Each case uses a unique first token
so P prefix-cache hits do not confound the comparison.
"""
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
import pd_common as pd  # noqa: E402

CASES = [
    (63, [2, 16, 65]),
    (64, [65, 128]),
    (65, [64, 65]),
    (127, [2, 64]),
    (128, [65]),
    (129, [64]),
    (3072, [64, 65, 128]),
]
MAX_OUT = 128


def _case_prompts():
    out = {}
    idx = 0
    for length, out_lens in CASES:
        base = pd.build_prompt_list([length], seed=0, unique_first=True)[0]
        for out_len in out_lens:
            prompt = list(base)
            # unique first token per case -> no P prefix-cache hit
            prompt[0] = 50000 + idx
            out[(length, out_len)] = prompt
            idx += 1
    return out


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    prompts = _case_prompts()
    tmp = tmp_path_factory.mktemp("longref")
    prompts_file = tmp / "prompts.json"
    prompts_file.write_text(json.dumps(
        [{"id": f"{L}-{out}", "prompt": p} for (L, out), p in prompts.items()]
    ), encoding="utf-8")
    out = tmp / "ref.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(HERE), str(ROOT / "vllm-lab"), env.get("PYTHONPATH", "")]
    )
    cmd = [
        sys.executable, str(HERE / "ref_gen.py"),
        "--prompts-json", str(prompts_file),
        "--output-len", str(MAX_OUT), "--strict-greedy",
        "--out", str(out),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, f"ref_gen failed:\n{proc.stdout}\n{proc.stderr}"
    data = json.loads(out.read_text(encoding="utf-8"))
    return {item["id"]: item for item in data["prompts"]}, prompts


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    event_log = tmp_path_factory.mktemp("longtokens") / "events.jsonl"
    eng = PDEngine(
        p_device=0, d_device=1, strict_greedy=True,
        p_blocks=128, d_blocks=128, p_batch_tokens=4096,
        max_model_len=4096, transfer_port=14913,
        event_log=str(event_log),
    )
    try:
        eng.generate([9000 + i for i in range(128)], 2)
        yield eng
    finally:
        eng.close()


def test_long_output_cross_block_greedy(reference, engine):
    ref_by_id, prompts = reference
    for length, output_lens in CASES:
        for out_len in output_lens:
            key = f"{length}-{out_len}"
            prompt = prompts[(length, out_len)]
            ref_tokens = ref_by_id[key]["token_ids"]
            r = engine.generate(prompt, out_len)
            expected = ref_tokens[:out_len]
            assert r["error"] is None, (length, out_len, r["error"])
            assert r["tokens"] == expected, (
                length, out_len,
                "first_diff=",
                next((i for i, (a, b) in enumerate(zip(r["tokens"], expected))
                      if a != b), min(len(r["tokens"]), len(expected))),
                r["tokens"][:12], expected[:12],
            )
            assert len(r["itl_ms"]) == out_len - 1
            assert len(r["token_times_ns"]) == out_len
