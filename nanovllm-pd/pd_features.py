"""PD 特性验证：chunked prefill + P 侧 prefix cache。"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for p in (ROOT / "vllm-lab", HERE, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pd_common as pd  # noqa: E402
from pd_engine import DEFAULT_MODEL, PDEngine  # noqa: E402

LENS = [128, 1000, 2048]
OUT_TOKENS = 16
REF = os.environ.get("REF_JSON", "/tmp/ref64.json")


def main():
    prompts = pd.build_prompts(LENS)
    ref = json.load(open(REF))
    if isinstance(ref, dict) and "prompts" in ref:
        ref = {str(i["length"]): i["token_ids"] for i in ref["prompts"]}
    engine = PDEngine(
        model=DEFAULT_MODEL,
        block_size=64,
        p_blocks=128,
        d_blocks=128,
        p_batch_tokens=512,   # 强制 chunked prefill
        p_num_seqs=8, d_num_seqs=8,
        transfer_port=14701,
        p_device=int(os.environ.get("P_DEVICE", "0")),
        d_device=int(os.environ.get("D_DEVICE", "0")),
        strict_greedy=True,
    )
    try:
        engine.generate(prompts[128], 4)
        print("== chunked prefill ==")
        for length in (1000, 2048):
            r = engine.generate(prompts[length], OUT_TOKENS)
            print(
                f"len={length} match={r['tokens'] == ref[str(length)]} "
                f"prefill_tokens={r['prefill_tokens']} cached={r['cached_tokens']} "
                f"ttft={r['ttft_ms']:.1f}ms import={r['import_ms']:.1f}ms "
                f"decode={r['decode_ms']:.1f}ms"
            )
        print("== P-side prefix cache (repeat same 2048 prompt) ==")
        for i in range(2):
            r = engine.generate(prompts[2048], OUT_TOKENS)
            print(
                f"run{i + 1} match={r['tokens'] == ref['2048']} "
                f"prefill_tokens={r['prefill_tokens']} cached={r['cached_tokens']} "
                f"ttft={r['ttft_ms']:.1f}ms import={r['import_ms']:.1f}ms"
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
