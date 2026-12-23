"""PD 正确性冒烟：P/D 双进程输出与单进程参考逐 token 对比。"""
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
    prompt_list = pd.build_prompt_list(LENS, seed=0, unique_first=True)
    ref_data = json.load(open(REF))
    if isinstance(ref_data, dict) and "prompts" in ref_data:
        ref = {str(item["length"]): item["token_ids"]
               for item in ref_data["prompts"]}
        prompts = {L: item["prompt"]
                   for L, item in zip(LENS, ref_data["prompts"])}
        prompt_list = [prompts[L] for L in LENS]
    else:
        ref = ref_data
        prompts = pd.build_prompts(LENS)
        prompt_list = [prompts[L] for L in LENS]
    engine = PDEngine(
        model=DEFAULT_MODEL,
        block_size=64,
        p_blocks=96,
        d_blocks=96,
        p_batch_tokens=4096,
        p_num_seqs=8, d_num_seqs=8,
        transfer_port=14700,
        p_device=int(os.environ.get("P_DEVICE", "0")),
        d_device=int(os.environ.get("D_DEVICE", "0")),
        strict_greedy=True,
    )
    ok_all = True
    try:
        for length, prompt in zip(LENS, prompt_list):
            r = engine.generate(prompt, OUT_TOKENS)
            ok = r["tokens"] == ref[str(length)]
            ok_all &= ok
            print(
                f"len={length} match={ok} "
                f"ttft={r['ttft_ms']:.1f}ms service={r['service_ttft_ms']:.1f}ms "
                f"import={r['import_ms']:.1f}ms decode={r['decode_ms']:.1f}ms "
                f"blocks={r['n_blocks']} gather={r['gather_ms']} "
                f"itl={r['itl_ms'][:3]} first_gap={r['first_gap_ms']}"
            )
            if not ok:
                print("  pd  :", r["tokens"][:10])
                print("  ref :", ref[str(length)][:10])
    finally:
        engine.close()
    print("ALL MATCH" if ok_all else "MISMATCH")


if __name__ == "__main__":
    main()
