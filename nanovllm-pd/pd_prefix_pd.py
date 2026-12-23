"""W5 decode-side prefix reuse：重复同一 prompt，观察 D 复用已导入的 KV 块。"""
import json
import sys

sys.path.insert(0, "$HOME/cuda-infer-lab/vllm-lab")
import pd_common as pd

from pd_engine import PDEngine

LENS = [128, 1000, 2048]
OUT_TOKENS = 8
REF = "/tmp/ref64.json"


def main():
    prompts = pd.build_prompts(LENS)
    ref = json.load(open(REF))
    engine = PDEngine(
        block_size=64, p_blocks=128, d_blocks=128,
        p_batch_tokens=2048, p_num_seqs=4, d_num_seqs=4,
        transfer_port=14760, reuse_prefix=True,
    )
    try:
        engine.generate(prompts[128], 4)  # warmup
        for i in range(4):
            r = engine.generate(prompts[1000], OUT_TOKENS)
            ref_tokens = ref["1000"][:OUT_TOKENS]
            print(
                f"run{i + 1} match={r['tokens'] == ref_tokens} "
                f"n_blocks={r['n_blocks']} reuse={r['reuse_blocks']} "
                f"pulled={r['pulled_blocks']} import={r['import_ms']:.1f}ms "
                f"ttft={r['ttft_ms']:.1f}ms decode={r['decode_ms']:.1f}ms"
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
