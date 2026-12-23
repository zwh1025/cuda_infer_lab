"""单进程 nano-vllm 严格 greedy 参考生成。

用法：
    python ref_gen.py --model "$MODEL_PATH" --lengths 63,64,65,128,1000,2048,3072 \
        --output-len 16 --strict-greedy --out /tmp/ref.json
"""
import argparse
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
from nanovllm import LLM, SamplingParams  # noqa: E402

DEFAULT_MODEL = os.environ.get(
    "MODEL_PATH", str(Path.home() / "models" / "Qwen3-0.6B")
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-tokens", type=int, default=4096)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--lengths", default="63,64,65,128,1000,2048,3072")
    parser.add_argument("--output-len", type=int, default=16)
    parser.add_argument("--strict-greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompts-json", default=None,
                        help="JSON list of {id, prompt:[token_ids]} to override lengths")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    if args.prompts_json:
        items = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
        prompt_list = [list(item["prompt"]) for item in items]
        ids = [str(item.get("id", i)) for i, item in enumerate(items)]
    else:
        items = None
        ids = [str(L) for L in lengths]
        prompt_list = pd.build_prompt_list(
            lengths, seed=args.seed, unique_first=True
        )
    llm = LLM(
        args.model,
        enforce_eager=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.55,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.batch_tokens,
        max_num_seqs=8,
        kvcache_block_size=args.block_size,
        strict_greedy=args.strict_greedy,
    )
    sp = SamplingParams(
        temperature=1e-8, max_tokens=args.output_len, ignore_eos=True
    )
    outputs = llm.generate(prompt_list, sp, use_tqdm=False)
    if items is not None:
        result_prompts = [
            {
                "id": iid,
                "length": len(prompt),
                "prompt": prompt,
                "token_ids": out["token_ids"],
            }
            for iid, prompt, out in zip(ids, prompt_list, outputs)
        ]
    else:
        result_prompts = [
            {
                "id": str(len(prompt)),
                "length": len(prompt),
                "prompt": prompt,
                "token_ids": out["token_ids"],
            }
            for prompt, out in zip(prompt_list, outputs)
        ]
    result = {
        "model": args.model,
        "strict_greedy": bool(args.strict_greedy),
        "block_size": args.block_size,
        "output_len": args.output_len,
        "seed": args.seed,
        "prompts": result_prompts,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        **{p["id"]: p["token_ids"][:5] for p in result["prompts"]},
    }))
    del llm


if __name__ == "__main__":
    main()
