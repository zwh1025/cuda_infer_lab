"""nano-vllm 单进程冒烟：FlashInfer attention + Qwen3-0.6B。"""
import os

from nanovllm import LLM, SamplingParams

MODEL = "$HOME/models/Qwen3-0.6B"


def main():
    llm = LLM(
        MODEL,
        enforce_eager=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.55,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        max_num_seqs=32,
    )
    sp = SamplingParams(temperature=1e-8, max_tokens=16, ignore_eos=True)
    prompts = [
        "The capital of France is",
        "Qwen3 is a language model that",
    ]
    for out in llm.generate(prompts, sp, use_tqdm=False):
        print(out["token_ids"])
    llm.exit()


if __name__ == "__main__":
    main()
