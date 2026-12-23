from vllm import LLM, SamplingParams


def main():
    # 加载vllm模型

    input("阶段1：模型尚未加载，观察显存，回车继续")

    llm = LLM(
        model="$HOME/models/Qwen3-0.6B",      # 模型路径
        dtype="float16",                             # 模型数据类型
        max_model_len=4096,                          # 模型最大长度
        gpu_memory_utilization=0.60,                 # GPU内存利用率
        enforce_eager=True,                          # 强制使用Eager模式
    )

    input("阶段2：推理引擎初始化完成，观察显存，回车继续")
    # temperature=0.0 表示贪心采样，输出稳定，适合冒烟测试
    params = SamplingParams(temperature=0.0, max_tokens=64)
    outs = llm.generate(["解释什么是KV Cache"], params)
    print(outs[0].outputs[0].text)

    input("阶段3：推理完成，观察显存，回车退出")

if __name__ == "__main__":
    main()
