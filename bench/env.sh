#!/bin/bash
# 使用前先执行：source bench/env.sh
#
# 背景：系统 CUDA toolkit（/usr/local/cuda）缺少 curand 等头文件，
# FlashInfer 的采样算子 JIT 编译会报 "curand.h: No such file or directory"。
# ~/cuda-shim 用 venv 内 nvidia/cu13/include 的头文件补齐了系统头文件。
#
# 若 shim 不存在，按 docs/TUTORIAL-01-W1-env-and-baseline.md 的 §6 重新生成。
export CUDA_HOME=$HOME/cuda-shim
