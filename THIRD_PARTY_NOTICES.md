# Third-party notices / attribution

This repository is a research/engineering prototype that builds on or interfaces with third-party open-source software:

- **nano-vLLM** (`nanovllm-pd/nanovllm/` and `nanovllm-pd/LICENSE`)
  - MIT License, Copyright (c) 2025 Xingkai Yu.
  - The original license text is retained at `nanovllm-pd/LICENSE`.
- **vLLM** (`vllm-lab/pinned_tcp_connector.py`, `cloud/cloud` scripts and docs)
  - vLLM is an external dependency (Apache-2.0); this repository does not vendor vLLM source.
  - The local `cloud/nixl_patch/sitecustomize.py` is a project-local workaround for a vLLM/NIXL block-boundary issue and is not an upstream patch or merged contribution.
- **FlashInfer / PyTorch / NIXL / Transformers / CUDA / NCCL**
  - External dependencies used by the experiment scripts; see `requirements.txt` and each tool's own license.
- **Qwen models**
  - Qwen3-0.6B and Qwen2.5-7B-Instruct are external model weights; weights are not included in this repository. Users are responsible for complying with their model licenses.

The repository author's own contributions include the PD transfer protocol/scheduler, chunk policies, CUDA KV pack/unpack operators, self-authored PinnedTCPConnector, benchmark/analysis tooling, and experiment runbooks. A root-level license for the author's contributions has not yet been selected; choose and add one before public redistribution.
