"""Project-local workaround for vLLM 0.34.0 NixlConnector.

When P's prompt length is a multiple of the KV block size, D's prompt
(prompt + first generated token) needs one extra trailing block that P never
computed. NixlBaseConnectorWorker._apply_prefix_caching asserts
len(decode_blocks) <= len(prefill_blocks) and crashes. The extra trailing
decode block is the token D computes locally; trim it before delegating to
the original implementation.

Loaded automatically via PYTHONPATH=cloud/nixl_patch (launch_pd.sh) so the
site-packages copy is untouched.
"""
import os

if os.environ.get("NIXL_TRIM_EXTRA_DECODE_BLOCKS", "1") == "1":
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
            NixlBaseConnectorWorker,
        )

        _orig = NixlBaseConnectorWorker._apply_prefix_caching

        def _patched_apply_prefix_caching(
            self,
            decode_block_ids,
            prefill_block_ids,
            decode_physical_per_logical,
            prefill_physical_per_logical,
        ):
            if not self._has_mamba:
                decode_block_ids = [list(g) for g in decode_block_ids]
                for i, pgroup in enumerate(prefill_block_ids):
                    if len(decode_block_ids[i]) > len(pgroup):
                        decode_block_ids[i] = decode_block_ids[i][: len(pgroup)]
            return _orig(
                self,
                decode_block_ids,
                prefill_block_ids,
                decode_physical_per_logical,
                prefill_physical_per_logical,
            )

        NixlBaseConnectorWorker._apply_prefix_caching = (
            _patched_apply_prefix_caching
        )
    except Exception as exc:  # pragma: no cover - sitecustomize must not break startup
        import sys

        print(f"[nixl_patch] skipped: {exc}", file=sys.stderr)
