#!/usr/bin/env python3
"""W3：pinned memory + TCP loopback 的自研 KV 中转 connector。

角色：
- P（kv_producer）：注意力层算完后，把该层 KV gather 到 pinned host buffer，
  请求结束时发布到一个线程化 TCP server，按 request key 缓存（LRU 容量上限）。
- D（kv_consumer）：调度阶段向 P 查询 key 是否就绪；加载阶段通过 TCP 把各层 KV
  直接 recv 进 pinned buffer，再 H2D 注入 paged KV cache。

request key = sha256(block 对齐前缀的 token ids)。
两侧统一取「去掉 D 追加的首 token 后的 prompt」再按 block 对齐，修掉了官方
ExampleConnector 在 prompt 长度为 block 整数倍时命中/加载取整不一致的 bug。

加载方式：
    --kv-transfer-config '{
      "kv_connector": "PinnedTCPConnector",
      "kv_connector_module_path": "pinned_tcp_connector",
      "kv_role": "kv_producer",
      "kv_connector_extra_config": {
        "listen_host": "127.0.0.1", "listen_port": 14610,
        "max_cache_bytes": 2000000000
      }
    }'
D 侧把 listen_* 换成 peer_host / peer_port。
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import torch

import pinned_transfer as pt
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput

if False:  # 仅用于类型检查，避免运行时循环依赖
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


def _setup_logging() -> None:
    """vLLM 只为 `vllm.*` logger 配了 handler，自定义模块的 INFO 默认不可见。"""
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(levelname)s %(asctime)s [%(filename)s:%(lineno)d] %(message)s")
    )
    for name in ("pinned_tcp_connector", "pinned_transfer"):
        lg = logging.getLogger(name)
        if not lg.handlers:
            lg.addHandler(handler)
        lg.setLevel(logging.INFO)
        lg.propagate = False


_setup_logging()


@dataclass
class ReqMeta:
    key: str
    num_tokens: int
    slot_mapping: torch.Tensor
    is_store: bool
    req_id: str = ""
    # 整 block 传输用：按 prompt 顺序排列的 block id（valid 是 block 整数倍）
    block_ids: torch.Tensor | None = None


@dataclass
class PinnedTCPMetadata(KVConnectorMetadata):
    requests: list[ReqMeta] = field(default_factory=list)


def _prefix_len(num_tokens: int, block_size: int) -> int:
    """与官方示例一致：对齐到完整 block，且丢掉最后一个 token。"""
    return max(0, (num_tokens - 1) // block_size * block_size)


class PinnedTCPConnector(KVConnectorBase_V1):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self._block_size = vllm_config.cache_config.block_size
        self._is_producer = self._kv_transfer_config.is_kv_producer
        self._is_consumer = self._kv_transfer_config.is_kv_consumer

        extra = self._kv_transfer_config.kv_connector_extra_config or {}
        self._listen_host = extra.get("listen_host", "127.0.0.1")
        self._listen_port = int(extra.get("listen_port", 14610))
        self._peer_host = extra.get("peer_host", "127.0.0.1")
        self._peer_port = int(extra.get("peer_port", 14610))
        self._max_cache_bytes = int(extra.get("max_cache_bytes", 2_000_000_000))
        # 按整 block 传输（默认）；关闭后回退到逐 token gather/scatter
        self._block_transfer = bool(extra.get("block_transfer", True))
        self._debug_layers = bool(extra.get("debug_layers", False))
        self._probe_bw = bool(extra.get("probe_bw", False))

        # 调度器侧（D）的命中缓存与待加载请求
        self._requests_need_load: dict[str, "Request"] = {}
        self._have_cache: OrderedDict[str, int | None] = OrderedDict()

        # worker 侧状态
        self._server: pt.KVTransferServer | None = None
        self._client: pt.KVTransferClient | None = None
        self._pending: dict[str, dict[str, Any]] = {}
        self._loaded: set[str] = set()
        # D 侧跨请求复用的 pinned 接收缓冲池：(idx, shape, dtype) -> tensor
        self._rx_pool: dict[tuple, torch.Tensor] = {}
        # P 侧跨请求复用的 pinned 发送缓冲池：(shape, dtype) -> [tensor]
        self._tx_pool: dict[tuple, list[torch.Tensor]] = {}
        self._tx_lock = threading.Lock()
        self._copy_stream: torch.cuda.Stream | None = None

        if role == KVConnectorRole.WORKER:
            if self._is_producer:
                self._server = pt.KVTransferServer(
                    host=self._listen_host,
                    port=self._listen_port,
                    max_cache_bytes=self._max_cache_bytes,
                    on_release=self._release_tx_buffers,
                )
                self._server.start()
                logger.info(
                    "PTC: producer listening on %s:%d (cache=%d bytes)",
                    self._listen_host,
                    self._listen_port,
                    self._max_cache_bytes,
                )
            if self._is_consumer:
                self._client = pt.KVTransferClient(
                    host=self._peer_host, port=self._peer_port
                )
                logger.info("PTC: consumer peer %s:%d", self._peer_host, self._peer_port)
            if self._is_producer and self._probe_bw:
                self._run_bw_probe()
        else:
            # Scheduler 侧：D 需要向 P 查询命中
            if self._is_consumer:
                self._client = pt.KVTransferClient(
                    host=self._peer_host, port=self._peer_port
                )

    def _run_bw_probe(self) -> None:
        """在 vLLM 进程内测 GPU->pinned D2H 带宽（排查用）。"""
        shape = (63, 8, 64, 256)
        nbytes = 63 * 8 * 64 * 256 * 2
        src = torch.empty(shape, dtype=torch.float16, device="cuda")
        dst = torch.empty(shape, dtype=torch.float16, pin_memory=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(28):
            dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        logger.info(
            "PTC bw_probe gpu2pinned=%.2f GB/s (%.1f ms, 28 x %.1f MiB, pinned=%s)",
            nbytes * 28 / dt / 1e9,
            dt * 1000,
            nbytes / 2**20,
            dst.is_pinned(),
        )

    # ==============================
    # 调度器侧
    # ==============================
    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if not self._is_consumer:
            return 0, False
        prompt = request.prompt_token_ids or []
        if not prompt:
            return 0, False
        # D 的 prompt = P 的 prompt + 首 token；去掉末位后与 P 对齐
        pruned = prompt[:-1]
        valid = _prefix_len(len(pruned), self._block_size)
        if valid == 0:
            return 0, False
        key = pt.request_key(pruned, valid)
        available = self._have(key)
        if available != valid:
            logger.info(
                "PTC miss key=%s valid=%d available=%s", key[:16], valid, available
            )
            return 0, False
        ext = valid - num_computed_tokens
        if ext <= 0:
            return 0, False
        logger.info("PTC hit key=%s tokens=%d", key[:16], ext)
        return ext, False

    def _have(self, key: str) -> int | None:
        if key in self._have_cache:
            self._have_cache.move_to_end(key)
            return self._have_cache[key]
        value = self._client.have(key) if self._client is not None else None
        self._have_cache[key] = value
        while len(self._have_cache) > 256:
            self._have_cache.popitem(last=False)
        return value

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        if num_external_tokens > 0:
            self._requests_need_load[request.request_id] = request

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        meta = PinnedTCPMetadata()

        if self._is_producer:
            for new_req in scheduler_output.scheduled_new_reqs:
                token_ids = new_req.prompt_token_ids or []
                if not token_ids:
                    continue
                block_ids = new_req.block_ids[0]
                valid = _prefix_len(len(token_ids), self._block_size)
                # 若本次只分配了部分 block（chunked prefill），只能保存已分配部分；
                # key 用实际保存长度，D 侧会因 key 不匹配而安全回退为本地重算。
                valid = min(valid, len(block_ids) * self._block_size)
                if valid == 0:
                    continue
                key = pt.request_key(token_ids, valid)
                meta.requests.append(
                    ReqMeta(
                        key=key,
                        num_tokens=valid,
                        slot_mapping=self._make_slot_mapping(block_ids, valid),
                        is_store=True,
                        block_ids=self._make_block_ids(block_ids, valid),
                    )
                )

        if self._is_consumer:
            total = 0
            for new_req in scheduler_output.scheduled_new_reqs:
                if new_req.req_id not in self._requests_need_load:
                    continue
                prompt = new_req.prompt_token_ids or []
                pruned = prompt[:-1]
                valid = _prefix_len(len(pruned), self._block_size)
                if valid == 0:
                    continue
                key = pt.request_key(pruned, valid)
                block_ids = new_req.block_ids[0]
                meta.requests.append(
                    ReqMeta(
                        key=key,
                        num_tokens=valid,
                        slot_mapping=self._make_slot_mapping(block_ids, valid),
                        is_store=False,
                        req_id=new_req.req_id,
                        block_ids=self._make_block_ids(block_ids, valid),
                    )
                )
                total += 1
            self._requests_need_load.clear()
            if total:
                logger.info("PTC load_meta requests=%d", total)

        return meta

    def _make_slot_mapping(self, block_ids: list[int], valid: int) -> torch.Tensor:
        block_ids_tensor = torch.tensor(block_ids, dtype=torch.long)
        block_offsets = torch.arange(0, self._block_size, dtype=torch.long)
        slots = (
            block_offsets.reshape(1, -1)
            + block_ids_tensor.reshape(-1, 1) * self._block_size
        ).flatten()
        return slots[:valid]

    def _make_block_ids(
        self, block_ids: list[int], valid: int
    ) -> torch.Tensor | None:
        if not self._block_transfer or valid % self._block_size != 0:
            return None
        num_blocks = valid // self._block_size
        if num_blocks > len(block_ids):
            return None
        return torch.tensor(block_ids[:num_blocks], dtype=torch.long)

    # ==============================
    # Worker：P 保存
    # ==============================
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        if not self._is_producer:
            return
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, PinnedTCPMetadata):
            return

        for req in metadata.requests:
            if not req.is_store:
                continue
            t_layer = time.perf_counter()
            if req.block_ids is not None:
                src = self._extract_kv_blocks(kv_layer, req.block_ids)
            else:
                src = self._extract_kv(kv_layer, req.slot_mapping, attn_metadata)
            t_extract = time.perf_counter()
            entry = self._pending.setdefault(
                req.key,
                {
                    "num_tokens": req.num_tokens,
                    "layers": [],
                    "t_first": time.perf_counter(),
                    "t_last": time.perf_counter(),
                    "enqueue_ms": 0.0,
                    "extract_ms": 0.0,
                    "acquire_ms": 0.0,
                    "copy_ms": 0.0,
                    "pinned_ok": None,
                },
            )
            with gpu_sync_allowed():
                pinned = self._acquire_tx_buffer(src.shape, src.dtype)
                t_acquire = time.perf_counter()
                # 用独立 stream 做 D2H，避免拷贝排在 forward 计算流后面被整体拖到末尾
                if self._copy_stream is None:
                    self._copy_stream = torch.cuda.Stream()
                current = torch.cuda.current_stream()
                self._copy_stream.wait_stream(current)
                with torch.cuda.stream(self._copy_stream):
                    pinned.copy_(src, non_blocking=True)
                # 告知分配器 src 在 copy stream 上仍在使用，避免提前复用
                src.record_stream(self._copy_stream)
                t_copy = time.perf_counter()
            if entry["pinned_ok"] is None:
                entry["pinned_ok"] = bool(pinned.is_pinned())
            entry["extract_ms"] += (t_extract - t_layer) * 1000
            entry["acquire_ms"] += (t_acquire - t_extract) * 1000
            entry["copy_ms"] += (t_copy - t_acquire) * 1000
            entry["enqueue_ms"] += (time.perf_counter() - t_layer) * 1000
            entry["t_last"] = time.perf_counter()
            if self._debug_layers:
                logger.info(
                    "PTC layer %s t=%.2fms extract=%.3f copy=%.3f",
                    layer_name,
                    (entry["t_last"] - entry["t_first"]) * 1000,
                    (t_extract - t_layer) * 1000,
                    (t_copy - t_acquire) * 1000,
                )
            entry["layers"].append((layer_name, pinned))

    def _acquire_tx_buffer(self, shape, dtype: torch.dtype) -> torch.Tensor:
        key = (tuple(shape), dtype)
        with self._tx_lock:
            pool = self._tx_pool.get(key)
            if pool:
                return pool.pop()
        return torch.empty(shape, dtype=dtype, pin_memory=True)

    def _release_tx_buffers(self, key: str, layers) -> None:
        with self._tx_lock:
            for _, tensor in layers:
                self._tx_pool.setdefault(
                    (tuple(tensor.shape), tensor.dtype), []
                ).append(tensor)

    def _extract_kv_blocks(
        self, kv_layer: torch.Tensor, block_ids: torch.Tensor
    ) -> torch.Tensor:
        """整 block 搬运：kv_layer 布局为 [B, H, N, C]，按 block id 取连续块。"""
        with gpu_sync_allowed():
            idx = block_ids.to(kv_layer.device, non_blocking=True)
        return kv_layer[idx]

    def _extract_kv(
        self,
        kv_layer: torch.Tensor,
        slot_mapping: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        with gpu_sync_allowed():
            slot_mapping = slot_mapping.to(kv_layer.device, non_blocking=True)
        if isinstance(attn_metadata, MLACommonMetadata):
            return kv_layer.reshape(-1, kv_layer.shape[-1])[slot_mapping, ...]
        block_idxs = slot_mapping // self._block_size
        offsets = slot_mapping % self._block_size
        return kv_layer[block_idxs, :, offsets]

    def wait_for_save(self) -> None:
        if not self._is_producer or not self._pending:
            return
        with gpu_sync_allowed():
            if self._copy_stream is not None:
                torch.cuda.current_stream().wait_stream(self._copy_stream)
            torch.cuda.current_stream().synchronize()

        for key, entry in self._pending.items():
            layers = entry["layers"]
            nbytes = sum(
                int(t.numel() * t.element_size()) for _, t in layers
            )
            if self._server is not None:
                self._server.publish(
                    key, entry["num_tokens"], layers
                )
            t_after = time.perf_counter()
            # span 含整个 prefill forward（save 从第一层开始，到 forward 结束）；
            # tail 是最后一层保存后、真正暴露在关键路径上的同步等待。
            span_ms = (t_after - entry["t_first"]) * 1000
            tail_ms = (t_after - entry["t_last"]) * 1000
            logger.info(
                "PTC save key=%s tokens=%d layers=%d bytes=%d "
                "span_ms=%.2f tail_ms=%.2f enqueue_ms=%.2f "
                "extract_ms=%.2f acquire_ms=%.2f copy_ms=%.2f pinned=%s",
                key[:16],
                entry["num_tokens"],
                len(layers),
                nbytes,
                span_ms,
                tail_ms,
                entry["enqueue_ms"],
                entry["extract_ms"],
                entry["acquire_ms"],
                entry["copy_ms"],
                entry["pinned_ok"],
            )
        self._pending.clear()

    # ==============================
    # Worker：D 加载
    # ==============================
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        if not self._is_consumer:
            return
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, PinnedTCPMetadata):
            return
        attn_metadata = forward_context.attn_metadata
        # 注入本身只需要 layer.kv_cache 与 slot_mapping；attn_metadata 仅用于
        # 区分 MLA 布局。pre_forward 阶段它经常还是 None（模型 forward 前），
        # 不能因此跳过加载，否则请求会把未注入的 KV 当成已计算。
        if attn_metadata is None:
            logger.info("PTC start_load_kv without attn_metadata; assuming non-MLA")

        for req in metadata.requests:
            if req.is_store or req.req_id in self._loaded:
                continue

            t0 = time.perf_counter()
            got = (
                self._client.get(req.key, buffer_provider=self._rx_buffer)
                if self._client is not None
                else None
            )
            recv_ms = (time.perf_counter() - t0) * 1000
            if got is None:
                logger.error("PTC load miss key=%s", req.key[:16])
                self._loaded.add(req.req_id)
                continue
            num_tokens, layers = got
            nbytes = sum(int(t.numel() * t.element_size()) for _, t in layers)

            t0 = time.perf_counter()
            with gpu_sync_allowed():
                for layer_name, src_cpu in layers:
                    layer = forward_context.no_compile_layers.get(layer_name)
                    if layer is None:
                        continue
                    kv_cache = getattr(layer, "kv_cache", None)
                    if kv_cache is None:
                        continue
                    layer_attn = (
                        attn_metadata.get(layer_name)
                        if isinstance(attn_metadata, dict)
                        else attn_metadata
                    )
                    if req.block_ids is not None:
                        self._inject_kv_blocks(kv_cache, src_cpu, req.block_ids)
                    else:
                        self._inject_kv(
                            kv_cache, src_cpu, req.slot_mapping, layer_attn
                        )
                torch.cuda.current_stream().synchronize()
            inject_ms = (time.perf_counter() - t0) * 1000
            self._loaded.add(req.req_id)
            # 通知 P 回收 pinned 发送缓冲，形成跨请求复用
            if self._client is not None:
                self._client.drop(req.key)
            logger.info(
                "PTC load key=%s tokens=%d layers=%d bytes=%d recv_ms=%.2f inject_ms=%.2f",
                req.key[:16],
                num_tokens,
                len(layers),
                nbytes,
                recv_ms,
                inject_ms,
            )

    def _rx_buffer(self, idx: int, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
        key = (idx, shape, dtype)
        tensor = self._rx_pool.get(key)
        if tensor is None:
            tensor = torch.empty(shape, dtype=dtype, pin_memory=True)
            self._rx_pool[key] = tensor
        return tensor

    def _inject_kv_blocks(
        self,
        dst_kv_cache_layer: torch.Tensor,
        src_cpu: torch.Tensor,
        block_ids: torch.Tensor,
    ) -> None:
        idx = block_ids.to(dst_kv_cache_layer.device, non_blocking=True)
        src = src_cpu.to(dst_kv_cache_layer.device, non_blocking=True)
        dst_kv_cache_layer[idx] = src

    def _inject_kv(
        self,
        dst_kv_cache_layer: torch.Tensor,
        src_cpu: torch.Tensor,
        slot_mapping: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> None:
        slot_mapping = slot_mapping.to(
            dst_kv_cache_layer.device, non_blocking=True
        )
        src = src_cpu.to(dst_kv_cache_layer.device, non_blocking=True)
        if isinstance(attn_metadata, MLACommonMetadata):
            dst = dst_kv_cache_layer.reshape(
                -1, dst_kv_cache_layer.shape[-1]
            )
            dst[slot_mapping, ...] = src
        else:
            block_idxs = slot_mapping // self._block_size
            offsets = slot_mapping % self._block_size
            dst_kv_cache_layer[block_idxs, :, offsets] = src

    def wait_for_layer_load(self, layer_name: str) -> None:
        return
