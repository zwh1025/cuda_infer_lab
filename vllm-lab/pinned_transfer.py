#!/usr/bin/env python3
"""W3 共用：pinned memory + TCP loopback 的 KV 传输原语。

设计：
- P 侧把 KV 从 GPU 拷到 pinned host buffer，按 request key 缓存在进程内；
- 起一个线程化 TCP server，按 key 提供 have / get；
- D 侧通过 TCP 拉取，直接 recv 到自己的 pinned buffer，再 H2D 注入。

消息格式：4 字节大端长度 + UTF-8 JSON header；tensor payload 为原始字节。
"""

from __future__ import annotations

import hashlib
import json
import logging
import socket
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

logger = logging.getLogger("pinned_transfer")

DTYPE_NAMES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.int8: "int8",
    torch.uint8: "uint8",
}


def dtype_to_str(dtype: torch.dtype) -> str:
    if dtype not in DTYPE_NAMES:
        raise ValueError(f"unsupported dtype for transfer: {dtype}")
    return DTYPE_NAMES[dtype]


def dtype_from_str(name: str) -> torch.dtype:
    return getattr(torch, name)


def request_key(token_ids: list[int], valid: int) -> str:
    """与官方示例同样的语义：对 block 对齐后的前缀 token 做哈希。"""
    arr = np.asarray(token_ids[:valid], dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _send_json(sock: socket.socket, obj: dict[str, Any]) -> None:
    data = json.dumps(obj, separators=(",", ":")).encode()
    sock.sendall(struct.pack(">I", len(data)))
    sock.sendall(data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed connection")
        got += k
    return bytes(buf)


def _recv_json(sock: socket.socket) -> dict[str, Any]:
    (n,) = struct.unpack(">I", _recv_exact(sock, 4))
    return json.loads(_recv_exact(sock, n))


def _u8_view(tensor: torch.Tensor) -> np.ndarray:
    """CPU 连续 tensor 的 uint8 零拷贝视图（兼容 bfloat16）。"""
    if tensor.device.type != "cpu":
        raise ValueError("expected a CPU tensor")
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor.view(torch.uint8).reshape(-1).numpy()


def send_tensor(sock: socket.socket, tensor: torch.Tensor) -> int:
    """发送 CPU（建议 pinned）连续 tensor 的原始字节，零拷贝。

    对于外层 slice 得到的非连续 [2, C, ...] 视图，按第 0 维逐块发送；
    每块连续时不会产生额外 contiguous 拷贝，逻辑字节序与连续张量一致。
    """
    if tensor.device.type != "cpu":
        tensor = tensor.detach().cpu()
    if tensor.is_contiguous():
        arr = _u8_view(tensor)
        sock.sendall(memoryview(arr))
        return int(arr.nbytes)
    total = 0
    for i in range(tensor.shape[0]):
        sub = tensor[i]
        if not sub.is_contiguous():
            sub = sub.contiguous()
        arr = _u8_view(sub)
        sock.sendall(memoryview(arr))
        total += int(arr.nbytes)
    return total


def recv_tensor(sock: socket.socket, tensor: torch.Tensor) -> int:
    """把字节直接收进已分配的 CPU（pinned）tensor。"""
    arr = _u8_view(tensor)
    view = memoryview(arr)
    total = int(arr.nbytes)
    got = 0
    while got < total:
        k = sock.recv_into(view[got:], total - got)
        if k == 0:
            raise ConnectionError("peer closed connection")
        got += k
    return total


@dataclass
class Entry:
    num_tokens: int
    layers: list[tuple[str, torch.Tensor]]
    nbytes: int


class KVTransferServer:
    """P 侧：持有 pinned KV，按 key 提供给 D 拉取（LRU 容量上限）。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 14610,
        max_cache_bytes: int = 2_000_000_000,
        on_release=None,
        read_timeout_s: float | None = None,
    ):
        self.host = host
        self.port = port
        self.max_cache_bytes = max_cache_bytes
        self._on_release = on_release
        self.read_timeout_s = read_timeout_s
        self._cache: OrderedDict[str, Entry] = OrderedDict()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._bytes = 0
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(16)
        self._sock.settimeout(0.5)
        self._thread: threading.Thread | None = None

    # ---- lifecycle ----
    def start(self) -> None:
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        logger.info("KVTransferServer listening on %s:%d", self.host, self.port)

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass

    # ---- cache ----
    def _release_entry(self, key: str, entry: Entry) -> None:
        if self._on_release is not None:
            self._on_release(key, entry.layers)

    def publish(self, key: str, num_tokens: int, layers: list[tuple[str, torch.Tensor]]) -> int:
        nbytes = sum(int(t.numel() * t.element_size()) for _, t in layers)
        with self._lock:
            old = self._cache.pop(key, None)
            if old is not None:
                self._bytes -= old.nbytes
                self._release_entry(key, old)
            while self._cache and self._bytes + nbytes > self.max_cache_bytes:
                evicted_key, evicted = self._cache.popitem(last=False)
                self._bytes -= evicted.nbytes
                self._release_entry(evicted_key, evicted)
            self._cache[key] = Entry(num_tokens=num_tokens, layers=layers, nbytes=nbytes)
            self._bytes += nbytes
        logger.info(
            "KVTransferServer publish key=%s tokens=%d layers=%d bytes=%d cache=%d",
            key[:16], num_tokens, len(layers), nbytes, self._bytes,
        )
        return nbytes

    def drop(self, key: str) -> None:
        with self._lock:
            entry = self._cache.pop(key, None)
            if entry is not None:
                self._bytes -= entry.nbytes
                self._release_entry(key, entry)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"entries": len(self._cache), "bytes": self._bytes}

    # ---- serving ----
    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            try:
                if self.read_timeout_s is not None:
                    conn.settimeout(self.read_timeout_s)
                req = _recv_json(conn)
                key = req["key"]
                op = req.get("op")
                with self._lock:
                    entry = self._cache.get(key)
                    if entry is not None:
                        self._cache.move_to_end(key)
                logger.info(
                    "KVTransferServer op=%s key=%s found=%s",
                    op, key[:16], entry is not None,
                )
                if op == "have":
                    _send_json(
                        conn,
                        {"ok": entry is not None,
                         "num_tokens": entry.num_tokens if entry else 0},
                    )
                    return
                if op == "get":
                    if entry is None:
                        _send_json(conn, {"ok": False})
                        return
                    start_block = int(req.get("start_block", 0))
                    out_layers = [
                        (name, tensor[:, start_block:])
                        for name, tensor in entry.layers
                    ]
                    header = {
                        "ok": True,
                        "num_tokens": entry.num_tokens,
                        "start_block": start_block,
                        "layers": [
                            {
                                "name": name,
                                "shape": list(t.shape),
                                "dtype": dtype_to_str(t.dtype),
                                "nbytes": int(t.numel() * t.element_size()),
                            }
                            for name, t in out_layers
                        ],
                    }
                    _send_json(conn, header)
                    for _, tensor in out_layers:
                        send_tensor(conn, tensor)
                    return
                if op == "drop":
                    self.drop(key)
                    _send_json(conn, {"ok": True})
                    return
                _send_json(conn, {"ok": False, "error": f"unknown op {op!r}"})
            except (ConnectionError, OSError, KeyError, ValueError) as exc:
                # 对端断开或请求非法：直接关闭连接，由调用方决定是否重试
                _ = exc


class KVTransferClient:
    """D 侧：查询 / 拉取 P 侧 pinned KV。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 14610,
        timeout_s: float = 5.0,
        read_timeout_s: float | None = None,
    ):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self.read_timeout_s = read_timeout_s
        self.last_error: str | None = None

    def _connect(self, timeout_s: float | None = None) -> socket.socket:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        rt = self.read_timeout_s if timeout_s is None else timeout_s
        sock.settimeout(rt)
        return sock

    def have(self, key: str) -> int | None:
        try:
            with self._connect() as sock:
                _send_json(sock, {"op": "have", "key": key})
                resp = _recv_json(sock)
        except (OSError, ConnectionError):
            return None
        return int(resp["num_tokens"]) if resp.get("ok") else None

    def get(
        self,
        key: str,
        pin: bool = True,
        buffers: list[torch.Tensor] | None = None,
        buffer_provider=None,
        start_block: int = 0,
        timeout_s: float | None = None,
    ) -> tuple[int, list[tuple[str, torch.Tensor]]] | None:
        """返回 (num_tokens, [(layer_name, pinned cpu tensor)])；未命中返回 None。

        buffers 非空时复用这些接收缓冲区；buffer_provider(idx, shape, dtype)
        用于跨请求复用缓冲池（微基准/connector 用来剔除反复 pin 的开销）。
        timeout_s/read_timeout_s 可选：设置 socket 读写超时，超时/断开返回
        None 并写入 ``last_error``。
        """
        self.last_error = None
        try:
            sock = self._connect(timeout_s)
        except OSError as exc:
            self.last_error = f"connect: {type(exc).__name__}: {exc}"
            return None
        with sock:
            try:
                if timeout_s is not None:
                    sock.settimeout(timeout_s)
                _send_json(sock, {"op": "get", "key": key, "start_block": start_block})
                header = _recv_json(sock)
                if not header.get("ok"):
                    return None
                layers: list[tuple[str, torch.Tensor]] = []
                for idx, item in enumerate(header["layers"]):
                    shape = tuple(item["shape"])
                    dtype = dtype_from_str(item["dtype"])
                    if buffer_provider is not None:
                        tensor = buffer_provider(idx, shape, dtype)
                    elif buffers is not None:
                        tensor = buffers[idx]
                        if tensor.shape != shape or tensor.dtype != dtype:
                            raise ValueError("receive buffer shape/dtype mismatch")
                    else:
                        tensor = torch.empty(shape, dtype=dtype, pin_memory=pin)
                    recv_tensor(sock, tensor)
                    layers.append((item["name"], tensor))
                return int(header["num_tokens"]), layers
            except socket.timeout as exc:
                self.last_error = f"timeout: {exc}"
                return None
            except (OSError, ConnectionError) as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                return None

    def drop(self, key: str) -> None:
        try:
            with self._connect() as sock:
                _send_json(sock, {"op": "drop", "key": key})
                _recv_json(sock)
        except (OSError, ConnectionError):
            pass


def pinnable_copy(src: torch.Tensor) -> torch.Tensor:
    """GPU tensor -> pinned CPU tensor（非阻塞拷贝，调用方负责同步）。"""
    dst = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
    dst.copy_(src, non_blocking=True)
    return dst
