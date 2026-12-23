"""Lightweight JSONL event log shared by P/D/parent processes.

All timestamps are integer nanoseconds on the host monotonic clock
(``time.perf_counter_ns()``).  Each process opens the same file with
``O_APPEND``; short single-line writes are atomic on Linux.  The module also
supports in-process listeners for unit tests.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

_lock = threading.Lock()
_fd: int | None = None
_path: str | None = None
_base_fields: dict[str, Any] = {}
_listeners: list[Callable[[dict[str, Any]], None]] = []


def now_ns() -> int:
    return time.perf_counter_ns()


def configure(path: str | os.PathLike | None = None, **base_fields: Any) -> None:
    """Configure the process-wide event output. ``path=None`` disables file IO."""
    global _fd, _path, _base_fields
    with _lock:
        old_fd = _fd
        _fd = None
        _path = None
        _base_fields = dict(base_fields)
        if path:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            _fd = os.open(
                str(p), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644
            )
            _path = str(p)
        if old_fd is not None:
            try:
                os.close(old_fd)
            except OSError:
                pass


def close() -> None:
    configure(None)


def add_listener(fn: Callable[[dict[str, Any]], None]) -> None:
    with _lock:
        _listeners.append(fn)


def clear_listeners() -> None:
    with _lock:
        _listeners.clear()


def emit(rid: str, epoch: int, event: str, ts_ns: int, **fields: Any) -> None:
    """Append one event record; fields that are not applicable may be None."""
    with _lock:
        fd = _fd
        listeners = list(_listeners)
    if fd is None and not listeners:
        return
    record: dict[str, Any] = {
        "rid": rid,
        "epoch": int(epoch),
        "event": event,
        "ts_ns": int(ts_ns),
    }
    record.update(_base_fields)
    for key, value in fields.items():
        if value is not None:
            record[key] = value
    line = (json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            + "\n").encode("utf-8")
    for fn in listeners:
        try:
            fn(dict(record))
        except Exception:  # noqa: BLE001 - listeners must not break hot path
            pass
    if fd is not None:
        os.write(fd, line)


def read_events(path: str | os.PathLike) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out
