"""nano-vLLM 双进程 PD 引擎（研究路径 V0/V1a/V1b）。

P 进程（prefill）：chunked prefill，产出首 token；收到授权后按逻辑块区间
用 ``kv_ops.pack_into`` 打包到有界 pinned slot，通过 loopback TCP 发布。
D 进程（decode）：保守预留目标页，由 FIFO/RR 策略按块授权；收到 chunk
后写回目标页，全部块完成后进入 Decode。
父进程：转发小消息、记录跨进程事件与统一流式指标。
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import torch

from nanovllm.config import Config
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
VLLM_LAB = ROOT / "vllm-lab"
# ROOT must precede nanovllm-pd on sys.path: nanovllm-pd/bench.py would
# otherwise shadow the repository-level ``bench`` package.
for p in (VLLM_LAB, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

import pinned_transfer as pt  # noqa: E402
from bench.pd_metrics import percentile, score  # noqa: E402
from kv_ops import get_cuda_op, pack_into, unpack_into  # noqa: E402
from kv_transfer import events  # noqa: E402
from kv_transfer.pipeline import Pipeline  # noqa: E402
from kv_transfer.policy import (  # noqa: E402
    PendingRequest,
    PolicyConfig,
    Snapshot,
    apply_grant,
    choose,
)
from kv_transfer.pool import Lease, SlotPool  # noqa: E402
from kv_transfer.protocol import Grant, ImportState, range_key  # noqa: E402

GREEDY_TEMPERATURE = 1e-8
DEFAULT_MODEL = os.environ.get(
    "MODEL_PATH", str(Path.home() / "models" / "Qwen3-0.6B")
)


def _result_done_ns(res: dict, fallback_ns: int) -> int:
    """Actual completion timestamp of a finished request result."""
    value = res.get("t_done_ns")
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    times = res.get("token_times_ns") or []
    if times:
        try:
            return int(times[-1])
        except (TypeError, ValueError):
            pass
    return int(fallback_ns)


def make_config(
    model: str,
    *,
    max_num_batched_tokens: int,
    num_blocks: int,
    block_size: int,
    dist_port: int,
    max_model_len: int = 4096,
    max_num_seqs: int = 8,
    strict_greedy: bool = False,
) -> Config:
    return Config(
        model=model,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.9,
        tensor_parallel_size=1,
        enforce_eager=True,
        kvcache_block_size=block_size,
        num_kvcache_blocks=num_blocks,
        dist_port=dist_port,
        strict_greedy=strict_greedy,
    )


def _worker_ready_info(role: str, config: Config, runner: ModelRunner) -> dict:
    block_bytes = (
        runner.kv_cache.numel() * runner.kv_cache.element_size()
        // config.num_kvcache_blocks
    )
    return {
        "type": "ready",
        "role": role,
        "pid": os.getpid(),
        "rank": runner.rank,
        "device_index": runner.device_index,
        "uuid": runner.device_uuid,
        "model": config.model,
        "dtype": str(config.hf_config.dtype),
        "kv_shape": list(runner.kv_shape),
        "block_bytes": int(block_bytes),
        "blocks": int(config.num_kvcache_blocks),
        "strict_greedy": bool(getattr(config, "strict_greedy", False)),
    }


# ---------------------------------------------------------------- P 进程
def prefill_main(
    cfg_kwargs: dict,
    cmd_q,
    res_q,
    transfer_port: int,
    log_prefix: str = "P",
    *,
    device_index: int = 0,
    event_log: str | None = None,
    send_slots: int = 1,
    backend: str = "torch",
    transfer_timeout_s: float = 30.0,
):
    events.configure(
        event_log,
        worker=log_prefix,
        clock="monotonic_ns",
        pid=os.getpid(),
        device_index=device_index,
        role="P",
    )
    print(f"[{log_prefix}] enter worker", flush=True)
    config = Config(**cfg_kwargs)
    print(f"[{log_prefix}] config ok", flush=True)
    Sequence.block_size = config.kvcache_block_size
    runner = ModelRunner(config, 0, [], device_index=device_index)
    print(f"[{log_prefix}] model runner ok", flush=True)
    bm = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
    bs = config.kvcache_block_size
    kv_shape = tuple(runner.kv_cache.shape)  # [2, L, N, B, H, D]
    kv_dtype = runner.kv_cache.dtype
    device = runner.kv_cache.device
    packed_tail = (2, kv_shape[1], bs, kv_shape[4], kv_shape[5])
    block_bytes = (
        runner.kv_cache.numel() * runner.kv_cache.element_size()
        // config.num_kvcache_blocks
    )
    max_blocks = (config.max_model_len + bs - 1) // bs
    cuda_pack = get_cuda_op(backend)
    pack_ext, pack_mode = cuda_pack if cuda_pack is not None else (None, 0)
    pack_events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    pack_workspace: list = []

    def make_slot_buffer(slot_id: int, capacity: int):
        return torch.empty(
            (max_blocks,) + packed_tail, dtype=kv_dtype, pin_memory=True
        )

    send_pool = SlotPool(
        int(max_blocks * block_bytes),
        nslots=max(1, int(send_slots)),
        buffer_factory=make_slot_buffer,
    )
    slot_leases: dict[str, Lease] = {}
    key_info: dict[str, tuple[str, int]] = {}

    def release(key, layers):
        lease = slot_leases.pop(key, None)
        rid, epoch = key_info.pop(key, ("", 1))
        if lease is not None:
            ok = send_pool.release_if_current(lease)
            events.emit(
                rid, epoch, "slot_release", events.now_ns(),
                slot_id=lease.slot_id, generation=lease.generation,
                released=bool(ok), active_leases=send_pool.active_leases,
                in_use_bytes=send_pool.in_use_bytes,
            )

    server = pt.KVTransferServer(
        host="127.0.0.1", port=transfer_port,
        max_cache_bytes=4_000_000_000, on_release=release,
        read_timeout_s=transfer_timeout_s,
    )
    server.start()

    waiting: deque[Sequence] = deque()
    live: dict[str, Sequence] = {}
    deferred_cmds: deque[dict] = deque()
    stopped = False
    res_q.put(_worker_ready_info("prefill", config, runner))
    print(
        f"[{log_prefix}] prefill worker ready, blocks={config.num_kvcache_blocks} "
        f"device={device_index} uuid={runner.device_uuid}",
        flush=True,
    )

    def handle_release(rid: str, kv_key: str | None = None):
        seq = live.pop(rid, None)
        if seq is not None:
            if seq in waiting:
                try:
                    waiting.remove(seq)
                except ValueError:
                    pass
            if seq.block_table:
                bm.deallocate(seq)
            for key in list(getattr(seq, "chunk_keys", set())):
                server.drop(key)
            events.emit(
                rid, getattr(seq, "epoch", 1), "release",
                events.now_ns(), kv_key=kv_key,
            )
        if kv_key:
            server.drop(kv_key)

    def handle_cmd(cmd: dict) -> bool:
        kind = cmd["cmd"]
        if kind == "add":
            sp = SamplingParams(
                temperature=GREEDY_TEMPERATURE, max_tokens=1, ignore_eos=True
            )
            seq = Sequence(cmd["token_ids"], sp)
            seq.req_id = cmd["req_id"]
            seq.epoch = int(cmd.get("epoch", 1))
            seq.need_kv = bool(cmd.get("need_kv", True))
            seq.chunk_keys = set()
            waiting.append(seq)
            live[cmd["req_id"]] = seq
        elif kind == "release":
            handle_release(cmd["req_id"], cmd.get("kv_key"))
        elif kind == "stop":
            return True
        return False

    def schedule_prefill():
        scheduled, used = [], 0
        while waiting and len(scheduled) < config.max_num_seqs:
            seq = waiting[0]
            remaining = config.max_num_batched_tokens - used
            if remaining == 0:
                break
            if not seq.block_table:
                if not bm.can_allocate(seq):
                    break
                bm.allocate(seq)
                seq.initial_cached_tokens = seq.num_cached_tokens
            num_tokens = max(seq.num_tokens - seq.num_cached_tokens, 1)
            if remaining < num_tokens and scheduled:
                break
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            used += seq.num_scheduled_tokens
            if seq.num_scheduled_tokens == num_tokens:
                waiting.popleft()
                seq.status = SequenceStatus.RUNNING
            scheduled.append(seq)
        return scheduled

    def register_hashes(seq):
        h = -1
        n_full = seq.num_tokens // bs
        for i in range(min(n_full, len(seq.block_table))):
            token_ids = seq.block(i)
            h = bm.compute_hash(token_ids, h)
            block = bm.blocks[seq.block_table[i]]
            block.update(h, token_ids)
            bm.hash_to_block_id[h] = block.block_id

    def do_grant(rid: str, epoch: int, start: int, count: int) -> None:
        nonlocal stopped
        seq = live.get(rid)
        if seq is None or not getattr(seq, "need_kv", False):
            return
        if int(getattr(seq, "epoch", 1)) != int(epoch):
            return

        def grant_still_valid() -> bool:
            return (
                not stopped
                and live.get(rid) is seq
                and int(getattr(seq, "epoch", 1)) == int(epoch)
            )

        n_blocks = len(seq.block_table)
        if start < 0 or count <= 0 or start + count > n_blocks:
            res_q.put({
                "type": "error", "req_id": rid,
                "error": f"invalid grant start={start} count={count} blocks={n_blocks}",
            })
            return
        key = range_key(rid, epoch, start, count)
        needed_bytes = count * block_bytes
        lease = send_pool.reserve(needed_bytes)
        deadline = time.monotonic() + 30.0
        while lease is None and not stopped:
            if not grant_still_valid():
                return
            try:
                cmd = cmd_q.get_nowait()
            except queue.Empty:
                pass
            else:
                if cmd["cmd"] in ("release", "stop"):
                    if handle_cmd(cmd):
                        stopped = True
                        break
                else:
                    # keep unrelated add/grant commands for the main loop
                    deferred_cmds.append(cmd)
            # release during the wait may have removed/cancelled this request.
            if not grant_still_valid():
                return
            if time.monotonic() > deadline:
                res_q.put({
                    "type": "error", "req_id": rid,
                    "error": "send_slot_timeout",
                })
                return
            time.sleep(0.001)
            if not grant_still_valid():
                return
            lease = send_pool.reserve(needed_bytes)
        if stopped or lease is None:
            return
        if not grant_still_valid():
            send_pool.release_if_current(lease)
            return
        slot_leases[key] = lease
        key_info[key] = (rid, int(epoch))
        seq.chunk_keys.add(key)
        events.emit(
            rid, epoch, "slot_reserve", events.now_ns(),
            slot_id=lease.slot_id, generation=lease.generation,
            bytes=needed_bytes, n_blocks=count,
            chunk_start=start, chunk_count=count,
            active_leases=send_pool.active_leases,
        )
        ids = torch.tensor(
            seq.block_table[start:start + count], dtype=torch.int64, device=device
        )
        if start + count == seq.num_blocks:
            valid_last = seq.num_tokens - (seq.num_blocks - 1) * bs
        else:
            valid_last = bs
        valid_last = max(1, min(bs, int(valid_last)))
        if len(pack_workspace) == 0 or pack_workspace[0].size(0) < count:
            pack_workspace[:] = [torch.empty(
                (count,) + packed_tail, dtype=kv_dtype, device=device
            )]
        workspace = pack_workspace[0]
        packed_dev = workspace if workspace.size(0) == count else workspace[:count]
        p_start_ev, p_pack_ev, p_d2h_ev = pack_events
        pack_begin = events.now_ns()
        events.emit(
            rid, epoch, "pack_begin", pack_begin,
            slot_id=lease.slot_id, n_blocks=count,
            chunk_start=start, chunk_count=count, bytes=needed_bytes,
        )
        p_start_ev.record()
        if pack_ext is not None:
            pack_ext.pack_cuda(
                runner.kv_cache, ids, packed_dev, valid_last, pack_mode, 0
            )
        else:
            pack_into(
                runner.kv_cache, ids, packed_dev, valid_last,
                backend=backend, check_ids=False,
            )
        p_pack_ev.record()
        # Same-stream ordering: D2H follows pack without a mid-stream CPU sync.
        host_view = lease.buffer[:count]
        host_view.copy_(packed_dev, non_blocking=True)
        p_d2h_ev.record()
        p_d2h_ev.synchronize()
        d2h_done = events.now_ns()
        pack_ms = float(p_start_ev.elapsed_time(p_pack_ev))
        d2h_ms = float(p_pack_ev.elapsed_time(p_d2h_ev))
        # Keep wall-clock stage timestamps consistent with the CUDA-event
        # durations without reintroducing a mid-stream CPU synchronization.
        pack_end_ts = min(d2h_done, pack_begin + max(1, int(pack_ms * 1e6)))
        d2h_ts = min(d2h_done, pack_end_ts + max(1, int(d2h_ms * 1e6)))
        if d2h_ts < pack_end_ts:
            d2h_ts = pack_end_ts
        events.emit(
            rid, epoch, "pack_end", pack_end_ts,
            slot_id=lease.slot_id, chunk_start=start, chunk_count=count,
            pack_ms=pack_ms, valid_last=valid_last,
        )
        events.emit(
            rid, epoch, "d2h_done", d2h_ts,
            slot_id=lease.slot_id, bytes=needed_bytes,
            chunk_start=start, chunk_count=count,
            d2h_ms=d2h_ms,
        )
        server.publish(key, seq.num_tokens, [("packed", host_view)])
        publish_ns = events.now_ns()
        events.emit(
            rid, epoch, "publish", publish_ns,
            slot_id=lease.slot_id, n_blocks=count,
            chunk_start=start, chunk_count=count,
            bytes=needed_bytes,
            gather_ms=(d2h_done - pack_begin) / 1e6,
        )
        res_q.put({
            "type": "chunk_ready", "req_id": rid, "epoch": epoch,
            "start": start, "count": count, "kv_key": key,
            "n_blocks": n_blocks, "num_tokens": seq.num_tokens,
            "bytes": needed_bytes, "slot_id": lease.slot_id,
            "gather_ms": (d2h_done - pack_begin) / 1e6,
            "ts_ns": publish_ns,
        })

    while not stopped:
        try:
            while True:
                if deferred_cmds:
                    cmd = deferred_cmds.popleft()
                else:
                    cmd = cmd_q.get_nowait()
                if cmd["cmd"] == "grant":
                    do_grant(
                        cmd["req_id"], int(cmd.get("epoch", 1)),
                        int(cmd["start"]), int(cmd["count"]),
                    )
                    if stopped:
                        break
                    continue
                if handle_cmd(cmd):
                    stopped = True
                    break
        except queue.Empty:
            pass
        if stopped:
            break
        if not waiting:
            time.sleep(0.0005)
            continue
        batch = schedule_prefill()
        if not batch:
            time.sleep(0.0005)
            continue
        batch_size = len(batch)
        for s in batch:
            events.emit(
                s.req_id, getattr(s, "epoch", 1), "prefill_begin",
                events.now_ns(), batch_size=batch_size,
                prompt_len=s.num_tokens,
                chunk_start=s.num_cached_tokens,
                chunk_count=s.num_scheduled_tokens,
            )
        if os.environ.get("PD_DEBUG"):
            for s in batch:
                need = (min(s.num_cached_tokens, len(s) - 1) + s.num_scheduled_tokens + bs - 1) // bs
                print(
                    f"[{log_prefix}] DBG req={s.req_id} len={len(s)} "
                    f"blocks={len(s.block_table)} cached={s.num_cached_tokens} "
                    f"sched={s.num_scheduled_tokens} need={need}",
                    flush=True,
                )
        token_ids = runner.run(batch, True)
        for seq, token in zip(batch, token_ids):
            seq.num_cached_tokens = min(
                seq.num_cached_tokens + seq.num_scheduled_tokens, seq.num_tokens
            )
            seq.num_scheduled_tokens = 0
            if seq.num_cached_tokens < seq.num_tokens:
                continue
            register_hashes(seq)
            rid = seq.req_id
            epoch = int(getattr(seq, "epoch", 1))
            n_blocks = len(seq.block_table)
            first_ns = events.now_ns()
            meta = {
                "req_id": rid,
                "epoch": epoch,
                "first_token": int(token),
                "kv_key": f"kv-{rid}",
                "n_blocks": n_blocks,
                "num_tokens": seq.num_tokens,
                "cached_tokens": getattr(seq, "initial_cached_tokens", 0),
                "prefill_tokens": seq.num_tokens - getattr(seq, "initial_cached_tokens", 0),
                "need_kv": bool(seq.need_kv),
                "ts_ns": first_ns,
            }
            events.emit(
                rid, epoch, "first_ready", first_ns,
                token_index=0, num_tokens=seq.num_tokens,
                n_blocks=n_blocks,
                cached_tokens=meta["cached_tokens"],
            )
            res_q.put({"type": "first_ready", **meta})

    server.close()
    runner.call("exit")
    events.close()


# ---------------------------------------------------------------- D 进程
def decode_main(
    cfg_kwargs: dict,
    cmd_q,
    res_q,
    transfer_port: int,
    log_prefix: str = "D",
    reuse_prefix: bool = False,
    *,
    device_index: int = 0,
    event_log: str | None = None,
    policy: str = "fifo",
    chunk_blocks: int = 0,
    backend: str = "torch",
    recv_slots: int = 1,
    transfer_timeout_s: float = 30.0,
):
    events.configure(
        event_log,
        worker=log_prefix,
        clock="monotonic_ns",
        pid=os.getpid(),
        device_index=device_index,
        role="D",
    )
    print(f"[{log_prefix}] enter worker", flush=True)
    config = Config(**cfg_kwargs)
    print(f"[{log_prefix}] config ok", flush=True)
    Sequence.block_size = config.kvcache_block_size
    runner = ModelRunner(config, 0, [], device_index=device_index)
    print(f"[{log_prefix}] model runner ok", flush=True)
    bm = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
    bs = config.kvcache_block_size
    client = pt.KVTransferClient(
        port=transfer_port, timeout_s=5.0,
        read_timeout_s=transfer_timeout_s,
    )
    drop_client = pt.KVTransferClient(
        port=transfer_port, timeout_s=5.0,
        read_timeout_s=transfer_timeout_s,
    )
    kv_shape = tuple(runner.kv_cache.shape)
    kv_dtype = runner.kv_cache.dtype
    device = runner.kv_cache.device
    packed_tail = (2, kv_shape[1], bs, kv_shape[4], kv_shape[5])
    block_bytes = (
        runner.kv_cache.numel() * runner.kv_cache.element_size()
        // config.num_kvcache_blocks
    )
    max_blocks = (config.max_model_len + bs - 1) // bs
    policy_cfg = PolicyConfig(
        policy=policy, chunk_blocks=int(chunk_blocks), slots=max(1, int(recv_slots))
    )

    def make_recv_buffer(slot_id: int, capacity: int):
        return torch.empty(
            (max_blocks,) + packed_tail, dtype=kv_dtype, pin_memory=True
        )

    recv_pool = SlotPool(
        int(max_blocks * block_bytes),
        nslots=max(1, int(recv_slots)),
        buffer_factory=make_recv_buffer,
    )
    transfer_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.current_stream(device=device)
    cuda_unpack = get_cuda_op(backend)
    unpack_ext, unpack_mode = cuda_unpack if cuda_unpack is not None else (None, 0)
    n_recv_slots = max(1, int(recv_slots))
    slot_cuda_events = [
        tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
        for _ in range(n_recv_slots)
    ]
    slot_packed_gpu: list = [None] * n_recv_slots
    pipeline_meta: dict[tuple[str, int, int, int], dict] = {}
    # Guards D-side import/grant state, pipeline metadata and shutdown; RLock
    # because fail_entry/process_pipeline_ready can re-enter cleanup helpers.
    state_lock = threading.RLock()
    sched_wake = threading.Event()

    def pipeline_work(grant: Grant, lease: Lease | None):
        key = (grant.rid, int(grant.epoch), int(grant.start), int(grant.count))
        meta = pipeline_meta.get(key)
        if meta is None or lease is None:
            return None
        count = int(grant.count)
        needed = count * block_bytes
        events.emit(
            grant.rid, int(grant.epoch), "h2d_begin", events.now_ns(),
            bytes=needed, chunk_start=grant.start, chunk_count=count,
            slot_id=lease.slot_id,
        )
        # Stage timing uses real CUDA events on the transfer stream instead
        # of main-thread poll timestamps (which include scheduling/poll delay).
        start_event, h2d_event, unpack_event = slot_cuda_events[lease.slot_id]
        meta["start_event"] = start_event
        meta["h2d_event"] = h2d_event
        meta["unpack_event"] = unpack_event
        dest_ids = torch.tensor(
            meta["dest_ids_cpu"], dtype=torch.int64, device=device
        )
        workspace = slot_packed_gpu[lease.slot_id]
        if workspace is None or workspace.size(0) < count:
            workspace = torch.empty(
                (count,) + packed_tail, dtype=kv_dtype, device=device
            )
            slot_packed_gpu[lease.slot_id] = workspace
        packed_gpu = workspace if workspace.size(0) == count else workspace[:count]
        start_event.record()
        packed_gpu.copy_(lease.buffer[:count], non_blocking=True)
        h2d_event.record()
        if unpack_ext is not None:
            unpack_ext.unpack_cuda(
                packed_gpu, dest_ids, runner.kv_cache, unpack_mode, 0
            )
        else:
            unpack_into(
                packed_gpu, dest_ids, runner.kv_cache,
                backend=backend, check_ids=False,
            )
        unpack_event.record()
        meta["submitted_ns"] = events.now_ns()
        meta["slot_id"] = lease.slot_id
        events.emit(
            grant.rid, int(grant.epoch), "writeback_submit",
            meta["submitted_ns"], bytes=needed,
            chunk_start=grant.start, chunk_count=count,
            slot_id=lease.slot_id,
        )
        return None

    pipeline = Pipeline(
        pipeline_work,
        pool=recv_pool,
        stream=transfer_stream,
        compute_stream=compute_stream,
        release_lease=True,
    )

    running: list[Sequence] = []
    inflight_rids: set[str] = set()
    aborted_marks: set[tuple[str, int]] = set()
    stopped = False
    # grant queue preserves policy order; imports maps rid -> state
    grant_queue: list[PendingRequest] = []
    imports: dict[str, dict] = {}
    waiting_prepare: deque[dict] = deque()
    outstanding = 0

    import_jobs: queue.Queue = queue.Queue()
    import_results: queue.Queue = queue.Queue()
    drop_jobs: queue.Queue = queue.Queue()

    def drop_worker():
        while True:
            key = drop_jobs.get()
            if key is None:
                break
            try:
                drop_client.drop(key)
            except Exception:  # noqa: BLE001
                pass

    drop_thread = threading.Thread(target=drop_worker, daemon=True)
    drop_thread.start()

    def import_worker():
        # CUDA device selection is thread-local; bind this network/transfer
        # thread before creating events or launching H2D/unpack.
        torch.cuda.set_device(device_index)
        while True:
            job = import_jobs.get()
            if job is None:
                break
            rid = job["req_id"]
            epoch = job["epoch"]
            count = job["count"]
            needed = count * block_bytes
            lease = recv_pool.reserve(needed)
            if lease is None:
                err = "recv_slot_unavailable"
                events.emit(
                    rid, epoch, "recv_begin",
                    events.now_ns(), bytes=needed,
                    chunk_start=job["start"], chunk_count=count,
                    error=err,
                )
                events.emit(
                    rid, epoch, "recv_end", events.now_ns(),
                    ok=False, error=err, bytes=needed,
                    chunk_start=job["start"], chunk_count=count,
                )
                import_results.put((job, None, None, err))
                continue
            t0 = events.now_ns()
            events.emit(
                rid, epoch, "recv_begin", t0,
                bytes=needed, chunk_start=job["start"], chunk_count=count,
                queue_wait_ms=(t0 - job.get("forward_ns", t0)) / 1e6,
            )

            def provider(idx, shape, dtype, _lease=lease, _count=count):
                expected = (_count,) + packed_tail
                if tuple(shape) != expected:
                    raise ValueError(
                        f"unexpected packed shape {tuple(shape)} != {expected}"
                    )
                return _lease.buffer[:_count]

            recv_error = None
            try:
                got = client.get(
                    job["kv_key"], buffer_provider=provider,
                    timeout_s=transfer_timeout_s,
                )
                if got is None:
                    recv_error = client.last_error or "kv pull miss"
            except Exception as exc:  # noqa: BLE001
                print(f"[{log_prefix}] import error: {exc}", flush=True)
                got = None
                recv_error = f"{type(exc).__name__}: {exc}"
            events.emit(
                rid, epoch, "recv_end", events.now_ns(),
                ok=got is not None, error=recv_error, bytes=needed,
                chunk_start=job["start"], chunk_count=count,
                recv_ms=(events.now_ns() - t0) / 1e6,
            )
            if got is None:
                import_results.put((job, None, lease, recv_error or "kv pull miss"))
                continue
            num_tokens, layers = got
            if len(layers) != 1 or layers[0][0] != "packed":
                import_results.put((job, None, lease, "invalid packed payload"))
                continue

            entry = job.get("entry")
            grant = job.get("grant")
            key = (rid, int(epoch), int(job["start"]), int(count))
            # Launch H2D + unpack on the transfer stream from this background
            # thread, so it can overlap the main thread's synchronous Decode step.
            with state_lock:
                if entry is None or entry.get("aborted"):
                    recv_pool.release_if_current(lease)
                    drop_jobs.put(job["kv_key"])
                    continue
                meta = pipeline_meta.get(key)
                if meta is None:
                    recv_pool.release_if_current(lease)
                    drop_jobs.put(job["kv_key"])
                    continue
                meta["num_tokens"] = int(num_tokens)
                completion_event = slot_cuda_events[lease.slot_id][2]
                try:
                    pipeline.submit(
                        grant, lease,
                        event=completion_event, record_event=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    pipeline_meta.pop(key, None)
                    recv_pool.release_if_current(lease)
                    import_results.put((
                        job, None, None,
                        f"pipeline_submit_error: {exc}",
                    ))
                    continue
            sched_wake.set()
            drop_jobs.put(job["kv_key"])
            events.emit(
                rid, epoch, "writeback_enqueue", events.now_ns(),
                bytes=count * block_bytes, chunk_start=job["start"],
                chunk_count=count,
                slot_id=meta.get("slot_id", lease.slot_id),
            )

    import_thread = threading.Thread(target=import_worker, daemon=True)
    import_thread.start()

    res_q.put(_worker_ready_info("decode", config, runner))
    print(
        f"[{log_prefix}] decode worker ready, blocks={config.num_kvcache_blocks} "
        f"device={device_index} uuid={runner.device_uuid}",
        flush=True,
    )

    def allocate_fresh(n: int) -> list[int]:
        ids = []
        for _ in range(n):
            bid = bm.free_block_ids[0]
            bm._allocate_block(bid)
            ids.append(bid)
        return ids

    def ensure_blocks(seq: Sequence) -> None:
        need = (len(seq) + bs - 1) // bs
        while len(seq.block_table) < need:
            bid = bm.free_block_ids[0]
            bm._allocate_block(bid)
            seq.block_table.append(bid)

    def remove_waiting_prepare(rid: str) -> bool:
        nonlocal waiting_prepare
        if not waiting_prepare:
            return False
        before = len(waiting_prepare)
        waiting_prepare = deque(
            [w for w in waiting_prepare if w["req_id"] != rid]
        )
        return len(waiting_prepare) != before

    def remove_pending(rid: str) -> None:
        grant_queue[:] = [p for p in grant_queue if p.rid != rid]
        remove_waiting_prepare(rid)

    def cleanup_entry(entry: dict, reason: str) -> None:
        rid = entry["req_id"]
        seq = entry.get("seq")
        entry["aborted"] = True
        remove_pending(rid)
        if seq is not None and seq.block_table:
            try:
                bm.deallocate(seq)
            except Exception:  # noqa: BLE001
                pass
        imports.pop(rid, None)
        try:
            admit_waiting()
        except Exception:  # noqa: BLE001
            pass

    def admit_prepare(data: dict) -> None:
        rid = data["req_id"]
        epoch = int(data["epoch"])
        if (rid, epoch) in aborted_marks:
            return
        prompt_ids = list(data["prompt_token_ids"])
        first_token = int(data["first_token"])
        n_blocks = int(data["n_blocks"])
        max_tokens = int(data["max_tokens"])
        remaining = max(max_tokens - 1, 1)
        prompt_len = len(prompt_ids)
        required_blocks = (prompt_len + max_tokens + bs - 1) // bs
        if required_blocks > config.num_kvcache_blocks or required_blocks > max_blocks:
            events.emit(
                rid, epoch, "error", events.now_ns(),
                error="insufficient_target_blocks",
            )
            res_q.put({
                "type": "error", "req_id": rid,
                "error": "insufficient_target_blocks",
            })
            return
        if len(bm.free_block_ids) < required_blocks:
            waiting_prepare.append(data)
            events.emit(
                rid, epoch, "prepare_wait", events.now_ns(),
                required_blocks=required_blocks,
                free_blocks=len(bm.free_block_ids),
                queue_depth=len(waiting_prepare),
            )
            return
        token_ids = prompt_ids + [first_token]
        sp = SamplingParams(
            temperature=GREEDY_TEMPERATURE, max_tokens=remaining,
            ignore_eos=True,
        )
        seq = Sequence(token_ids, sp)
        seq.req_id = rid
        seq.epoch = epoch
        seq.num_cached_tokens = len(token_ids)
        seq.block_table = allocate_fresh(required_blocks)
        ensure_blocks(seq)
        enqueue_ns = events.now_ns()
        state = ImportState(rid=rid, epoch=epoch, total_blocks=n_blocks)
        pending = PendingRequest(
            rid=rid, epoch=epoch, total_blocks=n_blocks,
            next_block=0, arrival_ns=enqueue_ns,
        )
        entry = {
            "req_id": rid, "epoch": epoch, "seq": seq, "state": state,
            "pending": pending, "n_blocks": n_blocks,
            "required_blocks": required_blocks,
            "enqueue_ns": enqueue_ns, "chunks_done": 0,
            "bytes_total": 0, "aborted": False,
            "grants_outstanding": 0, "num_tokens": None,
        }
        imports[rid] = entry
        grant_queue.append(pending)
        events.emit(
            rid, epoch, "import_enqueue", enqueue_ns,
            n_blocks=n_blocks, bytes=n_blocks * block_bytes,
            queue_depth=len(grant_queue),
            chunk_start=0, chunk_count=n_blocks,
        )

    def admit_waiting() -> None:
        while waiting_prepare:
            data = waiting_prepare[0]
            prompt_len = len(data["prompt_token_ids"])
            req_blocks = (prompt_len + int(data["max_tokens"]) + bs - 1) // bs
            if len(bm.free_block_ids) < req_blocks:
                break
            waiting_prepare.popleft()
            admit_prepare(data)

    def fail_entry(entry: dict, reason: str, job: dict | None = None) -> None:
        nonlocal outstanding
        rid = entry["req_id"]
        epoch = int(entry["epoch"])
        with state_lock:
            # Mark aborted before draining so a concurrent import worker
            # cannot launch new GPU work for this request.  Wait for
            # already-issued GPU writeback work before releasing target pages.
            entry["aborted"] = True
            for k in [k for k in pipeline_meta
                      if k[0] == rid and int(k[1]) == epoch]:
                pipeline_meta.pop(k, None)
            pipeline.drain(epoch, rid)
            dec = int(entry.get("grants_outstanding", 0))
            if job is not None and dec == 0:
                dec = 1
            outstanding = max(0, outstanding - dec)
            entry["grants_outstanding"] = 0
            if job is not None and job.get("kv_key"):
                client.drop(job["kv_key"])
            if entry.get("seq") is not None:
                try:
                    entry["seq"].status = SequenceStatus.FINISHED
                except Exception:  # noqa: BLE001
                    pass
            cleanup_entry(entry, reason)
            events.emit(rid, epoch, "error", events.now_ns(), error=reason)
            res_q.put({"type": "error", "req_id": rid, "error": reason})
        sched_wake.set()

    def maybe_grant() -> None:
        nonlocal outstanding
        if stopped:
            return
        # Fill every free receive slot in one scheduling pass instead of
        # issuing one grant per Decode-step boundary.
        while True:
            snap = Snapshot(
                pending=grant_queue,
                slots_free=max(0, int(recv_slots) - outstanding),
                outstanding=outstanding,
                now_ns=events.now_ns(),
                slots_total=max(1, int(recv_slots)),
            )
            grant = choose(snap, policy_cfg)
            if grant is None:
                return
            item = apply_grant(grant_queue, policy_cfg, grant)
            if item is None:
                return
            entry = imports.get(grant.rid)
            if entry is None or entry.get("aborted"):
                continue
            outstanding += 1
            entry["grants_outstanding"] = int(entry.get("grants_outstanding", 0)) + 1
            key = range_key(grant.rid, grant.epoch, grant.start, grant.count)
            events.emit(
                grant.rid, grant.epoch, "grant", events.now_ns(),
                chunk_start=grant.start, chunk_count=grant.count,
                n_blocks=grant.count, bytes=grant.count * block_bytes,
                slots_free=snap.slots_free, outstanding=outstanding,
            )
            res_q.put({
                "type": "grant", "req_id": grant.rid, "epoch": grant.epoch,
                "start": grant.start, "count": grant.count, "kv_key": key,
                "bytes": grant.count * block_bytes,
            })

    def process_pipeline_ready() -> None:
        """非阻塞回收已完成的写回（由调度线程在 state_lock 下调用）。"""
        nonlocal outstanding
        for grant in pipeline.poll_ready():
            rid = grant.rid
            epoch = int(grant.epoch)
            start = int(grant.start)
            count = int(grant.count)
            key = (rid, epoch, start, count)
            meta = pipeline_meta.pop(key, None)
            entry = imports.get(rid)
            if entry is None or entry.get("aborted"):
                continue
            if meta is not None and meta.get("num_tokens") is not None:
                entry["num_tokens"] = int(meta["num_tokens"])
            t_done = events.now_ns()
            needed = count * block_bytes
            submit_ns = (
                (meta or {}).get("submitted_ns")
                or (meta or {}).get("submit_ns")
                or t_done
            )
            h2d_ms = None
            scatter_ms = None
            writeback_ms = None
            if meta is not None and all(
                k in meta for k in ("start_event", "h2d_event", "unpack_event")
            ):
                try:
                    h2d_ms = float(
                        meta["start_event"].elapsed_time(meta["h2d_event"])
                    )
                    scatter_ms = float(
                        meta["h2d_event"].elapsed_time(meta["unpack_event"])
                    )
                    writeback_ms = h2d_ms + scatter_ms
                except Exception:  # noqa: BLE001
                    h2d_ms = scatter_ms = writeback_ms = None
            events.emit(
                rid, epoch, "h2d_done", t_done, bytes=needed,
                chunk_start=start, chunk_count=count,
                h2d_ms=h2d_ms,
                poll_delay_ms=(t_done - submit_ns) / 1e6,
                slot_id=(meta or {}).get("slot_id"),
            )
            events.emit(
                rid, epoch, "scatter_done", t_done, bytes=needed,
                chunk_start=start, chunk_count=count,
                scatter_ms=scatter_ms,
                writeback_ms=writeback_ms,
                slot_id=(meta or {}).get("slot_id"),
            )
            ack_ok = entry["state"].ack(grant)
            if not ack_ok:
                fail_entry(entry, "stale_or_duplicate_ack", job=None)
                continue
            entry["chunks_done"] += 1
            entry["bytes_total"] += needed
            entry["grants_outstanding"] = max(
                0, int(entry.get("grants_outstanding", 0)) - 1
            )
            outstanding = max(0, outstanding - 1)
            events.emit(
                rid, epoch, "chunk_ack", events.now_ns(),
                chunk_start=start, chunk_count=count, bytes=needed,
                chunks_done=entry["chunks_done"],
                ready=bool(entry["state"].ready),
            )
            res_q.put({
                "type": "chunk_done", "req_id": rid, "epoch": epoch,
                "start": start, "count": count, "acked": True,
                "bytes": needed, "ready": bool(entry["state"].ready),
                "num_tokens": int(entry.get("num_tokens") or 0),
            })
            if entry["state"].ready:
                imports.pop(rid, None)
                seq = entry["seq"]
                seq.status = SequenceStatus.RUNNING
                seq.token_times = []
                # Scheduler and main thread share the running list under
                # state_lock; main only takes a local batch snapshot.
                running.append(seq)
                events.emit(
                    rid, epoch, "decode_ready", events.now_ns(),
                    reuse_blocks=0, pulled_blocks=entry["n_blocks"],
                    bytes=entry["bytes_total"],
                    chunks_done=entry["chunks_done"],
                )
                res_q.put({
                    "type": "imported", "req_id": rid,
                    "num_tokens": int(entry.get("num_tokens") or 0),
                    "reuse_blocks": 0,
                    "pulled_blocks": entry["n_blocks"],
                    "n_blocks": entry["n_blocks"],
                    "chunks_done": entry["chunks_done"],
                    "bytes_total": entry["bytes_total"],
                })

    def abort_running_seq(seq: Sequence, reason: str) -> None:
        """Stop an already-decoding request without touching in-flight GPU work."""
        rid = seq.req_id
        epoch = int(getattr(seq, "epoch", 1))
        seq.aborted = True
        try:
            seq.status = SequenceStatus.FINISHED
        except Exception:  # noqa: BLE001
            pass
        if seq in running:
            running.remove(seq)
        # If the sequence is not inside the current runner.run(batch), its
        # pages can be freed immediately.  If it is in-flight, the main loop
        # sees seq.aborted after runner.run returns and frees them safely.
        if rid not in inflight_rids:
            if getattr(seq, "block_table", None):
                try:
                    bm.deallocate(seq)
                except Exception:  # noqa: BLE001
                    pass
            admit_waiting()
        events.emit(
            rid, epoch, "error", events.now_ns(),
            error=reason, state="running",
        )
        res_q.put({"type": "error", "req_id": rid, "error": reason})

    def scheduler_worker():
        """Import/grant scheduler decoupled from the synchronous Decode loop.

        Decode steps block the main thread for ~tens of ms while waiting for
        CUDA completion.  Handling cmd_q, pipeline ACKs, lease release and
        grants here lets receive/writeback keep overlapping Decode instead of
        advancing only once per decode step.
        """
        nonlocal stopped
        torch.cuda.set_device(device_index)
        while True:
            with state_lock:
                while True:
                    try:
                        cmd = cmd_q.get_nowait()
                    except queue.Empty:
                        break
                    kind = cmd["cmd"]
                    if kind == "prepare":
                        rid = cmd["req_id"]
                        epoch = int(cmd.get("epoch", 1))
                        if rid in imports or (rid, epoch) in aborted_marks:
                            continue
                        admit_prepare(cmd)
                    elif kind == "chunk_ready":
                        rid = cmd["req_id"]
                        entry = imports.get(rid)
                        if entry is None or entry.get("aborted"):
                            continue
                        if int(cmd.get("epoch", 1)) != int(entry["epoch"]):
                            continue
                        start = int(cmd["start"])
                        count = int(cmd["count"])
                        epoch = int(entry["epoch"])
                        seq = entry["seq"]
                        key = (rid, epoch, start, count)
                        grant = Grant(rid, epoch, start, count)
                        pipeline_meta[key] = {
                            "dest_ids_cpu": tuple(
                                seq.block_table[start:start + count]
                            ),
                            "needed": count * block_bytes,
                            "submit_ns": events.now_ns(),
                        }
                        job = {
                            "req_id": rid, "epoch": epoch,
                            "start": start, "count": count,
                            "kv_key": cmd["kv_key"],
                            "nbytes": int(cmd["bytes"]),
                            "forward_ns": int(
                                cmd.get("ts_ns") or events.now_ns()
                            ),
                            "grant": grant, "entry": entry,
                        }
                        import_jobs.put(job)
                    elif kind == "abort":
                        rid = cmd["req_id"]
                        reason = cmd.get("reason", "aborted")
                        ep_cmd = cmd.get("epoch")
                        ep_mark = int(ep_cmd) if ep_cmd is not None else 1
                        entry = imports.get(rid)
                        if entry is not None and (
                            ep_cmd is None or int(entry["epoch"]) == int(ep_cmd)
                        ):
                            ep_mark = int(entry["epoch"])
                            aborted_marks.add((rid, ep_mark))
                            fail_entry(entry, reason, job=None)
                            continue
                        wait_ep = None
                        for w in waiting_prepare:
                            if w["req_id"] != rid:
                                continue
                            if ep_cmd is not None and int(w.get("epoch", 1)) != int(ep_cmd):
                                continue
                            wait_ep = int(w.get("epoch", 1))
                            break
                        if wait_ep is not None:
                            ep_mark = wait_ep
                            aborted_marks.add((rid, ep_mark))
                            remove_waiting_prepare(rid)
                            events.emit(
                                rid, ep_mark, "error", events.now_ns(),
                                error=reason, state="waiting_prepare",
                            )
                            res_q.put({
                                "type": "error", "req_id": rid, "error": reason,
                            })
                            # Removing a blocked head may unblock a smaller queued request.
                            admit_waiting()
                            continue
                        target_seq = None
                        for seq in running:
                            if seq.req_id != rid:
                                continue
                            if ep_cmd is not None and int(getattr(seq, "epoch", 1)) != int(ep_cmd):
                                continue
                            target_seq = seq
                            break
                        if target_seq is not None:
                            ep_mark = int(getattr(target_seq, "epoch", 1))
                            aborted_marks.add((rid, ep_mark))
                            abort_running_seq(target_seq, reason)
                            continue
                        # No active D state: retain a tombstone so a late
                        # prepare/prefill message for this rid cannot start import.
                        aborted_marks.add((rid, ep_mark))
                        events.emit(
                            rid, ep_mark, "error", events.now_ns(),
                            error=reason, state="idle",
                        )
                    elif kind == "stop":
                        stopped = True

                # Network worker only reports failed jobs back; successful
                # receives are submitted to the transfer stream in-place.
                while True:
                    try:
                        job, got, lease, recv_error = (
                            import_results.get_nowait()
                        )
                    except queue.Empty:
                        break
                    rid = job["req_id"]
                    entry = imports.get(rid)
                    if entry is None or entry.get("aborted"):
                        if lease is not None:
                            recv_pool.release_if_current(lease)
                        continue
                    if lease is not None:
                        recv_pool.release_if_current(lease)
                    err = recv_error or (
                        "invalid packed payload" if got is not None
                        else "kv pull miss"
                    )
                    fail_entry(entry, err, job=job)

                process_pipeline_ready()
                maybe_grant()
                if stopped:
                    return
                pending = pipeline.pending_tasks()
            sched_wake.wait(0.0005 if pending else 0.002)
            sched_wake.clear()

    scheduler_thread = threading.Thread(target=scheduler_worker, daemon=True)
    scheduler_thread.start()

    while not stopped:
        with state_lock:
            batch = []
            inflight_rids.clear()
            for seq in list(running):
                if getattr(seq, "aborted", False):
                    continue
                if len(batch) >= config.max_num_seqs:
                    break
                need_blocks = (len(seq) + bs - 1) // bs
                if need_blocks > len(seq.block_table) and len(bm.free_block_ids) == 0:
                    continue
                ensure_blocks(seq)
                seq.num_scheduled_tokens = 1
                batch.append(seq)
            inflight_rids.update(s.req_id for s in batch)
        if not batch:
            time.sleep(0.0005)
            continue

        step_begin = events.now_ns()
        for s in batch:
            events.emit(
                s.req_id, getattr(s, "epoch", 1), "decode_step_begin",
                step_begin, batch_size=len(batch),
            )
        tokens = runner.run(batch, False)
        step_end = events.now_ns()
        with state_lock:
            aborted_cleaned = False
            for seq, token in zip(batch, tokens):
                if getattr(seq, "aborted", False):
                    # Aborted while this decode step was in flight: drop the
                    # result and release pages only now that the GPU step done.
                    if seq in running:
                        running.remove(seq)
                    seq.status = SequenceStatus.FINISHED
                    if getattr(seq, "block_table", None):
                        try:
                            bm.deallocate(seq)
                        except Exception:  # noqa: BLE001
                            pass
                    aborted_cleaned = True
                    continue
                seq.append_token(int(token))
                seq.token_times.append(time.perf_counter())
                events.emit(
                    seq.req_id, getattr(seq, "epoch", 1), "decode_step_end",
                    step_end, batch_size=len(batch),
                    step_ms=(step_end - step_begin) / 1e6,
                )
                token_index = int(seq.num_completion_tokens)
                res_q.put({
                    "type": "token", "req_id": seq.req_id,
                    "epoch": getattr(seq, "epoch", 1),
                    "token": int(token),
                    "token_index": token_index,
                    "d_ts_ns": step_end,
                })
                if seq.num_completion_tokens >= seq.max_tokens:
                    seq.status = SequenceStatus.FINISHED
                    running.remove(seq)
                    times = seq.token_times
                    itl = [
                        (times[i] - times[i - 1]) * 1000
                        for i in range(1, len(times))
                    ]
                    res_q.put({
                        "type": "done", "req_id": seq.req_id,
                        "tokens": list(seq.completion_token_ids),
                        "itl_ms": itl,
                    })
                    if not reuse_prefix:
                        bm.deallocate(seq)
                    admit_waiting()
            inflight_rids.clear()
            if aborted_cleaned:
                admit_waiting()
        sched_wake.set()

    scheduler_thread.join(timeout=5)
    import_jobs.put(None)
    import_thread.join(timeout=10)
    drop_jobs.put(None)
    drop_thread.join(timeout=5)
    runner.call("exit")
    events.close()


# ---------------------------------------------------------------- 父进程
class PDEngine:

    def __init__(
        self,
        model: str | None = None,
        *,
        block_size: int = 64,
        p_blocks: int = 96,
        d_blocks: int = 96,
        p_batch_tokens: int = 4096,
        max_model_len: int = 4096,
        p_num_seqs: int = 8,
        d_num_seqs: int = 8,
        transfer_port: int = 14700,
        reuse_prefix: bool = False,
        p_dist_port: int = 2341,
        d_dist_port: int = 2342,
        log_prefix: str = "PD",
        p_device: int = 0,
        d_device: int = 0,
        strict_greedy: bool = False,
        event_log: str | None = None,
        slots: int = 1,
        policy: str = "fifo",
        chunk_blocks: int = 0,
        backend: str = "torch",
        transfer_timeout_s: float = 30.0,
        ready_timeout: float = 300.0,
    ):
        self.model = model or DEFAULT_MODEL
        self.transfer_port = transfer_port
        self.p_device = int(p_device)
        self.d_device = int(d_device)
        self.strict_greedy = bool(strict_greedy)
        self.event_log = event_log
        self.slots = int(slots)
        self.policy = policy
        self.chunk_blocks = int(chunk_blocks)
        self.backend = backend
        self.slo_ttft_ms = 1000.0
        self.slo_itl_ms = 50.0
        self.transfer_timeout_s = float(transfer_timeout_s)
        self.max_model_len = int(max_model_len)
        self._rid = 0
        self._stash: list[dict] = []
        self._pending: dict[str, dict] = {}
        if event_log:
            events.configure(
                event_log, worker="parent", clock="monotonic_ns",
                pid=os.getpid(), role="parent",
            )
        ctx = mp.get_context("spawn")
        self.p_cmd, self.p_res = ctx.Queue(), ctx.Queue()
        self.d_cmd, self.d_res = ctx.Queue(), ctx.Queue()
        p_cfg = make_config(
            self.model, max_num_batched_tokens=p_batch_tokens,
            num_blocks=p_blocks, block_size=block_size,
            dist_port=p_dist_port, max_model_len=max_model_len,
            max_num_seqs=p_num_seqs, strict_greedy=strict_greedy,
        )
        d_cfg = make_config(
            self.model, max_num_batched_tokens=512, num_blocks=d_blocks,
            block_size=block_size, dist_port=d_dist_port,
            max_model_len=max_model_len, max_num_seqs=d_num_seqs,
            strict_greedy=strict_greedy,
        )
        self.p_proc = ctx.Process(
            target=prefill_main,
            args=(cfg_dict(p_cfg), self.p_cmd, self.p_res, transfer_port, f"{log_prefix}-P"),
            kwargs={
                "device_index": self.p_device,
                "event_log": event_log,
                "send_slots": self.slots,
                "backend": backend,
                "transfer_timeout_s": self.transfer_timeout_s,
            },
            daemon=True,
        )
        self.d_proc = ctx.Process(
            target=decode_main,
            args=(cfg_dict(d_cfg), self.d_cmd, self.d_res, transfer_port,
                  f"{log_prefix}-D", reuse_prefix),
            kwargs={
                "device_index": self.d_device,
                "event_log": event_log,
                "policy": policy,
                "chunk_blocks": int(chunk_blocks),
                "backend": backend,
                "recv_slots": self.slots,
                "transfer_timeout_s": self.transfer_timeout_s,
            },
            daemon=True,
        )
        self.p_proc.start()
        self.p_ready = self._wait_for(self.p_res, "ready", timeout=ready_timeout)
        self.d_proc.start()
        self.d_ready = self._wait_for(self.d_res, "ready", timeout=ready_timeout)

    def _wait_for(self, q, kind: str, req_id=None, timeout: float = 300.0):
        deadline = time.time() + timeout
        while True:
            for msg in list(self._stash):
                if msg.get("type") == kind and (req_id is None or msg.get("req_id") == req_id):
                    self._stash.remove(msg)
                    return msg
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError(
                    f"timeout waiting for {kind} req_id={req_id}; stash={len(self._stash)}"
                )
            try:
                msg = q.get(timeout=min(1.0, remaining))
            except queue.Empty:
                continue
            if msg.get("type") == kind and (req_id is None or msg.get("req_id") == req_id):
                return msg
            if msg.get("type") == "error" and (req_id is None or msg.get("req_id") == req_id):
                raise RuntimeError(msg.get("error"))
            self._stash.append(msg)

    def _score_fields(self, sc: dict) -> dict:
        return {
            "ttft_ms": sc["ttft_ms"],
            "service_ttft_ms": sc["service_ttft_ms"],
            "first_gap_ms": sc["first_gap_ms"],
            "second_ms": sc["second_ms"],
            "itl_ms": sc["itl_ms"],
            "steady_itl_ms": sc["steady_itl_ms"],
            "passed": sc["passed"],
        }

    def _release_p(self, rec: dict) -> None:
        if rec.get("p_released"):
            return
        rid = rec["req_id"]
        epoch = int(rec.get("epoch", 1))
        kv_key = None
        if rec.get("kv_key"):
            kv_key = rec["kv_key"]
        self.p_cmd.put({"cmd": "release", "req_id": rid, "kv_key": kv_key})
        events.emit(
            rid, epoch, "release", events.now_ns(),
            worker="parent", kv_key=kv_key,
        )
        rec["p_released"] = True

    def _finalize(self, rec: dict) -> dict:
        first = rec.get("prefilled", {}).get("first_token")
        done = rec.get("done", {})
        tokens = list(rec.get("tokens", []))
        if not tokens and first is not None:
            tokens = [first] + list(done.get("tokens", []))
        token_times = list(rec.get("token_times_ns", []))
        runtime_error = rec.get("error")
        if runtime_error is None and done and len(tokens) > len(token_times):
            t_done = rec.get("t_done_ns", events.now_ns())
            token_times.extend([t_done] * (len(tokens) - len(token_times)))
        ttft_limit_ms = float(
            rec.get("slo_ttft_ms", getattr(self, "slo_ttft_ms", 1000.0))
        )
        itl_limit_ms = float(
            rec.get("slo_itl_ms", getattr(self, "slo_itl_ms", 50.0))
        )
        sc = score(
            rec["arrival_ns"], rec["submit_ns"], token_times,
            rec["max_tokens"], runtime_error,
            ttft_limit_ms=ttft_limit_ms, itl_limit_ms=itl_limit_ms,
        )
        error = runtime_error or sc["error"]
        t0 = rec["arrival_ns"]
        t_first = rec.get("t_first_ns")
        t_import = rec.get("t_import_ns")
        t_done = rec.get("t_done_ns", events.now_ns())
        meta = rec.get("prefilled") or {}
        imported = rec.get("imported", {})
        result = {
            "req_id": rec["req_id"],
            "epoch": rec.get("epoch", 1),
            "arrival_ns": rec["arrival_ns"],
            "submit_ns": rec["submit_ns"],
            "t_done_ns": int(t_done),
            "token_times_ns": token_times,
            "tokens": tokens,
            "error": error,
            "passed": bool(sc["passed"] and error is None),
            "prompt_len": len(rec["token_ids"]),
            "max_tokens": rec["max_tokens"],
            "ttft_ms": sc["ttft_ms"],
            "service_ttft_ms": sc["service_ttft_ms"],
            "first_gap_ms": sc["first_gap_ms"],
            "second_ms": sc["second_ms"],
            "itl_ms": sc["itl_ms"],
            "steady_itl_ms": sc["steady_itl_ms"],
            "d_first_ms": sc["first_gap_ms"] if t_import is not None else None,
            "prefill_ms": ((t_first - t0) / 1e6 if t_first else None),
            "import_ms": ((t_import - t_first) / 1e6 if t_import and t_first else None),
            "decode_ms": ((t_done - t_import) / 1e6 if t_import else None),
            "total_ms": (t_done - t0) / 1e6,
            "total_service_ms": (t_done - rec["submit_ns"]) / 1e6,
            "gather_ms": rec.get("gather_ms_total"),
            "max_itl_ms": max(sc["itl_ms"]) if sc["itl_ms"] else None,
            "n_blocks": meta.get("n_blocks"),
            "cached_tokens": meta.get("cached_tokens", 0),
            "prefill_tokens": meta.get("prefill_tokens"),
            "reuse_blocks": imported.get("reuse_blocks", 0),
            "pulled_blocks": imported.get("pulled_blocks"),
            "slot_id": rec.get("last_slot_id", meta.get("slot_id")),
            "d_server_itl_ms": done.get("itl_ms", []),
            "policy": self.policy,
            "chunk_blocks": self.chunk_blocks,
            "backend": self.backend,
            "published_bytes": rec.get("published_bytes", 0),
            "transferred_bytes": rec.get("bytes_done", imported.get("bytes_total", 0)),
            "chunks_granted": rec.get("chunks_granted", 0),
            "chunks_done": rec.get("chunks_done", imported.get("chunks_done", 0)),
            "grants": list(rec.get("grants", [])),
        }
        events.emit(
            rec["req_id"], rec.get("epoch", 1),
            "finish" if error is None else "error", t_done,
            passed=result["passed"], error=error,
            token_count=len(tokens), max_tokens=rec["max_tokens"],
            first_gap_ms=sc["first_gap_ms"],
            published_bytes=result["published_bytes"],
            transferred_bytes=result["transferred_bytes"],
        )
        return result

    def _new_record(self, rid: str, token_ids: list[int], max_tokens: int,
                    arrival_ns: int, submit_ns: int, epoch: int) -> dict:
        return {
            "req_id": rid,
            "epoch": epoch,
            "arrival_ns": int(arrival_ns),
            "submit_ns": int(submit_ns),
            "token_ids": list(token_ids),
            "max_tokens": int(max_tokens),
            "tokens": [],
            "token_times_ns": [],
            "stage": "prefill",
            "grants": [],
            "published_bytes": 0,
            "bytes_done": 0,
            "chunks_granted": 0,
            "chunks_done": 0,
            "gather_ms_total": 0.0,
        }

    def _handle_msg(self, msg: dict, finished: list[dict]) -> None:
        rid = msg.get("req_id")
        if rid is None:
            return
        rec = self._pending.get(rid)
        if rec is None:
            return
        epoch = int(rec.get("epoch", 1))
        typ = msg.get("type")
        now = events.now_ns()
        if typ == "first_ready":
            rec["prefilled"] = msg
            rec["kv_key"] = msg.get("kv_key")
            rec["t_first_ns"] = now
            first = int(msg["first_token"])
            rec["tokens"] = [first]
            rec["token_times_ns"] = [now]
            events.emit(
                rid, epoch, "token_received", now,
                token_index=0, token=first, worker="parent",
            )
            if msg.get("need_kv") is False or rec["max_tokens"] <= 1:
                self._release_p(rec)
                rec["t_done_ns"] = now
                finished.append(self._finalize(rec))
                self._pending.pop(rid, None)
            else:
                rec["stage"] = "prepare"
                self.d_cmd.put({
                    "cmd": "prepare", "req_id": rid,
                    "epoch": epoch,
                    "prompt_token_ids": rec["token_ids"],
                    "first_token": first,
                    "n_blocks": msg["n_blocks"],
                    "num_tokens": msg.get("num_tokens"),
                    "max_tokens": rec["max_tokens"],
                })
        elif typ == "chunk_ready":
            rec["published_bytes"] = rec.get("published_bytes", 0) + int(msg.get("bytes", 0))
            rec["gather_ms_total"] = (
                rec.get("gather_ms_total", 0.0) + float(msg.get("gather_ms") or 0.0)
            )
            rec["last_slot_id"] = msg.get("slot_id")
            rec["stage"] = "import"
            self.d_cmd.put({
                "cmd": "chunk_ready", "req_id": rid, "epoch": epoch,
                "start": msg["start"], "count": msg["count"],
                "kv_key": msg["kv_key"], "bytes": msg["bytes"],
                "ts_ns": msg.get("ts_ns"),
            })
        elif typ == "grant":
            rec["grants"].append({
                "start": int(msg["start"]), "count": int(msg["count"]),
            })
            rec["chunks_granted"] = rec.get("chunks_granted", 0) + 1
            self.p_cmd.put({
                "cmd": "grant", "req_id": rid, "epoch": int(msg.get("epoch", epoch)),
                "start": int(msg["start"]), "count": int(msg["count"]),
            })
        elif typ == "chunk_done":
            rec["bytes_done"] = rec.get("bytes_done", 0) + int(msg.get("bytes", 0))
            rec["chunks_done"] = rec.get("chunks_done", 0) + 1
        elif typ == "token":
            idx = msg.get("token_index")
            expected_idx = len(rec["tokens"])
            if idx is not None and int(idx) != expected_idx:
                if int(idx) < expected_idx:
                    return
                rec["error"] = f"missing_token:{expected_idx}!={idx}"
                rec["t_done_ns"] = now
                self._release_p(rec)
                finished.append(self._finalize(rec))
                self._pending.pop(rid, None)
                return
            tok = int(msg["token"])
            rec["tokens"].append(tok)
            rec["token_times_ns"].append(now)
            rec["stage"] = "decode"
            events.emit(
                rid, epoch, "token_received", now,
                token_index=expected_idx, token=tok, worker="parent",
            )
        elif typ == "imported":
            rec["imported"] = msg
            rec["t_import_ns"] = now
            rec["stage"] = "decode"
            self._release_p(rec)
        elif typ == "done":
            rec["done"] = msg
            rec["t_done_ns"] = now
            finished.append(self._finalize(rec))
            self._pending.pop(rid, None)
        elif typ == "error":
            rec["error"] = msg.get("error", "worker_error")
            rec["t_done_ns"] = now
            self._release_p(rec)
            # If P errored mid-import, cancel D's pending import as well.
            if not rec.get("d_aborted"):
                self.d_cmd.put({
                    "cmd": "abort", "req_id": rid,
                    "epoch": epoch, "reason": rec["error"],
                })
                rec["d_aborted"] = True
            finished.append(self._finalize(rec))
            self._pending.pop(rid, None)

    def _pump(self) -> list[dict]:
        finished: list[dict] = []
        for q in (self.p_res, self.d_res):
            while True:
                try:
                    msg = q.get_nowait()
                except queue.Empty:
                    break
                self._handle_msg(msg, finished)
        return finished

    def submit(
        self,
        token_ids: list[int],
        max_tokens: int,
        *,
        arrival_ns: int | None = None,
        submit_ns: int | None = None,
        epoch: int = 1,
        slo_ttft_ms: float | None = None,
        slo_itl_ms: float | None = None,
    ) -> str:
        self._rid += 1
        rid = str(self._rid)
        now = events.now_ns()
        if submit_ns is None:
            submit_ns = now
        if arrival_ns is None:
            arrival_ns = submit_ns
        rec = self._new_record(
            rid, token_ids, max_tokens, arrival_ns, submit_ns, epoch
        )
        rec["slo_ttft_ms"] = float(
            getattr(self, "slo_ttft_ms", 1000.0)
            if slo_ttft_ms is None else slo_ttft_ms
        )
        rec["slo_itl_ms"] = float(
            getattr(self, "slo_itl_ms", 50.0)
            if slo_itl_ms is None else slo_itl_ms
        )
        self._pending[rid] = rec
        events.emit(rid, epoch, "arrive", arrival_ns, worker="parent")
        events.emit(rid, epoch, "submit", submit_ns, worker="parent")
        self.p_cmd.put({
            "cmd": "add", "req_id": rid, "epoch": epoch,
            "token_ids": list(token_ids),
            "max_tokens": int(max_tokens),
            "need_kv": int(max_tokens) > 1,
        })
        return rid

    def generate(self, token_ids: list[int], max_tokens: int) -> dict:
        now = events.now_ns()
        rid = self.submit(token_ids, max_tokens, arrival_ns=now, submit_ns=now)
        while True:
            for res in self._pump():
                if res["req_id"] == rid:
                    return res
            time.sleep(0.0002)

    def poll(self) -> list[dict]:
        """非阻塞推进状态机，返回已完成的请求结果。"""
        return self._pump()

    def abort(self, rid: str, epoch: int | None = None,
              reason: str = "aborted") -> dict | None:
        """Abort a pending request: stop D import, release P and target pages."""
        rec = self._pending.get(rid)
        if rec is None:
            return None
        rec_epoch = int(rec.get("epoch", 1))
        # A stale abort must not release/pop a newer epoch of the request.
        if epoch is not None and int(epoch) != rec_epoch:
            return None
        ep = rec_epoch
        self.d_cmd.put({"cmd": "abort", "req_id": rid, "epoch": ep, "reason": reason})
        rec["error"] = reason
        rec["t_done_ns"] = events.now_ns()
        self._release_p(rec)
        self._pending.pop(rid, None)
        return self._finalize(rec)

    def _timeout_result(
        self,
        *,
        req_id: str,
        arrival_ns: int,
        now_ns: int,
        max_tokens: int,
        prompt_len: int,
        slo_ttft_ms: float = 1000.0,
        slo_itl_ms: float = 50.0,
        error: str = "queue_timeout",
        **extra,
    ) -> dict:
        sc = score(
            arrival_ns, now_ns, [], max_tokens, error,
            ttft_limit_ms=slo_ttft_ms, itl_limit_ms=slo_itl_ms,
        )
        return {
            "req_id": req_id,
            "rid": req_id,
            "epoch": 1,
            "arrival_ns": arrival_ns,
            "submit_ns": now_ns,
            "t_done_ns": int(now_ns),
            "token_times_ns": [],
            "tokens": [],
            "error": sc["error"],
            "passed": False,
            "prompt_len": prompt_len,
            "max_tokens": max_tokens,
            **self._score_fields(sc),
            "max_itl_ms": None,
            "d_first_ms": None, "prefill_ms": None,
            "import_ms": None, "decode_ms": None,
            "total_ms": (now_ns - arrival_ns) / 1e6,
            "total_service_ms": 0.0,
            "gather_ms": None, "n_blocks": None,
            "cached_tokens": 0, "prefill_tokens": None,
            "reuse_blocks": 0, "pulled_blocks": None,
            "slot_id": None, "d_server_itl_ms": [],
            "policy": self.policy,
            "chunk_blocks": self.chunk_blocks,
            "backend": self.backend,
            "published_bytes": 0, "transferred_bytes": 0,
            "chunks_granted": 0, "chunks_done": 0,
            "grants": [],
            **extra,
        }

    def run_trace(
        self,
        trace: list[dict],
        *,
        max_inflight: int = 8,
        request_timeout_s: float = 60.0,
        slo_ttft_ms: float = 1000.0,
        slo_itl_ms: float = 50.0,
    ) -> dict:
        """Run a fixed-arrival trace; planned arrivals are never reset."""
        max_inflight = max(1, int(max_inflight))
        timeout_ns = int(float(request_timeout_s) * 1e9)
        start_ns = events.now_ns()
        items = sorted(
            [(int(r.get("arrival_ns", 0)), i, r) for i, r in enumerate(trace)],
            key=lambda x: (x[0], x[1]),
        )
        planned_abs = {
            idx: start_ns + arr for arr, idx, _ in items
        }
        results_by_idx: dict[int, dict] = {}
        pending: list[int] = []
        engine_to_idx: dict[str, int] = {}
        ptr = 0
        inflight = 0

        def annotate_result(res: dict, idx: int, timed_out: bool) -> dict:
            item = trace[idx]
            arr = planned_abs[idx]
            res["rid"] = str(item.get("rid", idx))
            res["trace_rid"] = res["rid"]
            res["index"] = idx
            res["workload"] = item.get("workload")
            res["input_len"] = len(item.get("input_ids", []))
            res["is_long"] = bool(item.get("is_long", False))
            res["trace_arrival_ns"] = int(item.get("arrival_ns", 0))
            res["planned_arrival_ns"] = arr
            res["arrival_ns"] = int(res.get("arrival_ns", arr))
            submit_ns = res.get("submit_ns")
            res["queue_wait_ms"] = max(
                0.0,
                (int(submit_ns if submit_ns is not None else arr) - arr) / 1e6,
            )
            res["warmup"] = False
            res["timed_out"] = bool(timed_out)
            return res

        while len(results_by_idx) < len(trace):
            # Harvest completed requests first so a request finishing near its
            # deadline is not falsely timed out.
            for res in self.poll():
                orig_rid = res["req_id"]
                idx = engine_to_idx.pop(orig_rid, None)
                if idx is None:
                    continue
                done_ns = _result_done_ns(res, events.now_ns())
                late = done_ns - planned_abs[idx] > timeout_ns
                annotate_result(res, idx, late)
                if late:
                    # Completed after the request deadline: do not count it
                    # as a success just because poll() harvested it late.
                    res["passed"] = False
                    if res.get("error") is None:
                        res["error"] = "request_timeout"
                results_by_idx[idx] = res
                inflight -= 1
            if len(results_by_idx) >= len(trace):
                break

            now_ns = events.now_ns()
            # Timeout requests already submitted to the inference engine:
            # abort them (cleaning P/D state) and emit a timeout result.
            for erid, idx in list(engine_to_idx.items()):
                arr = planned_abs[idx]
                if now_ns - arr <= timeout_ns:
                    continue
                item = trace[idx]
                aborted = self.abort(erid, reason="request_timeout")
                engine_to_idx.pop(erid, None)
                inflight -= 1
                if aborted is None:
                    aborted = self._timeout_result(
                        req_id=str(item.get("rid", idx)),
                        arrival_ns=arr,
                        now_ns=now_ns,
                        max_tokens=int(item.get("max_tokens", 0)),
                        prompt_len=len(item.get("input_ids", [])),
                        slo_ttft_ms=slo_ttft_ms,
                        slo_itl_ms=slo_itl_ms,
                        error="request_timeout",
                    )
                res = annotate_result(aborted, idx, True)
                res["error"] = res.get("error") or "request_timeout"
                res["passed"] = False
                results_by_idx[idx] = res

            now_ns = events.now_ns()
            while ptr < len(items) and planned_abs[items[ptr][1]] <= now_ns:
                pending.append(items[ptr][1])
                ptr += 1
            still: list[int] = []
            for idx in pending:
                item = trace[idx]
                arr = planned_abs[idx]
                if now_ns - arr > timeout_ns:
                    res = self._timeout_result(
                        req_id=str(item.get("rid", idx)),
                        arrival_ns=arr,
                        now_ns=now_ns,
                        max_tokens=int(item.get("max_tokens", 0)),
                        prompt_len=len(item.get("input_ids", [])),
                        slo_ttft_ms=slo_ttft_ms,
                        slo_itl_ms=slo_itl_ms,
                        error="queue_timeout",
                    )
                    res.update({
                        "rid": str(item.get("rid", idx)),
                        "trace_rid": str(item.get("rid", idx)),
                        "index": idx,
                        "workload": item.get("workload"),
                        "input_len": len(item.get("input_ids", [])),
                        "is_long": bool(item.get("is_long", False)),
                        "trace_arrival_ns": int(item.get("arrival_ns", 0)),
                        "planned_arrival_ns": arr,
                        "queue_wait_ms": (now_ns - arr) / 1e6,
                        "warmup": False,
                        "timed_out": True,
                    })
                    results_by_idx[idx] = res
                    continue
                if inflight >= max_inflight:
                    still.append(idx)
                    continue
                rid = self.submit(
                    item["input_ids"], int(item["max_tokens"]),
                    arrival_ns=arr, submit_ns=now_ns,
                    slo_ttft_ms=slo_ttft_ms, slo_itl_ms=slo_itl_ms,
                )
                engine_to_idx[rid] = idx
                inflight += 1
            pending = still
            if len(results_by_idx) >= len(trace):
                break
            time.sleep(0.0005)
        wall = (events.now_ns() - start_ns) / 1e9
        results = [results_by_idx[i] for i in range(len(trace))]
        ok = [r for r in results if r.get("error") is None]
        passed = [r for r in results if r.get("passed")]
        ttfts = [r["ttft_ms"] for r in results if r.get("ttft_ms") is not None]
        service_ttfts = [
            r["service_ttft_ms"] for r in results
            if r.get("service_ttft_ms") is not None
        ]
        first_gaps = [
            r["first_gap_ms"] for r in results
            if r.get("first_gap_ms") is not None
        ]
        steady_itls = [
            x for r in results for x in (r.get("steady_itl_ms") or [])
        ]
        itls = [x for r in results for x in (r.get("itl_ms") or [])]
        out_tokens = sum(len(r.get("tokens", [])) for r in results)
        timeout_count = sum(1 for r in results if r.get("timed_out"))
        return {
            "metric_version": "stream-v2",
            "num_requests": len(trace),
            "wall_s": wall,
            "request_timeout_s": request_timeout_s,
            "max_inflight": max_inflight,
            "slo_ttft_ms": slo_ttft_ms,
            "slo_itl_ms": slo_itl_ms,
            "goodput_req_s": len(passed) / wall if wall else None,
            "request_throughput": len(ok) / wall if wall else None,
            "output_tok_s": out_tokens / wall if wall else None,
            "ttft_p50_ms": percentile(ttfts, 0.50),
            "ttft_p99_ms": percentile(ttfts, 0.99),
            "service_ttft_p50_ms": percentile(service_ttfts, 0.50),
            "service_ttft_p99_ms": percentile(service_ttfts, 0.99),
            "first_gap_p50_ms": percentile(first_gaps, 0.50),
            "first_gap_p99_ms": percentile(first_gaps, 0.99),
            "itl_p50_ms": percentile(itls, 0.50),
            "itl_p99_ms": percentile(itls, 0.99),
            "itl_p99_9_ms": percentile(itls, 0.999),
            "steady_itl_p50_ms": percentile(steady_itls, 0.50),
            "steady_itl_p99_ms": percentile(steady_itls, 0.99),
            "slo_pass": len(passed),
            "completed": len(ok),
            "errors": len(results) - len(ok),
            "timeout_requests": timeout_count,
            "counts": {
                "planned": len(trace),
                "completed": len(ok),
                "failed": len(results) - len(ok),
                "timeouts": timeout_count,
                "passed": len(passed),
                "warmup_included": 0,
            },
            "policy": self.policy,
            "chunk_blocks": self.chunk_blocks,
            "backend": self.backend,
            "slots": self.slots,
            "p_ready": self.p_ready,
            "d_ready": self.d_ready,
            "results": results,
        }

    def run_workload(
        self,
        prompts: list[list[int]],
        max_tokens: int,
        qps: float,
        max_inflight: int = 8,
        slo_ttft_ms: float = 1000.0,
        slo_itl_ms: float = 50.0,
        seed: int = 0,
        request_timeout_s: float = 60.0,
    ) -> dict:
        import random

        rng = random.Random(seed)
        arrivals, t = [], 0.0
        for _ in prompts:
            t += rng.expovariate(qps) if qps > 0 else 0.0
            arrivals.append(t)

        start_ns = events.now_ns()
        arrivals_ns = [start_ns + int(a * 1e9) for a in arrivals]
        timeout_ns = int(request_timeout_s * 1e9)
        submitted = 0
        inflight = 0
        active: dict[str, dict] = {}
        results: list[dict] = []
        while len(results) < len(prompts):
            # Harvest completed requests first so near-deadline completions
            # are not misclassified as timeouts.
            for res in self.poll():
                rid = res.get("req_id")
                info = active.pop(rid, None)
                if info is not None:
                    inflight -= 1
                    done_ns = _result_done_ns(res, events.now_ns())
                    late = done_ns - info["arrival_ns"] > timeout_ns
                    res["timed_out"] = bool(late)
                    if late:
                        # Same boundary rule as run_trace: a request that
                        # crossed its deadline before poll() collected it is
                        # a timeout, not a success.
                        res["passed"] = False
                        if res.get("error") is None:
                            res["error"] = "request_timeout"
                results.append(res)

            now_ns = events.now_ns()
            # Timeout requests already submitted to the engine; abort cleans
            # up P/D state instead of leaving the benchmark waiting forever.
            for rid, info in list(active.items()):
                if now_ns - info["arrival_ns"] <= timeout_ns:
                    continue
                aborted = self.abort(rid, reason="request_timeout")
                active.pop(rid, None)
                inflight -= 1
                if aborted is None:
                    aborted = self._timeout_result(
                        req_id=rid,
                        arrival_ns=info["arrival_ns"],
                        now_ns=now_ns,
                        max_tokens=info["max_tokens"],
                        prompt_len=info["prompt_len"],
                        slo_ttft_ms=slo_ttft_ms,
                        slo_itl_ms=slo_itl_ms,
                        error="request_timeout",
                    )
                aborted["error"] = aborted.get("error") or "request_timeout"
                aborted["passed"] = False
                aborted["timed_out"] = True
                results.append(aborted)

            now_ns = events.now_ns()
            now = (now_ns - start_ns) / 1e9
            while (
                submitted < len(prompts)
                and arrivals[submitted] <= now
                and inflight < max_inflight
            ):
                arrival_ns = arrivals_ns[submitted]
                if now_ns - arrival_ns > timeout_ns:
                    rid = f"timeout-{submitted}"
                    sc = score(
                        arrival_ns, now_ns, [], max_tokens, "queue_timeout",
                        ttft_limit_ms=slo_ttft_ms,
                        itl_limit_ms=slo_itl_ms,
                    )
                    res = {
                        "req_id": rid, "epoch": 1,
                        "arrival_ns": arrival_ns, "submit_ns": now_ns,
                        "token_times_ns": [], "tokens": [],
                        "error": sc["error"], "passed": False,
                        "prompt_len": len(prompts[submitted]),
                        "max_tokens": max_tokens,
                        **self._score_fields(sc),
                        "d_first_ms": None, "prefill_ms": None,
                        "import_ms": None, "decode_ms": None,
                        "total_ms": (now_ns - arrival_ns) / 1e6,
                        "total_service_ms": 0.0,
                        "timed_out": True,
                        "gather_ms": None, "n_blocks": None,
                        "cached_tokens": 0, "prefill_tokens": None,
                        "reuse_blocks": 0, "pulled_blocks": None,
                        "slot_id": None, "d_server_itl_ms": [],
                        "policy": self.policy,
                        "chunk_blocks": self.chunk_blocks,
                        "backend": self.backend,
                        "published_bytes": 0, "transferred_bytes": 0,
                        "chunks_granted": 0, "chunks_done": 0,
                        "grants": [],
                    }
                    events.emit(rid, 1, "error", now_ns,
                                worker="parent", error="queue_timeout")
                    results.append(res)
                    submitted += 1
                    continue
                rid = self.submit(
                    prompts[submitted], max_tokens,
                    arrival_ns=arrival_ns, submit_ns=now_ns,
                    slo_ttft_ms=slo_ttft_ms, slo_itl_ms=slo_itl_ms,
                )
                active[rid] = {
                    "arrival_ns": arrival_ns,
                    "max_tokens": max_tokens,
                    "prompt_len": len(prompts[submitted]),
                }
                submitted += 1
                inflight += 1
            if len(results) < len(prompts):
                now_ns2 = events.now_ns()
                now2 = (now_ns2 - start_ns) / 1e9
                if inflight == 0 and submitted < len(prompts):
                    next_arrival = arrivals[submitted]
                    sleep_s = min(0.01, max(0.0005, next_arrival - now2))
                    time.sleep(sleep_s)
                else:
                    time.sleep(0.0005)
        wall = (events.now_ns() - start_ns) / 1e9

        ok = [r for r in results if r.get("error") is None]
        passed = [r for r in results if r.get("passed")]
        ttfts = [r["ttft_ms"] for r in results if r.get("ttft_ms") is not None]
        service_ttfts = [
            r["service_ttft_ms"] for r in results
            if r.get("service_ttft_ms") is not None
        ]
        first_gaps = [
            r["first_gap_ms"] for r in ok
            if r.get("first_gap_ms") is not None
        ]
        seconds = [
            r["second_ms"] for r in ok if r.get("second_ms") is not None
        ]
        steady_itls = [
            x for r in ok for x in (r.get("steady_itl_ms") or [])
        ]
        itls = [x for r in ok for x in (r.get("itl_ms") or [])]
        imports = [r["import_ms"] for r in results if r.get("import_ms") is not None]
        totals = [r["total_ms"] for r in results]
        good = len(passed)
        timeout_count = sum(
            1 for r in results if "timeout" in (r.get("error") or "")
        )
        out_tokens = sum(len(r["tokens"]) for r in results)
        return {
            "metric_version": "stream-v2",
            "num_requests": len(prompts),
            "wall_s": wall,
            "qps_target": qps,
            "max_inflight": max_inflight,
            "request_timeout_s": request_timeout_s,
            "slo_ttft_ms": slo_ttft_ms,
            "slo_itl_ms": slo_itl_ms,
            "goodput_req_s": good / wall if wall else None,
            "request_throughput": len(ok) / wall if wall else None,
            "output_tok_s": out_tokens / wall if wall else None,
            "ttft_p50_ms": percentile(ttfts, 0.50),
            "ttft_p99_ms": percentile(ttfts, 0.99),
            "service_ttft_p50_ms": percentile(service_ttfts, 0.50),
            "service_ttft_p99_ms": percentile(service_ttfts, 0.99),
            "first_gap_p50_ms": percentile(first_gaps, 0.50),
            "first_gap_p99_ms": percentile(first_gaps, 0.99),
            "second_token_p50_ms": percentile(seconds, 0.50),
            "second_token_p99_ms": percentile(seconds, 0.99),
            "itl_p50_ms": percentile(itls, 0.50),
            "itl_p99_ms": percentile(itls, 0.99),
            "itl_p99_9_ms": percentile(itls, 0.999),
            "steady_itl_p50_ms": percentile(steady_itls, 0.50),
            "steady_itl_p99_ms": percentile(steady_itls, 0.99),
            "slo_pass": good,
            "completed": len(ok),
            "errors": len(results) - len(ok),
            "timeout_requests": timeout_count,
            "import_ms_mean": sum(imports) / len(imports) if imports else None,
            "import_share": (
                sum(imports) / sum(totals) if imports and sum(totals) else None
            ),
            "policy": self.policy,
            "chunk_blocks": self.chunk_blocks,
            "backend": self.backend,
            "slots": self.slots,
            "p_ready": self.p_ready,
            "d_ready": self.d_ready,
            "results": results,
        }

    def close(self) -> None:
        for cmd_q, proc in ((self.p_cmd, self.p_proc), (self.d_cmd, self.d_proc)):
            try:
                cmd_q.put({"cmd": "stop"})
            except Exception:
                pass
        for proc in (self.p_proc, self.d_proc):
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        if self.event_log:
            events.close()


def cfg_dict(config: Config) -> dict:
    from dataclasses import fields
    data = {f.name: getattr(config, f.name) for f in fields(config)}
    data.pop("hf_config", None)
    return data
