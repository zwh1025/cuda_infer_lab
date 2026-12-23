"""Task 4/5 experiments: chunk integrity, whole-vs-chunk FIFO, RR long-short.

Usage (server, repo root):
  python nanovllm-pd/exp_chunk_v1.py --scenario correctness --out-dir ...
  python nanovllm-pd/exp_chunk_v1.py --scenario latency --policy fifo --chunk-blocks 0 ...
  python nanovllm-pd/exp_chunk_v1.py --scenario latency --policy fifo --chunk-blocks 2 ...
  python nanovllm-pd/exp_chunk_v1.py --scenario long_short --policy rr --chunk-blocks 2 ...
  python nanovllm-pd/exp_chunk_v1.py --scenario abort_next --policy fifo --chunk-blocks 2 ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for p in (ROOT / "vllm-lab", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

import pd_common as pd  # noqa: E402
from pd_engine import DEFAULT_MODEL, PDEngine  # noqa: E402


def read_events(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def events_by_rid(evs: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for e in evs:
        out.setdefault(str(e.get("rid")), []).append(e)
    return out


def check_request_events(evs: list[dict], rid: str, n_blocks: int,
                         block_bytes: int, chunk_blocks: int,
                         backend: str) -> dict:
    recs = [e for e in evs if str(e.get("rid")) == rid]
    by_name: dict[str, list[dict]] = {}
    for e in recs:
        by_name.setdefault(e["event"], []).append(e)
    expected_bytes = n_blocks * block_bytes
    publish_bytes = sum(int(e.get("bytes", 0)) for e in by_name.get("publish", []))
    d2h_bytes = sum(int(e.get("bytes", 0)) for e in by_name.get("d2h_done", []))
    recv_ok = [e for e in by_name.get("recv_end", []) if e.get("ok")]
    recv_bytes = sum(int(e.get("bytes", 0)) for e in recv_ok)
    scatter_bytes = sum(int(e.get("bytes", 0)) for e in by_name.get("scatter_done", []))
    h2d_bytes = sum(int(e.get("bytes", 0)) for e in by_name.get("h2d_done", []))
    reserve = len(by_name.get("slot_reserve", []))
    release = len(by_name.get("slot_release", []))
    grants = [
        (int(e.get("chunk_start", -1)), int(e.get("chunk_count", -1)))
        for e in by_name.get("grant", [])
    ]
    grants = sorted(grants)
    cover: list[int] = []
    for s, c in grants:
        cover.extend(range(s, s + c))
    coverage_ok = (cover == list(range(n_blocks)))
    max_chunk = max((c for _, c in grants), default=0)
    chunk_bound_ok = (
        max_chunk <= chunk_blocks if chunk_blocks > 0 else len(grants) <= 1
    )
    # per-chunk event order
    order_ok = True
    for e in by_name.get("pack_begin", []):
        pass
    # compare first occurrences to ensure first_ready <= grant <= pack_begin <= publish <= recv_begin
    def first_ts(name):
        vals = by_name.get(name) or []
        return min(e["ts_ns"] for e in vals) if vals else None

    order_ok = True
    for a, b in [
        ("first_ready", "grant"), ("grant", "pack_begin"),
        ("pack_begin", "pack_end"), ("pack_end", "d2h_done"),
        ("d2h_done", "publish"), ("publish", "recv_begin"),
        ("recv_begin", "recv_end"), ("recv_end", "h2d_done"),
        ("h2d_done", "scatter_done"), ("scatter_done", "decode_ready"),
    ]:
        ta, tb = first_ts(a), first_ts(b)
        if ta is None or tb is None or ta > tb:
            order_ok = False
    return {
        "rid": rid,
        "n_blocks": n_blocks,
        "expected_bytes": expected_bytes,
        "publish_bytes": publish_bytes,
        "d2h_bytes": d2h_bytes,
        "recv_bytes": recv_bytes,
        "h2d_bytes": h2d_bytes,
        "scatter_bytes": scatter_bytes,
        "bytes_ok": all(
            x == expected_bytes
            for x in (publish_bytes, d2h_bytes, recv_bytes, h2d_bytes, scatter_bytes)
        ),
        "slot_reserve": reserve,
        "slot_release": release,
        "slot_balanced": reserve == release and reserve >= 1,
        "grants": grants,
        "coverage_ok": coverage_ok,
        "chunk_bound_ok": chunk_bound_ok,
        "order_ok": order_ok,
        "backend": backend,
    }


def make_engine(args, event_log: Path):
    return PDEngine(
        model=args.model,
        block_size=64,
        p_blocks=args.p_blocks,
        d_blocks=args.d_blocks,
        p_batch_tokens=4096,
        max_model_len=4096,
        p_num_seqs=8,
        d_num_seqs=16,
        transfer_port=args.transfer_port,
        p_device=args.p_device,
        d_device=args.d_device,
        strict_greedy=True,
        event_log=str(event_log),
        slots=args.slots,
        policy=args.policy,
        chunk_blocks=args.chunk_blocks,
        backend=args.backend,
        transfer_timeout_s=args.transfer_timeout,
    )


def dump_results(out_dir: Path, results: list[dict]):
    with (out_dir / "requests.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def scenario_correctness(args, out_dir: Path, engine, event_log: Path):
    ref_path = Path(args.reference)
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    items = ref["prompts"]
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    outputs = [int(x) for x in args.outputs.split(",") if x.strip()]
    results = []
    checks = []
    all_match = True
    for item in items:
        if int(item["length"]) not in lengths:
            continue
        prompt = item["prompt"]
        ref_tokens = item["token_ids"]
        for out_len in outputs:
            r = engine.generate(prompt, out_len)
            results.append(r)
            match = r["tokens"] == ref_tokens[:out_len]
            all_match &= match
            n_blocks = r.get("n_blocks") or 0
            expect_bytes = n_blocks * int(engine.p_ready["block_bytes"])
            if out_len == 1:
                bytes_ok = (
                    r["published_bytes"] == 0
                    and r["transferred_bytes"] == 0
                )
            else:
                bytes_ok = (
                    r["published_bytes"] == expect_bytes
                    and r["transferred_bytes"] == expect_bytes
                )
            grants = r.get("grants", [])
            grants_sorted = sorted((g["start"], g["count"]) for g in grants)
            cover = []
            for s, c in grants_sorted:
                cover.extend(range(s, s + c))
            if out_len == 1:
                grants_ok = len(grants) == 0
            else:
                grants_ok = cover == list(range(r.get("n_blocks") or 0))
            if args.chunk_blocks > 0:
                chunk_ok = all(g["count"] <= args.chunk_blocks for g in grants)
            else:
                chunk_ok = len(grants) <= 1
            ev_check = check_request_events(
                read_events(event_log), r["req_id"], r.get("n_blocks") or 0,
                int(engine.p_ready["block_bytes"]), args.chunk_blocks,
                args.backend,
            ) if out_len > 1 else None
            row = {
                "length": int(item["length"]), "out_len": out_len,
                "rid": r["req_id"], "match": match,
                "error": r["error"], "tokens": r["tokens"],
                "n_blocks": r.get("n_blocks"),
                "bytes": r.get("transferred_bytes"),
                "bytes_ok": bytes_ok, "grants_ok": grants_ok,
                "chunk_ok": chunk_ok,
                "grants": grants,
                "event_check": ev_check,
                "ttft_ms": r["ttft_ms"],
                "first_gap_ms": r["first_gap_ms"],
                "import_ms": r["import_ms"],
            }
            checks.append(row)
            print(
                f"[correctness] L={item['length']} out={out_len} match={match} "
                f"err={r['error']} blocks={r.get('n_blocks')} "
                f"bytes_ok={bytes_ok} grants_ok={grants_ok}",
                flush=True,
            )
    summary = {
        "scenario": "correctness",
        "policy": args.policy,
        "chunk_blocks": args.chunk_blocks,
        "backend": args.backend,
        "all_match": all_match,
        "all_checks": all(
            (c["match"] and c["error"] is None and c["bytes_ok"]
             and c["grants_ok"] and c["chunk_ok"]
             and (c["event_check"] is None or (
                 c["event_check"]["bytes_ok"]
                 and c["event_check"]["slot_balanced"]
                 and c["event_check"]["coverage_ok"]
                 and c["event_check"]["chunk_bound_ok"]
                 and c["event_check"]["order_ok"])))
            for c in checks
        ),
        "checks": checks,
    }
    (out_dir / "verify.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    dump_results(out_dir, results)
    print(json.dumps({k: v for k, v in summary.items() if k != "checks"},
                     indent=2, ensure_ascii=False))


def scenario_latency(args, out_dir: Path, engine, event_log: Path):
    prompts = pd.build_prompt_list(
        [args.prompt_len] * args.num_requests, seed=args.seed, unique_first=True
    )
    results = []
    checks = []
    for i, prompt in enumerate(prompts):
        r = engine.generate(prompt, args.output_len)
        results.append(r)
        if args.check_events:
            chk = check_request_events(
                read_events(event_log), r["req_id"], r.get("n_blocks") or 0,
                int(engine.p_ready["block_bytes"]), args.chunk_blocks,
                args.backend,
            )
            checks.append(chk)
        print(
            f"[latency] {i + 1}/{len(prompts)} err={r['error']} "
            f"ttft={r['ttft_ms']:.1f} first_gap={r['first_gap_ms']} "
            f"import={r['import_ms']} chunks={r['chunks_done']}",
            flush=True,
        )
    summary = {
        "scenario": "latency",
        "policy": args.policy,
        "chunk_blocks": args.chunk_blocks,
        "backend": args.backend,
        "slots": args.slots,
        "num_requests": len(results),
        "errors": sum(1 for r in results if r["error"] is not None),
        "events_checks_all": all(
            c["bytes_ok"] and c["slot_balanced"] and c["coverage_ok"]
            and c["chunk_bound_ok"] and c["order_ok"] for c in checks
        ) if checks else None,
        "event_checks": checks,
        "tokens_match_first": all(
            r["tokens"] == results[0]["tokens"] for r in results
        ) if results else None,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    dump_results(out_dir, results)
    print(json.dumps({k: v for k, v in summary.items() if k != "event_checks"},
                     indent=2, ensure_ascii=False))


def _poll_until(engine, done_rids, timeout_s=60.0, extra_store=None):
    deadline = time.time() + timeout_s
    found = {}
    while time.time() < deadline:
        for res in engine.poll():
            found[res["req_id"]] = res
        if all(rid in found for rid in done_rids):
            break
        time.sleep(0.0005)
    return found


def scenario_long_short(args, out_dir: Path, engine, event_log: Path):
    prompts = pd.build_prompt_list([512, 64], seed=args.seed, unique_first=True)
    long_prompt, short_prompt = prompts
    now = time.perf_counter_ns()
    rid_a = engine.submit(long_prompt, 8, arrival_ns=now, submit_ns=now)
    rid_b = engine.submit(short_prompt, 8, arrival_ns=now, submit_ns=now)
    results = _poll_until(engine, {rid_a, rid_b}, timeout_s=90)
    evs = read_events(event_log)
    grants = sorted(
        [
            {
                "ts_ns": e["ts_ns"], "rid": str(e["rid"]),
                "start": int(e.get("chunk_start", -1)),
                "count": int(e.get("chunk_count", -1)),
                "bytes": int(e.get("bytes", 0)),
            }
            for e in evs if e.get("event") == "grant"
        ],
        key=lambda x: x["ts_ns"],
    )
    rid_to_tag = {rid_a: "A_long_512", rid_b: "B_short_64"}
    grant_seq = [
        [rid_to_tag.get(g["rid"], g["rid"]), g["start"], g["count"], g["bytes"]]
        for g in grants
    ]
    block_bytes = int(engine.p_ready["block_bytes"])
    summary = {
        "scenario": "long_short",
        "policy": args.policy,
        "chunk_blocks": args.chunk_blocks,
        "backend": args.backend,
        "rids": rid_to_tag,
        "grant_sequence": grant_seq,
        "request_order": [rid_to_tag.get(r["req_id"], r["req_id"]) for r in results.values()],
        "errors": {rid_to_tag.get(k, k): v["error"] for k, v in results.items()},
        "bytes_expected": {"A_long_512": 8 * block_bytes, "B_short_64": 1 * block_bytes},
        "bytes_actual": {
            rid_to_tag.get(k, k): v.get("transferred_bytes", 0)
            for k, v in results.items()
        },
        "results": list(results.values()),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    dump_results(out_dir, list(results.values()))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"},
                     indent=2, ensure_ascii=False))


def scenario_abort_next(args, out_dir: Path, engine, event_log: Path):
    prompts = pd.build_prompt_list([512, 64, 448], seed=args.seed + 5,
                                   unique_first=True)
    long_prompt, short_prompt, next_prompt = prompts
    now = time.perf_counter_ns()
    rid_a = engine.submit(long_prompt, 16, arrival_ns=now, submit_ns=now)
    aborted = None
    # wait until at least one chunk for A has actually completed, then abort
    # mid-request so partial ImportState / slot leases / target pages must drain.
    deadline = time.time() + 60
    while time.time() < deadline:
        engine.poll()
        evs = read_events(event_log)
        if any(e.get("event") == "chunk_ack" and str(e.get("rid")) == rid_a for e in evs):
            aborted = engine.abort(rid_a, reason="simulated_disconnect")
            break
        time.sleep(0.001)
    next_rid = engine.submit(next_prompt, 8)
    short_rid = engine.submit(short_prompt, 8)
    found = _poll_until(engine, {next_rid, short_rid}, timeout_s=90)
    evs = read_events(event_log)
    slot_res = [e for e in evs if e.get("event") == "slot_reserve"
                and str(e.get("rid")) == rid_a]
    slot_rel = [e for e in evs if e.get("event") == "slot_release"
                and str(e.get("rid")) == rid_a]
    next_res = found.get(next_rid)
    short_res = found.get(short_rid)
    # Missing results must not be counted as success.
    next_ok = bool(
        next_res is not None
        and next_res.get("error") is None
        and len(next_res.get("tokens", [])) == 8
    )
    short_ok = bool(
        short_res is not None
        and short_res.get("error") is None
        and len(short_res.get("tokens", [])) == 8
    )
    summary = {
        "scenario": "abort_next",
        "policy": args.policy,
        "chunk_blocks": args.chunk_blocks,
        "rid_aborted": rid_a,
        "abort_triggered": aborted is not None,
        "aborted_result": aborted,
        "next_rid": next_rid,
        "short_rid": short_rid,
        "next_ok": next_ok,
        "next_error": (
            next_res.get("error") if next_res is not None else "missing_result"
        ),
        "next_tokens": (
            next_res.get("tokens", []) if next_res is not None else []
        ),
        "short_ok": short_ok,
        "short_error": (
            short_res.get("error") if short_res is not None else "missing_result"
        ),
        "short_tokens": (
            short_res.get("tokens", []) if short_res is not None else []
        ),
        "missing_results": [
            rid for rid in (next_rid, short_rid) if rid not in found
        ],
        "aborted_slot_reserve": len(slot_res),
        "aborted_slot_release": len(slot_rel),
        "aborted_slot_balanced": len(slot_res) == len(slot_rel),
        "results": list(found.values()),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    dump_results(out_dir, list(found.values()))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"},
                     indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True,
                    choices=["correctness", "latency", "long_short", "abort_next"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--p-device", type=int, default=0)
    ap.add_argument("--d-device", type=int, default=1)
    ap.add_argument("--policy", choices=["fifo", "rr"], default="fifo")
    ap.add_argument("--chunk-blocks", type=int, default=0)
    ap.add_argument("--backend", choices=["torch", "cuda"], default="torch")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--p-blocks", type=int, default=128)
    ap.add_argument("--d-blocks", type=int, default=128)
    ap.add_argument("--transfer-port", type=int, default=14930)
    ap.add_argument("--transfer-timeout", type=float, default=30.0)
    ap.add_argument("--reference", default=str(
        ROOT / "reports/dual-4090-a/20261221-task2-tokens/reference.json"
    ))
    ap.add_argument("--lengths", default="63,64,65,128,1000,2048,3072")
    ap.add_argument("--outputs", default="1,2,16")
    ap.add_argument("--prompt-len", type=int, default=448)
    ap.add_argument("--output-len", type=int, default=24)
    ap.add_argument("--num-requests", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--check-events", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    event_log = out_dir / "events.jsonl"
    if event_log.exists():
        event_log.unlink()
    engine = make_engine(args, event_log)
    try:
        if args.scenario == "correctness":
            scenario_correctness(args, out_dir, engine, event_log)
        elif args.scenario == "latency":
            scenario_latency(args, out_dir, engine, event_log)
        elif args.scenario == "long_short":
            scenario_long_short(args, out_dir, engine, event_log)
        elif args.scenario == "abort_next":
            scenario_abort_next(args, out_dir, engine, event_log)
    finally:
        engine.close()
    (out_dir / "meta.json").write_text(
        json.dumps({
            "args": vars(args),
            "p_ready": engine.p_ready,
            "d_ready": engine.d_ready,
            "event_count": len(read_events(event_log)),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
