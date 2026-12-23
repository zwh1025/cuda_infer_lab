"""V0 阶段实验（任务 3）：冷/热 7 块对照 + 空载/4/8 已有流注入。

用法（在双卡服务器上，仓库根目录）:
    python nanovllm-pd/exp_v0_stages.py \
        --out-dir reports/dual-4090-a/20261221-task3-v0 \
        --p-device 0 --d-device 1 --cold-hot-repeats 30 --group-repeats 30
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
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


def read_events_tolerant(path: Path) -> list[dict]:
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


def pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    import math
    i = min(len(s), max(1, int(math.ceil(q * len(s)))))
    return s[i - 1]


def stage_breakdown(event_path: Path, results: list[dict]) -> list[dict]:
    evs = read_events_tolerant(event_path)
    by_rid: dict[str, list[dict]] = {}
    for e in evs:
        by_rid.setdefault(str(e.get("rid")), []).append(e)
    rows = []
    for r in results:
        rid = str(r["req_id"])
        recs = by_rid.get(rid, [])
        first_ts: dict[str, int] = {}
        for e in recs:
            name = e.get("event")
            if name == "token_received" and e.get("token_index", 0) != 0:
                first_ts.setdefault("token_1", e["ts_ns"])
            else:
                first_ts.setdefault(name, e["ts_ns"])
        def dur(a, b):
            if a in first_ts and b in first_ts:
                return (first_ts[b] - first_ts[a]) / 1e6
            return None
        row = {
            "req_id": rid,
            "prompt_len": r.get("prompt_len"),
            "n_blocks": r.get("n_blocks"),
            "ttft_ms": r.get("ttft_ms"),
            "service_ttft_ms": r.get("service_ttft_ms"),
            "first_gap_ms": r.get("first_gap_ms"),
            "second_ms": r.get("second_ms"),
            "passed": r.get("passed"),
            "error": r.get("error"),
            "import_ms": r.get("import_ms"),
            "pack_ms": dur("pack_begin", "pack_end"),
            "d2h_ms": dur("pack_end", "d2h_done"),
            "publish_to_grant_ms": dur("publish", "grant"),
            "grant_to_enqueue_ms": dur("grant", "import_enqueue"),
            "queue_wait_ms": dur("import_enqueue", "recv_begin"),
            "recv_ms": dur("recv_begin", "recv_end"),
            "recv_end_to_h2d_ms": dur("recv_end", "h2d_done"),
            "h2d_to_scatter_ms": dur("h2d_done", "scatter_done"),
            "scatter_to_decode_ready_ms": dur("scatter_done", "decode_ready"),
            "decode_ready_to_token1_ms": dur("decode_ready", "token_1"),
            "first_ready_to_publish_ms": dur("first_ready", "publish"),
            "first_ready_to_token1_ms": dur("first_ready", "token_1"),
            "slot_id": r.get("slot_id"),
        }
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    def vals(key):
        return [x[key] for x in rows if x.get(key) is not None]

    keys = [
        "ttft_ms", "service_ttft_ms", "first_gap_ms", "second_ms",
        "import_ms", "pack_ms", "d2h_ms", "publish_to_grant_ms",
        "grant_to_enqueue_ms", "queue_wait_ms", "recv_ms",
        "recv_end_to_h2d_ms", "h2d_to_scatter_ms",
        "scatter_to_decode_ready_ms", "decode_ready_to_token1_ms",
        "first_ready_to_publish_ms", "first_ready_to_token1_ms",
    ]
    out = {
        "n": len(rows),
        "passed": sum(1 for r in rows if r.get("passed")),
        "errors": sum(1 for r in rows if r.get("error")),
    }
    for k in keys:
        v = vals(k)
        out[k] = {
            "mean": statistics.fmean(v) if v else None,
            "p50": pct(v, 0.5),
            "p95": pct(v, 0.95),
            "p99": pct(v, 0.99),
            "max": max(v) if v else None,
        }
    return out


def wait_until_event(path: Path, rids: list[str], event: str, engine,
                     finished_out: dict | None = None,
                     timeout_s: float = 90.0):
    wanted = set(rids)
    deadline = time.time() + timeout_s
    seen: set[str] = set()
    while time.time() < deadline:
        # Parent must keep pumping: published -> grant -> D import only happens
        # inside poll().
        for res in engine.poll():
            if finished_out is not None:
                finished_out[str(res["req_id"])] = res
        seen = {
            str(e.get("rid")) for e in read_events_tolerant(path)
            if e.get("event") == event and str(e.get("rid")) in wanted
        }
        if wanted.issubset(seen):
            return True, len(seen)
        time.sleep(0.01)
    return False, len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--p-device", type=int, default=0)
    ap.add_argument("--d-device", type=int, default=1)
    ap.add_argument("--cold-hot-repeats", type=int, default=30)
    ap.add_argument("--group-repeats", type=int, default=30)
    ap.add_argument("--active-output-len", type=int, default=1536)
    ap.add_argument("--target-prompt-len", type=int, default=448)  # 7 blocks
    ap.add_argument("--target-output-len", type=int, default=24)
    ap.add_argument("--d-blocks", type=int, default=256)
    ap.add_argument("--p-blocks", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    event_log = out_dir / "events.jsonl"
    if event_log.exists():
        event_log.unlink()

    def make_prompts(lengths, seed_offset=0):
        return pd.build_prompt_list(
            lengths, seed=args.seed + seed_offset, unique_first=True
        )

    engine = PDEngine(
        model=args.model,
        block_size=64,
        p_blocks=args.p_blocks,
        d_blocks=args.d_blocks,
        p_batch_tokens=4096,
        max_model_len=4096,
        p_num_seqs=8,
        d_num_seqs=16,
        transfer_port=14920,
        p_device=args.p_device,
        d_device=args.d_device,
        strict_greedy=True,
        event_log=str(event_log),
        slots=1,
    )

    all_results = []
    tag_by_rid: dict[str, str] = {}
    groups: dict[str, list[dict]] = {}
    try:
        # ---- cold / hot: same 7-block shape (448 tokens / 24 output)
        prompts = make_prompts(
            [args.target_prompt_len] * (1 + args.cold_hot_repeats), seed_offset=1
        )
        cold_prompt = prompts[0]
        t_cold0 = time.time()
        cold = engine.generate(cold_prompt, args.target_output_len)
        cold["wall_s"] = time.time() - t_cold0
        tag_by_rid[cold["req_id"]] = "cold"
        all_results.append(cold)
        groups["cold"] = [cold]
        print(f"[cold] rid={cold['req_id']} ttft={cold['ttft_ms']:.1f} "
              f"first_gap={cold['first_gap_ms']} total={cold['total_ms']:.1f}",
              flush=True)

        hot = []
        for i, p in enumerate(prompts[1:]):
            r = engine.generate(p, args.target_output_len)
            tag_by_rid[r["req_id"]] = "hot"
            all_results.append(r)
            hot.append(r)
            if (i + 1) % 10 == 0:
                print(f"[hot] {i + 1}/{args.cold_hot_repeats}", flush=True)
        groups["hot"] = hot

        # ---- 7-block injection with 0 / 4 / 8 existing decode streams
        for n_active in (0, 4, 8):
            group = f"active{n_active}"
            active_rids = []
            active_results = {}
            target_results = []
            if n_active > 0:
                active_prompts = make_prompts(
                    [128] * n_active, seed_offset=100 * n_active
                )
                for p in active_prompts:
                    active_rids.append(
                        engine.submit(p, args.active_output_len)
                    )
                ok, seen = wait_until_event(
                    event_log, active_rids, "decode_ready", engine,
                    finished_out=active_results, timeout_s=90,
                )
                print(f"[{group}] active decode_ready {seen}/{n_active} ok={ok}",
                      flush=True)
            target_prompts = make_prompts(
                [args.target_prompt_len] * args.group_repeats,
                seed_offset=1000 + 100 * n_active,
            )
            for i, p in enumerate(target_prompts):
                rid = engine.submit(p, args.target_output_len)
                while True:
                    for res in engine.poll():
                        rr = str(res["req_id"])
                        if rr in active_rids:
                            active_results[rr] = res
                        else:
                            target_results.append(res)
                    if any(r["req_id"] == rid for r in target_results):
                        break
                    time.sleep(0.0005)
                if (i + 1) % 10 == 0:
                    print(f"[{group}] target {i + 1}/{args.group_repeats}",
                          flush=True)
            # Wait for existing streams to finish so next group starts clean.
            deadline = time.time() + 180
            while len(active_results) < len(active_rids) and time.time() < deadline:
                for res in engine.poll():
                    rr = str(res["req_id"])
                    if rr in active_rids:
                        active_results[rr] = res
                    else:
                        target_results.append(res)
                time.sleep(0.002)
            for res in target_results:
                tag_by_rid[res["req_id"]] = group
            for rid, res in active_results.items():
                tag_by_rid[rid] = f"{group}-active"
            all_results.extend(target_results)
            all_results.extend(active_results.values())
            groups[group] = target_results
            print(f"[{group}] done targets={len(target_results)} "
                  f"active_done={len(active_results)}/{len(active_rids)}",
                  flush=True)
    finally:
        engine.close()

    # ---- write raw results and event-derived stages
    with (out_dir / "requests.jsonl").open("w", encoding="utf-8") as f:
        for r in all_results:
            r = dict(r)
            r["tag"] = tag_by_rid.get(str(r["req_id"]), "unknown")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stages_all = stage_breakdown(event_log, all_results)
    with (out_dir / "stages.jsonl").open("w", encoding="utf-8") as f:
        for row in stages_all:
            row = dict(row)
            row["tag"] = tag_by_rid.get(str(row["req_id"]), "unknown")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {}
    for tag in ["cold", "hot", "active0", "active4", "active8", "active4-active", "active8-active"]:
        rows = [
            row for row in stages_all
            if tag_by_rid.get(str(row["req_id"])) == tag
        ]
        if rows:
            summary[tag] = summarize(rows)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "meta.json").write_text(
        json.dumps({
            "args": vars(args),
            "p_ready": engine.p_ready,
            "d_ready": engine.d_ready,
            "event_count": len(read_events_tolerant(event_log)),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:4000])
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
