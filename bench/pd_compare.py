"""Task 10: paired comparison, summary and figures for archived PD runs."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.pd_metrics import percentile  # noqa: E402

PAIR_KEYS = (
    "trace_sha256",
    "model",
    "seed",
    "slo_ttft_ms",
    "slo_itl_ms",
)


def _read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _is_warmup(r: dict) -> bool:
    if r.get("warmup") is True:
        return True
    if str(r.get("tag", "")).lower().startswith("warmup"):
        return True
    return str(r.get("rid", "")).lower().startswith("warmup")


def _request_passed(r: dict) -> bool:
    return bool(r.get("passed")) and r.get("error") is None


def _category(r: dict) -> str:
    if r.get("is_long") is True:
        return "long"
    if int(r.get("input_len", r.get("prompt_len", 0)) or 0) > 512:
        return "long"
    return "short"


def _agg_requests(rows: list[dict], wall_s: float | None) -> dict:
    n = len(rows)
    ok = [r for r in rows if r.get("error") is None]
    passed = [r for r in rows if _request_passed(r)]
    timeouts = sum(
        1 for r in rows
        if r.get("timed_out") or "timeout" in (r.get("error") or "")
    )
    ttfts = [
        r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None
    ]
    first_gaps = [
        r["first_gap_ms"] for r in ok if r.get("first_gap_ms") is not None
    ]
    steady = [
        x for r in ok for x in (r.get("steady_itl_ms") or [])
    ]
    itls = [x for r in ok for x in (r.get("itl_ms") or [])]
    max_itls = []
    for r in ok:
        if r.get("max_itl_ms") is not None:
            max_itls.append(float(r["max_itl_ms"]))
        elif r.get("itl_ms"):
            max_itls.append(float(max(r["itl_ms"])))
    waits = []
    for r in ok:
        vals = [
            float(r["first_gap_ms"]) if r.get("first_gap_ms") is not None else 0.0,
            float(r.get("queue_wait_ms") or 0.0),
        ]
        waits.append(max(vals))
    out_tokens = sum(len(r.get("tokens", [])) for r in ok)
    return {
        "n": n,
        "completed": len(ok),
        "passed": len(passed),
        "failed": n - len(ok),
        "timeouts": timeouts,
        "success_rate": len(ok) / n if n else None,
        "pass_rate": len(passed) / n if n else None,
        "goodput_req_s": (len(passed) / wall_s) if wall_s else None,
        "request_throughput": (len(ok) / wall_s) if wall_s else None,
        "output_tok_s": (out_tokens / wall_s) if wall_s else None,
        "ttft_p50_ms": percentile(ttfts, 0.50),
        "ttft_p99_ms": percentile(ttfts, 0.99),
        "first_gap_p50_ms": percentile(first_gaps, 0.50),
        "first_gap_p99_ms": percentile(first_gaps, 0.99),
        "steady_itl_p99_ms": percentile(steady, 0.99),
        "itl_p99_ms": percentile(itls, 0.99),
        "req_max_itl_p99_ms": percentile(max_itls, 0.99),
        "max_wait_ms": max(waits) if waits else None,
    }


def _load_run(run_dir: str | Path) -> dict:
    p = Path(run_dir)
    config = _read_json(p / "config.json", {}) or {}
    metrics = _read_json(p / "metrics.json", {}) or {}
    requests_raw = _read_jsonl(p / "requests.jsonl")
    warmup_rows = [r for r in requests_raw if _is_warmup(r)]
    requests = [r for r in requests_raw if not _is_warmup(r)]
    trace_meta = config.get("trace_meta") or metrics.get("trace_meta") or {}
    trace_sha = (
        config.get("trace_sha256")
        or metrics.get("trace_sha256")
        or ""
    )
    model = config.get("model") or metrics.get("model")
    seed = config.get("seed")
    if seed is None:
        seed = trace_meta.get("seed", metrics.get("seed"))
    slo_ttft = config.get("slo_ttft_ms")
    if slo_ttft is None:
        slo_ttft = metrics.get("slo_ttft_ms")
    slo_itl = config.get("slo_itl_ms")
    if slo_itl is None:
        slo_itl = metrics.get("slo_itl_ms")
    workload = config.get("workload") or trace_meta.get("workload")
    qps = config.get("qps")
    if qps is None:
        qps = trace_meta.get("qps", metrics.get("qps_target"))
    planned = (
        trace_meta.get("requests")
        or config.get("trace_requests")
        or metrics.get("num_requests")
        or len(requests)
    )
    wall_s = metrics.get("wall_s")
    if wall_s is None:
        wall_s = config.get("wall_s")
    if wall_s is None and requests:
        wall_s = max(
            (float(r.get("total_ms") or 0.0) / 1000.0 for r in requests),
            default=1.0,
        )
    excluded_reason = config.get("excluded_reason") or metrics.get("excluded_reason")
    if excluded_reason is None:
        if config.get("profiling") or config.get("profile_run"):
            excluded_reason = "profiling_run"
        elif (
            config.get("correctness_ok") is False
            or metrics.get("correctness_ok") is False
        ):
            excluded_reason = "correctness_failed"
        elif planned is not None and len(requests) < int(planned):
            excluded_reason = f"missing_requests:{len(requests)}/{planned}"
    return {
        "path": str(p),
        "tag": config.get("tag") or metrics.get("tag") or p.name,
        "system": config.get("system") or metrics.get("system") or "unknown",
        "config": config,
        "metrics": metrics,
        "trace_sha256": trace_sha,
        "model": model,
        "seed": seed,
        "slo_ttft_ms": slo_ttft,
        "slo_itl_ms": slo_itl,
        "workload": workload,
        "qps": qps,
        "planned": int(planned) if planned is not None else len(requests),
        "wall_s": wall_s,
        "requests": requests,
        "warmup_excluded": len(warmup_rows),
        "excluded_reason": excluded_reason,
        "events": _read_jsonl(p / "events.jsonl"),
    }


def _pairing_error(runs: list[dict]) -> None:
    if len(runs) < 2:
        return
    for key in PAIR_KEYS:
        vals = [r.get(key) for r in runs]
        first = vals[0]
        mismatch = False
        for v in vals[1:]:
            if isinstance(first, (int, float)) and isinstance(v, (int, float)):
                if float(first) != float(v):
                    mismatch = True
            elif str(first) != str(v):
                mismatch = True
        if mismatch:
            raise ValueError(
                f"unpaired runs: {key} mismatch: "
                + ", ".join(f"{r['tag']}={r.get(key)!r}" for r in runs)
            )


def _run_summary(run: dict) -> dict:
    reqs = run["requests"]
    wall = run["wall_s"]
    rows_long = [r for r in reqs if _category(r) == "long"]
    rows_short = [r for r in reqs if _category(r) == "short"]
    all_s = _agg_requests(reqs, wall)
    long_s = _agg_requests(rows_long, wall)
    short_s = _agg_requests(rows_short, wall)
    failures = [
        {
            "rid": r.get("rid", r.get("req_id")),
            "error": r.get("error"),
            "arrival_ns": r.get("arrival_ns"),
        }
        for r in reqs if r.get("error") is not None
    ]
    # counterexample candidates: worst first gaps among passed/completed
    worst = sorted(
        [r for r in reqs if r.get("first_gap_ms") is not None],
        key=lambda r: float(r["first_gap_ms"]),
        reverse=True,
    )[:3]
    errors = {}
    for r in reqs:
        if r.get("error") is not None:
            k = str(r["error"])
            errors[k] = errors.get(k, 0) + 1
    return {
        "tag": run["tag"],
        "system": run["system"],
        "path": run["path"],
        "workload": run["workload"],
        "seed": run["seed"],
        "qps": run["qps"],
        "model": run["model"],
        "trace_sha256": run["trace_sha256"],
        "slo_ttft_ms": run["slo_ttft_ms"],
        "slo_itl_ms": run["slo_itl_ms"],
        "policy": run["config"].get("policy"),
        "chunk_blocks": run["config"].get("chunk_blocks"),
        "slots": run["config"].get("slots"),
        "backend": run["config"].get("backend"),
        "max_inflight": run["config"].get("max_inflight"),
        "wall_s": wall,
        "planned": run["planned"],
        "requests_seen": len(reqs),
        "warmup_excluded": run["warmup_excluded"],
        "excluded_reason": run["excluded_reason"],
        "counts": {
            "planned": run["planned"],
            "completed": all_s["completed"],
            "failed": all_s["failed"],
            "timeouts": all_s["timeouts"],
            "passed": all_s["passed"],
            "warmup_included": 0,
            "warmup_excluded": run["warmup_excluded"],
        },
        "all": all_s,
        "short": short_s,
        "long": long_s,
        "error_breakdown": errors,
        "failures_sample": failures[:5],
        "worst_first_gap_sample": [
            {
                "rid": r.get("rid", r.get("req_id")),
                "input_len": r.get("input_len", r.get("prompt_len")),
                "first_gap_ms": r.get("first_gap_ms"),
                "max_itl_ms": r.get("max_itl_ms"),
                "passed": r.get("passed"),
            }
            for r in worst
        ],
    }


def _write_figures(
    runs_all: list[dict],
    run_summaries: list[dict],
    summary: dict,
    out_dir: Path,
) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    valid = [r for r in runs_all if not r["excluded_reason"]]
    summaries = {s["tag"]: s for s in run_summaries}

    # 1) timeline for one sample request from first valid run with events
    try:
        sample_run = next((r for r in valid if r["events"]), valid[0] if valid else None)
        fig, ax = plt.subplots(figsize=(8, 4))
        if sample_run and sample_run["events"]:
            evs = sample_run["events"]
            rid = next(
                (str(e.get("rid")) for e in evs if e.get("event") == "first_ready"),
                None,
            )
            recs = [e for e in evs if str(e.get("rid")) == rid] if rid else []
            if recs:
                t0 = min(e["ts_ns"] for e in recs)
                stages = {}
                for e in sorted(recs, key=lambda x: x["ts_ns"]):
                    name = e.get("event")
                    if name == "token_received" and e.get("token_index", 0) != 0:
                        name = "token_1+"
                    stages.setdefault(name, (e["ts_ns"] - t0) / 1e6)
                keys = ["first_ready", "grant", "pack_begin", "pack_end",
                        "d2h_done", "publish", "recv_begin", "recv_end",
                        "h2d_begin", "h2d_done", "decode_ready", "token_1+"]
                xs = [stages[k] for k in keys if k in stages]
                ys = [k for k in keys if k in stages]
                ax.scatter(xs, range(len(ys)), marker="|", s=300, color="tab:blue")
                ax.set_yticks(range(len(ys)))
                ax.set_yticklabels(ys, fontsize=8)
                ax.set_xlabel("ms from first_ready")
                ax.set_title(f"Sample timeline: {sample_run['tag']} rid={rid}")
                ax.grid(axis="x", alpha=0.3)
            else:
                ax.text(0.5, 0.5, "no request events", ha="center", va="center")
        else:
            ax.text(0.5, 0.5, "no event log", ha="center", va="center")
        fig.tight_layout()
        p = out_dir / "fig1_timeline.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(str(p))
    except Exception:  # noqa: BLE001
        plt.close("all")

    tags = [s["tag"] for s in run_summaries]
    x = list(range(len(tags)))

    # 2) chunk size / tail latency
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        fg = [s["all"]["first_gap_p99_ms"] or 0.0 for s in run_summaries]
        st = [s["all"]["steady_itl_p99_ms"] or 0.0 for s in run_summaries]
        ax.plot(x, fg, marker="o", label="first_gap p99")
        ax.plot(x, st, marker="s", label="steady ITL p99")
        ax.set_xticks(x)
        ax.set_xticklabels(tags, rotation=20, fontsize=8)
        ax.set_ylabel("ms")
        ax.set_title("Chunk/config tail latency")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out_dir / "fig2_chunk_tail.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(str(p))
    except Exception:  # noqa: BLE001
        plt.close("all")

    # 3) goodput
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        gp = [s["all"]["goodput_req_s"] or 0.0 for s in run_summaries]
        ax.bar(x, gp, color="tab:green")
        ax.set_xticks(x)
        ax.set_xticklabels(tags, rotation=20, fontsize=8)
        ax.set_ylabel("goodput (req/s)")
        ax.set_title("Goodput@SLO")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = out_dir / "fig3_goodput.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(str(p))
    except Exception:  # noqa: BLE001
        plt.close("all")

    # 4) long/short pass rates
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        width = 0.35
        short = [s["short"]["pass_rate"] or 0.0 for s in run_summaries]
        long_ = [s["long"]["pass_rate"] or 0.0 for s in run_summaries]
        ax.bar([i - width / 2 for i in x], short, width, label="short pass")
        ax.bar([i + width / 2 for i in x], long_, width, label="long pass")
        ax.set_xticks(x)
        ax.set_xticklabels(tags, rotation=20, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("pass rate")
        ax.set_title("Short vs long request pass rate")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = out_dir / "fig4_long_short.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(str(p))
    except Exception:  # noqa: BLE001
        plt.close("all")
    return paths


def compare(run_dirs: list[str | Path]) -> dict:
    if not run_dirs:
        raise ValueError("run_dirs must not be empty")
    runs = [_load_run(d) for d in run_dirs]
    _pairing_error(runs)
    summaries = [_run_summary(r) for r in runs]
    valid = [r for r in runs if not r["excluded_reason"]]
    valid_summaries = [
        s for s in summaries if not s["excluded_reason"]
    ]
    excluded = [
        {"tag": s["tag"], "path": s["path"], "reason": s["excluded_reason"]}
        for s in summaries if s["excluded_reason"]
    ]

    # Baseline: first valid run unless one is explicitly marked baseline.
    baseline_run = None
    for r in valid:
        if r["config"].get("is_baseline") or r["config"].get("role") == "baseline":
            baseline_run = r
            break
    if baseline_run is None and valid:
        baseline_run = valid[0]
    base_summary = None
    if baseline_run is not None:
        base_summary = next(
            s for s in valid_summaries if s["path"] == baseline_run["path"]
        )
    base_gp = (
        base_summary["all"]["goodput_req_s"] if base_summary is not None else None
    )
    # "best" candidate among valid runs by goodput
    best = max(
        valid_summaries,
        key=lambda s: s["all"]["goodput_req_s"] or 0.0,
    ) if valid_summaries else None
    best_gp = best["all"]["goodput_req_s"] if best is not None else None
    if base_gp is None or base_gp == 0 or best_gp is None:
        rel_gain = None
    else:
        rel_gain = (best_gp - base_gp) / base_gp

    comparisons = []
    for s in summaries:
        if s["excluded_reason"] or base_summary is None:
            comparisons.append({
                "tag": s["tag"],
                "excluded_reason": s["excluded_reason"],
                "goodput_gain_abs": None,
                "relative_gain": None,
            })
            continue
        gp = s["all"]["goodput_req_s"]
        abs_gain = (gp - base_gp) if (gp is not None and base_gp is not None) else None
        rel = (gp - base_gp) / base_gp if (base_gp not in (None, 0) and gp is not None) else None
        comparisons.append({
            "tag": s["tag"],
            "excluded_reason": None,
            "goodput_req_s": gp,
            "baseline_goodput_req_s": base_gp,
            "goodput_gain_abs": abs_gain,
            "relative_gain": rel,
            "long_pass_delta": (
                (s["long"]["pass_rate"] or 0.0)
                - (base_summary["long"]["pass_rate"] or 0.0)
            ) if base_summary["long"]["n"] else None,
            "short_pass_delta": (
                (s["short"]["pass_rate"] or 0.0)
                - (base_summary["short"]["pass_rate"] or 0.0)
            ) if base_summary["short"]["n"] else None,
        })

    counts = {
        "planned": sum(s["planned"] for s in valid_summaries),
        "completed": sum(s["counts"]["completed"] for s in valid_summaries),
        "failed": sum(s["counts"]["failed"] for s in valid_summaries),
        "timeouts": sum(s["counts"]["timeouts"] for s in valid_summaries),
        "passed": sum(s["counts"]["passed"] for s in valid_summaries),
        "warmup_included": 0,
        "warmup_excluded": sum(s["warmup_excluded"] for s in summaries),
        "excluded_runs": len(excluded),
    }
    return {
        "pairing": {
            "trace_sha256": runs[0]["trace_sha256"],
            "model": runs[0]["model"],
            "seed": runs[0]["seed"],
            "slo_ttft_ms": runs[0]["slo_ttft_ms"],
            "slo_itl_ms": runs[0]["slo_itl_ms"],
            "workload": runs[0]["workload"],
            "qps": runs[0]["qps"],
        },
        "baseline_tag": base_summary["tag"] if base_summary else None,
        "baseline_goodput_req_s": base_gp,
        "best_tag": best["tag"] if best else None,
        "best_goodput_req_s": best_gp,
        "relative_gain_if_baseline_zero": rel_gain,
        "relative_gain_if_baseline_nonzero": rel_gain,
        "counts": counts,
        "runs": summaries,
        "comparisons": comparisons,
        "excluded": excluded,
    }


def _markdown_report(summary: dict, figures: list[str]) -> str:
    p = summary["pairing"]
    lines = [
        "# Dual-4090 PD comparison",
        "",
        f"- trace_sha256: `{p.get('trace_sha256')}`",
        f"- workload={p.get('workload')} seed={p.get('seed')} qps={p.get('qps')} "
        f"model={p.get('model')}",
        f"- SLO: TTFT <= {p.get('slo_ttft_ms')} ms, full ITL <= {p.get('slo_itl_ms')} ms",
        f"- baseline: `{summary.get('baseline_tag')}` "
        f"goodput={summary.get('baseline_goodput_req_s')} req/s",
        f"- best: `{summary.get('best_tag')}` "
        f"goodput={summary.get('best_goodput_req_s')} req/s; "
        f"relative_gain_if_baseline_zero={summary.get('relative_gain_if_baseline_zero')}",
        f"- counts: {summary['counts']}",
        "",
        "| tag | system | cfg | planned | completed | passed | goodput | TTFT p50/p99 | first gap p50/p99 | steady ITL p99 | max ITL p99 | short pass | long pass | long max wait | excluded |",
        "|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---|",
    ]

    def f(v, nd=1):
        return "—" if v is None else f"{v:.{nd}f}"

    for s in summary["runs"]:
        cfg = (
            f"{s.get('policy') or ''}/{s.get('chunk_blocks')}/"
            f"{s.get('slots')}/{s.get('backend') or ''}"
        )
        lines.append(
            f"| {s['tag']} | {s['system']} | {cfg} | {s['planned']} | "
            f"{s['counts']['completed']} | {s['counts']['passed']} | "
            f"{f(s['all']['goodput_req_s'], 2)} | "
            f"{f(s['all']['ttft_p50_ms'])}/{f(s['all']['ttft_p99_ms'])} | "
            f"{f(s['all']['first_gap_p50_ms'])}/{f(s['all']['first_gap_p99_ms'])} | "
            f"{f(s['all']['steady_itl_p99_ms'])} | "
            f"{f(s['all']['req_max_itl_p99_ms'])} | "
            f"{f(s['short']['pass_rate'], 2)} | {f(s['long']['pass_rate'], 2)} | "
            f"{f(s['long']['max_wait_ms'])} | {s['excluded_reason'] or ''} |"
        )
    lines += [
        "",
        "## Per-run notes",
        "",
    ]
    for s in summary["runs"]:
        lines.append(
            f"- **{s['tag']}** ({s['system']}): passed "
            f"{s['counts']['passed']}/{s['counts']['planned']}, "
            f"warmup_excluded={s['warmup_excluded']}, errors={s['error_breakdown']}"
        )
    lines += [
        "",
        "## Counterexamples (worst first-gap samples)",
        "",
    ]
    for s in summary["runs"]:
        for r in s.get("worst_first_gap_sample", []):
            lines.append(
                f"- {s['tag']} rid={r['rid']} input_len={r['input_len']} "
                f"first_gap={r['first_gap_ms']} ms max_itl={r['max_itl_ms']} "
                f"passed={r['passed']}"
            )
    if summary["excluded"]:
        lines += ["", "## Excluded runs", ""]
        for e in summary["excluded"]:
            lines.append(f"- {e['tag']}: {e['reason']} ({e['path']})")
    if figures:
        lines += ["", "## Figures", ""]
        for fp in figures:
            lines.append(f"- `{fp}`")
    lines += [
        "",
        "## Boundary notes",
        "",
        "- Warmup requests are excluded from counts and requests.",
        "- self_pd uses parent receive timestamps; vLLM uses HTTP SSE receive boundary; "
        "rank only within the same boundary or mark as separate table.",
        "- Figures/statistics are computed from archived requests.jsonl and events.jsonl; "
        "small samples are exploratory and do not claim significance.",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figures-dir", default=None)
    args = ap.parse_args()
    summary = compare(args.runs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.figures_dir) if args.figures_dir else out.parent / "figures"
    runs_loaded = [_load_run(d) for d in args.runs]
    figures = _write_figures(runs_loaded, summary["runs"], summary, fig_dir)
    summary["figures"] = figures
    out.write_text(_markdown_report(summary, figures), encoding="utf-8")
    json_out = out.with_suffix(".json") if out.suffix else Path(str(out) + ".json")
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "json": str(json_out),
        "baseline": summary.get("baseline_tag"),
        "best": summary.get("best_tag"),
        "relative_gain_if_baseline_zero": summary.get(
            "relative_gain_if_baseline_zero"
        ),
        "counts": summary["counts"],
        "figures": figures,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
