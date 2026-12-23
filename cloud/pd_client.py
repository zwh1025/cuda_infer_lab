#!/usr/bin/env python3
"""云端 PD 实验客户端（2 卡 1P1D / 4 卡多实例）：baseline 参考、单请求、正确性、并发压测。

依赖：requests、transformers（vLLM 环境里都有）。

子命令：
  baseline     在单实例服务上生成参考 token，落盘
  single       发一个请求，打印 token 与分段耗时
  correctness  用 baseline 参考校验 PD 输出
  bench        泊松到达 + 并发 + goodput

示例：
  python pd_client.py baseline --url http://127.0.0.1:8000 \
      --prompt-lens 32,128,1024,4096 --max-tokens 64 --out reports/ref.json
  python pd_client.py correctness --reference reports/ref.json \
      --p-urls http://127.0.0.1:8100 \
      --d-urls http://127.0.0.1:8200
  python pd_client.py bench --tag 1p1d-qps2 --qps 2 --num-requests 100 \
      --input-min 128 --input-max 4096 --output-min 128 --output-max 512 \
      --max-inflight 16
  python pd_client.py bench --baseline-url http://127.0.0.1:8000 \
      --tag baseline-qps2 --qps 2 --num-requests 100
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from bench.pd_metrics import score  # noqa: E402

API = "/inference/v1/generate"
MODEL_NAME = os.environ.get("MODEL_NAME", "qwen2.5-7b")
TOKENIZER_PATH = (
    os.environ.get("TOKENIZER_PATH")
    or os.environ.get("MODEL_PATH")
    or MODEL_NAME
)
DEFAULT_P_URLS = os.environ.get(
    "P_URLS", "http://127.0.0.1:8100"
)
DEFAULT_D_URLS = os.environ.get(
    "D_URLS", "http://127.0.0.1:8200"
)
REPORT_DIR = Path(os.environ.get("REPORT_DIR", Path(__file__).parent / "reports"))


# ---------------------------------------------------------------- 基础工具
def parse_urls(text: str) -> list[str]:
    urls = [u.strip().rstrip("/") for u in text.split(",") if u.strip()]
    if not urls:
        raise ValueError("empty URL list")
    return urls


def load_tokenizer(path: str):
    from transformers import AutoTokenizer

    kwargs = {"trust_remote_code": True}
    if os.path.isdir(path):
        kwargs["local_files_only"] = True
    return AutoTokenizer.from_pretrained(path, **kwargs)


def build_corpus(tokenizer, min_len: int) -> list[int]:
    text = (
        "Kernel latency, throughput and tail behavior of transformer inference "
        "under mixed prefill and decode workloads. Paged attention maps "
        "non-contiguous KV blocks through a block table. Chunked prefill bounds "
        "the compute time of a single scheduling step. Prefix caching reuses "
        "identical prompt blocks across requests. "
    ) * 800
    ids = tokenizer(text, add_special_tokens=False).input_ids
    while len(ids) < max(min_len, 16384):
        ids = ids + ids
    return ids


def make_prompt(corpus: list[int], length: int, seed: int) -> list[int]:
    length = max(1, min(length, len(corpus)))
    rng = random.Random(seed)
    offset = rng.randrange(0, len(corpus) - length + 1)
    return list(corpus[offset : offset + length])


def sampling(max_tokens: int, **extra) -> dict:
    params = {
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "ignore_eos": True,
        "detokenize": False,
    }
    params.update(extra)
    return params


def post_json(url: str, payload: dict, timeout: float) -> dict:
    r = requests.post(url, json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} from {url}: {r.text[:500]}")
    return r.json()


def choice_tokens(resp: dict) -> list[int]:
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"response has no choices: {str(resp)[:300]}")
    return [int(t) for t in (choices[0].get("token_ids") or [])]


def gen_baseline(url: str, prompt: list[int], max_tokens: int, timeout: float) -> list[int]:
    payload = {
        "model": MODEL_NAME,
        "token_ids": prompt,
        "sampling_params": sampling(max_tokens),
    }
    return choice_tokens(post_json(url + API, payload, timeout))


def _result_fields(sc: dict, **extra) -> dict:
    out = {
        "ttft_ms": sc["ttft_ms"],
        "service_ttft_ms": sc["service_ttft_ms"],
        "first_gap_ms": sc["first_gap_ms"],
        "second_ms": sc["second_ms"],
        "itl_ms": sc["itl_ms"],
        "steady_itl_ms": sc["steady_itl_ms"],
        "passed": sc["passed"],
        "error": sc["error"],
    }
    out.update(extra)
    return out


def _error_result(request_id: str, arrival_ns: int, submit_ns: int,
                  expected: int, error: str, **extra) -> dict:
    sc = score(arrival_ns, submit_ns, [], expected, error)
    return _result_fields(
        sc, request_id=request_id, arrival_ns=arrival_ns,
        submit_ns=submit_ns, token_times_ns=[], tokens=[],
        first_token=None, d_first_ms=None, total_ms=None,
        coalesced=False, event_sizes=[], coalesced_rate=0.0,
        **extra,
    )


def gen_single(url: str, prompt: list[int], max_tokens: int,
               timeout: float, *, arrival_ns: int | None = None,
               submit_ns: int | None = None) -> dict:
    """Direct single-instance request (no PD split), with streaming TTFT/ITL."""
    rid = f"base-{uuid.uuid4().hex[:12]}"
    payload = {
        "request_id": rid,
        "model": MODEL_NAME,
        "token_ids": prompt,
        "sampling_params": sampling(max_tokens),
        "stream": True,
    }
    now0 = time.perf_counter_ns()
    if submit_ns is None:
        submit_ns = now0
    if arrival_ns is None:
        arrival_ns = submit_ns
    tokens: list[int] = []
    times_ns: list[int] = []
    event_sizes: list[int] = []
    stream_error = None
    with requests.post(url + API, json=payload, timeout=timeout,
                       stream=True) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code} from {url}: {r.text[:500]}")
        for raw in r.iter_lines(decode_unicode=True):
            if not raw:
                continue
            line = raw.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("error"):
                stream_error = f"stream_error: {obj['error']}"
                break
            got = []
            for ch in obj.get("choices") or []:
                got.extend(int(tok) for tok in (ch.get("token_ids") or []))
            if not got:
                continue
            now_ns = time.perf_counter_ns()
            event_sizes.append(len(got))
            for tok in got:
                tokens.append(tok)
                times_ns.append(now_ns)
    t_done_ns = time.perf_counter_ns()
    coalesced = any(n > 1 for n in event_sizes)
    err = stream_error
    if err is None and not tokens:
        err = "no_tokens"
    sc = score(arrival_ns, submit_ns, times_ns, max_tokens, err)
    invalid_reason = None
    if err is None and sc["passed"] and coalesced:
        sc["passed"] = False
        invalid_reason = "coalesced_events"
    total_events = max(len(event_sizes), 1)
    res = _result_fields(
        sc,
        request_id=rid,
        arrival_ns=arrival_ns,
        submit_ns=submit_ns,
        token_times_ns=times_ns,
        tokens=tokens,
        first_token=tokens[0] if tokens else None,
        d_first_ms=None,
        total_ms=(t_done_ns - arrival_ns) / 1_000_000.0,
        coalesced=coalesced,
        event_sizes=event_sizes,
        coalesced_rate=sum(1 for n in event_sizes if n > 1) / total_events,
        invalid_reason=invalid_reason,
    )
    return res


def gen_pd(
    p_url: str,
    d_url: str,
    prompt: list[int],
    max_tokens: int,
    timeout: float,
    *,
    arrival_ns: int | None = None,
    submit_ns: int | None = None,
) -> dict:
    rid = f"req-{uuid.uuid4().hex[:12]}"
    now0 = time.perf_counter_ns()
    if submit_ns is None:
        submit_ns = now0
    if arrival_ns is None:
        arrival_ns = submit_ns

    p_payload = {
        "request_id": rid,
        "model": MODEL_NAME,
        "token_ids": prompt,
        "sampling_params": sampling(1),
        "kv_transfer_params": {"do_remote_decode": True},
    }
    p_resp = post_json(p_url + API, p_payload, timeout)
    t_first_ns = time.perf_counter_ns()
    p_tokens = choice_tokens(p_resp)
    if not p_tokens:
        raise RuntimeError("P returned no first token")
    t0_token = p_tokens[0]
    p_params = p_resp.get("kv_transfer_params")
    if not p_params:
        raise RuntimeError(
            "P response has no kv_transfer_params; check that the P instance "
            "was launched with NixlConnector and kv_role=kv_producer"
        )

    d_tokens: list[int] = []
    d_times_ns: list[int] = []
    d_event_sizes: list[int] = []
    d_first_time = None
    err = None
    if max_tokens > 1:
        # P 返回的 params 可能带 do_remote_decode；D 只应看到 do_remote_prefill，
        # 避免 connector 误判角色。其余 NIXL 元数据原样透传。
        d_params = {k: v for k, v in p_params.items() if k != "do_remote_decode"}
        d_params["do_remote_prefill"] = True
        d_payload = {
            "request_id": rid,
            "model": MODEL_NAME,
            "token_ids": prompt + [t0_token],
            "sampling_params": sampling(max_tokens - 1),
            "kv_transfer_params": d_params,
            "stream": True,
        }
        try:
            with requests.post(d_url + API, json=d_payload, timeout=timeout, stream=True) as r:
                if r.status_code != 200:
                    raise RuntimeError(
                        f"D HTTP {r.status_code}: {r.text[:500]}"
                    )
                for raw in r.iter_lines(decode_unicode=True):
                    if not raw:
                        continue
                    line = raw.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("error"):
                        err = f"D stream error: {obj['error']}"
                        break
                    got = []
                    for ch in obj.get("choices") or []:
                        got.extend(int(tok) for tok in (ch.get("token_ids") or []))
                    if not got:
                        continue
                    now_ns = time.perf_counter_ns()
                    d_event_sizes.append(len(got))
                    for tok in got:
                        d_tokens.append(tok)
                        d_times_ns.append(now_ns)
        except (requests.RequestException, RuntimeError) as exc:
            print(f"  [warn] streaming failed ({exc}); falling back to non-stream", file=sys.stderr)
            d_tokens, d_times_ns, d_event_sizes = [], [], []

        if not d_tokens:
            # 非流式降级不能算逐 token 可观测，也不可通过指标。
            d_payload.pop("stream", None)
            try:
                d_resp = post_json(d_url + API, d_payload, timeout)
                d_tokens = choice_tokens(d_resp)
                d_first_time = time.perf_counter_ns()
                d_times_ns = [d_first_time] * len(d_tokens)
                d_event_sizes = [len(d_tokens)] if d_tokens else []
                err = err or "non_stream_fallback"
            except Exception as exc:  # noqa: BLE001
                err = err or f"d_request_failed: {type(exc).__name__}: {exc}"
        elif d_times_ns:
            d_first_time = d_times_ns[0]

    token_times_ns = [t_first_ns] + d_times_ns
    tokens = [t0_token] + d_tokens
    coalesced = any(n > 1 for n in d_event_sizes)
    if err is None and len(tokens) != max_tokens and max_tokens > 0:
        if len(tokens) < max_tokens:
            err = "missing_tokens"
    t_done_ns = time.perf_counter_ns()
    sc = score(arrival_ns, submit_ns, token_times_ns, max_tokens, err)
    invalid_reason = None
    if err is None and sc["passed"] and coalesced:
        sc["passed"] = False
        invalid_reason = "coalesced_events"
    total_events = max(len(d_event_sizes), 1)
    return _result_fields(
        sc,
        request_id=rid,
        arrival_ns=arrival_ns,
        submit_ns=submit_ns,
        token_times_ns=token_times_ns,
        tokens=tokens,
        first_token=t0_token,
        d_first_ms=((d_first_time - t_first_ns) / 1_000_000.0
                    if d_first_time is not None else None),
        total_ms=(t_done_ns - arrival_ns) / 1_000_000.0,
        coalesced=coalesced,
        event_sizes=d_event_sizes,
        coalesced_rate=sum(1 for n in d_event_sizes if n > 1) / total_events,
        invalid_reason=invalid_reason,
    )


def pct(values: list[float], q: float):
    if not values:
        return None
    import math

    s = sorted(values)
    idx = min(len(s), max(1, int(math.ceil(q * len(s)))))
    return s[idx - 1]


def _run_request(mode, p_url, d_url, prompt, out_len, timeout,
                 arrival_ns, submit_ns):
    try:
        if mode in ("baseline", "replica"):
            return gen_single(
                p_url, prompt, out_len, timeout,
                arrival_ns=arrival_ns, submit_ns=submit_ns,
            )
        return gen_pd(
            p_url, d_url, prompt, out_len, timeout,
            arrival_ns=arrival_ns, submit_ns=submit_ns,
        )
    except Exception as exc:  # noqa: BLE001
        return _error_result(
            f"err-{uuid.uuid4().hex[:12]}", arrival_ns, submit_ns, out_len,
            f"{type(exc).__name__}: {exc}",
        )


# ---------------------------------------------------------------- 子命令
def cmd_baseline(args):
    tokenizer = load_tokenizer(args.tokenizer)
    corpus = build_corpus(tokenizer, args.max_model_len)
    lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    prompts = {}
    for L in lens:
        if L + args.max_tokens > args.max_model_len:
            print(f"  [warn] L={L} + max_tokens={args.max_tokens} > {args.max_model_len}", file=sys.stderr)
        prompt = make_prompt(corpus, L, seed=L)
        tokens = gen_baseline(args.url, prompt, args.max_tokens, args.timeout)
        prompts[str(L)] = {"prompt": prompt, "tokens": tokens}
        print(f"  baseline L={L}: {len(tokens)} tokens")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "model": MODEL_NAME,
                "max_tokens": args.max_tokens,
                "prompts": prompts,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"wrote {out}")


def cmd_single(args):
    tokenizer = load_tokenizer(args.tokenizer)
    corpus = build_corpus(tokenizer, args.prompt_len + args.max_tokens + 8)
    prompt = make_prompt(corpus, args.prompt_len, seed=args.prompt_len)
    r = gen_pd(args.p_url, args.d_url, prompt, args.max_tokens, args.timeout)
    print(json.dumps({k: v for k, v in r.items() if k != "tokens"}, indent=2))
    print("tokens:", r["tokens"][:16], "..." if len(r["tokens"]) > 16 else "")


def cmd_correctness(args):
    ref = json.loads(Path(args.reference).read_text())
    p_urls = parse_urls(args.p_urls)
    d_urls = parse_urls(args.d_urls)
    rows = []
    ok_all = True
    for key, item in ref["prompts"].items():
        r = gen_pd(
            p_urls[0], d_urls[0], item["prompt"], ref["max_tokens"], args.timeout
        )
        expected = item["tokens"]
        match = r["tokens"] == expected
        ok_all &= match
        rows.append(
            {
                "prompt_len": int(key),
                "match": match,
                "expected_len": len(expected),
                "got_len": len(r["tokens"]),
                "ttft_ms": r["ttft_ms"],
                "d_first_ms": r["d_first_ms"],
                "itl_ms": r["itl_ms"],
                "tokens": r["tokens"],
            }
        )
        print(
            f"  L={key}: match={match} ttft={r['ttft_ms']:.1f}ms "
            f"d_first={r['d_first_ms']}ms"
        )
        if not match:
            print("    pd :", r["tokens"][:10])
            print("    ref:", expected[:10])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"all_match": ok_all, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("ALL MATCH" if ok_all else "MISMATCH")
    print(f"wrote {out}")


def _resolve_mode(args):
    if args.replica_urls and args.baseline_url:
        raise ValueError("--replica-urls and --baseline-url are mutually exclusive")
    if args.replica_urls:
        return "replica", parse_urls(args.replica_urls), []
    if args.baseline_url:
        return "baseline", [args.baseline_url.rstrip("/")], []
    return "pd", parse_urls(args.p_urls), parse_urls(args.d_urls)


def _trace_result_error(item, idx, arrival_ns, submit_ns, error):
    res = _error_result(
        str(item.get("rid", idx)), arrival_ns, submit_ns,
        int(item["max_tokens"]), error,
    )
    res.update({
        "rid": str(item.get("rid", idx)),
        "trace_rid": str(item.get("rid", idx)),
        "index": idx,
        "workload": item.get("workload"),
        "input_len": len(item.get("input_ids", [])),
        "is_long": bool(item.get("is_long", False)),
        "trace_arrival_ns": int(item.get("arrival_ns", 0)),
        "planned_arrival_ns": int(arrival_ns),
        "queue_wait_ms": max(0.0, (submit_ns - arrival_ns) / 1e6),
        "warmup": False,
        "timed_out": "timeout" in (error or ""),
        "max_itl_ms": None,
    })
    return res


def _cmd_bench_trace(args):
    from bench import pd_trace

    trace = pd_trace.read_trace(args.trace)
    trace_sha = pd_trace.trace_sha256(args.trace)
    trace_meta = {}
    if trace:
        trace_meta = {
            "workload": trace[0].get("workload"),
            "seed": trace[0].get("seed"),
            "qps": trace[0].get("qps"),
            "requests": len(trace),
        }
    mode, p_urls, d_urls = _resolve_mode(args)
    if mode == "pd" and (not p_urls or not d_urls):
        raise ValueError("PD mode requires --p-urls and --d-urls")
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Warmup is run separately and excluded from archived requests/counts.
    if args.warmup > 0 and trace:
        print(f"warmup: {args.warmup} requests...", flush=True)
        warm_prompt = list(trace[0]["input_ids"][:128])
        for _ in range(args.warmup):
            try:
                if mode in ("baseline", "replica"):
                    gen_single(p_urls[0], warm_prompt, 8, args.timeout)
                else:
                    gen_pd(p_urls[0], d_urls[0], warm_prompt, 8, args.timeout)
            except Exception as exc:  # noqa: BLE001
                print(f"  warmup failed: {exc}", file=sys.stderr)

    start_ns = time.perf_counter_ns()
    timeout_ns = int(args.request_timeout * 1e9)
    items = sorted(
        [(int(r.get("arrival_ns", 0)), i, r) for i, r in enumerate(trace)],
        key=lambda x: (x[0], x[1]),
    )
    planned_abs = {idx: start_ns + arr for arr, idx, _ in items}
    results_by_idx: dict[int, dict] = {}
    pending: deque = deque()
    lock = threading.Lock()
    inflight = 0
    endpoint_inflight = [0] * max(1, len(p_urls))
    rr = 0
    ptr = 0

    def choose_endpoint() -> int:
        nonlocal rr
        n_ep = len(endpoint_inflight)
        minc = min(endpoint_inflight)
        for off in range(n_ep):
            ep = (rr + off) % n_ep
            if endpoint_inflight[ep] == minc:
                rr = (ep + 1) % n_ep
                return ep
        return 0

    def submit_item(item, idx, arr):
        nonlocal inflight
        now_ns = time.perf_counter_ns()
        remaining_s = max(1.0, (arr + timeout_ns - now_ns) / 1e9)
        http_timeout = min(args.timeout, remaining_s)
        ep = choose_endpoint()
        if mode in ("baseline", "replica"):
            p_url, d_url = p_urls[ep % len(p_urls)], None
        else:
            p_url = p_urls[ep % len(p_urls)]
            d_url = d_urls[ep % len(d_urls)]
        inflight += 1
        endpoint_inflight[ep] += 1
        fut = pool.submit(
            _run_request, mode, p_url, d_url, item["input_ids"],
            int(item["max_tokens"]), http_timeout, arr, now_ns,
        )

        def done(f, _idx=idx, _ep=ep):
            nonlocal inflight
            try:
                res = f.result()
            except Exception as exc:  # noqa: BLE001
                res = _trace_result_error(
                    trace[_idx], _idx, planned_abs[_idx],
                    time.perf_counter_ns(),
                    f"{type(exc).__name__}: {exc}",
                )
            item_i = trace[_idx]
            res["rid"] = str(item_i.get("rid", _idx))
            res["trace_rid"] = res["rid"]
            res["index"] = _idx
            res["workload"] = item_i.get("workload")
            res["input_len"] = len(item_i.get("input_ids", []))
            res["is_long"] = bool(item_i.get("is_long", False))
            res["trace_arrival_ns"] = int(item_i.get("arrival_ns", 0))
            res["planned_arrival_ns"] = planned_abs[_idx]
            res["arrival_ns"] = planned_abs[_idx]
            res["queue_wait_ms"] = max(
                0.0, (int(res.get("submit_ns", planned_abs[_idx])) - planned_abs[_idx]) / 1e6
            )
            res["warmup"] = False
            res["timed_out"] = (
                bool(res.get("timed_out"))
                or "timeout" in (res.get("error") or "")
            )
            res["max_itl_ms"] = (
                max(res["itl_ms"]) if res.get("itl_ms") else None
            )
            with lock:
                inflight -= 1
                endpoint_inflight[_ep] -= 1
                results_by_idx[_idx] = res
                n = len(results_by_idx)
            if n % 10 == 0 or n == len(trace):
                print(f"  completed {n}/{len(trace)}", flush=True)

        fut.add_done_callback(done)

    with ThreadPoolExecutor(max_workers=max(1, args.max_inflight)) as pool:
        while True:
            with lock:
                if len(results_by_idx) >= len(trace):
                    break
            now_ns = time.perf_counter_ns()
            while ptr < len(items) and planned_abs[items[ptr][1]] <= now_ns:
                pending.append(items[ptr][1])
                ptr += 1
            still = deque()
            for idx in pending:
                arr = planned_abs[idx]
                if now_ns - arr > timeout_ns:
                    res = _trace_result_error(
                        trace[idx], idx, arr, now_ns, "queue_timeout"
                    )
                    with lock:
                        results_by_idx[idx] = res
                    continue
                still.append(idx)
            pending = still
            while pending:
                with lock:
                    if inflight >= args.max_inflight:
                        break
                idx = pending.popleft()
                arr = planned_abs[idx]
                if time.perf_counter_ns() - arr > timeout_ns:
                    res = _trace_result_error(
                        trace[idx], idx, arr, time.perf_counter_ns(),
                        "queue_timeout",
                    )
                    with lock:
                        results_by_idx[idx] = res
                    continue
                submit_item(trace[idx], idx, arr)
            time.sleep(0.0005)
    wall = (time.perf_counter_ns() - start_ns) / 1e9
    results = [results_by_idx[i] for i in range(len(trace))]
    ok = [r for r in results if r.get("error") is None]
    passed = [r for r in results if r.get("passed")]
    ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
    service_ttfts = [
        r["service_ttft_ms"] for r in ok if r.get("service_ttft_ms") is not None
    ]
    first_gaps = [
        r["first_gap_ms"] for r in ok if r.get("first_gap_ms") is not None
    ]
    seconds = [r["second_ms"] for r in ok if r.get("second_ms") is not None]
    steady_itls = [x for r in ok for x in (r.get("steady_itl_ms") or [])]
    d_firsts = [r["d_first_ms"] for r in ok if r.get("d_first_ms") is not None]
    itls = [x for r in ok for x in (r.get("itl_ms") or [])]
    good = len(passed)
    out_tokens = sum(len(r.get("tokens", [])) for r in ok)
    timeout_count = sum(1 for r in results if r.get("timed_out"))
    coalesced_count = sum(1 for r in results if r.get("coalesced"))
    degraded_count = sum(
        1 for r in results if "non_stream_fallback" in (r.get("error") or "")
    )
    summary = {
        "metric_version": "stream-v2",
        "tag": args.tag,
        "system": {
            "baseline": "vllm_single", "replica": "vllm_replica",
            "pd": "vllm_pd",
        }[mode],
        "num_requests": len(trace),
        "wall_s": wall,
        "max_inflight": args.max_inflight,
        "request_timeout_s": args.request_timeout,
        "slo_ttft_ms": args.slo_ttft,
        "slo_itl_ms": args.slo_itl,
        "completed": len(ok),
        "errors": len(results) - len(ok),
        "timeout_requests": timeout_count,
        "coalesced_requests": coalesced_count,
        "degraded_stream_requests": degraded_count,
        "request_throughput": len(ok) / wall if wall else None,
        "output_tok_s": out_tokens / wall if wall else None,
        "goodput_req_s": good / wall if wall else None,
        "slo_pass": good,
        "counts": {
            "planned": len(trace),
            "completed": len(ok),
            "failed": len(results) - len(ok),
            "timeouts": timeout_count,
            "passed": good,
            "warmup_included": 0,
        },
        "ttft_p50_ms": pct(ttfts, 0.50),
        "ttft_p99_ms": pct(ttfts, 0.99),
        "service_ttft_p50_ms": pct(service_ttfts, 0.50),
        "service_ttft_p99_ms": pct(service_ttfts, 0.99),
        "first_gap_p50_ms": pct(first_gaps, 0.50),
        "first_gap_p99_ms": pct(first_gaps, 0.99),
        "second_token_p50_ms": pct(seconds, 0.50),
        "second_token_p99_ms": pct(seconds, 0.99),
        "itl_p50_ms": pct(itls, 0.50),
        "itl_p99_ms": pct(itls, 0.99),
        "itl_p99_9_ms": pct(itls, 0.999),
        "steady_itl_p50_ms": pct(steady_itls, 0.50),
        "steady_itl_p99_ms": pct(steady_itls, 0.99),
        "d_first_p50_ms": pct(d_firsts, 0.50),
        "d_first_p99_ms": pct(d_firsts, 0.99),
        "p_urls": p_urls,
        "d_urls": d_urls,
        "replica_urls": p_urls if mode == "replica" else [],
        "mode": mode,
        "baseline_url": args.baseline_url,
        "model": MODEL_NAME,
        "trace_sha256": trace_sha,
        "trace_meta": trace_meta,
        "results": results,
    }
    config_archive = {
        "tag": args.tag,
        "system": summary["system"],
        "mode": mode,
        "model": MODEL_NAME,
        "p_urls": p_urls,
        "d_urls": d_urls,
        "replica_urls": summary["replica_urls"],
        "max_inflight": args.max_inflight,
        "request_timeout_s": args.request_timeout,
        "slo_ttft_ms": args.slo_ttft,
        "slo_itl_ms": args.slo_itl,
        "warmup_requests": args.warmup,
        "warmup_included": False,
        "trace": args.trace,
        "trace_sha256": trace_sha,
        "trace_meta": trace_meta,
        "workload": trace_meta.get("workload"),
        "seed": trace_meta.get("seed"),
        "qps": trace_meta.get("qps"),
        "args": {k: v for k, v in vars(args).items() if k != "func"},
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_archive, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "metrics.json").write_text(
        json.dumps({k: v for k, v in summary.items() if k != "results"},
                   indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "requests.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "events.jsonl").write_text("", encoding="utf-8")
    (out_dir / "decisions.jsonl").write_text("", encoding="utf-8")
    out = out_dir / f"{args.tag}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    md_path = out.with_suffix(".md")
    lines = [
        f"# {args.tag}",
        "",
        f"- system: {summary['system']}，mode={mode}，trace_sha256={trace_sha}",
        f"- trace meta: {trace_meta}",
        f"- requests {len(trace)}，inflight {args.max_inflight}，"
        f"timeout {args.request_timeout:.0f}s",
        f"- SLO: TTFT ≤ {args.slo_ttft:.0f} ms，完整 ITL ≤ {args.slo_itl:.0f} ms",
        f"- endpoints: P={p_urls} D={d_urls}",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| wall | {wall:.2f} s |",
        f"| completed / failed / timeouts | {len(ok)} / {len(results)-len(ok)} / {timeout_count} |",
        f"| goodput@SLO | {fmt_num(summary['goodput_req_s'], 2)} req/s "
        f"({good}/{len(ok)}) |",
        f"| TTFT p50 / p99 | {fmt_num(summary['ttft_p50_ms'])} / {fmt_num(summary['ttft_p99_ms'])} ms |",
        f"| 首二间隔 p50 / p99 | {fmt_num(summary['first_gap_p50_ms'])} / {fmt_num(summary['first_gap_p99_ms'])} ms |",
        f"| 完整 ITL p50 / p99 | {fmt_num(summary['itl_p50_ms'], 1)} / {fmt_num(summary['itl_p99_ms'], 1)} ms |",
        "",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"},
                     indent=2))
    print(f"wrote {out}")


def fmt_num(value, nd=1):
    return "—" if value is None else f"{value:.{nd}f}"


def cmd_bench(args):
    if args.trace:
        return _cmd_bench_trace(args)
    tokenizer = load_tokenizer(args.tokenizer)
    corpus = build_corpus(tokenizer, max(args.input_max, 4096) + 8)
    rng = random.Random(args.seed)

    specs = []
    for _ in range(args.num_requests):
        if args.length_dist == "log":
            lo, hi = math.log(max(args.input_min, 8)), math.log(args.input_max)
            L = int(round(math.exp(rng.uniform(lo, hi))))
        else:
            L = rng.randint(args.input_min, args.input_max)
        out_len = rng.randint(args.output_min, args.output_max)
        L = min(L, args.max_model_len - out_len - 8)
        prompt = make_prompt(corpus, L, seed=rng.randrange(1 << 30))
        specs.append((prompt, out_len))

    mode, p_urls, d_urls = _resolve_mode(args)

    if args.warmup > 0:
        print(f"warmup: {args.warmup} requests...", flush=True)
        warm_prompt = make_prompt(corpus, 128, seed=12345)
        for _ in range(args.warmup):
            try:
                if mode in ("baseline", "replica"):
                    gen_single(p_urls[0], warm_prompt, 8, args.timeout)
                else:
                    gen_pd(p_urls[0], d_urls[0], warm_prompt, 8, args.timeout)
            except Exception as exc:  # noqa: BLE001
                print(f"  warmup failed: {exc}", file=sys.stderr)

    arrivals, t = [], 0.0
    for _ in specs:
        t += rng.expovariate(args.qps) if args.qps > 0 else 0.0
        arrivals.append(t)

    results: list[dict] = []
    lock = threading.Lock()
    inflight = 0
    submitted = 0
    start_ns = time.perf_counter_ns()
    arrival_ns_list = [start_ns + int(a * 1e9) for a in arrivals]
    timeout_ns = int(args.request_timeout * 1e9)

    def callback(fut):
        nonlocal inflight
        try:
            res = fut.result()
        except Exception as exc:  # noqa: BLE001
            res = {"error": f"{type(exc).__name__}: {exc}", "tokens": [],
                   "ttft_ms": None, "d_first_ms": None, "itl_ms": [],
                   "passed": False}
        with lock:
            inflight -= 1
            results.append(res)
            n = len(results)
        if n % 10 == 0 or n == len(specs):
            print(f"  completed {n}/{len(specs)}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.max_inflight)) as pool:
        while len(results) < len(specs):
            now_ns = time.perf_counter_ns()
            now = (now_ns - start_ns) / 1e9
            with lock:
                while (
                    submitted < len(specs)
                    and arrivals[submitted] <= now
                    and inflight < args.max_inflight
                ):
                    p_url = p_urls[submitted % len(p_urls)]
                    prompt, out_len = specs[submitted]
                    arrival_ns = arrival_ns_list[submitted]
                    submit_ns = time.perf_counter_ns()
                    if submit_ns - arrival_ns > timeout_ns:
                        res = _error_result(
                            f"timeout-{submitted}", arrival_ns, submit_ns,
                            out_len, "queue_timeout",
                        )
                        results.append(res)
                        submitted += 1
                        continue
                    remaining_s = max(
                        1.0, (arrival_ns + timeout_ns - submit_ns) / 1e9
                    )
                    http_timeout = min(args.timeout, remaining_s)
                    if mode in ("baseline", "replica"):
                        fut = pool.submit(
                            _run_request, mode, p_url, None, prompt, out_len,
                            http_timeout, arrival_ns, submit_ns,
                        )
                    else:
                        d_url = d_urls[submitted % len(d_urls)]
                        fut = pool.submit(
                            _run_request, mode, p_url, d_url, prompt, out_len,
                            http_timeout, arrival_ns, submit_ns,
                        )
                    submitted += 1
                    inflight += 1
                    fut.add_done_callback(callback)
            time.sleep(0.001)
    wall = (time.perf_counter_ns() - start_ns) / 1e9

    ok = [r for r in results if r.get("error") is None]
    passed = [r for r in results if r.get("passed")]
    ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
    service_ttfts = [
        r["service_ttft_ms"] for r in ok
        if r.get("service_ttft_ms") is not None
    ]
    first_gaps = [
        r["first_gap_ms"] for r in ok if r.get("first_gap_ms") is not None
    ]
    seconds = [
        r["second_ms"] for r in ok if r.get("second_ms") is not None
    ]
    steady_itls = [
        x for r in ok for x in (r.get("steady_itl_ms") or [])
    ]
    d_firsts = [r["d_first_ms"] for r in ok if r.get("d_first_ms") is not None]
    itls = [x for r in ok for x in (r.get("itl_ms") or [])]
    good = len(passed)
    out_tokens = sum(len(r.get("tokens", [])) for r in ok)
    timeout_count = sum(
        1 for r in results if "timeout" in (r.get("error") or "")
    )
    coalesced_count = sum(1 for r in results if r.get("coalesced"))
    degraded_count = sum(
        1 for r in results
        if "non_stream_fallback" in (r.get("error") or "")
    )

    summary = {
        "metric_version": "stream-v2",
        "tag": args.tag,
        "num_requests": len(specs),
        "wall_s": wall,
        "qps_target": args.qps,
        "max_inflight": args.max_inflight,
        "input_dist": args.length_dist,
        "input_min": args.input_min,
        "input_max": args.input_max,
        "output_min": args.output_min,
        "output_max": args.output_max,
        "request_timeout_s": args.request_timeout,
        "slo_ttft_ms": args.slo_ttft,
        "slo_itl_ms": args.slo_itl,
        "completed": len(ok),
        "errors": len(results) - len(ok),
        "timeout_requests": timeout_count,
        "coalesced_requests": coalesced_count,
        "degraded_stream_requests": degraded_count,
        "request_throughput": len(ok) / wall if wall else None,
        "output_tok_s": out_tokens / wall if wall else None,
        "goodput_req_s": good / wall if wall else None,
        "slo_pass": good,
        "ttft_p50_ms": pct(ttfts, 0.50),
        "ttft_p99_ms": pct(ttfts, 0.99),
        "service_ttft_p50_ms": pct(service_ttfts, 0.50),
        "service_ttft_p99_ms": pct(service_ttfts, 0.99),
        "first_gap_p50_ms": pct(first_gaps, 0.50),
        "first_gap_p99_ms": pct(first_gaps, 0.99),
        "second_token_p50_ms": pct(seconds, 0.50),
        "second_token_p99_ms": pct(seconds, 0.99),
        "itl_p50_ms": pct(itls, 0.50),
        "itl_p99_ms": pct(itls, 0.99),
        "itl_p99_9_ms": pct(itls, 0.999),
        "steady_itl_p50_ms": pct(steady_itls, 0.50),
        "steady_itl_p99_ms": pct(steady_itls, 0.99),
        "d_first_p50_ms": pct(d_firsts, 0.50),
        "d_first_p99_ms": pct(d_firsts, 0.99),
        "p_urls": p_urls,
        "d_urls": d_urls,
        "mode": mode,
        "baseline_url": args.baseline_url,
        "model": MODEL_NAME,
        "results": results,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    md = out.with_suffix(".md")

    def fmt(value, nd=0):
        return "—" if value is None else f"{value:.{nd}f}"

    if not ok:
        print("所有请求都失败了。前 3 个错误：", file=sys.stderr)
        for r in results[:3]:
            print(f"  {r.get('error')}", file=sys.stderr)

    lines = [
        f"# {args.tag}",
        "",
        f"- metric version: {summary['metric_version']}",
        f"- requests {len(specs)}，qps {args.qps}，inflight {args.max_inflight}，"
        f"request timeout {args.request_timeout:.0f}s",
        f"- input {args.input_min}–{args.input_max}（{args.length_dist}），"
        f"output {args.output_min}–{args.output_max}",
        f"- SLO: TTFT ≤ {args.slo_ttft:.0f} ms，完整 ITL ≤ {args.slo_itl:.0f} ms",
        f"- P: {', '.join(p_urls)}",
        f"- D: {', '.join(d_urls)}",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| wall | {wall:.2f} s |",
        f"| 完成 / 失败 | {len(ok)} / {len(results) - len(ok)} "
        f"（超时 {timeout_count}，合并事件 {coalesced_count}，"
        f"非流式降级 {degraded_count}） |",
        f"| 请求吞吐 | {fmt(summary['request_throughput'], 2)} req/s |",
        f"| 输出吞吐 | {fmt(summary['output_tok_s'])} tok/s |",
        f"| goodput@SLO | {fmt(summary['goodput_req_s'], 2)} req/s ({good}/{len(ok)}) |",
        f"| TTFT（计划到达）p50 / p99 | {fmt(summary['ttft_p50_ms'])} / "
        f"{fmt(summary['ttft_p99_ms'])} ms |",
        f"| TTFT（实际提交）p50 / p99 | {fmt(summary['service_ttft_p50_ms'])} / "
        f"{fmt(summary['service_ttft_p99_ms'])} ms |",
        f"| 首二间隔 p50 / p99 | {fmt(summary['first_gap_p50_ms'])} / "
        f"{fmt(summary['first_gap_p99_ms'])} ms |",
        f"| 第二 token 到达 p50 / p99 | {fmt(summary['second_token_p50_ms'])} / "
        f"{fmt(summary['second_token_p99_ms'])} ms |",
        f"| 完整 ITL p50 / p99 / p99.9 | {fmt(summary['itl_p50_ms'], 1)} / "
        f"{fmt(summary['itl_p99_ms'], 1)} / {fmt(summary['itl_p99_9_ms'], 1)} ms |",
        f"| 稳态 ITL p50 / p99 | {fmt(summary['steady_itl_p50_ms'], 1)} / "
        f"{fmt(summary['steady_itl_p99_ms'], 1)} ms |",
        f"| D 首 token p50 / p99 | {fmt(summary['d_first_p50_ms'])} / "
        f"{fmt(summary['d_first_p99_ms'])} ms |",
        "",
        "原始数据见同名 json。",
    ]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    print(f"wrote {out}")


# ---------------------------------------------------------------- CLI
def main():
    global MODEL_NAME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_NAME, help="served-model-name")
    parser.add_argument("--tokenizer", default=TOKENIZER_PATH)
    parser.add_argument("--timeout", type=float, default=900.0)
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("baseline", help="单实例参考 token")
    b.add_argument("--url", default="http://127.0.0.1:8000")
    b.add_argument("--prompt-lens", default="32,128,1024,4096")
    b.add_argument("--max-tokens", type=int, default=64)
    b.add_argument("--max-model-len", type=int,
                   default=int(os.environ.get("MAX_MODEL_LEN", "8192")))
    b.add_argument("--out", default=str(REPORT_DIR / "baseline-ref.json"))
    b.set_defaults(func=cmd_baseline)

    s = sub.add_parser("single", help="单个 PD 请求")
    s.add_argument("--p-url", default="http://127.0.0.1:8100")
    s.add_argument("--d-url", default="http://127.0.0.1:8200")
    s.add_argument("--prompt-len", type=int, default=1024)
    s.add_argument("--max-tokens", type=int, default=32)
    s.set_defaults(func=cmd_single)

    c = sub.add_parser("correctness", help="PD vs baseline 参考")
    c.add_argument("--reference", required=True)
    c.add_argument("--p-urls", default=DEFAULT_P_URLS)
    c.add_argument("--d-urls", default=DEFAULT_D_URLS)
    c.add_argument("--out", default=str(REPORT_DIR / "correctness.json"))
    c.set_defaults(func=cmd_correctness)

    r = sub.add_parser("bench", help="并发压测")
    w = r
    w.add_argument("--tag", default="pd-bench")
    w.add_argument("--p-urls", default=DEFAULT_P_URLS)
    w.add_argument("--d-urls", default=DEFAULT_D_URLS)
    w.add_argument("--baseline-url", default=None,
                   help="直接压单实例 baseline（不走 PD），用于对照")
    w.add_argument("--replica-urls", default=None,
                   help="双副本 URL 列表（逗号分隔），与 --baseline-url 互斥")
    w.add_argument("--trace", default=None,
                   help="固定到达轨迹 JSONL；启用后使用轨迹的到达时间与输入")
    w.add_argument("--out-dir", default=None,
                   help="归档目录（config/metrics/requests/events/decisions）")
    w.add_argument("--num-requests", type=int, default=100)
    w.add_argument("--qps", type=float, default=2.0)
    w.add_argument("--input-min", type=int, default=128)
    w.add_argument("--input-max", type=int, default=4096)
    w.add_argument("--output-min", type=int, default=128)
    w.add_argument("--output-max", type=int, default=512)
    w.add_argument("--length-dist", choices=["log", "uniform"], default="log")
    w.add_argument("--max-inflight", type=int, default=8)
    w.add_argument("--request-timeout", type=float, default=60.0,
                   help="每条请求从计划到达起的秒级超时（含排队）")
    w.add_argument("--slo-ttft", type=float,
                   default=float(os.environ.get("SLO_TTFT_MS", "1000")))
    w.add_argument("--slo-itl", type=float,
                   default=float(os.environ.get("SLO_ITL_MS", "50")))
    w.add_argument("--warmup", type=int, default=4)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--max-model-len", type=int,
                   default=int(os.environ.get("MAX_MODEL_LEN", "8192")))
    w.add_argument("--out", default=str(REPORT_DIR / "bench.json"))
    w.set_defaults(func=cmd_bench)

    args = parser.parse_args()
    MODEL_NAME = args.model
    args.func(args)


if __name__ == "__main__":
    main()
