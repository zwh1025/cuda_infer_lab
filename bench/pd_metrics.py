"""Unified streaming metric scoring (stream-v2).

All timestamps are integers in nanoseconds on one host monotonic clock
(``time.perf_counter_ns()``).  ``arrival_ns`` is the planned request arrival,
``submit_ns`` is when the client actually submitted it.  A complete stream of
N output tokens must contain exactly N-1 inter-token intervals.
"""

from __future__ import annotations

from typing import Any, Iterable


def _ms(ns: int) -> float:
    return ns / 1_000_000.0


def _fail(
    arrival_ns: int,
    submit_ns: int,
    token_ns: list[int],
    expected: int,
    error: str,
    ttft_limit_ms: float,
    itl_limit_ms: float,
) -> dict[str, Any]:
    """Best-effort result for malformed / failed requests."""
    ttft = _ms(token_ns[0] - arrival_ns) if token_ns else None
    service_ttft = _ms(token_ns[0] - submit_ns) if token_ns else None
    itl: list[float] = []
    if len(token_ns) >= 2:
        itl = [_ms(token_ns[i] - token_ns[i - 1]) for i in range(1, len(token_ns))]
    return {
        "ttft_ms": ttft,
        "service_ttft_ms": service_ttft,
        "first_gap_ms": itl[0] if len(itl) >= 1 else None,
        "second_ms": _ms(token_ns[1] - arrival_ns) if len(token_ns) >= 2 else None,
        "itl_ms": itl,
        "steady_itl_ms": itl[1:] if len(itl) >= 2 else [],
        "passed": False,
        "error": error,
    }


def score(
    arrival_ns: int,
    submit_ns: int,
    token_ns: Iterable[int],
    expected: int,
    error: str | None,
    *,
    ttft_limit_ms: float = 1000.0,
    itl_limit_ms: float = 50.0,
) -> dict[str, Any]:
    """Score one streaming request.

    Returned keys: ``ttft_ms`` (from planned arrival, includes queueing),
    ``service_ttft_ms`` (from actual submit), ``first_gap_ms`` (t2-t1),
    ``second_ms`` (t2-arrival), ``itl_ms`` (all N-1 intervals),
    ``steady_itl_ms`` (intervals after the first, i.e. i=3..N),
    ``passed`` and ``error``.

    A request passes only if it has no error, produced exactly ``expected``
    tokens (N >= 1), TTFT <= limit, and every full ITL <= limit.  For N == 1
    only TTFT and completeness are checked.
    """
    times = [int(t) for t in token_ns]
    if error is not None:
        return _fail(arrival_ns, submit_ns, times, expected, str(error),
                     ttft_limit_ms, itl_limit_ms)
    if expected is None or expected < 1:
        return _fail(arrival_ns, submit_ns, times, expected or 0,
                     "invalid_expected", ttft_limit_ms, itl_limit_ms)
    if len(times) != expected:
        return _fail(arrival_ns, submit_ns, times, expected,
                     f"token_count_mismatch:{len(times)}!={expected}",
                     ttft_limit_ms, itl_limit_ms)
    if submit_ns < arrival_ns:
        return _fail(arrival_ns, submit_ns, times, expected,
                     "submit_before_arrival", ttft_limit_ms, itl_limit_ms)
    if times[0] < submit_ns:
        return _fail(arrival_ns, submit_ns, times, expected,
                     "token_before_submit", ttft_limit_ms, itl_limit_ms)
    for i in range(1, len(times)):
        if times[i] < times[i - 1]:
            return _fail(arrival_ns, submit_ns, times, expected,
                         f"non_monotonic_token:{i}",
                         ttft_limit_ms, itl_limit_ms)

    ttft_ms = _ms(times[0] - arrival_ns)
    service_ttft_ms = _ms(times[0] - submit_ns)
    itl_ms = [_ms(times[i] - times[i - 1]) for i in range(1, len(times))]
    steady_itl_ms = itl_ms[1:] if len(itl_ms) >= 2 else []
    first_gap_ms = itl_ms[0] if itl_ms else None
    second_ms = _ms(times[1] - arrival_ns) if len(times) >= 2 else None
    passed = ttft_ms <= ttft_limit_ms
    if itl_ms:
        passed = passed and max(itl_ms) <= itl_limit_ms
    return {
        "ttft_ms": ttft_ms,
        "service_ttft_ms": service_ttft_ms,
        "first_gap_ms": first_gap_ms,
        "second_ms": second_ms,
        "itl_ms": itl_ms,
        "steady_itl_ms": steady_itl_ms,
        "passed": bool(passed),
        "error": None,
    }


def percentile(values: Iterable[float], q: float) -> float | None:
    """Deterministic percentile: rank ceil(q * n), 1-based (q in [0, 1])."""
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return None
    if n == 1:
        return vals[0]
    import math

    # Plan convention: sorted sample ceil(p*n), starting at 1.
    idx = int(math.ceil(q * n))
    idx = max(1, min(n, idx))
    return vals[idx - 1]
