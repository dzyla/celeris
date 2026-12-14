# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Where a dashboard request spends its time: named steps, sent back as a Server-Timing header.

`step(name)` (a context manager) adds the time spent inside it to the current request's record; outside a request it
does nothing and costs a lookup. webapp's request layer (`log_slow`) starts a record per request (`begin`), and puts
the steps and the total into the response's Server-Timing header (`header`), which a browser shows in its network
panel and gives a page in `PerformanceResourceTiming.serverTiming` (scripts/switch_bench.py reads it there). With
CELERIS_WEB_TIMING=1 the dashboard also prints the steps of every request slower than SLOW_REQUEST_S.

A request's handler runs on a worker thread; the record is one list shared by the request's context (contextvars are
copied into the thread with a reference to the same list), so steps taken there are seen by the layer that answers.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
import time

_steps: contextvars.ContextVar = contextvars.ContextVar("celeris_web_steps", default=None)


def begin():
    """A new record for the request being handled: (record, token for `end`)."""
    rec: list = []
    return rec, _steps.set(rec)


def end(tok) -> None:
    _steps.reset(tok)


@contextlib.contextmanager
def step(name: str):
    """Time the block as `name` in the current request's record (nothing outside a request)."""
    rec = _steps.get()
    if rec is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        rec.append((name, time.perf_counter() - t0))


def note(name: str, seconds: float) -> None:
    """Add a step timed by the caller."""
    rec = _steps.get()
    if rec is not None:
        rec.append((name, seconds))


def header(rec: list, total_s: float) -> str:
    """Server-Timing value: each step's summed milliseconds (in the order first taken), then the total."""
    sums: dict = {}
    for k, dt in rec:
        sums[k] = sums.get(k, 0.0) + dt
    parts = [f"{_token(k)};dur={v * 1000:.1f}" for k, v in sums.items()]
    parts.append(f"total;dur={total_s * 1000:.1f}")
    return ", ".join(parts)


def _token(k: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in k) or "step"


def printing() -> bool:
    return os.environ.get("CELERIS_WEB_TIMING", "") not in ("", "0", "off")
