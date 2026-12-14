# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Speed tracking: the regression guard's fixed jobs on fixed data (scripts/regression_guard.py's cases) timed every
night, appended to a record, and each time judged against the rolling median of the same case on the same GPU model:
slower than SLOWER (1.10) x that median is flagged.

    python scripts/speed_track.py run RECORD.jsonl CONFIG.json [--python PY] [--gpu 0] [--only NAME ...]
    python scripts/speed_track.py add RECORD.jsonl GUARD.jsonl ... [--source NAME]   # rows of earlier guard runs
    python scripts/speed_track.py nights RECORD.jsonl NIGHTLY_ROOT                    # nightly_guard's nights, in order
    python scripts/speed_track.py show RECORD.jsonl [--last 10]
    python scripts/speed_track.py accept RECORD.jsonl [CASE ...]   # a deliberate change: medians restart from here

run: regression_guard.py run CONFIG --no-honesty in a process of its own (the cases' wall times, job start to scored
map, as the guard measures them), then add. add / nights: guard rows -> record rows. scripts/nightly_guard.py calls
add() on each night's rows (ROOT/speed.jsonl) and reports a SLOWER case as a problem.

Record (JSON lines, one per case and run; no paths or host names):
    {"t": "2026-01-01T00:00:00", "commit": "abcdef01", "case": "cb1_refine3d", "seconds": 427.4,
     "gpu": "NVIDIA RTX PRO 4000 Blackwell", "shared": {"processes": 1, "memory_mib": 11264},
     "source": "nightly", "median": 194.4, "n": 7, "ratio": 2.199, "verdict": "SLOWER"}
    {"t": ..., "case": "cb1_refine3d", "reset": true, "note": "..."}          # accept: history restarts after it
gpu: the card's model (the median is per case and model); shared: other compute processes on the card while the case
ran (regression_guard's gpu_shared; absent in older rows) - a shared run is judged and flagged like any other but is
left out of later medians, so one loaded night does not move the reference. verdict: SLOWER (ratio > SLOWER), faster
(ratio < 1 / SLOWER), ok, "no history" (fewer than MIN_RUNS earlier runs), FAILED (the case did not run; no time).

Why 10 % and a median of 7: on the cluster's exclusive cards the guard's Refine3D cases repeat within 1-8 % night to
night; a median ignores one odd night either way. Standard library
only (nightly_guard.py imports it).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

SLOWER = 1.10        # x the rolling median: flagged
WINDOW = 7           # earlier runs in the rolling median (same case, same GPU model, after the last reset)
MIN_RUNS = 3         # fewer earlier runs: "no history"

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def history(rows: list[dict], case: str, gpu: str | None) -> list[float]:
    """Seconds of the earlier runs that make a case's reference: same case and GPU model, after its last reset (or
    a reset of every case), with a time, not run on a shared card."""
    out: list[float] = []
    for r in rows:
        if r.get("reset") and r.get("case") in (case, None):
            out = []
            continue
        if r.get("case") != case or r.get("gpu") != gpu or r.get("seconds") is None or r.get("shared"):
            continue
        out.append(float(r["seconds"]))
    return out


def judge(prev: list[float], seconds: float | None, window: int = WINDOW, slower: float = SLOWER,
          min_runs: int = MIN_RUNS) -> dict:
    """median of the last `window` earlier times, their number, the ratio and the verdict."""
    if seconds is None:
        return dict(median=None, n=0, ratio=None, verdict="FAILED")
    ref = prev[-window:]
    if len(ref) < min_runs:
        return dict(median=round(statistics.median(ref), 1) if ref else None, n=len(ref), ratio=None,
                    verdict="no history")
    med = statistics.median(ref)
    ratio = seconds / med if med > 0 else None
    v = "ok" if ratio is None else "SLOWER" if ratio > slower else "faster" if ratio < 1 / slower else "ok"
    return dict(median=round(med, 1), n=len(ref), ratio=None if ratio is None else round(ratio, 3), verdict=v)


def gpu_names() -> dict:
    """{uuid without the GPU- prefix: model name} of this machine's cards (nvidia-smi; {} without it)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    names = {}
    for line in out.strip().splitlines():
        u, _, n = line.partition(",")
        names[u.strip().removeprefix("GPU-")] = n.strip()
    return names


def from_guard(rows: list[dict], names: dict | None = None) -> list[dict]:
    """regression_guard rows (not its honesty checks) as timing rows: t, commit, case, seconds, gpu (model when known),
    shared."""
    names = gpu_names() if names is None else names
    out = []
    for r in rows:
        if str(r.get("case", "")).startswith("honesty:") or "case" not in r:
            continue
        g = r.get("gpu_name") or names.get(str(r.get("gpu") or "").removeprefix("GPU-")) or r.get("gpu")
        sh = r.get("gpu_shared")
        out.append(dict(t=r.get("t"), commit=r.get("commit"), case=r["case"],
                        seconds=None if r.get("verdict") == "FAILED" else r.get("seconds"), gpu=g,
                        **({"shared": sh} if sh else {})))
    return out


def add(path: str, timing: list[dict], source: str, slower: float = SLOWER, window: int = WINDOW) -> list[dict]:
    """Judge each timing row against the record (and the rows before it in `timing`), append them; the judged rows.
    A row already in the record (same case, time and commit) is skipped, so a replay (`nights`) adds only new nights.
    Rows without a GPU model (a guard without the GPU ledger: batch jobs) share one history per case."""
    rows = load(path)
    seen = {(r.get("case"), r.get("t"), r.get("commit")) for r in rows if r.get("t")}
    done = []
    for r in timing:
        if r.get("t") and (r["case"], r["t"], r.get("commit")) in seen:      # (a night added before: not twice)
            continue
        j = judge(history(rows, r["case"], r.get("gpu")), r.get("seconds"), window, slower)
        row = dict(r, source=source, **j)
        rows.append(row)
        done.append(row)
    if done:
        with open(path, "a", encoding="utf-8") as fh:
            for row in done:
                fh.write(json.dumps(row) + "\n")
    return done


def problem(r: dict, slower: float = SLOWER) -> str:
    """The text of a SLOWER row (nightly_guard's problem / issue line)."""
    return (f"{r['seconds']} s against the rolling median {r['median']} s of its last {r['n']} runs on "
            f"{r.get('gpu') or 'this GPU'} ({(r['ratio'] - 1) * 100:+.0f} %; flagged above "
            f"{(slower - 1) * 100:.0f} %)" + (" - the card was shared with other processes during the run"
                                              if r.get("shared") else ""))


def table(rows: list[dict], last: int = 10) -> str:
    out, by = [], {}
    for r in rows:
        if not r.get("reset"):
            by.setdefault(r["case"], []).append(r)
    for case, rs in by.items():
        out.append(case)
        for r in rs[-last:]:
            out.append(f"  {r.get('t') or '-':19s} {r.get('commit') or '-':8s} {r.get('seconds') or '-':>7} s  "
                       f"median {r.get('median') or '-':>7}  x{r.get('ratio') or '-':<6} {r.get('verdict')}"
                       + ("  (shared GPU)" if r.get("shared") else ""))
    return "\n".join(out)


def _nights(root: str) -> list[str]:
    """nightly_guard's real nights in start order (not dry runs, forced failures, test issues or --only runs)."""
    sys.path.insert(0, HERE)
    from nightly_guard import _night_order
    out = []
    base = os.path.join(root, "nights")
    for n in os.listdir(base) if os.path.isdir(base) else []:
        d = os.path.join(base, n)
        try:
            with open(os.path.join(d, "summary.json"), encoding="utf-8") as fh:
                s = json.load(fh)
        except (OSError, ValueError):
            continue
        if s.get("dry_run") or s.get("forced_failure") or s.get("test") or s.get("only"):
            continue
        if os.path.exists(os.path.join(d, "guard.jsonl")):
            out.append((_night_order(os.path.join(d, "summary.json"), s), d))
    return [d for _, d in sorted(out)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("run")
    p.add_argument("record")
    p.add_argument("config")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--gpu", default="0")
    p.add_argument("--only", nargs="*", default=None)
    p = sp.add_parser("add")
    p.add_argument("record")
    p.add_argument("guard", nargs="+")
    p.add_argument("--source", default="guard")
    p = sp.add_parser("nights")
    p.add_argument("record")
    p.add_argument("root")
    p = sp.add_parser("show")
    p.add_argument("record")
    p.add_argument("--last", type=int, default=10)
    p = sp.add_parser("accept")
    p.add_argument("record")
    p.add_argument("cases", nargs="*")
    p.add_argument("--note", default="")
    for p in sp.choices.values():
        if p.prog.split()[-1] in ("run", "add", "nights"):
            p.add_argument("--slower", type=float, default=SLOWER)
            p.add_argument("--window", type=int, default=WINDOW)
    a = ap.parse_args(argv)
    if a.cmd == "show":
        print(table(load(a.record), a.last))
        return 0
    if a.cmd == "accept":
        t = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(a.record, "a", encoding="utf-8") as fh:
            for c in a.cases or [None]:
                fh.write(json.dumps(dict(t=t, case=c, reset=True, note=a.note)) + "\n")
        return 0
    if a.cmd == "run":
        with open(a.config, encoding="utf-8") as fh:
            cfg = json.load(fh)
        res = cfg["results"]
        n0 = len(load(res))
        cmd = [a.python, os.path.join(HERE, "regression_guard.py"), "run", a.config, "--no-honesty", "--gpu", a.gpu]
        if a.only:
            cmd += ["--only", *a.only]
        rc = subprocess.call(cmd)
        guard = load(res)[n0:]
        print(f"[speed] regression_guard exit {rc}, {len(guard)} rows", flush=True)
    elif a.cmd == "add":
        guard = [r for g in a.guard for r in load(g)]
    else:
        guard = []
        for d in _nights(a.root):
            with open(os.path.join(d, "summary.json"), encoding="utf-8") as fh:
                commit = json.load(fh).get("commit")
            guard += [dict(r, commit=r.get("commit") if r.get("commit") not in (None, "unknown") else commit)
                      for r in load(os.path.join(d, "guard.jsonl"))]
    done = add(a.record, from_guard(guard), "nightly" if a.cmd == "nights" else a.cmd if a.cmd == "run" else
               a.source, a.slower, a.window)
    for r in done:
        print(f"[speed] {r['case']}: {r.get('seconds')} s, median {r.get('median')} ({r.get('n')}), "
              f"x{r.get('ratio')} {r['verdict']}", flush=True)
    return 1 if any(r["verdict"] == "SLOWER" for r in done) else 0


if __name__ == "__main__":
    sys.exit(main())
