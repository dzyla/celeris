# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Regression guard: a fixed set of short refinements on benchmark projects, each scored against a fixed docked model
and compared with its baseline, so a loss in map quality shows within an hour of the commit that caused it.

Why: one change (the box-edge window in alignment) cost LocalRefine on HCN1 0.027 map-model FSC (4.5-3.6 A, 0.413
-> 0.386), and only an unrelated benchmark showed it.

Noise: repeats of one job on one card are not bit-identical, and a decision near its threshold (which particles a
late rescue moves) turns last-bit differences into a few particles (G5's iteration-7 rescue: 1078 / 1080 / 1081 in
three runs; the logs agree line for line before it) and on some cases into a visible score difference. Seeds are fixed
and the guard runs on one GPU; the cause is not isolated: with torch's deterministic algorithms on and the float32-
atomic insertion kernels off (CELERIS_SPLAT_SCATTER=0: the torch path), G5 still gave 0.6079 / 0.6043. The
spread (max - min of the case's metric) measured on one commit (guard cases in the nightly config's
order G1-G6, one GPU per run): RTX PRO 4500 Blackwell, 6 runs each - G1 0, G2 0, G3 0.0025 (0.6925-0.6950), G4 0.0001,
G5 0.0041 (0.6043-0.6084, sd 0.0019), G6 0.0002; RTX A5000 (the nightly card), 3 runs each and the night's run -
G1 0, G2 0, G3 0.0005, G4 0.0002, G5 0.0007 (0.6055-0.6062), G6 0. (An older record said "repeats agree within
0.0006": true for G1, G2, G4, G6 on both cards and for every case on the A5000, not for G3 and G5 on the Blackwell
card.) The tolerance 0.004 is far above the noise of G1, G2, G4 and G6 and far below a real regression; on the
Blackwell card G5's single runs spread as much as the tolerance (one run against a one-run baseline: ~7 % of nights
would read REGRESSION on noise alone) and G3's over half of it. Such a case sets "repeats": N in CONFIG - it runs N
times, is judged on the mean of its runs (the row keeps each run's score, their spread and jobs) and `accept` takes
the mean as its baseline: with 3 runs and a 3-run baseline G5's false alarms there fall to ~0.5 %, while a drop of the
mean beyond the tolerance still fails. A config on a card without a measured spread: "repeats": 3 for G3 and G5
(about +18 min on the Blackwell card), 1 for the others. Baselines are per card (G3: 0.6931 Blackwell mean, 0.6948
A5000).

    python scripts/regression_guard.py run CONFIG.json [--only NAME ...] [--keep] [--gpu 0[,1,...]] [--no-honesty]
    python scripts/regression_guard.py accept CONFIG.json [--only NAME ...]   # last run's scores become the baselines
    python scripts/regression_guard.py show CONFIG.json

CONFIG.json (machine-specific, not in the repository):

    {"results": "/path/guard.jsonl",
     "cases": [{"name": "hcn1_refine3d", "project": "/path/p/hcn1", "type": "Refine3D",
                "inputs": {"particles": 4, "reference": 5}, "settings": {"sym": "C4", "pad": 2},
                "model": "/path/fit_hcn1.cif", "mask_job": 90, "bands": ["4.5,3.6", "6,4.5"],
                "metric": "mm_4.5_3.6", "tolerance": 0.004, "repeats": 1, "baseline": null, "baseline_seconds": null}]}

Each case runs one job (`repeats`: that many) inline in this process (label guard_<commit>_<name>; the projects should be clones made for
the guard: jobs are added to them), scores it with scripts/soft_insert_eval.py's scorer (map-model FSC in the model's
mask, and in the mask of `mask_job` - default the job's own - when its box matches; with `region_mask_job`, a focused refinement's
case, map-model FSC in that mask times the model's, as scripts/localrefine_presets_eval.py: metric mm_band1, mm_band2) and appends a row to `results`: commit, case, job, seconds,
resolution, every score, the baseline, the difference and a verdict (ok / REGRESSION / better / no baseline; slower
than 1.5 x baseline_seconds is noted), the card (gpu UUID, gpu_name) and gpu_shared when other processes used it
during the case (SharedGpu; scripts/speed_track.py's nightly timing record reads these rows). The job is deleted after
scoring unless --keep. Exit status 1 when any case
regressed, 2 when a case failed to run.

Before the cases, every run also runs tests/test_refine_honesty.py with pytest in a process of its own on the held GPU
(~30 s on an RTX A5000; pytest must be installed in the guard's environment):
known-truth simulated particles whose reported resolution must match the map's, and pure-noise particles that must
report nothing past their start with and without the dynamic solvent mask (the check that catches a reference mask
shared between the halves). One row per check, case "honesty:<test>", verdict ok / HONESTY FAILED (exit status 1) / FAILED (exit
status 2: an error, a skipped or xfailed check, no report, or an expected check - HONESTY_EXPECTED, or the CONFIG's
"honesty": [test names] - not reported); --no-honesty skips them, and with --only they run when "honesty" is named.
Opt-in checks (HONESTY_OPT_IN: the "external" prior arm) are deselected unless their variable is set.

A typical setup: a folder on a cluster with slim copies of the projects (the cases' job lineage, in-place stacks copied
once; 33 GB for six cases), code/ = a clone of the repository kept up to date, run.sh = ONE batch job (one GPU node, all
six cases, ~18 min on an RTX A5000), submit.sh = submits it only when code/ has a commit not yet guarded and no guard
job is queued (e.g. from a nightly cron line), results in guard.jsonl / STATUS.txt / SUBMISSIONS. Baselines measured at
the guard's reference version: beta-gal 0.5208, T20S 0.6139, HCN1 0.5306, HCN1 LocalRefine 0.4124, CB1 0.4852, INX-6 0.4692.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

TOLERANCE = 0.004           # band-mean drop that counts as a regression (repeat spreads per case: the docstring)
SLOWER = 1.5                # x baseline_seconds: noted, not a failure
HONESTY = "honesty"         # --only name and case prefix of tests/test_refine_honesty.py's checks


def commit() -> str:
    try:
        return subprocess.run(["git", "-C", os.path.join(HERE, ".."), "rev-parse", "--short=8", "HEAD"],
                              capture_output=True, text=True, timeout=20).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    for c in cfg["cases"]:
        lo, hi = (float(x) for x in c["bands"][0].split(","))       # (the scorer's key: mm_3.5_3 for "3.5,3.0")
        c.setdefault("metric", "mm_band1" if c.get("region_mask_job") else f"mm_{lo:g}_{hi:g}")
        c.setdefault("tolerance", TOLERANCE)
    return cfg


def save(path: str, cfg: dict) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=1)
    os.replace(tmp, path)


def verdict(case: dict, row: dict) -> str:
    v, b = row.get(case["metric"]), case.get("baseline")
    if v is None or not math.isfinite(float(v)):
        return "no score"
    if b is None:
        return "no baseline"
    d = v - b
    return "REGRESSION" if d < -case["tolerance"] else "better" if d > case["tolerance"] else "ok"


def mean_row(case: dict, runs: list) -> dict:
    """One row from a case's repeats (CONFIG "repeats"): every number all runs report replaced by their mean (the
    verdict, `accept` and the nightly comparisons read the mean), each run's metric in "runs", their spread (max - min)
    and the jobs; a repeat without a finite score is an error (the case FAILED). One run: its row unchanged."""
    if len(runs) == 1:
        return runs[0]
    m = [r.get(case["metric"]) for r in runs]
    if any(not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) for x in m):
        raise ValueError(f"a repeat of {case['name']} gave no score ({case['metric']}: {m})")
    row = dict(runs[0])
    for k, v in runs[0].items():
        vals = [r.get(k) for r in runs]
        if isinstance(v, (int, float)) and not isinstance(v, bool) and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals):
            row[k] = round(sum(vals) / len(vals), 1 if k == "seconds" else 5)
    row.update(runs=m, jobs=[r.get("job") for r in runs], spread=round(max(m) - min(m), 4))
    return row


def run_case(case: dict, tag: str, keep: bool, log) -> dict:
    import celeris as cel
    import soft_insert_eval as sie
    from celeris import gpu
    prj = cel.open(case["project"])
    label = f"guard_{tag}_{case['name']}"
    t0 = time.time()
    r = prj.run(case["type"], inline=True, label=label, **case.get("inputs", {}), **case.get("settings", {}))
    seconds = time.time() - t0
    s = r.summary
    s = s() if callable(s) else s
    jid = int(r.id)
    if case.get("region_mask_job"):     # a focused refinement: map-model FSC in that mask x the model's (LocalRefine)
        import numpy as np
        import localrefine_presets_eval as lpe
        from celeris import modelval
        focus, _ = prj.job(int(case["region_mask_job"])).mask()
        bands = [tuple(float(x) for x in b.split(",")) for b in case["bands"]]
        score = lpe.model_score(prj.job(jid), modelval.read_model(case["model"]), np.asarray(focus, np.float32), bands)
    else:                               # map-model FSC in the model's mask (soft_insert_eval's scorer)
        out = os.path.join(os.path.dirname(os.path.abspath(case["_results"])), f".score_{os.getpid()}.jsonl")
        if os.path.exists(out):
            os.remove(out)
        sie.cmd_score(SimpleNamespace(project=case["project"], jobs=[str(jid)], model=case["model"],
                                      flip=bool(case.get("flip")), mask_job=str(case.get("mask_job") or jid),
                                      bands=case["bands"], out=out))
        with open(out, encoding="utf-8") as fh:
            score = json.loads(fh.readline())
        os.remove(out)
    gpu.empty_cache()
    row = dict(case=case["name"], job=r.name, seconds=round(seconds, 1), resolution_a=s.get("resolution_a"),
               **{k: v for k, v in score.items() if k not in ("job", "label")})
    if not keep:                        # to Trash/ (delete_tree), then that Trash folder removed: the guard's own job
        try:
            import shutil
            st = prj.store
            for d in st.delete_tree(jid, confirm=len(st.descendants(jid)) + 1):
                shutil.rmtree(d, ignore_errors=True)
        except Exception as e:          # (a kept job costs disk, not correctness)
            log(f"{case['name']}: not deleted ({e!r})")
    return row


HONESTY_EXPECTED = (            # tests/test_refine_honesty.py's checks a run must report (CONFIG "honesty" overrides)
    "test_reported_resolution_is_the_maps",
    "test_poses_come_back_at_high_snr",
    "test_noise_without_a_solvent_mask_reports_nothing_past_the_start",
    "test_noise_with_the_dynamic_mask_reports_nothing_past_the_start[False]",
    "test_noise_with_the_dynamic_mask_reports_nothing_past_the_start[True]",
    "test_signal_with_local_regularisation",
)
HONESTY_TIMEOUT = 3600          # s for the whole file (~30 s on one RTX A5000)
# Opt-in checks: a parametrisation that measures only when its variable names something to test (the "external" prior
# arm: CELERIS_HONESTY_PRIOR=file.py:factory). Without the variable it is deselected, not run and reported as a skip:
# otherwise every nightly run reads FAILED on its three skips. Any other skip stays FAILED.
HONESTY_OPT_IN = {"CELERIS_HONESTY_PRIOR": "external"}
# known open problems kept visible in the file as xfail tests, not guard checks (an xfail reads FAILED here)
HONESTY_KNOWN_OPEN = ("pad1_noise_resolution_open_problem", "symmetric_noise_from_a_coarse_start_open_problem")
# one parametrisation of a check kept as an xfail (ref_denmod with the held-out local_reg on pure noise, 8 of 12 cases)
HONESTY_KNOWN_OPEN_IDS = ("tests/test_refine_honesty.py::test_prior_noise_reports_nothing_past_the_start[ref_denmod_heldout]",)


def honesty_deselect(env) -> list:
    """pytest arguments that leave out the opt-in checks whose variable is not set in env, and the known open
    problems (HONESTY_KNOWN_OPEN)."""
    off = [k for v, k in HONESTY_OPT_IN.items() if not env.get(v)] + list(HONESTY_KNOWN_OPEN)
    args = [x for node in HONESTY_KNOWN_OPEN_IDS for x in ("--deselect", node)]
    return args + (["-k", " and ".join(f"not {k}" for k in off)] if off else [])


def honesty_rows(junit: str) -> list:
    """One row per test case of pytest's JUnit XML: passed ok, a failure HONESTY FAILED (its assertion, with the
    measured numbers), an error FAILED, skipped / xfailed FAILED (a check that did not measure is not a pass)."""
    import xml.etree.ElementTree as ET
    rows = []
    for tc in ET.parse(junit).getroot().iter("testcase"):
        row = dict(case=f"{HONESTY}:{tc.get('name')}", verdict="ok", seconds=round(float(tc.get("time") or 0), 1))
        for kind, verdict in (("failure", "HONESTY FAILED"), ("error", "FAILED"), ("skipped", "FAILED")):
            el = tc.find(kind)
            if el is not None:
                msg = (el.get("message") or el.text or "").strip()
                row.update(verdict=verdict, error=(f"{kind}: " if kind != "failure" else "") + msg[:400])
                break
        rows.append(row)
    return rows


def honesty_env(gpu_id) -> dict:
    """The pytest process's environment: the guard's GPU (gpu_id: an index into this process's visible GPUs) as its
    only one, no ledger of its own (this process holds the slot)."""
    env = dict(os.environ, CELERIS_GPU_LOCKS="off", PYTHONUNBUFFERED="1")
    vis = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = vis[gpu_id] if gpu_id < len(vis) else str(gpu_id)
    return env


def run_honesty(log, gpu_id=0, expected=HONESTY_EXPECTED) -> list:
    """tests/test_refine_honesty.py run by pytest in a process of its own on the guard's GPU (before this process
    makes a GPU context: exclusive-process GPUs take one); its JUnit report -> one row per check, plus a FAILED row
    for every expected check that was not reported (renamed, moved into a class, not collected)."""
    import tempfile
    root = os.path.join(HERE, "..")
    fd, junit = tempfile.mkstemp(prefix="guard_honesty_", suffix=".xml")
    os.close(fd)
    os.remove(junit)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "junit_family=xunit2",
           f"--junitxml={junit}", os.path.join("tests", "test_refine_honesty.py")]
    env = honesty_env(gpu_id)
    cmd += honesty_deselect(env)
    try:
        p = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True,
                           timeout=HONESTY_TIMEOUT)
        tail = (p.stdout + p.stderr).strip()[-400:]
        rows = honesty_rows(junit) if os.path.exists(junit) else []
    except subprocess.TimeoutExpired:
        rows, tail = [], f"pytest did not finish in {HONESTY_TIMEOUT} s"
    except Exception as e:              # (an unreadable report)
        rows, tail = [], repr(e)[:400]
    finally:
        if os.path.exists(junit):
            os.remove(junit)
    if not rows:
        rows = [dict(case=f"{HONESTY}:run", verdict="FAILED", error=f"no checks reported: {tail}")]
    got = {r["case"] for r in rows}
    rows += [dict(case=f"{HONESTY}:{n}", verdict="FAILED", error="expected check not reported")
             for n in expected if f"{HONESTY}:{n}" not in got]
    for r in rows:
        log(f"{r['case']}: {r['verdict']} ({r.get('seconds', '-')} s){' ' + r['error'] if 'error' in r else ''}")
    return rows


def cmd_run(a) -> int:
    cfg = load(a.config)
    from celeris.cli import _hold_gpus
    ids = [int(x) for x in str(a.gpu).split(",") if x.strip()]
    held = _hold_gpus(ids, 1)            # the machine's GPU ledger, as every Celeris process: the first of ids free
    card = card_name = None
    if held:                             # (the jobs keep to the held GPU: gpu.usable)
        from celeris import gpu
        card = gpu.uuid(held[0]) or str(held[0])
        try:
            card_name = gpu.name(held[0])
        except Exception:               # noqa: BLE001 - telemetry only
            card_name = None
        print(f"[guard] GPU {held[0]} ({card})", flush=True)
    tag = commit()
    worst = 0
    if not a.no_honesty and (not a.only or HONESTY in a.only):
        gid = held[0] if held else (ids[0] if ids else None)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")      # one time for the whole run: `show` groups its rows by it
        for row in run_honesty(lambda *x: print("[guard]", *x, flush=True), gid,
                               tuple(cfg.get("honesty") or HONESTY_EXPECTED)):
            worst = max(worst, {"ok": 0, "HONESTY FAILED": 1}.get(row["verdict"], 2))
            row.update(commit=tag, t=stamp, **({"gpu": card} if card else {}))
            with open(cfg["results"], "a", encoding="utf-8") as fo:
                fo.write(json.dumps(row, default=float) + "\n")
    for case in cfg["cases"]:
        if a.only and case["name"] not in a.only:
            continue
        case["_results"] = cfg["results"]
        print(f"[guard] {case['name']}: {case['type']} on {case['project']} ({tag})", flush=True)
        shared = SharedGpu(card)
        try:
            n = max(1, int(case.get("repeats") or 1))
            runs = []
            for k in range(n):
                runs.append(run_case(case, tag, a.keep, lambda *x: print("[guard]", *x, flush=True)))
                if n > 1:
                    print(f"[guard] {case['name']}: run {k + 1} of {n}: {case['metric']} {runs[-1].get(case['metric'])}",
                          flush=True)
            row = mean_row(case, runs)
            row["verdict"] = verdict(case, row)
            if case.get("baseline") is not None and row.get(case["metric"]) is not None:
                row["delta"] = round(row[case["metric"]] - case["baseline"], 4)
            if case.get("baseline_seconds") and row["seconds"] > SLOWER * case["baseline_seconds"]:
                row["slower"] = round(row["seconds"] / case["baseline_seconds"], 2)
            worst = max(worst, 1 if row["verdict"] == "REGRESSION" else 0)
        except Exception as e:
            traceback.print_exc()
            row = dict(case=case["name"], verdict="FAILED", error=repr(e)[:400])
            worst = 2
        sh = shared.result()
        row.update(commit=tag, t=time.strftime("%Y-%m-%dT%H:%M:%S"), metric=case["metric"],
                   baseline=case.get("baseline"), **({"gpu": card} if card else {}),
                   **({"gpu_name": card_name} if card_name else {}), **({"gpu_shared": sh} if sh else {}))
        with open(cfg["results"], "a", encoding="utf-8") as fo:
            fo.write(json.dumps(row, default=float) + "\n")
        print(f"[guard] {case['name']}: {row['verdict']} {case['metric']} {row.get(case['metric'])} "
              f"(baseline {case.get('baseline')}, delta {row.get('delta')}) {row.get('seconds')} s", flush=True)
    return worst


class SharedGpu:
    """Other compute processes on the guard's card while a case runs (nvidia-smi every `every` s, this process left
    out): result() = {"processes": most seen at once, "memory_mib": most memory they held} or None when the card was
    the guard's alone (scripts/speed_track.py leaves shared runs out of its medians). A MIG slice is not matched (the
    query names the card); a failed query counts as no other process."""

    def __init__(self, card: str | None, every: float = 15.0):
        import threading
        self.card = (card or "").removeprefix("GPU-")
        self.every, self.most, self.mem = every, 0, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True) if self.card else None
        if self._t:
            try:
                self._t.start()
            except RuntimeError:
                self._t = None

    def sample(self) -> None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        except Exception:               # noqa: BLE001 - telemetry: never the case's failure
            return
        n = m = 0
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) < 3 or f[1].removeprefix("GPU-") != self.card or f[0] == str(os.getpid()):
                continue
            n += 1
            m += int(f[2]) if f[2].isdigit() else 0
        self.most, self.mem = max(self.most, n), max(self.mem, m)

    def _loop(self) -> None:
        while True:
            self.sample()
            if self._stop.wait(self.every):
                return

    def result(self) -> dict | None:
        if self._t:
            self._stop.set()
            self._t.join(timeout=60)
            self.sample()
        return dict(processes=self.most, memory_mib=self.mem) if self.most else None


def last_rows(cfg: dict) -> dict:
    rows = {}
    if os.path.exists(cfg["results"]):
        for line in open(cfg["results"], encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows[r["case"]] = r
    return rows


def cmd_accept(a) -> int:
    cfg = load(a.config)
    rows = last_rows(cfg)
    for case in cfg["cases"]:
        r = rows.get(case["name"])
        if (a.only and case["name"] not in a.only) or r is None or r.get(case["metric"]) is None:
            continue
        case["baseline"], case["baseline_seconds"] = r[case["metric"]], r.get("seconds")
        case["baseline_commit"] = r.get("commit")
        print(f"{case['name']}: baseline {case['metric']} = {case['baseline']} ({r.get('commit')}, {r.get('seconds')} s)")
    save(a.config, cfg)
    return 0


def cmd_show(a) -> int:
    cfg = load(a.config)
    rows = last_rows(cfg)
    for case in cfg["cases"]:
        r = rows.get(case["name"], {})
        print(f"{case['name']:22s} {case['metric']:12s} baseline {case.get('baseline')!s:8s} last {r.get(case['metric'])!s:8s} "
              f"{r.get('verdict', '-'):12s} {r.get('commit', '')} {r.get('t', '')}")
    honesty = {n: r for n, r in rows.items() if n.startswith(HONESTY + ":")}
    newest = max((_when(r) for r in honesty.values()), default=None)
    gone = []
    for name, r in honesty.items():
        if newest is not None and _when(r) is not None and newest - _when(r) > LAST_RUN_S:
            gone.append((name, r))
            continue
        print(f"{name:60s} {r.get('verdict', '-'):14s} {r.get('commit', '')} {r.get('t', '')}")
    # A check the newest honesty run did not report (renamed, removed, or an opt-in arm deselected since) is not the
    # code's present state: listed apart with its last verdict, never as a current FAILED.
    for name, r in gone:
        print(f"{name:60s} {'not run since':14s} last {r.get('verdict', '-')} {r.get('commit', '')} {r.get('t', '')}")
    return 0


LAST_RUN_S = 600       # honesty rows within this of the newest one belong to the newest run (older rows: one per check)


def _when(r: dict):
    try:
        return time.mktime(time.strptime(r.get("t", ""), "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "accept", "show"):
        p = sub.add_parser(name)
        p.add_argument("config")
        p.add_argument("--only", nargs="*", default=None)
        if name == "run":
            p.add_argument("--keep", action="store_true", help="keep the guard's jobs in the projects")
            p.add_argument("--no-honesty", action="store_true", help="skip tests/test_refine_honesty.py's checks")
            p.add_argument("--gpu", default="0", help="the visible GPU to hold (CUDA_VISIBLE_DEVICES picks the card); "
                           "several, comma-separated: the first one the ledger grants (cards of one model)")
    a = ap.parse_args(argv)
    return dict(run=cmd_run, accept=cmd_accept, show=cmd_show)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
