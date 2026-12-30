# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Nightly regression guard: brings a dedicated checkout to origin/main, runs scripts/regression_guard.py on its cases,
keeps the night's results in a dated folder, compares them with the guard's baselines and with the previous night, and
reports a regression or a crash as a GitHub issue (or, when `gh` is not logged in, as a FAILED file in that folder).

    python3 scripts/nightly_guard.py ROOT --python ENV/bin/python [--gpu UUID[,UUID...]] [--repo OWNER/NAME]
                                     [--only NAME ...] [--dry-run] [--force-fail] [--test-issue] [--timeout-h 6]

ROOT (one folder per machine; nothing is written anywhere else):
    code/            a clone of the repository used only by this script: each night `git fetch origin main` and a
                     detached checkout of it (local changes are discarded; the dashboard's checkout is never touched)
    guard.json       the regression guard's CONFIG (cases, baselines, tolerances); each night runs a copy whose
                     `results` is the night's file, and the rows are then added to `results` (so the guard's
                     `accept` and `show` work on ROOT/guard.json as usual; dry runs and forced failures are not added)
                     The previous night compared against is the latest real night: not a dry run, forced failure,
                     --test-issue or --only run (ordered by start time: <date>_10 comes after <date>_9).
    config/          CELERIS_CONFIG_DIR of the guard's process
    nights/<date>/   guard.json (that night's copy), guard.jsonl (the guard's rows), guard.log, summary.json,
                     issue_<case>.md (what was or would be reported), FAILED (a problem that reached nobody)
    history.jsonl    one line per night; STATUS.txt the last night's table
    speed.jsonl      the cases' wall times, one line per case and night, each judged against the rolling median of
                     the same case on the same GPU model (scripts/speed_track.py; real nights only)

A problem is a case the guard calls REGRESSION or FAILED, a case without a row, a drop from the previous night larger
than the case's tolerance (a slow drift each night within tolerance of its baseline), a case slower than 1.10 x its
rolling median time (speed_track: the median of its last 7 nights on that GPU model; a deliberate change is accepted
with `speed_track.py accept ROOT/speed.jsonl CASE`), a honesty check of the guard
(tests/test_refine_honesty.py) that is not ok or, when guard.json names them ("honesty": [test names]), missing, or a
crash of this script's steps (fetch, install, the guard's process, a time-out). Each problem case gets an issue titled
"Nightly regression guard: <date> <case>" labelled `nightly-guard`; while such an issue is open, later nights comment
on it instead of opening another. --dry-run writes the issues' text and opens none. --force-fail points the first
case at a missing project, so the guard records FAILED in seconds (the failure path end to end). --test-issue marks
the issue as a test (title prefix, label `test`) and closes it after it is made. `--python` is a Python with
Celeris's requirements; the checkout is installed into it editable (again when pyproject.toml changes).
Exit status: 0 nothing found, 1 a regression or a slower case (status REGRESSION / SLOWER), 2 a crash or failed case.
Standard library only.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

LABEL = "nightly-guard"
TITLE = "Nightly regression guard: {date} {case}"


# (celeris.issuereport.Scrubber's rules, copied: this script uses the standard library only)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_GPU_UUID = re.compile(r"\b(?:GPU|MIG)-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b")
_UUID = re.compile(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b")
_IP_CAND = re.compile(r"(?<![\w.:])[0-9A-Fa-f:.]*[:.][0-9A-Fa-f:.]*(?![\w.:])")
# (a path after ":" too - ip:/export/x - while a URL's // never starts one)
_UNIX_PATH = re.compile(r"""(?<![\w/.~<>*-])/(?:[^\s/'"`()\[\],;:<>|*?]+/)+[^\s/'"`()\[\],;:<>|*?]*""")
_WIN_PATH = re.compile(r"""(?<![\w])[A-Za-z]:\\[^\s'")\]]*""")
_HOME_PATH = re.compile(r"""(?<![\w/])~/[^\s'"`()\[\],;:<>|*?]*""")
_INTERNAL_HOST = re.compile(r"(?i)\b[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:pvt|local|lan|internal|intranet|corp)\b")


def _ip(m: re.Match) -> str:
    """<ip> for an IPv4 address (also with :port) or an IPv6 one of at least 3 groups; anything else as it was."""
    import ipaddress
    s = m.group(0)
    head, sep, port = s.rpartition(":") if s.count(":") == 1 else ("", "", "")
    for cand, tail in ((s, ""), (head, sep + port)):
        try:
            ip = ipaddress.ip_address(cand)
        except ValueError:
            continue
        if ip.version == 4 or sum(1 for g in cand.split(":") if g) >= 3:
            return "<ip>" + tail
    return s


def scrub(text: str, root: str) -> str:
    """An issue's text without the machine's details (an issue is read by everyone with access to the repository):
    the nightly folder as <root>, every other absolute path (/srv, /var, /gpfs, /scratch, /mnt ..., ~/..., C:\\...)
    as <path>, e-mail addresses <email>, GPU / MIG UUIDs <gpu> (the guard logs the card it holds), other UUIDs <uuid>,
    IP addresses <ip>, internal host names (*.pvt, *.local, *.lan ...) and this machine's names <host>, the user's
    name <user>."""
    import getpass
    import socket
    t = text.replace(root, "<root>")
    t = _EMAIL.sub("<email>", t)
    t = _GPU_UUID.sub("<gpu>", t)
    t = _UUID.sub("<uuid>", t)
    t = _UNIX_PATH.sub("<path>", t)
    t = _WIN_PATH.sub("<path>", t)
    t = _HOME_PATH.sub("<path>", t)
    t = _INTERNAL_HOST.sub("<host>", t)
    t = _IP_CAND.sub(_ip, t)
    names = [(getpass.getuser(), "<user>"), (os.path.basename(os.path.expanduser("~")), "<user>")]
    for h in {socket.gethostname(), socket.getfqdn()}:
        names += [(h, "<host>"), (h.split(".")[0], "<host>")]
    for name, tag in sorted(set(names), key=lambda x: -len(x[0])):
        if name and len(name) >= 3 and name not in ("root", "localhost"):
            t = re.sub(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])", tag, t, flags=re.I)
    return t


def sh(cmd: list[str], log, timeout: float = 600, **kw) -> subprocess.CompletedProcess:
    log(f"$ {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
    for line in (r.stdout + r.stderr).splitlines()[-20:]:
        log(f"  {line}")
    return r


def night_dir(root: str, date: str) -> str:
    base = os.path.join(root, "nights", date)
    d, n = base, 2
    while os.path.exists(d):                    # a second run the same day keeps the first one's files
        d, n = f"{base}_{n}", n + 1
    os.makedirs(d)
    return d


def _night_order(path: str, s: dict) -> tuple:
    """A night's place in time: when it started, then its folder's run number (<date>_10 after <date>_9)."""
    name = os.path.basename(os.path.dirname(path))
    date, _, n = name.partition("_")
    return (str(s.get("started") or date), date, int(n) if n.isdigit() else 1)


def previous_summary(root: str, this: str) -> dict | None:
    """The latest earlier real night with rows. Not compared against: dry runs, forced failures, test-issue runs and
    runs of some cases only (--only), which are tries by hand, not nights."""
    nights = []
    for p in glob.glob(os.path.join(root, "nights", "*", "summary.json")):
        if os.path.dirname(p) == this:
            continue
        try:
            s = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if s.get("rows") and not (s.get("forced_failure") or s.get("dry_run") or s.get("test") or s.get("only")):
            nights.append((_night_order(p, s), s))
    return max(nights, key=lambda x: x[0])[1] if nights else None


def fetch(code: str, log) -> str:
    if not os.path.isdir(os.path.join(code, ".git")):
        raise RuntimeError(f"{code} is not a git clone (clone the repository there once)")
    for cmd in (["git", "-C", code, "fetch", "-q", "origin", "main"],
                ["git", "-C", code, "checkout", "-q", "--force", "--detach", "FETCH_HEAD"],
                ["git", "-C", code, "clean", "-q", "-fdx", "-e", "*.egg-info"]):
        r = sh(cmd, log, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd[3:5])} failed: {(r.stderr or r.stdout).strip()[-300:]}")
    return here_commit(code)


def here_commit(code: str) -> str:
    try:
        return subprocess.run(["git", "-C", code, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True,
                              timeout=60).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def sync_env(root: str, code: str, python: str, log) -> None:
    """pip install -e code/ into the guard's Python when pyproject.toml changed since the last install."""
    digest = hashlib.sha256(open(os.path.join(code, "pyproject.toml"), "rb").read()).hexdigest()
    mark = os.path.join(root, ".env_pyproject")
    if os.path.exists(mark) and open(mark).read().strip() == digest:
        return
    r = sh([python, "-m", "pip", "install", "-q", "-e", code], log, timeout=3600)
    if r.returncode:
        raise RuntimeError(f"pip install -e failed: {(r.stderr or r.stdout).strip()[-300:]}")
    with open(mark, "w") as fh:
        fh.write(digest)


def run_guard(a, root: str, code: str, night: str, cfg_path: str, log) -> int:
    env = dict(os.environ, PYTHONUNBUFFERED="1", CELERIS_CONFIG_DIR=os.path.join(root, "config"),
               CELERIS_SCRATCH="")
    env.pop("PYTHONPATH", None)
    cards = [c.strip() for c in a.gpu.split(",") if c.strip()]
    guard = os.path.join(code, "scripts", "regression_guard.py")
    if len(cards) > 1 and "comma-separated" not in open(guard, encoding="utf-8").read():
        cards = cards[:1]                       # (a guard that holds one GPU only: the first card)
    if cards:                                   # the guard holds the first of them the machine's GPU ledger grants
        env["CUDA_VISIBLE_DEVICES"] = ",".join(cards)
    os.makedirs(env["CELERIS_CONFIG_DIR"], exist_ok=True)
    cmd = [a.python, guard, "run", cfg_path,
           "--gpu", ",".join(str(i) for i in range(max(1, len(cards))))]
    if a.only:
        cmd += ["--only", *a.only]
    log(f"$ {' '.join(cmd)}  (CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')})")
    with open(os.path.join(night, "guard.log"), "w", encoding="utf-8") as out:
        p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=night, start_new_session=True)
        try:
            return p.wait(timeout=a.timeout_h * 3600)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
            raise RuntimeError(f"the guard did not finish in {a.timeout_h:g} h (killed)") from None


def compare(cfg: dict, rows: dict, prev: dict | None, only) -> tuple[list[dict], list[dict]]:
    """Per case: value, baseline, previous night, deltas, verdict; and the problems among them."""
    prev_rows = {r["case"]: r for r in (prev or {}).get("rows", [])}
    table, problems = [], []
    for c in cfg["cases"]:
        if only and c["name"] not in only:
            continue
        r, m, tol = rows.get(c["name"]), c["metric"], c.get("tolerance", 0.004)
        p = prev_rows.get(c["name"], {})
        v = r.get(m) if r else None
        e = dict(case=c["name"], metric=m, value=v, baseline=c.get("baseline"), tolerance=tol,
                 verdict=r.get("verdict") if r else "no result", seconds=r.get("seconds") if r else None,
                 previous=p.get(m), previous_commit=(prev or {}).get("commit"), job=r.get("job") if r else None,
                 error=r.get("error") if r else None, slower=r.get("slower") if r else None)
        e["delta_baseline"] = round(v - e["baseline"], 4) if v is not None and e["baseline"] is not None else None
        e["delta_previous"] = round(v - e["previous"], 4) if v is not None and e["previous"] is not None else None
        why = []
        if e["verdict"] in ("REGRESSION", "FAILED", "no result", "no score"):
            why.append(e["verdict"] + (f": {e['error']}" if e["error"] else ""))
        if e["delta_previous"] is not None and e["delta_previous"] < -tol:
            why.append(f"{e['delta_previous']:+.4f} from the previous night (tolerance {tol})")
        e["problem"] = "; ".join(why)
        table.append(e)
        if why:
            problems.append(e)
    if only and "honesty" not in only:
        return table, problems
    # the guard's honesty checks (tests/test_refine_honesty.py): a row each, no metric; the ones the CONFIG names
    # ("honesty": [test names]) must be there
    hon = {n: r for n, r in rows.items() if n.startswith("honesty:")}
    want = [f"honesty:{n}" for n in cfg.get("honesty") or ()]
    for name in list(hon) + [n for n in want if n not in hon]:
        r = hon.get(name)
        e = dict(case=name, metric=None, value=None, baseline=None, tolerance=None,
                 verdict=r.get("verdict") if r else "no result", seconds=r.get("seconds") if r else None,
                 previous=None, previous_commit=(prev or {}).get("commit"), job=None,
                 error=(r.get("error") if r else "no honesty row from the guard"), slower=None, delta_baseline=None,
                 delta_previous=None)
        e["problem"] = "" if e["verdict"] == "ok" else f"{e['verdict']}" + (f": {e['error']}" if e["error"] else "")
        table.append(e)
        if e["problem"]:
            problems.append(e)
    return table, problems


def speed(root: str, rows: dict, commit, table: list[dict], problems: list[dict], log) -> list[dict]:
    """The night's case times into ROOT/speed.jsonl (speed_track.add); a SLOWER case becomes a problem (its own, or
    added to the case's regression). Returns the judged rows; a failure of the record is logged, never the night's."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import speed_track
        timing = speed_track.from_guard([dict(r, commit=r.get("commit") if r.get("commit") not in (None, "unknown")
                                              else commit) for r in rows.values()])
        judged = speed_track.add(os.path.join(root, "speed.jsonl"), timing, "nightly")
    except Exception as e:                      # noqa: BLE001 - the speed record never fails a night
        log(f"speed record not written: {type(e).__name__}: {e}")
        return []
    by_case = {t["case"]: t for t in table}
    for r in judged:
        t = by_case.get(r["case"])
        if t is not None:
            t["speed"] = {k: r.get(k) for k in ("median", "n", "ratio", "verdict")}
        if r["verdict"] != "SLOWER" or t is None:
            continue
        why = "slower: " + speed_track.problem(r)
        if t in problems:
            t["problem"] = f"{t['problem']}; {why}"
        else:
            t["problem"], t["speed_only"] = why, True
            problems.append(t)
    return judged


def fmt(x) -> str:
    return "-" if x is None else str(x)


def issue_text(s: dict, e: dict | None, table: list[dict], log_tail: str) -> str:
    out = [f"The nightly regression guard (scripts/nightly_guard.py) found a problem on {s['date']}, commit "
           f"{s.get('commit') or '?'} of main (previous night: {s.get('previous_commit') or 'none'}).", ""]
    if e is not None:
        out += [f"**{e['case']}**: {e['problem']}", ""]
    else:
        out += [f"**The run itself**: {s.get('crash')}", ""]
    out += ["| case | metric | value | baseline | vs baseline | previous night | vs previous | verdict | s |",
            "|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        out.append(f"| {t['case']} | {fmt(t['metric'])} | {fmt(t['value'])} | {fmt(t['baseline'])} | "
                   f"{fmt(t['delta_baseline'])} | {fmt(t['previous'])} | {fmt(t['delta_previous'])} | "
                   f"{t['verdict']} | {fmt(t['seconds'])} |")
    out += ["", "Tolerance: the case's `tolerance` (band-mean map-model FSC; each case's repeat spread is in "
            "scripts/regression_guard.py's docstring, and a case with `repeats` is judged on the mean of its runs). A "
            "regression that is an intended change is accepted with `regression_guard.py accept` on the guard machine.",
            ""]
    if log_tail:
        out += ["Last lines of the guard's log:", "```", log_tail, "```"]
    if s.get("test"):
        out += ["", "_This is a test of the reporting path (--test-issue); it is closed at once._"]
    return "\n".join(out)


def gh_ok(log) -> bool:
    if not shutil.which("gh"):
        log("gh: not installed")
        return False
    r = subprocess.run(["gh", "auth", "status"], capture_output=True, text=True, timeout=60)
    log(f"gh auth status: exit {r.returncode}")
    return r.returncode == 0


def report(a, s: dict, cases: list[tuple[str, str]], night: str, log) -> list[str]:
    """Opens or comments on one issue per (case, text). Returns the issues' URLs."""
    for case, body in cases:
        with open(os.path.join(night, f"issue_{re.sub(r'[^A-Za-z0-9_.-]', '_', case)}.md"), "w", encoding="utf-8") as fh:
            fh.write(body + "\n")
    if a.dry_run:
        log(f"dry run: {len(cases)} issue text(s) written, none opened")
        return []
    if not gh_ok(log):
        with open(os.path.join(night, "FAILED"), "w", encoding="utf-8") as fh:
            fh.write(f"{s['date']}: problems in {', '.join(c for c, _ in cases)}; gh is not logged in here, so no "
                     "issue was opened. The texts are in issue_*.md.\n")
        log("gh is not logged in: FAILED written, no issue opened")
        return []
    labels = [LABEL] + (["test"] if a.test_issue else [])
    for name in labels:
        subprocess.run(["gh", "label", "create", name, "--repo", a.repo, "--force", "--color",
                        "b60205" if name == LABEL else "cccccc", "--description",
                        "Nightly regression guard" if name == LABEL else "A test"],
                       capture_output=True, text=True, timeout=60)
    r = subprocess.run(["gh", "issue", "list", "--repo", a.repo, "--label", LABEL, "--state", "open", "--limit", "200",
                        "--json", "number,title,url"], capture_output=True, text=True, timeout=60)
    open_issues = json.loads(r.stdout or "[]") if r.returncode == 0 else []
    urls = []
    for case, body in cases:
        title = ("[test] " if a.test_issue else "") + TITLE.format(date=s["date"], case=case)
        same = [i for i in open_issues if i["title"].endswith(f" {case}")
                and i["title"].startswith("[test]") == bool(a.test_issue)]
        if same:
            num = str(same[0]["number"])
            r = sh(["gh", "issue", "comment", num, "--repo", a.repo, "--body", f"Night of {s['date']}:\n\n{body}"], log,
                   timeout=120)
            url = same[0]["url"]
        else:
            cmd = ["gh", "issue", "create", "--repo", a.repo, "--title", title, "--body", body]
            for name in labels:
                cmd += ["--label", name]
            r = sh(cmd, log, timeout=120)
            url = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else ""
            if url and a.test_issue:
                sh(["gh", "issue", "close", url, "--repo", a.repo, "--comment",
                    "Closed: a test of the nightly guard's reporting path."], log, timeout=120)
        if r.returncode:
            with open(os.path.join(night, "FAILED"), "a", encoding="utf-8") as fh:
                fh.write(f"{s['date']}: the issue for {case} could not be opened: {r.stderr.strip()[-300:]}\n")
        elif url:
            urls.append(url)
    return urls


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("--python", required=True, help="a Python with Celeris's requirements (torch with the GPU)")
    ap.add_argument("--gpu", default="", help="the guard's cards (CUDA_VISIBLE_DEVICES): a UUID, or several of one model "
                    "(comma-separated), of which the guard holds the first the GPU ledger grants")
    ap.add_argument("--repo", default="dzyla/celeris", help="GitHub repository for the issues")
    ap.add_argument("--only", nargs="*", default=None, help="these cases only")
    ap.add_argument("--dry-run", action="store_true", help="write the issues' text, open none")
    ap.add_argument("--force-fail", action="store_true", help="the first case's project made missing (a FAILED row)")
    ap.add_argument("--test-issue", action="store_true", help="issues marked as a test and closed at once")
    ap.add_argument("--no-fetch", action="store_true", help="keep code/ as it is")
    ap.add_argument("--timeout-h", type=float, default=6.0, help="the guard's process is killed after this")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    code = os.path.join(root, "code")
    import fcntl                # here: a night runs on Linux, the tests of the records on every system
    lock = open(os.path.join(root, ".nightly.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another nightly guard run holds the lock; nothing done")
        return 0
    date = time.strftime("%Y-%m-%d")
    night = night_dir(root, date)
    logf = open(os.path.join(night, "nightly.log"), "w", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    t0 = time.time()
    s: dict = dict(date=date, night=os.path.basename(night), started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   dry_run=a.dry_run, forced_failure=a.force_fail, test=a.test_issue, only=a.only)
    prev = previous_summary(root, night)
    s["previous_night"], s["previous_commit"] = (prev or {}).get("night"), (prev or {}).get("commit")
    cfg = json.load(open(os.path.join(root, "guard.json"), encoding="utf-8"))
    for c in cfg["cases"]:                      # (as regression_guard.load: the metric key from the first band)
        lo, hi = (float(x) for x in c["bands"][0].split(","))
        c.setdefault("metric", "mm_band1" if c.get("region_mask_job") else f"mm_{lo:g}_{hi:g}")
    rc, master = None, None
    try:
        s["commit"] = here_commit(code) if a.no_fetch else fetch(code, log)
        log(f"commit {s['commit']}")
        sync_env(root, code, a.python, log)
        master = cfg.get("results")
        cfg["results"] = os.path.join(night, "guard.jsonl")
        if a.force_fail:
            first = next(c for c in cfg["cases"] if not a.only or c["name"] in a.only)
            first["project"] = os.path.join(night, "missing-project (forced failure)")
            log(f"forced failure: {first['name']} points at a missing project")
        cfg_path = os.path.join(night, "guard.json")
        with open(cfg_path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=1)
        rc = run_guard(a, root, code, night, cfg_path, log)
        log(f"guard exit {rc}")
    except Exception as e:                      # noqa: BLE001 - every failure of the night is reported
        s["crash"] = f"{type(e).__name__}: {e}"
        log(f"crash: {s['crash']}")
    rows = {}
    # only the night's own file: before the redirect (a fetch / install crash) cfg["results"] is the guard's cumulative
    # file, whose last rows are an earlier night's
    if cfg.get("results") == os.path.join(night, "guard.jsonl") and os.path.exists(cfg["results"]):
        for line in open(cfg["results"], encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows[r["case"]] = r
    if master and rows and not (a.dry_run or a.force_fail):   # the guard's own results file: `accept` / `show` read it
        with open(master, "a", encoding="utf-8") as fh:
            for r in rows.values():
                fh.write(json.dumps(r) + "\n")
    table, problems = compare(cfg, rows, prev, a.only)
    if rows and not (a.dry_run or a.force_fail or a.test_issue or a.only):
        s["speed"] = speed(root, rows, s.get("commit"), table, problems, log)
    s.update(rows=list(rows.values()), table=table, guard_exit=rc, seconds=round(time.time() - t0, 1))
    if rc not in (None, 0, 1, 2) and "crash" not in s:
        s["crash"] = f"the guard's process ended with exit status {rc}"
    log_tail = ""
    if problems or s.get("crash"):
        try:
            lines = open(os.path.join(night, "guard.log"), encoding="utf-8", errors="replace").read().splitlines()
            log_tail = "\n".join(lines[-40:])
        except OSError:
            pass
    texts = [(e["case"], issue_text(s, e, table, log_tail)) for e in problems]
    if s.get("crash") and not any(not e.get("speed_only") for e in problems):   # (a slower case never hides it)
        texts.append(("run", issue_text(s, None, table, log_tail)))
    texts = [(c, scrub(t, root)) for c, t in texts]                  # (no machine paths, user or host in an issue)
    s["problems"] = [dict(case=e["case"], problem=e["problem"]) for e in problems]
    s["issues"] = report(a, s, texts, night, log) if texts else []
    status = 2 if s.get("crash") or any(e["verdict"] in ("FAILED", "no result", "no score") for e in problems) \
        else 1 if problems else 0
    s["status"] = ["ok", "REGRESSION", "FAILED"][status]
    if status == 1 and all(e.get("speed_only") for e in problems):
        s["status"] = "SLOWER"
    with open(os.path.join(night, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(s, fh, indent=1, default=float)
    with open(os.path.join(root, "history.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({k: s.get(k) for k in ("night", "commit", "status", "problems", "issues", "seconds",
                                                   "dry_run", "forced_failure", "test")}) + "\n")
    lines = [f"{s['night']} commit {s.get('commit')}: {s['status']}" + (f" ({s['crash']})" if s.get("crash") else "")]
    for t in table:
        sp = t.get("speed") or {}
        lines.append(f"  {t['case']:20s} {fmt(t['metric']):11s} {fmt(t['value']):8s} baseline {fmt(t['baseline']):8s} "
                     f"previous {fmt(t['previous']):8s} {t['verdict']}"
                     + (f"  {fmt(t['seconds'])} s (median {fmt(sp.get('median'))}, {sp.get('verdict')})" if sp else "")
                     + (f"  <- {t['problem']}" if t['problem'] else ""))
    with open(os.path.join(root, "STATUS.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    log("\n".join(lines))
    return status


if __name__ == "__main__":
    sys.exit(main())
