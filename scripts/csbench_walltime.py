# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Wall times of the Celeris-vs-cryoSPARC benchmark jobs, both programs on the same boundaries
(docs/benchmark-vs-cryosparc.md, "Matched wall times").

usage:
  python scripts/csbench_walltime.py ROWS.json OUT.json --cs-project CS_PROJECT_DIR

ROWS.json (private: it names project folders and data sets):
  [{"id": "REF-3", "row": "Refinement, <data set> 39,352", "in": ["table3", "figure"],
    "cs": ["JNN"],                                   # cryoSPARC jobs of the row (summed)
    "cel": [["/path/to/celeris/project", 77]]},      # Celeris jobs of the row (summed)
   ...]
The record and the printed lines name each row by its anonymous "id" (R01, R02 ... in file
order when none is given) only: the row's label, the projects and the jobs' labels stay in ROWS.json.

Per job, read-only:
  cryoSPARC  job.json: queued_at, launched_at, started_at, running_at, completed_at.
  Celeris    the catalog's created (the job made by the harness, inputs already finished), job.json run_started (the
             scheduler starting the job's process) and run_finished (status finished: every output written), summary
             seconds, and from the run log the algorithm's own time (Class2D "[done] ... in X s"; Refine3D /
             InitialModel from the line "particles loaded" to the line "final resolution"; MotionCtf none).
Boundaries reported (s, summed over the row's jobs):
  outer        request -> outputs written: cryoSPARC queued_at -> completed_at; Celeris created -> run_finished
  process      the job's process start -> finished: cryoSPARC started_at -> completed_at (the time the record used);
               Celeris run_started -> run_finished (= summary seconds, the time the record used)
  internal     Celeris only: the algorithm's logged time (excludes process start, reading the particles, and the
               final FSC / sharpening / local resolution / writing)
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celeris import catalogdb  # noqa: E402
from public_record import public_arguments  # noqa: E402

LOG_T = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")


def iso(v):
    if isinstance(v, dict):
        v = v.get("$date")
    if not v:
        return None
    return dt.datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()


def cs_job(project, uid):
    j = json.load(open(os.path.join(project, uid, "job.json")))
    t = {k: iso(j.get(k)) for k in ("created_at", "queued_at", "launched_at", "started_at", "running_at",
                                    "completed_at")}
    return dict(job=uid, type=j.get("job_type") or j.get("type"), status=j.get("status"),   # (type: the archived form)
                outer_s=round(t["completed_at"] - t["queued_at"], 1),
                process_s=round(t["completed_at"] - t["started_at"], 1),
                after_running_s=round(t["completed_at"] - t["running_at"], 1),
                queue_to_start_s=round(t["started_at"] - t["queued_at"], 1))


def log_time(line):
    m = LOG_T.match(line)
    return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp() if m else None


def internal_seconds(typ, log_lines):
    """The algorithm's own time from the run log (None when the log does not say)."""
    if typ == "Class2D":
        for ln in log_lines:
            m = re.search(r"\[done\] \d+ iterations in ([\d.]+)s", ln)
            if m:
                return float(m.group(1)), "Class2D [done] line"
        return None, ""
    if typ in ("Refine3D", "InitialModel"):
        t_load = t_end = None
        for ln in log_lines:
            if "[load] all" in ln or "[load] waited" in ln:
                t_load = log_time(ln)
            if t_end is None and "final resolution" in ln:
                t_end = log_time(ln)
        if t_load and t_end:
            return t_end - t_load, "log: particles loaded -> final resolution (1 s resolution)"
    return None, ""


def cel_job(root, jid):
    d = glob.glob(os.path.join(root, "jobs", f"{jid:03d}_*"))[0]
    j = json.load(open(os.path.join(d, "job.json")))
    p = j.get("params", {})
    s = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else {}
    c = catalogdb.connect(os.path.join(root, "project.db"), readonly=True)
    try:
        created = c.execute("SELECT created FROM jobs WHERE id=?", (jid,)).fetchone()[0]
    finally:
        c.close()
    logs = sorted(glob.glob(os.path.join(d, "*_run.log")))
    lines = open(logs[0], errors="replace").read().splitlines() if logs else []
    internal, how = internal_seconds(j["type"], lines)
    rs, rf = p.get("run_started"), p.get("run_finished")
    return dict(job=f"{jid:03d}", type=j["type"], status=j["status"],
                outer_s=round(rf - created, 1), process_s=round(rf - rs, 1), summary_seconds=s.get("seconds"),
                created_to_start_s=round(rs - created, 1),
                internal_s=None if internal is None else round(internal, 1), internal_from=how,
                resolution_a=s.get("resolution_a"), resolution_interp_a=s.get("resolution_interp_a"),
                gpu=p.get("run_gpus"))


def total(jobs, key):
    v = [j.get(key) for j in jobs]
    return None if not v or any(x is None for x in v) else round(sum(v), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows")
    ap.add_argument("out")
    ap.add_argument("--cs-project", required=True)
    a = ap.parse_args()
    out = dict(arguments=public_arguments(a), rows=[])
    for i, r in enumerate(json.load(open(a.rows)), 1):
        rid = str(r.get("id") or f"R{i:02d}")
        cs = [cs_job(a.cs_project, u) for u in r.get("cs", [])]
        cel, missing = [], []
        for root, jid in r.get("cel", []):
            try:
                cel.append(cel_job(root, int(jid)))
            except Exception as e:                       # noqa: BLE001 - a job whose record is gone is reported
                missing.append(f"{int(jid):03d}: {type(e).__name__}")
        row = dict(row=rid, used_in=r.get("in", []),
                   cryosparc=dict(jobs=cs, outer_s=total(cs, "outer_s"), process_s=total(cs, "process_s")),
                   celeris=dict(jobs=cel, outer_s=total(cel, "outer_s"), process_s=total(cel, "process_s"),
                                internal_s=total(cel, "internal_s"), missing=missing or None))
        if r.get("cel_unrecorded"):
            row["celeris"]["unrecorded"] = r["cel_unrecorded"]
        out["rows"].append(row)
        print(row["row"], "| cryoSPARC outer", row["cryosparc"]["outer_s"], "process", row["cryosparc"]["process_s"],
              "| Celeris outer", row["celeris"]["outer_s"], "process", row["celeris"]["process_s"], "internal",
              row["celeris"]["internal_s"], missing or "")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
