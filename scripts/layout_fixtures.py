# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Projects made to be looked at by scripts/dashboard_layout.py (--fixture NAME): the project is written in ROOT, then
this process becomes the dashboard serving it (os.execv).

    python scripts/layout_fixtures.py runstrip ROOT --port P --workdir W

runstrip: a masked map (ImportMap 001; its snapshot is the input card's thumbnail) and three jobs running on it whose
progress.json (progress.py) gives run strips of 3, 8 and 12 stages - the 8-stage one in the middle of a stage with a
long detail line ("rotamers placed in the density of every chain: 5 of 48 residue groups (4 at a time)"), the
12-stage one with long stage names. The job page of a running job draws that strip (dash.js runStrip); its stages
must fit the page at every window size (dashboard_layout.py RUNSTRIP). Prints "jobs: NNN NNN ..." (the pages to check)
before the dashboard's own lines.

The jobs run in a process of their own (HOLD, a child of the dashboard that ends with it), as a real job does: the
dashboard's reaper fails a job marked running under the dashboard's own pid after 60 s ("its process never started",
project._never_started), and a progress.json written once shows less time left the older it gets (left_s less its
age). The holder writes each job's progress.json every few seconds with its times moved on by the time since, so the
pages look the same however long the fixture is up (no dependence on the wall clock).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

RUNNING = [   # (type, label, stages, current stage, loop)
    ("Sharpen", "three", [("fit", "Guinier fit"), ("maps", "Sharpened maps"), ("report", "Report")], "maps",
     dict(label="half maps", it=1, n=2)),
    ("ModelValidate", "eight", [("map", "Map and weights"), ("ca", "Find C-alphas"), ("trace", "Trace and thread"),
                                ("bb", "Backbone"), ("refine", "Refine"), ("side", "Side chains"),
                                ("refine2", "Refine again"), ("report", "Report")], "side",
     dict(label="rotamers placed in the density of every chain", it=5, n=48, what="residue group", per=1, workers=4)),
    ("MaskCreate", "twelve", [(f"s{i}", lab) for i, lab in enumerate((
        "Reading the map and its half maps", "Low-pass filter at the resolution", "Threshold from the noise",
        "Connected pieces and dust", "Holes filled inside the molecule", "Regions inside the user's shapes",
        "Soft edge by a raised cosine", "Mask against the half maps' FSC", "Second pass at the finer resolution",
        "Local resolution inside the mask", "Figures and their data files", "Report and the summary"))], "s9",
     dict(label="voxels of the soft edge", it=1_234_567, n=9_876_543)),
]


# the fixture's running jobs' own process: python -c HOLD PARENT_PID FILE...; every HOLD_S it writes each progress.json
# again with its times (t, starts) moved by the time since the fixture wrote it; it ends when its parent (the dashboard)
# has ended (its parent pid changes) or its files are gone (the fixture's folder removed)
HOLD_S = 3.0
HOLD = r"""
import json, os, sys, time
parent, files = int(sys.argv[1]), sys.argv[2:]
base = {}
for f in files:
    with open(f, encoding="utf-8") as fh:
        base[f] = json.load(fh)
t0 = time.time()
while os.getppid() == parent:
    dt = time.time() - t0
    try:
        for f, p in base.items():
            q = dict(p, t=p["t"] + dt, starts={k: v + dt for k, v in p.get("starts", {}).items()})
            tmp = f + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(q, fh)
            os.replace(tmp, f)
    except OSError:
        break
    time.sleep(%s)
""" % HOLD_S


def hold(files: list[str]) -> int:
    """Starts HOLD for these progress files (a child of this process, which becomes the dashboard): its pid."""
    p = subprocess.Popen([sys.executable, "-c", HOLD, str(os.getpid()), *files], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    return p.pid


def runstrip(root: str) -> list[str]:
    from celeris.maputil import write_mrc
    from celeris.project import Project
    prj = Project(root)
    n = 96
    z, y, x = np.mgrid[:n, :n, :n] - n / 2
    blob = np.exp(-((x - 6) ** 2 + y ** 2 + (z + 4) ** 2) / 90.0) + 0.7 * np.exp(-((x + 12) ** 2 + (y - 8) ** 2 + z ** 2) / 60.0)
    rng = np.random.default_rng(1)
    vol = (blob + 0.03 * rng.standard_normal(blob.shape)) * (x ** 2 + y ** 2 + z ** 2 < (0.4 * n) ** 2)   # masked: 0 outside
    imp = prj.new_job("ImportMap", dict(path="fixture_masked_map.mrc", apix=1.6), [], "masked")
    write_mrc(imp.out("map.mrc"), vol.astype(np.float32), 1.6)
    prj.set_status(imp, "finished", dict(box=n, apix=1.6))
    names, made = [], []
    now = time.time()
    for typ, lab, stages, cur, loop in RUNNING:
        j = prj.new_job(typ, {}, [prj.job(imp.id)], lab)
        ks = [k for k, _ in stages]
        ci = ks.index(cur)
        prog = dict(stages=[[k, lb] for k, lb in stages], stage=cur, t=now, left_s=1500.0, stage_seconds=60.0,
                    done={k: 30.0 for k in ks[:ci]}, starts={k: round(now - 600 + 40 * i, 1) for i, k in enumerate(ks[:ci + 1])},
                    loop=dict(loop, left=400.0), note=dict(text="5 of 48 groups have a rotamer outlier left") if typ == "ModelValidate" else None)
        prog = {k: v for k, v in prog.items() if v is not None}
        with open(os.path.join(j.path, "progress.json"), "w", encoding="utf-8") as f:
            json.dump(prog, f)
        with open(j.log_path, "a", encoding="utf-8") as f:
            f.write(f"started: {typ} (a layout fixture: nothing runs)\n")
            f.write(f"{loop['label']}: {loop['it']} of {loop['n']}\n")
        made.append(j)
        names.append(j.name[:3])
    pid = hold([os.path.join(j.path, "progress.json") for j in made])
    for j in made:                                    # (run by the holder: a process alive while the dashboard is)
        prj.set_status(j, "running", {}, pid=pid)
    return names


FIXTURES = {"runstrip": runstrip}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("fixture", choices=sorted(FIXTURES))
    ap.add_argument("root")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--workdir", default="")
    a = ap.parse_args(argv)
    names = FIXTURES[a.fixture](os.path.abspath(a.root))
    print("jobs: " + " ".join(names), flush=True)
    args = [sys.executable, "-m", "celeris.webapp", "--host", "127.0.0.1", "--port", str(a.port), "--project",
            os.path.abspath(a.root), "--workdir", a.workdir or os.path.join(os.path.abspath(a.root), "..", "web"),
            "--accept-license"]
    sys.stdout.flush()
    os.execv(sys.executable, args)


if __name__ == "__main__":
    main()
