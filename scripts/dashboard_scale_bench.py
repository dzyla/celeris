#!/usr/bin/env python
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's handlers on a synthetic large project: time and peak memory, each in a process of its own (so its
caches and its high-water mark are its own).

    python scripts/dashboard_scale_bench.py make ROOT [--movies 10000] [--per-mic 500] [--stats-kb 29]
    python scripts/dashboard_scale_bench.py run ROOT [--repeat 3] [--only mics_cold,values] [--dump DIR]

make writes a project: Import, MotionCtf (one stats file per movie, the motion paths' size set by --stats-kb), Pick
(two candidates per particle), Extract (--per-mic particles per micrograph), Select (half of them), MapScore (table
with z, controls, classes). run prints a table: seconds (best / median of --repeat runs), peak RSS and response bytes;
--dump writes each measurement's result as JSON, for comparing two checkouts (PYTHONPATH=<other checkout>). The stack
files are not written except the few a tile gallery reads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time

import numpy as np


def make(root, movies, per_mic, stats_kb):
    from celeris.project import Project, particle_uids
    p = Project(root)
    g = np.random.default_rng(0)
    imp = p.new_job("Import", dict(apix=1.0, kv=300, cs_mm=2.7, amp_contrast=0.1), [], "imp")
    with p._db() as c:
        c.executemany("INSERT INTO movies VALUES (?,?,?,?,?,?,?)",
                      [(i + 1, f"/data/movies/m{i:06d}.tif", f"m{i:06d}", "movies", f"fp{i}", imp.id, time.time())
                       for i in range(movies)])
    p.set_status(imp, "finished", dict(movies=movies))
    mc = p.new_job("MotionCtf", dict(apix=1.0, kv=300, cs_mm=2.7, amp_contrast=0.1, ice_mfp_a=3900.0), [imp], "mc")
    d = os.path.join(mc.data_path, "Stats", "movies")
    os.makedirs(d, exist_ok=True)
    # the motion paths: 40 frames, patches enough for the size asked (as MotionCtf's shifts / local.measured / model)
    n_patch = max(1, int(round(stats_kb * 1000 / (40 * 2 * 2 * 7))))
    path = np.round(g.normal(0, 3, (n_patch, 40, 2)), 2).tolist()
    tail = json.dumps(dict(shifts=path[0], local=dict(centres=[[0.0, 0.0]] * n_patch, rms_a=0.5, measured=path, model=path)))
    defo = g.uniform(8000, 25000, movies)
    rows, t0 = [], time.time() - movies     # (processed one a second, up to now: a new file is the latest)
    for i in range(movies):
        stem = f"m{i:06d}"
        mid = i + 1
        du, dv = float(defo[i]), float(defo[i] + g.uniform(0, 400))
        head = dict(frames=40, motion_path_a=round(float(g.uniform(3, 60)), 2), local_rms_a=round(float(g.uniform(0.2, 2)), 3),
                    ctf_score=round(float(g.uniform(0.1, 0.9)), 4), ctf_patch=None, ctf_tilt_deg=None,
                    ice_ring=round(float(g.uniform(0, 3)), 3), exposure_e_a2=round(float(g.uniform(30, 50)), 3),
                    seconds=dict(total=1.0), movie=f"/data/movies/{stem}.tif",
                    micrograph=f"data/{mc.id:03d}/Micrographs/movies/{stem}.mrc", apix=1.0, shape=[4092, 5760],
                    defocus_u=du, defocus_v=dv, angle=round(float(g.uniform(-90, 90)), 2),
                    fit_res_a=round(float(g.uniform(2.5, 6)), 2), ctf="fit")
        fp = os.path.join(d, stem + ".json")
        with open(fp, "w") as f:
            f.write(json.dumps(head)[:-1] + ", " + tail[1:])
        os.utime(fp, (t0 + i, t0 + i))
        meta = {k: head[k] for k in ("frames", "motion_path_a", "local_rms_a", "ctf_score", "ctf_patch", "ctf_tilt_deg",
                                     "ice_ring", "exposure_e_a2", "seconds")}
        rows.append((mc.id, mid, head["micrograph"], 1.0, 4092, 5760, du, dv, head["angle"], head["fit_res_a"],
                     json.dumps(meta), t0 + i))
    with p._db() as c:
        c.executemany("INSERT INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    p.set_status(mc, "finished", dict(micrographs=movies))

    pick = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=150.0, max_std=2.0, max_mean=3.0), [mc], "pk")
    nc = 2 * per_mic
    movie = np.repeat(np.arange(1, movies + 1, dtype=np.uint32), nc)
    n = len(movie)
    keep = np.tile(np.r_[np.ones(per_mic, bool), np.zeros(nc - per_mic, bool)], movies)
    score = g.random(n, np.float32)
    p.table(pick, "picks").write(dict(
        x_a=g.random(n, np.float32) * 5000, y_a=g.random(n, np.float32) * 4000, keep=keep, score=score,
        local_std=g.random(n, np.float32), local_mean=g.random(n, np.float32), inside=np.ones(n, np.float32),
        region=np.ones(n, np.float32)), movie)
    with p._db() as c:
        c.executemany("INSERT INTO picks VALUES (?,?,?,?,?,?,?)",
                      [(pick.id, m + 1, "picks", nc, per_mic, 0.5, t0 + m) for m in range(movies)])
    p.set_status(pick, "finished", dict(picks=per_mic * movies))

    ex = p.new_job("Extract", dict(micrographs=mc.id, picks=pick.id, box_px=128, out_apix=1.0, dtype="float16"), [pick], "ex")
    movie = np.repeat(np.arange(1, movies + 1, dtype=np.uint32), per_mic)
    n = len(movie)
    uid = np.arange(1, n + 1, dtype=np.int64) * 7919
    stack_dir = os.path.join(ex.data_path, "Particles", "movies")
    os.makedirs(stack_dir, exist_ok=True)
    p.table(ex, "particles").write(dict(
        uid=uid, x_a=g.random(n, np.float32) * 5000, y_a=g.random(n, np.float32) * 4000,
        slice=np.tile(np.arange(per_mic, dtype=np.uint32), movies), score=g.random(n, np.float32),
        local_std=g.random(n, np.float32), local_mean=g.random(n, np.float32),
        dx_a=g.normal(0, 3, n).astype(np.float32), dy_a=g.normal(0, 3, n).astype(np.float32)), movie)
    with p._db() as c:
        c.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                      [(ex.id, m + 1, "particles", f"data/{ex.id:03d}/Particles/movies/m{m:06d}.mrcs", per_mic, 128, 1.0, t0 + m)
                       for m in range(movies)])
    # the stacks: mapped by the gallery; a sparse file with a header each would be 10k files, so small real ones
    import mrcfile
    with mrcfile.new(os.path.join(stack_dir, "_one.mrcs"), overwrite=True) as f:
        f.set_data(g.normal(0, 1, (per_mic, 32, 32)).astype(np.float32))
    one = os.path.join(stack_dir, "_one.mrcs")
    for m in range(movies):
        os.link(one, os.path.join(stack_dir, f"m{m:06d}.mrcs"))
    p.set_status(ex, "finished", dict(particles=n))

    sel = p.select(ex, uid[::2], label="half", note="bench", rejected=uid[1::2])

    ms = p.new_job("MapScore", dict(particles=ex.id, map=ex.id, keep_fpr=0.05), [ex], "ms")
    p.table(ms, "particles").write(dict(
        uid=uid, score=g.normal(0, 1, n).astype(np.float32), decoy=g.normal(0, 1, n).astype(np.float32),
        control=g.normal(0, 1, n).astype(np.float32), control_decoy=g.normal(0, 1, n).astype(np.float32),
        z=g.normal(1, 1, n).astype(np.float32), control_z=g.normal(0, 1, n).astype(np.float32),
        p_real=g.random(n, np.float32), cls=g.integers(0, 50, n).astype(np.int32)), movie)
    p.set_status(ms, "finished", dict(threshold_z=1.6, pi0=0.5))
    print(json.dumps(dict(imp=imp.id, mc=mc.id, pick=pick.id, ex=ex.id, sel=sel.id, ms=ms.id)))
    with open(os.path.join(root, "bench.json"), "w") as f:
        json.dump(dict(imp=imp.id, mc=mc.id, pick=pick.id, ex=ex.id, sel=sel.id, ms=ms.id, movies=movies), f)


def _digest(o) -> dict:
    """A JSON-able result as its size and hash (with the pieces a person compares)."""
    s = json.dumps(o, sort_keys=True, default=str, allow_nan=True).encode()
    return dict(bytes=len(s), sha=hashlib.sha256(s).hexdigest()[:16])


def measure(root, what, dump):
    """One measurement in this process: seconds of the action alone, result's bytes."""
    from celeris.project import Project
    import celeris.pipeline                                     # noqa: F401 - loaded in a running dashboard: its
    import celeris.jobs                                         # noqa: F401 - import time is not the handler's
    ids = json.load(open(os.path.join(root, "bench.json")))
    p = Project(root)
    extra = {}

    def timed(fn, *a, **kw):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        return time.perf_counter() - t0, out

    if what == "base":                                          # the imports' memory, under every peak below
        s, out = 0.0, {}
    elif what in ("mics_first", "mics_cold", "mics_poll", "mics_poll_new", "mics_since_nochange"):
        from celeris import micview
        from celeris.figjson import _clean
        if what == "mics_first":                                # no sidecar: every stats file read
            side = os.path.join(p.job(ids["mc"]).data_path, "mic_rows.json")
            if os.path.exists(side):
                os.remove(side)
            s, out = timed(micview.mic_rows, p, ids["ex"])
        elif what == "mics_cold":                               # a restarted dashboard (its sidecar, if it writes one)
            s, out = timed(micview.mic_rows, p, ids["ex"])
        else:
            t0 = time.perf_counter()
            micview.mic_rows(p, ids["ex"])
            extra["first_s"] = round(time.perf_counter() - t0, 3)
            if what == "mics_poll_new":                         # one more micrograph since the last poll
                d = os.path.join(p.job(ids["mc"]).data_path, "Stats", "movies")
                src = os.path.join(d, "m000000.json")
                new = os.path.join(d, "zz_new.json")
                with open(src) as f, open(new + ".t", "w") as h:
                    h.write(f.read())
                os.replace(new + ".t", new)
            try:
                if what == "mics_since_nochange" and hasattr(micview, "mic_rows_since"):
                    a = micview.mic_rows_since(p, ids["ex"], None)
                    s, out = timed(micview.mic_rows_since, p, ids["ex"], a["rev"])
                else:
                    s, out = timed(micview.mic_rows, p, ids["ex"])
            finally:
                if what == "mics_poll_new":
                    os.remove(new)
        out = _clean(out)
    elif what.startswith("http_"):                              # /api/project/mics through the app (no port)
        import tempfile
        from fastapi.testclient import TestClient
        from celeris.webapp import create
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create(tmp, project_dir=root), headers={"Accept-Encoding": "gzip"})
            url = f"/api/project/mics?job={ids['ex']}"
            t0 = time.perf_counter()
            r = client.get(url)
            extra["first_s"] = round(time.perf_counter() - t0, 3)
            d = r.json()
            if what == "http_poll_new":
                d0 = os.path.join(p.job(ids["mc"]).data_path, "Stats", "movies")
                new = os.path.join(d0, "zz_new.json")
                with open(os.path.join(d0, "m000000.json")) as f, open(new + ".t", "w") as h:
                    h.write(f.read())
                os.replace(new + ".t", new)
            since = f"&since={d['rev']}" if "rev" in d else ""
            try:
                t0 = time.perf_counter()
                r = client.get(url + since)
                s = time.perf_counter() - t0
            finally:
                if what == "http_poll_new":
                    os.remove(new)
            extra["wire"] = len(r.content)
            out = dict(rows=len(r.json()["rows"]))
    elif what == "values":
        from celeris import filtersel
        from celeris.filtersel import histograms, values

        def f():                                                # as the handler: a column at a time where it can
            df = filtersel.Values(p, ids["ex"]) if hasattr(filtersel, "Values") else values(p, ids["ex"])
            return dict(n=int(len(df)), columns=histograms(df))
        s, out = timed(f)
    elif what == "values_select":
        from celeris import filtersel
        from celeris.filtersel import histograms, values

        def f():                                                # as the handler: a column at a time where it can
            df = filtersel.Values(p, ids["sel"]) if hasattr(filtersel, "Values") else values(p, ids["sel"])
            return dict(n=int(len(df)), columns=histograms(df))
        s, out = timed(f)
    elif what == "values_mapscore":
        from celeris import filtersel
        from celeris.filtersel import histograms, values

        def f():                                                # as the handler: a column at a time where it can
            df = filtersel.Values(p, ids["ms"]) if hasattr(filtersel, "Values") else values(p, ids["ms"])
            return dict(n=int(len(df)), columns=histograms(df))
        s, out = timed(f)
    elif what == "gate":                                        # the Live gate: count + Select job
        from celeris import filtersel

        def f():
            j = filtersel.select_by_values(p, ids["ex"], [dict(col="score", min=0.5, max=None)], label="bench_gate")
            out = dict(job=j.name, particles=p.summary_of(j)["particles"], rejected=p.summary_of(j)["rejected"])
            uids = p.selected_uids(j)
            out["uid_sha"] = hashlib.sha256(uids.tobytes()).hexdigest()[:16]
            p.delete_job(j) if hasattr(p, "delete_job") else None
            return dict(particles=out["particles"], rejected=out["rejected"], uid_sha=out["uid_sha"])
        s, out = timed(f)
    elif what == "ptcls":
        from celeris.jobview import particle_gallery
        s, out = timed(particle_gallery, p, ids["ex"], 48, 0, 0.0)
    elif what == "extract_stats":
        from celeris.jobview import extract_stats
        s, out = timed(extract_stats, p, ids["ex"])
    elif what == "cands":
        from celeris.reviewpicks import _Cands
        c = None

        def f():
            nonlocal c
            c = _Cands(p, p.job(ids["pick"]))
            return dict(n=c.n, ids=c.ids.tolist()[:50], elig=int(c.elig.sum()), keep=int(c.keep0.sum()),
                        xy=float(c.xy.sum()), score=float(c.score.sum()), manual=None if c.manual is None else int(c.manual.sum()))
        s, out = timed(f)
    elif what == "mapscore":
        from celeris.mapscore import scores

        def f():
            d = scores(p, ids["ms"])
            return {k: hashlib.sha256(v.tobytes()).hexdigest()[:16] if isinstance(v, np.ndarray) else v
                    for k, v in d.items() if k != "summary"}
        s, out = timed(f)
    elif what == "load_mic":                                    # the catalog part of _load_mic: 200 micrographs
        from celeris import pipeline
        import mrcfile

        class _Nope(Exception):
            pass

        def fake_open(*a, **k):
            raise _Nope
        real = mrcfile.open
        mrcfile.open = fake_open
        mc = p.job(ids["mc"])

        def f():
            for m in range(1, 201):
                try:
                    pipeline._load_mic(p, mc, m)
                except _Nope:
                    pass
            return dict(n=200)
        try:
            s, out = timed(f)
        finally:
            mrcfile.open = real
    else:
        raise SystemExit(f"unknown measurement {what}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res = dict(what=what, s=s, peak_mb=rss, **_digest(out), **extra)
    if dump:
        os.makedirs(dump, exist_ok=True)
        with open(os.path.join(dump, what + ".json"), "w") as f:
            json.dump(out, f, sort_keys=True, default=str)
    print("RESULT " + json.dumps(res))


ALL = ("base", "mics_first", "mics_cold", "mics_poll", "mics_poll_new", "mics_since_nochange", "http_poll", "http_poll_new", "values", "values_select", "values_mapscore",
       "gate", "ptcls", "extract_stats", "cands", "mapscore", "load_mic")


def run(root, repeat, only, dump):
    print(f"load before: {os.getloadavg()[0]:.1f}  (cpus {os.cpu_count()})  code: {_where()}")
    print(f"{'what':22s} {'best s':>8s} {'median s':>9s} {'peak MB':>8s} {'bytes':>10s}  sha")
    for w in only or ALL:
        got = []
        for _ in range(repeat):
            r = subprocess.run([sys.executable, __file__, "one", root, w] + (["--dump", dump] if dump else []),
                               capture_output=True, text=True, env=os.environ)
            line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
            if not line:
                print(f"{w:22s} FAILED {r.stderr[-400:]}")
                break
            got.append(json.loads(line[0][7:]))
        if got:
            ts = [x["s"] for x in got]
            print(f"{w:22s} {min(ts):8.3f} {statistics.median(ts):9.3f} {got[-1]['peak_mb']:8.0f} {got[-1]['bytes']:10d}  "
                  f"{got[-1]['sha']}" + (f"  first {got[-1]['first_s']} s" if "first_s" in got[-1] else "")
                  + (f"  wire {got[-1]['wire']} bytes" if "wire" in got[-1] else ""))
    print(f"load after: {os.getloadavg()[0]:.1f}")


def _where():
    import celeris
    return os.path.dirname(celeris.__file__)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("make", "run", "one"))
    ap.add_argument("root")
    ap.add_argument("what", nargs="?")
    ap.add_argument("--movies", type=int, default=10000)
    ap.add_argument("--per-mic", type=int, default=500)
    ap.add_argument("--stats-kb", type=float, default=29)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    if a.mode == "make":
        make(a.root, a.movies, a.per_mic, a.stats_kb)
    elif a.mode == "one":
        measure(a.root, a.what, a.dump)
    else:
        run(a.root, a.repeat, [x for x in a.only.split(",") if x], a.dump)
