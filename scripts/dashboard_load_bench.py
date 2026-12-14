#!/usr/bin/env python
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard under load: a synthetic project with many jobs running at once (each a process of its own writing what
the real job writes) and several browser tabs polling it as dash.js / live.js / monitor.js / logview.js do. Latency per
endpoint (p50 / p95 / max), the time a click on a job takes to draw its page, and the event loop's own delay.

    python scripts/dashboard_load_bench.py make ROOT [--movies 2000] [--finished 100]
    python scripts/dashboard_load_bench.py drive ROOT            # the running jobs' processes, until killed (Ctrl-C)
    python scripts/dashboard_load_bench.py load URL ROOT [--seconds 60] [--tabs 8] [--json OUT]

make: an Import -> MotionCtf -> Pick -> Extract chain of --movies (scripts/dashboard_scale_bench.py make), --finished
finished jobs of every kind with summaries, run logs and figures, and the jobs `drive` runs: 3 movie chains (MotionCtf ->
Pick -> Extract in one process: a stats file, a micrograph row, pick and chunk rows per movie), 4 Class2D (live.json with
50 class images every ~9 s), 6 3D jobs (live/live3d.json + a 64^3 map every 5 s, progress.json, run log lines), 2 Polish
(progress.json). Each writer marks its jobs running with its own pid (Project.is_running sees them alive).

load: --tabs tabs, each a process of its own (one asyncio client for all of them measured its own delays), cycling
through the kinds of page (job list, a running 3D job, a Class2D, a movie job, the Live page, Compute & storage); each
tab polls /api/project + /api/project/queue (every 4 s while jobs run) and the monitor's header (6 s) besides its page's
own polls, each poll waiting for its answer as the pages do, revalidating by ETag where the browser would (live
classes). Every 5 s one tab "clicks" a job: the page's first calls in parallel (job, jobcards, suggest, logview index);
its time = the slowest. The event loop's delay: a request the middleware answers itself (an /api call with a Host the
dashboard refuses: no thread). The first WARMUP_S are not counted; "(client loop lag)" is the clients' own delay and
"DASHBOARD CPU %" the dashboard process's (--pid).

16 tabs, 60 s, a 2000-movie project with 15 running jobs, CELERIS_DEVICE=cpu, two alternating rounds
(each on a fresh copy of the project, writers restarted; p50 / p95 ms, round 1 | round 2), before -> after the load fixes:
/api/project 125 / 837 | 49 / 702 -> 12 / 79 | 10 / 142; monitor 429 / 773 | 299 / 659 -> 5 / 149 | 6 / 154;
job 155 / 449 | 122 / 532 -> 8 / 32 | 11 / 40; queue 37 / 184 | 34 / 150 -> 9 / 33 | 4 / 29; mics p95 656 | 578 ->
46 | 48; a click (four calls) 30 / 544 | 27 / 281 -> 23 / 36 | 25 / 30; dashboard CPU 36 | 32 % -> 9 | 10 %.

Start a dashboard first (its own port and workdir): python -m celeris.webapp --port 8871 --workdir W --project ROOT
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import random
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WARMUP_S = 10.0                                     # load: seconds not counted at the start


# ------------------------------------------------------------------------------------------------------------- make
def _png(seed, n=64):
    import base64
    import io

    from PIL import Image
    g = np.random.default_rng(seed)
    a = (g.random((n, n)) * 255).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue(), "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def make(root, movies, finished):
    sys.path.insert(0, HERE)
    import dashboard_scale_bench as sb
    sb.make(root, movies, per_mic=50, stats_kb=10)
    from celeris.project import Project
    p = Project(root)
    ids = json.load(open(os.path.join(root, "bench.json")))
    ex = p.job(ids["ex"])
    imp = p.job(ids["imp"])
    g = np.random.default_rng(1)
    png, _ = _png(0, 256)
    kinds = ["Class2D", "Select", "InitialModel", "Refine3D", "Class3D", "Sharpen", "CtfRefine", "Polish", "Reconstruct",
             "MaskCreate", "LocalRefine", "HeteroRefine"]
    fin = []
    for i in range(finished):
        t = kinds[i % len(kinds)]
        j = p.new_job(t, dict(particles=ex.id, n_classes=50, symmetry="C1", note="x" * 200), [ex], f"f{i}")
        os.makedirs(os.path.join(j.path, "figures"), exist_ok=True)
        for k in range(6):
            with open(os.path.join(j.path, "figures", f"j{j.id:03d}_fig{k}.png"), "wb") as f:
                f.write(png)
        with open(j.log_path, "w") as f:
            f.writelines(f"2026-11-05 10:{k // 60 % 60:02d}:{k % 60:02d} iteration {k}: res 4.{k % 10} A, changed 3 %\n"
                         for k in range(3000))
        summ = dict(particles=int(g.integers(1e4, 1e5)), resolution_a=float(g.uniform(3, 8)), seconds=123.0,
                    classes=50, warnings=["a warning"] * 2,
                    fsc=dict(k=list(range(100)), fsc=g.random(100).round(3).tolist()),
                    class_table=[dict(cls=k, n=int(g.integers(100, 1000)), res=4.0) for k in range(50)],
                    history=[dict(it=k, res=5.0, changed=0.1) for k in range(30)])
        p.set_status(j, "finished", summ)
        fin.append(j.id)
    run = dict(chains=[], class2d=[], d3=[], polish=[])
    for c in range(3):
        mc = p.new_job("MotionCtf", dict(apix=1.0, kv=300, cs_mm=2.7, amp_contrast=0.1, ice_mfp_a=3900.0), [imp], f"live{c}")
        pk = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=150.0, max_std=2.0, max_mean=3.0), [mc], f"live{c}")
        e = p.new_job("Extract", dict(micrographs=mc.id, picks=pk.id, box_px=128, out_apix=1.0), [pk], f"live{c}")
        run["chains"].append([mc.id, pk.id, e.id])
    for c in range(4):
        run["class2d"].append(p.new_job("Class2D", dict(particles=ex.id, n_classes=50), [ex], f"live{c}").id)
    for c, t in enumerate(["Refine3D", "Class3D", "HeteroRefine", "LocalRefine", "Refine3D", "InitialModel"]):
        run["d3"].append(p.new_job(t, dict(particles=ex.id, symmetry="C1"), [ex], f"live{c}").id)
    for c in range(2):
        run["polish"].append(p.new_job("Polish", dict(particles=ex.id), [ex], f"live{c}").id)
    for k in run:                                   # not running until a writer says so
        for x in run[k]:
            for jid in (x if isinstance(x, list) else [x]):
                p.set_status(p.job(jid), "queued")
                # (queued jobs with inputs finished: the scheduler would start them. Held as "waiting")
                with p._db() as c_:
                    c_.execute("UPDATE jobs SET status='waiting' WHERE id=?", (jid,))
    ids.update(finished=fin, run=run, movies=movies)
    with open(os.path.join(root, "bench.json"), "w") as f:
        json.dump(ids, f)
    print(json.dumps(run))


# ------------------------------------------------------------------------------------------------------------- drive
def _log(j, text):
    with open(j.log_path, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")


def writer(root, kind, jids):
    """One running job's process (a movie chain: its three jobs)."""
    from celeris.project import Project
    p = Project(root)
    jobs = [p.job(int(x)) for x in jids]
    for j in jobs:
        p.set_status(j, "running")
    jobs = [p.job(j.id) for j in jobs]
    g = np.random.default_rng(jobs[0].id)
    it, t_sum = 0, 0.0
    if kind == "chain":
        mc, pk, ex = jobs
        d = os.path.join(mc.data_path, "Stats", "movies")
        os.makedirs(d, exist_ok=True)
        ids = json.load(open(os.path.join(root, "bench.json")))
        n_mov = ids["movies"]
        while True:
            mid = it % n_mov + 1
            stem = f"m{mid - 1:06d}"
            head = dict(frames=40, motion_path_a=float(g.uniform(3, 60)), local_rms_a=0.5, ctf_score=0.5, ctf_patch=None,
                        ctf_tilt_deg=None, ice_ring=0.3, exposure_e_a2=40.0, seconds=dict(total=1.0), movie=f"/m/{stem}.tif",
                        micrograph=f"data/{mc.id:03d}/Micrographs/movies/{stem}.mrc", apix=1.0, shape=[4092, 5760],
                        defocus_u=12000.0, defocus_v=12100.0, angle=3.0, fit_res_a=3.5, ctf="fit",
                        shifts=g.normal(0, 2, (40, 2)).round(2).tolist())
            with open(os.path.join(d, stem + ".json.t"), "w") as f:
                json.dump(head, f)
            os.replace(os.path.join(d, stem + ".json.t"), os.path.join(d, stem + ".json"))
            meta = {k: head[k] for k in ("frames", "motion_path_a", "local_rms_a", "ctf_score", "ctf_patch", "ctf_tilt_deg",
                                         "ice_ring", "exposure_e_a2", "seconds")}
            now = time.time()
            with p._db() as c:
                c.execute("INSERT OR REPLACE INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                          (mc.id, mid, head["micrograph"], 1.0, 4092, 5760, 12000.0, 12100.0, 3.0, 3.5, json.dumps(meta), now))
                c.execute("INSERT OR REPLACE INTO picks VALUES (?,?,?,?,?,?,?)", (pk.id, mid, "picks", 100, 50, 0.5, now))
                c.execute("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                          (ex.id, mid, "particles", f"data/{ex.id:03d}/Particles/movies/{stem}.mrcs", 50, 128, 1.0, now))
            _log(mc, f"{stem}: motion 12.3 A, CTF 3.5 A, 50 picks, 50 particles ({it + 1} movies)")
            it += 1
            if it % 5 == 0:
                for j in jobs:
                    p.write_summary(j, dict(micrographs=it, picks=50 * it, particles=50 * it))
            time.sleep(2.0)
    elif kind == "class2d":
        (j,) = jobs
        imgs = [_png(k)[1] for k in range(50)]
        while True:
            it += 1
            live = dict(job=j.name, it=it, n_iter=200, res=8.0, changed=5.0, elapsed=it * 3.0, updated=time.time(),
                        history=[dict(it=k, res=8.0, changed=5.0) for k in range(it % 100)],
                        classes=[dict(cls=k + 1, n=100, share=0.02, images=[imgs[k]]) for k in range(50)])
            with open(os.path.join(j.path, "live.json.t"), "w") as f:
                json.dump(live, f)
            os.replace(os.path.join(j.path, "live.json.t"), os.path.join(j.path, "live.json"))
            for _ in range(18):
                _log(j, f"iteration {it}: res 8.0 A, changed 5 %, {random.random():.4f}")
                time.sleep(0.5)
            if it % 4 == 0:
                p.write_summary(j, dict(iteration=it, particles=50000))
    elif kind in ("d3", "polish"):
        (j,) = jobs
        from celeris.live import live_dir
        from celeris.maputil import write_mrc
        ld = live_dir(j)
        os.makedirs(ld, exist_ok=True)
        t0 = time.time()
        while True:
            it += 1
            if kind == "d3":
                write_mrc(os.path.join(ld, "live3d_m1.mrc.t"), g.normal(0, 1, (64, 64, 64)).astype(np.float32), 2.0)
                os.replace(os.path.join(ld, "live3d_m1.mrc.t"), os.path.join(ld, "live3d_m1.mrc"))
                with open(os.path.join(ld, "live3d.json.t"), "w") as f:
                    json.dump(dict(stage="refine", it=it, n_iter=30, res=[6.0], models=1, particles=[50000],
                                   history=[dict(it=k, res=[6.0]) for k in range(it % 60)], updated=time.time()), f)
                os.replace(os.path.join(ld, "live3d.json.t"), os.path.join(ld, "live3d.json"))
            with open(os.path.join(j.path, "progress.json.t"), "w") as f:
                json.dump(dict(t=time.time(), started=t0, stage="refine", stages=[["load", "Load"], ["refine", "Refine"]],
                               loop=dict(label="iteration", i=it, n=30), left_s=600.0), f)
            os.replace(os.path.join(j.path, "progress.json.t"), os.path.join(j.path, "progress.json"))
            for _ in range(50):                     # 10 lines a second
                _log(j, f"iteration {it}: batch {_} of 50, {random.random():.4f}")
                time.sleep(0.1)
            if it % 6 == 0:
                p.write_summary(j, dict(iteration=it, resolution_a=6.0))


def drive(root):
    ids = json.load(open(os.path.join(root, "bench.json")))
    run = ids["run"]
    procs = []
    py = sys.executable
    import signal
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    for kind in ("chains", "class2d", "d3", "polish"):
        for x in run[kind]:
            jids = [str(v) for v in (x if isinstance(x, list) else [x])]
            procs.append(subprocess.Popen([py, os.path.abspath(__file__), "writer", root, kind.rstrip("s") if kind == "chains"
                                           else kind] + jids))
    print(f"{len(procs)} job processes: " + " ".join(str(q.pid) for q in procs), flush=True)
    try:
        while True:
            time.sleep(1)
            for q in list(procs):
                if q.poll() is not None:
                    print(f"process {q.pid} ended {q.returncode}", flush=True)
                    procs.remove(q)
    except KeyboardInterrupt:
        pass
    finally:
        for q in procs:
            q.terminate()


# ------------------------------------------------------------------------------------------------------------- load
class Stats:
    def __init__(self):
        self.t = collections.defaultdict(list)
        self.err = collections.Counter()
        self.bytes = collections.defaultdict(list)

    def table(self):
        out = {}
        for k in sorted(self.t):
            v = sorted(self.t[k])
            out[k] = dict(n=len(v), p50=round(statistics.median(v) * 1000, 1),
                          p95=round(v[min(len(v) - 1, int(0.95 * len(v)))] * 1000, 1), max=round(v[-1] * 1000, 1),
                          kb=round(statistics.mean(self.bytes[k]) / 1024, 1) if self.bytes[k] else 0, err=self.err[k])
        return out


def _cpu_s(pid):
    """utime + stime of a process (s), from /proc."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            v = f.read().rsplit(")", 1)[1].split()
        return (int(v[11]) + int(v[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


async def run_part(url, root, seconds, part, out_json):
    import httpx
    ids = json.load(open(os.path.join(root, "bench.json")))
    run = ids["run"]
    S = Stats()
    from celeris import webauth
    hdr = {"X-Celeris-Project": os.path.abspath(root), "Accept-Encoding": "gzip", **webauth.client_headers()}
    warm = time.monotonic() + WARMUP_S                # (the first seconds - imports, every tab's first calls - left out)
    end = warm + seconds

    def rec(k, v):
        if time.monotonic() >= warm:
            S.t[k].append(v)
    from celeris.project import Project
    prj = Project(root)
    name = lambda jid: prj.job(int(jid)).name    # noqa: E731

    async def get(c, path, key=None, headers=None, etags=None, **params):
        k = key or path.split("?")[0]
        t0 = time.perf_counter()
        try:
            if etags is not None and etags.get(path):          # (the browser revalidates what came with an ETag)
                headers = dict(headers or {}, **{"If-None-Match": etags[path]})
            r = await c.get(path, params=params, timeout=120, headers=headers)
            if etags is not None and r.headers.get("etag"):
                etags[path] = r.headers["etag"]
            rec(k, time.perf_counter() - t0)
            S.bytes[k].append(len(r.content))
            if r.status_code >= 400:
                S.err[k] += 1
                return None
            return r.json() if "json" in r.headers.get("content-type", "") else None
        except Exception:                           # noqa: BLE001
            S.err[k] += 1
            rec(k, time.perf_counter() - t0)
            return None

    async def every(fn, period):
        while time.monotonic() < end:
            t0 = time.monotonic()
            await fn()
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)) if period > 0 else 0)

    def client():
        return httpx.AsyncClient(base_url=url, headers=hdr, limits=httpx.Limits(max_connections=6))

    async def list_poll(c):
        await get(c, "/api/project")
        await get(c, "/api/project/queue")

    async def tab(kind, i):
        async with client() as c:
            loops = [every(lambda: list_poll(c), 4.0), every(lambda: get(c, "/api/project/monitor", brief=1), 6.0)]
            if kind == "d3":
                jn = name(run["d3"][i % len(run["d3"])])
                st = dict(off=0)

                async def page():
                    await get(c, "/api/project/live3d", job=jn)
                    d = await get(c, "/api/project/log", job=jn, offset=st["off"])
                    if d:
                        st["off"] = d.get("offset", st["off"])
                    st["n"] = st.get("n", 0) + 1
                    if st["n"] % 2:
                        await get(c, "/api/project/job", job=jn)
                loops += [every(page, 3.0), every(lambda: get(c, "/api/project/logview/index", job=jn), 2.5)]
            elif kind == "class2d":
                jn = name(run["class2d"][i % len(run["class2d"])])
                st = dict(off=0)

                async def page():
                    await get(c, "/api/project/live", etags=st.setdefault("etags", {}), job=jn)
                    d = await get(c, "/api/project/log", job=jn, offset=st["off"])
                    if d:
                        st["off"] = d.get("offset", st["off"])
                    st["n"] = st.get("n", 0) + 1
                    if st["n"] % 2:
                        await get(c, "/api/project/job", job=jn)
                loops.append(every(page, 3.0))
            elif kind == "movie":
                ch = run["chains"][i % len(run["chains"])]
                jn = name(ch[0])
                st = dict(rev=None, off=0)

                async def page():
                    d = await get(c, "/api/project/mics", job=jn, **({"since": st["rev"]} if st["rev"] else {}))
                    if d and "rev" in d:
                        st["rev"] = d["rev"]
                    d = await get(c, "/api/project/log", job=jn, offset=st["off"])
                    if d:
                        st["off"] = d.get("offset", st["off"])
                await get(c, "/api/project/jobview", job=name(ch[1]))
                loops.append(every(page, 5.0))
            elif kind == "live":
                async def page():
                    await get(c, "/api/project/session")
                    await get(c, "/api/project/queue")
                loops.append(every(page, 5.0))
            elif kind == "compute":
                loops.append(every(lambda: get(c, "/api/project/monitor"), 3.0))
            await asyncio.gather(*loops)

    async def clicks():
        jobs = ids["finished"] + run["d3"] + run["class2d"] + [x[0] for x in run["chains"]]
        async with client() as c:
            while time.monotonic() < end:
                jn = name(random.choice(jobs))
                t0 = time.perf_counter()
                await asyncio.gather(get(c, "/api/project/job", key="click:job", job=jn),
                                     get(c, "/api/project/jobcards", key="click:jobcards", jobs=jn),
                                     get(c, "/api/project/suggest", key="click:suggest", job=jn),
                                     get(c, "/api/project/logview/index", key="click:logview", job=jn))
                rec("CLICK (all four)", time.perf_counter() - t0)
                await asyncio.sleep(5.0)

    async def loop_delay():
        """A request the middleware refuses (Host): answered on the event loop, no thread."""
        async with httpx.AsyncClient(base_url=url, headers={"Host": "evil.example"}) as c:
            while time.monotonic() < end:
                await get(c, "/api/project", key="EVENT LOOP (middleware 403)")
                await asyncio.sleep(0.5)

    async def client_lag():
        """This client process's own event-loop delay (a 50 ms sleep's overrun): above a few ms, the numbers above
        include the client's own waiting."""
        while time.monotonic() < end:
            t0 = time.perf_counter()
            await asyncio.sleep(0.05)
            rec("(client loop lag)", time.perf_counter() - t0 - 0.05)

    kinds = ["list", "d3", "class2d", "movie", "live", "compute", "d3", "movie", "class2d", "d3"]
    roles = []
    for r in part:
        roles.append(clicks() if r == "clicks" else loop_delay() if r == "probe" else tab(kinds[int(r) % len(kinds)], int(r)))
    await asyncio.gather(*roles, client_lag())
    with open(out_json, "w") as f:
        json.dump(dict(t=S.t, err=S.err, bytes=S.bytes), f)


def load(url, root, seconds, tabs, out_json, pid=0):
    """Each tab in a process of its own (one asyncio client for 16 tabs was itself the bottleneck: its loop lag entered
    every number), plus one for the clicks and the event-loop probe; the parts' numbers merged."""
    import tempfile
    tmp = tempfile.mkdtemp(prefix="loadbench_", dir=os.path.dirname(os.path.abspath(out_json or root)))
    parts = [[str(i)] for i in range(tabs)] + [["clicks", "probe"]]
    c0, w0 = _cpu_s(pid) if pid else None, time.monotonic()
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "load-part", url, root, "--seconds", str(seconds),
                               "--json", os.path.join(tmp, f"part{k}.json"), "--part", ",".join(p)])
             for k, p in enumerate(parts)]
    for q in procs:
        q.wait()
    cpu = round(100 * (_cpu_s(pid) - c0) / (time.monotonic() - w0), 1) if pid and c0 is not None else None
    S = Stats()
    for k in range(len(parts)):
        with open(os.path.join(tmp, f"part{k}.json")) as f:
            d = json.load(f)
        for key, v in d["t"].items():
            S.t[key] += v
        for key, v in d["bytes"].items():
            S.bytes[key] += v
        S.err.update(d["err"])
        os.remove(os.path.join(tmp, f"part{k}.json"))
    os.rmdir(tmp)
    tab_ = S.table()
    if cpu is not None:
        tab_["DASHBOARD CPU %"] = dict(n=0, p50=cpu, p95=0, max=0, kb=0, err=0)
    w = max(len(k) for k in tab_)
    print(f"{'endpoint':<{w}} {'n':>5} {'p50 ms':>8} {'p95 ms':>8} {'max ms':>8} {'kB':>7} {'err':>4}")
    for k, v in tab_.items():
        print(f"{k:<{w}} {v['n']:>5} {v['p50']:>8} {v['p95']:>8} {v['max']:>8} {v['kb']:>7} {v['err']:>4}")
    if out_json:
        with open(out_json, "w") as f:
            json.dump(tab_, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("root")
    a.add_argument("--movies", type=int, default=2000)
    a.add_argument("--finished", type=int, default=100)
    a = sub.add_parser("drive")
    a.add_argument("root")
    a = sub.add_parser("writer")
    a.add_argument("root")
    a.add_argument("kind")
    a.add_argument("jids", nargs="+")
    a = sub.add_parser("load")
    a.add_argument("url")
    a.add_argument("root")
    a.add_argument("--seconds", type=float, default=60)
    a.add_argument("--tabs", type=int, default=8)
    a.add_argument("--json", default="")
    a.add_argument("--pid", type=int, default=0, help="the dashboard's process: its CPU use over the run")
    a = sub.add_parser("load-part")
    a.add_argument("url")
    a.add_argument("root")
    a.add_argument("--seconds", type=float, default=60)
    a.add_argument("--json", required=True)
    a.add_argument("--part", required=True)
    a = ap.parse_args()
    if a.cmd == "make":
        make(os.path.abspath(a.root), a.movies, a.finished)
    elif a.cmd == "drive":
        drive(os.path.abspath(a.root))
    elif a.cmd == "writer":
        writer(os.path.abspath(a.root), a.kind, a.jids)
    elif a.cmd == "load-part":
        asyncio.run(run_part(a.url, os.path.abspath(a.root), a.seconds, a.part.split(","), a.json))
    else:
        load(a.url, os.path.abspath(a.root), a.seconds, a.tabs, a.json, a.pid)


if __name__ == "__main__":
    main()
