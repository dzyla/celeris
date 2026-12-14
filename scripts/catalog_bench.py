#!/usr/bin/env python
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Cost of the catalog's journal mode (catalogdb.py) on the file system of FOLDER: commits per mode, a job made /
a status set through Project, quick_check, a backup and the open-time check, on a synthetic catalog of --movies movies
with three per-movie jobs (micrographs / picks / chunks rows).

    python scripts/catalog_bench.py FOLDER [--movies 5000] [--n 200]

Each mode gets a project of its own (FOLDER/wal, FOLDER/delete), made with CELERIS_CATALOG_JOURNAL set to it. Prints
one line per measurement: median / p95 ms over --n calls (commit: an UPDATE + commit on a kept connection; new
connection: open + one read + close)."""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _q(xs):
    xs = sorted(xs)
    return statistics.median(xs) * 1e3, xs[min(len(xs) - 1, int(0.95 * len(xs)))] * 1e3


def make(root: str, movies: int):
    from celeris.project import Project
    p = Project(root)
    paths = [f"/nowhere/m{i:06d}.tif" for i in range(movies)]
    imp = p.import_movies(paths, root="/nowhere", fingerprint="path")
    now = time.time()
    with p.batch():
        for typ, t in (("MotionCtf", "micrographs"), ("Pick", "picks"), ("Extract", "chunks")):
            j = p.new_job(typ, {}, [imp], "bench")
            ids = p.movies()["id"].astype(int).tolist()
            with p._db() as c:
                if t == "micrographs":
                    c.executemany("INSERT INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                                  [(j.id, m, f"data/{j.id:03d}/Micrographs/m{m:06d}.mrc", 1.0, 4096, 4096, 15000.0,
                                    14000.0, 30.0, 4.0, '{"frames": 40, "ctf_score": 0.1}', now) for m in ids])
                elif t == "picks":
                    c.executemany("INSERT INTO picks VALUES (?,?,?,?,?,?,?)",
                                  [(j.id, m, "picks", 300, 200, 0.3, now) for m in ids])
                else:
                    c.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                                  [(j.id, m, "particles", f"data/{j.id:03d}/Particles/m{m:06d}.mrcs", 200, 256, 1.0,
                                    now) for m in ids])
            p.set_status(j, "finished", {})
    return p


def bench(root: str, n: int) -> dict:
    from celeris import catalogdb
    from celeris.project import Project
    p = Project(root)
    out = dict(mode=catalogdb.journal_mode(p.db_path), size_mb=os.path.getsize(p.db_path) / 1e6)
    c = catalogdb.connect(p.db_path)
    ts = []
    for i in range(n):
        t0 = time.perf_counter()
        c.execute("UPDATE jobs SET updated=? WHERE id=1", (time.time(),))
        c.commit()
        ts.append(time.perf_counter() - t0)
    c.close()
    out["commit"] = _q(ts)
    ts = []
    for i in range(n):
        t0 = time.perf_counter()
        c = catalogdb.connect(p.db_path)
        c.execute("SELECT COUNT(*) FROM jobs").fetchone()
        c.close()
        ts.append(time.perf_counter() - t0)
    out["new connection"] = _q(ts)
    j = p.new_job("Import", {}, [], "b")
    ts, ts2 = [], []
    for i in range(max(10, n // 5)):
        t0 = time.perf_counter()
        k = p.new_job("Import", {}, [], f"n{i}")
        ts.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        p.set_status(k, "finished", dict(movies=0))
        ts2.append(time.perf_counter() - t0)
    out["Project.new_job"] = _q(ts)
    out["Project.set_status"] = _q(ts2)
    ts = []
    for i in range(n):
        t0 = time.perf_counter()
        p.update_params(j, x=i)
        ts.append(time.perf_counter() - t0)
    out["Project.update_params"] = _q(ts)
    t0 = time.perf_counter()
    probs = catalogdb.check(p.db_path)
    out["quick_check s"] = round(time.perf_counter() - t0, 2)
    assert not probs, probs
    t0 = time.perf_counter()
    catalogdb.check(p.db_path, full=True)
    out["integrity_check s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    b = catalogdb.backup(p.root)
    out["backup (quick-checked) s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    catalogdb.backup(p.root, full=True)
    out["backup (integrity-checked) s"] = round(time.perf_counter() - t0, 2)
    assert b
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--movies", type=int, default=5000)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    from celeris import fsinfo
    print(f"{a.folder}: {fsinfo.fs_type(a.folder) or '?'} (network: {fsinfo.on_network(a.folder)})", flush=True)
    os.environ["CELERIS_CATALOG_BACKUPS"] = "off"
    os.environ["CELERIS_AUDIT_HASH"] = "off"
    for mode in ("wal", "delete"):
        os.environ["CELERIS_CATALOG_JOURNAL"] = mode
        root = os.path.join(a.folder, mode)
        shutil.rmtree(root, ignore_errors=True)
        t0 = time.perf_counter()
        make(root, a.movies)
        made = time.perf_counter() - t0
        r = bench(root, a.n)
        print(f"--- {mode} (made in {made:.1f} s)", flush=True)
        for k, v in r.items():
            print(f"  {k}: " + (f"{v[0]:.1f} / {v[1]:.1f} ms" if isinstance(v, tuple) else str(v)), flush=True)


if __name__ == "__main__":
    main()
