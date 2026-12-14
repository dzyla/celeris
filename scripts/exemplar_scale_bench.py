# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model editor's operations timed as its worker runs them (modelzone.serve -> _handle), on any edit job: the cost of
each operation the Edit tab sends, and the size of its answer, to see which grow with the whole model rather than with the
zone being edited.

    python scripts/exemplar_scale_bench.py ROOT JOB [--residue R | --kind protein|rna] [--out timings.json] [--profile DIR]
                                           [--threads 4] [--live-s 4] [--fresh]

ROOT JOB: a project and its RefineModel / FitModel job (an Exemplar session: ROOT = the session folder, JOB its
session.json's jobs.edit). Runs on a copy of nothing: the job's model_edit/ folder is moved aside first (--fresh, default
on) so the editor opens cold, and every edit made here is undone at the end. Steps, in the page's order:
  open (open_engine: maps, restraints, map level), warm-up (the problems list, the model map, the job's model's numbers,
  the per-residue CC - modelzone._warm_up), refine (a 10 A sphere, a proposal), accept, stats (the page's numbers after
  it), undo, redo, live (live_start, live_frame polls for --live-s s: rounds/s, frame bytes, poll latency; a grab and pulls;
  release; until settled; accept), tug (start, 10 steps, end, accept), rotamers (options), rotamer (best: a live run,
  accepted), pepflip (accepted), mutate to ALA and back (each a building edit + live run, accepted), save_version, the
  map mesh's sub-box (modelmaps.subbox, 15 A), and the answers' sizes (JSON bytes).
--profile DIR writes a cProfile file per step (pstats) and prints each slow step's top functions.
"""
from __future__ import annotations

import argparse
import contextlib
import cProfile
import io
import json
import os
import pstats
import shutil
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("job")
    ap.add_argument("--residue", type=int, default=-1)
    ap.add_argument("--kind", default="protein", choices=["protein", "rna"])
    ap.add_argument("--out", default="")
    ap.add_argument("--profile", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--live-s", type=float, default=4.0)
    ap.add_argument("--keep", action="store_true", help="keep model_edit/ (a warm open: the caches of an earlier run)")
    ap.add_argument("--skip", default="", help="steps to leave out, comma-separated")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.threads)
    from celeris import modelzone as mz
    from celeris.project import Project
    prj = Project(a.root)
    j = prj.job(a.job)
    ed = mz.edit_dir(j)
    if not a.keep and os.path.isdir(ed):
        shutil.move(ed, ed + f".aside{int(time.time())}")
    skip = set(s for s in a.skip.split(",") if s)
    rows = []
    prof_dir = a.profile
    if prof_dir:
        os.makedirs(prof_dir, exist_ok=True)

    def step(name, fn, keep_out=False):
        pr = cProfile.Profile() if prof_dir else None
        t0 = time.perf_counter()
        if pr:
            pr.enable()
        try:
            out = fn()
            err = None
        except Exception as e:   # noqa: BLE001
            out, err = None, f"{type(e).__name__}: {e}"
        if pr:
            pr.disable()
        dt = time.perf_counter() - t0
        size = None
        if isinstance(out, dict):
            try:
                size = len(json.dumps(out, default=mz._json_default))
            except Exception:    # noqa: BLE001
                size = None
        row = dict(step=name, seconds=round(dt, 4), bytes=size, error=err)
        rows.append(row)
        print(f"{name:28s} {dt:8.3f} s  {'' if size is None else f'{size / 1e3:9.1f} kB'}  {err or ''}", flush=True)
        if pr:
            pr.dump_stats(os.path.join(prof_dir, f"{len(rows):02d}_{name}.prof"))
            if dt > 0.15:
                s = io.StringIO()
                pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(18)
                print("\n".join(s.getvalue().splitlines()[6:32]), flush=True)
        return out

    asy = hasattr(mz, "_wait_ready")             # the worker's re-check thread (modelrecheck): ops as serve runs them
    rw = mz._RWLock()

    def handle(opname, q):
        """_handle as serve calls it: a read beside others under the read lock, an edit alone under the write lock;
        NotReady (numbers still being made off the lock) waited for without the lock, then asked again."""
        if not asy:
            return mz._handle(prj, j, eng, opname, q)
        from celeris import modelstats as ms
        if opname == "checked":
            eng.rechecks.wait(q.get("gen"), float(q.get("timeout") or 600))
        from celeris import modelrecheck as mrc
        fg = contextlib.nullcontext if opname in mz.CONCURRENT_READS or not hasattr(mrc, "foreground") else mrc.foreground
        lock = rw.read if opname in mz.CONCURRENT_READS else rw.write
        for _ in range(100):
            try:
                with fg(), lock(), ms.no_waiting():
                    if lock == rw.write:         # (the trace the page has: an edit's trace comes as a change against it)
                        eng.page_has = page["serial"]
                    res = mz._handle(prj, j, eng, opname, dict(q))
                if isinstance(res, dict) and isinstance(res.get("trace"), dict):
                    page["serial"] = res["trace"].get("serial")
                elif isinstance(res, dict) and res.get("trace_delta"):
                    page["serial"] = res["trace_delta"]["set"]["serial"]
                return res
            except ms.NotReady:
                mz._wait_ready(eng)
        raise RuntimeError("never ready")

    page = {"serial": None}                    # the serial of the trace the page has (web/modeledit.js traceBase)

    def op(name, opname, q=None):
        """An op as serve answers it: _handle, then the state."""
        def f():
            res = handle(opname, dict(q or {}))
            return dict(ok=True, **res, state=eng.where())
        out = step(name, f)
        if asy and isinstance(out, dict) and out.get("checking"):   # the edit's re-check, on its thread: its own row
            t0 = time.perf_counter()
            res = handle("checked", dict(gen=out["checking"]))
            dt = time.perf_counter() - t0
            size = len(json.dumps(res, default=mz._json_default))
            rows.append(dict(step=f"  check after {name}", seconds=round(dt, 4), bytes=size, error=None))
            print(f"{'  (check after it)':28s} {dt:8.3f} s  {size / 1e3:9.1f} kB", flush=True)
        return out

    logs = []
    eng = step("open", lambda: mz.open_engine(prj, j, device=torch.device("cpu"), log=lambda m: logs.append(m)))
    print("   ", getattr(eng, "open_seconds", {}), flush=True)
    from celeris import modelstats as ms
    from celeris import seqview
    if asy:                                      # the warm-up on its thread, as serve starts it; edits meanwhile
        from celeris.modelrecheck import Rechecker
        eng.rechecks = Rechecker(eng, rw, save=lambda: mz.save_state(j, eng))
        eng.trace_deltas = True                  # (as serve: edits' traces as changes against the page's)
        t_w = time.perf_counter()
        warm = threading.Thread(target=mz._warm_up, args=(eng, rw), daemon=True)
        warm.start()
        r0 = a.residue if a.residue >= 0 else int(eng.nres // 2)
        op("during warm-up: refine 10A", "refine", dict(residues=[r0], diameter_a=10.0))
        op("during warm-up: reject", "reject")
        op("during warm-up: live_start", "live_start", dict(residues=[r0], diameter_a=10.0, scope="sphere"))
        time.sleep(1.0)
        op("during warm-up: live_frame", "live_frame", dict(since=0, nsince=0, fmt="f32"))
        op("during warm-up: reject live", "reject")
        op("during warm-up: stats", "stats", dict(wait=False))
        step("warm-up (whole, on its thread)", lambda: warm.join())
        rows[-1]["seconds"] = round(time.perf_counter() - t_w, 4)
        print(f"   warm-up took {time.perf_counter() - t_w:.1f} s from its start; {logs[-1] if logs else ''}", flush=True)
    else:
        step("warm: problems list", lambda: ms.ensure(eng, cc=False))
        step("warm: model map", lambda: ms.ensure(eng))
        step("warm: job's model", lambda: ms.base(eng))
        step("warm: per-residue CC", lambda: seqview.residue_cc(eng))
    op("page: problems", "problems")
    op("page: coords", "coords")
    if asy:
        op("page: trace (its base, after opening)", "trace")
    op("page: atom_info", "atom_info")
    op("page: stats", "stats", dict(wait=True))
    op("page: numbers", "numbers")

    T = eng.T
    r = a.residue
    if r < 0:                                    # the residue nearest the model's centre of the kind asked
        want = ("LEU", "ILE", "MET", "LYS", "ARG", "GLN", "VAL", "THR") if a.kind == "protein" else ("A", "G", "C", "U")
        c = eng.x.mean(0)
        best = None
        for k in range(eng.nres):
            if str(T.res_name[k]) in want:
                d = float(np.linalg.norm(eng.x[eng.residue_atoms(k)].mean(0) - c))
                if best is None or d < best[0]:
                    best = (d, k)
        r = best[1]
    print(f"residue {r} {T.res_name[r]} ({a.kind}); {T.n:,} atoms, {eng.nres:,} residues", flush=True)
    z = eng.select([r], None, 10.0)
    print(f"10 A zone: {len(z['moving'])} moving, {len(z['L'])} atoms in its energy", flush=True)

    if "refine" not in skip:
        op("refine 10A", "refine", dict(residues=[r], diameter_a=10.0))
        op("accept (refine)", "accept")
        op("stats after accept", "stats", dict(wait=True, residues=[r]))
        op("undo", "undo")
        op("redo", "redo")
        op("problems (after)", "problems")
    if "live" not in skip:
        out = op("live_start 10A", "live_start", dict(residues=[r], diameter_a=10.0, scope="sphere"))
        atoms = (out or {}).get("atoms") or []
        lat, sizes, ver = [], [], 0
        t_end = time.perf_counter() + a.live_s
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            f = handle("live_frame", dict(since=ver, nsince=0, fmt="f32"))
            lat.append(time.perf_counter() - t0)
            sizes.append(len(json.dumps(f, default=mz._json_default)))
            ver = f["ver"]
            time.sleep(1 / 60)
        print(f"   live: {f.get('rounds_per_s')} rounds/s ({f.get('rounds')} rounds), phase {f.get('phase')}, frame poll "
              f"{1e3 * np.median(lat):.2f} ms median, {np.median(sizes) / 1e3:.1f} kB", flush=True)
        rows.append(dict(step="live rounds/s (free)", seconds=None, value=f.get("rounds_per_s"), poll_ms=round(1e3 * float(np.median(lat)), 3),
                         bytes=int(np.median(sizes))))
        if atoms:
            ag = atoms[len(atoms) // 2]
            p = np.asarray(eng._vox(eng.x[[ag]]))
            op("live_grab", "live_grab", dict(atom=ag, target=(p + 0.5).tolist()))
            lat = []
            t_end = time.perf_counter() + a.live_s
            k = 0
            while time.perf_counter() < t_end:
                k += 1
                tgt = (p + np.array([1.0, 0.5, 0.0]) * min(1.0, k / 60) * 2.0 / eng.apix).tolist()
                t0 = time.perf_counter()
                f = handle("live_frame", dict(since=ver, nsince=0, fmt="f32", target=tgt))
                lat.append(time.perf_counter() - t0)
                ver = f["ver"]
                time.sleep(1 / 60)
            print(f"   pulling: {f.get('rounds_per_s')} rounds/s, poll {1e3 * np.median(lat):.2f} ms", flush=True)
            rows.append(dict(step="live rounds/s (pulling)", seconds=None, value=f.get("rounds_per_s"), poll_ms=round(1e3 * float(np.median(lat)), 3)))
            op("live_release", "live_release")
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 60:
            f = handle("live_frame", dict(since=ver, nsince=0))
            if f.get("phase") == "settled" and f.get("numbers"):
                break
            time.sleep(0.05)
        rows.append(dict(step="live settle + numbers", seconds=round(time.perf_counter() - t0, 3)))
        print(f"live settle + numbers         {time.perf_counter() - t0:8.3f} s", flush=True)
        op("accept (live)", "accept")
        op("stats after live", "stats", dict(wait=True, residues=[r]))
    if "tug" not in skip:
        atom = int(eng.residue_atoms(r)[-1])
        op("tug_start", "tug_start", dict(atom=atom, diameter_a=10.0))
        p = np.asarray(eng._vox(eng.x[[atom]]))
        t0 = time.perf_counter()
        for k in range(10):
            handle("tug_step", dict(target=(p + 0.2 * (k + 1)).tolist()))
        rows.append(dict(step="tug_step x10", seconds=round(time.perf_counter() - t0, 3)))
        print(f"tug_step x10                  {time.perf_counter() - t0:8.3f} s", flush=True)
        op("tug_end", "tug_end")
        op("accept (tug)", "accept")
    if a.kind == "protein" and "tools" not in skip:
        op("rotamers (options)", "rotamers", dict(residue=r))
        op("rotamer best (start)", "rotamer", dict(residue=r, index="best"))
        _settle(handle, eng, rows)
        op("accept (rotamer)", "accept")
        op("pepflip (start)", "pepflip", dict(residue=r))
        _settle(handle, eng, rows)
        op("accept (pepflip)", "accept")
    if a.kind == "protein" and "build" not in skip:
        name0 = str(T.res_name[r])
        op("mutate ALA (start)", "mutate", dict(residue=r, to="ALA"))
        _settle(handle, eng, rows)
        op("accept (mutate)", "accept")
        op(f"mutate {name0} (start)", "mutate", dict(residue=r, to=name0))
        _settle(handle, eng, rows)
        op("accept (mutate back)", "accept")
        op("undo (mutate)", "undo")
        op("redo (mutate)", "redo")
    if "version" not in skip:
        op("save_version", "save_version", dict(name="bench"))
        vs = op("versions", "versions")
        vs = [v for v in (vs or {}).get("versions", []) if not v.get("ca_only")]
        if vs:                                     # the oldest version back (its problems list made again whole), undone
            op("restore_version (oldest)", "restore_version", dict(id=vs[0]["id"]))
            op("undo (restore)", "undo")
    if "mesh" not in skip:
        from celeris import modelmaps
        c = eng._vox(eng.x[eng.residue_atoms(r)].mean(0, keepdims=True))
        mp = modelmaps.ref_path(prj, j) if hasattr(modelmaps, "ref_path") else None

        def mesh():
            head, arr = modelmaps.subbox(mp, c[:3], 15.0, apix=eng.apix)
            return dict(head=head, n=int(arr.nbytes))
        out = step("mesh subbox 15A", mesh)
        if isinstance(out, dict):
            rows[-1]["bytes"] = out["n"]
    if asy:
        eng.rechecks.wait(None, 600)
    while eng.history:                             # back to the job's model
        eng.undo()
    if asy:
        eng.rechecks.close()
    mz.save_state(j, eng)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(root=a.root, job=a.job, residue=int(r), atoms=int(T.n), residues=int(eng.nres), rows=rows,
                           open_seconds=getattr(eng, "open_seconds", {}), log=logs[-30:]), f, indent=1)
    for th in threading.enumerate():               # (the autosave's last files written)
        if th.name.startswith("celeris-autosave"):
            th.join(60)
    os._exit(0)


def _settle(handle, eng, rows, limit=60.0):
    t0 = time.perf_counter()
    f = {}
    while time.perf_counter() - t0 < limit and eng.live is not None:
        f = handle("live_frame", dict(since=0, nsince=0))
        if f.get("phase") == "settled" and f.get("numbers"):
            break
        time.sleep(0.05)
    dt = time.perf_counter() - t0
    rows.append(dict(step="  settle", seconds=round(dt, 3), value=f.get("rounds_per_s")))
    print(f"  settle                      {dt:8.3f} s  ({f.get('rounds_per_s')} rounds/s)", flush=True)


if __name__ == "__main__":
    main()
