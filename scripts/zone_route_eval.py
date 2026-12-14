# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Where the model editor's work runs (modelzone.Route): CPU vs GPU by zone size, a chain refine, a whole-model run, the
flexible fit, and the route a chain gets on this machine. Needs a GPU (CELERIS_GPU_LOCKS=off to time a GPU the ledger
would refuse; CUDA_VISIBLE_DEVICES picks it); CELERIS_ZONE_THREADS the worker's CPU threads (default 4).

    python scripts/zone_route_eval.py build WORK 6CVM.cif   # chains A-C without H / waters, model map at 3 A (apix 1, box =
                                                            # extent + 20 A), 12 side chains moved 1 A, a loop 1.4 A, and an
                                                            # Exemplar session of them (job 002 editable)
    python scripts/zone_route_eval.py sizes WORK            # live rounds/s vs moving atoms, CPU vs GPU (GPU_MIN_ATOMS)
    python scripts/zone_route_eval.py chain WORK            # chain A refined until settled + accepted: CPU vs routed, rmsd
    python scripts/zone_route_eval.py whole WORK            # every chain: rigid fit, refine, each accepted; CC_mask / Q, rmsd
    python scripts/zone_route_eval.py flex WORK             # flexible fit of 400 residues and of chain A: CPU / cold / warm GPU
    python scripts/zone_route_eval.py probe WORK            # the route of a chain now (the ledger as the machine has it)
"""
import json
import os
import sys
import time

import numpy as np
import torch

from celeris import modelval as mv


def build(work, cif):
    from celeris.modelfit import lowpass
    from celeris.maputil import write_mrc
    from celeris import exemplar
    m = mv.read_model(cif)
    ch = m.chain.astype(str)
    keep = np.isin(ch, ("A", "B", "C")) & ~np.isin(m.element.astype(str), ("H", "D")) & ~np.isin(m.resname.astype(str), ("HOH", "WAT"))
    keep &= ~m.het
    m = mv.subset(m, keep)
    print("atoms", len(m), flush=True)
    lo, hi = m.xyz.min(0), m.xyz.max(0)
    n = int(np.ceil((hi - lo).max() + 20.0))
    n += n % 2
    o = (lo + hi) / 2 - n / 2 * 1.0
    v = lowpass(mv.model_map(m, n, 1.0, o, dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")), 1.0, 3.0)
    os.makedirs(work, exist_ok=True)
    write_mrc(os.path.join(work, "map.mrc"), v, 1.0, origin_a=o)
    rng = np.random.default_rng(7)
    x = np.asarray(m.xyz, np.float64).copy()
    resid = np.char.add(np.char.add(m.chain.astype(str), ":"), m.resseq.astype(str))
    uniq, first = np.unique(resid, return_index=True)
    order = np.argsort(first)
    uniq = uniq[order]
    rn = m.resname.astype(str)
    big = [u for u in uniq if rn[resid == u][0] in ("ARG", "LYS", "GLU", "GLN", "PHE", "TYR", "LEU", "MET", "TRP")]
    pick = [big[i] for i in np.linspace(0, len(big) - 1, 12).astype(int)]
    nm = m.name.astype(str)
    for u in pick:
        sel = (resid == u) & ~np.isin(nm, ("N", "CA", "C", "O", "CB"))
        d = rng.normal(size=3)
        x[sel] += d / np.linalg.norm(d) * 1.0
    chB = [u for u in uniq if u.startswith("B:")]
    loop = chB[300:308]
    sel = np.isin(resid, loop)
    d = rng.normal(size=3)
    x[sel] += d / np.linalg.norm(d) * 1.4
    from dataclasses import replace
    mp = replace(m, xyz=x)
    mv.write_cif(os.path.join(work, "model.cif"), mp, name="bench")
    d = exemplar.start(os.path.join(work, "map.mrc"), os.path.join(work, "model.cif"), resolution=3.0, place="none",
                       base=work, name="sess")
    print(json.dumps(dict(root=d["root"], jobs=d["jobs"], displaced=pick, loop=loop)), flush=True)
    with open(os.path.join(work, "case.json"), "w") as f:
        json.dump(dict(root=d["root"], job=d["jobs"]["edit"], displaced=pick, loop=loop), f)


def open_eng(work):
    from celeris import modelzone as mz
    from celeris.project import Project
    with open(os.path.join(work, "case.json")) as f:
        c = json.load(f)
    prj = Project(c["root"])
    j = prj.job(c["job"])
    eng = mz.open_engine(prj, j, device=torch.device("cpu"), log=lambda *a: None)
    eng.log = lambda m: print("   ", m, flush=True)
    return eng


def arm(mz, gpu: bool):
    """gpu False: big zones on the CPU (CELERIS_ZONE_BIG_DEVICE=cpu); True: every zone routed to a GPU (min atoms 0)."""
    mz.ROUTE_BIG = "auto" if gpu else "cpu"


def run_live(eng, z, what, max_s=900.0, rounds=None):
    t0 = time.perf_counter()
    out = eng.live_start(z=z, what=what)
    lv = eng.live
    while True:
        with lv.cv:
            ph, nv, v, r, err = lv.phase, lv.nver, lv.ver, lv.rounds, lv.error
        if err:
            raise RuntimeError(err)
        if rounds is not None and r >= rounds:
            break
        if ph == "settled" and lv.numbers is not None and nv == v:
            break
        if time.perf_counter() - t0 > max_s:
            print("    (time cap)", flush=True)
            break
        time.sleep(0.05)
    t_settle = time.perf_counter() - t0
    acc = eng.live_accept() if rounds is None else None
    if rounds is not None:
        f = lv.frame(0, 0)
        eng.live_reject()
        return dict(device=out.get("device"), label=out.get("device_label"), moving=out["moving_atoms"], rounds=f["rounds"],
                    rounds_per_s=f["rounds_per_s"], seconds=round(t_settle, 2))
    return dict(device=out.get("device"), label=out.get("device_label"), moving=out["moving_atoms"], rounds=acc["run"]["rounds"],
                rounds_per_s=acc["run"]["rounds_per_s"], seconds=round(time.perf_counter() - t0, 2), settle_s=round(t_settle, 2))


def sizes(work):
    from celeris import modelzone as mz
    from celeris import modeltools as mt
    torch.set_num_threads(int(os.environ.get("CELERIS_ZONE_THREADS", "4")))
    eng = open_eng(work)
    from celeris import modelstats as ms
    ms.ensure(eng)
    ms.base(eng)
    chA = mt.chain_residues(eng, 0)
    rows = []
    zones = []
    for d in (10, 16, 24):
        zones.append((f"sphere {d} A", eng.select([int(chA[400])], None, float(d))))
    for k in (25, 50, 100, 200, 400, 700):
        zones.append((f"range {k} res", eng.zone_of(chA[100:100 + k])))
    zones.append(("chain A", eng.zone_of(chA)))
    zones.append(("chains A+B", eng.zone_of(np.arange(0, 2 * len(chA)))))
    zones.append(("all", eng.zone_of(np.arange(eng.nres))))
    saved = mz.GPU_MIN_ATOMS
    for name, z in zones:
        res = {}
        for g in (False, True):
            arm(mz, g)
            mz.GPU_MIN_ATOMS = 0 if g else 10 ** 9
            n = 60 if len(z["moving"]) < 3000 else 25
            run_live(eng, z, name, rounds=3)            # warm-up (contact lists, CUDA kernels)
            res["gpu" if g else "cpu"] = run_live(eng, z, name, rounds=n)
        mz.GPU_MIN_ATOMS = saved
        row = dict(zone=name, moving=int(len(z["moving"])), cpu_rps=res["cpu"]["rounds_per_s"], gpu_rps=res["gpu"]["rounds_per_s"],
                   gpu_device=res["gpu"]["label"])
        print(json.dumps(row), flush=True)
        rows.append(row)
    with open(os.path.join(work, "sizes.json"), "w") as f:
        json.dump(rows, f)


def chain(work):
    from celeris import modelzone as mz
    from celeris import modeltools as mt
    from celeris import modelstats as ms
    torch.set_num_threads(int(os.environ.get("CELERIS_ZONE_THREADS", "4")))
    out = {}
    for g in (False, True):
        arm(mz, g)
        eng = open_eng(work)
        ms.ensure(eng)
        ms.base(eng)
        z = eng.zone_of(mt.chain_residues(eng, 0))
        r = run_live(eng, z, "chain refine")
        L = ms.live(eng)
        out["gpu" if g else "cpu"] = dict(r, x=eng.x.tolist(), model={k: L["model"].get(k) for k in ms.KEYS})
        print(json.dumps({k: v for k, v in out["gpu" if g else "cpu"].items() if k != "x"}), flush=True)
    xa, xb = np.asarray(out["cpu"]["x"]), np.asarray(out["gpu"]["x"])
    mov = np.asarray(z["moving"])
    print(json.dumps(dict(rmsd_cpu_gpu_moving=round(float(np.sqrt(((xa[mov] - xb[mov]) ** 2).sum(1).mean())), 4),
                          max_cpu_gpu=round(float(np.linalg.norm(xa[mov] - xb[mov], axis=1).max()), 4))), flush=True)


def whole(work):
    from celeris import modelzone as mz
    from celeris import modeltools as mt
    from celeris import modelstats as ms
    torch.set_num_threads(int(os.environ.get("CELERIS_ZONE_THREADS", "4")))
    res, X = {}, {}
    start = None
    for g in (False, True):
        arm(mz, g)
        eng = open_eng(work)
        ms.ensure(eng)
        ms.base(eng)
        if start is None:
            start = eng.x.copy()
            L0 = ms.live(eng)
            print("start", json.dumps({k: L0["model"].get(k) for k in ms.KEYS}), flush=True)
        ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
        t0 = time.perf_counter()
        steps = []
        for c in ("A", "B", "C"):
            r0 = int(np.flatnonzero(ch == c)[0])
            z = eng.zone_of(mt.chain_residues(eng, r0))
            t1 = time.perf_counter()
            o = mt.rigid_fit(eng, z, None)
            eng.accept()
            t2 = time.perf_counter()
            steps.append(dict(chain=c, op="rigid", device=o.get("device_label"), seconds=round(t2 - t1, 2), rigid=o["rigid"]))
            z = eng.zone_of(mt.chain_residues(eng, r0))
            r = run_live(eng, z, "chain refine")
            steps.append(dict(chain=c, op="refine", device=r["label"], seconds=r["seconds"], rounds=r["rounds"], rps=r["rounds_per_s"]))
            print("   ", json.dumps(steps[-2]), json.dumps(steps[-1]), flush=True)
        total = time.perf_counter() - t0
        L = ms.live(eng)
        key = "gpu" if g else "cpu"
        res[key] = dict(total_s=round(total, 1), steps=steps, model={k: L["model"].get(k) for k in ms.KEYS})
        X[key] = eng.x.copy()
        print(key, json.dumps(dict(total_s=res[key]["total_s"], model=res[key]["model"])), flush=True)
    d = np.linalg.norm(X["cpu"] - X["gpu"], axis=1)
    moved = np.linalg.norm(X["cpu"] - start, axis=1)
    res["agree"] = dict(rmsd_cpu_gpu=round(float(np.sqrt((d ** 2).mean())), 4), max_cpu_gpu=round(float(d.max()), 3),
                        p99=round(float(np.percentile(d, 99)), 3), rms_moved_cpu=round(float(np.sqrt((moved ** 2).mean())), 4))
    print(json.dumps(res["agree"]), flush=True)
    with open(os.path.join(work, "whole.json"), "w") as f:
        json.dump(res, f)


def probe(work):
    """The route a chain gets with the GPU ledger as the machine has it, on the GPUs this process sees."""
    eng = open_eng(work)
    for _ in range(2):
        rt = eng.route(8193, "chain refine")
        print(json.dumps(dict(rt.answer(), dev=str(rt.dev))), flush=True)
        rt.release()


def flex(work):
    """flex_start of a 400-residue range of chain A (3,197 moving atoms) and of chain A (8,193): CPU, routed cold (the
    process's first GPU work), routed warm; each run until settled and accepted, from the same start (undo)."""
    from celeris import modelzone as mz
    from celeris import modeltools as mt
    from celeris import modelstats as ms
    from celeris import modelflex
    torch.set_num_threads(int(os.environ.get("CELERIS_ZONE_THREADS", "4")))
    eng = open_eng(work)
    ms.ensure(eng)
    ms.base(eng)
    chA = mt.chain_residues(eng, 0)
    for name, res in (("range 400", chA[100:500]), ("chain A", chA)):
        X = {}
        for arm_ in ("cpu", "gpu cold", "gpu warm"):
            if name == "chain A" and arm_ == "gpu cold":
                continue
            arm(mz, arm_ != "cpu")
            z = eng.zone_of(res)
            t0 = time.perf_counter()
            out = modelflex.start(eng, z, None)
            lv = eng.live
            while True:
                with lv.cv:
                    if lv.error:
                        raise RuntimeError(lv.error)
                    if lv.phase == "settled" and lv.numbers is not None and lv.nver == lv.ver:
                        break
                time.sleep(0.05)
            acc = eng.accept()
            X[arm_] = eng.x.copy()
            eng.undo()
            print(json.dumps(dict(zone=name, arm=arm_, device=out["device_label"], moving=out["moving_atoms"],
                                  seconds=round(time.perf_counter() - t0, 2), rounds=acc["run"]["rounds"],
                                  rps=acc["run"]["rounds_per_s"])), flush=True)
        mov = np.asarray(z["moving"])
        d = np.linalg.norm(X["cpu"][mov] - X["gpu warm"][mov], axis=1)
        print(json.dumps(dict(zone=name, rmsd_cpu_gpu=round(float(np.sqrt((d ** 2).mean())), 4), max=round(float(d.max()), 3))), flush=True)


if __name__ == "__main__":
    cmd, work = sys.argv[1], sys.argv[2]
    if cmd == "build":
        build(work, sys.argv[3])
    else:
        dict(sizes=sizes, chain=chain, whole=whole, flex=flex, probe=probe)[cmd](work)
