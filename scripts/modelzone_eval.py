# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Zone refinement (modelzone.py, the Refine model page's "Refine zone", "Tug" and "Anneal zone") on deposited models with
regions moved off, against the deposited coordinates and a whole-model RefineModel run from the same start.

    python scripts/modelzone_eval.py speed   --data DATA --case bgalA [--device cpu|cuda]
    python scripts/modelzone_eval.py quality --data DATA --case bgalA [--sites 6] [--device cpu] [--whole] [--anneal]
    python scripts/modelzone_eval.py live    --data DATA --case bgalA [--kind shift|rotamer|flip] [--sites 6] [--device cpu]
    python scripts/modelzone_eval.py livespeed --data DATA --case bgalA [--device cpu|cuda]

Cases are scripts/modelrefine_vs_phenix.py's ENTRIES (DATA holds their <pdb>.cif and emd_<id>.map). quality: `sites`
residues far apart (> 30 A), each the centre of a region (whole residues within 5 A of its centroid = a 10 A zone's
moving set) moved by a smooth random field (rms `--shift`, per-atom noise 0.15 A) with the centre's chi1 turned by 120
degrees; kinds `--kind` shift (that), loop (the region's backbone and side chains moved 2.5 A as a body along a random
direction, a rigid shift), flip (the centre residue's peptide plane C=O turned 180 degrees about the CA-CA axis). Every
site is moved in one model; each zone refine starts from it; the whole-model run refines it once. Reported per site: RMSD of
the region's atoms to the deposited ones (all heavy atoms, the centre's side chain), zone Q, contacts, the zone edge's
worst bond (z) and angle, seconds.
live: the Edit tab's live refinement (modelzone.Live, run until it settles, then accepted) and the tool for the kind
(rotamer: auto-fit rotamer; flip: pepflip), from the same moved model; the list of problems (modeltools.Checks, the
deposited model as the job's) at the region's residues before and after, RMSD as quality, seconds to settle.
livespeed: rounds (LIVE_ITERS L-BFGS iterations, one coordinate update each) per second of a 10 A zone until it settles and
of the whole chain over 8 s.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import modelrefine_vs_phenix as mvp  # noqa: E402
from celeris import modelrefine as mr  # noqa: E402
from celeris import modelstats as ms  # noqa: E402
from celeris import modelzone as mz  # noqa: E402

KINDS_OK = ("LEU", "ILE", "MET", "LYS", "ARG", "GLN", "TRP", "THR", "VAL", "SER", "CYS")


def load(a):
    m = mvp.deposited(a.data, a.case)
    _pdb, emd, res, *_ = mvp.ENTRIES[a.case]
    v, ap, o = mvp.load_map(a.data, emd)
    return m, v, ap, o, res


def pick_sites(eng, k, seed=7, apart=30.0):
    T = eng.T
    rng = np.random.default_rng(seed)
    cand = [r for r in range(20, eng.nres - 20) if T.res_name[r] in KINDS_OK and T.res_kind[r] == "protein"]
    rng.shuffle(cand)
    out, cen = [], []
    for r in cand:
        c = eng.x[eng.residue_atoms(r)].mean(0)
        if all(np.linalg.norm(c - q) > apart for q in cen):
            # skip residues whose neighbours are badly fit already (low Q): the test needs a place the map defines
            out.append(r)
            cen.append(c)
        if len(out) >= k:
            break
    return out


def _rotate(p, o, u, th):
    u = u / np.linalg.norm(u)
    v = p - o
    return o + v * math.cos(th) + np.cross(u, v) * math.sin(th) + u[None] * (v @ u)[:, None] * (1 - math.cos(th))


def perturb_site(eng, x, r, kind, shift, rng):
    """x moved in place at site r; returns the region's atoms."""
    T = eng.T
    z = eng.select([r], None, 10.0, x=x)
    reg = z["moving"]
    at = T.res_atoms[r]
    if kind in ("shift", "rotamer"):
        if kind == "shift":
            C = x[reg][rng.choice(len(reg), min(8, len(reg)), replace=False)]
            a = rng.normal(size=(len(C), 3))
            w = np.exp(-0.5 * (np.linalg.norm(x[reg][:, None] - C[None], axis=2) / 4.0) ** 2)
            f = (w @ a) / w.sum(1, keepdims=True).clip(1e-3)
            f = f / np.sqrt((f ** 2).sum(1).mean()) * shift
            x[reg] += f + 0.15 * rng.normal(size=f.shape)
        # the centre's chi1 turned by 120 degrees (its atoms beyond CB)
        side = [k for a_, k in at.items() if a_ not in ("N", "CA", "C", "O", "CB")]
        x[side] = _rotate(x[side], x[at["CB"]], x[at["CB"]] - x[at["CA"]], math.radians(120))
    elif kind == "loop":
        d = rng.normal(size=3)
        x[reg] += d / np.linalg.norm(d) * shift
    elif kind == "flip":
        nx = T.res_atoms[r + 1]
        x[[at["C"], at["O"], nx["N"]]] = _rotate(x[[at["C"], at["O"], nx["N"]]], x[at["CA"]], x[nx["CA"]] - x[at["CA"]], math.pi)
    return reg


def site_numbers(eng, x, truth, reg, r, z):
    T = eng.T
    side = [k for a_, k in T.res_atoms[r].items() if a_ not in ("N", "CA", "C", "O")]
    d = np.linalg.norm(x[reg] - truth[reg], axis=1)
    ds = np.linalg.norm(x[side] - truth[side], axis=1)
    old = eng.x
    eng.x = x
    s = eng.sub(z)
    eng.x = old
    # measured at x against the engine's accepted coordinates: with eng.x set to x the numbers were "no change" - the
    # problems list's kept Q / clashes / outliers and the first model map, the same in every arm
    st = ms.zone_numbers(eng, z["residues"], np.asarray(x, np.float64), s.moving)
    return dict(rmsd=round(float(np.sqrt((d ** 2).mean())), 3), side_rmsd=round(float(np.sqrt((ds ** 2).mean())), 3),
                q=round(st["q"], 3), cc=round(st["cc"], 3), clashes=st["clashes"], rama_out=st["rama_outliers"],
                rot_out=st["rotamer_outliers"], edge_bond_z=round(st["edge_bond_max_z"], 2), edge_angle=round(st["edge_angle_max_deg"], 1),
                bond_rmsd=round(st["bond_rmsd"], 4), angle_rmsd=round(st["angle_rmsd"], 2))


def speed(a):
    m, v, ap, o, res = load(a)
    t0 = time.perf_counter()
    eng = mz.ZoneEngine(m, v, ap, o, res, a.weight, device=a.device)
    print(f"open {time.perf_counter() - t0:.2f} s on {a.device}")
    sites = pick_sites(eng, 5)
    rows = []
    for d in (6, 10, 15):
        for rot in (False, True):
            ts, ms, mv_ = [], [], []
            for r in sites:
                out = eng.refine([r], diameter_a=d, rotamers=rot)
                eng.reject()
                ts.append(out["seconds"]["total"])
                ms.append(out["seconds"]["minimise"])
                mv_.append(out["moving_atoms"])
            rows.append(dict(diameter=d, rotamers=rot, atoms=int(np.median(mv_)), total_s=round(float(np.median(ts)), 2),
                             minimise_s=round(float(np.median(ms)), 2)))
            print(rows[-1], flush=True)
    # tug: the centre's CA pulled 3 A away in 30 steps
    r = sites[0]
    ca = int(eng.T.res_atoms[r]["CA"])
    eng.tug_start(ca, 10.0)
    p0 = (eng.x[ca] - eng.origin) / eng.apix
    d = np.array([1.0, 0.5, -0.3]) / np.linalg.norm([1.0, 0.5, -0.3]) * 3.0 / eng.apix
    tt = []
    for k in range(40):
        t1 = time.perf_counter()
        eng.tug_step(p0 + d * min(1.0, (k + 1) / 30))
        tt.append(time.perf_counter() - t1)
    end = eng.tug_end()
    print(dict(tug_step_ms=round(1000 * float(np.median(tt)), 1), tug_hz=round(1 / float(np.median(tt)), 1),
               settle_s=end["seconds"]["total"], moved_ca=round(float(np.linalg.norm(np.array(end["xyz"]).reshape(-1, 3)[list(end["atoms"]).index(ca)] * eng.apix + eng.origin - eng.x[ca])), 2)))
    return rows


def quality(a):
    m, v, ap, o, res = load(a)
    eng = mz.ZoneEngine(m, v, ap, o, res, a.weight, device=a.device, log=lambda *x: None)
    truth = eng.x.copy()
    sites = pick_sites(eng, a.sites, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    x = truth.copy()
    regs = {r: perturb_site(eng, x, r, a.kind, a.shift, rng) for r in sites}
    zones = {r: eng.select([r], None, 10.0, x=truth) for r in sites}
    w = a.weight
    whole = None
    if a.whole:
        from dataclasses import replace
        t0 = time.perf_counter()
        out = mr.refine_model(replace(eng.model, xyz=x.copy()), v, ap, res, o, rotamers=True, adp=False, device=torch.device(a.whole_device),
                              log=lambda *q: None)
        whole = dict(x=np.asarray(out["model"].xyz, np.float64), seconds=round(time.perf_counter() - t0, 1), weight=out["summary"]["map_weight"])
        w = whole["weight"] if a.weight_from_whole else w
        print(f"whole model: {whole['seconds']} s, weight {whole['weight']}", flush=True)
    rows = []
    for r in sites:
        z = zones[r]
        st = dict(site=f"{eng.T.res_name[r]}{r}", kind=a.kind)
        st["start"] = site_numbers(eng, x, truth, regs[r], r, z)
        arms = [("zone", dict(rotamers=False)), ("zone+rot", dict(rotamers=True))]
        if a.anneal:
            arms += [(f"anneal{t:g}", dict(rotamers=True, anneal=True, t=t)) for t in a.temperature]
        for name, kw in arms:
            eng.x = x.copy()
            t0 = time.perf_counter()
            zz = eng.zone_of(np.union1d(eng.select([r], None, 10.0)["residues"], z["residues"]))   # the region moved, all of it
            if kw.get("anneal"):
                out = eng.anneal(z=zz, weight=w, rotamers=kw["rotamers"], steps=a.anneal_steps, temperature=kw["t"])
            else:
                out = eng.refine(z=zz, weight=w, rotamers=kw["rotamers"])
            eng.accept()
            y = eng.x.copy()
            st[name] = dict(site_numbers(eng, y, truth, regs[r], r, z), seconds=round(time.perf_counter() - t0, 2))
            eng.history.clear()
        if whole is not None:
            st["whole"] = site_numbers(eng, whole["x"], truth, regs[r], r, z)
        st["deposited"] = site_numbers(eng, truth, truth, regs[r], r, z)
        rows.append(st)
        print(json.dumps(st), flush=True)
    return dict(case=a.case, kind=a.kind, shift=a.shift, weight=w, whole_seconds=whole and whole["seconds"], rows=rows)


def _settle(eng, timeout=120.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        f = eng.live_frame(0)
        if f["phase"] in ("settled", "failed") and (f.get("numbers") is not None or f["phase"] == "failed"):
            return f, time.perf_counter() - t0
        time.sleep(0.02)
    return eng.live_frame(0), time.perf_counter() - t0


def _region_problems(chk, residues):
    out = {}
    for r in residues:
        for k in chk.now.get(int(r), {}):
            out[k] = out.get(k, 0) + 1
    return out


def live(a):
    from celeris import modeltools as mt
    m, v, ap, o, res = load(a)
    eng = mz.ZoneEngine(m, v, ap, o, res, a.weight, device=a.device, log=lambda *x: None)
    truth = eng.x.copy()
    sites = pick_sites(eng, a.sites, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    x = truth.copy()
    kind = "rotamer" if a.kind == "rotamer" else a.kind
    regs = {r: perturb_site(eng, x, r, kind, a.shift, rng) for r in sites}
    eng.x = x.copy()
    t0 = time.perf_counter()
    chk = mt.Checks(eng)
    print(f"checks {time.perf_counter() - t0:.2f} s: {chk.counts()}", flush=True)
    rows = []
    for r in sites:
        z = eng.select([r], None, 10.0, x=truth)
        resid = np.unique(eng.T.atom_res[regs[r]])
        st = dict(site=f"{eng.T.res_name[r]}{r}", kind=a.kind, start=dict(site_numbers(eng, x, truth, regs[r], r, z), problems=_region_problems(chk, resid)))
        arms = [("live", None)]
        if a.kind == "rotamer":
            arms.append(("autofit", "rotamer"))
        if a.kind == "flip":
            arms.append(("pepflip", "pepflip"))
        for name, tool in arms:
            eng.x = x.copy()
            chk.update(regs[r])
            if tool == "rotamer":
                zz, xs, _n = mt.rotamer_start(eng, r, "best")
                eng.live_start(z=zz, x_start=xs, what="rotamer")
            elif tool == "pepflip":
                zz, xs, _n = mt.pepflip_start(eng, r)
                eng.live_start(z=zz, x_start=xs, what="pepflip")
            else:
                zz = eng.zone_of(np.union1d(eng.select([r], None, 10.0)["residues"], z["residues"]))
                eng.live_start(z=zz, rotamers=True)
            f, dt = _settle(eng)
            x_before = eng.x.copy()
            acc = eng.accept()
            t_chk = time.perf_counter()
            up = chk.update(acc["atoms"])
            t_chk = time.perf_counter() - t_chk
            y = eng.x.copy()
            undo_ok = (eng.undo() or True) and bool(np.array_equal(eng.x, x_before))
            eng.redo()
            st[name] = dict(site_numbers(eng, y, truth, regs[r], r, z), problems=_region_problems(chk, resid), settle_s=round(dt, 2),
                            rounds=f["rounds"], rounds_per_s=f["rounds_per_s"], recheck_s=round(t_chk, 2), rechecked=len(up["residues"]),
                            undo_exact=undo_ok)
            eng.history.clear()
        st["deposited"] = dict(site_numbers(eng, truth, truth, regs[r], r, z))
        rows.append(st)
        print(json.dumps(st), flush=True)
    return dict(case=a.case, kind=a.kind, shift=a.shift, weight=a.weight, rows=rows)


def livespeed(a):
    m, v, ap, o, res = load(a)
    t0 = time.perf_counter()
    eng = mz.ZoneEngine(m, v, ap, o, res, a.weight, device=a.device, log=lambda *x: None)
    print(f"open {time.perf_counter() - t0:.2f} s on {a.device}", flush=True)
    rows = []
    for r in pick_sites(eng, 4):
        out = eng.live_start([r], None, 10.0)
        f, dt = _settle(eng)
        eng.reject()
        rows.append(dict(zone="10 A", atoms=out["moving_atoms"], rounds=f["rounds"], rounds_per_s=f["rounds_per_s"], evals_per_s=f["evals_per_s"], settle_s=round(dt, 2)))
        print(rows[-1], flush=True)
    from celeris import modeltools as mt
    r = pick_sites(eng, 1)[0]
    out = eng.live_start(z=eng.zone_of(mt.chain_residues(eng, r)))
    time.sleep(8.0)
    f = eng.live_frame(0)
    eng.reject()
    rows.append(dict(zone="chain", atoms=out["moving_atoms"], rounds=f["rounds"], rounds_per_s=f["rounds_per_s"], evals_per_s=f["evals_per_s"], phase=f["phase"]))
    print(rows[-1], flush=True)
    return dict(case=a.case, device=a.device, rows=rows)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("cmd", choices=["speed", "quality", "live", "livespeed"])
    ap_.add_argument("--data", required=True)
    ap_.add_argument("--case", default="bgalA")
    ap_.add_argument("--device", default="cpu")
    ap_.add_argument("--whole-device", default="cuda")
    ap_.add_argument("--weight", type=float, default=30.0)
    ap_.add_argument("--weight-from-whole", action="store_true")
    ap_.add_argument("--sites", type=int, default=6)
    ap_.add_argument("--seed", type=int, default=7)
    ap_.add_argument("--kind", default="shift", choices=["shift", "rotamer", "loop", "flip"])
    ap_.add_argument("--shift", type=float, default=1.2)
    ap_.add_argument("--whole", action="store_true")
    ap_.add_argument("--anneal", action="store_true")
    ap_.add_argument("--anneal-steps", type=int, default=300)
    ap_.add_argument("--temperature", type=float, nargs="+", default=[3.0], help="anneal kT (restraint units), one arm each")
    ap_.add_argument("--threads", type=int, default=4)
    ap_.add_argument("--out", default="")
    a = ap_.parse_args()
    torch.set_num_threads(a.threads)
    res = dict(speed=speed, quality=quality, live=live, livespeed=livespeed)[a.cmd](a)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
