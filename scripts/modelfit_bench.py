# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Benchmark of FitModel (modelfit.fit_model) on realistic cases with a known answer: a probe cut from a deposited model
(one chain, a domain, a trimmed / poly-Ala / noisy "predicted" model) is put at random poses and fitted into the
deposited map (optionally low-passed); the error is the C-alpha RMSD to the nearest deposited copy of the probe
(residues matched by chain-independent number), so a monomer placed on any subunit of an oligomer counts.

    python scripts/modelfit_bench.py --map emd_7770.mrc --model 6cvm.cif --probe-chains A --res 1.9 \
        --lowpass 0,8,12 --seeds 4 [--sym D2] [--residues 334-627] [--trim 0.15 --polyala --noise 0.5] \
        [--copies auto] [--chimerax 30] --out dir

--model: the deposited model in the map's frame. --probe-chains: the probe's chains (default the first). --residues:
a range of residue numbers (a domain). --trim: that fraction of residues removed in segments of 4-12 (loops of a
predicted model); --polyala: side chains cut to C-beta; --noise: Gaussian C-alpha-level noise (A, every atom moved
with its residue). --lowpass: the map low-passed to each resolution (0: as it is; the fit then uses --res).
--copies: fit that many copies (an int or auto) and score every copy against the deposited chains (Hungarian).
--chimerax N: ChimeraX fitmap global search (N random placements, cam metric) from the same starts and its error;
also fitmap refinement from our result. Writes <out>/bench.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from celeris import modelfit as mf  # noqa: E402
from celeris import modelval as mv  # noqa: E402


def _read_map(p):
    from celeris.importmap import _cube, _header
    v, ap, o = _header(p)
    v, o, _ = _cube(v, o, ap)
    return np.asarray(v, np.float32), ap, np.asarray(o, float)


def _resint(m):
    from celeris.modelgeom import resnum_int
    return resnum_int(m.resseq)


def probe_model(model, chains="", residues="", trim=0.0, polyala=False, noise=0.0, seed=0):
    rng = np.random.default_rng(1000 + seed)
    ch = chains or str(np.asarray(model.chain).astype(str)[~model.het][0])
    m = mv.select_chains(model, ch)
    m = mv.subset(m, ~np.asarray(m.het, bool))
    rn = _resint(m)
    if residues:
        keep = np.zeros(len(m), bool)
        for part in residues.split(","):
            a, b = (int(x) for x in part.split("-"))
            keep |= (rn >= a) & (rn <= b)
        m, rn = mv.subset(m, keep), rn[keep]
    if trim > 0:
        res = np.unique(rn)
        drop = set()
        while len(drop) < trim * len(res):
            i = int(rng.integers(0, len(res)))
            L = int(rng.integers(4, 13))
            drop.update(res[i:i + L].tolist())
        keep = ~np.isin(rn, list(drop))
        m, rn = mv.subset(m, keep), rn[keep]
    if polyala:
        keep = np.isin(np.asarray(m.name).astype(str), ("N", "CA", "C", "O", "CB"))
        m, rn = mv.subset(m, keep), rn[keep]
    if noise > 0:
        u, inv = np.unique(rn, return_inverse=True)
        d = rng.normal(scale=noise, size=(len(u), 3))
        from dataclasses import replace
        m = replace(m, xyz=m.xyz + d[inv])
    return m


def copies_of(model, probe):
    """The deposited chains with the probe's residues: {chain: C-alpha xyz (rows matching the probe's C-alphas)}."""
    ca_p = np.asarray(probe.name).astype(str) == "CA"
    rp = _resint(probe)[ca_p]
    out = {}
    for c in dict.fromkeys(np.asarray(model.chain).astype(str)):
        s = (np.asarray(model.chain).astype(str) == c) & (np.asarray(model.name).astype(str) == "CA") & ~model.het
        rm = _resint(model)[s]
        idx = {int(r): i for i, r in enumerate(rm)}
        if sum(int(r) in idx for r in rp) < 0.9 * len(rp):
            continue
        xyz = np.full((len(rp), 3), np.nan)
        for k, r in enumerate(rp):
            if int(r) in idx:
                xyz[k] = model.xyz[s][idx[int(r)]]
        out[c] = xyz
    return out


def rmsd_to(xyz_ca, ref):
    ok = np.isfinite(ref).all(1)
    return float(np.sqrt(((xyz_ca[ok] - ref[ok]) ** 2).sum(1).mean()))


def nearest(xyz_ca, copies):
    best = min(((rmsd_to(xyz_ca, v), c) for c, v in copies.items()), default=(np.inf, ""))
    return best


def chimerax_search(out, map_path, start_path, res, n, ours_path=None, level=None):
    """fitmap search from start (moved to its best fit), saved; and fitmap refinement of ours. Returns paths, seconds."""
    cx = os.path.join(out, "cx.cxc")
    res_cx = os.path.join(out, "cx_fit.pdb")
    ref_cx = os.path.join(out, "cx_refined.pdb")
    lines = [f"open {map_path} format mrc"] + ([f"volume #1 level {level:.6g}"] if level is not None else []) + \
        [f"open {start_path}"]
    if ours_path:
        lines += [f"open {ours_path}",
                  f"fitmap #3 inMap #1 resolution {res} metric cam envelope true moveWholeMolecules true",
                  f"save {ref_cx} models #3 relModel #1"]
    lines += [f"time fitmap #2 inMap #1 resolution {res} metric cam search {n} placement sr", f"save {res_cx} models #2 relModel #1"]
    with open(cx, "w") as f:
        f.write("\n".join(lines) + "\n")
    t0 = time.time()
    p = subprocess.run(["chimerax", "--nogui", "--offscreen", "--exit", "--script", cx], capture_output=True, text=True,
                       timeout=7200)
    log = p.stdout + p.stderr
    with open(os.path.join(out, "chimerax.log"), "a") as f:
        f.write(log)
    t = re.findall(r"command time ([\d.]+) seconds", log)
    g = re.findall(r"Found (\d+) unique fits", log)
    return dict(fit=res_cx if os.path.exists(res_cx) else None, refined=ref_cx if ours_path and os.path.exists(ref_cx) else None,
                seconds=float(t[-1]) if t else round(time.time() - t0, 1), unique=int(g[-1]) if g else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--res", type=float, required=True)
    ap.add_argument("--probe-chains", default="")
    ap.add_argument("--residues", default="")
    ap.add_argument("--trim", type=float, default=0.0)
    ap.add_argument("--polyala", action="store_true")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--lowpass", default="0")
    ap.add_argument("--map-noise", type=float, default=0.0, help="Gaussian noise added after low-pass (x the map's std)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--flip", action="store_true", help="the map has the mirrored hand (the truth is in the flipped map)")
    ap.add_argument("--no-hand", action="store_true")
    ap.add_argument("--copies", default="")
    ap.add_argument("--full-rotations", action="store_true", help="with --sym: search every rotation, not one asymmetric unit")
    ap.add_argument("--search-res", type=float, default=0.0, help="search resolution; negative: x the map's resolution")
    ap.add_argument("--chimerax", type=int, default=0)
    ap.add_argument("--cx-only", action="store_true", help="ChimeraX's search only (no fit of ours: no GPU needed)")
    ap.add_argument("--truth-cc", action="store_true", help="also the score of the probe refined from its deposited place")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    os.makedirs(a.out, exist_ok=True)
    model = mv.read_model(a.model)
    vol0, apix, origin = _read_map(a.map)
    rows = []
    for lp in [float(x) for x in a.lowpass.split(",")]:
        vol, res = vol0, a.res
        if lp > 0:
            res = lp
            v = mf.lowpass(torch.as_tensor(vol0, device=mf._dev()), apix, lp)
            if a.map_noise > 0:
                g = torch.Generator(device=v.device).manual_seed(5)
                v = v + a.map_noise * v.std() * torch.randn(v.shape, generator=g, device=v.device)
            vol = v.cpu().numpy()
        map_path = a.map
        if a.chimerax and (lp > 0 or a.flip):
            from celeris.voltools import flip_hand
            map_path = os.path.join(a.out, f"map_lp{lp:g}.mrc")
            vv = mf._np(flip_hand(torch.as_tensor(vol))) if a.flip else vol
            mf._write_with_origin(map_path, vv, apix, origin)
        # ChimeraX keeps placements with >= 10 % of their points inside the contour: the level that encloses the
        # deposited model's volume (18 A^3 per heavy atom), not its automatic one (that kept 1 of 40 for beta-gal)
        n_heavy = int((~np.isin(np.asarray(model.element).astype(str), ("H", "D"))).sum())
        nv = max(1, int(n_heavy * 18.0 / apix ** 3))
        level = float(np.partition(vol.ravel(), -nv)[-nv])
        for seed in range(a.seeds):
            probe = probe_model(model, a.probe_chains, a.residues, a.trim, a.polyala, a.noise, seed)
            copies = copies_of(model, probe)
            rng = np.random.default_rng(seed + 17)
            R0 = mf.quat_to_matrix(torch.as_tensor(rng.normal(size=4)[None])).numpy()[0]
            start = mv.moved(probe, R0, rng.uniform(-80, 80, 3) - R0 @ probe.xyz.mean(0))
            ca = np.asarray(start.name).astype(str) == "CA"
            row = dict(label=a.label, lowpass=lp, res=res, seed=seed, atoms=int(len(probe)))
            first = None
            if not a.cx_only:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.time()
                kw = {}
                if a.search_res:
                    kw["search_res_a"] = a.search_res if a.search_res > 0 else -a.search_res * res
                if a.copies:
                    kw["copies"] = a.copies if a.copies == "auto" else int(a.copies)
                if a.full_rotations:
                    kw["asym_search"] = False
                r = mf.fit_model(start, vol, apix, res, origin, sym=a.sym, check_hand=not a.no_hand,
                                 log=lambda *x: None, **kw)
                dt = time.time() - t0
                first = r["copies"][0]["model"] if r.get("copies") else r["model"]
                err, ch = nearest(first.xyz[ca], copies)
                row.update(seconds=round(dt, 1),
                           rmsd_ca=round(err, 2), chain=ch, cc=round(r["cc"], 4), flipped=bool(r["hand_flipped"]),
                           confidence=r["confidence"].get("level"), sep=r["confidence"].get("separation_sigma"),
                           z=r["confidence"].get("z_best"))
                # every distinct placement the fit listed: its error (the truth: a copy within 3 A)
                cen = origin + (vol.shape[0] // 2) * apix
                heavy = ~np.isin(np.asarray(start.element).astype(str), ("H", "D"))
                c0 = start.xyz[heavy].mean(0)
                sl = []
                for s_ in r["solutions"]:
                    pos = (start.xyz[ca] - c0) @ np.asarray(s_["R"]).T + np.asarray(s_["T"]) + cen
                    e, _ = nearest(pos, copies)
                    sl.append([round(s_["cc_search"], 3), s_.get("z"), round(e, 1), s_.get("status"), s_.get("copy")])
                row["solutions"] = sl
                if r.get("null"):
                    row["null"] = [round(r["null"]["median"], 4), round(r["null"]["sigma"], 4)]
                if a.truth_cc and seed == 0:
                    rt = mf.fit_model(probe, vol, apix, res, origin, search="local", check_hand=False, log=lambda *x: None)
                    row["cc_truth"] = round(rt["cc"], 4)
                if "copies" in r:
                    # every placed copy vs the deposited chains (each deposited chain used once)
                    from scipy.optimize import linear_sum_assignment
                    cps = r["copies"]
                    names = list(copies)
                    D = np.array([[rmsd_to(np.asarray(c["model"].xyz)[np.asarray(c["model"].name).astype(str) == "CA"], copies[n])
                                   for n in names] for c in cps]) if cps else np.zeros((0, len(names)))
                    if len(cps):
                        ri, ci = linear_sum_assignment(D)
                        row["copies"] = [dict(rmsd_ca=round(float(D[i, j]), 2), chain=names[j], cc=round(cps[i]["cc"], 3),
                                              z=cps[i].get("z"), src=cps[i].get("source"), overlap=cps[i].get("overlap"))
                                         for i, j in zip(ri, ci)]
                        row["copies_within_3a"] = int(sum(D[i, j] < 3.0 for i, j in zip(ri, ci)))
                    row["n_copies"] = len(cps)
                    row["n_auto"] = r.get("copies_auto")
            if a.chimerax:
                sp = os.path.join(a.out, f"start_lp{lp:g}_s{seed}.pdb")
                op = os.path.join(a.out, f"ours_lp{lp:g}_s{seed}.pdb")
                mv.write_pdb(sp, start)
                if first is not None:
                    mv.write_pdb(op, first)
                cx = chimerax_search(a.out, map_path, sp, res, a.chimerax, op if first is not None else None, level=level)
                if cx["fit"]:
                    cm = mv.read_model(cx["fit"])
                    e2, c2 = nearest(cm.xyz[np.asarray(cm.name).astype(str) == "CA"], copies)
                    row.update(cx_rmsd_ca=round(e2, 2), cx_chain=c2, cx_seconds=cx["seconds"], cx_unique=cx["unique"])
                if cx["refined"]:
                    cm = mv.read_model(cx["refined"])
                    caf = cm.xyz[np.asarray(cm.name).astype(str) == "CA"]
                    row["cx_refine_moved_a"] = round(float(np.sqrt(((caf - first.xyz[ca]) ** 2).sum(1).mean())), 3)
                    row["cx_refined_rmsd_ca"] = round(nearest(caf, copies)[0], 2)
            rows.append(row)
            print(json.dumps(row), flush=True)
            with open(os.path.join(a.out, "bench.json"), "w") as f:
                json.dump(rows, f, indent=1)
    key = "cx_rmsd_ca" if a.cx_only else "rmsd_ca"
    ok = [r for r in rows if r.get(key, 99) < 3.0]
    print(f"\n{a.label}: {len(ok)} / {len(rows)} placed within 3 A (C-alpha RMSD to the nearest copy); median time "
          f"{np.median([r.get('cx_seconds' if a.cx_only else 'seconds', 0) for r in rows]):.1f} s")


if __name__ == "__main__":
    main()
