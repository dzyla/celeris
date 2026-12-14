# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Flexible fit (modelflex.py, the Edit tab's "Flexible fit") against the plain live refinement on deposited models with
a part moved several A out of its density, scored against the deposited coordinates.

    python scripts/modelflex_eval.py helix  --data DATA [--case bgalA] [--shift 5] [--sites 4] [--device cpu|cuda]
    python scripts/modelflex_eval.py domain --data DATA [--case bgalA] [--deg 12] [--hinge 736] [--device cpu|cuda]

DATA holds scripts/modelrefine_vs_phenix.py's files (<pdb>.cif, emd_<id>.map). helix: `sites` helices of >= 10 residues
(modelrestr.secondary on the deposited model), each moved by `shift` A along a random direction across its axis, the
FLANK residues on either side by a linear ramp, then the region's geometry relaxed without the map (the start a model
could be: bonds and angles mended). The zone (scope residues) = helix + flanks. domain: every residue after `hinge`
(6CVM chain A: domain 5, a beta sandwich on a linker) turned by `deg` about the axis through CA(hinge) that makes the
fewest new contacts (scripts/modelmorph_eval.py's rule), the hinge's geometry relaxed; zone = residues after hinge - 6.
Arms from the same start, each run until settled (or `timeout` s) and accepted: live (modelzone.Live, the editor's
Refine), flex (modelflex.FlexFit, rigid "auto"), flex_norigid (no rigid search / rigid bodies), control (the flexible
fit of the deposited model itself: how far it moves a right model). Reported: RMSD of the zone's atoms (all heavy atoms) and
C-alphas to the deposited ones, the zone's Q / CC_mask / bond rmsd / Rama outliers, seconds, rounds.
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
from celeris import modelflex as mf  # noqa: E402
from celeris import modelrestr as mrs  # noqa: E402
from celeris import modelzone as mz  # noqa: E402

FLANK = 4


def load(a):
    m = mvp.deposited(a.data, a.case)
    _pdb, emd, res, *_ = mvp.ENTRIES[a.case]
    v, ap, o = mvp.load_map(a.data, emd)
    return m, v, ap, o, res


def rotation(u, deg):
    u = np.asarray(u, float) / np.linalg.norm(u)
    th = math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def relax(eng, x, residues, iters=150):
    """The region's geometry minimised without the map (from x), the rest fixed."""
    z = eng.zone_of(residues, x)
    s = eng.sub(z)
    xL = torch.as_tensor(x[s.L], device=eng.dev, dtype=torch.float32)
    y = x.copy()
    y[s.L] = mz._np(eng.minimise(s, xL, 0.0, iters)).astype(np.float64)
    return y


def helices(eng, n_min=10):
    ss = mrs.secondary(eng.x, eng.model)
    out, i = [], 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if ss[i] == 1 and j - i + 1 >= n_min and i - FLANK >= 0 and j + FLANK < eng.nres:
            out.append((i, j))
        i = j + 1
    return out


def move_helix(eng, x, h, shift, rng):
    i, j = h
    T = eng.T
    ca = np.asarray([T.res_atoms[r]["CA"] for r in range(i, j + 1)])
    axis = x[ca[-1]] - x[ca[0]]
    axis /= np.linalg.norm(axis)
    # across the axis, the direction (of 24 random ones) that runs the helix into the fewest atoms: a helix built
    # beside its density, not through its neighbours
    from scipy.spatial import cKDTree
    reg = np.flatnonzero(np.isin(T.atom_res, np.arange(i, j + 1)))
    tree = cKDTree(x[~np.isin(np.arange(len(x)), np.flatnonzero(np.isin(T.atom_res, np.arange(i - FLANK, j + FLANK + 1))))])
    best = None
    for _ in range(24):
        d = rng.normal(size=3)
        d -= axis * (d @ axis)
        d *= shift / np.linalg.norm(d)
        n = int(tree.query_ball_point(x[reg] + d, 3.0, return_length=True).sum())
        if best is None or n < best[0]:
            best = (n, d)
    d = best[1]
    y = x.copy()
    for r in range(i - FLANK, j + FLANK + 1):
        f = 1.0 if i <= r <= j else (1 - (i - r) / (FLANK + 1)) if r < i else (1 - (r - j) / (FLANK + 1))
        at = eng.residue_atoms(r)
        y[at] += f * d
    flanks = np.r_[np.arange(i - FLANK, i), np.arange(j + 1, j + FLANK + 1)]      # the helix itself stays a helix
    return relax(eng, y, flanks), np.arange(i - FLANK, j + FLANK + 1)


def free_axis(x, move, piv, deg, n=400):
    from scipy.spatial import cKDTree
    tree = cKDTree(x[~move])
    dom = x[move] - piv
    k = np.arange(n) + 0.5
    phi, zz = np.pi * (1 + 5 ** 0.5) * k, 1 - k / n
    axes = np.stack([np.sqrt(1 - zz ** 2) * np.cos(phi), np.sqrt(1 - zz ** 2) * np.sin(phi), zz], 1)
    start = int(tree.query_ball_point(dom + piv, 3.0, return_length=True).sum())
    best = None
    for ax in np.concatenate([axes, -axes]):
        cnt = sum(int(tree.query_ball_point(dom @ rotation(ax, d).T + piv, 3.0, return_length=True).sum()) - start for d in (deg / 3, 2 * deg / 3, deg))
        mv_ = float(np.sqrt(((dom @ rotation(ax, deg).T - dom) ** 2).sum(1).mean()))
        key = (max(cnt, 0), -mv_)
        if best is None or key < best[0]:
            best = (key, ax)
    return best[1]


def move_domain(eng, x, hinge, deg):
    from celeris.modelgeom import resnum_int
    num = resnum_int(eng.model.resseq)
    move = num > hinge
    piv = x[np.flatnonzero((eng.model.name.astype(str) == "CA") & (num == hinge))[0]]
    ax = free_axis(x, move, piv, deg)
    y = x.copy()
    y[move] = (x[move] - piv) @ rotation(ax, deg).T + piv
    rr = np.unique(eng.T.atom_res[(num > hinge - 6) & (num < hinge + 6)])
    y = relax(eng, y, rr)
    zone = np.unique(eng.T.atom_res[num > hinge - 6])
    return y, zone


def numbers(eng, x, truth, zone_res):
    at = np.flatnonzero(np.isin(eng.T.atom_res, zone_res))
    ca = at[eng.model.name.astype(str)[at] == "CA"]
    d = np.linalg.norm(x[at] - truth[at], axis=1)
    dc = np.linalg.norm(x[ca] - truth[ca], axis=1)
    old = eng.x
    eng.x = x
    z = eng.zone_of(zone_res, x)
    s = eng.sub(z)
    st = eng.stats(z, s, x[s.L])
    eng.x = old
    return dict(rmsd=round(float(np.sqrt((d ** 2).mean())), 3), ca_rmsd=round(float(np.sqrt((dc ** 2).mean())), 3),
                ca_max=round(float(dc.max()), 2), q=round(st["q"], 3), cc=round(st["cc"], 3), bond_rmsd=round(st["bond_rmsd"], 4),
                rama_out=st["rama_outliers"], clashes=st["clashes"], edge_bond_z=round(st["edge_bond_max_z"], 1))


def settle(eng, timeout):
    t0 = time.perf_counter()
    f = None
    while time.perf_counter() - t0 < timeout:
        f = eng.live_frame(0)
        if f["phase"] == "failed" or (f["phase"] == "settled" and f.get("numbers") is not None and (f.get("stage") or {}).get("what", "refine") == "refine"):
            break
        time.sleep(0.05)
    return f, time.perf_counter() - t0


def run_arms(a, eng, x, truth, zone_res, label):
    row = dict(site=label, residues=int(len(zone_res)), start=numbers(eng, x, truth, zone_res))
    arms = [("live", None), ("flex", "auto"), ("flex_norigid", False), ("control", "auto")]
    for name, rigid in arms:
        if name not in a.arms:
            continue
        if name == "flex_norigid" and len(zone_res) < mf.RIGID_MIN_RES:
            continue
        eng.x = (truth if name == "control" else x).copy()     # control: the flexible fit of the deposited model itself
        z = eng.zone_of(zone_res)
        t0 = time.perf_counter()
        if rigid is None:
            eng.live_start(z=z, weight=a.weight)
        else:
            mf.start(eng, z, a.weight, rigid=rigid)
        f, dt = settle(eng, a.timeout)
        rep = (f or {}).get("flex")
        eng.accept()
        row[name] = dict(numbers(eng, eng.x.copy(), truth, zone_res), seconds=round(dt, 1), rounds=(f or {}).get("rounds"),
                         phase=(f or {}).get("phase"))
        if rep:
            row[name]["stages"] = rep["stages"]
            row[name]["rigid"] = rep["rigid"]
            row[name]["search"] = rep.get("search")
            row[name]["pairs"] = rep["elastic_pairs"]
            row[name]["ss_hbonds"] = rep["ss_hbonds"]
        eng.history.clear()
        print(json.dumps({name: row[name]}), flush=True)
    if "control" in row:
        row["control"]["moved_from_deposited"] = row["control"]["rmsd"]
    row["setup_s"] = round(time.perf_counter() - t0, 1)
    return row


def helix(a):
    m, v, ap, o, res = load(a)
    eng = mz.ZoneEngine(m, v, ap, o, res, a.weight, device=a.device, log=lambda *x: None)
    truth = eng.x.copy()
    rng = np.random.default_rng(a.seed)
    hs = helices(eng)
    rng.shuffle(hs)
    rows = []
    for h in hs[:a.sites]:
        x, zone = move_helix(eng, truth, h, a.shift, rng)
        rows.append(run_arms(a, eng, x, truth, zone, f"helix {eng.T.res_name[h[0]]}{h[0]}-{h[1]}"))
    return dict(case=a.case, kind="helix", shift=a.shift, weight=a.weight, device=a.device, rows=rows)


def domain(a):
    m, v, ap, o, res = load(a)
    eng = mz.ZoneEngine(m, v, ap, o, res, a.weight, device=a.device, log=lambda *x: None)
    truth = eng.x.copy()
    rows = []
    for deg in a.deg:
        x, zone = move_domain(eng, truth, a.hinge, deg)
        rows.append(run_arms(a, eng, x, truth, zone, f"domain after {a.hinge} turned {deg:g} deg"))
    return dict(case=a.case, kind="domain", weight=a.weight, device=a.device, rows=rows)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("cmd", choices=["helix", "domain"])
    ap_.add_argument("--data", required=True)
    ap_.add_argument("--case", default="bgalA")
    ap_.add_argument("--device", default="cpu")
    ap_.add_argument("--weight", type=float, default=30.0)
    ap_.add_argument("--sites", type=int, default=4)
    ap_.add_argument("--seed", type=int, default=7)
    ap_.add_argument("--shift", type=float, default=5.0)
    ap_.add_argument("--deg", type=float, nargs="+", default=[12.0])
    ap_.add_argument("--hinge", type=int, default=736)
    ap_.add_argument("--arms", nargs="+", default=["live", "flex", "flex_norigid", "control"])
    ap_.add_argument("--timeout", type=float, default=180.0)
    ap_.add_argument("--threads", type=int, default=4)
    ap_.add_argument("--out", default="")
    a = ap_.parse_args()
    torch.set_num_threads(a.threads)
    res = dict(helix=helix, domain=domain)[a.cmd](a)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
