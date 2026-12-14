# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Calibrate chainsupport.py (which chains of a placed model the map holds) and measure whether docking with chains the
map does not hold misplaces the rest (FitModel / modelfit.fit_model with and without them).

    python scripts/chain_support_eval.py --emd7770 MAP --cvm 6CVM.cif --partner COMPLEX.cif --out DIR [--res 1.9 4 6]

Cases (each at every --res):
  bgal_CD_erased   6CVM (D2 tetramer) in EMD-7770 with chains C and D's density replaced by low-passed solvent noise
                   (the solvent's mean and sd, measured > 8 A from the model): C, D should be suggested, A, B kept.
  bgal_extra       the deposited 6CVM plus the --partner model's chain B put 6 A outside chain A's surface, in solvent: the
                   extra chain (X) should be suggested, A - D kept.
  partner_partial  the --partner model (a large chain A + two small partner chains B, C) in a map made from chain A alone (model map, B 60, low-passed, solvent
                   noise at 0.15 x the density's sd): B, C should be suggested.
Docking (fit_model, global search, one copy): the whole model vs only the chains the map holds (= the suggestion's
complement), placement error = C-alpha rmsd of the kept chains from their true place (beta-gal: the smaller of the two
assignments of the dimer's chains, the 2-fold of AB maps A onto B).

EMD-7770 is binned to twice its pixel size (1.27 A, box 169): a --res finer than its Nyquist (2.55 A) is run at 2.55.
Measured on an RTX 5090 (~25 min with docking), DIR/chain_support_eval.json; the numbers are in
chainsupport.py's docstring and docs/guide-shared.md (Atomic models: fit into a map).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from celeris import chainsupport as cs  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris.maputil import read_mrc  # noqa: E402


def heavy(m):
    return mv.subset(m, ~np.isin(np.asarray(m.element).astype(str), ("H", "D")))


def polymer(m):
    return mv.subset(m, ~np.isin(np.asarray(m.resname).astype(str), ("HOH", "WAT", "DOD")) & ~np.asarray(m.het, bool))


def chains(m, keep):
    return mv.subset(m, np.isin(np.asarray(m.chain).astype(str), keep))


def lowpass_np(v, apix, res):
    from celeris.modelfit import lowpass
    return lowpass(torch.as_tensor(np.asarray(v, np.float32), device=mv._dev()), apix, res).cpu().numpy()


def solvent_noise(shape, apix, res, mean, sd, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn(shape, generator=g).numpy().astype(np.float32)
    w = lowpass_np(w, apix, res)
    return mean + w / w.std() * sd


def erase(v, apix, origin, gone, kept, res, seed=1):
    """v with the density of model `gone` (not near `kept`) replaced by solvent-like noise."""
    n = v.shape[0]
    allm = mv.Model(*[np.concatenate([getattr(gone, f), getattr(kept, f)]) for f in
                      ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")])
    far = mv.model_mask(allm, n, apix, origin, radius_a=8.0, soft_a=1.0).cpu().numpy() < 0.5
    mean, sd = float(v[far].mean()), float(v[far].std())
    wg = mv.model_mask(gone, n, apix, origin, radius_a=4.0, soft_a=3.0).cpu().numpy()
    wk = mv.model_mask(kept, n, apix, origin, radius_a=3.0, soft_a=2.0).cpu().numpy()
    w = np.clip(wg * (1 - wk), 0, 1)
    return v * (1 - w) + w * solvent_noise(v.shape, apix, res, mean, sd, seed)


def ca_xyz(m, ch):
    s = (np.asarray(m.name).astype(str) == "CA") & (np.asarray(m.chain).astype(str) == ch)
    return np.asarray(m.xyz, np.float64)[s]


def placement_error(placed, truth, kept, swaps=None):
    """C-alpha rmsd of the kept chains (placed has the input's atom order: copy 1 rows first)."""
    best = None
    for perm in (swaps or [dict((c, c) for c in kept)]):
        d2 = []
        for c in kept:
            a, b = ca_xyz(placed, c), ca_xyz(truth, perm[c])
            k = min(len(a), len(b))
            d2.append(((a[:k] - b[:k]) ** 2).sum(1))
        r = float(np.sqrt(np.concatenate(d2).mean()))
        best = r if best is None else min(best, r)
    return best


def dock(model, v, apix, origin, res, log):
    from celeris import modelfit as mf
    t0 = time.perf_counter()
    r = mf.fit_model(model, v, apix, res, origin, search="global", copies=1, log=lambda *a: None)
    placed = r["model"]
    # fit_model renames chains A, B, ... in input order: back to the input's names (copy 1 = the input's rows)
    names = list(dict.fromkeys(np.asarray(model.chain).astype(str).tolist()))
    pn = list(dict.fromkeys(np.asarray(placed.chain).astype(str).tolist()))
    mp = dict(zip(pn, names))
    placed = mv.subset(placed, np.arange(len(model)))
    placed.chain = np.array([mp.get(str(c), str(c)) for c in placed.chain])
    return placed, dict(cc=round(float(r["cc"]), 4), confidence=r.get("confidence"), seconds=round(time.perf_counter() - t0, 1))


def run_case(name, model, v, apix, origin, res, truth_keep, log, out, dock_it=True, truth=None, swaps=None):
    S = cs.measure(v, model, apix, origin, res)
    log(f"== {name} at {res} A\n{cs.text(S)}")
    row = dict(case=name, res_a=res, chains=S["chains"], suggest=S["suggest"], expected_drop=sorted(
        set(np.asarray(model.chain).astype(str)) - set(truth_keep)), contour=S["contour"], contour_source=S["contour_source"])
    row["suggestion_right"] = sorted(S["suggest"]) == row["expected_drop"]
    if dock_it:
        truth = truth if truth is not None else model
        p_all, i_all = dock(model, v, apix, origin, res, log)
        p_kept, i_kept = dock(chains(model, truth_keep), v, apix, origin, res, log)
        row["dock_all"] = dict(i_all, error_a=round(placement_error(chains(p_all, truth_keep), truth, truth_keep, swaps), 2))
        row["dock_kept"] = dict(i_kept, error_a=round(placement_error(p_kept, truth, truth_keep, swaps), 2))
        log(f"   dock with every chain: error {row['dock_all']['error_a']} A (cc {i_all['cc']}, {i_all['seconds']} s); "
            f"only {', '.join(truth_keep)}: {row['dock_kept']['error_a']} A (cc {i_kept['cc']}, {i_kept['seconds']} s)")
    out.append(row)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--emd7770", required=True)
    ap.add_argument("--cvm", required=True)
    ap.add_argument("--partner", required=True, help="mmCIF / PDB of a large chain A with two small partner chains B, C")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, nargs="+", default=[1.9, 4.0, 6.0])
    ap.add_argument("--no-dock", action="store_true")
    a = ap.parse_args(argv)
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    from celeris import voltools
    os.makedirs(a.out, exist_ok=True)
    out = []
    log = print
    # beta-gal: EMD-7770 at twice its pixel size (box 169) for speed; the deposited 6CVM in place
    v0, ap0 = read_mrc(a.emd7770)[:2]
    vt, apx = voltools.resample(v0, ap0, ap0 * 2)
    v0 = vt.cpu().numpy()
    o0 = (0.0, 0.0, 0.0)
    cvm = polymer(heavy(mv.read_model(a.cvm)))
    cpx = polymer(heavy(mv.read_model(a.partner)))
    ab, cd = chains(cvm, ["A", "B"]), chains(cvm, ["C", "D"])
    swaps = [dict(A="A", B="B"), dict(A="B", B="A")]
    # the extra chain: the partner model's B, its centre 6 A beyond chain A's surface point farthest from the tetramer's centre
    nb = chains(cpx, ["B"])
    cen = cvm.xyz.mean(0)
    xa = ca_xyz(cvm, "A")
    far = xa[np.argmax(np.linalg.norm(xa - cen, axis=1))]
    u = (far - cen) / np.linalg.norm(far - cen)
    rad = float(np.max(np.linalg.norm(nb.xyz - nb.xyz.mean(0), axis=1)))
    ext = mv.subset(nb, np.arange(len(nb)))
    ext.xyz = nb.xyz - nb.xyz.mean(0) + far + u * (rad * 0.6 + 6.0)
    ext.chain = np.full(len(ext), "X")
    with_x = mv.Model(*[np.concatenate([getattr(cvm, f), getattr(ext, f)]) for f in
                        ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")])
    for res in a.res:
        vr = lowpass_np(v0, apx, res) if res > 2 * apx + 0.05 else v0
        ve = erase(vr, apx, o0, cd, ab, max(res, 2 * apx))
        run_case("bgal_CD_erased", cvm, ve, apx, o0, max(res, 2 * apx), ["A", "B"], log, out, not a.no_dock, cvm, swaps)
        run_case("bgal_extra", with_x, vr, apx, o0, max(res, 2 * apx), ["A", "B", "C", "D"], log, out, False)
    # the partner model: a map of chain A alone, 1.3 A pixels
    apg = 1.3
    A = chains(cpx, ["A"])
    n = int(np.ptp(cpx.xyz, axis=0).max() / apg + 40) // 2 * 2
    og = tuple(cpx.xyz.mean(0) - (n // 2) * apg)
    Ab = mv.subset(A, np.arange(len(A)))
    Ab.b = np.full(len(Ab), 60.0)
    clean = mv.model_map(Ab, n, apg, og).cpu().numpy()
    inside = mv.model_mask(A, n, apg, og, radius_a=2.0, soft_a=1.0).cpu().numpy() > 0.5
    for res in [r for r in a.res if r >= 3.0] + ([3.5] if 3.5 not in a.res else []):
        vg = lowpass_np(clean, apg, res)
        vg = vg + solvent_noise(vg.shape, apg, res, 0.0, 0.15 * float(vg[inside].std()), seed=7)
        run_case("partner_partial", cpx, vg, apg, og, res, ["A"], log, out, not a.no_dock, cpx)
    with open(os.path.join(a.out, "chain_support_eval.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps([{k: r[k] for k in ("case", "res_a", "suggest", "expected_drop", "suggestion_right")} |
                      {k: r[k]["error_a"] for k in ("dock_all", "dock_kept") if k in r} for r in out], indent=0))


if __name__ == "__main__":
    main()
