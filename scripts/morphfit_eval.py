# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineModel's morph stage (celeris/morphfit.py) against known displacements in deposited maps.

    python scripts/morphfit_eval.py hinge  --data DIR --out OUT [--deg 20] [--arms off on auto]
    python scripts/morphfit_eval.py chain  --data DIR --out OUT [--shift 10] [--deg 15] [--arms off on auto]
    python scripts/morphfit_eval.py fitted --data DIR --out OUT [--case 6cvm|6kfh] [--arms off auto on]

DATA holds 6cvm.cif / emd_7770.map (E. coli beta-galactosidase, 1.9 A) and 6kfh.cif / emd_9973.map (INX-6, 3.6 A); the
deposited model is the truth (waters and hydrogens left out).
hinge:  6CVM chain A's domain 5 (residues >= 737, a beta sandwich on a linker) turned `deg` about an axis through the
        C-alpha of residue 736 - the axis (of 800) whose turn makes the fewest new contacts - the other three chains
        as deposited.
chain:  6KFH chain A moved `shift` A away from the channel's axis and turned `deg` about its own centre (axis: the
        direction of the move x the channel axis), the other seven chains as deposited.
fitted: the deposited model as it is (a well-fitted model: the stage must not make it worse).
Each arm refines the start with RefineModel's refine_model (morph off / on / auto). Per arm: C-alpha rmsd to the
truth of the moved part and of the rest, per-residue C-alpha distances (median, share > 1 / 3 A), CC_mask and mean Q
(modelval.report at the map's resolution), the refinement's geometry (Rama / rotamer outliers, clash score of
restraints.validate), the morph record and the time. Writes OUT/<tier>.json and prints a table.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from celeris import modelgeom as mg  # noqa: E402
from celeris import modelrefine as mr  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris.importmap import _cube, _header  # noqa: E402

CASES = {"6cvm": (7770, 1.9), "6kfh": (9973, 3.6)}


def rotation(u, deg):
    u = np.asarray(u, float) / np.linalg.norm(u)
    th = math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def load(data, case):
    emd, res = CASES[case]
    v, ap, o = _header(f"{data}/emd_{emd}.map")
    v, o, _ = _cube(v, o, ap)
    m = mv.read_model(f"{data}/{case}.cif")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    r = mg.residues(m)
    m = mv.subset(m, (r["kind"] != "other")[r["atom_res"]] | ~np.isin(r["name"].astype(str), ("HOH", "WAT", "DOD"))[r["atom_res"]])
    return m, v, ap, o, res


def ca_table(m):
    r = mg.residues(m)
    at = mg._atoms(m, r, ("CA",))
    ok = at["CA"] >= 0
    keys = np.char.add(np.char.add(r["chain"].astype(str)[ok], ":"), r["num"].astype(str)[ok])
    return dict(zip(keys.tolist(), at["CA"][ok].tolist()))


def free_axis(xyz, move, piv, deg, n=400):
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz[~move])
    dom = xyz[move] - piv
    k = np.arange(n) + 0.5
    phi, z = np.pi * (1 + 5 ** 0.5) * k, 1 - k / n
    axes = np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], 1)
    start = int(tree.query_ball_point(dom + piv, 3.0, return_length=True).sum())
    best = None
    for a in np.concatenate([axes, -axes]):
        cnt = 0
        for d in (deg / 3, 2 * deg / 3, deg):
            cnt += int(tree.query_ball_point(dom @ rotation(a, d).T + piv, 3.0, return_length=True).sum()) - start
        mv_ = float(np.sqrt(((dom @ rotation(a, deg).T - dom) ** 2).sum(1).mean()))
        key = (max(cnt, 0), -mv_)
        if best is None or key < best[0]:
            best = (key, a)
    return best[1], best[0][0]


def start_hinge(m, deg):
    r = mg.residues(m)
    ch, num = r["chain"].astype(str), r["num"].astype(str)
    nn = np.array([int("".join(c for c in s if c.isdigit() or c == "-") or 0) for s in num])
    dom_res = (ch == "A") & (nn >= 737) & (r["kind"] != "other")
    move = dom_res[r["atom_res"]]
    nm = m.name.astype(str)
    i736 = np.flatnonzero((ch == "A") & (nn == 736))[0]
    s, e = r["start"][i736], r["end"][i736]
    piv = m.xyz[s + list(nm[s:e]).index("CA")]
    axis, new = free_axis(m.xyz, move, piv, deg)
    x = m.xyz.copy()
    x[move] = (m.xyz[move] - piv) @ rotation(axis, deg).T + piv
    st = mv.subset(m, np.arange(len(m)))
    st.xyz = x
    d = np.linalg.norm(x[move] - m.xyz[move], axis=1)
    info = dict(moved_atoms=int(move.sum()), moved_residues=int(dom_res.sum()), deg=deg, new_contacts=new,
                centroid_shift_a=round(float(np.linalg.norm(x[move].mean(0) - m.xyz[move].mean(0))), 2),
                rms_a=round(float(np.sqrt((d ** 2).mean())), 2), max_a=round(float(d.max()), 2))
    keys = set(np.char.add("A:", num[dom_res]).tolist())
    return st, keys, info


def start_chain(m, shift, deg, chain="A"):
    move = m.chain.astype(str) == chain
    c_all = m.xyz.mean(0)
    c = m.xyz[move].mean(0)
    ev = np.linalg.eigh(np.cov((m.xyz - c_all).T))[1]
    ax = ev[:, 2] if np.ptp((m.xyz - c_all) @ ev[:, 2]) > 0 else ev[:, 0]
    # the channel axis: the principal axis the chains' centres spread least across
    cents = np.array([m.xyz[m.chain.astype(str) == k].mean(0) for k in np.unique(m.chain.astype(str))])
    ev2 = np.linalg.eigh(np.cov((cents - cents.mean(0)).T))[1]
    ax = ev2[:, 0]
    out = (c - c_all) - ((c - c_all) @ ax) * ax
    out /= np.linalg.norm(out)
    rot_ax = np.cross(out, ax)
    x = m.xyz.copy()
    x[move] = (m.xyz[move] - c) @ rotation(rot_ax, deg).T + c + shift * out
    st = mv.subset(m, np.arange(len(m)))
    st.xyz = x
    d = np.linalg.norm(x[move] - m.xyz[move], axis=1)
    r = mg.residues(m)
    keys = set(np.char.add(chain + ":", r["num"].astype(str)[r["chain"].astype(str) == chain]).tolist())
    return st, keys, dict(moved_atoms=int(move.sum()), shift_a=shift, deg=deg, rms_a=round(float(np.sqrt((d ** 2).mean())), 2),
                          max_a=round(float(d.max()), 2))


def score(model, truth, moved_keys, v, ap, o, res):
    ct, cm = ca_table(truth), ca_table(model)
    common = [k for k in cm if k in ct]
    d = np.array([np.linalg.norm(model.xyz[cm[k]] - truth.xyz[ct[k]]) for k in common])
    inm = np.array([k in moved_keys for k in common])

    def rms(a):
        return round(float(np.sqrt((a ** 2).mean())), 3) if len(a) else None
    rep = mv.report(v, model, ap, o, res_a=res, q=True, geometry=True, log=lambda *a, **k: None)
    s = rep["summary"]
    return dict(ca_rmsd=rms(d), ca_rmsd_moved=rms(d[inm]), ca_rmsd_rest=rms(d[~inm]), ca_median=round(float(np.median(d)), 3),
                over_1a=round(float((d > 1).mean()), 4), over_3a=round(float((d > 3).mean()), 4),
                moved_over_3a=round(float((d[inm] > 3).mean()), 4) if inm.any() else None,
                cc_mask=s.get("cc_mask"), q_mean=s.get("q_mean"), rama_outliers_pct=s.get("rama_outliers_pct"),
                clash_score=s.get("clash_score"))


def morph_only(start, truth, keys, v, ap, o, res, arm, dev, domains="auto"):
    """The morph stage alone (after RefineModel's geometry-alone start): C-alpha rmsd to the truth, the time."""
    import torch
    from celeris import morphfit as mf
    from celeris import restraints as rs
    t0 = time.time()
    T = rs.build(start)
    energy = mr.Energy(T, dev)
    x = mr.lbfgs(energy, torch.as_tensor(T.x0, device=dev), None, 0.0, 50)
    y, rec = mf.morph_model(energy, x, v, ap, o, res, 0.0, domains, arm, T=T, log=lambda *a, **k: print(*a, flush=True))
    sec = time.time() - t0
    m = mv.subset(T.model, np.arange(T.n))
    m.xyz = y.cpu().numpy().astype(np.float64)
    ct, cm = ca_table(truth), ca_table(m)
    common = [k for k in cm if k in ct]
    d = np.array([np.linalg.norm(m.xyz[cm[k]] - truth.xyz[ct[k]]) for k in common])
    inm = np.array([k in keys for k in common], bool)
    g = rs.validate(energy.tt, y)
    rms = lambda a: round(float(np.sqrt((a ** 2).mean())), 3) if len(a) else None   # noqa: E731
    rec.pop("residue_shift", None)
    return dict(arm="morph:" + arm, ca_rmsd=rms(d), ca_rmsd_moved=rms(d[inm]), ca_rmsd_rest=rms(d[~inm]), ca_median=round(float(np.median(d)), 3),
                over_1a=round(float((d > 1).mean()), 4), over_3a=round(float((d > 3).mean()), 4), cc_mask=None, q_mean=None,
                rama_out_restr=round(g["rama_outliers_pct"], 2), rotamer_out=round(g["rotamer_outliers_pct"], 2), clash_restr=round(g["contact_score_riding"], 2),
                seconds=round(sec, 1), morph=rec)


def run_arm(start, truth, keys, v, ap, o, res, arm, dev, domains="auto"):
    t0 = time.time()
    r = mr.refine_model(start, v, ap, res, o, morph=arm, morph_domains=domains, device=dev, log=lambda *a, **k: print(*a, flush=True))
    sec = time.time() - t0
    out = score(r["model"], truth, keys, v, ap, o, res)
    fin = r["summary"]["final"]
    out.update(arm=arm, seconds=round(sec, 1), bond_rmsd=round(fin["bond_rmsd"], 4), angle_rmsd=round(fin["angle_rmsd"], 2),
               rama_out_restr=round(fin["rama_outliers_pct"], 2), rotamer_out=round(fin["rotamer_outliers_pct"], 2),
               clash_restr=round(fin["contact_score_riding"], 2), morph=r["summary"].get("morph"))
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("tier", choices=("hinge", "chain", "fitted"))
    ap_.add_argument("--data", required=True)
    ap_.add_argument("--out", required=True)
    ap_.add_argument("--case", default=None)
    ap_.add_argument("--deg", type=float, default=None)
    ap_.add_argument("--shift", type=float, default=10.0)
    ap_.add_argument("--arms", nargs="+", default=["off", "on", "auto"])
    ap_.add_argument("--domains", default="auto")
    ap_.add_argument("--quick", action="store_true", help="no report of the start model")
    a = ap_.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = mv._dev()
    case = a.case or {"hinge": "6cvm", "chain": "6kfh", "fitted": "6cvm"}[a.tier]
    truth, v, ap, o, res = load(a.data, case)
    if a.tier == "hinge":
        start, keys, info = start_hinge(truth, a.deg or 20.0)
    elif a.tier == "chain":
        start, keys, info = start_chain(truth, a.shift, a.deg or 15.0)
    else:
        start, keys, info = truth, set(), {}
    print(f"[{a.tier}] {case}: {info}", flush=True)
    rows = dict(tier=a.tier, case=case, start=dict(score(start, truth, keys, v, ap, o, res) if not a.quick else {}, **info), arms=[])
    print("start", {k: rows["start"].get(k) for k in ("ca_rmsd", "ca_rmsd_moved", "ca_rmsd_rest", "cc_mask", "q_mean")}, flush=True)
    for arm in a.arms:
        if arm.startswith("morph:"):
            r = morph_only(start, truth, keys, v, ap, o, res, arm.split(":", 1)[1], dev, a.domains)
        else:
            r = run_arm(start, truth, keys, v, ap, o, res, arm, dev, a.domains)
        rows["arms"].append(r)
        print(arm, {k: r[k] for k in ("ca_rmsd", "ca_rmsd_moved", "ca_rmsd_rest", "ca_median", "over_3a", "cc_mask", "q_mean",
                                      "rama_out_restr", "rotamer_out", "clash_restr", "seconds")}, flush=True)
        tag = f"{a.tier}_{case}" + (f"_{a.deg:g}" if a.deg else "")
        with open(os.path.join(a.out, tag + ".json"), "w") as f:
            json.dump(rows, f, indent=1, default=lambda z: z.tolist() if hasattr(z, "tolist") else str(z))
    print(f"{'arm':6s} {'CA all':>7s} {'moved':>7s} {'rest':>7s} {'>3A':>6s} {'CCmask':>7s} {'Q':>6s} {'Rama':>5s} {'rot':>5s} {'clash':>6s} {'s':>6s}")
    for r in ([dict(rows["start"], arm="start", rama_out_restr=None, rotamer_out=None, clash_restr=None, seconds=None)] if not a.quick else []) + rows["arms"]:
        f = lambda z, d=3: "-" if z is None else f"{z:.{d}f}"   # noqa: E731
        print(f"{r['arm']:6s} {f(r['ca_rmsd']):>7s} {f(r['ca_rmsd_moved']):>7s} {f(r['ca_rmsd_rest']):>7s} {f(r['over_3a']):>6s} "
              f"{f(r['cc_mask']):>7s} {f(r['q_mean']):>6s} {f(r['rama_out_restr'], 2):>5s} {f(r['rotamer_out'], 2):>5s} "
              f"{f(r['clash_restr'], 2):>6s} {f(r['seconds'], 1):>6s}")


if __name__ == "__main__":
    main()
