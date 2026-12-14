# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Does the fix the editor suggests first (fixqueue.fixes_for / web/modelgeom.js fixesFor, key s) remove the problem it is
suggested for? Problems are induced in a deposited model in its own map, each kind of problem is listed by the editor's
problems list (modeltools.Checks: the report's rules, modelgeom.residue_problems), and every candidate fix of the residue is
applied as the editor applies it (a live refinement run until it settles, then accepted), scored, and undone.

    python scripts/problem_fix_eval.py --data DATA --case bgalA [--sites 8] [--device cuda] [--out result.json]

DATA holds scripts/modelrefine_vs_phenix.py's files for the case (<pdb>.cif, emd_<id>.map). Perturbations, each at `sites`
residues more than 25 A apart, one perturbation kind per pass (all its sites in one model):
    flip     the peptide after the residue turned 180 degrees about CA(i) - CA(i+1) (CaBLAM, Ramachandran)
    twist    residue i+1 but its N turned 60 degrees about C(i) - N(i+1): omega ~120 (twisted peptide; its C - N(i+2)
             bond stretched)
    cbeta    the side chain from CB on moved 0.6 A across the CA - CB bond (C-beta deviation)
    chi      the side chain beyond CB turned 60 degrees about CA - CB (an eclipsed chi1: rotamer outlier)
    cis      the peptide after the residue made cis by the editor's cis <-> trans tool (cis peptide)
    bond     the residue's C moved 0.15 A along N(i+1) -> C (C-N bond outlier)
    angle    the residue's O moved 0.45 A across the C=O bond (CA-C-O / O-C-N angle outliers)
    shift    the side chain beyond CB moved 1.5 A (low Q, clashes)
    missing  the side chain's last two atoms taken out (an engine on that model: missing atoms)
Per problem (residue, kind) that the perturbation made (absent in the deposited model): each fix of the residue's list is
applied from the perturbed coordinates; fixed = that kind gone at that residue afterwards. Reported per kind: the share
fixed by the first suggestion and by each fix, and the share where the first suggestion made a new problem nearby.
`--extra rebuild,rebuild1` also tries the editor's Rebuild (first / second candidate) on every problem, listed or not.

    python scripts/problem_fix_eval.py --data DATA --loops 4,6,8 [--modes noise2,noise4,straight]
        [--arms refine,rebuild,rebuild1,rebuild2] [--sites 6] [--out loops.json]

Loops: at `sites` places a stretch of L residues is displaced (noiseX: a smooth sin-envelope displacement scaled to X A
C-alpha rms + 0.2 A per atom; straight: rebuilt with phi -120 / psi 130 from the first anchor), then each arm is run from
it: refine = the zone a-1..b+1 refined live with rotamers, rebuildK = Rebuild's candidate K then its live refinement.
Reported per (L, mode, arm): C-alpha rmsd of the stretch to the deposited model (median, within 1 A), problems within
the stretch +- 2 before and after, seconds.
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

import modelzone_eval as mze  # noqa: E402
from celeris import fixqueue as fq  # noqa: E402
from celeris import modeltools as mt  # noqa: E402
from celeris import modelgeom as mg  # noqa: E402
from celeris import modelrebuild as rb  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris import modelzone as mz  # noqa: E402

PERTURB = ("flip", "twist", "cbeta", "chi", "cis", "bond", "angle", "shift", "missing")
DIAMETER_A = 10.0                 # the editor's default sphere (radius 5 A)


def perturb(eng, x, r, kind):
    T = eng.T
    at, nx = T.res_atoms[r], T.res_atoms[r + 1]
    side = [k for a_, k in at.items() if a_ not in ("N", "CA", "C", "O", "CB")]
    if kind == "flip":
        idx = [at["C"], at["O"], nx["N"]]
        x[idx] = mze._rotate(x[idx], x[at["CA"]], x[nx["CA"]] - x[at["CA"]], math.pi)
    elif kind == "twist":              # CA(i+1) and its H-side turned 60 degrees about C - N: omega 120 (the rest follows the bonds)
        idx = [k for a_, k in nx.items() if a_ != "N"]
        x[idx] = mze._rotate(x[idx], x[at["C"]], x[nx["N"]] - x[at["C"]], math.radians(60))
    elif kind == "cbeta":
        u = x[at["CB"]] - x[at["CA"]]
        p = np.cross(u, x[at["N"]] - x[at["CA"]])
        p /= np.linalg.norm(p)
        x[[at["CB"]] + side] += 0.6 * p
    elif kind == "chi":
        x[side] = mze._rotate(x[side], x[at["CB"]], x[at["CB"]] - x[at["CA"]], math.radians(60))
    elif kind == "shift":
        rng = np.random.default_rng(r)
        d = rng.normal(size=3)
        x[side] += 1.5 * d / np.linalg.norm(d)
    elif kind == "bond":
        u = x[at["C"]] - x[nx["N"]]
        x[at["C"]] += 0.15 * u / np.linalg.norm(u)
    elif kind == "angle":
        u = x[at["O"]] - x[at["C"]]
        p = np.cross(u, x[at["CA"]] - x[at["C"]])
        p = np.cross(p, u)
        x[at["O"]] += 0.45 * p / np.linalg.norm(p)


def settle_accept(eng):
    f, dt = mze._settle(eng)
    if f["phase"] == "failed":
        eng.reject()
        return None, dt
    return eng.accept(), dt


def apply_fix(eng, r, op):
    """The editor's fix (modeledit.js fixNow) on residue r, run until it settles and accepted: the accept's answer."""
    if op in ("refine", "reg"):
        z = mz._zone_of(eng, dict(scope="sphere", residues=[r], diameter_a=DIAMETER_A))
        eng.live_start(z=z, weight=0.0 if op == "reg" else None, rotamers=op == "refine",
                       what="regularize" if op == "reg" else "refine")
    elif op == "fit":
        z, xs, note = mt.rotamer_start(eng, r, "best")
        eng.live_start(z=z, x_start=xs, what="rotamer", note=note)
    elif op in ("flip", "flipb"):
        z, xs, note = mt.pepflip_start(eng, r if op == "flip" else r - 1)
        eng.live_start(z=z, x_start=xs, what="pepflip", note=note)
    elif op == "rub":
        z, xs, note = mt.backrub_start(eng, r)
        eng.live_start(z=z, x_start=xs, what="backrub", note=note)
    elif op.startswith("rebuild"):     # rebuild / rebuild1, rebuild2 ...: that candidate of the residue +- 2
        k = int(op[7:] or 0)
        z, xs, note = rb.rebuild_start(eng, r, index=k)
        eng.live_start(z=z, x_start=xs, what="rebuild", note=note)
    elif op in ("cis", "fill"):        # (fill: the residue mutated to itself, modeledit.js actions().k)
        out = mz._build(None, None, eng, "cis_trans" if op == "cis" else "mutate",
                        dict(residue=r) if op == "cis" else dict(residue=r, to=str(eng.T.res_name[r])))
        if not out.get("live"):
            return out
    else:
        return None                    # (tug: by hand)
    return settle_accept(eng)[0]


def make_cis(eng, sites):
    """The cis perturbation: the editor's own cis <-> trans at each site, accepted (then the history cleared)."""
    for r in sites:
        try:
            out = mz._build(None, None, eng, "cis_trans", dict(residue=r))
            if out.get("live"):
                settle_accept(eng)
        except Exception as ex:        # noqa: BLE001
            print(f"cis at {r}: {ex}", flush=True)
    x = eng.x.copy()
    eng.history.clear()
    return x


def run(a):
    m, v, ap, o, res = mze.load(a)
    eng = mz.ZoneEngine(m, v, ap, o, res, a.weight, device=a.device, log=lambda *x: None)
    truth = eng.x.copy()
    sites = mze.pick_sites(eng, a.sites, seed=a.seed, apart=25.0)
    print(f"{len(sites)} sites: {[f'{eng.T.res_name[r]}{r}' for r in sites]}", flush=True)
    rows = []
    eng0 = eng
    for kind in a.kinds.split(","):
        eng = eng0
        eng.x = truth.copy()
        eng.history.clear()
        if kind == "missing":            # the side chains' last two atoms taken out: an engine on that model
            T = eng.T
            drop = [k for r in sites for k in sorted(v_ for a_, v_ in T.res_atoms[r].items()
                                                      if a_ not in ("N", "CA", "C", "O", "CB"))[-2:]]
            keep = np.setdiff1d(np.arange(len(truth)), drop)
            mm = mv.subset(eng.model, keep)
            mm.xyz = truth[keep].astype(eng.model.xyz.dtype)
            eng = mz.ZoneEngine(mm, v, ap, o, res, a.weight, device=a.device, log=lambda *x: None)
            x = eng.x.copy()
        elif kind == "cis":
            x = make_cis(eng, sites)
        else:
            x = truth.copy()
            for r in sites:
                perturb(eng, x, r, kind)
        eng.x = x.copy()
        ref = truth if eng is eng0 else x        # (the deposited coordinates, on this engine's atoms)
        chk = mt.Checks(eng)
        eng.checks = chk
        near = set()
        for r in sites:
            near |= {r + d for d in range(-3, 4)}
        todo = []
        for r in sorted(near):
            e = chk.entry(r)
            new = [i["kind"] for i in e["items"] if i["status"] == "new"           # (missing: the engine's own model lacks them)
                   or (kind == "missing" and r in sites and i["kind"] == "missing" and i["status"] == "open")]
            if new:
                todo.append((r, e, new))
        print(f"[{kind}] {len(todo)} residues with new problems: "
              f"{sorted(set(k for _r, _e, n in todo for k in n))}", flush=True)
        for r, e, new in todo:
            fx = fq.fixes_for(e["items"])
            ops = [f["op"] for f in fx if f["op"] != "tug"][:a.ops]
            if "refine" not in ops:
                ops.append("refine")
            for op in (a.extra.split(",") if a.extra else []):
                if op not in ops:
                    ops.append(op)
            row = dict(perturb=kind, r=int(r), residue=f"{eng.T.res_name[r]}{e['key']}", kinds=new,
                       items=[i["text"] for i in e["items"] if i["status"] == "new"], first=fx[0]["op"] if fx else None, ops={})
            for op in ops:
                t0 = time.perf_counter()
                try:
                    acc = apply_fix(eng, r, op)
                except Exception as ex:   # noqa: BLE001
                    row["ops"][op] = dict(error=f"{type(ex).__name__}: {ex}")
                    if eng.live is not None:
                        eng.reject()
                    continue
                if acc is None:
                    row["ops"][op] = dict(error="did not settle")
                    continue
                chk.update(acc["atoms"])
                after = chk.entry(r)
                now = {i["kind"] for i in after["items"] if i["status"] in ("open", "new")}
                made = sorted({(int(rr), i["kind"]) for rr in range(r - 3, r + 4) if 0 <= rr < eng.nres
                               for i in chk.entry(rr)["items"] if i["status"] == "new"
                               and not (rr == r and i["kind"] in new)
                               and not any(rr == r0 and i["kind"] in n0 for r0, _e0, n0 in todo)})
                ca = eng.T.res_atoms[r]["CA"]
                row["ops"][op] = dict(fixed=[k for k in new if k not in now], left=[k for k in new if k in now],
                                      made=[f"{rr}:{k}" for rr, k in made], seconds=round(time.perf_counter() - t0, 1),
                                      ca_to_truth=round(float(np.linalg.norm(eng.x[ca] - ref[ca])), 2))
                eng.undo()
                eng.history.clear()
                if not np.array_equal(eng.x, x):
                    eng.x = x.copy()
                chk.update(acc["atoms"])          # (back to the perturbed model's problems)
            print(json.dumps(row), flush=True)
            rows.append(row)
    return dict(case=a.case, sites=[int(r) for r in sites], rows=rows, summary=summarise(rows))


def _problems(chk, rr) -> int:
    """Problems (minor kinds left out) of residues rr now."""
    return sum(1 for r in rr for k in chk.now.get(int(r), {}) if k not in mg.MINOR_KINDS)


def perturb_loop(eng, x, a, b, mode, rng):
    """Stretch a .. b perturbed with its anchors a - 1, b + 1 in place: "noiseX" = every atom of residue i moved by a
    smooth random displacement (two random directions under sin envelopes, zero at the anchors) scaled to X A C-alpha rms,
    + 0.2 A per atom; "straight" = the stretch rebuilt extended (phi -120, psi 130) from the first anchor, side chains
    carried on their frames (its end left where it falls: the gap to the second anchor is the input's problem)."""
    T = eng.T
    rr = list(range(a, b + 1))
    cas = [T.res_atoms[i]["CA"] for i in rr]
    if mode == "straight":
        ch = rb._Chain(eng, x.astype(np.float64), a, b)
        t = np.r_[130.0, np.tile([-120.0, 130.0], ch.n)][None]
        xs = rb._full_atoms(eng, x.astype(np.float64), ch, ch.build(t)[0])
        x[:] = xs
        return
    amp = float(mode[5:])
    n = len(rr)
    s = np.arange(1, n + 1) / (n + 1)
    d1, d2 = rng.normal(size=3), rng.normal(size=3)
    disp = np.sin(np.pi * s)[:, None] * d1 + np.sin(2 * np.pi * s)[:, None] * d2
    disp *= amp / np.sqrt((disp ** 2).sum(1).mean())
    for k, i in enumerate(rr):
        at = list(T.res_atoms[i].values())
        x[at] += disp[k] + rng.normal(0, 0.2, (len(at), 3))
    _ = cas


def loops(a):
    """Rebuild vs refine on loops of each length, perturbed or straight: C-alpha rmsd of the stretch to the deposited,
    problems (stretch +- 2) before / after, seconds."""
    m, v, ap, o, res = mze.load(a)
    eng = mz.ZoneEngine(m, v, ap, o, res, a.weight, device=a.device, log=lambda *x: None)
    truth = eng.x.copy()
    sites = mze.pick_sites(eng, a.sites, seed=a.seed, apart=30.0)
    rng = np.random.default_rng(a.seed)
    T = eng.T
    rows = []
    for L in [int(s) for s in a.loops.split(",")]:
        for mode in a.modes.split(","):
            x = truth.copy()
            spans = []
            for r in sites:
                st = r - L // 2
                try:
                    lo, hi = rb.stretch(eng, residues=[st, st + L - 1])
                except ValueError:
                    continue
                if hi - lo + 1 != L:
                    continue
                perturb_loop(eng, x, lo, hi, mode, rng)
                spans.append((lo, hi))
            eng.x = x.copy()
            eng.history.clear()
            chk = mt.Checks(eng)
            eng.checks = chk
            for lo, hi in spans:
                cas = [T.res_atoms[i]["CA"] for i in range(lo, hi + 1)]
                win = range(lo - 2, hi + 3)
                rmsd = lambda: float(np.sqrt(((eng.x[cas] - truth[cas]) ** 2).sum(1).mean()))   # noqa: E731
                row = dict(L=L, mode=mode, stretch=[lo, hi], residues=f"{T.res_name[lo]}{lo}-{T.res_name[hi]}{hi}",
                           before=dict(ca_rmsd=round(rmsd(), 2), problems=_problems(chk, win)), arms={})
                for arm in a.arms.split(","):
                    t0 = time.perf_counter()
                    try:
                        if arm == "refine":
                            z = eng.zone_of(list(range(lo - 1, hi + 2)))
                            eng.live_start(z=z, rotamers=True, what="refine")
                        else:
                            k = int(arm[7:] or 0)
                            z, xs, note = rb.rebuild_start(eng, residues=[lo, hi], index=k)
                            eng.live_start(z=z, x_start=xs, what="rebuild", note=note)
                        acc, _dt = settle_accept(eng)
                    except Exception as ex:   # noqa: BLE001
                        row["arms"][arm] = dict(error=f"{type(ex).__name__}: {ex}")
                        if eng.live is not None:
                            eng.reject()
                        continue
                    if acc is None:
                        row["arms"][arm] = dict(error="did not settle")
                        continue
                    chk.update(acc["atoms"])
                    row["arms"][arm] = dict(ca_rmsd=round(rmsd(), 2), problems=_problems(chk, win),
                                            seconds=round(time.perf_counter() - t0, 2))
                    if arm.startswith("rebuild"):
                        row["arms"][arm]["note"] = {k_: note[k_] for k_ in ("candidate", "candidates", "closed", "score", "seconds")}
                    eng.undo()
                    eng.history.clear()
                    if not np.array_equal(eng.x, x):
                        eng.x = x.copy()
                    chk.update(acc["atoms"])
                print(json.dumps(row), flush=True)
                rows.append(row)
    summ = {}
    for row in rows:
        s = summ.setdefault(f"{row['L']} {row['mode']}", dict(n=0, before=[], arms={}))
        s["n"] += 1
        s["before"].append((row["before"]["ca_rmsd"], row["before"]["problems"]))
        for arm, d in row["arms"].items():
            if "ca_rmsd" in d:
                s["arms"].setdefault(arm, []).append((d["ca_rmsd"], d["problems"], d["seconds"]))
    for s in summ.values():
        b_ = np.asarray(s.pop("before"), float)
        s["before"] = dict(ca_rmsd=round(float(np.median(b_[:, 0])), 2), problems=round(float(b_[:, 1].mean()), 1))
        for arm, v_ in list(s["arms"].items()):
            v_ = np.asarray(v_, float)
            s["arms"][arm] = dict(n=len(v_), ca_rmsd=round(float(np.median(v_[:, 0])), 2),
                                  within_1a=int((v_[:, 0] <= 1.0).sum()), problems=round(float(v_[:, 1].mean()), 1),
                                  seconds=round(float(np.median(v_[:, 2])), 1))
    return dict(case=a.case, sites=[int(r) for r in sites], rows=rows, summary=summ)


def summarise(rows):
    """Per kind: problems, share fixed by the first suggestion, by each op tried, first suggestion making a new problem."""
    out = {}
    for row in rows:
        for k in row["kinds"]:
            s = out.setdefault(k, dict(n=0, first=0, first_made=0, ops={}))
            s["n"] += 1
            for op, d in row["ops"].items():
                o_ = s["ops"].setdefault(op, [0, 0])
                o_[1] += 1
                if k in d.get("fixed", []):
                    o_[0] += 1
            d = row["ops"].get(row["first"], {})
            s["first"] += int(k in d.get("fixed", []))
            s["first_made"] += int(bool(d.get("made")))
    for s in out.values():
        s["first_share"] = round(s["first"] / s["n"], 3) if s["n"] else None
        s["ops"] = {op: f"{a}/{b}" for op, (a, b) in s["ops"].items()}
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--data", required=True)
    ap_.add_argument("--case", default="bgalA")
    ap_.add_argument("--sites", type=int, default=8)
    ap_.add_argument("--seed", type=int, default=7)
    ap_.add_argument("--kinds", default=",".join(PERTURB))
    ap_.add_argument("--ops", type=int, default=3, help="fixes tried per residue: the first n of its list (and refine)")
    ap_.add_argument("--extra", default="", help="ops tried on every problem beside its list's, e.g. rebuild,rebuild1")
    ap_.add_argument("--loops", default="", help="loop lengths (e.g. 4,6,8): the rebuild experiment instead of the fixes")
    ap_.add_argument("--modes", default="noise2,noise4,straight")
    ap_.add_argument("--arms", default="refine,rebuild,rebuild1,rebuild2")
    ap_.add_argument("--weight", type=float, default=10.0)
    ap_.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap_.add_argument("--out", default="")
    a = ap_.parse_args()
    a.device = torch.device(a.device)
    out = loops(a) if a.loops else run(a)
    print(json.dumps(out["summary"], indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
