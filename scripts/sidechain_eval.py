# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Calibration of the side-chain builder (sidechains.py; RefineModel build_side_chains): deposited models with half maps,
side chains stripped to CB, built again, scored against the deposited side chains.

    python scripts/sidechain_eval.py run   --data DATA --out OUT CASE ...   # GPU: OUT/<case>.json (every candidate's features)
    python scripts/sidechain_eval.py sweep --out OUT                        # the acceptance rule's thresholds over all cases
    python scripts/sidechain_eval.py table --out OUT [--q -0.25 --ratio 0.45 --z 1.5]   # per case at one rule (markdown)

DATA holds <pdb>.cif (or .cif.gz) and emd_<id>_half_map_{1,2}.map. A case is <entry>_<resolution> ("native": the map as
deposited). Below the native resolution both half maps are made worse the way a lower-resolution data set is
(`degrade`): blurred by B = 10 d^2 (A^2) and given independent white noise of the variance that brings their FSC to 0.143
at d (both halves the same variance; the crossing reached is recorded). The full map is the half maps' mean.

Per case: the deposited model (heavy atoms, protein, the first conformer); the strip chains' residues with a side chain
past CB are cut to CB (the other chains stay whole), every other deposited residue as it is; build_side_chains against
half map 1, tested on half map 2. Scored per stripped residue: built or not; chi1 within 40 degrees of the deposited one
("right"); side-chain RMSD (atoms past CB, symmetric atoms swapped: PHE / TYR rings, ASP / GLU carboxylates, ARG NH1 / NH2,
ASN / GLN / HIS last chi turned 180); "weak" when the deposited side chain's own density in the full map at that
resolution is low (z under WEAK_Z or under WEAK_RATIO of its backbone: the same measures as the test, on the deposited
coordinates and the full map). Deposited stubs (residues the authors left truncated) are candidates too: no truth, the
count built is reported (they should mostly stay truncated).

  precision = right built / built        recall = right built / stripped        false on weak = built / weak stripped
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celeris import gpu  # noqa: E402
from celeris import modelgeom as mg  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris import sidechains as sc  # noqa: E402
from celeris.importmap import _cube, _header  # noqa: E402
from celeris.restraints import CHI  # noqa: E402

# entry: (pdb file stem, EMDB id, native resolution (A), chains stripped ("" = all), assembly file or "")
ENTRIES = {
    "bgal": ("6cvm", 7770, 1.9, "A", ""),
    "apo": ("7a4m-assembly1", 11638, 1.22, "A,A-2,A-3,A-4", ""),
    "slc": ("8s4u", 19716, 3.09, "", ""),
    "tmem": ("8tpq", 41481, 3.35, "", ""),
    "crl4": ("9uuq", 64515, 3.41, "", ""),
    "tap": ("9n65", 49049, 3.7, "", ""),
    "trpm8": ("6nr4", 489, 4.3, "A", ""),
    "virb4": ("7o43", 12717, 3.4, "", ""),
}
WEAK_Z, WEAK_RATIO = 1.0, 0.3
SWAP = {"PHE": [("CD1", "CD2"), ("CE1", "CE2")], "TYR": [("CD1", "CD2"), ("CE1", "CE2")], "ASP": [("OD1", "OD2")],
        "GLU": [("OE1", "OE2")], "ARG": [("NH1", "NH2")], "ASN": [("OD1", "ND2")], "GLN": [("OE1", "NE2")],
        "HIS": [("ND1", "CD2"), ("CE1", "NE2")], "LEU": [("CD1", "CD2")], "VAL": [("CG1", "CG2")]}


def case_of(name: str):
    e, r = name.rsplit("_", 1)
    pdb, emd, native, chains, _ = ENTRIES[e]
    return e, pdb, emd, native, chains, (native if r == "native" else float(r))


def read_model(data: str, stem: str):
    p = next((q for q in (f"{data}/{stem}.cif", f"{data}/{stem}.cif.gz") if os.path.exists(q)), None)
    m = mv.read_model(p)
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    alt = m.alternate_ids().astype(str)
    if (alt != "").any():
        first = sorted(set(alt) - {""})[0]
        m = mv.subset(m, (alt == "") | (alt == first))
    r = mg.residues(m)
    ok = np.isin(r["name"].astype(str), mg.AA)
    m = mv.subset(m, ok[r["atom_res"]])
    m.altloc = np.full(len(m), "", dtype="U1")
    return m


def shells(n, apix):
    kz = np.fft.fftfreq(n, apix)
    kx = np.fft.rfftfreq(n, apix)
    k = np.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2)
    return k, np.minimum((k * n * apix).round().astype(int), n // 2)


def fsc(a, b, sh, n):
    num = np.bincount(sh.ravel(), (a * np.conj(b)).real.ravel(), minlength=n // 2 + 1)
    da = np.bincount(sh.ravel(), (np.abs(a) ** 2).ravel(), minlength=n // 2 + 1)
    db = np.bincount(sh.ravel(), (np.abs(b) ** 2).ravel(), minlength=n // 2 + 1)
    return num / np.sqrt(np.maximum(da * db, 1e-30))


def degrade(h1, h2, apix, res, native, seed=11):
    """Half maps of a data set at resolution res: blurred by B = 10 res^2, white noise added to each so that their FSC is
    0.143 at res. Returns (h1, h2, the FSC 0.143 crossing reached (A), B)."""
    n = h1.shape[0]
    F1, F2 = np.fft.rfftn(h1), np.fft.rfftn(h2)
    k, sh = shells(n, apix)
    f0 = fsc(F1, F2, sh, n)
    if res <= native * 1.05:
        return h1, h2, crossing(f0, n, apix), 0.0
    B = 10.0 * res * res
    w = np.exp(-B * k * k / 4)
    F1, F2 = F1 * w, F2 * w
    P = 0.5 * (np.bincount(sh.ravel(), (np.abs(F1) ** 2).ravel(), minlength=n // 2 + 1)
               + np.bincount(sh.ravel(), (np.abs(F2) ** 2).ravel(), minlength=n // 2 + 1)) / np.maximum(np.bincount(sh.ravel(), minlength=n // 2 + 1), 1)
    fb = fsc(F1, F2, sh, n)
    k0 = int(round(n * apix / res))
    S = fb[k0] * P[k0]
    sig2 = max(0.0, S / 0.143 - P[k0])                 # per-coefficient noise variance to add
    g = np.random.default_rng(seed)
    s_real = math.sqrt(sig2 / h1.size) if sig2 > 0 else 0.0
    out = []
    for F in (F1, F2):
        x = np.fft.irfftn(F, s=h1.shape)
        if s_real > 0:
            x = x + g.normal(size=x.shape) * s_real          # E|F|^2 of white noise of sd s: s^2 x voxels
        out.append(x.astype(np.float32))
    f1 = fsc(np.fft.rfftn(out[0]), np.fft.rfftn(out[1]), sh, n)
    return out[0], out[1], crossing(f1, n, apix), B


def crossing(f, n, apix, t=0.143):
    for i in range(1, len(f)):
        if f[i] < t:
            return round(n * apix / max(i - 1, 1), 2)
    return round(2 * apix, 2)


def chis(m, rows):
    an = m.name.astype(str)
    at = {a: np.asarray(m.xyz[i]) for a, i in zip(an[rows], rows)}
    name = str(m.resname[rows[0]])
    out = []
    for c in CHI.get(name, ()):
        q = c.split()
        if all(a in at for a in q):
            out.append(float(mg.dihedral(*[at[a][None] for a in q])[0]))
    return out, at


def sc_rmsd(name, a, b):
    side = [x for x in a if x not in ("N", "CA", "C", "O", "OXT", "CB") and x in b]
    if not side:
        return None
    d0 = np.array([a[x] - b[x] for x in side])
    best = float(np.sqrt((d0 ** 2).sum(1).mean()))
    sw = SWAP.get(name, [])
    if sw:
        bb = dict(b)
        for p, q in sw:
            if p in bb and q in bb:
                bb[p], bb[q] = b[q], b[p]
        d1 = np.array([a[x] - bb[x] for x in side])
        best = min(best, float(np.sqrt((d1 ** 2).sum(1).mean())))
    return best


def angdiff(a, b):
    return abs((a - b + 180) % 360 - 180)


# atoms whose names are interchangeable (the same side chain either way): every chi compared under both namings, the
# naming with the smaller largest error kept (PHE / TYR / ASP / GLU last chi modulo 180, LEU chi2, VAL chi1; ARG's
# NH1 / NH2 enter no chi). ASN / GLN / HIS are not symmetric: their last chi is scored as deposited.
CHI_SWAP = {k: SWAP[k] for k in ("PHE", "TYR", "ASP", "GLU", "LEU", "VAL", "ARG")}


def chi_errors(name, built, dep):
    """Every chi's error (deg) of a built side chain against the deposited one, symmetric atom names handled (CHI_SWAP);
    None when a chi's atoms are missing from either."""
    defs = [c.split() for c in CHI.get(name, ())]
    if not defs:
        return None

    def angles(at):
        if not all(x in at for q in defs for x in q):
            return None
        return [float(mg.dihedral(*[np.asarray(at[x])[None] for x in q])[0]) for q in defs]
    b = angles(built)
    if b is None:
        return None
    best = None
    variants = [dep]
    if name in CHI_SWAP:
        alt = dict(dep)
        for p, q in CHI_SWAP[name]:
            if p in dep and q in dep:
                alt[p], alt[q] = dep[q], dep[p]
        variants.append(alt)
    for v in variants:
        d = angles(v)
        if d is None:
            continue
        e = [angdiff(x, y) for x, y in zip(b, d)]
        if best is None or max(e) < max(best):
            best = e
    return best


def run_case(a, name, label=None):
    """label: what the log calls the case (default its name; an anonymous ID for public logs)."""
    tag = label or name
    e, stem, emd, native, chains, res = case_of(name)
    t0 = time.time()
    dev = torch.device(gpu.default())                 # (the held GPU: eval_gpu.held_gpu made it the current one)
    m = read_model(a.data, stem)
    h = []
    for k in (1, 2):
        v, ap, o = _header(f"{a.data}/emd_{emd}_half_map_{k}.map")
        v, o, _ = _cube(v, o, ap)
        h.append(v)
    h1, h2, reached, B = degrade(h[0], h[1], ap, res, native)
    full = (h1 + h2) / 2
    r = mg.residues(m)
    names = r["name"].astype(str)
    an = m.name.astype(str)
    strip = np.ones(len(names), bool) if not chains else np.isin(r["chain"].astype(str), chains.split(","))
    full_side = np.array([set(mg.HEAVY[n]) <= set(an[r["start"][k]:r["end"][k]]) for k, n in enumerate(names)])
    stripped = strip & full_side & ~np.isin(names, ("GLY", "ALA"))
    deposited_stub = np.array([bool(set(mg.HEAVY[n]) - set(an[r["start"][k]:r["end"][k]])) for k, n in enumerate(names)]) & \
        ~np.isin(names, ("GLY",))
    sel = np.ones(len(m), bool)
    side_atoms = ~np.isin(an, ("N", "CA", "C", "O", "OXT", "CB"))
    sel[stripped[r["atom_res"]] & side_atoms] = False
    start = mv.subset(m, np.flatnonzero(sel))
    print(f"[{tag}] {len(names)} residues, {int(stripped.sum())} stripped, {int(deposited_stub.sum())} deposited stubs, "
          f"FSC 0.143 {reached} A (B {B:.0f}); {len(m):,} atoms", flush=True)
    # the deposited side chains' own density: the full map at the resolution (truth for "weak")
    dep_rows = {}
    for k in np.flatnonzero(stripped):
        rows = np.arange(r["start"][k], r["end"][k])
        dep_rows[int(k)] = (rows, rows[side_atoms[rows]])
    dep_f = sc.residue_features(m, dep_rows, full, ap, o, res, None, dev)
    out = sc.build_side_chains(start, full, ap, o, res, h1, h2, device=dev, map_weight=30.0)
    feats_full = sc.residue_features(out["built_model"], out["rows_of"], full, ap, o, res, None, dev)
    bm = out["built_model"]
    br = mg.residues(bm)
    key = {(str(br["chain"][k]), str(br["num"][k])): k for k in range(len(br["start"]))}
    rows = []
    for t in out["table"]:
        k0 = next((k for k in np.flatnonzero((r["chain"].astype(str) == t["chain"]) & (r["num"].astype(str) == t["num"]))), None)
        kb = key.get((t["chain"], t["num"]))
        row = dict(t)
        row["stripped"] = bool(stripped[k0]) if k0 is not None else False
        row["deposited_stub"] = bool(deposited_stub[k0]) if k0 is not None else False
        ff = feats_full.get(kb, {})
        row.update(q_side_full=ff.get("q"), q_backbone_full=ff.get("q_backbone"), density_ratio_full=ff.get("ratio"),
                   density_z_full=ff.get("z"))
        if row["stripped"]:
            d = dep_f.get(int(k0), {})
            row.update(dep_q=d.get("q"), dep_q_backbone=d.get("q_backbone"), dep_ratio=d.get("ratio"), dep_z=d.get("z"),
                       weak=bool((d.get("z") or 0) < WEAK_Z or (d.get("ratio") or 0) < WEAK_RATIO))
            if kb is not None and t["status"] != "not built":
                rb = np.arange(br["start"][kb], br["end"][kb])
                cb_, atb = chis(bm, rb)
                cd, atd = chis(m, np.arange(r["start"][k0], r["end"][k0]))
                row["chi1_err"] = angdiff(cb_[0], cd[0]) if cb_ and cd else None
                row["chi2_err"] = angdiff(cb_[1], cd[1]) if len(cb_) > 1 and len(cd) > 1 else None
                row["rmsd"] = sc_rmsd(t["residue"], atb, atd)
                row["chi_errs"] = chi_errors(t["residue"], atb, atd)
        rows.append(row)
    rec = dict(case=name, entry=e, pdb=stem, emd=emd, native_a=native, res_a=res, reached_a=reached, b_added=B,
               residues=int(len(names)), stripped=int(stripped.sum()), deposited_stubs=int(deposited_stub.sum()),
               summary=out["summary"], rows=rows, seconds=round(time.time() - t0, 1),
               gpu=gpu.name(dev.index or 0) if gpu.is_gpu(dev) else "cpu")
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/{name}.json", "w") as f:
        json.dump(mv._jsonable(rec), f)
    print(f"[{tag}] done {rec['seconds']} s: {out['summary']}", flush=True)


RULE_KEYS = ("q", "qb", "ratio", "z")


def rule_of(a) -> dict:
    return dict(q=a.q, qb=a.qb, ratio=a.ratio, z=a.z)


def chi_right(r, limit: float = 40.0) -> tuple:
    """(chi1 right, every chi right) of one residue's row, both from the same symmetry-adjusted error vector chi_errs
    (chi_errors: the deposited naming or its swap, whichever fits better - a VAL's CG1 / CG2 or a LEU's CD1 / CD2
    named the other way round is not an error). Rows written before chi_errs existed: chi1 from chi1_err, all chi
    unknown (False)."""
    if "chi_errs" in r:
        e = r.get("chi_errs")
        return (e is not None and len(e) > 0 and e[0] <= limit), (e is not None and max(e) <= limit)
    return (r.get("chi1_err") is not None and r["chi1_err"] <= limit), False


def features(rows, use="test", unbuilt: bool = False):
    """Arrays over the stripped residues that were built (all candidates are built before the test): the features, the
    truth (chi1 right, all chi right, weak) and the deposited stubs' features. unbuilt: also the stripped residues the
    build failed on (status "not built"; features NaN, so never accepted, and not right) - the held-out endpoints'
    denominator is every stripped residue."""
    sfx = "" if use == "test" else "_full"
    st = [r for r in rows if r.get("stripped") and (unbuilt or r["status"] != "not built")]
    stubs = [r for r in rows if r.get("deposited_stub") and r["status"] != "not built"]

    def arr(sel):
        g = lambda k: np.array([np.nan if r.get(k + sfx) is None else r[k + sfx] for r in sel], float)   # noqa: E731
        qe = np.array([np.nan if r.get("q_expected") is None else r["q_expected"] for r in sel], float)
        return dict(dq=g("q_side") - qe, dqb=g("q_side") - g("q_backbone"), ratio=g("density_ratio"), z=g("density_z"))
    f = arr(st)
    built = np.array([r["status"] != "not built" for r in st], bool)
    cr = [chi_right(r) for r in st]
    f.update(right=np.array([c[0] for c in cr], bool) & built, all_right=np.array([c[1] for c in cr], bool) & built,
             has_chi=np.array([r.get("chi1_err") is not None for r in st]), built_at_all=built,
             weak=np.array([bool(r.get("weak")) for r in st]),
             rmsd=np.array([np.nan if r.get("rmsd") is None else r["rmsd"] for r in st], float),
             stub=arr(stubs), n_stubs=len(stubs))
    return f


def passes(f, rule):
    with np.errstate(invalid="ignore"):
        ok = (f["dq"] >= rule["q"]) & (f["ratio"] >= rule["ratio"]) & (f["z"] >= rule["z"])
        if rule.get("qb") is not None:
            ok &= f["dqb"] >= rule["qb"]
    return ok


def score(rows, rule, use="test"):
    """Counts at one rule. use: test (half map 2), full (the full map: in-sample)."""
    f = features(rows, use)
    ok = passes(f, rule)
    n, b = len(ok), int(ok.sum())
    right = int((ok & f["right"]).sum())
    weak = int(f["weak"].sum())
    st_ok = passes(f["stub"], rule) if f["n_stubs"] else np.zeros(0, bool)
    rm = f["rmsd"][ok & np.isfinite(f["rmsd"])]
    return dict(stripped=n, built=b, right=right, precision=right / b if b else None, recall=right / n if n else None,
                chi1_all=float(f["right"].mean()) if n else None, weak=weak,
                false_weak=float((ok & f["weak"]).sum()) / weak if weak else None,
                recall_strong=float((ok & ~f["weak"]).sum()) / max(1, int((~f["weak"]).sum())),
                stubs=f["n_stubs"], stubs_built=int(st_ok.sum()), rmsd_median=float(np.median(rm)) if len(rm) else None)


def load(out):
    return [json.load(open(p)) for p in sorted(glob.glob(f"{out}/*.json"))]


def sweep(a):
    """Every rule of the grid scored on every case: mean over the cases (each case one vote) of precision, recall,
    false builds on weak density, deposited stubs built; the rules with mean precision >= --min-precision and mean false
    on weak <= --max-weak, best recall first."""
    recs = load(a.out)
    F = [features(r["rows"]) for r in recs]
    out = []
    for q in np.arange(-0.6, 0.05, 0.05):
        for qb in [None] + list(np.arange(-0.6, 0.05, 0.05)):
            for ratio in np.arange(0.2, 0.65, 0.05):
                for z in (0.0, 1.0, 1.5, 2.0, 2.5, 3.0):
                    rule = dict(q=round(q, 2), qb=None if qb is None else round(qb, 2), ratio=round(ratio, 2), z=z)
                    P, R, W, S = [], [], [], []
                    for f in F:
                        ok = passes(f, rule)
                        b = ok.sum()
                        P.append((ok & f["right"]).sum() / b if b else 1.0)
                        R.append((ok & f["right"]).sum() / max(1, len(ok)))
                        if f["weak"].sum() >= 10:
                            W.append((ok & f["weak"]).sum() / f["weak"].sum())
                        if f["n_stubs"]:
                            S.append(passes(f["stub"], rule).mean())
                    out.append((float(np.mean(R)), float(np.mean(P)), float(np.min(P)), float(np.mean(W)) if W else 0.0,
                                float(np.mean(S)) if S else 0.0, rule))
    good = [o for o in out if o[1] >= a.min_precision and o[3] <= a.max_weak]
    good.sort(key=lambda o: -o[0])
    print(f"{len(good)} of {len(out)} rules with mean precision >= {a.min_precision} and false on weak <= {a.max_weak}")
    print("recall precision min_precision false_weak stubs_built | rule")
    for o in good[:30]:
        print(f"{o[0]:.3f} {o[1]:.3f} {o[2]:.3f} {o[3]:.3f} {o[4]:.3f} | {o[5]}")


def table(a):
    recs = load(a.out)
    rule = rule_of(a)
    print(f"rule: {rule}")
    print("| Case | Res (A) | FSC reached | Stripped | Built | Precision | Recall | chi1 any | Weak | False on weak | "
          "Stubs built | SC RMSD | In-sample built / precision |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rec in sorted(recs, key=lambda r: (r["entry"], r["res_a"])):
        s = score(rec["rows"], rule)
        f = score(rec["rows"], rule, use="full")
        pct = lambda v: "-" if v is None else f"{100 * v:.0f} %"        # noqa: E731
        print(f"| {rec['entry']} {rec['pdb'][:4].upper()} | {rec['res_a']:g} | {rec['reached_a']} | {s['stripped']} | {s['built']} | "
              f"{pct(s['precision'])} | {pct(s['recall'])} | {pct(s['chi1_all'])} | {s['weak']} | {pct(s['false_weak'])} | "
              f"{s['stubs_built']} / {s['stubs']} | {rmsd_text(s['rmsd_median'])} | "
              f"{f['built']} / {pct(f['precision'])} |")


def rmsd_text(v):
    return "-" if v is None else f"{v:.2f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd")
    p.add_argument("--data", default="")
    p.add_argument("--out", default="")
    p.add_argument("--q", type=float, default=sc.Q_MARGIN)
    p.add_argument("--ratio", type=float, default=sc.RATIO_MIN)
    p.add_argument("--z", type=float, default=sc.Z_MIN)
    p.add_argument("--qb", type=float, default=sc.QB_MARGIN)
    p.add_argument("--min-precision", dest="min_precision", type=float, default=0.9)
    p.add_argument("--max-weak", dest="max_weak", type=float, default=0.1)
    p.add_argument("cases", nargs="*")
    a = p.parse_args()
    if a.cmd == "run":
        from eval_gpu import held_gpu
        with held_gpu("side-chain evaluation"):
            for c in a.cases:
                run_case(a, c)
    elif a.cmd == "sweep":
        sweep(a)
    elif a.cmd == "table":
        table(a)


if __name__ == "__main__":
    main()
