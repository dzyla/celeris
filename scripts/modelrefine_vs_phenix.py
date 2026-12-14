# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineModel against phenix.real_space_refine: same start files, evaluated only by phenix.molprobity and phenix.map_model_cc,
plus Q-score (modelval) and C-alpha RMSD to the deposited model.

    python scripts/modelrefine_vs_phenix.py prep  --data DATA --out OUT            # the start files (OUT/starts/<case>.pdb)
    python scripts/modelrefine_vs_phenix.py ours  --data DATA --out OUT CASE ...   # GPU: OUT/celeris/<case>.pdb, .json
    python scripts/modelrefine_vs_phenix.py phenix --data DATA --out OUT [--tag t] CASE ...  # OUT/phenix/<case>.pdb (or a chain from ours)
    python scripts/modelrefine_vs_phenix.py score --data DATA --out OUT FILE:CASE ...   # OUT/scores/<name>.json
    python scripts/modelrefine_vs_phenix.py table --out OUT                        # the markdown tables

DATA holds <pdb>.cif, emd_<id>.map, emd_<id>_half_map_{1,2}.map, AF_<acc>.cif (downloaded from RCSB, EMDB, AFDB). PHENIX: the
install's folder (env PHENIX, phenix_env.sh is sourced for each call); Phenix is only ever run, never read.

Tuning cases (weights were chosen on them; say so wherever they are reported): aldolase_*, hcn1_*, trpv1_*. Every other case is
held out: refine_model's defaults were frozen before it was run (git history / docs/model-refine-vs-phenix.md).
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celeris import modelgeom as mg  # noqa: E402
from celeris import modelrefine as mr  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris.importmap import _cube, _header  # noqa: E402

PHENIX = os.environ.get("PHENIX", "")    # the Phenix 1.21.2-5419 install folder (required)

# pdb, emd, resolution, chains ("" = all), keep ("protein" = protein heavy atoms as the plan's table; "all")
ENTRIES = {
    "bgalA": ("6cvm", 7770, 1.9, "A", "protein"), "bgalfull": ("6cvm", 7770, 1.9, "", "protein"), "bgallig": ("6cvm", 7770, 1.9, "", "all"),
    "inx6": ("6kfh", 9973, 3.6, "", "protein"), "slc": ("8s4u", 19716, 3.1, "", "protein"),
    "aldolase": ("5vy5", 8743, 2.6, "", "protein"), "hcn1": ("5u6o", 8511, 3.5, "", "protein"), "trpv1": ("3j5p", 5778, 3.3, "", "protein"),
    "gdh": ("5k12", 8194, 1.8, "", "protein"), "spike": ("6vxx", 21452, 2.8, "", "all"), "ribozyme": ("7ez0", 31385, 3.14, "", "all"),
}
AF = {"bgal_af": ("P00722", "bgalfull", 4, "D2"), "inx6_af": ("Q9U3N4", "inx6", 8, "C8"), "slc_af": ("Q9BZV2", "slc", 1, "C1")}
TUNING = ("aldolase", "hcn1", "trpv1")
STANDARD = ("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL").split()


def base_case(case: str) -> str:
    return re.sub(r"_(dep|flip|p[0-9.]+|half[12]_.*|half[12])$", "", case.replace("_afsplit", "_af"))


def entry(case: str) -> tuple:
    b = base_case(case)
    if b in AF:
        b = AF[b][1]
    return ENTRIES[b]


def load_map(data: str, emd: int, half: int = 0):
    v, ap, o = _header(f"{data}/emd_{emd}.map" if not half else f"{data}/emd_{emd}_half_map_{half}.map")
    v, o, _ = _cube(v, o, ap)
    return v, ap, o


def deposited(data: str, name: str):
    """The deposited model as the case uses it."""
    pdb, _e, _r, chains, keep = ENTRIES[name]
    m = mv.read_model(f"{data}/{pdb}.cif")
    if chains:
        m = mv.subset(m, np.isin(m.chain.astype(str), chains.split(",")))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    if keep == "protein":
        r = mg.residues(m)
        ok = np.isin(r["name"].astype(str), STANDARD)
        nm = m.name.astype(str)
        for i in np.flatnonzero(ok):
            at = set(nm[r["start"][i]:r["end"][i]])
            ok[i] = {"N", "CA", "C"} <= at
        m = mv.subset(m, ok[r["atom_res"]])
    return m


def perturb(x, rmsd, seed=1, corr_a=12.0, local=0.15):
    """The plan's start: a smooth random displacement scaled to rmsd + per-atom noise (same generator as its prototype)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(np.asarray(x, np.float32), dtype=torch.float32)
    C = X[torch.randperm(len(X), generator=g)[:64]]
    a = torch.randn(64, 3, generator=g)
    w = torch.exp(-0.5 * (torch.cdist(X, C) / corr_a) ** 2)
    f = (w @ a) / w.sum(1, keepdim=True).clamp_min(1e-3)
    f = f / f.pow(2).sum(1).mean().sqrt() * rmsd
    return (X + f + local * torch.randn_like(X)).numpy()


def rigid_split(m, v, ap, o, dev, step=10, res=6.0):
    """The plan's split_scan: every break point along the one chain as two rigid bodies at a 6 A blur; the best map value wins."""
    from celeris import modelfit as mf
    from celeris import modelrefine as mrr
    x0 = torch.as_tensor(np.asarray(m.xyz, np.float32), device=dev)
    lv = mrr.MapLevel(v, ap, o, res, x0, dev)
    zz = torch.as_tensor([mrr.Z.get(e, 6) for e in m.element.astype(str)], device=dev, dtype=torch.float32)
    zz = zz / zz.sum()
    r = mg.residues(m)

    def fit(sel, iters=80):
        s = torch.as_tensor(sel, device=dev)
        y = x0[s]
        c = y.mean(0)
        rg = float((y - c).pow(2).sum(1).mean().sqrt())
        w = torch.zeros(3, device=dev, requires_grad=True)
        t = torch.zeros(3, device=dev, requires_grad=True)
        opt = torch.optim.Adam([w, t], lr=0.5)
        for k in range(iters):
            for gr in opt.param_groups:
                gr["lr"] = 0.5 * (1 - k / iters) + 0.02
            R = mf.rotvec((w / rg)[None])[0]
            q = (y - c) @ R.T + c + t
            loss = -(zz[s] * lv.rho(q)).sum() / zz[s].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            R = mf.rotvec((w / rg)[None])[0]
            return s, (y - c) @ R.T + c + t
    best = (float((zz * lv.rho(x0)).sum()), None, x0)
    for b in range(30, len(r["start"]) - 30, step):
        a1, a2 = np.flatnonzero(r["atom_res"] < b), np.flatnonzero(r["atom_res"] >= b)
        out = x0.clone()
        for sel in (a1, a2):
            s, q = fit(sel)
            out[s] = q
        val = float((zz * lv.rho(out)).sum())
        if val > best[0]:
            best = (val, b, out)
    return best[2].cpu().numpy(), best[1]


def prep(a):
    os.makedirs(f"{a.out}/starts", exist_ok=True)
    dev = mv._dev()
    print("device", dev, flush=True)
    for name in ENTRIES:
        m = deposited(a.data, name)
        p = f"{a.out}/starts/{name}_dep.pdb"
        if not os.path.exists(p):
            mv.write_pdb(p, m)
        if name in ("bgallig", "bgalfull"):
            continue
        for rm in (1.0, 2.0):
            q = f"{a.out}/starts/{name}_p{rm}.pdb"
            if not os.path.exists(q):
                y = mv.subset(m, np.arange(len(m)))
                y.xyz = perturb(m.xyz, rm).astype(np.float64)
                mv.write_pdb(q, y)
        print(name, len(m), flush=True)
    from celeris import modelfit as mf
    for name, (acc, ent, copies, sym) in AF.items():
        p = f"{a.out}/starts/{name}.pdb"
        pdb, emd, res, *_ = ENTRIES[ent]
        v, ap, o = load_map(a.data, emd)
        if not os.path.exists(p):
            af = mv.read_model(f"{a.data}/AF_{acc}.cif")
            r = mg.residues(af)
            pl = np.array([float(af.b[s]) for s in r["start"]])
            af_t = mv.subset(af, (pl >= 50)[r["atom_res"]])
            fit = mf.fit_model(af_t, v, ap, resolution_a=res, origin_a=o, copies=copies, sym=sym, check_hand=False, log=lambda *q, **k: None)
            pm = fit["model"]
            pm = mv.subset(pm, ~np.isin(pm.element.astype(str), ("H", "D")))
            pm.b = np.full(len(pm), 40.0, np.float32)
            pm.occ = np.ones(len(pm), np.float32)
            mv.write_pdb(p, pm)
        if name == "slc_af" and not os.path.exists(f"{a.out}/starts/slc_afsplit.pdb"):
            pm = mv.read_model(p)
            x, b = rigid_split(pm, v, ap, o, dev)
            pm.xyz = np.asarray(x, np.float64)
            mv.write_pdb(f"{a.out}/starts/slc_afsplit.pdb", pm)
            print("split at residue index", b, flush=True)
        print(name, flush=True)


def map_for(a, case: str):
    """(map array, apix, origin, resolution, emd, half)"""
    pdb, emd, res, *_ = entry(case)
    half = 0
    m = re.search(r"_half([12])", case)
    if m:
        half = int(m.group(1))
    v, ap, o = load_map(a.data, emd, half)
    return v, ap, o, res, emd, half


def start_of(a, case: str) -> str:
    c = re.sub(r"_half[12]$", "", case)
    m = re.match(r"(.+)_half[12]_(.+)$", case)
    if m:
        c = m.group(1) + "_" + m.group(2)
    return f"{a.out}/starts/{c}.pdb"


def ours(a):
    os.makedirs(f"{a.out}/celeris", exist_ok=True)
    for case in a.cases:
        v, ap, o, res, emd, half = map_for(a, case)
        m = mv.read_model(start_of(a, case))
        t0 = time.perf_counter()
        r = mr.refine_model(m, v, ap, res, o, no_library=tuple(x for x in a.no_library.split(",") if x), log=print)
        s = time.perf_counter() - t0
        tag = a.tag or "celeris"
        p = f"{a.out}/{tag}/{case}.pdb"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        mv.write_pdb(p, r["model"])
        with open(p[:-4] + ".json", "w") as f:
            json.dump(dict(seconds=round(s, 1), summary=r["summary"], history=r["history"], device=str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu"), f, indent=1, default=str)
        print(case, "seconds", round(s, 1), flush=True)


def phenix_call(cmd: str, cwd: str, log: str):
    if not PHENIX:
        raise SystemExit("set PHENIX to the Phenix install folder (it holds phenix_env.sh)")
    full = f"source {PHENIX}/phenix_env.sh; cd {cwd}; {cmd} > {log} 2>&1"
    return subprocess.run(["bash", "-c", full]).returncode


def phenix(a):
    tag = a.tag or "phenix"
    for case in a.cases:
        v, ap, o, res, emd, half = map_for(a, case)
        mp = f"{a.data}/emd_{emd}.map" if not half else f"{a.data}/emd_{emd}_half_map_{half}.map"
        src = start_of(a, case) if not a.from_tag else f"{a.out}/{a.from_tag}/{case}.pdb"
        d = f"{a.out}/{tag}/work_{case}"
        os.makedirs(d, exist_ok=True)
        t0 = time.perf_counter()
        rc = phenix_call(f"phenix.real_space_refine {src} {mp} resolution={res} nproc={a.nproc} output.prefix={case}", d, "rsr.log")
        s = time.perf_counter() - t0
        res_f = None
        for f in sorted(os.listdir(d)):
            if f.endswith(".pdb") and "real_space_refined" in f:
                res_f = f"{d}/{f}"
        if res_f:
            subprocess.run(["cp", res_f, f"{a.out}/{tag}/{case}.pdb"])
        with open(f"{a.out}/{tag}/{case}.json", "w") as f:
            json.dump(dict(seconds=round(s, 1), rc=rc, from_tag=a.from_tag), f)
        print(case, "rc", rc, "seconds", round(s, 1), flush=True)


def parse_molprobity(text: str) -> dict:
    """The summary block of phenix.molprobity."""
    out = {}
    pats = dict(rama_out=r"Ramachandran outliers\s*=\s*([\d.]+)", rama_fav=r"favored\s*=\s*([\d.]+)", rot_out=r"Rotamer outliers\s*=\s*([\d.]+)",
                cbeta=r"C-beta deviations\s*=\s*(\d+)", clash=r"Clashscore\s*=\s*([\d.]+)", bond=r"RMS\(bonds\)\s*=\s*([\d.]+)",
                angle=r"RMS\(angles\)\s*=\s*([\d.]+)", molprobity=r"MolProbity score\s*=\s*([\d.]+)")
    for k, p in pats.items():
        m = re.search(p, text)
        if m:
            out[k] = float(m.group(1))
    return out


def ca_map(m):
    r = mg.residues(m)
    at = mg._atoms(m, r, ("CA",))
    nm = np.array([mg.AA_EXTRA.get(x, x) for x in r["name"].astype(str)])
    out = {}
    for ch in np.unique(r["chain"].astype(str)):
        s = (r["chain"].astype(str) == ch) & np.isin(nm, mg.AA) & (at["CA"] >= 0)
        if s.sum() >= 20:
            out[ch] = ("".join(mg.ONE[x] for x in nm[s]), m.xyz[at["CA"][s]])
    # nucleic acids: by P
    atp = mg._atoms(m, r, ("P",))
    for ch in np.unique(r["chain"].astype(str)):
        s = (r["chain"].astype(str) == ch) & np.isin(r["name"].astype(str), mg.NUCLEIC) & (atp["P"] >= 0)
        if s.sum() >= 10 and ch not in out:
            out[ch] = ("".join(str(x)[-1] for x in r["name"][s]), m.xyz[atp["P"][s]])
    return out


def ca_rmsd(model, truth) -> dict:
    """Each chain against its best free deposited chain, residues matched by sequence; C-alpha (P for nucleic acids) RMSD."""
    Tm, Tt = ca_map(model), ca_map(truth)
    used, ds = set(), []
    for ch, (s, ca) in Tm.items():
        best = None
        for c2, (s2, ca2) in Tt.items():
            if c2 in used:
                continue
            bl = difflib.SequenceMatcher(None, s, s2, autojunk=False).get_matching_blocks()
            i = np.concatenate([np.arange(b.a, b.a + b.size) for b in bl if b.size]) if any(b.size for b in bl) else np.zeros(0, int)
            j = np.concatenate([np.arange(b.b, b.b + b.size) for b in bl if b.size]) if any(b.size for b in bl) else np.zeros(0, int)
            if len(i) < 15:
                continue
            d = np.linalg.norm(ca[i] - ca2[j], axis=1)
            q = float(np.sqrt((d ** 2).mean()))
            if best is None or q < best[0]:
                best = (q, c2, d)
        if best:
            used.add(best[1])
            ds.append(best[2])
    if not ds:
        return dict(ca_rmsd=None)
    d = np.concatenate(ds)
    return dict(ca_rmsd=round(float(np.sqrt((d ** 2).mean())), 3), ca_median=round(float(np.median(d)), 3), ca_n=int(len(d)))


def fsc_half(m, emd, half, data, ap_res):
    """Mean map-model FSC of the model against one half map, from 2 r to r (the model map on that half map's grid)."""
    v, ap, o = load_map(data, emd, half)
    dev = mv._dev()
    V = torch.as_tensor(v, device=dev, dtype=torch.float32)
    mm = mv.model_map(m, V.shape[0], ap, o)
    mask = mv.model_mask(m, V.shape[0], ap, o)
    F1, F2 = torch.fft.rfftn(V * mask), torch.fft.rfftn(mm * mask)
    n = V.shape[0]
    kz = torch.fft.fftfreq(n, ap, device=dev)
    kx = torch.fft.rfftfreq(n, ap, device=dev)
    k = (kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2).sqrt()
    shell = (k * n * ap).long().clamp_max(n)
    num = torch.zeros(n + 1, device=dev).index_add_(0, shell.flatten(), (F1 * F2.conj()).real.flatten())
    d1 = torch.zeros(n + 1, device=dev).index_add_(0, shell.flatten(), (F1.abs() ** 2).flatten())
    d2 = torch.zeros(n + 1, device=dev).index_add_(0, shell.flatten(), (F2.abs() ** 2).flatten())
    f = (num / (d1 * d2).sqrt().clamp_min(1e-12)).cpu().numpy()
    q = np.arange(n + 1) / (n * ap)
    s = (q >= 1 / (2 * ap_res)) & (q <= 1 / ap_res)
    return float(f[s].mean()), f, q


def score(a):
    """FILE:CASE: phenix.molprobity + phenix.map_model_cc in a work folder, Q and C-alpha here; half maps (if any): FSC per half."""
    os.makedirs(f"{a.out}/scores", exist_ok=True)
    for item in a.cases:
        path, case, name = (item.split(":") + [None])[:3]
        name = name or os.path.basename(os.path.dirname(path)) + "__" + os.path.basename(path)[:-4]
        pdb, emd, res, chains, keep = entry(case)
        mp = f"{a.data}/emd_{emd}.map"
        s = dict(file=path, case=case, name=name)
        d = f"{a.out}/scores/work_{name}"
        os.makedirs(d, exist_ok=True)
        path = os.path.abspath(path)
        rc = phenix_call(f"phenix.molprobity {path} keep_hydrogens=False outliers_only=True output.prefix=mp coot=False probe_dots=False", d, "mp.log")
        s["mp_rc"] = rc
        txt = ""
        for f in ("mp.out", "molprobity.out", "mp.log"):
            if os.path.exists(f"{d}/{f}"):
                txt += open(f"{d}/{f}", errors="replace").read()
        s.update(parse_molprobity(txt))
        rc = phenix_call(f"phenix.map_model_cc {path} {mp} resolution={res}", d, "cc.log")
        s["cc_rc"] = rc
        t = open(f"{d}/cc.log", errors="replace").read() if os.path.exists(f"{d}/cc.log") else ""
        m = re.search(r"CC_mask\s*:\s*(-?[\d.]+)", t)
        s["cc_mask"] = float(m.group(1)) if m else None
        for k, kk in (("CC_volume", "cc_volume"), ("CC_peaks", "cc_peaks")):
            m = re.search(k + r"\s*:\s*(-?[\d.]+)", t)
            s[kk] = float(m.group(1)) if m else None
        try:
            md = mv.read_model(path)
            md = mv.subset(md, ~np.isin(md.element.astype(str), ("H", "D")))
            v, ap, o = load_map(a.data, emd)
            r = mv.validate(v, md, ap, origin_a=o, q=True, log=lambda *q, **k: None)
            s["q"] = round(float(r["summary"]["q_mean"]), 3)
            ent = base_case(case)
            ent = AF[ent][1] if ent in AF else ent
            s.update(ca_rmsd(md, deposited(a.data, ent)))
            s["b_max"] = float(md.b.max())
            from celeris import restraints as rs
            T = rs.build(md)
            s["by_kind"] = rs.by_kind(T, T.x0)
            s["links"] = T.links
            if os.path.exists(f"{a.data}/emd_{emd}_half_map_1.map"):
                work = 1 if "_half1" in case else 2 if "_half2" in case else 0
                f1, _, _ = fsc_half(md, emd, 1, a.data, res)
                f2, _, _ = fsc_half(md, emd, 2, a.data, res)
                s["fsc_half1"], s["fsc_half2"] = round(f1, 4), round(f2, 4)
                if work:
                    w, fr = (f1, f2) if work == 1 else (f2, f1)
                    s["work_minus_free"] = round(w - fr, 4)
        except Exception as ex:          # the Phenix numbers stay
            s["local_error"] = repr(ex)
        with open(f"{a.out}/scores/{name}.json", "w") as f:
            json.dump(s, f, indent=1)
        print(name, json.dumps(s), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("prep", "ours", "phenix", "score", "table"))
    p.add_argument("--data", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--from-tag", dest="from_tag", default="")
    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--no-library", dest="no_library", default="", help="ours: residue names left to their own input geometry")
    p.add_argument("cases", nargs="*")
    a = p.parse_args()
    if a.cmd == "prep":
        prep(a)
    elif a.cmd == "ours":
        ours(a)
    elif a.cmd == "phenix":
        phenix(a)
    elif a.cmd == "score":
        score(a)
    else:
        table(a)


def _load_scores(out: str) -> dict:
    rows = {}
    d = f"{out}/scores"
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            s = json.load(open(f"{d}/{f}"))
            rows[s["name"]] = s
    return rows


def _seconds(out: str, tag: str, case: str):
    p = f"{out}/{tag}/{case}.json"
    return json.load(open(p)).get("seconds") if os.path.exists(p) else None


COMPARE = (("CC_mask", "cc_mask", 3, 1), ("Q", "q", 3, 1), ("CA RMSD", "ca_rmsd", 2, -1), ("Rama fav %", "rama_fav", 2, 1), ("Rama out %", "rama_out", 2, -1),
           ("Rot out %", "rot_out", 2, -1), ("Clash", "clash", 2, -1), ("Bonds", "bond", 4, 0), ("Angles", "angle", 2, 0), ("MolProbity", "molprobity", 2, -1))


def table(a):
    """The per-case table: ours / Phenix, % of Phenix for the higher-is-better scores; a * marks where ours is worse."""
    rows = _load_scores(a.out)
    tag = a.tag or "celeris"
    other = a.from_tag or "phenix"
    cases = a.cases or sorted({k.split("__")[1] for k in rows if k.startswith(tag + "__")})
    print("| case | s (ours / " + other + ") | " + " | ".join(c[0] for c in COMPARE) + " | B max |")
    print("|---|---|" + "---|" * (len(COMPARE) + 1))
    for c in cases:
        o, p = rows.get(f"{tag}__{c}"), rows.get(f"{other}__{c}")
        if not o and not p:
            print(f"| {c} | not run |" + " |" * (len(COMPARE) + 1))
            continue
        o, p = o or {}, p or {}
        t1, t2 = _seconds(a.out, tag, c), _seconds(a.out, other, c)
        cells = []
        for _, k, dg, sign in COMPARE:
            x, y = o.get(k), p.get(k)
            f = lambda v: "-" if v is None else f"{v:.{dg}f}"      # noqa: E731
            cell = f"{f(x)} / {f(y)}"
            if x is not None and y is not None:
                if sign > 0 and y:
                    cell += f" ({100 * x / y:.0f} %)"
                if sign and (x - y) * sign < -10 ** -dg:
                    cell += " *"
            cells.append(cell)
        bm = f"{o.get('b_max', float('nan')):.0f} / {p.get('b_max', float('nan')):.0f}"
        print(f"| {c} | {t1 or '-'} / {t2 or '-'} | " + " | ".join(cells) + f" | {bm} |")


if __name__ == "__main__":
    main()
