# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""NCS restraints and strict symmetry in model refinement, on deposited EMDB / PDB pairs (docs/model-refine-ncs.md).

    python scripts/ncsrestr_eval.py run --data DIR --out OUT [--entries A,B] [--arms off,ncs,sym] [--seeds 1,2]

DIR holds one folder per entry (PDB id): <ID>.cif, map.map and, when EMDB has them, h1.map / h2.map, and entries.json
(per entry: emd, resolution, symmetry, rise, twist - as EMDB states the reconstruction's). Each entry's deposited model
(protein chains, one conformer) is perturbed (a smooth field of 1.0 A rms, chi1 of every side chain +-15 deg, one chain moved
along the axis by one rise: --register), the same start for every arm and seed. Arms: off (the refinement as before), ncs
(copies found by sequence and structure, restrained), sym (the stated symmetry strict: copies generated from the
reference copy, any copy no stated operator reproduces left to ncs). Every arm refines against half map 1 (the full map
when the entry has no halves) and is scored by: C-alpha and heavy-atom rms to the deposited model, FSC of the model with the
work half and the free half (over 2 r - r), CC_mask and Q against the full map, MolProbity-type geometry, the copies' spread.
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
from celeris import modelgeom as mg  # noqa: E402
from celeris import modelrefine as mr  # noqa: E402
from celeris import modelval as mv  # noqa: E402
try:
    from celeris import ncsrestraints as nr  # noqa: E402
except ImportError:      # (origin/main before the feature: only the off arm runs)
    nr = None
from celeris.importmap import _cube, _header  # noqa: E402


def load_map(path):
    v, ap, o = _header(path)
    v, o, _ = _cube(v, o, ap)
    return v, ap, o


def deposited(data, pdb):
    m = mv.read_model(f"{data}/{pdb}/{pdb}.cif")
    m = mv.one_conformer(m)
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    r = mg.residues(m)
    ok = np.isin(r["name"].astype(str), mg.AA)
    nm = m.name.astype(str)
    for i in np.flatnonzero(ok):
        ok[i] = {"N", "CA", "C"} <= set(nm[r["start"][i]:r["end"][i]])
    return mv.subset(m, ok[r["atom_res"]])


def smooth_field(x, rmsd, seed, corr_a=12.0, local=0.15):
    g = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(np.asarray(x, np.float32))
    C = X[torch.randperm(len(X), generator=g)[:64]]
    a = torch.randn(64, 3, generator=g)
    w = torch.exp(-0.5 * (torch.cdist(X, C) / corr_a) ** 2)
    f = (w @ a) / w.sum(1, keepdim=True).clamp_min(1e-3)
    f = f / f.pow(2).sum(1).mean().sqrt() * rmsd
    return (X + f + local * torch.randn_like(X)).numpy().astype(np.float64)


def perturb(m, seed, rmsd=1.0, chi_deg=15.0, register_a=0.0):
    """The start: smooth field + chi1 of every side chain turned by up to +-chi_deg + one chain moved along z by register_a."""
    from dataclasses import replace
    x = smooth_field(m.xyz, rmsd, seed)
    rng = np.random.default_rng(seed + 1000)
    r = mg.residues(m)
    nm = m.name.astype(str)
    for i in range(len(r["start"])):
        s, e = int(r["start"][i]), int(r["end"][i])
        names = list(nm[s:e])
        if "CA" not in names or "CB" not in names:
            continue
        ca, cb = x[s + names.index("CA")], x[s + names.index("CB")]
        side = [s + k for k, n in enumerate(names) if n not in ("N", "CA", "C", "O", "CB", "OXT")]
        if not side:
            continue
        u = (cb - ca) / np.linalg.norm(cb - ca)
        th = np.radians(rng.uniform(-chi_deg, chi_deg))
        p = x[side] - cb
        x[side] = cb + p * np.cos(th) + np.cross(u, p) * np.sin(th) + np.outer(p @ u, u) * (1 - np.cos(th))
    if register_a:
        ch = m.chain.astype(str)
        chains = list(dict.fromkeys(ch))
        mid = chains[len(chains) // 2]
        x[ch == mid, 2] += register_a
    return replace(m, xyz=x)


def fsc_band(m, v, ap, o, res):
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
    s = (q >= 1 / (2 * res)) & (q <= 1 / res)
    return float(f[s].mean())


def spread_of(m, x_ref_model, dev):
    """The all-copies spread of a model's NCS groups (found on the model itself)."""
    if nr is None:
        return None
    g = nr.find_groups(m, np.asarray(m.xyz, np.float64), "auto", "")["groups"]
    g = [nr._ordered(q, nr.reference_copy(q, np.asarray(m.xyz, np.float64))) for q in g]
    if not g:
        return None
    sp = nr.NCSTerm(g, dev).spread(torch.as_tensor(np.asarray(m.xyz, np.float32), device=dev))
    n = sum(q["atoms"] for q in sp)
    return round(float(np.sqrt(sum(q["rms_a"] ** 2 * q["atoms"] for q in sp) / max(n, 1))), 3)


def score(m, truth, v, ap, o, res, h_work, h_free, geometry=True):
    out = {}
    d = np.asarray(m.xyz) - np.asarray(truth.xyz)
    ca = np.flatnonzero(m.name.astype(str) == "CA")
    out["rmsd_heavy"] = round(float(np.sqrt((d ** 2).sum(1).mean())), 3)
    out["rmsd_ca"] = round(float(np.sqrt((d[ca] ** 2).sum(1).mean())), 3)
    if h_work is not None:
        out["fsc_work"] = round(fsc_band(m, h_work, ap, o, res), 4)
        out["fsc_free"] = round(fsc_band(m, h_free, ap, o, res), 4)
    out["fsc_full"] = round(fsc_band(m, v, ap, o, res), 4)
    rep = mv.report(v, m, ap, o, None, None, res, 0, 3.0, True, None, None, geometry, log=lambda *a, **k: None, all_atom=True)
    s = rep["summary"]
    for k in ("cc_mask", "cc_mask_phenix", "q_mean", "clash_score", "rama_outliers_pct", "rama_favoured_pct", "rotamer_outliers_pct"):
        if s.get(k) is not None:
            out[k] = round(float(s[k]), 4)
    out["spread_a"] = spread_of(m, None, mv._dev())
    return out


def run(a):
    meta = json.load(open(f"{a.data}/entries.json"))
    entries = a.entries.split(",") if a.entries else list(meta)
    os.makedirs(a.out, exist_ok=True)
    from celeris import gpulock
    hold = None
    try:
        hold = gpulock.process_hold(candidates=[g for g in (torch.cuda.get_device_properties(0).uuid and [str(torch.cuda.get_device_properties(0).uuid)])] if torch.cuda.is_available() else None,
                                    count=1, label="ncs restraint evaluation", log=print)
    except Exception as e:  # noqa: BLE001
        print("[gpu] no hold:", e)
    rows = open(f"{a.out}/rows.jsonl", "a")
    for pdb in entries:
        e = meta[pdb]
        d = f"{a.data}/{pdb}"
        v, ap, o = load_map(f"{d}/map.map")
        h1 = h2 = None
        if os.path.exists(f"{d}/h1.map") and os.path.exists(f"{d}/h2.map"):
            h1, h2 = load_map(f"{d}/h1.map")[0], load_map(f"{d}/h2.map")[0]
        truth = deposited(a.data, pdb)
        res = float(e["resolution"])
        for seed in map(int, a.seeds.split(",")):
            start = perturb(truth, seed, a.rmsd, a.chi, e["rise"] if a.register else 0.0)
            for arm in a.arms.split(","):
                tag = f"{pdb}_s{seed}_{arm}"
                if os.path.exists(f"{a.out}/{tag}.json"):
                    continue
                ncs = None
                if arm == "ncs":
                    ncs = dict(mode="auto", sigma_a=a.sigma, cutoff_a=a.cutoff)
                elif arm in ("sym", "symneg", "sym3", "symfit"):
                    tw = float(e["twist"]) * (-1 if arm == "symneg" else 1)
                    ncs = dict(mode="auto", sigma_a=a.sigma, cutoff_a=a.cutoff, symmetry=e["symmetry"], rise_a=float(e["rise"]),
                               twist_deg=tw, tol_a=3.0 if arm == "sym3" else 6.0) if e.get("rise") else dict(
                        mode="auto", sigma_a=a.sigma, cutoff_a=a.cutoff, symmetry=e["symmetry"], tol_a=3.0 if arm == "sym3" else 6.0)
                    ncs["fit"] = arm == "symfit"
                elif arm == "symonly":
                    ncs = dict(mode="off", symmetry=e["symmetry"], rise_a=float(e.get("rise") or 0), twist_deg=float(e.get("twist") or 0), tol_a=6.0)
                S = mr.RefineModelSettings()
                t0 = time.perf_counter()
                row = dict(entry=pdb, seed=seed, arm=arm, resolution=res, half=bool(h1 is not None))
                try:
                    target = h1 if h1 is not None else v
                    extra = dict(ncs=ncs) if ncs is not None else {}
                    r = mr.refine_model(start, target, ap, res, o, cdl=S.cdl, flips=S.peptide_flips, b_max=S.b_max,
                                        final_blur=S.final_blur, log=lambda *q, **k: None, adp_atom=a.adp_atom, **extra)
                    row["seconds"] = round(time.perf_counter() - t0, 1)
                    m = r["model"]
                    row.update(score(m, truth, v, ap, o, res, h1, h2))
                    row["ncs"] = r["summary"].get("ncs")
                    bb = np.asarray(m.b, float)
                    row["b_mean"], row["b_sd"] = round(float(bb.mean()), 1), round(float(bb.std()), 1)
                    row["bond_rmsd"] = round(r["summary"]["final"]["bond_rmsd"], 4)
                    row["angle_rmsd"] = round(r["summary"]["final"]["angle_rmsd"], 3)
                    mv.write_pdb(f"{a.out}/{tag}.pdb", m)
                except Exception as ex:  # noqa: BLE001
                    import traceback
                    row["error"] = repr(ex)
                    row["trace"] = traceback.format_exc()[-1500:]
                json.dump(row, open(f"{a.out}/{tag}.json", "w"), default=str)
                rows.write(json.dumps(row, default=str) + "\n")
                rows.flush()
                print(tag, {k: row.get(k) for k in ("seconds", "rmsd_ca", "fsc_free", "cc_mask", "q_mean", "spread_a", "error")}, flush=True)
            # the start itself, scored the same way
            tag = f"{pdb}_s{seed}_start"
            if not os.path.exists(f"{a.out}/{tag}.json"):
                row = dict(entry=pdb, seed=seed, arm="start", resolution=res)
                row.update(score(start, truth, v, ap, o, res, h1, h2))
                json.dump(row, open(f"{a.out}/{tag}.json", "w"))
                rows.write(json.dumps(row) + "\n")
                rows.flush()
    if hold is not None:
        hold.release()


def table(a):
    """Paired differences (arm - off) per entry and seed: medians, bootstrap 95 % intervals, wins, failures counted."""
    rows = [json.loads(line) for line in open(f"{a.out}/rows.jsonl")]
    by = {}
    for r in rows:
        by.setdefault((r["entry"], r["seed"]), {})[r["arm"]] = r
    keys = ["rmsd_ca", "rmsd_heavy", "fsc_free", "fsc_work", "cc_mask", "q_mean", "spread_a", "clash_score", "rama_outliers_pct",
            "rotamer_outliers_pct", "bond_rmsd", "angle_rmsd"]
    lower = {"rmsd_ca", "rmsd_heavy", "spread_a", "clash_score", "rama_outliers_pct", "rotamer_outliers_pct", "bond_rmsd", "angle_rmsd"}
    rng = np.random.default_rng(0)
    out = {}
    for arm in a.arms.split(","):
        fails = sum(1 for v in by.values() if arm in v and v[arm].get("error"))
        n_arm = sum(1 for v in by.values() if arm in v)
        out[arm] = dict(runs=n_arm, failed=fails)
        for k in keys:
            d = [v[arm][k] - v["off"][k] for v in by.values()
                 if arm in v and "off" in v and not v[arm].get("error") and not v["off"].get("error")
                 and v[arm].get(k) is not None and v["off"].get(k) is not None]
            if not d:
                continue
            d = np.asarray(d)
            boots = [np.median(rng.choice(d, len(d))) for _ in range(2000)]
            better = (d < 0) if k in lower else (d > 0)
            out[arm][k] = dict(n=len(d), median=round(float(np.median(d)), 4), lo=round(float(np.percentile(boots, 2.5)), 4),
                               hi=round(float(np.percentile(boots, 97.5)), 4), better=int(better.sum()))
    # per entry medians of the primary measures
    ent = {}
    for (e, sd), v in by.items():
        for arm, r in v.items():
            if not r.get("error"):
                ent.setdefault(e, {}).setdefault(arm, []).append(r)
    per = {}
    for e, arms in ent.items():
        per[e] = {arm: {k: round(float(np.median([r[k] for r in rs if r.get(k) is not None])), 4) for k in
                        ("rmsd_ca", "fsc_free", "cc_mask", "q_mean", "spread_a") if any(r.get(k) is not None for r in rs)}
                  for arm, rs in arms.items()}
    json.dump(dict(paired=out, per_entry=per), open(f"{a.out}/table.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    for e, v in per.items():
        print(e, json.dumps(v))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--entries", default="")
    r.add_argument("--arms", default="off,ncs,sym")
    r.add_argument("--seeds", default="1")
    r.add_argument("--rmsd", type=float, default=1.0)
    r.add_argument("--chi", type=float, default=15.0)
    r.add_argument("--register", action="store_true")
    r.add_argument("--adp_atom", type=float, default=0.0, help="refine_model's adp_atom (the job's default is 30)")
    r.add_argument("--sigma", type=float, default=0.2)
    r.add_argument("--cutoff", type=float, default=1.0)
    t = sub.add_parser("table")
    t.add_argument("--out", required=True)
    t.add_argument("--arms", default="ncs,sym")
    a = p.parse_args()
    run(a) if a.cmd == "run" else table(a)


if __name__ == "__main__":
    main()
