# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineModel's last step again, with other B-fit options, on the coordinates a RefineModel job wrote
(records/benchmarks/refinemodel-adp-shells.md, section "The work - free gap").

    python scripts/refinemodel_bfit_variants.py --list L.json --data DATA --models DIR --out OUT_ROOT --prefix P \
        --variants '{"fsc": {"shells": "fsc"}, "fscn30": {"shells": "fsc", "neighbour": 30}, "flat": {}}' [--atom 30] CASE ...

With side chains built (the job default), RefineModel fits the B values last, on the final coordinates
(modelrefine.refine_adp against the work half map, at the stated resolution): the coordinates do not depend on the B
options, so the options can be compared on one set of coordinates without the run-to-run spread of a whole refinement.
CASE = <pdb>_half1_<start>; DIR/<CASE>.pdb = a job's model refined against half map 1. Per variant (refine_adp opts on
top of the job's defaults - flat shells and adp_neighbour 0, so {} is the job's own B fit and the
record's fsc / fsc + neighbour 30 arms are {"shells": "fsc"} / {"shells": "fsc", "neighbour": 30}; atom = adp_atom): the B values refitted against half map 1 at the entry's resolution, the model written to
OUT_ROOT/<P>_<variant>/<CASE>.pdb (for the Phenix scorer), and Celeris' masked model-map FSC against both halves
(modelval.validate, work half 1): work - free over the report's band (shell 1 to the half maps' corrected 0.143
resolution, the quantity the report warns on above modelval.work_free_limit), work - free and FSC_free over 1/(2d) - 1/d (mtriage's band),
work - free per shell, written to OUT_ROOT/<P>_gap/<CASE>.json (one file per case: several jobs may share a prefix;
arguments through public_arguments).

--noise_atoms F (the work - free warning's overfitted control, records/benchmarks/refinemodel-adp-shells.md "The work -
free warning"): also the job's model with F x its atom count of water oxygens added at the highest local maxima of half
map 1 that lie 3 - 6 A from the model and 2.5 A from each other (density of the work half's noise taken into the model,
as waters placed in noise), at the model's median B: arm "noise_atoms".
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def bands(r, res):
    s, c, box_a = r["summary"], r["curves"], r["box_a"]
    k = np.arange(len(c["work_masked"]))
    d_of = np.where(k > 0, box_a / np.maximum(k, 1), np.inf)
    hb = (d_of >= res) & (d_of <= 2 * res)
    wf = c["work_masked"] - c["free_masked"]
    return dict(report_gap=s.get("work_minus_free_mean"), report_band_a=s.get("work_free_band_a"),
                hi_gap=round(float(wf[hb].mean()), 4), hi_free=round(float(c["free_masked"][hb].mean()), 4),
                hi_work=round(float(c["work_masked"][hb].mean()), 4),
                shell_a=[round(float(x), 2) for x in d_of[1:]], shell_gap=[round(float(x), 4) for x in wf[1:]])


def on_grid(path, shape0, origin0, O, apix, n):
    """A half map on the full map's cubic grid (n^3 from O, A): padded as the full map when it has the full map's box and
    origin, else cut out of its own box at the full map's corner (importmap._cut_to, as ImportMap does for EMDB maps cut
    from the half maps' box); refused on another pixel size or grid."""
    from celeris import importmap as IM
    x, ap, ox = IM._header(path)
    if abs(ap - apix) > 1e-4 * apix:
        raise ValueError(f"{os.path.basename(path)}: pixel size {ap:.4f} A, the map's {apix:.4f} A")
    if x.shape == shape0 and np.allclose(np.asarray(ox, float), origin0, atol=0.5 * apix):
        return IM._cube(np.asarray(x, np.float32), np.asarray(ox, float), apix)[0]
    cut = IM._cut_to(np.asarray(x, np.float32), ox, O, apix, n)
    if cut is None:
        raise ValueError(f"{os.path.basename(path)}: not on the map's grid")
    return cut


def noise_atoms(m, h, apix, origin, frac):
    """The model plus round(frac x len(m)) oxygen atoms (HOH, chain Z) at the highest local maxima of the half map h
    (z, y, x; voxel 0 at origin, A, x y z) 3 - 6 A from the model's atoms and 2.5 A from each other; B the model's
    median. Returns (model, atoms added)."""
    from dataclasses import replace
    from scipy import ndimage
    from scipy.spatial import cKDTree
    h = np.asarray(h, np.float32)
    peak = (h == ndimage.maximum_filter(h, size=3)) & (h > 0)
    zyx = np.argwhere(peak)
    xyz = zyx[:, ::-1] * apix + np.asarray(origin, float)[None]
    d, _ = cKDTree(np.asarray(m.xyz, float)).query(xyz)
    sel = (d >= 3.0) & (d <= 6.0)
    xyz, val = xyz[sel], h[tuple(zyx[sel].T)]
    want, keep = int(round(frac * len(m))), []
    for i in np.argsort(-val):
        if len(keep) >= want:
            break
        if keep and np.min(np.linalg.norm(xyz[keep] - xyz[i], axis=1)) < 2.5:
            continue
        keep.append(i)
    k = len(keep)
    add = dict(xyz=xyz[keep], element=np.array(["O"] * k), b=np.full(k, float(np.median(m.b)), np.float32),
               occ=np.ones(k, np.float32), name=np.array(["O"] * k), resname=np.array(["HOH"] * k),
               chain=np.array(["Z"] * k), resseq=np.array([str(i + 1) for i in range(k)]), het=np.ones(k, bool),
               altloc=np.array([""] * k))
    cat = {}
    for f, v in add.items():
        old = np.asarray(getattr(m, f))
        cat[f] = (np.concatenate([old, np.asarray(v, old.dtype)]) if f in ("xyz", "b", "occ", "het")
                  else np.concatenate([old.astype(str), np.asarray(v).astype(str)]))
    return replace(m, **cat), k


def main(argv=None):
    from dataclasses import replace
    from celeris import importmap as IM
    from celeris import modelrefine as mr
    from celeris import modelval as mv
    from celeris import restraints as rs
    from public_record import public_arguments
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--atom", type=float, default=30.0)
    ap.add_argument("--noise_atoms", type=float, default=0.0)
    ap.add_argument("cases", nargs="+")
    a = ap.parse_args(argv)
    L = json.load(open(a.list))
    variants = json.loads(a.variants)
    gd = os.path.join(a.out, f"{a.prefix}_gap")
    os.makedirs(gd, exist_ok=True)
    dev = mv._dev()
    for case in a.cases:
        pid = case.split("_")[0]
        e = next(x for x in L["entries"] if x["pdb"] == pid)
        src = os.path.join(a.models, case + ".pdb")
        if not os.path.exists(src):
            print(case, "no model", flush=True)
            continue
        v, apix, org0 = IM._header(os.path.join(a.data, f"emd_{e['emd']}.map"))
        shape0 = v.shape
        v, org, _ = IM._cube(np.asarray(v, np.float32), np.asarray(org0, float), apix)
        n = v.shape[0]
        vols = [v] + [on_grid(os.path.join(a.data, f"emd_{e['emd']}_half_map_{i}.map"), shape0, np.asarray(org0, float),
                              org, apix, n) for i in (1, 2)]
        res = float(e["res"])
        m0 = mv.read_model(src)
        row = dict(case=case, res=res, script="scripts/refinemodel_bfit_variants.py", arguments=public_arguments(a))
        alt = np.asarray(m0.altloc).astype(str)
        if (alt != "").any():               # (RefineModel fits one conformer: the first alternate kept here)
            first = sorted(set(alt) - {""})[0]
            keep = np.flatnonzero((alt == "") | (alt == first))
            row["alternate_atoms_dropped"] = int(len(m0) - len(keep))
            m0 = mv.subset(m0, keep)
        T = rs.build(m0)
        base = mr.adp_opts_of(mr.RefineModelSettings())     # the job's options, each variant's on top
        r = mv.validate(vols[0], m0, apix, vols[1], vols[2], tuple(org), 3.0, 1, False, log=lambda *x, **k: None)
        row["as_written"] = bands(r, res)
        if a.noise_atoms > 0:
            mn, k = noise_atoms(m0, vols[1], apix, tuple(org), a.noise_atoms)
            r = mv.validate(vols[0], mn, apix, vols[1], vols[2], tuple(org), 3.0, 1, False, log=lambda *x, **k_: None)
            row["noise_atoms"] = dict(bands(r, res), added=k)
        for name, opts in variants.items():
            B = mr.refine_adp(T, np.asarray(T.x0, np.float64), vols[1], apix, tuple(org), dev, res=res,
                              log=lambda *x, **k: None, b_max=mr.RefineModelSettings().b_max, atom=a.atom, opts=dict(base, **opts))
            m = replace(T.model, b=np.asarray(B, np.float32))
            m = mv.subset(m, np.arange(T.n)) if len(m) != T.n else m
            d = os.path.join(a.out, f"{a.prefix}_{name}")
            os.makedirs(d, exist_ok=True)
            mv.write_pdb(os.path.join(d, case + ".pdb"), m)
            r = mv.validate(vols[0], m, apix, vols[1], vols[2], tuple(org), 3.0, 1, False, log=lambda *x, **k: None)
            row[name] = bands(r, res)
            row[name]["b_median"] = round(float(np.median(B)), 1)
        json.dump(row, open(os.path.join(gd, case + ".json"), "w"), indent=1)
        print(case, {k: (row[k]["report_gap"], row[k]["hi_gap"], row[k]["hi_free"]) for k in ["as_written", *variants,
                                                                                               *(["noise_atoms"] if a.noise_atoms > 0 else [])]},
              flush=True)


if __name__ == "__main__":
    main()
