# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Calibration of modelgeom.rama_z (RAMA_Z_CAL) from reference X-ray chains.

    python scripts/rama_z_reference.py FOLDER [--out table.csv]

FOLDER holds mmCIF files (.cif / .cif.gz) of high-resolution structures; from each the first protein chain with at
least 80 residues with phi and psi is scored (modelgeom.rama_z_terms). Prints RAMA_Z_RES (per secondary structure H / S / L the
mean and sd of all reference residues' Top8000 percentiles) and RAMA_Z_CAL (per part H / S / L / W = all, the mean and
sd over the chains of their mean residue score (percentile - mean) / sd). The set used for RAMA_Z_CAL: RCSB search 2026-11-07,
X-ray, resolution <= 1.6 A, R-free <= 0.21, protein entities of 100-600 residues, one representative per 30 % sequence
identity cluster (5,441), 700 drawn at random (seed 0), 698 downloaded.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celeris import modelgeom as mg  # noqa: E402
from celeris import modelval as mv  # noqa: E402


def chain_terms(path):
    m = mv.one_conformer(mv.read_model(path))
    r = mg.residues(m)
    prot = r["kind"] == "protein"
    for c in dict.fromkeys(r["chain"][prot]):
        s = mv.subset(m, np.flatnonzero(m.chain == c))
        t = mg.rama_z_terms(s)
        if np.isfinite(t["value"]).sum() >= 80:
            return c, t
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows, per = [], []
    for p in sorted(glob.glob(os.path.join(a.folder, "*.cif*"))):
        try:
            c, t = chain_terms(p)
        except Exception as e:            # noqa: BLE001 - a file we cannot read is left out, said so
            print(f"{os.path.basename(p)}: {e}", file=sys.stderr)
            continue
        if t is not None:
            per.append((os.path.basename(p).split(".")[0], c, t))
    res = {}
    for k in "HSL":
        x = np.concatenate([t["value"][(t["ss"] == k) & np.isfinite(t["value"])] for _, _, t in per])
        res[k] = (float(x.mean()), float(x.std()))
        print(f"residues {k}: {len(x)}, percentile mean {res[k][0]:.4f}, sd {res[k][1]:.4f}")
    mg.RAMA_Z_RES = res
    for e, c, t in per:
        v, ss = mg.rama_z_scores(t), t["ss"]
        ok = np.isfinite(v)
        row = dict(entry=e, chain=c, n=int(ok.sum()))
        for k in "HSL":
            sel = ok & (ss == k)
            row[f"n_{k}"] = int(sel.sum())
            row[k] = float(v[sel].mean()) if sel.sum() >= 2 else np.nan
        row["W"] = float(v[ok].mean())
        rows.append(row)
    print(f"{len(rows)} chains")
    cal = {}
    for k in "HSLW":
        x = np.array([r[k] for r in rows], float)
        x = x[np.isfinite(x)]
        cal[k] = (float(x.mean()), float(x.std(ddof=1)))
        print(f"chains {k}: mean score {cal[k][0]:.4f}, sd {cal[k][1]:.4f} over {len(x)} chains")
    print("RAMA_Z_RES = {" + ", ".join(f'"{k}": ({res[k][0]:.4f}, {res[k][1]:.4f})' for k in "HSL") + "}")
    print("RAMA_Z_CAL = {" + ", ".join(f'"{k}": ({cal[k][0]:.4f}, {cal[k][1]:.4f})' for k in "HSLW") + "}")
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
