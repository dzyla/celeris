# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Held-out check of the detergent / lipid / heme entries (scripts/make_monomer_restraints.py LIPIDS_OWN): for each code, X-ray
entries (<= 3.2 A) that are NOT in the pinned list (monomer_entries.txt.gz) are measured with the same atom filters, and the
entry's bond / angle targets are compared with what those entries show: the rms difference of the targets from the held-out
mean, in A / degrees, next to the same for the CCD's ideal coordinates; and the share of held-out values within 3 sigma of the
entry. CPU; network (RCSB search, PDBj files).

    python scripts/lipid_library_heldout.py --work DIR --out RECORD.json [--max-entries 12]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_monomer_restraints as mm                      # noqa: E402
from public_record import public_arguments               # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-entries", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.work, "pdb"), exist_ok=True)
    os.makedirs(os.path.join(a.work, "ccd"), exist_ok=True)
    with gzip.open(mm.PINNED, "rt") as f:
        pinned = {ln.split()[1].upper() for ln in f if ln.strip() and not ln.startswith("#")}
    lib = json.load(gzip.open(os.path.join(mm.DATA, "monomers.json.gz"), "rt"))["monomers"]
    rows = []
    for code in mm.LIPIDS_OWN:
        cfg = dict(mm.SETS[code.lower()], res=3.2, rfree=0.32, max_entries=None)
        q = mm.set_query(cfg)
        r = mm._post("https://search.rcsb.org/rcsbsearch/v2/query", q) if True else {}
        ids = [x["identifier"].split("_")[0].upper() for x in r.get("result_set", [])]
        ids = [i for i in dict.fromkeys(ids) if i not in pinned][: a.max_entries]
        mm._get(f"{mm.PDBJ}/refdata/chem_comp/{code[-1]}/{code}/{code}.cif", os.path.join(a.work, "ccd", f"{code}.cif"), 0.1)
        c = mm.chain_form(mm.ccd(os.path.join(a.work, "ccd", f"{code}.cif")))
        top = mm.topology(c)
        tops = {code: dict(terms=mm._residue_terms(code, top, []))}
        vals: dict = {}
        files = 0
        for e in ids:
            p = os.path.join(a.work, "pdb", f"{e.lower()}.cif.gz")
            try:
                mm._get(f"{mm.PDBJ}/data/structures/divided/mmCIF/{e[1:3].lower()}/{e.lower()}.cif.gz", p, 0.1)
            except Exception:                     # noqa: BLE001
                continue
            v = mm.measure_file((p, (code.lower(),), {code.lower(): ["-"]}, tops))
            files += 1
            for k, x in v.items():
                if not k.startswith("_"):
                    vals.setdefault(k, []).extend(x)
        m = lib[code]
        n = m["atoms"]
        ideal = top["xyz"]
        db, di, inside, tot = [], [], 0, 0
        ddb, ddi = [], []
        for i, j, d, s in m["bonds"]:
            v = np.asarray(vals.get(f"{code}|b|{n[i]}|{n[j]}", []), float)
            if len(v) >= 5:
                db.append(float(np.median(v)) - d)
                ddb.append(float(np.median(v)) - mm._dist(ideal[n[i]], ideal[n[j]]))
                inside += int(np.sum(np.abs(v - d) <= 3 * s))
                tot += len(v)
        for i, j, k, d, s in m["angles"]:
            v = np.asarray(vals.get(f"{code}|a|{n[i]}|{n[j]}|{n[k]}", []), float)
            if len(v) >= 5:
                di.append(float(np.median(v)) - d)
                ddi.append(float(np.median(v)) - mm._angle(ideal[n[i]], ideal[n[j]], ideal[n[k]]))
                inside += int(np.sum(np.abs(v - d) <= 3 * s))
                tot += len(v)
        rms = lambda x: round(math.sqrt(float(np.mean(np.square(x)))), 4) if len(x) else None      # noqa: E731
        # the entry's targets against the CCD ideal geometry (all terms)
        ib = [d - mm._dist(ideal[n[i]], ideal[n[j]]) for i, j, d, s in m["bonds"]]
        ia = [d - mm._angle(ideal[n[i]], ideal[n[j]], ideal[n[k]]) for i, j, k, d, s in m["angles"]]
        rows.append(dict(code=code, heldout_entries=files, bond_terms=len(db), angle_terms=len(di),
                         entry_vs_heldout_bond_rmsd_a=rms(db), entry_vs_heldout_angle_rmsd_deg=rms(di),
                         ccd_vs_heldout_bond_rmsd_a=rms(ddb), ccd_vs_heldout_angle_rmsd_deg=rms(ddi),
                         heldout_values_within_3_sigma=round(inside / tot, 3) if tot else None,
                         entry_vs_ccd_bond_rmsd_a=rms(ib), entry_vs_ccd_angle_rmsd_deg=rms(ia)))
        print(rows[-1], flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(what="Held-out check of the detergent / lipid / heme restraint entries",
                       arguments=public_arguments(a), rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
