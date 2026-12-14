# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The clash score Celeris reports (modelgeom.clashes: MolProbity's all-atom clashscore, hydrogens placed and contacts
counted by modelh) against the clashscore of the wwPDB validation report (MolProbity) of the same deposited entries.

    python scripts/clashscore_vs_wwpdb.py --dir /scratch/wwpdb 1EJG 1UBQ 6CVM ... [--json out.json]

Per entry: resolution, the report's clashscore, ours (clashes, atoms counted, hydrogens placed, seconds), and the
quick heavy-atom contacts per 1000 heavy atoms (modelgeom.heavy_contacts: not a clashscore, printed to show it is none).
Then Pearson r, the median and the largest difference over the entries. The model is read as the reports' is: the
first model, every conformer (what modelval.report's summary gives and MolProbity counts); the residue table's one
conformer (modelval.one_conformer) is printed beside it.

Measured (26 entries, 0.48 - 4.2 A, 13 X-ray and 13 cryo-EM: 1EJG 3NIR 1CRN 1UBQ 2LZM 1AKE 4HHB 1IGT 1STP 8T0B 5A1A
6CVM 6KFH 6SAE 6N4B 5U6O 3J5P 6VXX 7K00 7A4M 1TIM 3PQR 6NB6 5XNL 6Z6U 7KKL): MEASURED below.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from celeris import modelgeom as mg  # noqa: E402
from celeris import modelval as mv  # noqa: E402

MEASURED = """
Every conformer counted (as the reports and modelval.report's summary do), the 26 entries above:
  Pearson r 0.9918 (Spearman 0.997; without 4HHB r 0.9971), median difference 0.00, median |difference| 0.06,
  20 of 26 within 0.5, 23 within 1.0. Outside 1.0: 4HHB 174.29 vs 142.32 (a 1984 model: CA-C bonds of 1.75 A exceed
  Probe's bond limit of covalent radii + 0.2 A, so pairs inside a residue are not excluded), 3NIR 16.57 vs 26.37
  (two residue types at one position), 5XNL 7.45 vs 9.93 (chlorophyll hydrogens: Reduce's dictionary has none).
  One conformer only (the residue table's): 1EJG 0.00 vs 1.15, 7A4M 1.08 vs 2.61, 6Z6U 2.41 vs 4.17, 1AKE 4.71 vs 4.96.
  Clash lists against the reports' own (pairs by chain, residue number, atom name): 1IGT 446 common of our 456 and
  their 460; 1AKE 31 of 32 and 32; 6Z6U (one conformer) 160 of 160, their other 134 in alternate conformers.
  Seconds (one CPU process): 0.2 - 2 below 8,000 atoms, 7 for 20,504 (1IGT), 14 for 64,060 (6CVM), 79 for 237,062 (7K00).
The heavy-atom "clash score" reported before (Bondi radii, O 1.52 A; heavy atoms only) on the same entries: r 0.946,
Spearman 0.651, median |difference| 4.5, 7 of 26 within 1.0 (1EJG 15.29 vs 1.15, 6VXX 4.56 vs 0.81, 5A1A 2.19 vs
14.27, 6NB6 7.10 vs 1.25).
"""


def report_entry(pid: str, d: str) -> dict:
    p = os.path.join(d, f"{pid.lower()}_validation.xml")
    if not os.path.exists(p):
        u = f"https://files.rcsb.org/pub/pdb/validation_reports/{pid.lower()[1:3]}/{pid.lower()}/{pid.lower()}_validation.xml.gz"
        with urllib.request.urlopen(u, timeout=120) as r:
            open(p, "wb").write(gzip.decompress(r.read()))
    return dict(ET.parse(p).getroot().find("Entry").attrib)


def measure(pid: str, d: str) -> dict:
    e = report_entry(pid, d)
    full = mv.read_model(mv.fetch_model(pid, d, log=lambda *x: None))
    t0 = time.perf_counter()
    c = mg.clashes(full, mg.residues(full))            # every conformer, as modelval.report's summary and MolProbity
    secs = time.perf_counter() - t0
    m = mv.one_conformer(full)
    r = mg.residues(m)
    one = mg.clashes(m, r) if mv.alternate_residues(full) else c
    h = mg.heavy_contacts(m, r)
    res = e.get("PDB-resolution") or e.get("EMDB-resolution")
    return dict(id=pid, resolution=None if res in (None, "NotAvailable") else float(res), wwpdb=float(e["clashscore"]),
                ours=c["score"], kind=c["kind"], clashes=c["count"], atoms=c.get("atoms"), hydrogens=c.get("hydrogens"),
                seconds=round(secs, 1), alternate_residues=int(mv.alternate_residues(full)), one_conformer=one["score"],
                heavy_contacts=h["count"], heavy_per_1000=h["score"])


def statistics(rows: list) -> dict:
    a, b = np.array([x["wwpdb"] for x in rows]), np.array([x["ours"] for x in rows])
    d = b - a
    return dict(n=len(rows), r=round(float(np.corrcoef(a, b)[0, 1]), 4), median_difference=round(float(np.median(d)), 3),
                median_abs_difference=round(float(np.median(np.abs(d))), 3), max_abs_difference=round(float(np.abs(d).max()), 2),
                within_1=int((np.abs(d) <= 1.0).sum()),
                r_heavy=round(float(np.corrcoef(a, np.array([x["heavy_per_1000"] for x in rows]))[0, 1]), 4))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    os.makedirs(a.dir, exist_ok=True)
    rows = []
    for pid in a.ids:
        try:
            x = measure(pid, a.dir)
        except Exception as ex:  # noqa: BLE001
            print(f"{pid}: failed ({type(ex).__name__}: {ex})", flush=True)
            continue
        rows.append(x)
        print(f"{pid}  {x['resolution']} A  wwPDB {x['wwpdb']:7.2f}  ours {x['ours']:7.2f} ({x['kind']}; {x['clashes']} clashes, "
              f"{x['atoms']} atoms, {x['hydrogens']} H, {x['seconds']} s; one conformer {x['one_conformer']:.2f})  heavy-atom contacts {x['heavy_contacts']} "
              f"({x['heavy_per_1000']} per 1000 heavy atoms)", flush=True)
    st = statistics(rows) if len(rows) > 2 else {}
    print(st)
    if a.json:
        json.dump(dict(entries=rows, statistics=st), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
