# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Celeris's interface analysis (celeris/interfaces.py) against fastPISA's own output on the same PDB files.

    FASTPISA_SASA_BACKEND=python PYTHONPATH=<fastPISA clone> python scripts/interfaces_vs_fastpisa.py --reference DIR 1brs ...
    python scripts/interfaces_vs_fastpisa.py DIR 1brs 1vfb 1aay 1ktz 1a3n 4ins

DIR holds <id>.pdb and <id>.json, the latter fastPISA's numbers for that file: per interface label, area, dg, p, css,
nhb, nsb, nss, residues [[label, seq, name, bsa, dg], ...], bonds {hbond / salt_bridge / disulfide: [[chain1, seq1,
atom1, chain2, seq2, atom2], ...]}, contact_map [[chain1, seq1, chain2, seq2, dominant], ...] (fastPISA run with
FASTPISA_SASA_BACKEND=python, its reference surface engine; celeris/interfaces.py ports that engine from our
earlier fastPISA). Prints per interface both sets of numbers and the agreement: area and dG differences, interface residue sets (Jaccard), H-bond / salt-bridge atom pairs
(precision / recall of ours against fastPISA's), residue-pair contact map identity. --reference writes the <id>.json
files with fastPISA itself (its tests/data/reference/pdb holds the PDB files).

fastPISA 0.5.0: 35 / 35 interfaces of the six entries, area relative error median 6e-6 (max 1.3e-3: its
output rounding on a 6 A^2 interface), dG max 0.005 kcal/mol, H-bond pairs 191 / 191, salt bridges 52 / 52, contact-map
residue pairs with the same dominant class 920 / 920; an eight-chain 6KFH model (20,840 atoms): 8 / 8, 61 / 61 H-bonds,
34 / 34 salt bridges, 603 / 603 contact-map pairs; 3.2 s here vs 10.6 s for fastPISA's python engine (1.7 s FreeSASA).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from celeris import interfaces as ifc          # noqa: E402
from celeris import modelval as mv             # noqa: E402


def _pairs(rows):
    return {tuple(sorted([(str(r[0]), str(r[1]).strip(), r[2]), (str(r[3]), str(r[4]).strip(), r[5])])) for r in rows}


def main(d, ids):
    tot = dict(n=0, matched=0, area_err=[], dg_err=[], jac=[], hb=[0, 0, 0], sb=[0, 0, 0], cm=[0, 0])
    for e in ids:
        ref = json.load(open(os.path.join(d, f"{e}.json")))
        t0 = time.perf_counter()
        r = ifc.analyze(mv.read_model(os.path.join(d, f"{e}.pdb")), dev="cpu")
        dt = time.perf_counter() - t0
        A = r["_atoms"]
        ours = {f["label"]: f for f in r["interfaces"]}
        print(f"\n{e}: {A.n} atoms, ours {len(ours)} interfaces in {dt:.2f} s (fastPISA python {ref['seconds']:.2f} s), "
              f"fastPISA {len(ref['interfaces'])}")
        for f0 in ref["interfaces"]:
            tot["n"] += 1
            lab = f0["label"]
            f = ours.get(lab) or ours.get(" + ".join(lab.split(" + ")[::-1]))
            if f is None:
                print(f"  {lab}: MISSING here")
                continue
            tot["matched"] += 1
            ra = {(str(x[0]), str(x[1]).strip()) for x in f0["residues"]}
            rb = {(f["labels"][r_["side"] - 1], r_["seq"]) for r_ in f["residues"] if r_["bsa"] > 0}
            jac = len(ra & rb) / max(1, len(ra | rb))
            hb_ref = _pairs(f0["bonds"]["hbond"])
            sb_ref = _pairs(f0["bonds"]["salt_bridge"])

            def mine(kind):
                return _pairs([[A.chain[b["a1"]], A.seq[b["a1"]], b["n1"], A.chain[b["a2"]], A.seq[b["a2"]], b["n2"]]
                               for b in f["bonds"] if b["kind"] == kind])
            hb, sb = mine("hbond"), mine("salt_bridge")
            for k, (a, b) in (("hb", (hb, hb_ref)), ("sb", (sb, sb_ref))):
                tot[k][0] += len(a & b)
                tot[k][1] += len(a)
                tot[k][2] += len(b)
            cm_ref = {tuple(sorted([(str(x[0]), str(x[1])), (str(x[2]), str(x[3]))])) + (x[4],) for x in f0["contact_map"]}
            cm = set()
            for c in f["contact_map"]:
                a_, b_ = c["r1"].split(":"), c["r2"].split(":")
                cm.add(tuple(sorted([(a_[0], a_[1]), (b_[0], b_[1])])) + (c["dominant"],))
            tot["cm"][0] += len(cm & cm_ref)
            tot["cm"][1] += len(cm | cm_ref)
            tot["area_err"].append(abs(f["area"] - f0["area"]) / max(f0["area"], 1e-9))
            tot["dg_err"].append(abs(f["dg"] - f0["dg"]))
            tot["jac"].append(jac)
            print(f"  {lab:24s} area {f['area']:8.2f} vs {f0['area']:8.2f}  dG {f['dg']:7.2f} vs {f0['dg']:7.2f}  "
                  f"P {f['p_value']:.3f} vs {f0['p']:.3f}  CSS {f['css']:.3f} vs {f0['css']:.3f}  "
                  f"HB {f['n_hbonds']} vs {f0['nhb']}  SB {f['n_salt_bridges']} vs {f0['nsb']}  SS {f['n_disulfides']} vs "
                  f"{f0['nss']}  res J {jac:.3f}  contact map {len(cm & cm_ref)}/{len(cm | cm_ref)}")
        extra = set(ours) - {f0["label"] for f0 in ref["interfaces"]} - {" + ".join(f0["label"].split(" + ")[::-1]) for f0 in ref["interfaces"]}
        if extra:
            print(f"  only here: {sorted(extra)}")
    import numpy as np
    print(f"\n{tot['matched']} / {tot['n']} interfaces found; area relative error median {np.median(tot['area_err']):.2e} "
          f"max {np.max(tot['area_err']):.2e}; dG |error| median {np.median(tot['dg_err']):.3f} max "
          f"{np.max(tot['dg_err']):.3f} kcal/mol; residue sets Jaccard min {np.min(tot['jac']):.3f}; H-bond pairs "
          f"{tot['hb'][0]} shared / {tot['hb'][1]} ours / {tot['hb'][2]} fastPISA; salt bridges {tot['sb'][0]} / "
          f"{tot['sb'][1]} / {tot['sb'][2]}; contact-map residue pairs with the same class {tot['cm'][0]} / {tot['cm'][1]}")


def reference(d, ids):
    """<id>.json from fastPISA itself (importable: PYTHONPATH at a clone; FASTPISA_SASA_BACKEND=python for its reference
    surface engine)."""
    from fastpisa.core import run_core
    for e in ids:
        t0 = time.time()
        st = run_core(os.path.join(d, f"{e}.pdb"), mode="combined")
        rows = []
        for f in st.interfaces:
            res = [[m.get("chain_id"), str(m["residue_seq_ids"][j]) + (m["residue_ins_codes"][j] or ""), nm,
                    m["buried_surface_areas"][j], m["solvation_energies"][j]]
                   for m in f.molecules for j, nm in enumerate(m.get("residue_label_comp_ids", []))
                   if m["buried_surface_areas"][j] > 0]
            # (residue numbers with their insertion codes, as celeris/interfaces.py holds them: without, an
            # antibody's 100A .. 100K were one residue 100 here and every pair on them read as a disagreement)
            bonds = {k: sorted([[c.atom1_chain, f"{c.atom1_seq}{c.atom1_icode or ''}", c.atom1_name.strip(),
                                 c.atom2_chain, f"{c.atom2_seq}{c.atom2_icode or ''}", c.atom2_name.strip()]
                                for c in f.contacts if c.has_bond_type(k)])
                     for k in ("hbond", "salt_bridge", "disulfide")}
            rows.append(dict(label=f.label, area=f.interface_area, dg=f.solvation_energy, p=f.p_value, css=f.css,
                             nhb=f.number_hydrogen_bonds, nsb=f.number_salt_bridges, nss=f.number_disulfide_bonds,
                             residues=res, bonds=bonds,
                             contact_map=[[c["residue_1_chain"], f"{c['residue_1_seq']}{c.get('residue_1_icode') or ''}",
                                           c["residue_2_chain"], f"{c['residue_2_seq']}{c.get('residue_2_icode') or ''}",
                                           c["dominant_interaction"]] for c in f.contact_map]))
        with open(os.path.join(d, f"{e}.json"), "w") as fo:
            json.dump(dict(seconds=time.time() - t0, interfaces=rows), fo)
        print(e, len(rows), "interfaces")


if __name__ == "__main__":
    if sys.argv[1] == "--reference":
        reference(sys.argv[2], sys.argv[3:])
    else:
        main(sys.argv[1], sys.argv[2:])
