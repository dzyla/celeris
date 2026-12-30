# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The held-out ligand panel of the LigandRestraints evaluation: public cryo-EM entries (RCSB search) with a map of
2.5 - 4.0 A and a drug-like non-polymer ligand the restraint library (geostd) has no entry of.

    python scripts/ligand_panel_select.py --out DIR [--per-class 40] [--n 36]

Steps: RCSB full-text searches for the classes (GPCR + small molecule, kinase / enzyme inhibitor, amyloid, antibody -
antigen; each restricted to electron microscopy, 2.5 - 4.0 A, at least one non-polymer entity), GraphQL for the entries'
non-polymer components (SMILES, formula, chemical type, EMDB id), the filters (library has no entry of the code; not an
ion, buffer, lipid, sugar, cofactor of the common groups; 14 - 60 heavy atoms; no metal; one EMDB map; a SMILES RDKit
reads), then one ligand per entry and per component code, the classes in turn until n are chosen. Writes DIR/panel.json
(private: the entry ids stay here; records quote anonymous case IDs LR01 ...) and DIR/candidates.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL = "https://data.rcsb.org/graphql"
CLASSES = (("gpcr", "G protein-coupled receptor agonist antagonist"), ("gpcr", "GPCR G protein complex ligand"), ("kinase", "kinase inhibitor"),
           ("enzyme", "enzyme inhibitor complex"), ("amyloid", "amyloid fibril"), ("antibody", "antibody Fab antigen complex"))
QUERY = """query($ids:[String!]!){ entries(entry_ids:$ids){ rcsb_id struct{title} struct_keywords{pdbx_keywords text}
 rcsb_entry_info{resolution_combined} rcsb_entry_container_identifiers{emdb_ids}
 nonpolymer_entities{ pdbx_entity_nonpoly{comp_id} rcsb_nonpolymer_entity_container_identifiers{auth_asym_ids}
  nonpolymer_comp{ chem_comp{id type formula formula_weight} rcsb_chem_comp_descriptor{SMILES} } } } }"""
ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")
METAL = set("LI BE NA MG AL K CA SC TI V CR MN FE CO NI CU ZN GA RB SR Y ZR MO RU RH PD AG CD IN SN CS BA LA W RE OS IR PT AU HG TL PB".split())


def _post(url, body):
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    b = urllib.request.urlopen(r, timeout=120).read()
    return json.loads(b) if b else {}


def search(text, rows):
    nodes = [{"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.experimental_method", "operator": "exact_match", "value": "EM"}},
             {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "range", "value": {"from": 2.5, "to": 4.0, "include_lower": True, "include_upper": True}}},
             {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "greater_or_equal", "value": 1}},
             {"type": "terminal", "service": "full_text", "parameters": {"value": text}}]
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes},
         "request_options": {"paginate": {"start": 0, "rows": rows}, "sort": [{"sort_by": "score", "direction": "desc"}]},
         "return_type": "entry"}
    return [x["identifier"] for x in _post(SEARCH, q).get("result_set", [])]


def heavy_atoms(formula):
    n, metal = 0, False   # (a metal, or phosphorus: nucleotides and phosphates are not the drug-like ligands of this panel)
    for el, k in ELEMENT.findall(formula or ""):
        c = int(k or 1)
        if el.upper() in METAL or el == "P":
            metal = True
        if el != "H":
            n += c
    return n, metal


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--n", type=int, default=36)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from celeris import ligandreport as lrep
    from celeris import restraints as rs
    from celeris import ligandcif as lc
    Chem, _ = lc._rdkit()
    cands = {}
    for cls, text in CLASSES:
        ids = search(text, a.per_class)
        for i in range(0, len(ids), 40):
            for e in _post(GRAPHQL, {"query": QUERY, "variables": {"ids": ids[i:i + 40]}})["data"]["entries"] or []:
                emdb = (e["rcsb_entry_container_identifiers"] or {}).get("emdb_ids") or []
                if len(emdb) != 1:
                    continue
                for ne in e.get("nonpolymer_entities") or []:
                    cc = (ne["nonpolymer_comp"] or {}).get("chem_comp") or {}
                    code = ((ne["pdbx_entity_nonpoly"] or {}).get("comp_id") or "").upper()
                    smi = ((ne["nonpolymer_comp"] or {}).get("rcsb_chem_comp_descriptor") or {}).get("SMILES")
                    n, metal = heavy_atoms(cc.get("formula"))
                    if not code or not smi or metal or not 14 <= n <= 60 or "non-polymer" not in (cc.get("type") or "").lower():
                        continue
                    if code in lrep.COMMON or rs.monomer_of(code) is not None or Chem.MolFromSmiles(smi) is None:
                        continue
                    chains = (ne["rcsb_nonpolymer_entity_container_identifiers"] or {}).get("auth_asym_ids") or []
                    cands.setdefault((cls, e["rcsb_id"], code), dict(
                        cls=cls, pdb=e["rcsb_id"], emdb=emdb[0], code=code, smiles=smi, heavy=n, chains=chains,
                        resolution=(e["rcsb_entry_info"]["resolution_combined"] or [None])[0], title=e["struct"]["title"]))
    out = list(cands.values())
    with open(os.path.join(a.out, "candidates.json"), "w") as f:
        json.dump(out, f, indent=1)
    by = {c: [x for x in out if x["cls"] == c] for c in dict.fromkeys(c for c, _ in CLASSES)}
    panel, used_codes, used_pdb = [], set(), set()
    k = 0
    while len(panel) < a.n and any(by.values()):
        for c in by:
            while by[c]:
                x = by[c].pop(0)
                if x["code"] in used_codes or x["pdb"] in used_pdb:
                    continue
                panel.append(x)
                used_codes.add(x["code"])
                used_pdb.add(x["pdb"])
                break
            if len(panel) >= a.n:
                break
    for i, x in enumerate(panel, 1):
        x["case"] = f"LR{i:02d}"
    with open(os.path.join(a.out, "panel.json"), "w") as f:
        json.dump(panel, f, indent=1)
    print(len(out), "candidates;", len(panel), "chosen:", {c: sum(x["cls"] == c for x in panel) for c in by})


if __name__ == "__main__":
    main()
