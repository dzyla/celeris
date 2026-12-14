# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Low-density report and the misplacement flag on the residue-trim benchmark's runs (records/benchmarks/
residue-trim.md, "Report instead of trimming"): per entry and per chain, the share of the refined model's protein
residues in low-density stretches (lowdensity.DEFAULT_RULE: backbone density < 0.2 of the model's median above solvent,
runs >= 5) and the C-alpha RMSD to the deposited model over the positions both have.

    python scripts/residue_trim_misplace.py table --list L.json --data DATA --out OUT --split dev   > dev_table.json
    python scripts/residue_trim_misplace.py score --table T.json --entry-share S --chain-share C --chain-min N
"""
import argparse
import json
import sys

import numpy as np

import residue_trim_benchmark as R
import modelrefine_heldout as hm


def table(a):
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    from celeris import lowdensity as rt
    L = json.load(open(a.list))
    out = []
    for e in L["entries"]:
        if e["split"] != a.split:
            continue
        pid = e["pdb"]
        rec = json.load(open(f"{a.out}/runs/{pid}_after.json"))
        if rec.get("error"):
            continue
        T = json.load(open(f"{a.out}/features/{pid}.json"))["refined"]
        F = R._arrays(T)
        low = rt.trim_mask(F, rt.DEFAULT_RULE)
        info, _L = R._labels(a, pid)
        dep = hm.first_conformer(mv.read_cif(f"{a.data}/{pid}.cif"))
        rd = mg.residues(dep)
        ca = mg._atoms(dep, rd, ("CA",))["CA"]
        dk = info["dep_keys"]
        dca = {}
        for i, (c, n) in enumerate(zip(rd["chain"].astype(str), rd["num"].astype(str))):
            p_ = dk.get(c, {}).get(n)
            if p_ is not None and ca[i] >= 0:
                dca[(c, int(p_))] = dep.xyz[ca[i]]
        m = mv.read_model(rec["fitted"])
        r2 = mg.residues(m)
        c2 = mg._atoms(m, r2, ("CA",))["CA"]
        d2 = {}
        for i, (c, n) in enumerate(zip(r2["chain"].astype(str), mg.resnum_int(r2["num"]))):
            if c2[i] >= 0 and (c, int(n)) in dca:
                d2[(c, int(n))] = float(np.linalg.norm(m.xyz[c2[i]] - dca[(c, int(n))]))
        prot = F["protein"]
        ss = np.isin(F["ss"], ("H", "S")) & prot
        bad = F["dens_rel"] < 0.2
        conf = np.asarray(F["plddt"], float) >= 70
        runs = rt.trimmed_runs(F, low)
        long_ = np.zeros(len(low), bool)
        for r_ in runs:
            if r_["residues"] >= 20:
                long_ |= (F["chain"] == r_["chain"]) & (F["num"] >= r_["first"]) & (F["num"] <= r_["last"])
        chains = []
        for ch in dict.fromkeys(F["chain"][prot]):
            s = prot & (F["chain"] == ch)
            d = [v for (c, _n), v in d2.items() if c == ch]
            chains.append(dict(chain=str(ch), residues=int(s.sum()), low=int((low & s).sum()),
                               share=round(float((low & s).sum() / max(1, s.sum())), 4),
                               ss_res=int((ss & s).sum()), ss_low=int((low & ss & s).sum()),
                               conf_share=round(float((low & conf & s).sum() / max(1, (conf & s).sum())), 4),
                               long_share=round(float((long_ & s).sum() / max(1, s.sum())), 4),
                               med_dens=round(float(np.nanmedian(F["dens_rel"][s])), 3),
                               ss_share=round(float((low & ss & s).sum() / max(1, (ss & s).sum())), 4),
                               ss_bad_share=round(float((bad & ss & s).sum() / max(1, (ss & s).sum())), 4),
                               ca_rmsd=round(float(np.sqrt(np.mean(np.square(d)))), 2) if d else None,
                               far_share=round(float(np.mean(np.asarray(d) > 5.0)), 3) if d else None))
        d = list(d2.values())
        out.append(dict(pdb=pid, res=e["res"], residues=int(prot.sum()), low=int((low & prot).sum()),
                        share=round(float((low & prot).sum() / max(1, prot.sum())), 4),
                        ss_share=round(float((low & ss).sum() / max(1, ss.sum())), 4),
                        ss_bad_share=round(float((bad & ss).sum() / max(1, ss.sum())), 4),
                        ca_rmsd=round(float(np.sqrt(np.mean(np.square(d)))), 2) if d else None,
                        far_share=round(float(np.mean(np.asarray(d) > 5.0)), 3) if d else None, chains=chains))
        o = out[-1]
        print(pid, "entry share", o["share"], "ss", o["ss_share"], "rmsd", o["ca_rmsd"], "far", o["far_share"], file=sys.stderr)
        for c in o["chains"]:
            print("   ", c["chain"], c["residues"], "share", c["share"], "conf", c["conf_share"], "long", c["long_share"],
                  "med", c["med_dens"], "rmsd",
                  c["ca_rmsd"], "far", c["far_share"], file=sys.stderr, flush=True)
    json.dump(out, sys.stdout, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("table",))
    p.add_argument("--list", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="dev")
    a = p.parse_args()
    table(a)


if __name__ == "__main__":
    main()
