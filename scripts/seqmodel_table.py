# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The tables of scripts/seqmodel_eval.py runs: python scripts/seqmodel_table.py OUT [OUT ...] [--rows] [--tag=TAG]"""
import json
import os
import sys


def main():
    rows = "--rows" in sys.argv
    tag = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--tag=")), "")
    for d in [a for a in sys.argv[1:] if not a.startswith("--")]:
        p = os.path.join(d, f"result{'_' + tag if tag else ''}.json")
        if not os.path.exists(p):
            print(d, "(no result yet)")
            continue
        r = json.load(open(p))
        print(f"== {r['pdb']} / EMD-{r['emdb']} at {r['resolution_a']} A: {r['fragments']} fragments; structures: "
              + "; ".join(f"{c['component'][:24]} {c.get('structure')} id {c.get('identity')} cov {c.get('coverage')}"
                          for c in r["components"]))
        for c in r["components"]:
            print(f"   {c['component'][:30]:30s} {c.get('fragments')} dropped {[x['ranges'] for x in c.get('dropped', [])]}"
                  f" low-pLDDT {c.get('n_removed_low')}")
        print(f"   {'order':12s} {'correct':>9s} {'wrong':>6s} {'res<3A':>7s} {'chains':>7s} {'CC_mask':>8s} {'Q':>6s} {'s':>6s}")
        for o, v in r["orders"].items():
            for stage in ("rigid", "morphed", "refined"):
                if stage not in v:
                    continue
                m = v[stage]
                lab = o if stage == "rigid" else f"  +{stage}"
                cm = m.get("cc_mask")
                q = m.get("q_mean")
                print(f"   {lab:12s} {str(v['correct']) + '/' + str(v['placeable']) if stage == 'rigid' else '':>9s} "
                      f"{v['wrong'] if stage == 'rigid' else '':>6} {m['residues_within_3a']:7.3f} "
                      f"{str(m['chains_placed']) + '/' + str(m['chains']):>7s} {cm if cm is None else round(cm, 3)!s:>8s} "
                      f"{q if q is None else round(q, 3)!s:>6s} {v['seconds'] if stage == 'rigid' else m.get('seconds', '')!s:>6}")
            if rows:
                for x in v["rows"]:
                    print("      ", x)
        if "baseline_whole_rigid" in r:
            m = r["baseline_whole_rigid"]
            print(f"   {'whole rigid':12s} {'':>9s} {'':>6s} {m['residues_within_3a']:7.3f} "
                  f"{str(m['chains_placed']) + '/' + str(m['chains']):>7s} {round(m.get('cc_mask') or 0, 3)!s:>8s} "
                  f"{round(m.get('q_mean') or 0, 3)!s:>6s} {m['seconds']:>6}")


if __name__ == "__main__":
    main()
