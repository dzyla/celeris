# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""E1 tables from the record (records/data/heldout-refine.json, scripts/heldout_refine.py record): per set and
program the three seeds' band-1 map-model FSC in the common mask (the primary score), the same in the model mask,
band 2, relion_postprocess resolution in the common mask, and run time; then the frozen reading rule per pair
("ahead" when the worst seed beats the other program's best seed in band 1, common mask).

    python scripts/heldout_table.py RECORD.json [--md OUT.md]
"""
import argparse
import json
import statistics as st

PROGS = ("Celeris", "RELION", "cryoSPARC")
# (set, program): why its maps are tabled but not read against the others (recorded deviations)
NOT_READ = {("cnga1", "cryoSPARC"): "inputs not equal: cryoSPARC's Import Particles left the optics group's anisotropic "
            "magnification, beam tilt and odd / even Zernike terms at zero (fields anisomag, tilt_A, trefoil_A, tetra_A)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("--md")
    a = ap.parse_args()
    rec = json.load(open(a.record))
    sets = {s["key"]: s for s in rec["sets"]["sets"]}
    rows = [r for r in rec["rows"] if r.get("program") and r.get("status") == "finished" and not r.get("superseded")]
    L, summary = [], {}
    for key, sc in rec["scores"].items():
        s = sets[key]
        per = {}
        for name, m in sc["maps"].items():
            prog, seed = name.rsplit(" seed ", 1)
            do = m.get("dock_once") or {}
            pp = m.get("relion_postprocess") or {}
            r = [x for x in rows if x["set"] == key and x["program"] == prog and int(x["seed"]) == int(seed)]
            per.setdefault(prog, []).append(dict(
                seed=int(seed), b1c=do.get("map_model_band_mean_common_mask"), b1m=do.get("map_model_band_mean"),
                b1p=m.get("map_model_band_mean_common_mask"),           # per-map docking (each map its own placement)
                b2c=do.get("map_model_band2_mean_common_mask"), mm05=do.get("map_model_masked_05_a"),
                res=pp.get("relion_postprocess_res_a"), resi=pp.get("relion_postprocess_interp_a"),
                wall=(r[-1].get("job_seconds") or r[-1].get("wall_s")) if r else None,
                gpu=(r[-1].get("gpu") or ",".join(r[-1].get("gpus") or [])[:40]) if r else None))
        L.append(f"\n### {s['empiar']} {s['name']} ({s['sym']}; band 1 {s['band'][0]}-{s['band'][1]} A, "
                 f"band 2 {s['band2'][0]}-{s['band2'][1]} A)\n")
        L.append("| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | Band 1, common mask, docked per map | "
                 "Band 1, model mask | Band 2, common mask | Map-model FSC 0.5 (A) | relion_postprocess (A) | "
                 "Time per run (s) |")
        L.append("|---|---|---|---|---|---|---|---|")

        def fmt(v, f=".3f"):
            return "-" if v is None else format(v, f)
        for prog in sorted(per, key=lambda p: (p not in PROGS, PROGS.index(p) if p in PROGS else 9, p)):
            xs = sorted(per[prog], key=lambda x: x["seed"])
            L.append(f"| {prog} | {' / '.join(fmt(x['b1c']) for x in xs)} | {' / '.join(fmt(x['b1p']) for x in xs)} | "
                     f"{' / '.join(fmt(x['b1m']) for x in xs)} | "
                     f"{' / '.join(fmt(x['b2c']) for x in xs)} | {' / '.join(fmt(x['mm05'], '.2f') for x in xs)} | "
                     f"{' / '.join(fmt(x['res'], '.2f') for x in xs)} | "
                     f"{' / '.join(fmt(x['wall'], '.0f') for x in xs)} |")
        verdict = {}
        for i, p in enumerate(PROGS):
            for q in PROGS[i + 1:]:
                if p not in per or q not in per:
                    continue
                why = NOT_READ.get((key, p)) or NOT_READ.get((key, q))
                if why:
                    verdict[f"{p} vs {q}"] = dict(verdict="not read", median_diff=None, why=why)
                    continue
                def call(key_):
                    vp = [x[key_] for x in per[p] if x[key_] is not None]
                    vq = [x[key_] for x in per[q] if x[key_] is not None]
                    if not vp or not vq:
                        return None, None
                    v = f"{p} ahead" if min(vp) > max(vq) else (f"{q} ahead" if min(vq) > max(vp) else
                                                               "within the spread")
                    return v, round(st.median(vp) - st.median(vq), 4)
                v1, d1 = call("b1c")
                v2, d2 = call("b1p")
                if v1 is None:
                    continue
                # amendment 12: ahead only when ahead under both placements (docked once, docked per map)
                v = v1 if v1 == v2 else "within the spread"
                verdict[f"{p} vs {q}"] = dict(verdict=v, median_diff=d1, dock_once=v1, per_map=v2, median_diff_per_map=d2)
        summary[key] = dict(medians={p: st.median([x["b1c"] for x in per[p] if x["b1c"] is not None])
                                     for p in per if any(x["b1c"] is not None for x in per[p])}, pairs=verdict)
        L.append("\nReading (band 1, common mask, ahead under both placements): " + "; ".join(
            f"{k}: {v['verdict']}" + (f" (median difference {v['median_diff']:+.3f} docked once, "
                                      f"{v['median_diff_per_map']:+.3f} per map; {v['dock_once']} / {v['per_map']})"
                                      if v.get("median_diff") is not None else "") for k, v in verdict.items()))
        for (k2, prog), why in NOT_READ.items():
            if k2 == key:
                L.append(f"\n{prog} on this set: {why}.")
    tally = {}
    for key, v in summary.items():
        for pair, d in v["pairs"].items():
            t = tally.setdefault(pair, {})
            t[d["verdict"]] = t.get(d["verdict"], 0) + 1
    L.append("\n### Across sets\n")
    for pair, t in tally.items():
        L.append(f"- {pair}: " + ", ".join(f"{k} {n}" for k, n in sorted(t.items())))
    if a.md:
        open(a.md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    json.dump(dict(summary=summary, tally=tally), open(a.record.replace(".json", "_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
