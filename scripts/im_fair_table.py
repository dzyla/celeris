# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""E3 table: every start (cryoSPARC's / Celeris's, per seed) and its refinement by both downstream programs, from each
case's e3_score.json (scripts/im_fair.py score). Half-map resolution of every refined map by ONE rule (the Sharpen
job's automatic mask of the halves, corrected masked FSC 0.143, sharpen.postprocess statistics) so that the
pre-registered "right" rule (map-model FSC 0.5 finer than 12 A and within 2 x the map's resolution) is applied to
both programs' maps alike.

    python scripts/im_fair_table.py OUT.json [--md OUT.md] [--record RECORD.json]   (IMFAIR_ROOT as im_fair.py; GPU)
    python scripts/im_fair_table.py OUT.json --record RECORD.json --from-table          (the public record from OUT.json)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import im_fair  # noqa: E402

RIGHT_A = 12.0


def halfres(h1f, h2f):
    import numpy as np
    from celeris.maputil import read_mrc
    from celeris.masks import auto_mask
    from celeris.sharpen import postprocess, SharpenSettings
    h1, apix = read_mrc(h1f)
    h2, _ = read_mrc(h2f)
    h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
    m, _ = auto_mask(h1, h2, apix)
    pp = postprocess(h1, h2, m, apix, SharpenSettings(local_res=False), statistics_only=True)
    return float(pp.get("resolution_a") or pp.get("res_0143_a") or float("nan"))


def classify(label):
    """(start, downstream): start = cs_<x> / im_s<k> / imd_s<k>; downstream = initial / Celeris / cryoSPARC."""
    if label.startswith("ref_"):
        return label[4:], "Celeris Refine3D"
    if label.startswith("cshomo_"):
        s = label[7:]
        return (s if s.startswith(("cs_", "im_", "imd_")) else f"cs_{s}"), "cryoSPARC homogeneous"
    return label, "initial map"


META = {"bgal": ("10204", "beta-galactosidase", "D2", "6CVM", "csbench"),
        "t20s": ("10025", "T20S proteasome", "D7", "3J9I", "csbench"),
        "hcn1": ("10081", "HCN1", "C4", "5U6O", "csbench"),
        "10025": ("10025", "T20S proteasome", "D7", "panel scoring model", "panel"),
        "10028": ("10028", "80S ribosome", "C1", "panel scoring model", "panel"),
        "10097": ("10097", "HA trimer, tilted", "C3", "panel scoring model", "panel"),
        "10216": ("10216", "apoferritin", "O", "panel scoring model", "panel"),
        "10345": ("10345", "integrin + 2 Fabs", "C1", "panel scoring model", "panel"),
        "10444": ("10444", "CALHM1", "C8", "panel scoring model", "panel"),
        "10671": ("10671", "CGRP receptor", "C1", "panel scoring model", "panel")}


def arm_of(case, start):
    if start.startswith("cs_panel"):
        return "invalid"
    if start.startswith("cs_"):
        return "cryoSPARC ab initio"
    if start.startswith("imd_"):
        return "Celeris InitialModel, defaults"
    return "Celeris InitialModel, source settings" + (
        " (non-default: 40 rounds, 1 start, from classes)" if META[case][4] == "csbench" else " (= defaults)")


def public_record(res):
    """The committed record (records/data/initial-model-fair.json): rows with their arm, per-case usable counts
    (right under both downstream refinements; a start one program refuses is counted as refused)."""
    out, summ = [], {}
    for case, rows in res.items():
        starts = {}
        for r in rows:
            r = dict(r, arm=arm_of(case, r["start"]), case=case)
            if isinstance(r.get("halfmap_res_a"), float):
                r["halfmap_res_a"] = round(r["halfmap_res_a"], 3)
            out.append(r)
            st_ = starts.setdefault(r["start"], {"arm": r["arm"]})
            st_[r["downstream"]] = r["right"] if r["downstream"] != "initial map" else r["mm_fsc05_a"]
        per = {}
        for v in starts.values():
            if v["arm"] == "invalid":
                continue
            c_ = per.setdefault(v["arm"], dict(n=0, right_celeris=0, right_cryosparc=0, usable=0, refused=0))
            c_["n"] += 1
            c, h = v.get("Celeris Refine3D"), v.get("cryoSPARC homogeneous")
            c_["refused"] += "Celeris Refine3D" not in v
            c_["right_celeris"] += bool(c)
            c_["right_cryosparc"] += bool(h)
            c_["usable"] += bool(c and h)
        summ[case] = per
    return dict(study="E3 initial-model-fair", celeris_tag="bench-2026-11-27 (records/benchmarks/benchmark-tag.md)",
                protocol="records/benchmarks/initial-model-fair.md", made_by="scripts/im_fair_table.py",
                rule=dict(right="refined map-model FSC 0.5 <= 12 A and <= 2 x half-map resolution",
                          halfmap_resolution="Celeris Sharpen automatic mask of the half maps, corrected masked FSC "
                                             "0.143 (one rule for both programs' maps; deviation 5)",
                          usable="refined right by both downstream programs"),
                sets={k: dict(empiar=v[0], name=v[1], sym=v[2], model=v[3], source=v[4]) for k, v in META.items()},
                summary=summ, rows=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--md")
    ap.add_argument("--record")
    ap.add_argument("--from-table", action="store_true")
    a = ap.parse_args()
    if a.from_table:
        json.dump(public_record(json.load(open(a.out))), open(a.record, "w"), indent=1)
        print("wrote", a.record)
        return
    import celeris as cel
    res = {}
    for case in im_fair.CASES:
        f = os.path.join(im_fair.proot(case), "e3_score.json")
        if not os.path.exists(f):
            continue
        sc = json.load(open(f))
        prj = cel.open(im_fair.proot(case))
        files = {}
        hp = os.path.join(im_fair.proot(case), "cs_homo.jsonl")
        if os.path.exists(hp):
            for l in open(hp):
                r = json.loads(l)
                files[r["name"]] = (r["h1"], r["h2"])
        rows = []
        for r in sc["rows"]:
            lab = r.get("label") or r.get("name")
            start, down = classify(lab)
            if start in ("cs_panel",) or lab == "ref_cs_panel":
                start = "cs_panel (invalid: imported in the wrong frame)"
            hr = None
            if down != "initial map":
                try:
                    if r.get("job"):
                        h1, h2, _ = prj.job(int(r["job"])).half_maps()
                        import tempfile
                        from celeris.maputil import write_mrc
                        t = tempfile.mkdtemp()
                        write_mrc(f"{t}/h1.mrc", h1, r["apix"]); write_mrc(f"{t}/h2.mrc", h2, r["apix"])
                        hr = halfres(f"{t}/h1.mrc", f"{t}/h2.mrc")
                    elif lab in files:
                        hr = halfres(*files[lab])
                except Exception as e:                       # noqa: BLE001
                    hr = f"n/a ({type(e).__name__})"
            mm = r.get("mm_fsc05_a")
            right = None
            if down != "initial map" and isinstance(hr, float) and mm is not None:
                right = bool(mm <= RIGHT_A and mm <= 2 * hr)
            rows.append(dict(label=lab, start=start, downstream=down, mm_fsc05_a=mm, mm_12_8=r.get("mm_12_8"),
                             mm_8_5=r.get("mm_8_5"), mm_5_4=r.get("mm_5_4"), mm_4_3_5=r.get("mm_4_3.5"),
                             hand_mirrored=r.get("hand_mirrored"), own_resolution_a=r.get("resolution_a"),
                             halfmap_res_a=hr, right=right))
        res[case] = rows
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    if a.md:
        L = []
        for case, rows in res.items():
            L.append(f"\n### {case}\n\n| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | "
                     "cryoSPARC homogeneous |\n|---|---|---|---|")
            starts = sorted({r["start"] for r in rows}, key=lambda s: (not s.startswith("cs_"), s))
            for st in starts:
                cell = {}
                for r in rows:
                    if r["start"] != st:
                        continue
                    mm = r["mm_fsc05_a"]
                    t = f"{mm:.2f}" if isinstance(mm, (int, float)) else "-"
                    b = r["mm_12_8"]
                    t += f" / {b:.2f}" if isinstance(b, (int, float)) else ""
                    if r["downstream"] != "initial map":
                        hr = r["halfmap_res_a"]
                        t += f"; half-map {hr:.2f} A" if isinstance(hr, float) else ""
                        t += {True: "; right", False: "; not right", None: ""}[r["right"]]
                    if r["hand_mirrored"]:
                        t += " (mirror)"
                    cell[r["downstream"]] = t
                L.append(f"| {st} | {cell.get('initial map', '-')} | {cell.get('Celeris Refine3D', '-')} | "
                         f"{cell.get('cryoSPARC homogeneous', '-')} |")
        open(a.md, "w").write("\n".join(L) + "\n")
    if a.record:
        json.dump(public_record(res), open(a.record, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
