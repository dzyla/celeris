# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Movies to a map without a class choice, amendment 1 (records/benchmarks/auto-chain.md, section 2):
every final map scored again under the loosened correctness rule, by one scorer for Celeris and RELION maps alike.

    python scripts/autochain_rescore.py score SET --runs RUNS --out OUT.json [--relion NAME=h1,h2,RES[,NYQ] ...]
                                              [--against SET2] [--no-celeris] [--deposited]
    python scripts/autochain_rescore.py table OUT_DIR [--md OUT.md]
    python scripts/autochain_rescore.py verdicts OUT_DIR --runs RUNS [--relion-dir DIR] [--md OUT.md] [--json OUT.json]

RUNS is the first study's runs folder (RUNS/<set>.json + RUNS/<set>/ = the Celeris project and panel_config.json).
--against SET2 scores SET's route-A map against SET2's deposited map and model (a negative control of the fold test).
--deposited adds the deposited map itself scored against its own model (a calibration row: halves = the map).

Per map (half maps h1, h2 at apix; reported = the program's own resolution):
  fold  the deposited map aligned onto the half maps' average (voltools.align_maps at 8 A, both hands, global); both
        maps low-passed to 8 A (raised-cosine edge, 2 shells); Pearson correlation in a soft mask around the deposited
        model as docked below (atoms + FOLD_RADIUS_A, cosine edge FOLD_SOFT_A) = cc8_model; also over the whole box
        (cc8_box, context only). When the deposited map fits the mirror image, our maps are mirrored before the rest
        (a mirrored map is not wrong: both hands are scored and the better one kept).
  model the deposited model docked into the average: denmod_eval.dock and modelfit's global search at 8 A (and at the
        reported resolution when coarser); the placement with the higher CC_mask is kept. Map-model FSC in the model mask
        (modelval: atoms + 3 A, cosine edge 3 A); its 0.5 crossing by panel_run.sustained_crossing read from the first
        shell (mm05_first, the first study's reading on its fitmodel path) and from the 20 A shell inward (mm05_20);
        band means.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

FOLD_RES_A = 8.0
FOLD_RADIUS_A = 4.0
FOLD_SOFT_A = 4.0
FLOOR_A = 20.0           # mm05_20: shells coarser than this are not read
BANDS = ((8, 5), (5, 4), (4, 3.5), (3.5, 3.0))
# the deposited maps' own resolutions (EMDB, author-stated; for the calibration rows)
EMDB_RES = {"betagal": 1.9, "t20s": 2.8, "10028": 3.2, "10345": 3.51, "10444": 2.66}
ROUTES = ("A", "B1", "B2", "B3", "R", "C")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _np(v):
    import numpy as np
    return np.asarray(v.cpu() if hasattr(v, "cpu") else v, np.float32)


def pearson(a, b, w=None):
    import numpy as np
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    w = np.ones_like(a) if w is None else np.asarray(w, np.float64).ravel()
    s = w.sum()
    ma, mb = (w * a).sum() / s, (w * b).sum() / s
    da, db = a - ma, b - mb
    return float((w * da * db).sum() / np.sqrt((w * da * da).sum() * (w * db * db).sum()))


def references(cfg, model_dir):
    """(model without waters, deposited map, its apix) of a set's panel_config."""
    import numpy as np
    import celeris as cel
    import panel_run as pr
    from celeris import modelval
    from celeris.maputil import read_mrc
    os.makedirs(model_dir, exist_ok=True)
    m = cfg["model"]
    if m.endswith(".gz"):
        m = pr._gunzip(m, model_dir)
    model = modelval.read_model(m) if os.path.exists(m) else cel.read_model(m, out_dir=model_dir)
    model = modelval.subset(model, ~np.isin(model.resname.astype(str), ("HOH", "WAT", "DOD")))
    mp = cfg["map"]
    if mp.endswith(".gz"):
        mp = pr._gunzip(mp, model_dir)
    dep, dep_apix = read_mrc(mp)
    return model, _np(dep), float(dep_apix)


def score_maps(h1, h2, apix, reported, model, dep, dep_apix):
    import numpy as np
    import panel_run as pr
    from denmod_eval import dock
    from celeris import modelfit, modelval, voltools
    h1, h2 = _np(h1), _np(h2)
    apix = float(apix)
    n = h1.shape[0]
    box_a = n * apix
    avg = 0.5 * (h1 + h2)
    t0 = time.time()
    al = voltools.align_maps(dep, avg, apix, check_hand=True, res_a=FOLD_RES_A, apix_mov=dep_apix, log=lambda *x: None)
    mirrored = bool(al["flipped"])
    aligned = _np(al["aligned"])
    if mirrored:                                   # our maps into the deposited hand (the model's)
        h1, h2, avg, aligned = (_np(voltools.flip_hand(x)) for x in (h1, h2, avg, aligned))
    best = None
    cands = []
    try:
        cands.append(("dock", dock(model, avg, apix, None, log=lambda *x: None)))
    except Exception as e:                          # noqa: BLE001
        log("dock failed:", type(e).__name__, e)
    for r_ in sorted({FOLD_RES_A, max(float(reported or 0), FOLD_RES_A)}):
        try:
            f = modelfit.fit_model(model, avg, apix, resolution_a=r_, search="global", copies=1, check_hand=False,
                                   log=lambda *x: None)
            cands.append((f"fitmodel {r_:g}", f["model"]))
        except Exception as e:                      # noqa: BLE001
            log("fit_model failed:", type(e).__name__, e)
    for name, md in cands:
        r = modelval.validate(avg, md, apix, h1, h2, q=False, log=lambda *x: None)
        cc = float(r["summary"].get("cc_model_mask") or -1)
        if best is None or cc > best[0]:
            best = (cc, name, md, r)
    cc_mask, how, md, r = best
    cv = np.asarray(r["curves"]["map_model_masked"], float)
    k20 = int(np.ceil(box_a / FLOOR_A))
    sub = cv.copy()
    sub[:k20] = 1.0
    lp = lambda v: _np(voltools.filter_map(v, apix, res_a=FOLD_RES_A))   # noqa: E731
    a8, d8 = lp(avg), lp(aligned)
    mk = _np(modelval.model_mask(md, n, apix, radius_a=FOLD_RADIUS_A, soft_a=FOLD_SOFT_A))
    row = dict(apix=round(apix, 4), box=n, reported_a=reported, hand_mirrored=mirrored, docking=how,
               cc_mask=round(cc_mask, 4), align_score=round(float(al.get("score") or 0), 4),
               align_score_other_hand=al.get("score_other_hand"),
               cc8_model=round(pearson(a8, d8, mk), 4), cc8_box=round(pearson(a8, d8), 4),
               mm05_first_a=round(box_a / max(float(pr.sustained_crossing(cv, 0.5)), 1e-6), 3),
               mm05_20_a=round(box_a / max(float(pr.sustained_crossing(sub, 0.5)), 1e-6), 3),
               nyquist_a=round(2 * apix, 3), curve=[round(float(x), 4) for x in cv], box_a=round(box_a, 2))
    for lo, hi in BANDS:
        k0, k1 = int(np.ceil(box_a / lo)), int(box_a / hi) + 1
        row[f"mm_{lo:g}_{hi:g}"] = round(float(np.nanmean(cv[k0:k1])), 4) if k1 <= len(cv) else None
    row["seconds"] = round(time.time() - t0, 1)
    return row


def score_cmd(a):
    import celeris as cel
    from celeris.maputil import read_mrc
    runs = os.path.abspath(a.runs)
    cfg = json.load(open(os.path.join(runs, a.set, "panel_config.json")))
    ref_set = a.against or a.set
    rcfg = json.load(open(os.path.join(runs, ref_set, "panel_config.json")))
    work = os.path.join(os.path.dirname(os.path.abspath(a.out)), "models", ref_set)
    model, dep, dep_apix = references(rcfg, work)
    out = json.load(open(a.out)) if os.path.exists(a.out) else dict(set=a.set, against=ref_set, rows=[])
    done = {r["name"] for r in out["rows"]}

    def keep(name, row):
        row["name"] = name
        out["rows"].append(row)
        with open(a.out + ".tmp", "w") as f:
            json.dump(out, f, indent=1, default=float)
        os.replace(a.out + ".tmp", a.out)
        log(name, json.dumps({k: v for k, v in row.items() if k != "curve"}, default=str))

    if not a.no_celeris:
        res = json.load(open(os.path.join(runs, f"{a.set}.json")))
        prj = cel.open(os.path.join(runs, a.set))
        routes = res.get("routes") or {}
        for k in (("A",) if a.against else ROUTES):
            fj = (routes.get(k) or {}).get("final")
            name = f"celeris_{k}"
            if not fj or name in done:
                continue
            j = prj.job(int(fj))
            h1, h2, apix = j.half_maps()
            row = score_maps(h1, h2, apix, j.summary.get("resolution_a"), model, dep, dep_apix)
            row.update(job=int(fj), route=k, program="celeris")
            keep(name, row)
    if a.deposited and "deposited" not in done:
        row = score_maps(dep, dep, dep_apix, EMDB_RES.get(a.set), model, dep, dep_apix)
        row.update(program="deposited")
        keep("deposited", row)
    for spec in a.relion or []:
        name, paths = spec.split("=", 1)
        if name in done:
            continue
        p = paths.split(",")
        h1, apix = read_mrc(p[0])
        h2, _ = read_mrc(p[1])
        row = score_maps(h1, h2, apix, float(p[2]), model, dep, dep_apix)
        row.update(program="relion", files=p[:2])
        keep(name, row)


def table_cmd(a):
    md = []
    for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        r = json.load(open(f))
        if "rows" not in r:
            continue
        md.append(f"\n### {r['set']} against {r['against']}\n")
        md.append("| map | reported | cc8 model mask | cc8 box | mm05 first | mm05 20-> | x (20->) | CC_mask | mirrored | "
                  "docking | 8-5 | 5-4 | 4-3.5 | 3.5-3 |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for x in r["rows"]:
            rep = x.get("reported_a")
            xx = round(x["mm05_20_a"] / float(rep), 2) if rep else None
            md.append(f"| {x['name']} | {rep} | {x['cc8_model']} | {x['cc8_box']} | {x['mm05_first_a']} | "
                      f"{x['mm05_20_a']} | {xx} | {x['cc_mask']} | {x['hand_mirrored']} | {x['docking']} | "
                      f"{x.get('mm_8_5')} | {x.get('mm_5_4')} | {x.get('mm_4_3.5')} | {x.get('mm_3.5_3')} |")
    neg = sorted(glob.glob(os.path.join(a.dir, "neg_*_vs_*.json")))
    if neg:
        md.append("\n### Negative controls: route A's map against another set's deposited map and model\n")
        md.append("| map | against | cc8 (model mask) | cc8 (box) | mm05 20-> | C' |")
        md.append("|---|---|---|---|---|---|")
        out["negative_controls"] = []
        for f in neg:
            r = json.load(open(f))
            for x in r["rows"]:
                out["negative_controls"].append(dict(set=r["set"], against=r["against"], cc8=x["cc8_model"],
                                                     cc8_box=x["cc8_box"], mm05_20=x["mm05_20_a"], C=correct(x)))
                md.append(f"| {r['set']} A | {r['against']} | {x['cc8_model']} | {x['cc8_box']} | {x['mm05_20_a']} | "
                          f"{correct(x)} |")
    text = "\n".join(md) + "\n"
    if a.md:
        open(a.md, "w").write(text)
    print(text)


# amendment 1's rule
FOLD_MIN = 0.7
RES_FACTOR = 2.5
Q_MARGIN = 0.05
EXPERT = {"betagal": 3.129}   # RELION 5 tutorial Refine3D job019 vs 6CVM (first study's scorer; not rescored)
OLD = {   # the first study's pre-registered verdicts (auto-chain.md, "Verdict under the pre-registered rule")
    "betagal": dict(A="pass", B1="pass", B2="pass", B3="pass", R="pass", C="pass"),
    "t20s": dict(A="pass", B1="pass", B2="pass", B3="pass", R="pass", C="pass"),
    "10028": dict(A="pass", B1="pass", B2="pass", B3="fail U", R="fail U", C="pass"),
    "10345": dict(A="pass", B1="pass", B2="pass", B3="fail U", R="fail U, Q", C="pass"),
    "10444": dict(A="fail C", B1="fail C", B2="fail C", B3="fail C, U", R="fail C", C="fail C"),
}


def correct(x) -> bool:
    rep = x.get("reported_a")
    return bool(rep and x["cc8_model"] >= FOLD_MIN and x["mm05_20_a"] <= RES_FACTOR * float(rep))


def verdicts_cmd(a):
    """Amendment 1's verdict for every Celeris route and the RELION arm, beside the pre-registered one."""
    runs = os.path.abspath(a.runs)
    out, md = {}, []
    for sid in ("betagal", "t20s", "10028", "10345", "10444"):
        f = os.path.join(a.dir, f"{sid}.json")
        if not os.path.exists(f):
            continue
        rows = {x["name"]: x for x in json.load(open(f))["rows"]}
        rel = None
        fr = os.path.join(a.dir, f"relion_{sid}.json")
        if os.path.exists(fr):
            rel = (json.load(open(fr))["rows"] or [None])[0]
        route = {}
        if a.relion_dir and os.path.exists(os.path.join(a.relion_dir, f"EMPIAR-{sid}", "route.json")):
            route = json.load(open(os.path.join(a.relion_dir, f"EMPIAR-{sid}", "route.json")))
        res = json.load(open(os.path.join(runs, f"{sid}.json")))
        flags_by = {}
        bad_by = {}
        routes = res.get("routes") or {}
        for k, rr in routes.items():
            own = set(rr.get("stages") or [])
            if k == "B3":
                own |= set((routes.get("R") or {}).get("stages") or [])
            iv = [i for i in res.get("interventions", []) if i["stage"] in own or i["stage"].endswith("_" + k)]
            flags_by[k] = [f"{i['stage']}: {i['what']}" for i in iv if i["kind"] == "decision"]
            bad_by[k] = [f"{i['stage']} [{i['kind']}] {i['what']}" for i in iv if i["kind"] in ("wait", "failure", "review")]
        comps = []
        if sid in EXPERT:
            comps.append(("expert (RELION tutorial job019)", EXPERT[sid], 0.0))
        rel_ok = bool(rel and correct(rel))
        if rel_ok:
            comps.append(("RELION Schemes", rel["mm05_20_a"], rel["nyquist_a"]))
        v = {}
        for k in ROUTES:
            x = rows.get(f"celeris_{k}")
            if not x:
                continue
            c = correct(x)
            qs = []
            for name, ref, nyq in comps:
                mine = max(x["mm05_20_a"], nyq)
                qs.append(dict(comparator=name, ref=ref, mine_at_its_nyquist=mine,
                               ok=bool(mine <= (1 + Q_MARGIN) * max(ref, nyq))))
            q = c and all(z["ok"] for z in qs)
            u = not bad_by.get(k)
            v[k] = dict(U=u, C=c, Q=q, passes=bool(u and c and q), old=OLD[sid].get(k), flags=flags_by.get(k, []),
                        q_detail=qs, cc8=x["cc8_model"], mm05_20=x["mm05_20_a"], mm05_first=x["mm05_first_a"],
                        reported=x["reported_a"])
        if rel:
            v["RELION"] = dict(U=not route.get("errors_proc"), C=correct(rel), cc8=rel["cc8_model"],
                               mm05_20=rel["mm05_20_a"], mm05_first=rel["mm05_first_a"], reported=rel["reported_a"],
                               flags=route.get("flags", []))
        dep = rows.get("deposited")
        if dep:
            v["deposited"] = dict(C=correct(dep), cc8=dep["cc8_model"], mm05_20=dep["mm05_20_a"],
                                  mm05_first=dep["mm05_first_a"], reported=dep["reported_a"])
        out[sid] = dict(verdicts=v, comparators=comps)
        md.append(f"\n### {sid}\n")
        md.append("| map | reported | cc8 | mm05 first | mm05 20-> | x | old verdict | U' | C' | Q' | new verdict | flags |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k, x in v.items():
            xx = round(x["mm05_20"] / float(x["reported"]), 2) if x.get("reported") else None
            new = ("pass" if x.get("passes") else "fail " + ", ".join(t for t in ("U", "C", "Q") if not x.get(t))) \
                if "passes" in x else ("correct" if x["C"] else "not correct")
            md.append(f"| {k} | {x.get('reported')} | {x['cc8']} | {x['mm05_first']} | {x['mm05_20']} | {xx} | "
                      f"{x.get('old', '')} | {x.get('U', '')} | {x['C']} | {x.get('Q', '')} | {new} | "
                      f"{len(x.get('flags') or [])} |")
        md.append(f"\nComparators (mm05 20->, A; Nyquist): {comps}")
    neg = sorted(glob.glob(os.path.join(a.dir, "neg_*_vs_*.json")))
    if neg:
        md.append("\n### Negative controls: route A's map against another set's deposited map and model\n")
        md.append("| map | against | cc8 (model mask) | cc8 (box) | mm05 20-> | C' |")
        md.append("|---|---|---|---|---|---|")
        out["negative_controls"] = []
        for f in neg:
            r = json.load(open(f))
            for x in r["rows"]:
                out["negative_controls"].append(dict(set=r["set"], against=r["against"], cc8=x["cc8_model"],
                                                     cc8_box=x["cc8_box"], mm05_20=x["mm05_20_a"], C=correct(x)))
                md.append(f"| {r['set']} A | {r['against']} | {x['cc8_model']} | {x['cc8_box']} | {x['mm05_20_a']} | "
                          f"{correct(x)} |")
    text = "\n".join(md) + "\n"
    if a.md:
        open(a.md, "w").write(text)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=str)
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("set")
    s.add_argument("--runs", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--against", default="")
    s.add_argument("--relion", action="append")
    s.add_argument("--no-celeris", action="store_true")
    s.add_argument("--deposited", action="store_true")
    t = sub.add_parser("table")
    t.add_argument("dir")
    t.add_argument("--md", default="")
    v = sub.add_parser("verdicts")
    v.add_argument("dir")
    v.add_argument("--runs", required=True)
    v.add_argument("--relion-dir", default="")
    v.add_argument("--md", default="")
    v.add_argument("--json", default="")
    a = ap.parse_args(argv)
    dict(score=score_cmd, table=table_cmd, verdicts=verdicts_cmd)[a.cmd](a)


if __name__ == "__main__":
    main()
