# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Calibration of mapcheck (does a map explain its 2D classes?) on the EMPIAR panel: every
scored map of every panel project (the default route's Refine3D, the template-matching and deposited-pose arms' maps,
the ab initio map), and every map of initialmodel_diag.py's copies, against the default route's Class2D (job 5)
classes, with the classes kept by the panel's Select (job 6), by initialmodel_diag's USER_RULE, and all centred ones.
Each row carries the panel's map-model FSC 0.5, so right (< 10 A) and wrong (> 20 A) maps can be told apart.

    python scripts/mapcheck_eval.py PANEL_DIR [--diag W2DIAG_DIR] --out FILE.json     (CPU or one GPU)
    python scripts/mapcheck_eval.py report FILE.json

Helical entries are left out (their classes are segments, not views of the map).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


def _maps(store, jid):
    from celeris.jobinputs import map_paths
    p = map_paths(store.job(jid), project=store)
    return p.get("map") or p.get("masked")


def entry(root, panel_json, scores, log=print):
    import numpy as np
    from celeris import mapcheck
    from celeris.maputil import read_mrc
    import celeris as cel
    import initialmodel_diag as dg
    store = cel.open(root).store
    with open(panel_json) as f:
        pan = json.load(f)
    cfg = pan["config"]
    if str(cfg.get("sym", "")).lower().startswith("hel") or cfg.get("helical"):
        return []
    c2 = store.job(5)
    imgs, capix = read_mrc(c2.find("classes.mrcs"))
    K = len(imgs)
    pops = np.bincount(store.table(c2, "particles").read(["cls"])["cls"], minlength=K)[:K]
    d = float(cfg["diameter_a"])
    rule = [int(x) for x in (store.job(6).params.get("classes") or [])]
    user, _ = dg.user_rule(store, 5, d)
    cen = [k + 1 for k, x in enumerate(dg.centred(np.asarray(imgs), capix, d)) if x <= dg.CENTRE_MAX and pops[k] > 0]
    sets = dict(rule=rule, user=user, centred=cen)
    out = []
    for jid, sc in scores.items():
        try:
            mp = _maps(store, jid)
            vol, apix = read_mrc(mp)
            t0 = time.time()
            row = dict(dataset=pan["dataset"], sym=cfg.get("sym"), job=jid, name=store.job(jid).name, **sc)
            full = mapcheck.explain_classes(vol, apix, imgs, capix, pops)
            for k, cl in sets.items():
                km = np.zeros(K, bool)
                km[np.asarray(cl, int) - 1] = True
                o = mapcheck.summarise(full, pops, km & (pops > 0))
                row[k] = {x: o[x] for x in ("kept_cc", "kept_cc_sphere", "kept_gain", "kept_cc_nonradial",
                                            "poor_share_nonradial")}
                row[k]["n_classes"] = int(km.sum())
                row[k]["warns"] = mapcheck.verdict(o) is not None
                if k == "centred":
                    row["per_class"] = dict(cc=o["cc"], cc_nonradial=o["cc_nonradial"], particles=o["particles"])
            row["seconds"] = round(time.time() - t0, 1)
            log(f"{pan['dataset']} {row['name']}: mm {sc.get('mm_fsc05_a')} A, rule {row['rule']['kept_cc_nonradial']}, "
                f"user {row['user']['kept_cc_nonradial']}, centred {row['centred']['kept_cc_nonradial']} "
                f"({row['seconds']} s)")
            out.append(row)
        except Exception as e:                                 # noqa: BLE001
            out.append(dict(dataset=pan["dataset"], job=jid, error=f"{type(e).__name__}: {e}",
                            tb=traceback.format_exc()[-1500:]))
            log(f"{pan['dataset']} {jid}: {e}")
    return out


def run(a):
    rows = []
    for pj in sorted(glob.glob(os.path.join(a.panel_dir, "projects", "EMPIAR-*.json"))):
        eid = os.path.basename(pj)[:-5]
        with open(pj) as f:
            pan = json.load(f)
        sc = {int(r["job"]): {k: r.get(k) for k in ("resolution_a", "mm_fsc05_a", "cc_mask")}
              for r in ((pan.get("scores") or {}).get("rows") or []) if r.get("job")}
        sc.setdefault(8, {})                                   # the ab initio map (not scored by the panel)
        rows += entry(os.path.join(a.panel_dir, "projects", eid), pj, sc)
        if a.diag:
            dsc = {}
            for df in sorted(glob.glob(os.path.join(a.diag, f"diag_{eid.split('-')[1]}*.json"))):
                with open(df) as f:
                    dr = json.load(f)
                sc_ = {int(r["job"]): {k: r.get(k) for k in ("resolution_a", "mm_fsc05_a", "cc_mask")}
                       for r in ((dr.get("scores") or {}).get("rows") or []) if r.get("job")}
                for k, v in (dr.get("diag") or {}).items():
                    for x in ("initialmodel", "refine3d"):
                        if v.get(x) and int(v[x]) not in (8, 9):
                            dsc[int(v[x])] = dict(sc_.get(int(v[x]), {}), variant=f"{k}:{x}")
            if dsc:
                rows += [dict(r, diag=True) for r in entry(os.path.join(a.diag, eid), pj, dsc)]
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)


def report(a):
    with open(a.file) as f:
        rows = json.load(f)
    print("| data set | job | map-model FSC 0.5 (A) | rule cc / angular | user cc / angular | centred angular | warns (rule/user/centred) |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        if r.get("error"):
            print(f"| {r['dataset']} | {r['job']} | error {r['error'][:60]} | | | | |")
            continue
        w = "/".join("W" if r[k]["warns"] else "-" for k in ("rule", "user", "centred"))
        print(f"| {r['dataset']} | {r['name']}{' (' + r['variant'] + ')' if r.get('variant') else ''} | "
              f"{r.get('mm_fsc05_a')} | {r['rule']['kept_cc']:.3f} / {r['rule']['kept_cc_nonradial']:.3f} | "
              f"{r['user']['kept_cc']:.3f} / {r['user']['kept_cc_nonradial']:.3f} | "
              f"{r['centred']['kept_cc_nonradial']:.3f} | {w} |")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("file")
        report(ap.parse_args())
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("panel_dir")
    ap.add_argument("--diag", default="")
    ap.add_argument("--out", required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
