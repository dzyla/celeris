# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""E1 addendum: Celeris Refine3D at the released defaults on the nine E1 sets; only the Celeris arm is run again
(protocol: records/benchmarks/heldout-refine-current.md; E1: records/benchmarks/heldout-refine.md;
RELION-mask addendum: records/benchmarks/heldout-refine-relion-mask.md).

    python scripts/heldout_current.py setup --base ADDENDUM_ROOT   # ROOT: links to E1's prep/ and data/, rows copied
    python scripts/heldout_refine.py celeris SET SEED --arm current --split-seed       # the runs (program "Celeris current")
    python scripts/heldout_refine.py score SET --again             # at the E1 scorer's version, ROOT as here
    python scripts/heldout_current.py record OUT.json
    python scripts/heldout_current.py table OUT.json [--md OUT.md] [--prev ADDENDUM_RECORD.json]

Environment as heldout_refine.py (HELDOUT_ROOT = this study's own folder). The base rows file is the RELION-mask
addendum's (it holds E1's rows): every earlier map is scored again with the new ones, in the mask and placement made
from E1's 27 protocol maps (heldout_refine.score's mask_from).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import heldout_refine as H  # noqa: E402
import heldout_relion_mask as M  # noqa: E402

ROOT = H.ROOT
NEW = "Celeris current"
SHOWN = ("Celeris", NEW, "cryoSPARC", "RELION", "RELION mask", "RELION mask Blush", "Celeris main")
LABEL = {"Celeris": "Celeris, tag bench-2026-11-27 (E1)", NEW: "Celeris, release defaults (0.4 development code)",
         "cryoSPARC": "cryoSPARC NU (E1)", "RELION": "RELION 5, GUI defaults (E1)",
         "RELION mask": "RELION 5 mask (addendum)", "RELION mask Blush": "RELION 5 mask + Blush (addendum)",
         "Celeris main": "Celeris main (E1 extra arm; not read)"}
PAIRS = [(NEW, "Celeris"), (NEW, "cryoSPARC"), (NEW, "RELION"), (NEW, "RELION best configured"),
         ("Celeris", "cryoSPARC"), ("Celeris", "RELION"), ("Celeris", "RELION best configured")]
DEV = ("sir", "rnap0")      # the two sets the changes were chosen on (development data)
# the earlier study's arms: the adopted defaults, seeds 1 / 2 / 3, band 1 docked once (its quick scorer)
EARLIER = {"sir": (0.258, 0.258, 0.256), "rnap0": (0.157, 0.154, 0.154)}
PUBLIC = ("set", "program", "seed", "status", "wall_s", "job_seconds", "gpu", "split_seed", "commit", "particles")


def setup(a):
    """This study's folder: prep/ and data/ link to E1's (read only), the base study's rows copied once."""
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    for d in ("prep", "data"):
        p = os.path.join(ROOT, d)
        if not os.path.exists(p):
            os.symlink(os.path.realpath(os.path.join(a.base, d)), p)
    rows = os.path.join(ROOT, "rows.jsonl")
    if not os.path.exists(rows):
        shutil.copy(os.path.join(a.base, "rows.jsonl"), rows)
        H.row(dict(step="setup", study="heldout-current", base_rows=sum(1 for _ in open(os.path.join(a.base, "rows.jsonl")))))


def _card(r):
    return r.get("gpu") if isinstance(r.get("gpu"), str) and "," not in r.get("gpu", "") else H._card(r.get("gpus") or r.get("gpu"))


def record(a):
    """Rows of this study (after its setup row: full, no paths), the earlier rows the tables need (public fields), and
    every set's scores (all maps of the rescoring), no paths, hosts or GPU UUIDs."""
    out = dict(what="E1 addendum: Celeris Refine3D at the release defaults (Celeris 0.4 development code) on the nine E1 sets",
               protocol="records/benchmarks/heldout-refine-current.md",
               e1="records/benchmarks/heldout-refine.md",
               relion_mask="records/benchmarks/heldout-refine-relion-mask.md",
               made_by="scripts/heldout_current.py (record)", sets=json.load(open(H.SETS_FILE)), rows=[], scores={})
    mine = False
    for l in open(os.path.join(ROOT, "rows.jsonl")):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("step") == "setup" and r.get("study") == "heldout-current":
            mine = True
            continue
        if not mine:
            if r.get("program") in SHOWN and r.get("status") == "finished" and not r.get("superseded") and r.get("seed"):
                g = H._card(r.get("gpus") or r.get("gpu"))
                q = dict(r, gpu=g)
                out["rows"].append({k: q.get(k) for k in PUBLIC if q.get(k) is not None})
            continue
        r = {k: v for k, v in r.items() if k not in ("h1", "h2", "mask", "lsf_job")}
        for k in ("host", "node", "hostname"):
            if r.get(k):
                r[k] = "cluster node"
        if r.get("gpu") or r.get("gpus"):
            r["gpu"] = H._card(r.pop("gpus", None) or r.get("gpu"))
        out["rows"].append({k: H._public_value(v) for k, v in r.items()})
    for f in sorted(glob.glob(os.path.join(ROOT, "score", "*", "score.json"))):
        name = os.path.basename(os.path.dirname(f))
        sc = json.load(open(f))
        cs = json.load(open(os.path.join(ROOT, sc["csbench"])))
        per = {}
        for nm, m in cs["maps"].items():
            keep = {k: v for k, v in m.items() if not isinstance(v, (list, dict)) or k in ("dock_once",)}
            keep["relion_postprocess"] = {k: v for k, v in sc["postprocess"].get(nm, {}).items() if k != "command"}
            per[nm] = keep
        out["scores"][name] = dict(maps=per, mask=cs.get("mask"), dock_once=cs.get("dock_once"),
                                   mask_from=cs.get("mask_from"), scorer=sc.get("scorer"), scored_at=sc.get("scored_at"))
    txt = json.dumps(out, indent=1, default=str).replace(ROOT, "<run dir>")
    txt = re.sub(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", "GPU", txt)
    for nm in filter(None, os.environ.get("HELDOUT_PRIVATE_NAMES", "").split(",")):
        txt = re.sub(re.escape(nm.strip()) + r"\w*", "cluster node", txt)
    from public_record import leftovers
    left = [(w, v) for w, v in leftovers(json.loads(txt)) if not (isinstance(v, str) and v.startswith(("records/", "scripts/")))]
    if left:
        raise SystemExit(f"record: path-like values left: {left[:5]}")
    open(a.out, "w").write(txt)
    H.log("wrote", a.out)


# ----------------------------------------------------------------------------------------------------------- table
def _times(rows, key):
    """Per seed (new / old job seconds, card); the ratio of the medians over the seeds run on the same card type."""
    def one(prog, seed):
        r = [x for x in rows if x.get("set") == key and x.get("program") == prog and int(x.get("seed") or 0) == seed
             and x.get("status") == "finished" and (prog != "Celeris" or x.get("split_seed"))]
        return r[-1] if r else None
    per, same = [], []
    for seed in (1, 2, 3):
        o, n = one("Celeris", seed), one(NEW, seed)
        if not o or not n:
            continue
        to, tn = o.get("job_seconds") or o.get("wall_s"), n.get("job_seconds") or n.get("wall_s")
        co, cn = _card(o), _card(n)
        per.append(dict(seed=seed, old_s=to, new_s=tn, old_card=co, new_card=cn,
                        ratio=round(tn / to, 2) if to and tn else None))
        if co == cn and to and tn:
            same.append((to, tn))
    ratio = round(st.median([b for _, b in same]) / st.median([a for a, _ in same]), 2) if same else None
    return dict(per_seed=per, same_card_seeds=len(same), ratio_same_card=ratio)


def table(a):
    rec = json.load(open(a.record))
    sets = {s["key"]: s for s in rec["sets"]["sets"]}
    rows = [r for r in rec["rows"] if r.get("program") and r.get("status") == "finished" and not r.get("superseded")]
    prev = json.load(open(a.prev)) if a.prev else None
    M.SHOWN = SHOWN
    L, summary, control = [], {}, []

    def fmt(v, f=".3f"):
        return "-" if v is None else format(v, f)
    order = [k for k in sets if k in rec["scores"]]
    order = [k for k in order if k not in DEV] + [k for k in order if k in DEV]
    for key in order:
        s, sc = sets[key], rec["scores"][key]
        per = M._per_set(sc, rows, key)
        if prev and key in prev.get("scores", {}):            # control: earlier maps against the addendum's record
            for nm, m in sc["maps"].items():
                pm = prev["scores"][key]["maps"].get(nm)
                if not pm or nm.startswith(NEW):
                    continue
                for lab, x, y in (("docked once", (m.get("dock_once") or {}).get("map_model_band_mean_common_mask"),
                                   (pm.get("dock_once") or {}).get("map_model_band_mean_common_mask")),
                                  ("per map", m.get("map_model_band_mean_common_mask"),
                                   pm.get("map_model_band_mean_common_mask"))):
                    if x is not None and y is not None:
                        control.append(dict(set=key, map=nm, placement=lab, diff=round(x - y, 4)))
        conf = [p for p in ("RELION mask", "RELION mask Blush") if p in per and len(per[p]) == 3]
        best = max(conf, key=lambda p: M._med(per[p])) if conf else None
        dev = " - development data (the change was chosen on this set)" if key in DEV else ""
        L.append(f"\n### {s['empiar']} {s['name']} ({s['sym']}; band 1 {s['band'][0]}-{s['band'][1]} A){dev}\n")
        L.append("| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | "
                 "Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for p in SHOWN:
            if p not in per:
                continue
            xs = per[p]
            L.append(f"| {LABEL[p]} | {' / '.join(fmt(x['b1c']) for x in xs)} | {fmt(M._med(xs))} | {fmt(M._spread(xs))} | "
                     f"{' / '.join(fmt(x['b1p']) for x in xs)} | {' / '.join(fmt(x['b2c']) for x in xs)} | "
                     f"{' / '.join(fmt(x['mm05'], '.2f') for x in xs)} | {' / '.join(fmt(x['res'], '.2f') for x in xs)} | "
                     f"{' / '.join(fmt(x['wall'], '.0f') for x in xs)} |")
        ver = {}
        for p, q in PAIRS:
            P = per.get(p)
            Q = per.get(best) if q == "RELION best configured" and best else per.get(q)
            if not P or not Q:
                continue
            if M.NOT_READ.get((key, p)) or M.NOT_READ.get((key, q)):
                ver[f"{p} vs {q}"] = dict(frozen="not read", with_floor="not read")
                continue
            v = M._verdict(P, Q, p, "RELION" if q == "RELION best configured" else q)
            if v:
                if q == "RELION best configured":
                    v = {k: (x.replace("RELION ahead", "RELION best configured ahead") if isinstance(x, str) else x)
                         for k, x in v.items()}
                    v["best"] = best
                ver[f"{p} vs {q}"] = v
            else:
                ver[f"{p} vs {q}"] = dict(frozen="not read (fewer than 3 seeds)", with_floor="not read (fewer than 3 seeds)")
        tm = _times(rows, key)
        summary[key] = dict(development=key in DEV, medians={p: M._med(per[p]) for p in per},
                            spreads={p: M._spread(per[p]) for p in per},
                            values={p: [x["b1c"] for x in per[p]] for p in per}, best_configured=best, pairs=ver,
                            time=tm)
        if key in EARLIER and NEW in per:
            summary[key]["earlier_adopted"] = dict(values=list(EARLIER[key]), source="refine-po-small-2026-11 (quick scorer)",
                                                   diff=[round(x["b1c"] - e, 4) for x, e in zip(per[NEW], EARLIER[key])
                                                         if x["b1c"] is not None])
        L.append("\nReading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): " + "; ".join(
            f"{k}: {v['frozen']} / {v['with_floor']}" + (
                f" (median difference {v['median_diff']:+.3f} once, {v['median_diff_per_map']:+.3f} per map, floor "
                f"{v['floor']:.3f})" if v.get("median_diff") is not None else "") for k, v in ver.items()))
        if best:
            L.append(f"\nBest configured RELION arm on this set (higher median): {best}.")
        ps = "; ".join(f"seed {x['seed']} {fmt(x['old_s'], '.0f')} -> {fmt(x['new_s'], '.0f')} s ({x['old_card']} -> "
                       f"{x['new_card']}, x{fmt(x['ratio'], '.2f')})" for x in tm["per_seed"])
        L.append(f"\nTime, new / old (Refine3D job seconds): {ps}; ratio of medians over the {tm['same_card_seeds']} seeds on "
                 f"the same card type: x{fmt(tm['ratio_same_card'], '.2f')}.")
        if summary[key].get("earlier_adopted"):
            e = summary[key]["earlier_adopted"]
            L.append(f"\nCheck against refine-po-small-2026-11 (adopted defaults, quick scorer): "
                     f"{' / '.join(fmt(x) for x in e['values'])}; here {' / '.join(fmt(x['b1c']) for x in per[NEW])} "
                     f"(differences {' / '.join(f'{d:+.3f}' for d in e['diff'])}).")
    tally = {}
    for key, v in summary.items():
        grp = "development (sir, rnap0)" if v["development"] else "not used to choose the change (7 sets)"
        for pair, d in v["pairs"].items():
            for rule in ("frozen", "with_floor"):
                t = tally.setdefault(grp, {}).setdefault(pair, {}).setdefault(rule, {})
                t[d[rule]] = t.get(d[rule], 0) + 1
    L.append("\n### Across sets\n")
    for grp, pairs in tally.items():
        L.append(f"{grp}:")
        for pair, t in pairs.items():
            L.append(f"- {pair}: rule 1 " + ", ".join(f"{k} {n}" for k, n in sorted(t["frozen"].items())) +
                     "; rule 2 " + ", ".join(f"{k} {n}" for k, n in sorted(t["with_floor"].items())))
    if control:
        big = [c for c in control if abs(c["diff"]) > 0.002]
        L.append(f"\nControl (earlier maps rescored against the RELION-mask addendum's record): {len(control)} band-1 values; "
                 f"largest difference {max(abs(c['diff']) for c in control):.4f}; {len(big)} above 0.002" +
                 (": " + "; ".join(f"{c['set']} {c['map']} {c['placement']} {c['diff']:+.4f}" for c in big) if big else "."))
    if a.md:
        open(a.md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    json.dump(dict(summary=summary, tally=tally, control=control), open(a.record.replace(".json", "_summary.json"), "w"),
              indent=1)


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup", "table", "record"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--base", help="setup: the RELION-mask addendum's run folder (its rows hold E1's)")
    ap.add_argument("--md")
    ap.add_argument("--prev", help="table: the RELION-mask addendum's record (the control)")
    a = ap.parse_args()
    a.record = a.out
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
