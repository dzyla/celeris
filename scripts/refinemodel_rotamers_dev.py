# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Development runs of RefineModel's side-chain changes (record records/benchmarks/refinemodel-rotamers.md) on the E4
development entries (records/data/model-benchmark-list.json: 19 EMDB / PDB pairs, none in either blind RefineModel set),
with the blind benchmarks' harness (scripts/blind_refinemodel.py on origin/exp/blind-refinemodel-2: starts p / n / af,
RefineModel through the project queue) and a lighter score (MolProbity, the free half's mtriage FSC and Q; the full-map
arm's Q against the map; chi1 against the deposited model).

    python scripts/refinemodel_rotamers_dev.py mklist --src R9_LIST.json --blind L1.json L2.json --list L.json
    python scripts/refinemodel_rotamers_dev.py score  --list L.json --data DATA --out OUT TAG/CASE ...
    python scripts/refinemodel_rotamers_dev.py table  --list L.json --out OUT --base TAG TAG ...

Cases <pdb>_<map>_<start> as the blind harness's: map h1 (refined in half map 1, scored against half map 2) or full;
start p (perturbed, a fifth of chi1 turned), n (perturbed only), af (AlphaFold DB models placed per chain).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def mklist(a):
    src = json.load(open(a.src))
    blind = set()
    for p in a.blind:
        for e in json.load(open(p))["entries"]:
            blind |= {e["pdb"].lower(), int(e["emd"])}
    rows = []
    for k, e in enumerate(sorted(src["entries"], key=lambda e: e["emd"])):
        if e["pdb"].lower() in blind or int(e["emd"]) in blind:
            raise SystemExit(f"{e['pdb']} is in a blind set")
        rows.append(dict(e, case=f"D{k + 1:02d}"))
    json.dump(dict(source=os.path.basename(a.src), n=len(rows), entries=rows), open(a.list, "w"), indent=0)
    print(len(rows), "development entries, none in", len(a.blind), "blind lists")


def _rot_outliers(txt: str) -> list:
    """phenix.rotalyze outliers_only=True lines ' A  58  ASN:1.00:0.3:254.7:264.6:::OUTLIER:OUTLIER' -> 'A:58:ASN'."""
    out = []
    for line in txt.splitlines():
        m = re.match(r"\s*(\S{1,4})\s+(-?\d+[A-Z]?)\s+([A-Z0-9]{3}):.*OUTLIER", line)
        if m:
            out.append(f"{m.group(1)}:{m.group(2)}:{m.group(3)}")
    return out


def score(a):
    import blind_refinemodel as b1
    import modelrefine_heldout as hm
    from celeris import modelval as mv
    L = json.load(open(a.list))
    os.makedirs(f"{a.out}/scores_light", exist_ok=True)
    qpy = os.path.abspath(f"{a.out}/scores_light/qscore_cctbx.py")
    if not os.path.exists(qpy):
        open(qpy, "w").write(hm.QSCORE_PY)
    for item in a.cases:
        tag, case = item.split("/", 1)
        sp = f"{a.out}/scores_light/{tag}__{case}.json"
        if os.path.exists(sp) and not a.force:
            continue
        pid, mp, st = case.split("_")
        e = next(x for x in L["entries"] if x["pdb"] == pid)
        src = f"{a.out}/starts/{pid}_{st}" if tag in ("start", "deposited") else f"{a.out}/{tag}/{case}"
        path = next((os.path.abspath(src + x) for x in (".pdb", ".cif") if os.path.exists(src + x)), None)
        s = dict(tag=tag, case=case)
        if path is None:
            s["error"] = "no model"
            json.dump(s, open(sp, "w"), indent=1)
            continue
        d = os.path.abspath(f"{a.out}/scores_light/work_{tag}__{case}")
        os.makedirs(d, exist_ok=True)
        t0 = time.perf_counter()
        s["mp_rc"] = hm.pcall(f"phenix.molprobity {path} keep_hydrogens=False outliers_only=True output.prefix=mp coot=False "
                              "probe_dots=False", d, "mp.log")
        txt = "".join(open(f"{d}/{f}", errors="replace").read() for f in ("mp.out", "mp.log") if os.path.exists(f"{d}/{f}"))
        s.update(hm.parse_molprobity(txt))
        hm.pcall(f"phenix.rotalyze {path} outliers_only=True", d, "rot.log")
        s["rot_outlier_list"] = _rot_outliers(open(f"{d}/rot.log", errors="replace").read()) if os.path.exists(f"{d}/rot.log") else None
        data = os.path.abspath(a.data)
        maps = dict(full=f"{data}/emd_{e['emd']}.map", h1=f"{data}/emd_{e['emd']}_half_map_1.map",
                    h2=f"{data}/emd_{e['emd']}_half_map_2.map")
        free = {"h1": "h2", "h2": "h1", "full": None}[mp]
        if free:
            w = f"{d}/mt_{free}"
            os.makedirs(w, exist_ok=True)
            s[f"mt_rc_{free}"] = hm.pcall(f"phenix.mtriage {maps[free]} {path} resolution={e['res']}", w, "mt.log")
            s["free_fsc"] = hm._mtriage_fsc(w, e["res"])
        qlab = free or "full"
        rc = hm.pcall(f"phenix.python {qpy} {path} {maps[qlab]} {d}/q_{qlab}.json {a.nproc}", d, f"q_{qlab}.log")
        if os.path.exists(f"{d}/q_{qlab}.json"):
            q = json.load(open(f"{d}/q_{qlab}.json"))
            s.update({("free_" if free else "full_") + k: v for k, v in q.items() if k != "n"})
        s["q_rc"] = rc
        try:
            md = mv.read_model(path)
            md = mv.subset(md, ~np.isin(md.element.astype(str), ("H", "D")))
            dep = mv.read_model(f"{a.out}/starts/{pid}_dep.pdb")
            cd, cm = b1.chi1_table(dep), b1.chi1_table(md)
            both = [k for k in cd if k in cm]
            ok = {k: abs((cm[k] - cd[k] + 180.0) % 360.0 - 180.0) <= b1.CHI_OK_DEG for k in both}
            s.update(chi1_n=len(both), chi1_same=round(float(np.mean(list(ok.values()))), 4) if both else None)
            sc = f"{a.out}/starts/{pid}_scramble.json"
            if st == "p" and os.path.exists(sc):
                tk = [x["key"] for x in json.load(open(sc))["turned"]]
                got = [ok[k] for k in tk if k in ok]
                s.update(scrambled_recovered_of_all=round(float(np.sum(got)) / max(1, len(tk)), 4))
        except Exception as ex:                                                 # noqa: BLE001
            s["coord_error"] = repr(ex)[:300]
        rec = f"{a.out}/{tag}/{case}.json"
        if os.path.exists(rec):
            r = json.load(open(rec))
            s["seconds"] = r.get("seconds")
        s["score_seconds"] = round(time.perf_counter() - t0, 1)
        json.dump(s, open(sp, "w"), indent=1)
        print(item, {k: s.get(k) for k in ("rot_out", "rama_out", "clash", "free_fsc", "free_q", "full_q")}, flush=True)


KEYS = ("rot_out", "rama_out", "rama_fav", "clash", "molprobity", "bond", "angle", "free_fsc", "free_q", "full_q", "chi1_same",
        "scrambled_recovered_of_all", "seconds")


def table(a):
    L = json.load(open(a.list))

    def get(tag, case):
        p = f"{a.out}/scores_light/{tag}__{case}.json"
        return json.load(open(p)) if os.path.exists(p) else None
    cases = sorted({os.path.basename(p)[len(a.base) + 2:-5] for p in os.listdir(f"{a.out}/scores_light")
                    if p.startswith(a.base + "__") and p.endswith(".json")})
    for arm in ("full_p", "h1_p", "h1_n", "h1_af"):
        cs = [c for c in cases if c.endswith(arm)]
        if not cs:
            continue
        print(f"== {arm} ({len(cs)} cases)")
        for tag in a.tags:
            line = [f"{tag:>16}"]
            for k in KEYS:
                d = []
                for c in cs:
                    b, t = get(a.base, c), get(tag, c)
                    if b is None or t is None or b.get(k) is None or t.get(k) is None:
                        continue
                    d.append(t[k] - b[k])
                if d:
                    d = np.asarray(d)
                    line.append(f"{k} {np.median(d):+.4f} ({int((d > 1e-9).sum())}+/{int((d < -1e-9).sum())}-, min {d.min():+.4f})")
            print("  ".join(line))
        if arm == "full_p":
            for k in ("rot_out", "rama_out"):
                d = [get(a.base, c)[k] - get("deposited", c.replace("_p", "_dep"))[k] for c in cs
                     if get("deposited", c.replace("_p", "_dep")) and get(a.base, c).get(k) is not None]
                print(f"   {a.base} - deposited {k}: median {np.median(d):+.2f}, worse on {sum(x > 0 for x in d)} of {len(d)}")


def outliers(a):
    """Where each tag's rotamer outliers come from (phenix.rotalyze): in the deposited model too, a residue whose chi1 the
    p start turned, or neither; per arm, summed over the entries."""
    L = json.load(open(a.list))
    for tag in a.tags:
        for arm in ("full_p", "h1_n", "h1_p", "h1_af"):
            tot = dict(n=0, dep=0, turned=0, turned_back=0, other=0, residues=0)
            for e in L["entries"]:
                pid = e["pdb"]
                p = f"{a.out}/scores_light/{tag}__{pid}_{arm}.json"
                dp = f"{a.out}/scores_light/deposited__{pid}_full_dep.json"
                if not (os.path.exists(p) and os.path.exists(dp)):
                    continue
                s, d = json.load(open(p)), json.load(open(dp))
                if s.get("rot_outlier_list") is None or d.get("rot_outlier_list") is None:
                    continue
                dep = set(d["rot_outlier_list"])
                sc = f"{a.out}/starts/{pid}_scramble.json"
                turned = {x["key"] for x in json.load(open(sc))["turned"]} if arm.endswith("_p") and os.path.exists(sc) else set()
                for r in s["rot_outlier_list"]:
                    tot["n"] += 1
                    if r in dep:
                        tot["dep"] += 1
                    elif r in turned:
                        tot["turned"] += 1
                    else:
                        tot["other"] += 1
            if tot["n"]:
                print(f"{tag:>12} {arm:7} outliers {tot['n']}: also deposited {tot['dep']}, chi1 turned in the start "
                      f"{tot['turned']}, other {tot['other']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--src")
    ap.add_argument("--blind", nargs="*", default=[])
    ap.add_argument("--list")
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--base")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    dict(mklist=mklist, score=score, table=table, outliers=outliers)[a.cmd](a)


if __name__ == "__main__":
    main()
