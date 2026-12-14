# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Held-out test of the side-chain acceptance rule (sidechains.Q_MARGIN / QB_MARGIN / RATIO_MIN / Z_MIN, frozen) on EMDB /
PDB pairs drawn at random, none among docs/sidechain-build.md's development cases (records/benchmarks/
sidechain-heldout.md has the design, fixed before the runs).

    python scripts/sidechain_heldout.py select --list L.json                       # the fixed-seed draw (RCSB + EMDB APIs)
    python scripts/sidechain_heldout.py fetch  --list L.json --data DATA [--dev]   # models + half maps (--dev: the development entries)
    python scripts/sidechain_heldout.py run    --list L.json --data DATA --out OUT CASE ...   # GPU: OUT/<CASE>_native.json
    python scripts/sidechain_heldout.py report --held OUT --dev OUT_DEV --record R.json      # endpoints, bootstrap CIs, markdown

The procedure per case is scripts/sidechain_eval.py's (`run_case`): side chains of the stripped chains cut to CB, built
against half map 1, tested on half map 2, judged against the deposited side chains. Held-out maps are used as deposited at
their stated resolution. Case IDs are anonymous (H01 ...); the list holding the accessions stays private.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

SEED = 20261117
BINS = {"2.0-2.75": (2.0, 2.75), "2.75-3.5": (2.75, 3.5), "3.5-4.5": (3.5, 4.5001)}
PER_BIN = 10
ATOMS = (3000, 40000)
MAX_BOX = 360
MIN_STRIPPED = 150               # residues with a complete side chain past CB (not Gly / Ala)
STRIP_ALL_MAX, STRIP_TARGET = 1500, 1000
QC_MAX_WEAK = 0.5                # a case whose stripped side chains are > half weak in their own map: map / model mismatch
DEV_PDB = ("6cvm", "7a4m", "8s4u", "8tpq", "7o43", "9uuq", "9n65", "6nr4")
DEV_EMD = (7770, 11638, 19716, 41481, 12717, 64515, 49049, 489)
# entries the RefineModel benchmark (docs/model-refine-benchmark.md) used or listed: looked at during model work
SEEN_PDB = tuple("""8xvm 7xfi 7td0 6wti 6nsk 9i92 8p73 8zaj 8yby 8tpq 8rd9 8p72 8p71 8a2z 7ozk 6pw6 9w23 9uuq 9rir 9o61 9mys
 9fml 9ebt 9cbw 9c4o 8zwb 7uze 7pf4 7o43 7kq5 6nr4 6lpb 5lk7 3j5p 9ylr 9ydq 9otp 9ogl 9oe8 9nb5 9n65 9n1q 9j51 9itb 9gv5
 9gmt 9bzm 9bvo 9bi6 9b2z 8s4u 7x22 7wvq 7ez0 6vxx 6kfh 6cvm 5vy5 5u6o 5k12""".split())
SEEN_EMD = (12717, 13127, 13367, 15109, 17514, 17515, 17516, 19069, 20500, 21897, 22992, 25819, 26886, 32857, 32955, 33173,
            34563, 38690, 39878, 4063, 41481, 42498, 44939, 45071, 45192, 47890, 48749, 48821, 489, 49049, 49213, 499, 50562,
            51624, 52749, 54005, 5778, 60522, 64515, 65564, 66424, 70156, 70390, 70469, 70844, 73092, 940, 7770, 9973, 8743,
            8511, 8194, 21452, 31385)
# development entries for `fetch --dev` / `run --dev`: (pdb file stem, EMDB id)
DEV_FILES = {"bgal": ("6cvm", 7770), "apo": ("7a4m-assembly1", 11638), "slc": ("8s4u", 19716), "tmem": ("8tpq", 41481),
             "crl4": ("9uuq", 64515), "tap": ("9n65", 49049), "trpm8": ("6nr4", 489), "virb4": ("7o43", 12717)}
DEV_CASES = ("apo_2.5", "apo_3.5", "apo_4.5", "bgal_2.5", "bgal_3.0", "bgal_3.5", "bgal_4.0", "bgal_4.5", "slc_native",
             "slc_4.0", "tmem_native", "virb4_native", "crl4_native", "tap_native", "trpm8_native")
# anonymous IDs of the development cases in logs and records (D01 .. D15, DEV_CASES order) and of their entries in
# fetch's log (E01 .. E08, DEV_FILES order); the names above stay in this file only
DEV_ID = {c: f"D{i + 1:02d}" for i, c in enumerate(DEV_CASES)}
DEV_ENTRY_ID = {k: f"E{i + 1:02d}" for i, k in enumerate(DEV_FILES)}


# ----------------------------------------------------------------------------------------------------------- selection
GQL = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id
 rcsb_entry_container_identifiers{emdb_ids}
 rcsb_entry_info{deposited_atom_count deposited_polymer_monomer_count deposited_model_count resolution_combined}
 pdbx_deposit_group{group_id}
 rcsb_primary_citation{pdbx_database_id_DOI pdbx_database_id_PubMed}
 polymer_entities{rcsb_polymer_entity_container_identifiers{uniprot_ids}}}}"""


def _mr():
    import modelrefine_benchmark as mb
    return mb


def meta(ids):
    mb = _mr()
    r = mb._post("https://data.rcsb.org/graphql", dict(query=GQL, variables=dict(ids=[i.upper() for i in ids])))
    return {e["rcsb_id"].lower(): e for e in r["data"]["entries"]}


def keys(e):
    """What ties an entry to others: UniProt accessions, primary citation, deposition group."""
    uni = set()
    for p in e.get("polymer_entities") or []:
        uni |= set((p.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or [])
    c = e.get("rcsb_primary_citation") or {}
    cit = {x for x in (c.get("pdbx_database_id_DOI"), c.get("pdbx_database_id_PubMed")) if x}
    grp = {g["group_id"] for g in (e.get("pdbx_deposit_group") or []) if g.get("group_id")}
    return uni, {str(x).lower() for x in cit}, grp


def select(a):
    """Each bin's ids (RCSB single-particle EM, resolution and atom ranges) sorted, permuted by default_rng(SEED + bin
    index) and taken in that order until PER_BIN qualify (docstring of qualify_reason)."""
    mb = _mr()
    mb.ATOMS = ATOMS
    dev = meta(list(DEV_PDB))
    du, dc, dg = set(), set(), set()
    for e in dev.values():
        u, c, g = keys(e)
        du |= u
        dc |= c
        dg |= g
    rows, skipped, counts = [], [], {}
    taken_u, taken_c, taken_g, taken_emd = set(), set(), set(), set()
    for k, (name, (lo, hi)) in enumerate(BINS.items()):
        ids = mb.search_ids(lo, hi)
        counts[name] = len(ids)
        order = np.random.default_rng(SEED + k).permutation(len(ids))
        n = 0
        for c0 in range(0, len(order), 40):
            if n >= PER_BIN:
                break
            chunk = [ids[i] for i in order[c0:c0 + 40]]
            m = meta(chunk)
            for pid in chunk:
                if n >= PER_BIN:
                    break
                e = m.get(pid)
                why, row = qualify(pid, e, (du, dc, dg), (taken_u, taken_c, taken_g, taken_emd))
                if row is None:
                    skipped.append(dict(pdb=pid, bin=name, why=why))
                    continue
                u, c, g = keys(e)
                taken_u |= u
                taken_c |= c
                taken_g |= g
                taken_emd.add(row["emd"])
                row["bin"] = name
                row["case"] = f"H{len(rows) + 1:02d}"
                rows.append(row)
                n += 1
                print(row["case"], name, row["res"], row["atoms"], row["box"], flush=True)    # (no accessions)
    with open(a.list, "w") as f:
        json.dump(dict(seed=SEED, date=time.strftime("%Y-%m-%d"), counts=counts, entries=rows, skipped=skipped), f, indent=0)
    print(len(rows), "entries")


def qualify(pid, e, dev, taken):
    """Why an entry cannot be used (None: it can). Refused: a development entry or one sharing a UniProt accession, a
    primary citation or a deposition group with a development entry or an entry already drawn; an entry the RefineModel
    benchmark used; not exactly one EMDB map; several models; under 5 atoms per residue; no two half maps in EMDB; a box
    over MAX_BOX."""
    mb = _mr()
    if e is None:
        return "no RCSB record", None
    if pid in DEV_PDB or pid in SEEN_PDB:
        return "development or RefineModel benchmark entry", None
    u, c, g = keys(e)
    if (u & dev[0]) or (c & dev[1]) or (g & dev[2]):
        return "shares a protein, citation or deposition group with a development entry", None
    if (u & taken[0]) or (c & taken[1]) or (g & taken[2]):
        return "shares a protein, citation or deposition group with an entry already drawn", None
    ei = e["rcsb_entry_info"]
    ids = (e["rcsb_entry_container_identifiers"] or {}).get("emdb_ids") or []
    if len(ids) != 1:
        return f"{len(ids)} EMDB maps linked", None
    emd = int(ids[0].split("-")[1])
    if emd in DEV_EMD or emd in SEEN_EMD or emd in taken[3]:
        return "map used before", None
    if (ei.get("deposited_model_count") or 1) != 1:
        return "several models", None
    if ei["deposited_atom_count"] / max(1, ei.get("deposited_polymer_monomer_count") or 1) < 5:
        return "under 5 atoms per residue", None
    try:
        m = mb.emdb_meta(emd)
    except Exception as ex:
        return f"EMDB record unreadable: {ex}", None
    if len(m["half_files"]) < 2:
        return "no half maps", None
    if max(m["box"]) > MAX_BOX:
        return f"box {max(m['box'])} > {MAX_BOX}", None
    res = (ei.get("resolution_combined") or [None])[0]
    return None, dict(pdb=pid, emd=emd, res=res, atoms=ei["deposited_atom_count"], box=m["box"], apix=m["apix"],
                      half_files=m["half_files"][:2])


def fetch(a):
    mb = _mr()
    if a.dev:
        todo = []
        for case, (stem, emd) in DEV_FILES.items():
            todo.append((DEV_ENTRY_ID[case], stem, emd, mb.emdb_meta(emd)["half_files"][:2]))
    else:
        L = json.load(open(a.list))
        todo = [(e["case"], e["pdb"], e["emd"], e["half_files"]) for e in L["entries"]
                if not a.cases or e["case"] in a.cases]
    for case, stem, emd, halves in todo:
        base = f"https://files.rcsb.org/pub/emdb/structures/EMD-{emd:04d}"
        try:
            url = (f"https://files.rcsb.org/download/{stem.upper()}.cif" if "assembly" not in stem else
                   f"https://files.rcsb.org/download/{stem.split('-')[0].upper()}-{stem.split('-')[1]}.cif")
            mb._download(url, f"{a.data}/{stem}.cif")
            for i, hf in enumerate(halves):
                mb._download(f"{base}/other/{hf}", f"{a.data}/emd_{emd}_half_map_{i + 1}.map")
            print(f"[{case}] ok", flush=True)                        # (case IDs only: no accessions)
        except Exception as ex:
            print(f"[{case}] FAILED {type(ex).__name__}", flush=True)


# ------------------------------------------------------------------------------------------------------------------ run
def strip_chains(m):
    """The chains to strip: all when they hold <= STRIP_ALL_MAX candidates (complete side chain past CB, not Gly / Ala),
    else whole chains in file order until >= STRIP_TARGET."""
    from celeris import modelgeom as mg
    r = mg.residues(m)
    names = r["name"].astype(str)
    an = m.name.astype(str)
    full = np.array([set(mg.HEAVY[n]) <= set(an[r["start"][k]:r["end"][k]]) for k, n in enumerate(names)], bool)
    cand = full & ~np.isin(names, ("GLY", "ALA"))
    ch = r["chain"].astype(str)
    order = list(dict.fromkeys(ch))
    per = {c: int((cand & (ch == c)).sum()) for c in order}
    total = sum(per.values())
    if total <= STRIP_ALL_MAX:
        return "", total
    out, s = [], 0
    for c in order:
        if per[c] == 0:
            continue
        out.append(c)
        s += per[c]
        if s >= STRIP_TARGET:
            break
    return ",".join(out), s


def run(a):
    from eval_gpu import held_gpu
    with held_gpu("side-chain held-out test"):
        _run(a)


def _run(a):
    import sidechain_eval as se
    if a.dev:
        for c in a.cases:
            se.run_case(a, c, label=DEV_ID.get(c, "D??"))
        return
    L = json.load(open(a.list))
    by = {e["case"]: e for e in L["entries"]}
    for c in a.cases:
        e = by[c]
        m = se.read_model(a.data, e["pdb"])
        chains, n = strip_chains(m)
        se.ENTRIES[c] = (e["pdb"], e["emd"], float(e["res"]), chains, "")
        print(f"[{c}] strip {'all chains' if not chains else chains} ({n} candidates)", flush=True)
        if n < MIN_STRIPPED:
            print(f"[{c}] excluded: {n} < {MIN_STRIPPED} side chains to strip", flush=True)
            continue
        se.run_case(a, f"{c}_native")


# --------------------------------------------------------------------------------------------------------------- report
def residues(rec):
    """Per stripped residue - every one, those the build failed on ("not built") as not accepted and not right (they
    count in the denominator) -: type, kept by the frozen rule, chi1 right, all chi
    right (both from the same symmetry-adjusted chi errors: sidechain_eval.chi_right), weak."""
    import sidechain_eval as se
    from celeris import sidechains as sc
    rule = dict(q=sc.Q_MARGIN, qb=sc.QB_MARGIN, ratio=sc.RATIO_MIN, z=sc.Z_MIN)
    st = [r for r in rec["rows"] if r.get("stripped")]
    f = se.features(rec["rows"], unbuilt=True)
    ok = se.passes(f, rule) & f["built_at_all"]
    assert len(ok) == len(st) == int(rec["stripped"]), (len(ok), len(st), rec["stripped"])
    return dict(type=np.array([r["residue"] for r in st]), built=ok, right=f["right"], all_right=f["all_right"],
                weak=f["weak"], not_built=int((~f["built_at_all"]).sum()),
                stubs=f["n_stubs"], stubs_built=int(se.passes(f["stub"], rule).sum()) if f["n_stubs"] else 0)


def case_numbers(d):
    n, b = len(d["built"]), int(d["built"].sum())
    w = int(d["weak"].sum())
    return dict(stripped=n, built=b, not_built=int(d.get("not_built", 0)),
                recall=float((d["built"] & d["right"]).sum() / n) if n else np.nan,
                precision=float((d["built"] & d["right"]).sum() / b) if b else np.nan,
                complete_precision=float((d["built"] & d["all_right"]).sum() / b) if b else np.nan,
                complete_recall=float((d["built"] & d["all_right"]).sum() / n) if n else np.nan,
                chi1_any=float(d["right"].mean()) if n else np.nan,
                weak=w, weak_built=float((d["built"] & d["weak"]).sum() / w) if w else np.nan,
                weak_built_n=int((d["built"] & d["weak"]).sum()))


ENDPOINTS = ("recall", "precision", "complete_recall", "complete_precision", "weak_built")


def summarise(cases, clusters, B=10000, seed=7):
    """Per-structure means (each case one vote; weak_built over cases with >= 10 weak side chains, as the sweep) and
    pooled per-residue ratios, each with a 95 % percentile bootstrap CI over clusters (structures; a development entry's
    degraded copies are one cluster)."""
    cl = sorted(set(clusters))
    idx = {c: [i for i, x in enumerate(clusters) if x == c] for c in cl}
    g = np.random.default_rng(seed)

    def stats(sel):
        cs = [cases[i] for i in sel]
        out = {}
        for k in ENDPOINTS:
            v = [c["n"][k] for c in cs if not np.isnan(c["n"][k]) and (k != "weak_built" or c["n"]["weak"] >= 10)]
            out["mean_" + k] = float(np.mean(v)) if v else np.nan
        built = np.concatenate([c["d"]["built"] for c in cs])
        right = np.concatenate([c["d"]["right"] for c in cs])
        allr = np.concatenate([c["d"]["all_right"] for c in cs])
        weak = np.concatenate([c["d"]["weak"] for c in cs])
        nb, n, nw = built.sum(), len(built), weak.sum()
        out.update(pooled_recall=(built & right).sum() / n, pooled_precision=(built & right).sum() / nb,
                   pooled_complete_recall=(built & allr).sum() / n, pooled_complete_precision=(built & allr).sum() / nb,
                   pooled_weak_built=(built & weak).sum() / nw if nw else np.nan)
        return {k: float(v) for k, v in out.items()}
    point = stats(list(range(len(cases))))
    boots = []
    for _ in range(B):
        pick = g.choice(len(cl), len(cl), replace=True)
        boots.append(stats([i for p in pick for i in idx[cl[p]]]))
    ci = {k: [float(np.nanpercentile([b[k] for b in boots], 2.5)), float(np.nanpercentile([b[k] for b in boots], 97.5))]
          for k in point}
    return dict(point=point, ci=ci, n_cases=len(cases), n_clusters=len(cl)), boots


def by_type(cases, clusters, B=10000, seed=8):
    """Pooled per residue type: stripped, built, precision, complete precision, recall, weak built; CIs over clusters."""
    cl = sorted(set(clusters))
    idx = {c: [i for i, x in enumerate(clusters) if x == c] for c in cl}
    types = sorted(set(np.concatenate([c["d"]["type"] for c in cases])))
    g = np.random.default_rng(seed)

    def stats(sel, t):
        m = [c["d"]["type"] == t for c in (cases[i] for i in sel)]
        cat = lambda k: np.concatenate([c["d"][k][mm] for c, mm in zip((cases[i] for i in sel), m)])   # noqa: E731
        b, r, ar, w = cat("built"), cat("right"), cat("all_right"), cat("weak")
        nb = b.sum()
        return dict(stripped=len(b), built=int(nb), precision=(b & r).sum() / nb if nb else np.nan,
                    complete_precision=(b & ar).sum() / nb if nb else np.nan, recall=(b & r).sum() / len(b) if len(b) else np.nan,
                    weak=int(w.sum()), weak_built=(b & w).sum() / w.sum() if w.sum() else np.nan)
    out = {}
    picks = [g.choice(len(cl), len(cl), replace=True) for _ in range(B)]
    for t in types:
        p = stats(list(range(len(cases))), t)
        bs = [stats([i for q in pk for i in idx[cl[q]]], t) for pk in picks[:2000]]
        out[t] = dict(point={k: float(v) for k, v in p.items()},
                      ci={k: [float(np.nanpercentile([b[k] for b in bs], 2.5)), float(np.nanpercentile([b[k] for b in bs], 97.5))]
                          for k in ("precision", "complete_precision", "recall", "weak_built")})
    return out


def load_cases(out, dev):
    import glob
    cases = []
    for p in sorted(glob.glob(f"{out}/*.json")):
        rec = json.load(open(p))
        d = residues(rec)
        n = case_numbers(d)
        cases.append(dict(case=rec["case"], entry=rec["entry"], res=rec["res_a"], reached=rec["reached_a"], d=d, n=n,
                          stubs=d["stubs"], stubs_built=d["stubs_built"], seconds=rec["seconds"],
                          qc_weak_fraction=n["weak"] / max(1, n["stripped"])))
    return cases


def report(a):
    from public_record import public_arguments
    held = load_cases(a.held, False)
    dev = load_cases(a.dev_out, True)
    qc = [c for c in held if c["qc_weak_fraction"] > QC_MAX_WEAK]
    held = [c for c in held if c["qc_weak_fraction"] <= QC_MAX_WEAK]
    rec = dict(experiment="side-chain acceptance rule, held-out test", date=time.strftime("%Y-%m-%d"),
               arguments=public_arguments(vars(a)), seed=SEED, bins=BINS, per_bin=PER_BIN,
               qc_excluded=[dict(case=c["case"].rsplit("_", 1)[0], weak_fraction=round(c["qc_weak_fraction"], 3)) for c in qc])
    sets = {}
    for name, cs, cl in (("held_out", held, [c["entry"] for c in held]), ("development", dev, [c["entry"] for c in dev])):
        s, _ = summarise(cs, cl)
        s["by_type"] = by_type(cs, cl)
        s["by_bin"] = {}
        for bn, (lo, hi) in BINS.items():
            sel = [i for i, c in enumerate(cs) if lo <= c["res"] < hi]
            if sel:
                sb, _ = summarise([cs[i] for i in sel], [cl[i] for i in sel], B=4000)
                s["by_bin"][bn] = sb
        s["cases"] = [dict(case=c["case"].rsplit("_", 1)[0] if name == "held_out" else DEV_ID.get(c["case"], "D??"),
                           res_a=c["res"],
                           fsc_reached_a=c["reached"], stubs=c["stubs"], stubs_built=c["stubs_built"], seconds=c["seconds"],
                           **{k: (None if isinstance(v, float) and np.isnan(v) else (round(v, 4) if isinstance(v, float) else v))
                              for k, v in c["n"].items()}) for c in cs]
        sets[name] = s
    rec.update(sets)
    with open(a.record, "w") as f:
        json.dump(rec, f, indent=1, default=lambda x: None)
    print_md(rec)


def print_md(rec):
    pct = lambda v: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.0f}"    # noqa: E731
    for name in ("development", "held_out"):
        s = rec[name]
        print(f"\n## {name}: {s['n_cases']} cases, {s['n_clusters']} structures")
        for k in sorted(s["point"]):
            lo, hi = s["ci"][k]
            print(f"{k}: {pct(s['point'][k])} % [{pct(lo)} - {pct(hi)}]")
    print("\n| Case | Res | Stripped | Built | Precision | Complete | Recall | chi1 any | Weak | Weak built | Stubs built |")
    for c in rec["held_out"]["cases"]:
        print(f"| {c['case']} | {c['res_a']:g} | {c['stripped']} | {c['built']} | {pct(c['precision'])} | {pct(c['complete_precision'])} | "
              f"{pct(c['recall'])} | {pct(c['chi1_any'])} | {c['weak']} | {pct(c['weak_built'])} | {c['stubs_built']} / {c['stubs']} |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd")
    p.add_argument("--list", default="")
    p.add_argument("--data", default="")
    p.add_argument("--out", default="")
    p.add_argument("--held", default="")
    p.add_argument("--dev-out", dest="dev_out", default="")
    p.add_argument("--record", default="")
    p.add_argument("--dev", action="store_true")
    p.add_argument("cases", nargs="*")
    a = p.parse_args()
    {"select": select, "fetch": fetch, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
