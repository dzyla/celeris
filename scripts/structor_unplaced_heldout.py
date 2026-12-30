# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Hold-out check of Structor's `unplaced` composition rule (records/benchmarks/structor-unplaced-composition.md,
section "Hold-out check"): the trace with every unplaced chain kept against the trace bounded by the stated
composition, on deposited EMDB maps that the rule's development never saw.

    python scripts/structor_unplaced_heldout.py cases --lists L1.json,L2.json --data D1,D2 --dev DEV1,DEV2 \
        --split SPLIT.json --map PRIVATE_MAP.json OUT_CASES.json
    python scripts/structor_unplaced_heldout.py run CASES.json OUT_DIR [--only H01,H02]
    python scripts/structor_unplaced_heldout.py score CASES.json OUT_DIR RECORD.json

cases: every entry of the benchmark lists (JSON with "entries": [{pdb, emd, res}]) whose full map and deposited mmCIF
are in one of the data folders (emd_N.map, <pdb>.cif), minus entries of the tracer's split (any part: the networks'
training, the validation maps and the sealed test maps the rule was found on) and entries with a protein entity that
shares at least half of its 8-residue words with an entity of a development map (DEV folders: per-map caches
<EMDB>.npz holding seq_<entity> arrays of the sealed test and validation maps). Case IDs H01, H02, ... in list order;
PRIVATE_MAP gets the case -> entry mapping (keep it out of the repository).

run (GPU): per case the full map read as the job reads it (importmap._header, padded to a cube by importmap._cube),
the sequences of the deposited model's protein entities (entity_poly, canonical sequence; copies = the entity's chains
in the deposited model; identical sequences merged as structor.sample_sequences merges them), the detector once,
then structor.trace_map twice on the same candidates: `unplaced` keep and composition (copies stated). No symmetry,
hand check, mask, nucleic acid or refinement (the trace stage, as in the record's test run). OUT_DIR/<case>.npz holds
each arm's C-alphas in the map's frame (the deposited model's frame) and OUT_DIR/<case>.json the stats.

score: per case and arm, C-alphas matched one to one within 3 A to the deposited protein C-alphas (all chains, first
conformer; most pairs, then least total distance - the sealed test's matching), recall and precision; pooled sums,
bootstrap intervals over cases (2,000 draws, seed 0) and the protocol's verdict (PASS / FAIL / INCONCLUSIVE, criteria in
the record). The record holds case IDs only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

MATCH_A = 3.0
KMER = 8
SHARE = 0.5
SEED, DRAWS = 0, 2000
# verdict (fixed with the protocol, before any run): per case F1 = 2 P R / (P + R) within 3 A
CASE_F1_DROP = 0.005        # a case is worse when composition's F1 is lower than keep's by more than this
CASE_RECALL_DROP = 0.02     # ... or its recall is lower by more than this
POOLED_RECALL_DROP = 0.01   # pooled recall may fall by at most this
MIN_CHANGED = 3             # fewer changed cases: the check shows no harm but not the gain (INCONCLUSIVE)


# ------------------------------------------------------------------------------------------------- inputs
def _lines(path):
    with open(path, "rt", encoding="utf-8", errors="replace") as f:
        return f.read().split("\n")


def protein_entities(cif: str) -> list:
    """[(entity id, canonical sequence, [chains])] of the polypeptide(L) entities of a deposited mmCIF."""
    from celeris import modelval as mv
    out = []
    for r in mv.cif_category(_lines(cif), "entity_poly"):
        if str(r.get("type", "")).strip("'\"").lower() != "polypeptide(l)":
            continue
        seq = "".join(str(r.get("pdbx_seq_one_letter_code_can", "")).split()).upper()
        chains = [c for c in str(r.get("pdbx_strand_id", "")).split(",") if c and c not in "?."]
        if seq and seq not in "?.":
            out.append((str(r.get("entity_id")), seq, chains))
    return out


def sample_of(cif: str):
    """(seqs, copies) as the Structor job gets them from a sample stating the deposited entities and their chains."""
    from celeris import structor as so
    comps = [dict(name=f"entity {e}", chains=", ".join(ch), copies=max(len(ch), 1), kind="protein", sequence=q)
             for e, q, ch in protein_entities(cif)]
    if not comps or any(not c["chains"] for c in comps):
        raise ValueError("the deposited model's protein entities or their chains could not be read")
    seqs, _chains, info = so.sample_sequences(None, comps=comps)
    return seqs, {c["name"]: int(c["copies"]) for c in info}


def _words(q):
    return {q[k:k + KMER] for k in range(len(q) - KMER + 1)}


def dev_words(dirs) -> tuple:
    """(8-residue word sets of the development maps' entities, maps read)."""
    import glob
    out, maps = [], 0
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(f)
            out += [_words(str(z[k])) for k in z.files if k.startswith("seq_")]
            maps += 1
    return [w for w in out if w], maps


def shares_dev(cif: str, dev: list) -> bool:
    for _e, q, _c in protein_entities(cif):
        w = _words(q)
        if w and any(len(w & d) >= SHARE * len(w) for d in dev):
            return True
    return False


def cmd_cases(a):
    split = json.load(open(a.split))
    used = {str(e.get("emdb", "")).upper() for v in split.values() for e in v} | \
           {str(e.get("pdb", "")).lower() for v in split.values() for e in v}
    dev, n_dev = dev_words([d for d in a.dev.split(",") if d])
    n_split = sum(len(split.get(k, [])) for k in ("test", "val"))
    if n_dev < n_split:
        raise SystemExit(f"the development caches hold {n_dev} maps, the split's test and validation lists {n_split}")
    cases, excluded, k = [], [], 0
    for lp in a.lists.split(","):
        for e in json.load(open(lp))["entries"]:
            pdb, emd = str(e["pdb"]).lower(), int(e["emd"])
            mp = cif = None
            for d in a.data.split(","):
                if os.path.exists(os.path.join(d, f"emd_{emd}.map")) and os.path.exists(os.path.join(d, f"{pdb}.cif")):
                    mp, cif = os.path.join(d, f"emd_{emd}.map"), os.path.join(d, f"{pdb}.cif")
                    break
            if mp is None:                  # (not an exclusion the protocol allows: stop)
                raise SystemExit(f"{pdb}: no map or model in the data folders")
            why = ("in the tracer's split" if f"EMD-{emd}" in used or pdb in used else
                   "an entity shared with a development map" if shares_dev(cif, dev) else "")
            if why:
                excluded.append(dict(pdb=pdb, emd=emd, why=why))
                continue
            k += 1
            cases.append(dict(case=f"H{k:02d}", pdb=pdb, emd=emd, res=float(e["res"]), map=mp, cif=cif))
    json.dump(dict(cases=cases, excluded=excluded), open(a.out_cases, "w"), indent=1)
    json.dump({c["case"]: f"{c['pdb']} / EMD-{c['emd']}" for c in cases}, open(a.map, "w"), indent=1)
    print(f"{len(cases)} cases, {len(excluded)} excluded: " +
          ", ".join(f"{x['pdb']} ({x['why']})" for x in excluded), flush=True)


# ------------------------------------------------------------------------------------------------- run
def cmd_run(a):
    import torch
    from celeris import gpu
    from celeris import importmap as IM
    from celeris import structor as so
    cases = json.load(open(a.cases))["cases"]
    only = {x for x in a.only.split(",") if x}
    dev = gpu.default()
    W = so.load_weights("", dev, log=lambda *x, **k: None)
    os.makedirs(a.out, exist_ok=True)
    for c in cases:
        if only and c["case"] not in only:
            continue
        if os.path.exists(os.path.join(a.out, c["case"] + ".json")):
            continue
        try:                                # several workers may share a case list: the first to claim a case runs it
            os.close(os.open(os.path.join(a.out, c["case"] + ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        t0 = time.perf_counter()
        row = dict(case=c["case"], res=c["res"])
        try:
            v, apix, org = IM._header(c["map"])
            v, org, _ = IM._cube(np.asarray(v, np.float32), np.asarray(org, float), apix)
            seqs, copies = sample_of(c["cif"])
            row.update(apix=apix, box=int(v.shape[0]), entities=len(seqs), copies=copies,
                       sequence_residues=int(sum(len(q) * copies[e] for e, q in seqs.items())))
            cand = so.detect(v, apix, W, dev, log=lambda *x, **k: None)
            arms = {}
            for how in ("keep", "composition"):
                r = so.trace_map(v, apix, seqs, W, dev, candidates=cand, log=lambda *x, **k: None, unplaced=how,
                                 copies=copies)
                ca = np.asarray(r["trace"].xyz, float) + np.asarray(org, float)[None]
                arms[how] = ca
                st = r["stats"]
                row[how] = dict(residues=int(len(ca)), residues_placed=int(st["residues_placed"]),
                                residues_beyond_composition=int(st.get("residues_beyond_composition") or 0),
                                composition_residues=st.get("composition_residues"))
            np.savez_compressed(os.path.join(a.out, c["case"] + ".npz"), **{k: x.astype(np.float32) for k, x in arms.items()})
        except Exception as ex:                                     # noqa: BLE001 - recorded, scored as no model
            row["error"] = repr(ex)[:300]
        row["seconds"] = round(time.perf_counter() - t0, 1)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        json.dump(row, open(os.path.join(a.out, c["case"] + ".json"), "w"), indent=1, default=float)
        print(c["case"], row.get("error") or {k: row[k]["residues"] for k in ("keep", "composition")},
              row["seconds"], "s", flush=True)


# ------------------------------------------------------------------------------------------------- score
PROTEIN = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO",
           "SER", "THR", "TRP", "TYR", "VAL", "MSE", "SEC", "PYL"}


def deposited_ca(cif: str) -> np.ndarray:
    """C-alphas of the deposited model's protein residues (first conformer of each): standard amino acids anywhere, and
    any residue with N, CA and C in a chain of a polypeptide entity (modified amino acids such as M3L or DAL)."""
    from celeris import modelval as mv
    m = mv.read_model(cif)
    prot_chains = {c for _e, _q, ch in protein_entities(cif) for c in ch}
    names = {}
    for i in range(len(m)):
        names.setdefault((str(m.chain[i]), str(m.resseq[i])), set()).add(str(m.name[i]))
    seen, out = set(), []
    for i in np.flatnonzero((m.name == "CA") & (np.char.upper(np.asarray(m.element).astype(str)) == "C")):
        key = (str(m.chain[i]), str(m.resseq[i]))
        if str(m.resname[i]).upper() not in PROTEIN and not (
                key[0] in prot_chains and {"N", "CA", "C"} <= names.get(key, set())):
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(m.xyz[i])
    return np.asarray(out, float).reshape(-1, 3)


def match(t, m, r: float = MATCH_A) -> int:
    """Pairs of a one-to-one matching of t and m within r A: most pairs, then least total distance (per connected
    component of the within-r graph, linear_sum_assignment with non-edges priced above any set of edges)."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    if not len(t) or not len(m):
        return 0
    nb = cKDTree(t).query_ball_tree(cKDTree(m), r)
    ti = np.array([i for i, js in enumerate(nb) for _ in js], int)
    mj = np.array([j for js in nb for j in js], int)
    if not len(ti):
        return 0
    nt = len(t)
    g = coo_matrix((np.ones(len(ti)), (ti, nt + mj)), shape=(nt + len(m),) * 2)
    _n, lab = connected_components(g, directed=False)
    big = 1e6
    pairs = 0
    comp = lab[ti]
    for c in np.unique(comp):
        sel = comp == c
        a, b = ti[sel], mj[sel]
        ua, ia = np.unique(a, return_inverse=True)
        ub, ib = np.unique(b, return_inverse=True)
        if len(ua) == 1 or len(ub) == 1:
            pairs += 1
            continue
        cost = np.full((len(ua), len(ub)), big)
        cost[ia, ib] = np.linalg.norm(t[a] - m[b], axis=1)
        ra, cb = linear_sum_assignment(cost)
        pairs += int((cost[ra, cb] < big).sum())
    return pairs


def f1(p, r):
    return 0.0 if p + r <= 0 else 2 * p * r / (p + r)


def _boot(counts, rng, draws=DRAWS):
    """95 % intervals over cases of pooled precision / recall per arm and their differences; counts (n, 2 arms, 4) =
    matched, deposited, matched (model side), model residues."""
    n = len(counts)
    out = {}
    stats = []
    for _ in range(draws):
        s = counts[rng.integers(0, n, n)].sum(0)
        p = s[:, 2] / np.maximum(s[:, 3], 1)
        rc = s[:, 0] / np.maximum(s[:, 1], 1)
        stats.append([p[0], p[1], rc[0], rc[1], p[1] - p[0], rc[1] - rc[0]])
    stats = np.asarray(stats)
    for k, name in enumerate(("precision_keep", "precision_composition", "recall_keep", "recall_composition",
                              "precision_difference", "recall_difference")):
        out[name] = [round(float(np.percentile(stats[:, k], 2.5)), 4), round(float(np.percentile(stats[:, k], 97.5)), 4)]
    return out


def cmd_score(a):
    from public_record import public_arguments
    cases = json.load(open(a.cases))
    per, counts = [], []
    for c in cases["cases"]:
        jf, nf = os.path.join(a.out, c["case"] + ".json"), os.path.join(a.out, c["case"] + ".npz")
        row = json.load(open(jf)) if os.path.exists(jf) else dict(case=c["case"], error="not run")
        t = deposited_ca(c["cif"])
        arms = dict(np.load(nf)) if os.path.exists(nf) and not row.get("error") else {}
        rec = dict(case=c["case"], res=c["res"], deposited=int(len(t)), error=row.get("error"),
                   entities=row.get("entities"))
        cc, raw = [], {}
        for how in ("keep", "composition"):
            m = np.asarray(arms.get(how, np.zeros((0, 3))), float)
            k = match(t, m)
            p, r = k / max(len(m), 1), k / max(len(t), 1)
            raw[how] = (f1(p, r), r)
            rec[how] = dict(residues=int(len(m)), matched=int(k), precision=round(p, 4), recall=round(r, 4),
                            f1=round(f1(p, r), 4), **{q: row.get(how, {}).get(q) for q in
                                                       ("residues_placed", "residues_beyond_composition",
                                                        "composition_residues")})
            cc.append([k, len(t), k, len(m)])
        rec["changed"] = rec["keep"]["residues"] != rec["composition"]["residues"]
        if not rec["changed"] and arms:
            rec["identical_trace"] = bool(np.array_equal(arms["keep"], arms["composition"]))
        rec["worse"] = bool(raw["composition"][0] < raw["keep"][0] - CASE_F1_DROP or      # (unrounded)
                            raw["composition"][1] < raw["keep"][1] - CASE_RECALL_DROP)
        per.append(rec)
        counts.append(cc)
    counts = np.asarray(counts, float)
    s = counts.sum(0)
    pooled = {how: dict(precision=round(float(s[i, 2] / max(s[i, 3], 1)), 4), recall=round(float(s[i, 0] / max(s[i, 1], 1)), 4),
                        residues=int(s[i, 3]), matched=int(s[i, 0]), deposited=int(s[i, 1]))
              for i, how in enumerate(("keep", "composition"))}
    ci = _boot(counts, np.random.default_rng(SEED))
    changed = [r["case"] for r in per if r["changed"]]
    worse = [r["case"] for r in per if r["worse"]]
    dprec = s[1, 2] / max(s[1, 3], 1) - s[0, 2] / max(s[0, 3], 1)                 # (unrounded)
    drec = s[1, 0] / max(s[1, 1], 1) - s[0, 0] / max(s[0, 1], 1)
    if worse or dprec < 0 or drec < -POOLED_RECALL_DROP:
        verdict = "FAIL"
    elif len(changed) < MIN_CHANGED:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS"
    out = dict(script="scripts/structor_unplaced_heldout.py", arguments=public_arguments(a),
               criteria=dict(case_f1_drop=CASE_F1_DROP, case_recall_drop=CASE_RECALL_DROP,
                             pooled_recall_drop=POOLED_RECALL_DROP, min_changed=MIN_CHANGED, match_a=MATCH_A),
               n_cases=len(per), excluded=[x["why"] for x in cases.get("excluded", [])],
               pooled=pooled, intervals=ci, changed=changed, worse=worse, verdict=verdict, cases=per)
    json.dump(out, open(a.record, "w"), indent=1)
    print(json.dumps(dict(pooled=pooled, intervals=ci, changed=changed, worse=worse, verdict=verdict), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cases")
    p.add_argument("--lists", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--dev", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("out_cases")
    p = sub.add_parser("run")
    p.add_argument("cases")
    p.add_argument("out")
    p.add_argument("--only", default="")
    p = sub.add_parser("score")
    p.add_argument("cases")
    p.add_argument("out")
    p.add_argument("record")
    a = ap.parse_args(argv)
    dict(cases=cmd_cases, run=cmd_run, score=cmd_score)[a.cmd](a)


if __name__ == "__main__":
    main()
