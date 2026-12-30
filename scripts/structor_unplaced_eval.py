# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor with sequences: where are a model's unmatched residues, and what does the composition rule for unplaced
pieces change? (records/benchmarks/structor-unplaced-composition.md)

    python scripts/structor_unplaced_eval.py --harness DIR CACHE_DIR MODEL_DIR OUT.json [--rows] [--ma MA_DIR --raw RAW_DIR]
        [--pattern '{d}/{e}.cif'] [--only EMD-1,EMD-2]

Per map: the written model's residues split into placed (in a chain registered to a sequence) and unplaced (poly-Ala
chains: with --rows, chains with no residue named_by "sequence" in MODEL_DIR/<EMDB>.rows.json, else chains that are all
ALA); precision / recall of C-alpha within 3 A (one to one, the sealed test's matching) per local-resolution band (< 3,
3 - 3.5, 3.5 - 4, 4 - 5, > 5 A, all) for the whole model, the placed residues alone, the unplaced alone (and the
unmatched residues by class: `unmatched`), rules by distance of an unplaced chain to the placed model (6 / 10 / 15 A)
and the composition rule replayed on the model (`budget`: placed residues first, then unplaced chains nearest the placed
model while the model holds at most the sum over entities of sequence length x copies; copies = the deposited chains of
the entity, or the copies the placed residues fill when more - the job's rule with the deposited chains as the stated
copies; without rows the placed residues' entities are unknown and only the deposited copies count, and ties are not
broken by score). With --ma: ModelAngelo's sequence model on the same maps, and bootstrap intervals over maps. A rows
file's `seq_dropped` (entities left out of the run's sequences) removes those entities from the deposited model and the
budget. --harness: the development checkout holding the tracer and builder harness (fetch, evaluate, run_build.ma_shift; not
part of this repository).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

EDGES = [3.0, 3.5, 4.0, 5.0]
RULES = ("full", "placed_only", "unplaced_only", "near6", "near10", "near15", "budget")


def band_of(lres, res):
    x = np.where(np.isfinite(lres), lres, res)
    return np.searchsorted(EDGES, x, side="right")


def counts(match, t_ca, t_band, m_ca):
    """Per band (5) and all: recall numerator, recall denominator, precision numerator, precision denominator."""
    from scipy.spatial import cKDTree
    nb = len(EDGES) + 1
    out = np.zeros((nb + 1, 4))
    ti, pi = match(t_ca, m_ca, 3.0) if len(m_ca) else (np.zeros(0, int), np.zeros(0, int))
    mb = t_band[cKDTree(t_ca).query(m_ca)[1]] if len(m_ca) else np.zeros(0, int)
    mm, mt = np.zeros(len(m_ca), bool), np.zeros(len(t_ca), bool)
    mm[pi], mt[ti] = True, True
    for b in range(nb):
        out[b] = [mt[t_band == b].sum(), (t_band == b).sum(), mm[mb == b].sum(), (mb == b).sum()]
    out[nb] = out[:nb].sum(0)
    return out


def unmatched(match, t_ca, m_ca, unpl) -> dict:
    """The model residues the one-to-one matching leaves unmatched, by class and placed / unplaced: dup (C-alpha within
    3 A of a matched model C-alpha: the same place traced twice), near (within 5 A of a deposited C-alpha: displaced),
    far (further: density the deposited model does not hold, or a false build)."""
    from scipy.spatial import cKDTree
    out = {f"{c}_{p}": 0 for c in ("dup", "near", "far") for p in ("placed", "unplaced")}
    if not len(m_ca):
        return out
    _ti, pi = match(t_ca, m_ca, 3.0)
    ok = np.zeros(len(m_ca), bool)
    ok[pi] = True
    w = np.flatnonzero(~ok)
    if not len(w):
        return out
    dm = cKDTree(m_ca[ok]).query(m_ca[w])[0] if ok.any() else np.full(len(w), np.inf)
    dt = cKDTree(t_ca).query(m_ca[w])[0]
    cls = np.where(dm < 3.0, "dup", np.where(dt < 5.0, "near", "far"))
    for c in ("dup", "near", "far"):
        out[f"{c}_placed"] = int(((cls == c) & ~unpl[w]).sum())
        out[f"{c}_unplaced"] = int(((cls == c) & unpl[w]).sum())
    return out


def one_map(H, a, cp):
    from scipy.spatial import cKDTree
    fetch, match = H["fetch"], H["match"]
    e = os.path.basename(cp)[:-4]
    mp = a.pattern.format(d=a.models, e=e)
    if not os.path.exists(mp):
        return e, None
    z = np.load(cp)
    rp = os.path.join(a.models, e + ".rows.json")
    rj = json.load(open(rp)) if os.path.exists(rp) else {}
    sdrop = [str(x) for x in rj.get("seq_dropped", [])]
    ent_all = np.asarray(z["t_entity"]).astype(str)
    tk = ~np.isin(ent_all, sdrop)
    t_ca = z["t_ca"][tk]
    res = float(z["res"]) if "res" in z.files else np.nan
    t_band = band_of((z["t_lres"] if "t_lres" in z.files else np.full(len(ent_all), np.nan))[tk], res)
    mm = fetch.read_model(mp, need_backbone=False)
    ca, aa, chain = np.asarray(mm["ca"], float), np.asarray(mm["aa"], int), np.asarray(mm["chain"])
    unpl, how = np.zeros(len(ca), bool), "all-ALA chains"
    if a.rows and rj.get("rows") is not None:
        import gemmi                                    # rows are in piece order, the model file in chain order: matched
        st = gemmi.read_structure(mp)                   # by chain name only (read_model numbers the chains in file order)
        names = np.array([ch.name for ch in st[0]]) if len(st) else np.array([], str)
        cname = names[chain] if len(chain) else np.array([], str)
        if set(cname.tolist()) <= {str(r["chain"]) for r in rj["rows"]}:
            placed_chains = {str(r["chain"]) for r in rj["rows"] if r["named_by"] == "sequence"}
            unpl, how = ~np.isin(cname, list(placed_chains)), "rows"
        else:
            how = "rows chains differ from the model's: all-ALA chains"
    if how != "rows":
        for c in np.unique(chain):                      # fetch's residue order: ALA first
            if (aa[chain == c] == 0).all():
                unpl[chain == c] = True
    C = lambda x: counts(match, t_ca, t_band, x)
    r = dict(n_model=int(len(ca)), n_unplaced=int(unpl.sum()), n_truth=int(len(t_ca)), how=how, seq_dropped=sdrop,
             full=C(ca).tolist(), placed_only=C(ca[~unpl]).tolist(), unplaced_only=C(ca[unpl]).tolist(),
             unmatched=unmatched(match, t_ca, ca, unpl))
    seqs = {k[4:]: str(z[k]) for k in z.files if k.startswith("seq_") and k[4:] not in sdrop}
    chn = z["t_chain"]
    placed_e = {}                                       # copies: the deposited chains of the entity, or more when the
    if how == "rows":                                   # placed residues fill more (structor_trace.composition_budget)
        for row in rj["rows"]:
            if row["named_by"] == "sequence" and row.get("entity") is not None:
                placed_e[str(row["entity"])] = placed_e.get(str(row["entity"]), 0) + 1
    budget = int(sum(len(q) * max(len(np.unique(chn[ent_all == k])), -(-placed_e.get(k, 0) // max(len(q), 1)))
                     for k, q in seqs.items()))
    ucs = list(np.unique(chain[unpl]))
    tree = cKDTree(ca[~unpl]) if (~unpl).any() else None
    dist = {c: (float(tree.query(ca[(chain == c) & unpl])[0].min()) if tree is not None else np.inf) for c in ucs}
    size = {c: int(((chain == c) & unpl).sum()) for c in ucs}
    for d in (6, 10, 15):
        r[f"near{d}"] = C(ca[~unpl | np.isin(chain, [c for c in ucs if dist[c] <= d])]).tolist()
    n_left, keepc = budget - int((~unpl).sum()), []
    for c in sorted(ucs, key=lambda c: dist[c]):
        if size[c] <= n_left:
            keepc.append(c)
            n_left -= size[c]
    keep = ~unpl | np.isin(chain, keepc)
    r.update(budget=C(ca[keep]).tolist(), budget_n=int(keep.sum()), budget_res=budget)
    if a.ma:
        f, _ = H["evaluate"].find_cif(a.ma, e, "seq")
        if f:
            m2 = fetch.read_model(f, need_backbone=False)
            mo = H["ma_shift"](os.path.join(a.raw, "emd_" + e.split("-")[1] + ".map"), m2["ca"])
            r["ma_seq"] = C(np.asarray(m2["ca"]) - mo).tolist()
    return e, r


def pooled(per: dict) -> dict:
    out = {}
    for k in RULES + ("ma_seq",):
        v = [np.asarray(x[k]) for x in per.values() if k in x]
        if v:
            t = np.sum(v, 0)
            out[k] = dict(precision=np.round(t[:, 2] / np.maximum(t[:, 3], 1), 4).tolist(),
                          recall=np.round(t[:, 0] / np.maximum(t[:, 1], 1), 4).tolist(),
                          n_model=t[:, 3].astype(int).tolist(), n_maps=len(v))
    return out


def bootstrap(per: dict, pairs=(("budget", "full"), ("budget", "ma_seq"), ("full", "ma_seq")), n: int = 2000,
              seed: int = 0) -> dict:
    """Pooled precision and recall (all bands) per rule with 95 % percentile intervals over maps, and the paired
    differences of `pairs`, maps resampled with replacement (the sealed test's bootstrap: 2,000 draws, seed 0)."""
    have = {k for e in per for k in per[e]}
    pairs = [p for p in pairs if p[0] in have and p[1] in have]
    names = sorted({k for p in pairs for k in p})
    maps = [e for e in per if all(k in per[e] for k in names)]
    if not maps:
        return dict(n_maps=0)
    A = {k: np.array([np.asarray(per[e][k])[-1] for e in maps]) for k in names}      # maps x (rn, rd, pn, pd)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(maps), (n, len(maps)))
    stat = lambda X, i, num, den: X[i, num].sum(-1) / np.maximum(X[i, den].sum(-1), 1)
    out = dict(n_maps=len(maps))
    for what, num, den in (("precision", 2, 3), ("recall", 0, 1)):
        for k in names:
            b = stat(A[k], idx, num, den)
            out[f"{what}_{k}"] = [round(float(A[k][:, num].sum() / max(A[k][:, den].sum(), 1)), 4),
                                  *np.round(np.percentile(b, [2.5, 97.5]), 4).tolist()]
        for x, y in pairs:
            d = stat(A[x], idx, num, den) - stat(A[y], idx, num, den)
            v = A[x][:, num].sum() / max(A[x][:, den].sum(), 1) - A[y][:, num].sum() / max(A[y][:, den].sum(), 1)
            out[f"{what}_{x}_minus_{y}"] = [round(float(v), 4), *np.round(np.percentile(d, [2.5, 97.5]), 4).tolist()]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--harness", required=True)
    ap.add_argument("cache")
    ap.add_argument("models")
    ap.add_argument("out")
    ap.add_argument("--ma", default="")
    ap.add_argument("--raw", default="")
    ap.add_argument("--rows", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--pattern", default="{d}/{e}.cif")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(a.harness, "internal", "builder"))
    sys.path.insert(0, os.path.join(a.harness, "internal", "tracer"))
    import evaluate                                     # noqa: E402
    import fetch                                        # noqa: E402
    H = dict(fetch=fetch, evaluate=evaluate, match=evaluate.match)
    if a.ma:
        from run_build import ma_shift                  # noqa: E402
        H["ma_shift"] = ma_shift
    per = {}
    for cp in sorted(glob.glob(os.path.join(a.cache, "EMD-*.npz"))):
        if a.only and os.path.basename(cp)[:-4] not in a.only.split(","):
            continue
        e, r = one_map(H, a, cp)
        if r is None:
            continue
        per[e] = r
        f, b = np.asarray(r["full"])[-1], np.asarray(r["budget"])[-1]
        print(e, r["how"], "model", r["n_model"], "unplaced", r["n_unplaced"],
              "precision %.3f recall %.3f | composition: %d residues, precision %.3f recall %.3f" % (
                  f[2] / max(f[3], 1), f[0] / max(f[1], 1), r["budget_n"], b[2] / max(b[3], 1), b[0] / max(b[1], 1)),
              flush=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from public_record import public_arguments
    out = dict(bands=["<3", "3-3.5", "3.5-4", "4-5", ">5", "all"], per_map=per, pooled=pooled(per),
               unmatched={k: int(sum(r["unmatched"][k] for r in per.values())) for k in next(iter(per.values()))["unmatched"]}
               if per else {}, arguments=public_arguments(a))
    print("UNMATCHED", json.dumps(out["unmatched"]))
    if a.ma:
        out["bootstrap"] = bootstrap(per)
        print("BOOTSTRAP", json.dumps(out["bootstrap"]))
    json.dump(out, open(a.out, "w"), indent=1)
    for k, v in out["pooled"].items():
        print("POOLED", k, "precision", v["precision"], "recall", v["recall"])


if __name__ == "__main__":
    main()
