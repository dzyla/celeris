# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A per-data-set automatic blob threshold: the automatic blob's
candidates and its phase-randomised copy's peaks dumped per micrograph, then threshold rules evaluated on the dumps
against reference particles.

    python scripts/pick_threshold_eval.py dump-panel PANEL_DIR OUT_DIR ID [ID ...] --out DUMP_DIR   (copies of
        scripts/pick_precision.py prep; the deposited particles as placed there)
    python scripts/pick_threshold_eval.py dump-set SETS_DIR NAME [NAME ...] --out DUMP_DIR [--max-mics N]
        (the picking benchmark's sets: scripts/picking/pb.py layout, reference coordinates in truth.csv)
    python scripts/pick_threshold_eval.py eval DUMP_DIR [--json FILE]

Dump (per set, DUMP_DIR/<name>.npz): every micrograph's candidates of picking.blob_auto_candidates (the shape voted on
the first SHAPE_VOTES micrographs, then fixed, as a Pick job; noise floor 0.3; min_score 1.75 for R0), their score,
noise_ok, the job's other filters (inside, region map >= 0.05, local std <= 2, |local mean| <= 3: ok), the
micrograph's own R0 threshold (the shipped rule), the copy's peak scores, and the reference particles.
Matching: one-to-one, greedy by distance, within d/2 (and d/4), per micrograph.
Rules: R0 shipped (per micrograph); R1 pooled excess; R2 pooled local fdr; R3 pooled knee (the lowest t, as the
protocol words it) and R3h (the highest t, the parenthesis' reading); R2m / R3m / R3hm per micrograph; each pooled rule
also from the first k micrographs only (Live; the shape was voted on the first 8, so prefixes of 2 and 5 use it before a
session would have it). Every rule estimates from the candidates past the job's filters and the noise floor (`_cand`)
and the copy's peaks (unfiltered: they have no filters). Set names are public IDs or ih<k> (`public_name`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from public_record import public_arguments  # noqa: E402

MIN_SCORE = 1.75          # the shipped floor (picking.BLOB_MIN_SCORE); every rule's threshold is at least this
NOISE_FLOOR = 0.3         # the shipped noise floor (picking.BLOB_NOISE_FLOOR)
FDR_BINS, FDR_SMOOTH, LFDR = 40, 3, 0.5
KNEE = 0.95
LIVE_K = (2, 5, 10, 20, 50)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ the dump
def _one(img, apix, d, ctf, optics, dark, shape, inside_fn, region_fn):
    import torch  # noqa: F401
    from celeris import picking as pk
    shapes = None if shape is None else {shape: pk.BLOB_SHAPES[shape]}
    # one copy, as when this study ran: its rules count the copy's peaks as one copy's
    # (picking.BLOB_NULL_COPIES now pools 8)
    c = pk.blob_auto_candidates(img, apix, d, ctf, optics, dark, 0.5, shapes=shapes, noise_floor=NOISE_FLOOR,
                                min_score=MIN_SCORE, null_copies=1)
    ok = inside_fn(c.xy_a) & (region_fn(c.xy_a) >= 0.05) & (c.local_std <= 2.0) & (np.abs(c.local_mean) <= 3.0)
    nok = c.noise_ok if c.noise_ok is not None else np.ones(len(c.score), bool)
    return c, dict(xy=c.xy_a.astype(np.float32), score=c.score.astype(np.float32), ok=ok, noise_ok=nok,
                   th0=float(c.default_threshold), null=np.asarray(c.null_score, np.float32))


def _vote(items, n=8):
    """The shape a Pick job's first n micrographs choose (items: each one's Candidates.shape_counts; picking.shape_voted)."""
    from celeris import picking as pk
    return pk.shape_voted(items[:n])


def _save(path, mics, d, meta):
    """mics: list of dicts (xy, score, ok, noise_ok, th0, null, truth)."""
    out = dict(d=np.float32(d), meta=np.array(json.dumps(meta)))
    for k in ("xy", "score", "ok", "noise_ok", "null", "truth"):
        out[k] = np.concatenate([m[k] for m in mics]) if mics else np.zeros(0)
        out[k + "_n"] = np.array([len(m[k]) for m in mics], np.int64)
    out["th0"] = np.array([m["th0"] for m in mics], np.float32)
    np.savez_compressed(path, **out)


def _dump(loader, items, d, dark, optics, out_path, meta):
    """items: keys loader takes; loader(key) -> (img, apix, ctf, inside_fn, region_fn, truth). The shape: voted by the
    first SHAPE_VOTES micrographs picked with every shape (as a Pick job), then every micrograph with it."""
    from celeris.pipeline import SHAPE_VOTES
    votes = []
    for key in items[:SHAPE_VOTES]:
        img, apix, ctf, ins, reg, _ = loader(key)
        votes.append(_one(img, apix, d, ctf, optics, dark, None, ins, reg)[0].shape_counts)
    shape = _vote(votes, SHAPE_VOTES)
    mics = []
    for key in items:
        img, apix, ctf, ins, reg, truth = loader(key)
        r = _one(img, apix, d, ctf, optics, dark, shape, ins, reg)[1]
        r["truth"] = np.asarray(truth, np.float32).reshape(-1, 2)
        mics.append(r)
    _save(out_path, mics, d, dict(meta, shape=shape, micrographs=len(mics)))
    return shape, len(mics)


def dump_panel(a):
    import torch
    import pick_precision as pp
    from celeris import gpu, pipeline as pl, regions as rg
    dev = gpu.default() if torch.cuda.is_available() else torch.device("cpu")
    os.makedirs(a.out, exist_ok=True)
    for eid in a.ids:
        E = pp.Entry(a.panel_dir, a.out_dir, eid)
        mc = E.store.job(pp.MC)
        opt = pl.optics_of(E.store, mc)
        mids = E.mids[: a.max_mics] if a.max_mics else E.mids

        def loader(m):
            pl._mem.clear()
            img, apix, ctf = pl._load_mic(E.store, mc, int(m))
            img = img.to(dev)
            rm = rg.region_map(img, apix)
            return (img, apix, ctf, lambda xy: np.asarray(pl._inside(img, apix, xy), bool),
                    lambda xy: rm.ice_margin(xy, 0.5 * E.d), E.placed[m])
        shape, n = _dump(loader, list(mids), E.d, True, opt, os.path.join(a.out, f"panel_{eid}.npz"),
                         dict(kind="panel", entry=eid))
        log(f"[{eid}] {n} micrographs, shape {shape}")


def public_name(name: str, private: list) -> str:
    """A set's name in a record: its public ID (EMPIAR-n, CryoPPP's curated sets C-n), else ih<k> - k = its place
    among the non-public names given (private: that list, in command-line order)."""
    if name == "bgal":
        return "EMPIAR-10204"
    if name.startswith("cryoppp_x"):
        return "EMPIAR-" + name[len("cryoppp_x"):]
    if name.startswith("cryoppp_"):
        return "C-" + name[len("cryoppp_"):]
    if name.startswith("empiar_"):
        return "EMPIAR-" + name[len("empiar_"):]
    if name.startswith(("EMPIAR-", "C-")) or (name.startswith("ih") and name[2:].isdigit()):
        return name
    return f"ih{private.index(name) + 1}" if name in private else "ih?"


def dump_set(a):
    import torch
    sys.path.insert(0, os.path.join(HERE, "picking"))
    import pb
    from celeris import gpu, regions as rg
    dev = gpu.default() if torch.cuda.is_available() else torch.device("cpu")
    os.makedirs(a.out, exist_ok=True)
    pb.ROOT = os.path.dirname(os.path.abspath(a.sets_dir.rstrip("/")))
    private = [n for n in a.names if public_name(n, []) == "ih?"]
    for name in a.names:
        S = pb.BenchSet(name)
        opt = S.optics()
        dark = bool(S.meta.get("dark", True))
        stems = [s for s in S.mics.stem.tolist() if s in S.truth]
        if a.max_mics:
            stems = stems[: a.max_mics]

        def loader(stem):
            img, apix, ctf, r = S.load(stem, dev)
            x0, x1, y0, y1 = (float(getattr(r, k)) * float(r.apix) for k in ("x0", "x1", "y0", "y1"))
            rm = rg.region_map(img, apix, dark=dark)
            return (img, apix, ctf,
                    lambda xy: (xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1),
                    lambda xy: rm.ice_margin(xy, 0.5 * S.diameter), S.truth[stem])
        pub = public_name(name, private)                       # never the set's own folder name in a dump
        shape, n = _dump(loader, stems, S.diameter, dark, opt, os.path.join(a.out, f"set_{pub}.npz"),
                         dict(kind="set", set=pub, role=S.meta.get("role")))
        log(f"[{pub}] {n} micrographs, shape {shape}")


# ------------------------------------------------------------------------------------------------ the rules
def _split(z, k):
    n = z[k + "_n"]
    idx = np.r_[0, np.cumsum(n)]
    return [z[k][idx[i]:idx[i + 1]] for i in range(len(n))]


def load(path):
    z = dict(np.load(path, allow_pickle=False))
    mics = []
    xy, sc, ok, no, nu, tr = (_split(z, k) for k in ("xy", "score", "ok", "noise_ok", "null", "truth"))
    for i in range(len(sc)):
        mics.append(dict(xy=xy[i].reshape(-1, 2), score=sc[i], ok=ok[i].astype(bool), noise_ok=no[i].astype(bool),
                         null=nu[i], truth=tr[i].reshape(-1, 2), th0=float(z["th0"][i])))
    return mics, float(z["d"]), json.loads(str(z["meta"]))


def excess_rule(R, N):
    from celeris import picking as pk
    th = min(pk.fdr_threshold(R, N, pk.BLOB_FDR)[0], pk.excess_threshold(R, N, pk.BLOB_KEEP))
    return th if np.isfinite(th) else (float(R.max()) + 1 if len(R) else MIN_SCORE)


def pi0_of(R, N):
    """Noise peaks among R per peak of N, as a count ratio: pi0 = R(t < m) / N(t < m), m the median of N (below it peaks
    are noise), at most len(R) / len(N) (every real peak noise). R may be filtered (the job's filters) where N is not
    (the copy's peaks have none): the ratio measured below m carries that."""
    if not len(N) or not len(R):
        return 1.0
    m = np.median(N)
    nr, nn = (R < m).sum(), (N < m).sum()
    return float(min(len(R) / len(N), nr / nn)) if nn else len(R) / len(N)


def lfdr_rule(R, N):
    """R2: the lowest bin edge above which every bin's local fdr pi0 n / r is <= LFDR (n, r: counts of N and R in the
    same 40 quantile bins of R, smoothed; pi0 the count ratio of pi0_of - n is not rescaled again: scaling it twice,
    by pi0 and by len(R) / len(N), was an error)."""
    if len(R) < 20 or len(N) < 20:
        return excess_rule(R, N)
    p0 = pi0_of(R, N)
    edges = np.unique(np.quantile(R, np.linspace(0, 1, FDR_BINS + 1)))
    if len(edges) < 4:
        return excess_rule(R, N)
    r = np.histogram(R, edges)[0].astype(float)
    n = np.histogram(N, edges)[0].astype(float)
    k = np.ones(FDR_SMOOTH) / FDR_SMOOTH
    r, n = np.convolve(r, k, "same"), np.convolve(n, k, "same")
    f = p0 * n / np.maximum(r, 1e-9)
    bad = np.flatnonzero(f > LFDR)
    i = bad[-1] + 1 if len(bad) else 0
    return float(edges[min(i, len(edges) - 1)])


def _knee(R, N, lowest):
    if not len(R):
        return MIN_SCORE
    p0 = pi0_of(R, N)
    o = np.sort(R)[::-1]
    Ns = np.sort(N)
    e = np.arange(1, len(o) + 1) - p0 * (len(Ns) - np.searchsorted(Ns, o))
    if e.max() <= 0:
        return float(o[0]) + 1
    ok = np.flatnonzero(e >= KNEE * e.max())
    return float(o[ok[-1] if lowest else ok[0]])


def knee_rule(R, N):
    """R3 as the protocol words it: the LOWEST t with E(t) = R(>= t) - pi0 N(>= t) >= KNEE max E (past the maximum, on
    the noise side)."""
    return _knee(R, N, True)


def knee_high_rule(R, N):
    """R3h, the first implementation and the protocol's parenthesis ("95 % of the estimated particles
    kept"): the HIGHEST t with E(t) >= KNEE max E (before the maximum)."""
    return _knee(R, N, False)


RULES = dict(R1=excess_rule, R2=lfdr_rule, R3=knee_rule, R3h=knee_high_rule)


def match_count(xy, truth, r):
    """one-to-one greedy matches within r"""
    from scipy.spatial import cKDTree
    if not len(xy) or not len(truth):
        return 0
    pairs = cKDTree(xy).sparse_distance_matrix(cKDTree(truth), r, output_type="ndarray")
    if not len(pairs):
        return 0
    pairs = pairs[np.argsort(pairs["v"], kind="stable")]
    ua, ub, n = set(), set(), 0
    for i, j in zip(pairs["i"], pairs["j"]):
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            n += 1
    return n


def score_keep(mics, ths, d):
    """precision / recall (d/2, d/4) of the picks kept at per-micrograph thresholds ths"""
    out = {}
    for tag, r in (("h", d / 2), ("q", d / 4)):
        tp = n = dep = 0
        for m, th in zip(mics, ths):
            k = m["ok"] & m["noise_ok"] & (m["score"] >= max(th, MIN_SCORE))
            n += int(k.sum())
            dep += len(m["truth"])
            tp += match_count(m["xy"][k], m["truth"], r)
        out[f"precision_{tag}"] = round(tp / max(n, 1), 4)
        out[f"recall_{tag}"] = round(tp / max(dep, 1), 4)
        out["picks"] = n
    return out


def _cand(m):
    """A micrograph's candidate scores the rules estimate from: those past the job's filters and the noise floor."""
    return m["score"][m["ok"] & m["noise_ok"]]


def eval_one(mics, d):
    res = {}
    res["R0"] = dict(score_keep(mics, [m["th0"] for m in mics], d), threshold_median=round(float(np.median([m["th0"] for m in mics])), 3))
    R = np.concatenate([_cand(m) for m in mics])          # the protocol's candidates: after the job's filters
    N = np.concatenate([m["null"] for m in mics])          # and the noise floor (the copy's peaks have no filters)
    for name, f in RULES.items():
        th = max(f(R, N), MIN_SCORE)
        res[name] = dict(score_keep(mics, [th] * len(mics), d), threshold=round(th, 3))
        if name in ("R2", "R3", "R3h"):               # per micrograph
            ths = [max(f(_cand(m), m["null"]), MIN_SCORE) for m in mics]
            res[name + "m"] = dict(score_keep(mics, ths, d), threshold_median=round(float(np.median(ths)), 3))
        live = {}
        for k in LIVE_K:                              # from the first k micrographs only
            if k > len(mics):
                continue
            Rk = np.concatenate([_cand(m) for m in mics[:k]])
            Nk = np.concatenate([m["null"] for m in mics[:k]])
            tk = max(f(Rk, Nk), MIN_SCORE)
            live[str(k)] = dict(score_keep(mics, [tk] * len(mics), d), threshold=round(tk, 3))
        res[name]["live"] = live
    return res


def eval_cmd(a):
    out = {}
    names = []                                     # dumps written before the names were made public: their own names,
    for fn in sorted(os.listdir(a.dump)):          # the private ones numbered in sorted order
        if fn.startswith("set_") and fn.endswith(".npz"):
            names.append(fn[4:-4])
    private = sorted(n for n in names if public_name(n, []) == "ih?")
    for fn in sorted(os.listdir(a.dump)):
        if not fn.endswith(".npz"):
            continue
        mics, d, meta = load(os.path.join(a.dump, fn))
        key = meta.get("entry") or public_name(meta.get("set") or "", private)
        res = eval_one(mics, d)
        out[key] = dict(meta=meta, diameter_a=d, rules=res)
        r0 = res["R0"]
        log(f"[{key}] R0 P {r0['precision_h']:.3f} R {r0['recall_h']:.3f} | " + " | ".join(
            f"{k} {v.get('threshold', v.get('threshold_median'))} P {v['precision_h']:.3f} R {v['recall_h']:.3f}"
            for k, v in res.items() if k != "R0"))
    rec = dict(record="pick_threshold_eval", date=time.strftime("%Y-%m-%d"), arguments=public_arguments(a), sets=out)
    path = a.json or os.path.join(a.dump, "eval.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    log(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump-panel")
    p.add_argument("panel_dir")
    p.add_argument("out_dir")
    p.add_argument("ids", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--max-mics", type=int, default=0)
    p = sub.add_parser("dump-set")
    p.add_argument("sets_dir")
    p.add_argument("names", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--max-mics", type=int, default=0)
    p = sub.add_parser("eval")
    p.add_argument("dump")
    p.add_argument("--json", default="")
    a = ap.parse_args()
    if a.cmd == "dump-panel":
        dump_panel(a)
    elif a.cmd == "dump-set":
        dump_set(a)
    else:
        eval_cmd(a)


if __name__ == "__main__":
    main()
