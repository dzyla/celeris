# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Superpose chains by their sequences (the editor's Superpose and Copy from reference): residues paired by a semi-global sequence alignment, their C-alpha atoms superposed by least squares with
iterative outlier rejection.

    pairs = pair_residues(seq_a, seq_b)                 # [(i, j)]: residue i of a with residue j of b
    r = superpose(ref, ref_sel, mobile, mobile_sel)     # {R, t (mobile -> ref frame), rmsd, n, n_pairs, identity, pairs}
    m2 = moved(mobile, rows, r["R"], r["t"])            # those atoms moved onto the reference
    c = match_chains(ref_chains, mob_chains)            # two complexes: chains paired (copies by their fit), core fit

Taken from our pdb_align (github.com/dzyla/pdb_align, pdb_align/core.py, (C) 2026 Dawid Zyla); upstream pdb_align is GPL-3.0-or-later, this port is under the Celeris licence,
celeris/licenses/NOTICE): `_kabsch`, `_iterative_kabsch` (recycles of outlier rejection: pairs farther than
max(2 A, 1.5 x the current rmsd) dropped, at least keep_fraction of the pairs kept), `_build_aligner` /
`perform_sequence_alignment` (BLOSUM62, open -10, extend -0.5, end gaps free so a domain aligns inside a longer chain;
both Biopython end-gap attribute names) and `pairs_from_alignment` (positional pairing). Biopython is optional here: without
it the pairing is Celeris's own aligner of the same scheme (seqfind.align, Gotoh, end gaps free). Kabsch 1976, Acta
Cryst A32:922.
"""
from __future__ import annotations

import re

import numpy as np

GAP_OPEN, GAP_EXTEND = -10.0, -0.5
RECYCLES, KEEP_FRACTION = 5, 0.5            # defaults here (pdb_align's own: 0 / 1.0, a plain fit) - a model being built
                                            # against a reference differs in loops, and the core should carry the fit


# ---------------------------------------------------------------- pdb_align core.py (Kabsch and outlier rejection)
def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple:
    """Least-squares superposition: (R, t, rmsd) with R @ Q + t ~ P (pdb_align core._kabsch)."""
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("Kabsch expects matched (K, 3) coordinate arrays")
    K = P.shape[0]
    if K == 0:
        raise ValueError("Kabsch needs at least one point")
    if K < 3:
        cP, cQ = P.mean(axis=0), Q.mean(axis=0)
        R = np.eye(3)
        t = cP - cQ
        return R, t, float(np.sqrt(np.mean(np.sum((P - (Q + t)) ** 2, axis=1))))
    cP, cQ = P.mean(axis=0), Q.mean(axis=0)
    H = (Q - cQ).T @ (P - cP)
    U, _S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = cP - R @ cQ
    return R, t, float(np.sqrt(np.mean(np.sum((P - ((R @ Q.T).T + t)) ** 2, axis=1))))


def iterative_kabsch(P: np.ndarray, Q: np.ndarray, recycles: int = RECYCLES, keep_fraction: float = KEEP_FRACTION):
    """Kabsch with iterative outlier rejection: (R, t, rmsd, mask of the pairs kept) (pdb_align core._iterative_kabsch)."""
    R, t, rmsd = kabsch(P, Q)
    N = P.shape[0]
    min_keep = max(3, round(N * keep_fraction))
    mask = np.ones(N, dtype=bool)
    for _ in range(recycles):
        d = np.linalg.norm(P - ((R @ Q.T).T + t), axis=1)
        active_d = d[mask]
        current = float(np.sqrt(np.mean(active_d ** 2))) if active_d.size else 0.0
        cut = max(2.0, 1.5 * current)
        new_mask = (d <= cut) & mask
        if new_mask.sum() < min_keep:
            active = np.where(mask)[0]
            if len(active) <= min_keep:
                new_mask = mask
            else:
                best = active[np.argsort(d[active])][:min_keep]
                new_mask = np.zeros(N, dtype=bool)
                new_mask[best] = True
        if np.array_equal(mask, new_mask):
            break
        mask = new_mask
        if mask.sum() < 3:
            break
        R, t, rmsd = kabsch(P[mask], Q[mask])
    return R, t, rmsd, mask


# ---------------------------------------------------------------- pdb_align core.py (sequence pairing)
def _build_aligner(gap_open: float, gap_extend: float):
    from Bio.Align import PairwiseAligner, substitution_matrices
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = gap_open
    aligner.extend_gap_score = gap_extend
    aligner.mode = "global"
    cls = type(aligner)                                 # end gaps free (semi-global); Biopython 1.86 renamed them
    if hasattr(cls, "end_insertion_score"):
        aligner.end_insertion_score = 0.0
        aligner.end_deletion_score = 0.0
    elif hasattr(cls, "target_end_gap_score"):
        aligner.target_end_gap_score = 0.0
        aligner.query_end_gap_score = 0.0
    else:                                               # pragma: no cover
        raise RuntimeError("this Biopython exposes no end-gap score attribute")
    return aligner


_ALIGNER = []                                           # (built once: BLOSUM62 is read from a file)


def _gapped(seq1: str, seq2: str):
    """(gapped seq1, gapped seq2) by Biopython (pdb_align perform_sequence_alignment), None without it."""
    try:
        if not _ALIGNER:
            _ALIGNER.append(_build_aligner(GAP_OPEN, GAP_EXTEND))
        aligner = _ALIGNER[0]
    except ImportError:
        return None
    first = next(iter(aligner.align(seq1, seq2)), None)   # (not len(): too many optimal paths overflow it)
    if first is None:
        return None
    ia, ib = first.indices
    a = "".join(seq1[i] if i != -1 else "-" for i in ia)
    b = "".join(seq2[j] if j != -1 else "-" for j in ib)
    return a, b


def pairs_from_alignment(gapped_a: str, gapped_b: str) -> list:
    """Index pairs (i, j) of the two sequences in aligned columns (pdb_align core.pairs_from_alignment)."""
    pairs, i, j = [], 0, 0
    for a, b in zip(gapped_a, gapped_b):
        if a != "-" and b != "-":
            pairs.append((i, j))
        if a != "-":
            i += 1
        if b != "-":
            j += 1
    return pairs


def pair_residues(seq_a: str, seq_b: str) -> list:
    """Residue pairs [(i, j)] of two one-letter sequences by their alignment (identical sequences: i == j)."""
    if not seq_a or not seq_b:
        return []
    if seq_a == seq_b:
        return [(k, k) for k in range(len(seq_a))]
    g = _gapped(seq_a, seq_b)
    if g is not None:
        return pairs_from_alignment(*g)
    from . import seqfind                               # no Biopython: the same scheme, Celeris's own (costs positive)
    r = seqfind.align(seq_a, seq_b, gap_open=-GAP_OPEN, gap_extend=-GAP_EXTEND)
    return [(int(i), int(j)) for i, j in zip(r["qi"], r["ti"])]


# ---------------------------------------------------------------- Celeris models
def residues(m, rows) -> tuple:
    """For atoms `rows` of model m (modelval.Model): per residue in order its key (chain, number), one-letter type, C-alpha
    (residues without a C-alpha left out)."""
    from .modelgeom import ONE
    rows = np.asarray(rows, int)
    ch, num = np.asarray(m.chain).astype(str), np.asarray(m.resseq).astype(str)
    name, rn = np.asarray(m.name).astype(str), np.asarray(m.resname).astype(str)
    keys, seq, xyz, seen = [], [], [], set()
    for a in rows:
        k = (ch[a], num[a].strip())
        if name[a].strip() == "CA" and k not in seen:
            seen.add(k)
            keys.append(k)
            seq.append(ONE.get(rn[a].strip(), "X"))
            xyz.append(m.xyz[a])
    return keys, "".join(seq), np.asarray(xyz, np.float64).reshape(-1, 3)


def rows_of(m, sel) -> np.ndarray:
    """Atom rows of a chain ID (str), "A:10-150" (a range of a chain), or of the given rows (array)."""
    if isinstance(sel, str):
        ch = np.asarray(m.chain).astype(str)
        c, _, rng = sel.partition(":")
        rows = np.flatnonzero(ch == c.strip())
        if rng.strip():
            # start-end with either bound negative (a tag numbered -5..0: "A:-5-10", "A:-10--3"), an open end ("A:10-"),
            # or one residue ("A:42", "A:-3")
            g = re.fullmatch(r"(-?\d+)?(-(-?\d+)?)?", rng.replace(" ", ""))
            if g is None or not (g.group(1) or g.group(2)):
                raise ValueError(f"{sel!r}: a residue range is CHAIN:start-end")
            lo, hi = g.group(1), (g.group(3) if g.group(2) else g.group(1))
            num = np.array([int("".join(x for x in str(s) if x in "-0123456789") or 0) for s in np.asarray(m.resseq)[rows]])
            ok = np.ones(len(rows), bool)
            if lo is not None:
                ok &= num >= int(lo)
            if hi is not None:
                ok &= num <= int(hi)
            rows = rows[ok]
        return rows
    return np.asarray(sel, int)


def superpose(ref, ref_sel, mobile, mobile_sel, recycles: int = RECYCLES, keep_fraction: float = KEEP_FRACTION) -> dict:
    """The mobile selection superposed on the reference's by their sequences: {R, t (mobile -> reference frame),
    rmsd (pairs kept), rmsd_all (every pair after the fit), n (kept), n_pairs, identity, pairs: [(ref key, mobile key)],
    kept, dist (per pair after the fit)}."""
    kr, sr, Xr = residues(ref, rows_of(ref, ref_sel))
    km, sm, Xm = residues(mobile, rows_of(mobile, mobile_sel))
    pr = pair_residues(sr, sm)
    if len(pr) < 3:
        raise ValueError(f"only {len(pr)} residue pairs between the two selections: nothing to superpose on")
    i, j = np.array([p[0] for p in pr]), np.array([p[1] for p in pr])
    P, Q = Xr[i], Xm[j]
    R, t, rmsd, mask = iterative_kabsch(P, Q, recycles, keep_fraction)
    d = np.linalg.norm(P - (Q @ R.T + t), axis=1)
    same = sum(1 for a, b in zip(i, j) if sr[a] == sm[b])
    return dict(R=R, t=t, rmsd=float(rmsd), rmsd_all=float(np.sqrt((d ** 2).mean())), n=int(mask.sum()),
                n_pairs=len(pr), identity=round(same / len(pr), 3),
                pairs=[(kr[a], km[b]) for a, b in zip(i, j)], kept=mask.tolist(), dist=d.tolist())


# ---------------------------------------------------------------- chains of two complexes
# Copies of one chain (a homotrimer's A, B, C) have the same sequence, so sequence identity cannot say which copy of
# the mobile complex is which copy of the reference: a greedy or optimal assignment on identity takes an arbitrary one
# (two conformations of a spike trimer: A-C, B-B, C-A paired, 43 A after the fit, where A-A, B-B, C-C fits the core to
# 0.69 A). Chain centroids cannot decide it either - three centroids are always coplanar, and every permutation of a
# symmetric triangle is a rotation. So the pairings that sequence allows are tried and each judged by its iterative core
# fit (outliers rejected as in iterative_kabsch): the most residue pairs within CLOSE_A after it, then (among those
# within 2 % of the most) the lowest core RMSD. (The count first: a wrong pairing of a pentamer could reject two
# swapped copies as outliers and fit the other three better than the right pairing fits all five.)
TIE_IDENTITY = 0.05          # a chain within this identity (fraction) of another chain's best partner is a copy
MIN_IDENTITY = 0.2           # below this a chain pair is not a correspondence
CLOSE_A = 3.0                # a residue pair this close after the fit counts for the pairing
MAX_PLANS = 120              # every pairing tried up to this many (5 copies: 5! = 120); beyond it one plan per partner of
MAX_STEPS = 20000            # an anchor chain, the rest assigned by the anchor's fit (and so past this many search steps)
SAME_ID_TOLERANCE = 0.05     # a plan pairing chains by their own names is kept when its core RMSD is within this
                             # fraction (and 0.05 A) of the best: copies of a symmetric complex fit alike


def _identity(sa: str, sb: str, pairs: list) -> float:
    same = sum(1 for i, j in pairs if sa[i] == sb[j])
    return same / max(1, min(len(sa), len(sb)))


def _plans_all(cand: dict, order: list, size: int, cap: int, steps: int = MAX_STEPS) -> list | None:
    """Every injective assignment of `size` reference chains (order) to their candidates (a chain left out only where
    the mobile model has fewer copies); None past cap plans or `steps` steps of the search."""
    out, n = [], [0]

    def walk(k, used, plan):
        n[0] += 1
        if len(out) > cap or n[0] > steps:
            return
        if len(plan) == size:
            out.append(list(plan))
            return
        if k == len(order) or len(plan) + len(order) - k < size:
            return
        a = order[k]
        for b in cand[a]:
            if b not in used:
                used.add(b)
                plan.append((a, b))
                walk(k + 1, used, plan)
                plan.pop()
                used.discard(b)
        walk(k + 1, used, plan)                     # (a left out: kept only if the rest still make `size` pairs)

    walk(0, set(), [])
    return None if len(out) > cap or n[0] > steps else out


def match_chains(ref: dict, mob: dict, plan: list | None = None, recycles: int = RECYCLES,
                 keep_fraction: float = KEEP_FRACTION) -> dict:
    """Chain correspondence of two complexes and their superposition. ref / mob: {chain name: (keys, sequence, C-alpha
    xyz)} as residues() gives them. Chains are paired by sequence (optimal assignment on identity); where copies of one
    chain make several pairings equally good by sequence, the pairings are tried and judged by their iterative core
    fit (see CLOSE_A). plan: [(ref chain, mob chain)] given - only that pairing, fitted the same way. -> {plan: [(ref
    chain, mob chain, identity %)], groups: [(start, end)] of each plan entry's rows in pairs / dist, pairs: [(ref key,
    mob key)], R, t (mobile -> reference), rmsd (core pairs kept), rmsd_all (every pair after that fit), n (core pairs),
    n_pairs, kept, dist, tried (pairings fitted), tied (copies told apart by the fit)}."""
    from scipy.optimize import linear_sum_assignment
    rn, mn = list(ref), list(mob)
    if not rn or not mn:
        raise ValueError("no chains to pair")
    want = None if plan is None else {tuple(q[:2]) for q in plan}
    pr, ident, memo = {}, np.zeros((len(rn), len(mn))), {}
    for x, a in enumerate(rn):
        for y, b in enumerate(mn):
            if want is not None and (a, b) not in want:
                continue
            key = (ref[a][1], mob[b][1])
            if key not in memo:                         # (copies: one alignment per pair of sequences)
                memo[key] = pair_residues(*key)
            p = memo[key]
            if len(p) >= (1 if want is not None else 3):
                pr[(a, b)] = (np.array([i for i, _ in p], int), np.array([j for _, j in p], int))
                ident[x, y] = _identity(ref[a][1], mob[b][1], p)

    def fit(pl):
        pl = [(a, b) for a, b in pl if (a, b) in pr]
        if not pl:
            return None
        P = np.concatenate([ref[a][2][pr[(a, b)][0]] for a, b in pl])
        Q = np.concatenate([mob[b][2][pr[(a, b)][1]] for a, b in pl])
        if len(P) < 3:
            return None
        R, t, rmsd, mask = iterative_kabsch(P, Q, recycles, keep_fraction)
        d = np.linalg.norm(P - (Q @ R.T + t), axis=1)
        return dict(plan=pl, R=R, t=t, rmsd=float(rmsd), mask=mask, P=P, Q=Q, d=d, close=int((d < CLOSE_A).sum()))

    tied, results, seen = False, [], set()
    if want is not None:
        f = fit([tuple(q[:2]) for q in plan])
        if f is not None:
            results.append(f)
    else:
        ok = np.where(ident >= MIN_IDENTITY, ident, 0.0)
        best_r, best_m = ok.max(axis=1), ok.max(axis=0)
        near = (ok > 0) & ((ok >= best_r[:, None] - TIE_IDENTITY) | (ok >= best_m[None, :] - TIE_IDENTITY))
        cand = {a: [mn[y] for y in np.argsort(-ok[x], kind="stable") if near[x, y]] for x, a in enumerate(rn)}
        ri, ci = linear_sum_assignment(-ok)
        base = [(rn[x], mn[y]) for x, y in zip(ri, ci) if ok[x, y] > 0]
        if not base:
            raise ValueError("no chain of the mobile model matches a chain of the reference by sequence")
        # copies: a reference chain with several mobile partners as good, or a mobile chain with several reference ones
        tied = any(len(v) > 1 for v in cand.values()) or bool((near.sum(axis=0) > 1).any())
        cen = {k: (ref[k[0]][2][v[0]].mean(axis=0), mob[k[1]][2][v[1]].mean(axis=0)) for k, v in pr.items()}

        def by_fit(R, t):
            """The reference chains given to their candidates by the distance of the paired residues' centres after
            the fit R, t (optimal assignment)."""
            big = 1e9
            cost = np.full((len(rn), len(mn)), big)
            for x, a in enumerate(rn):
                for b in cand[a]:
                    cr, cm = cen[(a, b)]
                    cost[x, mn.index(b)] = float(np.linalg.norm(cr - (R @ cm + t)))
            xi, yi = linear_sum_assignment(cost)
            return [(rn[x], mn[y]) for x, y in zip(xi, yi) if cost[x, y] < big]

        plans = [base]
        if tied:
            plans.append([(a, a) for a in rn if a in cand[a]])
            order = sorted(rn, key=lambda a: -len(ref[a][1]))
            every = _plans_all(cand, order, len(base), MAX_PLANS)
            if every is not None:
                plans += every
            else:                                     # many copies: each partner of the largest tied chain as an anchor
                anchor = next((a for a in order if len(cand[a]) > 1), order[0])
                for b in cand[anchor]:
                    f = fit([(anchor, b)])
                    if f is not None:
                        plans.append(by_fit(f["R"], f["t"]))
        for pl in plans:
            key = tuple(sorted(pl))
            if len(pl) == len(base) and key not in seen:
                seen.add(key)
                f = fit(pl)
                if f is not None:
                    results.append(f)
        for _ in range(5 if tied and results else 0):   # the best fit's own assignment, until it stops changing
            g = _best(results)
            again = by_fit(g["R"], g["t"])
            if len(again) != len(base) or tuple(sorted(again)) in seen:
                break
            seen.add(tuple(sorted(again)))
            g = fit(again)
            if g is None:
                break
            results.append(g)
    if not results:
        raise ValueError("fewer than 3 residue pairs between the two models: nothing to superpose on")
    f = _best(results)
    rank = {a: k for k, a in enumerate(rn)}
    if want is None:
        f = fit(sorted(f["plan"], key=lambda ab: rank[ab[0]]))
    pl, groups, at = f["plan"], [], 0
    for a, b in pl:
        groups.append((at, at + len(pr[(a, b)][0])))
        at = groups[-1][1]
    pairs = [(ref[a][0][i], mob[b][0][j]) for a, b in pl for i, j in zip(*pr[(a, b)])]
    return dict(plan=[(a, b, round(100.0 * ident[rn.index(a), mn.index(b)], 1)) for a, b in pl], groups=groups,
                pairs=pairs, R=f["R"], t=f["t"], rmsd=f["rmsd"], rmsd_all=float(np.sqrt(np.mean(f["d"] ** 2))),
                n=int(f["mask"].sum()), n_pairs=len(pairs), kept=f["mask"].tolist(), dist=f["d"].tolist(),
                tried=max(1, len(seen)), tied=tied)


def _best(results: list) -> dict:
    """The fit with the most residue pairs within CLOSE_A, the lowest core RMSD among those within 2 % of that count,
    and chains of the same names when they fit as well (SAME_ID_TOLERANCE)."""
    top = max(r["close"] for r in results)
    good = [r for r in results if r["close"] >= 0.98 * top]
    f = min(good, key=lambda r: r["rmsd"])
    for g in good:
        if all(a == b for a, b in g["plan"]) and len(g["plan"]) == len(f["plan"]) and \
                g["rmsd"] <= f["rmsd"] * (1 + SAME_ID_TOLERANCE) + 0.05:
            return g
    return f


def moved(m, rows, R, t):
    """Model m with atoms `rows` at R x + t."""
    from dataclasses import replace
    x = np.asarray(m.xyz, np.float64).copy()
    rows = np.asarray(rows, int)
    x[rows] = x[rows] @ np.asarray(R).T + np.asarray(t)
    return replace(m, xyz=x.astype(np.asarray(m.xyz).dtype))
