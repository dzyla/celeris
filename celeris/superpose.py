# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Superpose chains by their sequences (the editor's Superpose and Copy from reference): residues paired by a semi-global sequence alignment, their C-alpha atoms superposed by least squares with
iterative outlier rejection.

    pairs = pair_residues(seq_a, seq_b)                 # [(i, j)]: residue i of a with residue j of b
    r = superpose(ref, ref_sel, mobile, mobile_sel)     # {R, t (mobile -> ref frame), rmsd, n, n_pairs, identity, pairs}
    m2 = moved(mobile, rows, r["R"], r["t"])            # those atoms moved onto the reference

Taken from our pdb_align (github.com/dzyla/pdb_align, pdb_align/core.py, (C) 2026 Dawid Zyla); upstream pdb_align is GPL-3.0-or-later, this port is under the Celeris licence,
celeris/licenses/NOTICE): `_kabsch`, `_iterative_kabsch` (recycles of outlier rejection: pairs farther than
max(2 A, 1.5 x the current rmsd) dropped, at least keep_fraction of the pairs kept), `_build_aligner` /
`perform_sequence_alignment` (BLOSUM62, open -10, extend -0.5, end gaps free so a domain aligns inside a longer chain;
both Biopython end-gap attribute names) and `pairs_from_alignment` (positional pairing). Biopython is optional here: without
it the pairing is Celeris's own aligner of the same scheme (seqfind.align, Gotoh, end gaps free). Kabsch 1976, Acta
Cryst A32:922.
"""
from __future__ import annotations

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


def _gapped(seq1: str, seq2: str):
    """(gapped seq1, gapped seq2) by Biopython (pdb_align perform_sequence_alignment), None without it."""
    try:
        aligner = _build_aligner(GAP_OPEN, GAP_EXTEND)
    except ImportError:
        return None
    alignments = aligner.align(seq1, seq2)
    if not alignments:
        return None
    ia, ib = alignments[0].indices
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
            lo, _, hi = rng.partition("-")
            num = np.array([int("".join(x for x in str(s) if x in "-0123456789") or 0) for s in np.asarray(m.resseq)[rows]])
            ok = np.ones(len(rows), bool)
            if lo.strip():
                ok &= num >= int(lo)
            if hi.strip():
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


def moved(m, rows, R, t):
    """Model m with atoms `rows` at R x + t."""
    from dataclasses import replace
    x = np.asarray(m.xyz, np.float64).copy()
    rows = np.asarray(rows, int)
    x[rows] = x[rows] @ np.asarray(R).T + np.asarray(t)
    return replace(m, xyz=x.astype(np.asarray(m.xyz).dtype))
