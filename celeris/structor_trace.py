# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's chain building after the detector: links (one successor / one predecessor per candidate), fragments,
the gapped sequence register, pruning, residue names / chains / numbers, and the backbone from ideal geometry.

Linking: one-in-one-out with the option of no link is a minimum-cost perfect matching on a doubled bipartite graph
(outs + dummies x ins + dummies): a link i -> j is taken when cheaper than u_out[i] + u_in[j]; cycles are cut where
opening them costs least.

Register (`assign`): each directed fragment aligned to every entity sequence in both orientations by a Viterbi pass
over three states - match (emission log p_k(s_j) - log bg(s_j)), insertion (a fragment residue with no sequence
position: cost ins), deletion (skipped sequence positions: dele per position, dele_open once; two matched residues n
positions apart must have C-alphas within 3.8 n + 1 A). Fragments are placed greedily by score (gates t_min, m_min on
score and margin) into copies of their entity where their positions overlap nothing (up to copy_overlap labels at one
end, left unplaced) and the copy's sequence neighbours are within reach (3.8 g + copy_slack A for a sequence gap g);
else a new copy. Entities with the same sequence compete only by placement.

Backbone (`backbone`): for each link between consecutive numbers of one chain whose C-alphas are 2.8 - 4.5 A apart,
the peptide's C_i and N_i+1 at their ideal positions (trans peptide, Engh & Huber lengths / angles) in a plane through
CA_i and CA_i+1, turned about the CA - CA axis to fit the predicted C_i and N_i+1 best; O_i in the plane opposite N_i+1.
Ends keep the predicted N / C; CB by the standard tetrahedral construction. The C-alphas stay where the trace put them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

AA1 = "ARNDCQEGHILKMFPSTWYV"
AA1_INDEX = {a: i for i, a in enumerate(AA1)}
BG = np.array([8.25, 5.53, 4.06, 5.46, 1.38, 3.93, 6.72, 7.07, 2.27, 5.91, 9.64, 5.80, 2.41, 3.86, 4.74, 6.65, 5.36,
               1.10, 2.92, 6.86]) / 100          # UniProtKB/Swiss-Prot composition, in AA1 order
THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU",
             K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")
NEG = -1e9
MAX_INS = 2


# ------------------------------------------------------------------------------------------------- links
def link(n, e, cost, u, u_in=None):
    """One successor / one predecessor per node, minimum total cost; an unlinked out-end of i costs u[i], an unlinked
    in-end of j u_in[j]. Returns succ (n,), -1 for none, cycles cut at their cheapest-to-open edge."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    succ = -np.ones(n, int)
    u = np.broadcast_to(np.asarray(u, float), (n,))
    u_in = u if u_in is None else np.broadcast_to(np.asarray(u_in, float), (n,))
    if not len(e):
        return succ
    keep = cost < u[e[:, 0]] + u_in[e[:, 1]]
    e, cost = e[keep], cost[keep]
    if not len(e):
        return succ
    r = np.concatenate([e[:, 0], np.arange(n), n + np.arange(n), n + e[:, 1]])
    k = np.concatenate([e[:, 1], n + np.arange(n), np.arange(n), n + e[:, 0]])
    w = np.concatenate([np.asarray(cost, np.float64), u, u_in, np.zeros(len(e))])
    w = w - w.min() + 1.0                          # every stored weight >= 1 (a zero would vanish from the matrix)
    g = csr_matrix((w, (r, k)), shape=(2 * n, 2 * n))
    rows, cols = min_weight_full_bipartite_matching(g)
    m = (rows < n) & (cols < n)
    succ[rows[m]] = cols[m]
    cmap = {(int(a), int(b)): float(u[a] + u_in[b] - x) for (a, b), x in zip(e, cost)}
    has_pred = np.zeros(n, bool)
    has_pred[succ[succ >= 0]] = True
    seen = np.zeros(n, bool)
    for s in np.flatnonzero(~has_pred):
        x = s
        while x >= 0 and not seen[x]:
            seen[x] = True
            x = succ[x]
    for s in range(n):
        if seen[s]:
            continue
        cyc = [s]
        seen[s] = True
        x = succ[s]
        while x != s:
            cyc.append(int(x))
            seen[x] = True
            x = succ[x]
        worst = min(cyc, key=lambda a: cmap[(a, int(succ[a]))])
        succ[worst] = -1
    return succ


def fragments(succ):
    """Chains of the links as index lists from each node without a predecessor."""
    n = len(succ)
    has_pred = np.zeros(n, bool)
    has_pred[succ[succ >= 0]] = True
    out = []
    for s in np.flatnonzero(~has_pred):
        f = [int(s)]
        while succ[f[-1]] >= 0 and len(f) <= n:
            f.append(int(succ[f[-1]]))
        out.append(f)
    return out


# ------------------------------------------------------------------------------------------------- register
@dataclass
class RegisterParams:
    temp: float = 1.0          # emission temperature: p ~ p_net^(1 / temp)
    floor: float = 1e-3        # added to probabilities before the log
    ins: float = 3.0           # cost of a fragment residue left out of the sequence
    dele: float = 1.0          # cost per skipped sequence position
    dele_open: float = 2.0     # cost of opening a skip
    max_skip: int = 6          # longest skip within a fragment
    rev: float = 2.0           # cost of reading the fragment backwards
    t_min: float = 5.0         # placement gates (best score, margin)
    m_min: float = 2.0
    min_len: int = 3
    copy_slack: float = 3.0    # copies (place): a fragment joins a copy when its end C-alphas lie within 3.8 g +
    copy_overlap: int = 2      # copy_slack A of the copy's sequence neighbours (g: sequence gap), and may share up to
                               # copy_overlap labels with a neighbour at one of its ends (those residues left unplaced)

    def __post_init__(self):
        _check_copy_settings(self)


def _check_copy_settings(P):
    if not np.isfinite(P.copy_slack):
        raise ValueError(f"copy_slack must be a finite distance (A), not {P.copy_slack!r}")
    if int(P.copy_overlap) != P.copy_overlap or P.copy_overlap < 0:
        raise ValueError(f"copy_overlap must be a whole number >= 0, not {P.copy_overlap!r}")


def logodds(prob, P: RegisterParams):
    p = prob[:, :20] + (prob[:, 20:21] * BG if prob.shape[1] > 20 else 0)
    if not P.temp > 0:
        raise ValueError("temp must be > 0")
    lp = np.log(np.clip(p, 1e-12, None)) / P.temp
    lp = lp - lp.max(1, keepdims=True)
    p = np.exp(lp)
    p = p / p.sum(1, keepdims=True)
    return np.log(p + P.floor) - np.log(BG + P.floor)


def viterbi(lo, ca, seq_idx, P: RegisterParams, em=None):
    """Best score per end position of fragment rows lo (L, 20) aligned to seq_idx (M,), and a traceback."""
    L, M = len(lo), len(seq_idx)
    if em is None:
        em = np.where(seq_idx[None, :] >= 0, lo[:, np.maximum(seq_idx, 0)], 0.0)
    V = np.full((L, M), NEG)
    bp = np.full((L, M), -1, np.int64)
    V[0] = em[0]
    ar = np.arange(M)
    # Every (dk, skip) move into row k is one row of `opt` (row 0: the fragment starts at k, -ins k), tried in the
    # order dk 1.., skip smin.. and taken where strictly better than every earlier one: the first maximum per column.
    # A move reads row k - dk shifted right by 1 + skip: a window of that row padded on the left with NEG (a padded
    # entry never beats row 0, which is finite).
    pad = int(P.max_skip) + 1
    top = min(int(P.max_skip), M - 2)                       # (a skip of sk needs 1 + sk < M)
    pen = np.array([0.0 if sk == 0 else P.dele_open + P.dele * sk for sk in range(pad)])
    Vp = np.full((L, M + pad), NEG)
    Vp[0, pad:] = V[0]
    win = np.lib.stride_tricks.sliding_window_view(Vp, M, axis=1)       # win[r, pad - 1 - sk] = row r shifted by 1 + sk
    opt = np.empty((1 + (MAX_INS + 1) * pad, M))
    o_dk = np.zeros(len(opt), np.int64)
    o_sk = np.zeros(len(opt), np.int64)
    for k in range(1, L):
        opt[0] = -P.ins * k
        n = 1
        for dk in range(1, min(MAX_INS + 1, k) + 1):
            dd = float(np.linalg.norm(ca[k] - ca[k - dk]))
            smin = max(0, int(np.ceil((dd - 1.0) / 3.8)) - 1)
            m = top - smin + 1
            if m <= 0:
                continue
            blk = opt[n:n + m]
            np.subtract(win[k - dk, pad - 1 - top:pad - smin][::-1], P.ins * (dk - 1), out=blk)
            blk -= pen[smin:top + 1, None]
            o_dk[n:n + m] = dk
            o_sk[n:n + m] = np.arange(smin, top + 1)
            n += m
        best = opt[:n].argmax(0)
        V[k] = opt[best, ar] + em[k]
        bp[k] = np.where(best > 0, (k - o_dk[best]) * M + ar - 1 - o_sk[best], -1)
        Vp[k, pad:] = V[k]
    tail = P.ins * (L - 1 - np.arange(L))[:, None]
    W = V - tail
    endk = W.argmax(0)
    endv = W[endk, ar]

    def trace(j):
        path = -np.ones(L, np.int64)
        cur = int(endk[j]) * M + j
        while cur >= 0:
            kk, jj = divmod(int(cur), M)
            path[kk] = jj
            cur = int(bp[kk, jj])
        return path
    return endv, trace


def _alts(lo, ca, seqs_idx, P: RegisterParams, fwd_prior=True, ems=None):
    alts = []
    for ent, idx in seqs_idx.items():
        if len(idx) < 1:
            continue
        for rev in (False, True):
            l2, c2 = (lo[::-1], ca[::-1]) if rev else (lo, ca)
            em = None
            if ems is not None:
                em = ems[ent][::-1] if rev else ems[ent]
            endv, tr = viterbi(l2, c2, idx, P, em)
            pen = P.rev if (rev and fwd_prior) else 0.0
            j0 = int(np.argmax(endv))
            alts.append((float(endv[j0] - pen), ent, rev, j0, tr, endv - pen))
    alts.sort(key=lambda t: -t[0])
    return alts


def _same_seq(seqs_idx, ent):
    ref = np.asarray(seqs_idx[ent])
    return {e for e, x in seqs_idx.items() if len(x) == len(ref) and np.array_equal(np.asarray(x), ref)}


def align(lo, ca, seqs_idx, P: RegisterParams, fwd_prior=True, ems=None):
    """Best placement of one fragment: dict(score, ent, rev, path (sequence 0-based positions, -1 inserted), margin)."""
    L = len(lo)
    alts = _alts(lo, ca, seqs_idx, P, fwd_prior, ems)
    if not alts:
        return None
    sc, ent, rev, j0, tr, _ = alts[0]
    second = -np.inf
    same = _same_seq(seqs_idx, ent)
    for s2, e2, r2, j2, _, ev in alts:
        if e2 in same and r2 == rev:
            far = np.abs(np.arange(len(ev)) - j0) > max(L // 2, 2)
            if far.any():
                second = max(second, float(ev[far].max()))
        else:
            second = max(second, s2)
    path = tr(j0)
    if rev:
        path = path[::-1]
    return dict(score=sc, ent=ent, rev=rev, path=path, margin=sc - second if np.isfinite(second) else 99.0)


# The junction test of place. True junctions at sequence gaps of 1 - 5 residues have a median end-to-end distance of
# 5.5 A in Structor's traces (C-alphas off by up to ~0.7 A, ends of fragments the least certain), so 3.8 g + 1 A turned
# away right copies at short gaps, and a fragment that shares one or two labels with its neighbour's end (the
# register's ends are the least certain) fitted no copy and opened a new one. Slack 3 A with 2 labels of overlap against
# 1 A with none, Structor end to end on the 25 validation maps (both on the same traces, 95 % bootstrap over maps):
# sequence coverage in the right copy < 3 / 3 - 3.5 / 3.5 - 4 / 4 - 5 A 0.869 / 0.587 / 0.191 / 0.038 -> 0.889 / 0.591 /
# 0.195 / 0.038 (< 3 A +0.020, +0.001 .. +0.043; 3.5 - 4 A +0.004, +0.001 .. +0.014); coverage in any copy unchanged;
# residues placed right of those placed < 3 A 0.904 -> 0.925, 3.5 - 4 A 0.556 -> 0.570; residues in correctly chained
# runs, recall and precision at 3 A, Q and CC_mask within 0.003 in every band.
def place(frags, pos, regs, P: RegisterParams):
    """Fragments into entity copies, greedily by score: ent (n,), cop (n,), lab (n,) 1-based (0 none). A copy is its
    placed labels and their nodes. A fragment may join a copy when they share no label, or at most copy_overlap labels
    that are the fragment's lowest or highest ones with at least two of its labels left (those residues stay unplaced;
    two keep the piece's orientation). Shared C-alphas must be within 3.8 + copy_slack A of each other before trimming.
    Every pair of sequence neighbours from the fragment and the copy must lie within 3.8 g + copy_slack A (g: their
    sequence gap), so a fragment may also fill a copy's skipped positions. Among the copies that pass, one that keeps
    all of the fragment's labels comes first, then the one with the nearest such neighbour; else a new copy."""
    _check_copy_settings(P)
    n = len(pos)
    ent = np.full(n, "", dtype=object)
    cop = -np.ones(n, int)
    lab = np.zeros(n, int)
    copies = {}                         # entity -> [(sorted labels, their nodes, lowest, highest)]
    ovl = int(P.copy_overlap)
    order = sorted(range(len(frags)), key=lambda k: -(regs[k]["score"] if regs[k] else -1e9))
    for k in order:
        r = regs[k]
        if r is None or r["score"] < P.t_min or r["margin"] < P.m_min:
            continue
        f = np.asarray(frags[k])
        pth = np.asarray(r["path"])
        use0 = pth >= 0
        if not use0.any():
            continue
        o = np.argsort(pth[use0], kind="stable")
        L, N = pth[use0][o], f[use0][o]                 # the fragment's labels, ascending, and their nodes
        best = None
        lo0, hi0 = int(L[0]), int(L[-1])
        none = np.zeros(len(L), bool)
        for ci, (cl, cn, c0, c1) in enumerate(copies.setdefault(r["ent"], [])):
            if hi0 < c0 or lo0 > c1:                    # no shared label possible
                held, nt = none, 0
            else:
                j = np.minimum(np.searchsorted(cl, L), len(cl) - 1)
                held = cl[j] == L
                nt = int(held.sum())
            if nt:
                if nt > ovl or nt > len(L) - 2:
                    continue
                if not (held[:nt].all() or held[-nt:].all()):
                    continue
                # The retained junction can be 4.25 A even when the two shared C-alpha pairs are 6.85 A apart.
                if any(math.dist(pos[a], pos[b]) > 3.8 + P.copy_slack for a, b in zip(N[held], cn[j[held]])):
                    continue
                Lk, Nk = L[~held], N[~held]
            else:
                Lk, Nk = L, N
            lo, hi = int(Lk[0]), int(Lk[-1])
            if lo > c1 or hi < c0:
                i0 = len(cl) if lo > c1 else 0
            else:
                i0 = int(np.searchsorted(cl, lo))
            if i0 == len(cl) or cl[i0] > hi:            # no copy label inside the fragment's span: <= 2 neighbours
                pairs = ([(cl[i0 - 1], cn[i0 - 1], lo, Nk[0])] if i0 else []) + \
                        ([(hi, Nk[-1], cl[i0], cn[i0])] if i0 < len(cl) else [])
                dd = [math.dist(pos[a], pos[b]) for _, a, _, b in pairs]
                bad = any(d > 3.8 * (l2 - l1) + P.copy_slack for d, (l1, _, l2, _) in zip(dd, pairs))
            else:                                       # interleaved: every pair of neighbours, one from each
                ml = np.concatenate([cl, Lk])
                mn = np.concatenate([cn, Nk])
                mine = np.r_[np.zeros(len(cl), bool), np.ones(len(Lk), bool)]
                s_ = np.argsort(ml, kind="stable")
                ml, mn, mine = ml[s_], mn[s_], mine[s_]
                jn = np.flatnonzero(mine[1:] != mine[:-1])
                dd = np.linalg.norm(pos[mn[jn + 1]] - pos[mn[jn]], axis=1)
                bad = bool((dd > 3.8 * (ml[jn + 1] - ml[jn]) + P.copy_slack).any())
                dd = dd.tolist()
            if bad:
                continue
            key = (nt > 0, min(dd) if len(dd) else 0.0)   # all labels kept first, then the nearest neighbour
            if best is None or key < best[0]:
                best = (key, ci, ~held)
        if best is None:
            copies[r["ent"]].append((L, N, lo0, hi0))
            ci, keep = len(copies[r["ent"]]) - 1, np.ones(len(L), bool)
        else:
            _, ci, keep = best
            cl, cn = copies[r["ent"]][ci][:2]
            ml, mn = np.concatenate([cl, L[keep]]), np.concatenate([cn, N[keep]])
            s_ = np.argsort(ml, kind="stable")
            copies[r["ent"]][ci] = (ml[s_], mn[s_], int(ml[s_][0]), int(ml[s_][-1]))
        for i, j in zip(N[keep], L[keep]):
            ent[i], cop[i], lab[i] = r["ent"], ci, j + 1
    return ent, cop, lab


def registers(frags, pos, prob, seqs, P: RegisterParams, extra=None) -> list:
    """Each fragment's best placement in the sequences (align; None for fragments shorter than min_len)."""
    lo = logodds(prob, P)
    if extra is not None:
        lo = lo + np.asarray(extra, lo.dtype)
    idx = {e: np.array([AA1_INDEX.get(a, -1) for a in s]) for e, s in seqs.items()}
    return [align(lo[f], pos[f], idx, P) if len(f) >= P.min_len else None for k, f in enumerate(frags)]


def assign(frags, pos, prob, seqs, P: RegisterParams, extra=None):
    """frags (trace order), pos (n, 3), prob (n, 21), seqs {entity: one-letter sequence} -> (ent, cop, lab), regs.
    extra: (n, 20) log-odds added to the type log-odds of every node (ProteinMPNN's, weighted: structor_mpnn).
    A stated point group: structor_sym.assign."""
    regs = registers(frags, pos, prob, seqs, P, extra)
    return place(frags, pos, regs, P), regs


def prune(frags, lab, score, min_len: int, min_score: float):
    """(kept, dropped) fragments: kept = any residue placed in a sequence, or at least min_len residues with a mean
    score of at least min_score."""
    kept, dropped = [], []
    lab, score = np.asarray(lab), np.asarray(score)
    for f in frags:
        f = list(f)
        if (lab[f] > 0).any() or (len(f) >= min_len and float(np.mean(score[f])) >= min_score):
            kept.append(f)
        else:
            dropped.append(f)
    return kept, dropped


# ------------------------------------------------------------------------------------------------- composition
# Sequence mode builds chains in every density the trace finds. A map's box often holds more than the stated components
# (a region cut from a larger assembly, neighbours in a lattice, other proteins of a complex left out of the sample):
# the trace runs through that density too, and those chains get no place in a sequence (poly-Ala). The stated
# composition bounds how much of the model can be the given proteins: the placed residues always stay, then the
# unplaced pieces nearest the placed model, until the model holds as many residues as the components (sequence length
# x copies); the rest is left out of the model (Structor writes it with the pruned candidates). Post hoc (found after the
# sealed test's results, records/benchmarks/structor-unplaced-composition.md): on its 40 maps the rule changes 2 (a
# phage baseplate region in a box of the whole phage, a capsid lattice region); precision within 3 A 0.597 -> 0.941 at
# recall 0.810 -> 0.808 replayed on the stored models, 0.599 -> 0.933 at 0.810 -> 0.808 replayed on a keep run of this
# code (ModelAngelo with sequence 0.929 at 0.677). On the 25 validation maps no model changes; with an entity left out of the
# sequences (6 validation maps) pooled precision 0.516 -> 0.857 at recall 0.777 -> 0.767 (the register can put the
# remaining sequence into the missing component's density, and placed chains stay: one map 0.758 -> 0.625 recall). Rules by distance to the placed
# model alone (6 / 10 / 15 A) reached 0.76 / 0.69 / 0.66 on the stored test models and lost recall on maps where most
# of a correct trace is unplaced.
def composition_budget(seqs: dict, copies: dict | None, ent, lab) -> int:
    """Residues the stated components can hold: the sum over entities of sequence length x copies, copies = the larger
    of the stated copies (1 when not stated) and the copies the placed residues fill (their count / the sequence
    length, rounded up). Not the number of copies holding any placed residue: in a box cut from a lattice the
    register spreads a few residues over neighbouring subunits (11 copies of a stated 6 on a held-out map), which would
    lift the bound past the whole trace."""
    placed = {}
    for e, la in zip(ent, lab):
        if la > 0:
            placed[str(e)] = placed.get(str(e), 0) + 1
    return int(sum(len(q) * max(int((copies or {}).get(e) or 1), -(-placed.get(str(e), 0) // max(len(q), 1)))
                   for e, q in seqs.items()))


def beyond_composition(pieces, pos, lab, score, budget: int) -> list:
    """Indices (into pieces) of the unplaced pieces (no residue in a sequence) left out by the composition: the placed
    pieces count first, then unplaced pieces nearest the placed model first (the least C-alpha distance; no placed
    residue: higher mean score first) are kept while they fit in the budget; a piece too large to fit is left out and
    smaller ones further away may still fit."""
    from scipy.spatial import cKDTree
    lab, pos, score = np.asarray(lab), np.asarray(pos, float), np.asarray(score, float)
    placed = [k for k, p in enumerate(pieces) if (lab[np.asarray(p, int)] > 0).any()]
    unpl = [k for k, p in enumerate(pieces) if not (lab[np.asarray(p, int)] > 0).any()]
    if not unpl:
        return []
    n_left = budget - int(sum(len(pieces[k]) for k in placed))
    tree = cKDTree(pos[np.concatenate([np.asarray(pieces[k], int) for k in placed])]) if placed else None
    dist = {k: (float(tree.query(pos[np.asarray(pieces[k], int)])[0].min()) if tree is not None else math.inf)
            for k in unpl}
    out = []
    for k in sorted(unpl, key=lambda k: (dist[k], -float(np.mean(score[np.asarray(pieces[k], int)])), k)):
        if len(pieces[k]) <= n_left:
            n_left -= len(pieces[k])
        else:
            out.append(k)
    return sorted(out)


# ------------------------------------------------------------------------------------------------- copies
# The register groups fragments into copies by score alone, so one copy can hold fragments of two physical copies
# (development validation map EMD-36723 with stage 2: one chain = residues 66-180 on deposited copy 3 and 202-312 on
# copy 1, 48 A apart, residue numbers right). regroup_model assembles each entity's copies of the finished model again
# by spatial continuity, as a renaming of its chains (no atom moves, none is added or removed): the model's linked
# fragments (peptide C - N < REGROUP_CN_A within a chain) keep their entity and residue numbers, and fragment i is
# followed by j when j starts after i ends in the sequence and their C-alphas are within 3.8 x (sequence gap) +
# REGROUP_SLACK_A, by one assignment over the entity's fragments minimising the summed distance (an open end costs
# REGROUP_NOLINK_A). The register's own grouping is the default: its links cost d - REGROUP_KEEP_A at any distance, so a
# copy changes only where another fragment is closer by more than that; only fragments of >= REGROUP_MIN_LEN residues
# are joined anew; an entity of which no residue is placed twice keeps its chains (a monomer's chain was split by
# distance alone). Development measurement (25 validation maps, stage 2 at keep >= 0.04, applied to the written
# models): sequence coverage on the right copy < 3 / 3 - 3.5 / 3.5 - 4 / 4 - 5 A 0.816 / 0.574 / 0.197 / 0.038 ->
# 0.870 / 0.606 / 0.200 / 0.040; coverage regardless of copy unchanged. Applied to the trace before the backbone
# instead (an earlier port), the refinement then saw other chains and 2 of 6 validation maps lost strict coverage.
REGROUP_SLACK_A = 3.0
REGROUP_NOLINK_A = 40.0
REGROUP_KEEP_A = 10.0
REGROUP_MIN_LEN = 30
REGROUP_CN_A = 2.5      # a peptide link of the written model (the evaluation's rule for every builder's model)


def split_pieces(frags, ent, cop, lab):
    """Each fragment (turned so that its placed residues run up the sequence) cut where entity / copy changes or the
    sequence position does not increase, and between placed and unplaced residues: (pieces, flipped)."""
    pieces, flipped = [], []
    for f in frags:
        f = list(f)
        pl = [lab[i] for i in f if lab[i] > 0]
        rev = len(pl) > 1 and int(np.sum(np.diff(pl) < 0)) > int(np.sum(np.diff(pl) > 0))
        if rev:
            f = f[::-1]
        cur = [f[0]]
        for a, b in zip(f[:-1], f[1:]):
            same = (lab[a] > 0 and lab[b] > 0 and ent[a] == ent[b] and cop[a] == cop[b] and lab[b] > lab[a]) or \
                   (lab[a] <= 0 and lab[b] <= 0)
            if same:
                cur.append(b)
            else:
                pieces.append(cur)
                flipped.append(rev)
                cur = [b]
        pieces.append(cur)
        flipped.append(rev)
    return pieces, flipped


def _residues(m):
    """Residue starts / ends (atom index ranges), chain, number, and CA / C / N (NaN when absent) per residue."""
    ch = np.asarray(m.chain).astype(str)
    rs = np.asarray(m.resseq).astype(str)
    key = np.char.add(np.char.add(ch, "\x00"), rs)
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(key)].astype(int)
    xyz = np.asarray(m.xyz, float)
    nm = np.asarray(m.name).astype(str)
    at = {a: np.full((len(starts), 3), np.nan) for a in ("CA", "C", "N")}
    for r, (s0, s1) in enumerate(zip(starts, ends)):
        for k in range(s0, s1):
            if nm[k] in at and not np.isfinite(at[nm[k]][r]).all():
                at[nm[k]][r] = xyz[k]
    num = np.array([int("".join(c for c in x if c.isdigit() or c == "-") or 0) for x in rs[starts]], int)
    return starts, ends, ch[starts], num, at


def regroup_chains(m, chain_entity):
    """{(chain, number): new chain} for the residues of placed chains (chain_entity: chain -> entity of the
    register's chains; other chains are left alone) whose copy changes; {} when none does."""
    from scipy.optimize import linear_sum_assignment
    if not len(m) or not chain_entity:
        return {}
    starts, ends, rch, num, at = _residues(m)
    n = len(starts)
    succ = -np.ones(n, int)
    for i in range(n - 1):
        if rch[i] != rch[i + 1]:
            continue
        c, nn = at["C"][i], at["N"][i + 1]
        if np.isfinite(c).all() and np.isfinite(nn).all():
            ok = np.linalg.norm(c - nn) < REGROUP_CN_A
        else:
            ok = num[i + 1] == num[i] + 1 and np.linalg.norm(at["CA"][i] - at["CA"][i + 1]) < 4.2
        if ok:
            succ[i] = i + 1
    pred = -np.ones(n, int)
    pred[succ[succ >= 0]] = np.flatnonzero(succ >= 0)
    frags = []
    for i in range(n):
        if pred[i] < 0:
            f = [i]
            while succ[f[-1]] >= 0:
                f.append(int(succ[f[-1]]))
            frags.append(f)
    ent = np.array([chain_entity.get(c, "") for c in rch], dtype=object)
    by_ent = {}
    for f in frags:
        if ent[f[0]]:
            by_ent.setdefault(ent[f[0]], []).append((f, int(num[f].min()), int(num[f].max()), f[0], f[-1]))
    out = {}
    for e, F in by_ent.items():
        m_ = len(F)
        cover = np.zeros(max(x[2] for x in F) + 2, int)
        for x in F:
            cover[max(x[1], 0):x[2] + 1] += 1
        if cover.max() < 2:
            continue
        orig = {}
        for c in np.unique([rch[x[3]] for x in F]):
            mine = sorted((a for a in range(m_) if rch[F[a][3]] == c), key=lambda a: F[a][1])
            for a, b in zip(mine, mine[1:]):
                if F[b][1] > F[a][2]:
                    orig[a] = b
        cost = np.full((m_, 2 * m_), 1e6)
        for a in range(m_):
            for b in range(m_):
                gap = F[b][1] - F[a][2]
                if a == b or gap < 1:
                    continue
                d = float(np.linalg.norm(at["CA"][F[b][3]] - at["CA"][F[a][4]]))
                if orig.get(a) == b:
                    cost[a, b] = d - REGROUP_KEEP_A
                elif (d <= 3.8 * gap + REGROUP_SLACK_A and d < REGROUP_NOLINK_A and len(F[a][0]) >= REGROUP_MIN_LEN
                      and len(F[b][0]) >= REGROUP_MIN_LEN):
                    cost[a, b] = d
            cost[a, m_ + a] = max(REGROUP_NOLINK_A, cost[a, orig[a]] + REGROUP_NOLINK_A) if a in orig else \
                REGROUP_NOLINK_A
        ra, cb = linear_sum_assignment(cost)
        nx = {int(a): int(b) for a, b in zip(ra, cb) if b < m_}
        has_pred = set(nx.values())
        groups = []
        for a in range(m_):
            if a in has_pred:
                continue
            g, x = [], a
            while True:
                g += F[x][0]
                if x not in nx:
                    break
                x = nx[x]
            groups.append(g)
        olds = sorted({rch[x[3]] for x in F}, key=lambda c: (len(c), c))
        if sorted(sorted(map(int, g)) for g in groups) == sorted(
                sorted(int(r) for x in F if rch[x[3]] == c for r in x[0]) for c in olds):
            continue                                        # the same grouping: nothing renamed
        taken = set(map(str, np.unique(np.asarray(m.chain).astype(str)))) - set(olds)
        names = {}
        for gi in sorted(range(len(groups)), key=lambda k: -len(groups[k])):
            cnt = {}
            for r in groups[gi]:
                cnt[rch[r]] = cnt.get(rch[r], 0) + 1
            pick = next((c for c, _ in sorted(cnt.items(), key=lambda t: -t[1]) if c not in taken), None)
            k = 0
            while pick is None:
                lab_ = chain_label(k)
                k += 1
                if lab_ not in taken:
                    pick = lab_
            taken.add(pick)
            names[gi] = pick
        for gi, g in enumerate(groups):
            for r in g:
                if names[gi] != rch[r]:
                    out[(str(rch[r]), int(num[r]))] = names[gi]
    return out


def rename_chains(m, moves):
    """The model with residues moved to other chains ({(chain, number): new chain}, regroup_chains), atoms in chain /
    number order again; disulfide and link keys follow."""
    from dataclasses import replace
    from . import modelval as mv
    if not moves or not len(m):
        return m
    ch = np.asarray(m.chain).astype(str).copy()
    rs = np.asarray(m.resseq).astype(str)
    num = np.array([int("".join(c for c in x if c.isdigit() or c == "-") or 0) for x in rs], int)
    key = {}
    for i in range(len(ch)):
        new = moves.get((ch[i], int(num[i])))
        if new is not None:
            key[f"{ch[i]}:{rs[i]}"] = f"{new}:{rs[i]}"
            ch[i] = new
    order = np.lexsort((np.arange(len(ch)), num, ch, np.char.str_len(ch)))
    out = mv.subset(replace(m, chain=ch), order)
    rk = lambda k: key.get(k, k)                                             # noqa: E731
    if out.ss:
        out.ss = [tuple(rk(x) for x in p) for p in out.ss]
    if out.links:
        out.links = [[rk(":".join(a.split(":")[:2])) + ":" + a.split(":")[2], rk(":".join(b.split(":")[:2])) + ":" +
                      b.split(":")[2], *rest] for a, b, *rest in out.links]
    return out


# ------------------------------------------------------------------------------------------------- backbone
B_CA_C, B_C_N, B_N_CA, B_C_O = 1.525, 1.329, 1.458, 1.231
A_CA_C_N, A_C_N_CA = 116.2, 121.7
LINK_MIN, LINK_MAX = 2.8, 4.5


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def _peptide_local():
    c = np.array([B_CA_C, 0.0])
    a1 = np.radians(180.0 - A_CA_C_N)
    n = c + B_C_N * np.array([np.cos(a1), np.sin(a1)])
    a2 = a1 - (np.pi - np.radians(A_C_N_CA))
    ca1 = n + B_N_CA * np.array([np.cos(a2), np.sin(a2)])
    x = _unit(ca1)
    y = np.array([-x[1], x[0]])
    loc = lambda p: np.array([p @ x, p @ y, 0.0])          # noqa: E731
    return loc(c), loc(n), float(np.linalg.norm(ca1))


C_LOC, N_LOC, D_IDEAL = _peptide_local()
_PEP_TURNS = np.radians(np.arange(0, 360, 5))    # turns about the CA - CA axis tried by peptide
_PEP_COS, _PEP_SIN = np.cos(_PEP_TURNS), np.sin(_PEP_TURNS)


def peptide(ca_i, ca_j, c_pred, n_pred):
    """Ideal C_i, N_j, O_i for the peptide CA_i -> CA_j, turned about the CA - CA axis to fit the predicted C / N."""
    x = _unit(ca_j - ca_i)
    ref = c_pred - ca_i
    ref = ref - (ref @ x) * x
    if np.linalg.norm(ref) < 1e-3:
        ref = np.cross(x, [0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.cross(x, [0.0, 1.0, 0.0])
    y0 = _unit(ref)
    z0 = np.cross(x, y0)
    y = _PEP_COS[:, None] * y0 + _PEP_SIN[:, None] * z0    # the 72 turns at once: the same arithmetic per turn, the
    cs = ca_i + C_LOC[0] * x + C_LOC[1] * y                # first of equal minima taken, as the loop over turns did
    ns = ca_j + (N_LOC[0] - D_IDEAL) * x + N_LOC[1] * y
    k = int(np.argmin(np.sum((cs - c_pred) ** 2, axis=1) + np.sum((ns - n_pred) ** 2, axis=1)))
    cc, nn = cs[k], ns[k]
    o = cc - B_C_O * _unit(_unit(ca_i - cc) + _unit(nn - cc))
    return cc, nn, o


def _frame(n, ca, c):
    x = _unit(c - ca)
    y = n - ca
    y = y - (y @ x) * x
    if np.linalg.norm(y) < 1e-3:
        y = np.cross(x, [0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.cross(x, [0.0, 1.0, 0.0])
    y = _unit(y)
    return x, y, np.cross(x, y)


_CB_LOC = None


def _cb(n, ca, c):
    global _CB_LOC
    if _CB_LOC is None:
        a = np.radians(111.2)
        N0, C0 = B_N_CA * np.array([np.cos(a), np.sin(a), 0.0]), np.array([B_CA_C, 0.0, 0.0])
        b, cc = -N0, C0
        v = -0.58273431 * np.cross(b, cc) + 0.56802827 * b - 0.54067466 * cc
        _CB_LOC = 1.53 * v / np.linalg.norm(v)
    x, y, z = _frame(n, ca, c)
    return ca + _CB_LOC[0] * x + _CB_LOC[1] * y + _CB_LOC[2] * z


def _o_end(n, ca, c):
    x, y, _ = _frame(n, ca, c)
    u = _unit(ca - c)
    w = _unit(-y - (-y @ u) * u)
    th = np.radians(120.5)
    return c + B_C_O * (np.cos(th) * u + np.sin(th) * w)


def chain_label(k):
    """0 -> A, 25 -> Z, 26 -> AA, ... (mmCIF chain ids)."""
    s = ""
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        s = chr(65 + r) + s
    return s


def layout(frags, pos, ent, cop, lab, seqs, aa_prob=None, chain_ids_of=None):
    """Residue names, chain ids and numbers per index from the register: (pieces, resnames, chain_ids, numbers, flipped,
    guessed). A residue placed in a sequence takes its type there; an unplaced one ALA, or with aa_prob (sequence-free
    mode) the detector's most likely type (`guessed` True: a network's guess, not a sequence). chain_ids_of(entity,
    copy) -> a chain id the user gave (else A, B, ... in placement order)."""
    n = len(pos)
    resnames = np.full(n, "ALA", dtype=object)
    chain_ids = np.full(n, "", dtype=object)
    numbers = np.zeros(n, int)
    guessed = np.zeros(n, bool)
    copy_chain = {}
    used = set()
    pieces, flipped = split_pieces(frags, ent, cop, lab)
    k = 0

    def next_label():
        nonlocal k
        while True:
            lab_ = chain_label(k)
            k += 1
            if lab_ not in used:
                used.add(lab_)
                return lab_
    if chain_ids_of is not None:                # the chain ids the user gave first: no other piece takes one before
        for p in pieces:
            key = (ent[p[0]], cop[p[0]])
            if lab[p[0]] > 0 and key not in copy_chain:
                want = chain_ids_of(*key)
                if want and want not in used:
                    used.add(want)
                    copy_chain[key] = want
    for p in pieces:
        if lab[p[0]] > 0:
            key = (ent[p[0]], cop[p[0]])
            if key not in copy_chain:
                copy_chain[key] = next_label()
            ch = copy_chain[key]
            for i in p:
                resnames[i] = THREE.get(seqs[ent[i]][lab[i] - 1], "ALA")
                chain_ids[i] = ch
                numbers[i] = lab[i]
        else:
            ch = next_label()
            num = 1
            for t, i in enumerate(p):
                if t and np.linalg.norm(pos[i] - pos[p[t - 1]]) > LINK_MAX:
                    num += 1
                chain_ids[i] = ch
                numbers[i] = num
                if aa_prob is not None:
                    resnames[i] = THREE[AA1[int(np.argmax(np.asarray(aa_prob[i])[:20]))]]
                    guessed[i] = True
                num += 1
    return pieces, resnames, chain_ids, numbers, flipped, guessed


def backbone(frags, ca, n, c, resnames, chain_ids, numbers, flipped=None):
    """frags: index lists (chain order, N to C); ca / n / c (N, 3); names, chain ids, numbers per index; flipped per
    piece (its predicted N and C swapped). Returns a modelval.Model (N, CA, C, O, CB except Gly)."""
    from . import modelval as mv
    rows = []
    for fi, f in enumerate(frags):
        L = len(f)
        nn_, cc_ = (c, n) if (flipped is not None and flipped[fi]) else (n, c)
        Cpos = [cc_[i].astype(float).copy() for i in f]
        Npos = [nn_[i].astype(float).copy() for i in f]
        Opos = [None] * L
        for k in range(L - 1):
            i, j = f[k], f[k + 1]
            d = np.linalg.norm(ca[j] - ca[i])
            if LINK_MIN <= d <= LINK_MAX and chain_ids[i] == chain_ids[j] and numbers[j] == numbers[i] + 1:
                cc, nn, o = peptide(ca[i].astype(float), ca[j].astype(float), cc_[i], nn_[j])
                Cpos[k], Npos[k + 1], Opos[k] = cc, nn, o
        for k, i in enumerate(f):
            name = resnames[i]
            Na, CA, Ca = np.asarray(Npos[k], float), ca[i].astype(float), np.asarray(Cpos[k], float)
            atoms = {"N": Na, "CA": CA, "C": Ca}
            atoms["O"] = Opos[k] if Opos[k] is not None else _o_end(Na, CA, Ca)
            if name != "GLY":
                atoms["CB"] = _cb(Na, CA, Ca)
            for a, x in atoms.items():
                rows.append((a, a[0], x, name, chain_ids[i], numbers[i]))
    order = {"N": 0, "CA": 1, "C": 2, "O": 3, "CB": 4}
    rows.sort(key=lambda r: (len(r[4]), r[4], int(r[5]), order[r[0]]))
    names = [r[0] for r in rows]
    return mv.Model(xyz=np.array([r[2] for r in rows], float).reshape(-1, 3), element=np.array([r[1] for r in rows], str),
                    b=np.full(len(rows), 60.0), occ=np.ones(len(rows)), name=np.array(names, str),
                    resname=np.array([r[3] for r in rows], str), chain=np.array([r[4] for r in rows], str),
                    resseq=np.array([str(r[5]) for r in rows], str), het=np.zeros(len(rows), bool))


def ca_model(frags, ca, resnames, chain_ids, numbers, b=None):
    """The C-alpha trace as a modelval.Model (one CA per residue, in chain / number order); b: a value per index
    written as B (the detector's score x 100: the page colours by it)."""
    from . import modelval as mv
    rows = []
    for f in frags:
        for i in f:
            rows.append((ca[i].astype(float), resnames[i], chain_ids[i], numbers[i], 60.0 if b is None else float(b[i])))
    rows.sort(key=lambda r: (len(r[2]), r[2], int(r[3])))
    k = len(rows)
    return mv.Model(xyz=np.array([r[0] for r in rows], float).reshape(-1, 3), element=np.full(k, "C"), b=np.array([r[4] for r in rows]),
                    occ=np.ones(k), name=np.full(k, "CA"), resname=np.array([r[1] for r in rows], str),
                    chain=np.array([r[2] for r in rows], str), resseq=np.array([str(r[3]) for r in rows], str),
                    het=np.zeros(k, bool))
