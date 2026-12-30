# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's copies under a point group the user stated (StructorSettings.symmetry, or the sample's symmetry).

Without a stated group (C1) nothing here runs: structor_trace.assign places the fragments into copies by the junction
test. With a group G (RELION frames: Cn about z, the D 2-fold about x; operators S_k about the map's centre c), each
copy of an entity is an operator image of one canonical subunit, so the copy of a fragment is the operator that takes
it there:

frame      c starts at the box centre voxel n // 2 and is refined from the trace (`refine_centre`: least squares over the
           operator images' nearest traced C-alphas within FRAME_A, the operators' directions kept: a map whose axes
           miss the centre voxel by a voxel still gets them). The gate (`frame`) tries the original centre and the
           fits in order of trace agreement. A centre passes if it is within CENTRE_MAX_A of the original and under
           each operator at least MATE_SHARE_MIN of the traced C-alphas of the eligible entities have a mate (another
           traced C-alpha, not itself, within MATE_A of their image; for one entity's own gate, its own or unplaced
           C-alphas), and the map holds the group about that centre (modelfit.point_group_check, SYM_CHECK_CC). If
           every centre fails, copies are placed by the junction test. The mirrored map (choose_hand) holds D S D,
           D = diag(1, 1, -1) (flip_hand's z mirror about the centre voxel).
copies     per entity whose stated copies are a multiple of |G| (`place_entity`; others: the junction test): the
           fragments the register placed are joined into canonical subunits by a spanning forest over pairwise
           relations, each relation an operator h with p_a = S_h p_b: mates (two or more shared labels whose C-alphas
           coincide within TOL_A under h, h not the identity) first, then junctions as structor_trace.place's (no
           shared labels, or up to copy_overlap at the ends with two labels left on either side; the retained ends
           within 3.8 g + copy_slack A under h, g the sequence gap; or, interleaved - one filling the other's
           skipped positions - every pair of sequence neighbours within reach; shorter gaps first), each class by the lower register margin of the two. A relation joins two
           subunits only when the joined one stays consistent: no copy holds a label twice beyond copy_overlap, the
           labels both hold coincide (median within TOL_A), and every new pair of sequence neighbours passes the
           junction test. No fragment order decides a copy (the earlier greedy prototype's order decided two
           validation maps). Subunits by size take the entity's m = copies / |G| slots, the rest a slot each beyond
           them (extra copies, as the junction test opens a copy); copy = slot x |G| + operator.
transfer   traced C-alphas the register left unplaced take the entity, label and copy their placed mates agree on
           (runs of >= TRANSFER_RUN along a fragment, labels stepping by 1 - TRANSFER_STEP one way, labels their copy
           does not hold yet).

Development replay on the saved traces of the 25 validation maps (no refinement; the 8 whose deposited model is
symmetric about the box centre, 4 of them with a point group stated in EMDB, the group given as the setting and the
deposited chain counts as the sample's copies): sequence coverage in the right copy, all bands, 0.788 (junction test)
-> 0.893 (+0.105, 95 % interval over maps +0.035 .. +0.212; no map lower), the deposited copies placed by an oracle
0.886, a greedy prototype of these steps 0.889; any copy 0.886 -> 0.903; residues placed right of those placed 0.968
-> 0.964 (the transferred labels). Six groups the maps do not hold were refused (mate share 0.09 - 0.17). End to end
(the Structor job at 0.4.4 defaults, 8 maps below 4 A holding C2 - C4, protocol fixed before the run): right copy pooled
0.788 -> 0.887, any copy 0.886 -> 0.903, no map lower, CC_mask and Q down by at most 0.005 (records/benchmarks/structor-point-group.md).
"""
from __future__ import annotations

import numpy as np

MATE_A = 2.0            # a mate: the nearest traced C-alpha within this of a C-alpha's operator image (A)
FRAME_A = 3.0           # pairs for the centre's least squares (A)
CENTRE_MAX_A = 3.0      # the refined centre at most this far from the original centre (A)
MATE_SHARE_MIN = 0.5    # lowest share of traced C-alphas with a mate across operators: 0.92 - 1.00 on the validation
                        # maps, groups the maps do not have (or pseudo-symmetric copies 2 - 27 A off any axis) 0.07 - 0.27
TOL_A = 3.0             # labels two subunits share coincide within this (median, A)
CHECK_RES_A = 6.0       # the map check's resolution (A): the map's own when coarser
TRANSFER_RUN = 3
TRANSFER_STEP = 3
JUNCTION_NEXT = 8       # followers per fragment, ranked by their best junction relation (keep each passing operator)


# ------------------------------------------------------------------------------------------------- the group
def ops_of(group: str, mirrored: bool = False) -> np.ndarray:
    """(G, 3, 3) rotations of the point group (abinitio.symmetry_ops, RELION frames), the identity first; mirrored:
    D S D (the group of the z-mirrored map)."""
    from .abinitio import symmetry_ops
    ops = symmetry_ops(str(group)).double().numpy()
    k = int(np.argmin([np.abs(S - np.eye(3)).sum() for S in ops]))
    ops = np.concatenate([ops[k:k + 1], np.delete(ops, k, 0)])
    if mirrored:
        D = np.diag([1.0, 1.0, -1.0])
        ops = np.stack([D @ S @ D for S in ops])
    return ops


def tables(ops):
    """mul[a, b] = index of S_a S_b, inv[a] = index of S_a^T."""
    G = len(ops)
    flat = ops.reshape(G, 9)

    def idx(M):
        return int(np.argmin(np.abs(flat - M.reshape(1, 9)).sum(1)))
    mul = np.array([[idx(ops[a] @ ops[b]) for b in range(G)] for a in range(G)], int)
    inv = np.array([idx(ops[a].T) for a in range(G)], int)
    return mul, inv


def resolve(project, setting: str) -> dict:
    """The group to use: {group, source (setting / sample / none), note}. setting "sample" (the default): the sample's
    stated symmetry, else C1; a point group typed in the setting wins over the sample. The sample's symmetry of a
    helical sample (rise given) is not used for copies (its screw copies are not handled here); a group typed in the
    setting is (the gates judge it)."""
    from . import sample as sm
    s = check_setting(setting)
    smp = sm.read(project) if project is not None else {}
    helical = float(smp.get("helical_rise_a") or 0.0) > 0
    if s == "sample":
        g = str(smp.get("symmetry") or "")
        out = dict(group=g or "C1", source="sample" if g else "none")
    else:
        out = dict(group=s, source="setting")
    out["note"] = ""
    if helical and out["group"] != "C1" and out["source"] == "sample":
        out["note"] = (f"the sample is helical (rise {smp.get('helical_rise_a'):g} A): copies by the junction test, "
                       f"{out['group']} not used (its screw copies are not handled)")
        out["helical"] = True
    return out


def check_setting(v) -> str:
    """The setting as stored: "sample" or a point group, including D1 from the sample's symmetry picker."""
    from . import sample as sm
    s = "".join(str(v).split()) if v is not None else ""
    if not s or s.lower() == "sample":
        return "sample"
    try:
        return sm.symmetry_text(s, allow_d1=True) or "C1"
    except ValueError:
        raise ValueError(f"Structor: set symmetry to sample or a point group such as C1, C3, D2, T, O or I "
                         f"(got {v!r})") from None


# ------------------------------------------------------------------------------------------------- the frame
def sym_image(x, S, c):
    return (np.asarray(x, float) - c) @ np.asarray(S, float).T + c


def _nearest_other(tree, y, n, own=None):
    """The nearest point of the tree to each y[i] that is not point own[i] itself (default i: a C-alpha on an axis is
    not its own mate): distances, indices."""
    k = min(2, n)
    d, j = tree.query(y, k=k)
    if k == 1:
        d, j = d[:, None], j[:, None]
    self_ = j[:, 0] == (np.arange(len(y)) if own is None else np.asarray(own))
    if k == 2:
        d = np.where(self_, d[:, 1], d[:, 0])
        j = np.where(self_, j[:, 1], j[:, 0])
    else:
        d, j = np.where(self_, np.inf, d[:, 0]), j[:, 0]
    return d, j


def _centre_steps(pos, ops, c, radii, tree):
    for r in radii:
        A, b = [], []
        for S in ops[1:]:
            y = sym_image(pos, S, c)
            d, j = _nearest_other(tree, y, len(pos))
            ok = d < r
            if ok.sum() < 3:
                continue
            A.append(np.repeat((np.eye(3) - S)[None], int(ok.sum()), 0).reshape(-1, 3))
            b.append((pos[j[ok]] - y[ok]).reshape(-1))
        if not A:
            break
        delta = np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=1e-6)[0]
        c = c + delta
        if np.linalg.norm(delta) < 1e-3 and r <= FRAME_A:
            break
    return c


KEY_SCALE = 1.0e6       # (labelled mates: a 4th coordinate key x KEY_SCALE keeps different keys apart in one tree)


def _label_tree(pos, key):
    """A tree over the labelled C-alphas in 4 coordinates (x, y, z, key x KEY_SCALE): its nearest point to an image with
    the same 4th coordinate is a C-alpha of the same component and sequence position. (tree, their indices)."""
    from scipy.spatial import cKDTree
    idx = np.flatnonzero(np.asarray(key) >= 0)
    if len(idx) < 2:
        return None, idx
    return cKDTree(np.c_[pos[idx], np.asarray(key, float)[idx] * KEY_SCALE]), idx


def _label_pairs(pos, key, S, c, lt, r):
    """(i, j, y_i) of labelled C-alphas i whose image y_i = S (p_i - c) + c has a C-alpha j of the same key (not i)
    within r."""
    tree, idx = lt
    if tree is None:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
    y = sym_image(pos[idx], S, c)
    d, j = tree.query(np.c_[y, np.asarray(key, float)[idx] * KEY_SCALE], k=2)
    j = idx[j]
    self_ = j[:, 0] == idx
    d0, j0 = np.where(self_, d[:, 1], d[:, 0]), np.where(self_, j[:, 1], j[:, 0])
    ok = d0 < r
    return idx[ok], j0[ok], y[ok]


def _centre_from_labels(pos, ops, c0, key, lt):
    """A centre from labelled mates (the same component and position under each operator) within 2 CENTRE_MAX_A +
    MATE_A of the images about c0: one least-squares step, None without pairs."""
    A, b = [], []
    for S in ops[1:]:
        i, j, y = _label_pairs(pos, key, S, c0, lt, 2 * CENTRE_MAX_A + MATE_A)
        if len(i) >= 3:
            A.append(np.repeat((np.eye(3) - S)[None], len(i), 0).reshape(-1, 3))
            b.append((pos[j] - y).reshape(-1))
    if not A:
        return None
    return c0 + np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=1e-6)[0]


def refine_centre(pos, ops, c0, iters: int = 8, sel=None, key=None):
    """The centre c (A) that maps the traced C-alphas onto each other best under the operators (directions fixed),
    by minimum-norm least-squares steps (I - S) c = q - S p over pairs of an image and the nearest other C-alpha
    (no move along an axis every operator keeps). Candidates include c0, a fit using pairs within FRAME_A, and a fit
    whose radius falls from 2 CENTRE_MAX_A + MATE_A to FRAME_A (a 2-fold CENTRE_MAX_A off moves its images twice that).
    With register labels (key holds component and sequence position per C-alpha, or -1), another fit takes one step
    from labelled mates before using pairs within FRAME_A. The chosen one has the most labelled C-alphas of sel whose image lies
    on their own position in another copy (the lowest share over the operators; a one-residue slip along a regular
    chain makes every C-alpha a mate but no label agree), then the most C-alphas of sel with a mate. sel: the C-alphas
    judged (default all). Returns c and the share of sel with a mate per operator at c0 and at c."""
    ranked, before = _ranked_centres(pos, ops, c0, iters, sel, key)
    c, after = ranked[0]
    return c, before, after


def _ranked_centres(pos, ops, c0, iters, sel, key):
    from scipy.spatial import cKDTree
    pos = np.asarray(pos, float)
    c0 = np.asarray(c0, float)
    sel = np.arange(len(pos)) if sel is None else np.asarray(sel, int)
    tree = cKDTree(pos)
    lt = _label_tree(pos, key) if key is not None else (None, np.zeros(0, int))
    lsel = np.intersect1d(sel, lt[1]) if lt[0] is not None else np.zeros(0, int)

    def share(cc):
        return [float((_nearest_other(tree, sym_image(pos[sel], S, cc), len(pos), own=sel)[0] < MATE_A).mean())
                if len(sel) else 0.0 for S in ops[1:]]

    def labelled(cc):
        if not len(lsel):
            return 0.0
        out = []
        for S in ops[1:]:
            i, _, _ = _label_pairs(pos, key, S, cc, lt, MATE_A)
            out.append(float(np.isin(lsel, i).mean()))
        return min(out)
    wide = 2 * CENTRE_MAX_A + MATE_A
    # A 1.05 A trace shift pulled the fit off the axis of a centred map that passed at c0.
    cands = [c0, _centre_steps(pos, ops, c0.copy(), [FRAME_A] * iters, tree),
             _centre_steps(pos, ops, c0.copy(), list(np.linspace(wide, FRAME_A, 5)) + [FRAME_A] * iters, tree)]
    cl = _centre_from_labels(pos, ops, c0, key, lt) if lt[0] is not None else None
    if cl is not None:
        cands.append(_centre_steps(pos, ops, cl, [FRAME_A] * iters, tree))
    shares = [share(c) for c in cands]
    ranked = sorted(range(len(cands)), reverse=True,
                    key=lambda k: (labelled(cands[k]), min(shares[k], default=0.0),
                                   -float(np.linalg.norm(cands[k] - c0)), k))
    return [(cands[k], shares[k]) for k in ranked], shares[0]


def mates_of(pos, ops, c, r: float = MATE_A, among=None) -> np.ndarray:
    """(n, G - 1) index of each C-alpha's mate under each operator but the identity (-1: none within r): another
    traced C-alpha (never itself) within r of its image; among: only these C-alphas can be mates (a bool mask)."""
    from scipy.spatial import cKDTree
    pos = np.asarray(pos, float)
    out = -np.ones((len(pos), len(ops) - 1), int)
    idx = np.arange(len(pos)) if among is None else np.flatnonzero(among)
    if not len(idx):
        return out
    tree = cKDTree(pos[idx])
    for k, S in enumerate(ops[1:]):
        y = sym_image(pos, S, c)
        d, j = tree.query(y, k=min(2, len(idx)))
        if d.ndim == 1:
            d, j = d[:, None], j[:, None]
        j = idx[j]
        self_ = j[:, 0] == np.arange(len(pos))
        if d.shape[1] == 2:
            d0, j0 = np.where(self_, d[:, 1], d[:, 0]), np.where(self_, j[:, 1], j[:, 0])
        else:
            d0, j0 = np.where(self_, np.inf, d[:, 0]), j[:, 0]
        out[:, k] = np.where(d0 < r, j0, -1)
    return out


def map_check(vol, apix: float, ops, c, c0, res_a: float, dev=None) -> dict:
    """Move the candidate centre c onto the map's centre voxel before checking the operators there.

    The starting trace centre c0 can be offset from the grid even when the fit returns c0 unchanged.
    """
    import torch
    from .modelfit import point_group_check
    from .voltools import shift_map
    V = torch.as_tensor(np.asarray(vol, np.float32), device=dev if dev is not None else "cpu")
    grid_centre = np.asarray(V.shape[::-1]) // 2
    d = grid_centre - np.asarray(c, float) / float(apix)
    if np.abs(d).max() > 1e-3:
        V = shift_map(V, d, dev=V.device)
    return point_group_check(V, float(apix), [np.asarray(S, np.float32) for S in ops[1:]],
                             max(float(res_a or 0.0), CHECK_RES_A))


def frame(pos, ops, c0, nodes=None, vol=None, apix: float = 1.0, res_a: float = 0.0, dev=None, key=None) -> dict:
    """Return the highest-ranked centre that passes the gate, or the top candidate's refusal. mate_share is the
    lowest share of `nodes` with a mate across operators (all C-alphas when nodes is None). key holds the register's
    labels per C-alpha (refine_centre)."""
    from .modelfit import SYM_CHECK_CC
    c0 = np.asarray(c0, float)
    ranked, _ = _ranked_centres(pos, ops, c0, 8, nodes, key)
    refusal = None
    tried = set()
    for c, shares in ranked:
        if tuple(c) in tried:
            continue
        tried.add(tuple(c))
        shift = float(np.linalg.norm(c - c0))
        share = min(shares, default=0.0)
        out = dict(used=False, centre=[round(float(x), 3) for x in c], centre_shift_a=round(shift, 2),
                   mate_share=round(share, 3), map_cc_min=None, why="")
        if shift > CENTRE_MAX_A + 1e-3:
            out["why"] = (f"its axes would have to move {shift:.1f} A from the supplied centre "
                          f"(more than {CENTRE_MAX_A:g} A)")
        elif share < MATE_SHARE_MIN:
            out["why"] = (f"under one of its operators only {100 * share:.0f} % of the traced C-alphas have a copy (< "
                          f"{100 * MATE_SHARE_MIN:.0f} %): the trace does not hold the group about the box centre in "
                          "RELION's frame (axes along z, the D 2-fold along x)")
        elif vol is not None:
            chk = map_check(vol, apix, ops, c, c0, res_a, dev)
            out["map_cc_min"] = round(float(chk["cc_min"]), 3)
            if not chk["used"]:
                out["why"] = (f"the map does not hold the group about this centre (lowest map correlation "
                              f"{chk['cc_min']:.2f}, need at least {SYM_CHECK_CC})")
        if not out["why"]:
            out["used"] = True
            return out
        if refusal is None:
            refusal = out
    return refusal


# ------------------------------------------------------------------------------------------------- copies
def _items(frags, regs, P, ent=None):
    out = []
    for k, f in enumerate(frags):
        r = regs[k]
        if r is None or r["score"] < P.t_min or r["margin"] < P.m_min or (ent is not None and r["ent"] != ent):
            continue
        pth = np.asarray(r["path"])
        use = pth >= 0
        if not use.any():
            continue
        f = np.asarray(f)
        out.append(dict(k=k, ent=r["ent"], nodes=f[use], lab=pth[use] + 1, score=float(r["score"]),
                        margin=float(r["margin"])))
    return out


class _Sub:
    """A canonical subunit: members {fragment: operator}, canonical C-alpha sums X / counts W per label, labels held
    per copy (operator) occ, labels within a member's first - last label span."""

    def __init__(self, members: dict, F, ops, c, L):
        G = len(ops)
        self.members = dict(members)
        self.X = np.zeros((L, 3))
        self.W = np.zeros(L)
        self.occ = np.zeros((G, L), bool)
        self.span = np.zeros(L, bool)
        for i, g in self.members.items():
            x = F[i]
            self.X[x["lab"]] += (x["p"] - c) @ ops[g] + c       # canonical image S_g^T (p - c) + c
            self.W[x["lab"]] += 1
            self.occ[g, x["lab"]] = True
            self.span[int(x["lab"].min()):int(x["lab"].max()) + 1] = True


def _conflicts(A: _Sub, B: _Sub, T: int, F, ops, mul, c, P, tol):
    """Members of A and of B (B moved by T) that cannot share a subunit: the same copy holding more than copy_overlap
    common labels, or two or more common labels whose canonical C-alphas lie apart (median > tol)."""
    ovl = int(P.copy_overlap)
    ca, cb = set(), set()
    for x, gx in A.members.items():
        lx = F[x]["lab"]
        for y, gy in B.members.items():
            gy = int(mul[gy, T])
            sh, ix, iy = np.intersect1d(lx, F[y]["lab"], assume_unique=True, return_indices=True)
            if gx == gy:
                bad = len(sh) > ovl
            elif len(sh) >= 2:
                qx = (F[x]["p"][ix] - c) @ ops[gx]
                qy = (F[y]["p"][iy] - c) @ ops[gy]
                bad = float(np.median(np.linalg.norm(qx - qy, axis=1))) > tol
            else:
                bad = False
            if bad:
                ca.add(x)
                cb.add(y)
    return ca, cb


def _placement_key(f):
    return (-f["margin"], -f["score"], int(f["nodes"].min()))


def _overlap_junctions_ok(A, B, F, mul, T, overlap, slack):
    """Check neighbours from opposite sides after choosing which fragment owns each label in an overlapping copy."""
    for g in np.flatnonzero(overlap.any(1)):
        members = [(i, 0) for i, gx in A.members.items() if gx == g]
        members += [(i, 1) for i, gx in B.members.items() if mul[gx, T] == g]
        held = {}
        for i, side in sorted(members, key=lambda t: _placement_key(F[t[0]])):
            for label, p in zip(F[i]["lab"], F[i]["p"]):
                held.setdefault(int(label), (side, p))
        labels = sorted(held)
        for i, j in zip(labels, labels[1:]):
            si, pi = held[i]
            sj, pj = held[j]
            if si != sj and np.linalg.norm(pi - pj) > 3.8 * (j - i) + slack:
                return False
    return True


def _join(A: _Sub, B: _Sub, T: int, F, ops, mul, c, P, tol):
    """B's frame moved by T (operators g -> g T, canonical C-alphas by S_T^T) and checked against A: None when the
    joined subunit is inconsistent, else (X, W, occ) of B moved."""
    ovl, slack = int(P.copy_overlap), float(P.copy_slack)
    Wb = B.W
    Xb = (B.X - Wb[:, None] * c) @ ops[T] + Wb[:, None] * c
    occ = np.zeros_like(B.occ)
    occ[mul[:, T]] = B.occ
    overlap = A.occ & occ
    if overlap.sum(1).max() > ovl:
        return None
    if overlap.any() and not _overlap_junctions_ok(A, B, F, mul, T, overlap, slack):
        return None
    a, b = A.W > 0, Wb > 0
    both = a & b
    if both.sum() >= 2:
        d = np.linalg.norm(A.X[both] / A.W[both, None] - Xb[both] / Wb[both, None], axis=1)
        if float(np.median(d)) > tol:
            return None
    lab = np.flatnonzero(a | b)
    if len(lab) > 1:                    # new sequence neighbours, one from each; not where one subunit's fragment
        i, j = lab[:-1], lab[1:]        # spans the other's label (a skipped position there: the mates' median holds)
        cross = ((a[i] & ~b[i] & b[j] & ~a[j] & ~A.span[j] & ~B.span[i]) |
                 (b[i] & ~a[i] & a[j] & ~b[j] & ~B.span[j] & ~A.span[i]))
        if cross.any():
            i, j = i[cross], j[cross]
            pi = np.where(a[i, None], A.X[i] / np.maximum(A.W[i], 1)[:, None], Xb[i] / np.maximum(Wb[i], 1)[:, None])
            pj = np.where(a[j, None], A.X[j] / np.maximum(A.W[j], 1)[:, None], Xb[j] / np.maximum(Wb[j], 1)[:, None])
            if (np.linalg.norm(pi - pj, axis=1) > 3.8 * (j - i + ovl) + slack).any():
                return None             # (a register's end is uncertain by up to copy_overlap labels, as in place)
    return Xb, Wb, occ


def _key(cls, gap, margin, d):
    """Relations in order: mates before junctions (a margin-first order let long-gap junctions between confident
    fragments fix the operators before the mates could: 0 mate joins on a C3 validation map), shorter gaps first,
    then the lower register margin of the pair (high first), then the distance."""
    return (cls, gap, -margin, d)


def _evict_side(ca: set, cb: set, a, b, na: int, nb: int, margin):
    """Which side of a refused join gives up its conflicting members: the side whose conflicting members all have a
    lower register margin than every conflicting member of the other side - ("a", ca) / ("b", cb) - unless that takes
    the member the joining relation comes from (a / b) or the whole subunit (na / nb members); else None."""
    if not (ca and cb):
        return None
    ma, mb = [margin(i) for i in ca], [margin(i) for i in cb]
    if max(ma) < min(mb) and a not in ca and len(ca) < na:
        return ("a", ca)
    if max(mb) < min(ma) and b not in cb and len(cb) < nb:
        return ("b", cb)
    return None


def _relations(F, ops, c, P, tol):
    """Pairwise relations (key, a, b, h): p_a = S_h p_b about c for fragments a, b in one subunit."""
    ovl, slack = int(P.copy_overlap), float(P.copy_slack)
    G = len(ops)
    out = []
    imgs = [np.einsum("gij,nj->gni", ops, x["p"] - c) + c for x in F]      # (G, len, 3) S_h p
    srt = [np.argsort(x["lab"]) for x in F]
    first_node = [int(x["nodes"].min()) for x in F]
    order = sorted(range(len(F)), key=first_node.__getitem__)
    nxt = {}

    def add_junction(f, s, g, mm, d, ok, g0=None):
        if len(ok):
            g0 = g if g0 is None else g0
            gaps = np.where(ok == 0, g0, g)
            best_gap = int(gaps.min())
            best = _key(1, best_gap, mm, float(d[ok[gaps == best_gap]].min()))
            nxt.setdefault(f, []).append((best, s, g, g0, mm, d, ok))

    for idx, a in enumerate(order):
        la, pa = F[a]["lab"], F[a]["p"]
        for b in order[idx + 1:]:
            lb = F[b]["lab"]
            mm = min(F[a]["margin"], F[b]["margin"])
            sh = np.intersect1d(la, lb, assume_unique=True)
            if len(sh) >= 2 and G > 1:                       # mates: shared labels coincide under h (not the identity)
                ia = srt[a][np.searchsorted(la[srt[a]], sh)]
                ib = srt[b][np.searchsorted(lb[srt[b]], sh)]
                d = np.median(np.linalg.norm(pa[ia][None] - imgs[b][:, ib], axis=2), axis=1)
                d[0] = np.inf
                h = int(np.argmin(d))
                if d[h] <= tol:
                    out.append((_key(0, 0, mm, float(d[h])), a, b, h))
            if len(sh) > ovl:
                continue
            f, s = (a, b) if la.min() < lb.min() else (b, a)
            lf, ls = F[f]["lab"], F[s]["lab"]
            if not len(sh) and lf.max() > ls.min():
                # interleaved (one fills the other's skipped positions): every pair of sequence neighbours, one
                # from each, within 3.8 g + copy_slack under h (structor_trace.place's rule)
                ml = np.r_[lf, ls]
                src = np.r_[np.zeros(len(lf), int), np.ones(len(ls), int)]
                row = np.r_[np.arange(len(lf)), np.arange(len(ls))]
                o = np.argsort(ml, kind="stable")
                ml, src, row = ml[o], src[o], row[o]
                jn = np.flatnonzero(src[1:] != src[:-1])
                g = (ml[jn + 1] - ml[jn]).astype(float)
                fi = np.where(src[jn] == 0, row[jn], row[jn + 1])           # f's member of each pair
                si = np.where(src[jn] == 0, row[jn + 1], row[jn])           # s's member
                d = np.linalg.norm(F[f]["p"][fi][None] - imgs[s][:, si], axis=2)     # (G, pairs)
                ok = np.flatnonzero((d <= 3.8 * g[None] + slack).all(1))
                add_junction(f, s, int(g.min()), mm, d.min(1), ok)
                continue
            if len(sh):                                       # shared labels: f's top and s's bottom only
                if not (np.array_equal(np.sort(lf)[-len(sh):], sh) and np.array_equal(np.sort(ls)[:len(sh)], sh)):
                    continue
                if len(lf) - len(sh) < 2 or len(ls) - len(sh) < 2:
                    continue                                  # two labels left on either side keep a piece's direction
            rest = np.setdiff1d(ls, sh, assume_unique=True)
            if not len(rest) or lf.max() >= rest.min():
                continue
            e1, s2 = int(np.argmax(lf)), int(np.flatnonzero(ls == rest.min())[0])
            g = int(rest.min() - lf.max())
            d = np.linalg.norm(F[f]["p"][e1][None] - imgs[s][:, s2], axis=1)
            g0 = g
            if len(sh) and _placement_key(F[s]) < _placement_key(F[f]):
                # In the same copy, the later fragment can own the overlap. The other boundary is 13.6 A away
                # in a trace where the earlier fragment's discarded end is only 6.0 A from the next C-alpha.
                e0 = int(srt[f][-len(sh) - 1])
                s0 = int(srt[s][0])
                g0 = int(ls[s0] - lf[e0])
                d[0] = np.linalg.norm(F[f]["p"][e0] - F[s]["p"][s0])
            ok = d <= 3.8 * g + slack
            ok[0] = d[0] <= 3.8 * g0 + slack
            add_junction(f, s, g, mm, d, np.flatnonzero(ok), g0)

    # Ten followers at one sequence gap can hide a 3.8 A continuation behind eight 5.5 A alternatives.
    for f, cand in nxt.items():
        for _, s, g, g0, mm, d, ok in sorted(cand, key=lambda t: (t[0], first_node[t[1]]))[:JUNCTION_NEXT]:
            out.extend((_key(1, g0 if h == 0 else g, mm, float(d[h])), f, s, int(h)) for h in ok)
    out.sort(key=lambda t: (t[0], first_node[t[1]], first_node[t[2]], t[3]))
    return out


def place_entity(F, pos, ops, c, m: int, P, tol: float = TOL_A, trace: list | None = None):
    """The fragments F of one entity (_items) into copies under the group (module docstring): [(fragment, copy)]
    and stats; trace: a list that receives each join, eviction and refusal (diagnosis)."""
    G = len(ops)
    mul, inv = tables(ops)
    c = np.asarray(c, float)
    for x in F:
        x["p"] = np.asarray(pos, float)[x["nodes"]]
    L = max(int(x["lab"].max()) for x in F) + 2
    subs = {i: _Sub({i: 0}, F, ops, c, L) for i in range(len(F))}
    owner = list(range(len(F)))
    ver = dict.fromkeys(subs, 0)
    new_id = [len(F)]
    rel = _relations(F, ops, c, P, tol)
    failed = set()
    st = dict(fragments=len(F), relations=len(rel), mate_joins=0, junction_joins=0, refused=0, evicted=0)

    def split(sid, out: set):
        """Members `out` of subunit sid leave it together (their operators kept): a subunit of their own."""
        S = subs[sid]
        subs[sid] = _Sub({i: g for i, g in S.members.items() if i not in out}, F, ops, c, L)
        nid = new_id[0]
        new_id[0] += 1
        subs[nid] = _Sub({i: S.members[i] for i in out}, F, ops, c, L)
        for i in out:
            owner[i] = nid
        ver[sid] = ver.get(sid, 0) + 1
        ver[nid] = 0
        st["evicted"] += len(out)
    for key, a, b, h in rel:
        ra, rb = owner[a], owner[b]
        if ra == rb:
            continue
        if len(subs[rb].members) > len(subs[ra].members):      # the larger subunit keeps its frame
            ra, rb, a, b, h = rb, ra, b, a, int(inv[h])
        A, B = subs[ra], subs[rb]
        T = int(mul[mul[inv[B.members[b]], inv[h]], A.members[a]])     # o_a o_b^-1 = h: o_a = g_a, o_b = g_b T
        memo = (ra, rb, T, ver[ra], ver[rb])
        if memo in failed:
            continue
        j = _join(A, B, T, F, ops, mul, c, P, tol)
        if j is None:
            # a conflict between members: the side whose conflicting members all have a lower register margin than
            # every conflicting member of the other side gives them up (they stay together, a subunit of their own)
            ca, cb = _conflicts(A, B, T, F, ops, mul, c, P, tol)
            out = _evict_side(ca, cb, a, b, len(A.members), len(B.members), lambda i: F[i]["margin"])
            if out is None and _evict_side(ca, cb, None, None, len(A.members), len(B.members),
                                           lambda i: F[i]["margin"]) is not None:
                memo = memo + (a, b)        # refused only for this relation's endpoints: another may still evict
            if out is not None:
                keep_a = _Sub({i: g for i, g in A.members.items() if i not in ca}, F, ops, c, L) if out[0] == "a" else A
                keep_b = _Sub({i: g for i, g in B.members.items() if i not in cb}, F, ops, c, L) if out[0] == "b" else B
                j = _join(keep_a, keep_b, T, F, ops, mul, c, P, tol)
                if j is not None:
                    split(ra if out[0] == "a" else rb, out[1])
                    A, B = subs[ra], subs[rb]
                    j = _join(A, B, T, F, ops, mul, c, P, tol)
                    if trace is not None:
                        trace.append(("evict", key, a, b, sorted(out[1])))
            if j is None:
                failed.add(memo)
                st["refused"] += 1
                if trace is not None:
                    trace.append(("refuse", key, a, b, sorted(A.members), sorted(B.members), sorted(ca), sorted(cb)))
                continue
        Xb, Wb, occ = j
        A.X += Xb
        A.W += Wb
        A.occ |= occ
        A.span |= B.span
        for i, g in B.members.items():
            A.members[i] = int(mul[g, T])
            owner[i] = ra
        ver[ra] += 1
        del subs[rb]
        st["mate_joins" if key[0] == 0 else "junction_joins"] += 1
        if trace is not None:
            trace.append(("join", key, a, b, T, sorted(A.members)))
    order = sorted(subs.values(), key=lambda s: (-float(s.W.sum()), -max(F[i]["margin"] for i in s.members)))
    out = []
    for slot, s in enumerate(order):
        for i, g in s.members.items():
            out.append((i, slot * G + g))
    st.update(subunits=len(order), slots=int(m), extra_slots=max(0, len(order) - int(m)))
    return out, st


def transfer(frags, pos, ent, cop, lab, ops, c, entities, min_run: int = TRANSFER_RUN,
             max_step: int = TRANSFER_STEP, M=None, skip=None):
    """Labels for traced C-alphas the register left unplaced, from their placed mates (module docstring). entities:
    those placed by symmetry (every copy of theirs, extra ones too, is slot x |G| + operator); only their copies give
    labels. skip: C-alphas never labelled (a bool mask: fragments another component's junction test placed). Returns
    ent, cop, lab and the number of C-alphas labelled."""
    G = len(ops)
    mul, inv = tables(ops)
    M = mates_of(pos, ops, c) if M is None else M
    ent, cop, lab = ent.copy(), cop.copy(), lab.copy()
    entities = set(entities)
    held = {(ent[i], int(cop[i]), int(lab[i])) for i in np.flatnonzero(lab > 0)}
    vote = {}
    todo = lab == 0
    if skip is not None:
        todo &= ~np.asarray(skip, bool)
    for i in np.flatnonzero(todo):
        vs = set()
        for k in range(1, G):
            j = M[i, k - 1]
            if j < 0 or lab[j] <= 0:
                continue
            e = ent[j]
            if e not in entities:
                continue                                    # not placed by symmetry: no frame
            s, kj = divmod(int(cop[j]), G)
            vs.add((e, s * G + int(mul[inv[k], kj]), int(lab[j])))     # p_i = S_k^T p_j: copy S_k^T o_j
        if len(vs) == 1:
            vote[i] = vs.pop()
    added = 0

    def flush(run):
        nonlocal added
        if len(run) < min_run:
            return
        for i in run:
            e, cc, l_ = vote[i]
            ent[i], cop[i], lab[i] = e, cc, l_
            held.add((e, cc, l_))
            added += 1
    for f in frags:
        run, prev = [], None
        for i in f:
            v = vote.get(i)
            if v is None or v in held:
                flush(run)
                run, prev = [], None
                continue
            ok = (prev is not None and v[:2] == prev[:2] and 1 <= abs(v[2] - prev[2]) <= max_step
                  and (len(run) < 2 or np.sign(v[2] - prev[2]) == np.sign(vote[run[-1]][2] - vote[run[-2]][2])))
            if not ok:
                flush(run)
                run = []
                if v in held:                # the just-written run can take the first label of the next run
                    prev = None
                    continue
            run.append(i)
            prev = v
        flush(run)
    return ent, cop, lab, added


# ------------------------------------------------------------------------------------------------- the register
def assign(frags, pos, prob, seqs, P, extra=None, sym: dict | None = None, vol=None, apix: float = 1.0, dev=None,
           log=print):
    """structor_trace.assign with the stated group (place): (ent, cop, lab), regs, info."""
    from . import structor_trace as tr
    regs = tr.registers(frags, pos, prob, seqs, P, extra)
    out, info = place(frags, pos, regs, P, sym, vol, apix, dev, log)
    return out, regs, info


def place(frags, pos, regs, P, sym: dict | None = None, vol=None, apix: float = 1.0, dev=None, log=print):
    """structor_trace.place with the stated group sym = {group, copies {entity: stated copies}, mirrored, centre (A;
    the box centre voxel), res_a[, note, helical]}: (ent, cop, lab), info (the summary's `symmetry` record). vol: the
    map for the gate's map check (None: not checked). Any refusal: the junction test (structor_trace.place) for that
    entity or the whole map, said in info."""
    from . import structor_trace as tr
    sym = dict(sym or {})
    from . import sample as sm
    group = sm.symmetry_text(sym.get("group"), allow_d1=True) or "C1"
    info = dict(group=group, source=sym.get("source", "setting"), used=False, entities={}, residues_transferred=0)
    if sym.get("note"):
        info["why"] = sym["note"]
    if group == "C1" or sym.get("helical"):
        return tr.place(frags, pos, regs, P), info
    ops = ops_of(group, bool(sym.get("mirrored")))
    G = len(ops)
    info["mirrored"] = bool(sym.get("mirrored"))
    copies = {str(k): int(v) for k, v in (sym.get("copies") or {}).items()}
    pos = np.asarray(pos, float)
    items = _items(frags, regs, P)
    eid = {}                                             # entity -> id (any hashable key, None too)
    for x in items:
        eid.setdefault(x["ent"], len(eid))
    if len({str(e) for e in eid}) < len(eid):
        info["why"] = ("two components' names read the same as text (" + ", ".join(sorted(map(repr, eid))) +
                       "): the summary and the chains could not tell them apart")
        return tr.place(frags, pos, regs, P), info
    cand = {}
    for e in sorted({x["ent"] for x in items}, key=str):
        n = copies.get(str(e), 1)
        if n < G or n % G:
            info["entities"][str(e)] = (f"junction test: {n} stated cop{'y' if n == 1 else 'ies'}, not a multiple of "
                                        f"{G} ({group})")
        else:
            cand[e] = n // G
    if not cand:
        info["why"] = f"no component has a multiple of {G} copies stated in the sample"
        return tr.place(frags, pos, regs, P), info
    nodes = np.concatenate([x["nodes"] for x in items if x["ent"] in cand])
    frag_e = -np.ones(len(pos), int)                     # the register's entity of each C-alpha's fragment (placed ones)
    key = -np.ones(len(pos), np.int64)                   # entity and sequence position of each placed C-alpha
    for x in items:
        frag_e[np.asarray(frags[x["k"]], int)] = eid[x["ent"]]
        key[x["nodes"]] = eid[x["ent"]] * 1_000_000 + x["lab"]
    fr = frame(pos, ops, sym.get("centre"), nodes, vol, apix, float(sym.get("res_a") or 0.0), dev, key=key)
    info.update({k: fr[k] for k in ("centre_shift_a", "mate_share", "map_cc_min")})
    if not fr["used"]:
        info["why"] = fr["why"]
        info["entities"] = {str(e): "junction test" for e in sorted({x["ent"] for x in items}, key=str)}
        log(f"[structor] symmetry {group} not used for copies: {fr['why']}; copies by the junction test")
        return tr.place(frags, pos, regs, P), info
    c = np.asarray(fr["centre"], float)
    M = mates_of(pos, ops, c)
    for e in list(cand):        # an entity whose own C-alphas (mates in its own fragments or unplaced ones) do not
        sel = np.concatenate([x["nodes"] for x in items if x["ent"] == e])        # hold G
        own = (frag_e < 0) | (frag_e == eid[e])
        sh = float((mates_of(pos, ops, c, among=own)[sel] >= 0).mean(0).min())
        if sh < MATE_SHARE_MIN:
            info["entities"][str(e)] = (f"junction test: under one of the operators only {100 * sh:.0f} % of its "
                                        f"C-alphas have a copy")
            del cand[e]
    if not cand:
        info["why"] = "no component's own C-alphas hold the group (under some operator, under half of them have a copy)"
        log(f"[structor] symmetry {group} not used for copies: {info['why']}; copies by the junction test")
        return tr.place(frags, pos, regs, P), info
    n = len(pos)
    ent = np.full(n, "", dtype=object)
    cop = -np.ones(n, int)
    lab = np.zeros(n, int)
    rest = [r if (r is not None and r["ent"] not in cand) else None for r in regs]
    if any(r is not None for r in rest):                 # the other entities: the junction test, as without a group
        e2, c2, l2 = tr.place(frags, pos, rest, P)
        on = l2 > 0
        ent[on], cop[on], lab[on] = e2[on], c2[on], l2[on]
    stats = {}
    for e, m in cand.items():
        F = [x for x in items if x["ent"] == e]
        placed, st = place_entity(F, pos, ops, c, m, P)
        held = set()
        for i, cp in sorted(placed, key=lambda t: _placement_key(F[t[0]])):
            for node, lb in zip(F[i]["nodes"], F[i]["lab"]):
                if (cp, int(lb)) in held:                # a label the copy holds already (<= copy_overlap): unplaced
                    continue
                held.add((cp, int(lb)))
                ent[node], cop[node], lab[node] = e, cp, int(lb)
        stats[str(e)] = st
        info["entities"][str(e)] = f"{group}: {m} x {G} copies"
    skip = np.zeros(n, bool)                            # fragments another component's junction test placed
    for f in frags:
        f = np.asarray(f, int)
        if len(f) and ((lab[f] > 0) & np.array([e not in cand for e in ent[f]])).any():
            skip[f] = True
    ent, cop, lab, added = transfer(frags, pos, ent, cop, lab, ops, c, list(cand), M=M, skip=skip)
    info.update(used=True, residues_transferred=int(added), copies=stats)
    log(f"[structor] copies by symmetry {group}" + (" (mirrored map: D S D)" if info["mirrored"] else "") +
        f": centre moved {fr['centre_shift_a']:.2f} A, lowest share of C-alphas with a mate across operators was "
        f"{100 * fr['mate_share']:.0f} %" +
        (f", map copies cc >= {fr['map_cc_min']:.2f}" if fr["map_cc_min"] is not None else "") +
        f"; {added:,} unplaced C-alphas labelled from their copies; " +
        "; ".join(f"{e} {s['subunits']} subunits ({s['mate_joins']} mate / {s['junction_joins']} junction joins)"
                  for e, s in stats.items()))
    return (ent, cop, lab), info
