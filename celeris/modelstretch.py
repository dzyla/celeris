# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Building stretches of a model in its map (Exemplar's Build tab): each returns
a splice as modelbuild's tools do ({a0, n_old, new, residue, residues, what}), applied and refined by modelzone._build.

    copy_from(eng, ref, "A", "B", 120, 140)     residues 120-140 of the reference's chain A (or of this model's chain A when
                                                ref is None: a copy of another chain) superposed on chain B and copied into
                                                it - the residues B lacks (mode "missing"), or all in the range ("replace")
    place_fragment(eng, point, n=12)            an ideal poly-Ala helix (kind="strand": a strand) of n residues into the
                                                density at a point, a new chain
    thread(eng, residues, sequence)             where in a sequence a placed fragment sits: every offset scored by the
                                                side-chain profiles of modelbuild's register scan, z against shuffles
    apply_thread(eng, residues, sequence, k)    the fragment given the sequence's types from offset k, numbered as it

The superposition is superpose.py's (pdb_align's sequence-paired iterative Kabsch). The helix search: the density near the
point (away from the model's atoms) gives an axis; poses about it (both directions, the spin, shifts along it) scored by
the map at N, CA, C, O, CB and clashes, the best few polished by a local search.
"""
from __future__ import annotations

import numpy as np

from . import modelbuild as mb

COPY_WINDOW = 15                  # copy_from: the chain's residues within this many of the range carry the superposition
HELIX = (-57.8, -47.0)            # ideal phi / psi (Engh & Huber; Barlow & Thornton 1988)
STRAND = (-120.0, 130.0)
RISE = {"helix": 1.5, "strand": 3.3}
FRAG_MIN, FRAG_MAX = 5, 40
DIRECTION_SURE = 0.15             # place_fragment: the two chain directions' scores closer than this: "uncertain" (four
                                  # EMDB maps 2.2-4.0 A: right at margins 0.18-0.58, wrong once at 0.11, at 4.0 A)
BLOB_Z = 1.0                      # place_fragment: map points above this (z) and 2.5 A from the model make the blob
THREAD_NULL = 200
SIDE_Z0 = 0.5                     # side_fit: a side-chain atom in map z above this counts for its type, below against it


# ------------------------------------------------------------------------------------------------- helpers
def _chain_residues(eng, chain: str) -> np.ndarray:
    """The chain's amino acids (residue indices, topology order)."""
    ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
    names = np.asarray(eng.T.res_name).astype(str)
    return np.array([r for r in range(eng.nres) if ch[r] == chain and names[r] in mb.AMINO], np.int64)


def _numbers(eng, rr) -> list:
    return [mb._num_split(str(eng.model.resseq[eng.res_start[int(r)]]).strip()) for r in rr]


def _model_residues(m, rows) -> list:
    """[(number, icode, atom rows)] of model m's atoms `rows` in order."""
    out, cur, key = [], [], None
    num = np.asarray(m.resseq).astype(str)
    for a in rows:
        k = num[a].strip()
        if k != key and cur:
            out.append((*mb._num_split(key), np.asarray(cur)))
            cur = []
        key = k
        cur.append(int(a))
    if cur:
        out.append((*mb._num_split(key), np.asarray(cur)))
    return out


def _one_to_three(seq: str) -> list:
    from .modelgeom import ONE
    three = {v: k for k, v in ONE.items()}
    s = "".join(c for c in str(seq).upper() if c.isalpha())
    bad = sorted({c for c in s if c not in three})
    if bad:
        raise ValueError(f"letters that are not amino acids in the sequence: {''.join(bad)}")
    return [three[c] for c in s]


# ------------------------------------------------------------------------------------------------- copy from a reference
def copy_from(eng, ref, ref_chain: str, chain: str, lo: int, hi: int, mode: str = "missing", window: int = COPY_WINDOW) -> dict:
    """Residues lo..hi (the model's numbering) of `chain` from the reference's `ref_chain`: the reference superposed on the
    chain's residues within `window` of the range (all of the chain when fewer than 6 pair), its numbering put on the chain's
    by the paired residues (the median offset), its residues copied - those the chain lacks (mode missing) or every one in
    the range (replace) - with the anchors on either side in one splice."""
    from . import modelval as mv
    from . import superpose as sp
    from .modelzone import cat_models
    if mode not in ("missing", "replace"):
        raise ValueError("mode is missing or replace")
    lo, hi = int(lo), int(hi)
    if hi < lo:
        lo, hi = hi, lo
    m = eng.edited_model(np.float64)
    ref = m if ref is None else ref
    if ref is m and str(ref_chain) == str(chain):
        raise ValueError("copy from another chain: the reference chain is the chain itself")
    cr = _chain_residues(eng, chain)
    if not len(cr):
        raise ValueError(f"no amino acids in chain {chain}")
    nums = _numbers(eng, cr)
    near = [r for r, (n, _) in zip(cr, nums) if lo - window <= n <= hi + window]
    rows_near = np.concatenate([mb._res_rows(eng, r) for r in near]) if len(near) >= 6 else np.concatenate([mb._res_rows(eng, r) for r in cr])
    ref_rows = sp.rows_of(ref, str(ref_chain))
    if not len(ref_rows):
        raise ValueError(f"no chain {ref_chain} in the reference")
    fit = sp.superpose(m, rows_near, ref, ref_rows)               # R, t: reference -> this model's frame
    kept = [p for p, k in zip(fit["pairs"], fit["kept"]) if k]
    off = int(np.median([mb._num_split(a[1])[0] - mb._num_split(b[1])[0] for a, b in kept]))
    have = {(n, ic) for n, ic in nums}
    el = np.asarray(ref.element).astype(str)
    alt = np.asarray(getattr(ref, "altloc", np.full(len(el), ""))).astype(str)
    ok_rows = ref_rows[(np.char.upper(np.char.strip(el[ref_rows])) != "H") & (np.char.upper(np.char.strip(el[ref_rows])) != "D")
                       & np.isin(np.char.strip(alt[ref_rows]), ["", "A", "."])]
    take = [(n + off, ic, rows) for n, ic, rows in _model_residues(ref, ok_rows)
            if lo <= n + off <= hi and (mode == "replace" or (n + off, ic) not in have)]
    if not take:
        raise ValueError(f"nothing to copy: the reference's chain {ref_chain} has no residues for {chain} {lo}-{hi}"
                         + ("" if mode == "replace" else " that the chain lacks"))
    bres = [r for r, (n, _) in zip(cr, nums) if lo - 1 <= n <= hi + 1]
    if bres and list(bres) != list(range(bres[0], bres[-1] + 1)):
        raise ValueError(f"chain {chain}'s residues {lo - 1}-{hi + 1} are not in one block of the model")
    if bres:
        a0 = int(mb._res_rows(eng, bres[0])[0])
        a1 = int(mb._res_rows(eng, bres[-1])[-1]) + 1
    else:
        before = [r for r, (n, _) in zip(cr, nums) if n < lo]
        after = [r for r, (n, _) in zip(cr, nums) if n > hi]
        a0 = a1 = int(mb._res_rows(eng, before[-1])[-1]) + 1 if before else int(mb._res_rows(eng, after[0])[0])
    b_chain = float(np.median(eng.b[np.concatenate([mb._res_rows(eng, r) for r in cr])]))
    items = []                                                    # (number, icode, from_ref, Model)
    for r, (n, ic) in zip(bres, _numbers(eng, bres)):
        if mode == "replace" and lo <= n <= hi and any(t[0] == n and t[1] == ic for t in take):
            continue
        items.append((n, ic, False, mv.subset(m, mb._res_rows(eng, r))))
    for n, ic, rows in take:
        part = mv.subset(ref, rows)
        x = np.asarray(part.xyz, np.float64) @ np.asarray(fit["R"]).T + np.asarray(fit["t"])
        k = len(rows)
        part = mb._make(list(np.asarray(part.name).astype(str)), list(np.asarray(part.element).astype(str)), x,
                        str(np.asarray(part.resname).astype(str)[0]), chain, f"{n}{ic}", b_chain)
        items.append((n, ic, True, part))
        del k
    items.sort(key=lambda t: (t[0], t[1]))
    last_of_chain = not any(n > hi + 1 for n, _ in nums)
    parts = []
    for k, (n, ic, new_, part) in enumerate(items):
        if not (last_of_chain and k == len(items) - 1):          # OXT only on the chain's last residue
            keep = np.flatnonzero(np.asarray(part.name).astype(str) != "OXT")
            if len(keep) < len(part.name):
                part = mv.subset(part, keep)
        parts.append(part)
    new = cat_models(parts)
    r0 = int(eng.T.atom_res[a0]) if a0 < eng.T.n else eng.nres
    copied = [r0 + k for k, t in enumerate(items) if t[2]]
    src = "this model's" if ref is m else "the reference's"
    return dict(a0=a0, n_old=a1 - a0, new=new, residue=copied[0], residues=copied,
                neighbours=[r0, r0 + len(items) - 1],
                what=f"copy {len(take)} residue{'s' if len(take) != 1 else ''} of {src} chain {ref_chain} into {chain} {lo}-{hi}",
                superpose=dict(rmsd=round(fit["rmsd"], 2), pairs=fit["n_pairs"], kept=fit["n"], identity=fit["identity"],
                               offset=off))


# ------------------------------------------------------------------------------------------------- ideal fragments
def ideal_backbone(n: int, phi: float, psi: float) -> np.ndarray:
    """(n, 5, 3): N, CA, C, O, CB of an ideal L poly-Ala with these phi / psi (trans peptides), CA centroid at 0."""
    place = mb.place
    N = np.array([0.0, 0.0, 0.0])
    CA = np.array([1.458, 0.0, 0.0])
    C = place(np.array([0.0, 1.0, 0.0]), N, CA, 1.525, 111.0, phi)
    res = []
    idl = mb.ideal("ALA")
    for i in range(n):
        Nn = place(N, CA, C, 1.329, 116.2, psi)
        O = place(N, CA, C, 1.231, 120.1, psi + 180.0)
        CB = mb._cb(N[None], CA[None], C[None], idl)[0]
        res.append(np.stack([N, CA, C, O, CB]))
        CAn = place(CA, C, Nn, 1.458, 121.7, 180.0)
        Cn = place(C, Nn, CAn, 1.525, 111.0, phi)
        N, CA, C = Nn, CAn, Cn
    X = np.asarray(res, np.float64)
    return X - X[:, 1].mean(0)


def _axis(P: np.ndarray, w=None) -> tuple:
    w = np.ones(len(P)) if w is None else np.asarray(w, np.float64)
    c = (P * w[:, None]).sum(0) / w.sum()
    C = ((P - c) * w[:, None]).T @ (P - c) / w.sum()
    ev, V = np.linalg.eigh(C)
    return c, V[:, -1], ev[::-1]


def _rot_to(u, v) -> np.ndarray:
    """A rotation taking unit u to unit v."""
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    c = float(u @ v)
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        a = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
        a /= np.linalg.norm(a)
        return 2 * np.outer(a, a) - np.eye(3)
    k = np.cross(u, v)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _rot_axis(a, ang) -> np.ndarray:
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def blob(eng, point, radius: float, level: float = BLOB_Z) -> dict:
    """The density near a point that the model does not hold: grid points (1 A) within radius above `level` (z) and 2.5 A
    from every model atom; {points, values, centre, axis, spread (sd along the three axes)}."""
    from scipy.spatial import cKDTree
    p = np.asarray(point, np.float64)
    g = np.arange(-radius, radius + 0.01, 1.0)
    G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    G = G[np.linalg.norm(G, axis=1) <= radius] + p
    v = mb._density(eng, G)
    d, _ = cKDTree(eng.x).query(G)
    keep = (v > level) & (d > 2.5)
    if keep.sum() < 8:
        raise ValueError(f"no density above {level:g} sigma away from the model within {radius:.0f} A of the point")
    P, w = G[keep], v[keep]
    c, ax, ev = _axis(P, w)
    return dict(points=P, values=w, centre=c, axis=ax, spread=np.sqrt(np.clip(ev, 0, None)))


def _score_poses(eng, X: np.ndarray) -> np.ndarray:
    """X (poses, n, 5, 3) -> the mean map z at the atoms minus clashes with the model (per pose)."""
    dens = mb._density(eng, X).mean((1, 2))
    clash = mb._clash(eng, X).sum((1, 2)) / (X.shape[1] * X.shape[2])
    return dens - 4.0 * clash


def place_fragment(eng, point, n: int | None = None, kind: str = "helix", chain: str | None = None, seed: int = 0,
                   other: bool = False) -> dict:
    """An ideal poly-Ala helix / strand into the unexplained density at `point` (A): its axis from the blob, both
    directions, the spin and shifts along the axis scored, the best polished; n from the blob's length when not given.
    A new chain (the next free ID), numbered 1..n: thread() puts it on the sequence. other: the best pose of the other
    chain direction instead (when the two score close: search.direction_sure False)."""
    if kind not in RISE:
        raise ValueError("kind is helix or strand")
    phi, psi = HELIX if kind == "helix" else STRAND
    p = np.asarray(point, np.float64)
    B = blob(eng, p, 12.0 if n is None else max(8.0, 0.5 * n * RISE[kind] + 4.0))
    c, ax = B["centre"], B["axis"]
    if n is None:
        proj = (B["points"] - c) @ ax
        n = int(np.clip(round((np.percentile(proj, 97) - np.percentile(proj, 3)) / RISE[kind]), FRAG_MIN, FRAG_MAX))
    n = int(np.clip(n, FRAG_MIN, FRAG_MAX))
    X0 = ideal_backbone(n, phi, psi)
    _, fax, _ = _axis(X0[:, 1])
    if (X0[-1, 1] - X0[0, 1]) @ fax < 0:
        fax = -fax                                               # the fragment's axis points N -> C
    poses, X = [], []
    cone = [np.array([0, 0, 1.0])] + [np.array([np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)])
                                      for t in np.radians([12, 24]) for f in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    for sgn in (1, -1):
        Rz = _rot_to(np.array([0, 0, 1.0]), sgn * ax)
        for d in cone:
            a = Rz @ d
            R1 = _rot_to(fax, a)
            for spin in np.radians(np.arange(0, 360, 10)):
                R = _rot_axis(a, spin) @ R1
                Y = X0 @ R.T
                for s in np.arange(-3.0, 3.01, 0.75):
                    poses.append((sgn, R, c + s * a))
                    X.append(Y + c + s * a)
    X = np.asarray(X)
    sc = _score_poses(eng, X)
    rng = np.random.default_rng(seed)
    best = []
    for sgn in (1, -1):
        idx = [k for k, ps in enumerate(poses) if ps[0] == sgn]
        top = sorted(idx, key=lambda k: -sc[k])[:4]
        res = []
        for k in top:                                            # polish: small rotations and shifts, kept when better
            _, R, t = poses[k]
            s0 = sc[k]
            for it in range(150):
                step = 1.0 if it < 75 else 0.4
                dR = _rot_axis(rng.normal(size=3), np.radians(rng.normal() * 4 * step))
                dt = rng.normal(size=3) * 0.4 * step
                R2, t2 = dR @ R, t + dt
                s2 = float(_score_poses(eng, (X0 @ R2.T + t2)[None])[0])
                if s2 > s0:
                    R, t, s0 = R2, t2, s2
            res.append((s0, R, t))
        best.append(max(res, key=lambda r: r[0]))
    (s_f, R, t), (s_r, _, _) = (best[0], best[1]) if best[0][0] >= best[1][0] else (best[1], best[0])
    if other:
        (s_f, R, t), (s_r, _, _) = (best[1], best[0]) if best[0][0] >= best[1][0] else (best[0], best[1])
    Y = X0 @ R.T + t
    chain = chain or _free_chain(eng)
    from .modelzone import cat_models
    parts = [mb._make(["N", "CA", "C", "O", "CB"], ["N", "C", "C", "O", "C"], Y[i], "ALA", chain, i + 1, 30.0) for i in range(n)]
    new = cat_models(parts)
    last = mb._make(["OXT"], ["O"], mb.place(Y[-1, 0], Y[-1, 1], Y[-1, 2], 1.231, 120.1, psi)[None], "ALA", chain, n, 30.0)
    new = cat_models(parts[:-1] + [cat_models([parts[-1], last])])
    r0 = eng.nres
    return dict(a0=int(eng.T.n), n_old=0, new=new, residue=r0, residues=list(range(r0, r0 + n)), neighbours=[],
                what=f"place a {n}-residue {kind} as chain {chain}" + (" (the other direction)" if other else ""),
                search=dict(score=round(s_f, 3), other_direction=round(s_r, 3), direction_margin=round(s_f - s_r, 3),
                            direction_sure=bool(abs(s_f - s_r) >= DIRECTION_SURE),
                            residues=n, poses=int(len(X)), blob_points=int(len(B["points"]))))


# ------------------------------------------------------------------------------------------------- symmetry copies
SYM_OVERLAP_A = 2.0               # symmetry_copies: a copy is left out when most of its C-alphas (P) lie within this of an atom
SYM_OVERLAP_SHARE = 0.5           # already there (that copy exists): applying the symmetry twice adds nothing


def map_centre(eng) -> np.ndarray:
    """The map box's centre voxel (A): the point the reconstruction's symmetry axes pass through (RELION's frame)."""
    n = np.asarray(tuple(eng.vol.shape)[::-1], np.float64)
    return np.asarray(eng.origin, np.float64) + (n // 2) * float(eng.apix)


def symmetry_operators(sym: str = "C1", rise: float = 0.0, twist: float = 0.0, n_helical: int = 0) -> list:
    """(S, t) about the map's centre, p -> S (p - c) + c + t: the point group's rotations (abinitio.symmetry_ops: Cn about
    z, the Dn 2-fold about x, T / O / I in RELION's frames) times the helical screw k (twist, rise along z) for k in
    -n_helical .. n_helical; the identity first."""
    from .abinitio import symmetry_ops
    sym = (sym or "C1").upper().strip()
    pg = symmetry_ops(sym).double().numpy() if sym not in ("", "C1", "NONE") else np.eye(3)[None]
    ks = [0]
    if rise and int(n_helical) > 0:
        ks = [0] + [k for j in range(1, int(n_helical) + 1) for k in (j, -j)]
    out = []
    for k in ks:
        a = np.radians(k * float(twist))
        Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        for S in pg:
            out.append((Rz @ S, np.array([0.0, 0.0, k * float(rise)])))
    return out


def symmetry_copies(eng, chains, sym: str = "C1", rise: float = 0.0, twist: float = 0.0, n_helical: int = 0,
                    centre=None) -> dict:
    """The chosen chains copied by the map's symmetry (the user states it; never applied unless the user states it) as new chains: every operator
    but the identity, about the map's centre (or `centre`, A); a copy whose C-alphas mostly sit on atoms already there is
    left out (that copy exists). A splice that appends the copies; NCS (modelncs) pairs them with their source, so Apply
    to NCS copies keeps them alike afterwards."""
    from dataclasses import replace as _rp
    from scipy.spatial import cKDTree
    from . import modelval as mv
    from .modelzone import cat_models
    chains = [str(c) for c in ([chains] if isinstance(chains, str) else chains) if str(c)]
    m = eng.edited_model(np.float64)
    ch = np.asarray(m.chain).astype(str)
    if not chains or not np.isin(chains, ch).all():
        raise ValueError(f"chains to copy: {', '.join(chains) or 'none'} (the model has {', '.join(sorted(set(ch)))})")
    ops = symmetry_operators(sym, rise, twist, n_helical)[1:]
    if not ops:
        raise ValueError("C1 and no helical copies: nothing to copy (state the symmetry, e.g. C3, D2, or rise / twist / copies)")
    c = map_centre(eng) if centre is None else np.asarray(centre, np.float64).reshape(3)
    sel = np.flatnonzero(np.isin(ch, chains))
    src = mv.subset(m, sel)
    X = np.asarray(src.xyz, np.float64)
    nm = np.asarray(src.name).astype(str)
    key = np.flatnonzero((nm == "CA") | (nm == "P"))
    if not len(key):
        key = np.arange(len(X))
    tree = cKDTree(np.asarray(m.xyz, np.float64))
    used = set(ch.tolist())
    import string
    pool = [x for x in string.ascii_uppercase + string.ascii_lowercase + string.digits] + \
        [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]
    parts, made, skipped, placed = [], [], 0, []
    src_ch = np.asarray(src.chain).astype(str)
    for S, t in ops:
        Y = (X - c) @ S.T + c + t
        for c0 in chains:                             # each chain's copy on its own: one already there leaves the others
            rows = np.flatnonzero(src_ch == c0)
            kk = rows[np.isin(rows, key)] if np.isin(rows, key).any() else rows
            near = tree.query(Y[kk], distance_upper_bound=SYM_OVERLAP_A)[0] < SYM_OVERLAP_A
            if placed:
                near |= cKDTree(np.concatenate(placed)).query(Y[kk], distance_upper_bound=SYM_OVERLAP_A)[0] < SYM_OVERLAP_A
            if near.mean() >= SYM_OVERLAP_SHARE:
                skipped += 1
                continue
            nc = next(x for x in pool if x not in used)
            used.add(nc)
            made.append([c0, nc])
            part = mv.subset(src, rows)
            parts.append(_rp(part, xyz=Y[rows].copy(), chain=np.full(len(rows), nc, dtype=f"<U{max(4, len(nc))}")))
            placed.append(Y[kk])
    if not parts:
        raise ValueError(f"every {(sym or 'C1').upper()} copy of chain {', '.join(chains)} is there already ({skipped} found in place)")
    new = cat_models(parts)
    r0 = eng.nres
    nres_new = len(np.unique(np.char.add(np.asarray(new.chain).astype(str), np.asarray(new.resseq).astype(str))))
    what = f"{len(parts)} {(sym or 'C1').upper()}{f' + helical {rise:g} A / {twist:g} deg' if rise and n_helical else ''} copies of chain {', '.join(chains)}"
    return dict(a0=int(eng.T.n), n_old=0, new=new, residue=r0, residues=list(range(r0, r0 + nres_new)), neighbours=[],
                what=what, search=dict(copies=[nc for _c, nc in made], skipped=skipped, centre_a=[round(float(v), 2) for v in c],
                                       operators=len(ops)))


def _free_chain(eng) -> str:
    used = set(np.asarray(eng.model.chain).astype(str).tolist())
    import string
    for c in string.ascii_uppercase + string.ascii_lowercase + string.digits:
        if c not in used:
            return c
    for a in string.ascii_uppercase:
        for b in string.ascii_uppercase:
            if a + b not in used:
                return a + b
    raise ValueError("no free chain ID")


# ------------------------------------------------------------------------------------------------- side-chain fit
@__import__("functools").lru_cache(maxsize=None)
def _side_template(name: str):
    """(ideal coordinates of N, CA, CB, side..., C (S + 4, 3), chi definitions on those rows, rotamer chi sets) of a
    residue type from the restraint library (modeltools._side by name, no topology)."""
    from . import modelrefine as mr
    from .restraints import CHI, library
    lib = library()
    mon = lib["monomers"][name]
    names = list(mon["atoms"])
    bonds = [(mon["atoms"][a], mon["atoms"][b]) for a, b, _, _ in mon["bonds"]]
    side = [a for a in names if a not in ("N", "CA", "C", "O", "CB", "OXT")]
    local = ["N", "CA", "CB", *side]
    idl = mb.ideal(name)
    P = np.array([idl[a] for a in local] + [idl["C"]], np.float64)
    pos = {a: i for i, a in enumerate(local)}
    chis, mus = [], [[]]
    if name in CHI and name != "PRO":
        for c in CHI[name]:
            a, b, c2, d = c.split()
            mv_ = [pos[q] for q in mr._downstream(bonds, local, b, c2) if q in pos]
            chis.append((pos[a], pos[b], pos[c2], pos[d], np.asarray(mv_, np.int64)))
        mus = [[float(v) for v in row[2]] for row in lib["rotamers"].get(name, [])]
        if name in ("ASN", "GLN", "HIS"):
            mus += [m[:-1] + [m[-1] + 180.0] for m in mus]
    return P, chis, mus, len(side)


def side_fit(eng, residues) -> np.ndarray:
    """(L, 20): per residue of the fragment and amino-acid type (modelbuild.AMINO order) how well that type's side chain
    fits the map there - each library rotamer built on the residue's N, CA, C, scored by sum over its atoms beyond CB of
    clip(z - SIDE_Z0, -1.5, 2.5) minus clashes with the model's other atoms, the best rotamer kept; Ala 0, Gly minus the
    map at the C-beta. Neighbouring side chains do not count for a type here (unlike a profile along a cone)."""
    from scipy.spatial import cKDTree
    from .modeltools import _build
    from . import superpose as sp
    rr = [int(r) for r in residues]
    out = np.zeros((len(rr), len(mb.AMINO)))
    x = eng.x
    ar = np.asarray(eng.T.atom_res)
    tree = cKDTree(x)
    for i, r in enumerate(rr):
        at = eng.T.res_atoms[r]
        if not {"N", "CA", "C"} <= set(at):
            out[i] = np.nan
            continue
        frame = np.array([x[at["N"]], x[at["CA"]], x[at["C"]]], np.float64)
        for k, name in enumerate(mb.AMINO):
            if name == "ALA":
                continue
            if name == "GLY":
                P, _, _, _ = _side_template("ALA")
                R, t, _ = sp.kabsch(frame, P[[0, 1, -1]])
                cb = P[2] @ R.T + t
                out[i, k] = -float(np.clip(mb._density(eng, cb[None])[0] - SIDE_Z0, 0.0, 2.5))
                continue
            P, chis, mus, ns = _side_template(name)
            R, t, _ = sp.kabsch(frame, P[[0, 1, -1]])
            P0 = P[:-1] @ R.T + t
            cands = np.stack([_build(P0, chis, m)[3:] for m in mus]) if chis else P0[None, 3:]
            if not cands.shape[1]:
                continue
            z = mb._density(eng, cands)                                     # (K, S)
            dens = np.clip(z - SIDE_Z0, -1.5, 2.5).sum(1)
            near = tree.query_ball_point(cands.reshape(-1, 3), 2.9)
            cl = np.zeros(cands.shape[0] * cands.shape[1])
            for a, nb in enumerate(near):
                nb = [b for b in nb if ar[b] != r]
                if nb:
                    cl[a] = (np.clip(2.9 - np.linalg.norm(x[nb] - cands.reshape(-1, 3)[a], axis=1), 0, None) ** 2).sum()
            out[i, k] = float((dens - 4.0 * cl.reshape(cands.shape[:2]).sum(1)).max())
    return out


# ------------------------------------------------------------------------------------------------- threading
def thread(eng, residues, sequence: str, null: int = THREAD_NULL, top: int = 5) -> dict:
    """Where the fragment (residues, in chain order) sits in `sequence` (one-letter): every offset scored by the sum of
    side_fit's type scores along it, z of the best against the best offset of `null` shuffled sequences. {offsets: [{offset, start (1-based), score, segment}], best, z, margin (best - the best offset more than 2
    away), verdict, level}."""
    rr = np.asarray(list(residues), np.int64)
    S3 = _one_to_three(sequence)
    S1 = "".join(c for c in str(sequence).upper() if c.isalpha())
    L = len(rr)
    if L < 5:
        raise ValueError("threading needs at least 5 residues")
    if len(S3) < L:
        raise ValueError(f"the sequence ({len(S3)}) is shorter than the fragment ({L})")
    F = np.nan_to_num(side_fit(eng, rr), nan=0.0)                          # (L, 20)
    col = {n: k for k, n in enumerate(mb.AMINO)}

    def scores(names):
        ci = np.array([col.get(n, col["ALA"]) for n in names])
        M = F[:, ci]                                                          # (L, len S)
        K = len(names) - L + 1
        return np.array([M[np.arange(L), np.arange(L) + k].sum() / L for k in range(K)])

    sc = scores(S3)
    order = np.argsort(-sc)
    b = int(order[0])
    far = [k for k in order if abs(int(k) - b) > 2]
    margin = float(sc[b] - sc[far[0]]) if far else float("nan")
    g = np.random.default_rng(0)
    nul = np.array([scores(list(g.permutation(S3))).max() for _ in range(int(null))])
    z = float((sc[b] - nul.mean()) / (nul.std() or 1e-9))
    if z >= mb.REG_Z and margin >= mb.REG_MARGIN:
        level, verdict = "placed", f"residues {b + 1}-{b + L} of the sequence ({S1[b:b + L]}): z {z:.1f} against shuffled sequences"
    elif z >= mb.REG_Z_POSSIBLE:
        level, verdict = "possible", f"possibly residues {b + 1}-{b + L} ({S1[b:b + L]}), z {z:.1f}: look at the side chains before applying it"
    else:
        level, verdict = "none", f"not decided (z {z:.1f}): the side chains do not single out one place in the sequence"
    return dict(offsets=[dict(offset=int(k), start=int(k) + 1, score=round(float(sc[k]), 4), segment=S1[k:k + L]) for k in order[:top]],
                best=b, start=b + 1, z=round(z, 2), margin=None if not np.isfinite(margin) else round(margin, 4),
                verdict=verdict, level=level, residues=[int(r) for r in rr], n=L)


def apply_thread(eng, residues, sequence: str, offset: int, chain: str | None = None) -> dict:
    """The fragment's residues given the sequence's types from `offset` (0-based) and numbered as the sequence
    (offset + 1 ...), in `chain` when given: side chains from the library on the kept backbone (modelbuild.mutate), one
    splice (one edit); refine with rotamers after."""
    from . import modelval as mv
    from .modelzone import cat_models
    rr = [int(r) for r in residues]
    S3 = _one_to_three(sequence)
    offset = int(offset)
    if not 0 <= offset <= len(S3) - len(rr):
        raise ValueError(f"offset {offset}: the fragment of {len(rr)} does not fit the sequence of {len(S3)} there")
    if rr != list(range(rr[0], rr[0] + len(rr))):
        raise ValueError("the fragment's residues are one block of the model")
    names = np.asarray(eng.T.res_name).astype(str)
    a0 = int(mb._res_rows(eng, rr[0])[0])
    a1 = int(mb._res_rows(eng, rr[-1])[-1]) + 1
    old_chain = str(eng.model.chain[a0])
    ch = chain or old_chain
    mm = eng.edited_model(np.float64)
    others = np.setdiff1d(np.arange(len(mm)), np.arange(a0, a1))       # (the fragment's own numbers may be reused)
    used = {(str(c), str(n).strip()) for c, n in zip(np.asarray(mm.chain).astype(str)[others],
                                                      np.asarray(mm.resseq).astype(str)[others])}
    clash = sorted((n for c, n in ((ch, str(offset + i + 1)) for i in range(len(rr))) if (c, n) in used), key=int)
    if clash:
        raise ValueError(f"chain {ch} has residues {', '.join(clash[:5])} already: thread it into another chain"
                         + (f" ({len(clash)} numbers)" if len(clash) > 5 else ""))
    parts = []
    for i, r in enumerate(rr):
        to = S3[offset + i]
        part = mb.mutate(eng, r, to)["new"] if to != names[r] else mv.subset(eng.edited_model(np.float64), mb._res_rows(eng, r))
        from dataclasses import replace as _rp                  # (new arrays: the old ones are fixed-width strings)
        k = len(part.name)
        parts.append(_rp(part, chain=np.array([ch] * k), resseq=np.array([str(offset + i + 1)] * k)))
    new = cat_models(parts)
    if mm.ss:                                                # the disulfide records follow their residues
        from dataclasses import replace as _rp
        ren = {f"{old_chain}:{str(eng.model.resseq[eng.res_start[r]]).strip()}": f"{ch}:{offset + i + 1}" for i, r in enumerate(rr)}
        new = _rp(new, ss=[tuple(ren.get(k, k) for k in pair) for pair in mm.ss])
    return dict(a0=a0, n_old=a1 - a0, new=new, residue=rr[0], residues=rr,
                what=f"thread chain {old_chain}'s {len(rr)} residues as {ch} {offset + 1}-{offset + len(rr)} of the sequence")


# ------------------------------------------------------------------------------------------------- extend by sequence
EXT_MIN_Z, EXT_REL_Z = 0.5, 0.6   # extend: a new residue is kept while the map at its backbone (mean z at N, CA, C, O) is
                                  # >= max(EXT_MIN_Z, EXT_REL_Z x the anchor's)
SETTLE_S = 300.0


def chain_back(eng, r: int, side: int, n: int) -> list:
    """r and up to n residues before it along its chain (peptide-bonded, away from the free end on `side`)."""
    out = [int(r)]
    while len(out) <= n:
        q = out[-1]
        nb = q - side
        if not (0 <= nb < eng.nres) or not mb._bonded(eng, q, -side):
            break
        out.append(nb)
    return out


END_PHI_MIN = -125.0              # helix_prior: a C end's phi above this agrees with the helix before it. The end residue has
#                                  no psi, and settled at the end of a helix in its map its phi lies below the helix's:
#                                  -84 to -112 deg over the steps of extending an ideal helix (-58) in tests/test_modelbuild
#                                  (its carbonyl pulled into the next residue's density); at -100, the box of the residues
#                                  before it, the prior was lost at -103 / -109 and the next residue went left-handed.
#                                  scripts/rebuild_eval.py --tools extend, aldolase 5VY5 in EMD-8743 (6 stretches): one
#                                  helix 2 of 12 built (C-alpha rmsd 1.16 A) -> 12 of 12 (0.31 A), the other 5 identical.
END_BAND_GAP = 1.5                # ... but an end phi in (END_PHI_MIN, -100] is also where a helix turns into a strand
#                                  (phi -120): there the helix-prior pose is kept unless the best pose without a prior
#                                  fits the map (search density, mean z at the new atoms) by more than this. Measured: a
#                                  helix going on - the free pose better by 0.55-0.88 z on the noisy ideal-helix maps
#                                  (34 decisions, 16 + 16 seeds) and 0.35-0.92 on aldolase's helices - at a 0.5 z margin
#                                  those free poses won and 6-7 of 16 seeds failed (a residue one position off) and that
#                                  aldolase helix was built 2 of 12 again; a strand after the anchor (synthetic 3 A, phi -105 / -115 / -120, 6
#                                  noise seeds) the free pose better by 2.49-2.62 z, 0.35 A from the truth vs 2.66


def helix_prior(eng, r: int, side: int):
    """(phi, psi, sd) of a helix when the end residue r and the 2 bonded before it are one (the two before decide, the
    end's one known torsion must agree), else None: extend's Add residue then searches only near helical torsions
    (modelbuild.PRIOR_STRICT). A strand prior was worse on 3 of 8 strands / loops at 2.2-3.0 A: none."""
    from . import modelgeom as mg
    rr = chain_back(eng, r, side, 2)
    if len(rr) < 3:
        return None
    g = mg.geometry(eng.written_model(), clash="none")
    phi, psi = np.asarray(g["phi"], float), np.asarray(g["psi"], float)
    f, s = phi[rr[1:]], psi[rr[1:]]
    end = phi[r] if side > 0 else psi[r]                    # (a C end has no psi, an N end no phi)
    if not (np.isfinite(f).all() and np.isfinite(s).all() and np.isfinite(end)):
        return None
    if ((f > -100) & (f < -30) & (s > -80) & (s < -10)).all():
        if side > 0 and END_PHI_MIN < end <= -100:              # (helix or strand going on: the map decides)
            return (-62.0, -41.0, 10.0, END_BAND_GAP)
        ok = (-100 < end < -30) if side > 0 else (-80 < end < -10)
        return (-62.0, -41.0, 10.0) if ok else None
    return None


def backbone_z(eng, r: int) -> float:
    """The map (z) at residue r's N, CA, C, O, their mean."""
    at = eng.T.res_atoms[int(r)]
    pts = [eng.x[at[a]] for a in ("N", "CA", "C", "O") if a in at]
    return float(np.mean(mb._density(eng, np.stack(pts)))) if pts else float("nan")


def next_types(eng, r: int, side: int, sequence: str, n: int) -> list:
    """The types of the n residues after the chain end r (side +1: C end, -1: N end) by the sequence: the chain's
    residues aligned to it (superpose.pair_residues, end gaps free), the end's position there, the next ones on."""
    from . import superpose as sp
    from .modelgeom import ONE
    S3 = _one_to_three(sequence)
    S1 = "".join(c for c in str(sequence).upper() if c.isalpha())
    ch = str(np.asarray(eng.model.chain).astype(str)[eng.res_start[int(r)]])
    cr = list(_chain_residues(eng, ch))
    names = np.asarray(eng.T.res_name).astype(str)
    if int(r) not in cr:
        raise ValueError("the end residue is not an amino acid of its chain")
    seq = "".join(ONE.get(names[x], "X") for x in cr)
    pos = {i: j for i, j in sp.pair_residues(seq, S1)}
    k = cr.index(int(r))
    if k not in pos:
        raise ValueError("the chain end does not align to the sequence: give the residues to add instead")
    j = pos[k]
    out = S3[j + 1:j + 1 + n] if side > 0 else list(reversed(S3[max(0, j - n):j]))
    return out


def _settle(eng, timeout: float = SETTLE_S):
    import time
    t0 = time.time()
    while eng.live is not None and getattr(eng.live, "phase", "settled") not in ("settled", "failed") and time.time() - t0 < timeout:
        time.sleep(0.05)


EXT_SIDE = False                  # extend: add_terminal's pose search with the new residue's own side chain.
                                  # Off: on EMDB maps at 2.2 / 3.0 A it
                                  # stopped early on 3 of 12 stretches (a strand 2 of 6, a loop 1 of 5) and a 3.0 A loop
                                  # went 0.80 -> 1.22 A C-alpha rmsd; otherwise equal or 0.01-0.03 A better


EXT_LOOK = False                  # extend: add_terminal's one-residue look-ahead. Off: on EMDB maps at 2.2 /
                                  # 3.0 A it made two loops worse (C-alpha 0.74 -> 1.58, 0.80 -> 1.08 A) and stopped a
                                  # strand a residue early; a 2.2 A helix 0.73 -> 0.67 A


EXT_HB = False                    # extend: a helical end's new residue refined with its helix H-bond held (O(i-4) - N(i)
                                  # at 2.9 A, modelrestr.SS_*). Off: on EMDB maps at 2.2 / 3.0 A a 2.2 A helix stopped at 9
                                  # of 12 residues (C-alpha 0.75 -> 0.90 A), a 3.0 A helix 2.46 -> 2.55 A, the drifting 3.0 A
                                  # helix unchanged (5.93 A: the pose, not its H-bond), the rest identical


def _helix_hbond(eng, r: int, side: int) -> list | None:
    """[O key, N key] of the helix H-bond the residue after the end r will make (side +1: O(r-3) - N(new); -1:
    O(new) - N(r+3)), keyed by the number add_terminal gives it; None when the residues are not there."""
    from .modelrestr import atom_keys
    back = chain_back(eng, r, side, 3)
    if len(back) < 4:
        return None
    far = back[3]
    a0 = int(mb._res_rows(eng, r)[0])
    ch, num = str(eng.model.chain[a0]), str(eng.model.resseq[a0]).strip()
    try:
        nn = int(num) + side
    except ValueError:
        return None
    keys = atom_keys(eng.model)
    at = eng.T.res_atoms[far]
    if side > 0:
        return [str(keys[at["O"]]), f"{ch}:{nn}:N"] if "O" in at else None
    return [f"{ch}:{nn}:O", str(keys[at["N"]])] if "N" in at and str(eng.T.res_name[far]) != "PRO" else None


def extend_step(prj, j, eng, r: int, to: str, side: int = 0, floor: float | None = None, follow: bool = True,
                with_side: bool | None = None, look: bool | None = None, hbond: bool | None = None) -> dict:
    """One residue of extend: Add residue at the end r (the helix rule), mutated to `to` (3-letter), each refined to
    settled and accepted; then the map at its backbone against `floor` (None: the anchor's, max(EXT_MIN_Z, EXT_REL_Z x
    the median over r and up to 3 residues before it)) - under it, both edits are undone. {residue, type, z, floor,
    kept, stopped, trace, ...the last accept's numbers}."""
    from . import modelzone as mz
    r = int(r)
    side = int(side) or mb.terminus(eng, r)
    if side == 0:
        raise ValueError("the residue has neighbours on both sides: choose a chain end")
    if floor is None:
        za = float(np.nanmedian([backbone_z(eng, x) for x in chain_back(eng, r, side, 3)]))
        floor = max(EXT_MIN_Z, EXT_REL_Z * za) if np.isfinite(za) else EXT_MIN_Z
    prior = helix_prior(eng, r, side) if follow else None
    done, last = 0, {}
    ws = EXT_SIDE if with_side is None else bool(with_side)
    lk = EXT_LOOK if look is None else bool(look)
    hb = _helix_hbond(eng, r, side) if prior is not None and (EXT_HB if hbond is None else bool(hbond)) else None
    if hb:
        eng.restr.temp.append(hb)
    try:
        out = mz._handle(prj, j, eng, "add_residue", dict(residue=r, side=side, prior=prior, side_type=str(to).upper() if ws else None,
                                                          look=lk))
        _settle(eng)
        last = mz._handle(prj, j, eng, "accept", {})
        done += 1
        rn = int(out.get("residue", r + 1 if side > 0 else r))
        to = str(to).upper()
        if to != "ALA":
            try:
                mz._handle(prj, j, eng, "mutate", dict(residue=rn, to=to))
                _settle(eng)
                last = mz._handle(prj, j, eng, "accept", {})
                done += 1
            except ValueError as e:
                for _ in range(done):
                    last = mz._handle(prj, j, eng, "undo", {})
                out = dict(residue=r, type=to, z=None, floor=round(floor, 2), kept=False, stopped=f"mutate to {to}: {e}",
                           **eng.trace_out())
                if "autosaved" in last:
                    out["autosaved"] = last["autosaved"]
                return out
    finally:
        if hb and hb in eng.restr.temp:
            eng.restr.temp.remove(hb)
    z = backbone_z(eng, rn)
    kept = bool(z >= floor)
    res = dict(last, residue=rn if kept else r, type=to, z=round(z, 2), floor=round(floor, 2), kept=kept, prior=prior is not None,
               stopped=None if kept else f"the map at the new backbone is z {z:.2f} < {floor:.2f}")
    if not kept:
        for _ in range(done):
            undo = mz._handle(prj, j, eng, "undo", {})
            res.update({k: undo[k] for k in ("state", "edits", "autosaved") if k in undo})
    res.pop("trace", None)
    res.pop("trace_delta", None)                 # (the accept's: against the trace the page had before this step)
    res.update(eng.trace_out())
    res.update(eng.where())
    return res


# ------------------------------------------------------------------------------------------------------------ fill a gap
def _index_of(eng, chain: str, num: int) -> int | None:
    ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
    nums = np.asarray(eng.model.resseq).astype(str)[eng.res_start]
    hit = np.flatnonzero((ch == chain) & (np.char.strip(nums) == str(int(num))))
    return int(hit[0]) if len(hit) else None


def gap_ends(eng, r: int, side: int = 0) -> dict:
    """The chain break next to residue r: {chain, a (the residue before the gap: a free C end), b (after it: a free N
    end), na, nb (their numbers), m (residues missing by the numbering)}."""
    r = int(r)
    end = mb.terminus(eng, r)
    side = side or end
    ch = str(np.asarray(eng.model.chain).astype(str)[eng.res_start[r]])
    cr = list(_chain_residues(eng, ch))
    if r not in cr or not end or mb._bonded(eng, r, side):
        raise ValueError("choose a residue at a chain break (an end with the rest of its chain after a gap)")
    k = cr.index(r)
    a, b = (r, cr[k + 1] if k + 1 < len(cr) else None) if side > 0 else (cr[k - 1] if k > 0 else None, r)
    if a is None or b is None:
        raise ValueError("this end has no other piece of its chain beyond it: Extend grows it instead")
    na = mb._num_split(str(eng.model.resseq[eng.res_start[a]]).strip())[0]
    nb = mb._num_split(str(eng.model.resseq[eng.res_start[b]]).strip())[0]
    if nb - na - 1 < 1:
        raise ValueError(f"no residues missing between {ch} {na} and {ch} {nb} by the numbering")
    return dict(chain=ch, a=int(a), b=int(b), na=int(na), nb=int(nb), m=int(nb - na - 1))


def _c_n(eng, a: int) -> float:
    at, bt = eng.T.res_atoms[a], eng.T.res_atoms[a + 1] if a + 1 < eng.nres else {}
    return float(np.linalg.norm(eng.x[at["C"]] - eng.x[bt["N"]])) if "C" in at and "N" in bt else float("nan")


CLOSE_MAX = 8                     # fill_gap: gaps up to this many residues are rebuilt whole between their own anchors


def close_stretch(eng, lo: int, hi: int) -> dict:
    """A splice: residues lo .. hi rebuilt between the held anchors lo - 1 and hi + 1 - modelrebuild's candidates
    (Ramachandran starts, CCD closure onto the second anchor, map / clash / CaBLAM scoring) called directly, so the
    peptide links inside the stretch need not exist yet (two grown ends that met far apart), the best one with its side
    chains fitted. Applied as a splice, the topology then finds the links it closed."""
    from . import modelrebuild as rb
    from . import modelval as mv
    from dataclasses import replace as _rp
    lo, hi = int(lo), int(hi)
    if not (1 <= lo <= hi < eng.nres - 1) or hi - lo + 1 > rb.MAX_LEN:
        raise ValueError(f"a closure of 1-{rb.MAX_LEN} residues with an anchor on each side")
    for i in range(lo - 1, hi + 2):
        if not all(k in eng.T.res_atoms[i] for k in ("N", "CA", "C")):
            raise ValueError(f"residue {i}: backbone atoms missing")
    cand = rb.candidates(eng, lo, hi, eng.x)
    if not cand["x"]:
        raise ValueError("no closed candidate for the stretch")
    xs, fitted = rb._fit_side_chains(eng, np.asarray(cand["x"][0], eng.x.dtype), lo, hi)
    a0 = int(mb._res_rows(eng, lo)[0])
    a1 = int(mb._res_rows(eng, hi)[-1]) + 1
    m = eng.edited_model(np.float64)
    new = mv.subset(m, np.arange(a0, a1))
    new = _rp(new, xyz=np.asarray(xs[a0:a1], np.float64).copy())
    return dict(a0=a0, n_old=a1 - a0, new=new, residue=lo, residues=list(range(lo, hi + 1)), neighbours=[lo - 1, hi + 1],
                what=f"close {hi - lo + 1} residues between their anchors",
                search=dict(poses=int(cand["starts"]), closed=int(cand["closed"]), density=cand["map"][0], rama=cand["rama"][0],
                            clash=cand["clash"][0]))


def fill_gap(prj, j, eng, r: int, sequence: str = "", types: str = "", follow: bool = True) -> dict:
    """The chain break next to r filled: the missing residues' types (types, one-letter, N to C; else the sequence, the
    chain aligned to it), grown from both ends towards each other (extend_step: each end stops on the density, the
    other may go on), and when they meet the junction rebuilt (modelrebuild, CCD between held anchors: residues J-1 ..
    J+2 around the last N-side residue J) and accepted - else refined. A gap the ends do not close is reported, never
    forced. {gap, built_n, built_c, remaining, closed, c_n_a (the junction's C - N), per, trace}."""
    from . import modelzone as mz
    G = gap_ends(eng, r)
    ch, na, nb, m = G["chain"], G["na"], G["nb"], G["m"]
    if types:
        T = _one_to_three(types)
        if len(T) != m:
            raise ValueError(f"{len(T)} residue types for a gap of {m} ({ch} {na + 1}-{nb - 1})")
    else:
        T = next_types(eng, G["a"], +1, sequence, m)
        back = next_types(eng, G["b"], -1, sequence, m)[::-1]
        if len(T) != m or T != back:
            raise ValueError(f"the sequence does not fill {ch} {na + 1}-{nb - 1} from both ends alike (its numbering and "
                             "the model's differ there): give the residues to add instead")
    built_n = built_c = 0
    stop_n = stop_c = None
    floor_n = floor_c = None
    per = []
    turn = +1
    out = {}
    while built_n + built_c < m and not (stop_n and stop_c):
        if turn > 0 and stop_n:
            turn = -1
        if turn < 0 and stop_c:
            turn = +1
        if turn > 0:
            end = _index_of(eng, ch, na + built_n)
            out = extend_step(prj, j, eng, end, T[built_n], +1, floor_n, follow)
            floor_n = out["floor"]
            if out["kept"]:
                built_n += 1
            else:
                stop_n = out.get("stopped") or "stopped"
        else:
            end = _index_of(eng, ch, nb - built_c)
            out = extend_step(prj, j, eng, end, T[m - 1 - built_c], -1, floor_c, follow)
            floor_c = out["floor"]
            if out["kept"]:
                built_c += 1
            else:
                stop_c = out.get("stopped") or "stopped"
        per.append(dict(end="N" if turn > 0 else "C", type=out.get("type"), z=out.get("z"), kept=out.get("kept")))
        turn = -turn
    remaining = m - built_n - built_c
    closed, cn, how = False, None, None
    if remaining == 0:
        if m <= CLOSE_MAX:                       # the whole gap rebuilt between its own anchors (the grown residues: its
            first, last = na + 1, nb - 1         # types and a start)
        else:                                    # the CLOSE_MAX around where the two ends met
            mid = na + built_n
            first = max(na + 1, mid - CLOSE_MAX // 2 + 1)
            last = min(nb - 1, first + CLOSE_MAX - 1)
        lo, hi = _index_of(eng, ch, first), _index_of(eng, ch, last)
        try:
            mz._handle(prj, j, eng, "close_stretch", dict(residues=[lo, hi]))
            how = "close"
        except ValueError:
            J = _index_of(eng, ch, na + built_n)
            mz._handle(prj, j, eng, "refine", dict(residues=list(range(J - 2, J + 4)), diameter_a=8.0))
            how = "refine"
        _settle(eng)
        out = mz._handle(prj, j, eng, "accept", {})
        rr = [_index_of(eng, ch, n_) for n_ in range(na, nb)]
        gaps = [_c_n(eng, x) for x in rr if x is not None]
        cn = max(gaps) if gaps else float("nan")
        closed = bool(np.isfinite(cn) and cn < 1.6)
    result = dict(gap=dict(chain=ch, first=na + 1, last=nb - 1, m=m), built_n=built_n, built_c=built_c, remaining=remaining,
                  closed=closed, c_n_a=None if cn is None or not np.isfinite(cn) else round(cn, 2), closure=how,
                  stopped=dict(n=stop_n, c=stop_c), per=per, **eng.trace_out(), **eng.where())
    if "autosaved" in out:
        result["autosaved"] = out["autosaved"]     # Download links need the revision from the final accept or undo.
    return result


# ------------------------------------------------------------------------------------------------- a reference model, superposed
def reference_ghost(eng, ref, chain: str | None = None, ref_chain: str | None = None) -> dict:
    """A reference model superposed on the edited one for viewing: by sequence (superpose.py: pdb_align's
    pairing and iterative Kabsch) - the given chains, else each reference chain paired with the model chain whose
    sequence it matches best, all pairs in one fit. {xyz (voxels, heavy atoms), pairs (bonds by distance, flat), rmsd,
    n, n_pairs, chains: [(reference chain, model chain, identity)]}."""
    from scipy.spatial import cKDTree
    from . import superpose as sp
    from .restraints import COV
    m = eng.written_model()
    el_r = np.char.upper(np.char.strip(np.asarray(ref.element).astype(str)))
    keep = np.flatnonzero(~np.isin(el_r, ["H", "D"]))
    rch = np.asarray(ref.chain).astype(str)
    mch = np.asarray(m.chain).astype(str)
    if chain or ref_chain:
        pairs_c = [(ref_chain or chain, chain or ref_chain)]
    else:
        seqs_m = {c: sp.residues(m, sp.rows_of(m, c))[1] for c in dict.fromkeys(mch.tolist())}
        pairs_c = []
        for c in dict.fromkeys(rch.tolist()):
            s_r = sp.residues(ref, sp.rows_of(ref, c))[1]
            if len(s_r) < 3:
                continue
            best = max(((sum(1 for i, j in sp.pair_residues(s_r, s_m) if s_r[i] == s_m[j]), cm) for cm, s_m in seqs_m.items()
                        if len(s_m) >= 3), default=(0, None))
            if best[1] is not None and best[0] >= 3:
                pairs_c.append((c, best[1]))
    P, Q, info = [], [], []
    for c_r, c_m in pairs_c:
        kr, sr, Xr = sp.residues(ref, sp.rows_of(ref, c_r))
        km, sm, Xm = sp.residues(m, sp.rows_of(m, c_m))
        pr = sp.pair_residues(sm, sr)
        if len(pr) < 3:
            continue
        P += [Xm[i] for i, _ in pr]
        Q += [Xr[j] for _, j in pr]
        info.append(dict(reference=c_r, model=c_m, pairs=len(pr), identity=round(sum(sm[i] == sr[j] for i, j in pr) / len(pr), 3)))
    if len(P) < 3:
        raise ValueError("no chain of the reference matches the model's by sequence")
    R, t, rmsd, mask = sp.iterative_kabsch(np.asarray(P), np.asarray(Q))
    X = np.asarray(ref.xyz, np.float64)[keep] @ R.T + t
    rad = np.array([COV.get(e, 0.77) for e in el_r[keep]])
    bonds = []
    for i, j in cKDTree(X).query_pairs(2.0):
        if np.linalg.norm(X[i] - X[j]) < rad[i] + rad[j] + 0.45:
            bonds += [int(i), int(j)]
    vox = (X - np.asarray(eng.origin)) / eng.apix
    return dict(xyz=np.round(vox, 3).reshape(-1).tolist(), pairs=bonds, rmsd=round(float(rmsd), 2), n=int(mask.sum()),
                n_pairs=len(P), chains=info, atoms=int(len(keep)))
