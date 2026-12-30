# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""restraints.build for an edited model from the topology of the model before the edit: only the residues whose atoms
changed, and those that share a term with them, are built again (on a small sub-model around them); every other term
is the old topology's, renumbered. The result equals restraints.build(model) term for term, in build's order
(tests/test_restraints_update.py) - the editor's Mutate / Add / Delete and their Undo / Redo rebuilt a 148k-atom
ribosome's restraints in 1.8 s each on 4 CPU threads, the zone's in ~0.1 s.

How. The atoms of the two models are matched by their identity (chain, number, residue and atom name, element): one
spliced range [p, e0) -> [p, e1) and atoms outside it that moved (coordinates are inputs of build: links, cis
peptides, puckers, a self-restrained ligand's own geometry). Their residues are the core C; C' = C, its sequence
neighbours and the residues within REACH_A of its atoms (old or new places), and the disulfide / user-link partners of
C (everything that can share a term with an atom of C or whose terms depend on C's atoms: peptide, nucleic, covalent
and glycosidic links all form within a few A). The sub-model S = C', its sequence neighbours (two each side) and the
residues within REACH_A of C' and their partners, so that every term touching C' is complete in a build of S. The
new topology takes, from the build of S, the terms touching an atom of C' (bonds, angles, torsions), the terms made
for a residue of C' (its own terms, the links to its next residue, its glycosidic link, its rotamer and C-beta rows,
its hydrogens and its Ramachandran entry), and the rest from the old topology. Before that, S's counterpart in the old
model is built too and its terms for the old C' are checked against the old topology's: any difference (a case the
reach above does not cover) builds the whole model instead, so the result is build's either way. Not attempted (the
whole build): models with hydrogens, options other than build's defaults, a topology changed after build (a forced
cis / trans target), the distance rule for disulfides (mode "list" only), more than MAX_SHARE of the model changed."""
from __future__ import annotations

import numpy as np

REACH_A = 4.5               # a residue this close (any two atoms) to a changed one can share a term with it (links form
#                             within 2.4 A - glycosidic, covalent - or 4 A - peptide / nucleic; KEEP_LINK_A only along
#                             the chain, which the sequence neighbours cover)
SEQ = 1                     # C': sequence neighbours of a changed residue
SEQ_S = 2                   # S: sequence neighbours of C' (a residue's phi / psi / omega and its link's class need them)
MAX_SHARE = 0.25            # above this share of the residues changed, the whole build (it is then as fast)

_FIELDS = ("chain", "resseq", "resname", "name", "element")


def _ident(m, n=None):
    return [np.asarray(getattr(m, f)).astype(str) for f in _FIELDS]


def _first_diff(a: list, b: list, L: int, rev: bool = False) -> int:
    """Length of the common prefix (rev: suffix) of two models' atom identities, at most L."""
    if L <= 0:
        return 0
    neq = np.zeros(L, bool)
    for x, y in zip(a, b):
        if rev:
            neq |= x[len(x) - L:][::-1] != y[len(y) - L:][::-1]
        else:
            neq |= x[:L] != y[:L]
    k = np.flatnonzero(neq)
    return int(k[0]) if len(k) else L


def _near(x: np.ndarray, pts: np.ndarray, r: float) -> np.ndarray:
    """Atoms of x within r of any of pts (a box first, then the distances)."""
    if not len(pts) or not len(x):
        return np.zeros(0, np.int64)
    lo, hi = pts.min(0) - r, pts.max(0) + r
    cand = np.flatnonzero(np.all((x >= lo) & (x <= hi), axis=1))
    if not len(cand):
        return cand
    from scipy.spatial import cKDTree
    t = cKDTree(pts)
    d, _ = t.query(x[cand], k=1, distance_upper_bound=r)
    return cand[np.isfinite(d)]


class _Fallback(Exception):
    pass


def _keep_matters(m, r, i: int) -> bool:
    """Residue i's peptide link to the next one is one build makes only when kept (keep_links): C - N 4 - 8 A (below 4 A
    it is made anyway, beyond KEEP_LINK_A never); True when that cannot be ruled out."""
    from . import restraints as rs
    if i + 1 >= len(r["start"]):
        return False
    nm = np.asarray(m.name).astype(str)
    a, b = np.arange(r["start"][i], r["end"][i]), np.arange(r["start"][i + 1], r["end"][i + 1])
    c, n = a[nm[a] == "C"], b[nm[b] == "N"]
    if not len(c) or not len(n):
        return False
    d = float(np.linalg.norm(np.asarray(m.xyz, np.float64)[c[0]] - np.asarray(m.xyz, np.float64)[n[0]]))
    return 3.99 <= d <= rs.KEEP_LINK_A + 0.01


def _library_locked(fn):
    """fn under restraints._LOCK: an update reads the library's rows at one sigma factor (restraints.using_sigma_scale)."""
    import functools

    @functools.wraps(fn)
    def run(*a, **kw):
        from . import restraints as rs
        with rs._LOCK:
            return fn(*a, **kw)
    return run


@_library_locked
def update(T0, model, keep_links=(), disulfides: str = "auto", log=None, check: bool = True):
    """restraints.build(model, keep_links=..., disulfides=...) made from T0 (the topology of the model before an edit);
    the whole build where update does not apply (module docstring). check: build the old side of the sub-model too and
    compare (off only in tests that compare with build)."""
    from . import restraints as rs
    try:
        return _update(T0, model, set(keep_links or ()), disulfides, check)
    except _Fallback as e:
        if log is not None:
            log(f"[restraints] whole build: {e}")
    except Exception as e:                           # noqa: BLE001 - a case the update did not foresee: the whole
        if log is not None:                          # build is right whatever it was (an edit never fails here)
            log(f"[restraints] whole build after an error in the update: {type(e).__name__}: {e}")
    return rs.build(model, keep_links=keep_links, disulfides=disulfides, log=log)


def _update(T0, m, keep_links: set, disulfides: str, check: bool):
    from . import modelgeom as mg
    from . import restraints as rs
    from . import modelval as mv
    a0 = getattr(T0, "build_args", None)
    if a0 is None or T0.res_info is None or getattr(T0, "forced", False):
        raise _Fallback("the topology was not made by this build, or changed after it")
    if a0["cis_limit_deg"] != 60.0 or a0["no_library"] or disulfides != "list":
        raise _Fallback("options other than the editor's")
    ss_old = [list(q) for q in T0.ss]                # (the pairs bonded: a topology built by the distance rule has its
    #                                                  terms as one built from its own list)
    if np.isin(np.asarray(m.element).astype(str), ("H", "D")).any() or len(T0.keep) != len(T0.model):
        raise _Fallback("hydrogens in the model")
    if not rs.CHI_LIB_TORSIONS:
        raise _Fallback("chi torsions filtered")
    m0 = T0.model
    n0, n1 = len(m0), len(m)
    id0 = _ident(m0)
    id1 = _ident(m)
    L = min(n0, n1)
    p = _first_diff(id0, id1, L)
    s = _first_diff(id0, id1, L - p, rev=True)
    e0, e1 = n0 - s, n1 - s
    delta = e1 - e0
    x0 = np.asarray(m0.xyz, np.float64)
    x1 = np.asarray(m.xyz, np.float64)
    moved1 = np.flatnonzero(np.any(x0[:p] != x1[:p], axis=1))
    if s:
        moved1 = np.concatenate([moved1, e1 + np.flatnonzero(np.any(x0[e0:] != x1[e1:], axis=1))])
    # residues
    r0 = T0.res_info
    r1 = mg.residues(m)
    ar0, ar1 = np.asarray(r0["atom_res"]), np.asarray(r1["atom_res"])
    R0, R1 = len(r0["start"]), len(r1["start"])

    def amap(i):                                    # old atom -> new atom (outside the splice)
        i = np.asarray(i, np.int64)
        return np.where(i >= e0, i + delta, i)

    core0 = np.zeros(R0, bool)
    core1 = np.zeros(R1, bool)
    core0[ar0[p:e0]] = True
    core1[ar1[p:e1]] = True
    if e0 > p or e1 > p:                             # (a splice: the residues either side of it in both models too - a
        for a in (p - 1, e0):                        # deletion has no new atoms to mark)
            if 0 <= a < n0:
                core0[ar0[a]] = True
        for a in (p - 1, e1):
            if 0 <= a < n1:
                core1[ar1[a]] = True
    if len(moved1):
        core1[ar1[moved1]] = True
        core0[ar0[np.where(moved1 >= e1, moved1 - delta, moved1)]] = True
    # an old residue outside the core maps to the new residue of its atoms, which must be one residue of the same atoms
    st0, en0 = np.asarray(r0["start"]), np.asarray(r0["end"])
    st1, en1 = np.asarray(r1["start"]), np.asarray(r1["end"])
    for _ in range(3):
        nc = np.flatnonzero(~core0)
        rn = ar1[amap(st0[nc])]
        bad = (st1[rn] != amap(st0[nc])) | (en1[rn] != amap(en0[nc] - 1) + 1) | core1[rn]
        if not bad.any():
            break
        core0[nc[bad]] = True
        core1[rn[bad]] = True
    else:
        raise _Fallback("residues could not be matched")
    nc = np.flatnonzero(~core0)
    map_r = np.full(R0, -1, np.int64)               # old residue -> new (outside the core)
    map_r[nc] = ar1[amap(st0[nc])]
    if np.count_nonzero(map_r[nc] >= 0) != np.count_nonzero(~core1):
        raise _Fallback("residue counts do not match")
    inv_r = np.full(R1, -1, np.int64)
    inv_r[map_r[nc]] = nc
    # what the build was asked for: changed link keeps, disulfides and user links put their residues in the core
    k1 = {f"{c}:{q}": i for i, (c, q) in enumerate(zip(r1["chain"], r1["num"]))}
    k0 = {f"{c}:{q}": i for i, (c, q) in enumerate(zip(r0["chain"], r0["num"]))}
    for key in set(keep_links) ^ set(a0["keep_links"]):   # (a kept link changes build's only at 4 - 8 A: the editor
        if key in k1 and _keep_matters(m, r1, k1[key]):    # passes every peptide link of its model each time)
            core1[k1[key]] = True
        if key in k0 and _keep_matters(m0, r0, k0[key]):
            core0[k0[key]] = True
    from . import disulfide as ds
    ss1 = set(ds.pairs_of(m.ss))
    ss0 = set(ds.pairs_of(ss_old))
    lk1 = [list(q) for q in (getattr(m, "links", None) or [])]
    lk0 = [list(q) for q in (a0["links"] or [])]
    if (getattr(m, "links", None) is None) != (a0["links"] is None):
        lk_changed = lk0 + lk1
    else:
        lk_changed = [q for q in lk0 if q not in lk1] + [q for q in lk1 if q not in lk0]
    for a, b in ss1 ^ ss0:
        for key in (a, b):
            if key in k1:
                core1[k1[key]] = True
            if key in k0:
                core0[k0[key]] = True
    for q in lk_changed:
        for key in q[:2]:
            rk = ":".join(str(key).split(":")[:2])
            if rk in k1:
                core1[k1[rk]] = True
            if rk in k0:
                core0[k0[rk]] = True
    # the two cores as one set of new residues (an old core residue outside the splice has its new counterpart)
    both = core1.copy()
    oc = np.flatnonzero(core0 & (map_r >= 0))
    both[map_r[oc]] = True
    if both.sum() > MAX_SHARE * max(R1, 1):
        raise _Fallback(f"{int(both.sum())} of {R1} residues changed")
    if not both.any():                               # nothing changed: the same topology (a copy of its arrays)
        import copy
        T = copy.deepcopy(T0)
        T.model = mv.subset(m, np.arange(n1))
        T.build_args = _args(keep_links, disulfides, m)
        return T
    chain1 = np.asarray(r1["chain"]).astype(str)

    def partners(resmask, ss_pairs, links):
        out = np.zeros(R1, bool)
        keys = {k for k, i in k1.items() if resmask[i]}
        for a, b in ss_pairs:
            if a in keys and b in k1:
                out[k1[b]] = True
            if b in keys and a in k1:
                out[k1[a]] = True
        for q in links:
            ra, rb = (":".join(str(v).split(":")[:2]) for v in q[:2])
            if ra in keys and rb in k1:
                out[k1[rb]] = True
            if rb in keys and ra in k1:
                out[k1[ra]] = True
        return out

    def grow(mask, seq, with_old):
        out = mask.copy()
        idx = np.flatnonzero(mask)
        for d in range(1, seq + 1):
            for j in (idx - d, idx + d):
                j = j[(j >= 0) & (j < R1)]
                out[j] = True
        atoms = np.flatnonzero(mask[ar1])
        out[ar1[_near(x1, x1[atoms], REACH_A)]] = True
        if with_old:                                 # (the core's old places: a residue it left can lose a link)
            o = np.flatnonzero(core0[ar0])
            hit = _near(x0, x0[o], REACH_A)
            hr = ar0[hit]
            ok = map_r[hr] >= 0
            out[map_r[hr[ok]]] = True
        out |= partners(mask, ss1 | ss0, lk1 + lk0)
        return out

    cp1 = grow(both, SEQ, True)                      # C'
    S1 = grow(cp1, SEQ_S, False)                     # S
    S1 |= cp1
    # chains: a residue and its sequence neighbour on another chain is no neighbour - harmless (more residues)
    del chain1
    cp0 = np.zeros(R0, bool)                         # C' and S in the old model
    cp0[core0] = True
    cp0[inv_r[cp1 & (inv_r >= 0)]] = True
    S0 = np.zeros(R0, bool)
    S0[core0] = True
    S0[inv_r[S1 & (inv_r >= 0)]] = True
    if np.count_nonzero(cp1 & ~core1 & (inv_r < 0)) or np.count_nonzero(S1 & ~core1 & (inv_r < 0)):
        raise _Fallback("C' outside the matched residues")
    T1s, g1, gr1 = _sub_build(m, r1, S1, keep_links, disulfides)
    T0s = None
    if check:
        m0s = mv.subset(m0, np.arange(n0))
        m0s.ss, m0s.links = ss_old, a0["links"]
        T0s, g0, gr0 = _sub_build(m0s, r0, S0, a0["keep_links"], disulfides)
        _verify(T0, T0s, g0, gr0, cp0)
    return _merge(T0, T1s, g1, gr1, m, r1, cp1, cp0, map_r, amap, n1, keep_links, disulfides, T0s)


def _args(keep_links, disulfides, m):
    return dict(cis_limit_deg=60.0, no_library=(), keep_links=set(keep_links), disulfides=disulfides,
                ss=None if m.ss is None else [list(p) for p in m.ss],
                links=None if getattr(m, "links", None) is None else [list(q) for q in m.links])


def _sub_build(m, r, S: np.ndarray, keep_links, disulfides):
    """build of the residues S of m: (topology, its atoms' indices in m, its residues' indices in m)."""
    from . import modelval as mv
    from . import restraints as rs
    res = np.flatnonzero(S)
    st, en = np.asarray(r["start"])[res], np.asarray(r["end"])[res]
    atoms = np.concatenate([np.arange(a, b) for a, b in zip(st, en)]) if len(res) else np.zeros(0, np.int64)
    sm = mv.subset(m, atoms)
    T = rs.build(sm, keep_links=keep_links, disulfides=disulfides)
    if len(T.res_name) != len(res):
        raise _Fallback("the sub-model's residues differ")
    return T, atoms.astype(np.int64), res.astype(np.int64)


# ------------------------------------------------------------------------------------------- the families of terms
def _rows_touching(rows: np.ndarray, atom_mask: np.ndarray) -> np.ndarray:
    if not len(rows):
        return np.zeros(0, bool)
    return atom_mask[rows].any(axis=1)


def _families(T):
    """(name, rows, values) of the atom-keyed families, sorted as build sorts them."""
    return (("bonds", T.bonds, (T.bond_v,)), ("angles", T.angles, (T.ang_v,)), ("tors", T.tors, (T.tor_v,)))


def _verify(T0, T0s, g0, gr0, cp0):
    """The old topology's terms for C' (old numbering) equal those of the build of S in the old model."""
    am0 = cp0[T0.atom_res]
    ams = cp0[gr0][T0s.atom_res]
    for (nm, A, vals), (_, B, svals) in zip(_families(T0), _families(T0s)):
        ka = _rows_touching(A, am0)
        kb = _rows_touching(B, ams)
        ra, rb = A[ka], g0[B[kb]]
        if ra.shape != rb.shape or not np.array_equal(ra, rb[np.lexsort(rb.T[::-1])] if len(rb) else rb):
            raise _Fallback(f"{nm} near the edit differ from the old topology's")
        for va, vb in zip(vals, svals):
            vb = vb[kb][np.lexsort(rb.T[::-1])] if len(rb) else vb[kb]
            if not np.array_equal(va[ka], vb):
                raise _Fallback(f"{nm} values near the edit differ")
    for nm, (ra, va, oa), (rb, vb, ob) in (("chir", _tagged_chir(T0), _tagged_chir(T0s)),):
        ka = cp0[np.maximum(oa, 0)] & (oa >= 0)
        kb = cp0[gr0[np.maximum(ob, 0)]] & (ob >= 0)
        if not (np.array_equal(ra[ka], g0[rb[kb]]) and all(np.array_equal(x[ka], y[kb]) for x, y in zip(va, vb))):
            raise _Fallback("chiral volumes near the edit differ")


def _tagged_chir(T):
    """(rows, (chir_v, chir_abs, phase), owner residue) per chir row."""
    tag = T.chir_tag
    return T.chir, (T.chir_v, T.chir_abs, tag[:, 0]), _owner(T, tag)


def _owner(T, tag):
    """The residue a tagged term belongs to (its tag's)."""
    return np.asarray(tag[:, 1], np.int64) if len(tag) else np.zeros(0, np.int64)


def _merge(T0, Ts, g1, gr1, m, r1, cp1, cp0, map_r, amap, n1, keep_links, disulfides, T0s):
    from . import modelval as mv
    from . import restraints as rs
    from . import disulfide as ds
    T = rs.Topology(model=mv.subset(m, np.arange(n1)), keep=np.arange(n1), n=n1)
    x = np.asarray(T.model.xyz, float)
    T.x0 = x.astype(np.float32)
    T.el = T.model.element.astype(str)
    T.atom_res = np.asarray(r1["atom_res"]).copy()
    T.res_info = r1
    R1 = len(r1["start"])
    R0 = len(T0.res_name)
    am1 = cp1[T.atom_res]                            # atoms of C' (new numbering)
    am0 = cp0[T0.atom_res]
    ams = cp1[gr1][Ts.atom_res]                      # the sub-build's atoms in C'
    keep_old_res = ~cp0                              # old residues whose own terms stay
    # per residue
    src = np.full(R1, -1, np.int64)                  # new residue -> old residue (kept) ; sub residue via sub_of
    kept_r = np.flatnonzero(keep_old_res)
    src[map_r[kept_r]] = kept_r
    sub_of = np.full(R1, -1, np.int64)
    sub_of[gr1] = np.arange(len(gr1))
    if np.any((src < 0) & ~cp1):
        raise _Fallback("a residue has no source")
    T.res_name = [str(T0.res_name[src[i]]) if src[i] >= 0 else str(Ts.res_name[sub_of[i]]) for i in range(R1)]
    T.res_kind = [str(T0.res_kind[src[i]]) if src[i] >= 0 else str(Ts.res_kind[sub_of[i]]) for i in range(R1)]
    st1 = np.asarray(r1["start"])
    st0 = np.asarray(T0.res_info["start"])
    res_atoms = []
    for i in range(R1):
        if src[i] >= 0:
            d = int(st1[i] - st0[src[i]])
            ra = T0.res_atoms[src[i]]
            res_atoms.append(ra if d == 0 else {k: v + d for k, v in ra.items()})
        else:
            res_atoms.append({k: int(g1[v]) for k, v in Ts.res_atoms[sub_of[i]].items()})
    T.res_atoms = res_atoms
    T.protein = np.asarray([k == "protein" for k in T.res_kind], bool)
    # per atom: names
    names = np.empty(n1, dtype=object)
    old_atoms = np.flatnonzero(~am0)
    names[amap(old_atoms)] = np.asarray(T0.names, dtype=object)[old_atoms]
    sa = np.flatnonzero(ams)
    names[g1[sa]] = np.asarray(Ts.names, dtype=object)[sa]
    T.names = np.array(names.tolist()) if n1 else np.asarray(T0.names)[:0]     # (dtype as build's: the longest name)
    if np.any(~(am1 | np.isin(np.arange(n1), amap(old_atoms)))):
        raise _Fallback("an atom has no source")
    # bonds, angles, torsions: by the atoms they touch
    for (nm, A, vals), (_, B, svals) in zip(_families(T0), _families(Ts)):
        ka = ~_rows_touching(A, am0)
        kb = _rows_touching(B, ams)
        rows = np.concatenate([amap(A[ka]), g1[B[kb]]]) if len(A) or len(B) else A
        w = A.shape[1] if A.ndim == 2 else B.shape[1]
        rows = rows.reshape(-1, w)
        o = np.lexsort(rows.T[::-1]) if len(rows) else np.zeros(0, np.int64)
        v = [np.concatenate([va[ka], vb[kb]])[o] for va, vb in zip(vals, svals)]
        rows = rows[o]
        if nm == "bonds":
            T.bonds, T.bond_v = rows, v[0].reshape(-1, 2)
        elif nm == "angles":
            T.angles, T.ang_v = rows, v[0].reshape(-1, 2)
        else:
            T.tors, T.tor_v = rows, v[0].reshape(-1, 3)
    if len(T.bonds) > 1 and np.any(np.all(T.bonds[1:] == T.bonds[:-1], axis=1)):
        raise _Fallback("a bond from both sides")
    # chiral centres and planes: by the residue whose build step made them, in build's order
    def tagged(rows_a, vals_a, tag_a, rows_b, vals_b, tag_b):
        """Terms owned by the residue of their tag (an old one kept, a sub-build's of C'), in build's order: phase,
        residue, the tag's other columns, then their place in their own topology (one source per step)."""
        if (len(tag_a) and np.any(tag_a[:, 1] < 0)) or (len(tag_b) and np.any(tag_b[:, 1] < 0)):
            raise _Fallback("an untagged term")
        ka = ~cp0[tag_a[:, 1]] if len(tag_a) else np.zeros(0, bool)
        kb = cp1[gr1[tag_b[:, 1]]] if len(tag_b) else np.zeros(0, bool)
        wt = tag_a.shape[1] if len(tag_a) else tag_b.shape[1]
        ta = tag_a[ka].copy().reshape(-1, wt)
        tb = tag_b[kb].copy().reshape(-1, wt)
        ta[:, 1] = map_r[ta[:, 1]]
        tb[:, 1] = gr1[tb[:, 1]]
        if np.any(ta[:, 1] < 0):
            raise _Fallback("a kept term of an unmatched residue")
        tg = np.concatenate([ta, tb]).astype(np.int64).reshape(-1, wt)
        pos = np.concatenate([np.flatnonzero(ka), np.flatnonzero(kb)])
        keys = (pos,) + tuple(tg[:, c] for c in range(wt - 1, -1, -1))
        o = np.lexsort(keys) if len(tg) else np.zeros(0, np.int64)
        w = next((q.shape[1] for q in (rows_a, rows_b) if q.ndim == 2 and q.shape[1]), 0)   # (both empty: a model
        if not w:                                #   without chiral centres - C-alpha only - has (0, 4) arrays)
            raise _Fallback("terms of no width")
        rows = np.concatenate([amap(rows_a[ka]).reshape(-1, w), g1[rows_b[kb]].reshape(-1, w)])[o]
        vals = [np.concatenate([va[ka], vb[kb]])[o] for va, vb in zip(vals_a, vals_b)]
        return rows, vals, tg[o]
    T.chir, (T.chir_v, T.chir_abs), T.chir_tag = tagged(T0.chir, (T0.chir_v, T0.chir_abs), T0.chir_tag,
                                                        Ts.chir, (Ts.chir_v, Ts.chir_abs), Ts.chir_tag)
    T.chir = T.chir.astype(int).reshape(-1, 4)
    T.planes, T.plane_s, T.plane_tag = {}, {}, {}
    for k in set(T0.planes) | set(Ts.planes):
        z, zt = np.zeros((0, k), int), np.zeros((0, 3), np.int64)
        rows, (sv,), tg = tagged(T0.planes.get(k, z), (T0.plane_s.get(k, np.zeros(0)),), T0.plane_tag.get(k, zt),
                                 Ts.planes.get(k, z), (Ts.plane_s.get(k, np.zeros(0)),), Ts.plane_tag.get(k, zt))
        if len(rows):
            T.planes[k], T.plane_s[k], T.plane_tag[k] = rows.astype(int), sv.astype(float), tg
    order = sorted(T.planes, key=lambda k: tuple(T.plane_tag[k][0]))     # (build: sizes in the order first made)
    T.planes = {k: T.planes[k] for k in order}
    T.plane_s = {k: T.plane_s[k] for k in order}
    T.plane_tag = {k: T.plane_tag[k] for k in order}
    # Ramachandran entries, peptide links, C-beta and C-alpha rows, rotamers, tethers: by residue
    def by_res(res_a, res_b, *pairs):
        ka = ~cp0[res_a]
        kb = cp1[gr1[res_b]]
        rr = np.concatenate([map_r[res_a[ka]], gr1[res_b[kb]]])
        o = np.argsort(rr, kind="stable")
        return rr[o], [np.concatenate([a[ka], b[kb]])[o] if not callable(f) else f(a[ka], b[kb])[o] for a, b, f in pairs]
    ph_res0, ph_res1 = np.asarray(T0.rama_res, np.int64), np.asarray(Ts.rama_res, np.int64)
    rr, (phi, psi, cls) = by_res(ph_res0, ph_res1,
                                 (T0.phi, Ts.phi, lambda a, b: np.concatenate([amap(a), g1[b]]).reshape(-1, 4)),
                                 (T0.psi, Ts.psi, lambda a, b: np.concatenate([amap(a), g1[b]]).reshape(-1, 4)),
                                 (np.asarray(T0.rama_cls, object), np.asarray(Ts.rama_cls, object), None))
    T.phi, T.psi, T.rama_res, T.rama_cls = phi.astype(int), psi.astype(int), rr.astype(int), [str(c) for c in cls]
    om_res0 = T0.atom_res[T0.omega[:, 1]] if len(T0.omega) else np.zeros(0, np.int64)
    om_res1 = Ts.atom_res[Ts.omega[:, 1]] if len(Ts.omega) else np.zeros(0, np.int64)
    _, (om, omc) = by_res(om_res0, om_res1,
                          (T0.omega, Ts.omega, lambda a, b: np.concatenate([amap(a), g1[b]]).reshape(-1, 4)),
                          (T0.omega_cis, Ts.omega_cis, None))
    T.omega, T.omega_cis = om.astype(int).reshape(-1, 4), omc.astype(bool)
    cb0 = T0.atom_res[T0.cbeta[:, 0]] if len(T0.cbeta) else np.zeros(0, np.int64)
    cb1 = Ts.atom_res[Ts.cbeta[:, 0]] if len(Ts.cbeta) else np.zeros(0, np.int64)
    _, (cb,) = by_res(cb0, cb1, (T0.cbeta, Ts.cbeta, lambda a, b: np.concatenate([amap(a), g1[b]]).reshape(-1, 4)))
    T.cbeta = cb.astype(int).reshape(-1, 4)
    _, (ca,) = by_res(T0.atom_res[T0.ca], Ts.atom_res[Ts.ca], (T0.ca, Ts.ca, lambda a, b: np.concatenate([amap(a), g1[b]])))
    T.ca = ca.astype(int)
    _, (te,) = by_res(T0.atom_res[T0.tether], Ts.atom_res[Ts.tether],
                      (T0.tether, Ts.tether, lambda a, b: np.concatenate([amap(a), g1[b]])))
    T.tether = te.astype(int)
    chi = {}
    first = {}
    for k in set(T0.chi) | set(Ts.chi):
        shape = (T0.chi[k] if k in T0.chi else Ts.chi[k])[1].shape[1:]
        ra, A = T0.chi.get(k, (np.zeros(0, np.int64), np.zeros((0,) + shape, np.int64)))
        rb, B = Ts.chi.get(k, (np.zeros(0, np.int64), np.zeros((0,) + shape, np.int64)))
        rr, (rows,) = by_res(np.asarray(ra, np.int64), np.asarray(rb, np.int64),
                             (A, B, lambda a, b: np.concatenate([amap(a), g1[b]])))
        if len(rr):
            chi[k] = (rr.astype(int), rows.astype(int))
            first[k] = int(rr[0])
    T.chi = {k: chi[k] for k in sorted(chi, key=lambda k: first[k])}
    sr0, sr1 = np.asarray(T0.self_restrained_res, np.int64), np.asarray(Ts.self_restrained_res, np.int64)
    rr, (nms,) = by_res(sr0, sr1, (np.asarray(T0.self_restrained, object), np.asarray(Ts.self_restrained, object), None))
    T.self_restrained, T.self_restrained_res = [str(v) for v in nms], [int(v) for v in rr]
    # link counts: the old ones less the old side of the sub-model's, plus its new side's (every link outside C' is
    # counted alike in both)
    if T0s is None:
        raise _Fallback("link counts need the old side")
    links = dict(T0.links)
    for k, v in T0s.links.items():
        links[k] = links.get(k, 0) - v
    for k, v in Ts.links.items():
        links[k] = links.get(k, 0) + v
    T.links = {k: v for k, v in sorted(links.items(), key=lambda kv: _link_order(T0, Ts, kv[0])) if v}
    # disulfides: the editor's list, as build reads it
    T.ss, T.ss_info = None, None
    pairs, T.ss_info = ds.bonded_pairs(T.model, x, declared=ds.pairs_of(T.model.ss), mode=disulfides)
    T.ss = list(pairs)
    # hydrogens
    _merge_hydrogens(T, T0, Ts, g1, gr1, cp0, cp1, map_r, amap)
    T.build_args = _args(keep_links, disulfides, m)
    rs._build_exclusions(T)
    return T


def _link_order(T0, Ts, k):
    keys = list(T0.links) + [q for q in Ts.links if q not in T0.links]
    return keys.index(k) if k in keys else len(keys)


def _merge_hydrogens(T, T0, Ts, g1, gr1, cp0, cp1, map_r, amap):
    """Riding hydrogens: an old residue's kept (renumbered), C''s from the sub-build; numbered in residue order."""
    from . import restraints as rs
    n0, ns, n1 = T0.n, Ts.n, T.n
    hp0 = np.asarray(T0.h_parent, np.int64)
    hp1 = np.asarray(Ts.h_parent, np.int64)
    k0 = ~cp0[T0.atom_res[hp0]] if len(hp0) else np.zeros(0, bool)
    k1 = cp1[gr1[Ts.atom_res[hp1]]] if len(hp1) else np.zeros(0, bool)
    res = np.concatenate([map_r[T0.atom_res[hp0[k0]]], gr1[Ts.atom_res[hp1[k1]]]])
    pos = np.concatenate([np.flatnonzero(k0), np.flatnonzero(k1)])
    srcb = np.concatenate([np.zeros(k0.sum(), np.int64), np.ones(k1.sum(), np.int64)])
    o = np.lexsort((pos, res))
    nh = len(o)
    new_of0 = np.full(len(hp0), -1, np.int64)
    new_of1 = np.full(len(hp1), -1, np.int64)
    rank = np.empty(nh, np.int64)
    rank[o] = np.arange(nh)
    i0 = np.flatnonzero(k0)
    i1 = np.flatnonzero(k1)
    new_of0[i0] = n1 + rank[:len(i0)]
    new_of1[i1] = n1 + rank[len(i0):]
    T.n_h = nh
    parent = np.concatenate([amap(hp0[k0]), g1[hp1[k1]]])
    T.h_parent = parent[o]
    rad0, rad1 = np.asarray(T0.radius), np.asarray(Ts.radius)
    pol0, pol1 = np.asarray(T0.polar_h), np.asarray(Ts.polar_h)
    rad = np.zeros(n1 + nh, np.float32)
    pol = np.zeros(n1 + nh, bool)
    am0 = cp0[T0.atom_res]
    ams = cp1[gr1][Ts.atom_res]
    a0 = np.flatnonzero(~am0)
    rad[amap(a0)] = rad0[a0]
    sa = np.flatnonzero(ams)
    rad[g1[sa]] = rad1[sa]
    rad[new_of0[i0]] = rad0[n0 + i0]
    rad[new_of1[i1]] = rad1[ns + i1]
    pol[new_of0[i0]] = pol0[n0 + i0]
    pol[new_of1[i1]] = pol1[ns + i1]
    T.radius, T.polar_h = rad, pol
    acc = np.zeros(n1 + nh, bool)
    acc[:n1] = np.isin(T.el, ("O", "N", "S"))
    T.acceptor = acc
    r0_, r1_ = getattr(T0, "hb_role", None), getattr(Ts, "hb_role", None)
    if r0_ is not None and r1_ is not None:
        role = np.zeros(n1 + nh, np.int8)
        role[amap(a0)] = np.asarray(r0_)[a0]
        role[g1[sa]] = np.asarray(r1_)[sa]
        T.hb_role = role
    else:
        T.hb_role = None
    T.bonded = T.bonds
    riding = {}
    for k in T0.riding:
        A, B = T0.riding[k], Ts.riding.get(k, np.zeros((0, T0.riding[k].shape[1])))
        nhk = rs._nh(k)
        heavy = A.shape[1] - nhk - 1
        ka = ~cp0[T0.atom_res[A[:, 0].astype(np.int64)]] if len(A) else np.zeros(0, bool)
        kb = cp1[gr1[Ts.atom_res[B[:, 0].astype(np.int64)]]] if len(B) else np.zeros(0, bool)
        ra, rb = A[ka].copy(), B[kb].copy()
        if len(ra):
            ra[:, :heavy] = amap(ra[:, :heavy].astype(np.int64))
            ra[:, heavy + 1:] = new_of0[ra[:, heavy + 1:].astype(np.int64) - n0]
        if len(rb):
            rb[:, :heavy] = g1[rb[:, :heavy].astype(np.int64)]
            rb[:, heavy + 1:] = new_of1[rb[:, heavy + 1:].astype(np.int64) - ns]
        rows = np.concatenate([ra, rb]).reshape(-1, A.shape[1])
        if len(rows):
            rows = rows[np.argsort(rows[:, heavy + 1], kind="stable")]
        riding[k] = rows.astype(float)
    T.riding = riding
