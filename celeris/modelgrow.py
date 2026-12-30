# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exemplar's Build here: Structor's detector and builder
run on a sphere of the map at a free chain end or at a point, on density the model does not hold, and the fragment that
continues the chain is joined at its end a few residues per step through the editor's own edits (one splice + its
refinement = one undo). With a sequence the anchor's place in it gives the new residues' types; without one the
network's types (guesses) or poly-Ala. Build missing parts: the sequence's residues the model lacks - a gap between two
pieces of a chain (Structor's path of the gap's length against Fill gap's growth, the better kept) or a missing end
(the continue loop).

    out = grow_step(prj, j, eng, residue=r)            # one step from the free chain end r
    out = grow_step(prj, j, eng, point=xyz)            # at a point (A): the nearest free chain end in the sphere, else a
                                                       # new piece from the best fragment there
    parts = missing_parts(eng, sequence)["parts"]      # [{key, kind gap / n_end / c_end, chain, m, types, ...}]
    out = build_missing(prj, j, eng, sequence, "all")  # every part (or one by its key)

Built density is off limits (built chains are detected but not built again; only density the model does not hold is
built): a candidate within `zone` (BUILT_ZONE_A) of any atom of the model - every chain, symmetry
copies, ligands, waters - is dropped before the builder runs; only the free-end residues' own atoms are held to the
smaller JOIN_ZONE_A (the next C-alpha lies 2.4 A from an end's C), and a candidate on a free end's C-alpha (MATCH_A)
stands for that residue - joined to, never built. A sphere with no unbuilt candidate reports "nothing unbuilt here".

Detection: one structor_nets.Tiles per map kept on the engine (`_grow_det`): a scan runs only the detector tiles its
sphere needs that have not run yet (on a GPU when one is free now - the ledger's slot without waiting - else the CPU),
then the weight file's builder (stage 2 on the sub-box of the map around the sphere) on the sphere's candidates.
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import modelbuild as mb

RADIUS_A = 18.0                   # the scanned sphere's radius (plan: 15-20 A); its centre half a radius ahead of the end
RADIUS_LIMITS = (8.0, 40.0)
STEP = 5                          # residues accepted per step (plan: 4-6)
STEP_LIMITS = (1, 12)
BUILT_ZONE_A = 2.75               # density within this of a model atom is the model's (2.5-3 A); a C-alpha
                                  # candidate there is dropped
SIDE_ZONE_A = 1.8                 # ... of side-chain atoms beyond CB (a refined side chain reaches into the unbuilt density
                                  # next to it: a 3.0 A map's 10-residue gap stopped 3 short with the whole zone on them)
JOIN_ZONE_A = 1.8                 # ... of a free-end residue's own atoms (the next C-alpha: 2.4 A from C, 2.45 from N, 2.8 from O)
MATCH_A = 2.0                     # a candidate this close to a free end's C-alpha is that residue
LINK_A = (3.3, 4.3)               # consecutive C-alphas (trans peptides)
TURN_MAX = 115.0                  # deg between (end - previous C-alpha) and (next - end): C-alpha virtual angles >= 65 deg
CLASH_A = 2.2                     # a new backbone atom this close to another model atom stops the step before its residue
CLASH_POLAR_A = 1.6               # ... a new N this close to a protein / nucleic acid O (an H-bond acceptor, 2.9 A in a helix); the
                                  # new O (laid by the ideal peptide plane, not by the nodes) is not tested: the step's
                                  # refinement places it and the side chains around. 4 new EMDB entries 2.2-3.1 A: 6 of 9
                                  # stops before refinement were the new O 1.6-2.1 A from a side chain or an i+4 N, 2 a new N
                                  # 2.0 A from an O / OG1 (H-bond pairs), on paths 0.2-1.3 A from the deposited C-alphas
PAD_A = 6.0                       # detector tiles run this far beyond the sphere (structor.MASK_SKIP_PAD_A: peaks inside
                                  # the sphere come out as on the whole map)
NEW_MIN = 4                       # a new piece (Build here away from any chain end) needs this many linked residues
NEW_MAX = 20                      # ... and takes at most this many (enough for a register by threading)
TYPES = ("sequence", "predicted", "ala")
GAP_PAD_A = 8.0                   # Build missing parts: a gap's sphere reaches this beyond half its anchors' distance


# ------------------------------------------------------------------------------------------------- detection
def _quiet(*a, **k):
    pass


def _device(eng):
    """(device, ledger hold) for the detector: a GPU engine's own device; else a GPU free now (modelzone._gpu_slot, no
    waiting) unless CELERIS_GROW_DEVICE=cpu / the routing rule says the CPU; else the CPU."""
    from . import modelzone as mz
    if mz.gpu_device(getattr(eng, "dev", None)):
        return eng.dev, None
    if os.environ.get("CELERIS_GROW_DEVICE", "").strip().lower() == "cpu":
        return "cpu", None
    kind, _why = mz.route_choice(mz.GPU_MIN_ATOMS, getattr(eng, "dev", None))
    if kind == "gpu":
        try:
            dev, hold, _why = mz._gpu_slot("model editing (Build here)")
            if dev is not None:
                return dev, hold
        except Exception:                      # noqa: BLE001 - the CPU always works
            pass
    return "cpu", None


def _release(eng, dev, hold, built_weights=None):
    if hold is None:
        return
    from . import gpulock, structor as so
    # The tile cache and Structor's weight cache outlive a scan on a borrowed device.
    cached = getattr(eng, "_grow_det", None)
    weights = [cached["W"]] if cached is not None else []
    if built_weights is not None and not any(built_weights is w for w in weights):
        weights.append(built_weights)
    for key, w in list(so._LOADED.items()):
        if key[2] == str(dev) and so._LOADED.get(key) is w:
            so._LOADED.pop(key, None)
            if not any(w is other for other in weights):
                weights.append(w)
    try:
        for w in weights:
            w.detector.to("cpu")
            if w.stage2 is not None:
                w.stage2.to("cpu")
        if cached is not None and cached["tiles"] is not None:
            cached["tiles"].dev = "cpu"
    except Exception:                          # noqa: BLE001
        if cached is not None and cached["tiles"] is not None:
            cached["tiles"].model = None
        for w in weights:
            w.detector = w.stage2 = None
        eng._grow_det = None
    try:
        from . import gpu
        with gpu.use(dev):
            gpu.empty_cache()
    except Exception:                          # noqa: BLE001
        pass
    gpulock.release_process_holds(hold)


def _map_key(eng):
    v = getattr(eng, "tvol", None)
    v = eng.vol if v is None else v
    return (id(v), tuple(v.shape), str(eng.target.get("map")) if getattr(eng, "target", None) else "job",
            float(eng.target.get("b") or 0.0) if getattr(eng, "target", None) else 0.0), v


def _detector(eng, dev):
    """The engine's Structor state for its present map: weights, Tiles, spacing (made the first time, or after the
    map changed). A test source (eng._grow_source = {weights, candidates}) gives candidates instead of the detector."""
    from . import structor as so
    from . import structor_nets as sn
    key, v = _map_key(eng)
    G = getattr(eng, "_grow_det", None)
    if G is not None and G["key"] == key:
        return G
    src = getattr(eng, "_grow_source", None)
    if src is not None:
        W = so.load_weights(src["weights"], "cpu", log=_quiet)
        G = dict(key=key, W=W, tiles=None, sp=np.ones(3), cands=src["candidates"], seconds_prepare=0.0)
    else:
        t0 = time.perf_counter()
        W = so.load_weights("", dev, log=_quiet)
        vol = v.detach().float().cpu().numpy() if hasattr(v, "detach") else np.asarray(v, np.float32)
        vv, sp = sn.prepare(vol, (eng.apix, eng.apix, eng.apix), dev)
        st = W.settings
        T = sn.Tiles(vv, W.detector, st["thr"], dev, st["halo"])
        G = dict(key=key, W=W, tiles=T, sp=np.asarray(sp, np.float64), cands=None,
                 seconds_prepare=round(time.perf_counter() - t0, 2))
    eng._grow_det = G
    return G


def _on(model, dev) -> bool:
    import torch
    d, want = next(model.parameters()).device, torch.device(dev)
    return d.type == want.type and (want.index is None or d.index == want.index)


def _box(T, p_zyx, r, sp):
    lo = np.floor((p_zyx - r - PAD_A) / sp).astype(int)
    hi = np.ceil((p_zyx + r + PAD_A) / sp).astype(int) + 1
    return np.maximum(lo, 0), np.minimum(hi, T.shp)


def _todo(T, box) -> int:
    st = T.step
    return sum(1 for k, o in enumerate(T.tiles) if k not in T.done
               and all(oo < b and a < oo + st for a, b, oo in zip(box[0], box[1], o)))


def _free_ends(eng) -> np.ndarray:
    """Residues that are a free chain end (an amino acid with N, CA, C missing a peptide link on one side)."""
    return np.array([r for r in range(eng.nres) if mb.terminus(eng, r) != 0], np.int64)


def _ca_of(eng, r: int):
    at = eng.T.res_atoms[int(r)]
    return eng.x[at["CA"]] if "CA" in at else None


def scan(eng, centre, radius: float = RADIUS_A, zone: float = BUILT_ZONE_A, log=None) -> dict:
    """Structor on the sphere (centre A, the model's frame) minus the model's density: {pos, n, c, aa (N, 20), keep
    (per node: the builder's score), frags (node lists, N to C as the builder linked them), match (per node: the free
    end residue it stands on, or -1), candidates (in the sphere), unbuilt, dropped_built, tiles_run, seconds}."""
    from scipy.spatial import cKDTree
    from . import structor as so
    from . import structor_nets as sn
    from . import structor_trace as tr
    t0 = time.perf_counter()
    log = log or _quiet
    p = np.asarray(centre, np.float64).reshape(3)
    r = float(np.clip(radius, *RADIUS_LIMITS))
    test = getattr(eng, "_grow_source", None) is not None
    dev, hold = ("cpu", None) if test else _device(eng)
    try:
        G = _detector(eng, dev)
        W, sp = G["W"], G["sp"]
        st = W.settings
        ran, box = 0, None
        q = p - np.asarray(eng.origin, np.float64)              # Structor's frame: voxel 0 at 0
        if G["cands"] is not None:
            c = G["cands"]
        else:
            if not _on(W.detector, dev):                       # (the weights follow the device of this scan)
                W = G["W"] = so.load_weights("", dev, log=_quiet)
            T = G["tiles"]
            T.model, T.dev = W.detector, dev
            box = _box(T, q[::-1], r, sp)
            if _todo(T, box):
                ran = T.run(box=box)
            c = sn.as_candidates(T.peaks(box=box), sp, W.detector)
        n_all = len(c["ca"])
        ins = np.linalg.norm(c["ca"] - q, axis=1) <= r if n_all else np.zeros(0, bool)
        c = {k: (x[ins] if isinstance(x, np.ndarray) and len(x) == n_all else x) for k, x in c.items()}
        # the model's density off limits: every atom's zone, the free ends' own atoms a smaller one
        X = np.asarray(eng.x, np.float64) - np.asarray(eng.origin, np.float64)
        ends = _free_ends(eng)
        ar = np.asarray(eng.T.atom_res)
        is_end = np.isin(ar, ends)
        nm = np.char.strip(np.asarray(eng.model.name).astype(str))
        c_end = np.isin(ar, [e for e in ends if mb.terminus(eng, e) > 0]) & np.isin(nm, ["C", "O", "OXT"])
        side_at = np.isin(np.asarray(eng.T.res_name).astype(str)[ar], mb.AMINO) & \
            ~np.isin(nm, ["N", "CA", "C", "O", "CB", "OXT"])
        X, is_end, side_at = X[~c_end], is_end[~c_end], side_at[~c_end]   # (a free C end's C / O sit where the next residue goes)
        tree_side = cKDTree(X[~is_end & side_at]) if (~is_end & side_at).any() else None
        is_end = is_end | side_at                              # (side chains: their own tree below, not tree_all)
        Xp = _parked_xyz(eng) - np.asarray(eng.origin, np.float64)   # (other conformers: written back, off limits)
        X_all = np.concatenate([X[~is_end], Xp]) if len(Xp) else X[~is_end]
        tree_all = cKDTree(X_all) if len(X_all) else None
        tree_end = cKDTree(X[is_end]) if is_end.any() else None
        ca_end = np.array([_ca_of(eng, e) for e in ends]) - np.asarray(eng.origin) if len(ends) else np.zeros((0, 3))
        tree_ca = cKDTree(ca_end) if len(ends) else None

        def judge(P):
            n = len(P)
            m = -np.ones(n, int)
            if not n:
                return np.zeros(0, bool), m
            if tree_ca is not None:
                d, k = tree_ca.query(P)
                hit = d <= MATCH_A
                m[hit] = ends[k[hit]]
            free = np.ones(n, bool)
            if tree_all is not None:
                free &= tree_all.query(P)[0] > float(zone)
            if tree_end is not None:
                free &= tree_end.query(P)[0] > JOIN_ZONE_A
            if tree_side is not None:
                free &= tree_side.query(P)[0] > min(SIDE_ZONE_A, float(zone))
            return free | (m >= 0), m
        ok, _m = judge(c["ca"])
        dropped = int((~ok).sum())
        c = {k: (x[ok] if isinstance(x, np.ndarray) and len(x) == len(ok) else x) for k, x in c.items()}
        out = dict(candidates=int(ins.sum()), dropped_built=dropped, tiles_run=int(ran), device=str(dev))
        empty = dict(pos=np.zeros((0, 3)), n=np.zeros((0, 3)), c=np.zeros((0, 3)), aa=np.zeros((0, 20)), keep=np.zeros(0),
                     frags=[], match=np.zeros(0, int), unbuilt=0)
        if len(c["ca"]) < 1:
            out.update(empty, seconds=round(time.perf_counter() - t0, 3))
            return out
        builder = so.BUILDERS.get(st.get("builder", "linker"))
        if builder is None:
            raise ValueError(f"the weight file asks for builder {st.get('builder')!r}, which this version does not have")
        needs_map = so.BUILDER_NEEDS_MAP.get(st.get("builder", "linker"), lambda w: False)(W)
        if needs_map and G["tiles"] is not None:
            T = G["tiles"]
            lo, hi = box
            sub = np.ascontiguousarray(T.vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
            off = (lo * sp)[::-1]                              # A, x y z: the sub-box's voxel 0
            c2 = dict(c)
            for k in ("ca", "n", "c", "nxt", "prv"):
                c2[k] = c[k] - off
            res = builder(c2, W, st, log=_quiet, vol=sub, sp=sp, dev=dev)
            ix, succ, keep = res[:3]
            nodes = res[3] if len(res) > 3 else c2
            nodes = {k: (np.asarray(nodes[k], np.float64) + off if k in ("ca", "n", "c") else nodes[k]) for k in nodes}
        else:
            res = builder(c, W, st, log=_quiet)
            ix, succ, keep = res[:3]
            nodes = res[3] if len(res) > 3 else c
        pos = np.asarray(nodes["ca"], np.float64)[ix]
        nn = np.asarray(nodes["n"], np.float64)[ix]
        cc = np.asarray(nodes["c"], np.float64)[ix]
        aa = np.asarray(nodes["aa_prob"], np.float64)[ix][:, :20]
        ok, match = judge(pos)                                 # (a moved node may land on the model: dropped there)
        frags = []
        for f in tr.fragments(np.asarray(succ)):
            run = []
            for i in f:
                if ok[i]:
                    run.append(int(i))
                elif run:
                    frags.append(run)
                    run = []
            if run:
                frags.append(run)
        o3 = np.asarray(eng.origin, np.float64)
        out.update(pos=pos + o3, n=nn + o3, c=cc + o3, aa=aa, keep=np.asarray(keep, np.float64), frags=frags, match=match,
                   unbuilt=int(((match < 0) & ok).sum()), seconds=round(time.perf_counter() - t0, 3))
        log(f"[grow] scan {r:.0f} A: {out['candidates']} candidates, {dropped} on the model, {out['unbuilt']} unbuilt "
            f"nodes, {len(frags)} fragments ({out['seconds']:.2f} s, {ran} detector tiles run)")
        return out
    finally:
        _release(eng, dev, hold)


# ------------------------------------------------------------------------------------------------- joining at an end
def _turn(prev, end, nxt) -> float:
    u, v = end - prev, nxt - end
    c = float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _linkable(a, b) -> bool:
    d = float(np.linalg.norm(a - b))
    return LINK_A[0] <= d <= LINK_A[1]


FIRST_LINK_A = (2.9, 4.6)          # the first link, from the refined end's C-alpha (the builder's node for it may sit 0.5 A
                                  # off: a 3.0 A map's chain end stopped at a 3.27 A first link whose node link was 3.6 A)


def continuation(eng, S: dict, r: int, side: int, skip=()) -> dict:
    """The nodes of scan S that continue the chain from its free end r on `side` (+1: C-wards, -1: N-wards), outward
    first: the fragment holding r's own node (in the direction leaving the chain), else the best node one link from r
    (turn <= TURN_MAX, the builder's score); walked while links are 3.3-4.3 A and nodes are unbuilt. {nodes, meets (a
    free end reached: its residue, else None), why (when empty / stopped)}."""
    pos, match = S["pos"], S["match"]
    a = _ca_of(eng, r)
    if a is None or not len(pos):
        return dict(nodes=[], meets=None, why="nothing unbuilt here")
    back = r - side if mb._bonded(eng, r, -side) else None
    ap = _ca_of(eng, back) if back is not None else None
    where = {i: (fi, k) for fi, f in enumerate(S["frags"]) for k, i in enumerate(f)}
    options = []                                               # (score, branch)
    skip = set(skip)
    mine = [i for i in where if match[i] == r]
    if mine:
        i = mine[0]
        fi, k = where[i]
        f = S["frags"][fi]
        nat, other = (f[k + 1:], f[:k][::-1]) if side > 0 else (f[:k][::-1], f[k + 1:])
        for pref, br in ((1.0, nat), (0.5, other)):
            if br and br[0] not in skip and match[br[0]] < 0 and (ap is None or _turn(ap, a, pos[br[0]]) <= TURN_MAX):
                options.append((pref + float(S["keep"][br[0]]), br))
    if not options:
        for i, (fi, k) in where.items():
            if i in skip or match[i] >= 0 or not FIRST_LINK_A[0] <= float(np.linalg.norm(a - pos[i])) <= FIRST_LINK_A[1]:
                continue
            if ap is not None and _turn(ap, a, pos[i]) > TURN_MAX:
                continue
            f = S["frags"][fi]
            fwd, bwd = f[k:], f[:k + 1][::-1]
            nat, oth = (fwd, bwd) if side > 0 else (bwd, fwd)
            for pref, br in ((0.2, nat), (0.0, oth)):
                if len(br) > 1 and np.linalg.norm(pos[br[1]] - a) <= np.linalg.norm(pos[br[0]] - a):
                    continue                                   # (that way runs back towards the end)
                options.append((pref + float(S["keep"][i]) + 0.02 * min(len(br), 10), br))
    if not options:
        return dict(nodes=[], meets=None, why="nothing unbuilt here" if not S.get("unbuilt") else
                    "no unbuilt fragment continues the chain from this end")
    _, br = max(options, key=lambda t: t[0])
    out, prev, meets, why = [], a, None, None
    own = pos[mine[0]] if mine else None

    def link(p, q) -> bool:
        if p is not a:
            return _linkable(p, q)
        d = float(np.linalg.norm(p - q))
        return FIRST_LINK_A[0] <= d <= FIRST_LINK_A[1] or (own is not None and _linkable(own, q))
    for i in br:
        if match[i] >= 0:
            meets, why = int(match[i]), "another chain end reached"
            if not link(prev, pos[i]):
                meets = None
            break
        if not link(prev, pos[i]):
            why = "the fragment breaks"
            break
        out.append(int(i))
        prev = pos[i]
    else:
        why = "the fragment ends in the sphere"
    return dict(nodes=out, meets=meets, why=why)


# ------------------------------------------------------------------------------------------------- the splice
def _backbone(P, Nq, Cq, c_first=None, n_last=None) -> list:
    """Backbone (N, CA, C, O, CB) per node of a chain of C-alphas P (N to C), ideal peptides turned to the predicted N
    / C; c_first: the C of a residue before P[0] (its C, N(P0), O returned first), n_last: the N of one after."""
    from . import structor_trace as tr
    L = len(P)
    N = [np.asarray(Nq[k], float) for k in range(L)]
    C = [np.asarray(Cq[k], float) for k in range(L)]
    O = [None] * L
    for k in range(L - 1):
        C[k], N[k + 1], O[k] = tr.peptide(P[k], P[k + 1], C[k], N[k + 1])
    res = []
    for k in range(L):
        o = O[k] if O[k] is not None else tr._o_end(N[k], P[k], C[k])
        res.append(np.stack([N[k], P[k], C[k], o, tr._cb(N[k], P[k], C[k])]))
    return res


def _junction(prev_ca, prev_c, nxt_ca, nxt_n):
    from . import structor_trace as tr
    return tr.peptide(np.asarray(prev_ca, float), np.asarray(nxt_ca, float), np.asarray(prev_c, float), np.asarray(nxt_n, float))


def _types_for(eng, r, side, k, S, nodes, sequence, types) -> tuple[list, list, str]:
    """(3-letter types of the k new residues outward from the end, named_by per residue, note)."""
    from . import structor_trace as tr
    note = ""
    if sequence and types in ("sequence", "", None):
        from . import modelstretch as ms
        try:
            T = _next_types(eng, r, side, sequence, k)
            if T:
                return list(T), ["sequence"] * len(T), ""
            return [], [], "the sequence ends here"
        except ValueError as e:
            note = f"{e}: the network's types used"
    if types == "ala":
        return ["ALA"] * k, ["poly-Ala"] * k, note
    aa = S["aa"][nodes[:k]]
    return [tr.THREE[tr.AA1[int(np.argmax(row))]] for row in aa], ["network guess"] * k, note


PIECE_MIN = 8                     # _next_types: the end's own piece (peptide-linked run) placed in the sequence alone when it
                                  # has this many residues (the whole chain's alignment can put a gap's ends a residue off)


def _seq_pos(eng, r: int, sequence: str, side: int = 0) -> int | None:
    """Residue r's index in the sequence: from its own peptide-linked piece aligned to the sequence (PIECE_MIN residues
    or more; side: the direction the piece runs from r, 0 both), else the whole chain aligned (modelstretch); None when
    it does not align."""
    from . import modelstretch as ms
    from . import superpose as sp
    from .modelgeom import ONE
    S1 = "".join(c for c in str(sequence).upper() if c.isalpha())
    piece = {int(r)}
    for d in ((-side,) if side else (-1, 1)):
        x = int(r)
        while mb._bonded(eng, x, d) and len(piece) < 60:
            x += d
            piece.add(x)
    names = np.asarray(eng.T.res_name).astype(str)
    if len(piece) >= PIECE_MIN:
        pc = sorted(piece)
        pos = dict(sp.pair_residues("".join(ONE.get(names[x], "X") for x in pc), S1))
        k = pc.index(int(r))
        if k in pos:
            return int(pos[k])
    ch = str(np.asarray(eng.model.chain).astype(str)[eng.res_start[int(r)]])
    cr = list(ms._chain_residues(eng, ch))
    if int(r) not in cr:
        return None
    pos = dict(sp.pair_residues("".join(ONE.get(names[x], "X") for x in cr), S1))
    k = cr.index(int(r))
    return int(pos[k]) if k in pos else None


def _next_types(eng, r: int, side: int, sequence: str, n: int) -> list:
    """The n types after the end r by the sequence, outward: the end's place from its own linked piece aligned to the
    sequence (PIECE_MIN residues or more; the whole chain's alignment can put a gap's ends a residue off), else the
    whole chain aligned."""
    from . import modelstretch as ms
    j = _seq_pos(eng, r, sequence, side)
    if j is None:
        return ms.next_types(eng, r, side, sequence, n)
    S3 = ms._one_to_three(sequence)
    return S3[j + 1:j + 1 + n] if side > 0 else list(reversed(S3[max(0, j - n):j]))


def _gap_types(eng, G: dict, sequence: str) -> tuple[str, str | None]:
    """The one-letter types of the gap G (modelstretch.gap_ends) by the sequence, when both anchors' places in it
    (_seq_pos) leave exactly its m residues between them: (types, None), else ("", why)."""
    pa = _seq_pos(eng, G["a"], sequence, +1)
    pb = _seq_pos(eng, G["b"], sequence, -1)
    if pa is None or pb is None:
        return "", "an anchor of the gap does not align to the sequence"
    if pb - pa - 1 != G["m"]:
        return "", (f"the sequence has {pb - pa - 1} residues between {G['chain']} {G['na']} and {G['nb']}, the numbering "
                    f"{G['m']}: not closed")
    S1 = "".join(c for c in str(sequence).upper() if c.isalpha())
    return S1[pa + 1:pb], None


def _parked_xyz(eng) -> np.ndarray:
    """The atoms of the other alternate conformers kept aside (eng.parked), placed as they will be written back
    (modelval.unpark onto the model as it is now): (N, 3) A, the model's frame; empty without any."""
    if not getattr(eng, "parked", None):
        return np.zeros((0, 3))
    from scipy.spatial import cKDTree
    from . import modelval as mv
    W = np.asarray(mv.unpark(eng.edited_model(), eng.parked).xyz, np.float64)
    if not len(eng.x):
        return W
    d = cKDTree(np.asarray(eng.x, np.float64)).query(W)[0]
    return W[d > 1e-4]                         # (the main conformers' atoms are written as they are)


def _acceptor_o(eng) -> np.ndarray:
    """Per atom: an oxygen of a protein or nucleic-acid residue (by element; waters, ions and ligands excluded)."""
    from .modelgeom import NUCLEIC
    el = np.char.upper(np.char.strip(np.asarray(eng.model.element).astype(str)))
    rn = np.asarray(eng.T.res_name).astype(str)[np.asarray(eng.T.atom_res)]
    return (el == "O") & np.isin(rn, list(mb.AMINO) + list(NUCLEIC))


NEIGHBOUR_CN_A = 2.5               # _backbone_clash: a residue's chain neighbour (excused from the test) when their C - N is
                                   # under this (a junction the refinement left nearly closed included)
HBOND_CLASH_A = 2.0                # _backbone_clash: a refined new backbone N against an H-bond acceptor, or its O against a
                                   # donor (water either), clashes only below this; every other pair (O - O, N - N included)
                                   # at CLASH_A. 4 + 4 EMDB entries 2.2-3.1 A (Build here eval, every refined splice): such
                                   # pairs came no closer than 2.22 A; the one pair under 2.2 was a new O 2.12-2.19 A from a
                                   # Glu OE2 (the deposited O 4.8 A from it: a misturned carbonyl)
# H-bond donors / acceptors by residue and atom name (an amino acid's backbone N donates unless PRO; any O accepts; water
# O both). Nucleic bases: the Watson-Crick / Hoogsteen edge atoms.
HB_DONOR = {"ARG": ("NE", "NH1", "NH2"), "ASN": ("ND2",), "GLN": ("NE2",), "HIS": ("ND1", "NE2"), "LYS": ("NZ",),
            "TRP": ("NE1",), "SER": ("OG",), "THR": ("OG1",), "TYR": ("OH",),
            "G": ("N1", "N2"), "DG": ("N1", "N2"), "A": ("N6",), "DA": ("N6",), "C": ("N4",), "DC": ("N4",),
            "U": ("N3",), "DT": ("N3",)}
HB_ACCEPTOR_N = {"HIS": ("ND1", "NE2"), "A": ("N1", "N3", "N7"), "DA": ("N1", "N3", "N7"), "G": ("N3", "N7"),
                 "DG": ("N3", "N7"), "C": ("N3",), "DC": ("N3",)}


def _hbond_pair(q: str, new_res: str, el: str, res: str, name: str) -> bool:
    """A new backbone atom q (N or O, of residue type new_res) and an atom (element el, residue res, name) that can be an
    H-bond pair: N (not PRO) with an acceptor, O with a donor; a water O with either."""
    from .modelgeom import NUCLEIC, WATER
    water = res in WATER and el == "O"
    if q == "N":
        return new_res != "PRO" and (el == "O" or name in HB_ACCEPTOR_N.get(res, ()))
    if q == "O":
        if water or name in HB_DONOR.get(res, ()) or (res in NUCLEIC and name == "O2'"):
            return True
        return el == "N" and name == "N" and res in mb.AMINO and res != "PRO"
    return False


def _clash_text(eng, r: int, q: str, h: int, d: float) -> str:
    """'O of B 488 2.18 A from GLU B 563 OE2' (the refusal's blocking atom)."""
    from .modelgeom import WATER
    rh = int(np.asarray(eng.T.atom_res)[h])
    rn = str(eng.T.res_name[rh])
    who = "water" if rn in WATER else rn
    return (f"{q} of {eng.model.chain[eng.res_start[r]]} {str(eng.model.resseq[eng.res_start[r]]).strip()} {d:.2f} A from "
            f"{who} {eng.model.chain[h]} {str(eng.model.resseq[h]).strip()} {str(eng.model.name[h]).strip()}")


def _backbone_clash(eng, new, why: dict | None = None) -> int | None:
    """After the refinement: the position (in new's order) of the first new residue whose N, CA, C or O lies within
    CLASH_A of a C / N / O / S / P / Se atom (metals and ions excluded: a backbone O coordinates Mg at 2.1 A; an H-bond
    pair - the new N and an acceptor, the new O and a donor, _hbond_pair - within HBOND_CLASH_A only) of a residue that
    is not itself or its bonded neighbour (same chain, next / previous by index, C - N under NEIGHBOUR_CN_A, whatever the
    numbers: a corridor piece joined to its anchor across a skipped number is bonded) - None when all clear. why: a dict
    given gets why["text"], the blocking atom (_clash_text)."""
    from scipy.spatial import cKDTree
    from .modelstretch import _c_n
    ar = np.asarray(eng.T.atom_res)
    el = np.char.upper(np.char.strip(np.asarray(eng.model.element).astype(str)))
    heavy = np.flatnonzero(np.isin(el, ["C", "N", "O", "S", "P", "SE"]))
    if not len(heavy):
        return None
    tree = cKDTree(eng.x[heavy])
    chain = np.asarray(eng.model.chain).astype(str)
    names_all = np.char.strip(np.asarray(eng.model.name).astype(str))
    rname = np.asarray(eng.T.res_name).astype(str)
    for t, r in enumerate(new):
        r = int(r)
        at = eng.T.res_atoms[r]
        names = [q for q in ("N", "CA", "C", "O") if q in at]
        X = np.array([eng.x[at[q]] for q in names])
        if not len(X):
            continue
        near = {r}
        for q, cn in ((r - 1, lambda: _c_n(eng, r - 1)), (r + 1, lambda: _c_n(eng, r))):
            if 0 <= q < eng.nres and chain[eng.res_start[q]] == chain[eng.res_start[r]] and cn() < NEIGHBOUR_CN_A:
                near.add(q)
        for q, hits in zip(names, tree.query_ball_point(X, CLASH_A)):
            for h in hits:
                if int(ar[heavy[h]]) in near:
                    continue
                g = int(heavy[h])
                d = float(np.linalg.norm(eng.x[g] - X[names.index(q)]))
                if d >= HBOND_CLASH_A and _hbond_pair(q, rname[r], str(el[g]), rname[int(ar[g])], str(names_all[g])):
                    continue
                if why is not None:
                    why["text"] = _clash_text(eng, r, q, g, d)
                return t
    return None


def _clash_trim(eng, bb, skip_res) -> tuple[int, str | None]:
    """How many of the new residues (backbones bb, outward) clear the model: the first whose N, CA or C comes within
    CLASH_A of an atom of another residue (not skip_res) stops it - for the new N against a protein / nucleic acid O
    (an H-bond acceptor) the limit is CLASH_POLAR_A. The new O is not tested here (laid by the ideal peptide plane; the
    refinement places it, and _backbone_clash tests the refined backbone, O included, at CLASH_A)."""
    from scipy.spatial import cKDTree
    ar = np.asarray(eng.T.atom_res)
    keep = ~np.isin(ar, list(skip_res))
    Xp = _parked_xyz(eng)
    tp = cKDTree(Xp) if len(Xp) else None
    if not keep.any() and tp is None:
        return len(bb), None
    idx = np.flatnonzero(keep)
    tree = cKDTree(eng.x[idx]) if len(idx) else None
    polar = _acceptor_o(eng)[idx] if len(idx) else None
    kq = min(4, len(idx))
    for t, B in enumerate(bb):
        if tp is not None and (tp.query(B[:3])[0] < CLASH_A).any():
            return t, "a clash with another alternate conformer"
        if tree is None:
            continue
        d, k = tree.query(B[:3], k=kq)
        d, k = d.reshape(3, -1), k.reshape(3, -1)
        lim = np.full(d.shape, CLASH_A)
        lim[0][polar[k[0]]] = CLASH_POLAR_A                   # (the new N against an acceptor O)
        hit = d < lim
        if hit.any():
            a = idx[k[hit][int(np.argmin(d[hit]))]]
            ch = str(eng.model.chain[a])
            num = str(eng.model.resseq[a]).strip()
            return t, f"a clash with {ch} {num} ({str(eng.T.res_name[ar[a]])})"
    return len(bb), None


def _end_splice(eng, r, side, P, Nq, Cq, T3, chain, numbers) -> dict:
    """The splice adding residues (C-alphas P outward from the end r, types T3, numbers) to the end r on side, with r
    itself (its C / O at a C end, its N at an N end, set by the joining peptide; OXT dropped)."""
    from . import modelval as mv
    from .modelzone import cat_models
    rows = mb._res_rows(eng, r)
    at = eng.T.res_atoms[r]
    old = mv.subset(eng.edited_model(np.float64), rows)
    names = list(np.asarray(old.name).astype(str))
    b = float(np.median(eng.b[rows])) if len(rows) else 30.0
    if side > 0:
        bb = _backbone(P, Nq, Cq)
        cc, nn, o = _junction(eng.x[at["CA"]], eng.x[at["C"]], P[0], bb[0][0])
        bb[0][0] = nn
        keep = [k for k, a in enumerate(names) if a != "OXT"]
        old = mv.subset(old, np.asarray(keep, np.int64))
        names = [names[k] for k in keep]
        old.xyz[names.index("C")] = cc
        if "O" in names:
            old.xyz[names.index("O")] = o
        parts = [old] + [mb._typed(T3[t], bb[t], chain, numbers[t], b) for t in range(len(P))]
        rn = list(range(r + 1, r + 1 + len(P)))
    else:
        Pf, Nf, Cf = P[::-1], Nq[::-1], Cq[::-1]               # N to C
        bb = _backbone(Pf, Nf, Cf)
        cc, nn, o = _junction(Pf[-1], bb[-1][2], eng.x[at["CA"]], eng.x[at["N"]])
        bb[-1][2], bb[-1][3] = cc, o
        old.xyz[names.index("N")] = nn
        T3f, numf = T3[::-1], numbers[::-1]
        parts = [mb._typed(T3f[t], bb[t], chain, numf[t], b) for t in range(len(Pf))] + [old]
        rn = list(range(r, r + len(P)))
    new = cat_models(parts)
    return dict(a0=int(rows[0]), n_old=int(len(rows)), new=new, residues=rn)


def _apply_refine(prj, j, eng, d: dict, moving: list, what: str, check=None) -> dict | None:
    """The splice applied (open), its residues and their neighbours refined with rotamers to settled, accepted (one
    undo) and kept through the editor's (modelzone.persist: version, autosave, checks, state). check(eng) -> False after
    the refinement: the edit taken back before anything is kept (no history, no redo, no version) and None returned. A
    refinement that fails takes the splice back and raises."""
    from . import modelzone as mz
    from .modelstretch import _settle
    eng.apply_build(d["a0"], d["n_old"], d["new"], what)
    try:
        z = eng.zone_of(sorted(set(int(x) for x in moving if 0 <= int(x) < eng.nres)))
        eng.live_start(z=z, rotamers=True, what="build here")
    except Exception:
        eng.reject()
        raise
    try:
        _settle(eng)
        out = eng.accept(check=check) if check is not None else eng.accept()
    except Exception:                          # (a refinement that failed: the splice taken back, nothing left open)
        for _ in range(3):
            if eng.live is None and eng.pending is None and eng.build_open is None:
                break
            eng.reject()
        raise
    if out is None:
        return None
    return mz.persist(j, eng, out, "accept")


def _floor(eng, r, side) -> float:
    from .modelstretch import EXT_MIN_Z, EXT_REL_Z, backbone_z, chain_back
    za = float(np.nanmedian([backbone_z(eng, x) for x in chain_back(eng, r, side, 3)]))
    return max(EXT_MIN_Z, EXT_REL_Z * za) if np.isfinite(za) else EXT_MIN_Z


def _bb_z(eng, B) -> float:
    return float(np.mean(mb._density(eng, np.asarray(B[:4]))))


def nearest_end(eng, point, radius: float) -> int | None:
    """The free chain end whose C-alpha is nearest the point, within radius; None without one."""
    ends = _free_ends(eng)
    if not len(ends):
        return None
    d = np.array([np.linalg.norm(_ca_of(eng, e) - np.asarray(point, float)) for e in ends])
    k = int(np.argmin(d))
    return int(ends[k]) if d[k] <= radius else None


def _centre(eng, r, side, radius) -> np.ndarray:
    a = _ca_of(eng, r)
    # The peptide link uses C and N, so its other residue can be missing CA.
    back = _ca_of(eng, r - side) if mb._bonded(eng, r, -side) else None
    if back is None:
        return a
    u = a - back
    return a + 0.5 * radius * u / max(np.linalg.norm(u), 1e-9)


CLOSE_LEFT = 4                     # a step that stops this many residues or fewer (by the numbering) short of the next piece
                                   # of its chain hands the rest to Fill gap (grown from both ends, the junction closed): a
                                   # 3.0 A map's 10-residue gap stopped 2 short on a clash with the other end
CORRIDOR_FIRST = 6                 # Build here at an end facing a gap of more than this many residues: Structor on the gap's
                                   # corridor first (4 EMDB maps 2.2-3.1 A, 2 stretches per length deleted: 10 / 20 / 40
                                   # residues 451 of 560 at 0.68 A C-alpha rmsd, the walk 218 at 1.12). 5-residue gaps walk
                                   # first: corridor first and walk first both 35 of 40 there (0.99 / 0.98 A; the corridor
                                   # alone closes few: 15 of 40)


def grow_step(prj, j, eng, residue=None, point=None, radius: float = RADIUS_A, step: int = STEP, sequence: str = "",
              types: str = "sequence", zone: float = BUILT_ZONE_A, floor: float | None = None, limit: int | None = None,
              side: int = 0) -> dict:
    """One step of Build here (_grow_step_and_close); residues kept enter the audit trail (model.residues_built)."""
    res = _grow_step_and_close(prj, j, eng, residue, point, radius, step, sequence, types, zone, floor, limit, side)
    if int(res.get("built") or 0) > 0:
        _audit(prj, j, "build here", int(res["built"]))
    return res


def _grow_step_and_close(prj, j, eng, residue=None, point=None, radius: float = RADIUS_A, step: int = STEP,
                         sequence: str = "", types: str = "sequence", zone: float = BUILT_ZONE_A,
                         floor: float | None = None, limit: int | None = None, side: int = 0) -> dict:
    """One step of Build here (_grow_step). A step that stops at a gap of the chain (the next piece by the numbering, a
    sequence given) goes on there: more than CLOSE_LEFT residues missing - Structor on the gap's density corridor
    (corridor_gap: the whole gap, else the runs from its anchors whose register fits); then CLOSE_LEFT or fewer - Fill
    gap. All in the step's one edit. {..., corridor (corridor_gap's numbers), closed_gap (fill_gap's)}."""
    from . import modelstretch as ms
    n0 = eng.edit_count()
    if residue is not None and sequence and types in ("sequence", "", None):
        pre = _corridor_first(prj, j, eng, int(residue), int(side or 0), sequence, zone, limit)
        if pre is not None:
            return pre
    res = _grow_step(prj, j, eng, residue, point, radius, step, sequence, types, zone, floor, limit, side)
    if not res.get("stopped") or res.get("joined") or not sequence or types not in ("sequence", "", None) or \
            res.get("end") is None or limit is not None and limit <= res.get("built", 0):
        return res
    end = int(res["end"])
    try:
        G = ms.gap_ends(eng, end, res["side"])
    except ValueError:
        return res
    if limit is not None and limit - res.get("built", 0) < G["m"]:
        return res                             # (what is left of the budget does not cover the gap)
    one, why = _gap_types(eng, G, sequence)
    why = why or _gap_numbers_free(eng, G["chain"], G["a"], G["b"], G["m"])
    if why:                                    # (the sequence and the numbering disagree on the gap: not closed here)
        one = ""
        res["gap_note"] = why
        return res
    what = []
    if G["m"] > CLOSE_LEFT:
        part = dict(residue=G["a"], b=G["b"], m=G["m"], chain=G["chain"], types=one)
        cres = corridor_gap(prj, j, eng, part, zone, partial=True)
        res["corridor"] = {k: cres.get(k) for k in ("ok", "why", "how", "built", "measure", "seconds")}
        if cres["ok"]:
            res["built"] = int(res.get("built", 0)) + int(cres.get("built") or 0)
            what.append(f"{cres.get('built')} by Structor on the corridor")
            if (cres.get("measure") or {}).get("closed"):
                res["stopped"], res["joined"] = "the gap closed", True
            try:
                G = ms.gap_ends(eng, G["a"] + (int(cres.get("left") or 0)), +1)
            except ValueError:
                G = None
            if G is not None:
                one, why = _gap_types(eng, G, sequence)
                if why or _gap_numbers_free(eng, G["chain"], G["a"], G["b"], G["m"]):
                    one = ""
    if G is not None and one and not res.get("joined") and G["m"] <= CLOSE_LEFT:
        try:
            out = _fill_kept(prj, j, eng, int(G["a"]), one, f"build here: Fill gap {G['chain']} {G['na'] + 1}-{G['nb'] - 1}")
        except ValueError as e:
            out, res["gap_note"] = None, str(e)
        if out is not None:
            res["closed_gap"] = dict(gap=G["m"], closed=out.get("closed"), c_n_a=out.get("c_n_a"), remaining=out.get("remaining"),
                                     taken_back=bool(out.get("taken_back")))
            res["built"] = int(res.get("built", 0)) + int(G["m"]) - int(out.get("remaining") or 0)
            if not out.get("taken_back"):
                what.append("Fill gap")
            if out.get("closed"):
                res["stopped"], res["joined"] = "the gap closed", True
    if what:
        _one_undo(j, eng, n0, f"build here: {res.get('built', 0)} residues ({', '.join(what)})")
        res.update(trace=eng.trace(), **eng.where())
    return res


def _corridor_first(prj, j, eng, r: int, side: int, sequence: str, zone: float, limit) -> dict | None:
    """Build here from an end that faces a gap of its chain (more than CORRIDOR_FIRST residues by the numbering, the
    sequence agreeing, the budget covering it): Structor on the gap's corridor first (corridor_gap, partial: the whole
    gap, else Structor's pieces in register and the short holes between them closed) - one step; None when it places
    nothing (the walk goes on as before). A gap left open goes on from the end's side (stopped None)."""
    from . import modelstretch as ms
    from .modelstretch import _index_of, _one_to_three
    if not 0 <= r < eng.nres or eng.live is not None or eng.pending is not None or eng.build_open is not None:
        return None
    try:
        G = ms.gap_ends(eng, r, side)
    except ValueError:
        return None
    if G["m"] <= CORRIDOR_FIRST or limit is not None and int(limit) < G["m"]:
        return None
    side = side or (1 if r == int(G["a"]) else -1)            # (no side given: the side the end r faces)
    one, why = _gap_types(eng, G, sequence)
    if not one or _gap_numbers_free(eng, G["chain"], G["a"], G["b"], G["m"]):
        return None
    t0 = time.perf_counter()
    n0 = eng.edit_count()
    part = dict(residue=G["a"], b=G["b"], m=G["m"], chain=G["chain"], types=one)
    cres = corridor_gap(prj, j, eng, part, zone, partial=True)
    if not cres["ok"]:
        return None
    a, m, ch, na = int(G["a"]), int(G["m"]), G["chain"], int(G["na"])
    me = cres.get("measure") or {}
    nums = [na + 1 + t for t in range(m)]
    new = [x for x in (_index_of(eng, ch, n) for n in nums) if x is not None]
    T = _one_to_three(one)
    full = len(new) == m
    if full or side > 0:
        left = m if full else int(cres.get("left") or 0)
        end, sd = a + left, 1
    else:                                      # (from the gap's C side: on from the residues the C-side anchor holds)
        right = int(cres.get("right") or 0)
        end, sd = _index_of(eng, ch, na + m + 1 - right), -1
    stopped = ("the gap closed" if me.get("closed") else "the gap filled, its junction open") if full else None
    if not full and (end is None or mb.terminus(eng, int(end)) == 0):
        # (Fill gap may have joined a hole next to the anchor that the pieces' count does not include: the free end is
        # found by walking the peptide bonds from the anchor's side)
        e = a if sd > 0 else _index_of(eng, ch, na + m + 1)
        while e is not None and 0 <= e + sd < eng.nres and mb._bonded(eng, e, sd):
            e += sd
        if e is not None and mb.terminus(eng, int(e)) != 0:
            end = e
        else:
            fb = a if sd > 0 else _index_of(eng, ch, na + m + 1)
            stopped, end = f"{m - len(new)} of the gap's residues left between the pieces placed", (a if fb is None else fb)
    if eng.edit_count() - n0 > 1:
        _one_undo(j, eng, n0, f"build here: {len(new)} residues (Structor on the corridor)")
    res = dict(built=len(new), residues=new, end=int(end), side=sd, types=[T[n - na - 1] for n in nums
               if _index_of(eng, ch, n) is not None], named_by=["sequence"] * len(new), stopped=stopped,
               joined=bool(full and me.get("closed")), c_n_a=me.get("c_n_a"), meets=(a + m + 1) if full else None,
               z=me.get("z"), corridor={k: cres.get(k) for k in ("ok", "why", "how", "built", "measure", "seconds")},
               trace=eng.trace(), seconds=round(time.perf_counter() - t0, 3))
    res.update(eng.where())
    return res


def _grow_step(prj, j, eng, residue=None, point=None, radius: float = RADIUS_A, step: int = STEP, sequence: str = "",
               types: str = "sequence", zone: float = BUILT_ZONE_A, floor: float | None = None, limit: int | None = None,
               side: int = 0) -> dict:
    """One step of Build here: from the free chain end `residue` (side: +1 C end, -1 N end, 0 the end it is), or at
    `point` (A): the nearest free end within the sphere, else a new piece. Structor's scan (scan), the continuing nodes
    (continuation), at most `step` (and `limit`) residues kept where they clear the model (CLASH_A) and read the map at
    or above the floor (None: extend_step's from the end's own residues), applied as one splice and refined with
    rotamers, accepted (one undo); a step whose refined residues fall under the floor is taken back and done again with
    the residues before. {built, residues, end, side, types, named_by, floor, z, stopped (None: it can go on), meets,
    scan, ...the accept's numbers}."""
    from . import modelzone as mz
    t0 = time.perf_counter()
    if eng.live is not None or eng.pending is not None or eng.build_open is not None:
        raise ValueError("a refinement is running: accept or reject it first")
    radius = float(np.clip(radius, *RADIUS_LIMITS))
    step = int(np.clip(int(step or STEP), *STEP_LIMITS))
    if limit is not None:
        step = max(0, min(step, int(limit)))
    if types not in TYPES and types:
        raise ValueError(f"types: one of {', '.join(TYPES)}")
    if residue is None and point is None:
        raise ValueError("choose a chain end or give a point")
    if residue is None:
        p = np.asarray(point, np.float64).reshape(3)
        residue = nearest_end(eng, p, radius)
        if residue is None:
            return new_piece(prj, j, eng, p, radius, sequence, types, zone, t0, limit=limit)
    r = int(residue)
    if not 0 <= r < eng.nres:
        raise ValueError(f"no residue {r}: the model has {eng.nres}")
    if int(side) and mb._bonded(eng, r, int(side)):
        raise ValueError("that side of the residue is linked already: choose a chain end")
    side = int(side) or mb.terminus(eng, r)
    if side == 0:
        raise ValueError("the residue has neighbours on both sides: choose a chain end")
    if step < 1:
        return dict(built=0, residues=[], end=r, side=side, stopped="the step limit", trace=eng.trace(), **eng.where())
    S = scan(eng, _centre(eng, r, side, radius), radius, zone, log=eng.log)
    tried, first_fail = [], None
    for branch in range(2):                    # (the first branch building nothing: the next-best one, once)
        C = continuation(eng, S, r, side, skip=tried)
        nodes = C["nodes"]
        info = dict(candidates=S["candidates"], dropped_built=S["dropped_built"], unbuilt=S["unbuilt"],
                    fragments=len(S["frags"]), seconds=S["seconds"], tiles_run=S["tiles_run"], device=S.get("device"))
        base = dict(built=0, residues=[], end=r, side=side, scan=info, meets=None, trace=eng.trace())
        if not nodes:
            if first_fail is not None:
                return first_fail
            stop = C["why"] if C["meets"] is None else "another chain end reached"
            return dict(base, stopped=stop, meets=C["meets"], seconds=round(time.perf_counter() - t0, 3), **eng.where())
        k = min(step, len(nodes))
        T3, named, note = _types_for(eng, r, side, k, S, nodes, sequence, types)
        if not T3:
            return dict(base, stopped=note or "the sequence ends here", seconds=round(time.perf_counter() - t0, 3), **eng.where())
        k = min(k, len(T3))
        ch = str(eng.model.chain[eng.res_start[r]])
        try:
            n0 = int(str(eng.model.resseq[eng.res_start[r]]).strip())
        except ValueError:
            raise ValueError("the end's residue number is not a whole number: renumber the chain first") from None
        # PDB writes a padded mmCIF number like 010 as 10 and keeps its insertion code.
        used = set()
        for num in mb.chain_numbers(eng, ch):
            try:
                used.add(mb._num_split(num))
            except ValueError:
                continue
        nums = []
        for t in range(k):
            n = n0 + side * (t + 1)
            if (n, "") in used:
                break
            nums.append(n)
        stop = None
        if len(nums) < k:
            stop = f"{ch} {n0 + side * (len(nums) + 1)} exists already (the gap is full by its numbering)"
            k = len(nums)
        fl = _floor(eng, r, side) if floor is None else float(floor)
        P = S["pos"][nodes[:k]]
        Nq, Cq = S["n"][nodes[:k]], S["c"][nodes[:k]]
        bb = _backbone(P, Nq, Cq) if side > 0 else _backbone(P[::-1], Nq[::-1], Cq[::-1])[::-1]
        kc, why_c = _clash_trim(eng, bb, {r} | ({C["meets"]} if C["meets"] is not None else set()))
        if kc < k:
            k, stop = kc, why_c
        zs = [_bb_z(eng, B) for B in bb[:k]]
        kz = next((t for t, z in enumerate(zs) if z < fl), k)
        if kz < k:
            k, stop = kz, f"the map at the new backbone is z {zs[kz]:.2f} < {fl:.2f}"
        if stop is None and k == len(nodes):
            stop = ("another chain end reached" if C["meets"] is not None else None) if C["why"] != "the fragment breaks" else None
        if k < 1:
            fail = dict(base, stopped=stop or C["why"], floor=round(fl, 2), seconds=round(time.perf_counter() - t0, 3),
                        **eng.where())
            if first_fail is not None or len(nums) < 1:
                return first_fail or fail
            first_fail = fail
            tried.append(nodes[0])
            continue
        break
    out = None
    for _try in range(2):
        d = _end_splice(eng, r, side, P[:k], Nq[:k], Cq[:k], T3[:k], ch, nums[:k])
        new = d["residues"]
        # Only move peptide-linked flanks. An isolated chain can follow another chain in the file.
        flanks = [r]
        if mb._bonded(eng, r, -side):
            flanks.append(r - side)
        met = C["meets"]
        joins = met is not None and k == len(nodes) and \
            str(eng.model.chain[eng.res_start[met]]) == ch and \
            _num(eng, met) == nums[k - 1] + side
        if joins:
            flanks.append(met)
            if mb._bonded(eng, met, side):
                flanks.append(met + side)
        insert = r + (side > 0)
        moving = new + [i + (k if i >= insert else 0) for i in flanks]
        lab = f"{ch} {min(nums[:k])}-{max(nums[:k])}" if k > 1 else f"{ch} {nums[0]}"
        what = f"build here: {k} residue{'s' if k != 1 else ''} {lab}" + (" (types guessed)" if named[0] == "network guess" else
                                                                          " (poly-Ala)" if named[0] == "poly-Ala" else "")
        from .modelstretch import backbone_z
        seen = {}

        def floor_ok(e, new=new, k=k):
            out_ = new if side > 0 else new[::-1]              # (outward)
            seen["zr"] = zr_ = [backbone_z(e, x) for x in out_]
            seen["kz"] = next((t for t, z in enumerate(zr_) if z < fl), k)
            kc_ = _backbone_clash(e, out_, seen)
            seen["clash"] = kc_ is not None and kc_ < seen["kz"]
            if seen["clash"]:
                seen["kz"] = kc_
            return seen["kz"] == k
        out = _apply_refine(prj, j, eng, d, moving, what, check=floor_ok)
        zr, kz = seen["zr"], seen["kz"]
        if out is not None:
            break
        why_r = f"the refined backbone clashes with the model ({seen.get('text')})" if seen.get("clash") else \
            f"the refined backbone reads z {zr[kz]:.2f} < {fl:.2f}"
        if kz < 1 or _try:                     # (nothing kept: the step refused before it was saved)
            return dict(base, stopped=why_r, floor=round(fl, 2),
                        trace=eng.trace(), seconds=round(time.perf_counter() - t0, 3), **eng.where())
        k, stop = kz, (f"the refined backbone clashes with the model ({seen.get('text')})" if seen.get("clash") else
                       f"the map at the refined backbone is z {zr[kz]:.2f} < {fl:.2f}")
    end = r + k if side > 0 else r
    cn = None
    if joins:
        from .modelstretch import _c_n
        cn = _c_n(eng, end if side > 0 else end - 1)
        cn = round(cn, 2) if np.isfinite(cn) else None
    res = dict(out or {}, built=k, joined=bool(joins and cn is not None and cn < 1.6), c_n_a=cn, residues=d["residues"], end=int(end), side=side, types=T3[:k], named_by=named[:k],
               floor=round(fl, 2), z=[round(float(z), 2) for z in zr[:k]], stopped=stop, meets=C["meets"] if k == len(nodes) else None,
               scan=info, note=note or None, trace=eng.trace(), seconds=round(time.perf_counter() - t0, 3))
    res.update(eng.where())
    return res


# ------------------------------------------------------------------------------------------------- a new piece
def new_piece(prj, j, eng, p, radius, sequence, types, zone, t0=None, limit: int | None = None) -> dict:
    """Build here away from any chain end: the best unbuilt fragment in the sphere (the most residues in one linked run,
    then the builder's score; NEW_MIN .. NEW_MAX residues, at most `limit`) as a new chain, threaded on the sequence when
    the side chains place it (modelstretch.thread level "placed"), else the network's types (guesses) or poly-Ala;
    refined, accepted; the piece and its threading one undo."""
    from . import modelstretch as ms
    from .modelzone import cat_models
    t0 = t0 or time.perf_counter()
    n_max = NEW_MAX if limit is None else min(NEW_MAX, int(limit))
    if n_max < NEW_MIN:
        return dict(built=0, residues=[], end=None, side=1, new_chain=None, trace=eng.trace(),
                    stopped=f"the step limit (a new piece is {NEW_MIN} residues or more)", **eng.where())
    n0 = eng.edit_count()
    S = scan(eng, p, radius, zone, log=eng.log)
    info = dict(candidates=S["candidates"], dropped_built=S["dropped_built"], unbuilt=S["unbuilt"],
                fragments=len(S["frags"]), seconds=S["seconds"], tiles_run=S["tiles_run"], device=S.get("device"))
    runs = []
    for f in S["frags"]:
        run = []
        for i in f:
            if S["match"][i] < 0 and (not run or _linkable(S["pos"][run[-1]], S["pos"][i])):
                run.append(i)
            else:
                if len(run) >= NEW_MIN:
                    runs.append(run)
                run = [i] if S["match"][i] < 0 else []
        if len(run) >= NEW_MIN:
            runs.append(run)
    base = dict(built=0, residues=[], end=None, side=1, scan=info, new_chain=None, trace=eng.trace())
    if not runs:
        why = "nothing unbuilt here" if not S["unbuilt"] else f"no unbuilt fragment of {NEW_MIN} or more linked residues here"
        return dict(base, stopped=why, seconds=round(time.perf_counter() - t0, 3), **eng.where())

    def near(run):                                             # the run's part nearest the point first
        return min(np.linalg.norm(S["pos"][run] - p, axis=1))
    run = max(runs, key=lambda f: (len(f) >= NEW_MIN, -round(near(f) / 5.0), len(f), float(np.mean(S["keep"][f]))))
    if len(run) > n_max:
        k0 = int(np.argmin(np.linalg.norm(S["pos"][run] - p, axis=1)))
        lo = int(np.clip(k0 - n_max // 2, 0, len(run) - n_max))
        run = run[lo:lo + n_max]
    P, Nq, Cq = S["pos"][run], S["n"][run], S["c"][run]
    bb = _backbone(P, Nq, Cq)
    kc, why_c = _clash_trim(eng, bb, set())
    if kc < NEW_MIN:
        return dict(base, stopped=why_c or "the fragment clashes with the model", seconds=round(time.perf_counter() - t0, 3),
                    **eng.where())
    run, bb = run[:kc], bb[:kc]
    L = len(run)
    chain = ms._free_chain(eng)
    from . import structor_trace as tr
    T3 = ["ALA"] * L if types == "ala" else [tr.THREE[tr.AA1[int(np.argmax(row))]] for row in S["aa"][run]]
    named = ["poly-Ala" if types == "ala" else "network guess"] * L
    nums = list(range(1, L + 1))
    parts = [mb._typed(T3[t], bb[t], chain, nums[t], 30.0) for t in range(L)]
    r0 = eng.nres
    d = dict(a0=int(eng.T.n), n_old=0, new=cat_models(parts), residues=list(range(r0, r0 + L)))
    what = f"build here: a new {L}-residue piece as chain {chain}" + (" (types guessed)" if named[0] == "network guess" else " (poly-Ala)")
    why = {}
    out = _apply_refine(prj, j, eng, d, d["residues"], what, check=lambda e: _backbone_clash(e, d["residues"], why) is None)
    if out is None:
        return dict(base, stopped=f"the refined piece's backbone clashes with the model ({why.get('text')})", seconds=round(time.perf_counter() - t0, 3),
                    **eng.where())
    threaded = None
    if sequence and types in ("sequence", "", None) and L >= 5:
        try:
            th = ms.thread(eng, d["residues"], sequence)
            if th["level"] == "placed":
                from . import modelzone as mz
                mz._handle(prj, j, eng, "apply_thread", dict(residues=d["residues"], sequence=sequence, offset=th["best"]))
                threaded = dict(start=th["start"], z=th["z"])
                named = ["sequence"] * L
                _one_undo(j, eng, n0, what + ", threaded on the sequence")
            else:
                threaded = dict(level=th["level"], z=th["z"], verdict=th["verdict"])
        except ValueError as e:
            threaded = dict(error=str(e))
    res = dict(out, built=L, residues=d["residues"], end=int(d["residues"][-1]), side=1, new_chain=chain,
               named_by=named, threaded=threaded, stopped=None, scan=info, trace=eng.trace(),
               seconds=round(time.perf_counter() - t0, 3))
    res.update(eng.where())
    return res


# ------------------------------------------------------------------------------------------------- a preview
def preview(eng, residue=None, point=None, radius: float = RADIUS_A, zone: float = BUILT_ZONE_A, step: int = 12) -> dict:
    """What Build here would add, not applied: the continuing nodes' C-alphas as a ghost (voxels, bonds between
    consecutive ones) for the page, with the scan's counts."""
    if residue is None:
        p = np.asarray(point, np.float64).reshape(3)
        residue = nearest_end(eng, p, radius)
        S = scan(eng, p if residue is None else _centre(eng, residue, mb.terminus(eng, residue), radius), radius, zone,
                 log=eng.log)
    else:
        S = scan(eng, _centre(eng, int(residue), mb.terminus(eng, int(residue)), radius), radius, zone, log=eng.log)
    if residue is not None:
        side = mb.terminus(eng, int(residue))
        C = continuation(eng, S, int(residue), side)
        nodes, why = C["nodes"][:int(step)], C["why"]
        pts = [_ca_of(eng, int(residue))] + [S["pos"][i] for i in nodes]
    else:
        nodes = max(S["frags"], key=len, default=[])[:NEW_MAX]
        why = None if nodes else "nothing unbuilt here"
        pts = [S["pos"][i] for i in nodes]
    pairs = [x for k in range(len(pts) - 1) for x in (k, k + 1)]
    return dict(xyz=eng._vox(np.asarray(pts)) if pts else [], pairs=pairs, residues=len(nodes), why=why,
                candidates=S["candidates"], dropped_built=S["dropped_built"], unbuilt=S["unbuilt"], seconds=S["seconds"])


# ------------------------------------------------------------------------------------------------- missing parts
def _chain_seq(eng, ch):
    from .modelgeom import ONE
    from .modelstretch import _chain_residues
    cr = list(_chain_residues(eng, ch))
    names = np.asarray(eng.T.res_name).astype(str)
    return cr, "".join(ONE.get(names[x], "X") for x in cr)


def _num(eng, r) -> int:
    return mb._num_split(str(eng.model.resseq[eng.res_start[int(r)]]).strip())[0]


def _gap_numbers_free(eng, ch: str, a: int, b: int, m: int) -> str | None:
    """None when the gap a..b of chain ch takes m new residues by its numbering: both anchors numbered without an
    insertion code, nb - na - 1 == m and none of the numbers between already used in the chain (a ligand or water of the
    chain included); else why not."""
    ka = mb._num_split(str(eng.model.resseq[eng.res_start[int(a)]]).strip())
    kb = mb._num_split(str(eng.model.resseq[eng.res_start[int(b)]]).strip())
    if ka[1] or kb[1]:
        return f"{ch}: a gap's end has an insertion code ({ka[0]}{ka[1]} / {kb[0]}{kb[1]}): renumber first"
    if kb[0] - ka[0] - 1 != m:
        return f"{ch}: the numbers between the gap's ends do not leave its {m} residues: renumber first"
    used = set()
    for u in mb.chain_numbers(eng, ch):        # (numbers with an insertion code count as their number)
        try:
            used.add(mb._num_split(u)[0])
        except ValueError:
            pass
    taken = [n for n in range(ka[0] + 1, kb[0]) if n in used]
    if taken:
        return f"{ch} {taken[0]} is used already (another residue of the chain): renumber first"
    return None


def missing_parts(eng, sequence: str, chain: str | None = None, min_identity: float = 0.5) -> dict:
    """The sequence's residues the model's chains lack, by aligning each protein chain to it (superpose.pair_residues,
    end gaps free; require at least three paired residues covering half the modeled chain and min_identity of identical
    pairs): gaps between two pieces of a
    chain (no peptide link, m residues missing by the sequence; `numbering` False when the numbers between them do not
    leave m) and the missing ends. {parts: [{key, kind, chain, residue (the end to grow / the gap's N side), b (the
    gap's C side), m, types (one-letter, N to C), first / last (1-based in the sequence), numbering}], chains}"""
    from . import superpose as sp
    from .modelstretch import _one_to_three
    _one_to_three(sequence)                                    # (refuses letters that are not amino acids)
    S1 = "".join(c for c in str(sequence).upper() if c.isalpha())
    L = len(S1)
    chains = [chain] if chain else list(dict.fromkeys(np.asarray(eng.model.chain).astype(str)[eng.res_start].tolist()))
    parts, seen = [], []
    for ch in chains:
        cr, seq = _chain_seq(eng, ch)
        if len(cr) < 3:
            continue
        pr = sp.pair_residues(seq, S1)
        # A single matching residue can score 100% with free end gaps.
        if len(pr) < 3 or 2 * len(pr) < len(cr):
            continue
        identity = sum(seq[i] == S1[jj] for i, jj in pr) / len(pr)
        if identity < min_identity:
            continue
        seen.append(dict(chain=ch, residues=len(cr), identity=round(identity, 3)))
        pos = dict(pr)
        i0, j0 = pr[0]
        i1, j1 = pr[-1]
        if i0 == 0 and j0 > 0 and mb.terminus(eng, cr[0]) != 0 and not mb._bonded(eng, cr[0], -1):
            parts.append(dict(key=f"{ch}:n_end", kind="n_end", chain=ch, residue=int(cr[0]), b=None, m=int(j0),
                              types=S1[:j0], first=1, last=int(j0), numbering=True))
        for k in range(len(cr) - 1):
            a, b = cr[k], cr[k + 1]
            if mb._bonded(eng, a, +1) or k not in pos or k + 1 not in pos:
                continue
            m = pos[k + 1] - pos[k] - 1
            if m < 1:
                continue
            na, nb = _num(eng, a), _num(eng, b)
            why = _gap_numbers_free(eng, ch, a, b, m)
            parts.append(dict(key=f"{ch}:gap:{na + 1}-{nb - 1}", kind="gap", chain=ch, residue=int(a), b=int(b), m=int(m),
                              types=S1[pos[k] + 1:pos[k + 1]], first=int(pos[k] + 2), last=int(pos[k + 1]),
                              numbering=why is None, **({} if why is None else dict(numbering_note=why))))
        if i1 == len(cr) - 1 and j1 < L - 1 and not mb._bonded(eng, cr[-1], +1):
            parts.append(dict(key=f"{ch}:c_end", kind="c_end", chain=ch, residue=int(cr[-1]), b=None, m=int(L - 1 - j1),
                              types=S1[j1 + 1:], first=int(j1 + 2), last=int(L), numbering=True))
    return dict(parts=parts, chains=seen, sequence_length=L)


def _measure(eng, ch, lo_num, hi_num) -> dict:
    """The residues ch lo..hi now: how many exist, their mean backbone z, the largest C - N across them (with the
    residues either side), C-alpha clashes with other residues."""
    from scipy.spatial import cKDTree
    from .modelstretch import _c_n, _index_of, backbone_z
    rr = [_index_of(eng, ch, n) for n in range(lo_num, hi_num + 1)]
    have = [x for x in rr if x is not None]
    z = float(np.mean([backbone_z(eng, x) for x in have])) if have else float("nan")
    span = [_index_of(eng, ch, n) for n in range(lo_num - 1, hi_num + 1)]
    cn = [_c_n(eng, x) for x in span if x is not None and x + 1 < eng.nres]
    cnm = max(cn) if cn and len(have) == hi_num - lo_num + 1 else float("nan")
    clashes = 0
    if have:
        ar = np.asarray(eng.T.atom_res)
        mine = np.isin(ar, have)
        if (~mine).any():
            tree = cKDTree(eng.x[~mine])
            pts = np.array([eng.x[eng.T.res_atoms[x]["CA"]] for x in have if "CA" in eng.T.res_atoms[x]])
            clashes = int((tree.query(pts)[0] < 2.2).sum()) if len(pts) else 0
    return dict(built=len(have), z=None if not np.isfinite(z) else round(z, 2),
                c_n_a=None if not np.isfinite(cnm) else round(cnm, 2), closed=bool(np.isfinite(cnm) and cnm < 1.6),
                clashes=clashes)


def _gap_anchor_problem(eng, a, b):
    for r in (a, b):
        missing = [atom for atom in ("N", "CA", "C") if atom not in eng.T.res_atoms[r]]
        if missing:
            ch, num, _ = eng._res_key(r)
            return f"Gap anchor {ch} {num} is missing backbone atoms ({', '.join(missing)}). Complete the anchor first."
    return None


def structor_gap(prj, j, eng, part: dict, radius: float = RADIUS_A, zone: float = BUILT_ZONE_A) -> dict:
    """A gap of m residues filled by Structor's path between its anchors: the sphere around both (radius at least half
    their distance + GAP_PAD_A), the continuation from the N-side anchor and from the C-side one; a path of exactly m
    nodes (from one side to the other's end, or the two halves meeting one link apart) built in one splice with both
    anchors, refined with rotamers, accepted; a junction left open (C - N >= 1.6 A) closed by close_stretch. {ok,
    why, measure, seconds}."""
    from . import modelzone as mz
    from .modelstretch import CLOSE_MAX, _settle, _index_of
    t0 = time.perf_counter()
    a, b, m, ch = int(part["residue"]), int(part["b"]), int(part["m"]), part["chain"]
    why = _gap_anchor_problem(eng, a, b)
    if why:
        return dict(ok=False, why=why, seconds=round(time.perf_counter() - t0, 3))
    pa, pb = _ca_of(eng, a), _ca_of(eng, b)
    rad = float(np.clip(max(radius, 0.5 * np.linalg.norm(pb - pa) + GAP_PAD_A), *RADIUS_LIMITS))
    S = scan(eng, 0.5 * (pa + pb), rad, zone, log=eng.log)
    ca_ = continuation(eng, S, a, +1)
    cb_ = continuation(eng, S, b, -1)
    A, B = ca_["nodes"], cb_["nodes"]
    path = None
    if ca_["meets"] == b and len(A) == m:
        path = A
    elif cb_["meets"] == a and len(B) == m:
        path = B[::-1]
    else:
        for s in range(max(0, m - len(B)), min(len(A), m) + 1):
            left, right = A[:s], B[:m - s][::-1]
            if len(set(left) & set(right)):
                continue
            ends = [pa] + [S["pos"][i] for i in left], [S["pos"][i] for i in right] + [pb]
            if _linkable(ends[0][-1], ends[1][0]):
                path = left + right
                break
    if path is None:
        why = f"Structor's path from the two ends: {len(A)} + {len(B)} nodes, none of exactly {m} joining them"
        if m > CLOSE_LEFT:                                 # (a longer gap: Structor on the density corridor between them)
            cres = corridor_gap(prj, j, eng, part, zone, partial=True)
            if cres["ok"]:
                if str(cres.get("how")).startswith("corridor (pieces)") and not cres["measure"]["closed"]:
                    cres = _rest_by_fill_gap(prj, j, eng, part, cres)
                return dict(cres, seconds=round(time.perf_counter() - t0, 3))
            why += f"; the corridor: {cres['why']}"
        return dict(ok=False, why=why, seconds=round(time.perf_counter() - t0, 3))
    P, Nq, Cq = S["pos"][path], S["n"][path], S["c"][path]
    return _splice_gap(prj, j, eng, part, P, Nq, Cq, "Structor's path", t0)


def _rest_by_fill_gap(prj, j, eng, part: dict, cres: dict) -> dict:
    """After corridor_gap placed Structor's pieces (how "corridor (pieces)"), each hole left between them by Fill gap
    (their types from part["types"]); cres with the gap's measure then."""
    from . import modelstretch as ms
    from .modelstretch import _index_of
    a, m, ch = int(part["residue"]), int(part["m"]), part["chain"]
    na = _num(eng, a)
    k, errors, filled = 1, [], False
    while k <= m:
        if _index_of(eng, ch, na + k) is not None:
            k += 1
            continue
        k1 = k
        while k1 + 1 <= m and _index_of(eng, ch, na + k1 + 1) is None:
            k1 += 1
        r0 = _index_of(eng, ch, na + k - 1)
        if r0 is not None:
            try:
                out = _fill_kept(prj, j, eng, r0, str(part["types"])[k - 1:k1], f"build missing: Fill gap {ch} {na + k}-{na + k1}")
                filled = filled or not out.get("taken_back")
            except ValueError as e:
                errors.append(str(e))
        k = k1 + 1
    if filled:
        cres = dict(cres, how=str(cres.get("how")).replace(" + Fill gap", "") + " + Fill gap")
    if errors:
        cres = dict(cres, fill_gap_error=errors[0])
    return dict(cres, measure=_measure(eng, ch, na + 1, na + m))


def _in_chain(eng, r: int, ch: str) -> bool:
    """Residue r (the engine's index) is one of chain ch's."""
    return 0 <= int(r) < eng.nres and str(np.asarray(eng.model.chain).astype(str)[eng.res_start[int(r)]]) == str(ch)


def _splice_gap(prj, j, eng, part: dict, P, Nq, Cq, how: str, t0=None) -> dict:
    """The gap's m residues on the C-alphas P (N, C beside: Nq, Cq; from anchor a to b) in one splice with both anchors,
    the types part["types"], refined with rotamers, accepted; a junction left open (C - N >= 1.6 A) closed by
    close_stretch. {ok, why, measure, seconds}."""
    from . import modelzone as mz
    from .modelstretch import CLOSE_MAX, _settle, _index_of
    t0 = t0 or time.perf_counter()
    a, b, m, ch = int(part["residue"]), int(part["b"]), int(part["m"]), part["chain"]
    why = _gap_numbers_free(eng, ch, a, b, m)
    if why:
        return dict(ok=False, why=why, seconds=round(time.perf_counter() - t0, 3))
    bb = _backbone(P, Nq, Cq)
    kc, why_c = _clash_trim(eng, bb, {a, b})
    if kc < m:
        return dict(ok=False, why=f"Structor's path: {why_c}", seconds=round(time.perf_counter() - t0, 3))
    from . import modelval as mv
    from .modelzone import cat_models
    from .modelstretch import _one_to_three
    T3 = _one_to_three(part["types"])
    ra, rb = mb._res_rows(eng, a), mb._res_rows(eng, b)
    if int(rb[0]) != int(ra[-1]) + 1:
        return dict(ok=False, why="the gap's anchors are not neighbours in the model's order", seconds=round(time.perf_counter() - t0, 3))
    em = eng.edited_model(np.float64)
    A0, B0 = mv.subset(em, ra), mv.subset(em, rb)
    na_, nb_ = list(np.asarray(A0.name).astype(str)), list(np.asarray(B0.name).astype(str))
    ata, atb = eng.T.res_atoms[a], eng.T.res_atoms[b]
    cc, nn, o = _junction(eng.x[ata["CA"]], eng.x[ata["C"]], P[0], bb[0][0])
    bb[0][0] = nn
    keep = [k for k, x in enumerate(na_) if x != "OXT"]
    A0 = mv.subset(A0, np.asarray(keep, np.int64))
    na_ = [na_[k] for k in keep]
    A0.xyz[na_.index("C")] = cc
    if "O" in na_:
        A0.xyz[na_.index("O")] = o
    cc2, nn2, o2 = _junction(P[-1], bb[-1][2], eng.x[atb["CA"]], eng.x[atb["N"]])
    bb[-1][2], bb[-1][3] = cc2, o2
    B0.xyz[nb_.index("N")] = nn2
    na = _num(eng, a)
    bfac = float(np.median(eng.b[ra]))
    parts = [A0] + [mb._typed(T3[t], bb[t], ch, na + 1 + t, bfac) for t in range(m)] + [B0]
    d = dict(a0=int(ra[0]), n_old=int(len(ra) + len(rb)), new=cat_models(parts))
    moving = list(range(a, a + m + 2))      # (the neighbours outside the anchors: this chain's only; b + 1 before
    moving += [x for x, y in ((a - 1, a - 1), (a + m + 2, b + 1)) if _in_chain(eng, y, ch)]   # the splice = a + m + 2)
    why = {}
    out = _apply_refine(prj, j, eng, d, moving, f"build here: {how} for {ch} {na + 1}-{na + m}",
                        check=lambda e: _backbone_clash(e, list(range(a + 1, a + 1 + m)), why) is None)
    if out is None:
        return dict(ok=False, why=f"{how}: the refined backbone clashes with the model ({why.get('text')})",
                    seconds=round(time.perf_counter() - t0, 3))
    me = _measure(eng, ch, na + 1, na + m)
    if not me["closed"]:
        mid = na + 1 + m // 2
        first = max(na + 1, mid - CLOSE_MAX // 2)
        last = min(na + m, first + CLOSE_MAX - 1)
        lo, hi = _index_of(eng, ch, first), _index_of(eng, ch, last)
        try:
            mz._handle(prj, j, eng, "close_stretch", dict(residues=[lo, hi]))
            _settle(eng)
            mz._handle(prj, j, eng, "accept", {})
        except ValueError:
            pass
        me = _measure(eng, ch, na + 1, na + m)
    return dict(ok=True, why=None, how=how, measure=me, seconds=round(time.perf_counter() - t0, 3))


# ------------------------------------------------------------------------------------------------- the corridor
CORRIDOR_LEVEL = 0.5              # corridor_gap: voxels kept at this share of the anchors' backbone level (map z) or above
CORRIDOR_TOUCH_A = 5.0            # ... a connected piece of them kept when it comes this close to an anchor's C-alpha
CORRIDOR_STEP_A = 3.8             # ... within (m + 1) x this of the two anchors' C-alphas summed (an ellipsoid)
CORRIDOR_MAX_VOXELS = 1 << 24     # ... a corridor whose box holds more voxels is not searched (~100 bytes a voxel
                                  # while it is read: a 150-residue gap's box can be a whole 512^3 map)


def _corridor_mask(eng, part: dict, zone: float):
    """The density corridor of a gap, from the map and the model alone: the voxels in the ellipsoid of path length
    (m + 1) x CORRIDOR_STEP_A between the anchors' C-alphas, at CORRIDOR_LEVEL of the anchors' backbone level or above,
    outside the zone round every atom of the model (the anchors' own atoms excepted), in connected pieces that reach
    within CORRIDOR_TOUCH_A of an anchor. (mask on the engine's map grid (z, y, x) or None, why)."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from .modelstretch import backbone_z
    a, b, m = int(part["residue"]), int(part["b"]), int(part["m"])
    pa, pb = _ca_of(eng, a), _ca_of(eng, b)
    L = (m + 1) * CORRIDOR_STEP_A
    if np.linalg.norm(pb - pa) > L:
        return None, "the anchors are further apart than the gap's residues reach"
    level = CORRIDOR_LEVEL * float(np.nanmean([backbone_z(eng, a), backbone_z(eng, b)]))
    v = eng.tvol if getattr(eng, "tvol", None) is not None else eng.vol
    shape = np.asarray(v.shape)
    o, ap = np.asarray(eng.origin, np.float64), float(eng.apix)
    mid, half = 0.5 * (pa + pb), 0.5 * L
    c = 0.5 * float(np.linalg.norm(pb - pa))                # (the ellipsoid's box: semi-axes half along the anchors,
    u = (pb - pa) / (2 * c) if c > 0 else np.zeros(3)        # sqrt(half^2 - c^2) across)
    ext = np.sqrt(half ** 2 * u ** 2 + max(half ** 2 - c ** 2, 0.0) * (1.0 - u ** 2))
    lo = np.maximum(np.floor(((mid - ext - o) / ap)[::-1]).astype(int), 0)
    hi = np.minimum(np.ceil(((mid + ext - o) / ap)[::-1]).astype(int) + 1, shape)
    if np.any(hi <= lo):
        return None, "the corridor lies outside the map"
    if int(np.prod((hi - lo).astype(np.int64))) > CORRIDOR_MAX_VOXELS:
        return None, f"the gap's corridor is too large to search ({m} residues)"
    zz, yy, xx = np.meshgrid(*[np.arange(p, q) for p, q in zip(lo, hi)], indexing="ij")
    G = np.stack([xx, yy, zz], -1).reshape(-1, 3) * ap + o
    inside = np.linalg.norm(G - pa, axis=1) + np.linalg.norm(G - pb, axis=1) <= L
    rho = np.full(len(G), -np.inf)
    rho[inside] = mb._density(eng, G[inside])
    keep = inside & (rho >= level)
    ar = np.asarray(eng.T.atom_res)
    others = ~np.isin(ar, [a, b])
    Xo = np.concatenate([eng.x[others], _parked_xyz(eng)])
    if len(Xo) and keep.any():
        d = cKDTree(Xo).query(G[keep], distance_upper_bound=float(zone) + 0.01)[0]
        idx = np.flatnonzero(keep)
        keep[idx[d <= float(zone)]] = False
    keep = keep.reshape(zz.shape)
    lab, n = ndimage.label(keep)
    if not n:
        return None, "no unbuilt density between the anchors"
    near = np.zeros(n + 1, bool)
    for p_ in (pa, pb):
        dd = np.linalg.norm(G - p_, axis=1).reshape(zz.shape) <= CORRIDOR_TOUCH_A
        near[np.unique(lab[dd & keep])] = True
    near[0] = False
    sel = near[lab]
    if not sel.any():
        return None, "no unbuilt density reaches the anchors"
    mask = np.zeros(tuple(shape), np.float32)
    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sel
    return mask, None


def _structor_residues(model, rows) -> list:
    """Structor's residues in chain order: [{chain, number, named_by, ca, n, c}] (A, the model's frame)."""
    nm = np.char.strip(np.asarray(model.name).astype(str))
    ch = np.asarray(model.chain).astype(str)
    nu = np.char.strip(np.asarray(model.resseq).astype(str))
    X = np.asarray(model.xyz, np.float64)
    named = {f"{r_['chain']}:{r_['number']}": r_.get("named_by") for r_ in rows or []}
    out, cur = [], None
    for i in range(len(nm)):
        key = (ch[i], nu[i])
        if cur is None or cur["key"] != key:
            cur = dict(key=key, chain=str(ch[i]), number=nu[i], named_by=named.get(f"{ch[i]}:{nu[i]}"), at={})
            out.append(cur)
        cur["at"][str(nm[i])] = X[i]
    return [dict(chain=c["chain"], number=c["number"], named_by=c["named_by"], ca=c["at"]["CA"], n=c["at"]["N"],
                 c=c["at"]["C"]) for c in out if {"N", "CA", "C"} <= set(c["at"])]


def _link(p, q) -> bool:
    return FIRST_LINK_A[0] <= float(np.linalg.norm(p - q)) <= FIRST_LINK_A[1]


def corridor_gap(prj, j, eng, part: dict, zone: float = BUILT_ZONE_A, partial: bool = False) -> dict:
    """A gap filled by the Structor pipeline (no refinement, no side chains: the splice refines) on its density corridor
    (_corridor_mask), the gap's types as the sequence. Kept when one of its chains runs from anchor a to anchor b in
    exactly m residues (links FIRST_LINK_A, the ends one link from the anchors): spliced as Structor's path is
    (_splice_gap). partial: else the runs that start one link from an anchor and whose register fits the gap's types
    (named by the sequence, numbered on from the anchor) are added to the ends. {ok, why, how, measure, built,
    seconds}; nothing changed when not ok."""
    from scipy.spatial import cKDTree
    from . import structor as so
    t0 = time.perf_counter()
    a, b, m, ch = int(part["residue"]), int(part["b"]), int(part["m"]), part["chain"]
    pa, pb = _ca_of(eng, a), _ca_of(eng, b)
    why = _gap_anchor_problem(eng, a, b) or _gap_numbers_free(eng, ch, a, b, m)
    mask = None
    if why is None:
        mask, why = _corridor_mask(eng, part, zone)
    if mask is None:
        return dict(ok=False, why=why, seconds=round(time.perf_counter() - t0, 3))
    o = np.asarray(eng.origin, np.float64)
    is_anchor = np.isin(eng.T.atom_res, [a, b])
    other_atoms = cKDTree(np.concatenate([eng.x[~is_anchor], _parked_xyz(eng)]))
    anchor_atoms = cKDTree(eng.x[is_anchor])

    def unbuilt(P):
        # The grown mask can reach a water or an anchor again. Test the actual C-alpha positions.
        P = np.asarray(P) + o
        return (other_atoms.query(P)[0] > zone) & (anchor_atoms.query(P)[0] > JOIN_ZONE_A)

    test = getattr(eng, "_grow_source", None) is not None
    dev, hold = ("cpu", None) if test else _device(eng)
    r = {}
    try:
        G = _detector(eng, dev)
        cands = G["cands"]
        if cands is None:
            from . import structor_nets as sn
            W = G["W"]
            if not _on(W.detector, dev):
                W = G["W"] = so.load_weights("", dev, log=_quiet)
            T = G["tiles"]
            T.model, T.dev = W.detector, dev
            zi = np.argwhere(mask >= 0.5) * float(eng.apix)        # (A, z y x; the detector's grid has spacing sp)
            c0, rr = 0.5 * (zi.min(0) + zi.max(0)), 0.5 * float(np.max(zi.max(0) - zi.min(0))) + so.MASK_MARGIN_A
            box = _box(T, c0, rr, G["sp"])
            if _todo(T, box):
                T.run(box=box)
            cands = sn.as_candidates(T.peaks(box=box), G["sp"], W.detector)
        n = len(cands["ca"])
        keep = unbuilt(cands["ca"])
        cands = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in cands.items()}
        v = eng.tvol if getattr(eng, "tvol", None) is not None else eng.vol
        vol = v.detach().float().cpu().numpy() if hasattr(v, "detach") else np.asarray(v, np.float32)
        src = getattr(eng, "_grow_source", None) or {}
        r = so.build(vol, eng.apix, eng.res, seqs={"gap": part["types"]}, weights=src.get("weights", ""), dev=dev,
                     refine=False, side_chains=False, candidates=cands, log=_quiet, region=so.Region(mask, eng.apix))
    finally:
        _release(eng, dev, hold, r.get("weights"))
    built = r.get("built")
    if built is None or not len(built):
        return dict(ok=False, why="Structor built nothing in the corridor", seconds=round(time.perf_counter() - t0, 3))
    R = _structor_residues(built, r.get("rows"))
    runs, cur = [], []
    for x, free in zip(R, unbuilt(np.array([x["ca"] for x in R]).reshape(-1, 3))):
        x["ca"], x["n"], x["c"] = x["ca"] + o, x["n"] + o, x["c"] + o
        if cur and (not free or x["chain"] != cur[-1]["chain"] or not _link(cur[-1]["ca"], x["ca"])):
            runs.append(cur)
            cur = []
        if free:
            cur.append(x)
    if cur:
        runs.append(cur)
    for run in runs:                                           # a path of exactly m residues from a to b
        for s0 in range(len(run) - m + 1):
            seg = run[s0:s0 + m]
            if _link(pa, seg[0]["ca"]) and _link(seg[-1]["ca"], pb):
                P = np.array([x["ca"] for x in seg])
                res = _splice_gap(prj, j, eng, part, P, np.array([x["n"] for x in seg]), np.array([x["c"] for x in seg]),
                                  "Structor on the corridor", t0)
                return dict(res, built=m if res["ok"] else 0, how="corridor", seconds=round(time.perf_counter() - t0, 3))
    if not partial:
        return dict(ok=False, why=f"no Structor chain of {m} residues joins the anchors ({len(R)} residues built in the "
                    f"corridor)", seconds=round(time.perf_counter() - t0, 3))
    pieces = _corridor_pieces(runs, m, pa, pb)
    if not pieces:
        return dict(ok=False, why=f"no Structor run in the corridor fits the sequence ({len(R)} residues in the corridor)",
                    seconds=round(time.perf_counter() - t0, 3))
    res = _splice_pieces(prj, j, eng, part, pieces, t0)
    if not res["ok"]:
        return res
    return dict(res, seconds=round(time.perf_counter() - t0, 3))


CORRIDOR_PIECE_MIN = 3            # corridor_gap partial: a run of Structor's residues not touching an anchor is placed when it
                                  # has this many residues named by the gap's sequence in register (number k = the gap's
                                  # k-th residue); pieces at an anchor any length. Build here b, 2 stretches per 5/10/20/40
                                  # deleted: 4 new EMDB entries 2.2-3.1 A 417 -> 566 of 600 residues (C-alpha rmsd 1.13 ->
                                  # 0.85 A), 4 held-out entries (next release dates, same rule) 509 -> 559 (0.96 -> 0.67 A);
                                  # residues added at 80 null points 3 -> 3 and 8 -> 8 (before: runs from an anchor only)
FILL_OPEN_A = 2.5                 # ... a hole between pieces filled by Fill gap with every residue placed and its junction's
                                  # C - N farther than this is taken back (4 new EMDB entries 2.2-3.1 A: Fill gap's open
                                  # junctions 3.5-10.5 A, closed ones 1.33-1.35, none between; one at 10.5 A put a residue
                                  # 7.4 A off the deposited model)
PIECE_APART_A = 4.0               # ... and C-alphas two or more residues apart in the chain at least this far apart (one
                                  # apart: FIRST_LINK_A's lower bound)
PIECE_REACH_A = 1.0               # ... two placed pieces (anchors included) k residues apart in the gap at most k x
                                  # CORRIDOR_STEP_A + this apart (C-alphas)


def _corridor_pieces(runs, m: int, pa, pb) -> list:
    """Structor's corridor residues placed in the gap by their own register: runs split into pieces of consecutive gap
    numbers 1..m named by the sequence; longest first, a piece kept when its numbers are free and its ends reach the
    placed neighbours (anchors at 0 and m + 1) in the chain's length (PIECE_REACH_A). [(k0, [residues])] by k0, k0 the
    first residue's place in the gap (1-based)."""
    cand = []
    for run in runs:
        cur = []
        for x in run:
            try:
                k = int(str(x["number"]))
            except ValueError:
                k = -1
            ok = str(x["named_by"] or "").startswith("sequence") and 1 <= k <= m
            if cur and (not ok or k != cur[-1][0] + 1):
                cand.append(cur)
                cur = []
            if ok:
                cur.append((k, x))
        if cur:
            cand.append(cur)
    cand = [c for c in cand if len(c) >= CORRIDOR_PIECE_MIN or c[0][0] == 1 or c[-1][0] == m]
    cand.sort(key=lambda c: (-len(c), c[0][0]))
    placed = [(0, pa, 0, pa), (m + 1, pb, m + 1, pb)]          # (first k, its C-alpha, last k, its C-alpha)

    def reach(i, p, j, q):
        d = float(np.linalg.norm(np.asarray(q) - np.asarray(p)))
        return (FIRST_LINK_A[0] if j - i == 1 else PIECE_APART_A) <= d <= (j - i) * CORRIDOR_STEP_A + PIECE_REACH_A
    kept = []
    for c in cand:
        k0, k1 = c[0][0], c[-1][0]
        if any(not (k1 < a or k0 > b) for a, _, b, _ in placed):
            continue
        before = max((t for t in placed if t[2] < k0), key=lambda t: t[2])
        after = min((t for t in placed if t[0] > k1), key=lambda t: t[0])
        while c and not reach(before[2], before[3], c[0][0], c[0][1]["ca"]):
            c = c[1:]                                          # (an end residue off the chain's reach: dropped)
        while c and not reach(c[-1][0], c[-1][1]["ca"], after[0], after[1]):
            c = c[:-1]
        if not c or not (len(c) >= CORRIDOR_PIECE_MIN or c[0][0] == 1 or c[-1][0] == m):
            continue
        k0, k1 = c[0][0], c[-1][0]
        placed.append((k0, c[0][1]["ca"], k1, c[-1][1]["ca"]))
        kept.append((k0, [x for _, x in c]))
    return sorted(kept, key=lambda t: t[0])


def _pieces_clear(bb, nums, placed) -> int:
    """How many of a piece's residues (backbones bb, gap numbers nums, in the order cut) clear the pieces already kept
    (placed: (gap number, N / CA / C)): N, CA, C within CLASH_A of a kept residue more than one number away stop it."""
    for t, (B, k) in enumerate(zip(bb, nums)):
        X = np.asarray(B[:3])
        for kk, Y in placed:
            if abs(kk - k) > 1 and float(np.min(np.linalg.norm(X[:, None] - Y[None], axis=2))) < CLASH_A:
                return t
    return len(bb)


def _splice_pieces(prj, j, eng, part: dict, pieces: list, t0) -> dict:
    """The pieces (_corridor_pieces) in one splice between the gap's anchors at their numbers (a piece at an anchor
    joined to it), each cut at its first residue that clashes (_clash_trim; a piece away from the anchors kept when
    CORRIDOR_PIECE_MIN residues remain), refined with rotamers, accepted; then the holes of CLOSE_LEFT residues or fewer closed
    by Fill gap (types from part["types"]). {ok, why, how, measure, built, left (residues on from anchor a), right}."""
    from . import modelstretch as ms
    from . import modelval as mv
    from .modelzone import cat_models
    from .modelstretch import _one_to_three, _index_of
    a, b, m, ch = int(part["residue"]), int(part["b"]), int(part["m"]), part["chain"]
    T3 = _one_to_three(part["types"])
    keep, why_c, placed = [], None, []                        # placed: (gap number, N / CA / C) of the kept pieces
    for k0, seg in sorted(pieces, key=lambda t: -len(t[1])):
        P, Nq, Cq = (np.array([x[q] for x in seg]) for q in ("ca", "n", "c"))
        skip = ({a} if k0 == 1 else set()) | ({b} if k0 + len(seg) - 1 == m else set())   # (only the anchor it joins)
        nums = list(range(k0, k0 + len(seg)))
        if k0 + len(seg) - 1 == m and k0 > 1:                 # (a piece at the C-side anchor only: cut from that end)
            bb = _backbone(P[::-1], Nq[::-1], Cq[::-1])[::-1]
            n, w = _clash_trim(eng, bb[::-1], skip)
            n = min(n, _pieces_clear(bb[::-1], nums[::-1], placed))
            k0, P, Nq, Cq = k0 + len(seg) - n, P[len(seg) - n:], Nq[len(seg) - n:], Cq[len(seg) - n:]
        else:
            bb = _backbone(P, Nq, Cq)
            n, w = _clash_trim(eng, bb, skip)
            n2 = _pieces_clear(bb, nums, placed)
            w = w if n <= n2 else "a clash with another Structor piece"
            n = min(n, n2)
            P, Nq, Cq = P[:n], Nq[:n], Cq[:n]
        why_c = why_c or (w if n < len(seg) else None)
        if n and (n >= CORRIDOR_PIECE_MIN or k0 == 1 or k0 + n - 1 == m):
            keep.append((k0, P, Nq, Cq))
            placed += [(k0 + t, np.array([Nq[t], P[t], Cq[t]])) for t in range(n)]
    keep.sort(key=lambda t: t[0])
    if not keep:
        return dict(ok=False, why=why_c or "no Structor run in the corridor clears the model",
                    seconds=round(time.perf_counter() - t0, 3))
    ra, rb = mb._res_rows(eng, a), mb._res_rows(eng, b)
    if int(rb[0]) != int(ra[-1]) + 1:
        return dict(ok=False, why="the gap's anchors are not neighbours in the model's order", seconds=round(time.perf_counter() - t0, 3))
    em = eng.edited_model(np.float64)
    A0, B0 = mv.subset(em, ra), mv.subset(em, rb)
    na_, nb_ = list(np.asarray(A0.name).astype(str)), list(np.asarray(B0.name).astype(str))
    ata, atb = eng.T.res_atoms[a], eng.T.res_atoms[b]
    na = _num(eng, a)
    bfac = float(np.median(eng.b[ra]))
    new = []
    for k0, P, Nq, Cq in keep:
        bb = _backbone(P, Nq, Cq)
        if k0 == 1:                                            # (joined to anchor a: its C / O set by the peptide)
            cc, nn, o = _junction(eng.x[ata["CA"]], eng.x[ata["C"]], P[0], bb[0][0])
            bb[0][0] = nn
            sel = [q for q, x in enumerate(na_) if x != "OXT"]
            A0, na_ = mv.subset(A0, np.asarray(sel, np.int64)), [na_[q] for q in sel]
            A0.xyz[na_.index("C")] = cc
            if "O" in na_:
                A0.xyz[na_.index("O")] = o
        if k0 + len(P) - 1 == m:                               # (joined to anchor b: its N set by the peptide)
            cc2, nn2, o2 = _junction(P[-1], bb[-1][2], eng.x[atb["CA"]], eng.x[atb["N"]])
            bb[-1][2], bb[-1][3] = cc2, o2
            B0.xyz[nb_.index("N")] = nn2
        new += [mb._typed(T3[k0 - 1 + t], bb[t], ch, na + k0 + t, bfac) for t in range(len(P))]
    n_new = len(new)
    d = dict(a0=int(ra[0]), n_old=int(len(ra) + len(rb)), new=cat_models([A0] + new + [B0]))
    moving = list(range(a, a + n_new + 2))
    moving += [x for x, y in ((a - 1, a - 1), (a + n_new + 2, b + 1)) if _in_chain(eng, y, ch)]
    why = {}
    out = _apply_refine(prj, j, eng, d, moving, f"build here: Structor on the corridor, {n_new} residues of {ch} {na + 1}-{na + m}",
                        check=lambda e: _backbone_clash(e, list(range(a + 1, a + 1 + n_new)), why) is None)
    if out is None:
        return dict(ok=False, why=f"the refined corridor backbone clashes with the model ({why.get('text')})",
                    seconds=round(time.perf_counter() - t0, 3))
    have = [k for k0, P, _, _ in keep for k in range(k0, k0 + len(P))]
    holes, k = [], 1
    while k <= m:                                              # (the holes between pieces, anchors at 0 and m + 1)
        if k in have:
            k += 1
            continue
        k1 = k
        while k1 + 1 <= m and k1 + 1 not in have:
            k1 += 1
        holes.append((k, k1))
        k = k1 + 1
    filled = 0
    for h0, h1 in holes:
        if h1 - h0 + 1 > CLOSE_LEFT:
            continue
        r0 = _index_of(eng, ch, na + h0 - 1)
        if r0 is None:
            continue
        try:
            out = _fill_kept(prj, j, eng, r0, str(part["types"])[h0 - 1:h1], f"build here: Fill gap {ch} {na + h0}-{na + h1}")
        except ValueError:
            continue
        filled += (h1 - h0 + 1) - int(out.get("remaining") or 0)
    me = _measure(eng, ch, na + 1, na + m)
    left = next((t for t in range(m) if _index_of(eng, ch, na + 1 + t) is None), m)
    right = next((t for t in range(m) if _index_of(eng, ch, na + m - t) is None), m)
    return dict(ok=True, why=None, how="corridor (pieces)" + (" + Fill gap" if filled else ""), measure=me,
                built=int(me["built"]), left=int(left), right=int(right), pieces=len(keep),
                seconds=round(time.perf_counter() - t0, 3))


def _better(x: dict, y: dict) -> bool:
    """Measure x better than y: closed, then all built, then fewer clashes, then the backbone's map (by > 0.05)."""
    kx = (x.get("closed", False), x.get("built", 0), -x.get("clashes", 0))
    ky = (y.get("closed", False), y.get("built", 0), -y.get("clashes", 0))
    if kx != ky:
        return kx > ky
    return (x.get("z") or -9) > (y.get("z") or -9) + 0.05 or (x.get("z") or -9) >= (y.get("z") or -9) - 0.05


def _one_undo(j, eng, n0: int, what: str):
    """The edits accepted since the edit count n0 made one history entry (a group: one Ctrl+Z), the state saved."""
    from . import modelzone as mz
    k = eng.edit_count() - int(n0)
    if k < 2 or k > len(eng.history):
        return
    parts = eng.history[-k:]
    del eng.history[-k:]
    g = dict(kind="group", parts=parts, what=what)
    if any("map" in q for q in parts):
        g["map"] = next(q["map"] for q in reversed(parts) if "map" in q)
    eng.history.append(g)
    if j is not None and getattr(j, "data_path", None):
        mz.save_state(j, eng)


def _fill_kept(prj, j, eng, r0: int, types: str, what: str) -> dict:
    """Fill gap at the break next to r0 (types one-letter) run on a trial copy of the engine, then kept as one edit
    (applied, persisted) unless it placed every residue and left the junction open (C - N > FILL_OPEN_A: the residues
    forced to a wrong place) - then nothing is kept, on the model or on disk, and remaining is the whole hole.
    ValueError as fill_gap's."""
    from . import modelstretch as ms
    from . import modelzone as mz
    trial = _gap_trial(eng)
    out = ms.fill_gap(None, None, trial, int(r0), "", types, False)
    cn = out.get("c_n_a")
    if not out.get("closed") and not int(out.get("remaining") or 0) and (cn is None or cn > FILL_OPEN_A):
        return dict(out, remaining=len(types), built_n=0, built_c=0, closed=False, c_n_a=None, taken_back=True,
                    trial_c_n_a=cn)
    if trial.history:
        entry = dict(kind="group", parts=trial.history, what=what, map=eng.map_tag())
        changed = eng._do(entry, "after")["changed"]
        eng.history.append(entry)
        eng._fold()
        eng.future.clear()
        saved = mz.persist(j, eng, dict(changed=changed, what=what), "accept")
        if "autosaved" in saved:
            out = dict(out, autosaved=saved["autosaved"])
    return out


def _gap_trial(eng):
    """Share the map and initial topology while keeping trial edits off the live model and disk."""
    from copy import copy, deepcopy

    trial = copy(eng)
    trial.x, trial.b = eng.x.copy(), eng.b.copy()
    trial.occ, trial.alt = eng.occ.copy(), eng.alt.copy()
    trial.history, trial.future, trial.left = [], [], []
    trial.base_model = None
    trial.folded = 0
    trial.pins = eng.pins.copy()
    trial.restr = deepcopy(eng.restr)
    trial.cc = trial.checks = trial.rechecks = trial._cc_backlog = None
    trial.warming = False
    trial.on_change = trial._cc_change
    trial.edit_path = None
    trial.trace_deltas = False
    trial._trial = True
    return trial


def build_part(prj, j, eng, part: dict, sequence: str, radius: float = RADIUS_A, step: int = STEP,
               zone: float = BUILT_ZONE_A, compare: bool = True, deadline: float = float("inf")) -> dict:
    """One missing part: an end by the continue loop (grow_step with the sequence until its m residues or a stop); a
    gap by Structor's path (structor_gap) and by Fill gap's growth (modelstretch.fill_gap), the better kept (closed,
    all built, fewer clashes, the backbone's map); neither building: reported. {part, how, structor, fill_gap,
    measure, stopped, seconds}."""
    from . import modelzone as mz
    t0 = time.perf_counter()
    if part["kind"] in ("n_end", "c_end"):
        r, side, left, steps, per = int(part["residue"]), (-1 if part["kind"] == "n_end" else +1), int(part["m"]), 0, []
        stopped, floor, timed_out, saved = None, None, False, {}
        while left > 0 and steps < 60:
            if time.monotonic() >= deadline:
                stopped, timed_out = "Time limit reached.", True
                break
            out = _grow_step_and_close(prj, j, eng, residue=r, side=side, radius=radius, step=step, sequence=sequence, zone=zone,
                            floor=floor, limit=left)
            steps += 1
            if "autosaved" in out:
                saved = dict(autosaved=out["autosaved"])
            floor = out.get("floor", floor)
            per.append(dict(built=out["built"], stopped=out.get("stopped"), seconds=out.get("seconds")))
            left -= out["built"]
            if out["built"]:
                r = int(out["end"])
            if out.get("stopped") or not out["built"]:
                stopped = out.get("stopped") or "nothing built"
                break
        result = dict(part=part, how="continue", built=int(part["m"]) - left, stopped=stopped if left else None, per=per,
                      trace=eng.trace(), seconds=round(time.perf_counter() - t0, 3), **eng.where(), **saved)
        if timed_out:
            result["timed_out"] = True
        return result
    why = None if part.get("numbering", True) else part.get("numbering_note") or \
        f"{part['chain']}: the numbers between the gap's ends do not leave its {part['m']} residues: renumber first"
    why = why or _gap_numbers_free(eng, part["chain"], int(part["residue"]), int(part["b"]), int(part["m"]))
    why = why or _gap_anchor_problem(eng, int(part["residue"]), int(part["b"]))
    if why:
        return dict(part=part, how=None, built=0, stopped=why, trace=eng.trace(), seconds=round(time.perf_counter() - t0, 3),
                    **eng.where())
    ch, a = part["chain"], int(part["residue"])
    na = _num(eng, a)
    lo, hi = na + 1, na + int(part["m"])
    structure = _gap_trial(eng)
    sres = structor_gap(None, None, structure, part, radius, zone)
    eng._grow_det = getattr(structure, "_grow_det", None)
    s_meas = sres.get("measure")
    fres, f_meas = None, None
    if compare or not sres["ok"]:
        fill = _gap_trial(eng)
        try:
            fres = mz._handle(None, None, fill, "fill_gap", dict(residue=a, types=part["types"]))
            fres = {k: v for k, v in fres.items() if k in ("built_n", "built_c", "remaining", "closed", "c_n_a", "stopped")}
            f_meas = _measure(fill, ch, lo, hi)
        except ValueError as e:
            fres = dict(error=str(e))
    how, winner = None, None
    if s_meas is not None and (f_meas is None or _better(s_meas, f_meas)):
        how, winner = "structor", structure
    elif f_meas is not None and f_meas["built"]:
        how, winner = "fill_gap", fill
    if winner is not None and winner.history:
        what = f"build missing: {ch} {part['first']}-{part['last']}"
        entry = dict(kind="group", parts=winner.history, what=what, map=eng.map_tag())
        changed = eng._do(entry, "after")["changed"]
        eng.history.append(entry)
        eng._fold()
        eng.future.clear()
        saved = mz.persist(j, eng, dict(changed=changed, what=what), "accept")
    else:
        saved = {}
    me = _measure(eng, ch, lo, hi)
    stopped = None if me["closed"] else ("not closed" if me["built"] == part["m"] else
                                         f"{me['built']} of {part['m']} built" if me["built"] else "nothing built")
    return dict(part=part, how=how, built=me["built"], measure=me, structor=dict(sres, measure=s_meas), fill_gap=dict(fres or {},
                measure=f_meas), stopped=stopped, trace=eng.trace(), seconds=round(time.perf_counter() - t0, 3), **eng.where(),
                **({"autosaved": saved["autosaved"]} if "autosaved" in saved else {}))


def build_missing(prj, j, eng, sequence: str, which="all", radius: float = RADIUS_A, step: int = STEP,
                  zone: float = BUILT_ZONE_A, compare: bool = True, chain: str | None = None,
                  deadline: float = float("inf")) -> dict:
    """Build missing parts: the parts (missing_parts) by key (which: a key, a list of keys, or "all"), each by
    build_part; the list made again after each part (indices change). Stop at the deadline between parts or end
    steps so a long build returns the trace and history of the edits it already saved."""
    if eng.live is not None or eng.pending is not None or eng.build_open is not None:
        raise ValueError("a refinement is running: accept or reject it first")
    keys = None if which in ("all", None, "") else ([which] if isinstance(which, str) else list(which))
    done, tried, timed_out, saved = [], set(), False, {}
    t0 = time.perf_counter()
    while True:
        parts = [p for p in missing_parts(eng, sequence, chain)["parts"] if p["key"] not in tried and (keys is None or p["key"] in keys)]
        if not parts:
            break
        if time.monotonic() >= deadline:
            timed_out = True
            break
        p = parts[0]
        tried.add(p["key"])
        res = build_part(prj, j, eng, p, sequence, radius, step, zone, compare, deadline=deadline)
        res.pop("trace", None)
        if "autosaved" in res:                 # (the newest model files: the page's download links)
            saved = dict(autosaved=res.pop("autosaved"))
        timed_out = res.pop("timed_out", False)
        done.append({k: v for k, v in res.items() if k not in ("edits", "folded", "redo", "pending", "live", "pins", "topo",
                                                              "atoms_now", "map_target")})
        if timed_out:
            break
    left = missing_parts(eng, sequence, chain)["parts"]
    out = dict(done=done, left=left, trace=eng.trace(), seconds=round(time.perf_counter() - t0, 3), **saved)
    if timed_out:
        out["timed_out"] = True
    out.update(eng.where())
    n = sum(int(d.get("built") or 0) for d in done)
    if n:
        _audit(prj, j, "build missing parts", n, [dict(part=(d.get("part") or {}).get("key"), how=d.get("how"),
                                                      built=d.get("built")) for d in done])
    return out


def _audit(prj, j, tool: str, built: int, parts=None):
    """The audit trail's entry for residues the editor built and kept (model.residues_built)."""
    if prj is None or not hasattr(prj, "_db"):
        return
    from . import audit
    audit.record(prj, "model.residues_built", getattr(j, "id", None), source=getattr(j, "name", str(j)), tool=tool,
                 residues=int(built), **({} if parts is None else dict(parts=parts)))
