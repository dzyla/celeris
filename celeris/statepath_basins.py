# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""StatePathway (statepath.py), states and routes on the grid: basins by seeds or persistence, their saddles and
significance over replicas, the tree of distances and the route through the states."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "statepath")          # (this file's code runs in statepath's namespace: modparts.include)

import numpy as np

from .statepath_grid import G_CAP, Grid, Groups, SMOOTH_CANDIDATES, deconvolve, free_energy, histograms


def _minima(w: np.ndarray, min_barrier: float, min_population: float) -> list:
    """Grid points of the basins' minima (persistence, then the population / barrier floor without errors)."""
    G = free_energy(w)
    lab = significant_basins(w, G, persistence_basins(G, min_barrier)["labels"], None, None, min_barrier,
                             min_population, log=lambda *a, **k: None)
    nb = int(lab.max()) + 1 if (lab >= 0).any() else 0
    return [int(x) for x in basin_stats(w, G, lab, nb)["argmin"]] if nb else []


def reproducible_smoothing(grid: Grid, z: np.ndarray, groups: Groups, half: np.ndarray, start: float, iters: int,
                           min_barrier: float, min_population: float, candidates=SMOOTH_CANDIDATES,
                           tol_points: float = 0.0) -> dict:
    """The least smoothing, at or above the cross-validated one (start), at which the two halves, each fitted alone,
    find the same basins as all the particles together (as many, minima within tol_points grid points - default 6 %
    of the grid). The held-out likelihood alone kept the fine structure of a thin valley, where the minima along it
    are noise: one state came out as several. Returns {smooth, trials}; the largest candidate when none agrees."""
    tol = tol_points or max(2.0, 0.06 * max(grid.n))
    pts = np.array(np.unravel_index(np.arange(int(np.prod(grid.n))), tuple(grid.n))).T
    hs = [histograms(grid, z, groups, (np.asarray(half) == h).astype(np.float64)) for h in (0, 1)]
    full = hs[0] + hs[1]
    rows = []
    cands = [c for c in candidates if c >= start] or [max(candidates)]
    for s in cands:
        mins = [_minima(deconvolve(h, groups, s, iters), min_barrier, min_population) for h in (full, hs[0], hs[1])]
        same = len(mins[0]) == len(mins[1]) == len(mins[2])
        far = None                      # the largest distance of a minimum to its nearest in the other fit (grid points)
        if same and mins[0]:
            for hm in mins[1:]:
                d = np.sqrt(((pts[mins[0]][:, None, :] - pts[hm][None, :, :]) ** 2).sum(2))
                far = max(far or 0.0, float(d.min(1).max()), float(d.min(0).max()))
                same &= bool((d.min(1) <= tol).all() and (d.min(0) <= tol).all())
        rows.append(dict(smooth=float(s), basins=[len(m) for m in mins], agree=bool(same), tol=float(tol),
                         **({"distance": round(far, 2)} if far is not None else {})))
        if same:
            return dict(smooth=float(s), trials=rows)
    return dict(smooth=float(cands[-1]), trials=rows, agreed=False)


# ================================================================================================ basins
def _neighbour_offsets(shape, diagonal: bool = False) -> list:
    d = len(shape)
    offs = []
    import itertools
    for o in itertools.product((-1, 0, 1), repeat=d):
        if all(x == 0 for x in o):
            continue
        if not diagonal and sum(abs(x) for x in o) != 1:
            continue
        offs.append(np.array(o))
    return offs


def _neighbours(flat: int, shape, offs) -> list:
    idx = np.array(np.unravel_index(flat, shape))
    out = []
    for o in offs:
        q = idx + o
        if np.all(q >= 0) and np.all(q < np.array(shape)):
            out.append(int(np.ravel_multi_index(tuple(q), shape)))
    return out


def _neighbour_table(shape) -> list:
    """Per flat grid index its face neighbours' flat indices (lists, for the flooding loops)."""
    shape = tuple(int(x) for x in shape)
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    cols = []
    for ax in range(len(shape)):
        for s_ in (-1, 1):
            nb = np.full(shape, -1, np.int64)
            dst = [slice(None)] * len(shape)
            src = [slice(None)] * len(shape)
            if s_ == 1:
                dst[ax], src[ax] = slice(0, -1), slice(1, None)
            else:
                dst[ax], src[ax] = slice(1, None), slice(0, -1)
            nb[tuple(dst)] = idx[tuple(src)]
            cols.append(nb.ravel())
    t = np.stack(cols, 1)
    return [[int(q) for q in row if q >= 0] for row in t]


_NBR_CACHE: dict = {}
_OFF_CACHE: dict = {}


def _offset_table(shape) -> list:
    """Per flat grid index its face neighbours' flat indices in _neighbours' order (one table per grid shape, kept:
    persistence_basins asked _neighbours point by point, 0.7 s of a 32^3 grid's 0.75 s)."""
    shape = tuple(int(x) for x in shape)
    if shape not in _OFF_CACHE:
        _OFF_CACHE.clear()
        idx = np.indices(shape).reshape(len(shape), -1)
        cols = []
        for o in _neighbour_offsets(shape):
            q = idx + o[:, None]
            ok = np.all((q >= 0) & (q < np.array(shape)[:, None]), 0)
            cols.append(np.where(ok, np.ravel_multi_index(tuple(np.clip(q, 0, np.array(shape)[:, None] - 1)), shape), -1))
        _OFF_CACHE[shape] = [[int(q) for q in row if q >= 0] for row in np.stack(cols, 1)]
    return _OFF_CACHE[shape]


def seeded_basins(G: np.ndarray, seeds, cap: float = G_CAP) -> np.ndarray:
    """Labels of G's grid points by flooding from given minima (flat indices, basin k from seeds[k]): each point joins
    the basin it reaches over the lowest pass (priority flood at water level max(G), Meyer's marker watershed), so the
    boundary between two basins lies on G's own lowest pass between their seeds - the saddle of THIS G, wherever it
    is. Points at or above cap stay -1. Used to re-find every bootstrap replica's and half set's boundaries (frozen
    labels would keep the full fit's saddle and leave the boundary's own uncertainty out of the errors)."""
    import heapq
    shape = tuple(G.shape)
    if shape not in _NBR_CACHE:
        _NBR_CACHE.clear()
        _NBR_CACHE[shape] = _neighbour_table(shape)
    nbr = _NBR_CACHE[shape]
    flat = np.minimum(np.nan_to_num(G.ravel(), nan=cap, posinf=cap), cap).tolist()
    lab = [-1] * len(flat)
    heap = []
    for k, sd in enumerate(seeds):
        sd = int(sd)
        if 0 <= sd < len(flat) and lab[sd] < 0:
            lab[sd] = k
            heap.append((flat[sd], sd))
    heapq.heapify(heap)
    while heap:
        g, p = heapq.heappop(heap)
        k = lab[p]
        for q in nbr[p]:
            if lab[q] < 0 and flat[q] < cap:
                lab[q] = k
                heapq.heappush(heap, (max(flat[q], g), q))
    return np.asarray(lab, np.int64).reshape(shape)


def ambiguous_region(G: np.ndarray, labels: np.ndarray, a: int, b: int, saddle: int, within_kt: float) -> np.ndarray:
    """Flat indices of the points of basins a and b within within_kt of their saddle's free energy and joined to the
    saddle through such points: where the boundary could equally lie (a flat ridge makes this region wide). Its mass
    moved to either side bounds how far the boundary's placement alone can move the two populations."""
    shape = tuple(G.shape)
    if shape not in _NBR_CACHE:
        _NBR_CACHE.clear()
        _NBR_CACHE[shape] = _neighbour_table(shape)
    nbr = _NBR_CACHE[shape]
    flat, lab = G.ravel(), labels.ravel()
    floor = float(flat[saddle]) - float(within_kt)
    seen = {int(saddle)}
    todo = [int(saddle)]
    while todo:
        p = todo.pop()
        for q in nbr[p]:
            if q not in seen and lab[q] in (a, b) and flat[q] >= floor:
                seen.add(q)
                todo.append(q)
    return np.fromiter(seen, np.int64)


def persistence_basins(G: np.ndarray, min_barrier: float = 0.5, cap: float = G_CAP) -> dict:
    """Basins of G by persistence (points in increasing G; a new minimum starts a basin; where two basins meet, the
    one with the higher minimum is merged into the other when its barrier there is below min_barrier). Points at or
    above the cap stay unassigned (-1). Returns labels (shape of G, basin index or -1), minima (flat index per basin),
    saddles {(a, b): (G, flat index)} - the lowest point where basins a and b meet."""
    shape = tuple(int(x) for x in G.shape)
    flat = G.ravel()
    nbr = _offset_table(shape)
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    lab = np.full(flat.size, -1, np.int64)
    minv = {}
    raw_saddles = []
    for p in np.argsort(flat, kind="stable"):
        p = int(p)
        if flat[p] >= cap:
            break
        roots = set()
        for q in nbr[p]:
            if lab[q] >= 0:
                roots.add(find(int(lab[q])))
        if not roots:
            parent[p] = p
            minv[p] = flat[p]
            lab[p] = p
            continue
        rs = sorted(roots, key=lambda r: minv[r])
        keep = rs[0]
        lab[p] = keep
        for r in rs[1:]:
            if flat[p] - minv[r] < min_barrier:
                parent[r] = keep
            else:
                raw_saddles.append((float(flat[p]), p, keep, r))
    roots = sorted({find(int(x)) for x in lab if x >= 0}, key=lambda r: minv[r])
    rid = {r: k for k, r in enumerate(roots)}
    labels = np.array([rid[find(int(x))] if x >= 0 else -1 for x in lab], np.int64).reshape(shape)
    saddles = {}
    for g, p, a, b in raw_saddles:
        a, b = rid[find(a)], rid[find(b)]
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        if key not in saddles or g < saddles[key][0]:
            saddles[key] = (g, p)
    minima = [int(r) for r in roots]
    return dict(labels=labels, minima=minima, saddles=saddles)


def basin_saddles(G: np.ndarray, labels: np.ndarray) -> dict:
    """{(a, b): (G, flat index)}: for every pair of neighbouring basins the lowest of the two points of each touching
    pair of grid points (the boundary's lowest pass), from the labels."""
    shape = G.shape
    out = {}
    for ax in range(G.ndim):
        sl_a = [slice(None)] * G.ndim
        sl_b = [slice(None)] * G.ndim
        sl_a[ax] = slice(0, -1)
        sl_b[ax] = slice(1, None)
        la, lb = labels[tuple(sl_a)], labels[tuple(sl_b)]
        ga, gb = G[tuple(sl_a)], G[tuple(sl_b)]
        m = (la >= 0) & (lb >= 0) & (la != lb)
        if not m.any():
            continue
        idx_a = np.ravel_multi_index(np.nonzero(m), la.shape)
        coords = np.array(np.unravel_index(idx_a, la.shape))
        cb = coords.copy()
        cb[ax] += 1
        fa = np.ravel_multi_index(tuple(coords), shape)
        fb = np.ravel_multi_index(tuple(cb), shape)
        hv = np.maximum(ga[m], gb[m])
        pv = np.where(ga[m] >= gb[m], fa, fb)
        for a, b, h, p in zip(la[m], lb[m], hv, pv):
            key = (int(min(a, b)), int(max(a, b)))
            if key not in out or h < out[key][0]:
                out[key] = (float(h), int(p))
    return out


def basin_stats(w: np.ndarray, G: np.ndarray, labels: np.ndarray, nb: int) -> dict:
    flat_w, flat_g, flat_l = w.ravel(), G.ravel(), labels.ravel()
    pop = np.array([flat_w[flat_l == k].sum() for k in range(nb)])
    gmin = np.array([flat_g[flat_l == k].min() if (flat_l == k).any() else np.inf for k in range(nb)])
    argmin = np.array([np.flatnonzero(flat_l == k)[np.argmin(flat_g[flat_l == k])] if (flat_l == k).any() else -1
                       for k in range(nb)])
    return dict(pop=pop, gmin=gmin, argmin=argmin)


def relabel(labels: np.ndarray, mapping: dict) -> np.ndarray:
    out = labels.copy()
    for a, b in mapping.items():
        out[labels == a] = b
    keep = sorted({int(x) for x in np.unique(out) if x >= 0})
    rid = {k: i for i, k in enumerate(keep)}
    res = np.full_like(out, -1)
    for k, i in rid.items():
        res[out == k] = i
    return res


def _replica_barriers(G_r: np.ndarray, seeds) -> dict:
    """{((a, b), k): barrier from basin k over its saddle with its neighbour} in a replica's own landscape G_r, its
    basins flooded from the seeds (seeded_basins)."""
    lab = seeded_basins(G_r, seeds)
    flat, fl = G_r.ravel(), lab.ravel()
    gmin = {}
    for k in range(len(seeds)):
        m = fl == k
        gmin[k] = float(flat[m].min()) if m.any() else np.nan
    out = {}
    for (a, b), (g, _p) in basin_saddles(G_r, lab).items():
        out[((a, b), a)] = float(g) - gmin[a]
        out[((a, b), b)] = float(g) - gmin[b]
    return out


def significant_basins(w: np.ndarray, G: np.ndarray, labels: np.ndarray, G_boot: np.ndarray | None,
                       w_boot: np.ndarray | None, min_barrier: float, min_population: float, z_sig: float = 2.0,
                       log=print, G_half=None) -> np.ndarray:
    """Merge basins until every one holds >= min_population of the density and the barrier to its lowest neighbour
    (saddle - its minimum) is >= min_barrier and >= z_sig x that barrier's error (the larger of its bootstrap sd and
    half the difference between the two half sets' barriers, each half fitted on its own; in every replica and half
    the barrier is read at ITS OWN saddle, the basins flooded from the current minima: `seeded_basins`). The weakest
    offender goes first, into the neighbour across its lowest saddle; a basin with no neighbour (an island beyond the
    free-energy cap) below min_population is dropped (its points unassigned)."""
    labels = labels.copy()
    while True:
        nb = int(labels.max()) + 1
        if nb <= 1:
            return labels
        sad = basin_saddles(G, labels)
        st = basin_stats(w, G, labels, nb)
        reps_b = [_replica_barriers(gb, st["argmin"]) for gb in (G_boot if G_boot is not None else [])]
        reps_h = [_replica_barriers(gh, st["argmin"]) for gh in (G_half if G_half is not None else [])]
        worst, worst_score, into = None, None, None
        for k in range(nb):
            nbrs = [(v[0], (a if b == k else b), v[1]) for (a, b), v in sad.items() if k in (a, b)]
            if not nbrs:
                if st["pop"][k] < min_population:
                    score = (st["pop"][k] - min_population) * 50.0
                    if worst_score is None or score < worst_score:
                        worst, worst_score, into = k, score, -1
                continue
            gs, other, sp = min(nbrs)
            barrier = gs - st["gmin"][k]
            key_ = (min(k, other), max(k, other))
            bb = np.array([r.get((key_, k), np.nan) for r in reps_b], float)
            sd = float(np.nanstd(bb)) if np.isfinite(bb).sum() > 1 else 0.0
            if len(reps_h) == 2:
                bh = [r.get((key_, k), np.nan) for r in reps_h]
                if all(np.isfinite(bh)):
                    sd = max(sd, 0.5 * abs(bh[0] - bh[1]))
            thr = max(min_barrier, z_sig * sd)
            score = min(barrier - thr, (st["pop"][k] - min_population) * 50.0)
            if score < 0 and (worst_score is None or score < worst_score):
                worst, worst_score, into = k, score, other
        if worst is None:
            return labels
        log(f"[pathway] basin merged: {worst} into {into} (barrier or population below the threshold)")
        labels = relabel(labels, {worst: into})


# ================================================================================================ paths
def distance_tree(points) -> list:
    """Minimum spanning tree of the states by the Euclidean distance between their points in the latent space (Prim;
    ties to the lower index): [(a, b, distance)] with a < b, in the order the edges join the tree."""
    P = np.asarray(points, np.float64)
    nb = len(P)
    if nb < 2:
        return []
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    inside = np.zeros(nb, bool)
    inside[0] = True
    best = D[0].copy()
    near = np.zeros(nb, int)
    out = []
    for _ in range(nb - 1):
        k = int(np.argmin(np.where(inside, np.inf, best)))
        a, b = sorted((int(near[k]), k))
        out.append((a, b, float(D[a, b])))
        inside[k] = True
        closer = ~inside & (D[k] < best)
        best[closer] = D[k][closer]
        near[closer] = k
    return out


def straight_path(p0, p1, grid: Grid) -> np.ndarray:
    """Points on the straight line from p0 to p1 in the latent space, (m, d): one per grid step along the axis that
    crosses the most grid steps (as a path through neighbouring grid points needs), at least the two ends."""
    p0, p1 = np.asarray(p0, np.float64), np.asarray(p1, np.float64)
    steps = np.abs(p1 - p0) / np.asarray(grid.step, np.float64)
    m = max(2, int(np.ceil(float(steps.max()) - 1e-9)) + 1)
    t = np.linspace(0.0, 1.0, m)
    return p0[None] + t[:, None] * (p1 - p0)[None]


def parse_route_order(text: str) -> list:
    """`route_order` as state numbers (1-based): "2, 1, 3" -> [2, 1, 3]; empty -> []. At least two states, none
    twice."""
    t = (text or "").replace(";", ",").replace("-", ",").strip()
    if not t:
        return []
    try:
        out = [int(x) for x in t.replace(",", " ").split()]
    except ValueError:
        raise ValueError(f"route_order {text!r}: state numbers separated by commas, e.g. 2, 1, 3") from None
    if len(out) < 2 or min(out) < 1 or len(set(out)) != len(out):
        raise ValueError(f"route_order {text!r}: two or more different state numbers (1, 2, ...)")
    return out


def connect(grid: Grid, G: np.ndarray, centres, gmin, route_order: list | None = None) -> dict:
    """Which states are connected and the route through them, from the states' centres (latent coordinates) alone:
    the minimum spanning tree of their Euclidean distances (`distance_tree`), or route_order (state numbers, 1-based;
    consecutive states connected) when every number in it is a state. The route between two connected states is the
    straight line between their centres (`straight_path`). G (on the grid) is only read along the lines: per connection
    its highest value, where it lies and its rise above each state's minimum (gmin); it changes neither the connections
    nor the route. Returns tree [{a, b, distance, G_kT, point, barrier_from_a_kT, barrier_from_b_kT}], order (the
    states along the tree when it is a chain, else None), main_route, frames (state / between), path (points),
    route_source ("distance" or "order") and route_note (why route_order was not used, else None)."""
    cen = np.asarray(centres, np.float64).reshape(-1, grid.d)
    nb = len(cen)
    Gf = np.asarray(G, np.float64).ravel()
    main, note = None, None
    if route_order and nb:
        bad = [x for x in route_order if not 1 <= int(x) <= nb]
        if bad:
            note = (f"route_order names state{'s' if len(bad) > 1 else ''} {', '.join(map(str, bad))}, but the "
                    f"landscape has {nb} state{'s' if nb != 1 else ''}: the states are connected by distance")
        else:
            main = [int(x) - 1 for x in route_order]
    source = "order" if main is not None else "distance"
    if main is not None:
        edges = [(min(a, b), max(a, b), float(np.sqrt(((cen[a] - cen[b]) ** 2).sum()))) for a, b in zip(main, main[1:])]
        order = list(main)
    else:
        edges = distance_tree(cen)
        order = chain_order(nb, edges) if nb else None
        main = order if order is not None else (longest_chain(nb, edges) if nb else [])

    def along(a, b):
        seg = straight_path(cen[a], cen[b], grid)
        gs = Gf[grid.index(seg)]
        top = int(np.argmax(gs))
        return seg, gs, top
    tree = []
    for a, b, dist in edges:
        seg, gs, top = along(a, b)
        tree.append(dict(a=a, b=b, distance=dist, G_kT=float(gs[top]), point=[float(x) for x in seg[top]],
                         barrier_from_a_kT=float(gs[top] - gmin[a]), barrier_from_b_kT=float(gs[top] - gmin[b])))
    path, frames = [], []
    for i, k in enumerate(main):
        if i:
            a = main[i - 1]
            seg, gs, top = along(a, k)
            path += [q.tolist() for q in (seg if not path else seg[1:])]
            frames.append(dict(kind="between", between=[a, k], point=[float(x) for x in seg[top]], G_kT=float(gs[top])))
        frames.append(dict(kind="state", state=k, point=[float(x) for x in cen[k]]))
    return dict(tree=tree, order=order, main_route=main, frames=frames, path=path, route_source=source,
                route_note=note)


def chain_order(nb: int, edges: list) -> list | None:
    """The basins in order along the tree when it is a chain (every degree <= 2, connected), else None."""
    if nb == 1:
        return [0]
    deg = np.zeros(nb, int)
    nbr = {k: [] for k in range(nb)}
    for a, b, *_ in edges:
        deg[a] += 1
        deg[b] += 1
        nbr[a].append(b)
        nbr[b].append(a)
    if len(edges) != nb - 1 or deg.max() > 2:
        return None
    ends = [k for k in range(nb) if deg[k] == 1]
    start = min(ends)
    order, prev = [start], None
    while len(order) < nb:
        cur = order[-1]
        nxt = [x for x in nbr[cur] if x != prev]
        prev = cur
        order.append(nxt[0])
    return order


def longest_chain(nb: int, edges: list) -> list:
    """The longest path (in basins) through the tree: the main route when the tree branches."""
    nbr = {k: [] for k in range(nb)}
    for a, b, *_ in edges:
        nbr[a].append(b)
        nbr[b].append(a)

    def far(s):
        dist, prev, todo = {s: 0}, {s: None}, [s]
        while todo:
            c = todo.pop()
            for x in nbr[c]:
                if x not in dist:
                    dist[x], prev[x] = dist[c] + 1, c
                    todo.append(x)
        e = max(dist, key=dist.get)
        p, out = e, []
        while p is not None:
            out.append(p)
            p = prev[p]
        return e, out[::-1]
    a, _ = far(0)
    _, path = far(a)
    return path
