# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fragments fitted into a map (Model from sequence, seqmodel.py): rigid domains of predicted structures
(fragments.py) placed one at a time, the map explained by each placement taken out before the next.

    r = place_fragments(frags, vol, apix, res_a, order="joint")      # frags: [{key, model, copies, n_res, ...}]
    r["placements"]   [{frag, R, T, cc, z, gap, chain, source, xyz (placed atoms, map frame)}], r["unplaced"], ...

Every fragment is searched as FitModel searches a model (modelfit.global_search: super-Fibonacci rotations x FFT
local correlation, then local refinement of the best peaks at the search resolution); a candidate placement's z is
FitModel's: its refined correlation above the median of the per-rotation search scores, in their MAD (sigma), and its
gap the z above the best rival placement of the same fragment that overlaps it nowhere (for a fragment with k copies
still to place: the k-th rival - the others may be copies). Accepted placements are taken out of the map (modelfit
._masked: their atoms' surroundings set to the solvent level) and the candidates of the other fragments re-checked:
dropped when they overlap a placement (C-alphas within CLASH_A, share > MAX_OVERLAP), re-scored in the masked map
when they lie next to it, searched again in the masked map when none is left.

Orders (`order`):
  sequential  fixed order - largest fragment first (copies in turn) - each placed at its best remaining candidate
              when that passes z_min and gap_min, else left out; never revisited;
  pursuit     greedy over all fragments (matching pursuit, Mallat & Zhang 1993): each round the single best candidate
              of any fragment that passes z_min and gap_min is accepted, the map masked, the rest re-scored, until
              none passes;
  joint       pursuit, then (1) the placed domains assigned to chains (links between sequence neighbours: the end of
              one domain and the start of the next within reach of the residues between, LINK_A per residue;
              Hungarian assignment per neighbour pair), (2) a fragment missing next to a placed neighbour searched again
              only where the link allows (a sphere about the neighbour's end) with the lower z_link, (3) all
              placements refined together at the map's resolution with the links as springs and C-alpha clashes
              penalised (CLASH_A);
  assign      every fragment's candidates scored by search z plus a registration z (does the side-chain density follow
              the fragment's sequence: fragassign.py), one set chosen for all fragments by an integer programme (no
              overlaps, sequence neighbours of one chain within link reach), then joint's steps (2) - with the
              registration test - and (3).
Hand: the largest HAND_FRAGMENTS fragments are searched in the map and in its mirror image; the hand with the larger
sum of their best z is used for every fragment (both sums reported).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import modelfit as mf

ORDERS = ("sequential", "pursuit", "joint", "assign")
CLASH_A = mf.CLASH_A
MAX_OVERLAP = mf.MAX_OVERLAP
LINK_A = 3.8             # the most a residue between two linked domain ends spans (A, a fully extended chain)
LINK_SLACK_A = 4.0       # ... plus this (the ends' own placement error)
Z_MIN = 5.0              # a placement is accepted at this z (sigmas of the search's per-rotation scores) ...
GAP_MIN = 1.0            # ... standing this many sigmas above its best rival that is not a copy
Z_LINK = 3.0             # joint: a fragment searched where its placed sequence neighbour lets it lie
HAND_FRAGMENTS = 3       # fragments searched in both hands
MIN_FREE = 50            # fragments smaller than this (residues) are placed only next to a placed sequence neighbour
                         # (joint's link searches): a helix or a hairpin fits anywhere (gamma-secretase: a 26-residue
                         # fragment of APH-1A at z 6.2, gap 3.8, 50 A from its place)
NEAR_A = 6.0             # a candidate this close (C-alphas) to a new placement is re-scored in the masked map
MASK_A = mf.MASK_A
IN_DENSITY_SD = 1.0      # a placement must lie in density: of its envelope points (the model map above the level
IN_DENSITY_SHARE = 0.4   # enclosing 1.5 x its volume) at least this share above the map's mean + this many sd at the
                         # search resolution (a fragment refined onto noise at the box edge scored z 12.9 in a synthetic
                         # map, above the true domains' 11.7 and 7.6)
SEARCH_RES_A = (5.0, 8.0)
MATE_A = 3.0             # a candidate within this (C-alpha chamfer, A) of a symmetry copy of another is its mate


def search_resolution(res_a: float) -> float:
    """The searches' resolution: 1.5 x the map's, within SEARCH_RES_A (5 - 8 A; never finer than the map). FitModel's 8 A
    loses helical membrane subunits: APH-1A (204 residues, 7 helices) in gamma-secretase's 3.4 A map (EMD-3061) had
    no peak at its place at 8 A (z ~0 everywhere), z 34.7 at 5 A with the next placement at 5.3."""
    return float(min(max(1.5 * float(res_a), SEARCH_RES_A[0]), max(SEARCH_RES_A[1], float(res_a))))


def _dev():
    return mf._dev()


def _quiet(*a, **k):
    pass


# ------------------------------------------------------------------------------------------------- fragments
def prepare(frags: list) -> list:
    """Each fragment's coordinates about its centroid: y (all atoms), ca (C-alphas), its first / last residue's
    C-alpha (for links) and residue range."""
    out = []
    for k, f in enumerate(frags):
        m = f["model"]
        heavy = mf._heavy(m)
        xyz = np.asarray(m.xyz, np.float64)
        c = xyz[heavy].mean(0)
        nm = np.asarray(m.name).astype(str)
        ca_sel = (nm == "CA") & heavy
        num = mf._resnum(m)
        ca_num = num[ca_sel]
        order = np.argsort(ca_num, kind="stable")
        ca = (xyz[ca_sel] - c)[order]
        ca_num = ca_num[order]
        g = dict(f)
        g.update(key=f.get("key", f.get("name", str(k))), idx=k, y=xyz - c, c=c, ca=ca, ca_num=ca_num,
                 first=int(ca_num.min()), last=int(ca_num.max()), copies=int(f.get("copies", 1) or 1),
                 comp=f.get("comp", 0), n_res=int(f.get("n_res", len(ca))))
        g["rad"] = float(np.linalg.norm(ca, axis=1).max()) if len(ca) else 1.0
        out.append(g)
    return out


def _segments(f) -> list:
    """(start, end) residue numbers of a fragment's contiguous runs."""
    n = f["ca_num"]
    if not len(n):
        return []
    cuts = np.flatnonzero(np.diff(n) > 1)
    st = np.concatenate([[0], cuts + 1])
    en = np.concatenate([cuts, [len(n) - 1]])
    return [(int(n[a]), int(n[b])) for a, b in zip(st, en)]


def links_between(frs: list) -> list:
    """Sequence-neighbour links between the fragments of each component: (a, b, end residue of a, start residue of b,
    residues between) for every run of a ending where the next run of the component (another fragment) starts."""
    out = []
    by = {}
    for f in frs:
        by.setdefault(f["comp"], []).append(f)
    for comp, fs in by.items():
        runs = sorted((s, e, f["idx"]) for f in fs for s, e in _segments(f))
        for (s1, e1, a), (s2, e2, b) in zip(runs, runs[1:]):
            if a != b:
                out.append((a, b, e1, s2, s2 - e1))
    return out


def _ca_of(f, num) -> np.ndarray:
    k = int(np.searchsorted(f["ca_num"], num))
    k = min(max(k, 0), len(f["ca_num"]) - 1)
    return f["ca"][k]


def reach(gap: int) -> float:
    return LINK_A * max(1, int(gap)) + LINK_SLACK_A


# ------------------------------------------------------------------------------------------------- searching
class Target:
    """The map in both hands, its masked versions as placements are taken out."""

    def __init__(self, vol, apix: float, res_a: float, search_res_a: float = 0.0, region=None, dev=None, sym=None,
                 log=_quiet):
        from .voltools import flip_hand
        self.dev = dev or _dev()
        V0 = torch.as_tensor(np.asarray(vol, np.float32), device=self.dev)
        self.n = V0.shape[0]
        self.apix = float(apix)
        self.res = max(float(res_a or max(4.0, 3 * apix)), 2.0 * apix)
        self.res_g = max(search_res_a or search_resolution(self.res), self.res)
        self.V = {False: V0, True: flip_hand(V0)}
        self.cur = dict(self.V)
        self.region = None if region is None else torch.as_tensor(np.asarray(region, np.float32), device=self.dev)
        self.caches = {False: {}, True: {}}
        self.round_cache = {False: {}, True: {}}
        self.searches = 0
        self.thr = max(2.0, 0.3 * self.res_g)
        self.sym, self.sym_ops = None, {False: [], True: []}
        self.sym_stated, self.sym_refused = None, None   # a stated point group the map does not hold: its weakest copy's cc
        if sym and str(sym).upper().strip() not in ("C1", "NONE", "AUTO"):
            self.sym_stated = str(sym).upper().strip()
            # the map's point group (RELION frames about the centre voxel; the mirrored map: D S D): a fragment's
            # symmetry mates are copies, not rival sites (a 1-copy Fv in a C3 map: gap 0 to its mates, nothing placed)
            ops = [S for S, _ in mf._symmetry(str(sym), None, self.n, self.apix)[1:]]
            chk = mf.point_group_check(V0, self.apix, ops, self.res_g)
            if chk["used"]:
                D = np.diag([1.0, 1.0, -1.0])
                self.sym = str(sym).upper().strip()
                self.sym_ops = {False: ops, True: [D @ S @ D for S in ops]}
            else:
                self.sym_refused = round(float(chk["cc_min"]), 3)
                log(f"[fragments] the map does not hold {sym} about the box centre (operator copies correlate "
                    f"{chk['cc_min']:.2f} at least, < {mf.SYM_CHECK_CC}): symmetry mates not recognised")

    def mate(self, c, d) -> bool:
        """Does candidate d lie on a symmetry copy of c (the map's point group in c's hand)?"""
        return any(mf.chamfer(c["ca"] @ S.T, d["ca"]) < MATE_A for S in self.sym_ops[c["flipped"]])

    def region_of(self, fl):
        if self.region is None:
            return None
        from .voltools import flip_hand
        return flip_hand(self.region) if fl else self.region

    def mask_out(self, fl, xyz_list):
        """Take placed atoms (A about the centre voxel) out of the current map of this hand."""
        self.cur[fl] = mf._masked(self.cur[fl], self.apix, xyz_list, MASK_A + 0.15 * self.res_g)
        self.round_cache[fl] = {}

    def inside(self, f, c) -> float:
        """The share of a candidate's envelope points in density (IN_DENSITY_SD above the mean of the whole map at the
        search resolution, in the candidate's hand), cached on the candidate."""
        if "inside" not in c:
            L = self.level(f, c["flipped"], masked=False)
            key = ("thr", c["flipped"])
            if key not in self.caches[c["flipped"]]:
                self.caches[c["flipped"]][key] = float(L.V.mean() + IN_DENSITY_SD * L.V.std())
            thr = self.caches[c["flipped"]][key]
            R = torch.as_tensor(c["R"][None], dtype=torch.float32, device=self.dev)
            T = torch.as_tensor(c["T"][None], dtype=torch.float32, device=self.dev)
            with torch.no_grad():
                c["inside"] = float((L.sample(R, T)[0] > thr).float().mean())
        return c["inside"]

    def level(self, f, fl, masked=True, res=None, pixel=0.0):
        res = res or self.res_g
        V = self.cur[fl] if masked else self.V[fl]
        cache = self.round_cache[fl] if masked else self.caches[fl]
        return mf.Level(V, self.apix, f["model"], f["y"], res, pixel_a=pixel, cache=cache)


def _cand(f, R, T, cc, med, sig, fl, source):
    return dict(R=np.asarray(R, np.float64), T=np.asarray(T, np.float64), cc=float(cc),
                z=float((cc - med) / sig) if sig else 0.0, flipped=bool(fl), source=source,
                ca=mf.placed(f["ca"], R, T))


def search(tg: Target, f, fl, region=None, keep: int = 0, source: str = "search", log=_quiet) -> dict:
    """One fragment searched in the current (masked) map of hand fl: {med, sig, cands (refined, distinct, best
    first)}."""
    keep = keep or max(12, 2 * f["copies"] + 6)
    V = tg.cur[fl]
    reg = region if region is not None else tg.region_of(fl)
    g = mf.global_search(V, tg.apix, f["model"], tg.res_g, 0.0, reg, log=log)
    tg.searches += 1
    med, sig = mf._sigma(g["score"])
    pk = mf.peaks(g, keep)
    if not pk:
        return dict(med=med, sig=sig, cands=[], seconds=g["seconds"])
    L = tg.level(f, fl, masked=True)
    R, T, cc, _ = mf.refine(L, np.stack([p[1] for p in pk]), np.stack([p[2] for p in pk]), steps=60)
    cands = []
    for k in np.argsort(-cc):
        c = _cand(f, R[k], T[k], cc[k], med, sig, fl, source)
        if any(mf.chamfer(c["ca"], d["ca"]) < tg.thr for d in cands):
            continue
        cands.append(c)
    return dict(med=med, sig=sig, cands=cands, seconds=g["seconds"])


def _overlaps(a, b) -> bool:
    return max(mf.overlap(a, b), mf.overlap(b, a)) > MAX_OVERLAP


def _min_dist(a, b) -> float:
    from scipy.spatial import cKDTree
    if not len(a) or not len(b):
        return 1e9
    return float(cKDTree(b).query(a)[0].min())


class Pool:
    """Candidates of every fragment in the chosen hand, kept valid as placements are accepted."""

    def __init__(self, tg: Target, frs: list, fl: bool, found: dict, min_free: int = MIN_FREE, log=_quiet, note=None,
                 keep: int = 0):
        self.tg, self.frs, self.fl, self.log, self.keep = tg, frs, fl, log, keep
        self.s = {}
        self.free = {f["idx"]: f["n_res"] >= min_free for f in frs}
        for f in frs:
            if found.get(f["idx"]):
                self.s[f["idx"]] = found[f["idx"]]
            elif self.free[f["idx"]]:
                self.s[f["idx"]] = search(tg, f, fl, keep=keep, log=log)
                if note is not None:
                    note(f, fl, self.s[f["idx"]])
            else:
                self.s[f["idx"]] = dict(med=0.0, sig=1.0, cands=[], small=True)
        self.left = {f["idx"]: f["copies"] for f in frs}
        self.accepted = []

    def valid(self, k) -> list:
        """Candidates overlapping no placement and lying in density (Target.inside)."""
        f = self.frs[k]
        return [c for c in self.s[k]["cands"] if not any(_overlaps(c["ca"], p["ca"]) for p in self.accepted)
                and self.tg.inside(f, c) >= IN_DENSITY_SHARE]

    def top(self, k):
        """The fragment's best valid candidate and its gap (z above the left[k]-th rival that does not overlap it),
        searching again in the masked map when none is left."""
        if self.left[k] <= 0 or not self.free[k]:
            return None, None
        v = self.valid(k)
        if not v:
            f = self.frs[k]
            self.s[k] = search(self.tg, f, self.fl, keep=self.keep, source=f"search after {len(self.accepted)}",
                               log=self.log)
            v = self.valid(k)
            if not v:
                return None, None
        best = v[0]
        rivals, mates = [], []                          # distinct sites: none overlapping the best or each other
        for c in v[1:]:
            if not _overlaps(c["ca"], best["ca"]) and not any(_overlaps(c["ca"], r["ca"]) for r in rivals + mates):
                (mates if self.tg.mate(best, c) else rivals).append(c)
        mates = mates[:len(self.tg.sym_ops[self.fl])]
        if mates and self.accepted:                     # equal sites: the one next to the placements (one Fv, one
            near = [best] + [c for c in mates if c["z"] >= best["z"] - GAP_MIN]     # protomer)
            pick = min(near, key=lambda c: min(_min_dist(c["ca"], p["ca"]) for p in self.accepted))
            if pick is not best:
                mates = [best] + [c for c in mates if c is not pick]
                best = pick
        need = max(1, self.left[k] - len(mates))        # mates are copies, not rival sites
        gap = best["z"] - rivals[need - 1]["z"] if len(rivals) >= need else None
        return best, gap

    def accept(self, k, c, source=None):
        f = self.frs[k]
        p = dict(c, frag=k, key=f["key"], comp=f["comp"], n_res=f["n_res"])
        if source:
            p["source"] = source
        self.accepted.append(p)
        self.left[k] -= 1
        self.tg.mask_out(self.fl, [mf.placed(f["y"][mf._heavy(f["model"])], c["R"], c["T"])])
        # candidates next to the new placement re-scored in the masked map (their density changed)
        for j, st in self.s.items():
            if self.left[j] <= 0:
                continue
            near = [c2 for c2 in st["cands"] if not _overlaps(c2["ca"], p["ca"]) and _min_dist(c2["ca"], p["ca"]) < NEAR_A]
            if not near:
                continue
            L = self.tg.level(self.frs[j], self.fl, masked=True)
            R, T, cc, _ = mf.refine(L, np.stack([c2["R"] for c2 in near]), np.stack([c2["T"] for c2 in near]), steps=25,
                                    lr0=0.05 * self.tg.res_g)
            for c2, r_, t_, s_ in zip(near, R, T, cc):
                c2.update(_cand(self.frs[j], r_, t_, s_, st["med"], st["sig"], self.fl, c2["source"]))
                c2.pop("inside", None)
                c2.pop("reg", None)                     # (order assign: registered again at the new pose)
            st["cands"].sort(key=lambda d: -d["cc"])
        return p


def _ok(c, gap, z_min, gap_min) -> bool:
    return c is not None and c["z"] >= z_min and (gap is None or gap >= gap_min)


def _hand_fragments(frs: list, n: int = HAND_FRAGMENTS) -> list:
    return sorted(frs, key=lambda f: -f["n_res"])[:max(1, n)]       # (the largest: at least MIN_FREE in practice)


class _Searches:
    """A log line per fragment search of the first pass (with the time left): a complex of tens of fragments searches
    for minutes to hours before the first placement."""

    def __init__(self, n: int, log):
        from .progress import Steps
        self.n, self.k, self.log = n, 0, log
        self.steps = Steps(n, "fragment searches", tag="[fragments]", what="search")

    def __call__(self, f, fl, s):
        self.k += 1
        self.steps(self.k)
        z = s["cands"][0]["z"] if s.get("cands") else None
        self.log(f"[fragments] search {self.k} of {self.n}: {f['key']} ({f['n_res']} residues"
                 + (", mirrored map" if fl else "") + ") best z " + ("-" if z is None else f"{z:.1f}")
                 + f", {s.get('seconds', 0):.0f} s{self.steps.tail()}")


def choose_hand(tg: Target, frs: list, n: int = HAND_FRAGMENTS, log=_quiet, note=None, keep: int = 0) -> tuple:
    """Searches of the largest n fragments in both hands: (hand, {hand: sum of best z}, the searches of the hand)."""
    big = _hand_fragments(frs, n)
    found = {False: {}, True: {}}
    zs = {False: 0.0, True: 0.0}
    for fl in (False, True):
        for f in big:
            s = search(tg, f, fl, keep=keep, log=log)
            if note is not None:
                note(f, fl, s)
            found[fl][f["idx"]] = s
            zs[fl] += s["cands"][0]["z"] if s["cands"] else 0.0
    fl = zs[True] > zs[False]
    return fl, zs, found[fl]


# ------------------------------------------------------------------------------------------------- chains, links
def assign_chains(frs: list, placements: list, n_copies: dict) -> list:
    """Placed domains grouped into chains: for each sequence-neighbour link (a, b), the placed copies of a and b paired
    by the Hungarian assignment on the distance between a's end and b's start (pairs farther than the link's reach
    left unpaired); chains = connected groups. Returns a chain number per placement (per component, 0-based)."""
    from scipy.optimize import linear_sum_assignment
    links = links_between(frs)
    parent = list(range(len(placements)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    pos = {}
    for i, p in enumerate(placements):
        pos.setdefault(p["frag"], []).append(i)
    for a, b, ea, sb, gap in links:
        A, B = pos.get(a, []), pos.get(b, [])
        if not A or not B:
            continue
        D = np.array([[np.linalg.norm(_end(frs[a], placements[i], ea) - _end(frs[b], placements[j], sb)) for j in B]
                      for i in A])
        lim = reach(gap)
        r_, c_ = linear_sum_assignment(np.where(D <= lim, D, 1e6))
        for i, j in zip(r_, c_):
            if D[i, j] <= lim:
                ra, rb = find(A[i]), find(B[j])
                if ra != rb and not _same_frag(placements, parent, find, ra, rb):
                    parent[rb] = ra
    roots, out = {}, []
    for i, p in enumerate(placements):
        r = find(i)
        key = (p["comp"], r)
        roots.setdefault(key, len([k for k in roots if k[0] == p["comp"]]))
        out.append(roots[key])
    return out


def _same_frag(placements, parent, find, ra, rb) -> bool:
    """Would joining these groups put two copies of one fragment in one chain?"""
    fa = {placements[i]["frag"] for i in range(len(placements)) if find(i) == ra}
    fb = {placements[i]["frag"] for i in range(len(placements)) if find(i) == rb}
    return bool(fa & fb)


def _end(f, p, num) -> np.ndarray:
    return mf.placed(_ca_of(f, num)[None], p["R"], p["T"])[0]


def link_rescue(pool: Pool, frs: list, chains: list, z_link: float = Z_LINK, gap_min: float = GAP_MIN, log=_quiet,
                check=None) -> int:
    """Joint step 2: fragments with copies still to place next to a placed sequence neighbour whose own link is free,
    searched where the link lets them lie (a sphere about the neighbour's end, radius reach + the fragment's own
    distance from its linked end to its centroid). check(tg, f, c): a further test of a candidate (order assign: its
    registration). Returns the number placed."""
    tg = pool.tg
    added = 0
    said = set()
    for _ in range(4):
        n0 = added
        links = links_between(frs)
        for a, b, ea, sb, gap in links:
            for want, have, e_have, e_want in ((b, a, ea, sb), (a, b, sb, ea)):
                if pool.left[want] <= 0:
                    continue
                for p in [q for q in pool.accepted if q["frag"] == have]:
                    if _linked(pool, frs, p, want):
                        continue
                    end = _end(frs[have], p, e_have)                      # A about the centre voxel
                    off = float(np.linalg.norm(_ca_of(frs[want], e_want)))
                    region = _sphere(tg, end, reach(gap) + off, pool.fl)
                    st = search(tg, frs[want], pool.fl, region=region, source="link search", log=log)
                    v = [c for c in st["cands"] if not any(_overlaps(c["ca"], q["ca"]) for q in pool.accepted)
                         and np.linalg.norm(_end(frs[want], c, e_want) - end) <= reach(gap)
                         and tg.inside(frs[want], c) >= IN_DENSITY_SHARE]
                    riv = [c for c in v[1:] if not _overlaps(c["ca"], v[0]["ca"]) and not tg.mate(v[0], c)] if v else []
                    g = v[0]["z"] - riv[0]["z"] if riv else None
                    if v and v[0]["z"] >= z_link and (g is None or g >= gap_min) and (
                            check is None or check(tg, frs[want], v[0])):
                        v[0]["gap"] = g
                        reg = v[0].get("reg") or {}
                        q = pool.accept(want, v[0], source="link search")
                        if np.isfinite(reg.get("z_reg", np.nan)):
                            q["z_reg"] = reg["z_reg"]
                        added += 1
                        log(f"[fragments] {frs[want]['key']} placed next to {frs[have]['key']} (link search, z "
                            f"{v[0]['z']:.1f}" + (f", registration z {reg['z_reg']:.1f}"
                                                   if np.isfinite(reg.get("z_reg", np.nan)) else "") + ")")
                    elif v and check is not None and v[0]["z"] >= z_link and (g is None or g >= gap_min):
                        reg = v[0].get("reg") or {}
                        log(f"[fragments] {frs[want]['key']} next to {frs[have]['key']}: link search z {v[0]['z']:.1f} "
                            f"left out (registration z {reg.get('z_reg', float('nan')):.1f})")
                    elif check is not None and (want, have) not in said:
                        said.add((want, have))
                        log(f"[fragments] {frs[want]['key']} next to {frs[have]['key']}: link search "
                            + (f"best z {v[0]['z']:.1f}, gap " + ("-" if g is None else f"{g:.1f}") if v else
                               "found no candidate in density within reach") + " - not placed")
                    if pool.left[want] <= 0:
                        break
        if added == n0:
            break
    return added


def _linked(pool, frs, p, want) -> bool:
    """Is placement p already in one chain with a placed copy of `want` (assign_chains: each copy pairs with one
    neighbour, so two placed copies near one neighbour copy do not both count as linked)?"""
    ch = assign_chains(frs, pool.accepted, {})
    i = next(k for k, q in enumerate(pool.accepted) if q is p)
    return any(q["frag"] == want and ch[k] == ch[i] for k, q in enumerate(pool.accepted))


def _sphere(tg: Target, centre_a, radius_a, fl) -> torch.Tensor:
    """A mask of the map's grid: 1 within radius of a point (A about the centre voxel; in the hand's frame)."""
    n = tg.n
    c = torch.arange(n, device=tg.dev, dtype=torch.float32) - n // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    p = torch.as_tensor(np.asarray(centre_a, np.float32) / tg.apix, device=tg.dev)
    m = ((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) <= (radius_a / tg.apix) ** 2
    out = m.float()
    if tg.region is not None:
        out = out * tg.region_of(fl)
    return out


def joint_refine(tg: Target, frs: list, placements: list, chains: list, steps: int = 80, w_link: float = 0.02,
                 w_clash: float = 1.0) -> list:
    """Joint step 3: every placement refined together at the map's resolution (correlation in the whole map, each
    fragment weighted by its residues) with links between chained neighbours as springs beyond their reach and
    C-alpha clashes between placements penalised. Returns the placements with R, T, cc updated."""
    if not placements:
        return placements
    dev = tg.dev
    fl = placements[0]["flipped"]
    pix = max(tg.apix, min(tg.res / 3.0, 1.5 * tg.apix))
    levels = {}
    for p in placements:
        if p["frag"] not in levels:
            levels[p["frag"]] = tg.level(frs[p["frag"]], fl, masked=False, res=tg.res, pixel=pix)
    P = len(placements)
    R0 = torch.as_tensor(np.stack([p["R"] for p in placements]), dtype=torch.float32, device=dev)
    T0 = torch.as_tensor(np.stack([p["T"] for p in placements]), dtype=torch.float32, device=dev)
    rg = torch.as_tensor([max(levels[p["frag"]].rg, 1.0) for p in placements], dtype=torch.float32, device=dev)
    wres = torch.as_tensor([float(p["n_res"]) for p in placements], dtype=torch.float32, device=dev)
    wres = wres / wres.sum()
    groups = {}
    for i, p in enumerate(placements):
        groups.setdefault(p["frag"], []).append(i)
    # links between placements of one chain
    lk = []
    for a, b, ea, sb, gap in links_between(frs):
        for i, p in enumerate(placements):
            for j, q in enumerate(placements):
                if p["frag"] == a and q["frag"] == b and p["comp"] == q["comp"] and chains[i] == chains[j]:
                    lk.append((i, j, _ca_of(frs[a], ea), _ca_of(frs[b], sb), reach(gap)))
    # clash pairs: placements whose C-alpha spheres meet
    cas = [torch.as_tensor(frs[p["frag"]]["ca"], dtype=torch.float32, device=dev) for p in placements]
    cen = np.stack([p["T"] for p in placements])
    rads = np.array([frs[p["frag"]]["rad"] for p in placements])
    pairs = [(i, j) for i in range(P) for j in range(i + 1, P)
             if np.linalg.norm(cen[i] - cen[j]) < rads[i] + rads[j] + 2 * CLASH_A]
    w = torch.zeros(P, 3, device=dev, requires_grad=True)
    t = torch.zeros(P, 3, device=dev, requires_grad=True)
    lr0, lr1 = 0.05 * tg.res, 0.004 * tg.res
    opt = torch.optim.Adam([w, t], lr=lr0, betas=(0.8, 0.95))
    ya = torch.as_tensor(np.stack([x[2] for x in lk]) if lk else np.zeros((0, 3)), dtype=torch.float32, device=dev)
    yb = torch.as_tensor(np.stack([x[3] for x in lk]) if lk else np.zeros((0, 3)), dtype=torch.float32, device=dev)
    ia = torch.as_tensor([x[0] for x in lk], dtype=torch.long, device=dev)
    ib = torch.as_tensor([x[1] for x in lk], dtype=torch.long, device=dev)
    lim = torch.as_tensor([x[4] for x in lk], dtype=torch.float32, device=dev)

    def pose():
        return mf.rotvec(w / rg[:, None]) @ R0, T0 + t
    for k in range(steps):
        lr = lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * k / max(1, steps - 1)))
        for g in opt.param_groups:
            g["lr"] = lr
        R, T = pose()
        cc = torch.zeros(P, device=dev)
        for fr, idx in groups.items():
            ii = torch.as_tensor(idx, device=dev)
            cc = cc.index_put((ii,), levels[fr].score(R[ii], T[ii]))
        loss = -(wres * cc).sum()
        if len(lk):
            pa = (R[ia] @ ya[:, :, None])[:, :, 0] + T[ia]
            pb = (R[ib] @ yb[:, :, None])[:, :, 0] + T[ib]
            d = (pa - pb).norm(dim=1)
            loss = loss + w_link * (F.relu(d - lim) ** 2).sum() / max(1, P)
        for i, j in pairs:
            pi = cas[i] @ R[i].T + T[i]
            pj = cas[j] @ R[j].T + T[j]
            d = torch.cdist(pi[None], pj[None])[0]
            loss = loss + w_clash * (F.relu(CLASH_A - d) ** 2).sum() / (len(cas[i]) + len(cas[j])) / max(1, P)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        R, T = pose()
        out = []
        for i, p in enumerate(placements):
            q = dict(p)
            q["R"], q["T"] = R[i].cpu().double().numpy(), T[i].cpu().double().numpy()
            q["cc_final"] = float(levels[p["frag"]].score(R[i:i + 1], T[i:i + 1])[0])
            q["ca"] = mf.placed(frs[p["frag"]]["ca"], q["R"], q["T"])
            out.append(q)
    return out


# ------------------------------------------------------------------------------------------------- the whole placement
def place_fragments(frags: list, vol, apix: float, res_a: float, order: str = "joint", z_min: float = Z_MIN,
                    gap_min: float = GAP_MIN, z_link: float = Z_LINK, search_res_a: float = 0.0, check_hand: bool = True,
                    hand=None, region=None, min_free: int | None = None, sym=None, log=print) -> dict:
    """Place fragments ({model, key, comp, copies, n_res, ...}: fragments.make_fragments + the component's index and
    copies) into vol (z, y, x) at apix (module docstring). hand: False / True to skip the hand search. sym: the map's
    point group (its symmetry mates are a fragment's copies, not rival sites). Returns
    placements (A about the centre voxel: x = R (x_frag - centroid) + T), chains, unplaced, hand, timings."""
    t0 = time.perf_counter()
    if order not in ORDERS:
        raise ValueError(f"order {order!r}: {', '.join(ORDERS)}")
    frs = prepare(frags)
    if not frs:
        raise ValueError("no fragments to place")
    tg = Target(vol, apix, res_a, search_res_a, region, sym=sym, log=log)
    quiet = _quiet
    mfree = MIN_FREE if min_free is None else min_free
    both = hand is None and check_hand
    big = {f["idx"] for f in _hand_fragments(frs)} if both else set()
    note = _Searches(2 * len(big) + sum(1 for f in frs if f["n_res"] >= mfree and f["idx"] not in big), log)
    keep = 0
    if order == "assign":
        from . import fragassign as fa
        keep = fa.KEEP
        # (on the benchmarks it places no more fragments right than order joint: docs/model-from-sequence.md)
        log("[fragments] warning: order assign is experimental; order joint is the default.")
    if both:
        fl, zs, found = choose_hand(tg, frs, log=quiet, note=note, keep=keep)
    else:
        fl, zs, found = bool(hand), {}, {}
    log(f"[fragments] {len(frs)} fragments ({sum(f['copies'] for f in frs)} with copies), search at {tg.res_g:.1f} A, "
        f"map {tg.res:.2f} A; hand: {'mirrored' if fl else 'as it is'}"
        + (f" (sum of best z {zs[False]:.1f} as it is, {zs[True]:.1f} mirrored)" if zs else ""))
    t1 = time.perf_counter()
    pool = Pool(tg, frs, fl, found, min_free=mfree, log=quiet, note=note, keep=keep)
    t_search = time.perf_counter() - t1
    astats = None
    if order == "assign":
        t2 = time.perf_counter()
        astats = fa.assign(pool, frs, z_min, gap_min, log=log)
        astats["seconds"] = round(time.perf_counter() - t2, 1)
        log(f"[fragments] assignment: {len(pool.accepted)} placements from {astats['candidates']} eligible candidates "
            f"({astats['registered']} registered, {astats['not_registered']} with z >= {z_min:g} left out by their "
            f"registration, {astats['dropped_gap']} by the gap, {astats['dropped_confidence']} candidates left out as "
            "ambiguous choices; "
            f"{astats['rounds']} rounds, {astats['seconds']} s)")
    elif order == "sequential":
        seq = [f["idx"] for f in sorted(frs, key=lambda f: (-f["n_res"], f["idx"])) for _ in range(f["copies"])]
        for k in seq:
            c, gap = pool.top(k)
            if _ok(c, gap, z_min, gap_min):
                pool.accept(k, c)["gap"] = gap
            elif pool.left[k] > 0:
                pool.left[k] -= 1                       # this copy is left out (never revisited)
                pool.s[k].setdefault("skipped", 0)
                pool.s[k]["skipped"] += 1
    else:
        while True:
            best = None
            for f in frs:
                c, gap = pool.top(f["idx"])
                if _ok(c, gap, z_min, gap_min) and (best is None or c["z"] > best[1]["z"]):
                    best = (f["idx"], c, gap)
            if best is None:
                break
            p = pool.accept(best[0], best[1])
            p["gap"] = best[2]
    for p in pool.accepted:
        p.setdefault("gap", None)
    sym_notes = []
    for f in frs:                                       # all copies placed, their symmetry mates' sites still empty
        if pool.left[f["idx"]] > 0 or not tg.sym:
            continue
        free = []
        for p in pool.accepted:
            for S in tg.sym_ops[fl] if p["frag"] == f["idx"] else ():
                ca = p["ca"] @ S.T
                if not any(_overlaps(ca, x) for x in [q["ca"] for q in pool.accepted] + free):
                    free.append(ca)
        if free:
            sym_notes.append(f"{f['key']}: the map's {tg.sym} has {len(free)} more sites of it (symmetry mates of the "
                             f"placed copies); {f['copies']} copies were asked for - give copies={f['copies'] + len(free)}"
                             " to place them all")
            log(f"[fragments] {sym_notes[-1]}")
    left_seq = {k: v for k, v in pool.left.items()}
    if order == "sequential":                          # left[] counted the skipped copies down: the missing ones
        for f in frs:
            left_seq[f["idx"]] = f["copies"] - sum(1 for p in pool.accepted if p["frag"] == f["idx"])
    chains = assign_chains(frs, pool.accepted, {f["idx"]: f["copies"] for f in frs})
    rescued = 0
    if order in ("joint", "assign"):
        rescued = link_rescue(pool, frs, chains, z_link, gap_min, log=log,
                              check=(lambda t_, f_, c_: fa.reg_ok(t_, f_, c_, z_link)) if order == "assign" else None)
        chains = assign_chains(frs, pool.accepted, {f["idx"]: f["copies"] for f in frs})
        pool.accepted = joint_refine(tg, frs, pool.accepted, chains)
        chains = assign_chains(frs, pool.accepted, {f["idx"]: f["copies"] for f in frs})
        left_seq = dict(pool.left)
    centre = (tg.n // 2) * tg.apix
    out = []
    for p, ch in zip(pool.accepted, chains):
        f = frs[p["frag"]]
        q = dict(p)
        q["chain"] = int(ch)
        q["xyz"] = mf.placed(f["y"], p["R"], p["T"])          # A about the centre voxel
        q["d"] = (np.asarray(p["T"]) - np.asarray(p["R"]) @ f["c"])  # x = R x_frag + d (about the centre voxel)
        out.append(q)
    unplaced = [dict(frag=f["idx"], key=f["key"], comp=f["comp"], missing=int(left_seq.get(f["idx"], 0)),
                     copies=f["copies"], n_res=f["n_res"], small=not pool.free[f["idx"]],
                     best_z=round(float(pool.s[f["idx"]]["cands"][0]["z"]), 2) if pool.s[f["idx"]]["cands"] else None)
                for f in frs if left_seq.get(f["idx"], 0) > 0]
    secs = round(time.perf_counter() - t0, 1)
    log(f"[fragments] {order}: {len(out)} placements of {sum(f['copies'] for f in frs)}"
        + (f" ({rescued} by link searches)" if rescued else "") + f", {tg.searches} searches, {secs} s")
    if tg.sym_refused is not None:          # (FitModel warns the same: a stated point group the map does not hold)
        sym_notes.insert(0, f"the map does not hold {tg.sym_stated} about the box centre (the operators' copies correlate "
                            f"{tg.sym_refused:.2f} at least with the map, < {mf.SYM_CHECK_CC}): fragments were placed as "
                            f"in C1, so a copy's symmetry mates counted as rival sites (fewer placements; give copies)")
    res = dict(placements=out, frags=frs, unplaced=unplaced, hand_flipped=fl, hand_z=zs, order=order,
               searches=tg.searches, rescued=rescued, seconds=secs, search_seconds=round(t_search, 1), res_a=tg.res,
               search_res_a=tg.res_g, centre_a=centre, n=tg.n, sym=tg.sym, sym_stated=tg.sym_stated,
               sym_refused=tg.sym_refused, sym_notes=sym_notes)
    if astats is not None:
        seen = astats.pop("seen")
        res["assignment"] = astats
        res["registered"] = [dict({k: v for k, v in (c.get("reg") or {}).items() if k not in ("R_hi", "T_hi")},
                                  frag=k, key=frs[k]["key"], z=c["z"], cc=c["cc"], source=c.get("source"))
                             for k, c in seen]
    return res
