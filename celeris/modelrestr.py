# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Restraints the user adds on the Refine model page's Edit tab (modelzone.ZoneEngine), on top of the RefineModel
restraints: they enter every zone's energy (Sub: refine, live refinement and its tools, tug, anneal) as distance terms.

    R = Restraints()                              # one per engine (eng.restr), kept in model_edit/state.json
    R.add(eng, a, b, d0=None, sigma=0.1)          # (a) a distance between two atoms (a user's distance restraint)
    R.set_reference(on=True, weight=1.0)          # (b) local distances of the job's model (Nicholls et al. 2014)
    R.make_ss(eng)                                # (c) backbone H-bonds of the helices and strands (secondary()) and the
                                                  #     H-bonds of the base pairs present (base_pairs)
    E.extra = R.for_sub(eng, L, moving)           # the zone's terms (modelzone.Sub), local atom indices

Atoms are kept by key chain:number:atom (the residue name left out: a mutated residue keeps its backbone restraints), so
restraints outlive edits that add, remove or rename atoms (an atom no longer there: the restraint waits, shown "missing").
They are a setting of the session, not an edit: undo / redo move coordinates exactly as before and leave them alone.

Terms (energy units as the other restraints: squared z-scores): r = (d - d0) / sigma, e = w r^2 / (1 + r^2 / alpha^2)
(Geman-McClure: harmonic near the target, at most w alpha^2 far from it, so a wrong one cannot drag a region; alpha 0 =
harmonic). user: sigma 0.1 A, harmonic. reference: every pair of heavy atoms of one chain closer than REF_D in the job's
model (pairs closer than 2.7 A - bonds, angles - left out: the geometry restrains them), sigma REF_SIGMA, alpha
REF_ALPHA, times the weight: the zone keeps the local shape of the model it started from where the map is weak (the
local reference restraints of Nicholls et al. 2014), while a large move (a register shift) costs at most w alpha^2 a
pair. ss: N - O of the backbone H-bonds present when made (helix: O(i) - N(i+4); strand: N - O between strand residues
of different stretches, the C=O ... N angle over 120 deg), d < SS_MAX, target 2.9 A, sigma 0.1, alpha 3 (Phenix's
secondary-structure restraints: 2.9 A, distance cut-off 3.5 A); base pairs (Watson-Crick, G-U wobble) present now: their
H-bonds at the standard pair's distances (BP_TEMPLATES), the same sigma and alpha.

secondary(): modelgeom.js's assignment (P-SEA's C-alpha distances, Labesse 1997; a strand needs a neighbour strand),
line for line, so the server's helices and strands are the ones the page draws (tests/test_modelrestr.py runs both).
"""
from __future__ import annotations

import math

import numpy as np
import torch

USER_SIGMA = 0.1
REF_D, REF_SIGMA, REF_ALPHA, REF_MIN = 5.0, 0.2, 2.0, 2.7
SS_D0, SS_SIGMA, SS_ALPHA, SS_MAX, SS_ANGLE = 2.9, 0.1, 3.0, 3.5, 120.0
HARMONIC = 0.0


def atom_keys(model) -> np.ndarray:
    """chain:number:atom per atom."""
    return np.char.add(np.char.add(np.char.add(model.chain.astype(str), ":"), model.resseq.astype(str)),
                       np.char.add(":", model.name.astype(str)))


# ------------------------------------------------------------------------------------------------- secondary structure
def _segments(x, model, rr) -> list:
    """Runs of backbone atoms (CA of protein, P of nucleic residues): same chain, the next within 4.6 A (CA) / 8 A (P)."""
    nm = model.name.astype(str)
    kind = rr["kind"][rr["atom_res"]]
    ca = np.flatnonzero(((nm == "CA") & (kind == "protein")) | ((nm == "P") & (kind == "nucleic")))
    ch = model.chain.astype(str)
    el = model.element.astype(str)
    out, cur = [], []
    for a in ca:
        if cur:
            b = cur[-1]
            lim = 8.0 if el[b] == "P" else 4.6
            if ch[a] != ch[b] or np.linalg.norm(x[a] - x[b]) > lim:
                out.append(cur)
                cur = []
        cur.append(int(a))
    if cur:
        out.append(cur)
    return out


def secondary(x, model, hw=(0.7, 0.8, 1.0), sw=(0.8, 1.2, 1.4), pair=5.6) -> np.ndarray:
    """0 coil, 1 helix, 2 strand per residue (modelgeom.residues order): modelgeom.js secondary() in Python."""
    from scipy.spatial import cKDTree
    from . import modelgeom as mg
    x = np.asarray(x, np.float64)
    rr = mg.residues(model)
    ares = rr["atom_res"]
    ss = np.zeros(len(rr["start"]), np.uint8)
    el = model.element.astype(str)
    segs = _segments(x, model, rr)
    cand = []
    near = lambda d, c, w: abs(d - c) <= w     # noqa: E731
    for seg in segs:
        if el[seg[0]] == "P" or len(seg) < 4:
            continue
        n = len(seg)
        D = lambda i, j: float(np.linalg.norm(x[seg[i]] - x[seg[j]]))   # noqa: E731
        hl, st = np.zeros(n, bool), np.zeros(n, bool)
        for i in range(n - 3):
            d2, d3 = D(i, i + 2), D(i, i + 3)
            d4 = D(i, i + 4) if i + 4 < n else None
            if near(d2, 5.5, hw[0]) and near(d3, 5.3, hw[1]) and (d4 is None or near(d4, 6.4, hw[2])):
                hl[i] = True
            if near(d2, 6.7, sw[0]) and near(d3, 9.9, sw[1]) and (d4 is None or near(d4, 12.4, sw[2])):
                st[i] = True
        i = 0
        while i < n:
            if not hl[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and hl[j + 1]:
                j += 1
            if j > i:
                for k in range(i, min(n, j + 4)):
                    ss[ares[seg[k]]] = 1
            i = j + 1
        i = 0
        while i < n:
            if not st[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and st[j + 1]:
                j += 1
            if j > i:
                for k in range(i, min(n - 1, j + 2) + 1):
                    if not ss[ares[seg[k]]]:
                        cand.append(seg[k])
            i = j + 1
    chain = rr["chain"]
    paired = set()
    if cand:
        P = x[cand]
        for p, q in cKDTree(P).query_pairs(pair):
            a, b = cand[p], cand[q]
            ra, rb = ares[a], ares[b]
            if chain[ra] == chain[rb] and abs(ra - rb) <= 2:
                continue
            if np.linalg.norm(x[a] - x[b]) >= 4.0:
                paired.add(a)
                paired.add(b)
    for a in cand:
        if a in paired:
            ss[ares[a]] = 2
    for seg in segs:
        R = [ares[a] for a in seg]
        for i in range(1, len(R) - 1):
            if ss[R[i]] == 0 and ss[R[i - 1]] and ss[R[i - 1]] == ss[R[i + 1]]:
                ss[R[i]] = ss[R[i - 1]]
        i = 0
        while i < len(R):
            v = ss[R[i]]
            j = i
            while j + 1 < len(R) and ss[R[j + 1]] == v:
                j += 1
            if (v == 2 and j - i + 1 < 3) or (v == 1 and j - i + 1 < 4):
                for k in range(i, j + 1):
                    ss[R[k]] = 0
            i = j + 1
    return ss


def ss_hbonds(x, model, ss=None) -> list:
    """Backbone H-bonds of the helices and strands present now: (O atom, N atom, distance) per pair."""
    from scipy.spatial import cKDTree
    from . import modelgeom as mg
    x = np.asarray(x, np.float64)
    rr = mg.residues(model)
    ss = secondary(x, model) if ss is None else ss
    nm, rn = model.name.astype(str), rr["name"]
    ares = rr["atom_res"]
    at = {}
    for a in np.flatnonzero(np.isin(nm, ("N", "O", "C"))):
        at[(int(ares[a]), nm[a])] = int(a)
    chain = rr["chain"]
    out = []

    def ok_angle(o, n):                         # C=O ... N over SS_ANGLE
        c = at.get((int(ares[o]), "C"))
        if c is None:
            return True
        u, v = x[c] - x[o], x[n] - x[o]
        cs = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
        return math.degrees(math.acos(max(-1.0, min(1.0, cs)))) >= SS_ANGLE
    nres = len(ss)
    for r in range(nres):                       # helices: O(i) - N(i + 4), the same chain, both helix, no proline N
        if ss[r] != 1 or r + 4 >= nres or ss[r + 4] != 1 or chain[r] != chain[r + 4] or rn[r + 4] == "PRO":
            continue
        o, n = at.get((r, "O")), at.get((r + 4, "N"))
        if o is None or n is None:
            continue
        d = float(np.linalg.norm(x[o] - x[n]))
        if d < SS_MAX:
            out.append((o, n, d))
    st = np.flatnonzero(ss == 2)
    if len(st):
        O = [at.get((int(r), "O")) for r in st]
        N = [at.get((int(r), "N")) for r in st if rn[r] != "PRO"]
        O = [a for a in O if a is not None]
        N = [a for a in N if a is not None]
        if O and N:
            tn = cKDTree(x[N])
            for o in O:
                for k in tn.query_ball_point(x[o], SS_MAX):
                    n = N[k]
                    ro, rn_ = int(ares[o]), int(ares[n])
                    if chain[ro] == chain[rn_] and abs(ro - rn_) < 3:
                        continue
                    if ok_angle(o, n):
                        out.append((o, n, float(np.linalg.norm(x[o] - x[n]))))
    return out


# base pairs: the H-bonds of Watson-Crick G-C, A-U / A-T and G-U wobble pairs (purine atom, pyrimidine atom, target A;
# standard pair geometry: Saenger 1984; base-pair restraints made from the pairs present now)
BP_TEMPLATES = {
    ("G", "C"): (("N1", "N3", 2.95), ("O6", "N4", 2.91), ("N2", "O2", 2.86)),
    ("A", "U"): (("N6", "O4", 2.95), ("N1", "N3", 2.82)),
    ("A", "T"): (("N6", "O4", 2.95), ("N1", "N3", 2.82)),
    ("G", "U"): (("O6", "N3", 2.83), ("N1", "O2", 2.84)),                   # wobble
}
BP_MAX = 3.4                      # every H-bond of the pair within this (A) and C1' - C1' 9.5 - 11.5 A: a pair present now
BP_C1 = (9.5, 11.5)


def base_pairs(x, model) -> list:
    """The base pairs present now: (atom, atom, target) per H-bond, each base in at most one pair (the closest fit)."""
    from scipy.spatial import cKDTree
    from . import modelgeom as mg
    x = np.asarray(x, np.float64)
    rr = mg.residues(model)
    nm = model.name.astype(str)
    ares = rr["atom_res"]
    nuc = np.flatnonzero(rr["kind"] == "nucleic")
    if len(nuc) < 2:
        return []
    at = {}
    for a in np.flatnonzero(np.isin(ares, nuc)):
        at.setdefault(int(ares[a]), {})[nm[a]] = int(a)
    base = {int(r): str(rr["name"][r])[-1] for r in nuc}
    c1 = [r for r in nuc if "C1'" in at.get(int(r), {})]
    if len(c1) < 2:
        return []
    P = x[[at[int(r)]["C1'"] for r in c1]]
    cand = []
    for i, j in cKDTree(P).query_pairs(BP_C1[1]):
        r, q = int(c1[i]), int(c1[j])
        if not (BP_C1[0] <= np.linalg.norm(P[i] - P[j]) <= BP_C1[1]):
            continue
        for pu, py in ((r, q), (q, r)):
            tpl = BP_TEMPLATES.get((base[pu], base[py]))
            if tpl is None:
                continue
            rows, dev = [], 0.0
            for a_pu, a_py, d0 in tpl:
                a, b = at[pu].get(a_pu), at[py].get(a_py)
                if a is None or b is None:
                    break
                d = float(np.linalg.norm(x[a] - x[b]))
                if d > BP_MAX:
                    break
                rows.append((a, b, d0))
                dev += abs(d - d0)
            else:
                cand.append((dev / len(tpl), pu, py, rows))
    out, used = [], set()
    for _dev, pu, py, rows in sorted(cand, key=lambda c: c[0]):
        if pu in used or py in used:
            continue
        used |= {pu, py}
        out += rows
    return out


# ------------------------------------------------------------------------------------------------- the store
class Restraints:
    """The session's restraints (keys, not indices: see the module docstring) and their index arrays for the present
    topology of an engine (made again when eng.topo changes)."""

    def __init__(self, d: dict | None = None):
        d = d or {}
        self.user = [dict(u) for u in d.get("user", [])]
        self.next_id = int(d.get("next_id", 1 + max([int(u.get("id", 0)) for u in self.user] + [0])))
        self.ref = dict(on=False, weight=1.0, d=REF_D, sigma=REF_SIGMA)
        self.ref.update(d.get("reference", {}))
        self.ss = dict(on=False, weight=1.0, pairs=[])
        self.ss.update(d.get("ss", {}))
        self.temp = []                          # [[O key, N key]]: H-bonds a building step holds while it refines (not saved)
        self._idx = None

    def to_json(self) -> dict:
        return dict(user=self.user, next_id=self.next_id, reference=dict(self.ref), ss=dict(self.ss))

    def empty(self) -> bool:
        return not self.user and not self.temp and not self.ref["on"] and not (self.ss["on"] and self.ss["pairs"])

    def counts(self) -> dict:
        return dict(user=len(self.user), ss=len(self.ss["pairs"]) if self.ss["on"] else 0, reference=bool(self.ref["on"]),
                    reference_weight=float(self.ref["weight"]), ss_weight=float(self.ss["weight"]))

    # -------------------------------------------------------------- indices of the present model
    def index(self, eng) -> dict:
        key = (eng.topo, eng.T.n, id(eng.T))
        if self._idx is None or self._idx[0] != key:
            keys = atom_keys(eng.model)
            self._idx = (key, {str(k): i for i, k in enumerate(keys)}, keys, None)
        return self._idx[1]

    def ref_x(self, eng) -> np.ndarray:
        """The job's model's coordinates of each present atom (NaN: an atom the job's model has not)."""
        self.index(eng)
        if self._idx[3] is None:
            k0 = {str(k): i for i, k in enumerate(atom_keys(eng.model0))}
            x0 = np.asarray(eng.T0.x0, np.float64)
            rx = np.full((eng.T.n, 3), np.nan)
            for i, k in enumerate(self._idx[2]):
                j = k0.get(str(k))
                if j is not None:
                    rx[i] = x0[j]
            self._idx = self._idx[:3] + (rx,)
        return self._idx[3]

    def _key_of(self, eng, a: int) -> str:
        self.index(eng)
        return str(self._idx[2][int(a)])

    # -------------------------------------------------------------- editing them
    def add(self, eng, a: int, b: int, d0: float | None = None, sigma: float = USER_SIGMA) -> dict:
        a, b = int(a), int(b)
        if a == b or not (0 <= a < eng.T.n and 0 <= b < eng.T.n):
            raise ValueError("two different atoms of the model")
        d = float(np.linalg.norm(eng.x[a] - eng.x[b]))
        u = dict(id=self.next_id, a=self._key_of(eng, a), b=self._key_of(eng, b), d0=round(float(d if d0 is None else d0), 3),
                 sigma=float(sigma))
        if not (0.5 <= u["d0"] <= 50.0) or not (0.01 <= u["sigma"] <= 5.0):
            raise ValueError("target 0.5 - 50 A, sigma 0.01 - 5 A")
        self.next_id += 1
        self.user.append(u)
        return u

    def change(self, rid: int, d0=None, sigma=None) -> dict:
        for u in self.user:
            if u["id"] == int(rid):
                d0_ = u["d0"] if d0 is None else round(float(d0), 3)
                s_ = u["sigma"] if sigma is None else float(sigma)
                if not (0.5 <= d0_ <= 50.0) or not (0.01 <= s_ <= 5.0):     # (add's limits: sigma 0 divides by 0)
                    raise ValueError("target 0.5 - 50 A, sigma 0.01 - 5 A")
                u["d0"], u["sigma"] = d0_, s_
                return u
        raise ValueError(f"no restraint {rid}")

    def delete(self, rid=None):
        if rid in (None, "all"):
            self.user = []
            return
        n = len(self.user)
        self.user = [u for u in self.user if u["id"] != int(rid)]
        if len(self.user) == n:
            raise ValueError(f"no restraint {rid}")

    def set_reference(self, on: bool | None = None, weight: float | None = None):
        if on is not None:
            self.ref["on"] = bool(on)
        if weight is not None:
            self.ref["weight"] = max(0.0, float(weight))

    def make_ss(self, eng, on: bool = True, weight: float | None = None) -> int:
        """The H-bonds of the helices and strands as they are now (a snapshot: secondary-structure
        restraints generated from the model): kept by atom keys."""
        if weight is not None:
            self.ss["weight"] = max(0.0, float(weight))
        if not on:
            self.ss.update(on=False, pairs=[])
            return 0
        hb = ss_hbonds(eng.x, eng.model)
        bp = base_pairs(eng.x, eng.model)
        self.ss.update(on=True, pairs=[[self._key_of(eng, o), self._key_of(eng, n)] for o, n, _d in hb]
                       + [[self._key_of(eng, a), self._key_of(eng, b), d0] for a, b, d0 in bp])
        return len(hb) + len(bp)

    # -------------------------------------------------------------- the terms
    def pairs(self, eng) -> dict:
        """Every user and secondary-structure restraint of the present model: global atom indices, targets."""
        ix = self.index(eng)
        rows = []
        for u in self.user:
            i, j = ix.get(u["a"]), ix.get(u["b"])
            rows.append((i, j, u["d0"], u["sigma"], 1.0, HARMONIC, 0, u["id"]))
        if self.ss["on"]:
            w = float(self.ss["weight"])
            for p in self.ss["pairs"]:                  # [O, N] of a helix / strand; [a, b, target] of a base pair
                rows.append((ix.get(p[0]), ix.get(p[1]), float(p[2]) if len(p) > 2 else SS_D0, SS_SIGMA, w, SS_ALPHA, 1, -1))
        for p in self.temp:
            rows.append((ix.get(p[0]), ix.get(p[1]), SS_D0, SS_SIGMA, 1.0, SS_ALPHA, 1, -1))
        return rows

    def reference_pairs(self, eng, atoms) -> tuple:
        """Reference pairs touching these atoms (global indices): (i, j, d0) with both in the job's model, one chain."""
        from scipy.spatial import cKDTree
        rx = self.ref_x(eng)
        atoms = np.asarray(atoms, np.int64)
        ok = np.isfinite(rx[:, 0])
        cand = np.flatnonzero(ok)
        if not len(cand) or not len(atoms):
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        tree = cKDTree(rx[cand])
        mine = atoms[ok[atoms]]
        hits = tree.query_ball_point(rx[mine], float(self.ref["d"]))
        I = np.repeat(mine, [len(h) for h in hits])
        J = cand[np.concatenate([np.asarray(h, np.int64) for h in hits] + [np.zeros(0, np.int64)])]
        ch = eng.model.chain.astype(str)
        d0 = np.linalg.norm(rx[I] - rx[J], axis=1) if len(I) else np.zeros(0)
        keep = (I != J) & (ch[I] == ch[J]) & (d0 >= REF_MIN)
        I, J, d0 = I[keep], J[keep], d0[keep]
        lo, hi = np.minimum(I, J), np.maximum(I, J)
        code = lo * (eng.T.n + 1) + hi
        _, first = np.unique(code, return_index=True)
        return lo[first], hi[first], d0[first]

    def for_sub(self, eng, L: np.ndarray, moving: np.ndarray, dev) -> tuple | None:
        """The terms of a zone (atoms L, moving ones among them) as Energy.extra: local index tensors and targets."""
        L = np.asarray(L, np.int64)
        g2l = np.full(eng.T.n, -1, np.int64)
        g2l[L] = np.arange(len(L))
        mov = np.zeros(eng.T.n, bool)
        mov[np.asarray(moving, np.int64)] = True
        I, J, D, S, W, A = [], [], [], [], [], []
        for i, j, d0, s, w, al, _k, _id in self.pairs(eng):
            if i is None or j is None or g2l[i] < 0 or g2l[j] < 0 or not (mov[i] or mov[j]) or w <= 0:
                continue
            I.append(g2l[i]), J.append(g2l[j]), D.append(d0), S.append(s), W.append(w), A.append(al)
        if self.ref["on"] and self.ref["weight"] > 0:
            ri, rj, rd = self.reference_pairs(eng, L[mov[L]])
            ok = (g2l[ri] >= 0) & (g2l[rj] >= 0)
            n = int(ok.sum())
            I += g2l[ri[ok]].tolist(); J += g2l[rj[ok]].tolist(); D += rd[ok].tolist()   # noqa: E702
            S += [float(self.ref["sigma"])] * n; W += [float(self.ref["weight"])] * n; A += [REF_ALPHA] * n   # noqa: E702
        if not I:
            return None
        t = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v), device=dev, dtype=dt)   # noqa: E731
        return (t(I, torch.long), t(J, torch.long), t(D), t(S), t(W), t(A))

    # -------------------------------------------------------------- the page
    def table(self, eng) -> dict:
        """The list for the page: user restraints (atoms, target, sigma, the distance now) and the counts."""
        ix = self.index(eng)
        out = []
        for u in self.user:
            i, j = ix.get(u["a"]), ix.get(u["b"])
            d = float(np.linalg.norm(eng.x[i] - eng.x[j])) if i is not None and j is not None else None
            out.append(dict(u, i=i, j=j, d=None if d is None else round(d, 3),
                            z=None if d is None else round((d - u["d0"]) / u["sigma"], 2)))
        return dict(self.counts(), user=out)       # the list in place of the count

    def near(self, eng, centre_a, radius: float = 10.0, with_reference: bool = True, max_ref: int = 4000) -> dict:
        """Restraints with an atom within radius of a point (A): [i, j, d0, sigma, kind (0 user, 1 ss, 2 reference)]."""
        c = np.asarray(centre_a, np.float64).reshape(3)
        r2 = float(radius) ** 2
        close = np.sum((eng.x - c) ** 2, axis=1) <= r2
        rows = []
        for i, j, d0, s, _w, _al, k, rid in self.pairs(eng):
            if i is None or j is None or not (close[i] or close[j]):
                continue
            rows.append([int(i), int(j), round(float(d0), 3), float(s), int(k), int(rid)])
        if with_reference and self.ref["on"]:
            ri, rj, rd = self.reference_pairs(eng, np.flatnonzero(close))
            for a, b, d in list(zip(ri.tolist(), rj.tolist(), rd.tolist()))[:max_ref]:
                rows.append([a, b, round(d, 3), float(self.ref["sigma"]), 2, -1])
        return dict(rows=rows, **self.counts())


def handle(eng, op: str, q: dict) -> dict:
    """The page's restraint requests (modelzone._handle): restraints | restraint_add | restraint_change | restraint_delete
    | restraint_reference | restraint_ss | restraint_near."""
    R = eng.restr
    if op == "restraint_add":
        R.add(eng, int(q["a"]), int(q["b"]), q.get("d0"), float(q.get("sigma") or USER_SIGMA))
    elif op == "restraint_change":
        R.change(int(q["id"]), q.get("d0"), q.get("sigma"))
    elif op == "restraint_delete":
        R.delete(q.get("id"))
    elif op == "restraint_reference":
        R.set_reference(q.get("on"), q.get("weight"))
    elif op == "restraint_ss":
        R.make_ss(eng, bool(q.get("on", True)), q.get("weight"))
    elif op == "restraint_near":
        c = eng._from_vox(q["centre"]) if q.get("vox", True) else np.asarray(q["centre"], np.float64)
        return R.near(eng, c, float(q.get("radius", 10.0)), bool(q.get("reference", True)))
    elif op != "restraints":
        raise ValueError(f"unknown op {op}")
    return dict(restraints=R.table(eng), changed_restraints=op != "restraints")
