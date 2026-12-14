# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Rebuild a stretch of backbone with its ends held: the editor's Rebuild tool (RefineModel's Edit tab, Shift+Y).

    z, xs, note = modelrebuild.rebuild_start(eng, r)               # residue r +- 2, the best candidate
    z, xs, note = modelrebuild.rebuild_start(eng, r, index=1)      # the next candidate of the same stretch
    eng.live_start(z=z, x_start=xs, what="rebuild", note=note)     # then refined live, accepted / rejected as any tool

For what the local tools leave: a C-alpha geometry or CaBLAM outlier, a Ramachandran outlier that no peptide flip fixes,
a problem a fix pushes to the next residue. The stretch (2 - 8 residues, default the residue +- FLANK) is rebuilt between
its two anchors (the residues before and after it, which stay):

1. starts: phi / psi of every residue drawn from its Top8000 Ramachandran class (restraint_data/top8000.npz, the
   validation grids: probability proportional to the percentile), the present conformation one of them; ideal backbone
   geometry (Engh & Huber 2006), omega as it is (trans, or cis where the model has a cis peptide), Pro phi held.
2. closure: cyclic coordinate descent (Canutescu & Dunbrack 2003, Protein Sci 12:963) over psi of the first anchor and
   phi / psi of the stretch, moving the chain's copy of the second anchor's N, CA, C onto the model's.
3. polish: the torsions of every start at once by Adam on closure + the Ramachandran energy the refinement uses
   (restraints.rama_surfaces) - the map at the backbone atoms (the page's target map, eng.level) + clashes with the
   atoms around.
4. score: mean map z at N, CA, C, O, CB, Ramachandran (-ln percentile), clashes, and the C-alpha trace's CaBLAM levels
   (cablam.Grid: (mu_in, mu_out, theta) and (mu_in, mu_out, nu), Williams et al. 2018) over the stretch +- 2; candidates
   closer than DISTINCT_A C-alpha rmsd to a better one are dropped.
5. each kept candidate: side chains carried on their residue's N, CA, C frame, then the rotamer auto-fit
   (modeltools.rotamer_options, best) residue by residue; the zone = the stretch and its anchors.

The live refinement after it (ZoneEngine.live_start) closes what is left of the gap and fits the map; Accept makes it one
history entry (undo takes it back), "next candidate" (index + 1) starts again from the same candidates. Own code from the
papers above; no Coot / Phenix / Rosetta code. Measured in scripts/problem_fix_eval.py (rebuild arms, docs there).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

FLANK = 2                      # residues each side of the chosen one (the stretch is 2 FLANK + 1 long)
MIN_LEN, MAX_LEN = 2, 8
N_START = 160                  # starts per rebuild (the present conformation is one)
CCD_SWEEPS = 60
CLOSE_A = 0.35                 # rms of the closing anchor's N, CA, C after the polish; farther candidates are dropped
POLISH_STEPS = 80
DISTINCT_A = 0.5               # C-alpha rmsd under which a candidate repeats a better one
KEEP = 5                       # candidates offered (index 0 .. KEEP - 1)
W_MAP = 10.0                   # polish: map z per backbone atom (x Z / 6.5) against 1 unit of the Ramachandran energy
W_MAP_SCORE = 10.0             # score: the same against 1 unit of ln percentile
W_CLASH = 4.0
W_CA = 0.3                     # -ln CaBLAM level (floored at 1e-3) per residue of the window
GEOMETRY = "input"             # backbone bond angles of the rebuilt chain: "input" (the model's, clipped near ideal) or "ideal"

# Engh & Huber 2006 (International Tables F, 18.3): bond lengths (A) and angles (deg) of the trans peptide backbone
B_NCA, B_CAC, B_CN, B_CO = 1.458, 1.525, 1.336, 1.229
A_NCAC, A_CACN, A_CNCA, A_CACO = 111.0, 117.2, 121.7, 120.1


# ------------------------------------------------------------------------------------------------- geometry
def _place(a, b, c, bond, ang_deg, tor):
    """The atom d with |cd| = bond, angle b c d, dihedral a b c d = tor (radians); a, b, c (K, 3), tor (K,) (NeRF,
    Parsons et al. 2005). numpy or torch."""
    lib = torch if isinstance(a, torch.Tensor) else np
    bc = c - b
    bc = bc / lib.sqrt((bc * bc).sum(-1, keepdims=True) if lib is np else (bc * bc).sum(-1, keepdim=True))
    n = lib.cross(b - a, bc, -1) if lib is np else torch.cross(b - a, bc, dim=-1)
    n = n / lib.sqrt((n * n).sum(-1, keepdims=True) if lib is np else (n * n).sum(-1, keepdim=True))
    m = lib.cross(n, bc, -1) if lib is np else torch.cross(n, bc, dim=-1)
    th = math.radians(180.0 - ang_deg)
    x, r = bond * math.cos(th), bond * math.sin(th)
    return c + x * bc + (r * lib.cos(tor))[..., None] * m + (r * lib.sin(tor))[..., None] * n


def _dihedral(p0, p1, p2, p3):
    """Dihedral angles (deg) of (..., 3) arrays."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
    return np.degrees(np.arctan2((np.cross(b1, v) * w).sum(-1), (v * w).sum(-1)))


def _rotate(P, o, u, th):
    """Points P (K, M, 3) turned by th (K,) about the axis through o (K, 3) along unit u (K, 3)."""
    v = P - o[:, None]
    c, s = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
    uu = u[:, None]
    return o[:, None] + v * c + np.cross(uu, v) * s + uu * (v * uu).sum(-1, keepdims=True) * (1 - c)


def _kabsch(P, Q):
    """R, t with R P + t ~ Q (P, Q (n, 3))."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


# ------------------------------------------------------------------------------------------------- the stretch
def _linked(eng):
    """bonded_next(r) by the topology's peptide bonds (C(r) - N(r + 1) restrained), not by distance: a stretch moved
    far from its place (or left open by an earlier rebuild) is still one chain."""
    T = eng.T
    c = getattr(eng, "_rebuild_links", None)
    if c is None or c[0] is not T:
        bonds = {(int(i), int(j)) for i, j in np.asarray(T.bonds).reshape(-1, 2)}
        ok = np.zeros(eng.nres, bool)
        for r in range(eng.nres - 1):
            a, b = T.res_atoms[r], T.res_atoms[r + 1]
            if "C" in a and "N" in b:
                p = (min(a["C"], b["N"]), max(a["C"], b["N"]))
                ok[r] = p in bonds
        c = (T, ok)
        eng._rebuild_links = c
    return lambda _eng, r: bool(0 <= r < len(c[1]) and c[1][r])


def _piece(eng, c: int) -> tuple[int, int]:
    """First and last residue of the bonded piece of chain around residue c."""
    bonded_next = _linked(eng)
    lo = c
    while lo > 0 and bonded_next(eng, lo - 1):
        lo -= 1
    hi = c
    while hi + 1 < eng.nres and bonded_next(eng, hi):
        hi += 1
    return lo, hi


def stretch(eng, r: int | None = None, residues=None, flank: int = FLANK) -> tuple[int, int]:
    """(first, last) residue of the stretch to rebuild: `residues` (their min .. max) or r +- flank, kept inside one
    bonded piece of chain with an anchor residue left at each end; 2 - 8 residues."""
    if residues:
        a, b = int(min(residues)), int(max(residues))
    elif r is not None:
        a, b = int(r) - flank, int(r) + flank
    else:
        raise ValueError("choose a residue or a stretch to rebuild")
    c = int(r) if r is not None else (a + b) // 2
    lo, hi = _piece(eng, c)
    a, b = max(a, lo + 1), min(b, hi - 1)      # anchors lo .. a - 1 and b + 1 .. hi stay
    if b - a + 1 > MAX_LEN:
        a, b = max(a, c - MAX_LEN // 2), min(b, c - MAX_LEN // 2 + MAX_LEN - 1)
    if b - a + 1 < MIN_LEN:
        raise ValueError("a rebuild needs at least 2 residues with a bonded residue before and after them "
                         "(at a chain end use Refine or add / delete residues)")
    T = eng.T
    for i in range(a - 1, b + 2):
        if not all(k in T.res_atoms[i] for k in ("N", "CA", "C")):
            raise ValueError(f"residue {i}: backbone atoms missing")
    return a, b


def _classes(eng, a: int, b: int) -> list[str]:
    """Ramachandran class of residues a - 1 .. b + 1 (the topology's, else from the names)."""
    T = eng.T
    have = {int(r): c for r, c in zip(np.asarray(getattr(T, "rama_res", []), int), getattr(T, "rama_cls", []))}
    out = []
    for i in range(a - 1, b + 2):
        if i in have:
            out.append(have[i])
            continue
        nm = str(T.res_name[i])
        nx = str(T.res_name[i + 1]) if i + 1 < eng.nres else ""
        out.append("gly" if nm == "GLY" else "transpro" if nm == "PRO" else "prepro" if nx == "PRO"
                   else "ileval" if nm in ("ILE", "VAL") else "general")
    return out


def _rama_tables():
    from . import restraints as rs
    g = rs.grids()
    names = ("general", "ileval", "gly", "prepro", "transpro", "cispro")
    return names, {k: g[f"rama_{k}"][2] for k in names}, rs.rama_surfaces()


def _pct(grid: np.ndarray, phi, psi) -> np.ndarray:
    """Bilinear periodic lookup at cell centres (restraints._interp_periodic's convention), degrees."""
    n0, n1 = grid.shape
    u = ((np.asarray(phi) + 180.0) % 360.0) / (360.0 / n0) - 0.5
    v = ((np.asarray(psi) + 180.0) % 360.0) / (360.0 / n1) - 0.5
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - i, v - j
    i0, j0, i1, j1 = i % n0, j % n1, (i + 1) % n0, (j + 1) % n1
    return ((1 - fu) * (1 - fv) * grid[i0, j0] + fu * (1 - fv) * grid[i1, j0]
            + (1 - fu) * fv * grid[i0, j1] + fu * fv * grid[i1, j1])


def _sample(grid: np.ndarray, k: int, rng) -> np.ndarray:
    """k (phi, psi) pairs drawn with probability proportional to the percentile grid, uniform inside a cell."""
    p = np.clip(grid.astype(np.float64), 0, None).ravel()
    p = p / p.sum()
    c = rng.choice(len(p), size=k, p=p)
    n0, n1 = grid.shape
    i, j = np.divmod(c, n1)
    return np.stack([-180.0 + (i + rng.random(k)) * 360.0 / n0, -180.0 + (j + rng.random(k)) * 360.0 / n1], 1)


class _Chain:
    """The stretch's backbone as torsions: fixed base N, CA, C of the first anchor, then N, CA, C of each residue and the
    chain's copy of the second anchor's N, CA, C (the closure target)."""

    def __init__(self, eng, x: np.ndarray, a: int, b: int):
        T = eng.T
        self.a, self.b, self.n = a, b, b - a + 1
        at = lambda i, k: x[T.res_atoms[i][k]]                       # noqa: E731
        self.base = np.stack([at(a - 1, "N"), at(a - 1, "CA"), at(a - 1, "C")])
        self.target = np.stack([at(b + 1, "N"), at(b + 1, "CA"), at(b + 1, "C")])
        # present torsions: psi(a-1), then (omega(i-1), phi(i), psi(i)) for i = a .. b, then omega(b), phi(b+1)
        self.psi0 = float(_dihedral(at(a - 1, "N"), at(a - 1, "CA"), at(a - 1, "C"), at(a, "N")))
        om, ph, ps = [], [], []
        for i in range(a, b + 2):
            om.append(float(_dihedral(at(i - 1, "CA"), at(i - 1, "C"), at(i, "N"), at(i, "CA"))))
            ph.append(float(_dihedral(at(i - 1, "C"), at(i, "N"), at(i, "CA"), at(i, "C"))))
            if i <= b:
                ps.append(float(_dihedral(at(i, "N"), at(i, "CA"), at(i, "C"), at(i + 1, "N"))))
        # omega kept trans (180) or cis (0) as the model has it; phi of the closing anchor kept
        self.omega = np.where(np.abs(np.asarray(om)) < 90.0, 0.0, 180.0)
        self.phi0, self.psi0s = np.asarray(ph[:-1]), np.asarray(ps)
        self.phi_end = ph[-1]
        pa = T.res_atoms[a - 2] if a - 2 >= 0 else {}      # phi of the first anchor (held; its psi is free)
        self.phi_prev = (float(_dihedral(x[pa["C"]], at(a - 1, "N"), at(a - 1, "CA"), at(a - 1, "C")))
                         if "C" in pa and np.linalg.norm(x[pa["C"]] - at(a - 1, "N")) < 2.0 else -65.0)
        self.pro = np.asarray([str(T.res_name[i]) == "PRO" for i in range(a, b + 1)])
        # bond angles: the model's own within ~1.5 sigma of Engh & Huber's (GEOMETRY "input"), else the ideal ones, so the
        # present conformation is one of the starts as it is (tau varies 105 - 118 degrees in good structures)
        n1 = self.n + 1
        self.ang = dict(cacn=np.full(n1, A_CACN), cnca=np.full(n1, A_CNCA), ncac=np.full(n1, A_NCAC))
        if GEOMETRY == "input":
            def ang(p, q, r_):
                u, v = p - q, r_ - q
                return math.degrees(math.acos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
            for k, i in enumerate(range(a, b + 2)):
                self.ang["cacn"][k] = np.clip(ang(at(i - 1, "CA"), at(i - 1, "C"), at(i, "N")), A_CACN - 3, A_CACN + 3)
                self.ang["cnca"][k] = np.clip(ang(at(i - 1, "C"), at(i, "N"), at(i, "CA")), A_CNCA - 3, A_CNCA + 3)
                self.ang["ncac"][k] = np.clip(ang(at(i, "N"), at(i, "CA"), at(i, "C")), A_NCAC - 4, A_NCAC + 4)

    def build(self, tors):
        """Backbone (K, 3 n + 3, 3) from torsions (K, 1 + 2 n) in degrees: psi(a-1), phi(a), psi(a), ... (numpy or torch)."""
        lib = torch if isinstance(tors, torch.Tensor) else np
        K = tors.shape[0]
        rad = tors * (math.pi / 180.0)
        if lib is np:
            base = [np.broadcast_to(p, (K, 3)) for p in self.base]
        else:
            base = [torch.as_tensor(p, dtype=tors.dtype, device=tors.device).expand(K, 3) for p in self.base]
        N_, CA_, C_ = base
        out = []
        psi_prev = rad[:, 0]
        for k in range(self.n + 1):
            om = math.radians(float(self.omega[k]))
            g = self.ang
            Nn = _place(N_, CA_, C_, B_CN, float(g["cacn"][k]), psi_prev)
            CAn = _place(CA_, C_, Nn, B_NCA, float(g["cnca"][k]), (rad[:, 0] * 0 + om))
            phi = rad[:, 1 + 2 * k] if k < self.n else (rad[:, 0] * 0 + math.radians(self.phi_end))
            Cn = _place(C_, Nn, CAn, B_CAC, float(g["ncac"][k]), phi)
            out += [Nn, CAn, Cn]
            if k < self.n:
                psi_prev = rad[:, 2 + 2 * k]
            N_, CA_, C_ = Nn, CAn, Cn
        return (np.stack if lib is np else torch.stack)(out, 1)

    def torsions(self, P: np.ndarray) -> np.ndarray:
        """Torsions (K, 1 + 2 n) of backbones P (as build's)."""
        K = P.shape[0]
        b = np.broadcast_to(self.base, (K, 3, 3))
        full = np.concatenate([b, P], 1)                  # 0..2 base, then 3 + 3k + (0, 1, 2)
        out = np.empty((K, 1 + 2 * self.n))
        out[:, 0] = _dihedral(full[:, 0], full[:, 1], full[:, 2], full[:, 3])
        for k in range(self.n):
            i = 3 + 3 * k
            out[:, 1 + 2 * k] = _dihedral(full[:, i - 1], full[:, i], full[:, i + 1], full[:, i + 2])
            out[:, 2 + 2 * k] = _dihedral(full[:, i], full[:, i + 1], full[:, i + 2], full[:, i + 3])
        return out

    def ccd(self, P: np.ndarray, sweeps: int = CCD_SWEEPS, tol: float = 0.05) -> np.ndarray:
        """Cyclic coordinate descent: each free torsion in turn rotated by the angle that best moves the chain's last
        three atoms onto the target (closed form), all candidates at once; Pro phi held."""
        P = P.copy()
        K = P.shape[0]
        F = np.broadcast_to(self.target, (K, 3, 3))
        axes = [(-2, -1, 0)]                               # (axis from, axis to, first moved atom), -2/-1 = base CA / C
        for k in range(self.n):
            if not self.pro[k]:
                axes.append((3 * k, 3 * k + 1, 3 * k + 2))
            axes.append((3 * k + 1, 3 * k + 2, 3 * k + 3))
        base = np.broadcast_to(self.base, (K, 3, 3))

        def atom(i):
            return base[:, 3 + i] if i < 0 else P[:, i]
        for sw in range(sweeps):
            order = axes if sw % 2 == 0 else axes[::-1]
            for i0, i1, m0 in order:
                o = atom(i0)
                u = atom(i1) - o
                u = u / np.linalg.norm(u, axis=1, keepdims=True)
                M = P[:, -3:]
                r = M - o[:, None]
                rp = r - (r * u[:, None]).sum(-1, keepdims=True) * u[:, None]
                f = F - o[:, None]
                aa = (rp * f).sum((1, 2))
                bb = (np.cross(u[:, None], rp) * f).sum((1, 2))
                th = np.arctan2(bb, aa)
                P[:, m0:] = _rotate(P[:, m0:], o, u, th)
            if sw % 4 == 3 and np.sqrt(((P[:, -3:] - F) ** 2).sum(-1).mean(1)).max() < tol:
                break
        return P

    def gap(self, P) -> np.ndarray:
        return np.sqrt(((P[:, -3:] - self.target[None]) ** 2).sum(-1).mean(1))


def _full_atoms(eng, x: np.ndarray, ch: _Chain, P: np.ndarray) -> np.ndarray:
    """The model's coordinates with candidate backbone P (3 n + 3, 3): N, CA, C of the stretch, O of the first anchor
    and of the stretch placed in their peptide planes, side chains (CB on) carried on their residue's N, CA, C frame."""
    T = eng.T
    a, b = ch.a, ch.b
    xs = x.copy()
    bb = {}
    for k, i in enumerate(range(a, b + 1)):
        bb[i] = (P[3 * k], P[3 * k + 1], P[3 * k + 2])
    nxt_N = {i: P[3 * (i - a + 1)] for i in range(a - 1, b + 1)}
    for i in range(a, b + 1):
        at = T.res_atoms[i]
        old = np.stack([x[at["N"]], x[at["CA"]], x[at["C"]]])
        new = np.stack(bb[i])
        R, t = _kabsch(old, new)
        rest = [v for k_, v in at.items() if k_ not in ("N", "CA", "C", "O")]
        if rest:
            xs[rest] = x[rest] @ R.T + t
        xs[at["N"]], xs[at["CA"]], xs[at["C"]] = new
    for i in range(a - 1, b + 1):              # carbonyl O in the plane of CA(i), C(i), N(i+1), anti to N(i+1)
        at = T.res_atoms[i]
        if "O" not in at:
            continue
        ca, c = xs[at["CA"]], xs[at["C"]]
        n1 = nxt_N[i]
        xs[at["O"]] = _place(n1[None], ca[None], c[None], B_CO, A_CACO, np.array([math.pi]))[0]
    return xs


# ------------------------------------------------------------------------------------------------- scoring
def _ca_levels(eng, xs: np.ndarray, a: int, b: int) -> np.ndarray:
    """CaBLAM levels min(C-alpha (mu_in, mu_out, theta), CaBLAM (mu_in, mu_out, nu)) for residues a - 2 .. b + 2 that
    have i - 2 .. i + 2 inside the chain's bonded piece; xs (K, natoms, 3)."""
    from . import cablam
    T = eng.T
    G = cablam.grids()
    lo, hi = _piece(eng, a)
    res = list(range(max(a - 2, lo + 2), min(b + 2, hi - 2) + 1))
    if not res:
        return np.zeros((xs.shape[0], 0))
    ca = np.stack([xs[:, T.res_atoms[i]["CA"]] for i in range(res[0] - 2, res[-1] + 3)], 1)     # (K, R + 4, 3)
    o_ok = all("O" in T.res_atoms[i] for i in range(res[0] - 1, res[-1] + 1))
    out = []
    for k, i in enumerate(res):
        c = [ca[:, k + d] for d in range(5)]
        mi, mo = _dihedral(c[0], c[1], c[2], c[3]), _dihedral(c[1], c[2], c[3], c[4])
        u, v = c[1] - c[2], c[3] - c[2]
        th = np.degrees(np.arccos(np.clip((u * v).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1), -1, 1)))
        nm = str(T.res_name[i])
        cls = "gly" if nm == "GLY" else "pro" if nm == "PRO" else "general"
        lev = G[("ca", cls)].level(mi, mo, th)
        if o_ok:
            o1, o2 = xs[:, T.res_atoms[i - 1]["O"]], xs[:, T.res_atoms[i]["O"]]
            x1 = cablam._closest_on_line(c[1], c[2], o1)
            x2 = cablam._closest_on_line(c[2], c[3], o2)
            nu = _dihedral(o1, x1, x2, o2)
            lev = np.minimum(lev, G[("co", cls)].level(mi, mo, nu))
        out.append(lev)
    return np.stack(out, 1)


def _env(eng, x: np.ndarray, a: int, b: int, reach: float = 14.0):
    """Atoms near the stretch that are not in it or its anchors (for clashes), and their radii."""
    from .restraints import RADII
    T = eng.T
    inside = np.isin(T.atom_res, np.arange(a - 1, b + 2))
    cen = np.stack([x[T.res_atoms[i]["CA"]] for i in range(a, b + 1)])
    d = np.linalg.norm(x[:, None] - cen[None], axis=2).min(1)
    env = np.flatnonzero(~inside & (d < reach + 3.8 * (b - a + 1) / 2))
    rad = np.asarray([RADII.get(str(e), 1.6) for e in np.asarray(T.el)[env]], np.float64)
    return env, rad


def _bb_atoms(eng, a: int, b: int):
    """Global indices of N, CA, C, O, CB of a .. b and O of a - 1, with their Z."""
    from . import modelrefine as mr
    T = eng.T
    idx = []
    for i in range(a - 1, b + 1):
        for k in (("O",) if i == a - 1 else ("N", "CA", "C", "O", "CB")):
            if k in T.res_atoms[i]:
                idx.append(T.res_atoms[i][k])
    idx = np.asarray(idx, np.int64)
    zz = np.asarray([mr.Z.get(str(T.el[i]), 6) for i in idx], np.float64)
    return idx, zz


def _clash(cand: np.ndarray, rad_c: np.ndarray, envx: np.ndarray, rad_e: np.ndarray) -> np.ndarray:
    """Sum of squared overlaps (vdW sums - 0.75 A) per candidate: cand (K, m, 3)."""
    if not len(envx):
        return np.zeros(cand.shape[0])
    d = np.linalg.norm(cand[:, :, None] - envx[None, None], axis=3)
    ov = np.maximum(0.0, rad_c[None, :, None] + rad_e[None, None] - 0.75 - d)
    return (ov ** 2).sum((1, 2))


# ------------------------------------------------------------------------------------------------- the rebuild
def candidates(eng, a: int, b: int, x: np.ndarray | None = None, n_start: int | None = None, seed: int = 0,
               keep: int | None = None, log=None) -> dict:
    """Up to `keep` distinct rebuilt stretches a .. b, best first: {"x": [coordinates], "score": [...], ...}."""
    from .restraints import RADII
    t0 = time.perf_counter()
    x = (eng.x if x is None else x).astype(np.float64)
    T = eng.T
    ch = _Chain(eng, x, a, b)
    names, pct_grids, surf = _rama_tables()
    cls = _classes(eng, a, b)                            # a - 1 .. b + 1; cis-Pro where the peptide before it is cis
    cls = [cls[0]] + [("cispro" if c == "transpro" and ch.omega[k] == 0 else c) for k, c in enumerate(cls[1:])]
    cls_st = cls[1:-1]
    rng = np.random.default_rng(seed)
    K = int(N_START if n_start is None else n_start)
    keep = KEEP if keep is None else keep
    tors = np.empty((K, 1 + 2 * ch.n))
    tors[:, 0] = ch.psi0 + rng.normal(0, 15.0, K)        # the first anchor's psi stays near its own
    for k in range(ch.n):
        pp = _sample(pct_grids[cls_st[k]], K, rng)
        if ch.pro[k]:
            pp[:, 0] = ch.phi0[k]
        tors[:, 1 + 2 * k], tors[:, 2 + 2 * k] = pp[:, 0], pp[:, 1]
    tors[0, 0] = ch.psi0                                 # start 0: the present conformation, ideal geometry
    tors[0, 1::2], tors[0, 2::2] = ch.phi0, ch.psi0s
    P = ch.ccd(ch.build(tors))
    tors = ch.torsions(P)
    t_ccd = time.perf_counter() - t0
    # polish: torsions by Adam on closure + Ramachandran + map + clashes
    dev = eng.dev
    env, rad_e = _env(eng, x, a, b)
    bbi, zz = _bb_atoms(eng, a, b)
    envx_t = torch.as_tensor(x[env], dtype=torch.float32, device=dev)
    rad_e_t = torch.as_tensor(rad_e, dtype=torch.float32, device=dev)
    surf_t = torch.as_tensor(surf, dtype=torch.float32, device=dev)
    ci = torch.as_tensor([names.index(c) for c in cls[:-1]], device=dev)      # a - 1 (its psi moves) .. b
    tgt = torch.as_tensor(ch.target, dtype=torch.float32, device=dev)
    th = torch.as_tensor(tors, dtype=torch.float32, device=dev).requires_grad_(True)
    free = torch.ones_like(th)
    free[:, 1::2][:, torch.as_tensor(ch.pro, device=dev)] = 0.0          # Pro phi held
    opt = torch.optim.Adam([th], lr=2.0)
    rad_bb = torch.as_tensor([RADII.get("N", 1.55), RADII.get("C", 1.75), RADII.get("C", 1.75)], dtype=torch.float32, device=dev)
    zbb = torch.as_tensor([7.0, 6.0, 6.0], dtype=torch.float32, device=dev)
    n0, n1 = surf.shape[1:]
    phi_a1 = torch.full((1, 1), ch.phi_prev, dtype=torch.float32, device=dev)

    def rama_e(ph, ps):
        u = ((ph + 180.0) % 360.0) / (360.0 / n0) - 0.5
        v = ((ps + 180.0) % 360.0) / (360.0 / n1) - 0.5
        i, j = torch.floor(u), torch.floor(v)
        fu, fv = u - i, v - j
        i, j = i.long() % n0, j.long() % n1
        i1, j1 = (i + 1) % n0, (j + 1) % n1
        g = surf_t[ci]                                    # (n, 180, 180)
        r_ = torch.arange(len(ci), device=dev)[None].expand_as(i)
        return ((1 - fu) * (1 - fv) * g[r_, i, j] + fu * (1 - fv) * g[r_, i1, j] + (1 - fu) * fv * g[r_, i, j1]
                + fu * fv * g[r_, i1, j1])
    for step in range(POLISH_STEPS):
        opt.zero_grad()
        Pt = ch.build(th)                                 # (K, 3n+3, 3)
        gap = ((Pt[:, -3:] - tgt) ** 2).sum((1, 2))
        e_r = rama_e(torch.cat([phi_a1.expand(K, 1), th[:, 1::2]], 1), torch.cat([th[:, :1], th[:, 2::2]], 1)).sum(1)
        q = Pt[:, :-3].reshape(-1, 3)
        rho = eng.level.rho(q).reshape(K, ch.n, 3)
        e_m = -(rho * zbb).sum((1, 2)) / 6.5
        d = torch.cdist(Pt[:, :-3].reshape(K, -1, 3), envx_t[None].expand(K, -1, -1)) if len(env) else None
        e_c = 0.0
        if d is not None:
            ov = torch.relu(rad_bb.repeat(ch.n)[None, :, None] + rad_e_t[None, None] - 0.75 - d)
            e_c = (ov ** 2).sum((1, 2))
        w_gap = 4.0 + 46.0 * step / POLISH_STEPS          # closure held harder as the polish goes
        loss = (w_gap * gap + e_r + W_MAP * e_m + W_CLASH * e_c).sum()
        loss.backward()
        th.grad.mul_(free)
        opt.step()
    with torch.no_grad():
        tors = th.detach().cpu().numpy().astype(np.float64)
    P = ch.ccd(ch.build(tors), sweeps=12, tol=0.02)       # the last of the gap
    gap = ch.gap(P)
    ok = np.flatnonzero(gap < CLOSE_A)
    t_pol = time.perf_counter() - t0 - t_ccd
    if not len(ok):
        raise ValueError(f"no rebuilt stretch closed onto residue {b + 1} (best gap {gap.min():.2f} A): "
                         "lengthen the stretch")
    P = P[ok]
    tors = ch.torsions(P)
    # full atoms and scores
    XS = np.stack([_full_atoms(eng, x, ch, p) for p in P])
    rad_bbi = np.asarray([RADII.get(str(T.el[i]), 1.6) for i in bbi], np.float64)
    with torch.no_grad():
        rho = eng.level.rho(torch.as_tensor(XS[:, bbi].reshape(-1, 3), dtype=torch.float32, device=dev))
    rho = rho.cpu().numpy().astype(np.float64).reshape(len(P), -1)
    s_map = (rho * zz).sum(1) / zz.sum()
    phi_all, psi_all = _phi_psi(eng, XS, a, b)          # a - 1 .. b + 1
    pct = np.stack([_pct(pct_grids[c], phi_all[:, k], psi_all[:, k]) for k, c in enumerate(cls)], 1)
    s_rama = np.nansum(np.log(np.clip(pct, 1e-4, 1.0)), 1)
    clash = _clash(XS[:, bbi], rad_bbi, x[env], rad_e)
    lev = _ca_levels(eng, XS, a, b)
    s_ca = np.log(np.clip(lev, 1e-3, 1.0)).sum(1) if lev.shape[1] else np.zeros(len(P))
    score = W_MAP_SCORE * s_map * len(bbi) / 6.5 + s_rama - W_CLASH * clash + W_CA * s_ca
    order = np.argsort(-score)
    cas = np.asarray([T.res_atoms[i]["CA"] for i in range(a, b + 1)])
    picked = []
    for k in order:
        if all(np.sqrt(((XS[k, cas] - XS[j, cas]) ** 2).sum(-1).mean()) >= DISTINCT_A for j in picked):
            picked.append(int(k))
        if len(picked) >= keep:
            break
    out = dict(a=int(a), b=int(b), x=[XS[k] for k in picked], score=[round(float(score[k]), 3) for k in picked],
               map=[round(float(s_map[k]), 3) for k in picked], rama=[round(float(s_rama[k]), 3) for k in picked],
               clash=[round(float(clash[k]), 3) for k in picked], ca=[round(float(s_ca[k]), 3) for k in picked],
               gap=[round(float(gap[ok][k]), 3) for k in picked], closed=int(len(ok)), starts=K,
               seconds=dict(ccd=round(t_ccd, 2), polish=round(t_pol, 2)))
    if log:
        log(f"[rebuild] {a}..{b}: {len(ok)} of {K} closed, {len(picked)} kept, "
            f"{time.perf_counter() - t0:.2f} s")
    return out


def _phi_psi(eng, XS: np.ndarray, a: int, b: int):
    """phi, psi (K, n + 2) of residues a - 1 .. b + 1 in coordinates XS (K, natoms, 3); NaN where undefined."""
    T = eng.T
    K = XS.shape[0]
    rr = list(range(a - 1, b + 2))
    ph, ps = np.full((K, len(rr)), np.nan), np.full((K, len(rr)), np.nan)
    for k, i in enumerate(rr):
        at = T.res_atoms[i]
        if i > 0 and "C" in T.res_atoms[i - 1]:
            ph[:, k] = _dihedral(XS[:, T.res_atoms[i - 1]["C"]], XS[:, at["N"]], XS[:, at["CA"]], XS[:, at["C"]])
        if i + 1 < eng.nres and "N" in T.res_atoms[i + 1]:
            ps[:, k] = _dihedral(XS[:, at["N"]], XS[:, at["CA"]], XS[:, at["C"]], XS[:, T.res_atoms[i + 1]["N"]])
    return ph, ps


def _fit_side_chains(eng, xs: np.ndarray, a: int, b: int) -> tuple[np.ndarray, list]:
    """The rotamer auto-fit (modeltools.rotamer_options, best) on each residue of the stretch with chi angles."""
    from . import modeltools as mt
    done = []
    for i in range(a, b + 1):
        try:
            o = mt.rotamer_options(eng, i, xs)
        except ValueError:
            continue
        k = o["options"][0]["index"]
        _r, cands, idx = eng._rotamers
        xs = xs.copy()
        xs[idx[3:]] = cands[k]
        done.append(int(i))
    eng._rotamers = None
    return xs, done


def rebuild_start(eng, r: int | None = None, residues=None, index: int | str = "best", x: np.ndarray | None = None,
                  flank: int = FLANK, log=None) -> tuple[dict, np.ndarray, dict]:
    """(zone = the stretch and its anchors, start coordinates = candidate `index` with its side chains fitted, a note).
    Candidates are made once per stretch and coordinates (eng._rebuild) so "next" (index 1, 2, ...) steps through them."""
    a, b = stretch(eng, r, residues, flank)
    X0 = eng.x if x is None else x
    key = (a, b, hash(np.asarray(X0, np.float32).tobytes()), id(eng.T), id(eng.level))
    c = getattr(eng, "_rebuild", None)
    if c is None or c[0] != key:
        c = (key, candidates(eng, a, b, X0, log=log))
        eng._rebuild = c
    cand = c[1]
    n = len(cand["x"])
    i = 0 if index in ("best", None) else int(index) % n
    xs, fitted = _fit_side_chains(eng, cand["x"][i].astype(eng.x.dtype), a, b)
    z = eng.zone_of(list(range(a - 1, b + 2)))
    note = dict(rebuild=[int(a), int(b)], candidate=i, candidates=n, closed=cand["closed"], starts=cand["starts"],
                score=cand["score"][i], map=cand["map"][i], rama=cand["rama"][i], clash=cand["clash"][i],
                ca=cand["ca"][i], gap=cand["gap"][i], side_chains=fitted, seconds=cand["seconds"])
    return z, xs, note
