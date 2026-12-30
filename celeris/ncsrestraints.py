# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Non-crystallographic symmetry (NCS) and strict symmetry in model refinement (RefineModel, modelrefine.refine_model).

Two independent parts, both off unless the user asks (the map's symmetry is never guessed):

NCS restraints (`ncs` = auto / stated). Copies of a chain are found by sequence and superposition (modelncs.find: the
same rule the Refine model page uses) or are the chains the user states (`ncs_groups`: "A,B,C; D:10-80,E:10-80" - groups
split by ";", chains by ","; a residue range "chain:first-last" limits a chain to those residues). Each group pairs the
atoms of its copies by residue column and atom name (a column whose residue types differ: main chain and CB). The term
(`NCSTerm`) is, for every group, the deviation of each copy's atoms from the group's mean after the copy is fitted onto
the reference copy by the best rigid operator (Kabsch on the paired C-alphas, refitted at every evaluation; the gradient leaves out the
fit's own dependence on the coordinates, a descent direction within a few percent of the exact one):

    d_a = | R_c x_a + t_c - mean_a |,   r = d / sigma,   e = r^2 / (1 + r^2 / alpha^2),   alpha = cutoff / sigma

the Geman-McClure form of the other distance restraints (harmonic near the mean, at most alpha^2 far from it), so an
atom where a copy really differs (a loop in another environment, a different rotamer the density supports) stops
pulling beyond `ncs_cutoff_a` and the density decides. The mean, not one copy, is the target: no copy is privileged.

Strict symmetry (`symmetry`, `helical_rise_a`, `helical_twist_deg`: stated by the user, about the map's centre as the
reconstruction's symmetry axes are). The operators are modelstretch.symmetry_operators' (point group Cn / Dn / T / O / I
times the helical screw about z). A copy of a group is tied to the group's reference copy by the operator (and the
number of screw steps) that best superposes the reference's C-alphas on it, if they agree within `symmetry_tol_a`; a
copy that no stated operator reproduces stays free and is named. Refinement then moves the reference copy only: the
tied copies are generated from it at every evaluation (`SymmetryTie.expand`, differentiable, so every copy's map fit,
geometry and contacts act on the one asymmetric unit) and are identical to it by construction in the written model -
the contacts between layers (clashes, the cross-beta ladder's 4.7 - 4.8 A stacking) are those of the whole assembly.

The reference copy of a group is the one nearest the group's centroid (a middle layer of a fibril sees both neighbours).
"""
from __future__ import annotations

import numpy as np
import torch

from . import gpu, modelncs

SIGMA_A = 0.2                  # ncs_sigma_a: the spread of copies expected where the map agrees (A, from the group's mean)
CUTOFF_A = 1.0                 # ncs_cutoff_a: beyond this deviation an atom's restraint stops growing (A)
SYMMETRY_TOL_A = 6.0           # symmetry_tol_a: C-alpha rms after the best stated operator for a copy to be tied (A)
MAIN_PLUS = ("N", "CA", "C", "O", "CB")


class _View:
    """modelncs.find's engine: the heavy atoms of the refinement topology."""
    def __init__(self, model, x):
        self.model = model
        self.x = np.asarray(x, np.float64)
        self.topo = ("ncsrestraints", len(model))
        self.origin, self.apix = np.zeros(3), 1.0
        self.ncs = None
        self.edit_path = None
        self.ncs_user = []


def parse_groups(text: str) -> list:
    """"A,B; C:10-80,D:10-80" -> [[("A", None, None), ("B", None, None)], [("C", 10, 80), ("D", 10, 80)]]. A chain without a
    range is whole. Raises ValueError naming the part that does not parse."""
    out = []
    for part in str(text or "").replace("\n", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        g = []
        for tok in part.replace(" ", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            ch, _, rng = tok.partition(":")
            lo = hi = None
            if rng:
                a, _, b = rng.partition("-")
                try:
                    lo, hi = int(a), int(b)
                except ValueError:
                    raise ValueError(f"ncs_groups: {tok!r} - a range is first-last, e.g. A:10-80") from None
                if hi < lo:
                    raise ValueError(f"ncs_groups: {tok!r} - the range ends before it starts")
            g.append((ch, lo, hi))
        if len(g) < 2:
            raise ValueError(f"ncs_groups: {part!r} - a group needs at least two chains")
        chains = [c for c, _, _ in g]
        if len(set(chains)) != len(chains):
            raise ValueError(f"ncs_groups: {part!r} names a chain twice")
        out.append(g)
    seen = {}
    for g in out:
        for c, _, _ in g:
            if c in seen:
                raise ValueError(f"ncs_groups: chain {c} is in two groups")
            seen[c] = True
    return out


def check_settings(ncs: str, groups: str, sigma: float, cutoff: float, symmetry: str, rise: float, twist: float,
                   tol: float, who: str = "RefineModel", fit: bool = False) -> None:
    """The settings' refusals, at make: one rule for the form, the API and the run."""
    if str(ncs or "off").lower() not in ("off", "auto", "stated"):
        raise ValueError(f"{who}: ncs {ncs!r} - off, auto (copies found by sequence and structure) or stated (ncs_groups)")
    if str(ncs or "off").lower() == "stated" and not str(groups or "").strip():
        raise ValueError(f"{who}: ncs stated needs ncs_groups, e.g. \"A,B,C\"")
    if str(groups or "").strip():
        parse_groups(groups)
    if sigma <= 0 or cutoff <= 0:
        raise ValueError(f"{who}: ncs_sigma_a and ncs_cutoff_a are distances in A above 0")
    sym = str(symmetry or "off").strip()
    if sym.lower() == "map":
        if rise or twist:
            raise ValueError(f"{who}: symmetry map takes the rise and twist from the map's job: leave helical_rise_a / "
                             "helical_twist_deg at 0, or state the symmetry yourself")
        if tol <= 0:
            raise ValueError(f"{who}: symmetry_tol_a is a distance in A above 0")
    elif sym.lower() != "off":
        from .abinitio import symmetry_ops
        try:
            symmetry_ops(sym.upper())
        except ValueError as e:
            raise ValueError(f"{who}: symmetry {symmetry!r}: {e}") from None
        if (rise and not twist) or (twist and not rise):
            raise ValueError(f"{who}: a helical symmetry needs both helical_rise_a and helical_twist_deg")
        if sym.upper() == "C1" and not rise:
            raise ValueError(f"{who}: symmetry C1 without a rise and twist is no symmetry: use off")
        if tol <= 0:
            raise ValueError(f"{who}: symmetry_tol_a is a distance in A above 0")
    elif rise or twist:
        raise ValueError(f"{who}: helical_rise_a / helical_twist_deg need symmetry (C1 for a helix alone, or a point group)")
    if fit and sym.lower() == "off":
        raise ValueError(f"{who}: symmetry_fit needs symmetry (the symmetry whose operators it fits)")


# ------------------------------------------------------------------------------------------------- finding the copies
def _residue_atoms(model):
    """{residue index: {atom name: atom index}} and the residue table (modelgeom.residues)."""
    from . import modelgeom as mg
    rr = mg.residues(model)
    nm = model.name.astype(str)
    at = []
    for r in range(len(rr["start"])):
        s, e = int(rr["start"][r]), int(rr["end"][r])
        d = {}
        for a in range(s, e):
            d.setdefault(nm[a], a)
        at.append(d)
    return at, rr


def _subset_chain(c: dict, lo, hi) -> dict:
    if lo is None:
        return c
    from . import modelgeom as mg
    nums = mg.resnum_int(c["num"])
    keep = np.flatnonzero((nums >= lo) & (nums <= hi))
    return {k: [v[i] for i in keep] for k, v in c.items()}


def find_groups(model, x, ncs: str = "auto", groups_text: str = "", log=print) -> dict:
    """The copies of the model: {groups: [{chains, idx (copies, atoms) atom indices or -1, ca (copies, columns), stated}],
    notes: [str]}. ncs auto: the chains modelncs.find pairs plus the stated groups; stated: the stated groups only."""
    eng = _View(model, x)
    ch = modelncs._chains(eng)
    at, rr = _residue_atoms(model)
    notes, out = [], []
    stated = parse_groups(groups_text)
    for g in stated:
        for c, _, _ in g:
            if c not in ch:
                raise ValueError(f"ncs_groups: chain {c} is not in the model (it has {', '.join(sorted(ch))})")
    ca_of = modelncs._ca_of

    def build(chains, cols, is_stated):
        n, ncol = len(chains), len(cols[0])
        # atoms per column: names present in at least two copies
        atoms, cas = [], []
        for j in range(ncol):
            res = [int(cols[k][j]) for k in range(n)]
            names = [rr["name"][r] if r >= 0 else None for r in res]
            ref_names = set()
            for r in res:
                if r >= 0:
                    ref_names |= set(at[r])
            same = len({nme for nme in names if nme is not None}) == 1
            for an in sorted(ref_names):
                if not same and an not in MAIN_PLUS:
                    continue
                row = [at[r].get(an, -1) if r >= 0 else -1 for r in res]
                if sum(1 for v in row if v >= 0) >= 2:
                    atoms.append(row)
        idx = np.asarray(atoms, np.int64).T if atoms else np.zeros((n, 0), np.int64)
        ca = np.stack([ca_of(eng, np.asarray(cols[k])) for k in range(n)]) if n else np.zeros((0, 0), np.int64)
        return dict(chains=list(chains), idx=idx, ca=ca, stated=is_stated)

    for g in stated:
        chains = [c for c, _, _ in g]
        sub = {c: _subset_chain(ch[c], lo, hi) for c, lo, hi in g}
        first = chains[0]
        mem = {first: [(k, k) for k in range(len(sub[first]["res"]))]}
        for d in chains[1:]:
            r = modelncs.compare(sub[first], sub[d], x, force=True)
            if not r["copy"]:
                notes.append(f"chain {d} could not be paired with chain {first} ({r['why']}): left out of its group")
                continue
            mem[d] = r["pairs"]
        if len(mem) < 2:
            continue
        ncol = len(sub[first]["res"])
        cols = []
        for d, pairs in mem.items():
            col = np.full(ncol, -1, np.int64)
            for k, kb in pairs:
                col[k] = sub[d]["res"][kb]
            cols.append(col)
        # (the first chain's own residues of its range)
        cols[0] = np.asarray(sub[first]["res"], np.int64)
        out.append(build(list(mem), cols, True))
    if str(ncs).lower() == "auto":
        eng.ncs_user = [[c for c, _, _ in g] for g in stated]
        N = modelncs.find(eng)
        for G in N["groups"]:
            if G.get("user"):
                continue
            out.append(build(G["chains"], [np.asarray(G["cols"][c], np.int64) for c in G["chains"]], False))
        for near in N.get("near", []):
            notes.append(f"chain {near['chain']} resembles chain {near['of']} but is not a copy ({near.get('why')}): not restrained")
    return dict(groups=out, notes=notes)


def reference_copy(g: dict, x: np.ndarray, density=None) -> int:
    """The copy the others are measured against (and, in strict symmetry, generated from). With the map (density: (volume
    (z, y, x), apix, origin)): the copy whose C-alphas sit in the highest density - a copy displaced out of its density
    (a register shifted by one layer, a chain moved) must not be the asymmetric unit. Without: the copy nearest the
    group's centroid (its C-alphas)."""
    cent, dens = [], []
    for k in range(len(g["chains"])):
        a = g["ca"][k]
        a = a[a >= 0]
        cent.append(x[a].mean(0) if len(a) else np.full(3, np.nan))
        if density is not None:
            from scipy.ndimage import map_coordinates
            v, apix, o = density
            v = v.detach().cpu().numpy() if torch.is_tensor(v) else v
            q = (x[a] - np.asarray(o, np.float64)) / float(apix)
            dens.append(float(map_coordinates(np.asarray(v), q[:, ::-1].T, order=1, mode="nearest").mean()) if len(a) else -np.inf)
    if density is not None:
        return int(np.argmax(dens))
    cent = np.asarray(cent)
    mid = np.nanmean(cent, axis=0)
    return int(np.nanargmin(np.linalg.norm(cent - mid, axis=1)))


def _ordered(g: dict, ref: int) -> dict:
    """The group with its reference copy first."""
    order = [ref] + [k for k in range(len(g["chains"])) if k != ref]
    return dict(g, chains=[g["chains"][k] for k in order], idx=g["idx"][order], ca=g["ca"][order])


# ------------------------------------------------------------------------------------------------- the restraint
def fit_operators(P: torch.Tensor, Q: torch.Tensor, ok: torch.Tensor, cutoff: float = CUTOFF_A, rounds: int = 3):
    """Rigid operators (R (c, 3, 3), t (c, 3)) moving each copy's points P (c, k, 3) onto Q (k, 3) over the columns ok (c, k):
    least squares (Kabsch), then `rounds` of reweighting by 1 / (1 + (d / cutoff)^2)^2 so that a C-alpha where the copy
    really differs does not turn the whole copy. No gradient."""
    with torch.no_grad():
        dev = P.device
        P, Q = gpu.exact(P), gpu.exact(Q)                # float64 (on the host on MPS, which has none)
        w = gpu.exact(ok)
        w0 = w
        R = t = None
        for it in range(rounds + 1):
            n = w.sum(1).clamp_min(1e-9)
            pc = (P * w[..., None]).sum(1) / n[:, None]
            qc = (Q[None] * w[..., None]).sum(1) / n[:, None]
            Pc, Qc = (P - pc[:, None]) * w[..., None], (Q[None] - qc[:, None]) * w[..., None]
            H = torch.einsum("cki,ckj->cij", Pc, Qc)
            U, _S, Vh = torch.linalg.svd(H)
            d = torch.sign(torch.linalg.det(Vh.transpose(1, 2) @ U.transpose(1, 2)))
            d = torch.where(d == 0, torch.ones_like(d), d)
            D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], 1))
            R = Vh.transpose(1, 2) @ D @ U.transpose(1, 2)
            t = qc - torch.einsum("cij,cj->ci", R, pc)
            if it < rounds:
                dist = (torch.einsum("cij,ckj->cki", R, P) + t[:, None] - Q[None]).norm(dim=-1)
                w = w0 / (1 + (dist / cutoff) ** 2) ** 2
        return R.float().to(dev), t.float().to(dev)


class NCSTerm:
    """The NCS energy over a topology's atoms (see the module text). groups: find_groups' (each reference-first)."""

    def __init__(self, groups: list, dev, sigma: float = SIGMA_A, cutoff: float = CUTOFF_A, skip=None):
        self.dev = dev
        self.sigma, self.cutoff = float(sigma), float(cutoff)
        self.alpha = self.cutoff / self.sigma
        self.groups = []
        for g in groups:
            idx = torch.as_tensor(g["idx"], device=dev, dtype=torch.long)
            ca = torch.as_tensor(g["ca"], device=dev, dtype=torch.long)
            if skip is not None:                       # copies tied by symmetry: the term acts among the free ones
                keep = [k for k, c in enumerate(g["chains"]) if c not in skip]
                if len(keep) < 2:
                    continue
                idx, ca = idx[keep], ca[keep]
                chains = [g["chains"][k] for k in keep]
            else:
                chains = g["chains"]
            self.groups.append(dict(chains=chains, idx=idx, valid=idx >= 0, ca=ca.clamp_min(0), ca_ok=ca >= 0,
                                    idx0=idx.clamp_min(0)))

    def __len__(self):
        return sum(g["idx"].shape[0] * g["idx"].shape[1] for g in self.groups)

    def aligned(self, x: torch.Tensor, g: dict) -> tuple:
        """(Y (copies, atoms, 3) every copy fitted onto the first, V (copies, atoms) valid)."""
        xc = x[g["idx0"]]                                               # (c, m, 3)
        ca_ok = g["ca_ok"] & g["ca_ok"][0][None]
        P = x[g["ca"]]                                                  # (c, k, 3)
        Q = P[0]
        R, t = fit_operators(P, Q, ca_ok, self.cutoff)
        R[0], t[0] = torch.eye(3, device=x.device), torch.zeros(3, device=x.device)
        few = ca_ok.sum(1) < 3                                          # (a copy with too few shared C-alphas: not fitted)
        Y = torch.einsum("cij,cmj->cmi", R, xc) + t[:, None]
        V = g["valid"] & ~few[:, None]
        V[0] = g["valid"][0]
        return Y, V

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        total = x.new_zeros(())
        for g in self.groups:
            Y, V = self.aligned(x, g)
            Vf = V.to(Y.dtype)
            n = Vf.sum(0)
            mean = (Y * Vf[..., None]).sum(0) / n.clamp_min(1.0)[:, None]
            r2 = ((Y - mean[None]) ** 2).sum(-1) / (self.sigma ** 2)
            e = r2 / (1 + r2 / (self.alpha ** 2))
            total = total + (e * Vf * (n >= 2).to(Y.dtype)[None]).sum()
        return total

    def spread(self, x: torch.Tensor) -> list:
        """Per group: rms deviation of the copies from the group's mean (A), all paired atoms and C-alphas, and the copies'
        own rms against the mean; no gradient."""
        out = []
        with torch.no_grad():
            for g in self.groups:
                Y, V = self.aligned(x, g)
                Vf = V.to(Y.dtype)
                n = Vf.sum(0)
                mean = (Y * Vf[..., None]).sum(0) / n.clamp_min(1.0)[:, None]
                d2 = ((Y - mean[None]) ** 2).sum(-1)
                m = (Vf * (n >= 2).to(Y.dtype)[None])
                per = ((d2 * m).sum(1) / m.sum(1).clamp_min(1.0)).sqrt()
                allr = float(((d2 * m).sum() / m.sum().clamp_min(1.0)).sqrt())
                out.append(dict(chains=list(g["chains"]), atoms=int((n >= 2).sum()), rms_a=round(allr, 3),
                                per_copy_a=[round(float(v), 3) for v in per]))
        return out


# ------------------------------------------------------------------------------------------------- strict symmetry
class SymmetryTie:
    """Copies generated from the reference copy by stated operators: expand(x) puts every tied copy's atoms at
    R x_reference + t (differentiable); the reference and the free atoms are untouched."""

    def __init__(self, ties: list, dev):
        # ties: [(target atoms (m,), source atoms (m,), R (3, 3), t (3,))]
        self.dev = dev
        self.ties = [(torch.as_tensor(a, device=dev, dtype=torch.long), torch.as_tensor(b, device=dev, dtype=torch.long),
                      torch.as_tensor(R, device=dev, dtype=torch.float32), torch.as_tensor(t, device=dev, dtype=torch.float32))
                     for a, b, R, t in ties if len(a)]

    def free_rows(self, n: int) -> torch.Tensor:
        """Atoms that are not generated from another (the variables of the refinement), (n,) bool."""
        m = torch.ones(n, dtype=torch.bool, device=self.dev)
        for a, _b, _R, _t in self.ties:
            m[a] = False
        return m

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        if not self.ties:
            return x
        y = x
        for a, b, R, t in self.ties:
            y = y.index_put((a,), x[b] @ R.T + t)
        return y


    def share(self, values: np.ndarray) -> np.ndarray:
        """A per-atom value (the B factor) made equal across the copies: each reference atom and its tied copies take their
        mean (a tied copy is the reference's image, so one atom has one B)."""
        v = np.asarray(values, np.float64).copy()
        tot, cnt = v.copy(), np.ones(len(v))
        for a, b, _R, _t in self.ties:
            a, b = a.cpu().numpy(), b.cpu().numpy()
            np.add.at(tot, b, v[a])
            np.add.at(cnt, b, 1.0)
        mean = tot / cnt
        out = v.copy()
        for a, b, _R, _t in self.ties:
            a, b = a.cpu().numpy(), b.cpu().numpy()
            out[b] = mean[b]
            out[a] = mean[b]
        return out


def b_spread(groups: list, B: np.ndarray, only=None) -> list:
    """Per group: the mean absolute difference of B between a copy's atoms and the reference copy's (A^2), and the mean B;
    `only`: the chains to compare (the tied copies: the others are different molecules of the group)."""
    out = []
    for g in groups:
        d = []
        for k in range(1, len(g["chains"])):
            if only is not None and g["chains"][k] not in only:
                continue
            m = (g["idx"][0] >= 0) & (g["idx"][k] >= 0)
            d.append(np.abs(B[g["idx"][k][m]] - B[g["idx"][0][m]]))
        d = np.concatenate(d) if d else np.zeros(0)
        allb = np.concatenate([B[g["idx"][k][g["idx"][k] >= 0]] for k in range(len(g["chains"]))])
        out.append(dict(reference=g["chains"][0], mean_abs_diff_a2=round(float(d.mean()), 2) if len(d) else 0.0, mean_b_a2=round(float(allb.mean()), 1)))
    return out


def stated_operators(sym: str, rise: float, twist: float, n_copies: int, centre: np.ndarray) -> list:
    """modelstretch.symmetry_operators about `centre`: [(S, offset)] with x -> S (x - c) + c + t as (R, t) of x -> R x + t_total."""
    from .modelstretch import symmetry_operators
    ops = symmetry_operators(sym, rise, twist, n_helical=n_copies if rise else 0)
    out = []
    for S, t in ops:
        out.append((np.asarray(S, np.float64), centre - S @ centre + np.asarray(t, np.float64)))
    return out


def tie_groups(groups: list, x: np.ndarray, ops: list, tol: float, dev) -> tuple:
    """Each group's other copies tied to its reference (the first) by a stated operator that superposes the reference's
    C-alphas on them within tol. One operator ties one copy: the pairs are taken in order of their fit (a copy displaced
    onto another's place - a chain moved by a layer - gets no operator, the copy that belongs there does). Returns
    (SymmetryTie, record, tied chain names)."""
    ties, rec, tied, assign = [], [], set(), []
    for gi, g in enumerate(groups):
        ref = g["chains"][0]
        cand, per = [], {}
        for k in range(1, len(g["chains"])):
            a, b = g["ca"][0], g["ca"][k]
            ok = (a >= 0) & (b >= 0)
            if ok.sum() < 3:
                per[k] = dict(chain=g["chains"][k], tied=False, why="too few paired C-alphas")
                continue
            P, Q = x[a[ok]], x[b[ok]]
            best = (None, np.inf)
            for oi, (R, t) in enumerate(ops):
                if oi == 0:                               # (the identity is no copy)
                    continue
                e = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1))))
                if e <= tol:
                    cand.append((e, k, oi))
                if e < best[1]:
                    best = (oi, e)
            per[k] = dict(chain=g["chains"][k], tied=False, rms_a=round(best[1], 2),
                          why=f"no stated operator reproduces it within {tol:g} A (best {best[1]:.1f} A)")
        used_k, used_o = set(), set()
        for e, k, oi in sorted(cand):
            if k in used_k:
                continue
            if oi in used_o:
                continue
            used_k.add(k)
            used_o.add(oi)
            R, t = ops[oi]
            row0, rowk = g["idx"][0], g["idx"][k]
            m = (row0 >= 0) & (rowk >= 0)
            ties.append((rowk[m], row0[m], R, t))
            tied.add(g["chains"][k])
            assign.append((gi, k, int(oi)))
            per[k] = dict(chain=g["chains"][k], tied=True, rms_a=round(e, 2), operator=int(oi))
        for k in per:
            if not per[k]["tied"] and k not in used_k and per[k].get("why", "").startswith("no stated") and any(c[1] == k for c in cand):
                per[k]["why"] = "another copy fits the operator it would take better"
        rec.append(dict(reference=ref, copies=[per[k] for k in sorted(per)]))
    tie = SymmetryTie(ties, dev)
    tie.assign = assign
    return tie, rec, tied


def symmetrize_start(x: np.ndarray, tie: SymmetryTie) -> np.ndarray:
    with torch.no_grad():                         # (the operators are float32 on the tie's device)
        y = tie.expand(torch.as_tensor(np.asarray(x), dtype=torch.float32, device=tie.dev))
        return y.cpu().numpy().astype(np.float64)


def ladder_stats(model, x: np.ndarray, max_d: float = 3.5) -> dict:
    """The backbone N...O contacts between different chains (the cross-beta ladder of a fibril): count, mean distance and
    the share of residues with one; reported, not restrained."""
    from scipy.spatial import cKDTree
    nm, ch = model.name.astype(str), model.chain.astype(str)
    N = np.flatnonzero(nm == "N")
    O = np.flatnonzero(nm == "O")
    if not len(N) or not len(O):
        return dict(contacts=0)
    tree = cKDTree(x[O])
    d, j = tree.query(x[N], distance_upper_bound=max_d)
    hit = np.isfinite(d)
    ok = hit.copy()
    ok[hit] = ch[N[hit]] != ch[O[j[hit]]]
    return dict(contacts=int(ok.sum()), mean_d_a=round(float(d[ok].mean()), 3) if ok.any() else None,
                residues_with=round(float(ok.sum()) / max(len(N), 1), 3))


def _rodrigues(n: np.ndarray, ang_deg: float) -> np.ndarray:
    a = np.radians(ang_deg)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def screw_operators_about(point: np.ndarray, axis: np.ndarray, n_fold: int, rise: float, twist: float, n_copies: int) -> list:
    """The helical screws k (|k| <= n_copies) times Cn about the line through `point` along `axis`, as (R, t) of
    x -> R x + t; the identity first."""
    n = axis / np.linalg.norm(axis)
    ks = [0] + [k for j in range(1, int(n_copies) + 1) for k in (j, -j)]
    out = []
    for k in ks:
        for m in range(n_fold):
            R = _rodrigues(n, k * twist + 360.0 * m / n_fold)
            out.append((R, point - R @ point + k * rise * n))
    return out


def _screw_of(R: np.ndarray, t: np.ndarray):
    """(angle deg in (-180, 180], axis n, translation along n, a point of the axis) of x -> R x + t."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.degrees(np.arccos(c))
    if th < 1e-3:
        n = t / max(np.linalg.norm(t), 1e-9)
        return 0.0, n, float(np.linalg.norm(t)), None
    w, V = np.linalg.eig(R)
    n = np.real(V[:, np.argmin(np.abs(w - 1))])
    n = n / np.linalg.norm(n)
    sgn = np.sign(np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) @ n)
    if sgn < 0:
        n = -n
    d = float(t @ n)
    point = np.linalg.lstsq(np.eye(3) - R, t - d * n, rcond=None)[0]
    point = point - (point @ n) * n
    return float(th), n, d, point


def fit_axis(groups: list, x: np.ndarray, sym: str, rise: float, twist: float, centre: np.ndarray, rms_max: float = 2.5):
    """Where the helix axis runs, from the model's own copies and the user's stated screw. Each copy's best rigid fit onto its
    group's reference is a screw about the axis: an angle that the stated twist (and Cn) predicts and a shift along the
    axis of a whole number of rises. Only copies that agree with the stated twist and rise (angle within 10 deg, shift
    within 0.35 rise) are used; the axis direction is their weighted mean and its position the least-squares line they
    share. Returns (point, direction, copies used) or None (a dihedral group; no copy agrees with the stated screw). The
    map's own frame (the axis through the box centre along z, as a reconstruction writes it) is tried first by the
    caller: this is for a deposited map or model whose axis lies elsewhere or is tilted."""
    from .helical import parse_point_group
    try:
        n_fold, dihedral = parse_point_group(str(sym))
    except ValueError:                                  # (T, O, I: no helical axis)
        return None
    if dihedral or not rise:
        return None
    sols = []
    for g in groups:
        for k in range(1, len(g["chains"])):
            a, b = g["ca"][0], g["ca"][k]
            ok = (a >= 0) & (b >= 0)
            if ok.sum() < 6:
                continue
            R, t, rms = modelncs.kabsch(x[a[ok]], x[b[ok]])
            if rms > rms_max:
                continue
            th, n, d, pt = _screw_of(R, t)
            j = int(round(d / rise))
            if abs(d - j * rise) > 0.35 * rise:
                continue
            best = min(abs((th - (j * twist + 360.0 * m / n_fold) + 180.0) % 360.0 - 180.0) for m in range(n_fold))
            if best > 10.0:
                continue
            sols.append((th, n, d, pt, R, t))
    if not sols:
        return None
    ref = max(sols, key=lambda q: abs(np.sin(np.radians(q[0]))))[1]
    dirs = [q[1] * np.sign(q[1] @ ref or 1.0) for q in sols]
    wts = [max(abs(np.sin(np.radians(q[0]))), 0.05) for q in sols]
    n = np.sum([w * v for w, v in zip(wts, dirs)], axis=0)
    n = n / np.linalg.norm(n)
    e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    E = np.stack([e1, np.cross(n, e1)], 1)                    # (3, 2): the plane across the axis
    A, y = [], []
    for (th, nn, d, pt, R, t) in sols:
        if th > 0.3:                                          # (a rotation of 0.3 deg or more says where the axis is)
            A.append(E.T @ (np.eye(3) - R) @ E)
            y.append(E.T @ (t - (t @ n) * n))
    point = centre - (centre @ n) * n                         # (the axis through the map's centre when the copies do not say)
    if A:
        A2, y2 = np.vstack(A), np.concatenate(y)
        if np.linalg.svd(A2, compute_uv=False)[-1] >= 0.03:
            point = E @ np.linalg.lstsq(A2, y2, rcond=None)[0]
    return point, n, len(sols)


FIT_RMS_MAX_A = 3.0          # the fitted screw must reproduce the tied copies' C-alphas this well (rms, A), else the fit is refused
FIT_RISE_MAX = 0.10          # ... and stay within this fraction of the stated rise
FIT_TWIST_MAX_DEG = 3.0      # ... and this many degrees of the stated twist
FIT_FRAME_TURN_DEG, FIT_FRAME_SHIFT_A = 3.0, 3.0        # a fitted axis / frame that moved less than this is not adopted
FIT_SCREW_RISE_A, FIT_SCREW_TWIST_DEG = 0.1, 0.5      # nor a rise / twist that moved less than this (the noise of a model's own copies)
FIT_NOTE_RISE_A, FIT_NOTE_TWIST_DEG = 0.05, 0.1     # a difference from the stated values that the summary names


def _frame_ops(sym: str, rise: float, twist: float, n_copies: int, centre: np.ndarray, p: np.ndarray, frame0) -> list:
    """The operators of the stated symmetry with rise / twist shifted by p[6:8], in the frame moved from the map's by the
    rotation vector p[:3] (after frame0's rotation) and the shift p[3:6] (A): same order as `stated_operators`."""
    from scipy.spatial.transform import Rotation
    from .modelstretch import symmetry_operators
    Q = Rotation.from_rotvec(p[:3]).as_matrix() @ frame0[0]
    u = frame0[1] + p[3:6]
    c = np.asarray(centre, np.float64)
    out = []
    for S, t in symmetry_operators(sym, rise + p[6], twist + p[7], n_helical=n_copies if rise else 0):
        S = np.asarray(S, np.float64)
        R = Q @ S @ Q.T
        out.append((R, Q @ np.asarray(t, np.float64) + (c + u) - R @ (c + u)))
    return out


def fit_symmetry(groups: list, x: np.ndarray, assign: list, sym: str, rise: float, twist: float, centre: np.ndarray,
                 frame0=None, scale_a: float = 1.0):
    """The stated symmetry's operators fitted to the model's own copies: the copies `assign` ties ((group, copy, operator)
    of the stated operators) give the C-alphas that operator k of the reference must reproduce; the fit moves the frame
    (rotation and shift of the axis or the point group's centre) and, with a helical screw, the rise and the twist, by a
    robust (soft-L1) least squares on all copies together. A frame or screw that moved less than the noise floor
    (FIT_*: a model's copies carry the model's own error of about an Angstrom) is not adopted: the starting frame / the
    stated rise and twist stay and the rest is fitted with them held. Returns (operators, rise, twist, parameters, rms per
    assigned copy under the fit, under the start)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    c = np.asarray(centre, np.float64)
    frame0 = frame0 or (np.eye(3), np.zeros(3))
    nmax = max(len(g["chains"]) for g in groups)
    pairs = []
    for gi, k, oi in assign:
        g = groups[gi]
        a, b = g["ca"][0], g["ca"][k]
        ok = (a >= 0) & (b >= 0)
        pairs.append((oi, x[a[ok]], x[b[ok]]))
    helical = bool(rise)

    def resid(p, per_copy=False):
        ops = _frame_ops(sym, rise, twist, nmax, c, p, frame0)
        out = []
        for oi, P, Qc in pairs:
            R, t = ops[oi]
            out.append(P @ R.T + t - Qc)
        if per_copy:
            return [float(np.sqrt(np.mean(np.sum(o ** 2, axis=1)))) for o in out]
        return np.concatenate([o.ravel() for o in out])

    p0 = np.zeros(8)
    scale = np.array([0.02, 0.02, 0.02, 1.0, 1.0, 1.0, 0.05, 0.2])

    def solve(free):
        free = np.asarray(free)

        def f(q):
            p = p0.copy()
            p[free] = q
            return resid(p)
        sol = least_squares(f, p0[free], loss="soft_l1", f_scale=scale_a, x_scale=scale[free])
        p = p0.copy()
        p[free] = sol.x
        return p
    frame, screw = [0, 1, 2, 3, 4, 5], [6, 7]
    p = solve(frame + screw if helical else frame)
    # a change below the noise of a model's own copies (a start that is a Angstrom off follows its own error) is not adopted:
    # the stated values and the starting frame stay, and the rest is fitted with them held
    if helical:
        nv0, nv1 = frame0[0][:, 2], (Rotation.from_rotvec(p[:3]).as_matrix() @ frame0[0])[:, 2]
        shift = float(np.linalg.norm(np.cross(p[3:6], nv0)))
        turn = float(np.degrees(np.arccos(min(1.0, float(nv0 @ nv1)))))
        keep_frame = turn < FIT_FRAME_TURN_DEG and shift < FIT_FRAME_SHIFT_A
        keep_screw = abs(p[6]) < FIT_SCREW_RISE_A and abs(p[7]) < FIT_SCREW_TWIST_DEG
    else:
        keep_frame = float(np.degrees(np.linalg.norm(p[:3]))) < FIT_FRAME_TURN_DEG and float(np.linalg.norm(p[3:6])) < FIT_FRAME_SHIFT_A
        keep_screw = True
    if keep_frame or keep_screw:
        free = ([] if keep_frame else frame) + ([] if keep_screw or not helical else screw)
        p = solve(free) if free else p0.copy()
    return _frame_ops(sym, rise, twist, nmax, c, p, frame0), rise + p[6], twist + p[7], p, resid(p, True), resid(p0, True)


def _frame_from_axis(point: np.ndarray, axis: np.ndarray, centre: np.ndarray):
    """(rotation taking z to `axis`, shift of the axis point from `centre`): the frame in which the stated screw is about z."""
    n = axis / np.linalg.norm(axis)
    v = np.cross([0.0, 0.0, 1.0], n)
    s_, c_ = float(np.linalg.norm(v)), float(n[2])
    if s_ < 1e-9:
        Q = np.eye(3) if c_ > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        Q = np.eye(3) + K + K @ K * ((1 - c_) / s_ ** 2)
    return Q, np.asarray(point, np.float64) - np.asarray(centre, np.float64)


def _fit_and_tie(groups, x, sym, rise, twist, c0, frame0, tol, dev, srec, log):
    """symmetry_fit: fit the stated symmetry's operators to the model's own copies, tie with the fitted operators. Raises a
    ValueError (no tie at all) when the copies do not follow one screw / point group."""
    fr = frame0 or (np.eye(3), np.zeros(3))
    nmax = max((len(g["chains"]) for g in groups), default=1)
    ops0 = _frame_ops(sym, rise, twist, nmax, c0, np.zeros(8), fr)
    tie0, srec0, tied0 = tie_groups(groups, x, ops0, tol, dev)
    if not tied0:
        raise ValueError("symmetry_fit: no copy in the model matches the stated symmetry within symmetry_tol_a "
                         f"({tol:g} A), so there is nothing to fit: check the symmetry, rise and twist, or the model's copies")
    ops, rise_f, twist_f, p, rms_f, rms_0 = fit_symmetry(groups, x, tie0.assign, sym, rise, twist, c0, fr)
    d_rise, d_twist = float(rise_f - rise), float(twist_f - twist)
    bad = float(np.median(rms_f)) if rms_f else np.inf        # (the median: one chain a register off must not refuse the fit)
    if bad > FIT_RMS_MAX_A:
        raise ValueError(f"symmetry_fit: the model's copies do not follow one {sym} symmetry (median fitted rms {bad:.1f} A over "
                         f"{len(rms_f)} copies): fix the model's copies or turn symmetry_fit off")
    if rise and (abs(d_rise) > FIT_RISE_MAX * abs(rise) or abs(d_twist) > FIT_TWIST_MAX_DEG):
        raise ValueError(f"symmetry_fit: the model's copies fit a rise of {rise_f:.3f} A and a twist of {twist_f:.3f} deg, too far from "
                         f"the stated {rise:.3f} A and {twist:.3f} deg: check the stated values and the model's copies")
    tie, srec1, tied = tie_groups(groups, x, ops, tol, dev)
    if len(tied) < len(tied0):
        raise ValueError("symmetry_fit: the fitted operators tie fewer copies than the stated ones: check the model's copies")
    from scipy.spatial.transform import Rotation
    Qf = Rotation.from_rotvec(p[:3]).as_matrix() @ fr[0]
    nv = Qf[:, 2]
    if rise:                         # (about z, the gauge - a turn, a shift along the axis - says nothing: the axis does)
        pt = np.asarray(c0, np.float64) + fr[1] + p[3:6]
        axis = dict(axis_offset_a=round(float(np.linalg.norm(np.cross(c0 - pt, nv))), 2),
                    axis_tilt_deg=round(float(np.degrees(np.arccos(min(1.0, abs(nv[2]))))), 2))
    else:
        axis = dict(frame_turn_deg=round(float(np.degrees(np.linalg.norm(p[:3]))), 3), frame_shift_a=round(float(np.linalg.norm(p[3:6])), 2))
    notes = []
    n_free = sum(1 for q in srec1 for c in q["copies"] if not c["tied"])
    if n_free:
        notes.append(f"{n_free} copy(ies) stay untied: only the copies the stated symmetry ties within symmetry_tol_a ({tol:g} A) "
                     "enter the fit, so a frame that is further off is not found; state the symmetry's frame closer or raise symmetry_tol_a")
    if len(tied0) == 1 and len(groups) == 1:
        notes.append("one copy was tied, so the fit reproduces it exactly and says nothing about the others")
    differs = abs(d_rise) > FIT_NOTE_RISE_A or abs(d_twist) > FIT_NOTE_TWIST_DEG or (not rise and float(np.linalg.norm(p[:3])) > 0.01)
    if differs and rise:
        notes.append(f"the model's copies fit a rise of {rise_f:.3f} A and a twist of {twist_f:.3f} deg, not the stated {rise:.3f} A "
                     f"and {twist:.3f} deg (differences {d_rise:+.3f} A, {d_twist:+.3f} deg): the stated values do not match the "
                     "model, so check them against the map; the fitted ones are used for the tie")
    elif differs:
        notes.append(f"the model's copies sit {axis['frame_turn_deg']:.2f} deg and {axis['frame_shift_a']:.1f} A off the "
                     "stated symmetry's frame: the fitted operators are used for the tie")
    copies = [dict(chain=c["chain"], stated_rms_a=a.get("rms_a"), fitted_rms_a=c.get("rms_a")) for q, r in zip(srec1, srec0)
              for c, a in zip(q["copies"], r["copies"]) if c.get("tied")]
    fit = dict(stated_rise_a=rise, stated_twist_deg=twist, rise_a=round(float(rise_f), 4), twist_deg=round(float(twist_f), 4),
               delta_rise_a=round(d_rise, 4), delta_twist_deg=round(d_twist, 4),
               rms_stated_a=round(float(np.median(rms_0)), 3), rms_fitted_a=round(bad, 3), **axis,
               screw_adopted=bool(rise and (p[6] != 0 or p[7] != 0)), frame_adopted=bool(np.any(p[:6] != 0)),
               differs=bool(differs), copies=copies, notes=notes)
    log(f"[refine] symmetry fit: rise {rise_f:.3f} A (stated {rise:.3f}), twist {twist_f:.3f} deg (stated {twist:.3f}); "
        f"copies' median rms {fit['rms_stated_a']:.2f} -> {bad:.2f} A")
    return tie, srec1, tied, fit


def setup(model, x0, ncs: dict, centre, dev, log=print, density=None) -> dict:
    """What refine_model needs: {term: NCSTerm or None, tie: SymmetryTie or None, record: dict}. ncs: {mode, groups, sigma_a,
    cutoff_a, symmetry, rise_a, twist_deg, tol_a}; centre: the map box's centre (A, x y z); density: (volume, apix, origin)
    for the choice of the reference copy."""
    mode = str(ncs.get("mode", "off")).lower()
    sym = str(ncs.get("symmetry", "off") or "off")
    want_sym = sym.lower() != "off"
    rec = dict(mode=mode, notes=[])
    groups = []
    if mode != "off" or want_sym:
        found = find_groups(model, x0, "auto" if (mode == "auto" or want_sym and mode == "off") else mode, ncs.get("groups", ""), log=log)
        rec["notes"] += found["notes"]
        groups = [_ordered(g, reference_copy(g, x0, density)) for g in found["groups"]]
        if mode == "stated":
            groups = [g for g in groups if g["stated"]]
    tie, tied = None, set()
    if want_sym:
        if not groups:
            rec["notes"].append("symmetry stated, but the model has no chains that are copies of each other: nothing tied")
        rise, twist = float(ncs.get("rise_a", 0.0)), float(ncs.get("twist_deg", 0.0))
        tol = float(ncs.get("tol_a", SYMMETRY_TOL_A))
        c0 = np.asarray(centre, np.float64)
        nmax = max((len(g["chains"]) for g in groups), default=1)
        tie, srec, tied = tie_groups(groups, x0, stated_operators(sym.upper(), rise, twist, nmax, c0), tol, dev)
        axis, frame0 = None, None
        if groups and rise:
            fa = fit_axis(groups, x0, sym.upper(), rise, twist, c0)
            if fa is not None:
                from .helical import parse_point_group
                pt, nv, _used = fa
                ops2 = screw_operators_about(pt, nv, parse_point_group(sym.upper())[0], rise, twist, nmax)
                t2, s2, d2 = tie_groups(groups, x0, ops2, tol, dev)

                def mean_rms(rr):
                    v = [c["rms_a"] for q in rr for c in q["copies"] if c["tied"]]
                    return float(np.mean(v)) if v else np.inf
                # the map's frame is the user's: the model's own axis replaces it only when it ties more copies or
                # reproduces them far better (a deposited map or model whose axis is not the box centre along z)
                if len(d2) > len(tied) or (len(d2) == len(tied) and mean_rms(s2) < 0.5 * mean_rms(srec) and mean_rms(srec) > 0.5):
                    tie, srec, tied = t2, s2, d2
                    frame0 = _frame_from_axis(pt, nv, c0)
                    off = float(np.linalg.norm(np.cross(c0 - pt, nv)))
                    tilt = float(np.degrees(np.arccos(min(1.0, abs(nv[2])))))
                    axis = dict(point_a=[round(float(v), 2) for v in pt], direction=[round(float(v), 4) for v in nv],
                                offset_a=round(off, 2), tilt_deg=round(tilt, 2))
                    log(f"[refine] the symmetry axis lies {off:.1f} A from the map's centre and {tilt:.1f} deg off z: placed by the "
                        f"model's own copies and the stated screw; {len(tied)} chain(s) tied")
        fitrec = None
        if ncs.get("fit"):
            tie, srec, tied, fitrec = _fit_and_tie(groups, x0, sym.upper(), rise, twist, c0, frame0, tol, dev, srec, log)
            rec["notes"] += fitrec.pop("notes")
        far = sum(1 for q in srec for c in q["copies"] if c["tied"] and c["rms_a"] > 1.5)
        # the tied atoms are the polymer atoms paired with the reference copy: a tied chain's ligands, waters, glycans and
        # residues without a partner are not generated from it and refine free (they can differ between copies)
        free = 0
        if tie is not None and tie.ties and tied:
            ch = np.asarray(model.chain).astype(str)
            free = int((np.isin(ch, sorted(tied)) & tie.free_rows(len(ch)).cpu().numpy()).sum())
        rec["symmetry"] = dict(fit=fitrec, symmetry=sym.upper(), rise_a=rise, twist_deg=twist, groups=srec, tied_chains=sorted(tied), axis=axis,
                               tied_over_1_5_a=int(far), untied_atoms_in_tied_chains=free)
        if free:
            rec["notes"].append(f"{free:,} atoms of the tied chains (ligands, waters, glycans or residues without a partner in "
                                "the reference copy) are not tied to it and refine free")
        for s_ in srec:
            for c in s_["copies"]:
                if not c["tied"]:
                    rec["notes"].append(f"chain {c['chain']} is not tied to chain {s_['reference']}: {c['why']}")
                elif c["rms_a"] > 1.5:
                    rec["notes"].append(f"chain {c['chain']} is tied to chain {s_['reference']}, but the model's copy differs "
                                        f"from the stated symmetry by {c['rms_a']:.1f} A (C-alpha rms): check the rise, the twist's sign "
                                        "and the symmetry")
    term = None
    if mode != "off" and groups:
        term = NCSTerm(groups, dev, float(ncs.get("sigma_a", SIGMA_A)), float(ncs.get("cutoff_a", CUTOFF_A)), skip=tied or None)
        if not term.groups:
            term = None
    rec["groups"] = [dict(chains=g["chains"], stated=g["stated"], atoms=int((g["idx"] >= 0).any(0).sum())) for g in groups]
    if mode != "off" and not groups:
        rec["notes"].append("no chains were found that are copies of each other: no NCS restraints")
    if term is not None:
        log(f"[refine] NCS restraints: {len(term.groups)} group(s), sigma {term.sigma:g} A, cutoff {term.cutoff:g} A")
    if tie is not None and tie.ties:
        log(f"[refine] symmetry {sym.upper()}: {len(tied)} chain(s) tied to their group's reference copy")
    return dict(term=term, tie=tie, record=rec, groups=groups)
