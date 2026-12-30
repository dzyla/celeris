# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The views a 3D refinement searches (Refine3D / HeteroRefine / LocalRefine `limit_tilt_deg`, with the optional
`limit_tilt_min_deg` / `limit_tilt_max_deg` edges; `abinitio.refine_particles(limit_tilt=)`; docs/wiki/refine3d.md
"Limiting the views searched").

A pose A (image = A @ volume, RELION's Euler convention) looks along d = A^T e_z = A[2, :] in the map's frame; its
tilt is the angle between d and the map's z axis (RELION's second Euler angle), cos(tilt) = A[2, 2].
limit_tilt_deg X is RELION's --limit_tilt (as that option behaves: tilt folded into -90..90, kept if |tilt| >= X, or
<= |X| for X < 0): X > 0 searches only side views, tilt lo..hi with lo = X, hi = 180 - X; X < 0 only top and bottom
views, tilt <= lo or >= hi with lo = |X|, hi = 180 - |X|; 0 the whole sphere. limit_tilt_min_deg / _max_deg (0: from
X) replace lo / hi, so the top and bottom caps may differ (in C1 a top and a bottom view are different views); the
sign of X still says which side is kept.

Symmetry: with point group G (operators S, map(S r) = map(r)) the poses A and A S give the same image; the copy's view
is S^T d, its cos(tilt) = d . S[:, 2]. A pose is allowed when ANY of its copies is, so a limit never excludes the
symmetry mate of an allowed view (Cn about z: every copy has the same tilt; Dn: the 2-folds take tilt to 180 - tilt, so
for a band symmetric about 90 deg the set is the same for every copy, as before; T / O / I: the copies point anywhere,
and a wide limit may exclude nothing - refine_particles says so). RELION applies its limit to the directions of one
asymmetric unit, which for Cn and for limits symmetric about 90 deg is the same set.

Used by abinitio (tilt_inside / snap_tilt / tilt_share / TiltLimitPrior / global_grid take a ViewLimit as well as a
number): the global and rescue grids keep only allowed directions (finer while they are few: global_grid refine), the
rescue's polishing, the local search (marginalisation, two-stage), the helical search within the priors and the
polarity flips score excluded hypotheses at -inf. Starting poses outside are moved to the nearest allowed view (`snap`)
and, in a one-model refinement that is not helical and has no max_angle, searched again over the allowed views in the
first iteration."""
from __future__ import annotations

import math

import torch

MIN_SHARE = 0.002       # the smallest share of the sphere a limit may leave (C1): top 4 / 176 deg; narrower caps hold
                        # too few directions for a search to sample
COS_TOL = 2e-6          # cos(tilt) this far beyond an edge counts inside: float32 rounding (~6e-8 near the poles), so a
                        # pose put at an edge is never excluded; ~1e-4 deg at 75 deg, 0.1 deg only right at a pole
SNAP_IN_DEG = 0.05      # a moved pose lands this far inside the edge (abinitio.TILT_EDGE_DEG)


def check(mode: str, lo: float, hi: float) -> str:
    """The mode ("side" / "top"), or ValueError naming what is wrong with the two edges (deg)."""
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)) or not 0.0 <= lo < hi <= 180.0:
        raise ValueError(f"view limit: the edges tilt {lo:g} and {hi:g} deg must satisfy 0 <= first < second <= 180 "
                         "(limit_tilt_min_deg / limit_tilt_max_deg; tilt 0 / 180 = top / bottom views, 90 = side views)")
    if mode == "side" and hi - lo < 1.0:
        raise ValueError(f"view limit: tilt {lo:g}-{hi:g} deg leaves less than 1 deg of views to search")
    c = lambda a: math.cos(math.radians(a))      # noqa: E731
    share = (c(lo) - c(hi)) / 2 if mode == "side" else (2 - c(lo) + c(hi)) / 2
    if share < MIN_SHARE:
        raise ValueError(f"view limit: tilt {lo:g} / {hi:g} deg ({mode} views) leaves {share * 100:.2f}% of the viewing "
                         f"directions, too few to search (at least {MIN_SHARE * 100:g}%)")
    if mode == "top":           # each cap kept is either none (its edge at the pole) or one a search can sample
        for cap, edge in (((1 - c(lo)) / 2, lo), ((1 + c(hi)) / 2, hi)):
            if 0.0 < cap < MIN_SHARE / 2:
                raise ValueError(f"view limit: the cap beyond tilt {edge:g} deg holds {cap * 100:.3f}% of the viewing "
                                 f"directions, too few to search: put its edge at the pole (0 / 180: no cap there) or "
                                 f"widen it")
    return mode


def edges(x, lo: float = 0.0, hi: float = 0.0):
    """(mode, lo, hi) of limit_tilt_deg x with the optional edges lo / hi (0: from x), or None when x is 0."""
    x, lo, hi = float(x or 0.0), float(lo or 0.0), float(hi or 0.0)
    if x == 0.0:
        if lo or hi:
            raise ValueError("limit_tilt_min_deg / limit_tilt_max_deg need limit_tilt_deg: a positive value keeps the "
                             "side views between the edges, a negative one the top and bottom views beyond them")
        return None
    if not 0.0 < abs(x) < 90.0:
        raise ValueError(f"limit_tilt_deg {x:g}: |X| must lie between 0 and 90 deg (X > 0 keeps the side views, tilt in "
                         "[X, 180 - X]; X < 0 keeps the top and bottom views, tilt below |X| or above 180 - |X|)")
    a = abs(x)
    mode = "side" if x > 0 else "top"
    lo, hi = (lo or a), (hi or 180.0 - a)
    return check(mode, lo, hi), lo, hi


class ViewLimit:
    """The views searched: mode "side" / "top" with edges lo, hi (deg), symmetry-aware for point group sym; x: the
    limit_tilt_deg it came from (its sign is the mode)."""

    def __init__(self, mode: str, tilt_min_deg: float, tilt_max_deg: float, sym: str = "C1", x: float | None = None):
        if mode not in ("side", "top"):
            raise ValueError(f"view limit mode {mode!r}: side or top")
        self.mode = check(mode, tilt_min_deg, tilt_max_deg)
        from .abinitio import symmetry_ops
        self.lo, self.hi, self.sym = float(tilt_min_deg), float(tilt_max_deg), str(sym or "C1").upper()
        self.x = float(x) if x else (self.lo if mode == "side" else -self.lo)
        self.ops = symmetry_ops(self.sym).float().cpu()                  # (K, 3, 3)
        self.zc = self.ops[:, :, 2].T.contiguous()                       # (3, K): column k = S_k[:, 2]
        c = lambda a: math.cos(math.radians(a))   # noqa: E731
        if self.mode == "side":                    # allowed: cos(hi) <= cz <= cos(lo) (+- COS_TOL)
            self.c_a, self.c_b = c(self.hi) - COS_TOL, c(self.lo) + COS_TOL
        else:                                      # allowed: cz >= cos(lo) or cz <= cos(hi) (+- COS_TOL)
            self.c_a, self.c_b = c(self.lo) - COS_TOL, c(self.hi) + COS_TOL

    def __repr__(self):                            # (its values, not its address: two limits compare by what they are)
        return f"ViewLimit({self.mode!r}, {self.lo:g}, {self.hi:g}, sym={self.sym!r}, x={self.x:g})"

    @classmethod
    def of(cls, x, sym: str = "C1", lo: float = 0.0, hi: float = 0.0):
        """limit_tilt_deg x (and the optional edges) -> ViewLimit, None when x is 0."""
        e = edges(x, lo, hi)
        return None if e is None else cls(e[0], e[1], e[2], sym, x=float(x))

    def to(self, dev):
        self.zc = self.zc.to(dev)
        return self

    def _cz(self, A: torch.Tensor) -> torch.Tensor:
        """cos(tilt) of every symmetry copy of poses A (..., 3, 3): (..., K)."""
        return A[..., 2, :].float() @ self.zc.to(A.device)

    def allowed(self, A: torch.Tensor) -> torch.Tensor:
        """(...,) bool: some symmetry copy of the pose looks within the limit."""
        cz = self._cz(A)
        ok = (cz >= self.c_a) & (cz <= self.c_b) if self.mode == "side" else (cz >= self.c_a) | (cz <= self.c_b)
        return ok.any(-1)

    def __call__(self, A: torch.Tensor) -> torch.Tensor:
        """As an orientation log prior: 0 inside, -inf outside (...,)."""
        ok = self.allowed(A)
        return torch.zeros(ok.shape, device=ok.device).masked_fill(~ok, -float("inf"))

    def snap(self, A: torch.Tensor, prefer: tuple | None = None):
        """(A', moved (...) bool on the host): poses (..., 3, 3) outside moved to the nearest allowed view - of their
        symmetry copies and the edges the one nearest the allowed tilts, its tilt set SNAP_IN_DEG inside that edge, rot
        and psi kept (the view moved along its meridian, the image's in-plane angle unchanged), turned back to the pose's
        own copy. Never into an empty cap (top mode with an edge at the pole). prefer (lo, hi): edges whose target tilt
        lies in it come first (a helical refinement's 90 +- tilt range)."""
        from .abinitio import euler_to_matrix, matrix_to_euler
        A = torch.as_tensor(A)
        sh = A.shape
        Af = A.reshape(-1, 3, 3)
        moved = ~self.allowed(Af).cpu()
        if not bool(moved.any()):
            return A, moved.reshape(sh[:-2])
        Am = Af[moved.to(Af.device)].cpu().double()
        ops = self.ops.double()
        t = torch.rad2deg(torch.arccos((Am[:, 2, :] @ ops[:, :, 2].T).clamp(-1, 1)))      # (m, K) tilt of each copy
        lo, hi, e = self.lo, self.hi, SNAP_IN_DEG
        big = 1e6
        if self.mode == "side":                                          # (m, K, 1): one target per copy
            dist = ((lo - t).clamp_min(0) + (t - hi).clamp_min(0))[..., None]
            target = t.clamp(lo + e, hi - e)[..., None]
        else:                                                            # (m, K, 2): the top cap's edge, the bottom's
            inside = (t > lo) & (t < hi)
            d_lo = torch.where(inside, t - lo, torch.zeros_like(t)) + (big if lo <= 0.0 else 0.0)
            d_hi = torch.where(inside, hi - t, torch.zeros_like(t)) + (big if hi >= 180.0 else 0.0)
            dist = torch.stack([d_lo, d_hi], -1)
            target = torch.stack([torch.where(inside, torch.full_like(t, max(0.0, lo - e)), t),
                                  torch.where(inside, torch.full_like(t, min(180.0, hi + e)), t)], -1)
        if prefer is not None:
            dist = dist + big * ((target < prefer[0]) | (target > prefer[1])).double()
        K2 = dist.shape[-1]
        kk = dist.reshape(len(Am), -1).argmin(1)
        k, o = kk // K2, kk % K2
        ar = torch.arange(len(Am))
        S = ops[k]                                                        # (m, 3, 3)
        rot, _, psi = matrix_to_euler((Am @ S).float())
        C2 = euler_to_matrix(rot.cpu(), target[ar, k, o].float(), psi.cpu()).double()
        out = Af.clone()
        out[moved.to(Af.device)] = (C2 @ S.transpose(1, 2)).to(Af.device, Af.dtype)
        return out.reshape(sh), moved.reshape(sh[:-2])

    def overlaps(self, lo: float, hi: float) -> bool:
        """Some tilt in [lo, hi] (deg) is allowed (as stored, without symmetry copies)."""
        if self.mode == "side":
            return max(self.lo, lo) <= min(self.hi, hi)
        return lo <= self.lo or hi >= self.hi

    def share_c1(self) -> float:
        """The share of the sphere of view directions inside the edges (each pose as stored)."""
        c = lambda a: math.cos(math.radians(a))   # noqa: E731
        return (c(self.lo) - c(self.hi)) / 2 if self.mode == "side" else (2 - c(self.lo) + c(self.hi)) / 2

    def share(self) -> float:
        """The share of all viewing directions allowed (any symmetry copy counts): ~1 means it excludes nothing."""
        from .abinitio import euler_to_matrix, sphere_directions
        r, t = sphere_directions(3.0)
        return float(self.allowed(euler_to_matrix(r, t, torch.zeros_like(r))).float().mean())

    def ranges(self) -> list:
        """The allowed tilt ranges [[lo, hi], ...] (deg, as stored)."""
        return [[round(self.lo, 2), round(self.hi, 2)]] if self.mode == "side" else \
            [[0.0, round(self.lo, 2)], [round(self.hi, 2), 180.0]]

    def describe(self) -> str:
        w = f"tilt {self.lo:g}-{self.hi:g} deg" if self.mode == "side" else f"tilt 0-{self.lo:g} and {self.hi:g}-180 deg"
        return (f"{w} ({'side' if self.mode == 'side' else 'top and bottom'} views, {self.share_c1() * 100:.0f}% of the "
                f"sphere){'' if self.sym == 'C1' else ', any ' + self.sym + ' copy counting'}")

    def record(self) -> dict:
        """The summary's search_limits entry (counts added by refine_particles)."""
        return dict(limit_tilt_deg=round(self.x, 3), keep="side views" if self.mode == "side" else "top and bottom views",
                    tilt_ranges_deg=self.ranges(), sphere_share=round(self.share_c1(), 4), mode=self.mode,
                    tilt_min_deg=round(self.lo, 3), tilt_max_deg=round(self.hi, 3), sym=self.sym)


def from_settings(s, sym: str = "C1") -> ViewLimit | None:
    """A job's limit_tilt_deg (+ limit_tilt_min_deg / limit_tilt_max_deg) -> ViewLimit in point group sym (None: off)."""
    return ViewLimit.of(getattr(s, "limit_tilt_deg", 0.0), sym, getattr(s, "limit_tilt_min_deg", 0.0),
                        getattr(s, "limit_tilt_max_deg", 0.0))


def check_settings(s) -> None:
    """Refuses (ValueError) a job's view-limit settings no refinement runs with (at make time)."""
    edges(getattr(s, "limit_tilt_deg", 0.0), getattr(s, "limit_tilt_min_deg", 0.0), getattr(s, "limit_tilt_max_deg", 0.0))
