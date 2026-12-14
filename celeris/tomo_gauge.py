# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The translation gauge of a gold-standard refinement (TomoRefine3D hold_centre).

A map shifted by d (density moved by +d, map frame, Å) and every particle's origin moved by Mp d (o -> o + Mp d,
`tomo_refine.move_poses` with c = -d) give the same projections: the likelihood cannot tell them apart, so the mean
position of a refinement's particles in the map frame - and with it the map in its box - is free. A refinement that
moves the particles' mean a little every iteration (the bias of any one step: interpolation, a fixed mask, the
sub-pixel fit) walks the map through its box: on a 25-series tube set every TomoRefine3D slid the map 0.7 - 0.9 Å
along the spike axis while the particles' centres moved back by the same amount, round after round, so a fixed mask
drifted off the density.

CentreHold keeps, per half set, the mean of P Mp^T o over that half's own particles at its value at the start
(P = `free_projector`: the translations the symmetry leaves free) by moving each origin back by Mp (mean - target)
after every search. The next reconstruction is made at the held origins, so the half maps stay where they started;
no map is shifted. Each half uses only its own particles: the halves stay independent.

`map_shift` measures how far one map sits from another (sub-voxel, from the cross-power spectrum's phase): the drift
of a refinement's half maps against its start, for tests and scripts/centre_drift.py."""
from __future__ import annotations

import math

import numpy as np
import torch


def free_projector(ops) -> torch.Tensor:
    """(3, 3) projector onto the translations every symmetry operator keeps (ops (S, 3, 3), abinitio.symmetry_ops):
    the group average of the operators. C1: the identity; Cn (n >= 2): the z axis; Dn, T, O, I: zero - a map with a
    2-fold across its axis cannot slide (the symmetrisation centres it)."""
    P = torch.as_tensor(ops, dtype=torch.float64).cpu().reshape(-1, 3, 3).mean(0)
    P[P.abs() < 1e-6] = 0.0                       # (float32 operators: ~1e-8)
    return P


def free_axes(P: torch.Tensor) -> str:
    """'xyz', 'z' or 'none' (the free subspace of free_projector, for the summary)."""
    r = int(round(float(torch.trace(P))))
    return "xyz" if r == 3 else "none" if r == 0 else "z" if r == 1 and abs(float(P[2, 2]) - 1) < 1e-6 else f"{r}d"


def centres(Mp: torch.Tensor, off: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """Each particle's free part of Mp^T o (n, 3; float64, Å): its pick point in the map frame, along the free axes."""
    c = torch.einsum("nji,nj->ni", Mp.cpu().double(), off.cpu().double())
    return c @ P.T


class CentreHold:
    """The particles' mean centre held per half set (module docstring). S: a TomoSet (Mp, off, half_range); ops: the
    refinement's symmetry operators; on: hold (False: the drift is only measured); anchor (n,) bool: the particles
    that define where the map is - a Live round's particles with the best round's refined poses, whose half maps it
    starts from; the new ones register to that map and must not move it (None: all). Call it after each iteration's
    search (it changes S.off in place); `reset` starts the hold from the current poses (a start from a map not made
    from these poses: the particles register to it until they settle).

    Each call takes out the mean move since the last call of the particles that make the next reconstruction (anchor
    and `use`, per half; a half without such particles: its used ones, then all), from every particle of that half, so
    a set that changes between iterations (drop_frac) does not move the map by its own sampling."""

    def __init__(self, S, ops, on: bool = True, anchor=None):
        self.P = free_projector(ops)
        self.axes = free_axes(self.P)
        self.on = bool(on) and self.axes != "none"
        self.ranges = [S.half_range(h) for h in (0, 1)]
        self.anchor = None if anchor is None else torch.as_tensor(np.asarray(anchor, bool)).cpu()
        self.removed = torch.zeros(2, 3, dtype=torch.float64)
        self.since = "start"                # (or "settled": a start map the particles registered to first)
        self.calls = 0
        self.reset(S)

    def _w(self, h: int, use=None) -> torch.Tensor:
        p0, p1 = self.ranges[h]
        u = (torch.ones(p1 - p0, dtype=torch.bool) if use is None
             else torch.as_tensor(np.asarray(use, bool)[p0:p1]))
        for w in ((u & self.anchor[p0:p1]) if self.anchor is not None else u, u):
            if bool(w.any()):
                return w.double()
        return torch.ones(p1 - p0, dtype=torch.float64)

    def means(self, S, use=None) -> torch.Tensor:
        """Each half's weighted mean centre (2, 3; map frame, free axes, Å)."""
        out = torch.zeros(2, 3, dtype=torch.float64)
        c = centres(S.Mp, S.off, self.P)
        for h, (p0, p1) in enumerate(self.ranges):
            if p1 > p0:
                w = self._w(h, use)
                out[h] = (w[:, None] * c[p0:p1]).sum(0) / w.sum()
        return out

    def reset(self, S):
        self.target = self.means(S)
        self.prev = centres(S.Mp, S.off, self.P)
        self.total = torch.zeros(2, 3, dtype=torch.float64)

    def __call__(self, S, use=None, carry=()) -> dict:
        """Hold (or measure): returns dict(drift_a = with the hold, each half's mean move this iteration, taken out
        again; without it, the move since the start (2 x [x, y, z]), held). use (n,) bool: the particles of the next
        reconstruction; carry: tensors (n, 3) moved with the origins (the origin limit's centres, off0)."""
        c = centres(S.Mp, S.off, self.P)
        d = torch.zeros(2, 3, dtype=torch.float64)
        for h, (p0, p1) in enumerate(self.ranges):
            if p1 > p0:
                w = self._w(h, use)
                d[h] = (w[:, None] * (c[p0:p1] - self.prev[p0:p1])).sum(0) / w.sum()
        self.total += d
        if self.on:
            for h, (p0, p1) in enumerate(self.ranges):
                if p1 > p0:
                    mv = S.Mp[p0:p1].cpu().double() @ d[h]
                    S.off[p0:p1] = S.off[p0:p1] - mv.to(S.off.device, S.off.dtype)
                    for t in carry:
                        t[p0:p1] = t[p0:p1] - mv.to(t.device, t.dtype)
            self.removed += d
            c = centres(S.Mp, S.off, self.P)
        self.prev = c
        self.calls += 1
        r = d if self.on else self.total
        return dict(drift_a=[[round(float(x), 4) for x in row] for row in r], held=self.on)

    def record(self) -> dict:
        """The summary's centre_hold: on, the free axes, since when ("start", "settled", "never settled": a start
        map the poses never settled on - nothing was held), the shift taken out of each half in all (map frame, Å)."""
        since = "never settled" if self.since == "settled" and not self.calls else self.since
        return dict(on=self.on, free=self.axes, since=since,
                    removed_a=[[round(float(x), 4) for x in r] for r in self.removed])


def map_shift(a, b, apix: float, res_a: float = 8.0, n_newton: int = 12) -> np.ndarray:
    """The shift d (Å, x y z) that moves map a onto map b, b(r) ~ a(r - d) (cubic (z, y, x) arrays on one grid): the
    cross-power spectrum below res_a, its integer peak, then Newton steps on its phase (sub-voxel). The maps' scales
    and filters do not matter, only where their density sits."""
    a = torch.as_tensor(np.asarray(a), dtype=torch.float64)
    b = torch.as_tensor(np.asarray(b), dtype=torch.float64)
    n = a.shape[-1]
    A, B = torch.fft.rfftn(a), torch.fft.rfftn(b)
    kz = torch.fft.fftfreq(n, d=1.0 / n, dtype=torch.float64)
    kx = torch.fft.rfftfreq(n, d=1.0 / n, dtype=torch.float64)
    KZ, KY, KX = torch.meshgrid(kz, kz, kx, indexing="ij")
    kr = torch.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    band = (kr > 0) & (kr <= n * apix / res_a)
    w = torch.where((KX > 0) & (KX < n / 2), 2.0, 1.0) * band
    C = B * A.conj() * w                                   # |A|^2 exp(-2 pi i k.d / n) for b = a moved by d
    cc = torch.fft.irfftn(C, s=a.shape)
    iz, iy, ix = np.unravel_index(int(torch.argmax(cc)), cc.shape)
    d = torch.tensor([ix, iy, iz], dtype=torch.float64)
    d = torch.where(d > n / 2, d - n, d)                   # (signed)
    k = torch.stack([KX[band], KY[band], KZ[band]], -1) * (2 * math.pi / n)     # (F, 3) x y z
    c = C[band]
    for _ in range(n_newton):
        e = c * torch.exp(1j * (k @ d))
        g = -(e.imag[:, None] * k).sum(0)
        H = -(e.real[:, None, None] * k[:, :, None] * k[:, None, :]).sum(0)
        try:
            step = torch.linalg.solve(H, g)
        except RuntimeError:
            break
        step = step.clamp(-0.5, 0.5)                       # (within the integer peak)
        d = d - step
        if float(step.abs().max()) < 1e-6:
            break
    return (d * apix).numpy()
