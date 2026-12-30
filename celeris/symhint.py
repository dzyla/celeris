# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Point-group suggestion from a map ("Suggest symmetry"): scores candidate groups (Cn and Dn up to n_max, T, O, I) by
how well the map matches its rotated copies, and ranks them with the evidence. It only suggests: no job takes a group
from it, the user states the symmetry (types it into Refine3D's sym).

1. The map is binned to `nb`^3, low-passed (Gaussian, res_a) and centred on its positive density's centroid
   (symalign._prep, the first stage of symalign.symmetry_centre); a soft sphere limits every correlation.
2. Axis scan: for each of `n_axes` directions (one hemisphere: an axis and its opposite are one axis), the map is
   sampled on a cylinder grid about it and Fourier-transformed along the azimuth. The power w_m of azimuthal order m
   gives the correlation of the map with its copy turned by t about that axis, C(t) = sum_m w_m cos(m t) / sum_m w_m,
   for every angle at once; S_n = mean of C(2 pi k / n), k = 1 .. n - 1, is the n-fold's mean operator correlation.
3. Candidates: per n the best axes by S_n, refined in real space (symalign._best_axis); Dn: the best 2-fold
   perpendicular to the n-fold; T, O, I: a second 3- / 4- / 5-fold at the group's angle to the best one, the
   group's operators placed on the two axes found.
4. Evidence per group: the real-space correlation of the map with its copy under each operator (symalign._scores),
   and per axis a control - the same axis turned by symalign.CONTROL_FRAC of its smallest angle, a rotation of no
   group about it. Per axis, margin = (mean correlation of its operators - control) / (1 - control): 1 for an exact
   symmetry, 0 when the operators match no better than the control; the group's margin is its weakest axis's. A group holds when its margin is >= HOLD_MARGIN and every operator's own margin
   >= symalign.GATE_MARGIN.
5. Suggestion: the holding group of the largest order (its subgroups hold too); none when no group but C1 holds.
6. Helical check about the density's long axis and the most cylindrical axes (the one most like a screw kept): the
   best correlation over shifts along the axis (+-SCREW_FRAC of the box) at each turn t. A helix matches itself at
   every t with some shift (a screw), a point group only at its angles: when the median over t of the screw correlation is at least HELIX_MIN and above the unshifted one by
   HELIX_LIFT, the map is reported as helical (twist / rise of the best screw) and no point group is suggested - the
   2-folds perpendicular to its axis that a helix shows at low resolution (a continuous helical ribbon has them) are
   listed but not suggested.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import pathmap
from . import gpu
from .jobspec import params_of, settings_of
from .plotstyle import themed
from .project import Job, Project, logged

HOLD_MARGIN = 0.5               # a group holds: margin at least this (and every operator above GATE_MARGIN)
STRONG_MARGIN = 0.8             # "strong" evidence; between HOLD_MARGIN and this: "moderate"
SCREW_FRAC = 0.2                # shifts along the axis searched in the helical check: +- this share of the box
HELIX_MIN = 0.5                 # helical: the median over turns of the best correlation with a shift at least this
HELIX_LIFT = 0.2                # and above the unshifted correlation's median by this (scripts/symhint_eval.py)
POLY = {"T": (3, math.degrees(math.acos(-1 / 3))), "O": (4, 90.0), "I": (5, math.degrees(math.atan(2.0)))}
                                # polyhedral groups: (axis order of the two axes placed, angle between them, deg)


# ------------------------------------------------------------------------------------------------- geometry
def _perp(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two unit vectors perpendicular to each unit axis a (k, 3) and to each other."""
    ref = torch.where((a[:, 2:3].abs() < 0.9), torch.tensor([0.0, 0.0, 1.0], device=a.device),
                      torch.tensor([1.0, 0.0, 0.0], device=a.device))
    u = torch.linalg.cross(a, ref)
    u = u / u.norm(dim=1, keepdim=True)
    w = torch.linalg.cross(a, u)
    return u, w


def _sample(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """x (b, b, b) (z, y, x) at points p (..., 3) (x, y, z voxels from the centre), trilinear, zero outside."""
    b = x.shape[0]
    g = (p + b // 2 + 0.5) / b * 2 - 1
    sh = g.shape[:-1]
    out = F.grid_sample(x[None, None], g.reshape(1, 1, 1, -1, 3), align_corners=False)
    return out.reshape(sh)


def _cylinder(nb: int, dev, n_phi: int):
    rad = 0.4 * nb
    r = torch.arange(0.5, rad, 1.0, device=dev)
    z = torch.arange(-rad, rad + 1e-6, 1.0, device=dev)
    phi = torch.arange(n_phi, device=dev, dtype=torch.float32) * (2 * math.pi / n_phi)
    return r, z, phi


def cylinder_samples(x: torch.Tensor, axes: torch.Tensor, n_phi: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """x (mean-subtracted, masked) on a cylinder grid about each axis: (k, nz, nr, n_phi) and the radii r (nr,)."""
    nb = x.shape[0]
    r, z, phi = _cylinder(nb, x.device, n_phi)
    u, w = _perp(axes)
    ring = torch.cos(phi)[None, :, None] * u[:, None, :] + torch.sin(phi)[None, :, None] * w[:, None, :]   # k, phi, 3
    p = (z[None, :, None, None, None] * axes[:, None, None, None, :]
         + r[None, None, :, None, None] * ring[:, None, None, :, :])                                       # k z r phi 3
    return _sample(x, p), r


def axis_spectra(x: torch.Tensor, axes: torch.Tensor, n_phi: int = 128, batch: int = 32) -> torch.Tensor:
    """Azimuthal power w_m (k, n_phi // 2 + 1) about each axis, weighted by the radius (the cylinder's area)."""
    out = []
    for i in range(0, len(axes), batch):
        f, r = cylinder_samples(x, axes[i:i + batch], n_phi)
        P = torch.fft.rfft(f, dim=-1).abs() ** 2
        out.append((P * r[None, None, :, None]).sum((1, 2)))
    return torch.cat(out)


def rotation_curve(w: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """C(t) (k, len(t)) from the azimuthal power w (k, M): the correlation with the copy turned by t (rad)."""
    M = w.shape[1]
    m = torch.arange(M, device=w.device, dtype=torch.float32)
    mult = torch.full((M,), 2.0, device=w.device)
    mult[0] = 1.0
    mult[-1] = 1.0                                    # (the Nyquist order counted once)
    ww = w * mult
    return (ww[:, :, None] * torch.cos(m[None, :, None] * t[None, None, :])).sum(1) / ww.sum(1, keepdim=True)


def n_fold_scores(w: torch.Tensor, n_max: int) -> torch.Tensor:
    """S_n (k, n_max - 1) for n = 2 .. n_max: the mean of C(2 pi j / n), j = 1 .. n - 1."""
    cols = []
    for n in range(2, n_max + 1):
        t = torch.arange(1, n, device=w.device, dtype=torch.float32) * (2 * math.pi / n)
        cols.append(rotation_curve(w, t).mean(1))
    return torch.stack(cols, 1)


def _rotmat(axis, deg: float) -> torch.Tensor:
    from .symalign import _rotmat as rm
    a = torch.as_tensor(axis, dtype=torch.float32).reshape(1, 3)
    return rm(a, math.radians(deg))[0]


def _axis_angle(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Axis (unit, upper hemisphere) and angle (deg, 0 - 180) of a rotation."""
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(ax) < 1e-6:                          # 180 deg: the axis from R + I
        M = R + np.eye(3)
        ax = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
    ax = ax / max(np.linalg.norm(ax), 1e-12)
    if ax[2] < 0 or (abs(ax[2]) < 1e-9 and (ax[1] < 0 or (abs(ax[1]) < 1e-9 and ax[0] < 0))):
        ax = -ax
    return ax, ang


def _frame_from_axes(a1, a2, c1, c2) -> np.ndarray:
    """The rotation Q taking the canonical pair (c1, c2) onto the pair found (a1, a2): Q c1 = a1, Q c2 in the plane of
    a1, a2."""
    def frame(p, q):
        e1 = p / np.linalg.norm(p)
        e2 = q - (q @ e1) * e1
        e2 = e2 / np.linalg.norm(e2)
        return np.stack([e1, e2, np.cross(e1, e2)], 1)
    return frame(np.asarray(a1, float), np.asarray(a2, float)) @ frame(np.asarray(c1, float), np.asarray(c2, float)).T


def _canonical_axes(group: str, order: int) -> np.ndarray:
    """The axes (unit, upper hemisphere, unique) of the group's rotations of that order in RELION's frame."""
    from .abinitio import symmetry_ops
    out = []
    for R in symmetry_ops(group).double().numpy():
        ax, ang = _axis_angle(R)
        if abs(ang - 360.0 / order) < 1e-3 and not any(abs(abs(ax @ o) - 1) < 1e-6 for o in out):
            out.append(ax)
    return np.array(out)


def group_ops(group: str, z=None, x=None, a1=None, a2=None) -> np.ndarray:
    """A group's rotations (S, 3, 3) in the map's frame: Cn about z; Dn with its 2-fold on x (perpendicular to z);
    T / O / I with two of its 3- / 4- / 5-fold axes on a1, a2."""
    from .abinitio import symmetry_ops
    G = symmetry_ops(group).double().numpy()
    if group[0] in "CD":
        zz = np.asarray(z, float) / np.linalg.norm(z)
        if group[0] == "D":
            xx = np.asarray(x, float) - (np.asarray(x, float) @ zz) * zz
        else:
            xx = np.cross(zz, [1.0, 0, 0] if abs(zz[0]) < 0.9 else [0, 1.0, 0])
        xx = xx / np.linalg.norm(xx)
        Q = np.stack([xx, np.cross(zz, xx), zz], 1)
    else:
        n, deg = POLY[group]
        ca = _canonical_axes(group, n)
        c1 = ca[0]
        c2 = None
        for c in ca[1:]:
            for s in (1.0, -1.0):                       # (the axes are lines: the direction at the group's angle)
                if c2 is None and abs(math.degrees(math.acos(np.clip(c1 @ (s * c), -1, 1))) - deg) < 0.5:
                    c2 = s * c
        Q = _frame_from_axes(a1, a2, c1, c2)
    return np.einsum("ij,sjk,lk->sil", Q, G, Q)


# ------------------------------------------------------------------------------------------------- evidence
def _axis_classes(ops: np.ndarray) -> list[tuple[np.ndarray, int, list[int]]]:
    """The group's rotation axes: (axis, order n, indices of the non-identity operators about it)."""
    out: list = []
    for i, R in enumerate(ops):
        ax, ang = _axis_angle(R)
        if ang < 1e-3:
            continue
        for k, (a, _, idx) in enumerate(out):
            if abs(abs(a @ ax) - 1) < 1e-4:
                idx.append(i)
                break
        else:
            out.append((ax, 0, [i]))
    return [(a, len(idx) + 1, idx) for a, _, idx in out]


def group_evidence(v: torch.Tensor, mask: torch.Tensor, ops: np.ndarray) -> dict:
    """The correlation of the map with its copy under each non-identity operator, the control per axis (the axis
    turned by CONTROL_FRAC of 360 / n), the margin and the per-operator margins."""
    from .symalign import CONTROL_FRAC, _rotmat as rm, _scores
    dev = v.device
    Rs = torch.as_tensor(ops, dtype=torch.float32, device=dev)
    classes = _axis_classes(ops)
    cc = _scores(v, mask, Rs).cpu().numpy()
    axes = torch.as_tensor(np.array([a for a, _, _ in classes]), dtype=torch.float32, device=dev)
    ctrl_rot = torch.stack([rm(axes[i:i + 1], CONTROL_FRAC * 2 * math.pi / n)[0] for i, (_, n, _) in enumerate(classes)])
    ctrl = _scores(v, mask, ctrl_rot).cpu().numpy()
    ctrl_of = np.full(len(ops), np.nan)
    order_of = np.zeros(len(ops), int)
    for k, (_, n, idx) in enumerate(classes):
        ctrl_of[idx] = ctrl[k]
        order_of[idx] = n
    keep = ~np.isnan(ctrl_of)
    c_mean = float(np.mean(ctrl_of[keep]))
    s_mean = float(np.mean(cc[keep]))
    # the group's margin: that of its weakest axis (a Cn map with a perpendicular pseudo 2-fold must not pass as Dn on
    # the strength of its n-fold's operators)
    ax_margin = [float((np.mean(cc[idx]) - ctrl[k]) / max(1e-6, 1 - ctrl[k])) for k, (_, n, idx) in enumerate(classes)]
    margin = min(ax_margin)
    op_margin = (cc[keep] - ctrl_of[keep]) / np.maximum(1e-6, 1 - ctrl_of[keep])
    rows = []
    for i in np.flatnonzero(keep):
        ax, ang = _axis_angle(ops[i])
        rows.append(dict(axis=[round(float(a), 4) for a in ax], angle_deg=round(ang, 2), order=int(order_of[i]),
                         cc=round(float(cc[i]), 4), control=round(float(ctrl_of[i]), 4)))
    return dict(cc_mean=s_mean, control_mean=c_mean, margin=float(margin), min_op_margin=float(op_margin.min()),

                min_cc=float(cc[keep].min()), operators=rows,
                axes=[dict(axis=[round(float(a), 4) for a in ax], order=int(n), control=round(float(ctrl[k]), 4),
                           cc=round(float(np.mean(cc[idx])), 4), margin=round(ax_margin[k], 4))
                      for k, (ax, n, idx) in enumerate(classes)])


def subgroups(group: str) -> list[str]:
    """The proper subgroups (Cn, Dn, T) of a point group, by name."""
    if group[0] == "C":
        n = int(group[1:])
        return [f"C{d}" for d in range(2, n) if n % d == 0]
    if group[0] == "D":
        n = int(group[1:])
        ds = [d for d in range(2, n) if n % d == 0]
        return [f"C{d}" for d in ds + [n]] + [f"D{d}" for d in ds] + (["C2"] if n % 2 else [])
    return {"T": ["D2", "C3", "C2"], "O": ["T", "D4", "D3", "D2", "C4", "C3", "C2"],
            "I": ["T", "D5", "D3", "D2", "C5", "C3", "C2"]}[group]


def _order(group: str) -> int:
    if group[0] == "C":
        return int(group[1:])
    if group[0] == "D":
        return 2 * int(group[1:])
    return {"T": 12, "O": 24, "I": 60}[group]


# ------------------------------------------------------------------------------------------------- the search
def prepare(vol, apix: float, res_a: float = 8.0, nb: int = 64, dev=None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """The map binned, low-passed and centred on its positive density (v, mask, info with the centre moved, A)."""
    from .symalign import _fshift, _prep
    dev = dev or (gpu.default() if gpu.available() else "cpu")
    from .jobs import cube_map
    vt = torch.as_tensor(np.asarray(vol) if not torch.is_tensor(vol) else vol, dtype=torch.float32)
    vt = cube_map(vt)                                            # (a box that is not a cube: padded / cut to one)
    f = vt.shape[0] // (2 * nb)
    if f >= 2:                                                   # a large box: averaged in f^3 blocks on the CPU
        b0 = vt.shape[0]                                         # first (the FFT on the GPU at 800^3 needs ~8 GB;
        vt = F.avg_pool3d(vt[None, None], f)[0, 0]               # the comparison is at res_a, far below the new
        apix = apix * b0 / vt.shape[0]                           # Nyquist) - then binned exactly as for any box
        if vt.shape[0] % 2:
            vt = vt[:-1, :-1, :-1]
    vt = vt.to(dev)
    b = vt.shape[0]
    v, mask = _prep(vt, apix, res_a, nb)
    nb = v.shape[0]
    c = torch.arange(nb, device=dev, dtype=torch.float32) - nb // 2
    rr = torch.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    big = (rr <= 0.45 * nb).float()
    d = torch.zeros(3)
    lim = 0.15 * nb
    inside = v[big > 0]
    thr = float(inside.mean() + 1.5 * inside.std())  # the particle's density, not the solvent's noise: a small particle
    for _ in range(4):                               # in a large box (apoferritin in 321 A, EMD-14704) was centred 17 A
        w = (_fshift(v, -d) - thr).clamp_min(0) * big   # off by the weak positive noise around it
        m = float(w.sum())
        if m <= 0:
            break
        step = torch.tensor([float((c.view(1, 1, -1) * w).sum()) / m, float((c.view(1, -1, 1) * w).sum()) / m,
                             float((c.view(-1, 1, 1) * w).sum()) / m])
        d = (d + step).clamp(-lim, lim)
        if float(step.norm()) < 0.05:
            break
    v = _fshift(v, -d)
    ap = apix * b / nb
    return v, mask, dict(centre_a=[round(float(x) * ap, 2) for x in d], binned_apix=round(ap, 3), nb=int(nb),
                         res_a=float(res_a))


def screw_check(v: torch.Tensor, mask: torch.Tensor, axis, n_phi: int = 180) -> dict:
    """Correlation of the map with its copy turned by t about axis and moved by dz along it (the best dz within
    +-SCREW_FRAC of the box), for t on a 2 deg grid: the screw curve, the unshifted curve, and the best screw."""
    nb = v.shape[0]
    x = (v - (v * mask).sum() / mask.sum()) * mask
    a = torch.as_tensor(np.asarray(axis, np.float32), device=v.device).reshape(1, 3)
    f, r = cylinder_samples(x, a, n_phi)
    f = f[0] * r.sqrt()[None, :, None]                         # (nz, nr, phi), area-weighted
    nz = f.shape[0]
    smax = max(1, int(SCREW_FRAC * nb))
    best = torch.full((n_phi,), -1.0, device=v.device)
    best_dz = torch.zeros(n_phi, device=v.device)
    zero = None
    for dz in range(-smax, smax + 1):
        A = f[max(0, dz):nz + min(0, dz)]
        B = f[max(0, -dz):nz - max(0, dz)]
        FA, FB = torch.fft.rfft(A, dim=-1), torch.fft.rfft(B, dim=-1)
        num = torch.fft.irfft((FA.conj() * FB).sum((0, 1)), n=n_phi)          # sum A(phi) B(phi + t)
        den = (torch.sqrt((A * A).sum()) * torch.sqrt((B * B).sum())).clamp_min(1e-12)
        c = num / den
        if dz == 0:
            zero = c.clone()
        upd = c > best
        best = torch.where(upd, c, best)
        best_dz = torch.where(upd, torch.full_like(best_dz, float(dz)), best_dz)
    t = np.arange(n_phi) * 360.0 / n_phi
    gen = (t >= 10) & (t <= 350)
    b_np, z_np, dz_np = best.cpu().numpy(), zero.cpu().numpy(), best_dz.cpu().numpy()
    moved = gen & (dz_np != 0)
    k = int(np.flatnonzero(moved)[np.argmax(b_np[moved])]) if moved.any() else 0
    # the lag dz pairs A(z + dz, phi) with B(z, phi + t): the copy turned by +t matches when moved by -dz along the
    # axis, so the screw (turn t, shift -dz) maps the map onto itself (t > 0 with a shift > 0: right-handed)
    return dict(turn_deg=t.tolist(), screw_cc=b_np.round(4).tolist(), unshifted_cc=z_np.round(4).tolist(),
                screw_median=float(np.median(b_np[gen])), unshifted_median=float(np.median(z_np[gen])),
                best_turn_deg=float(t[k]), best_shift_px=float(-dz_np[k]) + 0.0, best_screw_cc=float(b_np[k]))


def suggest(vol, apix: float, res_a: float = 8.0, nb: int = 64, n_max: int = 20, n_axes: int = 2000,
            top: int = 4, log=print, dev=None) -> dict:
    """Candidate point groups of a map, ranked: dict(groups (list of rows, best first), suggestion (a group, or None),
    helical (screw check), axis_scan (the most cylindrical axis's rotation curve), info)."""
    from .symalign import _best_axis, _fib, _rotmat as rm, _scores
    v, mask, info = prepare(vol, apix, res_a, nb, dev)
    dev = v.device
    x = (v - (v * mask).sum() / mask.sum()) * mask
    axes = _fib(int(n_axes), dev)
    w = axis_spectra(x, axes)
    S = n_fold_scores(w, max(n_max, 5))                              # (k, ...): n = 2 .. (3 - 5: T, O, I always)
    rows: list[dict] = []
    best_axis: dict[int, np.ndarray] = {}
    for n in range(2, max(n_max, 5) + 1):
        col = S[:, n - 2]
        cand = axes[torch.topk(col, min(top * 2, len(col))).indices]
        z, sc = _best_axis(v, mask, 2 * math.pi / n, cand)
        z = z.detach().cpu().numpy().astype(float)
        best_axis[n] = z / np.linalg.norm(z)
        if n > n_max:                                                # (an axis for T / O / I only)
            continue
        ev = group_evidence(v, mask, group_ops(f"C{n}", z=best_axis[n]))
        rows.append(dict(group=f"C{n}", order=n, **ev))
    holds = {r["group"]: r["margin"] >= HOLD_MARGIN and r["min_op_margin"] >= _gate() for r in rows}
    # Dn: about the n-folds that hold, and the best two for those that do not (a D2's n-fold is one of its 2-folds)
    c_rank = sorted(rows, key=lambda r: -r["margin"])
    d_ns = sorted({int(r["group"][1:]) for r in rows if holds[r["group"]]} |
                  {int(r["group"][1:]) for r in c_rank[:2]})
    for n in d_ns:
        z = torch.as_tensor(best_axis[n], dtype=torch.float32, device=dev)
        u, ww = _perp(z[None])
        th = torch.linspace(0, math.pi, 361, device=dev)[:-1]
        perp = torch.cos(th)[:, None] * u[0] + torch.sin(th)[:, None] * ww[0]
        s2 = _scores(v, mask, rm(perp, math.pi))
        t0 = float(th[int(s2.argmax())])
        for step in (0.5, 0.1):
            tt = t0 + torch.deg2rad(torch.linspace(-3 * step, 3 * step, 13, device=dev))
            pp = torch.cos(tt)[:, None] * u[0] + torch.sin(tt)[:, None] * ww[0]
            ss = _scores(v, mask, rm(pp, math.pi))
            t0 = float(tt[int(ss.argmax())])
        xx = (math.cos(t0) * u[0] + math.sin(t0) * ww[0]).cpu().numpy()
        ev = group_evidence(v, mask, group_ops(f"D{n}", z=best_axis[n], x=xx))
        rows.append(dict(group=f"D{n}", order=2 * n, **ev))
    # T, O, I: the best n-fold axis and a second one at the group's angle
    for g, (n, deg) in POLY.items():
        if n not in best_axis:
            continue
        a1 = best_axis[n]
        cosang = (axes.cpu().numpy() @ a1)
        ang = np.degrees(np.arccos(np.clip(np.abs(cosang), 0, 1)))       # line angle 0 - 90
        line_deg = min(deg, 180 - deg)
        near = np.flatnonzero(np.abs(ang - line_deg) < 4.0)
        if not len(near):
            continue
        col = S[:, n - 2].cpu().numpy()
        cand = axes[torch.as_tensor(near[np.argsort(-col[near])[:top * 2]], device=dev)]
        a2t, _ = _best_axis(v, mask, 2 * math.pi / n, cand)
        a2 = a2t.detach().cpu().numpy().astype(float)
        a2 = a2 / np.linalg.norm(a2)
        best = None
        for sgn in (1.0, -1.0):                                          # (an axis is a line: either direction)
            ev = group_evidence(v, mask, group_ops(g, a1=a1, a2=sgn * a2))
            if best is None or ev["margin"] > best["margin"]:
                best = ev
        rows.append(dict(group=g, order=_order(g), **best))
    for r in rows:
        r["holds"] = bool(r["margin"] >= HOLD_MARGIN and r["min_op_margin"] >= _gate())
        r["evidence"] = ("strong" if r["holds"] and r["margin"] >= STRONG_MARGIN else
                         "moderate" if r["holds"] else "weak" if r["margin"] >= 0.25 else "none")
    # a group that holds implies its subgroups; a subgroup's own control angle can be an operator of the larger
    # group (a 2-fold's control, 75 deg, is a rotation of C24) and fail its test: it holds by implication then
    by = {r["group"]: r for r in rows}
    for r in sorted([r for r in rows if r["holds"]], key=lambda r: -r["order"]):
        for g in subgroups(r["group"]):
            q = by.get(g)
            if q is not None and not q["holds"]:
                q.update(holds=True, evidence="implied", implied_by=r["group"])
    rows.sort(key=lambda r: (not r["holds"], -r["order"] if r["holds"] else 0, -r["margin"]))
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    # helical: about the long axis of the density (a filament fills the box along its axis) and the most cylindrical
    # axes (the largest share of power at azimuthal order 0); the one most like a screw is kept
    pos = v.clamp_min(0) * mask
    c = torch.arange(v.shape[0], device=dev, dtype=torch.float32) - v.shape[0] // 2
    zz, yy, xx = torch.meshgrid(c, c, c, indexing="ij")
    r3 = torch.stack([xx, yy, zz], -1).reshape(-1, 3)
    wt = pos.reshape(-1)
    I = (r3 * wt[:, None]).T @ r3 / wt.sum().clamp_min(1e-12)
    long_axis = torch.linalg.eigh(gpu.exact(I))[1][:, -1].float().to(I.device)
    share = w[:, 0] / w.sum(1)
    cands = [long_axis] + [axes[i] for i in torch.topk(share, 3).indices]
    lift = lambda h: h["screw_median"] - h["unshifted_median"]                  # noqa: E731
    hx = None
    for a in cands:
        h = screw_check(v, mask, a.cpu().numpy())
        if hx is None or lift(h) > lift(hx):
            hx, a_cyl = h, a.cpu().numpy().astype(float)
    for step in (3.0, 1.5, 0.75):                    # the axis refined: a screw is sharper than the axis scan's grid
        u, ww = (q[0].cpu().numpy() for q in _perp(torch.as_tensor(a_cyl, dtype=torch.float32)[None]))
        for k in range(8):
            ph = 2 * math.pi * k / 8
            a = a_cyl + math.tan(math.radians(step)) * (math.cos(ph) * u + math.sin(ph) * ww)
            a = a / np.linalg.norm(a)
            h = screw_check(v, mask, a)
            if lift(h) > lift(hx):
                hx, a_cyl = h, a
    helical = bool(hx["screw_median"] >= HELIX_MIN and hx["screw_median"] - hx["unshifted_median"] >= HELIX_LIFT)
    hx.update(helical=helical, axis=[round(float(a), 4) for a in a_cyl],
              best_shift_a=round(hx["best_shift_px"] * info["binned_apix"], 2))
    held = [r for r in rows if r["holds"]]
    suggestion = None if helical or not held else held[0]["group"]
    curve_t = torch.linspace(0, 2 * math.pi, 361, device=dev)
    k_best = held[0] if held else rows[0]
    main = max(k_best["axes"], key=lambda a: a["order"])
    ax0 = torch.as_tensor(main["axis"], dtype=torch.float32, device=dev)[None]
    wc = axis_spectra(x, ax0)
    curve = rotation_curve(wc, curve_t)[0].cpu().numpy()
    log(f"[symhint] centre moved {info['centre_a']} A; " + ("helical: " if helical else "") +
        (f"suggested {suggestion}" if suggestion else "no point group suggested") + "; " +
        ", ".join(f"{r['group']} {r['margin']:.2f}" for r in rows[:6]))
    return dict(groups=rows, suggestion=suggestion, helical=hx, info=info,
                curve=dict(axis=main["axis"], order=main["order"], group=k_best["group"],
                           turn_deg=np.degrees(curve_t.cpu().numpy()).round(2).tolist(), cc=curve.round(4).tolist()))


def _gate() -> float:
    from .symalign import GATE_MARGIN
    return GATE_MARGIN


# ------------------------------------------------------------------------------------------------- the job


@dataclass
class SymmetryHintSettings:
    res_a: float = 8.0              # low-pass (A, Gaussian) the map is compared at: coarse enough that noise and the
                                    # map's own anisotropy do not decide, fine enough to tell the subunits apart (12 A
                                    # missed a helix's screw: TMV EMD-2842 helical from 8 A on, every deposited group
                                    # first at 6, 8 and 12 A)
    n_max: int = 20                 # Cn is tried for n = 2 .. n_max; Dn for the n whose Cn holds and the two Cn
                                    # with the largest margins, held or not (other Dn are not scored); T, O, I always
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles


def symmetry_hint_job(project: Project, map_in, s: SymmetryHintSettings = None, label: str = "") -> Job:
    """A Suggest symmetry job on map_in (any job holding a map, or "job:class")."""
    from .jobinputs import need, parse_ref
    s = s or SymmetryHintSettings()
    if map_in in (None, "", 0):
        raise ValueError("Suggest symmetry: choose the map")
    if not 2 <= int(s.n_max) <= 40:
        raise ValueError("n_max: 2 - 40")
    if not 3.0 <= float(s.res_a) <= 40.0:
        raise ValueError("res_a: 3 - 40 A")
    mj = need(project, map_in, who="Suggest symmetry")
    k = parse_ref(map_in)[1]
    params = dict(params_of(s), map=mj.id, cls=int(k or s.cls or 0))
    return project.new_job("SymmetryHint", params, [mj], label or f"on{mj.id:03d}")


def write_table(path: str, rows: list) -> str:
    import pandas as pd
    df = pd.DataFrame([dict(rank=r["rank"], group=r["group"], order=r["order"], holds=r["holds"],
                            evidence=r["evidence"], margin=round(r["margin"], 4),
                            min_operator_margin=round(r["min_op_margin"], 4), mean_cc=round(r["cc_mean"], 4),
                            mean_control=round(r["control_mean"], 4), min_cc=round(r["min_cc"], 4),
                            axes="; ".join(f"{a['order']}-fold ({a['axis'][0]:+.3f} {a['axis'][1]:+.3f} "
                                           f"{a['axis'][2]:+.3f}) cc {a['cc']:.3f} control {a['control']:.3f}"
                                           for a in r["axes"]))
                       for r in rows])
    tmp = path + f".tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    pathmap.replace(tmp, path)
    return path


@themed
def symmetry_figure(path: str, res: dict, sub: str = ""):
    """Left: the margin of the best-ranked groups (filled: holds). Right: the correlation of the map with its copy
    turned about the suggested (or best) group's main axis, its group angles marked."""
    import matplotlib.pyplot as plt
    from .plotstyle import T, grid_y, note, title
    rows = res["groups"][:14]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    fig.subplots_adjust(left=0.07, right=0.985, top=1 - 0.85 / 4.2, bottom=0.16, wspace=0.25)
    y = np.arange(len(rows))[::-1]
    m = [max(-0.2, r["margin"]) for r in rows]
    cols = [T.series[0] if r["holds"] else T.ink3 for r in rows]
    a1.barh(y, m, color=cols, height=0.7)
    a1.axvline(HOLD_MARGIN, color=T.ink2, lw=0.9, ls="--")
    a1.set_yticks(y)
    a1.set_yticklabels([r["group"] for r in rows], fontsize=8.5)
    a1.set_xlim(-0.2, 1.05)
    a1.set_xlabel("margin over the control (1 = exact)")
    a1.set_title("Groups, best ranked first (filled: holds)", fontsize=9.5, color=T.ink2, loc="left")
    c = res["curve"]
    t = np.asarray(c["turn_deg"])
    a2.plot(t, c["cc"], color=T.series[0], lw=1.4)
    n = int(c.get("order") or 1)
    for k in range(1, n):
        a2.axvline(360.0 * k / n, color=T.ink3, lw=0.8, ls=":")
    a2.set_xlim(0, 360)
    a2.set_xticks(range(0, 361, 60))
    a2.set_xlabel("turn about the axis (°)")
    a2.set_ylabel("correlation with the turned map")
    grid_y(a2)
    a2.set_title(f"About the {n}-fold axis of {c['group']}", fontsize=9.5, color=T.ink2, loc="left")
    hx = res["helical"]
    if hx.get("helical"):
        note(a2, f"helical: screw {hx['best_turn_deg']:.0f}° / {hx['best_shift_a']:.1f} Å", "lower right")
    title(fig, "Symmetry suggestion", sub)
    fig.savefig(path)
    plt.close(fig)


@logged
def run_symmetry_hint(project: Project, job, log=print) -> dict:
    from .engine import cap_memory
    from .voltools import job_maps
    job = project.job(job)
    s = settings_of(job, SymmetryHintSettings)
    t0 = time.time()
    jm = job_maps(project, job.params["map"], cls=int(s.cls or 0), halves=False)
    v, apix = np.asarray(jm["map"], np.float32), float(jm["apix"])
    dev = gpu.default() if gpu.available() else "cpu"
    cap_memory(dev)
    warnings = []
    box_a = max(v.shape) * apix
    nyq = 2 * box_a / min(64, max(v.shape))
    if s.res_a < nyq:
        warnings.append(f"res_a {s.res_a:g} A is finer than the binned map can show (the {box_a:.0f} A box is compared "
                        f"at {min(64, max(v.shape))} voxels): {nyq:.1f} A is the finest that counts")
    res = suggest(v, apix, res_a=float(s.res_a), n_max=int(s.n_max), log=log, dev=dev)
    with open(job.out("symmetry.json"), "w", encoding="utf-8") as f:
        json.dump(dict(version=1, **res), f)
    write_table(job.out("symmetry_candidates.csv"), res["groups"])
    sub = f"{jm['name']} · compared at {s.res_a:g} Å" + (f" · suggested {res['suggestion']}" if res["suggestion"] else
                                                       " · no point group suggested")
    symmetry_figure(job.out("symmetry.png"), res, sub)
    held = [r["group"] for r in res["groups"] if r["holds"]]
    hx = res["helical"]
    if hx["helical"]:
        warnings.append(f"the map matches itself turned by any angle with a shift along one axis (best: "
                        f"{hx['best_turn_deg']:.0f} deg, {hx['best_shift_a']:.1f} A): a helix, not a point group - "
                        f"use helical refinement settings instead")
    if jm.get("sym") and str(jm["sym"]).upper() not in ("", "C1"):
        warnings.append(f"the map was made with {str(jm['sym']).upper()} imposed: a symmetry imposed on a map holds in "
                        f"it whether or not the particles have it; judge a C1 map")
    summ = dict(suggestion=res["suggestion"], holds=held,
                top=[dict(group=r["group"], margin=round(r["margin"], 3), holds=r["holds"], evidence=r["evidence"])
                     for r in res["groups"][:8]],
                helical=bool(hx["helical"]), screw_median=round(hx["screw_median"], 3),
                unshifted_median=round(hx["unshifted_median"], 3), centre_moved_a=res["info"]["centre_a"],
                res_a=float(s.res_a), map=jm["name"], map_source=pathmap.rel(jm["source"], project.root),
                note="a suggestion only: no job takes a group from it - type it into the sym setting of a refinement",
                device=str(dev), warnings=warnings, seconds=round(time.time() - t0, 1))
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    if "suggestion" not in s:
        return ""
    top = s.get("top") or []
    m = next((t["margin"] for t in top if t["group"] == s.get("suggestion")), None)
    return ((f"suggested {s['suggestion']} (margin {m:.2f})" if s.get("suggestion") else
             "helical" if s.get("helical") else "no point group")
            + (" · ⚠" if s.get("warnings") else ""))


def spec():
    """The SymmetryHint entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("SymmetryHint", "candidate point groups of a map (Cn up to n_max, Dn for the likely n, T, O, I) ranked by how well "
                   "the map matches its rotated copies, with the evidence per operator; a suggestion the user may "
                   "copy into a refinement's sym, never applied by itself", SymmetryHintSettings,
                   (Input("map", (), kind="map", doc="the map judged (a C1 map: one made with a symmetry imposed "
                                                     "has it whether or not the particles do)"),),
                   symmetry_hint_job, run_symmetry_hint, key=key, figures=("symmetry.png",), holds=())
