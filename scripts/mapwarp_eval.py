# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Map warp, a time-boxed prototype (not in the package): can a low-dimensional per-particle deformation of the reference
explain anything real, measured only where it cannot overfit? M's volume warp for tilt series, for single particles.

The reference m deforms as m(r + u(r)), u(r) = sum_j z_j U_j(r), U_j low cosine harmonics over the mask's extent of each
displacement component (g per axis, 1 Å rms in the mask); to first order m + sum_j z_j T_j with tangent maps T_j = U_j . grad m, from which the
rigid motions (three shifts, three rotations: the pose's job) are projected out. Each particle at its fixed pose:

    z = (A + C^-1)^-1 b,  A_jk = Re sum w conj(t_j) t_k,  b_j = Re sum w conj(t_j) e,   e = x - a C P(A m), t_j = a C P(A T_j)

on half of its Fourier coefficients (rings 4 shells wide, one shell left out between them: the windowed images' neighbouring
coefficients share noise), the log-likelihood gain b'.z - z'A'z / 2 scored on the other rings.
Modes = principal axes of the prior covariance of z fitted (EM) on one half set's particles; the score of K modes is that of
z restricted to them for the other half set's particles, on the left-out coefficients: other particles, other Fourier
coefficients. Null: K random directions of the same space. Per micrograph: one z from half 1's particles of a micrograph,
scored on half 2's.

    python scripts/mapwarp_eval.py --project P --refine 78 --res 8 --g 3 --out x.json
    --hinge 3: the same on the real images plus a known hinge (standard deviation 3 deg), as a positive control at the
    data's own signal to noise ratio.

Relation to the other jobs: Modes3D is the same principal-axes idea on free density (no constraint that the map moves; it
can also show occupancy, and it reconstructs); MultiBody is a piecewise-rigid deformation with reconstruction. This one
stops at the score: the images are not inserted through the deformation, so it gives no map and no FSC.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from celeris import abinitio as ab  # noqa: E402
from celeris.engine import ctf_2d, freqs  # noqa: E402


def _grad(m: torch.Tensor) -> list:
    """d m / d (x, y, z) per voxel (Fourier derivative), arrays (z, y, x)."""
    n = m.shape[0]
    F = torch.fft.rfftn(m)
    fz = torch.fft.fftfreq(n, device=m.device) * 2 * math.pi
    fx = torch.fft.rfftfreq(n, device=m.device) * 2 * math.pi
    return [torch.fft.irfftn(1j * fx[None, None, :] * F, s=m.shape), torch.fft.irfftn(1j * fz[None, :, None] * F, s=m.shape),
            torch.fft.irfftn(1j * fz[:, None, None] * F, s=m.shape)]


def tangents(m: torch.Tensor, mask: torch.Tensor, apix: float, g: int = 3):
    """Tangent maps (J, n, n, n) per 1 Å rms displacement in the mask, orthogonal to the rigid motions (and to each other
    in the mask), with their displacement fields (J, 3, n, n, n) in Å."""
    n = m.shape[0]
    dev = m.device
    G = _grad(m)
    c = torch.arange(n, device=dev, dtype=torch.float32)
    z_, y_, x_ = torch.meshgrid(c, c, c, indexing="ij")
    core = mask > 0.5

    def unit(v):                                                     # 0 .. 1 over the mask: in box coordinates a small
        lo, hi = float(v[core].min()), float(v[core].max())          # particle's low harmonics are nearly rigid motions
        return ((v - lo) / max(hi - lo, 1.0)).clamp(0, 1)
    ux, uy, uz = unit(x_), unit(y_), unit(z_)
    fields, tang = [], []

    def add(u):
        fields.append(u)
        tang.append(sum(u[i] * G[i] for i in range(3)) / apix)        # (displacement in A, gradient per voxel)
    rigid = []
    r = [(x_ - n / 2) * apix, (y_ - n / 2) * apix, (z_ - n / 2) * apix]
    one, zero = torch.ones_like(x_), torch.zeros_like(x_)
    for u in ([one, zero, zero], [zero, one, zero], [zero, zero, one], [zero, -r[2], r[1]], [r[2], zero, -r[0]],
              [-r[1], r[0], zero]):
        rigid.append(sum(u[i] * G[i] for i in range(3)) / apix)
    for comp in range(3):
        for i in range(g):
            for j in range(g):
                for k in range(g):
                    if i == j == k == 0:
                        continue
                    h = torch.cos(math.pi * i * ux) * torch.cos(math.pi * j * uy) * torch.cos(math.pi * k * uz)
                    h = h / (h[mask > 0.5] ** 2).mean().sqrt().clamp_min(1e-6)
                    add([h if q == comp else zero for q in range(3)])
    # the rigid part out of each tangent map, in the mask
    Q = []
    for t in rigid:
        t = t * mask
        for q in Q:
            t = t - (t * q).sum() * q
        Q.append(t / t.norm().clamp_min(1e-9))
    out, keep = [], []
    for i, t in enumerate(tang):
        t = t * mask
        for q in Q:
            t = t - (t * q).sum() * q
        if float(t.norm()) > 1e-6 * float((m * mask).norm()):
            out.append(t)
            keep.append(i)
    U = torch.stack([torch.stack(fields[i]) for i in keep]).cpu()
    return torch.stack(out), U


class Scorer:
    """Normal equations per particle on two complementary sets of Fourier coefficients of a working box b."""

    def __init__(self, vols: list, tang_vols: list, b: int, box_a: float, optics, res_a: float, dev, bfactor=False):
        self.vols, self.tang, self.b, self.box_a, self.optics, self.dev, self.bfac = vols, tang_vols, b, box_a, optics, dev, bfactor
        fy, fx = freqs(b, dev)
        self.fy, self.fx = fy, fx
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / box_a
        self.band = (kr <= 1 / res_a) & (kr >= 1 / 60.0)
        self.shell = torch.round(kr * box_a).long().clamp(max=b // 2)
        herm = torch.where(fx[None, :].expand_as(kr) > 0, 2.0, 1.0)
        # rings, with a gap: the images are windowed, so neighbouring coefficients share noise. A checkerboard split leaked
        # (every particle "gained" 0.38 nats per random direction on rigid beta-gal and T20S)
        ring = self.shell % 10
        self.sets = [self.band & (ring < 4), self.band & (ring >= 5) & (ring < 9)]
        self.herm = herm

    def batch(self, x, A, t, ctf_rows, half, s2):
        """b (n, J), A (n, J, J) on set 0 and set 1, and the amplitude."""
        n = len(x)
        J = len(self.tang)
        ctf = ctf_2d(ctf_rows, self.optics, self.fy, self.fx, self.box_a, bfactor=self.bfac)
        ph = 2 * math.pi / self.box_a
        xs = x * torch.exp(1j * ph * (self.fx[None, None, :] * t[:, 0, None, None] + self.fy[None, :, None] * t[:, 1, None, None]))
        r = torch.zeros_like(xs)
        T = torch.zeros((J,) + xs.shape, dtype=xs.dtype, device=self.dev)
        for h in (0, 1):
            k = torch.nonzero(half == h).squeeze(1)
            if not len(k):
                continue
            r[k] = self.vols[1 - h].project(A[k])              # the other half's map: nothing of this image in it
            for j in range(J):
                T[j, k] = self.tang[j][1 - h].project(A[k])
        r, T = r * ctf, T * ctf[None]
        w = self.herm[None] / s2[self.shell][None].clamp_min(1e-30)
        a = ((xs * r.conj()).real * w * self.band).sum((1, 2)) / ((r.abs() ** 2) * w * self.band).sum((1, 2)).clamp_min(1e-30)
        a = a.clamp(0.1, 5.0)
        e = xs - a[:, None, None] * r
        T = T * a[None, :, None, None]
        out = []
        for st in self.sets:
            ts = T[:, :, st]                                               # (J, n, F)
            es = e[:, st]
            ws = w[:, st]
            B = ((ts.conj() * es[None]).real * ws[None]).sum(2).T          # (n, J)
            Tr = torch.view_as_real(ts).permute(1, 0, 2, 3).reshape(n, J, -1)      # (n, J, 2F)
            wr = torch.stack([ws, ws], -1).reshape(ws.shape[0], -1)
            AA = (Tr * wr[:, None]) @ Tr.transpose(1, 2)
            out.append((B, AA))
        return out, a, ((e.abs() ** 2) * self.herm[None]).sum(0)


def em_prior(b: torch.Tensor, A: torch.Tensor, iters: int = 30) -> torch.Tensor:
    """The covariance C of z over particles, z ~ N(0, C), from per-particle terms b (N, J), A (N, J, J), by EM (factor
    analysis on the marginal likelihood: a single particle's z is far too noisy to take principal axes of - on real
    particles 1 Å rms of displacement costs ~1 nat at 8 Å)."""
    J = b.shape[1]
    I = torch.eye(J, device=b.device, dtype=b.dtype)
    C = 0.05 * I
    for _ in range(iters):
        Sig = torch.linalg.inv(A + torch.linalg.inv(C + 1e-6 * I)[None])
        z = (Sig @ b[..., None])[..., 0]
        C = Sig.mean(0) + (z.T @ z) / len(z)
        C = 0.5 * (C + C.T)
    return C


def _posterior(b, A, C):
    I = torch.eye(C.shape[0], device=C.device, dtype=C.dtype)
    return torch.linalg.solve(A + torch.linalg.inv(C + 1e-6 * I)[None], b[..., None])[..., 0]


def _gain(z, b, A):
    return (b * z).sum(1) - 0.5 * (z[:, None] @ A @ z[:, :, None])[:, 0, 0]


def analyse(P: dict, K_list=(1, 2, 3, 5, 8), seed: int = 0, **_) -> dict:
    """From the normal equations (b0, A0 on one set of rings, b1, A1 on the other, (N, ...); half (N,), movie (N,)): the prior
    C from one half set's particles (all rings); the other half set's particles: z from one set of rings under that
    prior restricted to its K largest axes, scored on the other set of rings. Null: K random directions, their own
    variances fitted the same way. Gains are nats per particle; the mode variances Å^2 of rms displacement in the mask.
    Per micrograph: one z per micrograph from half h's particles, one set of rings, scored on the others."""
    b0, A0, b1, A1, half, movie = P["b0"], P["A0"], P["b1"], P["A1"], P["half"], P["movie"]
    N, J = b0.shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = dict(N=N, J=J, data_per_A2=round(float((A0 + A1).diagonal(dim1=1, dim2=2).mean()), 3))
    Cs = {}
    for h in (0, 1):
        k = half == h
        Cs[h] = em_prior(b0[k] + b1[k], A0[k] + A1[k])
    ev = torch.linalg.eigvalsh(Cs[0]).flip(0)
    out["var_top"] = [round(float(x), 4) for x in ev[:5]]
    out["var_median"] = round(float(ev.median()), 4)
    rows = []
    for K in K_list:
        if K > J:
            continue
        res = {"K": K}
        for name in ("modes", "random"):
            tot = []
            for h in (0, 1):
                tr, te = half == h, half != h
                if name == "modes":
                    w, Vv = torch.linalg.eigh(Cs[h])
                    V, CK = Vv[:, -K:], torch.diag(w[-K:])
                else:
                    V, _ = torch.linalg.qr(torch.randn(J, K, generator=g).to(b0.device, b0.dtype))
                    CK = em_prior((b0[tr] + b1[tr]) @ V, V.T @ (A0[tr] + A1[tr]) @ V)
                for (bt, At, be, Ae) in ((b0, A0, b1, A1), (b1, A1, b0, A0)):
                    y = _posterior(bt[te] @ V, V.T @ At[te] @ V, CK)
                    tot.append(_gain(y @ V.T, be[te], Ae[te]))
            tot = torch.cat(tot)
            res[f"gain_{name}_nats"] = round(float(tot.mean()), 4)
            res[f"gain_{name}_sem"] = round(float(tot.std() / math.sqrt(len(tot))), 4)
        rows.append(res)
    out["modes"] = rows
    h_np = half.cpu().numpy()
    tot, n = 0.0, 0
    I = torch.eye(J, device=b0.device, dtype=b0.dtype)
    for m in np.unique(movie):
        k = np.asarray(movie) == m
        for h in (0, 1):
            tr = torch.as_tensor(k & (h_np == h), device=b0.device)
            te = torch.as_tensor(k & (h_np != h), device=b0.device)
            if tr.sum() < 5 or te.sum() < 5:
                continue
            Cm = Cs[1 - h] / max(int(tr.sum()), 1) ** 0                    # the prior of the other half set's particles
            z = torch.linalg.solve(A0[tr].sum(0) + torch.linalg.inv(Cm + 1e-6 * I), b0[tr].sum(0))
            tot += float(_gain(z[None].expand(int(te.sum()), J), b1[te], A1[te]).sum())
            n += int(te.sum())
    out["gain_micrograph_nats"] = round(tot / max(n, 1), 4)
    return out


def normal_equations(images, ctf_rows, A, t, half, movie, h1, h2, mask, apix, optics, box_a, res_a, g, batch, dev, log=print):
    """images: (lo, hi) -> spectra at box b, or a tensor. Returns the terms and the displacement fields."""
    b = h1.shape[0]
    T, U = [], None
    for h, m in enumerate((h1, h2)):
        Th, Uh = tangents(m.to(dev), mask.to(dev), apix, g)
        if U is None:
            U = Uh
        T.append(Th)
    J = len(T[0])
    log(f"[mapwarp] {J} tangent maps at box {b} ({res_a} A), {len(A)} particles")
    vols = []
    for h, m in enumerate((h1, h2)):
        v = ab.Volume(b, dev)
        v.set_real((m * mask).to(dev))
        vols.append(v)
    tang_vols = []
    for j in range(J):
        pair = []
        for h in (0, 1):
            v = ab.Volume(b, dev, pad=1, grid_correct=True)
            v.set_real(T[h][j])
            pair.append(v)
        tang_vols.append(pair)
    sc = Scorer(vols, tang_vols, b, box_a, optics, res_a, dev)
    N = len(A)
    s2 = torch.ones(b // 2 + 1, device=dev)
    cnt = torch.zeros(b // 2 + 1, device=dev).index_add_(0, sc.shell.reshape(-1), sc.herm.reshape(-1))
    terms = [[], [], [], []]
    for pas in (0, 1):                                            # the noise per shell from the residuals of a first pass
        acc = torch.zeros(b // 2 + 1, device=dev)
        for i in range(0, N, batch):
            k = torch.arange(i, min(i + batch, N))
            x = images(k).to(dev)
            hh = torch.as_tensor(half[k.numpy()], device=dev)
            o, a, pw = sc.batch(x, A[k].to(dev), t[k].to(dev), ctf_rows[k].to(dev), hh, s2)
            acc.index_add_(0, sc.shell.reshape(-1), pw.reshape(-1))
            if pas == 1:
                terms[0].append(o[0][0].cpu().double())
                terms[1].append(o[0][1].cpu().double())
                terms[2].append(o[1][0].cpu().double())
                terms[3].append(o[1][1].cpu().double())
            if pas == 0 and i + batch >= 2000:
                break
        if pas == 0:
            s2 = acc / (cnt * max(1, min(N, ((i // batch) + 1) * batch))).clamp_min(1)
    from celeris import gpu
    xd = gpu.exact_device(dev)                    # (float64 normal equations: on the CPU for MPS)
    return dict(b0=torch.cat(terms[0]).to(xd), A0=torch.cat(terms[1]).to(xd), b1=torch.cat(terms[2]).to(xd),
                A1=torch.cat(terms[3]).to(xd), half=torch.as_tensor(np.asarray(half)).to(xd), movie=np.asarray(movie)), U


def main(argv=None):
    from celeris import gpu
    from celeris.jobs import _posed_particles, map_to_box, refinement_halves, session_3d
    from celeris.jobinputs import map_paths
    from celeris.maputil import read_mrc
    from celeris.project import Project
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--refine", type=int, required=True)
    ap.add_argument("--res", type=float, default=8.0)
    ap.add_argument("--g", type=int, default=3)
    ap.add_argument("--max-particles", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hinge", type=float, default=0.0, help="add a known hinge to the real images: half of the map turned "
                    "by this standard deviation (deg; five states), over the images' own noise")
    ap.add_argument("--bend", type=float, default=0.0, help="add a known deformation inside the basis to the real images: one "
                    "tangent map x N(0, this^2) (A rms in the mask; first order, over the images' own noise)")
    ap.add_argument("--out", default="")
    o = ap.parse_args(argv)
    prj = Project(o.project)
    rj = prj.job(o.refine)
    pj = prj.job(rj.params["particles"])
    src, poses, t0, half, _, _, img = _posed_particles(prj, rj, pj, rj, (), print, with_img=True)
    t_ = time.time()
    res = max(o.res, 2 * src.apix)
    ses, clf, info = session_3d(prj, rj, src, float(rj.params.get("diameter_a") or 0.0), res, "auto", print)
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    apix = box_a / b
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]), torch.as_tensor(poses["psi"])).float()
    h1, h2, ap_h = refinement_halves(rj)
    h1b, h2b = map_to_box(np.asarray(h1), ap_h, b, apix).to(dev), map_to_box(np.asarray(h2), ap_h, b, apix).to(dev)
    mk = map_to_box(np.asarray(read_mrc(map_paths(rj)["mask"])[0]), ap_h, b, apix).to(dev).clamp(0, 1)
    mov = src.parts["celMovie"].to_numpy(np.int64)[img]
    use = np.sort(np.random.default_rng(0).permutation(len(A))[:o.max_particles])
    idx = torch.as_tensor(np.asarray(img)[use])
    Au, tu, cu = A[use], torch.as_tensor(np.asarray(t0)[use]).float(), clf.ctf_p[idx]
    images = lambda k: clf._fetch(idx[k], dev, b)                                                 # noqa: E731
    if o.hinge:
        images = hinged_images(images, 0.5 * (h1b + h2b), mk, o.hinge, Au, tu, cu, clf.optics, box_a, dev)
    if o.bend:
        images = bent_images(images, 0.5 * (h1b + h2b), mk, apix, o.g, o.bend, Au, tu, cu, clf.optics, box_a, dev)
    terms, U = normal_equations(images, cu, Au, tu, np.asarray(half)[use], mov[use], h1b, h2b, mk, apix, clf.optics, box_a, res,
                                o.g, o.batch, dev)
    r = analyse(terms)
    r.update(job=rj.name, box=b, res_a=res, hinge_deg=o.hinge, bend_a=o.bend, seconds=round(time.time() - t_, 1))
    print(json.dumps(r, indent=1))
    if o.out:
        with open(o.out, "w") as fh:
            json.dump(r, fh, indent=1)


def bent_images(images, m, mask, apix, g, sd, A, t, ctf_rows, optics, box_a, dev, seed=0):
    """images(k) + theta_i x (its CTF x the projection of one tangent map), theta_i ~ N(0, sd^2) Å: a deformation exactly
    in the basis and in the first-order regime, the easiest flexibility to find, at the images' scale."""
    T, _ = tangents(m, mask, apix, g)
    j = int(torch.argmax(torch.stack([x.norm() for x in T])))
    v0, vt = ab.Volume(m.shape[0], dev), ab.Volume(m.shape[0], dev, pad=1, grid_correct=True)
    v0.set_real(m * mask)
    vt.set_real(T[j])
    theta = torch.as_tensor(np.random.default_rng(seed).normal(0, sd, len(A)), dtype=torch.float32)
    fy, fx = freqs(m.shape[0], dev)
    ph = 2 * math.pi / box_a

    def fetch(k):
        x = images(k)
        Ak, tk, ck = A[k].to(dev), t[k].to(dev), ctf_rows[k].to(dev)
        ctf = ctf_2d(ck, optics, fy, fx, box_a)
        r0 = v0.project(Ak)
        shift = torch.exp(-1j * ph * (fx[None, None, :] * tk[:, 0, None, None] + fy[None, :, None] * tk[:, 1, None, None]))
        a = ((x * (r0 * ctf * shift).conj()).real.sum((1, 2)) / (r0.abs() ** 2 * ctf ** 2).sum((1, 2)).clamp_min(1e-30)).clamp(0.1, 5.0)
        return x + (a * theta[k].to(dev))[:, None, None] * vt.project(Ak) * ctf * shift
    return fetch


def hinged_images(images, m, mask, sd, A, t, ctf_rows, optics, box_a, dev, seed=0):
    """images(k) + each particle's known hinge: the part of the map with x above the centre turned about y through the
    centre by one of -2 .. 2 x sd deg (the difference of projections x its CTF, at the images' scale)."""
    import torch.nn.functional as F
    b = m.shape[0]
    c = (torch.arange(b, device=dev, dtype=torch.float32) - b // 2)
    w = torch.sigmoid(c / 1.5)[None, None, :]
    states = []
    for deg in np.arange(-2, 3) * sd:
        th = math.radians(float(deg))
        T = torch.tensor([[[math.cos(th), 0, math.sin(th), 0], [0, 1, 0, 0], [-math.sin(th), 0, math.cos(th), 0]]],
                         dtype=torch.float32, device=dev)
        g = F.affine_grid(T, (1, 1, b, b, b), align_corners=False)
        hi = F.grid_sample((m * mask * w)[None, None], g, align_corners=False)[0, 0]
        v = ab.Volume(b, dev)
        v.set_real(m * mask * (1 - w) + hi)
        states.append(v)
    st = torch.as_tensor(np.random.default_rng(seed).integers(0, 5, len(A)))
    fy, fx = freqs(b, dev)
    ph = 2 * math.pi / box_a

    def fetch(k):
        x = images(k)
        Ak, tk, ck = A[k].to(dev), t[k].to(dev), ctf_rows[k].to(dev)
        ctf = ctf_2d(ck, optics, fy, fx, box_a)
        r0 = states[2].project(Ak)
        shift = torch.exp(-1j * ph * (fx[None, None, :] * tk[:, 0, None, None] + fy[None, :, None] * tk[:, 1, None, None]))
        a = ((x * (r0 * ctf * shift).conj()).real.sum((1, 2)) / (r0.abs() ** 2 * ctf ** 2).sum((1, 2)).clamp_min(1e-30)).clamp(0.1, 5.0)
        add = torch.zeros_like(r0)
        for i, v in enumerate(states):
            j = torch.nonzero(st[k] == i).squeeze(1).to(dev)
            if len(j) and i != 2:
                add[j] = v.project(Ak[j]) - r0[j]
        return x + a[:, None, None] * add * ctf * shift
    return fetch


if __name__ == "__main__":
    main()
