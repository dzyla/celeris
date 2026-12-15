# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Simulated heterogeneity scenes with a known answer, for scripts/covmodes_eval.py (Modes3D on synthetic particles).

Particle: 14 blobs (base) + domain X (three blobs, present or absent: an assembly state) + domain Y (three blobs that
move by u x 24 A). Scene easy: 0 = base + Y at rest; 1 = base + X + Y at rest; 2 = base + X + Y moved,
u ~ U(0.4, 1.4) (a continuum 10-34 A from state 1's position). Scene hard: six assembly states and an arm swinging
50 degrees.
Random orientations, shifts, CTF (defocus 1-2.5 um), white noise at the given per-pixel SNR (signal variance /
noise variance in the box). The particles are given at their true poses (simulate).

Scores (evaluate): latent clusters vs the states (adjusted Rand index, purity; Gaussian mixture on the latent points),
the motion (state-2 particles: R^2 of u predicted from the latent point by k-nearest neighbours on held-out
particles), maps vs truth (the model's map at the mean latent point of each state / of five u bins of state 2,
against the true map: correlation in the particle sphere and FSC 0.5 resolution).
"""
from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from celeris import abinitio as ab                  # noqa: E402
from celeris import gpu                             # noqa: E402
from celeris import modes as md                     # noqa: E402
from celeris.engine import Optics, ctf_2d, freqs, ft_resize   # noqa: E402

_r = np.random.default_rng(7)
BASE = [tuple(_r.uniform(-13, 13, 3)) + (_r.uniform(1.8, 3.5), _r.uniform(0.6, 1.2)) for _ in range(14)]
DOM_X = [(-16.0, 3.0, 2.0, 3.0, 1.2), (-18.0, -3.0, -2.0, 2.6, 1.0), (-14.0, 0.0, 5.0, 2.6, 1.0)]
DOM_Y = [(17.0, 2.0, 0.0, 3.0, 1.2), (15.0, -4.0, 3.0, 2.6, 1.0), (19.0, -1.0, -4.0, 2.6, 1.0)]
# the hard scene: three more domains that come and go (assembly states) and an arm that swings about a hinge
DOM_X2 = [(2.0, 17.0, 3.0, 2.8, 1.1), (-3.0, 18.0, -2.0, 2.6, 1.0), (1.0, 15.0, -6.0, 2.4, 0.9)]
DOM_X3 = [(0.0, -3.0, 18.0, 2.8, 1.1), (4.0, 2.0, 17.0, 2.6, 1.0), (-5.0, 1.0, 16.0, 2.4, 0.9)]
ARM = [(14.0 + 4.0 * k, -14.0 - 1.0 * k, -2.0, 2.6, 1.0) for k in range(4)]   # from the hinge outwards
HINGE = np.array([12.0, -12.0, -2.0])
LEVELS = 33                     # u is drawn from this many levels (each level one projected volume)


def volume(blobs, b, scale=1.0):
    """Gaussian blobs given in px of a 64 box, drawn on a b box (same extent: coordinates x b / 64)."""
    f = b / 64.0
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * scale * torch.exp(-((x - cx * f) ** 2 + (y - cy * f) ** 2 + (z - cz * f) ** 2) / (2 * (s * f) ** 2))
    return v


def _rotz(blobs, centre, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    out = []
    for x, y, z, sg, a in blobs:
        dx, dy = x - centre[0], y - centre[1]
        out.append((centre[0] + c * dx - s * dy, centre[1] + s * dx + c * dy, z, sg, a))
    return out


class Easy:
    """0 = base + Y at rest; 1 = base + X + Y at rest; 2 = base + X + Y moved by u x 24 A, u ~ U(0.4, 1.4)."""
    name, n_states, probs = "easy", 3, (0.3, 0.3, 0.4)
    u_range = (0.4, 1.4)

    def u_of(self, state, rng):
        return rng.uniform(*self.u_range, len(state)) * (state == 2)

    def blobs(self, state, u):
        sh = 6.0 * (u if state == 2 else 0.0)
        bl = BASE + [(x, y + sh, z, s, a) for x, y, z, s, a in DOM_Y]
        return bl + DOM_X if state >= 1 else bl

    def groups(self, st, u):
        out = [("state0", st == 0, 0, 0.0), ("state1", st == 1, 1, 0.0)]
        edges = np.linspace(*self.u_range, 6)
        for k in range(5):
            m = (st == 2) & (u >= edges[k] - 1e-6) & (u <= edges[k + 1] + 1e-6)
            out.append((f"u{k}", m, 2, float(0.5 * (edges[k] + edges[k + 1]))))
        return out

    def motion_set(self, st):
        return st == 2


class Hard:
    """Six assembly states (which of X, X2, X3 are present: {}, X, X+X2, X+X2+X3, X2, X2+X3) and in every state an
    arm swinging about a hinge by u x 50 deg, u ~ U(-1, 1): discrete and continuous heterogeneity at once, the motion
    large (the arm's tip moves ~45 A) and not linear in the density."""
    name, n_states = "hard", 6
    probs = (0.2, 0.2, 0.15, 0.15, 0.15, 0.15)
    SETS = ((), ("X",), ("X", "X2"), ("X", "X2", "X3"), ("X2",), ("X2", "X3"))
    DOMS = dict(X=DOM_X, X2=DOM_X2, X3=DOM_X3)

    def u_of(self, state, rng):
        return rng.uniform(-1, 1, len(state))

    def blobs(self, state, u):
        bl = BASE + _rotz(ARM, HINGE, 50.0 * u)
        for d in self.SETS[state]:
            bl = bl + self.DOMS[d]
        return bl

    def groups(self, st, u):
        out = []
        for s in range(self.n_states):
            for k, (lo, hi) in enumerate(((-1, -0.34), (-0.34, 0.34), (0.34, 1.0))):
                m = (st == s) & (u >= lo - 1e-6) & (u <= hi + 1e-6)
                out.append((f"s{s}u{k}", m, s, float(0.5 * (lo + hi))))
        return out

    def motion_set(self, st):
        return np.ones(len(st), bool)


SCENES = dict(easy=Easy, hard=Hard)


def truth_map(scene, state: int, u: float, b: int):
    return volume(scene.blobs(state, u), b)


def simulate(n: int, snr: float, box: int = 64, apix: float = 4.0, seed: int = 4, scene=None, probs=None, dev=None):
    """Spectra on the device + a stand-in for the 2D engine; truth: state (n,), u (n,) (on LEVELS levels). Each
    (state, level) group is projected from its own true map."""
    dev = dev or gpu.default()
    scene = scene or Easy()
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    p = np.asarray(probs if probs is not None else scene.probs, float)
    state = rng.choice(scene.n_states, size=n, p=p / p.sum())
    u = scene.u_of(state, rng)
    lo, hi = (float(u.min()), float(u.max())) if np.ptp(u) > 0 else (0.0, 1.0)
    lev = np.rint((u - lo) / (hi - lo) * (LEVELS - 1)).astype(int) if np.ptp(u) > 0 else np.zeros(n, int)
    u = np.where(np.abs(u) > 0, lo + lev * (hi - lo) / (LEVELS - 1), 0.0).astype(np.float32)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 8.0
    df = 10000 + 15000 * torch.rand(n, generator=g)
    ctf_p = torch.stack([df, df * 1.02, torch.rand(n, generator=g) * 180, torch.zeros(n), torch.zeros(n),
                         torch.ones(n)], 1)
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(box, dev)
    box_a = box * apix
    data = torch.empty((n, box, box // 2 + 1), dtype=torch.complex64, device=dev)
    key = state * 1000 + lev
    for kv in np.unique(key):
        sel = np.flatnonzero(key == kv)
        V = ab.Volume(box, dev)
        V.set_real(truth_map(scene, int(state[sel[0]]), float(u[sel[0]]), box).to(dev))
        for i in range(0, len(sel), 500):
            s = torch.as_tensor(sel[i:i + 500])
            AA, tt = A[s].to(dev), t[s].to(dev)
            e_t = torch.exp(-2j * np.pi / box_a * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
            ctf = ctf_2d(ctf_p[s].to(dev), optics, fy, fx, box_a)
            data[s.to(dev)] = V.project(AA) * ctf * e_t
        del V
    img = torch.fft.irfft2(data, s=(box, box), norm="forward")
    sig_var = float(img.var())
    img = img / math.sqrt(sig_var) + torch.randn(img.shape, generator=g).to(dev) / math.sqrt(snr)
    data = torch.fft.rfft2(img, norm="forward")
    del img
    clf = SimpleNamespace(dev=torch.device(dev), box_a=box_a, optics=optics, ctf_p=ctf_p, bmax=box, N=n,
                          p=SimpleNamespace(diameter_a=240.0 * box * apix / 256.0, image_mask_a=0))
    clf._fetch = lambda j, dv, b: ft_resize(data[j.to(dv)], b)
    clf._fetch_align = clf._fetch
    return clf, A, t, dict(state=state, u=u)


# ------------------------------------------------------------------------------------------------- scores
def ari(a, b):
    from scipy.special import comb
    a, b = np.asarray(a), np.asarray(b)
    ct = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(ct, (a, b), 1)
    s = comb(ct, 2).sum()
    sa, sb = comb(ct.sum(1), 2).sum(), comb(ct.sum(0), 2).sum()
    e = sa * sb / comb(len(a), 2)
    return float((s - e) / (0.5 * (sa + sb) - e))


def purity(lab, truth):
    lab, truth = np.asarray(lab), np.asarray(truth)
    return float(sum(np.bincount(truth[lab == k]).max() for k in np.unique(lab)) / len(lab))


def knn_r2(Z, y, k=20, seed=0):
    """R^2 of y predicted from Z by the mean of k nearest neighbours among the other half (held out)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    p = rng.permutation(n)
    a, b = p[: n // 2], p[n // 2:]
    Za, Zb = torch.as_tensor(Z[a]).float(), torch.as_tensor(Z[b]).float()
    sd = Za.std(0).clamp_min(1e-9)
    D = torch.cdist(Zb / sd, Za / sd)
    nn_ = D.topk(k, largest=False).indices.numpy()
    pred = y[a][nn_].mean(1)
    return float(1 - ((pred - y[b]) ** 2).sum() / ((y[b] - y[b].mean()) ** 2).sum())


def knn_acc(Z, y, k=20, seed=0):
    """Accuracy of the majority label of k nearest neighbours among the other half (held out)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    p = rng.permutation(n)
    a, b = p[: n // 2], p[n // 2:]
    Za, Zb = torch.as_tensor(Z[a]).float(), torch.as_tensor(Z[b]).float()
    sd = Za.std(0).clamp_min(1e-9)
    hits = 0
    for i in range(0, len(b), 4096):
        nn_ = torch.cdist(Zb[i:i + 4096] / sd, Za / sd).topk(k, largest=False).indices.numpy()
        lab = y[a][nn_]
        pred = np.array([np.bincount(r_ - y.min()).argmax() + y.min() for r_ in lab])
        hits += int((pred == y[b][i:i + 4096]).sum())
    return hits / len(b)


def _cc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


def map_scores(est: torch.Tensor, tru: torch.Tensor, apix: float, sph: torch.Tensor, est0=None, tru0=None) -> dict:
    """cc and FSC 0.5 of the map vs the truth in the sphere; dcc: correlation of the change from the population's
    mean map (est0 / tru0), the part that tells states apart."""
    e, t_ = (est * sph).cpu(), (tru * sph).cpu()
    f = ab.fsc_maps(e, t_)
    from celeris.maputil import resolution_from_fsc
    out = dict(cc=round(_cc(e, t_), 4), fsc05_a=round(float(resolution_from_fsc(f, len(e) * apix, 0.5)), 2))
    if est0 is not None:
        out["dcc"] = round(_cc(e - est0 * sph, t_ - tru0 * sph), 4)
    return out


def evaluate(Z, maps_of, truth, b, apix, sph, scene):
    """Z: latent points (n, d); maps_of(Zg) -> the model's map at a latent point (b^3)."""
    st = truth["state"]
    if len(np.unique(st)) < 2:
        return {}
    lab = md.gmm(Z, scene.n_states, seed=0, n_init=5)["labels"]
    ms_ = scene.motion_set(st)
    out = dict(ari=round(ari(lab, st), 4), purity=round(purity(lab, st), 4),
               knn_state_acc=round(knn_acc(Z, st), 4), motion_r2=round(knn_r2(Z[ms_], truth["u"][ms_]), 4))
    ms = {}
    gs = [g_ for g_ in scene.groups(st, truth["u"]) if g_[1].sum() >= 20]
    est = {name: maps_of(Z[m].mean(0)).cpu() for name, m, s, uu in gs}
    tru = {name: truth_map(scene, s, uu, b) for name, m, s, uu in gs}
    wts = np.array([m.sum() for _, m, _, _ in gs], float)
    wts /= wts.sum()
    est0 = sum(w * est[g[0]] for w, g in zip(wts, gs))
    tru0 = sum(w * tru[g[0]] for w, g in zip(wts, gs))
    for name, m, s, uu in gs:
        ms[name] = map_scores(est[name], tru[name], apix, sph, est0, tru0)
    out["maps"] = ms
    out["map_cc_mean"] = round(float(np.mean([v["cc"] for v in ms.values()])), 4)
    out["map_dcc_mean"] = round(float(np.mean([v["dcc"] for v in ms.values()])), 4)
    out["map_fsc05_mean_a"] = round(float(np.mean([v["fsc05_a"] for v in ms.values()])), 2)
    return out
