# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Manifold3D (celeris/manifold.py) on simulated particles with a known answer, against Modes3D + a Gaussian mixture.

Particle: 14 blobs (base) + domain X (three blobs, present or absent: an assembly state) + domain Y (three blobs that
move by u x 24 A). States: 0 = base + Y at rest; 1 = base + X + Y at rest; 2 = base + X + Y moved, u ~ U(0.4, 1.4)
(a continuum 10-34 A from state 1's position).
Random orientations, shifts, CTF (defocus 1-2.5 um), white noise at the given per-pixel SNR (signal variance /
noise variance in the box). The particles are given at their true poses.

Scores: latent clusters vs the states (adjusted Rand index, purity; Gaussian mixture of 3 on the latent points),
the motion (state-2 particles: R^2 of u predicted from the latent point by k-nearest neighbours on held-out
particles), maps vs truth (the model's map at the mean latent point of each state / of five u bins of state 2,
against the true map: correlation in the particle sphere and FSC 0.5 resolution), time, GPU memory.

    python scripts/manifold_eval.py --n 20000 --snr 0.1 --out /path/result.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from celeris import abinitio as ab                  # noqa: E402
from celeris import gpu                             # noqa: E402
from celeris import manifold as mf                  # noqa: E402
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


_h = np.random.default_rng(11)
# the hinge scene: a body and an arm of small blobs (sd 0.6-0.9 px of the 64 box: detail to ~5 A at 2 A / px), the arm
# turning about a hinge axis along z by u x 30 deg, u ~ U(-1, 1) (its tip moves ~ +-14 px = +-56 A at 4 A / px units)
HBODY = [(float(_h.uniform(-17, 7)), float(_h.uniform(-11, 11)), float(_h.uniform(-10, 10)),
          float(_h.uniform(0.6, 0.9)), float(_h.uniform(0.7, 1.2))) for _ in range(90)]
HARM = [(float(_h.uniform(9, 27)), float(_h.uniform(-3.5, 3.5)), float(_h.uniform(-4, 4)),
         float(_h.uniform(0.6, 0.9)), float(_h.uniform(0.7, 1.2))) for _ in range(36)]
HHINGE = np.array([8.0, 0.0, 0.0])


class Hinge:
    """One body and an arm turning about a hinge (axis z through (8, 0, 0)) by u x 30 deg, u ~ U(-1, 1): continuous
    motion only, with high-resolution detail in both parts (the motion-compensated map's test)."""
    name, n_states, probs = "hinge", 1, (1.0,)
    deg = 30.0

    def u_of(self, state, rng):
        return rng.uniform(-1, 1, len(state))

    def blobs(self, state, u):
        return HBODY + _rotz(HARM, HHINGE, self.deg * u)

    def arm(self, u=0.0):
        return _rotz(HARM, HHINGE, self.deg * u)

    def groups(self, st, u):
        edges = np.linspace(-1, 1, 6)
        return [(f"u{k}", (u >= edges[k] - 1e-6) & (u <= edges[k + 1] + 1e-6), 0, float(0.5 * (edges[k] + edges[k + 1])))
                for k in range(5)]

    def motion_set(self, st):
        return np.ones(len(st), bool)


class ArmOnly(Hard):
    """The hard scene's state 0 alone (the arm swinging +-50 deg about its hinge on the base) (scripts/elastic_eval.py --scene arm)."""
    name, probs = "arm", (1.0, 0, 0, 0, 0, 0)

    def arm(self, u=0.0):
        return _rotz(ARM, HINGE, 50.0 * u)


SCENES = dict(easy=Easy, hard=Hard, hinge=Hinge, arm=ArmOnly)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--snr", type=float, default=0.1)
    ap.add_argument("--box", type=int, default=64)
    ap.add_argument("--filter", type=float, default=10.0)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--basis", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--ppca-particles", type=int, default=0, help="PPCA start on a subset of this many (0: all)")
    ap.add_argument("--modes", default="3", help="Modes3D baselines: numbers of modes (e.g. 3,8)")
    ap.add_argument("--halves", action="store_true")
    ap.add_argument("--probs", default="", help="state shares (e.g. 0,1,0 for the easy scene: no heterogeneity)")
    ap.add_argument("--scene", default="easy", choices=list(SCENES))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = gpu.default()
    if gpu.is_gpu(dev):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    probs = [float(x) for x in a.probs.split(",")] if a.probs else None
    scene = SCENES[a.scene]()
    clf, A, t, truth = simulate(a.n, a.snr, a.box, scene=scene, probs=probs)
    print(f"simulated {a.n} particles in {time.time() - t0:.1f}s", flush=True)
    idx = torch.arange(a.n)
    res = {}
    # ---- baselines: Modes3D (PPCA) with K modes + mixture on its coordinates
    for K in [int(x) for x in str(a.modes).split(",") if x]:
        t1 = time.time()
        r0 = md.solve(clf, idx, A, t, n_comp=K, filter_res_a=a.filter, n_iter=20, log=lambda *x: None)
        tb = time.time() - t1
        b, apix = r0["b"], r0["apix"]
        sph = ab.sphere_mask(b, clf.p.diameter_a / 2 / apix, 3.0, dev).cpu()
        W0 = (r0["basis"] * r0["sd"].to(r0["basis"].device)[:, None, None, None]).cpu()
        mean0 = r0["mean"].cpu()
        res[f"modes3d_K{K}"] = dict(evaluate(r0["z"].numpy(), lambda z: mean0 + torch.einsum(
            "k,kxyz->xyz", torch.as_tensor(z).float(), W0), truth, b, apix, sph, scene), seconds=round(tb, 1))
        print(f"Modes3D K{K}:", json.dumps({k: v for k, v in res[f"modes3d_K{K}"].items() if k != "maps"}), flush=True)
        del r0, W0
    # ---- Manifold3D
    t1 = time.time()
    r = mf.solve(clf, idx, A, t, latent_dim=a.latent, n_basis=a.basis, filter_res_a=a.filter, rounds=a.rounds,
                 epochs=a.epochs, ppca_particles=a.ppca_particles, log=print)
    tm = time.time() - t1
    maps = r["maps"].cpu()
    dec = r["decoder"].cpu()
    Z = r["m"].cpu().numpy()
    b, apix = r["b"], r["apix"]
    sph = ab.sphere_mask(b, clf.p.diameter_a / 2 / apix, 3.0, dev).cpu()
    res["manifold"] = dict(evaluate(Z, lambda z: mf.volume_at(maps, dec, z), truth, b, apix, sph, scene),
                           seconds=round(tm, 1))
    r["decoder"].to(dev)
    print("Manifold3D:", json.dumps({k: v for k, v in res["manifold"].items() if k != "maps"}), flush=True)
    if a.halves:
        t1 = time.time()
        hs = []
        for hh in (0, 1):
            sel = idx[hh::2]
            hs.append(mf.solve(clf, sel, A[sel], t[sel], latent_dim=a.latent, n_basis=a.basis, filter_res_a=a.filter,
                               rounds=a.rounds, epochs=a.epochs, mask=r["mask"], log=lambda *x: None, seed=hh + 1,
                               ppca_particles=a.ppca_particles))
        e1 = mf.embed(hs[0], clf, idx, A, t, log=lambda *x: None)
        e2 = mf.embed(hs[1], clf, idx, A, t, log=lambda *x: None)
        ag = mf.half_agreement(hs[0]["maps"], hs[0]["decoder"], e1["m"], hs[1]["maps"], hs[1]["decoder"], e2["m"],
                               r["mask"])
        res["halves"] = dict(agreement=ag["agreement"], per_particle_median=ag["per_particle_median"],
                             seconds=round(time.time() - t1, 1))
        print("halves:", res["halves"], flush=True)
    if gpu.is_gpu(dev):
        res["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    res["settings"] = vars(a)
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
