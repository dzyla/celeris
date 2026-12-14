# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes3D's two solvers - probabilistic PCA by EM (modes.solve, method ppca) and the low-rank covariance fit
(covmodes.solve, method covariance) - on simulated particles with a known answer, same particles, same settings.

Scenes (particles at their true poses):
  cont    tests/test_modes.py: a domain translated by u x 24 A, u ~ U(-1, 1); 3000 particles, box 64, SNR ~0.4
  states  the same domain at u = -1 / +1 (40 / 60 %): a two-cluster mixture on (z1, z2)
  noise   no motion: the modes must not reproduce between halves
  c5      a C5 particle whose five domains move together, solved in C5
  easy / hard   scripts/manifold_eval.py's scenes (states + motion; hard: six assembly states and a swinging arm) at
          --n particles and --snr
Scores: |r(z1, u)| (cont / c5), mixture accuracy (states), half-set |cc| of each mode (two independent solves on the
odd / even particles), for easy / hard the k-NN state accuracy, adjusted Rand index of a Gaussian mixture, motion R^2
(manifold_eval.evaluate) and the maps at each group's mean coordinates vs the true maps; against the true covariance
(population of true maps, masked and low-passed as the solve's modes) the share of its top-K variance the modes
capture and the subspace overlap; time and peak GPU memory per solve.

    python scripts/covmodes_eval.py --scenes cont,states,noise,c5 --out r.json
    python scripts/covmodes_eval.py --scenes hard --n 50000 --snr 0.05 --modes 8 --out hard.json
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from celeris import abinitio as ab                  # noqa: E402
from celeris import gpu                             # noqa: E402
from celeris import modes as md                     # noqa: E402
from celeris.masking import _lowpass                 # noqa: E402


_TAG = [""]


def _peak_reset(dev):
    if gpu.is_gpu(dev):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def _peak(dev):
    return round(torch.cuda.max_memory_allocated() / 1e9, 2) if gpu.is_gpu(dev) else None


def run_solve(clf, idx, A, t, method, **kw):
    dev = clf.dev
    _peak_reset(dev)
    t0 = time.time()
    r = md.solve(clf, idx, A[idx], t[idx], method=method, log=lambda *x: None, **kw)
    if gpu.is_gpu(dev):
        torch.cuda.synchronize()
    r["wall"] = round(time.time() - t0, 1)
    r["peak_gb"] = _peak(dev)
    return r


def truth_cov(maps, weights, mask, apix, res_a, K):
    """Top-K eigenvectors / sds of the population covariance of true maps (each masked and low-passed as the modes)."""
    w = np.asarray(weights, np.float64)
    w = w / w.sum()
    X = torch.stack([_lowpass(m.float() * mask.cpu(), apix, res_a) for m in maps]).reshape(len(maps), -1).double()
    mu = (torch.as_tensor(w)[:, None] * X).sum(0)
    Y = (X - mu) * torch.as_tensor(np.sqrt(w))[:, None]
    _, s, Vh = torch.linalg.svd(Y, full_matrices=False)
    return Vh[:K].float(), s[:K].float(), float(mu.norm())


def against_truth(res, Et, st):
    """Share of the true top-K variance the modes capture (sum_k e_k^T Sigma e_k / sum of the true top-K eigenvalues)
    and the subspace overlap with the true top-K eigenvectors."""
    K = len(res["basis"])
    E = res["basis"].reshape(K, -1).cpu().double()
    T = Et.double()
    proj = (E @ T.T)                                       # (K, Kt)
    cap = float(((proj ** 2) * (st.double() ** 2)[None]).sum() / (st.double()[:K] ** 2).sum())
    Q1, _ = torch.linalg.qr(E.T)
    Q2, _ = torch.linalg.qr(T[:K].T)
    ov = float((torch.linalg.svdvals(Q1.T @ Q2) ** 2).mean())
    return dict(var_captured=round(cap, 4), truth_overlap=round(ov, 4))


def halves(clf, A, t, method, mask, kw, out=None):
    """Independent solves on the even / odd particles; out: also the mean marginal log-likelihood per particle of
    each half's model on its own particles (train) and on the other half's (held out), averaged over the two."""
    from celeris.covmodes import marginal_loglik
    n = clf.N
    h0, h1 = torch.arange(0, n, 2), torch.arange(1, n, 2)
    r0 = run_solve(clf, h0, A, t, method, mask=mask, **dict(kw, seed=1))
    r1 = run_solve(clf, h1, A, t, method, mask=mask, **dict(kw, seed=2))
    if out is not None:
        f = kw["filter_res_a"]
        ll = lambda r, h: float(np.mean(marginal_loglik(clf, h, A[h], t[h], r, f)))   # noqa: E731
        out["loglik_train"] = round(0.5 * (ll(r0, h0) + ll(r1, h1)), 2)
        out["loglik_heldout"] = round(0.5 * (ll(r0, h1) + ll(r1, h0)), 2)
    return r0, r1


def scene_tm(name, method, kw, out):
    """The tests/test_modes.py scenes."""
    import test_modes as tm
    N = tm.N
    sym = "C1"
    if name == "cont":
        u = torch.rand(N, generator=torch.Generator().manual_seed(1)) * 2 - 1
        clf, A, t = tm._simulate(u)
    elif name == "states":
        state = (torch.rand(N, generator=torch.Generator().manual_seed(2)) < 0.4).long()
        u = state.float() * 2 - 1
        clf, A, t = tm._simulate(u, seed=5)
    elif name == "noise":
        u = torch.zeros(N)
        clf, A, t = tm._simulate(u, seed=6)
    else:
        rots = [torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
                for a in (2 * math.pi * k / 5 for k in range(5))]

        def turn(blobs, R):
            return [tuple((R @ torch.tensor(b_[:3], dtype=torch.float32)).tolist()) + tuple(b_[3:]) for b_ in blobs]
        base = [b_ for R in rots for b_ in turn(tm.BASE[:6], R)]
        domains = [(turn(tm.DOMAIN, R), R @ tm.MOVE) for R in rots]
        u = torch.rand(N, generator=torch.Generator().manual_seed(1)) * 2 - 1
        clf, A, t = tm._simulate(u, seed=7, base=base, domains=domains)
        sym = "C5"
    kw = dict(kw, sym=sym)
    idx = torch.arange(N)
    r = run_solve(clf, idx, A, t, method, **kw)
    z = r["z"].numpy()
    o = dict(seconds=r["wall"], peak_gb=r["peak_gb"], sd_rel=[round(float(x), 4) for x in (r["sd"] / r["mean_norm"])],
             z_sd=[round(float(x), 3) for x in z.std(0)], steps=len(r["history"]))
    uu = u.numpy()
    if name in ("cont", "c5"):
        o["r_z1_u"] = round(abs(float(np.corrcoef(z[:, 0], uu)[0, 1])), 4)
        o["r_z2_u2"] = round(abs(float(np.corrcoef(z[:, 1], uu ** 2)[0, 1])), 4)
    if name == "states":
        g = md.gmm(z[:, :2], 2, seed=0)
        st = (uu > 0).astype(int)
        o["mixture_acc"] = round(float(max((g["labels"] == st).mean(), (g["labels"] != st).mean())), 4)
    if name in ("cont", "noise", "states"):
        r0, r1 = halves(clf, A, t, method, r["mask"], kw, o)
        if name == "cont":
            rep = md.half_reproducibility(r["basis"], r0["basis"], r1["basis"], r["box_a"])
            o["half_cc"] = rep["cc"]
        else:
            o["half_cc"] = md.compare_bases(r0["basis"], r1["basis"])["cc"]
    # the true covariance: the domain's map at 33 levels of u (cont / c5) or the two states
    if name in ("cont", "states"):
        levels = np.linspace(-1, 1, 33) if name == "cont" else np.array([-1.0, 1.0])
        wts = np.ones(len(levels)) if name == "cont" else np.array([(uu < 0).mean(), (uu > 0).mean()])
        maps = [tm._volume(tm.BASE + [(x + float(tm.MOVE[0]) * l, y + float(tm.MOVE[1]) * l,
                                       z_ + float(tm.MOVE[2]) * l, s, a) for x, y, z_, s, a in tm.DOMAIN])
                for l in levels]
        Et, st_, mu_n = truth_cov(maps, wts, r["mask"], r["apix"], kw["filter_res_a"], len(r["basis"]))
        o.update(against_truth(r, Et, st_))
        o["sd_rel_truth"] = [round(float(x) / mu_n, 4) for x in st_]
    out[f"{name}/{method}{_TAG[0]}"] = o
    print(name, method, json.dumps(o), flush=True)


def scene_mf(name, method, kw, a, out, cache={}):
    import manifold_eval as me
    key = (name, a.n, a.snr)
    if key not in cache:
        scene = me.SCENES[name]()
        clf, A, t, truth = me.simulate(a.n, a.snr, a.box, scene=scene)
        cache.clear()
        cache[key] = (scene, clf, A, t, truth)
    scene, clf, A, t, truth = cache[key]
    idx = torch.arange(a.n)
    r = run_solve(clf, idx, A, t, method, **kw)
    b, apix = r["b"], r["apix"]
    dev = clf.dev
    sph = ab.sphere_mask(b, clf.p.diameter_a / 2 / apix, 3.0, dev).cpu()
    W = (r["basis"] * r["sd"].to(r["basis"].device)[:, None, None, None]).cpu()
    mean = r["mean"].cpu()
    ev = me.evaluate(r["z"].numpy(), lambda z: mean + torch.einsum("k,kxyz->xyz", torch.as_tensor(z).float(), W),
                     truth, b, apix, sph, scene)
    ev.pop("maps", None)
    # the true covariance over the (state, level) groups that occur
    st, u = truth["state"], truth["u"]
    keys, cnt = np.unique(np.stack([st, np.round(u, 5)], 1), axis=0, return_counts=True)
    maps = [me.truth_map(scene, int(s_), float(u_), b) for s_, u_ in keys]
    Et, st_, mu_n = truth_cov(maps, cnt, r["mask"], apix, kw["filter_res_a"], len(r["basis"]))
    ev.update(against_truth(r, Et, st_))
    ev["sd_rel_truth"] = [round(float(x) / mu_n, 4) for x in st_]
    ev.update(seconds=r["wall"], peak_gb=r["peak_gb"], steps=len(r["history"]),
              sd_rel=[round(float(x), 4) for x in (r["sd"] / r["mean_norm"])])
    if a.halves:
        r0, r1 = halves(clf, A, t, method, r["mask"], kw, ev)
        ev["half_cc"] = md.half_reproducibility(r["basis"], r0["basis"], r1["basis"], r["box_a"])["cc"]
    out[f"{name}_n{a.n}_snr{a.snr}_K{kw['n_comp']}/{method}{_TAG[0]}"] = ev
    print(name, method, json.dumps(ev), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="cont,states,noise,c5")
    ap.add_argument("--methods", default="ppca,covariance")
    ap.add_argument("--modes", type=int, default=3)
    ap.add_argument("--filter", type=float, default=12.0)
    ap.add_argument("--iters", default="20,12", help="n_iter per method (ppca, covariance)")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--snr", type=float, default=0.1)
    ap.add_argument("--box", type=int, default=64)
    ap.add_argument("--halves", action="store_true", help="half-set |cc| for easy / hard too")
    ap.add_argument("--cov", default="", help="covariance-solver arguments as JSON, e.g. {\"weighted\": 0}")
    ap.add_argument("--tag", default="", help="suffix of the result keys")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    meths = a.methods.split(",")
    _TAG[0] = a.tag
    its = dict(zip(("ppca", "covariance"), [int(x) for x in a.iters.split(",")]))
    out = dict(settings=vars(a))
    for sc in a.scenes.split(","):
        for m in meths:
            extra = json.loads(a.cov) if a.cov and m == "covariance" else {}
            kw = dict(n_comp=a.modes, filter_res_a=a.filter, n_iter=its[m], **extra)
            if sc in ("easy", "hard"):
                scene_mf(sc, m, kw, a, out)
            else:
                scene_tm(sc, m, kw, out)
            if a.out:
                with open(a.out, "w") as f:
                    json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
