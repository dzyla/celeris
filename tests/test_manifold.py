# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Manifold3D (manifold.py) on a tiny simulated set with a known answer; runs on the CPU (CELERIS_DEVICE=cpu) in about a
minute, faster on a GPU.

Particle: blobs + a domain X that is present or absent (two states) + a domain Y that slides by u x 24 A in the
state with X (u ~ U(0.4, 1.4), at rest otherwise), at random poses with CTF and noise, given at the true poses. The
latent points must tell the states apart (held-out k-NN accuracy) and follow u; the decoder's maps at the states'
latent centres must show X; the model file round-trips (load_model / map_at, the explorer's volume); two half models
must agree on how the particles differ, and must not on particles without heterogeneity.

Measured on the CPU (1,500 particles, box 32, 16 A): state accuracy 1.00, k-NN R^2(u) ~0.9, half agreement ~0.7 with
heterogeneity and ~0.0 without.

    CELERIS_DEVICE=cpu pytest -q tests/test_manifold.py
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris import manifold as mf
from celeris.engine import Optics, ctf_2d, freqs, ft_resize

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, SNR = 32, 8.0, 1500, 1.0
_r = np.random.default_rng(7)
BASE = [tuple(_r.uniform(-6.5, 6.5, 3)) + (_r.uniform(1.0, 1.8), _r.uniform(0.6, 1.2)) for _ in range(10)]
DOM_X = [(-8.0, 1.5, 1.0, 1.5, 1.2), (-9.0, -1.5, -1.0, 1.3, 1.0)]
DOM_Y = [(8.5, 1.0, 0.0, 1.5, 1.2), (7.5, -2.0, 1.5, 1.3, 1.0)]


def _volume(blobs, b=BOX):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _truth(state, u):
    bl = BASE + [(x, y + 3.0 * u, z, s, a) for x, y, z, s, a in DOM_Y]
    return _volume(bl + DOM_X if state else bl)


def _simulate(state, u, seed=3):
    """Spectra of particles in the given states / u (each (state, u level) projected from its own map) and a
    stand-in for the 2D engine; the true poses."""
    dev, n = gpu.default(), len(state)
    g = torch.Generator().manual_seed(seed)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 8.0
    df = 10000 + 15000 * torch.rand(n, generator=g)
    ctf_p = torch.stack([df, df, torch.zeros(n), torch.zeros(n), torch.zeros(n), torch.ones(n)], 1)
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    data = torch.empty((n, BOX, BOX // 2 + 1), dtype=torch.complex64, device=dev)
    key = state * 100 + np.rint(u * 10).astype(int)
    for kv in np.unique(key):
        sel = torch.as_tensor(np.flatnonzero(key == kv))
        V = ab.Volume(BOX, dev)
        V.set_real(_truth(int(kv // 100), (kv % 100) / 10.0).to(dev))
        AA, tt = A[sel].to(dev), t[sel].to(dev)
        e_t = torch.exp(-2j * np.pi / box_a * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        data[sel.to(dev)] = V.project(AA) * ctf_2d(ctf_p[sel].to(dev), optics, fy, fx, box_a) * e_t
    img = torch.fft.irfft2(data, s=(BOX, BOX), norm="forward")
    img = img / img.std() + torch.randn(img.shape, generator=g).to(dev) / math.sqrt(SNR)
    data = torch.fft.rfft2(img, norm="forward")
    clf = SimpleNamespace(dev=torch.device(dev), box_a=box_a, optics=optics, ctf_p=ctf_p, bmax=BOX, N=n,
                          p=SimpleNamespace(diameter_a=200.0, image_mask_a=0))
    clf._fetch = lambda j, dv, b: ft_resize(data[j.to(dv)], b)
    clf._fetch_align = clf._fetch
    return clf, A, t


KW = dict(latent_dim=4, n_basis=6, filter_res_a=20.0, rounds=2, ppca_iter=6, epochs=20, hidden=64, layers=2,
          log=lambda *a: None)


def _knn(Z, y, k=15, regress=False):
    rng = np.random.default_rng(0)
    p = rng.permutation(len(y))
    a, b = p[: len(p) // 2], p[len(p) // 2:]
    sd = Z[a].std(0) + 1e-9
    d = ((Z[b][:, None] / sd - Z[a][None] / sd) ** 2).sum(-1)
    nn_ = np.argsort(d, 1)[:, :k]
    if regress:
        pred = y[a][nn_].mean(1)
        return 1 - ((pred - y[b]) ** 2).sum() / ((y[b] - y[b].mean()) ** 2).sum()
    return float((np.round(y[a][nn_].mean(1)) == y[b]).mean())


@pytest.fixture(scope="module")
def hetero():
    rng = np.random.default_rng(1)
    state = (rng.random(N) < 0.5).astype(int)
    u = np.where(state == 1, np.round(rng.uniform(0.4, 1.4, N), 1), 0.0)
    clf, A, t = _simulate(state, u)
    res = mf.solve(clf, torch.arange(N), A, t, seed=0, **KW)
    return clf, A, t, state, u, res


def test_states_and_motion(hetero, tmp_path):
    clf, A, t, state, u, res = hetero
    Z = res["m"].cpu().numpy()
    acc = _knn(Z, state)
    s1 = state == 1
    r2 = _knn(Z[s1], u[s1], regress=True)
    print(f"state accuracy {acc:.3f}, motion R^2 {r2:.3f}")
    assert acc > 0.9, acc
    assert r2 > 0.5, r2
    # the decoder's maps at the two states' latent centres differ where X is
    maps, dec = res["maps"], res["decoder"]
    v0 = mf.volume_at(maps, dec, Z[state == 0].mean(0)).cpu()
    v1 = mf.volume_at(maps, dec, Z[state == 1].mean(0)).cpu()
    b = res["b"]
    dx = (_truth(1, 0.9) - _truth(0, 0.0)) if b == BOX else None
    d_est = (v1 - v0).reshape(-1)
    d_tru = dx.reshape(-1)
    cc = float(torch.dot(d_est - d_est.mean(), d_tru - d_tru.mean()) / ((d_est - d_est.mean()).norm() * (d_tru - d_tru.mean()).norm()))
    print(f"state difference map cc with the truth {cc:.3f}")
    assert cc > 0.6, cc
    # the model file: the explorer's map at a latent point
    path = str(tmp_path / "model.pt")
    mf.save_model(path, res, b_out=48)
    m = mf.load_model(path)
    v = mf.map_at(m, Z[0])
    assert v.shape == (48, 48, 48)
    v_box = mf.map_at(m, Z[0], b_out=b)
    ref = mf.volume_at(maps, dec, Z[0]).cpu().numpy()
    assert np.abs(v_box - ref).max() < 2e-3 * np.abs(ref).max() + 1e-6       # float16 maps in the file


def _half_agreement(clf, A, t, mask, n):
    hs = [mf.solve(clf, torch.arange(k, n, 2), A[k::2], t[k::2], mask=mask, seed=k + 1, **KW) for k in (0, 1)]
    idx = torch.arange(n)
    e = [mf.embed(hs[k], clf, idx, A, t, epochs=10, log=lambda *a: None) for k in (0, 1)]
    return mf.half_agreement(hs[0]["maps"], hs[0]["decoder"], e[0]["m"], hs[1]["maps"], hs[1]["decoder"], e[1]["m"],
                             mask)["agreement"]


def test_half_models_agree_only_on_real_heterogeneity(hetero):
    clf, A, t, state, u, res = hetero
    ag = _half_agreement(clf, A, t, res["mask"], N)
    clf0, A0, t0 = _simulate(np.ones(N, int), np.full(N, 0.9), seed=5)
    ag0 = _half_agreement(clf0, A0, t0, res["mask"], N)
    print(f"half-model agreement: heterogeneous {ag:.3f}, homogeneous {ag0:.3f}")
    assert ag > 0.4, ag
    assert abs(ag0) < 0.25, ag0


# ---------------------------------------------------------------------------------------------- retired deform model
def test_deform_model_is_refused():
    """model "deform" (flex.py's neural displacement field) was retired 2026-11: refused with the way out named, its
    setting dropped from old parameters."""
    with pytest.raises(ValueError, match="elastic"):
        mf.check_model("deform")
    mf.check_model("basis")
    mf.check_model("elastic")
    assert "deform_epochs" not in mf.Manifold3DSettings.renamed(dict(model="basis", deform_epochs=15))
