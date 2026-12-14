# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The elastic deformation model (elastic.py, Manifold3D model "elastic") on a tiny simulated hinge; runs on the CPU
(CELERIS_DEVICE=cpu) in about a minute.

Pieces: a pull warp and its inverse undo each other; registration recovers a known smooth displacement; the model
exported as a flex deform decoder (the explorer's / StatePathway's reader) makes the same maps; end to end, an arm
turning +-30 deg about a hinge on a body (1,500 particles, box 32 at 8 A, true poses, SNR 1): the amplitudes follow
the angle (held-out k-NN R^2) and the motion-compensated map holds the arm closer to the truth than the plain
reconstruction of the same particles.

Measured on the CPU: R^2 0.98, arm cc vs the truth 0.992 (compensated) vs 0.934 (plain).

    CELERIS_DEVICE=cpu pytest -q tests/test_elastic.py
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import elastic as el
from celeris import gpu
from celeris.engine import Optics, ctf_2d, freqs, ft_resize

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, SNR = 32, 8.0, 1500, 1.0
_r = np.random.default_rng(5)
BODY = [(float(_r.uniform(-8, 2)), float(_r.uniform(-5, 5)), float(_r.uniform(-5, 5)), 1.3, 1.0) for _ in range(12)]
ARM = [(4.0 + 1.6 * k, float(_r.uniform(-1, 1)), float(_r.uniform(-1, 1)), 1.2, 1.0) for k in range(6)]
HINGE = (3.0, 0.0)


def _volume(blobs, b=BOX):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _arm(u):
    c, s = math.cos(math.radians(30 * u)), math.sin(math.radians(30 * u))
    return [(HINGE[0] + c * (x - HINGE[0]) - s * (y - HINGE[1]), HINGE[1] + s * (x - HINGE[0]) + c * (y - HINGE[1]), z, sg, a)
            for x, y, z, sg, a in ARM]


def _truth(u):
    return _volume(BODY + _arm(u))


def _simulate(u, seed=3):
    dev, n = gpu.default(), len(u)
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
    lev = np.rint((u + 1) * 8).astype(int)                     # 17 levels of the angle
    for kv in np.unique(lev):
        sel = torch.as_tensor(np.flatnonzero(lev == kv))
        V = ab.Volume(BOX, dev)
        V.set_real(_truth(kv / 8 - 1).to(dev))
        AA, tt = A[sel].to(dev), t[sel].to(dev)
        e_t = torch.exp(-2j * np.pi / box_a * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        data[sel.to(dev)] = V.project(AA) * ctf_2d(ctf_p[sel].to(dev), optics, fy, fx, box_a) * e_t
    img = torch.fft.irfft2(data, s=(BOX, BOX), norm="forward")
    img = img / img.std() + torch.randn(img.shape, generator=g).to(dev) / math.sqrt(SNR)
    data = torch.fft.rfft2(img, norm="forward")
    clf = SimpleNamespace(dev=torch.device(dev), box_a=box_a, optics=optics, ctf_p=ctf_p, bmax=BOX, N=n,
                          p=SimpleNamespace(diameter_a=230.0, image_mask_a=0))
    clf._fetch = lambda j, dv, b: ft_resize(data[j.to(dv)], b)
    clf.data = data
    clf._fetch_align = clf._fetch
    return clf, A, t, (lev / 8 - 1).astype(np.float32)


def _cc(a, b, m):
    a, b = a * m, b * m
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def _smooth_field(seed=0, amp=20.0, n=6):
    g = torch.Generator().manual_seed(seed)
    c = torch.randn((1, 3, n, n, n), generator=g)
    c = torch.nn.functional.avg_pool3d(torch.nn.functional.pad(c, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, 1)
    return c / c.abs().max() * amp                         # A (control displacements)


def test_warp_and_inverse_undo_each_other():
    T = _truth(0.0)
    c = _smooth_field()
    u = el.field(c, BOX, APIX)[0]
    W = el.warp(T, u)
    back = el.back_warp(W, c[0], APIX)
    m = ab.sphere_mask(BOX, 11, 2, "cpu")
    assert _cc(back, T, m) > 0.995
    assert _cc(W, T, m) < 0.97                             # the field moved something


def test_register_recovers_a_known_field():
    T = _truth(0.0)
    c_true = _smooth_field(seed=1, amp=10.0)
    W = el.warp(T, el.field(c_true, BOX, APIX)[0])[None]
    mk = (el.lowpass(T, APIX, 16.0) > 0.05 * float(T.max())).float()
    c, st = el.register(W, T, mk, APIX, torch.zeros_like(c_true), levels=[32.0, 20.0, 16.0], strain=1.0)
    u_t = el.field(c_true, BOX, 1.0)[0]
    u_f = el.field(c, BOX, 1.0)[0]
    w = mk.reshape(-1)
    err = torch.sqrt(((u_f - u_t).pow(2).sum(-1).reshape(-1) * w).sum() / w.sum())
    rms = torch.sqrt((u_t.pow(2).sum(-1).reshape(-1) * w).sum() / w.sum())
    assert float(err) < 0.35 * float(rms), (float(err), float(rms))


def test_hinge_amplitudes_and_compensated_map(tmp_path):
    rng = np.random.default_rng(0)
    u = rng.uniform(-1, 1, N)
    clf, A, t, u = _simulate(u)
    n = len(u)
    half = np.arange(n) % 2
    r = el.solve(clf, torch.arange(n), A, t, n_modes=2, filter_res_a=20.0, n_bins=8, rounds=2, n_ctrl=6, half=half,
                 box=BOX, log=lambda *a: None)
    Z = r["z"].numpy()
    # held-out k-NN R^2 of the angle from the amplitudes
    p = rng.permutation(n)
    a_, b_ = p[: n // 2], p[n // 2:]
    sd = Z[a_].std(0) + 1e-9
    d = ((Z[b_][:, None, :] - Z[a_][None, :, :]) / sd).__pow__(2).sum(-1)
    pred = u[a_][np.argsort(d, 1)[:, :15]].mean(1)
    r2 = 1 - ((pred - u[b_]) ** 2).sum() / ((u[b_] - u[b_].mean()) ** 2).sum()
    assert r2 > 0.7, r2
    # the export reads the same maps as the model (flex.map_at = the explorer's decode)
    from celeris import flex as fx
    ex = el.to_flex(r["T"], r["D"], r["apix"], r["box_a"])
    z0 = Z[:3].mean(0)
    v1 = fx.map_at(ex, z0)
    v2 = el.map_at(r["T"].cpu(), r["D"].cpu(), z0, r["apix"], over=1)
    assert float((v1 - v2).abs().max()) < 1e-4 * float(v2.abs().max())
    # ... and through Manifold3D's model file (the explorer's / StatePathway's reader)
    from celeris import manifold as mf
    ex["band_a"] = (BOX * APIX, 20.0)
    mf.save_model(str(tmp_path / "model.pt"), ex)
    v3 = mf.map_at(mf.load_model(str(tmp_path / "model.pt")), z0)
    assert float(np.abs(v3 - v1.numpy()).max()) < 2e-3 * float(v2.abs().max())
    hm = el.half_models(clf, torch.arange(n), A, t, half, n_modes=2, filter_res_a=20.0, n_bins=8, rounds=2, n_ctrl=6,
                        box=BOX, log=lambda *a: None)
    cm = el.compensated_map(clf, torch.arange(n), A, t, hm, half, BOX, n_bins=8, iters=2, log=lambda *a: None)
    comp = 0.5 * (cm["h1"] + cm["h2"])
    plain = 0.5 * (cm["consensus"][0] + cm["consensus"][1])
    arm_m = (el.lowpass(_volume(_arm(0.0)), APIX, 16.0) > 0.1).float()
    best = max(_cc(comp.cpu(), _truth(v), arm_m) for v in np.linspace(-0.3, 0.3, 7))
    plain_cc = _cc(plain.cpu(), _truth(0.0), arm_m)
    assert best > plain_cc + 0.03, (best, plain_cc)


def test_one_half_does_not_reach_the_other():
    """Gold standard: change half 2's images only, above the model's band (shells beyond 1.2 x its filter frequency),
    refit everything (both half models, the compensated maps): half 1's map must not change - each half's model,
    fields, bins, pseudo-atoms, templates and noise level come from its own images. A shared full-set model with
    per-half registration moved half 1 by 1.2 % of its peak under this test (half 2: 9.7 %)."""
    nt = torch.get_num_threads()
    torch.set_num_threads(1)             # one summation order for both runs (threaded sums and L-BFGS's line search
    try:                                 # moved half 1 by ~1e-4 when other threads were busy)
        _one_half()
    finally:
        torch.set_num_threads(nt)


def _run(clf, A, t, half):
    n = len(half)
    hm = el.half_models(clf, torch.arange(n), A, t, half, n_modes=2, filter_res_a=24.0, n_bins=8, rounds=1, n_ctrl=6,
                        box=BOX, log=lambda *a: None)
    return el.compensated_map(clf, torch.arange(n), A, t, hm, half, BOX, n_bins=6, iters=2, log=lambda *a: None)


def _one_half():
    rng = np.random.default_rng(1)
    u = rng.uniform(-1, 1, 1000)
    clf, A, t, u = _simulate(u, seed=5)
    n = len(u)
    half = np.arange(n) % 2
    a = _run(clf, A, t, half)
    # half 2's Fourier coefficients beyond the model band (1.1 x 256 / 24 = 11.7 cycles / box; the maps go to 15)
    # given added noise
    fy, fx = freqs(BOX, clf.data.device)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    hi = kr > 1.2 * BOX * APIX / 24.0
    g = torch.Generator().manual_seed(9)
    d2 = clf.data.clone()
    sel = torch.as_tensor(np.flatnonzero(half == 1)).to(d2.device)
    noise = torch.randn(d2[sel].shape, generator=g, dtype=d2.dtype).to(d2.device) * d2[sel].abs().mean()
    d2[sel] = torch.where(hi, d2[sel] + 2 * noise, d2[sel])
    clf2 = SimpleNamespace(**{k: v for k, v in vars(clf).items() if k not in ("_fetch", "_fetch_align", "data")})
    clf2._fetch = lambda j, dv, b: ft_resize(d2[j.to(dv)], b)
    clf2._fetch_align = clf2._fetch
    b2 = _run(clf2, A, t, half)
    dh2 = float((b2["h2"] - a["h2"]).abs().max()) / float(a["h2"].abs().max())
    dh1 = float((b2["h1"] - a["h1"]).abs().max()) / float(a["h1"].abs().max())
    assert dh2 > 1e-2, dh2                                   # half 2 did change
    if a["h1"].is_cuda:
        # a GPU's atomic sums differ run to run, and refitting both half models from scratch amplifies that (identical
        # inputs: ~2e-2 of the peak on an RTX PRO 4000), so here only: within an identical rerun's change. The exact
        # test is the CPU one (single-threaded: bit-identical; CI runs it)
        a2 = _run(clf, A, t, half)
        rerun = float((a2["h1"] - a["h1"]).abs().max()) / float(a["h1"].abs().max())
        assert dh1 < max(3 * rerun, 1e-5), (dh1, rerun, dh2)
    else:
        assert dh1 < 1e-5, (dh1, dh2)                        # half 1 did not


def test_fits_do_not_share_classifier_state():
    """modes.solve raises clf.envelope_a from the mean it measures: a half fit after a fit of both halves must give
    the same model as the half fit alone, and clf must be left as it was."""
    nt = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(2)
        u = rng.uniform(-1, 1, 800)
        clf, A, t, u = _simulate(u, seed=6)
        clf.p.diameter_a = 120.0            # smaller than the particle: the fits measure a larger envelope
        n = len(u)
        sel = torch.as_tensor(np.flatnonzero(np.arange(n) % 2 == 1))
        kw = dict(n_modes=2, filter_res_a=20.0, n_bins=6, rounds=1, n_ctrl=6, box=BOX, log=lambda *a: None)
        alone = el.solve(clf, sel, A[sel], t[sel], **kw)
        assert not hasattr(clf, "envelope_a")
        el.solve(clf, torch.arange(n), A, t, **kw)
        assert not hasattr(clf, "envelope_a")
        after = el.solve(clf, sel, A[sel], t[sel], **kw)
        if alone["T"].is_cuda:
            # a GPU's atomic sums differ run to run: the fit after the full fit must differ from the fit alone no more
            # than an identical rerun of the fit alone does (the exact check is the CPU one)
            again = el.solve(clf, sel, A[sel], t[sel], **kw)

            def dz(a, b):
                return float((a["z"] - b["z"]).abs().max()) / float(a["z"].abs().max())
            assert dz(alone, after) <= max(3 * dz(alone, again), 1e-5), (dz(alone, after), dz(alone, again))
        else:
            assert torch.equal(alone["z"], after["z"]) and torch.equal(alone["T"].cpu(), after["T"].cpu())
        clf.envelope_a = 150.0
        el.solve(clf, sel, A[sel], t[sel], **kw)
        assert clf.envelope_a == 150.0
    finally:
        torch.set_num_threads(nt)


def test_elastic_half_fits_mask_only_a_user_mask():
    from celeris.manifold import half_fit_mask
    m = torch.ones(4, 4, 4)
    assert half_fit_mask("elastic", False, m) is None        # the refinement's mask (both halves): not for elastic
    assert half_fit_mask("elastic", True, m) is m            # the user's mask: kept
    assert half_fit_mask("basis", False, m) is m and half_fit_mask("deform", False, m) is m


def test_statepathway_reads_elastic_coordinates():
    """Manifold3D elastic's table (z_k, z_sd from as_result: units of the prior sd) through StatePathway's coordinate
    reader: no posterior variance clipped at 1, coordinates of order 1 that still follow the motion."""
    from types import SimpleNamespace as NS
    from celeris import statepath as sp
    rng = np.random.default_rng(3)
    u = rng.uniform(-1, 1, 800)
    clf, A, t, u = _simulate(u, seed=7)
    n = len(u)
    r = el.solve(clf, torch.arange(n), A, t, n_modes=2, filter_res_a=20.0, n_bins=6, rounds=2, n_ctrl=6, box=BOX,
                 log=lambda *a: None)
    res = el.as_result(r)
    Z = res["m"].numpy()
    zsd = np.exp(res["logs"].numpy()).mean(1)
    assert (zsd < 0.9).all() and 0.3 < float((Z ** 2).mean()) < 3.0
    table = dict(uid=np.arange(n), half=np.arange(n) % 2, z_sd=zsd.astype(np.float32),
                 **{f"z_{k + 1}": Z[:, k].astype(np.float32) for k in range(Z.shape[1])})
    lj = NS(type="Manifold3D", name="009_manifold3d_test")
    prj = NS(summary_of=lambda j: dict(latent_dim=Z.shape[1], agreement=None, filter_res_a=20.0),
             table=lambda j, name: NS(read=lambda: table))
    C = sp.coordinates(prj, lj, sp.StatePathwaySettings(), log=lambda *a: None)
    zc = C["z"]
    assert np.isfinite(zc).all() and np.abs(zc).max() < 20, np.abs(zc).max()
    r_ = abs(np.corrcoef(zc[:, 0], u)[0, 1])
    assert r_ > 0.7, r_
