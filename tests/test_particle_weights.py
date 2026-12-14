# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-particle weights (pweights.py; Refine3D / Reconstruct particle_weights) on simulated particles: a known map,
known poses, CTF, shifts and white noise; a share of the particles carries an extra B-factor (their high-resolution
signal fades early: pose error, motion, thick ice). The fit must rank those particles, the weighted reconstruction must
be closer to the truth than the unweighted one, and with every particle alike the weights must stay ~1 and the map the
same. Needs a GPU or CELERIS_DEVICE=cpu, ~1-2 min.

    pytest -q tests/test_particle_weights.py
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris import pweights as pw
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs, ft_resize
from celeris.reconstruct import backproject, solve_halves

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N = 64, 1.5, 4000
B_BAD = 250.0                   # the extra B-factor of the poor particles (A^2)
BAD = 0.3                       # their share
NOISE = 6.0
DEFOCUS = (10000.0, 14000.0, 18000.0, 22000.0)


def _object(b, radius, seed=3):
    g = torch.Generator().manual_seed(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.randn(b, b, b, generator=g) * (torch.sqrt(x * x + y * y + z * z) < radius).float()
    # a smooth fall-off like a real map's (B 40 A^2 on the voxels)
    k = torch.fft.fftfreq(b) / APIX
    q = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    return torch.fft.ifftn(torch.fft.fftn(v) * torch.exp(-40.0 * q / 4)).real


def _simulate(extra_b: np.ndarray, seed=5):
    dev = gpu.default()
    g = torch.Generator().manual_seed(seed)
    truth = _object(BOX, 20)
    V = ab.Volume(BOX, dev)
    V.set_real(truth.to(dev))
    n = len(extra_b)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi).float()
    t = (torch.rand(n, 2, generator=g) - 0.5) * 4.0
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[torch.arange(n) % len(DEFOCUS)]
    ctf_p[:, 5] = 1
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    q = (fy[:, None] ** 2 + fx[None, :] ** 2) / box_a ** 2
    op = Optics(300.0, 2.7, 0.1)
    eb = torch.as_tensor(extra_b, dtype=torch.float32)
    xs = []
    for i in range(0, n, 256):
        i2 = min(n, i + 256)
        c = ctf_2d(ctf_p[i:i2].to(dev), op, fy, fx, box_a)
        e = torch.exp(-1j * TWO_PI / box_a * (fx[None, None, :] * t[i:i2, 0, None, None].to(dev)
                                               + fy[None, :, None] * t[i:i2, 1, None, None].to(dev)))
        env = torch.exp(-eb[i:i2, None, None].to(dev) * q / 4)
        xs.append(torch.fft.irfft2(V.project(A[i:i2].to(dev)) * c * e * env, s=(BOX, BOX), norm="forward").cpu())
    x = torch.cat(xs)
    x = x / float(x[torch.as_tensor(extra_b == 0)].std())
    x = x + NOISE * torch.randn(x.shape, generator=g)
    X = torch.fft.rfft2(x, norm="forward")
    half = (torch.randperm(n, generator=g) % 2)
    fetch = lambda idx, d, b, kmax=None: ft_resize(X[torch.as_tensor(idx).long()], b).to(d)   # noqa: E731
    clf = SimpleNamespace(dev=dev, devs=[dev], box_a=box_a, bmax=BOX, N=n, ctf_p=ctf_p, optics=op, radius_a=30.0,
                          p=SimpleNamespace(diameter_a=60.0, image_mask_a=0.0), _fetch=fetch, _fetch_align=fetch)
    return SimpleNamespace(clf=clf, A=A, t=t, half=half, truth=truth, idx=torch.arange(n))


def _map(d, rows):
    vols = backproject(d.clf, d.idx, d.A, d.t, d.half, "C1", BOX, pad=2, ctf_p=rows)
    solve_halves(vols)
    return 0.5 * (vols[0].real() + vols[1].real())


def _fsc_truth(m, truth, lo_a=6.0, hi_a=3.2):
    dev = m.device
    s = ab.sphere_mask(BOX, 24, 3, dev)
    f = ab.fsc_maps(m * s, truth.to(dev) * s).cpu().numpy()
    k = np.arange(len(f))
    sel = (k >= BOX * APIX / lo_a) & (k <= BOX * APIX / hi_a)
    return float(f[sel].mean())


@pytest.fixture(scope="module")
def mixed():
    rng = np.random.default_rng(1)
    eb = np.where(rng.random(N) < BAD, B_BAD, 0.0).astype(np.float32)
    d = _simulate(eb)
    w = pw.fit(d.clf, d.idx, d.A, d.t, d.half, "C1", res_a=3.0, diameter_a=60.0, log=lambda *a, **k: None)
    return d, eb, w


def test_weights_rank_the_poor_particles(mixed):
    d, eb, w = mixed
    assert w is not None
    b = w["b"]
    bad = eb > 0
    # the area under the ROC curve of b for poor vs good particles
    order = np.argsort(b)
    r = np.empty(len(b))
    r[order] = np.arange(len(b))
    auc = (r[bad].mean() - (bad.sum() - 1) / 2) / (~bad).sum()
    print(f"\nmixed: AUC {auc:.3f}, B good median {np.median(b[~bad]):+.0f}, poor {np.median(b[bad]):+.0f}, "
          f"tau {w['tau']}, own sd {w['sd_median']}, shrink {w['shrink']:.2f}")
    assert auc > 0.85
    assert np.median(b[bad]) - np.median(b[~bad]) > 80
    assert w["tau"] > 40


def test_weighted_map_is_closer_to_the_truth(mixed):
    d, eb, w = mixed
    rows = d.clf.ctf_p.clone()
    plain = _fsc_truth(_map(d, rows), d.truth)
    rows[:, 4] += torch.as_tensor(w["b"])
    weighted = _fsc_truth(_map(d, rows), d.truth)
    rows = d.clf.ctf_p.clone()
    rows[:, 4] += torch.as_tensor(eb)                 # the true B: the best these weights can do
    oracle = _fsc_truth(_map(d, rows), d.truth)
    print(f"\nFSC to the truth 6 - 3.2 A: unweighted {plain:.4f}, weighted {weighted:.4f}, true B {oracle:.4f}")
    assert weighted > plain + 0.01
    assert weighted > plain + 0.5 * (oracle - plain)


def test_uniform_particles_keep_weight_one():
    d = _simulate(np.zeros(N, np.float32), seed=11)
    w = pw.fit(d.clf, d.idx, d.A, d.t, d.half, "C1", res_a=3.0, diameter_a=60.0, log=lambda *a, **k: None)
    b = w["b"]
    print(f"\nuniform: B 5 / 50 / 95 % {np.percentile(b, [5, 50, 95]).round(1)}, tau {w['tau']}, weights at the band edge "
          f"{w['w_quantiles']}")
    assert np.percentile(np.abs(b), 95) < 15
    assert w["w_quantiles"][0] > 0.9 and w["w_quantiles"][2] < 1.1
    rows = d.clf.ctf_p.clone()
    plain = _map(d, rows)
    rows[:, 4] += torch.as_tensor(b)
    weighted = _map(d, rows)
    a, c = _fsc_truth(plain, d.truth), _fsc_truth(weighted, d.truth)
    assert abs(a - c) < 0.003
    assert float(torch.corrcoef(torch.stack([plain.flatten(), weighted.flatten()]))[0, 1]) > 0.999


def test_shrink_without_information_keeps_the_mean():
    """Rows with no B information (signal at the lowest shell only) among informative rows (half at B 0, half at B
    200): every uninformative row gets the same value, the population's mean, while the informative ones separate."""
    g = torch.Generator().manual_seed(2)
    S = 20
    q = (torch.arange(1, S + 1, dtype=torch.float32) / 40.0) ** 2
    n_i, n_u = 400, 200
    bt = torch.where(torch.arange(n_i) % 2 == 0, 0.0, 200.0)
    e = torch.exp(-bt[:, None] * q[None, :] / 4)
    W = torch.full((n_i + n_u, S), 400.0)
    X = torch.zeros(n_i + n_u, S)
    X[:n_i] = 400.0 * e + 20.0 * torch.randn(n_i, S, generator=g)
    W[n_i:, 1:] = 1e-6                                 # the uninformative rows: one shell, no fall-off to measure
    X[n_i:, 0] = 400.0
    w = pw.shrink(X, W, q, block=128)                  # (blocks smaller than the set: the posterior pass in parts)
    b = w["b"]
    assert np.median(b[:n_i][1::2]) - np.median(b[:n_i][0::2]) > 150
    bu = b[n_i:]
    assert bu.std() < 1.0
    pr = w["prior"]
    mean_prior = float(np.dot(pr["b"], pr["p"]) / np.sum(pr["p"]))
    assert abs(float(bu.mean()) - (mean_prior - w["mu"])) < 10.0, (bu.mean(), mean_prior, w["mu"])


def test_per_image_mean():
    assert pw.per_image([3, 1, 3, 2], [10.0, 0.0, 30.0, 5.0]).tolist() == [20.0, 0.0, 20.0, 5.0]


def test_refinement_with_weights(mixed):
    """refine_particles(particle_weights=True) from the true poses: the weights rank the poor particles, the map is
    closer to the truth than the same refinement without them, and the CTF table is given back unchanged."""
    d, eb, _ = mixed
    ctf0 = d.clf.ctf_p.clone()
    V0 = ab.Volume(BOX, d.clf.dev)
    V0.set_real(d.truth.to(d.clf.dev))
    out = {}
    for on in (False, True):
        maps, *_ = ab.refine_particles(d.clf, d.idx, d.A.clone(), d.t.clone(), [V0], n_iter=2, half=d.half,
                                       res_start=6.0, step_start=1.5, step_min=1.5, rescue_frac=0.0,
                                       particle_weights=on, particle_weights_from_a=20.0, log=lambda *a, **k: None)
        out[on] = _fsc_truth(maps[0], d.truth)
        assert torch.equal(d.clf.ctf_p, ctf0)
    pw_ = ab.refine_particles.last_pweights
    b = pw_["b"]
    bad = eb > 0
    print(f"\nrefinement: FSC to the truth 6 - 3.2 A {out[False]:.4f} -> {out[True]:.4f}; B good / poor median "
          f"{np.median(b[~bad]):+.0f} / {np.median(b[bad]):+.0f}; fits {len(pw_['history'])}")
    assert len(pw_["history"]) >= 1
    assert np.median(b[bad]) - np.median(b[~bad]) > 80
    assert out[True] > out[False] + 0.005


def test_halves_are_fitted_apart(mixed):
    """A half set's B values come from its own images only: half 1's images replaced by noise leave half 0's B as
    they were (same mask, same band)."""
    d, eb, w = mixed
    h0 = d.half == 0
    X0 = d.clf._fetch(d.idx, d.clf.dev, BOX).cpu()
    X1 = X0.clone()
    g = torch.Generator().manual_seed(9)
    X1[~h0] = torch.fft.rfft2(NOISE * torch.randn(int((~h0).sum()), BOX, BOX, generator=g), norm="forward")
    fetch = lambda idx, dv, b_, kmax=None: ft_resize(X1[torch.as_tensor(idx).long()], b_).to(dv)   # noqa: E731
    clf2 = SimpleNamespace(**dict(vars(d.clf), _fetch=fetch, _fetch_align=fetch))
    w2 = pw.fit(clf2, d.idx, d.A, d.t, d.half, "C1", res_a=3.0, diameter_a=60.0, log=lambda *a, **k: None)
    assert np.allclose(w2["b"][h0.numpy()], w["b"][h0.numpy()], atol=1e-3)
    assert not np.allclose(w2["b"][~h0.numpy()], w["b"][~h0.numpy()], atol=1.0)


def _small(n=60):
    rng = np.random.default_rng(4)
    return _simulate(np.where(rng.random(n) < BAD, B_BAD, 0.0).astype(np.float32), seed=21)


def test_refinement_without_a_fit_goes_on():
    """60 particles: every quarter is under MIN_QUARTER, no fit succeeds - the refinement ends normally, without
    weights, and the CTF table is as given."""
    d = _small()
    ctf0 = d.clf.ctf_p.clone()
    V0 = ab.Volume(BOX, d.clf.dev)
    V0.set_real(d.truth.to(d.clf.dev))
    ab.refine_particles(d.clf, d.idx, d.A.clone(), d.t.clone(), [V0], n_iter=2, half=d.half, res_start=6.0,
                        step_start=3.0, step_min=3.0, rescue_frac=0.0, particle_weights=True,
                        particle_weights_from_a=20.0, log=lambda *a, **k: None)
    lp = ab.refine_particles.last_pweights
    assert lp["applied"] is False and "never applied" in lp["reason"] and "b" not in lp
    assert torch.equal(d.clf.ctf_p, ctf0)


def test_an_error_leaves_the_ctf_table_as_given(mixed, monkeypatch):
    """An exception after a fit has put B values into clf.ctf_p: the table is given back as it was."""
    d, eb, _ = mixed
    ctf0 = d.clf.ctf_p.clone()
    real = pw.fit
    calls = []

    def fit_then_fail(*a, **k):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("a failure after the first fit")
        return real(*a, **k)

    monkeypatch.setattr(pw, "fit", fit_then_fail)
    V0 = ab.Volume(BOX, d.clf.dev)
    V0.set_real(d.truth.to(d.clf.dev))
    with pytest.raises(RuntimeError, match="after the first fit"):
        ab.refine_particles(d.clf, d.idx, d.A.clone(), d.t.clone(), [V0], n_iter=3, half=d.half, res_start=6.0,
                            step_start=1.5, step_min=1.5, rescue_frac=0.0, particle_weights=True,
                            particle_weights_from_a=20.0, log=lambda *a, **k: None)
    assert len(calls) == 2
    assert torch.equal(d.clf.ctf_p, ctf0)


def test_out_of_memory_is_no_fit(mixed, monkeypatch):
    """An out-of-memory error inside the fit: logged, None returned (the refinement keeps its pad and goes on)."""
    d, eb, _ = mixed

    def oom(*a, **k):
        raise gpu.OutOfMemoryError("CUDA out of memory (simulated)")

    monkeypatch.setattr(pw, "_fit", oom)
    said = []
    assert pw.fit(d.clf, d.idx, d.A, d.t, d.half, "C1", res_a=3.0, log=lambda m: said.append(m)) is None
    assert any("out of GPU memory" in m for m in said)


def test_cap_holds_at_nyquist(mixed, monkeypatch):
    """The up-weighting cap holds at every frequency the insertions reach: with a cap of 1.02 (low enough to cap the
    better half of these particles), the CTF of every particle with its B (as the final reconstruction inserts it, to
    the working box's Nyquist) is at most 1.02 times the CTF without it at Nyquist, although the fit's band ends at
    3 A."""
    from celeris.engine import has_bfactor
    d, eb, _ = mixed
    monkeypatch.setattr(pw, "W_CAP", 1.02)
    w = pw.fit(d.clf, d.idx, d.A, d.t, d.half, "C1", res_a=3.0, diameter_a=60.0, log=lambda *a, **k: None)
    assert w["capped"] > 0 and w["band_a"][1] > 2.05 * APIX           # (the band ends before Nyquist)
    rows = d.clf.ctf_p.clone()
    rows[:, 4] += torch.as_tensor(pw.per_image(d.idx.numpy(), w["b"]))
    dev = d.clf.dev
    fy, fx = freqs(BOX, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    ny = (kr > BOX / 2 - 1) & (kr <= BOX / 2)                       # the shell at Nyquist
    c0 = ctf_2d(d.clf.ctf_p.to(dev), d.clf.optics, fy, fx, BOX * APIX, bfactor=has_bfactor(d.clf.ctf_p))[:, ny]
    c1 = ctf_2d(rows.to(dev), d.clf.optics, fy, fx, BOX * APIX, bfactor=True)[:, ny]
    ok = c0.abs() > 1e-3
    ratio = (c1.abs()[ok] / c0.abs()[ok]).max()
    assert float(ratio) <= 1.02 * (1 + 1e-4), float(ratio)
    assert w["w_max_nyquist"] <= 1.02 + 1e-3


def test_settings_versions_and_refusal_in_the_summary():
    """Jobs made before the 4 A default keep 8 A; a refinement that turned the weights off says why in its summary."""
    from celeris import jobs, refinecore as rc
    from celeris.subtract import LocalRefineSettings
    for cls, before in ((jobs.Refine3DSettings, 6), (jobs.HeteroRefineSettings, 4), (LocalRefineSettings, 4)):
        assert cls().particle_weights_from_a == 4.0
        assert cls.migrate({"particle_weights": True}, before)["particle_weights_from_a"] == 8.0
        assert cls.migrate({"particle_weights": True, "particle_weights_from_a": 6.0},
                           before)["particle_weights_from_a"] == 6.0
        assert "particle_weights_from_a" not in cls.migrate({}, before)      # (weights off: the setting is not used)
        assert "particle_weights_from_a" not in cls.migrate({}, cls.VERSION)
    out = SimpleNamespace(search_limits=None, soft_final=None, memory_fallback=[], step_min=None, fsc_guard=None,
                          pweights=dict(applied=False, reason="not with helical refinement"))
    summ = rc.close_summary(dict(resolution_a=8.0), out, 1.5)
    assert summ["particle_weights"] == dict(applied=False, reason="not with helical refinement")
    cols = rc.pose_columns(None, SimpleNamespace(particle_weights=True), torch.eye(3).repeat(2, 1, 1),
                           torch.zeros(2, 2), SimpleNamespace(score=np.zeros(2, np.float32), half=np.zeros(2, np.uint8),
                                                              used=np.ones(2, bool), scale=None, pweights=out.pweights),
                           {}, SimpleNamespace(parts={}), 96.0)
    assert "weight_b" not in cols
