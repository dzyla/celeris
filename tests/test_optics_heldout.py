# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine's held-out test of fitted optics (optics.heldout_gain, CtfRefine optics_apply "heldout"), on simulated
particles: a real beam tilt is fitted on one half set and raises the other half set's fit (applied); on particles
without aberrations the fit is noise and does not (not applied). CPU: CELERIS_DEVICE=cpu, ~1 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_optics_heldout.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris import optics as op
from celeris.ctfrefine import CtfRefineSettings, _apply_rule, _rule_text
from celeris.engine import Optics

B, APIX, N = 48, 1.2, 2400
OPTICS = Optics(300, 2.7, 0.1)
STAGES = ("odd", "mag", "odd")                  # CtfRefine's default stages (fit_even off)
NOISE = 2.5                                     # noise rms / signal rms per pixel of the band


def _atoms(n=300, seed=3):
    g = np.random.default_rng(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (4 * n, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:n] * 15
    for cx, cy, cz in pts:
        v += torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * 0.8 ** 2))
    return v


@pytest.fixture(scope="module")
def setup():
    dev = gpu.default()
    g = torch.Generator().manual_seed(1)
    vol = _atoms().to(dev)
    vols = []
    for _ in range(2):
        V = ab.Volume(B, dev)
        V.set_real(vol)
        vols.append(V)
    A = ab.euler_to_matrix(torch.rand(N, generator=g) * 360,
                           torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1)),
                           torch.rand(N, generator=g) * 360).to(dev)
    t = (torch.rand(N, 2, generator=g) - 0.5).to(dev) * 2 * APIX
    mic = torch.arange(N) // 40                                         # 60 "micrographs" of 40 particles
    df = (8000 + 12000 * torch.rand(int(mic.max()) + 1, generator=g))[mic]
    ctfp = torch.stack([df + 200, df - 200, torch.full((N,), 30.0), torch.zeros(N), torch.zeros(N),
                        torch.ones(N)], 1).to(dev)
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= box_a / 30) & (kr <= box_a / (2.2 * APIX))
    half = torch.randperm(N, generator=g) % 2
    return dict(dev=dev, vols=vols, A=A, t=t, ctfp=ctfp, band=band, box_a=box_a, half=half, mic=mic.numpy(),
                s_max=float(kr[band].max()) / box_a)


def _particles(S, truth, seed):
    """Particles whose images are the model under truth (None: no optics) plus white noise at NOISE x the signal."""
    dev = S["dev"]
    full = torch.ones_like(S["band"])
    d0 = op.Particles(None, S["A"], S["t"], S["half"], S["ctfp"], torch.zeros(N, dtype=torch.long), S["vols"], full,
                      S["box_a"], OPTICS)
    d0.fetch = lambda r: torch.zeros((len(r), B, B // 2 + 1), dtype=torch.complex64, device=dev)
    clean = torch.cat([d0.model(i, min(i + 256, N), truth)[1] for i in range(0, N, 256)])
    g = torch.Generator().manual_seed(seed)
    sig = float(clean[:, S["band"][full]].abs().pow(2).mean().sqrt())
    noise = torch.complex(torch.randn(clean.shape, generator=g), torch.randn(clean.shape, generator=g)).to(dev)
    data = torch.zeros((N, B, B // 2 + 1), dtype=torch.complex64, device=dev)
    data[:, full] = clean + NOISE * sig / math.sqrt(2) * noise
    return op.Particles(lambda r: data[torch.as_tensor(r).to(dev)], S["A"], S["t"], S["half"], S["ctfp"],
                        torch.zeros(N, dtype=torch.long), S["vols"], S["band"], S["box_a"], OPTICS)


def _beam_tilt(s_max, mrad=(0.6, -0.4)):
    lam, cs = OPTICS.wavelength, OPTICS.cs_mm * 1e7
    coma = 2 * math.pi * cs * lam ** 2 * s_max ** 3
    return op.OpticsFit(mag=np.eye(2).tolist(), odd=[[0.0, 0.0, coma * mrad[0] * 1e-3, coma * mrad[1] * 1e-3, 0, 0]],
                        even=[0.0] * 8, s_max=s_max)


def test_real_beam_tilt_is_applied(setup):
    d = _particles(setup, _beam_tilt(setup["s_max"]), seed=5)
    h = op.heldout_gain(d, STAGES, cluster=setup["mic"], log=lambda *a: None)
    assert h["gain_pct"] > 0 and min(h["fold_gain_pct"]) > 0 and h["z"] >= 3, h
    assert _apply_rule(CtfRefineSettings(), 0.0005, h)                    # applied, though under 0.1 % in sample
    assert not _apply_rule(CtfRefineSettings(optics_apply="threshold"), 0.0005, h)


def test_noise_fit_is_not_applied(setup):
    """No aberrations: the in-sample fit still rises a little (it fits noise), held out it does not."""
    d = _particles(setup, None, seed=6)
    fit = op.refine_optics(d, STAGES, log=lambda *a: None)
    gain = d.score(fit) / fit.score["start"] - 1
    assert gain > 0                                                       # (in sample: always some gain)
    h = op.heldout_gain(d, STAGES, cluster=setup["mic"], log=lambda *a: None)
    assert h["z"] < 3 and not _apply_rule(CtfRefineSettings(), gain, h), h
    assert _apply_rule(CtfRefineSettings(optics_apply="threshold", optics_min_gain_pct=0.0), gain, h)


def test_clustered_z():
    """The standard error counts a micrograph's particles as one when they share their difference."""
    rng = np.random.default_rng(0)
    per_mic = rng.normal(0.0, 1.0, 50)
    cl = np.repeat(np.arange(50), 20)
    diff = per_mic[cl] + 0.01 * rng.normal(size=1000) + 0.3
    z_part, z_mic = op.clustered_z(diff), op.clustered_z(diff, cl)
    assert z_part > 3 * z_mic and 1.0 < z_mic < 4.0, (z_part, z_mic)
    iid = rng.normal(0.1, 1.0, 1000)
    assert abs(op.clustered_z(iid, np.arange(1000)) - op.clustered_z(iid)) < 0.05


def test_too_few_micrographs_refused(setup):
    """Fewer than optics.MIN_CLUSTERS micrographs: no clustered test (z None, "too few micrographs"), the optics not
    applied. With each particle its own error, 5 micrographs of 200 particles sharing their difference give z 28.0
    against 1.8 over the micrographs; >= MIN_CLUSTERS unchanged."""
    rng = np.random.default_rng(0)
    cl = np.repeat(np.arange(5), 200)
    diff = rng.normal(0.0, 1.0, 5)[cl] + 0.01 * rng.normal(size=1000) + 0.3
    assert op.clustered_z(diff, cl) is None
    cl10 = np.repeat(np.arange(10), 100)
    r = diff - diff.mean()
    g = np.bincount(cl10, weights=r)
    assert op.clustered_z(diff, cl10) == pytest.approx(diff.mean() / (np.sqrt((g * g).sum() * 10 / 9) / 1000))
    d = _particles(setup, _beam_tilt(setup["s_max"]), seed=5)
    h = op.heldout_gain(d, STAGES, cluster=setup["mic"] % 5, log=lambda *a: None)
    assert h["z"] is None and h["micrographs"] == 5 and "too few micrographs" in h["refused"], h
    assert h["gain_pct"] > 0                                               # (a real beam tilt: the gain is there)
    assert not _apply_rule(CtfRefineSettings(), 0.0005, h)
    assert "too few micrographs" in _rule_text(CtfRefineSettings(), 0.0005, h, False)


def _null_rates(G, sims=20000, m=5, seed=0):
    """Share of null fits (micrographs sharing their difference, true mean 0) passing z >= 3 against the normal, and
    passing the t rule (p <= normal p of 3)."""
    rng = np.random.default_rng(seed + G)
    cl = np.repeat(np.arange(G), m)
    p0 = op.normal_p(3.0)
    old = new = 0
    for _ in range(sims):
        diff = rng.normal(0.0, 1.0, G)[cl] + 0.01 * rng.normal(size=G * m)
        old += op.clustered_z(diff, cl) >= 3.0
        new += op.clustered_t(diff, cl)["p"] <= p0
    return old / sims, new / sims


def test_small_cluster_test_is_calibrated():
    """With G micrographs whose particles share their difference the statistic is t on
    G - 1 df; z >= 3 against the normal passed 0.0075 of null fits at G = 10 (nominal 0.00135). The t rule (p on
    G - 1 df at most the normal p of optics_min_z) holds the nominal rate from G = 10 on.
    Measured (20,000 nulls each, normal / t): G 10 0.0075 / 0.0015; G 14 0.0056 / 0.0013; G 20 0.0036 / 0.0011."""
    p0 = op.normal_p(3.0)
    assert abs(p0 - 0.00135) < 1e-5
    for G in (10, 14, 20):
        old, new = _null_rates(G)
        assert 0.5 * p0 <= new <= 2.0 * p0, (G, old, new)
        if G == 10:
            assert old > 3 * p0, old


def _null_rates_sizes(sizes, sims=20000, seed=0):
    """Share of null fits passing the t rule with the given particles per micrograph (each micrograph's particles share
    its difference: one N(0, 1) per micrograph plus a little particle noise)."""
    rng = np.random.default_rng(seed + len(sizes))
    cl = np.repeat(np.arange(len(sizes)), sizes)
    p0 = op.normal_p(3.0)
    hits = 0
    for _ in range(sims):
        diff = rng.normal(0.0, 1.0, len(sizes))[cl] + 0.01 * rng.normal(size=len(cl))
        hits += op.clustered_t(diff, cl)["p"] <= p0
    return hits / sims


@pytest.mark.parametrize("sizes", [[100] + [5] * 9, [200, 150] + [3] * 10, list(range(1, 21))])
def test_unequal_micrographs_keep_the_nominal_rate(sizes):
    """A particle-weighted CR2 t accepts 461 / 20,000 nulls (2.3 %) with particle counts
    [100, 5 x 9]; the test of equally weighted micrograph means holds the nominal 0.135 % for any split.
    Measured (20,000 nulls): [100, 5 x 9] 0.00125; [200, 150, 3 x 10] 0.00105; 1 .. 20 particles 0.00100."""
    p0 = op.normal_p(3.0)
    assert 0.5 * p0 <= _null_rates_sizes(sizes) <= 2.0 * p0


def test_micrograph_means_t():
    """t of the micrographs' mean differences (sample variance, G - 1 df); equal micrographs give the clustered z."""
    from scipy import stats
    rng = np.random.default_rng(4)
    cl = np.repeat(np.arange(12), 30)
    diff = rng.normal(0.2, 1.0, 12)[cl] + 0.1 * rng.normal(size=len(cl))
    t = op.clustered_t(diff, cl)
    assert t["df"] == 11 and t["t"] == pytest.approx(op.clustered_z(diff, cl), rel=1e-9)
    sizes = np.r_[np.full(6, 5), np.full(6, 60)]
    cl2 = np.repeat(np.arange(12), sizes)
    d2 = rng.normal(0.2, 1.0, 12)[cl2] + 0.1 * rng.normal(size=len(cl2))
    m = np.bincount(cl2, weights=d2) / sizes
    want = m.mean() / (m.std(ddof=1) / np.sqrt(12))
    got = op.clustered_t(d2, cl2)
    assert got["t"] == pytest.approx(want) and got["p"] == pytest.approx(stats.t.sf(want, 11))
    assert op.clustered_t(d2, cl2 % 5) is None                            # < MIN_CLUSTERS: refused


def test_decision_at_the_threshold_uses_full_precision():
    """With p rounded to 3 significant digits before the rule, a p just below normal_p(3) = 0.001349898 reads
    0.00135 and is rejected. The rule sees the stored, unrounded p."""
    a = op.normal_p(CtfRefineSettings().optics_min_z)
    held = dict(gain_pct=0.01, z=3.0, t=3.0, df=9)
    assert _apply_rule(CtfRefineSettings(), 0.0, dict(held, p=a * (1 - 1e-6)))
    assert _apply_rule(CtfRefineSettings(), 0.0, dict(held, p=a))
    assert not _apply_rule(CtfRefineSettings(), 0.0, dict(held, p=a * (1 + 1e-6)))


def test_heldout_gain_keeps_the_full_p(setup, monkeypatch):
    """heldout_gain stores clustered_t's p as it is (rounded only in its log line)."""
    raw = op.normal_p(3.0) * (1 - 1e-7)
    monkeypatch.setattr(op, "clustered_t", lambda diff, cluster=None: dict(t=3.0000001, df=59, p=raw, clusters=60))
    d = _particles(setup, None, seed=6)
    h = op.heldout_gain(d, STAGES, cluster=setup["mic"], log=lambda *a: None)
    assert h["p"] == raw and h["t"] == 3.0000001


def test_heldout_reading_versions():
    """New jobs read the held-out z as t (optics_heldout_test t); jobs of settings version 2 keep the normal reading."""
    from types import SimpleNamespace
    from celeris.jobs import settings_of
    old = settings_of(SimpleNamespace(params=dict(optics_min_z=3.0, settings_version=2)), CtfRefineSettings)
    assert old.optics_heldout_test == "normal" and CtfRefineSettings().optics_heldout_test == "t"
    held = dict(gain_pct=0.01, z=3.1, t=3.1, df=9, p=0.0064)               # 10 micrographs
    assert _apply_rule(old, 0.0, held) and not _apply_rule(CtfRefineSettings(), 0.0, held)
    assert "p 0.0064" in _rule_text(CtfRefineSettings(), 0.0, held, False)
    assert _apply_rule(CtfRefineSettings(), 0.0, dict(held, z=6.0, t=6.0, p=1e-4))
