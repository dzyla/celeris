# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Review checks of the Class3D variability start's component selection (class3d.variability_components and the
skewness gate inside classify.variability_labels).

The first tests run without images (numbers only); the last three classify a small simulated set and run on the CPU
(CELERIS_DEVICE=cpu).

test_gate_null_heteroscedastic is an expected failure: for coefficients whose per-row noise varies, as the variability
coefficients' does (CTF, view, defocus), the gate's standard error sqrt(6 / R) is too small (it holds for Gaussian
coefficients of one variance only), so components without a state can pass it. The docstring of
class3d.variability_components and the wiki call the gate a screen, not a test, for this reason.

    pytest -q tests/test_class3d_review.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import class3d as c3


def _gate_z(coef: np.ndarray) -> np.ndarray:
    """The statistic of the gate, as class3d.classify.variability_labels computes it (skewness / sqrt(6 / R))."""
    cz = coef - coef.mean(0)
    R = len(coef)
    return (cz ** 3).mean(0) / np.maximum((cz ** 2).mean(0), 1e-30) ** 1.5 / math.sqrt(6.0 / R)


def test_variability_components_counts():
    """(computed, always clustered) = (VAR_COMPONENTS, min(K - 1, 4)) for every K the start is used for."""
    for K in range(2, 10):
        n, base = c3.variability_components(K)
        assert base == min(K - 1, 4)
        assert n == max(base, c3.VAR_COMPONENTS) == 12


def test_gate_null_gaussian_one_variance():
    """Gaussian coefficients of one variance (the case sqrt(6 / R) is derived for): the gate admits none."""
    rng = np.random.default_rng(0)
    z = np.abs(_gate_z(rng.normal(size=(80_000, 200))))
    assert (z > c3.VAR_SKEW_Z).mean() == 0.0


@pytest.mark.xfail(strict=True, reason="the skewness gate's sqrt(6 / R) assumes coefficients of one variance: with "
                   "per-row noise of varying size (CTF, view) components without a state pass it; a screen, not a "
                   "test (class3d.variability_components); a precision-whitened gate is a measured follow-up")
def test_gate_null_heteroscedastic():
    """Symmetric coefficients whose per-row noise sd varies log-normally (sd of ln 0.5: a row's sd within 0.37 - 2.7x
    of the median for 95 % of the rows; the variability coefficients' noise is 1 / m2_i, which varies with view, CTF
    and defocus): no state, so a significance test would admit (almost) none. The gate admits ~45 % of them: the
    sample skewness of a scale mixture of Gaussians has a variance of (mu6 / mu2^3 - 6 mu4 / mu2^2 + 9) / R, not
    6 / R. Expected to fail while the gate uses sqrt(6 / R)."""
    rng = np.random.default_rng(1)
    R, n = 80_000, 200
    sig = np.exp(rng.normal(0.0, 0.5, size=(R, n)))
    coef = rng.normal(size=(R, n)) * sig
    frac = float((np.abs(_gate_z(coef)) > c3.VAR_SKEW_Z).mean())
    assert frac < 0.01, f"{frac:.0%} of state-free components pass the gate"


def test_gate_whitened_keeps_null_and_finds_small_state():
    """The proposed alternative (not in the code): the gate on the precision-whitened coefficients a_i sqrt(prec_i)
    keeps the null at its nominal rate for any spread of the per-row noise and still flags a 1.8 % state."""
    rng = np.random.default_rng(2)
    R = 80_000
    for s in (0.0, 0.5, 1.0):
        sig = np.exp(rng.normal(0.0, s, size=(R, 100)))
        null = rng.normal(size=(R, 100)) * sig
        assert (np.abs(_gate_z(null / sig)) > c3.VAR_SKEW_Z).mean() == 0.0
        sig1 = np.exp(rng.normal(0.0, s, size=R)) * 0.5
        lab = rng.random(R) < 0.018
        a = rng.normal(size=R) * sig1 + 2.0 * float(np.median(sig1)) * lab
        assert abs(float(_gate_z((a / sig1)[:, None])[0])) > c3.VAR_SKEW_Z


def test_classes_ended_empty_warn_and_note():
    """A class that ends empty, under abinitio.CLASS_MIN rows, or under 1 % without that many consistent rows gets a
    warning of its own and is listed in the half-set record; populated classes and K 1 get none."""
    ended, w = c3.classes_ended_empty([1600, 0], 1600, 1600, None)
    assert ended == [2] and w == ["class 2 ended empty: no second state found in these particles"]
    rep = dict(pairs=[], reproduced=0, classes_half1=1, classes_half2=1)
    ended, w = c3.classes_ended_empty([3000, 25, 1975], 5000, 5000, rep)     # under CLASS_MIN = 40
    assert ended == [2] and w == ["class 2 ended with 25 particles (fewer than 40, too few for two half maps): no "
                                  "state of its own found in these particles"]
    assert rep["ended_empty"] == [2] and "1 / 1 classes" in rep["ended_empty_note"]
    ended, w = c3.classes_ended_empty([1000, 10], 2000, 1000, None)          # symmetry copies: rows, not particles
    assert ended == [2] and "10 copies (fewer than 40" in w[0]
    # a 0.8 % class: kept with a consistent core, ended without one
    assert c3.classes_ended_empty([9920, 80], 10000, 10000, None, cores=[9900, 80]) == ([], [])
    assert c3.classes_ended_empty([9920, 80], 10000, 10000, None, cores=[9900, 12])[0] == [2]
    assert c3.classes_ended_empty([800, 800], 1600, 1600, None) == ([], [])
    assert c3.classes_ended_empty([5], 5, 5, None) == ([], [])


# ---- on simulated images (CPU is enough)

@pytest.fixture(scope="module")
def small_mixture(tmp_path_factory):
    from tests.test_class3d import BASE, DOMAIN, _simulate, _volume
    from celeris.session import Session
    d = tmp_path_factory.mktemp("c3review")
    n = 800
    labels = (np.random.default_rng(3).random(n) < 0.3).astype(int)
    A = _simulate(str(d / "p.mrcs"), [_volume(BASE), _volume(BASE + DOMAIN)], labels)
    s = Session(str(d / "work"), log=lambda *a: None)
    s.load(str(d / "p.mrcs"), diameter=200, max_res=8, gpus="0")
    s.clf._wait_loaded(n)
    return s.clf, A, labels, n


def test_no_component_admitted_equals_first_components_only(small_mixture, monkeypatch):
    """With the gate closed (no later component admitted) the start is the one of the first min(K - 1, 4)
    components alone: the later components draw their random starts after the first ones' and only cost time."""
    clf, A, labels, n = small_mixture
    t = torch.zeros(n, 2)
    monkeypatch.setattr(c3, "VAR_SKEW_Z", float("inf"))
    r12 = c3.classify(clf, torch.arange(n), A, t, 2, 12.0, n_iter=2, seed=5, log=lambda *a: None)
    monkeypatch.setattr(c3, "VAR_COMPONENTS", 1)
    r1 = c3.classify(clf, torch.arange(n), A, t, 2, 12.0, n_iter=2, seed=5, log=lambda *a: None)
    assert torch.equal(r12.z, r1.z)


def test_components_not_held_as_padded_spectra(small_mixture, monkeypatch):
    """While the components' coefficients are clustered, the start should not hold every component as a 2x-padded
    Volume spectrum (8 (2 b)^3 bytes each; only their real maps are used, for the Gram-Schmidt step). With 12
    components at the E-step box (var_res_a not coarser than res_a: Class3D jobs of settings version 1, or var_res_a
    0) that would be 12 x 8 (2 be)^3 bytes - 23 GB at be 312 (box 600 A, res_a 4 A) - where K 2 held one: the
    components are kept as real maps."""
    import gc
    import weakref
    clf, A, labels, n = small_mixture
    alive = weakref.WeakSet()
    real_volume = c3.Volume

    class Tracked(real_volume):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            alive.add(self)
    monkeypatch.setattr(c3, "Volume", Tracked)
    seen = {}
    real_mix = c3.mixture_starts

    def mix(*a, **k):
        gc.collect()
        seen["n"] = sum(1 for v in alive if getattr(v, "ft", None) is not None)
        return real_mix(*a, **k)
    mix.keep_q = real_mix.keep_q
    monkeypatch.setattr(c3, "mixture_starts", mix)
    c3.classify(clf, torch.arange(n), A, torch.zeros(n, 2), 2, 12.0, n_iter=1, seed=5, log=lambda *a: None)
    assert seen["n"] <= 4, f"{seen['n']} padded spectra alive during the clustering"


def test_other_starts_never_compute_components(small_mixture, monkeypatch):
    """init_maps, z0, init="random" and K = 1 do not reach the variability start."""
    clf, A, labels, n = small_mixture
    t = torch.zeros(n, 2)

    def boom(K):
        raise AssertionError("variability start used")
    monkeypatch.setattr(c3, "variability_components", boom)
    quiet = dict(n_iter=1, log=lambda *a: None)
    c3.classify(clf, torch.arange(n), A, t, 1, 12.0, **quiet)
    c3.classify(clf, torch.arange(n), A, t, 2, 12.0, init="random", **quiet)
    c3.classify(clf, torch.arange(n), A, t, 2, 12.0, z0=torch.as_tensor(labels), **quiet)
    cons = c3.classify(clf, torch.arange(n), A, t, 1, 12.0, **quiet)
    m = torch.as_tensor(cons.maps[0])
    c3.classify(clf, torch.arange(n), A, t, 2, 12.0, init_maps=[m, m], **quiet)
