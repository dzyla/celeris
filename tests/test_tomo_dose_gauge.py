# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Small checks of the subtomogram weights and the local-shift gauge (CPU, no data):

- dose weights: Grant & Grigorieff at 300 kV as RELION's tomography (no voltage term), x 0.8 critical exposure below
  250 kV as preprocess / tomo_reconstruct;
- absorb_local_shifts: per-image shifts that one 3D translation of the particle explains move into its origin, the
  model shifts -[A_t Ms o]_xy + ishift_t stay the same, and what is left has no such translation."""
import math
import types

import numpy as np
import torch

from celeris import tomo_refine as tf
from celeris.preprocess import exposure_voltage_factor
from celeris.tomo_extract import dose_weight
from celeris.tomo_io import tilt_matrices
from celeris.tomo_pick import matrices
from celeris.tomo_reconstruct import critical_exposure, dose_filter


def test_dose_weight_voltage():
    k = torch.linspace(0.01, 0.4, 50)
    dose = torch.tensor([0.0, 20.0, 60.0])
    w300 = dose_weight(k, dose)
    ne = 0.245 * k ** -1.665 + 2.81                       # critical exposure, Grant & Grigorieff 2015 (300 kV)
    assert torch.allclose(w300, torch.exp(-0.5 * dose[:, None] / ne[None]), atol=1e-6)
    assert torch.allclose(dose_weight(k, dose, 300.0), w300)
    w200 = dose_weight(k, dose, 200.0)
    f200 = exposure_voltage_factor(200.0)                  # beta^2 ratio to 300 kV, 0.802 (not 0.8)
    assert abs(f200 - 0.802) < 1e-3
    assert torch.allclose(w200, torch.exp(-0.5 * dose[:, None] / (f200 * ne[None])), atol=1e-6)
    assert torch.allclose(critical_exposure(k, 200.0), f200 * ne, rtol=1e-5)
    assert bool((w200[1:] < w300[1:]).all())
    # tomograms: a dose common to every tilt cancels in dose_filter's scaling (pre-exposure vs mid-exposure)
    e = np.array([0.0, 3.0, 6.0, 9.0])
    assert torch.allclose(dose_filter(k, e), dose_filter(k, e + 1.5), atol=1e-5)


def _fake_set(n=40, seed=0):
    rng = np.random.default_rng(seed)
    tilts = np.arange(-24, 25, 3.0)
    A = torch.as_tensor(tilt_matrices(np.zeros_like(tilts), tilts, np.full_like(tilts, 85.0)), dtype=torch.float32)
    T = len(tilts)
    S = types.SimpleNamespace()
    S.n, S.m = n, n * T
    S.pid = torch.as_tensor(np.repeat(np.arange(n), T))
    S.At = A.repeat(n, 1, 1)
    S.Ms = torch.as_tensor(matrices(rng.uniform(-180, 180, (n, 3))), dtype=torch.float32)
    S.off = torch.as_tensor(rng.normal(0, 3, (n, 3)), dtype=torch.float32)
    return S, rng, T


def test_absorb_local_shifts():
    S, rng, T = _fake_set()
    u = rng.normal(0, 4, (S.n, 3))
    B = (S.At @ S.Ms[S.pid])[:, :2].double()
    resid = rng.normal(0, 0.5, (S.m, 2))
    S.ishift = ((B @ torch.as_tensor(u)[S.pid][:, :, None])[:, :, 0] + torch.as_tensor(resid)).float()
    model = lambda: -(S.At @ (S.Ms[S.pid] @ S.off[S.pid][:, :, None]))[:, :2, 0] + S.ishift
    before = model().clone()
    off0 = S.off.clone()
    moved = tf.absorb_local_shifts(S)
    assert torch.allclose(model(), before, atol=1e-3)                  # the images' model shifts are unchanged
    assert np.abs((off0 - S.off).numpy() - u).max() < 1.0               # the translation went into the origins
    assert float(moved.median()) > 3.0
    again = tf.absorb_local_shifts(S)                                   # nothing left to absorb
    assert float(again.max()) < 1e-3
    assert float(S.ishift.norm(dim=1).median()) < 1.5 * 0.5 * math.sqrt(2)


def test_scale_norm_keeps_series_levels():
    """TomoCtfRefine's scales: per-tilt ratios (data / model) of two series at levels 1.2 and 0.8 -> "series" makes
    each median 1, "all" keeps the 1.5 x between them (RELION's absolute per-frame scales)."""
    from celeris.tomo_ctfrefine import scale_norm
    ts = np.repeat([0, 1], 5)
    shape = np.array([0.9, 0.95, 1.0, 1.05, 1.1] * 2)
    scale = shape * np.repeat([1.2, 0.8], 5)
    fitted = np.ones(10, bool)
    rel = np.concatenate([scale[ts == k] / np.median(scale[ts == k]) for k in (0, 1)])
    levels = {k: float(np.median(scale[ts == k])) for k in (0, 1)}
    assert np.allclose(scale_norm(rel, levels, scale, ts, fitted, "series"), rel)
    a = scale_norm(rel, levels, scale, ts, fitted, "all")
    assert np.isclose(np.median(a[ts == 0]) / np.median(a[ts == 1]), 1.5)
    assert np.allclose(a, scale / np.median(scale))
