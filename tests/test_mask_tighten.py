# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dynamic mask's tightening schedule (masking.tighten_settings, refine_particles(mask_tighten=), the mask_tighten
setting of Refine3D / HeteroRefine / LocalRefine): "off" is the refinements' mask as it always was, the other modes
follow the resolution between masking.TIGHTEN_FROM_A and TIGHTEN_TO_A, and on a synthetic map with a weak component
they do what they say (edges: a smaller mask holding the same density; peak: the weak component left out).

    CELERIS_DEVICE=cpu pytest -q tests/test_mask_tighten.py
"""
import inspect

import pytest
import torch

from celeris import masking as mk

N, APIX = 80, 1.5


def test_off_is_the_old_mask_at_every_resolution():
    for r in (20.0, 8.0, 5.0, 3.0, 1.8):
        assert mk.tighten_settings(r, "off") == {"k_sigma": 5.0}        # refine_particles' call before the setting
    assert mk.tighten_mode(None) == mk.tighten_mode("") == "off"
    assert mk.tighten_mode(" Peak ") == "peak"
    with pytest.raises(ValueError):
        mk.tighten_mode("tight")


def test_schedules_follow_the_resolution():
    lo, hi = mk.TIGHTEN_FROM_A, mk.TIGHTEN_TO_A
    mid = 0.5 * (lo + hi)
    e = lambda r: (mk.tighten_settings(r, "edges")["extend_a"], mk.tighten_settings(r, "edges")["soft_a"])
    assert e(lo + 4) == e(lo) == mk.EDGES_START                           # coarser than the start: auto_mask's own
    assert e(hi) == e(hi - 1) == mk.EDGES_TIGHT                           # finer than the end: the tight end
    assert e(mid) == pytest.approx(tuple(0.5 * (a + b) for a, b in zip(mk.EDGES_START, mk.EDGES_TIGHT)))
    assert "lowpass_a" not in mk.tighten_settings(4.0, "edges")           # edges keep the threshold and low-pass
    for r in (12.0, mid, 2.5):
        p = mk.tighten_settings(r, "peak")
        assert p["lowpass_a"] == r and p["min_frac"] == mk.PEAK_FRAC
        assert (p["extend_a"], p["soft_a"]) == mk.PEAK_START             # peak: the same edges at every resolution
    pe = lambda r: mk.tighten_settings(r, "peak_edges")
    assert (pe(lo)["extend_a"], pe(lo)["soft_a"]) == mk.PEAK_START
    assert (pe(hi)["extend_a"], pe(hi)["soft_a"]) == mk.PEAK_TIGHT
    assert pe(mid)["min_frac"] == mk.PEAK_FRAC and pe(mid)["lowpass_a"] == mid


def _maps(seed=0):
    """A strong domain and, apart from it, a weak one at 12 % of its density (a micelle, a disordered domain)."""
    g = torch.Generator().manual_seed(seed)
    r = (torch.arange(N, dtype=torch.float32) + 0.5) * APIX
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    c = N * APIX / 2
    blob = lambda cx, s, a: a * torch.exp(-((x - cx) ** 2 + (y - c) ** 2 + (z - c) ** 2) / (2 * s * s))
    strong, weak = blob(c - 16, 7.0, 1.0), blob(c + 20, 7.0, 0.12)
    v = strong + weak
    noise = lambda: 0.01 * torch.randn(v.shape, generator=g)
    return strong, weak, v + noise(), v + noise()


def _mask(h1, h2, res, mode):
    info = {}
    m = mk.auto_mask(0.5 * (h1 + h2), APIX, res_a=res, halves=(h1, h2), info=info, **mk.tighten_settings(res, mode))
    return m, info


def test_modes_on_a_map_with_a_weak_component():
    strong, weak, h1, h2 = _maps()
    core = strong > 0.1 * strong.max()
    weak_core = weak > 0.5 * weak.max()
    m_off, i_off = _mask(h1, h2, 3.5, "off")
    m_edges, i_edges = _mask(h1, h2, 3.5, "edges")
    m_peak, i_peak = _mask(h1, h2, 3.5, "peak")
    assert i_off["extend_a"] == 3.0 and i_off["soft_a"] == 6.0 and i_off["lowpass_a"] == 8.0
    for m in (m_off, m_edges, m_peak):
        assert float(m[core].min()) > 0.99                                # the strong domain is never cut
    assert float(m_off[weak_core].min()) > 0.99                           # off keeps the weak one
    assert float(m_edges[weak_core].min()) > 0.99                         # so do the tighter edges ...
    assert float(m_edges.sum()) < 0.9 * float(m_off.sum())                # ... in a smaller mask
    assert i_peak["threshold_of_peak"] == pytest.approx(mk.PEAK_FRAC, abs=1e-3)
    assert float(m_peak[weak_core].max()) < 0.5                           # peak leaves the weak component out
    # at 8 A and coarser, edges is the old mask exactly
    m8_off, _ = _mask(h1, h2, 9.0, "off")
    m8_edges, _ = _mask(h1, h2, 9.0, "edges")
    assert torch.equal(m8_off, m8_edges)


def test_settings_and_checks():
    from celeris import abinitio, jobs, subtract
    assert inspect.signature(abinitio.refine_particles).parameters["mask_tighten"].default == "off"
    for cls in (jobs.Refine3DSettings, jobs.HeteroRefineSettings, subtract.LocalRefineSettings):
        assert cls().mask_tighten == "off"
    jobs.check_refine3d(jobs.Refine3DSettings(mask_tighten="peak_edges"))
    with pytest.raises(ValueError):
        jobs.check_refine3d(jobs.Refine3DSettings(mask_tighten="tight"))
