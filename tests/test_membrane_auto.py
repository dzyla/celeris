# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D membrane "auto" (jobs.membrane_args, localreg.halves_evidence): on phantoms the evidence - the share of the
solvent mask whose density has no signal at the current resolution - is above the decision threshold for an ordered
core inside a disordered belt (a micelle) and below it for an ordered particle; the setting's modes and the rule that
a value the user set wins. CPU, small box (~10 s).

    CELERIS_DEVICE=cpu pytest -q tests/test_membrane_auto.py
"""
import pytest
import torch

from celeris import jobs, localreg as lr
from celeris.abinitio import corrected_masked_fsc

N, APIX, RES = 64, 1.0, 3.0


def _lp(x, res):
    kk = lr._kk(N, x.device)
    return torch.fft.irfftn(torch.fft.rfftn(x) * torch.exp(-2 * (kk / (N * APIX / res)) ** 2), s=x.shape)


def _halves(belt: bool, seed: int):
    """An ordered core (detail to 3 A) of radius 10 px; with belt, a shell 10-18 px with detail only to 12 A (a micelle:
    density, no high-resolution signal). Two halves with independent noise; mask = the particle."""
    g = torch.Generator().manual_seed(seed)
    r = torch.arange(N).float() - N // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    soft = lambda m: _lp(m.float(), 4.0).clamp(0, 1)                     # noqa: E731
    outer = 18 if belt else 14
    core = soft(rr < (10 if belt else outer))
    sig = 3 * core * _lp(torch.randn(N, N, N, generator=g), 3.0)
    if belt:
        sig = sig + 3 * soft((rr >= 10) & (rr < outer)) * _lp(torch.randn(N, N, N, generator=g), 12.0)
    mask = soft(rr < outer + 2)
    h1, h2 = (sig + _lp(torch.randn(N, N, N, generator=g), 2.2) for _ in range(2))
    return h1, h2, mask


@pytest.mark.parametrize("seed", [1, 2])
def test_evidence_separates_a_belt_from_an_ordered_particle(seed):
    out = {}
    for belt in (False, True):
        h1, h2, mask = _halves(belt, seed)
        fsc = corrected_masked_fsc(h1, h2, mask)
        out[belt] = lr.halves_evidence(h1, h2, APIX, RES, mask, fsc)
    key, thr = jobs.MEMBRANE_KEY, jobs.MEMBRANE_THRESHOLD
    assert out[True][key] >= thr + 10, out
    assert out[False][key] <= thr - 10, out


def _settings(**kw):
    s = jobs.Refine3DSettings()
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def _core(s):
    from celeris.refinecore import engine_args
    return {k: v for k, v in engine_args(s, log=lambda *a: None).items()
            if k in ("local_reg", "local_reg_opts", "align_factor")}


def test_modes_and_user_values_win():
    s = _settings()                                           # the default: auto
    assert s.membrane == "auto"
    c = _core(s)
    auto, rec = jobs.membrane_args(s, c)
    assert rec["mode"] == "auto" and auto["threshold"] == jobs.MEMBRANE_THRESHOLD
    assert auto["apply"] == jobs.MEMBRANE_APPLY and c["local_reg"]       # local_reg: Refine3D's default
    # on: the settings at once, nothing measured
    s = _settings(membrane="on")
    c = _core(s)
    auto, rec = jobs.membrane_args(s, c)
    assert auto is None and c["local_reg"] and c["local_reg_opts"]["mask_floor"] == jobs.MEMBRANE_APPLY["mask_floor"]
    assert c["align_factor"] == jobs.MEMBRANE_APPLY["align_factor"]
    # off: nothing
    s = _settings(membrane="off")
    c = _core(s)
    c0 = dict(c)
    assert jobs.membrane_args(s, c)[0] is None and c == c0
    # a value the user set wins: align 1.5 and floor 0.3 are kept
    s = _settings(membrane="on", align_res_factor=1.5, local_reg_mask_floor=0.3)
    c = _core(s)
    jobs.membrane_args(s, c)
    assert c["align_factor"] == 1.5 and c["local_reg_opts"]["mask_floor"] == 0.3
    # all of them set already (the Membrane or flexible preset): auto has nothing to decide
    s = _settings(local_reg=True, align_res_factor=2.0, local_reg_mask_floor=0.6)
    auto, rec = jobs.membrane_args(s, _core(s))
    assert auto is None and "already" in rec["why"]
    # helical: never
    assert jobs.membrane_args(_settings(membrane="on"), _core(_settings()), helical=True)[0] is None
    with pytest.raises(ValueError):
        jobs.membrane_args(_settings(membrane="maybe"), _core(_settings()))


def test_mask_band_goes_with_the_floor_only():
    from celeris.jobs_refine3d import Refine3DSettings
    assert Refine3DSettings().membrane_mask_band == 0.0                          # off: data-dependent
    auto, _ = jobs.membrane_args(_settings(), _core(_settings()))
    assert "mask_band" not in auto["apply"]
    auto, _ = jobs.membrane_args(_settings(membrane_mask_band=2.0), _core(_settings()))
    assert auto["apply"]["mask_band"] == 2.0
    s = _settings(membrane="on", membrane_mask_band=2.0)
    c = _core(s)
    jobs.membrane_args(s, c)
    assert c["local_reg_opts"]["mask_band"] == 2.0
    s = _settings(membrane="on", local_reg_mask_floor=0.3, membrane_mask_band=2.0)   # the user's own floor: no band
    c = _core(s)
    jobs.membrane_args(s, c)
    assert c["local_reg_opts"]["mask_floor"] == 0.3 and "mask_band" not in c["local_reg_opts"]
    s = _settings(membrane="on", local_reg=False, membrane_mask_band=2.0)    # no graded reference: not applied
    c = _core(s)
    _, rec = jobs.membrane_args(s, c)
    assert "mask_band" not in rec["applied"] and "local_reg off" in rec["mask_band_unused"]
    assert "mask_band" not in (c.get("local_reg_opts") or {})
    s = _settings(local_reg=False, membrane_mask_band=2.0)                    # auto: the same
    auto, rec = jobs.membrane_args(s, _core(s))
    assert "mask_band" not in auto["apply"] and "mask_band_unused" in rec


def test_mask_band_only_with_membrane_on_or_auto():
    from celeris.jobspec import when_refusal, when_reset
    from celeris.jobs_refine3d import Refine3DSettings
    assert when_refusal("Refine3D", _settings(membrane_mask_band=2.0)) is None
    assert when_refusal("Refine3D", _settings(membrane="on", membrane_mask_band=2.0)) is None
    assert "membrane_mask_band" in when_refusal("Refine3D", _settings(membrane="off", membrane_mask_band=2.0))
    v = when_reset("Refine3D", Refine3DSettings, dict(membrane="off", membrane_mask_band=2.0))   # (workflow capture,
    assert v["membrane_mask_band"] == 0.0                                                     # a Live copy)


def test_graded_reference_keeps_the_low_frequencies():
    from celeris.abinitio import graded_reference
    g = torch.Generator().manual_seed(0)
    n, apix = 48, 2.0
    x = torch.randn(n, n, n, generator=g)
    z = torch.arange(n, dtype=torch.float32) - n / 2
    r = (z[:, None, None] ** 2 + z[None, :, None] ** 2 + z[None, None, :] ** 2).sqrt()
    mask = (r < 18).float()
    w = torch.where(z[None, None, :] > 0, torch.tensor(0.6), torch.tensor(1.0)).expand(n, n, n)
    ref0, gm0 = graded_reference(x, mask, w, apix, 0.0)          # band 0: the graded mask as it was
    assert torch.equal(ref0, x * mask * w) and torch.equal(gm0, mask * w)
    ref, gm = graded_reference(x, mask, w, apix, 16.0)            # the removed part back below ~1 / 16 A (roll-off)
    assert torch.equal(gm, mask * w)
    k = torch.sqrt(torch.fft.fftfreq(n, apix)[:, None, None] ** 2 + torch.fft.fftfreq(n, apix)[None, :, None] ** 2
                   + torch.fft.rfftfreq(n, apix)[None, None, :] ** 2)
    F, F0, Fm = (torch.fft.rfftn(v) for v in (ref, ref0, x * mask))
    lo, hi = k < 1 / 48.0, k > 1 / 6.0
    # low frequencies: as masked without the weight; high: as the graded mask
    e_lo = ((F - Fm).abs()[lo].norm() / Fm.abs()[lo].norm()).item()
    e0_lo = ((F0 - Fm).abs()[lo].norm() / Fm.abs()[lo].norm()).item()
    assert e_lo < 0.25 * e0_lo
    assert ((F - F0).abs()[hi].norm() / F0.abs()[hi].norm()).item() < 1e-3


class _Half:
    def __init__(self, x):
        self.x = x

    def real(self):
        return self.x


def test_engine_decides_once_and_records_why():
    from celeris.abinitio import _membrane_decide
    for belt in (True, False):
        h1, h2, mask = _halves(belt, 3)
        fsc = corrected_masked_fsc(h1, h2, mask)
        mem = dict(at_a=jobs.MEMBRANE_AT_A, key=jobs.MEMBRANE_KEY, threshold=jobs.MEMBRANE_THRESHOLD,
                   apply=dict(jobs.MEMBRANE_APPLY), pending=True, trace=[])
        lines = []
        _membrane_decide(mem, (_Half(h1), _Half(h2)), mask, fsc, RES, N * APIX, N, N / 2 / 1.15, 0.0, 4, lines.append)
        assert mem["pending"] is False and mem["detected"] is belt and mem["iteration"] == 5
        assert ("at or above" if belt else "below") in mem["why"] and len(lines) == 1
        _membrane_decide(mem, (_Half(h1), _Half(h2)), mask, fsc, RES, N * APIX, N, N / 2 / 1.15, 0.0, 5, lines.append)
        assert mem["iteration"] == 5 and len(lines) == 1          # decided once: a second call changes nothing


def test_mask_band_recorded_from_the_engine():
    """membrane on, local_reg, band 2, one iteration with insertion best (the reported case): no graded reference is
    built, so the record says unused, not applied."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_noise_start import QUIET, _Loaded, _simulate
    from celeris import abinitio as ab
    s = _settings(membrane="on", local_reg=True, membrane_mask_band=2.0, n_iter=1, insertion="best")
    core = dict(local_reg=True, local_reg_opts=jobs.local_reg_opts(s))
    _, rec = jobs.membrane_args(s, core)
    assert rec["applied"]["mask_band"] == 2.0                       # (from the settings, before the run)
    n = 120
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.8, seed=2)
    ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(n), A.clone(), torch.zeros(n, 2), [v.clone()],
                        half=torch.arange(n) % 2, n_iter=1, res_start=15.0, step_start=3.0, step_min=1.5,
                        rescue_frac=0.0, **QUIET, **core)
    assert ab.refine_particles.last_graded_band == 0
    rec = jobs.mask_band_record(rec, ab.refine_particles.last_graded_band)
    assert "mask_band" not in rec["applied"] and "no graded reference" in rec["mask_band_unused"]
    rec = jobs.mask_band_record(dict(applied=dict(mask_floor=0.6, mask_band=2.0)), 4)
    assert rec["applied"]["mask_band"] == 2.0 and rec["graded_references"] == 4
