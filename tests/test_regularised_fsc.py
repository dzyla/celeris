# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The secondary regularised-halves FSC (fscset.regularised_fsc, report_halves' "regularised" curve): each half map
regularised alone (localreg.local_regularise) and the pair scored in the tight mask. On a phantom with an ordered core,
a disordered belt and independent noise per half:

  - one half's output does not change when the other half map does (only the global FSC curve is shared);
  - no leakage: per shell, FSC(r1, r2) of the regularised halves is what their agreement with the truth allows,
    FSC(r1, s) FSC(r2, s) - two halves sharing noise would correlate beyond it, and a regulariser that takes its
    gains from the two halves' average (a leak on purpose) does;
  - report_halves writes the curve and resolution_regularised_a beside the set, and the headline (corrected)
    resolution is the same with it or without it (CELERIS_REGULARISED_FSC=0).

CPU, box 64, ~40 s:  CELERIS_DEVICE=cpu pytest -q tests/test_regularised_fsc.py
"""
import json

import numpy as np
import pytest
import torch

from celeris import fscset
from celeris import localreg as lr
from celeris.abinitio import corrected_masked_fsc, fsc_maps

N, APIX = 64, 1.0


def _lp(x, res):
    kk = lr._kk(N, x.device)
    return torch.fft.irfftn(torch.fft.rfftn(x) * torch.exp(-2 * (kk / (N * APIX / res)) ** 2), s=x.shape)


@pytest.fixture(scope="module")
def phantom():
    """tests/test_localreg.py's phantom: an ordered core (detail to ~3 A), a disordered belt (12 A), noise to ~2.2 A in
    each half independently, a soft mask around both."""
    g = torch.Generator().manual_seed(7)
    r = torch.arange(N).float() - N // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    soft = lambda m: _lp(m.float(), 4.0).clamp(0, 1)                     # noqa: E731
    core, belt = soft(rr < 10), soft((rr >= 10) & (rr < 18))
    sig = 3 * core * _lp(torch.randn(N, N, N, generator=g), 3.0) + 3 * belt * _lp(torch.randn(N, N, N, generator=g), 12.0)
    mask = soft(rr < 20)

    def half():
        return sig + _lp(torch.randn(N, N, N, generator=g), 2.2)
    h1, h2 = half(), half()
    return dict(sig=sig, mask=mask, h1=h1, h2=h2, fsc=corrected_masked_fsc(h1, h2, mask).float())


def _band(f, lo_a, hi_a):
    k = np.arange(len(f))
    sel = (k >= N * APIX / lo_a) & (k <= N * APIX / hi_a)
    return np.asarray(f, float)[sel]


def test_each_half_alone(phantom):
    """A half's regularised map depends on its own half map (and the shared global FSC curve) only."""
    m, f = phantom["mask"], phantom["fsc"]
    r1, _ = fscset.regularised_halves(phantom["h1"], phantom["h2"], m, APIX, f)
    other = phantom["h2"] + _lp(torch.randn(N, N, N, generator=torch.Generator().manual_seed(1)), 2.2)
    r1b, r2b = fscset.regularised_halves(phantom["h1"], other, m, APIX, f)
    assert torch.equal(r1, r1b)
    assert not torch.equal(r2b, r1b)


def test_no_leakage_against_the_truth(phantom):
    """In the mask, per shell: FSC(r1, r2) - FSC(r1, s) FSC(r2, s) is what two halves share beyond their agreement with
    the truth s (independent errors: ~0). Halves regularised alone stay near 0 and cross 0.143 where the truth says
    they should; halves whose gains came from their average (a leak on purpose) correlate clearly beyond it - the
    test can see a leak. Phantom seeds 7-10 (8-2.2 A mean excess): raw -0.004..0.003, alone 0.000..0.019, leak
    0.019..0.038; crossings alone 2.09-2.29 A vs the truth's 2.20-2.33 A (raw 2.75-3.09 A)."""
    from celeris.maputil import fsc_crossing
    s, m, h1, h2, f = phantom["sig"], phantom["mask"], phantom["h1"], phantom["h2"], phantom["fsc"]

    def curves(r1, r2):
        rr = fsc_maps(r1 * m, r2 * m).numpy()
        return rr, fsc_maps(r1 * m, s * m).numpy() * fsc_maps(r2 * m, s * m).numpy()

    def excess(rr, prod):
        return float(_band(rr - prod, 8.0, 2.2).mean())

    raw = curves(h1, h2)
    alone = curves(*fscset.regularised_halves(h1, h2, m, APIX, f))
    avg = 0.5 * (h1 + h2)
    leak = curves(*(lr.local_regularise(h, APIX, 3.0, h=avg, mask=m, fsc=f) for h in (h1, h2)))
    assert abs(excess(*raw)) < 0.01, excess(*raw)                    # the identity holds for the raw halves
    assert excess(*alone) < 0.02, excess(*alone)
    assert excess(*leak) > excess(*alone) + 0.015, (excess(*leak), excess(*alone))
    res_rr, res_truth = N * APIX / fsc_crossing(alone[0]), N * APIX / fsc_crossing(alone[1])
    assert abs(res_rr - res_truth) < 0.1 * res_truth, (res_rr, res_truth)
    # and the regularisation does what it is for: the belt's and the solvent's noise out, the halves agree better
    assert float(_band(alone[0], 8.0, 2.2).mean()) > float(_band(raw[0], 8.0, 2.2).mean()) + 0.03


def test_report_halves_writes_it(tmp_path, monkeypatch, phantom):
    """The regularised curve and its resolution beside the set; the headline resolution unchanged; switched off by
    CELERIS_REGULARISED_FSC=0 (or regularised=False)."""
    h1, h2, m = phantom["h1"], phantom["h2"], phantom["mask"]
    on = fscset.report_halves(str(tmp_path), "", h1, h2, m, APIX, "on", diameter_a=40.0, directional=False,
                              log=lambda *a: None)
    with open(tmp_path / "fsc.json", encoding="utf-8") as fh:
        d = json.load(fh)
    assert "regularised" in d["curves"] and d["main_curve"] == "corrected"
    assert "regularised" in d["masks"] and d["resolutions"]["resolution_regularised_a"] == on["resolution_regularised_a"]
    assert on["resolution_regularised_a"] > 0 and on["resolution_regularised_interp_a"] > 0
    assert on["resolution_regularised_note"] == fscset.REGULARISED_NOTE
    assert on["fsc_set"]["regularised"]["seconds"] >= 0
    # regularised halves agree better in the mask than the raw ones (here: noise everywhere, a disordered belt)
    assert on["resolution_regularised_a"] <= on["resolution_corrected_a"] + 0.05
    assert fscset.class_numbers(on)["resolution_regularised_a"] == on["resolution_regularised_a"]
    monkeypatch.setenv(fscset.REGULARISED_ENV, "0")
    (tmp_path / "off").mkdir()
    off = fscset.report_halves(str(tmp_path / "off"), "", h1, h2, m, APIX, "off", diameter_a=40.0, directional=False,
                               log=lambda *a: None)
    assert "resolution_regularised_a" not in off and "regularised" not in off["fsc_set"]
    assert off["resolution_corrected_a"] == on["resolution_corrected_a"]
    with open(tmp_path / "off" / "fsc.json", encoding="utf-8") as fh:
        assert "regularised" not in json.load(fh)["curves"]
    monkeypatch.delenv(fscset.REGULARISED_ENV)
    assert "resolution_regularised_a" not in fscset.report_halves(
        str(tmp_path / "off"), "", h1, h2, m, APIX, "", diameter_a=40.0, directional=False, regularised=False,
        log=lambda *a: None)


def test_failure_is_not_fatal(tmp_path, monkeypatch, phantom):
    """A diagnostic: an error in the regularisation leaves the set as it was (no curve, no key) and the job goes on."""
    def boom(*a, **k):
        raise RuntimeError("no")
    monkeypatch.setattr(fscset, "regularised_fsc", boom)
    said = []
    rep = fscset.report_halves(str(tmp_path), "", phantom["h1"], phantom["h2"], phantom["mask"], APIX, "",
                               diameter_a=40.0, directional=False, log=said.append)
    assert "resolution_regularised_a" not in rep and rep["resolution_corrected_a"] > 0
    assert any("skipped" in x for x in said)
