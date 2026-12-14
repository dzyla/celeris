# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoPolish tests every tilt's shift with the half sets (tomo_warp.confirm_shift: fitted on each half set alone, the
other half gains against no shift) and records it; with confirm_shifts it applies only the confirmed ones. On the STA
set a second Polish round had written 466 tilts' shifts (median 0.87 Å) while their held-out gain against no shift was
negative. Synthetic tilts on a band of frequencies: a known shift is confirmed and recovered; noise alone is confirmed
rarely, and fit_field(only_confirmed) then returns no correction; a tilt seen by one half set alone is not confirmed.
The job: by default every fitted tilt's shift is written (as before the check), with confirm_shifts only the
confirmed ones, the same values.

    CELERIS_DEVICE=cpu pytest -q tests/test_tomo_polish_confirm.py
"""
import math

import numpy as np
import torch

from celeris import tomo_warp as tw

BOX_A, BOX = 200.0, 48


def _tilt(shift_a, n=40, snr=1.0, seed=0, signal=True):
    """One tilt's TiltTerms: n particles whose images are their model spectra moved by shift_a (Å) plus white noise
    (or noise alone), on the band 40 - 10 Å; s2 = 1."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(BOX) * BOX
    fx = np.arange(BOX // 2 + 1, dtype=float)
    kr = np.hypot(f[:, None], fx[None, :])
    band = (kr >= BOX_A / 40) & (kr <= BOX_A / 10)
    kx = torch.tensor(np.broadcast_to(fx[None, :], band.shape)[band] / BOX_A, dtype=torch.float32)
    ky = torch.tensor(np.broadcast_to(f[:, None], band.shape)[band] / BOX_A, dtype=torch.float32)
    F = int(band.sum())
    m = torch.tensor(rng.standard_normal((n, F)) + 1j * rng.standard_normal((n, F)), dtype=torch.complex64) * snr
    ph = torch.exp(-2j * math.pi * (shift_a[0] * kx + shift_a[1] * ky))
    noise = torch.tensor(rng.standard_normal((n, F)) + 1j * rng.standard_normal((n, F)), dtype=torch.complex64)
    x = (m * ph[None] if signal else 0) + noise
    hw = torch.where(kx == 0, 0.5, 1.0)
    G = x.conj() * m * hw
    P = (m.abs() ** 2 * hw).sum(1)
    xy = rng.uniform(0, 1000, (n, 2))
    half2 = (np.arange(n) % 2).astype(np.float32)
    return tw.TiltTerms(G, P, kx, ky, xy, (1000, 1000)), half2


def test_known_shift_is_confirmed_and_recovered():
    tt, h2 = _tilt((6.0, -4.0), snr=0.3, seed=1)
    ok, gains, why = tw.confirm_shift(tt, h2, 1, 10.0, 20.0)
    assert ok and why == "" and min(gains) > 0, gains
    res = tw.fit_field(tt, tw.holdout_split(h2, 0.2), 2, 10.0, 20.0, half2=h2, confirm=True)
    assert res["confirmed"]
    d = tw.displacements(tt, res["n"], res["V"]).mean(0)
    assert np.abs(d - (6.0, -4.0)).max() < 0.5, d


def test_noise_alone_keeps_its_input():
    """Noise alone: a half's own peak is noise, so the other half gains with probability ~1/2, both ~1/4; a tilt it
    is not confirmed for gets no correction (the job keeps its input shift and warp)."""
    oks = [tw.confirm_shift(*_tilt((0.0, 0.0), seed=s, signal=False), 1, 10.0, 20.0)[0] for s in range(40)]
    assert np.mean(oks) < 0.4, np.mean(oks)
    sigs = [tw.confirm_shift(*_tilt((3.0, 2.0), snr=0.3, seed=s), 1, 10.0, 20.0)[0] for s in range(8)]
    assert all(sigs)
    s = next(s for s in range(40) if not oks[s])
    tt, h2 = _tilt((0.0, 0.0), seed=s, signal=False)
    rec = tw.fit_field(tt, tw.holdout_split(h2, 0.2), 2, 10.0, 20.0, half2=h2, confirm=True)
    assert not rec["confirmed"] and np.any(rec["V"])                        # recorded only: the fit stays
    res = tw.fit_field(tt, tw.holdout_split(h2, 0.2), 2, 10.0, 20.0, half2=h2, confirm=True, only_confirmed=True)
    assert not res["confirmed"] and res["why"] == "no_gain"
    assert res["n"] == 1 and not np.any(res["V"]) and not np.any(res["w"]) and res["dz"] == 0.0
    plain = tw.fit_field(tt, tw.holdout_split(h2, 0.2), 2, 10.0, 20.0)      # (without the check: a shift of noise)
    assert np.any(plain["V"]) and "confirmed" not in plain


def test_one_half_set_alone_is_not_confirmed():
    tt, _ = _tilt((6.0, -4.0), snr=0.3, seed=2)
    ok, gains, why = tw.confirm_shift(tt, None, 1, 10.0, 20.0)
    assert not ok and why == "halves" and gains == []


def test_job_default_applies_every_fit_confirm_shifts_only_confirmed(tmp_path, monkeypatch):
    """TomoPolish (one shift per tilt) on a simulated series with three tilts ~10 Å off: by default every fitted tilt's
    shift is written - the confirmation recorded in polish_confirmed / polish_half_gain and the summary, nothing else
    changed - and the three come back; with confirm_shifts (settings 4: kept = what a random split of the tilt's
    particles confirms, polish_applied) the others keep their input (0), the kept ones get the same shift as by
    default, and the three real errors are kept."""
    import test_tomo_refine as tr
    from celeris import tomojobs
    from celeris.tomo_io import TiltSeriesSet
    monkeypatch.setattr(tr, "APIX", 4.0)
    T = len(tr.TILTS)
    bad = np.array([5, 14, 24])
    serr = np.zeros((T, 2))
    serr[bad] = [[9.0, -6.0], [-7.0, 8.0], [10.0, 4.0]]
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=2, noise=0.5, shift_err=serr, spacing=52, size=288)
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    out = {}
    for on in (False, True):
        j = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(max_res_a=8.5, min_particles=10,
                                                                         confirm_shifts=on, motion=False))
        summ = reg["TomoPolish"].run(P, j)
        t = TiltSeriesSet.load(P, j.id)
        ang = np.asarray(t.tilts["tilt_deg"])
        row = np.array([int(np.argmin(np.abs(ang - a))) for a in tr.TILTS])
        sh = np.c_[t.tilts["polish_dx_a"], t.tilts["polish_dy_a"]][row]
        out[on] = (summ, sh, np.asarray(t.tilts["polish_confirmed"])[row] == 1,
                   np.asarray(t.tilts["polish_applied"])[row] == 1 if on else None)
    (s0, sh0, c0, _), (s1, sh1, c1, k1) = out[False], out[True]
    assert s0["confirm_shifts"] is False and s1["confirm_shifts"] is True
    assert (c0 == c1).all() and c0[bad].all(), c0                     # the same test either way; the real errors pass
    assert np.abs(sh0[bad] + serr[bad]).max() < 2.0, sh0[bad]
    assert s0["tilts_shifted"] == s0["tilts_fitted"] == T, s0           # default: every fitted tilt, as before the check
    assert np.all(np.hypot(*sh0.T) > 0)
    assert s0["shift_not_confirmed"] == int((~c0).sum()) > 0, s0       # (noise tilts left unconfirmed, still applied)
    assert not any("kept their input" in w for w in s0.get("warnings", []))
    assert k1[bad].all(), k1                                          # the real errors are kept
    assert np.allclose(sh1[k1], sh0[k1]) and not np.any(sh1[~k1]), (sh0, sh1)
    assert s1["tilts_shifted"] == int(k1.sum()), s1
    assert (k1.all() or any("kept their input" in w for w in s1["warnings"])), s1


def test_a_round_most_tilts_do_not_confirm_warns():
    """More than half the fitted tilts unconfirmed with a median half gain <= 0: a warning that the per-tilt test
    cannot show the corrections and that the maps are to be compared (not that the round fitted noise: on
    EMPIAR-13735 such a round still improved the map); a round most tilts confirm: none."""
    from types import SimpleNamespace

    from celeris.tomo_ctfrefine import _confirm_summary
    job = SimpleNamespace(name="j")
    fitted = np.ones(10, bool)
    why = np.array([""] * 10, dtype=object)
    conf = np.zeros(10, bool)
    conf[:3] = True
    why[3:] = "no_gain"
    gain = np.r_[np.full(3, 2.0), np.full(7, -0.5)]
    w = _confirm_summary(job, fitted, conf, why, gain, False, log=lambda *a: None)
    assert w["tilts_shifted"] == 10 and w["shift_not_confirmed"] == 7 and w["half_gain_median"] == -0.5
    assert len(w["warnings"]) == 1 and "compare the map" in w["warnings"][0], w
    assert "not expected to help" not in w["warnings"][0] and "does not make it noise" in w["warnings"][0], w
    w = _confirm_summary(job, fitted, ~conf, np.where(~conf, "", "no_gain"), -gain, False, log=lambda *a: None)
    assert "warnings" not in w, w
    w = _confirm_summary(job, fitted, conf, why, gain, True, log=lambda *a: None)
    assert w["tilts_shifted"] == 3 and len(w["warnings"]) == 2, w


def _tilt_gradient(mean_a, grad_a, n=200, snr=1.0, seed=0):
    """As _tilt, each particle moved by mean_a + grad_a (2 x / width - 1) Å along x (a displacement that varies over
    the image), and the half sets split at the median x, as TomoExtract splits them."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(BOX) * BOX
    fx = np.arange(BOX // 2 + 1, dtype=float)
    kr = np.hypot(f[:, None], fx[None, :])
    band = (kr >= BOX_A / 40) & (kr <= BOX_A / 10)
    kx = torch.tensor(np.broadcast_to(fx[None, :], band.shape)[band] / BOX_A, dtype=torch.float32)
    ky = torch.tensor(np.broadcast_to(f[:, None], band.shape)[band] / BOX_A, dtype=torch.float32)
    F = int(band.sum())
    m = torch.tensor(rng.standard_normal((n, F)) + 1j * rng.standard_normal((n, F)), dtype=torch.complex64) * snr
    xy = rng.uniform(0, 1000, (n, 2))
    dx = torch.tensor(mean_a + grad_a * (2 * xy[:, 0] / 1000 - 1), dtype=torch.float32)
    ph = torch.exp(-2j * math.pi * dx[:, None] * kx[None])
    x = m * ph + torch.tensor(rng.standard_normal((n, F)) + 1j * rng.standard_normal((n, F)), dtype=torch.complex64)
    hw = torch.where(kx == 0, 0.5, 1.0)
    h2 = (xy[:, 0] >= np.median(xy[:, 0])).astype(np.float32)
    return tw.TiltTerms(x.conj() * m * hw, (m.abs() ** 2 * hw).sum(1), kx, ky, xy, (1000, 1000)), h2


def test_halves_split_by_position_disagree_where_the_shift_varies_over_the_image():
    """The half sets are split by position (x halves) or by object. A tilt whose particles are displaced by 1 Å plus
    +-3 Å across x: each half set wants its own shift and loses on the other (not confirmed, a strongly negative
    gain), while a random split of the same particles confirms the shift. The summary then says that the displacement
    varies over the image (and suggests a warp grid only to a job without one); on noise alone the random split does not confirm
    either and the old warning stays."""
    from types import SimpleNamespace

    from celeris.tomo_ctfrefine import _confirm_summary
    T = 8
    conf, hg, mg = np.zeros(T, bool), np.zeros(T), np.full(T, np.nan)
    for t in range(T):
        tt, h2 = _tilt_gradient(1.0, 3.0, seed=t)
        ok, g, why = tw.confirm_shift(tt, h2, 1, 10.0, 20.0)
        conf[t], hg[t] = ok, min(g)
        res = tw.fit_field(tt, tw.holdout_split(h2, 0.2), 1, 10.0, 20.0, half2=h2, confirm=True)
        assert res["confirmed"] == ok and ("mixed_gains" in res) == (not ok)
        if not ok:
            mg[t] = min(res["mixed_gains"])
    assert not conf.any() and np.median(hg) < -100, (conf, hg)        # position-split halves: never, and far below 0
    assert (mg > 0).sum() >= T - 1, mg                                # a random split of the same particles: confirmed
    job = SimpleNamespace(name="j")
    why = np.full(T, "no_gain", dtype=object)
    w = _confirm_summary(job, np.ones(T, bool), conf, why, hg, False, log=lambda *a: None, mixed_gain=mg)
    assert w["mixed_split_confirmed"] >= T - 1 and w["mixed_gain_median"] > 0
    assert len(w["warnings"]) == 1 and "varies over the image" in w["warnings"][0], w
    assert "compare the map" not in w["warnings"][0] and "max_grid >= 2" in w["warnings"][0]
    w = _confirm_summary(job, np.ones(T, bool), conf, why, hg, False, log=lambda *a: None, mixed_gain=mg, warp=True)
    assert "varies over the image" in w["warnings"][0] and "max_grid" not in w["warnings"][0], w   # (has a warp)
    # noise alone: neither split confirms most tilts, the old warning
    conf, hg, mg = np.zeros(20, bool), np.zeros(20), np.full(20, np.nan)
    for t in range(20):
        tt, h2 = _tilt((0.0, 0.0), seed=t, signal=False)
        conf[t], g, _ = tw.confirm_shift(tt, h2, 1, 10.0, 20.0)
        hg[t] = min(g)
        if not conf[t]:
            mg[t] = min(tw.confirm_shift(tt, tw.mixed_split(len(tt.xy)), 1, 10.0, 20.0)[1])
    w = _confirm_summary(job, np.ones(20, bool), conf, np.where(conf, "", "no_gain"), hg, False,
                         log=lambda *a: None, mixed_gain=mg)
    assert w["mixed_split_confirmed"] <= 0.5 * int((~conf).sum()), w
    assert any("compare the map" in x for x in w["warnings"]), w
    assert tw.mixed_split(3) is None and tw.mixed_split(10).sum() == 5


def test_confirm_shifts_keeps_what_a_random_split_confirms():
    """confirm_shifts since settings 4: a tilt displaced 1 Å plus +-3 Å across x, half sets split at the median x.
    The half-set test fails (recorded: confirmed False), and the version-3 rule drops the correction; with random_split
    the same test on a random half of the tilt's particles confirms it and the field stays. Noise alone: dropped
    either way in most tilts. Jobs made before version 4 keep the half-set rule (random_split_rule)."""
    from types import SimpleNamespace

    from celeris.tomo_ctfrefine import TomoPolishSettings, random_split_rule
    kept_old = kept_new = 0
    for t in range(6):
        tt, h2 = _tilt_gradient(1.0, 3.0, seed=t)
        ho = tw.holdout_split(h2, 0.2)
        old = tw.fit_field(tt, ho, 1, 10.0, 20.0, half2=h2, confirm=True, only_confirmed=True)
        new = tw.fit_field(tt, ho, 1, 10.0, 20.0, half2=h2, confirm=True, only_confirmed=True, random_split=True)
        assert not new["confirmed"] and not old["confirmed"]            # (the half-set record is the same)
        assert len(new["mixed_gains"]) == 2
        kept_old += bool(np.any(old["V"]))
        kept_new += bool(new["applied"] and np.any(new["V"]))
    assert kept_old == 0 and kept_new >= 5, (kept_old, kept_new)
    noise_kept = 0
    for t in range(20):
        tt, h2 = _tilt((0.0, 0.0), seed=t, signal=False)
        r = tw.fit_field(tt, tw.holdout_split(h2, 0.2), 1, 10.0, 20.0, half2=h2, confirm=True, only_confirmed=True,
                         random_split=True)
        noise_kept += bool(r["applied"])
    assert noise_kept <= 8, noise_kept
    on = TomoPolishSettings(confirm_shifts=True)
    assert TomoPolishSettings.VERSION >= 4
    assert random_split_rule(SimpleNamespace(params=dict(settings_version=4)), on)
    assert not random_split_rule(SimpleNamespace(params=dict(settings_version=3)), on)
    assert not random_split_rule(SimpleNamespace(params=dict(settings_version=4)), TomoPolishSettings())
