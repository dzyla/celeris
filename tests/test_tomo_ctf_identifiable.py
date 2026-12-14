# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoCtfRefine applies a per-tilt defocus offset only where it is determined: the fit band must pass the tilt's first
CTF zero (inside the first lobe the defocus hardly changes the CTF's shape, and the free amplitude takes the rest), and
each half set's best offset must be confirmed by the other half. Synthetic tilts: particles' spectra = CTF(true
defocus) x their model + noise, scored over the offset grid by the job's own sums (tomo_ctfrefine.offset_sums)."""
import numpy as np
import torch

from celeris import tomo_ctfrefine as tc
from celeris.engine import Optics, ctf_2d, freqs
from celeris.tomo_refine import band_of

OPT = Optics(300.0, 2.7, 0.07)
BOX, APIX = 64, 4.0
BOX_A = BOX * APIX
DF = 35000.0                                    # 3.5 um: first zero at ~26 Å
DELTAS = np.arange(-1500.0, 1500.0 + 1e-6, 50.0)


def _tilt(hi_a, offset=600.0, n=200, signal=0.4, seed=0, noise_only=False):
    """One tilt's sums (D, 4) and its band: n particles at defocus DF in the star, imaged at DF + offset."""
    g = torch.Generator().manual_seed(seed)
    dev = torch.device("cpu")
    band = band_of(BOX, BOX_A, 80.0, hi_a, dev)
    fy, fx = freqs(BOX, dev)
    F = int(band.sum())
    mm = torch.complex(torch.randn(n, F, generator=g), torch.randn(n, F, generator=g))
    p = torch.zeros(n, 6)
    p[:, 0] = p[:, 1] = DF
    p[:, 5] = 1.0
    q = p.clone()
    q[:, :2] += offset
    w = ctf_2d(q, OPT, fy, fx, BOX_A, bfactor=None)[:, band]
    nz = torch.complex(torch.randn(n, F, generator=g), torch.randn(n, F, generator=g))
    x = nz if noise_only else signal * w * mm + nz
    shb = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)[band]).long()
    isig = tc._noise(x, shb, int(shb.max()) + 1)
    h1 = (torch.arange(n) % 2).float()
    acc = tc.offset_sums(x, mm, isig, h1, p, OPT, fy, fx, BOX_A, band, torch.ones(F), DELTAS)
    return acc


def _best(acc):
    cr, pw = acc[:, 0], acc[:, 1]
    sc = np.where(cr > 0, cr ** 2 / (2 * pw), 0.0)
    j = int(np.argmax(sc))
    return DELTAS[j] + tc.parabola(sc, j) * 50.0


def _check(acc):
    return tc.offset_check(acc[:, 0] - acc[:, 2], acc[:, 1] - acc[:, 3], acc[:, 2], acc[:, 3], DELTAS)


def test_first_zero_rule():
    zero = tc.first_zero_a(DF, OPT.wavelength)
    assert 25.5 < zero < 26.8, zero                             # sqrt(0.01969 Å x 35000 Å)
    assert not tc.band_passes_zero(32.7, DF, OPT.wavelength)    # an 80-32.7 Å band at 3.5 um: inside the first lobe
    assert not tc.band_passes_zero(30.0, DF, OPT.wavelength)
    assert tc.band_passes_zero(18.5, DF, OPT.wavelength)
    assert tc.band_passes_zero(25.0, 40000.0, OPT.wavelength) and not tc.band_passes_zero(25.0, 20000.0, OPT.wavelength)


def test_band_inside_the_first_lobe_is_not_determined():
    """At 3.5 um, an 80-32 Å band: the rule refuses it, and the fit it would have made is not confirmed either - the
    profile likelihood has no maximum inside the range (it ran to an edge on real data in 90 % of the tilts)."""
    assert not tc.band_passes_zero(32.0, DF, OPT.wavelength)
    ok, why = _check(_tilt(32.0))
    assert not ok, why


def test_band_past_the_zero_recovers_a_known_offset():
    acc = _tilt(12.0, offset=600.0)
    ok, why = _check(acc)
    assert ok, why
    assert abs(_best(acc) - 600.0) < 60.0, _best(acc)
    acc = _tilt(12.0, offset=-900.0, seed=3)
    assert _check(acc)[0] and abs(_best(acc) + 900.0) < 60.0, _best(acc)


def test_noise_only_tilt_fails_the_held_out_test():
    ok, why = _check(_tilt(12.0, noise_only=True))
    assert not ok and why in ("edge", "held_out", "halves"), why
    passed = sum(_check(_tilt(12.0, noise_only=True, seed=s))[0] for s in range(1, 21))
    assert passed == 0, passed


def test_half_indicator_splits_0_1_and_refuses_one_half():
    """TomoSet.half is 0 / 1 for both sources (an extraction's rlnRandomSubset 1 / 2, a pose job's half 0 / 1, as
    TomoSet.load reads them); a tilt with one half set alone has nothing to confirm with, and 1 / 2 codes are an
    error rather than a silent one-sided split."""
    import pytest
    h = tc.half_indicator(np.array([0, 1, 1, 0, 1]))
    assert h.tolist() == [0, 1, 1, 0, 1] and h.dtype == np.float32
    assert tc.half_indicator(np.zeros(7, int)) is None and tc.half_indicator(np.ones(7, int)) is None
    with pytest.raises(ValueError):
        tc.half_indicator(np.array([1, 2, 2, 1]))


def test_envelope_profile_removes_the_defocus_pull_of_a_steeper_envelope():
    """A tilt whose signal falls faster with frequency than the model's (an extra B of 720 Å^2) at 1.5 um, band 30 -
    8.5 Å: the plain scan's best offset is pulled up (+89 Å); with the envelope profiled out (envelope_profile, the
    job's defocus_envelope) it is back at the true defocus and the profile's B is the tilt's."""
    from celeris.engine import ctf_2d, freqs
    df, B, n = 15000.0, 720.0, 300
    g = torch.Generator().manual_seed(1)
    band = band_of(BOX, BOX_A, 30.0, 8.5, torch.device("cpu"))
    fy, fx = freqs(BOX, torch.device("cpu"))
    F = int(band.sum())
    kk = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    k = kk[band] / BOX_A
    mm = torch.complex(torch.randn(n, F, generator=g), torch.randn(n, F, generator=g))
    p = torch.zeros(n, 6)
    p[:, 0] = p[:, 1] = df
    p[:, 5] = 1.0
    w = ctf_2d(p, OPT, fy, fx, BOX_A, bfactor=None)[:, band]
    x = 0.6 * w * torch.exp(-B * k * k / 4) * mm + \
        torch.complex(torch.randn(n, F, generator=g), torch.randn(n, F, generator=g))
    shb = torch.round(kk[band]).long()
    ns = int(shb.max()) + 1
    isig = tc._noise(x, shb, ns)
    h1 = (torch.arange(n) % 2).float()
    plain = tc.offset_sums(x, mm, isig, h1, p, OPT, fy, fx, BOX_A, band, torch.ones(F), DELTAS)
    shells = tc.offset_sums(x, mm, isig, h1, p, OPT, fy, fx, BOX_A, band, torch.ones(F), DELTAS, shb=shb, ns=ns)
    assert np.allclose(shells.sum(2), plain, rtol=1e-6)
    prof, b_ = tc.envelope_profile(shells, np.arange(ns) / BOX_A)
    assert _best(plain) > 60.0, _best(plain)
    assert abs(_best(prof)) < 25.0 and _check(prof)[0], _best(prof)
    assert abs(b_[np.argmin(np.abs(DELTAS))] - B) < 60.0


def _shifted_tilt(shift_a, offset=600.0, n=200, signal=0.4, seed=0, df=15000.0):
    """One tilt at 1.5 um, band 30 - 8.5 Å, imaged at df + offset, every particle `shift_a` (x, y) Å off its model
    (a tilt alignment shift not yet polished). Returns what TomoCtfRefine's fit holds for the tilt."""
    g = torch.Generator().manual_seed(seed)
    dev = torch.device("cpu")
    band = band_of(BOX, BOX_A, 30.0, 8.5, dev)
    fy, fx = freqs(BOX, dev)
    bh = BOX // 2 + 1
    F = int(band.sum())
    kx = fx[None, :].expand(BOX, bh)[band] / BOX_A
    ky = fy[:, None].expand(BOX, bh)[band] / BOX_A
    mm = torch.complex(torch.randn(n, F, generator=g), torch.randn(n, F, generator=g))
    p = torch.zeros(n, 6)
    p[:, 0] = p[:, 1] = df
    p[:, 5] = 1.0
    q = p.clone()
    q[:, :2] += offset
    w = ctf_2d(q, OPT, fy, fx, BOX_A, bfactor=None)[:, band]
    ph = -2 * np.pi * (kx * shift_a[0] + ky * shift_a[1])       # an image moved by +shift: exp(-2 pi i k t)
    x = signal * w * mm * torch.complex(torch.cos(ph), torch.sin(ph)) + \
        torch.complex(torch.randn(n, F, generator=g), torch.randn(n, F, generator=g))
    shb = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)[band]).long()
    isig = tc._noise(x, shb, int(shb.max()) + 1)
    h1 = (torch.arange(n) % 2).float()
    scan = lambda xx: (tc.offset_sums(xx, mm, isig, h1, p, OPT, fy, fx, BOX_A, band, torch.ones(F), DELTAS),) * 2

    def model(d):
        r = p.clone()
        r[:, :2] += d
        return ctf_2d(r, OPT, fy, fx, BOX_A, bfactor=None)[:, band] * mm
    return dict(x=x, scan=scan, model=model, isig=isig, bix=torch.nonzero(band.reshape(-1)).squeeze(1), kx=kx, ky=ky,
                win=tc.shift_window(BOX, APIX, 20.0), mm=mm, w=w)


def test_tilt_shift_and_its_removal():
    """tilt_shift finds the shift of a tilt's particles against their model with its sign, and shift_spectra undoes
    it; a tilt of noise alone has no significant peak."""
    t = _shifted_tilt((5.0, -3.0), offset=0.0)
    sh, z = tc.tilt_shift(t["x"], t["model"](0.0), t["isig"], t["bix"], BOX, t["win"], APIX)
    assert np.allclose(sh, (5.0, -3.0), atol=0.4) and z > 10, (sh, z)
    back = tc.shift_spectra(t["x"], sh, t["kx"], t["ky"])
    sh0, _ = tc.tilt_shift(back, t["model"](0.0), t["isig"], t["bix"], BOX, t["win"], APIX)
    assert np.abs(sh0).max() < 0.2, sh0
    zs = []
    for seed in range(20):
        t = _shifted_tilt((0.0, 0.0), signal=0.0, seed=seed)
        zs.append(tc.tilt_shift(t["x"], t["model"](0.0), t["isig"], t["bix"], BOX, t["win"], APIX)[1])
    assert sum(z >= tc.NUISANCE_Z for z in zs) <= 1, zs


def test_unpolished_tilt_shift_does_not_read_as_defocus():
    """A tilt whose alignment shift is off (not yet polished), imaged 600 Å from its star defocus: the plain scan's
    correlation carries cos(2 pi k t). At 2.5 Å per axis its best offset is pulled away from 600 Å and the half sets
    confirm it (they share the shift); at 4 Å it runs to the range's edge. With the tilt's own shift taken out first
    (scan_with_shift, the job's shift_range_a) the offset is back in every tilt and the shift is the one put in."""
    def run(sh):
        plain, fixed, shifts, confirmed = [], [], [], 0
        for seed in range(8):
            t = _shifted_tilt((sh, sh), offset=600.0, seed=seed)
            acc = t["scan"](t["x"])[0]
            plain.append(_best(acc))
            confirmed += bool(_check(acc)[0])
            _, acc2, _, found, z = tc.scan_with_shift(t["scan"], t["x"], t["model"], t["isig"], t["bix"], BOX,
                                                      t["win"], APIX, t["kx"], t["ky"], DELTAS)
            assert _check(acc2)[0] and z >= tc.NUISANCE_Z, (sh, seed)
            fixed.append(_best(acc2))
            shifts.append(found)
        rms = lambda v: float(np.sqrt(np.mean((np.array(v) - 600.0) ** 2)))     # noqa: E731
        assert np.abs(np.array(shifts) - sh).max() < 0.3, shifts
        return rms(plain), rms(fixed), confirmed
    plain, fixed, confirmed = run(2.5)
    assert plain > 60.0 and confirmed == 8, (plain, confirmed)       # wrong, and confirmed by the half sets
    assert fixed < 20.0, fixed
    plain, fixed, confirmed = run(4.0)
    assert plain > 1000.0 and fixed < 20.0, (plain, fixed)
    # no shift: the same offsets as the plain scan to a few Å (the peak's sub-pixel position only)
    t = _shifted_tilt((0.0, 0.0), offset=600.0)
    a0 = _best(t["scan"](t["x"])[0])
    a1 = _best(tc.scan_with_shift(t["scan"], t["x"], t["model"], t["isig"], t["bix"], BOX, t["win"], APIX, t["kx"],
                                  t["ky"], DELTAS)[1])
    assert abs(a0 - 600.0) < 60.0 and abs(a1 - a0) < 20.0, (a0, a1)


def test_shift_range_setting_and_older_jobs():
    """New TomoCtfRefine jobs take the tilt's shift out of the scan (shift_range_a 20 Å); a job made before the
    setting runs as it ran (0)."""
    import types
    from celeris.jobspec import settings_of
    job = lambda **p: types.SimpleNamespace(params=p)                     # noqa: E731
    assert tc.TomoCtfRefineSettings().shift_range_a == 20.0
    assert settings_of(job(settings_version=4), tc.TomoCtfRefineSettings).shift_range_a == 0.0
    assert settings_of(job(settings_version=5, shift_range_a=12.0), tc.TomoCtfRefineSettings).shift_range_a == 12.0


def _halves_sums(fsc, seed, n=200, signal=0.0, offset=0.0, deltas=DELTAS, var=True):
    """One tilt's sums as the job makes them with signal_power "halves" (the default): two half-map references with
    FSC `fsc` per frequency, each filtered by sqrt(2 FSC / (1 + FSC)) (references_from_halves), C against the other
    half's and weighted by that filter, P from both; the images CTF(DF + offset) x signal x the true projection +
    noise (noise alone for signal 0)."""
    g = torch.Generator().manual_seed(seed)
    dev = torch.device("cpu")
    band = band_of(BOX, BOX_A, 30.0, 12.0, dev)
    fy, fx = freqs(BOX, dev)
    F = int(band.sum())
    cr = lambda: torch.complex(torch.randn(n, F, generator=g), torch.randn(n, F, generator=g))   # noqa: E731
    S = cr()
    sd = float(np.sqrt((1 - fsc) / fsc))
    f = float(np.sqrt(2 * fsc / (1 + fsc)))
    own, other = f * (S + sd * cr()), f * (S + sd * cr())
    p = torch.zeros(n, 6)
    p[:, 0] = p[:, 1] = DF
    p[:, 5] = 1.0
    q = p.clone()
    q[:, :2] += offset
    x = signal * ctf_2d(q, OPT, fy, fx, BOX_A, bfactor=None)[:, band] * S + cr()
    shb = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)[band]).long()
    isig = tc._noise(x, shb, int(shb.max()) + 1)
    h1 = (torch.arange(n) % 2).float()
    return tc.offset_sums(x, other, isig, h1, p, OPT, fy, fx, BOX_A, band, torch.ones(F), deltas, mo=own,
                          cw=torch.full((F,), f), var=var)


def test_held_out_z_is_standard_noise_with_halves_power():
    """signal_power halves: P(d) = sum w^2 Re(m conj mo) holds no reference noise, C's noise does (C is weighted by the
    references' filter), so z = C / sqrt(P / 2) on noise alone had a standard deviation sqrt(2 / (1 + FSC)): 1.29 at
    the references' FSC 0.2 (measured 1.22, 1.15 at 0.5), and offset_check's z >= 3 was a bar of ~2.3. With the
    variance column (offset_sums var) z = C / sqrt(V / 2) is ~N(0, 1) at every FSC; without a second map V = P."""
    d0 = np.array([0.0])
    for fsc in (0.2, 0.5):
        acc = np.stack([_halves_sums(fsc, s, deltas=d0)[0] for s in range(150)])
        z_new = np.array([tc.held_out_z(a[[0]], a[[4]], 0) for a in acc])
        z_old = np.array([tc.held_out_z(a[[0]], a[[1]], 0) for a in acc])
        assert 0.85 < z_new.std() < 1.1, (fsc, z_new.std())
        assert z_old.std() > 1.1 * z_new.std(), (fsc, z_old.std(), z_new.std())
    assert _tilt(12.0, noise_only=True).shape[1] == 4          # (without var: the four sums as before)


def test_halves_power_still_confirms_a_real_offset():
    """A tilt imaged 600 Å from its star defocus, references at FSC 0.5, signal_power halves: the offset is found and
    confirmed with the corrected z; noise alone is not confirmed."""
    acc = _halves_sums(0.5, 1, signal=0.4, offset=600.0)
    vz = dict(vr_a=acc[:, 4] - acc[:, 5], vr_b=acc[:, 5])
    ok, why = tc.offset_check(acc[:, 0] - acc[:, 2], acc[:, 1] - acc[:, 3], acc[:, 2], acc[:, 3], DELTAS, **vz)
    assert ok, why
    assert abs(_best(acc) - 600.0) < 60.0, _best(acc)
    for s in range(5):
        acc = _halves_sums(0.2, s)
        vz = dict(vr_a=acc[:, 4] - acc[:, 5], vr_b=acc[:, 5])
        assert not tc.offset_check(acc[:, 0] - acc[:, 2], acc[:, 1] - acc[:, 3], acc[:, 2], acc[:, 3], DELTAS,
                                   **vz)[0]


def test_held_out_z_version():
    """TomoCtfRefine jobs made from settings version 6 test with C's own noise variance; older ones as they ran."""
    assert tc.TomoCtfRefineSettings.VERSION >= 6
