# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What a mask does to the half-map FSC past the resolution (CPU, seconds):

  - synthetic halves = a lumpy particle (its power falls smoothly with resolution) + independent white noise to
    Nyquist, and a sharp (binary) or soft mask off the box centre that cuts through the particle: the tight-mask FSC
    stays high where the halves share no signal (the mask spreads their low-resolution signal there), the corrected
    one (phase randomisation) is noise around 0 there - finite, no NaN - and no "rises again" warning;
  - half maps empty past a shell (a refinement's halves that stopped at 1.3 x its resolution, as a LocalRefine of
    our D2 set): measured to Nyquist, its tight / loose curves climbed (the mask's leakage only); the reported set now
    ends every curve after the last shell with data, all at the same shell;
  - the warning for a corrected curve that comes back up past its crossing;
  - refine_particles' last reconstruction fills every shell to Nyquist (FINAL_TO_NYQUIST), the map it returns keeps
    the iterations' band;
  - LocalRefine's working box from a reference whose MRC header pixel size is float32 (1.3200000525 for 1.32): the
    input box, not 2 voxels more;
  - a corrected FSC that dips just past k_r (a tight mask cut into strong density: the randomised halves' FSC near 1
    there) sets neither the FSC 0.5 nor the directional FSC's band (maputil.conditioned); a dip there below 0.143 that
    the measured shells after it leave again is bridged in the curve itself (maputil.bridge_dip), so it sets neither the
    headline 0.143 nor a refinement's alignment band; a fall that the measured shells confirm stays;
  - halves that share only a 15 A low-pass under strong noise (unmasked FSC below 0.8 everywhere, so RELION's
    correction randomises from shell 1-6 and never removes the shared shells' leakage): with abinitio.LEAK_TH's
    second correction a 3 % mask reports no shell past the unmasked crossing (RELION's alone: 13.3 A for 16.0 A).

    pytest -q tests/test_fsc_leakage.py
"""
import numpy as np
import torch

from celeris import abinitio as ab, fscset
from celeris.maputil import kgrid3
from celeris.sharpen import content_end
from celeris.subtract import fov_box


def _particle(n=96, seed=0, n_blobs=200, spread=9.0, width=1.5):
    rng = np.random.default_rng(seed)
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((n, n, n))
    for _ in range(n_blobs):
        c = rng.normal(0, spread, 3)
        vol += np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * width ** 2))
    s = torch.as_tensor(vol / vol.std(), dtype=torch.float32)
    return s, (torch.as_tensor(x), torch.as_tensor(y), torch.as_tensor(z))


def _shell_power(v):
    n = v.shape[0]
    kk = torch.round(kgrid3(n, "cpu")).long().clamp(max=n // 2).reshape(-1)
    p = torch.zeros(n // 2 + 1).index_add_(0, kk, (torch.fft.rfftn(v).abs() ** 2).reshape(-1))
    return (p / torch.bincount(kk, minlength=n // 2 + 1).clamp_min(1)).numpy()


def _halves(sig=0.6, n=96, k_sig=20):
    """Halves sharing the particle's signal to shell k_sig (nothing past it), each with its own white noise to
    Nyquist; at k_sig the unmasked FSC is still ~0.9 (RELION's randomisation starts past it, at 0.8), and the power
    falls there less than content_end's 30-fold (data to Nyquist)."""
    s, xyz = _particle(n, width=1.0)
    s = torch.fft.irfftn(torch.fft.rfftn(s) * (kgrid3(n, "cpu") <= k_sig), s=s.shape)
    n1 = sig * torch.randn(s.shape, generator=torch.Generator().manual_seed(1))
    n2 = sig * torch.randn(s.shape, generator=torch.Generator().manual_seed(2))
    return s + n1, s + n2, xyz, k_sig


def _masks(xyz, n=96):
    x, y, z = xyz
    r = torch.sqrt(((x - 10) ** 2 + y ** 2 + z ** 2).float())
    sharp = (r <= 14).float()                                       # binary ball 10 px off the centre, cutting density
    soft = torch.roll(ab.sphere_mask(n, 12, 3, "cpu"), shifts=(0, 0, 10), dims=(0, 1, 2))
    return dict(sharp=sharp, soft=soft)


def test_corrected_fsc_is_noise_past_the_resolution():
    n, apix = 96, 2.0
    h1, h2, xyz, k_sig = _halves()
    assert fscset.content_shell(h1, h2) == n // 2                  # noise to Nyquist: data in every shell
    for name, m in _masks(xyz, n).items():
        cv = fscset.fsc_set(h1, h2, m, apix, diameter_a=80.0)
        for k, v in cv.items():
            assert np.isfinite(v).all(), (name, k)                 # every shell has a value
        k0 = k_sig + 2                                             # (the first randomised shells: see the docstring of
        c, t = cv["corrected"][k0:], cv["tight"][k0:]              # abinitio.corrected_masked_fsc)
        run = np.convolve(c, np.ones(5) / 5, mode="valid")
        assert abs(c.mean()) < 0.02 and np.abs(run).max() < 0.06, (name, c.mean(), np.abs(run).max())
        # the mask's own correlation was there to remove: the uncorrected tight curve stays above 0 past k_sig
        assert t.mean() > (0.3 if name == "sharp" else 0.05), (name, t.mean())
        res = fscset.resolutions(cv, n * apix)
        assert abs(res["resolution_corrected_a"] - n * apix / k_sig) < 0.15 * n * apix / k_sig, (name, res)
        w = fscset.set_warnings(res, cv, n * apix)
        assert not any("rises again" in x for x in w), (name, w)


def test_curves_end_where_the_half_maps_do():
    """Half maps band-limited to shell kb (nothing past it), a soft mask off the centre cutting the particle: measured
    over every shell the tight / loose curves climb past kb from leakage alone; the set reports no shell past kb, in
    any curve, and every curve has its values up to there."""
    n, apix = 96, 2.0
    h1, h2, xyz, _ = _halves()
    kb = 30
    keep = (kgrid3(n, "cpu") <= kb).float()
    b1, b2 = (torch.fft.irfftn(torch.fft.rfftn(h) * keep, s=h.shape) for h in (h1, h2))
    m = _masks(xyz, n)["soft"]
    k_end = fscset.content_shell(b1, b2)
    assert abs(k_end - kb) <= 1, k_end
    old = fscset.fsc_set(b1, b2, m, apix, diameter_a=80.0, k_end=n // 2)       # measured to Nyquist (as before)
    tail = slice(kb + 4, n // 2 + 1)
    assert max(old["tight"][tail].mean(), old["loose"][tail].mean()) > 0.1, (old["tight"][tail].mean(),
                                                                              old["loose"][tail].mean())
    cv = fscset.fsc_set(b1, b2, m, apix, diameter_a=80.0)
    for k, v in cv.items():
        assert np.isfinite(v[:k_end + 1]).all() and np.isnan(v[k_end + 1:]).all(), k
    # the resolutions read the curves as before inside the data
    r_old, r_new = fscset.resolutions(old, n * apix), fscset.resolutions(cv, n * apix)
    assert r_new["resolution_corrected_a"] == r_old["resolution_corrected_a"], (r_old, r_new)


def _ctf_noise_halves(n=96, k0=18.0, eps=0.01):
    """Halves = the particle + noise whose power peaks at the zeros of one CTF, c(k) = sin(pi (k / k0)^2), as
    1 / (c^2 + eps): a reconstruction from images of nearly one defocus (a tomography set: each tilt series' tilts at
    about one defocus, the series alike) is noisiest where the CTF of every image is near zero. Between the first
    zero (shell k0) and the next CTF maximum (shell k0 sqrt(1.5), 4 shells further) the noise power falls 1 / eps-fold,
    then rises again at every later zero; data in every shell to Nyquist."""
    s, xyz = _particle(n, width=1.0)
    kk = kgrid3(n, "cpu")
    shape = 1 / torch.sqrt(torch.sin(np.pi * (kk / k0) ** 2) ** 2 + eps)
    out = []
    for seed in (1, 2):
        w = torch.randn(s.shape, generator=torch.Generator().manual_seed(seed))
        nz = torch.fft.irfftn(torch.fft.rfftn(w) * shape, s=s.shape)
        out.append(s + 0.2 * nz)
    return out[0], out[1], xyz


def test_noise_peaks_at_ctf_zeros_are_not_a_band_edge():
    """The noise of halves reconstructed to Nyquist from images of nearly one defocus falls ~100-fold within 4 shells
    past the first CTF zero and comes back at the next one: that is no band edge (TomoRefine3D jobs on a tube set,
    box 162 at 2.97 A: the halves' difference fell 33-fold from shell 18 to 22 and rose 10-fold by shell 26; every
    curve and the sharpening's Guinier fit stopped at shell 21, 22.9 A, while the corrected FSC crossed 0.143 at
    shell 53). The same halves band-limited to a shell past those zeros end there."""
    n, apix = 96, 2.0
    h1, h2, xyz = _ctf_noise_halves(n)
    d = _shell_power(h1 - h2)
    assert d[22] < 0.03 * d[18] and d[26] > 0.3 * d[18]           # the case: a fall at the first zero, then back up
    assert fscset.content_shell(h1, h2) == n // 2
    cv = fscset.fsc_set(h1, h2, _masks(xyz, n)["soft"], apix, diameter_a=80.0)
    for k, v in cv.items():
        assert np.isfinite(v).all(), k
    kb = 40
    keep = (kgrid3(n, "cpu") <= kb).float()
    b1, b2 = (torch.fft.irfftn(torch.fft.rfftn(h) * keep, s=h.shape) for h in (h1, h2))
    assert abs(fscset.content_shell(b1, b2) - kb) <= 1, fscset.content_shell(b1, b2)


def test_rise_warning():
    box_a, k = 192.0, np.arange(49)
    flat = np.clip(1.2 - k / 20, 0, 1) + 0.01 * np.sin(k)          # crosses 0.143 near shell 21, then ~0
    res = fscset.resolutions(dict(corrected=flat, loose=flat), box_a)
    assert fscset.set_warnings(res, dict(corrected=flat, loose=flat), box_a) == []
    up = flat.copy()
    up[35:] = 0.4                                                   # comes back up past the crossing
    w = fscset.set_warnings(res, dict(corrected=up, loose=flat), box_a)
    assert len(w) == 1 and "corrected FSC rises again" in w[0], w
    w = fscset.set_warnings(res, dict(corrected=flat, loose=up), box_a)
    assert len(w) == 1 and "loose FSC rises again" in w[0], w
    # a curve that stops (NaN) after its data is read up to there
    cut = flat.copy()
    cut[30:] = np.nan
    assert fscset.rise_after_crossing(cut)[0] < 0.05


def test_fov_box_reads_float32_headers():
    assert fov_box(288, float(np.float32(1.32)), 1.32) == 288      # 1.3200000525: the same pixel size, the same box
    assert fov_box(288, 1.32, float(np.float32(1.32))) == 288
    assert fov_box(289, 1.32, 1.32) == 290                          # odd boxes round up to even
    assert fov_box(256, 1.5, 1.32) == 292                           # 290.9 voxels


class _Loaded:
    """What refine_particles reads of a loaded Classifier2D (as tests/test_localrefine.py)."""

    def __init__(self, x, ctf_p, optics, apix, diameter_a):
        from types import SimpleNamespace
        b = x.shape[-1]
        self.dev, self.bmax, self.box_a = torch.device("cpu"), b, b * apix
        self.ctf_p, self.optics = ctf_p, optics
        self.p = SimpleNamespace(diameter_a=diameter_a, image_mask_a=0.0)
        self.radius_a = diameter_a / 2
        self.X = torch.fft.rfft2(x, norm="forward")

    def _fetch(self, idx, dev, b):
        return self.X[torch.as_tensor(idx)].to(dev)

    _fetch_align = _fetch


def test_final_reconstruction_reaches_nyquist(monkeypatch):
    from celeris.engine import Optics, ctf_2d, freqs
    b, apix, n = 48, 2.5, 200
    box_a = b * apix
    s, _ = _particle(b, seed=3, n_blobs=40, spread=6.0)
    V = ab.Volume(b, "cpu")
    V.set_real(s)
    g = torch.Generator().manual_seed(5)
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360 - 180,
                           torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                           torch.rand(n, generator=g) * 360 - 180).float()
    fy, fx = freqs(b, "cpu")
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = 15000.0
    ctf_p[:, 5] = 1
    optics = Optics(300.0, 2.7, 0.1)
    x = torch.fft.irfft2(V.project(A) * ctf_2d(ctf_p, optics, fy, fx, box_a), s=(b, b), norm="forward")
    x = x / x.std() + 1.0 * torch.randn(x.shape, generator=torch.Generator().manual_seed(6))
    clf = _Loaded(x, ctf_p, optics, apix, diameter_a=70.0)
    kk = kgrid3(b, "cpu")
    out = {}
    for full in (False, True):
        monkeypatch.setattr(ab, "FINAL_TO_NYQUIST", full)
        maps, *_, vols = ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [s], n_iter=1,
                                             res_start=15.0, step_start=2.0, step_min=2.0, max_angle=4.0,
                                             max_shift=2.0, log=lambda *a: None)
        h1 = vols[0][0].real()
        band = ab.refine_particles.last_kband[0]
        assert band < b / 2 - 4, band                                  # the iterations stop well short of Nyquist
        out[full] = (content_end(h1, kk), ab.refine_particles.last_kmax[0], maps[0], band)
    assert out[False][0] <= out[False][3] + 3 and out[False][1] == out[False][3], out[False][:2]
    assert out[True][0] >= b // 2 - 1 and out[True][1] == b / 2 - 1, out[True][:2]
    # the returned map keeps the iterations' band (FSC weights stop there): nothing past it either way
    pm = _shell_power(out[True][2])
    assert pm[int(out[True][3]) + 3:].max() < 1e-3 * pm[2:int(out[True][3])].mean()


def _dipped():
    """A corrected FSC falling smoothly to 0.143 at shell 40 (of 64), with a dip to 0.10 / 0.35 / 0.45 at shells
    k_r + 1..3 where the randomised halves' FSC is 0.83 / 0.76 / 0.70 (as a Refine3D's custom mask, 1.6 % of the box)."""
    n, k_r = 65, 14
    k = np.arange(n, dtype=float)
    f = 1 - (1 - 0.143) * (k / 40) ** 2
    f_r = np.where(k >= k_r, 0.9 * np.exp(-(k - k_r) / 12), f)
    f_true = f.copy()
    f[k_r + 1:k_r + 4] = [0.10, 0.35, 0.45]
    return f, f_true, f_r, k_r


def test_conditioned_curve_skips_the_dip():
    from celeris.maputil import conditioned, fsc_crossing, resolution_from_fsc
    f, f_true, f_r, k_r = _dipped()
    c = conditioned(f, f_r, k_r)
    assert fsc_crossing(f, 0.5) < k_r + 1                                     # the dip: FSC 0.5 at shell 15
    assert abs(fsc_crossing(c, 0.5) - fsc_crossing(f_true, 0.5)) < 0.2         # the curve's own crossing
    assert resolution_from_fsc(c, 100.0, 0.143) == resolution_from_fsc(f_true, 100.0, 0.143)
    assert np.array_equal(c[:k_r + 1], f[:k_r + 1]) and np.array_equal(c[k_r + 4:], f[k_r + 4:])
    assert np.array_equal(conditioned(f, None, None), f)
    tail = f_r.copy()
    tail[k_r + 1:] = 0.9                                                       # never measurable: left as it is
    assert np.array_equal(conditioned(f, tail, k_r), f)


def test_directional_band_ignores_the_dip():
    """The directional FSC's band (half the global crossing to it) and global crossings come from the conditioned
    curve: with the dip they were shells 7 - 15 (cones' noise amplified 10-20 x there) and the map "not measured"."""
    from celeris import diagnostics as dg
    from celeris.maputil import fsc_crossing
    f, f_true, f_r, k_r = _dipped()
    n_c, nsh = 40, len(f)
    rng = np.random.default_rng(0)
    u = rng.normal(size=(n_c, 3))
    out = dict(directions=u / np.linalg.norm(u, axis=1, keepdims=True), fsc=np.tile(f_true, (n_c, 1)), fsc_global=f,
               shells=nsh, box_a=128 * 1.32, apix=1.32, half_angle_deg=20.0, k_r=k_r,
               counts=np.tile(np.maximum(1.0, 0.06 * 2 * np.pi * np.arange(nsh) ** 2), (n_c, 1)) * 40,
               fsc_random=np.tile(f_r, (n_c, 1)), fsc_random_global=f_r, mask_share=0.0164)
    d = dg.directional_numbers(dict(out), (0.143, 0.5))
    assert d["band_shells"] == [20, 40] and d["status"] == "measured", (d["band_shells"], d["status"])
    assert abs(d["global_res_a"][0.5] - out["box_a"] / fsc_crossing(f_true, 0.5)) < 0.05
    old = dict(out, fsc_random_global=None, fsc_random=None)                   # (files without f_r: as written)
    assert dg.directional_numbers(old, (0.143, 0.5))["band_shells"] == [7, 15]


def test_bridge_dip_on_curves():
    """maputil.bridge_dip: a dip below 0.143 in the shells right past k_r where f_r >= F_R_SKIP, followed by measured
    shells above 0.143, is bridged (the 0.143 crossing of either rule = the undipped curve's); a dip that stays above
    0.143, a fall that the measured shells confirm, and a curve without f_r are left as they are."""
    from celeris.maputil import bridge_dip, resolution_from_fsc
    f, f_true, f_r, k_r = _dipped()
    c, span = bridge_dip(f, f_r, k_r, rule=1)
    # rule 2 (the default): never bridged, the dip flagged (the high-passed curve only recorded beside it)
    from celeris.maputil import TIGHT_MASK
    info = {}
    c2, span2 = bridge_dip(f, f_r, k_r, f_hp=np.full(len(f), 0.8), info=info)
    assert span2 is None and np.array_equal(c2, f) and info["status"] == TIGHT_MASK and info["span"] == list(span)
    assert span == (k_r + 1, k_r + 3)                                         # f_r 0.83 / 0.76 / 0.70, then 0.65
    assert np.array_equal(c[:k_r + 1], f[:k_r + 1]) and np.array_equal(c[k_r + 4:], f[k_r + 4:])
    assert (c[k_r + 1:k_r + 4] > 0.5).all()                                   # the line from shell k_r to k_r + 4
    for rule in ("relion", "first_below"):
        assert resolution_from_fsc(f, 100.0, rule=rule) >= 100.0 / (k_r + 1)  # the dip read as the resolution
        assert resolution_from_fsc(c, 100.0, rule=rule) == resolution_from_fsc(f_true, 100.0, rule=rule)
    shallow = f.copy()
    shallow[k_r + 1] = 0.18                                                   # above 0.143: as computed
    assert bridge_dip(shallow, f_r, k_r, rule=1)[1] is None
    fall = f.copy()
    fall[k_r + 1:] = np.linspace(0.10, 0.0, len(f) - k_r - 1)                 # a true fall right past k_r: kept
    assert bridge_dip(fall, f_r, k_r, rule=1)[1] is None
    once = f.copy()
    once[k_r + 5] = 0.05                                                      # back above 0.143 for one shell only
    assert bridge_dip(once, f_r, k_r, rule=1)[1] is None
    assert bridge_dip(f, None, None, rule=1)[1] is None and bridge_dip(f, f_r, None, rule=1)[1] is None


def test_corrected_fsc_bridges_a_tight_mask_dip(monkeypatch):
    """A tight soft mask (1.5 % of the box, off-centre, cutting a lumpy particle) on halves whose unmasked FSC falls
    below 0.8 at shell 5 (solvent noise): the correction dips to ~0.11 two shells past k_r, where f_r is ~0.93 and the
    masked FSC of the halves high-passed at k_r (no leakage from the intact shells) is above 0.8. Unbridged, that shell
    was the 0.143 crossing (shell 7 of 64); bridged, the crossing is within a shell of the high-passed curve's, every
    shell outside the bridge is as computed, the job's FSC set notes it, and bridge=False gives the curve as before.
    (FSC bridge rule 1, the rule of jobs of earlier versions; rule 2: tests/test_fsc_bridge_rule.py.)"""
    from celeris import maputil
    monkeypatch.setattr(maputil, "BRIDGE_RULE", 1)
    monkeypatch.setattr(maputil, "FSC_LEAKAGE", 0)           # (and no leakage correction: such jobs have none)
    from celeris.maputil import bridged_shells, fsc_crossing, resolution_from_fsc
    n = 64
    s, (x, y, z) = _particle(n, seed=0, n_blobs=300, spread=5.0, width=1.5)
    h1 = s + 4.0 * torch.randn(s.shape, generator=torch.Generator().manual_seed(1))
    h2 = s + 4.0 * torch.randn(s.shape, generator=torch.Generator().manual_seed(2))
    r = torch.sqrt(((x - 3) ** 2 + y ** 2 + z ** 2).float())
    m = ((9 + 1.5 - r) / 1.5).clamp(0, 1)
    assert 0.01 < float(m.mean()) < 0.02
    raw, f_m, f_r, _, k_r = ab.corrected_masked_fsc(h1, h2, m, parts=True, bridge=False)
    f = ab.corrected_masked_fsc(h1, h2, m)
    raw, f, f_m, f_r = (v.numpy().astype(np.float64) for v in (raw, f, f_m, f_r))
    assert k_r == 5
    hp = kgrid3(n, "cpu").round() >= k_r
    cut = lambda v: torch.fft.irfftn(torch.fft.rfftn(v) * hp, s=v.shape)
    f_hp = ab.fsc_maps(cut(h1) * m, cut(h2) * m).numpy()
    dip = k_r + 1 + int(np.argmin(raw[k_r + 1:k_r + 4]))
    assert raw[dip] < 0.143 and f_r[dip] > 0.66 and f_hp[dip] > 0.8, (raw[k_r:k_r + 6], f_r[k_r:k_r + 6])
    assert int(round(fsc_crossing(raw))) <= dip                               # the dip was the crossing
    sh = bridged_shells(f, f_m, f_r)
    assert sh and sh[0] == k_r + 1 and dip in sh
    keep = np.ones(len(f), bool)
    keep[sh] = False
    assert np.array_equal(f[keep], raw[keep]) and (f[sh] > 0.5).all()
    assert abs(fsc_crossing(f) - fsc_crossing(f_hp)) <= 1.0, (fsc_crossing(f), fsc_crossing(f_hp))
    for rule in ("relion", "first_below"):
        assert resolution_from_fsc(f, n * 2.0, rule=rule) < 0.5 * resolution_from_fsc(raw, n * 2.0, rule=rule)
    w = fscset.set_warnings({}, dict(corrected=f, tight=f_m, randomised=f_r), n * 2.0)
    assert any("bridged" in x for x in w), w
    assert not any("were bridged" in x for x in fscset.set_warnings({}, dict(corrected=raw, tight=f_m, randomised=f_r),
                                                                n * 2.0))
    # a refinement hands its own corrected curve to the FSC set: the note comes from a correction made there
    cv = fscset.fsc_set(h1, h2, m, 2.0, diameter_a=40.0, corrected=torch.as_tensor(f), bridge_note=True, bridged=sh)
    assert cv.pop("_bridged") == sh and "randomised" not in cv
    assert "_bridged" not in fscset.fsc_set(h1, h2, m, 2.0, diameter_a=40.0, corrected=torch.as_tensor(f))


def _dip_case():
    """test_corrected_fsc_bridges_a_tight_mask_dip's halves and tight mask (a dip right past k_r that is bridged)."""
    n = 64
    s, (x, y, z) = _particle(n, seed=0, n_blobs=300, spread=5.0, width=1.5)
    h1 = s + 4.0 * torch.randn(s.shape, generator=torch.Generator().manual_seed(1))
    h2 = s + 4.0 * torch.randn(s.shape, generator=torch.Generator().manual_seed(2))
    r = torch.sqrt(((x - 3) ** 2 + y ** 2 + z ** 2).float())
    return n, h1, h2, ((9 + 1.5 - r) / 1.5).clamp(0, 1)


def test_bridge_note_only_for_the_curve_that_was_bridged(tmp_path, monkeypatch):
    """A job's own corrected curve: the note says its shells "were bridged" only from the metadata of the calculation
    that made it (bridged=); without it the correction made here is a separate check and the note says nothing about
    the reported curve - whether it was made with bridge=False, from the default or from another randomisation shell.
    (FSC bridge rule 1.)"""
    from celeris import maputil
    monkeypatch.setattr(maputil, "BRIDGE_RULE", 1)
    monkeypatch.setattr(maputil, "FSC_LEAKAGE", 0)           # (and no leakage correction: such jobs have none)
    from celeris.maputil import bridged_shells
    n, h1, h2, m = _dip_case()
    raw = ab.corrected_masked_fsc(h1, h2, m, bridge=False)
    f4, fm4, fr4, _, _ = ab.corrected_masked_fsc(h1, h2, m, k_r=4, parts=True)        # another randomisation shell
    sh4 = bridged_shells(f4, fm4, fr4)
    assert sh4                                                                         # it bridged shells too
    for curve in (raw.numpy(), f4.numpy()):         # curves without their decision (arrays): a separate check
        cv = fscset.fsc_set(h1, h2, m, 2.0, diameter_a=40.0, corrected=curve, bridge_note=True)
        assert "_bridged" not in cv and cv.pop("_bridged_diagnostic")
        rep = fscset.report_halves(str(tmp_path), "x_", h1, h2, m, 2.0, diameter_a=40.0, corrected=curve,
                                   directional=False, regularised=False, log=lambda *a: None)
        assert not any("were bridged" in w or "not bridged" in w for w in rep["warnings"]), rep["warnings"]
        assert any("a separate check" in w for w in rep["warnings"]), rep["warnings"]
    # a curve that carries its decision (corrected_masked_fsc's fsc_info): its own note, no correction made here
    assert ab.fsc_info_of(f4)["status"] == "bridged" and ab.fsc_info_of(raw)["status"] is None
    rep = fscset.report_halves(str(tmp_path), "f4_", h1, h2, m, 2.0, diameter_a=40.0, corrected=f4,
                               directional=False, regularised=False, log=lambda *a: None)
    assert any("were bridged" in w for w in rep["warnings"]) and rep["fsc_dip"]["status"] == "bridged"
    cv = fscset.fsc_set(h1, h2, m, 2.0, diameter_a=40.0, corrected=f4.numpy(), bridge_note=True, bridged=sh4)
    assert cv.pop("_bridged") == sh4 and "_bridged_diagnostic" not in cv
    rep = fscset.report_halves(str(tmp_path), "own_", h1, h2, m, 2.0, diameter_a=40.0, corrected=f4, bridged=sh4,
                               directional=False, regularised=False, log=lambda *a: None)
    assert any("were bridged" in w for w in rep["warnings"]), rep["warnings"]
    rep = fscset.report_halves(str(tmp_path), "none_", h1, h2, m, 2.0, diameter_a=40.0, corrected=raw, bridged=[],
                               directional=False, regularised=False, log=lambda *a: None)
    assert not any("bridged" in w or "separate check" in w for w in rep["warnings"]), rep["warnings"]


def test_cpu_fallback_keeps_the_bridge_choice(monkeypatch):
    """corrected_masked_fsc on a GPU without room runs on the CPU with the same arguments - bridge=False too - and
    the curve keeps its bridge decision (fsc_info)."""
    n, h1, h2, m = _dip_case()
    want = {br: ab.corrected_masked_fsc(h1, h2, m, bridge=br) for br in (1, False)}
    assert not torch.allclose(want[1], want[False])             # the case bridges (rule 1)
    calls = []

    def first_is_gpu(d):            # the first call (the outer one) sees a "GPU", the CPU rerun the CPU
        calls.append(d)
        return len(calls) == 1
    for br in (1, False):
        calls.clear()
        monkeypatch.setattr(ab.gpu, "is_gpu", first_is_gpu)
        monkeypatch.setattr(ab, "_free", lambda d: 0.0)
        got = ab.corrected_masked_fsc(h1, h2, m, bridge=br)
        monkeypatch.undo()
        assert len(calls) >= 2 and torch.allclose(got, want[br]), br
        assert ab.fsc_info_of(got)["rule"] == (1 if br else 0)


def test_leakage_of_shared_low_resolution_is_corrected(monkeypatch):
    from celeris.maputil import resolution_from_fsc
    n, apix = 64, 2.5
    s, (x, y, z) = _particle(n, spread=5.5)
    low = torch.fft.irfftn(torch.fft.rfftn(s) * (kgrid3(n, torch.device("cpu")) <= n * apix / 15.0), s=s.shape)
    r = torch.sqrt(x.float() ** 2 + y.float() ** 2 + z.float() ** 2)
    mask = (1 / (1 + torch.exp(r - n * (0.03 * 3 / (4 * np.pi)) ** (1 / 3)))).float()
    g = torch.Generator().manual_seed(1)
    h1, h2 = (low + 2.0 * float(low.std()) * torch.randn(s.shape, generator=g) for _ in range(2))
    f_un = ab.corrected_masked_fsc(h1, h2, mask, parts=True)[3]
    un = resolution_from_fsc(f_un, n * apix)
    info = {}
    f = ab.corrected_masked_fsc(h1, h2, mask, info=info)
    assert info["leak_k"] > info["k_r"] + 1 and info["leak_shells"] > 0, info
    assert resolution_from_fsc(f, n * apix) >= un - 1e-6, (resolution_from_fsc(f, n * apix), un)
    monkeypatch.setenv("CELERIS_FSC_LEAKAGE", "0")       # RELION's correction alone (jobs before it): past the band
    assert resolution_from_fsc(ab.corrected_masked_fsc(h1, h2, mask), n * apix) < un - 1.0


def test_leakage_correction_keeps_a_first_shell_dip():
    # a curve whose first randomised shell dips under 0.143 and the next two leave it again: that shell is not taken
    f2 = torch.tensor([0.9, 0.5, 0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.05, 0.02])
    want = [False] * 10
    want[2] = True                          # at k_l: the first randomised shell's dip; the same shape further out
    assert ab.leak_dip(f2, 2).tolist() == want      # (shell 5) is taken: no bridge
    assert ab.leak_dip(f2, 5)[5] and not ab.leak_dip(f2, 5)[2]
    for v in (1, 2):                        # (both versions of the correction)
        assert ab.leak_dip(f2, 2, v).tolist() == want and ab.leak_dip(f2, 5, v)[5]


def _two_shell_dip(k_l=43, n=60):
    """The second correction's curve of a reference half-map pair in a tight mask (k_l 43): 0.037 and 0.139 at k_l and
    k_l + 1, then 0.186 and more - a dip of the first randomised shells spanning both."""
    f2 = torch.full((n,), 0.3)
    f2[:k_l] = torch.linspace(0.95, 0.3, k_l)
    f2[k_l], f2[k_l + 1], f2[k_l + 2] = 0.037, 0.139, 0.186
    return f2


def test_leakage_correction_skips_a_two_shell_dip(monkeypatch):
    # version 2 (the default): both dip shells are left out; version 1 (jobs that stored it) judged each
    # shell by its own next two and took the first one (0.037: the curve read the crossing at k_l, 9.65 A for 7.80 A).
    # Without a null spread (null None) the pattern alone decides (test_two_shell_dip_needs_a_clear_recovery)
    monkeypatch.delenv("CELERIS_FSC_LEAKAGE", raising=False)    # (the default version: not the shell's override)
    from celeris import maputil
    assert maputil.FSC_LEAKAGE == 2
    f2 = _two_shell_dip()
    assert ab.leak_dip(f2, 43).nonzero().ravel().tolist() == [43, 44]
    assert ab.leak_dip(f2, 43, 2).nonzero().ravel().tolist() == [43, 44]
    assert ab.leak_dip(f2, 43, 1).nonzero().ravel().tolist() == [44]
    # the window is k_l .. k_l + 1: from k_l 42 the dip runs past it (taken); from 44 shell 44 alone is the dip
    assert not ab.leak_dip(f2, 42, 2).any() and not ab.leak_dip(f2, 42, 1).any()
    assert ab.leak_dip(f2, 44, 2).nonzero().ravel().tolist() == [44] == ab.leak_dip(f2, 44, 1).nonzero().ravel().tolist()
    # the same dip further out is taken (no bridge), and so is a curve that stays down or comes back up only later
    assert not ab.leak_dip(f2, 40, 2).any()
    down = f2.clone()
    down[45] = 0.1                                      # three shells below 0.143
    assert not ab.leak_dip(down, 43, 2).any() and not ab.leak_dip(down, 43, 1).any()
    once = f2.clone()
    once[46] = 0.1                                      # back above for one shell only
    assert not ab.leak_dip(once, 43, 2).any()
    nan = f2.clone()
    nan[46] = float("nan")                              # a shell without data does not leave the dip
    assert not ab.leak_dip(nan, 43, 2).any()
    end = f2[:46].clone()                               # no two shells after it: taken
    assert not ab.leak_dip(end, 43, 2).any()


def test_two_shell_dip_versions_set_the_crossing():
    # the curve corrected_masked_fsc returns from that f2 (each shell past k_l the lower of f and f2, the dip left
    # out): version 2 reads the crossing past the dip, version 1 at k_l
    from celeris.maputil import fsc_crossing
    f2 = _two_shell_dip()
    f = torch.maximum(f2, torch.full_like(f2, 0.25))   # (the first correction's curve: above 0.143 there)
    f[50:] = torch.linspace(0.2, 0.0, 10)
    cross = {}
    for v in (1, 2):
        low = (torch.arange(len(f)) >= 43) & (f2 < f) & ~ab.leak_dip(f2, 43, v)
        cross[v] = fsc_crossing(torch.where(low, f2, f))
    assert cross[1] < 43.5 and cross[2] > 50, cross


def test_two_shell_dip_in_a_tight_mask(monkeypatch):
    # synthetic halves in a tight mask (0.7 % of the box) whose second correction dips at k_l and k_l + 1 (-0.10 and
    # 0.09 here) while the masked FSC of signal against signal + noise there is 0.93 / 0.87: version 1 took the first
    # dip shell and read the crossing at k_l (the unmasked FSC's crossing), version 2 reads it where the expected
    # masked FSC does (Nyquist)
    monkeypatch.delenv("CELERIS_FSC_LEAKAGE", raising=False)    # (it would override every scope below)
    from celeris import maputil
    from celeris.maputil import fsc_crossing
    n = 64
    g = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(g, g, g, indexing="ij")
    r = torch.sqrt((x ** 2 + y ** 2 + z ** 2).float())
    k = kgrid3(n, "cpu")
    m = 1 / (1 + torch.exp((r - 7.3) / 0.75))
    gen = torch.Generator().manual_seed(3)
    w = torch.randn((n, n, n), generator=gen)
    s = torch.fft.irfftn(torch.fft.rfftn(w) * torch.exp(-0.2 * k ** 2 / 4), s=w.shape) * (r <= 7.3)
    s = s / s.std()
    n1, n2 = (4.0 * torch.randn(s.shape, generator=gen) for _ in range(2))
    kk = torch.round(k).long().clamp(max=n // 2).reshape(-1)

    def shell_power(v):
        return torch.zeros(n // 2 + 1).index_add_(0, kk, (torch.fft.rfftn(v * m).abs() ** 2).reshape(-1))
    ps = shell_power(s)
    expected = ps / (ps + (shell_power(n1) + shell_power(n2)) / 2)
    seen = []
    orig = ab.leak_dip

    def spy(f2, k_l, version=None, **kw):
        out = orig(f2, k_l, version, **kw)
        seen.append((f2, k_l, out, kw.get("info")))
        return out
    cross, info = {}, {}
    try:
        ab.leak_dip = spy
        for v in (0, 1, 2):
            with maputil.bridge_rule_scope(2, leak=v):
                info[v] = {}
                cross[v] = fsc_crossing(ab.corrected_masked_fsc(s + n1, s + n2, m, info=info[v]))
    finally:
        ab.leak_dip = orig
    f2, k_l, dip, dinfo = seen[-1]                          # (version 2's)
    assert info[2]["leak_k"] == k_l and float(m.mean()) < 0.01
    assert (f2[k_l:k_l + 2] < ab.LEAK_TH).all() and (f2[k_l + 2:k_l + 4] >= ab.LEAK_TH).all(), f2[k_l - 1:k_l + 4]
    assert (expected[k_l:k_l + 2] > 0.8).all() and fsc_crossing(expected) > n // 2 - 1
    assert dip.nonzero().ravel().tolist() == [k_l, k_l + 1]
    assert dinfo["leak_dip_two"]["accepted"] and dinfo["leak_dip_two"]["z"] > ab.LEAK_DIP_Z   # (a clear recovery)
    assert cross[1] < k_l < cross[0] - 10 and cross[2] > n // 2 - 1, cross


def test_the_leakage_version_reaches_leak_dip(monkeypatch):
    # corrected_masked_fsc / corrected_masked_fscs pass the version in force (a job's bridge_rule_scope(leak=)) to
    # leak_dip, and say which in the curve's fsc_info (leak_version)
    from celeris import maputil
    monkeypatch.delenv("CELERIS_FSC_LEAKAGE", raising=False)
    n, apix = 64, 2.5
    s, (x, y, z) = _particle(n, spread=5.5)
    low = torch.fft.irfftn(torch.fft.rfftn(s) * (kgrid3(n, torch.device("cpu")) <= n * apix / 15.0), s=s.shape)
    r = torch.sqrt(x.float() ** 2 + y.float() ** 2 + z.float() ** 2)
    mask = (1 / (1 + torch.exp(r - n * (0.03 * 3 / (4 * np.pi)) ** (1 / 3)))).float()
    g = torch.Generator().manual_seed(1)
    h1, h2 = (low + 2.0 * float(low.std()) * torch.randn(s.shape, generator=g) for _ in range(2))
    seen = []
    orig = ab.leak_dip
    monkeypatch.setattr(ab, "leak_dip", lambda f2, k_l, version=None, **kw: (seen.append(version),
                                                                               orig(f2, k_l, version, **kw))[1])
    for v in (1, 2):
        seen.clear()
        with maputil.bridge_rule_scope(2, leak=v):
            info = {}
            ab.corrected_masked_fsc(h1, h2, mask, info=info)
            got = ab.corrected_masked_fscs(h1, h2, [mask], bridge=False)
            on = ab.corrected_masked_fscs(h1, h2, [mask], bridge=False, leakage=True)
        assert seen == [v, v, v] and info["leak_version"] == v == ab.fsc_info_of(got[0])["leak_version"], (seen, info)
        assert ab.fsc_info_of(on[0])["leak_version"] == v
    seen.clear()
    with maputil.bridge_rule_scope(2, leak=0):          # leakage=True where the job has none: the current version
        ab.corrected_masked_fscs(h1, h2, [mask], bridge=False, leakage=True)
        info = {}
        ab.corrected_masked_fsc(h1, h2, mask, info=info)
    assert seen == [maputil.FSC_LEAKAGE] and info["leak_version"] == 0 and "leak_k" not in info
    # the version is recorded whether or not the second correction had shells to randomise (k_l right past k_r:
    # white-noise halves)
    g = torch.Generator().manual_seed(2)
    w1, w2 = (torch.randn(s.shape, generator=g) for _ in range(2))
    with maputil.bridge_rule_scope(2, leak=2):
        info = {}
        ab.corrected_masked_fsc(w1, w2, mask, info=info)
        got = ab.corrected_masked_fscs(w1, w2, [mask], bridge=False)
    assert info["leak_version"] == 2 == ab.fsc_info_of(got[0])["leak_version"] and "leak_k" not in info, info


def test_two_shell_dip_needs_a_clear_recovery():
    # version 2 leaves out a two-shell dip only when both shells after it lie above LEAK_TH by more than LEAK_DIP_Z x
    # the mask's null spread there; the one-shell dips (version 1's) need no such test
    f2 = _two_shell_dip()                   # recovery 0.186 / 0.3 at 45 / 46
    sd = np.full(len(f2), 0.01)
    info = {}
    assert ab.leak_dip(f2, 43, 2, null=sd, info=info).nonzero().ravel().tolist() == [43, 44]
    assert info["leak_dip_two"] == dict(z=round((0.186 - ab.LEAK_TH) / 0.01, 2), accepted=True, draws=None)
    assert info["leak_dip"] == [43, 44]
    sd[45] = 0.03                           # 0.186 is 1.43 spreads above: not clear, version 1's rule
    info = {}
    assert ab.leak_dip(f2, 43, 2, null=sd, info=info).nonzero().ravel().tolist() == [44]
    assert info["leak_dip_two"]["accepted"] is False and info["leak_dip"] == [44]
    asked = []                              # the spread is asked for only for a two-shell dip
    one = f2.clone()
    one[43] = 0.3
    assert ab.leak_dip(one, 43, 2, null=lambda: asked.append(1) or sd).nonzero().ravel().tolist() == [44]
    assert ab.leak_dip(f2, 43, 2, null=lambda: asked.append(1) or sd).nonzero().ravel().tolist() == [44]
    assert asked == [1]


def test_two_shell_decision_is_stable_across_seeds(monkeypatch):
    # halves sharing signal in a 0.7 % mask whose second correction has a two-shell dip recovering ~1.85 null spreads
    # above LEAK_TH: judged on the job's own 4 draws the decision followed the randomisation seed
    # (seed 60 rejected it: ratio 1.57, crossing at shell 9.6 instead of ~24), on LEAK_DIP_DRAWS draws every seed
    # takes it (ratios 1.75 - 2.02; the spread here is the halves' own null, not white_fsc_sd's floor) and reads the
    # crossing within half a shell
    monkeypatch.delenv("CELERIS_FSC_LEAKAGE", raising=False)
    from celeris import maputil
    from celeris.maputil import fsc_crossing
    n = 64
    g = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(g, g, g, indexing="ij")
    r = torch.sqrt((x ** 2 + y ** 2 + z ** 2).float())
    k = kgrid3(n, "cpu")
    m = 1 / (1 + torch.exp((r - 7.3) / 0.75))
    gen = torch.Generator().manual_seed(3)
    w = torch.randn((n, n, n), generator=gen)
    s = torch.fft.irfftn(torch.fft.rfftn(w) * torch.exp(-0.8 * k ** 2 / 4), s=w.shape) * (r <= 7.3)
    s = s / s.std()
    h1, h2 = (s + 5.25 * torch.randn(s.shape, generator=gen) for _ in range(2))

    def decisions():
        out = []
        for seed in (0, 10, 60, 75):
            info = {}
            with maputil.bridge_rule_scope(2, leak=2):
                f = ab.corrected_masked_fsc(h1, h2, m, seed=seed, info=info)
                g_ = ab.corrected_masked_fscs(h1, h2, [m], seed=seed, bridge=False)[0]
            two = info["leak_dip_two"]
            assert ab.fsc_info_of(g_)["leak_dip_two"] == two
            out.append((two["accepted"], two["z"], fsc_crossing(f)))
        return out
    now = decisions()
    assert all(a for a, _, _ in now) and min(z for _, z, _ in now) > ab.LEAK_DIP_Z, now
    assert max(c for *_, c in now) - min(c for *_, c in now) < 1.0, now
    monkeypatch.setattr(ab, "LEAK_DIP_DRAWS", 4)                # the job's own draws only (before)
    before = decisions()
    assert [a for a, _, _ in before] == [True, True, False, True], before


def _null_case(seed, n=64, apix=2.5, cut_a=15.0, frac=0.005, noise=1.5):
    """Halves sharing only a low-pass to cut_a (no common content past it) under noise, and a soft sphere of frac of
    the box: null simulations (box 64, 0.5 % mask, 15 A)."""
    s, (x, y, z) = _particle(n, spread=5.5)
    low = torch.fft.irfftn(torch.fft.rfftn(s) * (kgrid3(n, torch.device("cpu")) <= n * apix / cut_a), s=s.shape)
    r = torch.sqrt(x.float() ** 2 + y.float() ** 2 + z.float() ** 2)
    mask = (1 / (1 + torch.exp(r - n * (frac * 3 / (4 * np.pi)) ** (1 / 3)))).float()
    g = torch.Generator().manual_seed(5000 + seed)
    h1, h2 = (low + noise * float(low.std()) * torch.randn(s.shape, generator=g) for _ in range(2))
    return h1, h2, mask


def test_two_shell_dip_on_null_halves(monkeypatch):
    # halves without common content past 15 A in a 0.5 % mask (50 seeds), each rule as corrected_masked_fsc runs it:
    # version 2 accepting every two-shell dip (LEAK_DIP_Z -inf: the pattern alone, version 2 as first written) reads
    # more of them more than a shell finer than the curve with no dip left out than version 1 does; with the
    # null-spread test on LEAK_DIP_DRAWS draws version 2 reads no more of them finer than version 1
    monkeypatch.delenv("CELERIS_FSC_LEAKAGE", raising=False)
    from celeris import maputil
    from celeris.maputil import fsc_crossing
    orig, z0 = ab.leak_dip, ab.LEAK_DIP_Z

    def cross(h1, h2, mask, v):
        info = {}
        with maputil.bridge_rule_scope(2, leak=v):
            f = ab.corrected_masked_fsc(h1, h2, mask, info=info)
        return fsc_crossing(f), info.get("leak_k")
    finer, cases = {"v1": 0, "v2": 0, "pattern": 0}, 0
    for seed in range(50):
        h1, h2, mask = _null_case(seed)
        c1, k_l = cross(h1, h2, mask, 1)
        if k_l is None:
            continue
        cases += 1
        c2 = cross(h1, h2, mask, 2)[0]
        monkeypatch.setattr(ab, "LEAK_DIP_Z", -float("inf"))
        cp = cross(h1, h2, mask, 2)[0]
        monkeypatch.setattr(ab, "LEAK_DIP_Z", z0)
        monkeypatch.setattr(ab, "leak_dip", lambda f2, k_l, version=None, **kw: torch.zeros(len(f2), dtype=torch.bool))
        none = cross(h1, h2, mask, 1)[0]
        monkeypatch.setattr(ab, "leak_dip", orig)
        for name, c in (("v1", c1), ("v2", c2), ("pattern", cp)):
            finer[name] += c > none + 1.0
    assert cases >= 45, cases
    assert finer["v2"] <= finer["v1"] < finer["pattern"], finer


def test_leakage_correction_is_not_called_a_bridge(tmp_path):
    # the default path (rule 2 + the leakage correction) on a map with signal: the lowered shells are not read back
    # from the curves as rule 1's bridge (the FSC set's note said so on every refinement)
    from celeris import masking as mk
    from celeris.maputil import bridged_shells
    n = 96
    s, _ = _particle(n, seed=1, spread=9.0, width=1.5)
    g = torch.Generator().manual_seed(4)
    h1, h2 = (s + 2.0 * torch.randn(s.shape, generator=g) for _ in range(2))
    m = mk.auto_mask(0.5 * (h1 + h2), 2.0, lowpass_a=6.0, halves=(h1, h2))
    info = {}
    f, f_m, f_r, _, _ = ab.corrected_masked_fsc(h1, h2, m, parts=True, info=info)
    assert info.get("leak_shells", 0) > 0, info          # the case exercises the correction
    assert bridged_shells(f, f_m, f_r) == []
    rep = fscset.report_halves(str(tmp_path), "", h1, h2, m, 2.0, "t", 150.0, directional=False, regularised=False,
                               band_edge=False, log=lambda *a: None)
    assert not any("bridged" in w for w in rep.get("warnings", []) + rep["fsc_set"].get("warnings", [])), rep


def test_jobs_keep_their_leakage_correction(tmp_path, monkeypatch):
    # a new job stores fsc_leakage 2 (the version) and runs with it; a job made before the parameter existed (or with
    # null) runs without it, one with 1 with version 1; a job made under CELERIS_FSC_LEAKAGE=0
    # stores 0, under =v1 version 1
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_FSC_LEAKAGE", raising=False)
    from celeris import maputil
    from celeris.project import Project, logged
    prj = Project(str(tmp_path / "p"))
    new = prj.new_job("Refine3D", dict(anneal_iters=0))
    old = prj.new_job("Refine3D", dict(anneal_iters=0))
    with prj._db() as c:
        c.execute("UPDATE jobs SET params=json_remove(params, '$.fsc_leakage') WHERE id=?", (old.id,))
    v1 = prj.new_job("Refine3D", dict(anneal_iters=0))
    prj.update_params(v1, fsc_leakage=1)
    assert prj.job(new.id).params["fsc_leakage"] == 2 and "fsc_leakage" not in prj.job(old.id).params
    seen = []

    @logged
    def run(project, job, log=print):
        seen.append((maputil.fsc_leakage(), maputil.fsc_leakage_version()))

    for j in (new, old, v1):
        run(prj, j.id, log=lambda *a: None)
    assert seen == [(True, 2), (False, 0), (True, 1)] and maputil.fsc_leakage_version() == 2
    assert maputil.job_fsc_leakage(dict(fsc_leakage=None)) == 0 == maputil.job_fsc_leakage({})
    assert maputil.job_fsc_leakage(dict(fsc_leakage=1)) == 1 and maputil.job_fsc_leakage(dict(fsc_leakage=True)) == 2
    monkeypatch.setenv("CELERIS_FSC_LEAKAGE", "0")
    assert not maputil.fsc_leakage()
    assert prj.new_job("Refine3D", dict(anneal_iters=0)).params["fsc_leakage"] == 0
    monkeypatch.setenv("CELERIS_FSC_LEAKAGE", "v1")     # a version pinned
    assert maputil.fsc_leakage_version() == 1
    assert prj.new_job("Refine3D", dict(anneal_iters=0)).params["fsc_leakage"] == 1
    for text, want in (("1", 2), ("on", 2), ("TRUE", 2), ("yes", 2), (" 0 ", 0), ("off", 0), ("false", 0), ("no", 0),
                       ("v0", 0), ("v2", 2)):
        monkeypatch.setenv("CELERIS_FSC_LEAKAGE", text)     # "1" = on (the current version), as before versions
        assert maputil.fsc_leakage_version() == want, text
    import warnings
    monkeypatch.setenv("CELERIS_FSC_LEAKAGE", "sometimes")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        maputil._warned_env.clear()
        assert maputil.fsc_leakage_version() == 2       # anything else: on, said once
    assert any("CELERIS_FSC_LEAKAGE" in str(x.message) for x in w)
    # stored job parameters: the numeric rule only (a stored "1" is version 1, text that is not a number 0 - off, as a
    # job without the parameter); what the user gives (the environment variable, leakage= / leak= arguments): numbers
    # as versions, text as the environment variable ("v1" read as 0 as an argument before)
    for v, stored, given in ((2, 2, 2), (2.0, 2, 2), ("2.0", 2, 2), ("2", 2, 2), (1, 1, 1), (1.0, 1, 1), ("1", 1, 2),
                             ("1.0", 1, 2), (" 1 ", 1, 2), ("v1", 0, 1), ("on", 0, 2), ("x", 0, 2), ("nan", 0, 2),
                             (0, 0, 0), ("0.0", 0, 0), ("off", 0, 0), (7, 2, 2), (float("nan"), 0, 0), (None, 0, 0),
                             (True, 2, 2), (False, 0, 0)):
        assert maputil.job_fsc_leakage(dict(fsc_leakage=v)) == stored == maputil.stored_leakage(v), v
        assert maputil.leakage_value(v) == given, v
    monkeypatch.delenv("CELERIS_FSC_LEAKAGE")
    for text, want in (("v1", 1), ("V2", 2), ("v0", 0), ("off", 0), ("no", 0), ("on", 2), ("1", 2)):
        assert maputil.leakage_version(text) == want == maputil.env_leakage(text), text
    with maputil.bridge_rule_scope(2, leak="v1"):
        assert maputil.fsc_leakage_version() == 1
    seen = []
    orig = ab.leak_dip
    monkeypatch.setattr(ab, "leak_dip", lambda f2, k_l, version=None, **kw: (seen.append(version),
                                                                               orig(f2, k_l, version, **kw))[1])
    h1, h2, mask = _null_case(0, frac=0.03)
    for text, want in (("v1", [1]), ("v2", [2]), ("off", [])):
        seen.clear()
        info = ab.fsc_info_of(ab.corrected_masked_fscs(h1, h2, [mask], bridge=False, leakage=text)[0])
        assert seen == want and info["leak_version"] == (want[0] if want else 0), (text, seen, info)


def _sphere_mask(n, frac, edge=1.0):
    g = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(g, g, g, indexing="ij")
    r = torch.sqrt((x ** 2 + y ** 2 + z ** 2).float())
    return 1 / (1 + torch.exp((r - n * (frac * 3 / (4 * np.pi)) ** (1 / 3)) / edge))


def test_white_floor_is_the_spread_of_noise_pairs_in_the_mask():
    # white_fsc_sd (the two-shell decision's floor, from the mask's own spectrum) against the per-shell rms of the FSC
    # of 400 pairs of white noise in the same mask (their own error ~4 %): within 12 % at every shell from 6 to Nyquist
    n = 48
    m = _sphere_mask(n, 0.01)
    shells = ab._fsc_shells(n, torch.device("cpu"))[:2]
    g = torch.Generator().manual_seed(11)
    sq = 0
    for _ in range(400):
        a, b = (torch.randn((n,) * 3, generator=g) * m for _ in range(2))
        sq = sq + ab._fsc_spectra(torch.fft.rfftn(a), torch.fft.rfftn(b), *shells).double().numpy() ** 2
    mc = np.sqrt(sq / 400)
    ks = range(6, n // 2 + 1)
    sd = ab.white_fsc_sd(m, ks)
    ratio = np.array([sd[k] / mc[k] for k in ks])
    assert np.all(np.abs(ratio - 1) < 0.12), ratio.round(3)
    assert ab.white_fsc_sd(m.clone(), [10]) == {10: sd[10]}          # kept for the same mask


def test_two_shell_draws_are_the_jobs_sequence_and_kept(monkeypatch):
    # the extra draws behind a two-shell decision are corrected_masked_fsc's own volumes 2 have .. 2 total - 1 (the
    # same sums to the int16 phase steps), and a second call on the grid draws no random numbers
    for d in (ab._NOISE, ab._NOISE_END, ab._PHASES):
        d.clear()
    n, k0, seed = 40, 8, 3
    shape = (n,) * 3
    g = torch.Generator().manual_seed(1)
    h = [torch.randn(shape, generator=g) for _ in range(2)]
    fts = [torch.fft.rfftn(x) for x in h]
    m = _sphere_mask(n, 0.05)
    sh, mm, full = ab._fsc_shells(n, torch.device("cpu"))
    ab.phase_noise(shape, seed, 4)                              # the job's first 2 draws
    got = ab.more_randomised(fts, k0, [m], (sh, mm), None, seed, 2, 6, shape)[0]
    noise = ab.phase_noise(shape, seed, 12)
    want = 0
    for i in range(2, 6):
        out = []
        for j, ft in enumerate(fts):
            ph = torch.fft.rfftn(noise[2 * i + j])
            ph = ph / ph.abs().clamp_min(1e-30)
            out.append(torch.fft.irfftn(torch.where(full >= k0, ft.abs() * ph, ft), s=shape) * m)
        want = want + ab._fsc_spectra(torch.fft.rfftn(out[0]), torch.fft.rfftn(out[1]), sh, mm)
    assert float((got - want).abs().max()) < 2e-3, float((got - want).abs().max())
    a, b = torch.fft.rfftn(h[0] * m), torch.fft.rfftn(h[1] * m)           # the CPU's shell sums, both weightings
    for wt in ("half", "full"):
        S = ab._shell_sum_matrix(n, wt)
        x, y = torch.view_as_real(a).reshape(-1, 2), torch.view_as_real(b).reshape(-1, 2)
        o = S @ torch.stack([(x * y).sum(1), (x * x).sum(1), (y * y).sum(1)], 1)
        mine = o[:, 0] / (o[:, 1].sqrt() * o[:, 2].sqrt())
        assert float((mine - ab._fsc_spectra(a, b, sh, mm, weight=wt)).abs().max()) < 1e-6

    def no_draws(*a, **k):
        raise AssertionError("drew random numbers again")
    monkeypatch.setattr(torch, "randn", no_draws)
    again = ab.more_randomised(fts, k0, [m], (sh, mm), None, seed, 2, 6, shape)[0]
    assert torch.equal(again, got)


def test_white_floor_cache_tells_masks_apart():
    # a centred 9 x 9 x 9 cube and a 3 x 9 x 27 slab of ones share voxel count, centre and power sums: each gets its
    # own floor (a key of sums and first moments served the slab the cube's, 15 % off at shells 12 / 13)
    n = 48
    c = n // 2
    cube, slab = torch.zeros((n,) * 3), torch.zeros((n,) * 3)
    cube[c - 4:c + 5, c - 4:c + 5, c - 4:c + 5] = 1
    slab[c - 1:c + 2, c - 4:c + 5, c - 13:c + 14] = 1
    ab._WHITE_SD.clear()
    a = ab.white_fsc_sd(cube, [12, 13])
    b = ab.white_fsc_sd(slab, [12, 13])
    ab._WHITE_SD.clear()
    b_alone = ab.white_fsc_sd(slab, [12, 13])
    assert b == b_alone and all(abs(a[k] / b[k] - 1) > 0.05 for k in (12, 13)), (a, b)


def test_extra_phases_paths_agree(monkeypatch):
    # every way extra_phases gets volumes first .. count - 1 gives the same phases bit for bit: continued from
    # phase_noise's end, drawn again after another phase_noise count (the end does not match), a kept entry refilled
    # for a smaller `first`, and drawn one at a time without keeping when over the budget
    n, seed = 24, 5
    shape = (n,) * 3
    noise = [ab._phase_of(v) for v in ab.phase_noise(shape, seed, 12)]

    def fresh():
        for d in (ab._NOISE, ab._NOISE_END, ab._PHASES):
            d.clear()
    fresh()
    ab.phase_noise(shape, seed, 8)
    cont = list(ab.extra_phases(shape, seed, 8, 12))              # continued from the end
    fresh()
    ab.phase_noise(shape, seed, 2)
    redraw = list(ab.extra_phases(shape, seed, 8, 12))            # end at 2, not 8: drawn again
    refill = list(ab.extra_phases(shape, seed, 4, 12))            # kept 8 - 11, 4 - 7 filled in
    assert len(ab._PHASES[(shape, seed)]) == 12 and ab._PHASES[(shape, seed)][3] is None
    fresh()
    monkeypatch.setattr(ab, "_noise_budget", lambda: 0)
    stream = ab.extra_phases(shape, seed, 4, 12)
    assert not isinstance(stream, list)
    stream = list(stream)
    assert not ab._PHASES                                          # nothing kept
    for got, lo in ((cont, 8), (redraw, 8), (refill, 4), (stream, 4)):
        assert len(got) == 12 - lo and all(torch.equal(x, noise[lo + i]) for i, x in enumerate(got))


def test_leak_dip_inside_the_shared_band_is_kept():
    # the first-shell dip of test_leakage_correction_keeps_a_first_shell_dip: left out outside the band the halves
    # share by construction, kept (taken as a measurement) at or below it; a band ending before k_l changes nothing
    from celeris.maputil import shared_band_scope
    f2 = torch.tensor([0.9, 0.5, 0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.05, 0.02])
    for v in (1, 2):
        info = {}
        assert not ab.leak_dip(f2, 2, v, shared_k=2.4, info=info).any() and info["leak_dip_in_band"] == [2]
        assert ab.leak_dip(f2, 2, v, shared_k=1.9)[2] and ab.leak_dip(f2, 2, v, shared_k=0)[2]
        assert ab.leak_dip(f2, 5, v, shared_k=4.0)[5] and not ab.leak_dip(f2, 5, v, shared_k=5.0)[5]
        with shared_band_scope(10.0, 10.0 / 2.4):         # (the scope: shells <= 2.4 of a 10 A box)
            assert not ab.leak_dip(f2, 2, v).any()
            with shared_band_scope(10.0, None):           # (an inner scope without a band hides it)
                assert ab.leak_dip(f2, 2, v)[2]
        assert ab.leak_dip(f2, 2, v)[2]                   # (closed: no band)


def test_noise_halves_read_no_finer_than_their_shared_band(monkeypatch):
    """Pure-noise half maps of tests/test_refine_honesty.py's case (3,000 particles of white noise, box 64 at 2.5 A,
    refined from a phantom low-passed to 15 A, local regularisation with the unbiased band noise level; seed 11 of
    records/benchmarks/fsc-dip-in-start-band.md), Fourier-cropped to box 32 (same 160 A box; int8, one scale per map):
    the unmasked FSC falls below 0.143 at shell 10 (16 A), inside the band both halves share from the start
    (validation.align_limit_a: 10.5 A, shell 15.3), so the second correction randomises a shell whose shared content
    sits in the mask; its spread into shells 11-12 is then missing from the randomised maps and the corrected curve
    reads above 0.143 there after a value below it at shell 10. Leaving shell 10 out as a dip reads finer than 14 A
    (RELION's shell rule) from a 15 A start; inside the band the dip is kept and the curve crosses at the start."""
    import os
    from celeris.maputil import resolution_from_fsc, shared_band_scope
    from celeris.validation import align_limit_a
    for k in [k for k in os.environ if k.startswith("CELERIS_FSC")]:     # (the released settings, no overrides)
        monkeypatch.delenv(k)
    z = np.load(os.path.join(os.path.dirname(__file__), "data", "fsc_dip_noise_halves.npz"))
    h1, h2 = (torch.as_tensor(z[k]).float() * float(z["s"][i]) for i, k in enumerate(("h1", "h2")))
    m = torch.as_tensor(z["mask"]).float() / 255.0
    box_a, lim = 160.0, align_limit_a(160.0, 15.0, 64)
    info0 = {}
    f0 = ab.corrected_masked_fsc(h1, h2, m, shared_k=0, info=info0, leakage=2)    # (settings pinned: no environment)
    assert info0["leak_k"] == 10 and info0["leak_dip"] == [10]
    r0 = resolution_from_fsc(f0, box_a, rule="relion")
    assert r0 < 14.0, r0                                    # (without the band: past the start)
    info1 = {}
    with shared_band_scope(box_a, lim):
        f1 = ab.corrected_masked_fsc(h1, h2, m, info=info1, leakage=2)
    assert info1["leak_dip_in_band"] == [10] and info1["leak_dip"] == []
    r1 = resolution_from_fsc(f1, box_a, rule="relion")
    assert r1 > 15.0, r1
    assert torch.equal(f1[:10], f0[:10])                    # (the shells before k_l are untouched)


def test_two_shell_dip_inside_the_shared_band_is_not_judged():
    # version 2's two-shell dip (k_l, k_l + 1 below LEAK_TH, then two above): outside the band the null test judges it
    # (with no null: accepted, both shells out); starting inside the band it is not judged - no judge drawn, so no
    # curve of more draws replaces the job's own - and neither shell inside the band is left out
    f2 = torch.tensor([0.9, 0.5, 0.1, 0.1, 0.3, 0.3, 0.1, 0.05, 0.02, 0.01])
    assert ab.two_shell_dip(f2, 2)
    drawn = []

    def judge():
        drawn.append(1)
        return f2
    info, judged = {}, []
    d = ab.leak_dip(f2, 2, 2, shared_k=0, info=info, judge=judge, judged=judged)
    assert d[2] and d[3] and drawn and judged and info["leak_dip_two"]["accepted"]
    drawn.clear()
    info, judged = {}, []
    d = ab.leak_dip(f2, 2, 2, shared_k=3.5, info=info, judge=judge, judged=judged)
    assert not d.any() and not drawn and not judged and info["leak_dip_two_in_band"]
    assert "leak_dip_two" not in info
    # (band ending at k_l: the first shell kept, not judged; the second is outside the band, the single-shell rule's)
    info = {}
    d = ab.leak_dip(f2, 2, 2, shared_k=2.0, info=info, judge=judge)
    assert not d[2] and not drawn and info["leak_dip_two_in_band"]


def test_shared_band_scope_is_this_context_only():
    # the band is read in the context that opened it and in copies of it (abinitio.on_devices' workers), never by an
    # unrelated thread (another run's FSCs read no band: the rule as before); set() reaches copies made before it
    import contextvars
    import threading
    from celeris import maputil
    seen = {}

    def other():
        seen["other"] = maputil.shared_band_shell()
    with maputil.shared_band_scope(160.0, 16.0):
        assert maputil.shared_band_shell() == 10.0
        ctx = contextvars.copy_context()
        th = threading.Thread(target=other)
        th.start()
        th.join()
        maputil.shared_band_set(160.0, 20.0)
        assert ctx.run(maputil.shared_band_shell) == 8.0
    assert seen["other"] is None and maputil.shared_band_shell() is None
    maputil.shared_band_set(160.0, 20.0)                  # (no scope open: nothing to set)
    assert maputil.shared_band_shell() is None


def test_job_band_follows_its_half_set_record():
    # a job run inside maputil.shared_band_job: no band until its start is known; from one map: the band
    # refinecore.half_start_record declares (validation.align_limit_a of the start, full precision); from an earlier
    # refinement's (or Live round's) half maps: that run's band carried from its summary; from halves of a run without
    # one: none. The stored band (refreshdiag) is the full-precision one, never the record's rounded text.
    from celeris import maputil, refinecore as rc
    from celeris.validation import align_limit_a
    lim = align_limit_a(160.0, 18.4, 64)                  # (shell 13: 12.3077 A, rounded 12.31 in the record)
    got = []

    @maputil.shared_band_job
    def job(start, parent=None):
        got.append(maputil.shared_band_shell())
        band = rc.set_shared_band(rc.job_band(start, 18.4, 160.0, 64, parent, "J1"), 160.0)
        got.append(maputil.shared_band_shell())
        return band
    first = job("one map")
    assert got[0] is None and abs(got[1] - 13.0) < 1e-9 and first["limit_a"] == lim and first["start_a"] == 18.4
    assert rc.stored_shared_limit({rc.BAND_KEY: first}) == lim
    got.clear()
    carried = job("half maps", {rc.BAND_KEY: first})
    assert abs(got[1] - 13.0) < 1e-9 and carried["limit_a"] == lim and carried["source"] == "carried from J1"
    got.clear()
    assert job("half maps", {"validation": {"shared": [dict(limit_a=12.31, what="both halves started from one map")]}}) \
        is None and got == [None, None]
    assert maputil.shared_band_shell() is None
    assert rc.stored_shared_limit({"validation": {"shared": [[12.31, "both halves started from one map"]]}}) is None


def test_refinement_jobs_set_their_band():
    # the three refinement jobs run in maputil.shared_band_job and set the band (refinecore.set_shared_band), write it
    # into their summary and read their headline by it; a helical candidate trial has its own band
    import inspect
    from celeris import jobs_hetero, jobs_refine3d, subtract
    for fn in (jobs_refine3d._refine3d_round, subtract.run_local_refine, jobs_hetero.run_hetero_refine):
        assert hasattr(fn, "__wrapped__"), fn.__name__
        src = inspect.getsource(fn.__wrapped__)
        assert "set_shared_band(" in src and "BAND_KEY" in src and "start_band_note(" in src, fn.__name__
        assert "@maputil.shared_band_job" in inspect.getsource(fn), fn.__name__
    assert "shared_band_scope(" in inspect.getsource(jobs_refine3d._helical_trials)


def test_a_crossing_inside_the_shared_band_reads_as_the_start():
    # refinecore.start_band_reading: a crossing inside the band the halves share by construction (here 10.5 A of a
    # 15 A start, box 160 A at 64 px) is not evidence past the start - it reads as the coarser of the crossing and the
    # start, flagged; a real crossing past the band, or no band (own half maps of a run without one), is unchanged
    from celeris import refinecore as rc
    from celeris.validation import align_limit_a
    lim = align_limit_a(160.0, 15.0, 64)
    band = rc.job_band("one map", 15.0, 160.0, 64)
    r, rec = rc.start_band_reading(12.6, band)          # (the noise reading of the record)
    assert r == 15.0 and rec == dict(measured_a=12.6, limit_a=round(lim, 2), start_a=15.0, reported_a=15.0)
    r, rec = rc.start_band_reading(16.3, band)          # (coarser than the start: as measured)
    assert r == 16.3 and rec["reported_a"] == 16.3
    assert rc.start_band_reading(4.2, band) == (4.2, None)
    assert rc.start_band_reading(lim - 0.01, band)[1] is None
    assert rc.start_band_reading(12.6, rc.job_band("half maps", 15.0, 160.0, 64)) == (12.6, None)
    assert rc.start_band_reading(float("nan"), band)[1] is None
    # start_band_note: the record and a warning; the measured numbers every later step reads are left as they are
    summ, said = dict(resolution_a=12.6), []
    rec = rc.start_band_note(summ, 12.6, band, log=said.append)
    assert summ["resolution_a"] == 12.6 and summ["resolution_in_shared_band"] == rec and rec["reported_a"] == 15.0
    assert len(summ["warnings"]) == 1 and "15.00 A" in summ["warnings"][0] and len(said) == 1
    w = []
    assert rc.start_band_note({}, 12.6, band, warnings=w) and len(w) == 1
    summ = dict(resolution_a=3.1)
    assert rc.start_band_note(summ, 3.1, rc.job_band("one map", 8.0, 300.0, 256), log=said.append) is None
    assert summ == dict(resolution_a=3.1) and len(said) == 1
    # (the inclusive edge, unrounded: a crossing exactly at the band's limit is inside it)
    edge = rc.job_band("one map", 18.4, 160.0, 64)
    assert rc.start_band_reading(160.0 / 13, edge)[1] is not None


def test_a_live_rounds_band_stays_with_its_snapshot():
    # a Live round taken as an ImportMap carries the round's band as the job parameter live_fsc_shared_band, read with
    # its round mark live_map_round (its FSC and summary); a job made again from it keeps both (scheduler.kept_marks,
    # moved or not), a copy by the user keeps neither (jobs.run_again / scheduler: settings and FSC rules only)
    import inspect
    from celeris import importmap, scheduler
    band = dict(limit_a=10.5, start_a=15.0, source="start")
    p = {"live_fsc_shared_band": band, "live_map_round": "7:3", "x": 1}
    for moved in (False, True):
        assert scheduler.kept_marks(p, moved) == {"live_fsc_shared_band": band, "live_map_round": "7:3"}
    src = inspect.getsource(importmap.run_import_map)
    assert 'job.params.get("live_" + BAND_KEY) if job.params.get("live_map_round") else None' in src
