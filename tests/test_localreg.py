# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Local regularisation (localreg.py) on a phantom with an ordered core and a disordered belt: from one half map alone
it beats the uniform FSC weighting against the truth, shrinks the belt's high-resolution noise, and measures the noise
from the solvent within a few percent. CPU, small box (~10 s).

    CELERIS_DEVICE=cpu pytest -q tests/test_localreg.py
"""
import math

import pytest
import torch

from celeris import localreg as lr

N, APIX = 64, 1.0


def _lp(x, res):
    kk = lr._kk(N, x.device)
    return torch.fft.irfftn(torch.fft.rfftn(x) * torch.exp(-2 * (kk / (N * APIX / res)) ** 2), s=x.shape)


@pytest.fixture(scope="module")
def phantom():
    g = torch.Generator().manual_seed(3)
    r = torch.arange(N).float() - N // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    soft = lambda m: _lp(m.float(), 4.0).clamp(0, 1)                     # noqa: E731
    core, belt = soft(rr < 10), soft((rr >= 10) & (rr < 18))
    sig = 3 * core * _lp(torch.randn(N, N, N, generator=g), 3.0) + 3 * belt * _lp(torch.randn(N, N, N, generator=g), 12.0)
    mask = soft(rr < 20)

    def half():
        return sig + _lp(torch.randn(N, N, N, generator=g), 2.2)
    return dict(sig=sig, mask=mask, core=core, belt=belt, h1=half(), h2=half())


def _fsc(a, b):
    from celeris.abinitio import fsc_maps
    return fsc_maps(a, b)


def _shell(x, w):
    kk = lr._kk(N, x.device)
    i0 = kk.floor().long().clamp(max=len(w) - 1)
    return torch.fft.irfftn(torch.fft.rfftn(x) * w[i0], s=x.shape)


def _err(x, sig, m):
    return float((((x - sig) * m) ** 2).sum() / ((sig * m) ** 2).sum())


def test_partition_of_unity():
    kk = lr._kk(N, "cpu")
    ks = lr.band_centres(N, APIX, N / 2)
    total = sum(lr.band_filter(kk, ks, j) for j in range(len(ks)))
    assert float((total - 1).abs().max()) < 1e-5


def test_effective_samples_matches_noise():
    """The analytic K: the local power of pure band-limited noise has relative variance 2 / K."""
    g = torch.Generator().manual_seed(0)
    kk = lr._kk(N, "cpu")
    ks = lr.band_centres(N, APIX, N / 2)
    j = len(ks) - 3                      # a fine band and a small window: many independent windows in the box
    phi = lr.band_filter(kk, ks, j)
    sig = 1.0 * N / ks[j]
    K = lr.effective_samples(phi, N, sig, kk)
    y = torch.fft.irfftn(torch.fft.rfftn(torch.randn(N, N, N, generator=g)) * phi, s=(N, N, N))
    P = torch.fft.irfftn(torch.fft.rfftn(y * y) * lr._gauss_spec(kk, N, sig), s=(N, N, N))
    rel = float(P.var() / P.mean() ** 2)
    assert abs(rel * K / 2 - 1) < 0.25



def test_band_samples_memoised(phantom, monkeypatch):
    """K of a band depends only on the grid, the band and its window: local_regularise computes it once per band in a
    process (both halves, every iteration; a lower k_top shares every band but its last), with the same numbers."""
    lr._BAND_K.clear()
    calls = []
    real = lr.effective_samples
    monkeypatch.setattr(lr, "effective_samples", lambda *a: calls.append(1) or real(*a))
    i1, i2 = {}, {}
    a = lr.local_regularise(phantom["h1"], APIX, 3.0, mask=phantom["mask"], info=i1)
    n1 = len(calls)
    assert n1 == len(i1["bands"])
    b = lr.local_regularise(phantom["h2"], APIX, 3.0, mask=phantom["mask"], info=i2)
    assert len(calls) == n1                                  # the second half: no new K
    lr.local_regularise(phantom["h1"], APIX, 3.0, mask=phantom["mask"], k_top=N / 4)
    assert len(calls) == n1 + 1                              # a lower k_top: only its last band is new
    lr._BAND_K.clear()
    monkeypatch.setattr(lr, "effective_samples", real)
    i3 = {}
    c = lr.local_regularise(phantom["h2"], APIX, 3.0, mask=phantom["mask"], info=i3)
    assert torch.equal(b, c) and [x["samples"] for x in i2["bands"]] == [x["samples"] for x in i3["bands"]]
    assert not torch.equal(a, b)


def _band_args(n=32, k0=None, ratio=lr.BAND_RATIO, j=2, last=False, sigma=3.0, dtype=torch.float32, dev="cpu"):
    """band_samples' arguments for a band: every key dependency set on its own (the window's sigma too, so that a
    change of n or of the band is not caught through sigma alone)."""
    kk = lr._kk(n, dev).to(dtype)
    k0 = 4.0 if k0 is None else k0
    ks = [k0 * ratio ** i for i in range(j + 1 if last else j + 3)]
    phi = lr.band_filter(kk, ks, j)
    return phi, kk, ks, j, n, sigma


_VARIANTS = dict(n=dict(n=36), k0=dict(k0=4.5), ratio=dict(ratio=2 ** 0.5), j=dict(j=3), last=dict(last=True),
                 sigma=dict(sigma=4.0), dtype=dict(dtype=torch.float64))
if torch.cuda.is_available():
    _VARIANTS["device"] = dict(dev="cuda")


@pytest.mark.parametrize("what", sorted(_VARIANTS))
def test_band_samples_key(what, monkeypatch):
    """Each dependency of K changes band_samples' key: a new value is computed, equal to effective_samples itself."""
    lr._BAND_K.clear()
    calls = []
    real = lr.effective_samples
    monkeypatch.setattr(lr, "effective_samples", lambda *a: calls.append(1) or real(*a))
    base = _band_args()
    lr.band_samples(*base)
    assert lr.band_samples(*base) == real(base[0], base[4], base[5], base[1]) and len(calls) == 1
    var = _band_args(**_VARIANTS[what])
    got = lr.band_samples(*var)
    assert len(calls) == 2, f"{what}: the cached K of another band was reused"
    assert got == real(var[0], var[4], var[5], var[1])


def test_band_samples_single_flight(monkeypatch):
    """Threads missing the same key at once compute K once (the others wait for it)."""
    import threading
    import time
    lr._BAND_K.clear()
    calls = []
    real = lr.effective_samples

    def slow(*a):
        calls.append(1)
        time.sleep(0.2)
        return real(*a)
    monkeypatch.setattr(lr, "effective_samples", slow)
    args = _band_args()
    out = []
    ts = [threading.Thread(target=lambda: out.append(lr.band_samples(*args))) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(calls) == 1 and len(set(out)) == 1 and len(out) == 4


@pytest.mark.parametrize("var", [False, True])
def test_cropped_bands_same_result(phantom, monkeypatch, var):
    """The lower bands on a cropped grid (CROP on) give the full grid's result to float rounding: the regularised map,
    the noise per band and the local resolution map; with a gridding-correction variance map too."""
    f = _fsc(phantom["h1"], phantom["h2"])
    vm = None
    if var:
        k1 = torch.sinc((torch.arange(N).float() - N // 2) / N) ** 2
        vm = 1.0 / (k1[:, None, None] * k1[None, :, None] * k1[None, None, :]) ** 2
    out = {}
    sizes = []
    real = lr._band_grid
    for crop in (False, True):
        monkeypatch.setattr(lr, "CROP_BANDS", crop)
        monkeypatch.setattr(lr, "_band_grid", lambda *a: sizes.append(real(*a)) or sizes[-1])
        info = {}
        x = lr.local_regularise(phantom["h1"], APIX, 3.0, mask=phantom["mask"], fsc=f, var_map=vm, info=info)
        out[crop] = (x, info)
    (x0, i0), (x1, i1) = out[False], out[True]
    assert any(m < N for m in sizes), "no band was cropped"
    assert float((x1 - x0).abs().max()) < 1e-6 * float(x0.abs().max())          # measured 1.2e-7 (var 2.4e-7)
    for b0, b1 in zip(i0["bands"], i1["bands"]):
        assert abs(b1["noise"] - b0["noise"]) <= 1e-5 * b0["noise"]         # measured 3e-7 (var 4.7e-6)
        assert abs(b1["gain_mask"] - b0["gain_mask"]) <= 1e-6
    assert float((i1["res_map_a"] - i0["res_map_a"]).abs().gt(1e-3).float().mean()) == 0.0


def test_resample_is_a_symmetric_low_pass():
    """_resample of a map that is not band-limited (the mask's square, a variance map) is its Fourier low-pass below
    the coarse grid's Nyquist frequency, the Nyquist planes left out on every axis (one of +-m/2 alone would break the
    spectrum's Hermitian symmetry): the real part of the same cut of the full complex transform, imaginary part 0."""
    g = torch.Generator().manual_seed(4)
    n, m = 20, 12
    x = torch.rand(n, n, n, generator=g)
    sel = torch.cat([torch.arange(m // 2), torch.arange(n - m // 2 + 1, n)])
    Ff = torch.zeros(m, m, m, dtype=torch.complex64)
    idx = torch.cat([torch.arange(m // 2), torch.arange(m // 2 + 1, m)])
    Ff[idx[:, None, None], idx[None, :, None], idx[None, None, :]] = torch.fft.fftn(x)[sel][:, sel][:, :, sel]
    ref = torch.fft.ifftn(Ff) * (m / n) ** 3
    assert float(ref.imag.abs().max()) < 1e-6
    got = lr._resample(torch.fft.rfftn(x), n, m)
    assert float((got - ref.real).abs().max()) < 1e-5

def test_noise_from_the_solvent(phantom):
    """The noise per band measured in the half map's solvent agrees with the noise's true band power."""
    info = {}
    lr.local_regularise(phantom["h1"], APIX, 3.0, mask=phantom["mask"], info=info)
    kk = lr._kk(N, "cpu")
    ks = lr.band_centres(N, APIX, N / 2)
    noise = phantom["h1"] - phantom["sig"]
    for j, b in enumerate(info["bands"], start=1):
        if b["res_a"] > 8:
            continue
        true = float((torch.fft.irfftn(torch.fft.rfftn(noise) * lr.band_filter(kk, ks, j), s=noise.shape) ** 2).mean())
        assert abs(b["noise"] / true - 1) < 0.1, (b, true)


def test_beats_uniform_weighting(phantom):
    """Against the truth in the mask, each half regularised alone beats the same half with the global weight of the
    same form (power 0.5, the solvent noise: vs the uniform reference's sqrt(2 FSC / (1 + FSC))) and with the defaults
    beats both that and the FSC itself (the half map's
    Wiener weight); the belt's high-resolution band is shrunk, the core's kept."""
    sig, m, h1, h2 = phantom["sig"], phantom["mask"], phantom["h1"], phantom["h2"]
    f = _fsc(h1 * m, h2 * m).clamp(0, 0.999)
    e_uni = _err(_shell(h1, torch.sqrt(2 * f / (1 + f))), sig, m)
    e_wie = _err(_shell(h1, f), sig, m)
    e_05 = _err(lr.local_regularise(h1, APIX, 3.0, mask=m, fsc=f, power=0.5, kappa=1.0, window=1.5,
                                    noise="solvent"), sig, m)
    info = {}
    e_1 = _err(lr.local_regularise(h1, APIX, 3.0, mask=m, fsc=f, info=info), sig, m)
    assert e_05 < 0.8 * e_uni and e_1 < 0.85 * min(e_wie, e_uni), (e_05, e_uni, e_1, e_wie)
    res = info["res_map_a"]
    core, belt = phantom["core"] > 0.9, phantom["belt"] > 0.9
    assert float(res[core].median()) < 4.5 and float(res[belt].median()) > 1.5 * float(res[core].median())


def test_one_half_only(phantom):
    """The output depends on its own half map only: the other half never enters (gold standard)."""
    m = phantom["mask"]
    a = lr.local_regularise(phantom["h1"], APIX, 3.0, mask=m)
    b = lr.local_regularise(phantom["h1"].clone(), APIX, 3.0, mask=m)
    assert torch.equal(a, b)
    assert not math.isnan(float(a.sum()))


def test_density_modified_input(phantom):
    """Gains measured on the raw half and applied to a better map (here the truth plus less noise): the SNR scaled
    by its per-shell weights keeps more of the better map than of the raw one."""
    sig, m, h1 = phantom["sig"], phantom["mask"], phantom["h1"]
    better = 0.5 * (h1 + sig)
    f = torch.full((N // 2 + 1,), 0.3)
    w = torch.full((N // 2 + 1,), 0.6)
    plain = lr.local_regularise(better, APIX, 3.0, h=h1, mask=m, fsc=f)
    scaled = lr.local_regularise(better, APIX, 3.0, h=h1, mask=m, fsc=f, weights=w)
    assert float((scaled * m).norm()) > float((plain * m).norm())


def test_a_band_of_the_half_itself_is_transformed_once(monkeypatch):
    """x is h (no density-modified reference): band j of x is band j of h, so a band worked on the full grid needs
    three inverse transforms of the box (the noise's band, the half's band, the windowed power), not four; with a
    separate x, four. The map alone (no info) reads no noise region with the noise from the FSC."""
    import celeris.localreg as lr
    n, apix = 48, 2.0
    g = torch.Generator().manual_seed(3)
    h = torch.randn((n,) * 3, generator=g)
    x = torch.randn((n,) * 3, generator=g)
    r = torch.arange(n, dtype=torch.float32) - n // 2
    mask = ((r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2).sqrt() < 0.3 * n).float()
    fsc = torch.linspace(0.95, 0.05, n // 2 + 1)
    monkeypatch.setattr(lr, "CROP_BANDS", False)
    lr.local_regularise(h, apix, 8.0, mask=mask, fsc=fsc)        # (the memo of K: its transforms not counted below)
    calls, regions = [], []
    real_irfftn, real_region = torch.fft.irfftn, lr.noise_region

    def counted(*a, **k):
        out = real_irfftn(*a, **k)
        calls.append(tuple(out.shape))
        return out
    monkeypatch.setattr(torch.fft, "irfftn", counted)
    monkeypatch.setattr(lr, "noise_region", lambda *a, **k: regions.append(1) or real_region(*a, **k))
    bands = len(lr.band_centres(n, apix, n / 2)) - 1
    own = lr.local_regularise(h, apix, 8.0, mask=mask, fsc=fsc)
    assert calls.count((n, n, n)) == 1 + 3 * bands and not regions
    calls.clear()
    info = {}
    with_info = lr.local_regularise(h, apix, 8.0, mask=mask, fsc=fsc, info=info)
    assert regions and torch.equal(own, with_info) and len(info["bands"]) == bands
    calls.clear()
    lr.local_regularise(x, apix, 8.0, h=h, mask=mask, fsc=fsc)
    assert calls.count((n, n, n)) == 1 + 4 * bands
    # the same map as the half given as its own statistics' source
    assert torch.equal(own, lr.local_regularise(h, apix, 8.0, h=h.clone(), mask=mask, fsc=fsc))
