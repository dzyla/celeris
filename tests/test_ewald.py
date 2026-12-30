# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ewald sphere correction (reconstruct.backproject(ewald=), Volume.insert(kz=), ewald.py): images simulated with a
curved Ewald sphere - each frequency the two side bands a P(k, +zeta) + conj(a) P(k, -zeta), a = (ctf - i ctf_q) / 2,
zeta = lambda k^2 / 2 - from a thick phantom, with a wavelength exaggerated so the caps leave the plane by ~1 Fourier
voxel. The side-band reconstruction of the matching sign recovers the phantom better than the flat one, the other sign
worse; the same images reconstructed as the mirror-image map (mirrored phantom, poses D_z A D) need the OTHER sign (the
sign follows the hand); images without curvature favour neither sign; with zeta = 0 the two side bands add up to the
flat insertion exactly; ewald.try_signs / compare choose the right sign by the half-map FSC alone (no truth) and call it
consistent. CPU, ~2-4 min on a loaded machine (GPU: seconds).

    pytest -q tests/test_ewald.py
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from celeris import abinitio as ab
from celeris import ewald as ew
from celeris.engine import ctf_2d, freqs
from celeris.reconstruct import backproject, solve_halves

B, APIX, N = 32, 2.0, 500
LAM = 0.6                                       # ~1.2 voxels off the plane at Nyquist (TMV at 2.3 A: ~0.6)
DZ = torch.diag(torch.tensor([1.0, 1.0, -1.0]))


def _optics(lam):
    return SimpleNamespace(no_ctf=False, wavelength=lam, cs_mm=0.0, q0=0.07, even_u4=None, ctf_mag=None,
                           phase_flip=False, premultiplied=False, refocus=())


def _phantom(b, seed=1):
    g = torch.Generator().manual_seed(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for _ in range(60):
        p = (torch.rand(3, generator=g) - 0.5) * 0.6 * b
        v += torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * 0.9 ** 2))
    return v


def _mirror(v):
    """The map's mirror image through z about voxel b // 2 (voltools.flip_hand's convention): v'(x, y, z) = v(x, y, -z)."""
    return torch.roll(torch.flip(v, (0,)), 1, 0)


def _project(V, A, kz):
    """Projection spectra (n, b, bh) of Volume V at A on the surface lifted by kz (b, bh) cycles / box."""
    keep = torch.ones(V.b, V.b // 2 + 1, dtype=torch.bool)
    flat, _, _, chk, _, P = V._masked(keep)[:6]
    q = V._coords(A, keep, kz.reshape(-1)[flat])
    G = V.G
    g = ((q + G // 2 + 0.5) / G * 2 - 1).reshape(1, len(q), -1, 1, 3)
    s = F.grid_sample(V.ft[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    out = torch.zeros(len(A), V.b * (V.b // 2 + 1), dtype=torch.complex64)
    out[:, flat] = torch.complex(s[0], s[1]).reshape(len(A), -1) * chk
    return out.reshape(len(A), V.b, V.b // 2 + 1)


def _fsc_band(a, b_):
    f = ab.fsc_maps(a, b_)
    return float(f[B // 4:B // 2 - 1].mean())


@pytest.fixture(scope="module")
def data():
    """Truth, poses, CTF rows, and images with (X) and without (X0) curvature."""
    torch.manual_seed(0)
    truth = _phantom(B)
    V = ab.Volume(B, "cpu", pad=2)
    V.set_real(truth)
    box_a = B * APIX
    fy, fx = freqs(B, "cpu")
    zeta = LAM * (fy[:, None] ** 2 + fx[None, :] ** 2) / (2 * box_a)
    A = ab.euler_to_matrix(torch.rand(N) * 360, torch.rad2deg(torch.acos(2 * torch.rand(N) - 1)), torch.rand(N) * 360)
    df = 60.0 + 80.0 * torch.rand(N)
    cp = torch.stack([df, df, torch.zeros(N), torch.zeros(N), torch.zeros(N), torch.ones(N)], 1)
    opt = _optics(LAM)
    ctf = ctf_2d(cp, opt, fy, fx, box_a)
    cq_p = cp.clone()
    cq_p[:, 3] += 90.0
    ctfq = ctf_2d(cq_p, opt, fy, fx, box_a)
    a = 0.5 * (ctf - 1j * ctfq)
    imgs, flat_imgs = [], []
    for i in range(0, N, 250):
        sl = slice(i, i + 250)
        imgs.append(a[sl] * _project(V, A[sl], zeta) + a[sl].conj() * _project(V, A[sl], -zeta))
        flat_imgs.append(ctf[sl] * _project(V, A[sl], torch.zeros_like(zeta)))
    return SimpleNamespace(truth=truth, A=A, cp=cp, opt=opt, ctf=ctf, ctfq=ctfq, zeta=zeta, box_a=box_a,
                           X=torch.cat(imgs), X0=torch.cat(flat_imgs))


def _clf(d, X, diameter_a=40.0):
    """The classifier stand-in backproject reads: the particle's diameter sets the side bands' overlap weights
    (ewald.sideband_weight; the phantom's blobs lie within ~40 A)."""
    return SimpleNamespace(dev="cpu", box_a=d.box_a, bmax=B, ctf_p=d.cp, optics=d.opt, _fetch=lambda idx, dv, b: X[idx],
                           p=SimpleNamespace(diameter_a=diameter_a))


def _scores(d, X, A, truth):
    clf = _clf(d, X)
    half, idx, t = torch.arange(N) % 2, torch.arange(N), torch.zeros(N, 2)
    score = {}
    for e in (0, 1, -1):
        vols = backproject(clf, idx, A, t, half, b=B, pad=2, ewald=e)
        solve_halves(vols)
        score[e] = _fsc_band(0.5 * (vols[0].real() + vols[1].real()), truth)
    return score


def test_side_bands(data):
    d = data
    score = _scores(d, d.X, d.A, d.truth)
    assert 1 - score[1] < 0.7 * (1 - score[0]), score       # noise-free: B 32, N 800 read 0.980 vs 0.963 flat
    assert score[-1] < score[0] - 0.05, score              # the wrong sign: 0.62

    # zeta = 0 (lambda -> 0 in the lift only): the side bands add up to the flat insertion
    X, ctf, ctfq, A = d.X, d.ctf, d.ctfq, d.A
    v1 = ab.Volume(B, "cpu", pad=2); v1.clear()
    v1.insert(X[:50] * ctf[:50], ctf[:50] ** 2, A[:50], kmax=B / 2 - 1)
    v2 = ab.Volume(B, "cpu", pad=2); v2.clear()
    z0 = torch.zeros_like(d.zeta)
    v2.insert(X[:50] * (0.5 * (ctf[:50] + 1j * ctfq[:50])), 0.5 * ctf[:50] ** 2, A[:50], kmax=B / 2 - 1, kz=z0)
    v2.insert(X[:50] * (0.5 * (ctf[:50] - 1j * ctfq[:50])), 0.5 * ctf[:50] ** 2, A[:50], kmax=B / 2 - 1, kz=-z0)
    assert float((v1.acc - v2.acc).abs().max()) < 1e-4 * float(v1.acc.abs().max())


def test_sign_follows_the_hand(data):
    """The same images as the mirror-image map: the mirrored phantom at poses D_z A D (its flat projections are the
    same images). Its curvature has the other sign: -1 wins, +1 is worse than flat."""
    d = data
    A_m = DZ[None] @ d.A @ DZ[None]
    score = _scores(d, d.X, A_m, _mirror(d.truth))
    assert 1 - score[-1] < 0.7 * (1 - score[0]), score
    assert score[1] < score[0] - 0.05, score


def test_no_curvature_no_sign(data):
    """Images made on the central plane: neither sign is preferred (they lose alike against flat)."""
    d = data
    score = _scores(d, d.X0, d.A, d.truth)
    assert score[0] >= max(score[1], score[-1]) - 1e-3, score
    assert abs(score[1] - score[-1]) < 0.1 * (score[0] - min(score[1], score[-1])) + 2e-3, score


def test_try_signs_chooses_by_half_maps(data):
    """ewald.try_signs + compare with no truth: the half-map FSC in one mask picks +1 for the curved images and -1 for
    the mirrored frame, both consistent (the other sign worse than flat); a noise-free set's gain is far beyond noise."""
    d = data
    half, idx, t = torch.arange(N) % 2, torch.arange(N), torch.zeros(N, 2)
    sph = ab.sphere_mask(B, 0.4 * B, 3.0, "cpu")
    out = {}
    for name, A in (("right", d.A), ("mirror", DZ[None] @ d.A @ DZ[None])):
        curves, mask = ew.try_signs(_clf(d, d.X), idx, A, t, half, "C1", B, 2, False, lambda h1, h2: sph,
                                    log=lambda *a: None)
        assert mask is sph
        out[name] = ew.compare(curves, d.box_a, res_a=d.box_a / (B // 2 - 2), **ew.noise_of(mask, "C1"))
    assert out["right"]["best"] == "+1" and out["right"]["consistent"], out["right"]
    assert out["mirror"]["best"] == "-1" and out["mirror"]["consistent"], out["mirror"]
    assert not out["right"]["within_noise"], out["right"]
    assert out["right"]["gain"] > 0 and "+1 best" in out["right"]["text"]


def test_modes_and_limits():
    assert [ew.mode(v) for v in (0, 1, -1, "0", "1", "+1", "-1", "off", "both", "auto", None, "")] == \
        ["off", "+1", "-1", "off", "+1", "+1", "-1", "off", "both", "auto", "off", "off"]
    assert ew.sign("+1") == 1.0 and ew.sign(-1) == -1.0 and ew.sign("both") == 0.0
    with pytest.raises(ValueError):
        ew.mode("sideways")
    lim = ew.limits(0.01969, 180.0)                     # 300 kV, a 180 A particle
    assert abs(lim["derosier_a"] - 2.66) < 0.01 and abs(lim["separation_a"] - 1.88) < 0.01
    assert abs(ew.limits(0.01969, 457.0)["separation_a"] - 3.0) < 0.01   # Russo & Henderson: ~450 A at 3 A
    assert ew.expectation(2.3, 0.01969, 180.0)["expected"] == "expected"
    assert ew.expectation(3.3, 0.01969, 180.0)["expected"] == "small"
    assert ew.expectation(4.4, 0.01969, 180.0)["expected"] == "none"
    # compare: a flat-best set keeps flat; a gain without the opposite sign losing is not consistent
    f = np.linspace(1, 0, 40)
    r = ew.compare({0.0: f, 1.0: f - 0.01, -1.0: f - 0.01}, 80.0)
    assert r["best"] == "flat" and r["within_noise"]
    r = ew.compare({0.0: f, 1.0: f + 0.01, -1.0: f + 0.005}, 80.0)
    assert r["best"] == "+1" and not r["consistent"] and r["within_noise"] and ew.warning(r)


def test_noisy_images(data):
    """With noise (as much noise power as signal) the matching sign still beats flat against the truth, and the half
    maps alone choose it (the first weighting, ctf^2 / 2 per side band, read 0.668 against flat's 0.703 here: images
    near a CTF zero went in on their ctf_q side band with almost no weight - ewald.sideband_weight)."""
    d = data
    g = torch.Generator().manual_seed(5)
    sig = float(d.X.abs().pow(2).mean().sqrt())
    X = d.X + sig * torch.complex(torch.randn(d.X.shape, generator=g), torch.randn(d.X.shape, generator=g))
    score = _scores(d, X, d.A, d.truth)
    assert score[1] > score[0] + 0.03 and score[-1] < score[0] - 0.05, score   # 0.784 / 0.703 / 0.491
    half, idx, t = torch.arange(N) % 2, torch.arange(N), torch.zeros(N, 2)
    sph = ab.sphere_mask(B, 0.4 * B, 3.0, "cpu")
    curves, mask = ew.try_signs(_clf(d, X), idx, d.A, t, half, "C1", B, 2, False, lambda h1, h2: sph,
                                log=lambda *a: None)
    r = ew.compare(curves, d.box_a, **ew.noise_of(mask, "C1"))
    assert r["best"] == "+1" and r["consistent"], r


def test_noisy_flat_images_no_sign(data):
    """The null: images made on the central plane, with noise. Both signs lose against flat and alike, so the hand gap
    stays within the noise and no sign is stored (ctfrefine's use_sign)."""
    d = data
    g = torch.Generator().manual_seed(7)
    sig = float(d.X0.abs().pow(2).mean().sqrt())
    X = d.X0 + sig * torch.complex(torch.randn(d.X0.shape, generator=g), torch.randn(d.X0.shape, generator=g))
    half, idx, t = torch.arange(N) % 2, torch.arange(N), torch.zeros(N, 2)
    sph = ab.sphere_mask(B, 0.4 * B, 3.0, "cpu")
    curves, mask = ew.try_signs(_clf(d, X), idx, d.A, t, half, "C1", B, 2, False, lambda h1, h2: sph,
                                log=lambda *a: None)
    r = ew.compare(curves, d.box_a, **ew.noise_of(mask, "C1"))
    assert r["within_noise"], r
    assert abs(r["arms"]["+1"]["band_mean"] - r["arms"]["-1"]["band_mean"]) < 3 * r.get("gain_se", 1.0) or \
        r["best"] == "flat", r


def test_arms_are_compared_on_one_fsc(monkeypatch):
    """The arms' corrected masked FSC can come back as the unmasked FSC (FSC bridge rule 2: a mask too tight for the
    mask correction) for one arm and not for another - the decision turns on a value near 0.143 at low resolution,
    where the curvature changes nothing. A masked arm against an unmasked one differs by the mask: compare() read it
    as the gain of a sign. Mixed arms are all compared by their unmasked FSC; arms measured alike are left as they are."""
    k = torch.arange(33, dtype=torch.float32)
    masked, unmasked = torch.exp(-(k / 20) ** 2), torch.exp(-(k / 12) ** 2)     # the mask reads finer than no mask

    def fake_corrected(h1, h2, mask, **kw):
        fell_back = bool(h1.mean() > 0)                 # (the arm whose maps are marked: its curve is the fallback)
        f = (unmasked if fell_back else masked).clone()
        f.fsc_info = dict(source="unmasked") if fell_back else dict(source=None)
        return f

    monkeypatch.setattr(ab, "corrected_masked_fsc", fake_corrected)
    monkeypatch.setattr(ab, "fsc_maps", lambda a, b, **kw: unmasked.clone())
    z, o = torch.zeros(4, 4, 4), torch.ones(4, 4, 4)
    arms = {0.0: ew.measure_arm(o, o, o), 1.0: ew.measure_arm(z, z, o), -1.0: ew.measure_arm(z, z, o)}
    assert [arms[s]["source"] for s in (0.0, 1.0, -1.0)] == ["unmasked", "masked", "masked"]
    as_read = ew.compare({s: a["curve"] for s, a in arms.items()}, 160.0)       # what the job compared before
    assert as_read["best"] != "flat" and as_read["gain"] > 0.1                  # a "gain" that is the mask's
    r = ew.compare(ew.one_support(arms, log=lambda *a: None), 160.0)
    assert r["best"] == "flat" and r["gain"] == 0.0
    same = {s: ew.measure_arm(z, z, o) for s in (0.0, 1.0, -1.0)}
    cv = ew.one_support(same, log=lambda *a: None)
    assert all(torch.equal(cv[s], masked) for s in cv)                          # measured alike: the masked curves


def test_band_volume_lifts_by_the_same_cycles_per_box():
    """polish._BandVolume projects a reference built on a smaller box b of the same field of view (coarser pixels)
    for frames on the grid bi. A lift kz in cycles / box is the same number on both grids (the box in A is shared),
    but it was multiplied by b / bi: at b = bi / 2 a 2 cycles / box cap became 1, flattening the Ewald sphere. The
    frame's kz is now cropped, not scaled."""
    from celeris.polish import _BandVolume
    got = {}

    class Vol:
        b = 8

        def project(self, A, kz=None):
            got["kz"] = kz
            return torch.zeros((len(A), 8, 5), dtype=torch.complex64)
    bv = _BandVolume(Vol(), 16)
    bv.project(torch.eye(3)[None], kz=torch.full((16, 9), 2.0))
    assert got["kz"].shape == (8, 5) and torch.allclose(got["kz"], torch.full((8, 5), 2.0))


def test_an_unreadable_lineage_is_said(tmp_path, monkeypatch):
    """ewald auto: a lineage that cannot be read says so (and to set ewald) instead of claiming no CtfRefine is there."""
    from celeris import ewald
    from celeris.project import Project
    p = Project(str(tmp_path / "p"))
    j = p.new_job("Extract", {})

    def boom(ref):
        raise OSError("catalog unreadable")
    monkeypatch.setattr(p, "lineage", boom)
    s, why = ewald.from_lineage(p, j.id)
    assert s == 0.0 and "could not be read" in why and "OSError" in why
    monkeypatch.undo()
    assert ewald.from_lineage(p, j.id) == (0.0, "no CtfRefine with an Ewald check behind these particles: off")
