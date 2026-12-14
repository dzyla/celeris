# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""DensityModify's cross-validated directional FSC (fscset.directional_cross_validated): per cone and shell
f1 f2 / f12, a value only while the cone's input FSC f12 stands 3 cone_noise sd (and 0.02) clear, no value past that
shell, and no crossing of its own for a cone that has not crossed 0.143 by then (censored). A per-shell ratio with a
small, noisy f12 spiked to the clip at 1 and back shell after shell (a DensityModify, box 604, mask 1.1 % of the box);
copying the global curve past the limit made every cone the same (sphericity 0.999 on an anisotropic map)."""
import json
import os

import numpy as np


def _band_signal(n, cut, rng):
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n)] * 3, indexing="ij")))
    s = np.fft.ifftn(np.fft.fftn(rng.standard_normal((n,) * 3)) * (k < cut)).real
    return s / s.std()


def _run(tmp_path, u1, u2, a1, a2, mask):
    from celeris import fscset
    r = fscset.directional_cross_validated(str(tmp_path), u1, u2, a1, a2, mask, 1.0, title="t", device="cpu",
                                           log=lambda *a: None)
    with open(os.path.join(tmp_path, "fsc_directional.json"), encoding="utf-8") as f:
        d = json.loads(f.read())               # (strict JSON: no NaN in the file - the page parses it)
    return r, d


def test_cones_do_not_spike_past_the_signal(tmp_path):
    rng = np.random.default_rng(3)
    n = 48
    s = _band_signal(n, 0.2, rng)                     # signal to 0.2 cycles / px, noise beyond
    a1, a2 = s + 0.7 * rng.standard_normal(s.shape), s + 0.7 * rng.standard_normal(s.shape)
    # "modified" halves: the same signal with noise of their own, so f1, f2 and f12 are independent past the band
    u1, u2 = s + 0.7 * rng.standard_normal(s.shape), s + 0.7 * rng.standard_normal(s.shape)
    r = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.arange(n) - n // 2] * 3, indexing="ij")))
    mask = (r < 0.4 * n).astype(np.float32)
    res, d = _run(tmp_path, u1, u2, a1, a2, mask)
    curves = np.asarray([[np.nan if v is None else v for v in c] for c in d["fsc_per_cone"]], np.float64)
    beyond = curves[:, int(0.375 * n):]               # past 0.375 cycles / px: noise only (the mask spreads the band)
    assert np.nan_to_num(np.abs(beyond), nan=0.0).max() < 0.35, np.nanmax(np.abs(beyond))
    inside = curves[:, 3:int(0.15 * n)]               # inside the band the ratio still measures the signal
    assert np.nanmedian(inside) > 0.6
    assert res["directional_fsc"]["cones_measured_to_a"] > 0


def _phantom(n, across, along, mask_share, seed, su=1.0):
    """Half maps of a particle (a soft sphere inside a spherical mask keeping mask_share of the box) whose signal falls
    off as exp(-4 ke^2), ke = |k| on an ellipsoid of semi-axes across (x, y) and along (z) cycles / px, under white
    noise of sd 1; the "modified" halves carry the same signal with noise of sd su of their own."""
    rng = np.random.default_rng(seed)
    f = np.meshgrid(*[np.fft.fftfreq(n)] * 3, indexing="ij")                 # (z, y, x)
    ke2 = (f[2] / across) ** 2 + (f[1] / across) ** 2 + (f[0] / along) ** 2
    s = np.fft.ifftn(np.fft.fftn(rng.standard_normal((n,) * 3)) * np.exp(-4 * ke2)).real
    r0 = n * (mask_share * 3 / (4 * np.pi)) ** (1 / 3)
    r = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.arange(n) - n // 2] * 3, indexing="ij")))
    part = 1 / (1 + np.exp(r - 0.85 * r0))
    s = s * part
    s /= s[part > 0.5].std()
    a1, a2 = (s + rng.standard_normal(s.shape) for _ in range(2))
    u1, u2 = (s + su * rng.standard_normal(s.shape) for _ in range(2))
    return u1, u2, a1, a2, (1 / (1 + np.exp(r - r0))).astype(np.float32)


def test_cross_validated_cones_keep_the_anisotropy_or_say_not_measured(tmp_path):
    # 0.45 cycles / px across, 0.25 along z: the input halves' cones differ ~1.9 x
    out = {}
    for share in (0.10, 0.03):
        p = tmp_path / f"m{share}"
        p.mkdir()
        res, d = _run(p, *_phantom(160, 0.45, 0.25, share, 1))
        out[share] = (res, d)
        assert d["cross_validated"] and d["cones_measured_to_a"] > 0 and d["note"]   # in the file the page reads
        assert len(d["cone_limit_a"]) == d["cones"] and "input" in d
        assert os.path.exists(p / "fsc_directional.png")
        # no value past a cone's limit (null), never a copied global curve
        lim_shell = np.round(d["box_a"] / np.asarray(d["cone_limit_a"])).astype(int)
        for c, k in zip(d["fsc_per_cone"], lim_shell):
            assert all(v is None for v in c[k + 2:]) and c[min(k - 1, len(c) - 1)] is not None
        crossed = np.asarray(d["cone_measured"], bool)
        # a censored cone (no crossing inside its range) has no resolution of its own, measured set or not
        assert all((v is None) != c for v, c in zip(d["res_a_per_cone"]["0.143"], crossed))
        if d["status"] == "not measured":
            assert d["cfar"] is None and d["anisotropy"] is None and all(v is None for v in d["sphericity"].values())
            assert d["min_res_a"] is None and d["median_res_a"] is None and d["max_res_a"] is None
            assert any("cross-validated directional FSC not measured" in w for w in d["warnings"])
        else:
            # every cone that sets the numbers crossed inside its measured range
            res_c = np.asarray([v for v in d["res_a_per_cone"]["0.143"] if v is not None])
            assert (res_c >= np.asarray(d["cone_limit_a"])[crossed] - 1e-3).all()
    d10, inp10 = out[0.10][1], out[0.10][0]["directional_fsc_input"]
    assert d10["status"] == "measured", d10
    assert d10["anisotropy"] > 1.5 and d10["sphericity"]["0.143"] < 0.95, d10
    assert inp10["status"] == "measured" and inp10["corrected"] is True
    assert abs(d10["anisotropy"] / inp10["anisotropy"] - 1) < 0.10
    assert out[0.03][1]["status"] == "not measured"          # a 3 % mask in a box of 160: the cones drown first


def test_strongly_anisotropic_map_keeps_its_anisotropy(tmp_path):
    # 0.45 / 0.15 cycles / px: the input halves' cones differ ~3 x
    res, d = _run(tmp_path, *_phantom(160, 0.45, 0.15, 0.10, 1))
    inp = res["directional_fsc_input"]
    assert d["status"] == "measured" and inp["status"] == "measured", d
    assert d["anisotropy"] > 2.5 and abs(d["anisotropy"] / inp["anisotropy"] - 1) < 0.10, (d["anisotropy"], inp)
    assert d["sphericity"]["0.143"] < 0.9 and d["cfar"] < 0.2


def test_isotropic_map_reads_isotropic(tmp_path):
    res, d = _run(tmp_path, *_phantom(160, 0.45, 0.45, 0.10, 2))
    assert d["status"] == "measured", d
    assert d["anisotropy"] < 1.3 and d["sphericity"]["0.143"] > 0.95 and d["cfar"] > 0.6, d


def test_denmod_gain_past_the_input_is_not_measured(tmp_path):
    # the modified halves cross 0.143 past where the input halves' cones sink into their noise: no per-direction
    # crossing can be measured, so no cFAR / sphericity of the modified map; the input halves' numbers stand
    res, d = _run(tmp_path, *_phantom(160, 0.45, 0.25, 0.10, 1, su=0.8))
    assert d["status"] == "not measured" and d["cfar"] is None and d["median_res_a"] is None
    assert d["input"]["status"] == "measured" and d["input"]["anisotropy"] > 1.5
    assert res["directional_fsc_input"]["cfar"] == d["input"]["cfar"]
