# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The FSC set every 3D refinement reports (fscset.py: corrected, tight, loose, spherical, unmasked) and its hook in
refinement_report (with the directional FSC / cFAR): synthetic half maps = a lumpy particle + independent noise over
the whole box, so a mask that keeps more solvent keeps more noise (CPU, seconds)."""
import json
import os

import numpy as np
import torch

from celeris import fscset
from celeris.abinitio import euler_to_matrix
from celeris.jobs import refinement_report
from celeris.masking import auto_mask


def _halves(n=64, apix=2.0, seed=0, sig=1.2):
    rng = np.random.default_rng(seed)
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((n, n, n))
    for _ in range(60):                                     # a lumpy particle of 1.5-px blobs within r ~ 10 px
        c = rng.normal(0, 4, 3)
        vol += np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * 1.5 ** 2))
    s = vol / vol.std()
    h1 = s + sig * rng.normal(size=s.shape)
    h2 = s + sig * rng.normal(size=s.shape)
    return torch.as_tensor(h1, dtype=torch.float32), torch.as_tensor(h2, dtype=torch.float32), apix


def _tight(h1, h2, apix):
    return auto_mask(0.5 * (h1 + h2), apix, res_a=8.0, halves=(0.5 * (h1 - h2), None), diameter_a=40.0)


def test_fsc_set_ordering():
    h1, h2, apix = _halves()
    tight = _tight(h1, h2, apix)
    cv = fscset.fsc_set(h1, h2, tight, apix, diameter_a=40.0)
    assert set(fscset.CURVES) <= set(cv) and "randomised" in cv
    box_a = h1.shape[0] * apix
    r = fscset.resolutions(cv, box_a)
    # more solvent in the mask, more noise: tight finest, then loose, the unmasked FSC coarsest; corrected ~ tight
    assert r["resolution_tight_a"] <= r["resolution_loose_a"] <= r["resolution_unmasked_a"], r
    assert r["resolution_spherical_a"] <= r["resolution_unmasked_a"], r
    assert r["resolution_loose_a"] < r["resolution_unmasked_a"], r
    assert abs(r["resolution_corrected_a"] - r["resolution_tight_a"]) <= 0.15 * r["resolution_tight_a"], r
    # the mask volumes nest: tight inside loose
    lm = fscset.loose_mask(tight, apix)
    assert float(lm.sum()) > 3 * float(tight.sum()) and bool((lm >= tight - 1e-6).all())


def test_loose_mask_definition():
    n, apix, R = 96, 2.0, 20.0          # tight mask: a hard ball of radius R (its > 0.5 region)
    g = (torch.arange(n, dtype=torch.float32) - n // 2) * apix
    rr = torch.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    tight = (rr <= R).float()
    lm = fscset.loose_mask(tight, apix)
    prof = lm[n // 2, n // 2, n // 2:].numpy()               # along +x from the centre
    d = np.arange(len(prof)) * apix

    def at(a):
        return float(np.interp(a, d, prof))
    E, S = fscset.LOOSE_EXTEND_A, fscset.LOOSE_SOFT_A
    assert (E, S) == (19.0, 15.0)
    assert at(R + E - 3) > 0.97                              # ones to 19 A out of the tight mask's surface
    assert abs(at(R + E + S / 2) - 0.5) < 0.12               # half way down the 15 A cosine edge
    assert at(R + E + S + 3) < 0.03                          # zero beyond 19 + 15 A
    # soft sphere: 1 to 1.2 x the radius (FSC_SPHERE_SCALE), 0 at that / 0.85
    sm = fscset.spherical_mask(n, apix, 2 * R, "cpu")[n // 2, n // 2, n // 2:].numpy()
    R_ = 1.2 * R
    assert float(np.interp(R_ - 1, d, sm)) > 0.99 and float(np.interp(R_ / 0.85 + 1, d, sm)) < 0.01


def test_refinement_report_writes_the_set(tmp_path):
    h1, h2, apix = _halves(n=48, seed=1)
    tight = _tight(h1, h2, apix)
    n_p = 300
    g = torch.Generator().manual_seed(0)
    A = euler_to_matrix(torch.rand(n_p, generator=g) * 360, torch.rand(n_p, generator=g) * 180,
                        torch.rand(n_p, generator=g) * 360)
    box_a = 48 * apix
    f = np.clip(1.2 - np.linspace(0, 1.5, 25), 0, 1)
    out = refinement_report(str(tmp_path), "test", "C1", box_a, apix, A, A, torch.zeros(n_p, 2), np.random.rand(n_p),
                            np.ones(n_p, bool), [], fsc=dict(corrected=f, unmasked=f), resolution_a=6.0,
                            maps=[(0.5 * (h1 + h2)).numpy()], masks=[tight.numpy()], halves=[(h1, h2)],
                            diameter_a=40.0)
    with open(tmp_path / "fsc.json", encoding="utf-8") as fh:
        d = json.load(fh)
    assert set(fscset.CURVES) <= set(d["curves"]) and d["main_curve"] == "corrected"
    for k in ("resolution_spherical_a", "resolution_loose_a", "resolution_tight_a"):
        assert out[k] > 0, k
    assert "resolution_unmasked_a" not in out          # the caller's key (Refine3D / LocalRefine set it)
    assert out["fsc_set"]["resolution_corrected_a"] == 6.0
    dfs = out["directional_fsc"]                       # (box 48: its cones may be too noisy to measure one by one)
    assert dfs["status"] in ("measured", "not measured") and os.path.exists(tmp_path / "fsc_directional.json")
    assert (dfs["cfar"] is None) == (dfs["status"] == "not measured")
    assert dfs["cfar"] is None or 0 < dfs["cfar"] <= 1
    assert "fsc.png" in os.listdir(tmp_path)
    star = open(tmp_path / "fsc.star", encoding="utf-8").read()
    assert star.count("rlnFourierShellCorrelationMaskedMaps") == 1
    # per class: classNN_fsc.json and classNN_fsc_directional.json, numbers for the class table
    cls = np.arange(n_p) % 2
    out = refinement_report(str(tmp_path / "k2"), "test", "C1", box_a, apix, A, A, torch.zeros(n_p, 2),
                            np.random.rand(n_p), np.ones(n_p, bool), [], fsc={"class1": f, "class2": f},
                            resolution_a=6.0, maps=[(0.5 * (h1 + h2)).numpy()] * 2, masks=[tight.numpy()] * 2,
                            cls=cls, class_labels=["class 1", "class 2"], class_res=[6.0, float("nan")],
                            halves=[(h1, h2), None]) if os.makedirs(tmp_path / "k2") is None else None
    assert [c["cls"] for c in out["class_fsc"]] == [1]
    assert {"resolution_loose_a", "cfar", "sphericity"} <= set(out["class_fsc"][0])
    assert os.path.exists(tmp_path / "k2" / "class01_fsc.json")
    assert os.path.exists(tmp_path / "k2" / "class01_fsc_directional.json")
    assert not os.path.exists(tmp_path / "k2" / "class02_fsc.json")


def test_fsc_set_falls_back_to_the_cpu(tmp_path, monkeypatch):
    """A refinement that still holds its volumes can have no room on the GPU for the FSC set (AAV2, EMPIAR-10202,
    box 800 on a 32 GB card: out of memory after a finished refinement): report_halves computes it on the CPU."""
    from celeris import gpu
    h1, h2, apix = _halves(n=48)
    tight = _tight(h1, h2, apix)
    real = fscset.fsc_set
    seen = []

    def fake(*a, device=None, **k):
        seen.append(str(device))
        if str(device) != "cpu":
            raise gpu.OutOfMemoryError("no room")
        return real(*a, device=device, **k)
    monkeypatch.setattr(fscset, "fsc_set", fake)
    rep = fscset.report_halves(str(tmp_path), "", h1, h2, tight, apix, directional=False, device="cuda:0",
                               log=lambda *x: None)
    assert seen == ["cuda:0", "cpu"] and rep["resolution_corrected_a"] > 0


def test_fsc_set_refuses_non_finite_half_maps():
    """A NaN / inf voxel in a half map is a failed reconstruction: fsc_set used to zero it (nan_to_num) and report a
    finite, near-perfect curve. It refuses now, as require_finite_halves does in the refinement jobs."""
    import pytest
    from celeris.abinitio import NonFiniteMapError
    h1, h2, apix = _halves(n=32)
    tight = _tight(h1, h2, apix)
    for bad in (float("nan"), float("inf")):
        h2b = h2.clone()
        h2b[3, 4, 5] = bad
        with pytest.raises(NonFiniteMapError):
            fscset.fsc_set(h1, h2b, tight, apix, diameter_a=40.0)
        with pytest.raises(NonFiniteMapError):
            fscset.fsc_set(h2b.numpy(), h1.numpy(), tight, apix, diameter_a=40.0)


def test_fsc_of_float64_maps():
    """fsc_maps / corrected_masked_fsc on float64 maps (numpy arithmetic gives them): the shell sums were float32
    zeros, and index_add_ refused the float64 terms."""
    from celeris.abinitio import corrected_masked_fsc, fsc_maps
    h1, h2, _ = _halves(n=32)
    m = torch.ones_like(h1)
    f32 = fsc_maps(h1, h2)
    f64 = fsc_maps(h1.double(), h2.double())
    assert torch.allclose(f64.float(), f32, atol=1e-4)
    c64 = corrected_masked_fsc(h1.double(), h2.double(), m.double())
    assert torch.isfinite(c64[:10]).all()


def test_band_edge_cpu_reduces_mask_in_slabs():
    from torch.utils._python_dispatch import TorchDispatchMode

    class MaskAllocations(TorchDispatchMode):
        largest = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if torch.is_tensor(out) and out.dtype == torch.float64 and out.ndim == 3:
                self.largest = max(self.largest, out.numel())
            return out

    n = 33
    g = torch.Generator().manual_seed(2)
    h1 = torch.randn(n, n, n, generator=g)
    h2 = torch.randn(n, n, n, generator=g)
    tight = torch.linspace(0, 1, n)[:, None, None].expand(n, n, n)
    with MaskAllocations() as allocations:
        edge = fscset.band_edge_curve(h1, h2, tight, 1.0, k_cross=8, window=2)
    assert allocations.largest <= tight.numel() // 2

    w = tight.numpy().astype(np.float64)
    frac = np.mean(w ** 2) ** 2 / np.mean(w ** 4)
    k = np.fft.fftfreq(n) * n
    shells = np.rint(np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :n // 2 + 1] ** 2))
    expected = [(1 - fsc ** 2) / np.sqrt(2 * np.count_nonzero(shells == k) * frac)
                for k, fsc in zip(edge["shells"], edge["fsc"])]
    np.testing.assert_allclose(edge["se"], expected, atol=6e-5, rtol=0)
