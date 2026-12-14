# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Directional FSC (3DFSC / cFAR): half maps = one map + independent noise; with the signal removed from a 30 deg cone
about z beyond 20 A (a missing cone), the cones along z lose resolution, the ones in the xy plane keep it, and
sphericity and cFAR drop; the isotropic pair stays round (CPU or GPU, seconds)."""
import numpy as np

from celeris.diagnostics import (directional_fsc_3d, directional_fsc_volume, directional_summary,
                                   write_directional_fsc)


def _halves(n=64, apix=2.0, cone_deg=0.0, seed=0):
    rng = np.random.default_rng(seed)
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((n, n, n))
    for _ in range(40):                                     # a lumpy particle of 2-px blobs inside r = 20 px
        c = rng.normal(0, 7, 3)
        vol += np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * 2.0 ** 2))
    F = np.fft.fftn(vol)
    k = np.fft.fftfreq(n)
    kz, ky, kx = np.meshgrid(k, k, k, indexing="ij")
    kr = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    if cone_deg:
        cos = np.abs(kz) / np.maximum(kr, 1e-9)
        F[(cos > np.cos(np.radians(cone_deg))) & (kr > apix / 20)] = 0
    s = np.real(np.fft.ifftn(F))
    s /= s.std()
    sig = 0.6
    return s + sig * rng.normal(size=s.shape), s + sig * rng.normal(size=s.shape), apix


def test_isotropic_vs_missing_cone(tmp_path):
    h1, h2, apix = _halves()
    iso = directional_fsc_3d(h1, h2, apix, n_cones=150)
    # cryoSPARC's cFAR (r^2-weighted area to each cone's crossing) scales as the cube of the crossing shell, so the
    # isotropic map's +-4 % spread of crossings (sphericity 0.96) reads ~0.66 (0.8 held for the old unweighted area)
    assert iso["sphericity"][0.143] > 0.95 and iso["cfar"] > 0.6, (iso["sphericity"], iso["cfar"])
    assert iso["anisotropy"] < 1.4
    h1, h2, apix = _halves(cone_deg=30)
    mc = directional_fsc_3d(h1, h2, apix, n_cones=150)
    u, r = mc["directions"], mc["res_a"][0.143]
    along_z, in_plane = r[np.abs(u[:, 2]) > 0.98], r[np.abs(u[:, 2]) < 0.2]
    assert along_z.min() > 1.5 * in_plane.max(), (along_z.min(), in_plane.max())
    assert np.abs(u[np.argmax(r), 2]) > 0.85                  # the worst cone points along the missing cone
    assert mc["sphericity"][0.143] < 0.9 < iso["sphericity"][0.143]
    assert mc["cfar"] < 0.5 < iso["cfar"]
    assert directional_summary(mc)["warnings"] and not directional_summary(iso)["warnings"]
    v = directional_fsc_volume(mc, 32)
    assert v.shape == (32, 32, 32) and v[16, 16, 16] == 1.0
    assert v[16 + 12, 16, 16] < v[16, 16, 16 + 12]           # low FSC along kz, high along kx at the same shell
    s = write_directional_fsc(str(tmp_path), h1, h2, apix, name="dfsc", n_cones=60, volume_size=32, log=lambda *a: None)
    assert (tmp_path / "dfsc.png").exists() and (tmp_path / "dfsc.mrc").exists() and (tmp_path / "dfsc.json").exists()
    assert s["cones"] > 50 and s["warnings"] and "directions" not in s


def test_tight_mask_does_not_carry_cones_to_nyquist():
    """A tight mask correlates two half maps by itself; uncorrected, every cone then read Nyquist and the map looked
    'isotropic' (our set B Refine3D: 300 cones at 7.51 A, corrected global 11.3 A). Corrected per cone, the
    cones follow the signal's own band edge."""
    import torch
    from celeris.abinitio import corrected_masked_fsc
    n, apix = 64, 2.0
    g = torch.Generator().manual_seed(0)
    k = torch.sqrt(sum(f ** 2 for f in torch.meshgrid(*(torch.fft.fftfreq(n),) * 2, torch.fft.rfftfreq(n),
                                                       indexing="ij")))
    r = torch.arange(n) - n // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2).float()
    blob = (rr < 10).float()
    sig = torch.fft.irfftn(torch.fft.rfftn(torch.randn(n, n, n, generator=g) * blob) * (k < 0.15), s=(n, n, n))
    h1 = sig + 0.3 * sig.std() * torch.randn(n, n, n, generator=g)       # shared signal only below 13 A
    h2 = sig + 0.3 * sig.std() * torch.randn(n, n, n, generator=g)
    mask = (rr < 9).float()                                          # hard and inside the density: worst case
    plain = directional_fsc_3d(h1.numpy(), h2.numpy(), apix, mask.numpy(), n_cones=60, correct=False, device="cpu")
    corr = directional_fsc_3d(h1.numpy(), h2.numpy(), apix, mask.numpy(), n_cones=60, device="cpu")
    nyq = 2 * apix
    assert np.median(plain["res_a"][0.143]) < nyq * 1.3              # the artefact this guards against
    glob = n * apix / max(1e-3, __import__("celeris.maputil", fromlist=["x"]).fsc_crossing(
        corrected_masked_fsc(h1, h2, mask).numpy(), 0.143))
    assert np.median(corr["res_a"][0.143]) > nyq * 2                  # back near the 13 A band edge
    assert abs(corr["global_res_a"][0.143] - glob) / glob < 0.15     # and the global curve agrees with the 1D one
    assert corr["corrected"] and not plain["corrected"]
