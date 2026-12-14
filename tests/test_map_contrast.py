# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The sign check of a map's strongest density (maputil.map_contrast, jobs.contrast_warnings): white protein passes,
the same map negated (particles that went in with the protein dark) is flagged. CPU, seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_map_contrast.py
"""
import numpy as np

from celeris import jobs
from celeris.maputil import DARK_SHARE, map_contrast


def _phantom(n=96, apix=2.0, shell=False, seed=0):
    """Blobs inside a 70 A sphere (shell: a hollow capsid-like shell 55-70 A), a ripple of CTF-like ringing and noise."""
    rng = np.random.default_rng(seed)
    c = (np.arange(n) - n // 2) * apix
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    v = np.zeros((n,) * 3, np.float32)
    for _ in range(60):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        p = d * (rng.uniform(55, 70) if shell else rng.uniform(0, 60))
        v += np.exp(-((x - p[2]) ** 2 + (y - p[1]) ** 2 + (z - p[0]) ** 2) / (2 * 6.0 ** 2)).astype(np.float32)
    v -= 0.05 * np.cos(2 * np.pi * r / 40.0) * np.exp(-r / 80.0)          # weak negative ringing
    v += rng.normal(0, 0.02, v.shape).astype(np.float32)
    return v, apix


def test_white_maps_pass_and_negated_maps_are_flagged():
    for shell in (False, True):
        v, apix = _phantom(shell=shell)
        w, d = map_contrast(v, apix), map_contrast(-v, apix)
        assert not w["dark"] and w["negative_share"] < 0.1, (shell, w)
        assert d["dark"] and d["negative_share"] >= DARK_SHARE, (shell, d)


def test_contrast_warnings_in_the_summary():
    v, apix = _phantom()
    out = {}
    assert jobs.contrast_warnings([v], apix, out, log=lambda *a: None) == []
    assert out["contrast"]["dark"] is False
    out = {}
    w = jobs.contrast_warnings([-v], apix, out, log=lambda *a: None)
    assert len(w) == 1 and "protein is dark" in w[0] and out["contrast"]["dark"] is True
    out = {}                                            # per class: labelled, empty classes skipped
    w = jobs.contrast_warnings([v, None, -v], apix, out, labels=["class 1", "class 2", "class 3"], log=lambda *a: None)
    assert len(w) == 1 and w[0].startswith("class 3:") and out["contrast"][1] is None


def test_binned_and_unbinned_agree():
    v, apix = _phantom(n=128, apix=0.8)                 # binned 4x inside map_contrast (8 A / 2.5 / 0.8)
    for sign in (1, -1):
        binned = map_contrast(sign * v, apix)
        plain = map_contrast(sign * v, apix, res_a=2.0)  # (res_a / 2.5 < apix: no binning)
        assert binned["dark"] == plain["dark"] == (sign < 0), (binned, plain)
        assert abs(binned["negative_share"] - plain["negative_share"]) < 0.1, (binned, plain)


def _ball(n, apix, R, noise, seed=0, rim=0.0):
    """A textured protein ball of radius R (A) in an n^3 box, voxel noise `noise` x its density; rim: a stain-like
    negative layer 10 A thick outside it, `rim` x its density."""
    rng = np.random.default_rng(seed)
    c = (np.arange(n) - n // 2) * apix
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    v = (r < R).astype(np.float32) * (1 + 0.3 * rng.normal(size=(n,) * 3)).astype(np.float32)
    v -= rim * ((r >= R) & (r < R + 10)).astype(np.float32)
    return v + rng.normal(0, noise, v.shape).astype(np.float32)


def test_small_particle_in_a_large_box():
    """A 20 A ball in a 320 A box fills 0.3 % of the sphere: the top 1 % of the sphere was half solvent noise (0.28 -
    0.35, a warning). The top set is now a share of the particle's own voxels."""
    for noise in (0.05, 0.2, 0.4):
        v = _ball(128, 2.5, 20.0, noise)
        w, d = map_contrast(v, 2.5), map_contrast(-v, 2.5)
        assert w["negative_share"] < 0.05 and not w["dark"], (noise, w)
        assert d["dark"], (noise, d)
    v = _ball(128, 2.5, 20.0, 3.0)                      # no particle above the noise: not measured, no warning
    assert map_contrast(v, 2.5) == dict(negative_share=None, dark=False)


def test_stain_like_rim():
    for rim in (0.3, 1.0):
        v = _ball(96, 2.5, 50.0, 0.1, rim=rim)
        assert not map_contrast(v, 2.5)["dark"] and map_contrast(-v, 2.5)["dark"], rim


def test_inputs_it_cannot_read():
    v, apix = _phantom()
    assert map_contrast([v], apix)["dark"] is False and map_contrast([-v], apix)["dark"] is True    # one map in a list
    assert map_contrast([None], apix)["negative_share"] is None
    assert map_contrast(np.zeros((40, 40, 30), np.float32), apix)["negative_share"] is None     # not cubic
    assert map_contrast(np.zeros((40,) * 3, np.float32), apix)["negative_share"] is None         # empty
    out = {}                                            # several maps without labels: every one kept
    w = jobs.contrast_warnings([v, -v], apix, out, log=lambda *a: None)
    assert len(w) == 1 and isinstance(out["contrast"], list) and len(out["contrast"]) == 2


def test_half_map_pairs_are_averaged():
    v, apix = _phantom()
    out = {}
    w = jobs.contrast_warnings([(-v, -v * 0.9)], apix, out, log=lambda *a: None)
    assert len(w) == 1 and out["contrast"]["dark"] is True


def test_tightly_boxed_shell_read_with_half_maps():
    """A capsid shell reaching the box's outer shell: that shell's 'noise' is its own density (the map check read
    None); half maps give the noise as their difference wherever the particle is."""
    rng = np.random.default_rng(5)
    n, apix = 96, 2.5
    c = (np.arange(n) - n // 2) * apix
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    ro = 0.95 * n * apix / 2
    v = ((r < ro) & (r >= ro - 25)).astype(np.float32) * (1 + 0.3 * rng.normal(size=(n,) * 3)).astype(np.float32)
    h1, h2 = (v + rng.normal(0, 0.4, v.shape).astype(np.float32) for _ in range(2))
    assert map_contrast((h1, h2), apix)["dark"] is False
    assert map_contrast((-h1, -h2), apix)["dark"] is True
