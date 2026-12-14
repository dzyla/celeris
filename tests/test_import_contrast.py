# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ImportParticles' contrast decision (importparticles._flip_sign, proteincontrast.decide) on synthetic CTF-modulated
particles: True (dark), False (white) or None (undetermined: the import refuses and asks for invert). Covers a solid
blob and a hollow capsid-like shell, white and dark, corrupt images (the case that made an imported AAV2 stack, white
as deposited, read dark with a centre-ring rule), tightly boxed capsids with the particle size unknown, a large virus whose
lowest frequencies are weaker than the CTF model says (read dark by a strongest-ring rule), weak
evidence, tiny and empty samples, phase-flipped stacks and negative stain. CPU, ~20 s.

    CELERIS_DEVICE=cpu pytest -q tests/test_import_contrast.py
"""
import numpy as np
import pandas as pd
import pytest
import torch

from celeris import importparticles as ip
from celeris.engine import Optics, ctf_2d, freqs


class _Stack:
    """The few attributes _flip_sign reads of a particle source."""

    def __init__(self, imgs, ctf, apix, optics, blocks=None):
        self.imgs, self.ctf, self.apix, self.optics = imgs, ctf, apix, optics
        self.box = imgs.shape[-1]
        self.file_idx = np.zeros(len(imgs), int)
        self.blocks = blocks or {}

    def _read(self, fi, rows):
        return None, self.imgs[np.asarray(rows)]


def _proj(b, apix, ro, ri=0.0):
    c = (np.arange(b) - b // 2) * apix
    r = np.hypot(*np.meshgrid(c, c, indexing="ij"))
    return 2 * np.sqrt(np.clip(ro ** 2 - r ** 2, 0, None)) - 2 * np.sqrt(np.clip(ri ** 2 - r ** 2, 0, None))


def _ctf_images(proj, n, apix, df=(8000, 20000), noise=3.0, kv=300.0, q0=0.1, seed=0, flip=False, lowcut=0.0):
    rng = np.random.default_rng(seed)
    b = proj.shape[-1]
    optics = Optics(kv, 2.7, q0)
    d = rng.uniform(df[0], df[1], n)
    ctf = np.stack([d, d, np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n)], 1).astype(np.float32)
    fy, fx = freqs(b, "cpu")
    cc = ctf_2d(torch.as_tensor(ctf), optics, fy, fx, b * apix)
    if flip:                                                    # a phase-flipped stack: |CTF| x the projection
        cc = cc.abs()
    if lowcut > 0:                      # frequencies below ~1 / lowcut A weaker than the CTF model says
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / (b * apix)
        cc = cc * (1 - torch.exp(-0.5 * (kr * lowcut) ** 2))
    ft = torch.fft.rfft2(torch.as_tensor(proj, dtype=torch.float32), norm="forward")
    imgs = torch.fft.irfft2(cc * ft, s=(b, b), norm="forward").numpy()     # white protein: x = CTF * projection
    imgs = imgs / imgs.std() + rng.normal(0, noise, imgs.shape)
    return imgs.astype(np.float32), ctf, optics


def _particles(shell: bool, n=300, b=96, apix=2.5, seed=0):
    imgs, ctf, optics = _ctf_images(_proj(b, apix, 90.0, 65.0 if shell else 0.0), n, apix, seed=seed)
    rng = np.random.default_rng(seed + 1)
    imgs[7] = 1e6 * rng.normal(size=(b, b))                     # a corrupt image: its background sd far from the rest
    imgs[11, b // 2 - 2:b // 2 + 2, b // 2 - 2:b // 2 + 2] = -1e5  # a corrupt patch (10^4 - 10^5 sd) on a normal
    return imgs, ctf, apix, optics                              # background, as AAV2's: left out by its maximum


def test_white_and_dark_blob_and_shell():
    for shell in (False, True):
        imgs, ctf, apix, optics = _particles(shell)
        rows = np.arange(len(imgs))
        for radius in (100.0, None):                            # given, and unknown (the import's particle size 0)
            info = {}
            assert ip._flip_sign(_Stack(imgs, ctf, apix, optics), rows, radius, info) is False, (shell, radius, info)
            assert info["images"] == len(imgs) - 2 and info["decision"] == "white"    # both corrupt ones left out
            assert ip._flip_sign(_Stack(-imgs, ctf, apix, optics), rows, radius, info) is True, (shell, radius, info)


def test_tightly_boxed_capsid_with_the_size_unknown():
    """A thin 500 A shell boxed at 1.1 x its diameter: with a default radius of 0.3 x box the background ring lies
    inside the wall and the profile stops before it - read dark every time. Background is the box's corners."""
    apix = 4.0
    b = int(round(1.1 * 500 / apix / 2)) * 2
    imgs, ctf, optics = _ctf_images(_proj(b, apix, 250.0, 220.0), 150, apix, df=(10000, 25000), noise=2.0)
    rows = np.arange(len(imgs))
    info = {}
    assert ip._flip_sign(_Stack(imgs, ctf, apix, optics), rows, None, info) is False, info
    assert info["background"] == "box corners"
    assert ip._flip_sign(_Stack(-imgs, ctf, apix, optics), rows, None, info) is True, info
    # a radius too large for the box: the corners as well
    assert ip._flip_sign(_Stack(imgs, ctf, apix, optics), rows, 250.0, info) is False, info
    assert info["background"] == "box corners"


def _virus(core: float, lowcut: float, n=300, apix=8.0, R=475.0):
    """A 950 A virus boxed at 1.65 x: a 60 A shell, a core of `core` x its density, CTF at 1.5 - 3 um."""
    b = int(round(1.65 * R / apix)) * 2
    return _ctf_images(_proj(b, apix, R, R - 60.0) + core * _proj(b, apix, R - 60.0), n, apix, df=(15000, 30000),
                       q0=0.07, lowcut=lowcut)


def test_large_virus_with_weak_low_frequencies():
    """A 950 A virus whose lowest frequencies are weaker than modelled (as a real one): the restored average has a dark undershoot outside the
    capsid stronger than the capsid - the strongest ring read it dark. Its outer edge still steps down: white, either
    radius; negated: dark."""
    for lowcut in (0.0, 150.0, 300.0):
        imgs, ctf, optics = _virus(0.5, lowcut)
        rows = np.arange(len(imgs))
        for radius in (475.0, None):
            info = {}
            assert ip._flip_sign(_Stack(imgs, ctf, 8.0, optics), rows, radius, info) is False, (lowcut, radius, info)
            assert info["rule"] == "outer edge" and info["subsets"] == 8 and info["subset_ratio_min"] > 1.3
            if lowcut:
                assert -info["profile_min"] > info["profile_max"]          # the trap of a strongest-ring rule
            assert ip._flip_sign(_Stack(-imgs, ctf, 8.0, optics), rows, radius, info) is True, (lowcut, radius, info)


def test_hollow_capsid_without_low_frequencies_is_undetermined():
    """An empty 950 A shell whose low frequencies are missing: the wall's inner rise and outer drop are about equal -
    undetermined (the import asks), never the wrong sign."""
    imgs, ctf, optics = _virus(0.0, 200.0)
    for sign in (1, -1):
        info = {}
        assert ip._flip_sign(_Stack(sign * imgs, ctf, 8.0, optics), np.arange(len(imgs)), 475.0, info) is None, info
        assert "outer edge is not clear" in info["reason"]


def test_weak_evidence_is_undetermined():
    rng = np.random.default_rng(3)
    n, b, apix = 120, 64, 3.0
    imgs = rng.normal(0, 1, (n, b, b)).astype(np.float32)       # no particle at all
    _, ctf, optics = _ctf_images(_proj(b, apix, 60.0), n, apix)
    info = {}
    assert ip._flip_sign(_Stack(imgs, ctf, apix, optics), np.arange(n), 60.0, info) is None, info
    assert info["decision"] == "undetermined"


def test_tiny_and_empty_samples():
    imgs, ctf, apix, optics = _particles(False, n=12)           # 12 images, 2 of them corrupt: 10 clean
    info = {}
    assert ip._flip_sign(_Stack(imgs, ctf, apix, optics), np.arange(12), 100.0, info) is False, info
    assert info["images"] == 10
    sub = np.r_[0:6, 7, 11]                                     # 8 images, 2 corrupt: never put back in
    assert ip._flip_sign(_Stack(imgs, ctf, apix, optics), sub, 100.0, info) is None, info
    assert ip._flip_sign(_Stack(imgs, ctf, apix, optics), np.array([], int), 100.0, info) is None
    assert ip._flip_sign(_Stack(imgs, ctf, apix, optics), np.arange(12), 0.0, info) is False    # radius 0: unknown


def test_phase_flipped_stack_is_not_flipped_again():
    apix, b = 2.5, 96
    imgs, ctf, optics = _ctf_images(_proj(b, apix, 90.0), 200, apix, flip=True)
    blocks = {"optics": pd.DataFrame({"rlnOpticsGroup": [1], "rlnCtfDataArePhaseFlipped": [1]})}
    assert ip._phase_flipped(_Stack(imgs, ctf, apix, optics, blocks))
    info = {}
    assert ip._flip_sign(_Stack(imgs, ctf, apix, optics, blocks), np.arange(200), 100.0, info) is False, info
    assert info["phase_flipped_input"] is True
    assert ip._flip_sign(_Stack(-imgs, ctf, apix, optics, blocks), np.arange(200), 100.0, info) is True, info


def _stain(n=200, b=80, apix=3.0, rim=2.0, seed=1):
    """A stain particle: white (stain excluded where the protein is), a dark rim of pooled stain `rim` x its contrast."""
    rng = np.random.default_rng(seed)
    c = (np.arange(b) - b // 2) * apix
    r = np.hypot(*np.meshgrid(c, c, indexing="ij"))
    p = np.exp(-(r / 40.0) ** 2) - rim * np.exp(-((r - 70.0) / 8.0) ** 2)
    return (p[None] + rng.normal(0, 1.0, (n, b, b))).astype(np.float32), p


def test_stain_reads_the_middle():
    """No CTF, a rim twice the particle's contrast: the strongest ring is the rim; stain=True (or no-CTF optics, or the
    import's ctf none) decides from the particle's middle instead."""
    imgs, _ = _stain()
    n = len(imgs)
    ctf = np.zeros((n, 6), np.float32)
    ctf[:, 5] = 1
    rows = np.arange(n)
    for optics, kw in ((Optics(120.0, 2.7, 0.1, no_ctf=True), dict(stain=True)),
                       (Optics(120.0, 2.7, 0.1, no_ctf=True), {}),
                       (Optics(120.0, 2.7, 0.1), dict(no_ctf=True))):
        info = {}
        assert ip._flip_sign(_Stack(imgs, ctf, 3.0, optics), rows, 60.0, info, **kw) is False, (kw, info)
        assert info["rule"] == "centre"
        assert ip._flip_sign(_Stack(-imgs, ctf, 3.0, optics), rows, 60.0, info, **kw) is True, (kw, info)


def test_stain_with_ctf_values_without_the_stain_setting():
    """A stain stack imported with fitted CTF values at 120 kV and stain left unset: the ring rule alone could read the
    rim; with both rules read, the result is right or undetermined, never the wrong sign."""
    apix, b, n = 3.0, 80, 200
    _, p = _stain(n=n, b=b, apix=apix)
    for rim in (0.5, 2.0):
        _, p = _stain(n=1, b=b, apix=apix, rim=rim)
        imgs, ctf, optics = _ctf_images(p, n, apix, df=(10000, 20000), noise=1.0, kv=120.0, q0=0.35, seed=2)
        for sign in (1, -1):
            info = {}
            d = ip._flip_sign(_Stack(sign * imgs, ctf, apix, optics), np.arange(n), 60.0, info)
            assert d is None or d == (sign < 0), (rim, sign, info)
        info = {}                                               # stain set: the middle (weak under a 2 x rim: kept)
        d = ip._flip_sign(_Stack(imgs, ctf, apix, optics), np.arange(n), 60.0, info, stain=True)
        assert d is False if rim < 1 else d in (False, None), (rim, info)


def test_a_profile_without_an_edge_decides_nothing():
    """Too few radii inside the background (a small particle on a coarse sampling) or a flat profile gives no edge of
    either sign: undetermined - 0 / 0 once read as dark, in the whole sample and in each part."""
    from celeris import proteincontrast as pc
    assert np.isnan(pc.edge_ratio(0.0, 0.0)) and pc.edge_ratio(2.0, 0.0) == pc.RATIO_CAP
    b2, box_a = 16, 160.0                               # 10 A sampling
    c = (np.arange(b2) - b2 // 2) * 10.0
    blob = np.exp(-(np.hypot(*np.meshgrid(c, c, indexing="ij")) / 12.0) ** 2)
    num = torch.fft.rfft2(torch.as_tensor(blob, dtype=torch.float32), norm="forward")
    den = torch.ones(num.shape)
    for bg_lo in (15.0, 35.0):                          # 2 and 4 radii inside the background
        info = {}
        d = pc.decide([num * 100] * 8, [den * 100] * 8, [100] * 8, 0.1, box_a, bg_lo, info=info)
        if bg_lo < 30:
            assert d is None and "too short or flat" in info["reason"], info
            assert info["edge_ratio"] is None and info["subset_ratio_min"] is None
        else:
            assert d is False, info                     # the same blob with room for its edge: white


def test_engine_reads_the_stack_again_unmasked():
    """Classifier2D polarity auto on files read directly decides as the import does, on the source's own images (the
    loaded spectra are masked to the particle: background and outer edge hidden); undecided: it refuses."""
    from types import SimpleNamespace
    from celeris.engine import Classifier2D
    imgs, ctf, optics = _virus(0.5, 150.0, n=200)
    for sign, want in ((1, False), (-1, True)):
        e = Classifier2D.__new__(Classifier2D)
        e.p, e.source_kind, e.radius_a = SimpleNamespace(polarity=0), "relion", 475.0
        e.log = lambda *a: None
        e._sample = lambda n: torch.randperm(200)[:n]               # the engine's draw of its active particles
        e._contrast_src = _Stack(sign * imgs, ctf, 8.0, optics)
        e._check_polarity(None)
        assert e.flip is want and e._contrast_src is None
    e._sample = lambda n: torch.randperm(60)[:n]
    e._contrast_src = _Stack(np.random.default_rng(4).normal(size=(60, 64, 64)).astype(np.float32), ctf[:60], 8.0,
                             optics)
    with pytest.raises(ValueError, match="could not be decided.*--invert.*--no-invert"):
        e._check_polarity(None)
    e.p = SimpleNamespace(polarity=1)                                # forced: the source is not kept either
    e._check_polarity(None)
    assert e.flip is False and e._contrast_src is None


def test_nan_defocus_rows_and_masked_stacks():
    """A sampled row whose defocus is NaN is left out (its CTF would turn the whole average NaN); a stack masked to a
    circle (zero corners) takes its background inside the mask."""
    imgs, ctf, apix, optics = _particles(False)
    ctf = ctf.copy()
    ctf[[3, 30], 0] = np.nan
    info = {}
    assert ip._flip_sign(_Stack(imgs, ctf, apix, optics), np.arange(len(imgs)), 100.0, info) is False, info
    assert info["images"] == len(imgs) - 4                       # 2 corrupt images, 2 NaN defocus
    b = imgs.shape[-1]
    c = np.arange(b) - b // 2
    disc = (np.hypot(*np.meshgrid(c, c, indexing="ij")) < 0.45 * b).astype(np.float32)
    imgs, ctf, apix, optics = _particles(False)
    for sign, want in ((1, False), (-1, True)):
        info = {}
        d = ip._flip_sign(_Stack(sign * imgs * disc, ctf, apix, optics), np.arange(len(imgs)), 100.0, info)
        assert d is want and "circular mask" in info["background"], info


def test_a_part_without_an_edge_leaves_it_undecided():
    """The whole sample shows a clear (dark) edge but one part shows none: undetermined, and the record says how many
    parts had no edge."""
    from celeris import proteincontrast as pc
    b2, box_a = 32, 320.0
    c = (np.arange(b2) - b2 // 2) * 10.0
    blob = -np.exp(-(np.hypot(*np.meshgrid(c, c, indexing="ij")) / 40.0) ** 2)            # dark protein
    num = torch.fft.rfft2(torch.as_tensor(blob, dtype=torch.float32), norm="forward")
    den = torch.ones(num.shape)
    info = {}
    assert pc.decide([num * 100] * 8, [den * 100] * 8, [100] * 8, 0.1, box_a, 120.0, info=info) is True
    info = {}
    nums = [num * 100] * 7 + [torch.zeros_like(num)]                                       # one part: flat
    assert pc.decide(nums, [den * 100] * 8, [100] * 8, 0.1, box_a, 120.0, info=info) is None, info
    assert info["edge_ratio"] < 1 / pc.EDGE_MARGIN and info["subsets_without_edge"] == 1
    assert "1 without an edge" in ip.contrast_numbers(dict(info, rule="outer edge"))


def test_non_finite_ctf_values_and_centre():
    """A NaN phase shift or B-factor in a sampled row leaves that image out (it would turn the average NaN); a NaN
    middle under the stain rule is undetermined, never white."""
    imgs, ctf, apix, optics = _particles(False)
    ctf = ctf.copy()
    ctf[5, 3], ctf[40, 4] = np.nan, np.inf
    info = {}
    assert ip._flip_sign(_Stack(imgs, ctf, apix, optics), np.arange(len(imgs)), 100.0, info) is False, info
    assert info["images"] == len(imgs) - 4
    bad = np.full_like(ctf, np.nan)                                     # every row: no image left at all
    info = {}
    assert ip._flip_sign(_Stack(imgs, bad, apix, optics), np.arange(len(imgs)), 100.0, info, stain=True) is None
