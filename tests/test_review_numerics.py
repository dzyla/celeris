# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.


"""Small numerical rules found broken by review (CPU): half-spectrum weights of an odd box, the copy column's type,
local resolution's memory budget."""

import pathlib
import re

import numpy as np
import pytest
import torch

import celeris


@pytest.mark.parametrize("b", [16, 17, 32, 33])
def test_half_weights_stand_for_the_whole_plane(b):
    """Sum over a half spectrum with engine.half_weights (x 2) = the sum over the whole plane (Parseval): the last
    column of an odd box is not a Nyquist column and counts whole."""
    from celeris.engine import half_weights
    x = torch.randn(b, b, generator=torch.Generator().manual_seed(b))
    full = float(torch.fft.fft2(x, norm="forward").abs().pow(2).sum())
    half = float((torch.fft.rfft2(x, norm="forward").abs().pow(2) * half_weights(b, "cpu")[None, :]).sum()) * 2
    assert half == pytest.approx(full, rel=1e-5)


def test_copy_column_is_not_uint8():
    """The symmetry copy number of a particle table is int16 in every writer (uint8 wrapped past 255 copies and two
    copies of one particle then shared a (uid, copy) key)."""
    root = pathlib.Path(celeris.__file__).parent
    bad = re.compile(r"""["']copy["']\]? *=[^#]*astype\(np\.u?int8\)|\bcopy=[^#,]*astype\(np\.u?int8\)""")
    hits = [f"{p.name}:{i}" for p in sorted(root.glob("*.py")) for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if bad.search(ln)]
    assert not hits, hits


def test_localres_budget_follows_gpu_free(monkeypatch):
    """Local resolution sizes its windows from engine.gpu_free (the card's headroom, CELERIS_VRAM_GB, a shared GPU's
    share), not from the device's raw free memory."""
    from celeris import engine, localres
    monkeypatch.setattr(engine, "gpu_free", lambda dev: 1000 * 1024 ** 2)
    assert localres._budget("cpu", 4000.0) == 400 * 1024 ** 2
    assert localres._budget("cpu", 100.0) == 100 * 1024 ** 2


@pytest.mark.parametrize("bc,b", [(9, 12), (12, 9), (8, 12), (12, 8), (9, 13), (13, 9)])
def test_class_images_keep_their_centre_on_the_map_grid(bc, b):
    """classviews._to_grid cuts or pads class images to the map's box with the centre pixel bc // 2 at b // 2; an odd
    size against an even one was put one pixel off."""
    from celeris.classviews import _to_grid
    c = torch.zeros(1, bc, bc)
    c[0, bc // 2, bc // 2] = 1.0
    out = _to_grid(c, 1.0, b, 1.0)
    assert out.shape == (1, b, b)
    assert int(out[0].argmax()) == (b // 2) * b + b // 2


@pytest.mark.parametrize("bc,nb,b", [(9, 12, 12), (12, 9, 9), (9, 12, 16), (13, 8, 8), (8, 13, 13), (12, 16, 12)])
def test_resized_class_images_keep_their_centre(bc, nb, b):
    """classviews._to_grid on another pixel: the Fourier resize keeps pixel 0 in place, so the centre pixel bc // 2
    landed at bc // 2 * nb / bc (9 -> 12: pixel 5, not 6); resized about the centre it stays at nb // 2, then b // 2."""
    from celeris.classviews import _to_grid
    c = torch.zeros(1, bc, bc)
    c[0, bc // 2, bc // 2] = 1.0
    out = _to_grid(c, nb / bc, b, 1.0)
    assert out.shape == (1, b, b)
    assert int(out[0].argmax()) == (b // 2) * b + b // 2


def test_cli_star_export_says_once_that_the_contrast_is_mixed(tmp_path, capsys):
    """celeris -i file.cs with rows of both blob/sign values: the classification reads the other rows negated, the
    exported STAR names the original images - said once, however many STAR files are written."""
    from types import SimpleNamespace
    import pandas as pd
    from celeris.cli import write_relion_particles
    n = 4
    src = SimpleNamespace(mixed_sign=True, parts=pd.DataFrame({"rlnImageName": [f"{i + 1}@s.mrcs" for i in range(n)]}),
                          blocks={}, file_list=())
    st = dict(idx=np.arange(n), cls=np.zeros(n, int), psi=np.zeros(n), offsets=np.zeros((n, 2)), maxprob=np.ones(n),
              nsig=np.ones(n), loglik=np.zeros(n))
    write_relion_particles(str(tmp_path), None, src, st, "a")
    write_relion_particles(str(tmp_path), None, src, st, "b")
    said = capsys.readouterr().out
    assert said.count("both contrast signs") == 1 and (tmp_path / "a.star").exists() and (tmp_path / "b.star").exists()
    src2 = SimpleNamespace(**{**vars(src), "mixed_sign": False})
    del src2._mixed_sign_said
    write_relion_particles(str(tmp_path), None, src2, st, "c")
    assert "both contrast signs" not in capsys.readouterr().out


@pytest.mark.parametrize("b", [32, 33, 48])
def test_3d_alignment_band_stays_off_the_nyquist_column(b):
    """The 3D alignment band never holds an even box's Nyquist column: validation.align_shell stops at b / 2 - 1, and a
    radial band holds of the column kx = b / 2 at most the one sample (0, b / 2), at k = b / 2 itself. Inside the band
    the weighted half-spectrum sum is the whole plane's (Parseval)."""
    from celeris import abinitio as ab
    from celeris.validation import align_shell
    for res in (0.5, 1.0, 2.0, 3.7, 20.0):                      # (A, at 1 A/px: finer than Nyquist included)
        assert align_shell(float(b), res, b) <= b / 2 - 1
    fy, fx = ab.freqs(b, "cpu")
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    if b % 2 == 0:
        col = kr[:, -1] <= b / 2
        assert int(col.sum()) == 1 and bool(col[0])
    band = (kr >= 1) & (kr <= b / 2 - 1)
    assert not bool(band[:, b // 2].any()) or b % 2 == 1
    x = torch.randn(b, b, generator=torch.Generator().manual_seed(b))
    p_full = torch.fft.fft2(x, norm="forward").abs().pow(2)
    f1 = torch.fft.fftfreq(b, 1.0 / b)
    kr_full = torch.sqrt(f1[:, None] ** 2 + f1[None, :] ** 2)
    full = float(p_full[(kr_full >= 1) & (kr_full <= b / 2 - 1)].sum())
    half = float((torch.fft.rfft2(x, norm="forward").abs().pow(2)[band] * ab.half_plane_weight(fx, band)).sum()) * 2
    assert half == pytest.approx(full, rel=1e-5)


@pytest.mark.parametrize("b", [32, 48, 64])
def test_resume_mask_keeps_its_values_on_another_box(b):
    """refine_particles' resume mask given on another box keeps its voxel values (abinitio.mask_at_box): resized
    without (b / b1)^3 a soft sphere padded 48 -> 64 had a maximum of 0.42 and one cropped 48 -> 32 was 1 far into its soft edge."""
    from celeris import abinitio as ab
    n = 48
    r = torch.arange(n, dtype=torch.float32) - n // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    m = (0.5 + 0.5 * torch.cos(torch.pi * ((rr - 10) / 6).clamp(0, 1)))
    out = ab.mask_at_box(m, b, "cpu")
    assert out.shape == (b,) * 3
    assert float(out.max()) == pytest.approx(1.0, abs=0.02) and float(out.min()) >= 0
    assert float(out[b // 2, b // 2, b // 2]) == pytest.approx(1.0, abs=0.02)
    assert float(out.sum()) * (n / b) ** 3 == pytest.approx(float(m.sum()), rel=0.03)      # (the same volume)


@pytest.mark.parametrize("b", [24, 25])
def test_half_plane_scale_and_corr_are_the_whole_plane_ones(b):
    """abinitio.half_plane_scale / half_plane_corr over a half-spectrum band with half_plane_weight equal the
    least-squares scale and the correlation over the whole plane's band; summed without the weight the kx = 0 column
    counted twice in every sum."""
    from celeris import abinitio as ab
    g = torch.Generator().manual_seed(b)
    m = torch.randn(3, b, b, generator=g)
    x = 0.7 * m + 0.5 * torch.randn(3, b, b, generator=g)
    fy, fx = ab.freqs(b, "cpu")
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= b // 2 - 2)
    f1 = torch.fft.fftfreq(b, 1.0 / b)
    kf = torch.sqrt(f1[:, None] ** 2 + f1[None, :] ** 2)
    full = (kf >= 1) & (kf <= b // 2 - 2)
    X, M = torch.fft.fft2(x, norm="forward")[:, full], torch.fft.fft2(m, norm="forward")[:, full]
    a_full = (X.conj() * M).real.sum(1) / (M.abs() ** 2).sum(1)
    c_full = (X.conj() * M).real.sum(1) / ((X.abs() ** 2).sum(1).sqrt() * (M.abs() ** 2).sum(1).sqrt())
    xh, mh = torch.fft.rfft2(x, norm="forward")[:, band], torch.fft.rfft2(m, norm="forward")[:, band]
    w = ab.half_plane_weight(fx, band)
    assert torch.allclose(ab.half_plane_scale(xh, mh, w), a_full, atol=1e-5)
    assert torch.allclose(ab.half_plane_corr(xh, mh, w), c_full, atol=1e-5)
    plain = (xh.conj() * mh).real.sum(1) / (mh.abs() ** 2).sum(1)
    assert float((plain - a_full).abs().max()) > 1e-4               # (the unweighted sums are another estimate)


def test_scale_fits_carry_the_half_plane_weight():
    """The four scale / correlation fits over half spectra use the weight (source check: the unweighted forms are
    gone from the functions)."""
    root = pathlib.Path(celeris.__file__).parent
    src = {n: (root / n).read_text(encoding="utf-8") for n in ("abinitio.py", "jobs_report.py", "ctfrefine.py", "tomo_refine_terms.py")}
    assert "(x.conj() * mdl).real.sum(1)" not in src["abinitio.py"]
    assert "(x.conj() * P).real.sum() / (P.abs() ** 2).sum()" not in src["jobs_report.py"]
    assert "(x.conj() * m_).real.sum(1, keepdim=True)" not in src["ctfrefine.py"]
    assert "isig = ab.half_plane_weight(fx, band)" in src["tomo_refine_terms.py"]
    # CtfRefine's whole-plane weight: an even box's Nyquist column once, as kx = 0 (it counted twice)
    assert "herm = torch.where(fxb > 0, 2.0, 1.0)" not in src["ctfrefine.py"]
    assert "herm = 2.0 * half_weights(b, dev)" in src["ctfrefine.py"]


def test_noise_accumulators_take_counts_past_float32():
    """refine_particles' residual sums per shell are wide (float64): a float32 sum at 2^33 coefficients no longer
    takes a batch's count. The group sums take float32 batches into wide accumulators."""
    from celeris import abinitio as ab
    from celeris import gpu
    wd = gpu.wide("cpu")
    assert wd == torch.float64
    big = float(2 ** 33)
    assert float(torch.tensor(big, dtype=torch.float32) + 256.0) == big          # (the float32 sum: the add is lost)
    rpg = torch.full((2, 3), big, dtype=wd)
    rcg = torch.full((2, 3), big, dtype=wd)
    ab._group_noise_add(rpg, rcg, torch.tensor([0, 0, 1]), torch.ones(3, 3), torch.full((3,), 256.0))
    assert rpg[0].tolist() == [big + 2] * 3 and rpg[1].tolist() == [big + 1] * 3
    assert rcg[0].tolist() == [big + 512] * 3 and rcg[1].tolist() == [big + 256] * 3
    src = (pathlib.Path(celeris.__file__).parent / "abinitio.py").read_text(encoding="utf-8")
    assert "rp, rc = torch.zeros(len(sigma2), device=d, dtype=wd_)" in src
    eng = (pathlib.Path(celeris.__file__).parent / "engine.py").read_text(encoding="utf-8")
    assert "pop=torch.zeros(self.p.n_classes, device=dev, dtype=gpu.wide(dev))" in eng


@pytest.mark.parametrize("b", [16, 17, 32, 33])
def test_half_plane_weight_is_the_whole_plane_up_to_nyquist(b):
    """abinitio.half_plane_weight over the whole half spectrum (every column, the even box's Nyquist column included)
    equals engine.half_weights: the weighted half-spectrum sum x 2 is the whole plane's (Parseval). Before, an even box's
    Nyquist column counted whole: a band reaching it summed those frequencies twice. Regression guard, eight cases
    (six refinements and HCN1 LocalRefine with two focus masks, RTX PRO 4500): the three LocalRefine cases identical to
    0.0001, the Refine3D cases within the spread of repeats of one code state (CB1 0.6081 / 0.6081 before, 0.6048 /
    0.6080 after; repeats of the state before: 0.6053 / 0.6079)."""
    from celeris import abinitio as ab
    from celeris.engine import half_weights
    fy, fx = ab.freqs(b, "cpu")
    band = torch.ones(b, b // 2 + 1, dtype=torch.bool)
    w = ab.half_plane_weight(fx, band).reshape(b, b // 2 + 1)
    assert torch.equal(w, half_weights(b, "cpu")[None, :].expand(b, -1))
    x = torch.randn(b, b, generator=torch.Generator().manual_seed(b))
    full = float(torch.fft.fft2(x, norm="forward").abs().pow(2).sum())
    half = float((torch.fft.rfft2(x, norm="forward").abs().pow(2)[band] * ab.half_plane_weight(fx, band)).sum()) * 2
    assert half == pytest.approx(full, rel=1e-5)
