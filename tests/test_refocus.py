# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CTF refocusing into a compact box (engine.refocus_images / refocus_mv, Params.refocus_a; EXPERIMENTAL).

A particle confined to a disc, imaged with a defocus whose point spread exceeds the compact box's margin:
 - the refocused, whitened image follows its model CTF m / sqrt(v) times the particle's own spectrum (slope ~1 at
   high resolution), where the plain cut has lost most of the signal;
 - white noise through the same path stays white;
 - at low resolution the model is |c| (the phase-flipped image).
"""
import math
from dataclasses import replace

import numpy as np
import torch

from celeris.engine import (Optics, ctf_2d, freqs, refocus_images, refocus_mv, refocus_tables, soft_circle)

B, BS, APIX, PART_PX = 256, 128, 1.2, 96.0


def _setup(defocus=22000.0, n=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    disc = soft_circle(B, PART_PX / 2 - 4, 3.0, "cpu")
    s = torch.randn(n, B, B, generator=g) * disc                      # white signal confined to the particle
    opt = Optics(300.0, 2.7, 0.07)
    rows = torch.zeros(n, 6)
    rows[:, 0] = defocus + 300 * torch.randn(n, generator=g)
    rows[:, 1] = rows[:, 0] - 200
    rows[:, 2] = 30.0
    rows[:, 5] = 1.0
    fy, fx = freqs(B, "cpu")
    c = ctf_2d(rows, opt, fy, fx, B * APIX)
    x = torch.fft.irfft2(torch.fft.rfft2(s, norm="forward") * c, s=(B, B), norm="forward")
    W, gt, gw = refocus_tables(BS, PART_PX)
    ropt = replace(opt, refocus=(APIX, tuple(gt.tolist()), tuple(gw.tolist())))
    lo = B // 2 - BS // 2
    s_small = torch.fft.rfft2(s[:, lo:lo + BS, lo:lo + BS], norm="forward")
    return s_small, x, rows, opt, ropt, W


def _slope(data, model, sel):
    """Least-squares slope of data on model over the Fourier pixels sel (complex)."""
    d, m = data[:, sel], model[:, sel]
    return float((d * m.conj()).real.sum() / (m.abs() ** 2).sum())


def _bands():
    fy, fx = freqs(BS, "cpu")
    k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    res = BS * APIX / k.clamp_min(1e-6)
    return (res < 40) & (res > 12), (res < 5.0) & (res > 3.0) & (k < BS / 2 - 1)


def test_refocused_image_follows_its_model_where_the_plain_cut_lost_the_signal():
    s_small, x, rows, opt, ropt, W = _setup()
    fy, fx = freqs(BS, "cpu")
    low, high = _bands()
    y = refocus_images(x, rows, opt, APIX, BS, W, ropt)
    model = ctf_2d(rows, ropt, fy, fx, BS * APIX) * s_small
    assert 0.9 < _slope(y, model, low) < 1.1
    assert 0.85 < _slope(y, model, high) < 1.15
    plain = refocus_images(x, rows, opt, APIX, BS, W, ropt, plain=True)
    pm = ctf_2d(rows, opt, fy, fx, BS * APIX) * s_small
    assert _slope(plain, pm, low) > 0.8                 # low resolution: the cut keeps the signal
    assert _slope(plain, pm, high) < 0.5                # 22,000 A at 3-5 A spreads it 70-120 A: mostly outside
    # information: signal power the model explains, per unit of noise (the refocused image is whitened to
    # sum(W^2) / BS^2 of the plain cut's noise power per pixel)
    wn = float((W ** 2).mean())
    info_r = float((y[:, high] * model[:, high].conj()).real.sum() ** 2 / (model[:, high].abs() ** 2).sum()) / 1.0
    info_p = float((plain[:, high] * pm[:, high].conj()).real.sum() ** 2 / (pm[:, high].abs() ** 2).sum()) / wn
    assert info_r > 2.0 * info_p


def test_noise_stays_white():
    _, x, rows, opt, ropt, W = _setup(n=64, seed=1)
    noise = torch.randn(64, B, B, generator=torch.Generator().manual_seed(5))
    y = refocus_images(noise, rows, opt, APIX, BS, W, ropt)
    low, high = _bands()
    p_low, p_high = float((y[:, low].abs() ** 2).mean()), float((y[:, high].abs() ** 2).mean())
    assert abs(p_high / p_low - 1) < 0.15


def test_low_resolution_model_is_the_phase_flipped_ctf():
    opt = Optics(300.0, 2.7, 0.07)
    W, gt, gw = refocus_tables(BS, PART_PX)
    ropt = replace(opt, refocus=(APIX, tuple(gt.tolist()), tuple(gw.tolist())))
    rows = torch.tensor([[8000.0, 8000.0, 0.0, 0.0, 0.0, 1.0]])
    fy, fx = freqs(BS, "cpu")
    c = ctf_2d(rows, opt, fy, fx, BS * APIX)
    r = ctf_2d(rows, ropt, fy, fx, BS * APIX)
    k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    sel = (BS * APIX / k.clamp_min(1e-6) > 30)[None]     # spread 2 lambda dF / d < 11 A: inside the window
    assert float((r - c.abs())[sel].abs().max()) < 0.05
    m, v = refocus_mv(c, torch.tensor(8000.0), k / (BS * APIX), ropt)
    assert float(m.min()) >= 0 and float(v.min()) > 0
    rows[:, :2] = 30000.0                                 # spread 2 lambda dF / d > 390 A below 3 A: beyond the window's
    r = ctf_2d(rows, ropt, fy, fx, BS * APIX)             # autocorrelation (2 x 77 A): m = v = 1 / 2
    far = (BS * APIX / k.clamp_min(1e-6) < 3.0)[None]
    assert float((r[far] - math.sqrt(0.5)).abs().max()) < 0.02


def test_extract_refocus_keeps_the_signal_in_a_compact_box():
    """picking.extract(refocus=): a particle cut from a micrograph in a 2 x window, CTF-multiplied, the box kept;
    through the loader's stored path it follows the same model as refocus_images on a large image."""
    from celeris import picking as pk
    g = torch.Generator().manual_seed(3)
    n_mic, box = 640, BS
    disc = soft_circle(n_mic, PART_PX / 2 - 4, 3.0, "cpu")
    s = torch.randn(n_mic, n_mic, generator=g) * disc
    opt = Optics(300.0, 2.7, 0.07)
    rows = torch.tensor([[22000.0, 21800.0, 30.0, 0.0, 0.0, 1.0]])
    fy, fx = freqs(n_mic, "cpu")
    c = ctf_2d(rows, opt, fy, fx, n_mic * APIX)[0]
    mic = torch.fft.irfft2(torch.fft.rfft2(s, norm="forward") * c, s=(n_mic, n_mic), norm="forward")
    mic = mic + 0.02 * torch.randn(n_mic, n_mic, generator=g)
    xy = np.array([[n_mic // 2 * APIX, n_mic // 2 * APIX]])
    W, gt, gw = refocus_tables(box, PART_PX)
    ropt = replace(opt, refocus=(APIX, tuple(gt.tolist()), tuple(gw.tolist())))
    lo = n_mic // 2 - box // 2
    s_small = torch.fft.rfft2(s[None, lo:lo + box, lo:lo + box], norm="forward")
    fyb, fxb = freqs(box, "cpu")
    low, high = _bands()

    def ratio(img, o, stored):
        x = torch.as_tensor(img)
        y = refocus_images(x, rows, opt, APIX, box, W, ropt, plain=not stored, stored=stored)
        model = ctf_2d(rows, o, fyb, fxb, box * APIX) * s_small
        return _slope(y, model, high) / _slope(y, model, low)
    refo = pk.extract(mic, APIX, xy, box, dark=False, diameter_a=PART_PX * APIX, refocus=(2, rows.numpy(), opt))
    plain = pk.extract(mic, APIX, xy, box, dark=False, diameter_a=PART_PX * APIX)
    assert refo.shape == (1, box, box)
    assert 0.8 < ratio(refo, ropt, True) < 1.2
    assert ratio(plain, opt, False) < 0.5
