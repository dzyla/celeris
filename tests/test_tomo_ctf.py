# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""tomo_ctf.fit_series: the defocus of every tilt of a synthetic tilted series (defocus changing across each image as
the tilt geometry says), the shared astigmatism and the gradient's sign."""
import math

import numpy as np
import torch

from celeris import tomo_ctf
from celeris.engine import Optics, ctf_2d


def _tilt_image(n, apix, df, slope, astig, ang, optics, gen, band=32):
    """White noise through the CTF at the defocus of each band of rows (axis 90 deg: the defocus changes along y),
    plus white noise."""
    fy = torch.fft.fftfreq(n, d=1.0 / n)
    fx = torch.arange(n // 2 + 1, dtype=torch.float32)
    img = torch.zeros(n, n)
    noise = torch.fft.rfft2(torch.randn(n, n, generator=gen))      # one specimen: only the CTF changes across it
    for b0 in range(0, n, band):
        y = (b0 + band / 2 - n // 2) * apix
        d = df + slope * y
        p = torch.tensor([[d + astig / 2, d - astig / 2, ang, 0.0, 0.0, 1.0]])
        c = ctf_2d(p, optics, fy, fx, n * apix, bfactor=False)[0] * torch.exp(-80 * ((fy[:, None] / (n * apix)) ** 2
                                                                                 + (fx[None] / (n * apix)) ** 2) / 4)
        x = torch.fft.irfft2(noise * c, s=(n, n))
        img[b0:b0 + band] = x[b0:b0 + band]
    return img + 0.7 * torch.randn(n, n, generator=gen)


def test_fit_series_recovers_tilted_defocus():
    gen = torch.Generator().manual_seed(0)
    optics = Optics(300.0, 2.7, 0.07)
    n, apix, hand = 1024, 2.0, -1
    tilts = np.array([0.0, 20.0, -20.0, 40.0, -40.0])
    truth = np.array([30000.0, 30400.0, 29700.0, 30800.0, 29500.0])
    astig, ang = 800.0, 30.0
    imgs = [_tilt_image(n, apix, d, -hand * math.tan(math.radians(t)), astig, ang, optics, gen)
            for d, t in zip(truth, tilts)]
    r = tomo_ctf.fit_series(imgs, apix, optics, tilts, 90.0, hand=hand, df_range=(15000.0, 50000.0), tile=256,
                            res_lo=40.0, res_hi=8.0, thick_max=0.0, delta_range=2.0)
    est = np.array([0.5 * (t["defocus_u"] + t["defocus_v"]) for t in r["tilts"]])
    assert np.abs(est - truth).max() < 250, (est, truth)
    assert r["hand_sign"] == 1.0
    assert abs(r["astig_a"] - astig) < 300
    d = (r["astig_angle"] - ang + 90) % 180 - 90
    assert abs(d) < 15


def test_tomo_motion_ctf_series_method(tmp_path):
    """TomoMotionCtf ctf_method series: _series_ctf writes every tilt's fit into the tilt table and the series'
    shared terms into its record."""
    import mrcfile
    from types import SimpleNamespace
    from celeris import tomo_preprocess as tp
    gen = torch.Generator().manual_seed(1)
    optics = Optics(300.0, 2.7, 0.07)
    tilts = np.array([0.0, 30.0, -30.0])
    truth = np.array([25000.0, 25300.0, 24800.0])
    mics = []
    for k, (d, t) in enumerate(zip(truth, tilts)):
        p = str(tmp_path / f"t{k}.mrc")
        img = _tilt_image(1024, 2.0, d, math.tan(math.radians(t)), 0.0, 0.0, optics, gen)
        mrcfile.new(p, img.numpy().astype(np.float32), overwrite=True).close()
        mics.append(p)
    n = len(tilts)
    cols = {k: np.full(n, np.nan) for k in ("defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res_a", "ctf_score",
                                            "ctf_from_series")}
    src = SimpleNamespace(tilts=dict(defocus_nominal_um=np.full(n, -2.5)))
    ser = dict(name="TS", axis_deg=90.0, hand=-1)
    s = tp.TomoMotionCtfSettings(ctf_method="series", res_lo_a=40.0, res_hi_a=8.0)
    job = SimpleNamespace(name="job")
    proj = SimpleNamespace(abs=lambda p: p)
    todo = [(k, k, float(t), 90.0) for k, t in enumerate(tilts)]
    tp._series_ctf(proj, job, src, ser, todo, mics, cols, s, 2.0, optics, torch.device("cpu"), lambda m: None)
    est = 0.5 * (cols["defocus_u"] + cols["defocus_v"])
    assert np.abs(est - truth).max() < 300, est
    assert set(ser["ctf_series"]) >= {"astig_a", "delta_deg", "thickness_a", "hand_sign"}
    assert (cols["ctf_from_series"] == 0).all()
