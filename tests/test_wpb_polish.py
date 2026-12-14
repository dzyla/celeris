# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Polish: frame B-factors with the shell factor the FSC-weighted reference leaves; the stored motion of a MotionCtf
job gives the frames and particle positions motion correction gives; optics corrections composed along the particle
chain (CtfRefine -> Polish -> CtfRefine); the gain orientation kept in the Polish job, never in its MotionCtf job."""
import os

import numpy as np
import torch

from celeris import gpu
from celeris import polish as po
from celeris import preprocess as pp


def test_frame_bfactors_with_a_shell_factor():
    """y = c(k) s_i exp(-B_i k^2 / 4) with c rising 5x toward high frequency: relative B and s come back."""
    g = torch.Generator().manual_seed(0)
    k = torch.linspace(1 / 30, 1 / 3, 60)
    n = 24
    B = torch.linspace(0, 240, n)
    s = torch.linspace(1.0, 0.6, n)
    c = 0.3 * (1 + 4 * (k / k.max()) ** 4)
    y = c[None] * s[:, None] * torch.exp(-B[:, None] * k[None] ** 2 / 4)
    y = y + 0.002 * torch.randn(y.shape, generator=g)
    s2, B2, c2 = po._frame_bfactors(y, torch.ones(len(k)), k)
    assert float((B2 - B).abs().max()) <= 15, B2
    assert float((s2 - s).abs().max()) < 0.05, s2


def test_stored_motion_reproduces_motion_correction():
    dev = torch.device(gpu.default())
    rng = np.random.default_rng(1)
    n, ny, nx, apix = 8, 768, 768, 1.0
    base = rng.normal(0, 1, (ny + 64, nx + 64))
    from scipy.ndimage import gaussian_filter
    base = gaussian_filter(base, 3) * 40 + 2.0
    drift = np.cumsum(rng.normal(0, 1.5, (n, 2)), 0)
    fr = np.stack([rng.poisson(np.clip(base[32 + int(dy):32 + int(dy) + ny, 32 + int(dx):32 + int(dx) + nx], 0, None))
                   for dx, dy in drift]).astype(np.uint8)
    mic = pp.motion_correct(fr, None, apix, 1.0, patches=3, keep_frames=True, device=dev)
    st = dict(shifts=mic.shifts.tolist(),
              local=dict(centres=mic.local["centres"].tolist(),
                         measured=np.round(np.asarray(mic.local["measured"], np.float32), 2).tolist()))
    got = po._stored_frames(fr, None, apix, 1.0, st, dev)
    assert torch.allclose(got.frames_ft, mic.frames_ft, rtol=1e-4, atol=1e-6)
    c = rng.uniform(100, 600, (50, 2))
    p0 = po._frame_positions(mic, c, dev)
    p1 = po._frame_positions(got, c, dev)
    assert float((p0 - p1).abs().max()) * apix < 0.02


# --------------------------------------------------------------------------------------------- optics through a chain
def _mag(eps, phi_deg, scale=0.0):
    import math
    phi = math.radians(phi_deg)
    R = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    return (1 + scale) * R @ np.diag([1 + eps, 1 - eps]) @ R.T


def _two_fits():
    from celeris.optics import OpticsFit
    apix = 1.2
    f1 = OpticsFit(mag=_mag(0.004, 30, 0.001).tolist(), odd=[[0.0, 0.0, 0.8, -0.5, 0.4, 0.3],
                                                             [0.0, 0.0, -0.3, 0.6, 0.1, -0.2]],
                   even=[0.0] * 8, s_max=1 / (2.5 * apix), groups=[0, 1])
    f2 = OpticsFit(mag=_mag(0.003, -50, -0.002).tolist(), odd=[[0.3, -0.2, 0.5, 0.2, -0.3, 0.25]],
                   even=[0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0], s_max=1 / (3.1 * apix))
    return f1, f2, apix


def test_composed_optics_equal_the_corrections_in_turn():
    """Images corrected by one CtfRefine's optics and then by a second CtfRefine's (fitted on the corrected images):
    one correction with optics.compose gives the same images (per exposure group of the first), and its defocus
    transform the same CTF as the two in turn. Polish models raw frames with the composed optics."""
    from celeris import optics as op
    dev = gpu.default()
    f1, f2, apix = _two_fits()
    B = 64
    box_a = B * apix
    rng = np.random.default_rng(0)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    img = torch.zeros(4, B, B)
    for i in range(4):
        for cx, cy in rng.uniform(-14, 14, (40, 2)):
            img[i] += torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 1.2 ** 2))
    img = img.to(dev)
    g1, g2 = np.array([0, 1, 1, 0]), np.zeros(4, np.int64)
    want = op.correct_images(op.correct_images(img, f1, box_a, g1), f2, box_a, g2)
    fit, g = op.compose([f1, f2], [g1, g2])
    assert len(fit.odd) == 2 and list(g) == [0, 1, 1, 0]
    assert np.allclose(fit.mag, np.asarray(f2.mag) @ np.asarray(f1.mag))
    got = op.correct_images(img, fit, box_a, g)
    only2 = op.correct_images(img, f2, box_a, g2)             # what a Polish took with the last correction only
    inside = (r[:, None] ** 2 + r[None, :] ** 2 < (0.4 * B) ** 2).to(dev)
    err = float((got - want)[:, inside].norm() / want[:, inside].norm())
    before = float((only2 - want)[:, inside].norm() / want[:, inside].norm())
    assert err < 2e-3 and err < 0.02 * before, (err, before)
    # the defocus: through both corrections = through the composed one; back with its inverse
    du, dv, an = np.array([15000.0, 9000.0]), np.array([12000.0, 9000.0]), np.array([70.0, 10.0])
    th = np.linspace(0, np.pi, 40)

    def df(c):                          # defocus along th (the CTF's quadratic form; the angle of a round CTF is free)
        u_, v_, a_ = (np.asarray(x)[:, None] for x in c)
        return 0.5 * (u_ + v_) + 0.5 * (u_ - v_) * np.cos(2 * (th[None] - np.radians(a_)))
    a = op.transform_defocus(*op.transform_defocus(du, dv, an, f1.mag), f2.mag)
    b = op.transform_defocus(du, dv, an, fit.mag)
    assert np.allclose(df(a), df(b), rtol=1e-9)
    assert np.allclose(df(op.transform_defocus(*b, np.linalg.inv(fit.mag))), df((du, dv, an)), rtol=1e-9)
    one, g_ = op.compose([f1], [g1])                       # a single correction is that one
    assert one is f1 and list(g_) == list(g1)


class _J:
    def __init__(self, id, type, params, optics=None):
        self.id, self.type, self.params, self.name, self.optics = id, type, params, f"{id:03d}_{type}", optics


class _P:
    def __init__(self, jobs):
        self.jobs = {j.id: j for j in jobs}

    def job(self, ref):
        return self.jobs[int(ref)]

    def summary_of(self, j):
        return {"optics": j.optics} if j.optics is not None else {}


def test_optics_chain_through_polish_and_ctfrefine():
    """A Polish of a refinement of Polish output, or of a second CtfRefine, carries every corrected CtfRefine's optics
    up the particle chain (first applied first); an uncorrected CtfRefine adds none."""
    f1, f2, _ = _two_fits()
    o1 = dict(f1.to_json(), corrected=True)
    o2 = dict(f2.to_json(), corrected=True)
    jobs = [_J(1, "Extract", {}), _J(2, "CtfRefine", {"particles": 1}, o1), _J(3, "Polish", {"particles": 2}),
            _J(4, "CtfRefine", {"particles": 3}, o2), _J(5, "CtfRefine", {"particles": 4}, dict(o2, corrected=False)),
            _J(6, "Polish", {"particles": 5})]
    p = _P(jobs)
    names = lambda j: [c.name for c, _ in po.optics_chain(p, p.job(j))]
    assert names(1) == []
    assert names(2) == ["002_CtfRefine"]
    assert names(3) == ["002_CtfRefine"]                     # the bug: a Polish of a Polish dropped the optics
    assert names(4) == ["002_CtfRefine", "004_CtfRefine"]
    assert names(6) == ["002_CtfRefine", "004_CtfRefine"]
    ch = po.optics_chain(p, p.job(4))
    assert np.allclose(ch[0][1].mag, f1.mag) and np.allclose(ch[1][1].odd, f2.odd)


# --------------------------------------------------------------------------------------------- gain orientation
def test_polish_gain_orientation_never_written_upstream(tmp_path, monkeypatch):
    """A MotionCtf job without a recorded gain orientation: Polish finds it on the movie, keeps it in its own params
    (not the MotionCtf job's, in memory or in the catalog), and reads the frames by the stored motion both times
    (the same frames), never by motion correction again."""
    import json
    import mrcfile
    from celeris import pipeline
    from celeris.project import Project
    rng = np.random.default_rng(3)
    n, ny, apix = 6, 192, 1.0
    g_true = rng.uniform(0.6, 1.4, (ny, ny)).astype(np.float32)
    fr = rng.poisson(40.0 / g_true, (n, ny, ny)).astype(np.uint8)          # raw counts: x gain is flat
    gain_f, movie_f = str(tmp_path / "gain.mrc"), str(tmp_path / "m1.mrc")
    with mrcfile.new(gain_f) as m:
        m.set_data(np.ascontiguousarray(g_true.T))                          # stored transposed
    with mrcfile.new(movie_f) as m:
        m.set_data(fr)
    p = Project(str(tmp_path / "prj"))
    imp = p.import_movies([movie_f])
    mid = int(p.movies(imp)["id"].iloc[0])
    mc = p.new_job("MotionCtf", dict(apix=apix, dose_total=30.0, bin=1.0, gain=gain_f, patches=0), [imp])
    dev = torch.device(gpu.default())
    ref = pp.motion_correct(fr, g_true, apix, 5.0, bin=1, patches=0, keep_frames=True, device=dev)
    with open(mc.per_movie("Stats", p.movie(mid), ".json"), "w", encoding="utf-8") as f:
        json.dump(dict(shifts=ref.shifts.tolist(), local=None), f)
    pj = p.new_job("Polish", dict(micrographs=mc.id), [mc])

    def no_motion(*a, **k):
        raise AssertionError("motion correction run again")
    from celeris import pipeline_movie  # (split: patched where used)
    for _mod in (pipeline, pipeline_movie):
        monkeypatch.setattr(_mod, "_motion", no_motion)
    pipeline._gain_cache.clear()
    a = po._movie_frames(p, mc, mid, fr, job=pj, log=lambda *a: None)
    b = po._movie_frames(p, p.job(mc.id), mid, fr, job=p.job(pj.id), log=lambda *a: None)
    assert "gain_orientation" not in mc.params and "gain_orientation" not in p.job(mc.id).params
    assert p.job(pj.id).params["gain_orientation"] == "transpose"
    assert torch.equal(a.frames_ft, b.frames_ft)
    assert torch.allclose(a.frames_ft, ref.frames_ft, rtol=1e-4, atol=1e-6)
    # no stored motion: motion correction again, with the orientation found, still nothing written upstream
    monkeypatch.undo()
    os.remove(mc.per_movie("Stats", p.movie(mid), ".json"))
    c = po._movie_frames(p, p.job(mc.id), mid, fr, job=p.job(pj.id), log=lambda *a: None)
    assert "gain_orientation" not in p.job(mc.id).params
    assert torch.allclose(c.frames_ft, ref.frames_ft, rtol=1e-4, atol=1e-6)


def test_motion_model_least_squares_on_cpu_and_gpu():
    """MotionModel: the least-squares fit of the local motion basis (float64 normal equations), also when the basis
    is rank deficient (2 x 2 patches: 4 positions for 6 spatial terms; float32 lstsq gave ~1e6 A on the GPU, dropped
    columns on the CPU)."""
    g = torch.Generator().manual_seed(0)
    for grid, n in ((5, 40), (2, 30)):
        xs = torch.linspace(-0.8, 0.8, grid)
        xy = torch.stack(torch.meshgrid(xs, xs, indexing="xy"), -1).reshape(-1, 2)
        t = torch.linspace(0, 1, n)
        X = pp.MotionModel._basis(pp.MotionModel, xy, t).reshape(len(xy), n, 24)
        r = X @ torch.randn(24, 2, generator=g) + 0.3 * torch.randn(len(xy), n, 2, generator=g)
        r = r - r.mean(1, keepdim=True)
        m = pp.MotionModel(xy, t, r)
        Xd = X.reshape(-1, 24).double()
        # (rcond: x^2 = y^2 = 0.64 at the 2 x 2 positions is the constant only to float32 rounding, which a float64
        # pseudo-inverse would fit noise with: coefficients ~1e7)
        best = torch.linalg.lstsq(Xd, r.reshape(-1, 2).double(), rcond=1e-7, driver="gelsd").solution
        rms_best = float((Xd @ best - r.reshape(-1, 2).double()).pow(2).sum(1).mean().sqrt())
        assert m.n_used == len(xy) * n and abs(m.rms - rms_best) < 1e-4 * rms_best, (grid, m.rms, rms_best)
        if gpu.is_gpu(torch.device(gpu.default())):
            dev = torch.device(gpu.default())
            mg = pp.MotionModel(xy.to(dev), t.to(dev), r.to(dev))
            assert float((mg(xy.to(dev), t.to(dev)).cpu() - m(xy, t)).abs().max()) < 1e-4
