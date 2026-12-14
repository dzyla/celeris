# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Motion within a tilt (TomoPolish frame_motion, celeris/tomo_frames.py), on the CPU: the frame model recovers known
per-frame shifts and a field over the image from the particles' correlation surfaces and keeps nothing on a tilt
without motion; the tilt image summed again moves each frame's content back (shifts and field), and with no motion it
is motion_correct's own dose-weighted sum.

    pytest -q tests/test_tomo_frames.py
"""
import math

import numpy as np
import torch

from celeris import preprocess as pp
from celeris import tomo_frames as tf
from celeris.tomo_motion import band_surfaces, offset_grid
from celeris.tomo_warp import holdout_split

SHAPE = (2000, 2400)                  # tilt image (ny, nx) px


def _band(box=48, apix=2.0, lo=40.0, hi=5.0):
    fy = torch.fft.fftfreq(box)[:, None] * box
    fx = torch.fft.rfftfreq(box)[None, :] * box
    kr = torch.sqrt(fy ** 2 + fx ** 2)
    box_a = box * apix
    band = (kr >= box_a / lo) & (kr <= box_a / hi)
    kx = (fx.expand_as(kr)[band] / box_a).float()
    ky = (fy.expand_as(kr)[band] / box_a).float()
    return kx, ky


def _terms(d_true, noise, seed=0):
    """Surfaces of n particles x G frames whose content in frame f sits at d_true (n, G, 2) Å from its position."""
    rng = np.random.default_rng(seed)
    kx, ky = _band()
    n, G, _ = d_true.shape
    k = torch.sqrt(kx ** 2 + ky ** 2)
    amp = torch.exp(-20.0 * k ** 2)                                    # (a B-factor-like fall-off)
    m = (torch.as_tensor(rng.standard_normal((n, len(kx))), dtype=torch.float32)
         + 1j * torch.as_tensor(rng.standard_normal((n, len(kx))), dtype=torch.float32)) * amp
    g = offset_grid(4.0, 0.4, "cpu")
    Ss = []
    for f in range(G):
        d = torch.as_tensor(d_true[:, f], dtype=torch.float32)
        ph = -2 * math.pi * (d[:, 0, None] * kx[None] + d[:, 1, None] * ky[None])
        x = m * torch.polar(torch.ones_like(ph), ph)
        x = x + noise * (torch.as_tensor(rng.standard_normal(x.shape), dtype=torch.float32)
                         + 1j * torch.as_tensor(rng.standard_normal(x.shape), dtype=torch.float32))
        Gt = x.conj() * m / noise ** 2
        S, _ = band_surfaces(Gt, kx, ky, torch.zeros((n, 2)), g)
        Ss.append(S)
    return torch.stack(Ss, 1), g


def _truth(n, G, seed=1, amp_u=1.5, amp_v=1.5):
    rng = np.random.default_rng(seed)
    xy = np.c_[rng.uniform(0, SHAPE[1] - 1, n), rng.uniform(0, SHAPE[0] - 1, n)]
    u = rng.normal(0, amp_u, (G, 2))
    u -= u.mean(0)
    t = np.linspace(-1, 1, G)
    gx = (2 * xy[:, 0] / (SHAPE[1] - 1) - 1)                          # a field: the image stretching along x
    gy = (2 * xy[:, 1] / (SHAPE[0] - 1) - 1)
    d = u[None] + amp_v * np.stack([gx[:, None] * t[None], -gy[:, None] * t[None]], -1)
    return xy, d


def test_frame_model_recovers_shifts_and_field():
    n, G = 400, 6
    xy, d_true = _truth(n, G)
    S, g = _terms(d_true, noise=1.2)
    tg = np.linspace(0, 1, G)
    tt = tf.FrameTerms(S, g, 1.0, xy, SHAPE, tg)
    hol = holdout_split(np.arange(n) % 2, 0.2)
    res = tf.fit_tilt(tt, hol, grid=3, sigma_v=2.0)
    assert res["model"] == 2, res["gains"]
    d = res["field"].disp(torch.as_tensor(res["U"], dtype=torch.float32),
                          torch.as_tensor(res["V"], dtype=torch.float32)).numpy()
    err = np.sqrt(((d - d_true) ** 2).sum(-1).mean())
    assert err < 0.35, err
    # the same particles with one shift per frame only: shifts chosen, not the grid
    _, d_u = _truth(n, G, amp_v=0.0)
    S2, _ = _terms(d_u, noise=1.2, seed=3)
    res2 = tf.fit_tilt(tf.FrameTerms(S2, g, 1.0, xy, SHAPE, tg), hol, grid=3, sigma_v=2.0)
    assert res2["model"] in (1, 2), res2["gains"]
    d2 = res2["field"].disp(torch.as_tensor(res2["U"], dtype=torch.float32),
                            None if res2["V"] is None else torch.as_tensor(res2["V"], dtype=torch.float32)).numpy()
    assert np.sqrt(((d2 - d_u) ** 2).sum(-1).mean()) < 0.3
    # no motion at all: nothing kept (or a negligible field)
    S0, _ = _terms(np.zeros((n, G, 2)), noise=1.2, seed=5)
    res0 = tf.fit_tilt(tf.FrameTerms(S0, g, 1.0, xy, SHAPE, tg), hol, grid=3, sigma_v=2.0)
    if res0["model"]:
        d0 = res0["field"].disp(torch.as_tensor(res0["U"], dtype=torch.float32),
                                None if res0["V"] is None else torch.as_tensor(res0["V"], dtype=torch.float32))
        assert float(torch.sqrt((d0 ** 2).sum(-1).mean())) < 0.15


def _image(ny=256, nx=256, seed=0):
    rng = np.random.default_rng(seed)
    ky, kx = np.fft.fftfreq(ny)[:, None], np.fft.rfftfreq(nx)[None, :]
    spec = np.fft.rfft2(rng.standard_normal((ny, nx))) * np.exp(-(ky ** 2 + kx ** 2) * 6.0 ** 2)
    return np.fft.irfft2(spec, s=(ny, nx)).astype(np.float32)


def _corr(a, b):
    a, b = np.asarray(a, np.float64) - np.mean(a), np.asarray(b, np.float64) - np.mean(b)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def test_resum_moves_frames_back():
    from tomo_sim import warp_image
    img = _image()
    ny, nx = img.shape
    G = 4
    p = 1.0
    groups = tf.groups_of(G)
    # one shift per frame (content of frame f displaced by u_f)
    u = np.array([[-2.0, 1.0], [-0.5, 0.5], [0.8, -0.4], [1.7, -1.1]])
    u -= u.mean(0)
    frames = np.stack([warp_image(img, p, lambda x, y, s=s: (np.full_like(x, s[0]), np.full_like(x, s[1])))
                       for s in u])
    mv = dict(F=torch.fft.rfft2(torch.as_tensor(frames), norm="forward"), sh=torch.zeros((G, 2)), p=p, n=G, dpf=0.5)
    fld = tf.FrameField(np.zeros((1, 2)), (ny, nx), np.linspace(0, 1, G), 2, "cpu")
    plain = tf.resum(mv, groups, dict(model=1, U=np.zeros((G, 2)), V=None, field=fld), 0.0, 300.0)[0].numpy()
    fixed = tf.resum(mv, groups, dict(model=1, U=u, V=None, field=fld), 0.0, 300.0)[0].numpy()
    wrong = tf.resum(mv, groups, dict(model=1, U=-u, V=None, field=fld), 0.0, 300.0)[0].numpy()
    m = slice(16, -16)
    assert _corr(fixed[m, m], img[m, m]) > 0.995 > _corr(plain[m, m], img[m, m]) > _corr(wrong[m, m], img[m, m])
    # a field over the image and the frames: the tile sums follow it
    V = np.zeros((4, 3, 2))                                            # 2 x 2 nodes, 3 in time
    V[[0, 2], 2, 0], V[[1, 3], 2, 0] = -4.0, 4.0                      # left half one way, right half the other
    fld2 = tf.FrameField(np.zeros((1, 2)), (ny, nx), np.linspace(0, 1, G), 2, "cpu")
    yy, xx = np.mgrid[:ny, :nx]
    pix = np.c_[xx.ravel(), yy.ravel()]
    dd = fld2.at_pixels(np.zeros((G, 2)), V, pix).reshape(ny, nx, G, 2)
    frames2 = np.stack([warp_image(img, p, lambda x, y, f=f: (dd[..., f, 0], dd[..., f, 1])) for f in range(G)])
    mv2 = dict(F=torch.fft.rfft2(torch.as_tensor(frames2), norm="forward"), sh=torch.zeros((G, 2)), p=p, n=G, dpf=0.5)
    plain2 = tf.resum(mv2, groups, dict(model=1, U=np.zeros((G, 2)), V=None, field=fld2), 0.0, 300.0)[0].numpy()
    fixed2 = tf.resum(mv2, groups, dict(model=2, U=np.zeros((G, 2)), V=V, field=fld2), 0.0, 300.0,
                      tile=64)[0].numpy()
    wrong2 = tf.resum(mv2, groups, dict(model=2, U=np.zeros((G, 2)), V=-V, field=fld2), 0.0, 300.0,
                      tile=64)[0].numpy()
    c = [_corr(x[m, m], img[m, m]) for x in (fixed2, plain2, wrong2)]
    assert 1 - c[0] < 0.05 * (1 - c[1]) and c[2] < c[1], c


def test_resum_without_motion_is_motion_corrects_sum():
    rng = np.random.default_rng(2)
    img = 1.0 + 0.3 * _image(seed=2) / _image(seed=2).std()
    frames = rng.poisson(np.clip(img, 0.05, None)[None].repeat(6, 0) * 3).astype(np.float32)
    m = pp.motion_correct(frames, None, 1.0, 0.5, patches=0, keep_frames=True, pre_dose=10.0, device="cpu")
    mv = dict(F=m.frames_ft, sh=torch.as_tensor(m.shifts, dtype=torch.float32), p=m.apix, n=6, dpf=0.5)
    fld = tf.FrameField(np.zeros((1, 2)), img.shape, np.linspace(0, 1, 6), 2, "cpu")
    out = tf.resum(mv, tf.groups_of(6), dict(model=1, U=np.zeros((6, 2)), V=None, field=fld), 10.0, 300.0)
    assert torch.allclose(out[0], m.sum_dw, atol=1e-4 * float(m.sum_dw.abs().max()))
    assert torch.allclose(out[1], m.halves[0], atol=1e-4 * float(m.sum_dw.abs().max()))


def test_polish_frame_motion_on_movies(tmp_path, monkeypatch):
    """Tilt movies whose frames drift apart by a field over the image (the image stretching along x and shrinking
    along y over the exposure, zero-mean over the image: the whole-frame alignment sees nothing): TomoMotionCtf's
    sums blur the particles toward the edges; TomoPolish frame_motion finds the field, writes new tilt images into its
    own data folder and names them in its tilt series, and the particles cut from them reconstruct a map nearer the
    truth than those of the same TomoPolish without it. (Slow on the CPU, ~20 min on a loaded workstation: not in the
    CI list, which runs this file's model tests.)"""
    import os

    import mrcfile
    import test_tomo_refine as tr
    from tomo_sim import warp_image
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet
    monkeypatch.setattr(tr, "APIX", 5.0)
    size, G = 256, 4
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=7, noise=0.0, spacing=26, size=size)
    im = size + 32
    t_f = np.linspace(-1, 1, G)
    amp = 7.0                                            # Å at the image's edges in the first / last frame

    def field(f):
        return lambda x, y: (amp * t_f[f] * (2 * x / (im - 1) - 1), -amp * t_f[f] * (2 * y / (im - 1) - 1))
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    reg["TomoImport"].run(P, j1)
    imp = TiltSeriesSet.load(P, j1.id)
    rng = np.random.default_rng(3)
    ser = imp.series[0]
    movies = []
    for k, mic in enumerate(ser["files"]["micrograph"]):
        with mrcfile.open(P.abs(mic), permissive=True) as m:
            clean = np.array(m.data, np.float32)
        sd = clean.std()
        frames = np.stack([warp_image(clean, tr.APIX, field(f)) for f in range(G)])
        frames += rng.normal(0, 0.9 * sd * math.sqrt(G), frames.shape).astype(np.float32)
        q = str(tmp_path / "rel" / "frames" / f"movie_{k:03d}.mrc")
        with mrcfile.new(q, overwrite=True) as m:
            m.set_data(frames.astype(np.float32))
            m.voxel_size = tr.APIX
        movies.append(q)
    ser["files"]["movie"] = movies
    imp.set_column("dose", np.full(len(movies), 3.0))      # (the star's rows are in tilt order, not dose order)
    imp.save(P.job(j1.id))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="keep", axis_search=False, flip_y="no",
                                                                      measure_gradient=False))
    reg["TomoMotionCtf"].run(P, j2)
    assert P.job(j2.id).params["movies_read"] is True
    pstar = str(tmp_path / "parts.star")
    tr.particles_star(pstar, X, sub, part, (np.arange(len(X)) % 2 + 1))
    j3 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="star", star=pstar))
    reg["TomoPick"].run(P, j3)
    sett = dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0, layout="series", dtype="float32")
    j4 = tomojobs.new_job(P, "TomoExtract", dict(picks=j3.id), sett)
    reg["TomoExtract"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j4.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j5)
    maps = {}
    for arm, extra in (("frames", dict(frame_motion=True, frame_grid=2, motion=False)), ("plain", dict(motion=False))):
        jp = tomojobs.new_job(P, "TomoPolish", dict(stacks=j5.id), dict(max_res_a=11.0, min_particles=10, **extra))
        sp = reg["TomoPolish"].run(P, jp)
        if arm == "frames":
            fs = sp["frames"]
            assert fs["grid"] + fs["shifts"] >= 0.6 * fs["tilts_fitted"], fs
            ts = TiltSeriesSet.load(P, jp.id)
            mics = ts.series[0]["files"]["micrograph"]
            assert sum(m.startswith(os.path.relpath(P.job(jp.id).data_path, P.root)) for m in mics) == \
                fs["grid"] + fs["shifts"]
        je = tomojobs.new_job(P, "TomoExtract", dict(picks=j5.id, tilts=jp.id), sett)
        reg["TomoExtract"].run(P, je)
        jr = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=je.id), dict(sym="C1", diameter_a=150.0))
        reg["TomoReconstructParticle"].run(P, jr)
        h = 0
        for f in ("half1_unfil.mrc", "half2_unfil.mrc"):
            with mrcfile.open(P.job(jr.id).find(f)) as m:
                h = h + np.array(m.data)
        maps[arm] = tr.map_cc(h, vmap, 12.0, 40.0)
    assert maps["frames"] > maps["plain"] + 0.01, maps


def _defocus_terms(dz_true, shift, noise=0.6, n=300, seed=0):
    """One tilt's TiltTerms with the joint-defocus parts: images made with the CTF at defocus 20000 + dz_true Å and
    shifted by `shift` Å, the model's CTF at 20000 Å."""
    from celeris import tomo_warp as tw
    rng = np.random.default_rng(seed)
    kx, ky = _band(box=64, apix=2.0, lo=40.0, hi=4.5)
    s2 = kx ** 2 + ky ** 2
    lam = 0.0197
    chi = lambda df: math.pi * lam * df * s2 + 0.1                     # noqa: E731
    w0, q0 = torch.sin(chi(20000.0)), torch.cos(chi(20000.0))
    wt = torch.sin(chi(20000.0 + dz_true))
    amp = torch.exp(-15.0 * s2)
    m = (torch.as_tensor(rng.standard_normal((n, len(kx))), dtype=torch.float32)
         + 1j * torch.as_tensor(rng.standard_normal((n, len(kx))), dtype=torch.float32)) * amp
    ph = -2 * math.pi * (shift[0] * kx + shift[1] * ky)
    x = wt * m * torch.polar(torch.ones_like(ph), ph)
    x = x + noise * (torch.as_tensor(rng.standard_normal(x.shape), dtype=torch.float32)
                     + 1j * torch.as_tensor(rng.standard_normal(x.shape), dtype=torch.float32))
    isig = 1.0 / noise ** 2
    wm, qm = w0 * m, q0 * m
    G, Gq = x.conj() * wm * isig, x.conj() * qm * isig
    P = (wm.abs() ** 2 * isig).sum(1)
    b = torch.clamp((s2 / s2.max() * tw.NB_DF).long(), 0, tw.NB_DF - 1)
    s2b = torch.zeros(tw.NB_DF).index_add_(0, b, s2) / torch.zeros(tw.NB_DF).index_add_(0, b, torch.ones_like(s2)).clamp_min(1)
    parts = [(wm.abs() ** 2) * isig, (wm * qm.conj()).real * isig, (qm.abs() ** 2) * isig]
    dfz = dict(Gq=Gq, lam=lam, s2b=s2b, **{k: torch.zeros((n, tw.NB_DF)).index_add_(1, b, v.float())
                                           for k, v in zip(("Pw", "Pwq", "Pq"), parts)})
    xy = np.c_[rng.uniform(0, SHAPE[1] - 1, n), rng.uniform(0, SHAPE[0] - 1, n)]
    return tw.TiltTerms(G, P, kx, ky, xy, SHAPE, defocus=dfz)


def test_joint_defocus_with_the_shift():
    """TomoPolish joint_defocus: one tilt whose images sit 1.2 Å off and 180 Å further from focus than its CTF says -
    the shift and the defocus change come back together; a tilt with the right defocus keeps it (or a change within
    the noise)."""
    from celeris import tomo_warp as tw
    hol = holdout_split(np.arange(300) % 2, 0.2)
    res = tw.fit_field(_defocus_terms(180.0, (1.2, -0.8)), hol, max_grid=1, sigma_dz=500.0)
    assert abs(res["dz"] - 180.0) < 25.0 and res["dz_gain"] > 0, res
    assert np.allclose(res["V"][0], [1.2, -0.8], atol=0.15), res["V"]
    res0 = tw.fit_field(_defocus_terms(0.0, (1.2, -0.8), seed=2), hol, max_grid=1, sigma_dz=500.0)
    assert abs(res0["dz"]) < 25.0, res0


def test_polish_joint_defocus_job(tmp_path, monkeypatch):
    """TomoPolish joint_defocus on a simulated series whose images of three tilts sit 600 Å further from focus than
    the star says: those tilts' defocus moves toward it (part of the way: the references are reconstructed from these
    images), the others stay within the noise, and the summary and columns say so. (TomoCtfRefine on the same project:
    +284 / +306 / +348 Å on those tilts, the joint fit +276 / +304 / +345; both move some high tilts of this simulation
    by 100 - 200 Å, where the joint fit keeps a change only when held-out particles gain.)"""
    import test_tomo_refine as tr
    from celeris import tomojobs
    from celeris.tomo_io import TiltSeriesSet
    monkeypatch.setattr(tr, "APIX", 4.0)
    D = tr.DEFOCUS
    far = [6, 15, 24]
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=7, noise=0.5, spacing=44, size=400,
                                           image_ctf={t: (D + 600, D + 600, 0.0) for t in far})
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(max_res_a=8.5, min_particles=10, max_grid=1,
                                                                     joint_defocus=True, defocus_sigma_a=1000.0,
                                                                     motion=False))
    s5 = reg["TomoPolish"].run(P, j5)
    assert s5["joint_defocus"]["tilts_tested"] > 0, s5
    t5, t4 = TiltSeriesSet.load(P, j5.id), TiltSeriesSet.load(P, j4.id)
    ang = np.asarray(t5.tilts["tilt_deg"])
    row = np.array([int(np.argmin(np.abs(ang - a))) for a in tr.TILTS])
    ddf = (np.asarray(t5.tilts["defocus_u"]) - np.asarray(t4.tilts["defocus_u"]))[row]
    assert np.allclose(ddf, np.asarray(t5.tilts["polish_ddf_a"])[row], atol=0.5)      # (defocus is float32)
    assert (ddf[far] > 150).all(), (ddf[far], s5["joint_defocus"])
    assert set(np.argsort(ddf)[-3:]) == set(far), ddf
    others = np.setdiff1d(np.arange(len(tr.TILTS)), far)
    assert np.median(np.abs(ddf[others])) < 100, ddf[others]
