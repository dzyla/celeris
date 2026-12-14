# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tomogram reconstruction: weighted back-projection of a simulated tilt series reproduces the phantom (the
projector and back-projector share the RELION 5 geometry), and the tomography jobs run end to end on simulated tilt
movies (.mdoc -> TomoImport -> TomoMotionCtf -> TomoAlign -> TomoReconstruct)."""
import os

import mrcfile
import numpy as np

from celeris import tomojobs
from celeris import tomo_reconstruct as tr
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet, tilt_matrices

from tomo_sim import phantom, tilt_series

APIX = 10.0
TILTS = np.arange(-60, 61, 3.0)


def lowpass(v, res, apix=APIX):
    f = np.fft.rfftn(v)
    k = np.sqrt(np.fft.fftfreq(v.shape[0], apix)[:, None, None] ** 2 + np.fft.fftfreq(v.shape[1], apix)[None, :, None] ** 2
                + np.fft.rfftfreq(v.shape[2], apix)[None, None, :] ** 2)
    return np.fft.irfftn(f * (k < 1 / res), v.shape, axes=(0, 1, 2))


def cc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def best_shift(a, b):
    """Integer shift (z, y, x) that moves b onto a (cross-correlation peak)."""
    c = np.fft.irfftn(np.fft.rfftn(a - a.mean()) * np.conj(np.fft.rfftn(b - b.mean())), a.shape, axes=(0, 1, 2))
    i = np.unravel_index(np.argmax(c), c.shape)
    return [int(x if x < n // 2 else x - n) for x, n in zip(i, a.shape)]


def test_wbp_reproduces_phantom():
    vol, beads = phantom((40, 128, 128), n_beads=12, n_blobs=80, seed=2)
    psi = 80.0
    sh = np.random.default_rng(1).normal(0, 30, (len(TILTS), 2))
    ims, A = tilt_series(vol, APIX, TILTS, psi, sh, (160, 160))
    rec = tr.reconstruct(list(-ims), APIX, A, sh, vol.shape, APIX, filt=tr.TiltFilter(thickness_a=400.0))
    assert best_shift(lowpass(vol, 30), lowpass(rec, 30)) == [0, 0, 0]
    c = (slice(8, 32), slice(20, 108), slice(20, 108))
    good = cc(lowpass(rec, 30)[c], lowpass(vol, 30)[c])
    assert good > 0.75, good
    # a wrong tilt hand or shift sign gives a clearly worse reconstruction
    A_bad = tilt_matrices(np.zeros(len(TILTS)), -TILTS, np.full(len(TILTS), psi))
    bad = tr.reconstruct(list(-ims), APIX, A_bad, sh, vol.shape, APIX, filt=tr.TiltFilter(thickness_a=400.0))
    assert cc(lowpass(bad, 30)[c], lowpass(vol, 30)[c]) < good - 0.2
    bad = tr.reconstruct(list(-ims), APIX, A, -sh, vol.shape, APIX, filt=tr.TiltFilter(thickness_a=400.0))
    assert cc(lowpass(bad, 30)[c], lowpass(vol, 30)[c]) < good - 0.2
    # a bead lands on its voxel
    b = beads[0]
    iz, iy, ix = int(round(b[2])), int(round(b[1])), int(round(b[0]))
    loc = rec[iz - 2:iz + 3, iy - 2:iy + 3, ix - 2:ix + 3]
    assert loc.mean() > np.percentile(rec, 99)


def write_mdoc(path, frames, tilts):
    lines = ["PixelSpacing = 10.0", "", "[T =     Tilt axis angle = 85.0, binning = 1]", ""]
    for z, (a, f) in enumerate(zip(tilts, frames)):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", "ExposureDose = 3.0", f"SubFramePath = {f}",
                  "NumSubFrames = 1", ""]
    open(path, "w", encoding="utf-8").write("\n".join(lines))


def test_tomo_jobs_end_to_end(tmp_path):
    vol, beads = phantom((50, 200, 200), n_beads=20, n_blobs=150, seed=0)
    order = np.argsort(np.abs(TILTS), kind="stable")        # acquired from 0 deg outwards
    tilts = TILTS[order]
    rng = np.random.default_rng(3)
    sh = rng.normal(0, 40, (len(tilts), 2))
    sh[0] = 0
    ims, A = tilt_series(vol, APIX, tilts, 85.6, sh, (240, 240), noise=0.6)   # 0.3: beads past the hot-pixel limit
    fdir = tmp_path / "frames"
    fdir.mkdir()
    names = []
    for i, (a, im) in enumerate(zip(tilts, ims)):
        f = fdir / f"TS_sim_{i:03d}_{a:.1f}.mrc"
        with mrcfile.new(str(f)) as m:
            m.set_data(im[None].astype(np.float32))
            m.voxel_size = APIX
        names.append(str(f))
    write_mdoc(str(tmp_path / "TS_sim.mdoc"), names, tilts)
    with open(names[-1], "wb") as f:                        # a damaged movie: its tilt is left out, the job goes on
        f.write(b"not an MRC file" * 100)
    P = Project(str(tmp_path / "proj"))
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(tmp_path / "TS_sim.mdoc"), apix=APIX))
    assert P.summary_of(j1)["movies"] == len(tilts)
    reg = tomojobs.tomo_registry()
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", measure_gradient=False))
    s2 = reg["TomoMotionCtf"].run(P, j2)
    ts2 = TiltSeriesSet.load(P, j2)
    en = np.asarray(ts2.tilts["enabled"], bool)
    assert en.sum() == len(tilts) - 1 and not en[np.asarray(ts2.tilts["order"]) == len(tilts) - 1].any()
    assert any("could not be read" in w for w in s2.get("warnings", []))
    assert all(ts2.series[0]["files"]["micrograph"][k] for k in np.flatnonzero(en)) and ts2.series[0]["mic_apix"] == APIX
    j3 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0))
    s3 = reg["TomoAlign"].run(P, j3)
    assert abs(s3["series"][0]["psi"] - 85.6) < 0.3 and s3["resid_mean_a"] < 3.0
    ts3 = TiltSeriesSet.load(P, j3)
    assert ts3.series[0]["aligned"] and os.path.exists(os.path.join(P.job(j3.id).path, "relion", "tilt_series.star"))
    assert P.job(j3.id).find("align_TS_sim.png")
    j4 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j3.id), dict(apix=APIX, thickness_a=600.0, halves=False))
    s4 = reg["TomoReconstruct"].run(P, j4)
    assert s4["tomograms"] == 1 and s4["shape"] == [60, 240, 240]
    info = TiltSeriesSet.load(P, j4).series[0]["tomogram"]
    rec = mrcfile.open(P.abs(info["path"]), permissive=True).data.astype(np.float32)
    # the phantom in the tomogram's frame (its centre where the alignment put the landmarks' mean height)
    ref = np.zeros(rec.shape, np.float32)
    ref[5:55, 20:220, 20:220] = vol
    d = best_shift(lowpass(-rec, 30), lowpass(ref, 30))
    ref = np.roll(ref, d, (0, 1, 2))
    c = (slice(15, 45), slice(50, 190), slice(50, 190))
    assert cc(lowpass(-rec, 30)[c], lowpass(ref, 30)[c]) > 0.6
    assert P.job(j4.id).find("tomo_TS_sim.png")
    from celeris import tomo_live                  # the page's live files went when each job wrote its tilt series
    assert not any(os.path.exists(tomo_live.live_path(P.job(j.id))) for j in (j2, j3, j4))


def test_local_defocus_flip():
    """Phase flip of a tilted image whose defocus follows the specimen plane (tomo_sim.ctf_gradient_series, a
    per-pixel model): at the strips' defocus (defocus_slope, hand -1) the flipped image matches the CTF-free one beyond
    8 Å much better than at the central defocus at 60 deg, the wrong hand worse; at 0 deg all three are the same."""
    import torch
    from celeris.engine import Optics
    from tomo_sim import ctf_gradient_series
    apix, opt = 2.0, Optics(300.0, 2.7, 0.1)
    img = np.random.default_rng(0).normal(0, 1, (384, 384)).astype(np.float32)

    def hp(x):
        f = np.fft.rfft2(x[40:-40, 40:-40])
        k = np.sqrt(np.fft.fftfreq(304, apix)[:, None] ** 2 + np.fft.rfftfreq(304, apix)[None] ** 2)
        return np.fft.irfft2(f * (k > 1 / 8), (304, 304))
    ref = hp(tr.filter_tilt(torch.as_tensor(img), apix, apix, 80.0, tr.TiltFilter(weighting="none"))[0].numpy())
    for tilt in (0.0, 60.0):
        A = tilt_matrices([0.0], [tilt], [80.0])
        ctf = (10000.0, 9800.0, 30.0)
        im = ctf_gradient_series(img[None], apix, A, np.array([[30.0, -20.0]]), [ctf], opt, -1)[0]
        out = []
        for local, hand in ((False, -1), (True, -1), (True, 1)):
            f = tr.TiltFilter(ctf="flip", weighting="none", local_defocus=local)
            x = tr.filter_tilt(torch.as_tensor(im), apix, apix, 80.0, f, ctf, opt, tr.defocus_slope(A, hand)[0])[0]
            out.append(cc(hp(x.cpu().numpy()), ref))
        if tilt == 0:
            assert max(out) - min(out) < 1e-3, out
        else:
            assert out[1] > out[0] + 0.08 and out[2] < out[0] - 0.2, out


def test_defocus_slope_and_dose_filter():
    import torch
    # RELION: defocus = central + hand x camera height; the plane z = 0 at image position p (perpendicular to the
    # tilt axis, direction (cos psi, sin psi)) is at camera height -tan(theta) |p|
    A = tilt_matrices([0.0, 0.0], [0.0, 60.0], [85.0, 85.0])
    g = tr.defocus_slope(A, -1)
    a = np.radians(85.0)
    assert np.allclose(g[0], 0) and np.allclose(g[1], np.tan(np.radians(60.0)) * np.array([np.cos(a), np.sin(a)]))
    k = torch.linspace(0, 0.1, 50)
    w = tr.dose_filter(k, np.array([1.5, 30.0, 120.0]))
    assert torch.allclose(w.mean(0), torch.ones(50), atol=1e-5)
    assert (w[0] >= w[1]).all() and (w[1] >= w[2]).all() and w[2, -1] < 0.05


def test_backprojection_applies_the_image_warp():
    """Tilt images whose content is displaced by a per-tilt warp (tomo_warp fields, as TomoAlign's local alignment and
    TomoPolish write them; image position = [A X]_xy + s + d): reconstructed with the warps, the phantom comes back;
    without them it is blurred."""
    from celeris.tomo_warp import evaluate
    from tomo_sim import warp_image
    vol, _ = phantom((40, 128, 128), n_beads=12, n_blobs=80, seed=2)
    psi = 80.0
    sh = np.zeros((len(TILTS), 2))
    ims, A = tilt_series(vol, APIX, TILTS, psi, sh, (160, 160))
    rng = np.random.default_rng(4)
    shape = (160, 160)
    warps = []
    out = []
    for t in range(len(TILTS)):
        V = rng.normal(0, 60.0, (4, 2))                         # 2 x 2 control values (Å)
        V -= V.mean(0)
        f = (2, V)
        warps.append(f)
        field = lambda x, y, f=f: tuple(np.moveaxis(evaluate(f, np.c_[x.ravel(), y.ravel()], shape).reshape(*x.shape, 2),
                                                    -1, 0))
        out.append(warp_image(-ims[t], APIX, field))
    filt = tr.TiltFilter(thickness_a=400.0)
    c = (slice(8, 32), slice(20, 108), slice(20, 108))
    ref = lowpass(vol, 25)[c]

    def score(w):
        rec = tr.reconstruct(out, APIX, A, sh, vol.shape, APIX, filt=filt, warps=w, warp_shape=shape)
        return cc(lowpass(rec, 25)[c], ref)
    plain, warped = score(None), score(warps)
    wrong = score([(n, -V) for n, V in warps])                  # the warp's sign reversed: worse than none
    assert warped > 0.8 and warped > plain + 0.05 and wrong < plain, (plain, warped, wrong)


# ------------------------------------------------------------------------------------------- odd-sized tilt images
def _peak(vol):
    """Sub-voxel maximum (z, y, x) of vol by a parabola through its neighbours on each axis."""
    i = np.unravel_index(np.argmax(vol), vol.shape)
    out = []
    for ax in range(3):
        j, c = list(i), vol[i]
        if 0 < i[ax] < vol.shape[ax] - 1:
            j[ax] = i[ax] - 1
            a = vol[tuple(j)]
            j[ax] = i[ax] + 1
            b = vol[tuple(j)]
            d = a - 2 * c + b
            out.append(i[ax] + (0.5 * (a - b) / d if d < 0 else 0.0))
        else:
            out.append(float(i[ax]))
    return np.array(out)


def test_odd_sized_tilt_images_share_extractions_centre():
    """The tilt-image centre is pixel n // 2 (the image centre RELION's documented conventions give, (int)(n / 2);
    TomoExtract's project_px). Fourier binning keeps pixel 0, so a binned odd image had its centre at the input's n / 2:
    a point drawn at project_px's positions was reconstructed half an input pixel off (161 x 159 images at 10 A: +0.46 /
    -0.63 voxel in y / x), and TomoAlign's prepared images likewise. Even sizes are not touched."""
    import torch

    from celeris import tomo_align as ta
    from celeris.tomo_extract import project_px
    from celeris.tomo_pick import Tomogram
    T = len(TILTS)
    A = tilt_matrices(np.zeros(T), TILTS, np.full(T, 85.0))
    sh = np.random.default_rng(0).normal(0, 30, (T, 2))
    X = np.array([[123.0, -87.0, 46.0]])
    shape = (32, 96, 96)
    for img_shape, apix_img in (((160, 160), 10.0), ((161, 159), 10.0), ((321, 319), 5.0), ((160, 161), 10.0)):
        h, w = img_shape
        xy, _ = project_px(A, sh, X, apix_img, img_shape)
        yy, xx = np.mgrid[:h, :w]
        sig = 2.5 * APIX / apix_img
        ims = [torch.as_tensor(np.exp(-((xx - xy[t, 0, 0]) ** 2 + (yy - xy[t, 0, 1]) ** 2) / (2 * sig ** 2)
                                      ).astype(np.float32)) for t in range(T)]
        vol = tr.reconstruct(ims, apix_img, A, sh, shape, APIX, filt=tr.TiltFilter(weighting="ramp", thickness_a=320.0),
                             device="cpu")
        d = _peak(vol) - Tomogram(torch.zeros(shape), (APIX,) * 3, 0.0).to_voxel(X)[0]
        assert np.abs(d).max() < 0.06, (img_shape, d)
        # TomoAlign's prepared image: the point at (project_px - n // 2) x apix / apix_out from its centre
        p = ta.prepare(ims[T // 2], apix_img, APIX, "cpu").numpy()
        H, W = p.shape
        g = np.clip(p, 0.3 * p.max(), None) - 0.3 * p.max()
        gy, gx = np.mgrid[:H, :W]
        got = np.array([(g * gx).sum(), (g * gy).sum()]) / g.sum()
        want = (xy[T // 2, 0] - np.array([w // 2, h // 2])) * apix_img / APIX + np.array([W // 2, H // 2])
        assert np.abs(got - want).max() < 0.06, (img_shape, got - want)
    # an even image passes through bin_image exactly as before (no phase ramp)
    x = torch.randn(64, 48)
    ft, _ = tr.bin_image(x, 10.0, 10.0)
    assert torch.equal(ft, torch.fft.rfft2(x, norm="forward"))


def test_odd_sized_series_end_to_end(tmp_path):
    """Tilt images of odd size (241 x 239; a RELION 5 tilt-series star: its micrographs are used as they are) through
    TomoImport -> TomoAlign -> TomoReconstruct -> picks at the beads' places in the tomogram -> TomoExtract: where the
    extraction projects each bead found in the tomogram is where the bead is in the tilt images, and the beads sit
    on the centre of their extracted images. Alignment and tomogram put the image centre at n / 2 and extraction at
    n // 2: every pick was cut half a pixel off in x and y (0.5 px here, where the tomogram's voxel is the image's
    pixel)."""
    import torch

    from celeris import tomo_extract as te
    from celeris.tomo_pick import load_tomogram, picks_table
    from test_tomo_pick_extract import write_relion_series
    vol, beads = phantom((50, 200, 200), n_beads=20, n_blobs=150, seed=0)
    tilts = TILTS
    rng = np.random.default_rng(3)
    sh = rng.normal(0, 40, (len(tilts), 2))
    sh[len(tilts) // 2] = 0
    shape = (241, 239)
    ims, A = tilt_series(vol, APIX, tilts, 85.0, sh, shape, noise=0.6)
    # the star's alignment is not the truth (no shifts): TomoAlign finds it from the beads
    star = write_relion_series(str(tmp_path / "rel"), "TS_odd", ims, tilts, np.zeros_like(sh), 25000.0, APIX,
                               (shape[1], shape[0], 60), psi=85.0)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j3 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j1.id), dict(apix=APIX, fiducial_nm=10.0))
    s3 = reg["TomoAlign"].run(P, j3)
    assert abs(s3["series"][0]["psi"] - 85.0) < 0.5
    j4 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j3.id), dict(apix=APIX, thickness_a=600.0, halves=False))
    reg["TomoReconstruct"].run(P, j4)
    ts = TiltSeriesSet.load(P, j4)
    tomo = load_tomogram(P, ts, 0, device="cpu")
    rec = -lowpass(tomo.data.numpy().astype(np.float32), 30)
    nz, ny, nx = rec.shape
    # the beads in the tomogram: the phantom's frame up to the alignment's gauge (a whole-map shift, found first)
    ref = np.zeros(rec.shape, np.float32)
    z0, y0, x0 = [(a - b) // 2 for a, b in zip(rec.shape, vol.shape)]
    ref[z0:z0 + vol.shape[0], y0:y0 + vol.shape[1], x0:x0 + vol.shape[2]] = vol
    d = np.array(best_shift(rec, lowpass(ref, 30)))
    found, truth = [], []
    for b in np.asarray(beads, np.float64)[:, ::-1]:                     # (z, y, x) voxels of the phantom
        c = np.round(b + (z0, y0, x0) + d).astype(int)
        lo, hi = c - 6, c + 7
        if (lo < 1).any() or (hi > np.array(rec.shape) - 1).any():
            continue
        found.append(_peak(rec[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) + lo)
        truth.append(b)
    found, truth = np.array(found), np.array(truth)
    assert len(found) >= 12
    Xf = tomo.to_angstrom(found)
    # the phantom's frame: voxel v of vol at ((v - n // 2) apix), as tomo_sim's projector has it
    Xt = (truth - np.array(vol.shape) // 2)[:, ::-1] * APIX
    rows, A3, sh3 = ts.geometry(0)
    assert tuple(ts.series[0].get("shape") or shape) == shape            # (the images as they came: odd)
    en = np.array([int(np.argmin(np.abs(tilts - t))) for t in np.asarray(ts.tilts["tilt_deg"])[rows]])
    from celeris.tomo_warp import warp_shifts
    got, _ = te.project_px(A3, sh3, Xf, APIX, shape)                     # where extraction cuts (T, P, 2):
    wsh = warp_shifts(ts, rows, got, shape) / APIX                       # te.plan_series' positions
    got = got + wsh
    want, _ = te.project_px(A[en], sh[en], Xt, APIX, shape)              # where the beads are in the images
    low = np.abs(np.asarray(ts.tilts["tilt_deg"])[rows]) <= 30
    off = (got - want)[low].mean((0, 1))
    print(f"extraction's projection of the tomogram's beads - the beads in the images: {off[0]:+.3f}, {off[1]:+.3f} px "
          f"(mean over {int(low.sum())} tilts x {len(found)} beads)")
    dd = (got - want)[low]
    assert s3["series"][0]["method"] != "input" and not s3["series"][0].get("rejected")
    off1 = off

    # the same through the jobs: picks at the beads -> TomoExtract -> the beads on the centre of their images
    pk = P.new_job("TomoPick", dict(tomograms=j4.id), [P.job(j4.id)], "beads")
    P.table(pk, "picks").write(picks_table("TS_odd", Xf, np.ones(len(Xf))), np.zeros(len(Xf), np.int32))
    ts.save(pk)
    P.set_status(pk, "finished", {})
    j6 = tomojobs.new_job(P, "TomoExtract", dict(picks=pk.id), dict(bin=1.0, box=32, crop=24, max_dose=1e6,
                                                                    premultiply_ctf=False, invert=False,
                                                                    circle_crop=False, dtype="float32"))
    reg["TomoExtract"].run(P, j6)
    tp = te.TomoParticles.load(P, j6)
    acc, n = np.zeros((24, 24)), 0
    for i in range(tp.n):
        fr = tp.frames(i)
        keep = np.abs(np.asarray(ts.tilts["tilt_deg"])[rows][tp.tilts["row"][fr].astype(int)]) <= 30
        acc += tp.images(i)[keep].sum(0)
        n += int(keep.sum())
    g = -(acc / n)                                                       # (dense = dark in the images)
    g = np.clip(g - np.median(g), 0, None)[6:19, 6:19]
    g = np.clip(g - 0.3 * g.max(), 0, None)
    yy, xx = np.mgrid[6:19, 6:19]
    cx, cy = float((g * xx).sum() / g.sum()), float((g * yy).sum() / g.sum())
    print(f"mean bead of {n} extracted images: centroid {cx:.3f}, {cy:.3f} (box centre 12, 12)")
    assert abs(cx - 12) < 0.2 and abs(cy - 12) < 0.2, (cx, cy)
    assert np.abs(off1).max() < 0.2, off1
