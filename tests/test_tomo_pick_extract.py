# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""3D picking and tilt-stack extraction on simulated tilt series with known particles (CPU-capable):

- extraction: tilt images drawn analytically (a Gaussian spot at every particle's projected position) are cut so
  that each spot lands on the box centre in every tilt; the per-tilt bookkeeping (projected position, depth,
  defocus = U + hand x depth, dose, visibility) is the geometry's exactly; the CTF-premultiplied images are the plain
  ones times -CTF x dose weight; the RELION 5 files are complete (stack2d, visible frames in the tilt star's order).
- picking: a phantom of balls, an asymmetric particle and two shells, projected and reconstructed; blob picks
  find every ball, template matching the particle's position and orientation, the spheres mode both shells.
- RELION picks and sphere annotations come in with RELION's coordinate conventions.
"""
import os

import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch

from celeris import gpu
from celeris import tomo_extract as te
from celeris import tomo_pick as tk
from celeris import tomojobs
from celeris.engine import Optics, ctf_2d
from celeris.project import Project
from celeris.star import read_star, write_star
from celeris.tomo_io import TiltSeriesSet, project_points, tilt_matrices
from celeris.tomo_reconstruct import project_volume

APIX = 10.0
TILTS = np.arange(-60, 61, 3.0)
PSI = 85.0
HAND = -1


def write_relion_series(folder, name, images, tilts, shifts, defocus, apix, size_px, psi=PSI, kv=300.0):
    """A RELION 5 tilt_series.star (+ its per-series star) with micrographs, CTF and alignment, rows in tilt order
    (acquisition order is dose-symmetric: pre-exposure 3 e/Å^2 per tilt from 0°)."""
    os.makedirs(os.path.join(folder, "tilt_series"), exist_ok=True)
    os.makedirs(os.path.join(folder, "frames"), exist_ok=True)
    order = np.argsort(np.abs(tilts), kind="stable")
    pre = np.empty(len(tilts))
    pre[order] = 3.0 * np.arange(len(tilts))
    mics = []
    for i, (t, im) in enumerate(zip(tilts, images)):
        p = os.path.join(folder, "frames", f"{name}_{i:03d}_{t:.1f}.mrc")
        with mrcfile.new(p, overwrite=True) as m:
            m.set_data(np.asarray(im, np.float32))
            m.voxel_size = apix
        mics.append(p)
    df = pd.DataFrame(dict(rlnMicrographMovieName=[f"frames/{name}_{i:03d}_{t:.1f}.tif" for i, t in enumerate(tilts)],
                           rlnTomoTiltMovieFrameCount=1, rlnTomoNominalStageTiltAngle=tilts,
                           rlnTomoNominalTiltAxisAngle=psi, rlnMicrographPreExposure=pre, rlnTomoNominalDefocus=-3.0,
                           rlnMicrographName=mics, rlnDefocusU=defocus + 150, rlnDefocusV=defocus - 150,
                           rlnDefocusAngle=30.0, rlnCtfMaxResolution=8.0, rlnTomoXTilt=0.0, rlnTomoYTilt=tilts,
                           rlnTomoZRot=psi, rlnTomoXShiftAngst=shifts[:, 0], rlnTomoYShiftAngst=shifts[:, 1]))
    ts_star = os.path.join(folder, "tilt_series", f"{name}.star")
    write_star(ts_star, {name: df})
    g = pd.DataFrame([dict(rlnTomoName=name, rlnVoltage=float(kv), rlnSphericalAberration=2.7, rlnAmplitudeContrast=0.1,
                           rlnMicrographOriginalPixelSize=apix, rlnTomoHand=HAND, rlnOpticsGroupName="optics1",
                           rlnTomoTiltSeriesPixelSize=apix, rlnTomoTiltSeriesStarFile=ts_star,
                           rlnTomoTomogramBinning=1.0, rlnTomoSizeX=size_px[0], rlnTomoSizeY=size_px[1],
                           rlnTomoSizeZ=size_px[2])])
    p = os.path.join(folder, "tilt_series.star")
    write_star(p, {"global": g})
    return p


def write_particles_star(path, name, X):
    n = len(X)
    df = pd.DataFrame(dict(rlnTomoName=[name] * n, rlnCenteredCoordinateXAngst=X[:, 0],
                           rlnCenteredCoordinateYAngst=X[:, 1], rlnCenteredCoordinateZAngst=X[:, 2],
                           rlnTomoSubtomogramRot=0.0, rlnTomoSubtomogramTilt=0.0, rlnTomoSubtomogramPsi=0.0,
                           rlnAngleRot=0.0, rlnAngleTilt=0.0, rlnAnglePsi=0.0))
    write_star(path, {"particles": df})


def spot_images(X, A, shifts, apix, shape, sigma_px=1.2):
    """Tilt images with a dark Gaussian spot at every point's exact projected position."""
    u = project_points(A, shifts, X) / apix                         # (T, P, 2) px from the centre
    ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
    out = np.zeros((len(A), ny, nx), np.float32)
    for t in range(len(A)):
        for p in range(len(X)):
            cx, cy = u[t, p, 0] + nx // 2, u[t, p, 1] + ny // 2
            out[t] -= np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / sigma_px ** 2).astype(np.float32)
    return out


def test_extract_positions_ctf_and_relion_files(tmp_path):
    rng = np.random.default_rng(4)
    X = np.c_[rng.uniform(-500, 500, 12), rng.uniform(-500, 500, 12), rng.uniform(-150, 150, 12)]
    X[0] = [690.0, 0.0, 100.0]                                       # near the x edge: seen only at some tilts
    shifts = rng.normal(0, 30, (len(TILTS), 2))
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    shape = (176, 168)
    ims = spot_images(X, A, shifts, APIX, shape)
    star = write_relion_series(str(tmp_path / "rel"), "TS_sim", ims, TILTS, shifts, 25000.0, APIX, (168, 176, 40))
    write_particles_star(str(tmp_path / "rel" / "particles.star"), "TS_sim", X)
    P = Project(str(tmp_path / "proj"))
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    reg = tomojobs.tomo_registry()
    j2 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j1.id), dict(mode="star", star=str(tmp_path / "rel" / "particles.star")))
    reg["TomoPick"].run(P, j2)
    assert P.summary_of(j2)["picks"] == len(X)
    plain = dict(bin=2.0, box=20, crop=16, max_dose=60.0, premultiply_ctf=False, invert=False, circle_crop=False,
                 dtype="float32")
    j3 = tomojobs.new_job(P, "TomoExtract", dict(picks=j2.id), plain)
    s3 = reg["TomoExtract"].run(P, j3)
    tp = te.TomoParticles.load(P, j3)
    assert s3["particles"] == tp.n == len(X)
    ts = TiltSeriesSet.load(P, j3)
    rows, A2, sh2 = ts.geometry(0)
    pre = np.asarray(ts.tilts["pre_exposure"])[rows]
    checked = 0
    for i in range(tp.n):
        Xi = np.array([[tp.particles["x_a"][i], tp.particles["y_a"][i], tp.particles["z_a"][i]]])
        fr = tp.frames(i)
        r = tp.tilts["row"][fr].astype(int)
        # bookkeeping = the geometry: position, depth, defocus with depth, dose
        u = project_points(A2[r], sh2[r], Xi)[:, 0] / APIX
        assert np.allclose(tp.tilts["x_px"][fr], u[:, 0] + shape[1] // 2, atol=1e-3)
        assert np.allclose(tp.tilts["y_px"][fr], u[:, 1] + shape[0] // 2, atol=1e-3)
        d = (A2[r] @ Xi[0])[:, 2]
        assert np.allclose(tp.tilts["depth_a"][fr], d, atol=1e-2)
        du = ts.column("defocus_u")[rows][r]
        assert np.allclose(tp.tilts["defocus_u"][fr], du + HAND * d, atol=0.05)
        assert np.allclose(tp.tilts["pre_exposure"][fr], pre[r]) and (pre[r] <= 60).all()
        # visibility: every tilt where the crop window (bin x crop / 2 px) is inside, below the dose limit
        allu = project_points(A2, sh2, Xi)[:, 0] / APIX + np.array([shape[1] // 2, shape[0] // 2])
        rad = 2.0 * 16 / 2
        want = (allu[:, 0] > rad) & (allu[:, 0] < shape[1] - rad) & (allu[:, 1] > rad) & (allu[:, 1] < shape[0] - rad) \
            & (pre <= 60)
        assert list(np.flatnonzero(want)) == list(r)
        # every spot on the box centre (8, 8): intensity centroid of the dark spot
        imgs = tp.images(i)
        assert imgs.shape == (len(r), 16, 16)
        g = np.clip(-imgs[:, 5:12, 5:12], 0, None)                   # the spot's centroid, 7 x 7 px about (8, 8)
        yy, xx = np.mgrid[5:12, 5:12]
        cx = (g * xx).sum((1, 2)) / g.sum((1, 2))
        cy = (g * yy).sum((1, 2)) / g.sum((1, 2))
        others = np.delete(np.arange(len(X)), i)                     # a neighbour's spot close by: skip that tilt
        uo = project_points(A2[r], sh2[r], X[others]) / APIX
        near = (np.abs(uo - u[:, None]) < 2.0 * 7).all(-1).any(1)
        ok = ~near
        checked += int(ok.sum())
        assert np.abs(cx[ok] - 8).max(initial=0) < 0.05 and np.abs(cy[ok] - 8).max(initial=0) < 0.05, (cx[ok], cy[ok])
    assert checked > 50
    assert tp.particles["n_frames"][0] < len(TILTS) - 15             # the edge particle: fewer tilts
    # premultiplied, inverted = -CTF x dose weight x the plain image (cut before the crop: compare on the box)
    full = dict(plain, crop=0)
    j4 = tomojobs.new_job(P, "TomoExtract", dict(picks=j2.id), full)
    reg["TomoExtract"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoExtract", dict(picks=j2.id), dict(full, premultiply_ctf=True, invert=True,
                                                                   layout="series"))
    reg["TomoExtract"].run(P, j5)
    a, b = te.TomoParticles.load(P, j4), te.TomoParticles.load(P, j5)
    optics = Optics(300.0, 2.7, 0.1)
    i = 3
    fr = b.frames(i)
    k = torch.fft.fftfreq(20)[:, None] * 20, torch.fft.rfftfreq(20)[None] * 20
    for j, f in enumerate(fr[:5]):
        p = torch.tensor([[b.tilts["defocus_u"][f], b.tilts["defocus_v"][f], b.tilts["defocus_angle"][f], 0, 0,
                           b.tilts["ctf_scale"][f]]], dtype=torch.float32)
        c = ctf_2d(p, optics, k[0][:, 0], k[1][0], 20 * 2 * APIX)[0]
        kk = torch.sqrt((k[0] / 20) ** 2 + (k[1] / 20) ** 2) / (2 * APIX)
        w = te.dose_weight(kk, torch.tensor([float(b.tilts["pre_exposure"][f])]))[0]
        im = torch.as_tensor(a.images(i)[j])
        ft = torch.fft.rfft2(torch.fft.ifftshift(im)) * (-c * w)
        want = torch.fft.fftshift(torch.fft.irfft2(ft, s=(20, 20))).numpy()
        assert np.allclose(b.images(i)[j], want, atol=1e-4 * np.abs(want).max())
    assert (b.tilts["ctf_scale"] == 1).all()                          # no rlnCtfScalefactor: 1, as RELION
    # RELION 5 files (a series job: through export.export): stack2d, premultiplied, visible frames over the tilt
    # star's rows
    from celeris.export import export
    assert not os.path.exists(os.path.join(P.job(j5.id).path, "relion", "particles.star"))
    rel = read_star(export(P, P.job(j5.id), "relion"))
    assert int(rel["general"]["rlnTomoSubTomosAre2DStacks"].iloc[0]) == 1
    assert int(rel["optics"]["rlnCtfDataAreCtfPremultiplied"].iloc[0]) == 1
    assert int(rel["optics"]["rlnImageSize"].iloc[0]) == 20
    part = rel["particles"]
    assert len(part) == len(X) and part["rlnTomoParticleName"].iloc[0] == "TS_sim/1"
    v = [int(c) for c in part["rlnTomoVisibleFrames"].iloc[3].strip("[]").split(",")]
    tstar = read_star(os.path.join(P.job(j5.id).path, "relion", "tomograms.star"))["global"]
    tilt_rows = read_star(tstar["rlnTomoTiltSeriesStarFile"].iloc[0])["TS_sim"]
    assert len(v) == len(tilt_rows) and sum(v) == b.particles["n_frames"][3]
    assert np.allclose(tilt_rows["rlnTomoNominalStageTiltAngle"].to_numpy()[np.flatnonzero(v)],
                       ts.tilts["tilt_deg"][rows][b.tilts["row"][fr]])
    assert np.allclose(part[["rlnCenteredCoordinateXAngst", "rlnCenteredCoordinateYAngst",
                             "rlnCenteredCoordinateZAngst"]].to_numpy(), X, atol=1e-3)
    assert P.job(j3.id).find("stacks.png")


# ------------------------------------------------------------------------------------------------------- picking
def ball(vol, c, r, value):
    nz, ny, nx = vol.shape
    z, y, x = np.ogrid[:nz, :ny, :nx]
    d = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)
    vol += value * np.clip(r + 0.5 - d, 0, 1)


def particle_map(box=20):
    """An asymmetric particle: three balls of different sizes (an L), dense = bright, centre at box // 2."""
    v = np.zeros((box, box, box), np.float32)
    c = box // 2
    for (dx, dy, dz, r) in ((0, 0, 0, 2.6), (5, 0, 0, 2.0), (0, 4, 0, 1.6), (0, 0, 3.5, 1.3)):
        ball(v, (c + dx, c + dy, c + dz), r, 1.0)
    return v


def rotate_np(v, M):
    return tk.rotate(torch.as_tensor(v), torch.as_tensor(M[None], dtype=torch.float32))[0].numpy()


def test_pick_blobs_template_and_spheres(tmp_path):
    rng = np.random.default_rng(7)
    shape = (40, 128, 128)
    vol = np.zeros(shape, np.float32)
    balls = []
    while len(balls) < 10:
        c = np.array([rng.uniform(14, 114), rng.uniform(14, 114), rng.uniform(14, 26)])
        if all(np.linalg.norm(c[:2] - b[:2]) > 14 for b in balls) and np.linalg.norm(c[:2] - [64, 96]) > 30 and \
                np.linalg.norm(c[:2] - [96, 30]) > 30:
            balls.append(c)
            ball(vol, c, 2.5, 1.0)
    # the asymmetric particle, rotated by a matrix of the 30° search grid, and two shells (radius 9 and 12 px)
    rots = tk.rotation_grid(30.0)
    M = rots[137]
    part = rotate_np(particle_map(), M)
    pc = np.array([64, 96, 20])
    vol[pc[2] - 10:pc[2] + 10, pc[1] - 10:pc[1] + 10, pc[0] - 10:pc[0] + 10] += part
    zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
    for c, r in (((96, 30, 20), 12.0), ((30, 64, 20), 9.0)):
        d = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2 + (zz - c[2]) ** 2)
        vol += 0.6 * np.exp(-0.5 * ((d - r) / 0.9) ** 2)
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    shifts = rng.normal(0, 20, (len(TILTS), 2))
    ims = -project_volume(vol, APIX, A, shifts, (160, 160))
    ims += rng.normal(0, 0.3 * ims.std(), ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp_path / "rel"), "TS_p", ims, TILTS, shifts, 25000.0, APIX, (128, 128, 40))
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=400.0, halves=False,
                                                                         size_a=(1280.0, 1280.0)))
    reg["TomoReconstruct"].run(P, j2)
    truth = np.array([[(b[0] - 64) * APIX, (b[1] - 64) * APIX, (b[2] - 20) * APIX] for b in balls])
    # blobs: every ball within 1.5 voxels among the kept picks, and among the 12 best candidates (the particle's
    # big ball and the small shell's centre look like blobs too)
    j3 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=50.0, ctf=False))
    s3 = reg["TomoPick"].run(P, j3)
    pk = tk.load_picks(P, j3)[0]
    got = np.c_[pk["x_a"], pk["y_a"], pk["z_a"]]
    d = np.linalg.norm(truth[:, None] - got[None], axis=-1).min(1)
    assert (d < 15).all(), d
    allp = tk.load_picks(P, j3, keep_only=False)[0]
    top = np.argsort(-allp["score"])[:len(balls) + 2]
    got = np.c_[allp["x_a"], allp["y_a"], allp["z_a"]][top]
    assert (np.linalg.norm(truth[:, None] - got[None], axis=-1).min(1) < 15).all()
    assert s3["picks"] < s3["candidates"] / 10
    # each tomogram's picks in its own line as soon as it is picked, and per tomogram in the summary
    assert s3["picks_per_tomogram"] == {"TS_p": s3["picks"]}
    assert f"TS_p: {s3['candidates']} candidates, " in _run_log(P, j3) and "above the automatic threshold" in \
        _run_log(P, j3) and f"-> {s3['picks']} picks" in _run_log(P, j3)
    # another threshold on the same candidates: a new job, no matching
    th = float(np.sort(allp["score"])[-len(balls)])
    j3b = tk.rethreshold(P, j3, th)
    assert P.summary_of(j3b)["picks"] == len(balls) and len(tk.load_picks(P, j3b)[0]["x_a"]) == len(balls)
    assert P.job(j3.id).find("picks_TS_p.png")
    # template matching: the particle's position and the grid rotation it was turned by
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(particle_map(24) if False else np.pad(particle_map(), 2))
        m.voxel_size = APIX
    j4 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="template", reference=ref, diameter_a=180.0,
                                                                     angle_step_deg=30.0, ctf=False, threshold=0.0,
                                                                     lowpass_a=20.0))
    reg["TomoPick"].run(P, j4)
    pk = tk.load_picks(P, j4, keep_only=False)[0]
    best = int(np.argmax(pk["score"]))
    Xp = np.array([pk["x_a"][best], pk["y_a"][best], pk["z_a"][best]])
    assert np.linalg.norm(Xp - (pc - [64, 64, 20]) * APIX) < 15, Xp
    Mp = tk.matrices(np.array([[pk["sub_rot"][best], pk["sub_tilt"][best], pk["sub_psi"][best]]]))[0]
    ang = np.degrees(np.arccos(np.clip((np.trace(Mp.T @ M) - 1) / 2, -1, 1)))
    assert ang < 20, ang
    # the control: the same search on the phase-randomised tomogram finds no particle (lower best score)
    jn = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="template", reference=ref, diameter_a=180.0,
                                                                     angle_step_deg=30.0, ctf=False, threshold=0.0,
                                                                     lowpass_a=20.0, null_tomogram=True))
    reg["TomoPick"].run(P, jn)
    pn = tk.load_picks(P, jn, keep_only=False)[0]
    assert "phase-randomised" in P.summary_of(jn)["control"] and np.max(pn["score"]) < 0.8 * pk["score"][best]
    # the exhaustive search finds the same; with two workers (series one per GPU: multigpu.map_devices) the same picks
    for extra in (dict(search="exhaustive"), dict(gpus="any:2")):
        os.environ["CELERIS_FAKE_DEVICES"] = "2"
        try:
            jx = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                                  dict(mode="template", reference=ref, diameter_a=180.0, angle_step_deg=30.0, ctf=False,
                                       threshold=0.0, lowpass_a=20.0, **extra))
            reg["TomoPick"].run(P, jx)
            workers = len(gpu.job_devices(extra.get("gpus", "auto")))   # (2 on the CPU; on a machine with one GPU, 1)
        finally:
            os.environ.pop("CELERIS_FAKE_DEVICES", None)
        px = tk.load_picks(P, jx, keep_only=False)[0]
        sx = P.summary_of(jx)
        lg = _run_log(P, jx)
        assert "TS_p: " in lg and f"-> {sx['picks']} picks" in lg and "above the threshold 0" in lg, lg
        if workers > 1:                              # two workers: the matching lines name the series
            assert "[tomo pick] TS_p: template" in lg, lg
        bx = int(np.argmax(px["score"]))
        assert np.linalg.norm(np.array([px["x_a"][bx], px["y_a"][bx], px["z_a"][bx]]) - Xp) < APIX
        if "gpus" in extra:
            assert np.allclose(np.sort(px["score"]), np.sort(pk["score"]))
    # spheres: both shells, centre within 1.5 voxels, radius within 10 %
    j5 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="spheres", radius_min_a=70.0,
                                                                     radius_max_a=150.0, shell_width_a=20.0, ctf=False,
                                                                     spacing_a=30.0))
    s5 = reg["TomoPick"].run(P, j5)
    sp = tk.load_spheres(P, j5)[0]
    k = sp["keep"]
    C = np.c_[sp["x_a"], sp["y_a"], sp["z_a"]][k]
    for c, r in (((96, 30, 20), 120.0), ((30, 64, 20), 90.0)):
        ca = (np.array(c) - [64, 64, 20]) * APIX
        i = int(np.argmin(np.linalg.norm(C - ca, axis=1)))
        assert np.linalg.norm(C[i] - ca) < 15 and abs(sp["radius_a"][k][i] - r) < 0.1 * r, (C[i], sp["radius_a"][k][i])
    top2 = np.argsort(-sp["score"])[:2]                              # the two shells score best by far
    assert sp["score"][top2].min() > 2 * np.sort(sp["score"])[-3]
    assert k.sum() <= 20, sp["score"]                                # (the automatic threshold is generous)
    pk = tk.load_picks(P, j5)[0]
    assert f"-> {s5['picks']} picks on their surfaces" in _run_log(P, j5)
    assert s5["picks"] == len(pk["x_a"]) > 20 and set(np.unique(pk["subset"])) <= {1, 2}
    assert (np.asarray(pk["tilt"]) == 90).all() and (np.asarray(pk["tilt_prior"]) == 90).all()
    # template matching on those membranes: every candidate in the 20-60 A shell of a kept sphere, scores as z
    j6 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                          dict(mode="template", reference=ref, diameter_a=180.0, angle_step_deg=30.0, ctf=False,
                               lowpass_a=20.0, surface=str(j5.id), surface_min_a=20.0, surface_max_a=60.0,
                               normal_cone_deg=40.0, normal_sign=0, local_norm=True))
    assert j5.id in [int(i) for i in P.job(j6.id).inputs]
    reg["TomoPick"].run(P, j6)
    pk = tk.load_picks(P, j6, keep_only=False)[0]
    X6 = np.c_[pk["x_a"], pk["y_a"], pk["z_a"]]
    assert len(X6) > 0
    h = (np.linalg.norm(X6[:, None] - C[None], axis=-1) - np.asarray(sp["radius_a"])[k][None])
    near = h[np.arange(len(X6)), np.argmin(np.abs(h - 40.0), 1)]
    assert (near > 20.0 - 1.5 * APIX).all() and (near < 60.0 + 1.5 * APIX).all(), near
    with pytest.raises(ValueError):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="template", reference=ref, surface=str(j4.id)))


def _run_log(P, j) -> str:
    import glob
    return "".join(open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(P.job(j.id).path, "*_run.log")))


def test_spheres_sharing_membrane_stay_in_one_half():
    """Two shells fitted to one vesicle (centres 30 A apart) are one object: their picks lie on the same membrane, so
    in different halves the same images would be in both half maps. A separate vesicle may go to the other half, and
    the halves stay balanced by picks."""
    rng = np.random.default_rng(1)
    parts = []
    for k, (c, r) in enumerate([((0, 0, 0), 400.0), ((30, 0, 0), 410.0), ((2000, 0, 0), 400.0),
                                ((0, 2000, 0), 400.0)]):
        X, _ = tk.sphere_poses(np.array(c, float), r, 100.0, rng)
        parts.append((X, np.full(len(X), k)))
    X = np.concatenate([p[0] for p in parts])
    sph = np.concatenate([p[1] for p in parts])
    grp = tk.sphere_groups(X, sph)
    assert len(np.unique(grp[sph < 2])) == 1 and grp[sph == 2][0] != grp[sph == 3][0] != grp[0]
    cols = dict(subset=np.zeros(len(X), np.int8), sphere=sph, x_a=X[:, 0], y_a=X[:, 1], z_a=X[:, 2])
    sub = te._subsets(cols)
    assert set(np.unique(sub)) == {1, 2}
    assert len(np.unique(sub[sph < 2])) == 1                     # the old sphere % 2 rule split them
    assert sub[sph == 2][0] == sub[sph == 3][0] != sub[0]         # the two lone vesicles balance the pair
    old = np.where(sph % 2, 2, 1).astype(np.int8)                 # what spheres picks stored before
    assert (te._subsets(dict(cols, subset=old)) == old).all()      # given subsets (RELION, a refinement) kept
    assert (te._subsets(dict(cols, subset=old), regroup_spheres=True) == sub).all()   # a spheres pick: by object
    picks = tk.spheres_to_particles("ts", np.array([[0, 0, 0], [30, 0, 0.0]]), np.array([400.0, 410.0]), 100.0, 0)
    # new spheres picks store the objects' halves; one object alone in its series (here the two shells of one
    # vesicle) is cut by one plane (tomo_pick.split_dominant), both shells by the same one: the picks on one patch of
    # membrane share their half but near the cut
    sub = np.asarray(picks["subset"])
    assert set(np.unique(sub)) == {1, 2} and abs(int((sub == 1).sum()) - int((sub == 2).sum())) <= 1
    P_ = np.c_[picks["x_a"], picks["y_a"], picks["z_a"]]
    a_, b_ = np.asarray(picks["sphere"]) == 0, np.asarray(picks["sphere"]) == 1
    near = np.argmin(np.linalg.norm(P_[a_][:, None] - P_[b_][None], axis=2), axis=1)
    assert np.mean(sub[a_] == sub[b_][near]) > 0.85


def test_sphere_poses_follow_relion():
    """Surface particles: n from the spacing as RELION's sampler, positions on the sphere, and RELION's pose
    convention (rlnAngleTilt 90 about the subtomogram frame turns the particle's z onto the outward normal)."""
    rng = np.random.default_rng(0)
    c = np.array([100.0, -50.0, 30.0])
    X, sub = tk.sphere_poses(c, 440.0, 60.0, rng)
    assert abs(len(X) - 4 * np.pi * 440 ** 2 / 60 ** 2 / 1.04) < 0.08 * len(X)
    assert np.allclose(np.linalg.norm(X - c, axis=1), 440.0)
    n = (X - c) / 440.0
    Ms = tk.matrices(sub)                                            # subtomogram frame -> tomogram
    Mp = tk.matrices(np.array([[0.0, 90.0, 0.0]]))[0]
    z_particle = (Ms @ Mp)[:, :, 2]                                 # RELION: A = A_subtomogram A_particle
    assert np.allclose(np.abs(np.einsum("ni,ni->n", z_particle, n)), 1.0, atol=1e-5)


def test_relion_spheres_and_particles_in(tmp_path):
    """RELION 5 sphere annotations (voxels of a binned tomogram, centre (size / 2 - 1) px) and particles with
    refined origins (rotated by the subtomogram pose) land where RELION puts them."""
    star = write_relion_series(str(tmp_path / "rel"), "TS_a", np.zeros((3, 32, 32), np.float32), np.array([-3.0, 0, 3]),
                               np.zeros((3, 2)), 20000.0, 1.35, (4000, 4000, 2000))
    g = read_star(star)["global"]
    g["rlnTomoTomogramBinning"] = 7.407407
    write_star(star, {"global": g})
    ann = tmp_path / "ann"
    ann.mkdir()
    write_star(str(ann / "TS_a_spheres.star"), {"": pd.DataFrame(dict(rlnTomoName=["TS_a"], rlnCoordinateX=[444.97],
                                                                      rlnCoordinateY=[185.17], rlnCoordinateZ=[208.64],
                                                                      rlnSphereRadius=[43.955]))})
    P = Project(str(tmp_path / "proj"))
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    ts = TiltSeriesSet.load(P, j1)
    sp = tk.read_relion_spheres(str(ann), ts)[0]
    scale = 1.35 * 7.407407
    assert np.allclose(sp[0][0], np.array([444.97, 185.17, 208.64]) * scale - (np.array([4000, 4000, 2000]) / 2 - 1) * 1.35)
    assert np.isclose(sp[1][0], 43.955 * scale)
    df = pd.DataFrame(dict(rlnTomoName=["TS_a"], rlnCenteredCoordinateXAngst=[100.0], rlnCenteredCoordinateYAngst=[0.0],
                           rlnCenteredCoordinateZAngst=[50.0], rlnTomoSubtomogramRot=[30.0],
                           rlnTomoSubtomogramTilt=[90.0], rlnTomoSubtomogramPsi=[0.0], rlnAngleRot=[0.0],
                           rlnAngleTilt=[90.0], rlnAnglePsi=[0.0], rlnOriginXAngst=[0.0], rlnOriginYAngst=[0.0],
                           rlnOriginZAngst=[10.0], rlnRandomSubset=[2]))
    write_star(str(tmp_path / "p.star"), {"particles": df})
    pk = tk.read_relion_particles(str(tmp_path / "p.star"), ts)[0]
    Ms = tk.matrices(np.array([[30.0, 90.0, 0.0]]))[0]
    assert np.allclose([pk["x_a"][0], pk["y_a"][0], pk["z_a"][0]], np.array([100.0, 0, 50]) - Ms @ [0, 0, 10.0], atol=1e-4)
    assert pk["subset"][0] == 2


def test_relion_particles_without_priors(tmp_path):
    """A star without rlnAngleTiltPrior / rlnAnglePsiPrior: the priors are each particle's own angles (with
    sigma_tilt_deg, a prior of 0 pulled particles at tilt 90 towards 0)."""
    import types
    star = str(tmp_path / "p.star")
    write_star(star, {"particles": pd.DataFrame(dict(
        rlnTomoName=["TS_a", "TS_a"], rlnCenteredCoordinateXAngst=[0.0, 50.0], rlnCenteredCoordinateYAngst=[0.0, 0.0],
        rlnCenteredCoordinateZAngst=[0.0, 0.0], rlnTomoSubtomogramRot=[0.0, 0.0], rlnTomoSubtomogramTilt=[0.0, 0.0],
        rlnTomoSubtomogramPsi=[0.0, 0.0], rlnAngleRot=[10.0, 20.0], rlnAngleTilt=[90.0, 75.0],
        rlnAnglePsi=[30.0, 40.0]))})
    pk = tk.read_relion_particles(star, types.SimpleNamespace(series=[dict(name="TS_a")]))[0]
    assert np.allclose(pk["tilt_prior"], [90.0, 75.0]) and np.allclose(pk["psi_prior"], [30.0, 40.0])


def test_flcf_empty_corner_scores_at_most_one():
    """A tomogram corner with (nearly) nothing in it: the FLCF stays within [-1, 1] (it read 100 - 180 on real tomograms)."""
    rng = np.random.default_rng(0)
    v = torch.as_tensor(rng.standard_normal((48, 64, 64)), dtype=torch.float32)
    v[:, :24, :24] *= 1e-4
    tomo = tk.Tomogram(v, (10.0, 10.0, 10.0))
    ball = tk.soft_ball(16, 5.0)
    score, _, _ = tk.match(tomo, -ball[None], tk.soft_ball(16, 7.0), None, None)
    assert float(score.max()) <= 1.0


def test_flcf_in_pieces_equals_whole():
    """The FLCF computed in pieces along x (each with half a template box of its neighbours) is the whole tomogram's:
    same scores and best orientations, also at the x edges."""
    rng = np.random.default_rng(1)
    v = torch.as_tensor(rng.standard_normal((40, 56, 90)), dtype=torch.float32)
    v[:, :20, :20] *= 1e-4
    tomo = tk.Tomogram(v, (10.0, 10.0, 10.0))
    t = torch.zeros(16, 16, 16)
    t[6:10, 4:12, 7:9] = 1.0                                       # not round: the orientation matters
    rots = tk.rotation_grid(40.0)
    mask = tk.soft_ball(16, 7.0)
    s1, a1, _ = tk.match(tomo, t[None], mask, rots, None, band=(200.0, 30.0), tiles=1)
    s3, a3, _ = tk.match(tomo, t[None], mask, rots, None, band=(200.0, 30.0), tiles=4)
    assert torch.allclose(s1, s3, atol=1e-4), float((s1 - s3).abs().max())
    ok = s1 > -1
    assert float((a1[ok] == a3[ok]).float().mean()) > 0.999


def _rod(shape, apix, centre_a, axis, length_a=70.0, width_a=14.0, tomo=None):
    """A Gaussian rod (dense = positive) at centre_a (x, y, z Å, alignment frame) along axis (x, y, z)."""
    T = tomo or tk.Tomogram(torch.zeros(shape), (apix,) * 3)
    nz, ny, nx = shape
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    X = T.to_angstrom(np.c_[zz.ravel(), yy.ravel(), xx.ravel()]) - np.asarray(centre_a, float)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    t = X @ ax
    d2 = (X ** 2).sum(1) - t ** 2
    v = np.exp(-0.5 * d2 / (width_a / 2.355) ** 2) * np.exp(-0.5 * (t / (length_a / 2.355)) ** 2)
    return v.reshape(shape).astype(np.float32)


def test_template_on_membranes_respects_shell_and_normal():
    """Template matching on a vesicle: only voxels in the shell above the membrane score, and only rotations whose
    template axis lies within the cone about the membrane normal. Rod A stands on the membrane (axis = normal), rod B
    lies flat on it (axis tangent), rod C is inside the vesicle: with the surface A scores, B is held to upright poses
    (a worse fit), C is not searched; without it A and B score alike."""
    a, n = 10.0, 64
    shape = (n, n, n)
    T = tk.Tomogram(torch.zeros(shape), (a, a, a))
    data = (_rod(shape, a, (250, 0, 0), (1, 0, 0), tomo=T) + _rod(shape, a, (0, 250, 0), (0, 0, 1), tomo=T)
            + _rod(shape, a, (0, 0, 0), (0, 0, 1), tomo=T))
    data += 0.05 * np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    T = tk.Tomogram(torch.as_tensor(data), (a, a, a))
    b = 16
    tpl = torch.as_tensor(_rod((b, b, b), a, (0, 0, 0), (0, 0, 1),
                               tomo=tk.Tomogram(torch.zeros(b, b, b), (a, a, a))))
    mask = tk.soft_ball(b, 7.0, 2.0)
    rots = tk.rotation_grid(20.0, "C6")
    surf = tk.surface_field(T, np.zeros((1, 3)), np.array([150.0]), 60.0, 180.0, 25.0, 0)
    assert int((surf.owner >= 0).sum()) > 0 and float(surf.normals.float().norm(dim=0).max()) < 1.01
    vox = lambda X: tuple(int(round(c)) for c in T.to_voxel(np.asarray(X, float)[None])[0])
    s0, _, _ = tk.match(T, tpl[None], mask, rots, None)
    s1, arg1, items = tk.match(T, tpl[None], mask, rots, None, surface=surf)
    A, B, C = vox((250, 0, 0)), vox((0, 250, 0)), vox((0, 0, 0))
    assert abs(float(s0[A]) - float(s0[B])) < 0.1 and float(s0[C]) > 0.5      # without: all three fit
    assert float(s1[C]) == -1.0                                                 # inside the vesicle: not searched
    assert float(s1[A]) > 0.5 and float(s1[A]) > float(s1[B]) + 0.2            # flat rod: only upright poses allowed
    z_axis = rots[items[int(arg1[A])][1]][:, 2]
    assert abs(z_axis[0]) > np.cos(np.radians(25)) - 1e-6                        # A's pose: axis along its normal (x)
    zn = tk.normalise_by_owner(s1, surf.owner)
    assert float(zn[A]) > 3 and float(zn[C]) == -1.0


def test_picks_star_columns_are_decided_over_all_series(tmp_path):
    """Picks with objects and half sets in one tilt series and without in another: the object column is written for
    every row (-1: on no object) and the half-set column only when every pick has one - not per series, which left
    the text "nan" in integer labels of the other series' rows (read back as sphere -2147483648). A star written that
    way still reads: no object, no half set."""
    import warnings
    from types import SimpleNamespace
    rng = np.random.default_rng(0)
    src = SimpleNamespace(series=[dict(name="TS_a"), dict(name="TS_b")])
    Xa, Xb = rng.uniform(-500, 500, (6, 3)), rng.uniform(-500, 500, (4, 3))
    tabs = {0: tk.picks_table("TS_a", Xa, np.ones(6), sphere=np.array([0, 0, 1, 1, 2, 2]),
                              subset=np.array([1, 1, 2, 2, 1, 1])),
            1: tk.picks_table("TS_b", Xb, np.ones(4))}
    df = tk.relion_particle_rows(src, tabs)
    assert not df.isna().any().any(), df.columns[df.isna().any()].tolist()
    assert list(df["rlnTomoManifoldIndex"]) == [0, 0, 1, 1, 2, 2, -1, -1, -1, -1]
    assert "rlnRandomSubset" not in df                       # (RELION has no value for "no half set")
    both = {0: tabs[0], 1: tk.picks_table("TS_b", Xb, np.ones(4), sphere=np.zeros(4, int), subset=np.array([1, 2, 1, 2]))}
    d2 = tk.relion_particle_rows(src, both)
    assert list(d2["rlnRandomSubset"]) == [1, 1, 2, 2, 1, 1, 1, 2, 1, 2] and d2["rlnRandomSubset"].dtype.kind == "i"
    d3 = tk.relion_particle_rows(src, both, filaments=True)
    assert list(d3["rlnHelicalTubeID"]) == [1, 1, 2, 2, 3, 3, 1, 1, 1, 1] and "rlnTomoManifoldIndex" not in d3
    write_star(str(tmp_path / "p.star"), {"particles": df})
    assert "nan" not in open(tmp_path / "p.star", encoding="utf-8").read()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pk = tk.read_relion_particles(str(tmp_path / "p.star"), src)
        assert list(pk[0]["sphere"]) == [0, 0, 1, 1, 2, 2] and (pk[1]["sphere"] == -1).all()
        assert np.allclose(np.c_[pk[1]["x_a"], pk[1]["y_a"], pk[1]["z_a"]], Xb, atol=1e-3)
        # a star of the old writer: "nan" in the rows of the series without objects / half sets
        old = df.astype({"rlnTomoManifoldIndex": float})
        old.loc[old["rlnTomoName"] == "TS_b", "rlnTomoManifoldIndex"] = np.nan
        old["rlnRandomSubset"] = [1, 1, 2, 2, 1, 1] + [np.nan] * 4
        write_star(str(tmp_path / "old.star"), {"particles": old})
        pk = tk.read_relion_particles(str(tmp_path / "old.star"), src)
        assert (pk[1]["sphere"] == -1).all() and (pk[1]["subset"] == 0).all()
        assert list(pk[0]["subset"]) == [1, 1, 2, 2, 1, 1]


def _frame_series(z0, shifts=None, source="", alignment=True, seed=1):
    """One aligned tilt series (41 tilts, random x tilt / axis / shifts) whose tomogram record has z offset z0."""
    from celeris import tomo_io as tio
    rng = np.random.default_rng(seed)
    n = 41
    tilt = np.arange(n) * 3.0 - 60
    c = dict(ts=np.zeros(n, np.int32), tilt_uid=np.arange(n), z_value=np.arange(n), order=np.arange(n), tilt_deg=tilt,
             axis_deg=np.full(n, 85.0), pre_exposure=np.arange(n) * 3.0, dose=np.full(n, 3.0), frames=np.ones(n, int),
             defocus_nominal_um=np.full(n, -3.0), enabled=np.ones(n, bool), x_tilt=rng.normal(0, 0.3, n), y_tilt=tilt,
             z_rot=85 + rng.normal(0, 0.2, n), x_shift_a=rng.normal(0, 30, n), y_shift_a=rng.normal(0, 30, n))
    if shifts is not None:
        c["x_shift_a"], c["y_shift_a"] = shifts[:, 0], shifts[:, 1]
    ser = dict(name="TS_a", apix=1.35, mic_apix=1.35, kv=300.0, cs_mm=2.7, amp_contrast=0.07, hand=-1, ctf=False,
               aligned=True, files={}, source=source)
    if alignment:
        ser["alignment"] = dict(method="gold")
    if z0 is not None:
        ser["tomogram"] = dict(z_offset_a=z0, binning=4.0, size_px=[4000, 4000, 1200], path="")
    return tio.TiltSeriesSet([ser], {k: np.array(v) for k, v in c.items()})


def test_relion_picks_name_only_tomograms_of_the_table(tmp_path):
    """Picks in two aligned series, the tomogram's size known for one: the tomograms table holds that one (a loop has
    no empty size), and the particles of the other were still written - naming a tomogram the table lacks. They are
    left out, the file says so; with a size for neither, every particle and every series is written."""
    from types import SimpleNamespace
    from celeris import tomo_io as tio
    from celeris.star import read_star
    P = SimpleNamespace(abs=lambda p: p)
    a, b = _frame_series(250.0), _frame_series(None, seed=2)
    b.series[0]["name"] = "TS_b"
    tilts = {k: np.concatenate([a.tilts[k], np.where(k == "ts", 1, 0) + b.tilts[k] if k == "ts" else b.tilts[k]])
             for k in a.tilts}
    rng = np.random.default_rng(3)
    X = rng.uniform(-500, 500, (12, 3))
    tab = {0: tk.picks_table("TS_a", X, np.ones(12)), 1: tk.picks_table("TS_b", X[:7], np.ones(7))}
    for known, n, names in ((True, 12, {"TS_a"}), (False, 19, {"TS_a", "TS_b"})):
        ser = [dict(a.series[0]), dict(b.series[0])]
        if not known:
            ser[0].pop("tomogram")
        src = tio.TiltSeriesSet(ser, tilts)
        d = str(tmp_path / f"r{int(known)}")
        tk.write_relion_picks(P, d, src, tab)
        part = read_star(os.path.join(d, "particles.star"))["particles"]
        glob = read_star(os.path.join(d, "tomograms.star"))["global"]
        assert len(part) == n and set(part["rlnTomoName"]) == names
        assert set(part["rlnTomoName"]) <= set(glob["rlnTomoName"])
        text = open(os.path.join(d, "particles.star"), encoding="utf-8").read()
        assert ("not in this file: the particles of TS_b" in text) == known


def test_particles_left_out_of_the_relion_export_are_in_the_log_and_the_summary(tmp_path):
    """The particles a RELION export leaves out (their tomogram's size is not known: relion_placed) are named in the
    job's log and its summary's warnings - how many of which series and what to do -, not only in a comment of the
    star file; every writer of picks hands the warning to its job (save_picks returns it, each caller passes it to
    relion_warn)."""
    import ast
    import inspect
    from types import SimpleNamespace
    from celeris import tomo_io as tio
    P = SimpleNamespace(abs=lambda p: p)
    a, b = _frame_series(250.0), _frame_series(None, seed=2)
    b.series[0]["name"] = "TS_b"
    tilts = {k: np.concatenate([a.tilts[k], np.where(k == "ts", 1, 0) + b.tilts[k] if k == "ts" else b.tilts[k]])
             for k in a.tilts}
    X = np.random.default_rng(3).uniform(-500, 500, (12, 3))
    tab = {0: tk.picks_table("TS_a", X, np.ones(12)), 1: tk.picks_table("TS_b", X[:7], np.ones(7))}
    tab[1]["keep"] = np.r_[np.ones(5, bool), np.zeros(2, bool)]          # (every row is written, so every row counts)
    src = tio.TiltSeriesSet([dict(a.series[0]), dict(b.series[0])], tilts)
    notes = []
    tk.write_relion_picks(P, str(tmp_path / "r"), src, tab, notes=notes)
    assert len(notes) == 1 and notes[0].startswith("7 particles of 1 tilt series (TS_b 7) left out of the RELION")
    assert "size of their tomograms is not known" in notes[0] and "Reconstruct a tomogram" in notes[0]
    logged, summ, job = [], dict(warnings=["earlier"]), SimpleNamespace(name="012_TomoPick")
    tk.relion_warn(job, notes, summ, logged.append)
    tk.relion_warn(job, notes, summ)                                     # (once in the summary)
    assert logged == [f"[012_TomoPick] warning: {notes[0]}"] and summ["warnings"] == ["earlier", notes[0]]
    tk.relion_warn(job, [], summ)                                        # (a rethreshold that leaves none out)
    assert summ["warnings"] == ["earlier"]
    ser = [dict(a.series[0]), dict(b.series[0])]
    ser[0].pop("tomogram")                                               # (no size known: nothing left out)
    none = []
    tk.write_relion_picks(P, str(tmp_path / "n"), tio.TiltSeriesSet(ser, tilts), tab, notes=none)
    assert none == []
    # the size known only for a series with no particles: leaving every particle out wrote a particles.star of no
    # particles (no coordinate columns); every particle is written, the tomograms table holds every series
    from celeris.star import read_star
    only_b = {0: tk.picks_table("TS_a", np.zeros((0, 3)), np.zeros(0)), 1: tab[1]}
    none = []
    tk.write_relion_picks(P, str(tmp_path / "b"), src, only_b, notes=none)
    part = read_star(os.path.join(tmp_path, "b", "particles.star"))["particles"]
    glob = read_star(os.path.join(tmp_path, "b", "tomograms.star"))["global"]
    assert none == [] and len(part) == 7 and "rlnCenteredCoordinateXAngst" in part
    assert set(glob["rlnTomoName"]) == {"TS_a", "TS_b"}
    # every caller of save_picks takes its warnings and hands them to relion_warn in the same function
    from celeris import tomo_filnet, tomo_pick, tomohandpick
    for mod in (tomo_pick, tomo_filnet, tomohandpick):
        for fn in ast.walk(ast.parse(inspect.getsource(mod))):
            if not isinstance(fn, ast.FunctionDef) or fn.name == "save_picks":
                continue
            calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "save_picks"]
            if not calls:
                continue
            assigned = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                        and getattr(n.value.func, "id", "") == "save_picks"]
            warned = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "relion_warn"]
            assert len(assigned) == len(calls) and warned, (mod.__name__, fn.name)
    ext = [c for c in ast.walk(ast.parse(inspect.getsource(te))) if isinstance(c, ast.Call)
           and getattr(c.func, "id", "") == "write_relion_particles"]
    assert ext and all("notes" in [k.arg for k in c.keywords] for c in ext)   # (TomoExtract's run and its export)


def test_relion_picks_round_trip_whatever_the_reading_z_offset(tmp_path):
    """A picks star is X - (0, 0, z0) with z0 the tomogram's z offset when it was exported. The reader added the z
    offset of the series record it was read WITH: read after the tomogram was reconstructed again at another offset
    (or by a job whose series has no tomogram record) the picks were off by the difference, inside one project; and
    a foreign RELION star on an imported alignment got our tomogram's offset added. Now the offset is the star's own:
    solved from the tilt shifts of the tomograms star written with the particles, else from the particles.star's
    frame mark, and 0 for a series holding an imported alignment as it is."""
    import shutil
    from types import SimpleNamespace
    from celeris import tomo_io as tio
    P = SimpleNamespace(abs=lambda p: p)
    rng = np.random.default_rng(1)
    X = rng.uniform(-800, 800, (30, 3))
    tab = {0: tk.picks_table("TS_a", X, np.ones(30))}
    own = str(tmp_path / "own")
    tk.write_relion_picks(P, own, _frame_series(250.0), tab)

    def err(path, ts, **kw):
        info = {}
        pk = tk.read_relion_particles(path, ts, info=info, **kw)[0]
        return float(np.abs(np.c_[pk["x_a"], pk["y_a"], pk["z_a"]] - X).max()), info["frame"]["TS_a"]

    # 1. the tomograms star written with the particles: exact for any z offset of the reading record
    for z_now in (250.0, 100.0, None):
        for f in ("particles.star", "optimisation_set.star"):
            e, how = err(os.path.join(own, f), _frame_series(z_now))
            assert e < 1e-3 and how == "tomograms star", (z_now, f, e, how)
    # 2. the particles.star alone (copied elsewhere): its frame mark names the offset and the alignment
    bare = str(tmp_path / "bare")
    os.makedirs(bare)
    shutil.copy(os.path.join(own, "particles.star"), bare)
    assert tk.frame_marks(os.path.join(bare, "particles.star"))["TS_a"]["z0"] == 250.0
    for z_now in (250.0, 100.0, None):
        e, how = err(os.path.join(bare, "particles.star"), _frame_series(z_now))
        assert e < 1e-3 and how == "frame mark", (z_now, e, how)
    # ... a second project imported from the exported tomograms star holds the star's frame: X - (0, 0, 250) there
    _, cols = tio.read_relion_tilt_series(os.path.join(own, "tomograms.star"))[0]
    star_frame = np.c_[cols["x_shift_a"], cols["y_shift_a"]]
    second = _frame_series(300.0, shifts=star_frame, source=os.path.join(own, "tomograms.star"), alignment=False)
    for path in (os.path.join(own, "optimisation_set.star"), os.path.join(bare, "particles.star")):
        pk = tk.read_relion_particles(path, second)[0]
        assert np.abs(np.c_[pk["x_a"], pk["y_a"], pk["z_a"]] - (X - [0, 0, 250.0])).max() < 1e-3, path
    # 3. a foreign star (no mark, no tomograms star beside it) on an alignment imported as it is: nothing is added,
    #    whatever z offset our tomogram has; on our own alignment the record's z offset as before
    foreign = str(tmp_path / "foreign")
    os.makedirs(foreign)
    write_star(os.path.join(foreign, "p.star"), {"particles": tk.relion_particle_rows(_frame_series(0.0), tab)})
    imported = _frame_series(300.0, source="/elsewhere/tomograms.star", alignment=False)
    e, how = err(os.path.join(foreign, "p.star"), imported)
    assert e < 1e-3 and how == "imported alignment", (e, how)
    pk = tk.read_relion_particles(os.path.join(foreign, "p.star"), _frame_series(300.0))[0]
    assert np.allclose(pk["z_a"], X[:, 2] + 300.0, atol=1e-3)
    # another alignment's star beside the particles (the series aligned again since): through the images - each pick
    # projected with the star's alignment, triangulated with ours (star_frame_map)
    from celeris.tomo_quality import triangulate
    said = []
    _, cols = tio.read_relion_tilt_series(os.path.join(own, "tomograms.star"))[0]
    star_sh = np.c_[cols["x_shift_a"], cols["y_shift_a"]]
    again = _frame_series(250.0, shifts=star_sh + rng.normal(0, 3.0, star_sh.shape))   # (the same tilts, shifts 3 Å
    again.tilts["z_rot"] = again.tilts["z_rot"] + 0.2                                  # rms apart, axis 0.2 deg)
    info = {}
    pk = tk.read_relion_particles(os.path.join(own, "particles.star"), again, log=said.append, info=info)[0]
    assert said and "triangulated" in said[0] and "triangulated" in info["frame"]["TS_a"]
    A2 = tio.tilt_matrices(cols["x_tilt"], cols["y_tilt"], cols["z_rot"])
    u = np.einsum("tij,nj->tni", A2[:, :2], X - [0, 0, 250.0]) + star_sh[:, None]
    _, A, sh = again.geometry(0)
    assert np.allclose(np.c_[pk["x_a"], pk["y_a"], pk["z_a"]], triangulate(A, sh, u), atol=1e-3)
    # an alignment no frame change explains (shifts 300 Å apart, tilt by tilt): refused, not read some other way
    far = _frame_series(250.0, shifts=star_sh + rng.normal(0, 300.0, star_sh.shape))
    with pytest.raises(tk.FrameRefused):
        tk.read_relion_particles(os.path.join(own, "particles.star"), far)
    # the solve itself: an offset with x and y components, some of our tilts disabled since the export
    d_true = np.array([12.0, -7.0, 180.0])
    ours = _frame_series(0.0)
    r, A, sh = ours.geometry(0)
    cols2 = dict(x_tilt=ours.tilts["x_tilt"], y_tilt=ours.tilts["y_tilt"], z_rot=ours.tilts["z_rot"],
                 x_shift_a=sh[:, 0] + A[:, 0] @ d_true, y_shift_a=sh[:, 1] + A[:, 1] @ d_true)
    ours.tilts["enabled"][[3, 17]] = False
    assert np.allclose(tk.solved_frame_offset(cols2, ours, 0), d_true, atol=1e-6)
    cols2["x_shift_a"] = cols2["x_shift_a"] + rng.normal(0, 3.0, 41)          # another alignment: not one offset
    assert tk.solved_frame_offset(cols2, ours, 0) is None


def test_relion_picks_on_a_series_aligned_again():
    """RELION's picks (its tomograms star beside them) on a series Celeris aligned again: the two alignments differ
    by a 3D gauge move (the HIV tutorial: -535 .. +120 Å in z per series) and a turn about the tilt axis. The picks
    land where the star's tomogram showed them: X_ours = R X_star + d, R and d the frame change between the two."""
    import tempfile
    from types import SimpleNamespace
    from celeris import tomo_io as tio
    rng = np.random.default_rng(3)
    X = rng.uniform(-900, 900, (25, 3))
    star_ser = _frame_series(0.0)
    star_ser.tilts["x_tilt"][:] = 0.0                       # (a turn about y is then a change of the tilt angles)
    with tempfile.TemporaryDirectory() as d:
        tk.write_relion_picks(SimpleNamespace(abs=lambda p: p), d, star_ser, {0: tk.picks_table("TS_a", X, np.ones(25))})
        _, As, ss = star_ser.geometry(0)
        eps, dz = 0.4, np.array([20.0, -15.0, -535.0])
        ours = _frame_series(0.0)
        ours.tilts["x_tilt"][:] = 0.0
        ours.tilts["y_tilt"] = star_ser.tilts["y_tilt"] - eps
        ours.tilts["z_rot"] = star_ser.tilts["z_rot"]
        _, Ao, _ = ours.geometry(0)
        so = ss - Ao[:, :2] @ dz
        ours.tilts["x_shift_a"], ours.tilts["y_shift_a"] = so[:, 0], so[:, 1]
        R = np.linalg.solve(Ao[0], As[0])                    # A_ours R = A_star for every tilt
        assert np.allclose(np.einsum("tij,jk->tik", Ao, R), As, atol=1e-9)
        info = {}
        pk = tk.read_relion_particles(os.path.join(d, "particles.star"), ours, info=info)[0]
        got = np.c_[pk["x_a"], pk["y_a"], pk["z_a"]]
        assert np.abs(got - (X @ R.T + dz)).max() < 1e-3
        assert np.abs(got - X).max() > 400                   # (taken as they are, the old reading, they were not)
        assert np.allclose(info["frame_rotation"][0], R, atol=1e-6)     # (trajectories turn with it)
        # the other hand (every axis turned 180 deg, the same tilts): images agree for -X, no frame change maps it
        _, cols = tio.read_relion_tilt_series(os.path.join(d, "tomograms.star"))[0]
        flip = _frame_series(0.0)
        flip.tilts["x_tilt"][:] = 0.0
        flip.tilts["y_tilt"] = star_ser.tilts["y_tilt"]
        flip.tilts["z_rot"] = star_ser.tilts["z_rot"] + 180.0
        flip.tilts["x_shift_a"], flip.tilts["y_shift_a"] = cols["x_shift_a"], cols["y_shift_a"]
        with pytest.raises(tk.FrameRefused):
            tk.star_frame_map(cols, flip, 0)


def test_a_pose_jobs_relion_export_counts_particles_the_extraction_left_out(tmp_path, monkeypatch):
    """A refinement's relion/particles.star holds the rows of the extraction's star: particles this job used that the
    extraction's RELION export left out (their tomogram size not known) were dropped with left_out 0. They are
    counted (not_in_export) and named in a warning in the log (and the refinement's summary warnings)."""
    import pandas as pd
    from types import SimpleNamespace
    from celeris import tomo_refine_out as tro
    from celeris import tomo_trajectory as tt
    from celeris.star import write_star
    src = tmp_path / "ex" / "relion"
    src.mkdir(parents=True)
    write_star(str(src / "tomograms.star"), {"global": pd.DataFrame(dict(rlnTomoName=["TS_a"]))})
    df = pd.DataFrame(dict(rlnTomoName=["TS_a"] * 2, rlnTomoParticleName=["TS_a/1", "TS_a/2"]))
    monkeypatch.setattr(tt, "write_refinement", lambda *a, **k: None)
    job = SimpleNamespace(path=str(tmp_path / "ref"), name="020_TomoRefine3D")
    prj = SimpleNamespace(rel=lambda p: p)
    logged = []
    out = tro._finish_relion(prj, job, str(src), {"particles": df}, df, [1, 2], [0, 0], None, 0, False,
                             logged.append, 3)
    assert out["particles"] == 2 and out["left_out"] == 0 and out["not_in_export"] == 3
    assert "3 particles of this job are not in relion/particles.star" in out["warning"]
    assert logged == [f"[020_TomoRefine3D] warning: {out['warning']}"]
    assert "warning" not in tro._finish_relion(prj, job, str(src), {"particles": df}, df, [1, 2], [0, 0], None, 0,
                                               False, logged.append)
