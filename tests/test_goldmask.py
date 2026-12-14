# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Gold-bead erasing (celeris/goldmask.py): beads in simulated tilt series are found as 3D points and erased - the disks
filled with noise of their surroundings, every other pixel unchanged; a series without beads keeps every pixel;
TomoReconstruct's erase_gold writes the marks and back-projects erased tilts, the tilt-series page shows them,
TomoExtract erases the same disks only when asked, and jobs made before the settings erase nothing."""
import os

import mrcfile
import numpy as np
import torch

from celeris import goldmask as gm
from celeris import tomojobs
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet

from tomo_sim import phantom, tilt_series

APIX = 10.0
TILTS = np.arange(-60, 61, 3.0)
CPU = torch.device("cpu")


def _smooth_noise(shape, sigma, rng):
    from scipy.ndimage import gaussian_filter
    x = gaussian_filter(rng.normal(0, 1, shape), sigma)
    return (x / x.std()).astype(np.float32)


def test_erase_fills_disks_with_the_surroundings():
    rng = np.random.default_rng(0)
    apix, n = 5.0, 256
    img = 10.0 + 2.0 * _smooth_noise((n, n), 1.5, rng)
    img += np.linspace(-1, 1, n)[None, :].astype(np.float32)                 # a slope across the image
    yy, xx = np.mgrid[0:n, 0:n]
    xy_a = np.array([[-300.0, -250.0], [0.0, 0.0], [90.0, 10.0], [250.0, 300.0], [-500.0, 400.0]])   # two touching
    beads = img.copy()
    for x, y in xy_a:
        d = np.hypot(xx - (x / apix + n // 2), yy - (y / apix + n // 2)) * apix
        beads -= 12.0 * np.clip((45.0 - d) / 5.0 + 0.5, 0, 1) - 2.0 * np.exp(-((d - 55.0) / 6.0) ** 2)   # core + fringe
    r_a = np.full(len(xy_a), 70.0)
    out = gm.erase(beads, xy_a, r_a, apix, seed=3)
    assert isinstance(out, np.ndarray) and out.dtype == beads.dtype
    inside = np.zeros((n, n), bool)
    for (x, y), r in zip(xy_a, r_a):
        inside |= np.hypot(xx - (x / apix + n // 2), yy - (y / apix + n // 2)) <= r / apix
    assert np.array_equal(out[~inside], beads[~inside])                     # nothing else touched
    for (x, y), r in zip(xy_a, r_a):
        d = np.hypot(xx - (x / apix + n // 2), yy - (y / apix + n // 2)) * apix
        disk, ring = d <= r, (d > r) & (d <= 2 * r) & ~inside
        sd = img[ring].std()
        assert abs(out[disk].mean() - img[disk].mean()) < 0.5 * sd           # the bead gone: the local level
        assert 0.6 < out[disk].std() / img[disk].std() < 1.5                 # noise of the surroundings' size
    assert np.array_equal(gm.erase(beads, xy_a, r_a, apix, seed=3), out)   # the same seed: the same pixels
    assert not np.array_equal(gm.erase(beads, xy_a, r_a, apix, seed=4)[inside], out[inside])
    assert gm.erase(beads, np.zeros((0, 2)), np.zeros(0), apix) is beads   # no marks: the image itself
    t = gm.erase(torch.as_tensor(beads).half(), xy_a, r_a, apix, seed=3)   # tensors in, the same dtype out
    assert torch.is_tensor(t) and t.dtype == torch.float16


def _series(n_beads, seed=4, noise=0.5):
    vol, beads = phantom((40, 160, 160), n_beads=n_beads, n_blobs=120, bead_r=5.0, seed=seed)
    sh = np.random.default_rng(seed).normal(0, 20, (len(TILTS), 2))
    ims, A = tilt_series(vol, APIX, TILTS, 85.0, sh, (200, 200), noise=noise, seed=seed)
    ims = ims + 500.0                     # counts: a bead takes ~20 % of the beam, the blobs (protein) a few percent
    X = (np.asarray(beads).reshape(-1, 3) - np.array([80, 80, 20])) * APIX     # Å from the volume's centre
    return ims, A, sh, X


def test_detect_series_finds_beads_in_3d_and_nothing_without():
    ims, A, sh, X = _series(14)
    det = gm.detect_series(list(ims), APIX, A, sh, TILTS, ims.shape[1:], diameter_a=100.0, depth_a=800.0, device=CPU)
    assert len(det["beads"]) >= 12
    d3 = np.linalg.norm(X[:, None] - det["beads"][None], axis=-1).min(1)
    assert np.mean(d3 < 30) >= 0.85, d3                                     # beads found where they are
    mk = det["marks"]
    half = np.array([100, 100]) * APIX
    uv = np.einsum("tij,mj->tmi", A[:, :2], X) + sh[:, None]
    ins = (np.abs(uv) < half - 100).all(-1)
    hit = np.zeros(ins.shape, bool)
    for t in range(len(TILTS)):
        q = np.c_[mk["x_a"], mk["y_a"]][mk["t"] == t]
        if len(q):
            hit[t] = np.linalg.norm(uv[t][:, None] - q[None], axis=-1).min(1) < 30
    assert hit[ins].mean() >= 0.9, hit[ins].mean()                         # marked in the tilts they project into
    ims0, A0, sh0, _ = _series(0)
    det0 = gm.detect_series(list(ims0), APIX, A0, sh0, TILTS, ims0.shape[1:], 100.0, 800.0, device=CPU)
    assert len(det0["beads"]) == 0 and len(det0["marks"]["t"]) == 0       # dense blobs are no gold


def write_mdoc(path, frames, tilts):
    lines = ["PixelSpacing = 10.0", "", "[T =     Tilt axis angle = 85.0, binning = 1]", ""]
    for z, (a, f) in enumerate(zip(tilts, frames)):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", "ExposureDose = 3.0", f"SubFramePath = {f}",
                  "NumSubFrames = 1", ""]
    open(path, "w", encoding="utf-8").write("\n".join(lines))


def test_tomoreconstruct_erases_gold(tmp_path):
    vol, beads = phantom((50, 200, 200), n_beads=20, n_blobs=150, seed=0)
    order = np.argsort(np.abs(TILTS), kind="stable")
    tilts = TILTS[order]
    sh = np.random.default_rng(3).normal(0, 40, (len(tilts), 2))
    sh[0] = 0
    ims, _ = tilt_series(vol, APIX, tilts, 85.6, sh, (240, 240), noise=0.6)
    ims = ims + 500.0                                       # counts (beads take ~20 % of the beam)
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
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(tmp_path / "TS_sim.mdoc"), apix=APIX))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", measure_gradient=False))
    reg["TomoMotionCtf"].run(P, j2)
    j3 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0))
    reg["TomoAlign"].run(P, j3)
    common = dict(apix=APIX, thickness_a=600.0, halves=False)
    j4 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j3.id), dict(common, erase_gold="on"))
    s4 = reg["TomoReconstruct"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j3.id), dict(common, erase_gold="off"))
    reg["TomoReconstruct"].run(P, j5)
    ser = TiltSeriesSet.load(P, j4).series[0]
    g = ser["gold"]
    assert g["erase"] and g["beads"] >= 15 and g["marks"] > 0 and os.path.exists(P.abs(g["file"]))
    assert s4["gold"]["beads"] >= 15
    marks = gm.series_marks(P, ser)
    assert len(marks) == len(tilts) and all(len(v[0]) for v in marks.values())
    assert "gold" not in TiltSeriesSet.load(P, j5).series[0]
    on = mrcfile.open(P.abs(ser["tomogram"]["path"]), permissive=True).data.astype(np.float32)
    off = mrcfile.open(P.abs(TiltSeriesSet.load(P, j5).series[0]["tomogram"]["path"]),
                       permissive=True).data.astype(np.float32)
    # the beads' voxels: dense (dark images, so negative) without erasing, background with it
    B = np.load(P.abs(g["file"]))["beads"]
    vox = np.round(B / APIX + np.array([on.shape[2] // 2, on.shape[1] // 2, on.shape[0] // 2])).astype(int)
    vox = vox[(vox > 2).all(1) & (vox[:, 0] < on.shape[2] - 2) & (vox[:, 1] < on.shape[1] - 2)
              & (vox[:, 2] < on.shape[0] - 2)]
    assert len(vox) >= 10 and len(B) == g["beads"]
    v_on = np.array([on[z, y, x] for x, y, z in vox])
    v_off = np.array([off[z, y, x] for x, y, z in vox])
    assert np.median(np.abs(v_on)) < 0.3 * np.median(np.abs(v_off)), (np.median(v_on), np.median(v_off))
    # the downstream reader: the same erased pixels as TomoReconstruct's own, raw without a record
    src = TiltSeriesSet.load(P, j4)
    row = src.geometry(0)[0][0]
    a = gm.read_tilt(P, src, 0, "micrograph", row)
    raw = mrcfile.open(src.file(P, 0, "micrograph", row), permissive=True).data
    assert a.shape == raw.shape and not np.array_equal(a, raw)
    assert np.array_equal(gm.read_tilt(P, src, 0, "micrograph", row), a)
    assert np.array_equal(gm.read_tilt(P, TiltSeriesSet.load(P, j5), 0, "micrograph", row), raw)
    # the tilt-series page: the record in the overview, the disks per tilt
    from celeris import tomoview as tv
    og = tv.overview(P, j4)["series"][0]["gold"]
    assert og["erase"] and og["beads"] == g["beads"] and og["marks"] == g["marks"]
    gmk = tv.gold_marks(P, j4, 0)
    assert sum(len(v["xy"]) for v in gmk["tilts"].values()) == g["marks"]
    assert tv.overview(P, j5)["series"][0]["gold"] is None and tv.gold_marks(P, j5, 0)["tilts"] == {}
    # particles cut from the erased tomograms' tilts: erased as they were (auto), raw with off
    blob = dict(mode="blob", diameter_a=100.0, max_candidates=60, threshold_k=0.0, ctf=False)
    j6 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j4.id), blob)
    reg["TomoPick"].run(P, j6)
    ex = dict(bin=1.0, box=32, crop=24, max_dose=0.0, layout="series", premultiply_ctf=False)   # (no CTF here)
    j7 = tomojobs.new_job(P, "TomoExtract", dict(picks=j6.id), dict(ex, erase_gold="auto"))
    s7 = reg["TomoExtract"].run(P, j7)
    j8 = tomojobs.new_job(P, "TomoExtract", dict(picks=j6.id), dict(ex, erase_gold="off"))
    s8 = reg["TomoExtract"].run(P, j8)
    assert s7["gold_disks"] > 0 and "gold_disks" not in s8 and s7["particles"] == s8["particles"]
    a7 = mrcfile.open(os.path.join(P.job(j7.id).data_path, "Stacks", "TS_sim.mrcs"), permissive=True).data
    a8 = mrcfile.open(os.path.join(P.job(j8.id).data_path, "Stacks", "TS_sim.mrcs"), permissive=True).data
    differ = np.abs(a7.astype(np.float32) - a8.astype(np.float32)).reshape(len(a7), -1).max(1) > 0
    assert 0 < differ.mean() < 1                                           # images near beads only
    # jobs made before the settings run as they did: nothing erased
    from celeris.jobspec import settings_of
    from celeris.tomo_extract import TomoExtractSettings
    from celeris.tomo_reconstruct import TomoReconstructSettings
    for j, cls in ((j5, TomoReconstructSettings), (j8, TomoExtractSettings)):
        old = P.job(j.id)
        old.params = {k: v for k, v in old.params.items() if k != "erase_gold"}
        assert settings_of(old, cls).erase_gold == "off"
