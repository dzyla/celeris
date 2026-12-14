# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Synthetic tilt series of the kinds the tomography panel's entries have, each
through TomoImport (.mdoc) -> TomoMotionCtf -> TomoAlign -> TomoReconstruct and scored as the panel scores a tomogram
(scripts/tomo_panel_score.register_volumes against the phantom): a rectangular detector of odd size (199 x 263 px; the
axis at 85.6 deg lies along the images' x in Celeris's RELION geometry, x_image = Rz(ZRot) x_tomogram), frames anti-transposed against the .mdoc (EMPIAR-10988's TIFF movies), a tilt left out
at import, and EER tilt movies with fewer hardware frames than one fraction's grouping and with several fractions."""
import math
import os
import sys

import mrcfile
import numpy as np
import pytest

from celeris import tomojobs
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet

from test_tomo_reconstruct import write_mdoc
from tomo_sim import phantom, tilt_series

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import tomo_panel_score as ps  # noqa: E402

APIX = 10.0
TILTS = np.arange(-60, 61, 3.0)
AXIS = 85.6                                     # the images' true axis; the .mdoc says 85.0 (test_tomo_reconstruct)


def _frames(tmp, vol, shape, transform=None, seed=3):
    order = np.argsort(np.abs(TILTS), kind="stable")             # dose-symmetric from 0 deg
    tilts = TILTS[order]
    sh = np.random.default_rng(seed).normal(0, 30, (len(tilts), 2))
    sh[0] = 0
    ims, _ = tilt_series(vol, APIX, tilts, AXIS, sh, shape, noise=0.5)
    fdir = tmp / "frames"
    fdir.mkdir()
    names = []
    for i, (a, im) in enumerate(zip(tilts, ims)):
        f = fdir / f"TS_sim_{i:03d}_{a:.1f}.mrc"
        with mrcfile.new(str(f)) as m:
            m.set_data(np.ascontiguousarray(transform(im) if transform else im)[None].astype(np.float32))
            m.voxel_size = APIX
        names.append(str(f))
    write_mdoc(str(tmp / "TS_sim.mdoc"), names, tilts)
    return str(tmp / "TS_sim.mdoc"), tilts


def _chain(tmp, mdoc, imp=None, motion=None):
    P = Project(str(tmp / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=mdoc, apix=APIX, **(imp or {})))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id),
                          motion if motion is not None else dict(ctf="none", measure_gradient=False))
    reg["TomoMotionCtf"].run(P, j2)
    j3 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0))
    s3 = reg["TomoAlign"].run(P, j3)
    j4 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j3.id), dict(apix=APIX, thickness_a=600.0, halves=False))
    reg["TomoReconstruct"].run(P, j4)
    info = TiltSeriesSet.load(P, j4).series[0]["tomogram"]
    with mrcfile.open(P.abs(info["path"]), permissive=True) as f:
        rec = np.asarray(f.data, np.float32).copy()
    return P, s3, j4, rec


def _wrap180(a):
    return (a + 90.0) % 180.0 - 90.0


def test_rectangular_odd_detector(tmp_path):
    """199 x 263 images (ny x nx), ZRot 85.6 deg: the tilt axis runs along the images' long side, so the tomogram (its
    axis along y) is 263 along y and 199 across (field "axis"), holds the whole field, and registers onto the phantom
    in its own hand."""
    vol, _ = phantom((50, 260, 200), n_beads=24, n_blobs=200, seed=0)
    mdoc, _ = _frames(tmp_path, vol, (199, 263))
    P, s3, j4, rec = _chain(tmp_path, mdoc)
    assert s3["resid_mean_a"] < 4.0 and abs(_wrap180(s3["series"][0]["psi"] - AXIS)) < 0.5
    assert abs(rec.shape[1] - 263) <= 2 and abs(rec.shape[2] - 199) <= 2, rec.shape
    r = ps.register_volumes(rec, APIX, vol, APIX, voxel_a=40.0)
    assert not r["mirror"] and not r["swap"] and r["cc"] > 0.4, {k: v for k, v in r.items() if k != "map"}


def _gradient_ctf(monkeypatch, axis_deg):
    """TomoMotionCtf's per-tilt CTF fit replaced by one whose defocus plane rises with tan(tilt) along axis_deg (the
    convention of test_tomo_axis' fake_ctf), as the tilted specimen gives real tilt series: the phantom's images carry
    no CTF. Defocus 0.5 um: no zero below the 20 A Nyquist of these 10 A images, so the later jobs' CTF changes nothing."""
    from celeris import tomo_preprocess as tp
    rng = np.random.default_rng(1)
    a = math.radians(axis_deg)

    def fit(img, apix, optics, tilt, axis, s, df_range=None, log=None, **kw):
        out = dict(defocus_u=5000.0, defocus_v=5000.0, defocus_angle=0.0, ctf_fit_res_a=25.0, ctf_score=0.1)
        if abs(tilt) >= 10:
            g = math.tan(math.radians(tilt)) * 0.8
            sx, sy = g * math.cos(a) + rng.normal(0, 0.05), g * math.sin(a) + rng.normal(0, 0.05)
            out.update(slope_x=sx, slope_y=sy, slope_perp=sx * math.cos(math.radians(axis)) +
                       sy * math.sin(math.radians(axis)), slope_perp_se=0.05)
        return out
    monkeypatch.setattr(tp, "fit_tilt", fit)


def test_anti_transposed_frames(tmp_path, monkeypatch):
    """The frames are the .mdoc frame anti-transposed (x, y) -> (ny - 1 - y, nx - 1 - x), as EMPIAR-10988's TIFF
    movies: the images' axis is -90 - 85.6 while the .mdoc says 85. A turn of the axis line by ~90 deg needs the
    defocus gradient's vote (or an image lead >= TURN_LEAD, which this series' 0.2 is not): with the gradient real
    series carry (_gradient_ctf), the alignment finds the images' axis (mod 180) and the tomogram registers onto the
    phantom (in either hand, the anti-transpose itself being a mirror)."""
    vol, _ = phantom((50, 200, 260), n_beads=24, n_blobs=200, seed=1)
    mdoc, _ = _frames(tmp_path, vol, (199, 263), transform=lambda im: im[::-1, ::-1].T)
    _gradient_ctf(monkeypatch, -90.0 - AXIS)
    P, s3, j4, rec = _chain(tmp_path, mdoc, motion=dict(df_consistency_a=0.0))
    psi = s3["series"][0]["psi"]
    assert abs(_wrap180(psi - (-90.0 - AXIS))) < 0.5, psi
    assert s3["resid_mean_a"] < 4.0
    r = ps.register_volumes(rec, APIX, vol, APIX, voxel_a=40.0)
    assert max(r["proper_cc"], r["improper_cc"]) > 0.4, {k: v for k, v in r.items() if k != "map"}


def test_tilt_excluded_at_import(tmp_path):
    """TomoImport exclude "TS_sim:5" (series:ZValue): that tilt is disabled in every later job and the series still
    aligns and reconstructs."""
    vol, _ = phantom((50, 200, 200), n_beads=20, n_blobs=150, seed=2)
    mdoc, tilts = _frames(tmp_path, vol, (240, 240))
    P, s3, j4, rec = _chain(tmp_path, mdoc, imp=dict(exclude=("TS_sim:5",)))
    ts = TiltSeriesSet.load(P, j4)
    en = np.asarray(ts.tilts["enabled"], bool)
    z = np.asarray(ts.tilts["z_value"])
    assert en.sum() == len(tilts) - 1 and not en[z == 5].any()
    assert s3["resid_mean_a"] < 4.0
    r = ps.register_volumes(rec, APIX, vol, APIX, voxel_a=40.0)
    assert not r["mirror"] and r["cc"] > 0.4


@pytest.mark.parametrize("n_hw", [25, 130])
def test_eer_tilt_movies_grouping(tmp_path, n_hw):
    """EER tilt movies (a Falcon detector, 128 x 160 here) of 25 hardware frames (fewer than one fraction of the
    default grouping 40: one fraction of all of them) and of 130 (3 fractions): the tilt image is made from every
    electron (it follows the summed counts), and the job finishes."""
    pytest.importorskip("imagecodecs")
    from test_wpc_eer import write_eer
    rng = np.random.default_rng(0)
    shape = (128, 160)
    tilts = np.array([0.0, 3.0, -3.0, 6.0, -6.0])
    fdir = tmp_path / "frames"
    fdir.mkdir()
    names, sums = [], []
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for i, a in enumerate(tilts):
        rate = 0.02 * (1.0 + 0.8 * np.sin(xx / 9.0 + i) * np.cos(yy / 7.0))       # electrons / pixel / frame
        frames, total = [], np.zeros(shape, int)
        for _ in range(n_hw):
            c = rng.poisson(rate)
            pos = np.repeat(np.flatnonzero(c), c.ravel()[c.ravel() > 0])
            u, k = np.unique(pos, return_counts=True)
            pos = u[k == 1]                                    # (one event per pixel and frame, as the encoder takes)
            frames.append((pos, rng.integers(0, 16, len(pos))))
            total.ravel()[pos] += 1
        f = fdir / f"TS_sim_{i:03d}_{a:.1f}.eer"
        write_eer(str(f), frames, shape)
        names.append(str(f))
        sums.append(total)
    write_mdoc(str(tmp_path / "TS_sim.mdoc"), names, tilts)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(tmp_path / "TS_sim.mdoc"), apix=APIX))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", measure_gradient=False,
                                                                       axis_search=False))
    reg["TomoMotionCtf"].run(P, j2)
    assert P.job(j2.id).status == "finished"
    ts = TiltSeriesSet.load(P, j2)
    files = ts.tilt_files(P, 0, "micrograph")
    z = np.asarray(ts.tilts["z_value"])[ts.rows(0)]
    for k, f in enumerate(files):
        with mrcfile.open(f, permissive=True) as m:
            im = np.asarray(m.data, np.float64).reshape(shape)
        s = sums[int(z[k])].astype(np.float64)
        c = np.corrcoef(im.ravel(), s.ravel())[0, 1]
        assert c > 0.5, (k, c)                               # one pixel's counts: a strongly modulated rate


def test_runner_reuses_finished_stages(tmp_path):
    """scripts/tomo_panel_run.py finds a stage's finished job again (the catalog keeps the label "panel:import" as
    "panel_import"): a second run of the stage makes no new job, and a run in a process of its own of a later chain's
    stages sees the jobs it starts from."""
    import json
    import tomo_panel_run as pr
    vol, _ = phantom((30, 120, 120), n_beads=6, n_blobs=40, seed=4)
    mdoc, _ = _frames(tmp_path, vol, (120, 120))
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps(dict(entries=[{"key": "sim", "series": ["TS_sim"], "import": dict(mdoc=mdoc, apix=APIX)}])), encoding="utf-8")
    r = pr.Run(str(panel), "sim", str(tmp_path / "out"))
    r.run(["import"])
    first = r.jobs["import"].id
    assert r.prj.store.job(first).label in ("panel:import", "panel_import")
    r2 = pr.Run(str(panel), "sim", str(tmp_path / "out"))
    assert r2._done("import") is not None and r2._done("import").id == first
    r2.run(["import"])
    assert len(r2.prj.store.jobs()) == 1 and r2.res["stages"]["import"]["status"] == "finished"
    r3 = pr.Run(str(panel), "sim", str(tmp_path / "out"))     # a run of other stages loads the finished ones
    r3.run([])
    assert r3.jobs["import"].id == first and all(r3._done(st) is None for st in pr.STAGES if st != "import")
