# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilts removed by the user (a broken tilt): the dashboard's checks suggest it, its removal job is a new alignment
without it, and every later stage goes without it - the alignment's input, the tomogram's back-projection (and its
weighting, which follows the tilts given), the extraction's visible frames and the RELION files. Simulated tilt
movies (.mdoc -> TomoImport -> TomoMotionCtf -> TomoAlign -> TomoReconstruct -> TomoPick -> TomoExtract)."""
import os

import mrcfile
import numpy as np
import pytest

from celeris import tomo_align, tomo_reconstruct, tomojobs
from celeris import tomo_extract as te
from celeris import tomoview as tv
from celeris.project import Project
from celeris.star import read_star
from celeris.tomo_io import TiltSeriesSet

from test_tomo_pick_extract import write_particles_star
from test_tomo_reconstruct import write_mdoc
from tomo_sim import phantom, tilt_series

APIX = 10.0
TILTS = np.arange(-60, 61, 3.0)
BROKEN_DEG = -9.0


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tomo_exclude")
    vol, _ = phantom((50, 200, 200), n_beads=20, n_blobs=150, seed=0)
    order = np.argsort(np.abs(TILTS), kind="stable")
    tilts = TILTS[order]
    sh = np.random.default_rng(3).normal(0, 40, (len(tilts), 2))
    sh[0] = 0
    ims, _ = tilt_series(vol, APIX, tilts, 85.6, sh, (240, 240), noise=0.6)
    bad = int(np.flatnonzero(tilts == BROKEN_DEG)[0])
    ims[bad][:, :170] = float(ims[bad].mean())                 # the frame mostly blank: image in a strip only
    fdir = tmp / "frames"
    fdir.mkdir()
    names = []
    for i, (a, im) in enumerate(zip(tilts, ims)):
        f = fdir / f"TS_sim_{i:03d}_{a:.1f}.mrc"
        with mrcfile.new(str(f)) as m:
            m.set_data(im[None].astype(np.float32))
            m.voxel_size = APIX
        names.append(str(f))
    write_mdoc(str(tmp / "TS_sim.mdoc"), names, tilts)
    P = Project(str(tmp / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(tmp / "TS_sim.mdoc"), apix=APIX))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", measure_gradient=False))
    reg["TomoMotionCtf"].run(P, j2)
    return P, reg, j1, j2, bad, tmp


def test_broken_tilt_suggested_and_removal_target(chain):
    P, reg, j1, j2, bad, _ = chain
    c = tv.tilt_checks(P, j2, 0)
    assert c["checked"] == len(TILTS)
    flagged = [k for k, v in enumerate(c["suggest"]) if v]
    assert flagged == [bad], (flagged, [c["suggest"][k] for k in flagged])
    assert any("flat" in x for x in c["suggest"][bad])
    # cached beside the previews: a second call reads the numbers back
    assert any(f.endswith(".stats.json") for _, _, fs in os.walk(os.path.join(P.root, "data")) for f in fs)
    assert tv.tilt_checks(P, j2, 0)["suggest"] == c["suggest"]
    # not aligned yet: the removal is the first alignment of these images, with nothing left out so far
    t = tv.removal_target(P, j2)
    assert t["type"] == "TomoAlign" and t["params"] == dict(tilts=j2.id) and t["exclude"] == [] and t["job"] is None
    d = tv.tilts(P, j2, 0)
    assert all(d["removable"]) and not any(d["left_out"])


def test_removed_tilt_absent_downstream(chain, monkeypatch):
    P, reg, j1, j2, bad, tmp = chain
    key = f"TS_sim:{bad}"                                      # (the mdoc's ZValue = acquisition index here)
    seen = {}
    orig_align = tomo_align.align_tilt_series

    def spy_align(images, apix_img, tilt_deg, psi0, s=None, **kw):
        seen["align"] = np.array(tilt_deg, float)
        return orig_align(images, apix_img, tilt_deg, psi0, s, **kw)
    monkeypatch.setattr(tomo_align, "align_tilt_series", spy_align)
    orig_rec = tomo_reconstruct.reconstruct

    def spy_rec(images, apix_img, A, shifts, *a, **kw):
        seen["rec_n"] = len(images)
        seen["rec_tilt"] = np.degrees(np.arctan2(-A[:, 2, 0], A[:, 2, 2]))        # (row z of Rz Ry: -sin, 0, cos)
        return orig_rec(images, apix_img, A, shifts, *a, **kw)
    monkeypatch.setattr(tomo_reconstruct, "reconstruct", spy_rec)

    # the page's Remove: the removal target's form with the marked tilt as `exclude`
    t = tv.removal_target(P, j2)
    j3 = tomojobs.new_job(P, "TomoAlign", {"tilts": t["params"]["tilts"]}, dict(apix=APIX, fiducial_nm=10.0,
                                                                               exclude=[key]))
    s3 = reg["TomoAlign"].run(P, j3)
    assert s3["tilts"] == len(TILTS) - 1 and len(seen["align"]) == len(TILTS) - 1
    assert BROKEN_DEG not in seen["align"]
    ts3 = TiltSeriesSet.load(P, j3)
    assert not ts3.tilts["enabled"][bad] and np.isnan(ts3.tilts["x_shift_a"][bad])
    assert ts3.geometry(0)[0].tolist() == [r for r in ts3.rows(0) if r != bad]
    rel = read_star(os.path.join(P.job(j3.id).path, "relion", "tilt_series", "TS_sim.star"))["TS_sim"]
    assert len(rel) == len(TILTS) - 1 and BROKEN_DEG not in rel["rlnTomoNominalStageTiltAngle"].to_numpy()
    # the page of the alignment: the tilt shown as removed there, and removable (it can come back)
    d = tv.tilts(P, j3, 0)
    assert d["left_out"][bad] == f"removed in {P.job(j3.id).name}" and d["removable"][bad]
    assert sum(1 for x in d["left_out"] if x) == 1
    t3 = tv.removal_target(P, j3)
    assert t3["type"] == "TomoAlign" and t3["params"]["tilts"] == j2.id and t3["exclude"] == [key]
    assert t3["job"] == P.job(j3.id).name and "exclude" not in t3["params"]
    # the tomogram: back-projected from (and weighted for) the other tilts only
    j4 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j3.id), dict(apix=APIX, thickness_a=600.0, halves=False))
    reg["TomoReconstruct"].run(P, j4)
    assert seen["rec_n"] == len(TILTS) - 1
    assert np.min(np.abs(seen["rec_tilt"] - BROKEN_DEG)) > 1.0
    o4 = tv.overview(P, j4)
    assert o4["series"][0]["enabled"] == len(TILTS) - 1 and o4["removal"]["exclude"] == [key]
    assert tv.tilts(P, j4, 0)["left_out"][bad] == f"removed in {P.job(j3.id).name}"
    # particles: picks at a few places, extracted - no image of the removed tilt, RELION's visible frames without it
    X = np.array([[-300.0, -200.0, 0.0], [250.0, 100.0, 50.0], [0.0, 300.0, -40.0], [100.0, -350.0, 20.0]])
    write_particles_star(str(tmp / "particles.star"), "TS_sim", X)
    j5 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j4.id), dict(mode="star", star=str(tmp / "particles.star")))
    reg["TomoPick"].run(P, j5)
    j6 = tomojobs.new_job(P, "TomoExtract", dict(picks=j5.id), dict(bin=1.0, box=24, crop=0, max_dose=1000.0,
                                                                    premultiply_ctf=False, circle_crop=False))
    s6 = reg["TomoExtract"].run(P, j6)
    assert s6["particles"] == len(X)
    tp = te.TomoParticles.load(P, j6)
    bad_uid = int(TiltSeriesSet.load(P, j1).tilts["tilt_uid"][bad])
    assert bad_uid not in set(np.asarray(tp.tilts["tilt_uid"], np.int64).tolist())
    assert int(tp.particles["n_frames"].max()) <= len(TILTS) - 1
    part = read_star(os.path.join(P.job(j6.id).path, "relion", "particles.star"))["particles"]
    tstar = read_star(os.path.join(P.job(j6.id).path, "relion", "tomograms.star"))["global"]
    rows = read_star(tstar["rlnTomoTiltSeriesStarFile"].iloc[0])["TS_sim"]
    assert len(rows) == len(TILTS) - 1 and BROKEN_DEG not in rows["rlnTomoNominalStageTiltAngle"].to_numpy()
    for v in part["rlnTomoVisibleFrames"]:
        assert len(v.strip("[]").split(",")) == len(TILTS) - 1
    # the particle view says which tilt is not there and why
    ex = tv.extract_tilts(P, j6, 0)
    assert [t["tilt_deg"] for t in ex["left_out"]] == [BROKEN_DEG] and "removed in" in ex["left_out"][0]["why"]
    assert BROKEN_DEG not in [t["tilt_deg"] for t in ex["tilts"]]
