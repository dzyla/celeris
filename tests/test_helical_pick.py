# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Filament mode of the Pick job through a real project (pipeline.py, export.py, jobs.filament_halves): simulated
filament micrographs (filament.simulate_filaments: 22 A / 60 deg helices, 100 A wide, 1.5 um defocus) as a MotionCtf
job's micrographs -> Pick (filament_width_a) -> Extract -> RELION particles.star. The extracted segments recover the
simulated axes (recall / precision vs the truth), carry psi prior / filament id / track length into the particle
table and the RELION helical columns, a re-threshold keeps the filament rules, and gold-standard halves keep each
filament in one half. CPU-capable (CELERIS_DEVICE=cpu: ~1 min).

    pytest -q tests/test_helical_pick.py
"""
import os
import types

import numpy as np
import pandas as pd
import pytest
from celeris import particlestore
import torch

from celeris import abinitio as ab
from celeris import filament as fl
from celeris import gpu
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import Project

APIX, WIDTH, STEP, DF = 2.0, 100.0, 44.0, 15000.0   # step: 2 rises, closer than half the width
SHAPE = (1536, 1536)


def _solid_unit(r0=32.0, ext=(14.0, 18.0, 11.0), step=4.0):
    g = np.arange(-20, 20.1, step)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    ok = (X / ext[0]) ** 2 + (Y / ext[1]) ** 2 + (Z / ext[2]) ** 2 <= 1
    return np.stack([X[ok] + r0, Y[ok], Z[ok]], 1)


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("helical")
    movies, truths = [], []
    for i in range(2):
        f = tmp / "raw" / f"fil_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(bytes(4096))                     # a placeholder movie: the micrographs are written below
        movies.append(str(f))
    prj = Project(str(tmp / "prj"))
    particlestore.set_project_format(prj, "mrcs")      # (the images are read back with mrcfile below)
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, amp_contrast=0.07, patch_ctf="off",
                                                   figures="none"))
    ctf = pp.CTFFit(DF, DF, 0.0, 6.0, 1.0, {})
    for k, mid in enumerate(prj.movies()["id"]):
        mic, truth = fl.simulate_filaments(SHAPE, APIX, 22.0, 60.0, _solid_unit(), n_filaments=6,
                                           length_a=(800.0, 1400.0), sigma_a=4.0, noise=1.0, defocus_a=DF,
                                           seed=11 + 2 * k)
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, mic.cpu().numpy(), APIX, "float32")
        prj.add_micrograph(mc, mid, path, APIX, SHAPE, ctf)
        truths.append((int(mid), truth))
    pl.finish(prj, mc)
    pj = pl.pick_job(prj, mc, pl.PickSettings(filament_width_a=WIDTH, filament_step_a=STEP, figures=1,
                                              region_filter=False))   # (the region network is not for simulated
                                              # micrographs; the cut at contamination: tests/test_filament_junk.py)
    ex = pl.extract_job(prj, pj, pl.ExtractSettings(raw_box=128, box_px=64, export=("relion",)))
    pl.run(prj, [pj, ex])
    return prj, prj.job(pj.id), prj.job(ex.id), dict(truths)


def _as_candidates(df: pd.DataFrame) -> fl.FilamentCandidates:
    return fl.FilamentCandidates(np.stack([df["x_a"], df["y_a"]], 1).astype(np.float64), df["score"].to_numpy(),
                                 df["local_std"].to_numpy(), np.zeros(len(df)),
                                 psi_prior_deg=df["psi_prior_deg"].to_numpy(np.float64),
                                 filament_id=df["filament_id"].to_numpy(np.int64),
                                 track_len_a=df["track_len_a"].to_numpy(np.float64))


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_pick_extract_recall(chain):
    prj, pj, ex, truths = chain
    assert pj.params["diameter_a"] == WIDTH and pj.name.endswith("fil100")
    assert prj.job(pj.id).status == "finished" and prj.job(ex.id).status == "finished"
    z = prj.table(pj, "picks").read()
    assert {"psi_prior_deg", "filament_id", "track_len_a", "bend_deg"} <= set(z)
    df = prj.particles(ex)
    assert {"psi_prior_deg", "filament_id", "track_len_a"} <= set(df.columns) and len(df) > 50
    # the job's segments are filament_candidates' on the stored micrograph, all kept (no auto threshold, no max_std)
    mid0 = next(iter(truths))
    img, apix, ctf = pl._load_mic(prj, prj.job(pj.params["micrographs"]), mid0)
    c = fl.filament_candidates(img, apix, WIDTH, STEP, ctf, pl.optics_of(prj, pj))
    zp = prj.picks(pj, mid0)
    assert np.allclose(zp["xy_a"], c.xy_a, atol=0.05) and np.array_equal(zp["filament_id"], c.filament_id)
    # Extract leaves out segments of two filaments closer than half a step (crossings: jobs.unique_points), never
    # neighbours along one filament
    n_ex = int((df["movie_id"] == mid0).sum())
    assert zp["keep"].sum() >= 0.95 * len(fl.select(c)) and 0.95 * zp["keep"].sum() <= n_ex <= zp["keep"].sum()
    figs = [f for f in os.listdir(pj.file("figures")) if f.endswith(".png") and not f.endswith(".light.png")]
    assert len(figs) >= 1                                            # the live filaments figure (figures=1)
    ext = (SHAPE[1] * APIX, SHAPE[0] * APIX)
    for mid, truth in truths.items():
        r = fl.recall(_as_candidates(df[df["movie_id"] == mid]), truth, tol_a=10.0, psi_tol_deg=5.0, extent_a=ext,
                      edge_a=WIDTH, end_a=WIDTH)
        print(mid, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
        # (traces are continued to the filaments' ends: recall up, a few end segments a little off)
        assert r["precision"] >= 0.8 and r["recall_interior"] >= 0.9 and r["recall"] >= 0.88, r
        assert r["psi_err_median_deg"] <= 2.0 and r["median_dist_a"] <= 7.0, r
    # segments step apart along each filament, filament ids 1.. per micrograph
    for (_, f), g in df.groupby(["movie_id", "filament_id"]):
        n = np.diff(np.sort(g["track_len_a"].to_numpy())) / STEP
        assert f >= 1 and np.allclose(n, np.round(n), atol=1e-3) and (n >= 0.999).all()
    # images normalised on the background beside the tube
    import mrcfile
    with mrcfile.open(prj.abs(df["stack"].iloc[0]), permissive=True) as f:
        imgs = np.asarray(f.data, np.float32)
    g = df[df["stack"] == df["stack"].iloc[0]].sort_values("slice")
    b = imgs.shape[-1]
    c = np.arange(b) - b // 2
    rr = np.hypot(c[:, None], c[None, :])
    bg = (fl.tube_mask(b, g["psi_prior_deg"].to_numpy(), 1.2 * WIDTH / ex.params["out_apix"], 0.0) < 0.5) & (rr < 0.48 * b)
    assert abs(float(np.mean([im[m].mean() for im, m in zip(imgs, bg)]))) < 0.05
    assert abs(float(np.mean([im[m].std() for im, m in zip(imgs, bg)])) - 1) < 0.05


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_relion_export_and_psi_prior_convention(chain):
    """RELION helical columns; the psi prior in RELION's convention: at tilt 90 the map's z axis (A @ e_z, A = RELION's
    Euler matrix, image = A @ volume) and a 2D class's x axis (RELION's 2D rotation by psi) both lie along the true
    filament, and the prior equals RELION's own -atan2(dy, dx) of the filament direction up to 180 deg (the polarity:
    the trace's direction is arbitrary, rlnAnglePsiFlipRatio 0.5)."""
    from scipy.spatial import cKDTree
    from celeris.star import read_star
    prj, pj, ex, truths = chain
    path = prj.summary_of(ex)["export_relion"]
    st = read_star(prj.abs(path))
    p = st["particles"]
    for col in ("rlnHelicalTubeID", "rlnHelicalTrackLengthAngst", "rlnAnglePsiPrior", "rlnAngleTiltPrior",
                "rlnAnglePsiFlipRatio"):
        assert col in p.columns, col
    assert (p["rlnAngleTiltPrior"].astype(float) == 90).all() and (p["rlnAnglePsiFlipRatio"].astype(float) == 0.5).all()
    df = prj.particles(ex)
    assert np.array_equal(p["rlnHelicalTubeID"].astype(int).to_numpy(), df["filament_id"].astype(int).to_numpy())
    assert np.allclose(p["rlnAnglePsiPrior"].astype(float), df["psi_prior_deg"], atol=1e-3)
    mic_apix = df["mic_apix"].to_numpy()
    for mid, truth in truths.items():
        k = (df["movie_id"] == mid).to_numpy()
        path_a = np.concatenate([t["path_a"] for t in truth])
        dirs = fl.direction_from_psi(np.concatenate([t["psi_deg"] for t in truth]))   # true local directions
        xy = np.stack([p["rlnCoordinateX"].astype(float), p["rlnCoordinateY"].astype(float)], 1)[k] * mic_apix[k, None]
        d, j = cKDTree(path_a).query(xy)
        ok = d < 10.0
        psi = p["rlnAnglePsiPrior"].astype(float).to_numpy()[k][ok]
        true = dirs[j[ok]]
        A = ab.euler_to_matrix(torch.zeros(len(psi)), torch.full((len(psi),), 90.0),
                               torch.as_tensor(psi, dtype=torch.float32)).double().numpy()
        axis3d = A[:, :2, 2]                                            # the map's z axis in the image
        cs, sn = np.cos(np.radians(psi)), np.sin(np.radians(psi))
        axis2d = np.stack([cs, -sn], 1)                                 # RELION 2D: x axis of the class in the image
        for ax in (axis3d, axis2d):
            assert np.median(np.abs(np.sum(ax * true, 1))) > 0.999
        # in that Euler convention (rot about z, tilt about the new y, psi about the new z, the map rotated into the
        # image: RELION's documented conventions, Heymann et al. 2005) the map's z axis at tilt 90 lies along
        # +-(cos psi, -sin psi), so a segment along (dx, dy) in micrograph pixels (x = column, y = row) has
        # psi = -atan2(dy, dx) modulo 180 (polarity arbitrary)
        expected = -np.degrees(np.arctan2(true[:, 1], true[:, 0]))
        err = np.abs((psi - expected + 90) % 180 - 90)
        assert np.median(err) < 2.0


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_rethreshold_keeps_filament_rules(chain):
    prj, pj, ex, truths = chain
    z0 = prj.table(pj, "picks").read()
    same = pl.rethreshold(prj, pj, None)
    assert np.array_equal(prj.table(same, "picks").read()["keep"], z0["keep"])
    th = float(np.median(z0["score"][z0["keep"]]))
    hi = pl.rethreshold(prj, pj, th, max_std=0.5)       # max_std is not applied to filaments
    z = prj.table(hi, "picks").read()
    assert z["keep"].sum() < z0["keep"].sum() and (z["score"][z["keep"]] >= th).all()
    assert np.array_equal(z["keep"], z0["keep"] & (z0["score"] >= th))
    assert "filament_id" in z and "fil100_th" in hi.name


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_halves_keep_filaments_together(chain):
    from celeris.jobs import filament_halves, particle_source
    prj, pj, ex, truths = chain
    src = particle_source(prj, ex)
    assert "rlnHelicalTubeID" in src.parts
    n = len(src.parts)
    key = list(zip(src.parts["celMovie"], src.parts["rlnHelicalTubeID"]))
    logs = []
    h, replaced = filament_halves(src, np.arange(n), None, logs.append)
    assert not replaced and h is not None and 0.3 < h.mean() < 0.7
    for k in set(key):
        assert len({int(h[i]) for i in range(n) if key[i] == k}) == 1
    rnd = np.random.default_rng(0).integers(0, 2, n)                  # a random split (e.g. an InitialModel's)
    h2, replaced = filament_halves(src, np.arange(n), rnd, logs.append)
    assert replaced and np.array_equal(h2, h)
    h3, replaced = filament_halves(src, np.arange(n), h, logs.append)   # already by filament: kept
    assert not replaced and h3 is h
    other = types.SimpleNamespace(parts=pd.DataFrame(dict(celMovie=[1, 1])))   # not filaments: untouched
    assert filament_halves(other, np.arange(2), None) == (None, False)


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_posed_particles_and_recentring_keep_filaments(chain):
    """A 3D job's particles (jobs._posed_particles) on filament segments: no segment is a 'duplicate' of its overlapping
    neighbours (duplicate distance = half the segment step, not half the diameter), poses with a random half split
    (e.g. an InitialModel's) are split again by filament and the reference's half maps are then not used to start
    each half; a re-centred extraction keeps the filament columns and every segment."""
    from celeris import jobs as jb
    prj, pj, ex, truths = chain
    assert jb.duplicate_distance(prj, ex) == 0.5 * STEP
    t = prj.table(ex, "particles").read(["uid"])
    n = len(t["uid"])
    rng = np.random.default_rng(1)
    qj = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "fake_poses")
    prj.table(qj, "particles").write(dict(uid=t["uid"], rot=rng.uniform(0, 360, n), tilt=np.full(n, 90.0),
                                          psi=rng.uniform(-180, 180, n), shift_x_a=np.zeros(n),
                                          shift_y_a=np.zeros(n), half=rng.integers(0, 2, n).astype(np.uint8)),
                                     t["movie"])
    prj.set_status(qj, "finished", {})
    logs = []
    src, poses, t_start, half, n_dup, dist = jb._posed_particles(prj, qj, ex, qj, (), logs.append)
    assert n_dup <= 0.02 * n and len(half) == n - n_dup and jb._posed_particles.filament_resplit   # (crossings)
    key = list(zip(src.parts["celMovie"], src.parts["rlnHelicalTubeID"]))
    for k in set(key):
        assert len({int(half[i]) for i in range(len(key)) if key[i] == k}) == 1
    assert any("filaments were in both half sets" in m for m in logs)
    assert jb.half_maps_start(prj, qj, qj, half) is None
    # half the diameter (the particle rule) would call most overlapping neighbours duplicates
    xy = np.stack([src.parts["rlnCoordinateX"], src.parts["rlnCoordinateY"]], 1) * APIX
    from scipy.spatial import cKDTree
    assert len(cKDTree(xy).query_pairs(0.5 * WIDTH)) > 0.5 * len(xy)
    # re-centred on these poses (zero shifts): every segment (but crossings), with its filament columns
    ex2 = pl.extract_job(prj, pj, pl.ExtractSettings(raw_box=128, box_px=64, recenter=qj.id))
    pl.run(prj, [ex2])
    d1, d2 = prj.particles(ex).set_index("uid"), prj.particles(ex2).set_index("uid")
    assert len(d2) >= 0.98 * len(d1) and d2.index.isin(d1.index).all()
    for c in ("filament_id", "psi_prior_deg", "track_len_a"):
        assert np.allclose(d2[c].to_numpy(), d1.loc[d2.index, c].to_numpy())


def test_empty_stack_fits_float16():
    """A micrograph without filaments extracts no segments: its empty stack is written (float16 check on no values;
    EMPIAR-13339 TMV: 47 of 242 micrographs had none and the Extract job failed on the first)."""
    from celeris.project import fits_float16
    assert fits_float16(np.zeros((0, 8, 8), np.float32))


def test_review_refuses_a_box_added_to_filament_picks(chain):
    """A box added in ReviewPicks has no filament, direction or track: it reached Extract as filament -1 (every such box
    of a micrograph one fake filament, split together) with psi prior 0, which holds its pose in helical refinement.
    Removing segments stays possible."""
    from celeris import reviewpicks as rp
    prj, pj, ex, truths = chain
    j = rp.reviewpicks_job(prj, pj, rp.ReviewPicksSettings())
    stem = prj.micrographs(j.params["micrographs"])["stem"].iloc[0]
    with pytest.raises(ValueError, match="filament"):
        rp.set_mic(prj, j, stem, dict(add=[[500.0, 500.0]]))
    rp.set_mic(prj, j, stem, dict(off=[0]))
