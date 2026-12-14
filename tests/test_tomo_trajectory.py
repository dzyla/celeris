# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RELION 5 trajectory sets (tomo_trajectory.py, CPU): the motion.star format, the two gauges, and the round trip
through Celeris - a RELION particles.star + motion.star imported by TomoPick (star mode) is cut by TomoExtract with
every particle's spot on the box centre in every tilt, and the extraction's own relion/motion.star puts each particle
back where it was cut (coordinates + rows, projected)."""
import os

import numpy as np
import pandas as pd

from celeris import tomo_extract as te
from celeris import tomo_trajectory as tt
from celeris import tomojobs
from celeris.project import Project
from celeris.star import read_star, write_star
from celeris.tomo_io import TiltSeriesSet, project_points, tilt_matrices

from test_tomo_pick_extract import APIX, PSI, TILTS, spot_images, write_relion_series


def test_trajectory_file_round_trip_and_gauges(tmp_path):
    rng = np.random.default_rng(0)
    traj = {f"TS_01/{i}": rng.normal(0, 2, (7, 3)) for i in (3, 12, 40)}
    p = tt.write_trajectory_set(str(tmp_path / "motion.star"), traj)
    back = tt.read_trajectory_set(p)
    assert list(back) == list(traj)
    assert all(np.allclose(back[k], traj[k], atol=1e-6) for k in traj)
    assert int(read_star(p)["general"]["rlnParticleNumber"].iloc[0]) == 3
    # RELION's gauge: zero at the lowest pre-exposure, whatever the row order; back to Celeris's: mean zero
    pre = np.array([12.0, 6.0, 0.0, 3.0, 9.0, 15.0, 18.0])
    D = rng.normal(0, 2, (4, 7, 3))
    D -= D.mean(1, keepdims=True)
    rows, p0 = tt.to_relion(D, pre)
    assert np.allclose(rows[:, 2], 0) and np.allclose(rows + p0[:, None], D)
    assert np.allclose(tt.from_relion(rows), D)
    # unseen tilts hold the nearest seen one in dose order (earlier first)
    seen = np.ones((4, 7), bool)
    seen[0, [5, 6]] = False                                   # pre 15, 18: hold pre 12's (row 0)
    seen[1, 2] = False                                        # pre 0: the first seen is pre 3's (row 3)
    H = tt.hold_unseen(D, pre, seen)
    assert np.allclose(H[0, 5], D[0, 0]) and np.allclose(H[0, 6], D[0, 0]) and np.allclose(H[1, 2], D[1, 3])
    assert np.allclose(H[2], D[2])
    # a 2D image shift lifted to 3D: same projection, in the image plane; a 3D motion kept
    A = tilt_matrices(np.zeros(5), np.array([-60.0, -30, 0, 30, 60]), np.full(5, PSI))
    d2 = rng.normal(0, 3, (5, 2))
    L = tt.lift(A, d2)
    assert np.allclose(np.einsum("mij,mj->mi", A[:, :2], L), d2) and np.allclose(np.einsum("mj,mj->m", A[:, 2], L), 0)
    D3 = rng.normal(0, 3, (5, 3))
    assert np.allclose(tt.lift(A, np.einsum("mij,mj->mi", A[:, :2], D3), D3), D3)
    assert tt.tilt_key("frames/TS_01_000_0.0.mrc") == tt.tilt_key("/x/MotionCorr/job002/frames/TS_01_000_0_0.mrc") \
        == tt.tilt_key("TS_01_000_0_0_EVN.mrc") == "TS_01_000_0_0"


def _spot_centres(tp, i):
    imgs = tp.images(i)
    g = np.clip(-imgs[:, 5:12, 5:12], 0, None)
    yy, xx = np.mgrid[5:12, 5:12]
    return (g * xx).sum((1, 2)) / g.sum((1, 2)), (g * yy).sum((1, 2)) / g.sum((1, 2))


def test_relion_trajectories_in_and_out(tmp_path):
    rng = np.random.default_rng(7)
    n = 5
    # spots apart along y (~ the tilt axis, not foreshortened): no neighbour inside another's centroid window
    X = np.c_[rng.uniform(-200, 200, n), np.linspace(-360, 360, n), rng.uniform(-100, 100, n)]
    T = len(TILTS)
    order = np.argsort(np.abs(TILTS), kind="stable")
    pre = np.empty(T)
    pre[order] = 3.0 * np.arange(T)                         # as write_relion_series
    # each particle drifts: a smooth 3D path in dose order, up to ~25 Å (> 1 px at bin 2)
    D = np.zeros((n, T, 3))
    for p in range(n):
        v = rng.normal(0, 0.5, 3)
        D[p] = (pre / 3.0)[:, None] * v[None] + 6 * np.sin(pre / 20.0)[:, None] * rng.normal(0, 1, 3)[None]
    rows, p0 = tt.to_relion(D, pre)                         # RELION: coordinates at the lowest dose, rows from there
    shifts = rng.normal(0, 20, (T, 2))
    A = tilt_matrices(np.zeros(T), TILTS, np.full(T, PSI))
    shape = (176, 168)
    true = np.stack([project_points(A[t:t + 1], shifts[t:t + 1], X + D[:, t])[0] for t in range(T)])   # (T, n, 2) Å
    ims = np.zeros((T,) + shape, np.float32)
    for t in range(T):                                       # spots where the particles are in each tilt
        ims[t] = spot_images(X + D[:, t], A[t:t + 1], shifts[t:t + 1], APIX, shape)[0]
    rel = tmp_path / "rel"
    star = write_relion_series(str(rel), "TS_sim", ims, TILTS, shifts, 25000.0, APIX, (168, 176, 40))
    C = X + p0
    names = [f"TS_sim/{10 + i}" for i in range(n)]
    write_star(str(rel / "particles.star"), {"particles": pd.DataFrame(dict(
        rlnTomoName=["TS_sim"] * n, rlnTomoParticleName=names, rlnCenteredCoordinateXAngst=C[:, 0],
        rlnCenteredCoordinateYAngst=C[:, 1], rlnCenteredCoordinateZAngst=C[:, 2], rlnTomoSubtomogramRot=0.0,
        rlnTomoSubtomogramTilt=0.0, rlnTomoSubtomogramPsi=0.0, rlnAngleRot=0.0, rlnAngleTilt=0.0, rlnAnglePsi=0.0))})
    tt.write_trajectory_set(str(rel / "motion.star"), {nm: rows[i] for i, nm in enumerate(names)})
    write_star(str(rel / "optimisation_set.star"), {"optimisation_set": pd.DataFrame([dict(
        rlnTomoParticlesFile=str(rel / "particles.star"), rlnTomoTomogramsFile=star,
        rlnTomoTrajectoriesFile=str(rel / "motion.star"))])})
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    plain = dict(bin=2.0, box=20, crop=16, max_dose=1000.0, premultiply_ctf=False, invert=False, circle_crop=False,
                 dtype="float32")
    out = {}
    for label, traj in (("with", ""), ("without", "none")):
        jp = tomojobs.new_job(P, "TomoPick", dict(tomograms=j1.id),
                              dict(mode="star", star=str(rel / "optimisation_set.star"), trajectories=traj))
        sp = reg["TomoPick"].run(P, jp)
        assert ("trajectories" in sp) == (label == "with")
        je = tomojobs.new_job(P, "TomoExtract", dict(picks=jp.id), plain)
        reg["TomoExtract"].run(P, je)
        out[label] = (jp, je)
    assert P.summary_of(out["with"][0])["trajectories"]["particles"] == n
    errs = {}
    for label, (jp, je) in out.items():
        tp = te.TomoParticles.load(P, je)
        assert tp.n == n
        e = []
        for i in range(n):
            cx, cy = _spot_centres(tp, i)
            e.append(np.hypot(cx - 8, cy - 8))
        errs[label] = np.concatenate(e)
    assert errs["with"].max() < 0.05, errs["with"].max()      # every spot on the centre in every tilt
    assert errs["without"].max() > 0.5                        # (the drift is visible without the trajectories)
    # the extraction's own trajectory set: coordinates + rows, projected, are where the images were cut
    jp, je = out["with"]
    folder = os.path.join(P.job(je.id).path, "relion")
    opt = read_star(os.path.join(folder, "optimisation_set.star"))["optimisation_set"]
    assert os.path.exists(str(opt["rlnTomoTrajectoriesFile"].iloc[0]))
    back = tt.read_trajectory_set(os.path.join(folder, "motion.star"))
    part = read_star(os.path.join(folder, "particles.star"))["particles"]
    tstar = read_star(read_star(os.path.join(folder, "tomograms.star"))["global"]["rlnTomoTiltSeriesStarFile"].iloc[0])
    trows = next(iter(tstar.values()))
    ts = TiltSeriesSet.load(P, je)
    r_en, A_en, sh_en = ts.geometry(0)
    assert len(trows) == len(r_en)
    tilt_of_row = np.array([int(np.argmin(np.abs(TILTS - a))) for a in trows["rlnTomoNominalStageTiltAngle"]])
    for _, row in part.iterrows():
        nm = row["rlnTomoParticleName"]
        Xc = np.array([row["rlnCenteredCoordinateXAngst"], row["rlnCenteredCoordinateYAngst"],
                       row["rlnCenteredCoordinateZAngst"]])
        i = int(np.argmin(np.linalg.norm(X + p0 - Xc[None], axis=1) + np.linalg.norm(X - Xc[None], axis=1)))
        vis = np.array([int(c) for c in row["rlnTomoVisibleFrames"].strip("[]").split(",")], bool)
        got = np.stack([project_points(A_en[f:f + 1], sh_en[f:f + 1], (Xc + back[nm][f])[None])[0, 0]
                        for f in range(len(r_en))])
        want = true[tilt_of_row, i]
        assert np.abs(got - want)[vis].max() < 0.02, np.abs(got - want)[vis].max()


def _stack_series(tmp_path, name="TS_01"):
    """A stack import (no frames: every movie "", has_movie False) with micrographs and an alignment."""
    import mrcfile
    d = tmp_path / "mdoc"
    d.mkdir()
    ang = [0.0, 3.0, -3.0, 6.0, -6.0]
    lines = ["PixelSpacing = 5.4", f"ImageFile = {name}.mrc", "[T =  Tilt axis angle = 85.0, binning = 1 ]"]
    for z, a in enumerate(ang):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", f"DateTime = 30-Nov-15  15:{21 + z:02d}:00"]
    (d / f"{name}.mrc.mdoc").write_text("\n".join(lines), encoding="utf-8")
    with mrcfile.new(str(d / f"{name}.mrc")) as m:
        m.set_data(np.zeros((5, 16, 20), np.int16))
    P = Project(str(tmp_path / "prj"))
    j = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(d), dose_per_tilt=3.0))
    ts = TiltSeriesSet.load(P, j)
    n = len(ts.table(0))
    ts.tilts.update(x_tilt=np.zeros(n, np.float32), y_tilt=np.asarray(ts.tilts["tilt_deg"], np.float32).copy(),
                    z_rot=np.full(n, 85.0, np.float32), x_shift_a=np.zeros(n, np.float32), y_shift_a=np.zeros(n, np.float32))
    ts.series[0].update(aligned=True, files=dict(ts.series[0]["files"],
                                                 micrograph=[f"/x/{name}_{z:03d}_{a:.1f}.mrc" for z, a in enumerate(ang)]))
    return P, ts, n


def _import(P, ts, tmp_path, star, rows):
    """tomo_pick.import_trajectories of two picks whose trajectory rows are `rows` (in the star's row order)."""
    from celeris import tomo_pick
    opt = str(tmp_path / f"opt_{len(os.listdir(tmp_path))}.star")
    write_star(opt, {"optimisation_set": pd.DataFrame([dict(rlnTomoTomogramsFile=star)])})
    traj = tt.write_trajectory_set(str(tmp_path / f"motion_{len(os.listdir(tmp_path))}.star"),
                                   {"TS_01/0": rows, "TS_01/1": rows * 2})
    job = P.new_job("Class2D", {}, label=f"t{len(os.listdir(tmp_path))}")
    tables = {0: dict(x_a=np.zeros(2), keep=np.ones(2, bool), uid=np.array([10, 11]))}
    out = tomo_pick.import_trajectories(P, job, ts, tables, {0: ["TS_01/0", "TS_01/1"]}, traj, opt, log=lambda *a: None)
    return out, P.table(job, "ishifts").read()


def test_trajectories_of_a_stack_import_round_trip(tmp_path):
    """A stack-imported series (no movies) -> its RELION star (no movie column) -> a trajectory set in that star's
    row order -> import_trajectories: each of our tilts gets its own row, matched by its micrograph (every key was "" and no
    tilt matched). An older import whose movies are all the working folder (abspath("") in earlier versions) is matched by its
    micrographs too, in its star and in ours; a star naming one tilt twice is refused, not mapped to the last row."""
    from celeris.tomo_io import write_relion_tilt_series
    P, ts, n = _stack_series(tmp_path)
    star = write_relion_tilt_series(P, ts, str(tmp_path / "relion"))
    one = str(tmp_path / "relion" / "tilt_series" / "TS_01.star")
    t = read_star(one)["TS_01"]
    assert "rlnMicrographMovieName" not in t
    rows = np.arange(3 * n, dtype=np.float64).reshape(n, 3)        # row k of the star: (3k, 3k+1, 3k+2)
    out, got = _import(P, ts, tmp_path, star, rows)
    assert out["particles"] == 2 and out["without"] == 0
    mics = ts.series[0]["files"]["micrograph"]
    star_row = {tt.tilt_key(m): k for k, m in enumerate(t["rlnMicrographName"])}
    uid_of = {int(u): z for z, u in enumerate(np.asarray(ts.tilts["tilt_uid"])[ts.rows(0)])}
    for u, tu, mx, my in zip(got["uid"], got["tilt_uid"], got["mx_a"], got["my_a"]):
        k = star_row[tt.tilt_key(mics[uid_of[int(tu)]])]
        f = 1 if int(u) == 10 else 2
        assert (mx, my) == (f * rows[k, 0], f * rows[k, 1])
    assert len(set(zip(got["uid"].tolist(), got["mx_a"].tolist()))) == 2 * n            # (every tilt its own row)
    # an older import: every movie the working folder (has_movie False), also in a star it wrote then
    ts.series[0]["files"]["movie"] = [os.getcwd()] * n
    star2 = write_relion_tilt_series(P, ts, str(tmp_path / "relion2"))
    assert "rlnMicrographMovieName" not in read_star(str(tmp_path / "relion2" / "tilt_series" / "TS_01.star"))["TS_01"]
    old = t.copy()
    old.insert(0, "rlnMicrographMovieName", os.getcwd())
    write_star(one, {"TS_01": old})                                 # (the star as the old writer made it)
    assert tt.star_rows(one)[0] == [tt.tilt_key(m) for m in t["rlnMicrographName"]]
    out, got2 = _import(P, ts, tmp_path, star, rows)
    assert out["particles"] == 2 and np.array_equal(np.sort(got2["mx_a"]), np.sort(got["mx_a"]))
    # one tilt named twice in the star: refused with the rows named
    dup = t.copy()
    dup.loc[1, "rlnMicrographName"] = dup.loc[0, "rlnMicrographName"]
    write_star(one, {"TS_01": dup})
    import pytest
    with pytest.raises(ValueError, match="names rows 1 and 2"):
        _import(P, ts, tmp_path, star, rows)
    assert star2


def test_row_map_refuses_duplicates_and_takes_the_micrograph_key():
    assert list(tt.row_map(["a", "b", "c"], ["c", "x", ""], ["", "b", "a"])) == [2, 1, 0]
    assert list(tt.row_map(["a", "", ""], ["", "a"])) == [-1, 0]           # (empty keys match nothing, repeat freely)
    import pytest
    with pytest.raises(ValueError, match="names rows 1 and 3"):
        tt.row_map(["a", "b", "a"], ["a"])
    with pytest.raises(ValueError, match="match row 1"):
        tt.row_map(["a", "b"], ["a", "x"], ["", "a"])
    assert tt.tilt_keys(["/w", "/w", "/w"], ["m_0.mrc", "m_1.mrc", "m_2.mrc"]) == ["m_0", "m_1", "m_2"]
    assert tt.tilt_keys(["f/T_000_0.0.tif", ""], ["x/T_000_0_0.mrc", "x/T_001_3.0.mrc"]) == ["T_000_0_0", "T_001_3_0"]


def test_movie_names_by_one_rule_and_an_old_import_mixing_stand_ins(tmp_path):
    """A movie is none only when empty, a directory, or repeated in the series (the working folder an
    import of an earlier version stored for tilts without one); one named but not on disk stays named. An old import mixing such
    stand-ins with real movies keys the stand-ins by their micrographs and its trajectories match; a refusal names the
    old-import cause."""
    folder = str(tmp_path)
    assert tt.named_movies(["", folder, "/f/a.tif", "/w", "/w", "/nowhere/b.tif"]) == ["", "", "/f/a.tif", "", "", "/nowhere/b.tif"]
    assert tt.tilt_keys(["/cwd", "/cwd", "/f/TS_01_002_3.0.tif"], ["/m/TS_01_000_0_0.mrc", "/m/TS_01_001_-3_0.mrc", "/m/x.mrc"]) \
        == ["TS_01_000_0_0", "TS_01_001_-3_0", "TS_01_002_3_0"]
    from celeris.tomo_io import write_relion_tilt_series
    P, ts, n = _stack_series(tmp_path)
    ts.series[0]["files"]["movie"] = [os.getcwd()] * (n - 1) + ["/frames/TS_01_004_-6.0.tif"]
    star = write_relion_tilt_series(P, ts, str(tmp_path / "relion"))
    one = str(tmp_path / "relion" / "tilt_series" / "TS_01.star")
    t = read_star(one)["TS_01"]
    assert [os.path.splitdrive(x)[1] for x in t["rlnMicrographMovieName"]] == \
        [""] * (n - 1) + ["/frames/TS_01_004_-6.0.tif"]             # (Windows: the project's drive is put before it)
    rows = np.arange(3 * n, dtype=np.float64).reshape(n, 3)
    old = t.copy()
    old["rlnMicrographMovieName"] = [os.getcwd()] * (n - 1) + ["/frames/TS_01_004_-6.0.tif"]
    write_star(one, {"TS_01": old})                                 # (the star as the old writer made it)
    out, got = _import(P, ts, tmp_path, star, rows)
    assert out["particles"] == 2 and len(set(zip(got["uid"].tolist(), got["mx_a"].tolist()))) == 2 * n
    import pytest
    with pytest.raises(ValueError, match="imported by an earlier version"):
        tt.row_map(["a", "a"], ["a"])
