# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt-series import and the data model (no GPU): .mdoc parsing (acquisition order, pre-exposure, missing dose),
the RELION 5 STAR round trip, the geometry helpers and the TomoImport job."""
import os

import numpy as np
import pytest

from celeris import tomojobs
from celeris.project import Project
from celeris.star import read_star
from celeris.tomo_io import (TiltSeriesSet, TomoImportSettings, parse_mdoc, project_points, read_relion_tilt_series,
                               read_tilt_series, rot,
                               series_from_mdoc, tilt_matrices, tilt_uids, write_relion_tilt_series)

ANGLES = [0.0, 3.0, -3.0, -6.0, 6.0]           # dose-symmetric order, as in the RELION 5 tutorial


def write_mdoc(path, frames_dir, times=None, dose=0.0, axis=85.3):
    times = times or [f"30-Nov-15  15:{21 + i:02d}:00" for i in range(len(ANGLES))]
    lines = ["PixelSpacing = 5.4", "ImageFile = TS_07.mrc", "", "[T = SerialEM: test]", "",
             f"[T =     Tilt axis angle = {axis}, binning = 4  spot = 8  camera = 2]", ""]
    for z, (a, t) in enumerate(zip(ANGLES, times)):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a + 0.001}", f"ExposureDose = {dose}", "TargetDefocus = -4",
                  f"SubFramePath = D:\\DATA\\x\\frames\\TS_07_{z:03d}_{a:.1f}.mrc", "NumSubFrames = 8",
                  f"DateTime = {t}", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    os.makedirs(frames_dir, exist_ok=True)
    for z, a in enumerate(ANGLES[:3]):                  # only some movies exist
        open(os.path.join(frames_dir, f"TS_07_{z:03d}_{a:.1f}.mrc"), "wb").close()


def test_parse_mdoc_order_and_dose(tmp_path):
    p = str(tmp_path / "TS_07.mrc.mdoc")
    # acquired out of ZValue order: ZValue 2 first, then 0, 1, 4, 3
    times = ["30-Nov-15  15:22:00", "30-Nov-15  15:23:00", "30-Nov-15  15:21:00", "30-Nov-15  15:25:00",
             "30-Nov-15  15:24:00"]
    write_mdoc(p, str(tmp_path / "frames"), times)
    md = parse_mdoc(p)
    assert md["tilt_axis_deg"] == pytest.approx(85.3) and len(md["sections"]) == 5
    with pytest.raises(ValueError, match="dose"):
        series_from_mdoc(p, str(tmp_path / "frames"))
    ser, cols = series_from_mdoc(p, str(tmp_path / "frames"), dose_per_tilt=3.0, apix=0.675)
    assert list(cols["z_value"]) == [2, 0, 1, 4, 3]
    assert list(cols["pre_exposure"]) == [0, 3, 6, 9, 12]
    assert np.allclose(cols["tilt_deg"], np.array(ANGLES)[[2, 0, 1, 4, 3]] + 0.001)
    assert list(cols["has_movie"]) == [True, True, True, False, False]
    assert ser["name"] == "TS_07" and ser["axis_deg"] == pytest.approx(85.3) and ser["apix"] == 0.675
    assert all(np.isfinite(cols["defocus_nominal_um"])) and (cols["frames"] == 8).all()
    assert "order_from" not in ser
    # no DateTime: the ZValue order, recorded - and said by the import when that order is sorted by angle (a dose-
    # symmetric series whose stack was sorted afterwards would get every pre-exposure wrong, up to 96 e/A^2)
    from celeris.tomo_io import _concat, import_summary
    text = open(p, encoding="utf-8").read()
    q = str(tmp_path / "TS_08.mrc.mdoc")
    open(q, "w", encoding="utf-8").write("\n".join(x for x in text.splitlines() if not x.startswith("DateTime")))
    ser8, cols8 = series_from_mdoc(q, str(tmp_path / "frames"), dose_per_tilt=3.0, apix=0.675)
    assert ser8["order_from"] == "ZValue" and list(cols8["z_value"]) == [0, 1, 2, 3, 4]
    sorted_by_angle = bool(np.all(np.diff(ANGLES) > 0) or np.all(np.diff(ANGLES) < 0))
    assert ser8["order_by_angle"] == sorted_by_angle
    ser8["order_by_angle"] = True
    w = import_summary(_concat([(ser8, cols8), (ser, cols)]))["warnings"]
    assert sum("no DateTime" in x and "TS_08" in x and "TS_07" not in x for x in w) == 1, w
    # dose from the mdoc when it has one; the axis setting wins over the mdoc's
    write_mdoc(p, str(tmp_path / "frames"), dose=2.5)
    ser, cols = series_from_mdoc(p, str(tmp_path / "frames"), axis_deg=-95.0)
    assert list(cols["pre_exposure"]) == [0, 2.5, 5, 7.5, 10] and ser["axis_deg"] == -95.0
    assert (tilt_uids("TS_07", cols["z_value"], cols["tilt_deg"]) == cols["tilt_uid"]).all()
    assert len(set(cols["tilt_uid"])) == 5


def test_geometry_helpers():
    A = tilt_matrices([0.0, 2.0], [30.0, -45.0], [85.0, 85.0])
    assert np.allclose(A[1], rot("z", 85) @ rot("y", -45) @ rot("x", 2))
    assert np.allclose(A @ np.swapaxes(A, 1, 2), np.eye(3))
    # a point on the tilt axis (specimen y) at height 0 does not move with the tilt
    u = project_points(A[:1], np.zeros((1, 2)), np.array([[0.0, 100.0, 0.0]]))[0, 0]
    assert np.allclose(u, 100 * np.array([-np.sin(np.radians(85)), np.cos(np.radians(85))]))
    # height z moves a point perpendicular to the axis by z sin(tilt)
    u = project_points(A[:1], np.array([[5.0, -3.0]]), np.array([[0.0, 0.0, 200.0]]))[0, 0]
    assert np.allclose(u, [5 + 200 * 0.5 * np.cos(np.radians(85)), -3 + 200 * 0.5 * np.sin(np.radians(85))])


def test_import_job_and_relion_round_trip(tmp_path):
    mdoc_dir = tmp_path / "mdoc"
    mdoc_dir.mkdir()
    write_mdoc(str(mdoc_dir / "TS_07.mrc.mdoc"), str(tmp_path / "frames"))
    P = Project(str(tmp_path / "proj"))
    j = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(mdoc_dir), frames=str(tmp_path / "frames"), apix=0.675,
                                                   dose_per_tilt=3.0, tilt_axis_deg=85.0, exclude=("TS_07:4",)))
    assert P.job(j.id).status == "finished"
    s = P.summary_of(j)
    assert s["tilt_series"] == 1 and s["tilts"] == 5 and s["enabled"] == 4 and s["movies"] == 3 and s["warnings"]
    ts = TiltSeriesSet.load(P, j)
    t = ts.table(0)
    assert list(t["z_value"]) == [0, 1, 2, 3, 4] and not t.loc[t.z_value == 4, "enabled"].item()
    assert t["movie"].str.endswith(".mrc").all()
    # alignment columns, written as RELION 5 star files and read back
    n = len(t)
    ts.tilts.update(x_tilt=np.zeros(n, np.float32), y_tilt=ts.tilts["tilt_deg"].copy(), z_rot=np.full(n, 85.2, np.float32),
                    x_shift_a=np.arange(n, dtype=np.float32), y_shift_a=-np.arange(n, dtype=np.float32))
    ts.series[0].update(aligned=True, files=dict(ts.series[0]["files"], micrograph=[f"/x/m{i}.mrc" for i in range(n)]))
    out = write_relion_tilt_series(P, ts, str(tmp_path / "relion"))
    back = read_relion_tilt_series(out)
    assert len(back) == 1
    ser, cols = back[0]
    assert ser["name"] == "TS_07" and ser["aligned"] and ser["hand"] == -1
    en = t["enabled"].to_numpy()
    assert np.allclose(cols["tilt_deg"], t["tilt_deg"][en], atol=1e-5)
    assert np.allclose(cols["x_shift_a"], np.arange(n)[en]) and np.allclose(cols["z_rot"], 85.2)
    assert np.allclose(cols["pre_exposure"], t["pre_exposure"][en])
    assert os.path.splitdrive(ser["files"]["micrograph"][0])[1] == "/x/m0.mrc"
    # per-tilt CTF columns: the B-factor of a TomoCtfRefine (dose_bfactor) is written, and read back with the scale
    ts.tilts.update(defocus_u=np.full(n, 30100.0, np.float32), defocus_v=np.full(n, 29900.0, np.float32),
                    defocus_angle=np.full(n, 20.0, np.float32), ctf_fit_res_a=np.full(n, 6.0, np.float32),
                    ctf_scale=np.linspace(1.0, 0.8, n).astype(np.float32),
                    ctf_bfactor=np.linspace(0.0, 80.0, n).astype(np.float32))
    ts.series[0]["ctf"] = True
    ser_c, cols_c = read_relion_tilt_series(write_relion_tilt_series(P, ts, str(tmp_path / "relion_ctf")))[0]
    assert np.allclose(cols_c["ctf_scale"], np.linspace(1.0, 0.8, n)[en], atol=1e-5)
    assert "ctf_bfactor" in cols_c and np.allclose(cols_c["ctf_bfactor"], np.linspace(0.0, 80.0, n)[en], atol=1e-4)
    # every enabled tilt's movie is named in the star, also the 2 not on disk (frames not copied yet)
    star_t = read_star(str(tmp_path / "relion" / "tilt_series" / "TS_07.star"))["TS_07"]
    assert list(star_t["rlnMicrographMovieName"]) == [P.abs(m) for m in t["movie"][en]]
    assert not t["has_movie"][en].all()
    # the same tilts keep their uid through the round trip
    assert set(cols["tilt_uid"]) == set(t["tilt_uid"][en])


def test_aligned_import_without_movies_does_not_warn(tmp_path):
    """A RELION star with micrographs whose movies were not copied along (an AlignTiltSeries / Tomograms star of the
    RELION tutorial: "203 of 203 tilt movies were not found" before) imports without a movie warning; a tilt with
    neither its movie nor its micrograph is still named."""
    mdoc_dir = tmp_path / "mdoc"
    mdoc_dir.mkdir()
    write_mdoc(str(mdoc_dir / "TS_07.mrc.mdoc"), str(tmp_path / "frames"))
    P = Project(str(tmp_path / "proj"))
    j = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(mdoc_dir), frames=str(tmp_path / "frames"), apix=0.675,
                                                   dose_per_tilt=3.0, tilt_axis_deg=85.0))
    ts = TiltSeriesSet.load(P, j)
    n = len(ts.table(0))
    mics = tmp_path / "mics"
    mics.mkdir()
    paths = [str(mics / f"m{i}.mrc") for i in range(n)]
    for p in paths:
        open(p, "wb").close()
    ts.tilts.update(x_tilt=np.zeros(n, np.float32), y_tilt=ts.tilts["tilt_deg"].copy(), z_rot=np.full(n, 85.2, np.float32),
                    x_shift_a=np.zeros(n, np.float32), y_shift_a=np.zeros(n, np.float32))
    ts.series[0].update(aligned=True, files=dict(ts.series[0]["files"], micrograph=paths,
                                                 movie=[f"/nonexistent/m{i}.tif" for i in range(n)]))
    star = write_relion_tilt_series(P, ts, str(tmp_path / "relion"))
    j2 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    s = P.summary_of(j2)
    assert s["movies"] == 0 and s["micrographs"] and s["aligned"] and s["without_image"] == 0
    assert not any("not found" in w or "neither" in w for w in s["warnings"]), s["warnings"]
    os.remove(paths[2])
    j3 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    s = P.summary_of(j3)
    assert s["without_image"] == 1 and any(w.startswith(f"1 of {n} tilts have neither") for w in s["warnings"])


def test_session_folder_previews_and_duplicates(tmp_path):
    """A PACEtomo folder (one real session): one-image previews and x_ts_001_unsorted next to x_ts_001 are not series."""
    d = tmp_path / "mdoc"
    d.mkdir()
    write_mdoc(str(d / "TS_07.mrc.mdoc"), str(tmp_path / "frames"))
    write_mdoc(str(d / "TS_07_unsorted.mrc.mdoc"), str(tmp_path / "frames"))
    (d / "TS_07_tgt_001.mrc.mdoc").write_text("PixelSpacing = 5.4\n[ZValue = 0]\nTiltAngle = 0\nDateTime = 30-Nov-15  15:21:00\n", encoding="utf-8")
    s = read_tilt_series(TomoImportSettings(mdoc=str(d), frames=str(tmp_path / "frames"), apix=0.675, dose_per_tilt=3.0))
    assert [x["name"] for x in s.series] == ["TS_07"]
    # asked for by name, it is read
    s = read_tilt_series(TomoImportSettings(mdoc=str(d), frames=str(tmp_path / "frames"), apix=0.675, dose_per_tilt=3.0,
                                            names=("TS_07_unsorted",)))
    assert [x["name"] for x in s.series] == ["TS_07_unsorted"]


def test_stack_without_movies(tmp_path):
    """No frames saved (one real session): the tilt images are the SerialEM stack named by the mdoc, slice = ZValue."""
    import mrcfile

    from celeris import tomo_preprocess as tp
    d = tmp_path / "mdoc"
    d.mkdir()
    lines = ["PixelSpacing = 5.4", "ImageFile = TS_01.mrc", "[T =  Tilt axis angle = 85.0, binning = 1 ]"]
    for z, a in enumerate(ANGLES):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", f"DateTime = 30-Nov-15  15:{21 + z:02d}:00"]
    (d / "TS_01.mrc.mdoc").write_text("\n".join(lines), encoding="utf-8")
    stack = np.arange(5, dtype=np.int16)[:, None, None] * np.ones((5, 16, 20), np.int16)
    with mrcfile.new(str(d / "TS_01.mrc")) as m:
        m.set_data(stack)
    P = Project(str(tmp_path / "prj"))
    j = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(d), dose_per_tilt=3.0))
    m = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j.id), dict(ctf="none"))
    tp.run_tomo_motion(P, m, log=lambda *a: None)
    s = TiltSeriesSet.load(P, m)
    r = s.rows(0)
    assert np.asarray(s.tilts["enabled"])[r].all()
    with mrcfile.open(s.file(P, 0, "micrograph", r[3]), permissive=True) as f:
        assert float(f.data.mean()) == pytest.approx(float(s.tilts["z_value"][r[3]]))


def _star_row_lengths(path):
    """[(columns in the header, [values in each data row])] of every loop in a STAR file, by our own field splitter."""
    from celeris.star import _fields
    out = []
    for raw in open(path, encoding="utf-8"):
        line = raw.strip()
        if line.startswith("loop_"):
            out.append([0, []])
        elif not out or not line or line.startswith(("#", "data_")):
            continue
        elif line.startswith("_") and not out[-1][1]:
            out[-1][0] += 1
        else:
            out[-1][1].append(len(_fields(line)))
    return [tuple(x) for x in out]


def test_relion_star_of_tilts_without_movies(tmp_path):
    """A stack import (no SubFramePath, no frames) has no tilt movies: the movie is "" (not the working folder,
    abspath("")), the RELION star leaves rlnMicrographMovieName out (an empty field shifted every row: all were dropped
    as malformed on reading), and with some tilts' movies known the others are written "" - every row as long as the
    header, and the tilts matched by their micrographs (star_rows)."""
    import mrcfile

    from celeris.star import read_star
    from celeris.tomo_trajectory import star_rows, tilt_key
    d = tmp_path / "mdoc"
    d.mkdir()
    lines = ["PixelSpacing = 5.4", "ImageFile = TS_01.mrc", "[T =  Tilt axis angle = 85.0, binning = 1 ]"]
    for z, a in enumerate(ANGLES):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", f"DateTime = 30-Nov-15  15:{21 + z:02d}:00"]
    (d / "TS_01.mrc.mdoc").write_text("\n".join(lines), encoding="utf-8")
    with mrcfile.new(str(d / "TS_01.mrc")) as m:
        m.set_data(np.zeros((5, 16, 20), np.int16))
    P = Project(str(tmp_path / "prj"))
    j = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(d), dose_per_tilt=3.0))
    ts = TiltSeriesSet.load(P, j)
    assert ts.series[0]["files"]["movie"] == [""] * 5
    n = len(ts.table(0))
    mics = [("Q:" if os.name == "nt" else "") + f"/x/TS_01_{i:03d}.mrc" for i in range(n)]      # (the drive is kept)
    ts.series[0]["files"]["micrograph"] = mics
    out = write_relion_tilt_series(P, ts, str(tmp_path / "relion"))
    one = str(tmp_path / "relion" / "tilt_series" / "TS_01.star")
    t = read_star(one)["TS_01"]
    assert len(t) == n and not t.attrs.get("malformed_rows")
    assert "rlnMicrographMovieName" not in t and \
        list(t["rlnMicrographName"]) == mics
    assert all(rows == [c] * n for c, rows in _star_row_lengths(one))
    ser, cols = read_relion_tilt_series(out)[0]
    assert len(cols["tilt_deg"]) == n and ser["files"]["micrograph"] == mics
    assert ser["files"]["movie"] == [""] * n and not cols["has_movie"].any()
    # one tilt with a movie: the column is written, the others "" in it, rows still whole
    ts.series[0]["files"]["movie"] = ["/frames/TS_01_000_0.0.tif"] + [""] * (n - 1)
    assert not np.asarray(ts.tilts["has_movie"])[ts.rows(0)].any()      # (named, not on disk: still written)
    write_relion_tilt_series(P, ts, str(tmp_path / "relion2"))
    two = str(tmp_path / "relion2" / "tilt_series" / "TS_01.star")
    t = read_star(two)["TS_01"]
    assert len(t) == n and not t.attrs.get("malformed_rows")
    assert [os.path.splitdrive(m)[1] for m in t["rlnMicrographMovieName"]] == ["/frames/TS_01_000_0.0.tif"] + [""] * (n - 1)
    assert all(rows == [c] * n for c, rows in _star_row_lengths(two))
    keys, _ = star_rows(two)
    assert keys == ["TS_01_000_0_0"] + [tilt_key(m) for m in t["rlnMicrographName"][1:]] and len(set(keys)) == n


def test_movie_pixel_size_from_the_mdoc_preview(tmp_path):
    """An mdoc's PixelSpacing is that of SerialEM's saved (binned) image: the RELION 5 tutorial's 5.4 Å at Binning 4,
    ImageSize 924 (cropped from 3710), for 0.675 Å super-resolution movies 7420 px wide. Without a given pixel size
    the import takes PixelSpacing / Binning / the power of two the movies are finer by, and says so."""
    import mrcfile
    p = str(tmp_path / "TS_07.mrc.mdoc")
    write_mdoc(p, str(tmp_path / "frames"), dose=3.0)
    txt = open(p, encoding="utf-8").read().replace("ImageFile = TS_07.mrc", "ImageFile = TS_07.mrc\nImageSize = 924 958\n"
                                                                            "Binning = 4")
    open(p, "w", encoding="utf-8").write(txt)
    for f in sorted(os.listdir(tmp_path / "frames")):
        with mrcfile.new(str(tmp_path / "frames" / f), overwrite=True) as m:
            m.set_data(np.zeros((1, 4, 7420), np.int8))
    ser, _ = series_from_mdoc(p, str(tmp_path / "frames"))
    assert ser["apix"] == pytest.approx(0.675) and "Binning 4" in ser["apix_from"]
    ser, _ = series_from_mdoc(p, str(tmp_path / "frames"), apix=0.68)          # a given pixel size wins
    assert ser["apix"] == 0.68 and ser["apix_from"] == "given"


def test_stack_import_with_tlt_and_order(tmp_path):
    """Tilt stacks with their angles beside them (EMPIAR-10045: .mrcs + .tlt + .order): rows in acquisition order from
    the .order file (pre-exposure = its accumulated dose), slices read by TomoMotionCtf; without .order the dose-
    symmetric order; no angles or no axis: refused with what to set."""
    import mrcfile

    from celeris import tomo_preprocess as tp
    d = tmp_path / "stacks"
    d.mkdir()
    tilts = np.array([6.1, 3.0, 0.0, -3.1, -6.0])                       # the stack's order (sorted by angle)
    stack = np.arange(5, dtype=np.int16)[:, None, None] * np.ones((5, 16, 20), np.int16)
    for name in ("TS_A", "TS_B"):
        with mrcfile.new(str(d / f"{name}.mrcs")) as m:
            m.set_data(stack)
            m.voxel_size = 2.2
        np.savetxt(d / f"{name}.tlt", tilts)
    # acquired 0, 3, 6, -3, -6 (unidirectional from 0 then the other side), 2 e/A^2 each
    np.savetxt(d / "TS_A.order", np.c_[[0, 3, 6, -3, -6], [0.0, 2.0, 4.0, 6.0, 8.0]])
    s = read_tilt_series(TomoImportSettings(stacks=str(d), tilt_axis_deg=-12.0, dose_per_tilt=2.0))
    a = s.rows(0)
    assert s.series[0]["name"] == "TS_A" and s.series[0]["apix"] == pytest.approx(2.2)
    assert np.allclose(np.asarray(s.tilts["tilt_deg"])[a], [0.0, 3.0, 6.1, -3.1, -6.0])
    assert np.allclose(np.asarray(s.tilts["pre_exposure"])[a], [0, 2, 4, 6, 8])
    assert np.allclose(np.asarray(s.tilts["z_value"])[a], [2, 1, 0, 3, 4])
    # a dose per tilt given: the .order file gives the order, the given dose the pre-exposures (they stayed the
    # file's: tomogram and extraction weights ignored the dose the user set)
    s15 = read_tilt_series(TomoImportSettings(stacks=str(d), tilt_axis_deg=-12.0, dose_per_tilt=1.5))
    assert np.allclose(np.asarray(s15.tilts["tilt_deg"])[s15.rows(0)], [0.0, 3.0, 6.1, -3.1, -6.0])
    assert np.allclose(np.asarray(s15.tilts["pre_exposure"])[s15.rows(0)], [0, 1.5, 3, 4.5, 6])
    b = s.rows(1)                                                    # no .order: dose-symmetric order
    assert np.asarray(s.tilts["tilt_deg"])[b][0] == 0.0
    assert np.allclose(np.sort(np.asarray(s.tilts["pre_exposure"])[b]), [0, 2, 4, 6, 8])
    # an mdoc beside the stack (ZValue = slice): its DateTime order and dose; acquired 0, 3, 6, -3, -6
    secs = []
    for z, (a, t) in enumerate(zip(tilts, ["15:23", "15:22", "15:21", "15:24", "15:25"])):
        secs += [f"[ZValue = {z}]", f"TiltAngle = {a}", "ExposureDose = 2.0", f"DateTime = 30-Nov-15  {t}:00"]
    (d / "TS_C.mrcs.mdoc").write_text("\n".join(["[T =  Tilt axis angle = 85.0, binning = 1 ]"] + secs), encoding="utf-8")
    with mrcfile.new(str(d / "TS_C.mrcs")) as m:
        m.set_data(stack)
        m.voxel_size = 2.2                                            # (a series without one is refused)
    np.savetxt(d / "TS_C.tlt", tilts)
    c = read_tilt_series(TomoImportSettings(stacks=str(d / "TS_C.mrcs")))
    assert c.series[0]["axis_deg"] == pytest.approx(85.0)
    assert np.allclose(np.asarray(c.tilts["tilt_deg"]), [0.0, 3.0, 6.1, -3.1, -6.0])
    assert np.allclose(np.asarray(c.tilts["pre_exposure"]), [0, 2, 4, 6, 8])
    with pytest.raises(ValueError, match="dose"):                    # nothing records the dose
        read_tilt_series(TomoImportSettings(stacks=str(d / "TS_B.mrcs"), tilt_axis_deg=-12.0))
    with pytest.raises(ValueError, match="tilt-axis"):
        read_tilt_series(TomoImportSettings(stacks=str(d / "TS_A.mrcs")))
    P = Project(str(tmp_path / "prj"))
    j = tomojobs.new_job(P, "TomoImport", {}, dict(stacks=str(d / "TS_A.mrcs"), tilt_axis_deg=-12.0))
    m = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j.id), dict(ctf="none"))
    tp.run_tomo_motion(P, m, log=lambda *a: None)
    s = TiltSeriesSet.load(P, m)
    r = s.rows(0)
    for k in range(5):
        with mrcfile.open(s.file(P, 0, "micrograph", r[k]), permissive=True) as f:
            assert float(f.data.mean()) == pytest.approx(float(s.tilts["z_value"][r[k]]))


def test_stack_import_says_where_its_acquisition_order_came_from(tmp_path):
    """A tilt stack's pre-exposures follow its acquisition order: from a .order file, an mdoc, or - when nothing records
    it - the dose-symmetric order from 0 deg, which the import summary says. A .order file whose angles pair with none
    of the stack's (another tilt count, angles more than half a step off) is not used, and that is said too (it was
    dropped without a word)."""
    import mrcfile

    from celeris.tomo_io import import_summary
    d = tmp_path / "stacks"
    d.mkdir()
    tilts = np.array([6.1, 3.0, 0.0, -3.1, -6.0])
    for name in ("TS_A", "TS_B", "TS_D"):
        with mrcfile.new(str(d / f"{name}.mrcs")) as m:
            m.set_data(np.zeros((5, 16, 20), np.int16))
            m.voxel_size = 2.2
        np.savetxt(d / f"{name}.tlt", tilts)
    np.savetxt(d / "TS_A.order", np.c_[[0, 3, 6, -3, -6], [0.0, 2.0, 4.0, 6.0, 8.0]])
    np.savetxt(d / "TS_D.order", np.c_[[1.5, 4.5, 7.5, -1.5, -4.5, -7.5], np.arange(6) * 2.0])   # 6 rows, 1.5 deg off
    s = read_tilt_series(TomoImportSettings(stacks=str(d), tilt_axis_deg=-12.0, dose_per_tilt=2.0))
    by = {x["name"]: x for x in s.series}
    assert [by[n]["order_from"] for n in ("TS_A", "TS_B", "TS_D")] == [".order", "dose-symmetric guess",
                                                                       "dose-symmetric guess"]
    assert by["TS_D"]["order_unmatched"] == "TS_D.order" and "order_unmatched" not in by["TS_A"]
    w = import_summary(s)["warnings"]
    assert any(x.startswith("1 tilt series (TS_D): the .order file beside the stack lists other tilt angles") and
               "the dose-symmetric order from 0°" in x for x in w), w
    assert any(x.startswith("1 tilt series (TS_B): no .order file or mdoc beside the stack records the acquisition "
                            "order") for x in w), w


def test_read_dm4_gain(tmp_path):
    """A Gatan DM4 gain reference (CountRef_*.dm4 of K2 / K3 data sets) read as its image: the largest
    ImageData/Data array shaped by its Dimensions (a 2 x 2 thumbnail beside it is not taken)."""
    import struct

    from celeris.preprocess import read_gain

    def tag(name, payload, group=False):
        b = name.encode()
        head = bytes([20 if group else 21]) + struct.pack(">H", len(b)) + b
        return head + struct.pack(">Q", len(payload)) + payload

    def group(tags):
        return b"\x00\x00" + struct.pack(">Q", len(tags)) + b"".join(tags)

    def array(a):
        return b"%%%%" + struct.pack(">QQQQ", 3, 20, 6, a.size) + a.astype("<f4").tobytes()

    def scalar(v):
        return b"%%%%" + struct.pack(">QQ", 1, 5) + struct.pack("<I", v)

    def image(a):
        dims = group([tag("", scalar(a.shape[1])), tag("", scalar(a.shape[0]))])
        return group([tag("ImageData", group([tag("Data", array(a)), tag("Dimensions", dims, True)]), True)])
    g = np.arange(12 * 20, dtype=np.float32).reshape(12, 20) / 7
    thumb = np.ones((2, 2), np.float32)
    root = group([tag("ImageList", group([tag("", image(thumb), True), tag("", image(g), True)]), True)])
    p = tmp_path / "CountRef.dm4"
    p.write_bytes(struct.pack(">i", 4) + struct.pack(">Q", len(root)) + struct.pack(">i", 1) + root)
    assert np.allclose(read_gain(str(p)), g)


def test_star_loops_with_missing_and_empty_strings_keep_every_row(tmp_path):
    """pandas' "str" (pandas 3's default for strings) and nullable "string" columns with a missing value,
    a categorical holding "", and an object column mixing "" and None are written without raising and without an empty
    field: every row as long as the header, read back whole ("" as empty, a missing string as None)."""
    import pandas as pd

    from celeris.star import read_star, write_star
    df = pd.DataFrame(dict(rlnA=pd.Series(["x", "", None], dtype="str"), rlnB=pd.Series(["a", pd.NA, ""], dtype="string"),
                           rlnC=pd.Categorical(["", "b", "c"]), rlnD=pd.Series(["", None, "y z"], dtype=object),
                           rlnE=[1.5, 2.5, 3.5]))
    p = str(tmp_path / "t.star")
    write_star(p, {"t": df})
    assert all(rows == [c] * 3 for c, rows in _star_row_lengths(p))
    t = read_star(p)["t"]
    assert len(t) == 3 and not t.attrs.get("malformed_rows")
    assert list(t["rlnA"]) == ["x", "", "None"] and list(t["rlnB"]) == ["a", "None", ""]
    assert list(t["rlnC"]) == ["", "b", "c"] and list(t["rlnD"]) == ["", "None", "y z"] and list(t["rlnE"]) == [1.5, 2.5, 3.5]


def test_mdoc_movie_under_another_extension_and_parent_folder(tmp_path):
    """A Falcon 4 mdoc names its movies X_EER.tif while the files are X_EER.eer, and a deposit keeps each series'
    mdoc in <series>/mdoc/ with the movies one folder up (EMPIAR-13735): every movie was reported missing."""
    ser_dir = tmp_path / "J-001"
    (ser_dir / "mdoc").mkdir(parents=True)
    lines = ["PixelSpacing = 2.39", "Voltage = 300", "", "[T =   TiltAxisAngle = -154.08  Binning = 1  SpotSize = 5]", ""]
    names = []
    for z, ang in enumerate((0.0, 2.0, -2.0)):
        stem = f"Position_1_{z + 1:03d}_{ang:.2f}_EER"
        names.append(stem)
        (ser_dir / (stem + ".eer")).write_bytes(b"x")
        lines += [f"[ZValue = {z}]", f"TiltAngle = {ang}", "ExposureDose = 2.3",
                  f"SubFramePath = \\\\server\\Offload\\{stem}.tif", "NumSubFrames = 1",
                  f"DateTime = 16-Jul-24  18:4{z}:15", ""]
    p = str(ser_dir / "mdoc" / "J-001.mdoc")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    ser, cols = series_from_mdoc(p, apix=2.4)
    assert cols["has_movie"].all()
    assert [os.path.basename(m) for m in ser["files"]["movie"]] == [n + ".eer" for n in names]
    ser, cols = series_from_mdoc(p, str(ser_dir), apix=2.4)             # the folder given: the same
    assert cols["has_movie"].all()
    (ser_dir / (names[0] + ".mrc")).write_bytes(b"x")                   # two candidates: not guessed
    ser, cols = series_from_mdoc(p, apix=2.4)
    assert list(cols["has_movie"]) == [False, True, True]
    (ser_dir / (names[0] + ".tif")).write_bytes(b"x")                   # the named file itself wins
    ser, cols = series_from_mdoc(p, apix=2.4)
    assert cols["has_movie"].all() and ser["files"]["movie"][0].endswith(".tif")
