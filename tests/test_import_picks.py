# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ImportPicks (importpicks.py): another program's particle coordinates on the project's micrographs. Names matched
across programs (cryoSPARC's uid prefix, motion / extraction suffixes, EPU names, the longest shared stem, a regex;
ambiguous names refused), every reader (cryoSPARC .cs / .csg with and without micrograph_psize_A, RELION particles /
coordinate / autopick .star, crYOLO .cbox, EMAN .box, Topaz, x y text), the scale (2x super-resolution source),
mirrors caught by the orientation check (refused, then right with flip_y), outside / duplicate picks, preview and
Write the picks, and the round trip ExportPicks -> ImportPicks (same coordinates), Extract and ReviewPicks on the
result. Synthetic micrographs with dark particles at known positions; a few seconds on the CPU (CELERIS_DEVICE=cpu).

    CELERIS_DEVICE=cpu pytest -q tests/test_import_picks.py
"""
import os

import mrcfile
import numpy as np
import pandas as pd
import pytest

from celeris import gpu
from celeris import importpicks as ip
from celeris import jobs as jb
from celeris.project import Project
from celeris.star import write_star

APIX, DIAM, NY, NX = 2.0, 80.0, 448, 576
STEMS = [f"FoilHole_{100 + i}_Data_{200 + i}_{300 + i}_20220705_1010{i:02d}_fractions" for i in range(3)]


# ------------------------------------------------------------------------------------------- names (no project)
def _mics(names):
    return pd.DataFrame(dict(stem=names, path=[f"data/002/Micrographs/{n}.mrc" for n in names], meta=["{}"] * len(names)))


def test_names_match_at_each_level():
    ours = _mics(["FoilHole_1234567_Data_7654321_7654323_20240101_120000_fractions", "grid2_mic_000123", "mic7"])
    src = ["J5/imported/012345678901234567890_FoilHole_1234567_Data_7654321_7654323_20240101_120000_fractions.mrc",
           "/x/grid2_mic_000123.mrc", "J9/extract/0123456789012345_mic7_patch_aligned_doseweighted_particles.mrc",
           "Movies/FoilHole_1234567_Data_7654321_7654323_20240101_120000_EER_tagged.tiff",
           "run1_grid2_mic_000123_take2.star", "nothing_like_it.mrc"]
    m = ip.match_names(src, ours)
    assert m["matched"] == {src[0]: 0, src[1]: 1, src[2]: 2, src[3]: 0, src[4]: 1}
    assert m["level"] == {src[0]: "normalised", src[1]: "exact", src[2]: "normalised", src[3]: "epu", src[4]: "stem"}
    assert m["unmatched"] == ["nothing_like_it.mrc"] and not m["ambiguous"]
    # a name two of our micrographs share is ambiguous, never matched to either
    two = _mics(["a/mic_0001", "b/mic_0001_DW"])
    two["path"] = ["data/1/a/mic_0001.mrc", "data/1/b/mic_0001_DW.mrc"]
    m2 = ip.match_names(["/c/mic_0001_doseweighted.mrc"], two)
    assert m2["ambiguous"] == {"/c/mic_0001_doseweighted.mrc": [0, 1]} and not m2["matched"]
    # a regex instead: the part of the name it captures
    m3 = ip.match_names(["sq3_hole17_shot2.mrc"], _mics(["GridSquare3_Hole17_Shot2_x", "GridSquare3_Hole18_Shot2_x"]),
                        regex=r"(?i)(hole\d+_shot\d+)")
    assert m3["matched"] == {"sq3_hole17_shot2.mrc": 0} and m3["level"] == {"sq3_hole17_shot2.mrc": "regex"}
    assert ip.base_name(r"C:\data\mic_001.mrc.bz2") == "mic_001"


# ------------------------------------------------------------------------------------------- a project
def _micrograph(rng, pos):
    yy, xx = np.mgrid[:NY, :NX]
    img = np.zeros((NY, NX), np.float32)
    s = DIAM / APIX / 4
    for x, y in pos:
        img -= 1.2 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return img + rng.standard_normal(img.shape).astype(np.float32)


def _positions(rng, n=18):
    """Particle centres (x, y) in pixels, at least 1.3 diameters apart, in the upper 62 % of the micrograph (so the
    top-to-bottom mirror of them lands mostly elsewhere)."""
    pos, d = [], DIAM / APIX
    for _ in range(100000):
        if len(pos) == n:
            break
        p = rng.uniform([d, d], [NX - d, 0.62 * NY])
        if all(np.hypot(*(p - q)) > 1.3 * d for q in pos):
            pos.append(p)
    assert len(pos) == n
    return np.array(pos)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    if not gpu.count():
        pytest.skip("needs a GPU (or CELERIS_DEVICE=cpu)")
    tmp = tmp_path_factory.mktemp("ip")
    rng = np.random.default_rng(3)
    raw = tmp / "raw"
    os.makedirs(raw)
    truth = {}
    for st in STEMS:
        pos = _positions(rng)
        with mrcfile.new(str(raw / f"{st}.mrc")) as f:
            f.set_data(_micrograph(rng, pos))
            f.voxel_size = APIX
        truth[st] = pos
    prj = Project(str(tmp / "prj"))
    im = jb.new_job(prj, "ImportMicrographs", {}, dict(ctf="none", micrographs=str(raw), apix=APIX))
    jb.registry()["ImportMicrographs"].run(prj, im, log=lambda *a: None)
    mc = prj.job(prj.job(im.id).params["micrographs_job"])
    return prj, mc, truth, tmp


def _run(prj, mc, **settings):
    j = jb.new_job(prj, "ImportPicks", {"micrographs": mc.id}, dict(dict(diameter_a=DIAM), **settings))
    jb.registry()["ImportPicks"].run(prj, j, log=lambda *a: None)
    return prj.job(j.id)


def _picks(prj, j):
    """{stem: kept picks (n, 2) in micrograph pixels, sorted}."""
    tab = prj.pick_table(j)
    out = {}
    for r in tab.itertuples():
        z = prj.picks(j, int(r.movie_id))
        xy = z["xy_a"][np.asarray(z["keep"], bool)] / APIX
        out[r.stem] = xy[np.lexsort((xy[:, 1], xy[:, 0]))] if len(xy) else xy
    return out


def _same(got, truth, tol=1e-3):
    for st, pos in truth.items():
        want = pos[np.lexsort((pos[:, 1], pos[:, 0]))]
        assert got[st].shape == want.shape, st
        assert got[st] == pytest.approx(want, abs=tol), st


def test_relion_star_coordinates_and_check(setup):
    prj, mc, truth, tmp = setup
    rows = [dict(rlnMicrographName=f"MotionCorr/job002/Movies/{st}.mrc", rlnCoordinateX=x, rlnCoordinateY=y,
                 rlnAutopickFigureOfMerit=0.5, rlnOriginXAngst=4.0, rlnOriginYAngst=-6.0)
            for st, pos in truth.items() for x, y in pos]
    star = str(tmp / "particles.star")
    write_star(star, {"optics": pd.DataFrame(dict(rlnOpticsGroup=[1], rlnImagePixelSize=[APIX], rlnImageSize=[64])),
                      "particles": pd.DataFrame(rows).assign(rlnOpticsGroup=1)})
    j = _run(prj, mc, files=star)
    s = prj.summary_of(j)
    assert j.status == "finished" and s["picks"] == sum(len(p) for p in truth.values())
    assert s["matched_by"] == {"exact": 3} and s["check"]["verdict"] == "confirmed" and s["check"]["used"] == "no mirror"
    assert s["scale"] == pytest.approx(1.0) and s["scale_from"] == "assumed"         # nothing in the file: assumed
    assert any("assumed" in w for w in s["warnings"])
    _same(_picks(prj, j), truth)
    # re-centred: centre = coordinate - origin (A / pixel)
    j2 = _run(prj, mc, files=star, recenter=True, check="off")
    got = _picks(prj, j2)
    _same(got, {st: p - np.array([4.0, -6.0]) / APIX for st, p in truth.items()})
    assert "check" not in prj.summary_of(j2)


def _cs(path, truth, factor=1.0, psize=True, flip=False, names=None):
    """A cryoSPARC particle .cs (+ .csg) of the truth on micrographs `factor` x ours (super-resolution: 2)."""
    rows = [(st, x, y) for st, pos in truth.items() for x, y in pos]
    n = len(rows)
    ny, nx = int(NY * factor), int(NX * factor)
    dt = [("uid", "<u8"), ("location/micrograph_uid", "<u8"), ("location/micrograph_path", "S200"),
          ("location/micrograph_shape", "<u4", (2,)), ("location/center_x_frac", "<f4"), ("location/center_y_frac", "<f4"),
          ("pick_stats/ncc_score", "<f4"), ("blob/shape", "<u4", (2,)), ("blob/psize_A", "<f4")]
    if psize:
        dt.append(("location/micrograph_psize_A", "<f4"))
    a = np.zeros(n, dt)
    a["uid"] = np.arange(1, n + 1)
    a["location/micrograph_path"] = [(names or (lambda st: f"J7/motioncorrected/{12345678901234567890 + STEMS.index(st):020d}"
                                                f"_{st}_patch_aligned_doseweighted.mrc"))(r[0]).encode() for r in rows]
    a["location/micrograph_shape"] = (ny, nx)
    x = np.array([r[1] for r in rows]) * factor
    y = np.array([r[2] for r in rows]) * factor
    if flip:
        y = (ny - 1) - y
    a["location/center_x_frac"] = x / nx
    a["location/center_y_frac"] = y / ny
    a["pick_stats/ncc_score"] = np.linspace(0.1, 0.9, n)
    a["blob/shape"] = (64, 64)
    a["blob/psize_A"] = 1.875
    if psize:
        a["location/micrograph_psize_A"] = APIX / factor
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        np.save(f, a)
    with open(path[:-3] + ".csg", "w", encoding="utf-8") as f:
        f.write("group:\n  name: particles\nresults:\n" + "".join(
            f"  {g}:\n    metafile: '>{os.path.basename(path)}'\n    num_items: {n}\n" for g in ("location", "pick_stats",
                                                                                         "blob")))
    return path


def test_cryosparc_super_resolution_names_and_scores(setup):
    prj, mc, truth, tmp = setup
    cs = _cs(str(tmp / "csA" / "J9" / "particles.cs"), truth, factor=2.0, psize=False)   # v4.4: no psize, shapes
    j = _run(prj, mc, files=cs[:-3] + ".csg")
    s = prj.summary_of(j)
    assert j.status == "finished" and s["matched_by"] == {"normalised": 3}
    assert s["scale"] == pytest.approx(0.5) and s["scale_from"] == "shape" and s["check"]["verdict"] == "confirmed"
    _same(_picks(prj, j), truth, tol=0.01)                  # (float32 fractions)
    z = prj.table(j, "picks").read(["score"])
    assert np.nanmax(z["score"]) == pytest.approx(0.9, abs=1e-3) and s["score"] == "from the file"
    assert s["diameter_a"] == DIAM


def test_mirrored_source_refused_then_right(setup):
    prj, mc, truth, tmp = setup
    cs = _cs(str(tmp / "csB" / "J9" / "particles.cs"), truth, flip=True)
    with pytest.raises(ValueError, match="flip_y yes"):
        _run(prj, mc, files=cs)
    j = _run(prj, mc, files=cs, flip_y=True)
    s = prj.summary_of(j)
    assert s["check"]["verdict"] == "confirmed" and s["mapping"]["flip_y"] is True
    _same(_picks(prj, j), truth, tol=0.01)
    # warn: written as set, with the warning
    jw = _run(prj, mc, files=cs, check="warn")
    assert jw.status == "finished" and any("flip_y yes" in w for w in prj.summary_of(jw)["warnings"])


def test_eman_cryolo_topaz_text(setup):
    prj, mc, truth, tmp = setup
    d = tmp / "per_mic"
    os.makedirs(d)
    box = 64
    for st, pos in truth.items():                            # EMAN: lower-left corners
        np.savetxt(d / f"{st}_DW.box", np.c_[pos - box / 2, np.full((len(pos), 2), box)], fmt="%.3f")
    j = _run(prj, mc, files=str(d))
    assert prj.summary_of(j)["formats"] == {"eman": 3}
    _same(_picks(prj, j), truth)
    c = tmp / "cbox"                                         # crYOLO .cbox (STAR), confidences
    os.makedirs(c)
    for st, pos in truth.items():
        write_star(str(c / f"{st}.cbox"), {"cryolo": pd.DataFrame(dict(
            CoordinateX=pos[:, 0] - 30, CoordinateY=pos[:, 1] - 30, Width=60.0, Height=60.0, Confidence=0.7))})
    jc = _run(prj, mc, files=str(c / "*.cbox"))
    _same(_picks(prj, jc), truth)
    tp = tmp / "topaz.txt"                                   # Topaz: one table, image names without extension
    with open(tp, "w", encoding="utf-8") as f:
        f.write("image_name\tx_coord\ty_coord\tscore\n")
        for st, pos in truth.items():
            for x, y in pos:
                f.write(f"{st}\t{x:.3f}\t{y:.3f}\t1.5\n")
    _same(_picks(prj, _run(prj, mc, files=str(tp))), truth)
    tx = tmp / "plain"                                       # x y per micrograph, named by the file
    os.makedirs(tx)
    for st, pos in truth.items():
        np.savetxt(tx / f"{st}_autopick.txt", pos, fmt="%.3f")
    _same(_picks(prj, _run(prj, mc, files=f"{tx}/*.txt")), truth)


def test_outside_duplicates_and_preview(setup):
    from celeris import importpicks
    prj, mc, truth, tmp = setup
    st0 = STEMS[0]
    extra = np.array([[NX + 40.0, 50.0], truth[st0][0] + 3.0])         # one outside, one duplicate (3 px away)
    rows = [(st, x, y) for st, pos in truth.items() for x, y in pos] + [(st0, x, y) for x, y in extra]
    star = str(tmp / "extra.star")
    write_star(star, {"particles": pd.DataFrame(dict(rlnMicrographName=[r[0] + ".mrc" for r in rows],
                                                     rlnCoordinateX=[r[1] for r in rows],
                                                     rlnCoordinateY=[r[2] for r in rows]))})
    j = _run(prj, mc, files=star, source_apix=APIX, preview=True)
    s = prj.summary_of(j)
    assert j.status == "waiting" and s["outside"] == 1 and s["duplicates_removed"] == 1 and s["scale_from"] == "pixel size"
    assert prj.pick_table(j).empty                            # nothing written in preview
    importpicks.confirm(prj, j)
    assert prj.job(j.id).status == "queued"
    jb.registry()["ImportPicks"].run(prj, prj.job(j.id), log=lambda *a: None)
    assert prj.job(j.id).status == "finished"
    _same(_picks(prj, prj.job(j.id)), truth)
    k = _run(prj, mc, files=star, source_apix=APIX, outside="keep", min_distance_a=1.0, check="off")
    assert prj.summary_of(k)["picks"] == sum(len(p) for p in truth.values()) + 2


def test_round_trip_export_import_extract_review(setup):
    """ExportPicks -> ImportPicks: the same coordinates through cryoSPARC's .cs and RELION's autopick.star; the result
    goes on to Extract and ReviewPicks like any picking job's."""
    prj, mc, truth, tmp = setup
    rows = [dict(rlnMicrographName=f"{st}.mrc", rlnCoordinateX=x + 0.37, rlnCoordinateY=y - 0.21)
            for st, pos in truth.items() for x, y in pos]
    star = str(tmp / "rt.star")
    write_star(star, {"particles": pd.DataFrame(rows)})
    a = _run(prj, mc, files=star, scale=1.0)
    e = jb.new_job(prj, "ExportPicks", {"picks": a.id}, {})
    jb.registry()["ExportPicks"].run(prj, e, log=lambda *x: None)
    es = prj.summary_of(e)
    first = _picks(prj, a)
    for f in (es["files"]["cryosparc_cs"], es["files"]["relion"]):
        b = _run(prj, mc, files=prj.abs(f))
        sb = prj.summary_of(b)
        assert sb["scale"] == pytest.approx(1.0) and sb["picks"] == prj.summary_of(a)["picks"]
        got = _picks(prj, b)
        for st in truth:
            assert got[st] == pytest.approx(first[st], abs=0.01), (f, st)
    # Extract and ReviewPicks take it as a picking job's picks
    from celeris import pipeline as pl
    ex = pl.extract_job(prj, a, pl.ExtractSettings(raw_box=64, dtype="float32"))
    pl.run(prj, [ex], log=lambda *x: None)
    assert len(prj.particles(ex)) == prj.summary_of(a)["picks"]
    rv = jb.new_job(prj, "ReviewPicks", {"picks": a.id}, {})
    assert rv.params["diameter_a"] == DIAM and rv.params["micrographs"] == mc.id
    from celeris.jobinputs import suggest_next
    assert "Extract" in {x["type"] for x in suggest_next(prj, a.id)}


def test_settings_checked_when_made(setup):
    prj, mc, truth, tmp = setup
    with pytest.raises(ValueError, match="files"):
        jb.new_job(prj, "ImportPicks", {"micrographs": mc.id}, {})
    with pytest.raises(ValueError, match="check"):
        jb.new_job(prj, "ImportPicks", {"micrographs": mc.id}, dict(files=str(tmp / "rt.star"), check="maybe"))
    with pytest.raises(ValueError, match="name_regex"):
        jb.new_job(prj, "ImportPicks", {"micrographs": mc.id}, dict(files=str(tmp / "rt.star"), name_regex="(["))
    with pytest.raises(ValueError, match="nothing at"):
        jb.new_job(prj, "ImportPicks", {"micrographs": mc.id}, dict(files=str(tmp / "none*.star")))
    amb = str(tmp / "amb.star")                              # no name in the file matches: refused, names shown
    write_star(amb, {"particles": pd.DataFrame(dict(rlnMicrographName=["elsewhere_001.mrc"], rlnCoordinateX=[10.0],
                                                    rlnCoordinateY=[10.0]))})
    with pytest.raises(ValueError, match="no micrograph name"):
        _run(prj, mc, files=amb)


# ------------------------------------------------------------------------------------------- name matching, collisions
def test_stem_level_needs_whole_parts_and_source_collisions_refused():
    ours = _mics(["grid2_mic_00010"])
    m = ip.match_names(["grid2_mic_0001.mrc", "prefix_grid2_mic_00010_extra.mrc"], ours)
    assert m["unmatched"] == ["grid2_mic_0001.mrc"]                          # not inside mic_00010
    assert m["matched"] == {"prefix_grid2_mic_00010_extra.mrc": 0} and not m["collisions"]
    assert not ip._inside("grid1_mic_0001", "prefix_grid1_mic_00012_extra") and ip._inside("mic_0001", "x_mic_0001.y")
    # one file name in two folders, or two different names, on one of ours: refused (versions of one name are fine)
    two = _mics(["mic_0001"])
    m2 = ip.match_names(["set1/mic_0001.mrc", "set2/mic_0001.mrc"], two)
    assert m2["collisions"] == {0: ["set1/mic_0001.mrc", "set2/mic_0001.mrc"]}
    m3 = ip.match_names(["a/mic_0001.mrc", "a/mic_0001_DW.mrc", "b/x_mic_0001.star"], two)
    assert m3["collisions"] == {0: ["a/mic_0001.mrc", "a/mic_0001_DW.mrc", "b/x_mic_0001.star"]}
    assert not ip.match_names(["a/mic_0001.mrc", "a/mic_0001_DW.mrc"], two)["collisions"]
    # name_regex is searched in the whole name: a folder can be the key
    m4 = ip.match_names(["runs/sq07/img.mrc"], _mics(["sq07_img", "sq08_img"]), regex=r"(sq\d+)")
    assert m4["matched"] == {"runs/sq07/img.mrc": 0}


def test_collisions_refused_by_the_job(setup):
    prj, mc, truth, tmp = setup
    st = STEMS[0]
    x, y = truth[st][0]
    star = str(tmp / "coll.star")
    write_star(star, {"particles": pd.DataFrame(dict(rlnMicrographName=[f"set1/{st}.mrc", f"set2/{st}.mrc"],
                                                     rlnCoordinateX=[x, x], rlnCoordinateY=[y, y]))})
    with pytest.raises(ValueError, match="names of different micrographs"):
        _run(prj, mc, files=star)


def test_no_extent_scaling_and_transpose(setup):
    prj, mc, truth, tmp = setup
    # clustered picks without a shape or pixel size: scale 1 assumed (an extent rule gave 4 here)
    st = STEMS[1]
    pos = truth[st][(truth[st][:, 0] < 0.4 * NX) & (truth[st][:, 1] < 0.4 * NY)]
    star = str(tmp / "clustered.star")
    write_star(star, {"particles": pd.DataFrame(dict(rlnMicrographName=[f"{st}.mrc"] * len(pos),
                                                     rlnCoordinateX=pos[:, 0], rlnCoordinateY=pos[:, 1]))})
    j = _run(prj, mc, files=star, check="off")
    s = prj.summary_of(j)
    assert s["scale"] == pytest.approx(1.0) and any("only part of the micrographs" in w for w in s["warnings"])
    _same({st: _picks(prj, j)[st]}, {st: pos})
    # coordinates beyond the micrographs at scale 1 (2x super-resolution, nothing in the file): refused, never guessed
    big = str(tmp / "big.star")
    rows = [(st_, 2 * x, 2 * y) for st_, p in truth.items() for x, y in p]
    write_star(big, {"particles": pd.DataFrame(dict(rlnMicrographName=[r[0] + ".mrc" for r in rows],
                                                    rlnCoordinateX=[r[1] for r in rows], rlnCoordinateY=[r[2] for r in rows]))})
    with pytest.raises(ValueError, match="give scale"):
        _run(prj, mc, files=big)
    assert prj.summary_of(_run(prj, mc, files=big, scale=0.5))["picks"] == sum(len(p) for p in truth.values())
    # x and y swapped in the file: as read they reach beyond the height (refused), transposed they are right
    sw = str(tmp / "swapped.star")
    rows = [(st_, y, x) for st_, p in truth.items() for x, y in p]
    write_star(sw, {"particles": pd.DataFrame(dict(rlnMicrographName=[r[0] + ".mrc" for r in rows],
                                                   rlnCoordinateX=[r[1] for r in rows], rlnCoordinateY=[r[2] for r in rows]))})
    with pytest.raises(ValueError, match="give scale"):
        _run(prj, mc, files=sw)
    jt = _run(prj, mc, files=sw, transpose=True)
    assert prj.summary_of(jt)["scale"] == pytest.approx(1.0)
    _same(_picks(prj, jt), truth)


def test_confirm_is_atomic_and_reuses_the_check(setup, monkeypatch):
    from celeris import importpicks
    prj, mc, truth, tmp = setup
    cs = _cs(str(tmp / "csC" / "J9" / "particles.cs"), truth)
    j = _run(prj, mc, files=cs, preview=True)
    assert j.status == "waiting" and prj.summary_of(j)["check"]["key"]
    prj.set_status(prj.job(j.id), "running")                  # a queue started it meanwhile: refused, left as it is
    with pytest.raises(ValueError, match="running"):
        importpicks.confirm(prj, j)
    assert prj.job(j.id).status == "running" and not prj.job(j.id).params.get("confirmed")
    prj.set_status(prj.job(j.id), "waiting")
    importpicks.confirm(prj, j)
    with pytest.raises(ValueError):                           # a second Write the picks: refused
        importpicks.confirm(prj, j)
    assert prj.job(j.id).status == "queued" and prj.job(j.id).params["confirmed"] is True

    def no_check(*a, **k):
        raise AssertionError("the check ran again")
    monkeypatch.setattr(importpicks, "check_orientation", no_check)
    jb.registry()["ImportPicks"].run(prj, prj.job(j.id), log=lambda *a: None)
    assert prj.job(j.id).status == "finished" and prj.summary_of(j)["check"]["verdict"] == "confirmed"
    _same(_picks(prj, prj.job(j.id)), truth, tol=0.01)


def test_check_reads_few_files_without_previews(setup, monkeypatch):
    from celeris import importpicks
    prj, mc, truth, tmp = setup
    monkeypatch.setattr(importpicks, "CHECK_MAX", (500, 1))   # (no previews in this project: files only)
    cs = _cs(str(tmp / "csD" / "J9" / "particles.cs"), truth)
    s = prj.summary_of(_run(prj, mc, files=cs, check="warn"))
    assert s["check"]["files_read"] == 1 and s["check"]["skipped"] == 2 and s["check"]["micrographs"] == 1


# ------------------------------------------------------------------------------------------- edge cases (1)
def test_collisions_across_name_versions_in_two_folders():
    m = ip.match_names(["set1/mic_0001.mrc", "set2/mic_0001_DW.mrc"], _mics(["mic_0001"]))
    assert m["collisions"] == {0: ["set1/mic_0001.mrc", "set2/mic_0001_DW.mrc"]}
    assert not ip.match_names(["set1/mic_0001.mrc", "set1/mic_0001_DW.mrc"], _mics(["mic_0001"]))["collisions"]


def test_longest_stem_among_many_micrographs():
    """Every part of the right name is common (in > 50 micrographs): the longest whole-part match still wins."""
    names = [f"grid{g}_mic_0001" for g in range(1, 61)] + [f"grid2_mic_{i:04d}" for i in range(2, 62)] + ["short001"]
    m = ip.match_names(["prefix_short001_grid2_mic_0001.mrc"], _mics(names))
    assert {k: names[v] for k, v in m["matched"].items()} == {"prefix_short001_grid2_mic_0001.mrc": "grid2_mic_0001"}
    # two of ours equally long inside the source's name: ambiguous, not matched
    m2 = ip.match_names(["grid1_mic_0001_grid3_mic_0001.mrc"], _mics(names))
    assert not m2["matched"] and len(m2["ambiguous"]["grid1_mic_0001_grid3_mic_0001.mrc"]) == 2


def test_name_regex_sees_folders_on_both_sides():
    ours = _mics(["mic_0001_x", "mic_0001_y"])
    ours["meta"] = ['{"source_name": "set1/mic_0001.mrc"}', '{"source_name": "set2/mic_0001.mrc"}']
    m = ip.match_names(["set2/mic_0001.mrc", "set1/mic_0001.mrc"], ours, regex=r"(set\d+/mic_\d+)")
    assert m["matched"] == {"set1/mic_0001.mrc": 0, "set2/mic_0001.mrc": 1}


def test_check_redone_when_a_listed_coordinate_file_changed(setup, monkeypatch):
    """The check of a preview is reused only for the same mapped picks: a coordinate file an autopick.star lists,
    changed after the preview, makes Write the picks check again (the files given are the same)."""
    from celeris import importpicks
    prj, mc, truth, tmp = setup
    d = tmp / "ap"
    os.makedirs(d / "coords")
    ent = []
    for st, pos in truth.items():
        cp = str(d / "coords" / f"{st}_autopick.star")
        write_star(cp, {"": pd.DataFrame(dict(rlnCoordinateX=pos[:, 0], rlnCoordinateY=pos[:, 1]))})
        ent.append(dict(rlnMicrographName=f"{st}.mrc", rlnMicrographCoordinates=cp))
    ap = str(d / "autopick.star")
    write_star(ap, {"coordinate_files": pd.DataFrame(ent)})
    j = _run(prj, mc, files=ap, preview=True)
    key = prj.summary_of(j)["check"]["key"]
    st, pos = STEMS[0], truth[STEMS[0]]                     # mirrored in one listed file only
    write_star(ent[0]["rlnMicrographCoordinates"], {"": pd.DataFrame(dict(rlnCoordinateX=pos[:, 0],
                                                                         rlnCoordinateY=NY - 1 - pos[:, 1]))})
    importpicks.confirm(prj, j)
    calls = []
    real = importpicks.check_orientation
    monkeypatch.setattr(importpicks, "check_orientation", lambda *a, **k: calls.append(1) or real(*a, **k))
    jb.registry()["ImportPicks"].run(prj, prj.job(j.id), log=lambda *a: None)
    assert calls == [1] and prj.summary_of(j)["check"]["key"] != key


# ------------------------------------------------------------------------------------------- edge cases (2)
def test_separator_edges_kept():
    """Keys that start or end with a separator are contained as written (mic_0001_ in prefix_mic_0001__tail)."""
    m = ip.match_names(["prefix_mic_0001__tail.mrc"], _mics(["mic_0001_", "mic_0001"]))
    assert m["matched"] == {"prefix_mic_0001__tail.mrc": 0}
    assert ip.match_names(["prefix_mic_0001__tail.mrc"], _mics(["mic_0001_"]))["matched"] == {"prefix_mic_0001__tail.mrc": 0}
    assert ip._inside("mic_0001_", "x_mic_0001__y") and not ip._inside("mic_0001", "mic_00012")
    assert ip._inside("_mic_0001", "a__mic_0001") and not ip._inside("_mic_0001", "a_mic_0001")


def _brute(sources, ours):
    """The stem level by exhaustive boundary-safe containment over every one of our keys (the reference)."""
    keys = [{ip.norm_name(n) for n in ns} for ns in ip._our_names(ours)]
    ok = lambda t: len(t) >= 8 and any(ch.isdigit() for ch in t)      # noqa: E731
    out = {}
    for n in sources:
        ks = ip.norm_name(n)
        hits = [(len(ks), i) for i, kk in enumerate(keys) for k in kk if ok(ks) and ip._inside(ks, k)]
        hits += [(len(k), i) for i, kk in enumerate(keys) for k in kk if ok(k) and ip._inside(k, ks)]
        best = max((h[0] for h in hits), default=0)
        rows = {i for ov, i in hits if ov == best}
        out[n] = ("match", next(iter(rows))) if len(rows) == 1 else ("ambiguous", sorted(rows)) if rows else ("none",)
    return out


def test_stem_level_equals_exhaustive_containment():
    """1,000 seeded sources against 300 micrographs: the indexed stem level gives what exhaustive containment gives
    (separators at the edges, shared parts, ties), and _inside equals the regex definition."""
    rng = np.random.default_rng(11)
    parts = ["grid1", "grid2", "mic", "0001", "0012", "00012", "sq07", "x", "a", "foil3", "12", "data"]
    seps = ["_", "-", ".", "__"]

    def name():
        k = int(rng.integers(1, 6))
        s = "".join(parts[int(rng.integers(len(parts)))] + seps[int(rng.integers(len(seps)))] for _ in range(k))
        s = s[:-1] if rng.random() < 0.7 else s                  # (some end with a separator)
        return ("_" + s) if rng.random() < 0.1 else s
    ours = list(dict.fromkeys(name() for _ in range(400)))[:300]
    mics = pd.DataFrame(dict(stem=ours, path=[f"data/002/Micrographs/m{i}.mrc" for i in range(len(ours))],
                             meta=["{}"] * len(ours)))
    sources = [f"run/{name()}.mrc" for _ in range(1000)]
    want = _brute(sources, mics)
    m, lv, amb = {}, {}, {}
    left = ip._stem_match(list(dict.fromkeys(sources)), ip._our_names(mics), m, lv, amb)
    got = {n: ("match", m[n]) if n in m else ("ambiguous", amb[n]) if n in amb else ("none",) for n in sources}
    assert got == want
    assert set(left) == {n for n, v in want.items() if v[0] != "match"}
    import re
    for _ in range(1000):
        a, b = name(), name() + seps[int(rng.integers(len(seps)))] + name()
        assert ip._inside(a, b) == (a == b or re.search(rf"(?:^|{ip._SEP}){re.escape(a)}(?:$|{ip._SEP})", b) is not None)


def test_stem_level_is_linear():
    """10,000 long names (20 parts, ~140 characters, one unique part each): the index and one lookup per source stay
    small and fast (the index of every run of parts took 2.2 s and 521 MiB here)."""
    import time
    import tracemalloc
    common = "_".join(f"part{i:02d}x" for i in range(19))
    ours = [f"{common}_mic{i:05d}" for i in range(10000)]
    mics = pd.DataFrame(dict(stem=ours, path=[f"data/002/Micrographs/{n}.mrc" for n in ours], meta=["{}"] * len(ours)))
    sources = [f"pre_{n}_post.mrc" for n in ours[:200]] + ["pre_part03x_part04x_zz9.mrc"] + [
        f"part{j:02d}x_part{j + 1:02d}x.mrc" for j in range(18)]          # (each inside all 10,000: ambiguous)
    tracemalloc.start()
    t0 = time.perf_counter()
    m, lv, amb = {}, {}, {}
    ip._stem_match(sources, ip._our_names(mics), m, lv, amb)
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert all(m[s] == i for i, s in enumerate(sources[:200]))
    assert all(len(amb[s]) == 10000 for s in sources[201:]) and len(amb) == 18
    assert dt < 10 and peak < 150 * 2 ** 20, (dt, peak / 2 ** 20)


def test_extract_and_recentre_outside_and_duplicates(setup):
    """Picks kept outside their micrograph (outside "keep") are not extracted - counted, with a warning - instead of
    indexing past the micrograph (a CUDA device-side assert); the picks job's min_distance_a is the duplicate distance
    of its particles in Extract too. Re-centring at the default dedup_a uses that distance (jobs.duplicate_distance);
    a job made before settings version 3 keeps half the pick diameter; an aligned centre moved off the micrograph is
    not cut."""
    from celeris import pipeline as pl
    prj, mc, truth, tmp = setup
    st0 = STEMS[0]
    extra = np.array([[NX + 40.0, 50.0], [40.0, NY + 30.0], truth[st0][0] + 3.0])   # two outside, one 6 A away
    rows = [(st, x, y) for st, pos in truth.items() for x, y in pos] + [(st0, x, y) for x, y in extra]
    star = str(tmp / "outside.star")
    write_star(star, {"particles": pd.DataFrame(dict(rlnMicrographName=[r[0] + ".mrc" for r in rows],
                                                     rlnCoordinateX=[r[1] for r in rows],
                                                     rlnCoordinateY=[r[2] for r in rows]))})
    k = _run(prj, mc, files=star, source_apix=APIX, outside="keep", min_distance_a=1.0, check="off")
    n_true = sum(len(p) for p in truth.values())
    assert prj.summary_of(k)["picks"] == n_true + 3
    ex = pl.extract_job(prj, k, pl.ExtractSettings(raw_box=64, dtype="float32"))
    pl.run(prj, [ex], log=lambda *x: None)
    s = prj.summary_of(prj.job(ex.id))
    assert len(prj.particles(ex)) == n_true + 1                  # the pair 6 A apart kept (min_distance_a 1 A)
    assert s["outside_micrograph"] == 2 and s["duplicates_removed"] == 0
    assert any("2 picks lie outside their micrograph" in w for w in s.get("warnings", []))
    # an alignment moving one particle off its micrograph (as VolumeTools move_poses holds poses)
    e = prj.particles(ex)
    n = len(e)
    sx = np.zeros(n, np.float32)
    off = int(np.argmin(e["x_a"].to_numpy()))
    sx[off] = -float(e["x_a"].iloc[off]) - 20.0
    z = np.zeros(n, np.float32)
    vt = prj.new_job("VolumeTools", dict(operation="crop_pad", particles=ex.id, aligned_to=ex.id), [ex], "moved")
    prj.table(vt, "particles").write(dict(uid=e["uid"].to_numpy(), rot=z, tilt=z, psi=z, shift_x_a=sx, shift_y_a=z,
                                          half=(np.arange(n) % 2 + 1).astype(np.int8)), e["movie_id"].to_numpy())
    prj.set_status(vt, "finished", {})
    rc = jb.new_job(prj, "Extract", dict(picks=vt.id), dict(raw_box=64, dtype="float32"))
    old = jb.new_job(prj, "Extract", dict(picks=vt.id), dict(raw_box=64, dtype="float32"))
    prj.update_params(old, settings_version=2)                   # made before version 3: as it ran then
    for j in (rc, old):                                          # (one Extract per run: a chain)
        pl.run(prj, [prj.job(j.id)], log=lambda *x: None)
    assert len(prj.particles(rc)) == n - 1                       # off the micrograph; the 6 A pair kept (1 A)
    assert prj.summary_of(prj.job(rc.id))["outside_micrograph"] == 1
    assert len(prj.particles(old)) == n - 2                      # ... and one of the pair (half the diameter, 40 A)
    from celeris.jobspec import settings_of
    assert settings_of(prj.job(old.id), pl.ExtractSettings).dedup_a == pl.DEDUP_PICK_HALF


def test_contrast_warning_names_the_other_polarity():
    """The opposite-contrast verdict always said the picks were brighter and suggested dark no - also with dark no
    already set (bright particles), where the picks are darker and the setting to try is dark yes."""
    chk = dict(scores=[dict(name="as set", z=-4.0)], used="as set", best="as set", verdict="contrast", micrographs=3)
    lvl, txt = ip.check_message(chk, ip.ImportPicksSettings(files="x", dark=True), 100.0)
    assert lvl == "warn" and "brighter" in txt and "set dark no" in txt
    lvl, txt = ip.check_message(chk, ip.ImportPicksSettings(files="x", dark=False), 100.0)
    assert lvl == "warn" and "darker" in txt and "set dark yes" in txt and "set dark no" not in txt


def test_recenter_refused_when_shifts_have_no_pixel_size(setup):
    """RELION 3.0 rlnOriginX / Y (particle-image pixels) without an image pixel size gave NaN shifts: with recenter
    every pick was dropped as outside (outside keep: NaN centres written). Refused now, saying why; without recenter
    the coordinates import as they are."""
    prj, mc, truth, tmp = setup
    rows = [dict(rlnMicrographName=f"MotionCorr/job002/Movies/{st}.mrc", rlnCoordinateX=x, rlnCoordinateY=y,
                 rlnOriginX=2.0, rlnOriginY=-3.0) for st, pos in truth.items() for x, y in pos]
    star = str(tmp / "particles30.star")
    write_star(star, {"particles": pd.DataFrame(rows)})
    with pytest.raises(ValueError, match="recenter"):
        _run(prj, mc, files=star, recenter=True, check="off")
    j = _run(prj, mc, files=star, check="off")
    assert j.status == "finished"
    _same(_picks(prj, j), truth)


def test_the_automatic_diameter_rule_is_what_the_help_says(setup):
    """Without a diameter or a sample, an EMAN .box gives its box width (not 2 / 3 of it, as the help said for every
    source); a particle box with images (cryoSPARC / RELION) gives 2 / 3 of it. The help names both."""
    from celeris import importpicks as ip, uimeta
    s = ip.ImportPicksSettings()
    d, why = ip._diameter(setup[0], s, dict(box_a=[], box_a_px=[90.0]), 1.0, 2.0)
    assert d == 180.0 and why == "the source's box size"
    d, why = ip._diameter(setup[0], s, dict(box_a=[180.0], box_a_px=[]), 1.0, 2.0)
    assert d == 120.0
    import inspect
    wiki = os.path.join(os.path.dirname(ip.__file__), "..", "docs", "wiki", "importpicks.md")
    ui = inspect.getsource(uimeta).split('"diameter_a": B("Particle diameter (Å)", "Used for the extraction box', 1)[1][:400]
    for text in (inspect.getsource(ip.ImportPicksSettings), open(wiki, encoding="utf-8").read(), ui):
        assert "box width of an EMAN / crYOLO" in " ".join(text.replace('"', " ").replace("#", " ").split())
