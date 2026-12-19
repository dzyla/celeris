# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ImportMicrographs (importmics.py) and ExportPicks (exportpicks.py) on synthetic micrographs with fake cryoSPARC
exposures (.cs / .csg) and a fake RELION micrographs_ctf.star: the CTF taken from the file (matched by name, phase
shift kept for the particles), micrographs read where they are (or copied; TIFF written as MRC), movies / truncated
files left out, the made MotionCtf job used as any other (micrograph panel, suggestions, Pick, Extract), Polish
refused, and the picks exported for RELION and cryoSPARC in micrograph pixels. A few seconds on the CPU
(CELERIS_DEVICE=cpu) or a GPU.

    pytest -q tests/test_import_micrographs.py
"""
import json
import os

import mrcfile
import numpy as np
import pandas as pd
import pytest

from celeris import gpu
from celeris import importmics as im
from celeris import jobs as jb
from celeris import pipeline as pl
from celeris.project import Project
from celeris.star import read_star, write_star

APIX, DIAM = 2.0, 80.0
DEFOCUS = {0: (15000.0, 14000.0, 30.0), 1: (20000.0, 19500.0, 120.0), 2: (25000.0, 24000.0, 75.0)}


def _micrograph(rng, ny, nx, n=10):
    """Dark particles on noise (cryo contrast)."""
    yy, xx = np.mgrid[:ny, :nx]
    img = np.zeros((ny, nx), np.float32)
    s = DIAM / APIX / 4
    pos = []
    while len(pos) < n:
        p = rng.uniform(DIAM / APIX, [nx - DIAM / APIX, ny - DIAM / APIX])
        if all(np.hypot(*(p - q)) > 1.4 * DIAM / APIX for q in pos):
            pos.append(p)
    for x, y in pos:
        img -= 1.5 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return img + rng.standard_normal(img.shape).astype(np.float32)


def _write(path, a, apix=APIX):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(np.asarray(a, np.float32))
        f.voxel_size = apix


def _cs_project(tmp_path, phase=True):
    """A fake cryoSPARC project: J1/imported/<uid>_micN.mrc (the files), J2's exposures .cs + .csg with their CTF;
    the same micrographs as plain files elsewhere (micN_patch_aligned_doseweighted.mrc), a 3-frame movie and a
    truncated file beside them."""
    rng = np.random.default_rng(0)
    csdir, raw = tmp_path / "CS-proj", tmp_path / "raw"
    names = []
    for i in range(3):
        a = _micrograph(rng, 320, 384)
        _write(str(raw / f"mic{i}_patch_aligned_doseweighted.mrc"), a)
        rel = f"J1/imported/{1000000000 + i:019d}_mic{i}_patch_aligned_doseweighted.mrc"
        os.makedirs(os.path.dirname(csdir / rel), exist_ok=True)
        os.symlink(raw / f"mic{i}_patch_aligned_doseweighted.mrc", csdir / rel)
        names.append(rel)
    _write(str(raw / "movie3.mrc"), rng.standard_normal((3, 64, 64)).astype(np.float32))
    _write(str(raw / "short4.mrc"), rng.standard_normal((64, 64)).astype(np.float32))
    with open(raw / "short4.mrc", "r+b") as f:                      # truncated: shorter than its header
        f.truncate(1024 + 64 * 32 * 4)
    n = len(names)
    dt = [("uid", "<u8"), ("micrograph_blob/path", "S120"), ("micrograph_blob/psize_A", "<f4"),
          ("micrograph_blob/shape", "<u4", (2,)), ("ctf/accel_kv", "<f4"), ("ctf/cs_mm", "<f4"),
          ("ctf/amp_contrast", "<f4"), ("ctf/df1_A", "<f4"), ("ctf/df2_A", "<f4"), ("ctf/df_angle_rad", "<f4"),
          ("ctf/phase_shift_rad", "<f4"), ("ctf_stats/ctf_fit_to_A", "<f4"), ("ctf_stats/cross_corr_ctffind4", "<f4")]
    a = np.zeros(n, dt)
    a["uid"] = [111 + i for i in range(n)]
    a["micrograph_blob/path"] = [x.encode() for x in names]
    a["micrograph_blob/psize_A"] = APIX
    a["micrograph_blob/shape"] = (320, 384)
    a["ctf/accel_kv"], a["ctf/cs_mm"], a["ctf/amp_contrast"] = 200.0, 1.4, 0.07
    a["ctf/df1_A"] = [DEFOCUS[i][0] for i in range(n)]
    a["ctf/df2_A"] = [DEFOCUS[i][1] for i in range(n)]
    a["ctf/df_angle_rad"] = [np.radians(DEFOCUS[i][2]) for i in range(n)]
    a["ctf/phase_shift_rad"] = [np.radians(90.0 if phase else 0.0)] * n
    a["ctf_stats/ctf_fit_to_A"] = [4.0, 5.0, 6.0]
    a["ctf_stats/cross_corr_ctffind4"] = 0.1
    os.makedirs(csdir / "J2", exist_ok=True)
    cs = str(csdir / "J2" / "J2_exposures.cs")
    with open(cs, "wb") as f:
        np.save(f, a)
    with open(csdir / "J2" / "J2_exposures.csg", "w", encoding="utf-8") as f:
        f.write("group:\n  name: exposures\nresults:\n" + "".join(
            f"  {g}:\n    metafile: '>J2_exposures.cs'\n    num_items: {n}\n" for g in ("micrograph_blob", "ctf", "ctf_stats")))
    return str(csdir), str(raw), cs


def _run(prj, t, inputs=None, **settings):
    j = jb.new_job(prj, t, inputs or {}, settings)
    jb.registry()[t].run(prj, j, log=lambda *a: None)
    return prj.job(j.id)


def test_names_match_across_programs():
    files = ["/x/mic1_patch_aligned_doseweighted.mrc", "/x/mic2_DW.mrc", "/x/other.mrc"]
    t = pd.DataFrame(dict(path=["/cs/J1/imported/012345678901234567_mic1_patch_aligned_doseweighted.mrc",
                                "/r/MotionCorr/mic2.mrc"]))
    pos, left = im.match(files, t)
    assert pos == {files[0]: 0, files[1]: 1} and left == ["/x/other.mrc"]
    # a date at the start of a name is not cryoSPARC's uid (RELION tutorial names against cryoSPARC's)
    t3 = pd.DataFrame(dict(path=["/cs/J84/imported/000840249691046324013_20170629_00021_frameImage.mrc"]))
    assert im.match(["/r/20170629_00021_frameImage.mrc"], t3)[0] == {"/r/20170629_00021_frameImage.mrc": 0}
    # a name two rows share is matched only at a stricter level
    t2 = pd.DataFrame(dict(path=["/a/mic1.mrc", "/b/mic1_DW.mrc"]))
    pos, left = im.match(["/c/mic1_DW.mrc"], t2)
    assert pos == {"/c/mic1_DW.mrc": 1}


def test_readers(tmp_path):
    csdir, raw, cs = _cs_project(tmp_path)
    for f in (cs, cs[:-3] + ".csg"):
        t, opt = im.read_cryosparc(f)
        assert len(t) == 3 and opt == pytest.approx(dict(kv=200.0, cs_mm=1.4, amp_contrast=0.07))
        assert t["defocus_u"].tolist() == [15000.0, 20000.0, 25000.0]
        assert t["angle"].to_numpy() == pytest.approx([30.0, 120.0, 75.0], abs=1e-3)
        assert t["phase_shift_deg"].to_numpy() == pytest.approx(90.0, abs=1e-3)
        assert all(os.path.exists(p) for p in t["path"])      # project folder found above J2/
    rows = np.load(cs)
    without_phase = rows[[k for k in rows.dtype.names if k != "ctf/phase_shift_rad"]]
    with open(cs, "wb") as stream:
        np.save(stream, without_phase)
    assert im.read_cryosparc(cs)[0]["phase_shift_deg"].isna().all()
    star = str(tmp_path / "rl" / "CtfFind" / "job003" / "micrographs_ctf.star")
    os.makedirs(os.path.dirname(star))
    write_star(star, {"optics": pd.DataFrame(dict(rlnOpticsGroupName=["g1"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                                                  rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1],
                                                  rlnMicrographPixelSize=[1.06])),
                      "micrographs": pd.DataFrame(dict(rlnMicrographName=["MotionCorr/job002/a.mrc"], rlnOpticsGroup=[1],
                                                       rlnDefocusU=[12000.0], rlnDefocusV=[11000.0],
                                                       rlnDefocusAngle=[200.0], rlnCtfMaxResolution=[3.5]))})
    os.makedirs(tmp_path / "rl" / "MotionCorr" / "job002")
    _write(str(tmp_path / "rl" / "MotionCorr" / "job002" / "a.mrc"), np.zeros((32, 32)))
    t, opt = im.read_relion(star)
    assert opt == dict(kv=300.0, cs_mm=2.7, amp_contrast=0.1) and t["apix"].iloc[0] == pytest.approx(1.06)
    assert t["angle"].iloc[0] == pytest.approx(20.0) and os.path.exists(t["path"].iloc[0])
    assert t["phase_shift_deg"].isna().all()
    blocks = read_star(star)
    blocks["micrographs"]["rlnPhaseShift"] = 0.
    write_star(star, blocks)
    assert im.read_relion(star)[0]["phase_shift_deg"].tolist() == [0.]


def test_ctf_file_away_from_its_project(tmp_path):
    """A CTF file copied away from its cryoSPARC / RELION project (its relative paths name no file above it), with the
    micrograph files given: read and matched by name. The project folder search raised "cannot find ... give
    project_dir" before, though given files never need it; and only the first name was tried, so a first micrograph
    deleted since failed the whole file."""
    import shutil
    csdir, raw, cs = _cs_project(tmp_path)
    lone = tmp_path / "elsewhere"
    lone.mkdir()
    shutil.copy(cs, lone / "J2_exposures.cs")
    t, _ = im.read_cryosparc(str(lone / "J2_exposures.cs"))
    assert len(t) == 3 and not any(os.path.exists(p) for p in t["path"])
    files = im.micrograph_paths(raw)
    pos, left = im.match(files, t)
    assert len(pos) == 3 and all(os.path.basename(f).startswith("mic") for f in pos)
    os.remove(os.path.join(csdir, t["name"].iloc[0]))            # the first micrograph gone from the project
    t2, _ = im.read_cryosparc(cs)
    assert [os.path.exists(p) for p in t2["path"]] == [False, True, True]


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_cryosparc_ctf_through_pick_extract_export(tmp_path):
    csdir, raw, cs = _cs_project(tmp_path)
    prj = Project(str(tmp_path / "prj"))
    j = _run(prj, "ImportMicrographs", ctf="cryosparc", ctf_file=cs[:-3] + ".csg", micrographs=raw)
    s = prj.summary_of(j)
    assert j.status == "finished" and s["micrographs"] == 3 and s["matched"] == 3
    w = " ".join(s["warnings"])
    assert "movie3" in w or "no CTF" in w                 # the movie has no row: left out, named
    mc = prj.job(j.params["micrographs_job"])
    assert mc.type == "MotionCtf" and mc.params["kv"] == 200.0 and mc.params["amp_contrast"] == pytest.approx(0.07)
    mi = prj.micrographs(mc).sort_values("movie_id")
    stems = [os.path.basename(p).split("_patch")[0] for p in mi["path"]]
    for r, st in zip(mi.itertuples(), stems):
        du, dv, an = DEFOCUS[int(st[-1])]
        assert (r.defocus_u, r.defocus_v) == pytest.approx((du, dv)) and r.defocus_angle == pytest.approx(an, abs=1e-3)
        assert os.path.realpath(prj.abs(r.path)).startswith(os.path.realpath(raw))     # read in place
        assert (r.ny, r.nx) == (320, 384) and r.apix == pytest.approx(APIX)
        m = json.loads(r.meta)
        assert m["source_name"].startswith("J1/imported/") and m["phase_shift_deg"] == pytest.approx(90.0, abs=1e-3)
    assert not os.path.exists(os.path.join(prj.root, "data", f"{mc.id:03d}", "Micrographs"))
    # every consumer takes it as a MotionCtf job: the panel, the next steps, Polish refused, Pick / Extract
    from celeris import micview
    from celeris.jobinputs import suggest_next
    assert micview._mc_job(prj, j).id == mc.id
    assert {"Pick", "Curate"} <= {x["type"] for x in suggest_next(prj, j.id)}
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, blob_shape="disk", region_filter=False))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(raw_box=64, dtype="float32"))
    pl.run(prj, [pk, ex], log=lambda *a: None)
    p = prj.particles(ex)
    assert len(p) > 10 and p["phase_shift"].to_numpy() == pytest.approx(90.0, abs=1e-3)
    from celeris.polish import movies_missing
    assert "Polish needs the movies" in movies_missing(prj, ex)
    assert "ExportPicks" in {x["type"] for x in suggest_next(prj, pk.id)}
    # picks back to cryoSPARC / RELION: micrograph pixels, cryoSPARC's names
    e = _run(prj, "ExportPicks", {"picks": pk.id})
    es = prj.summary_of(e)
    assert es["names"] == "source" and es["picks"] == len(p)
    t = read_star(prj.abs(es["files"]["cryosparc"]))["particles"]
    assert set(t["rlnMicrographName"]) <= {json.loads(m)["source_name"] for m in mi["meta"]}
    first = mi.iloc[0]
    z = prj.picks(pk, int(first.movie_id))
    mine = t[t["rlnMicrographName"] == json.loads(first.meta)["source_name"]]
    assert np.sort(mine["rlnCoordinateX"].astype(float).to_numpy()) == pytest.approx(
        np.sort(z["xy_a"][z["keep"], 0] / APIX), abs=0.01)
    a = np.load(prj.abs(es["files"]["cryosparc_cs"]))
    assert len(a) == len(p) and set(a["location/micrograph_uid"]) <= {111, 112, 113}
    assert (a["location/center_x_frac"] < 1).all() and (a["location/micrograph_shape"] == (320, 384)).all()
    rel = read_star(prj.abs(es["files"]["relion"]))["coordinate_files"]
    assert len(rel) == len(set(p["movie_id"])) and all(os.path.exists(c) for c in rel["rlnMicrographCoordinates"])
    mcs = read_star(prj.abs(es["files"]["relion_micrographs"]))
    assert "rlnPhaseShift" in mcs["micrographs"] and float(mcs["optics"]["rlnVoltage"].iloc[0]) == 200.0
    assert all(os.path.isabs(n) for n in mcs["micrographs"]["rlnMicrographName"])   # cryoSPARC names mean nothing to RELION
    assert "IMPORT.txt" in os.listdir(prj.abs(es["folder"]))


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_files_from_the_ctf_file_copied_tiff_and_no_ctf(tmp_path):
    csdir, raw, cs = _cs_project(tmp_path, phase=False)
    prj = Project(str(tmp_path / "prj"))
    j = _run(prj, "ImportMicrographs", ctf="cryosparc", ctf_file=cs, copy_micrographs=True)   # files the .cs names
    mc = prj.job(j.params["micrographs_job"])
    assert prj.summary_of(j)["micrographs"] == 3 and not mc.params.get("phase_shift") and not mc.params.get("imported")
    mi = prj.micrographs(mc)
    assert all(p.startswith(f"data/{mc.id:03d}/Micrographs/") for p in mi["path"])     # copied into the project
    # TIFF images and no CTF: written as MRC, defocus 0, nothing fitted
    import tifffile
    tdir = tmp_path / "tif"
    os.makedirs(tdir)
    rng = np.random.default_rng(1)
    for i in range(2):
        tifffile.imwrite(str(tdir / f"t{i}.tif"), _micrograph(rng, 256, 256, 6))
    j2 = _run(prj, "ImportMicrographs", ctf="none", micrographs=str(tdir), apix=APIX, stain=True)
    mc2 = prj.job(j2.params["micrographs_job"])
    mi2 = prj.micrographs(mc2)
    assert len(mi2) == 2 and (mi2["defocus_u"] == 0).all() and all(p.endswith(".mrc") for p in mi2["path"])
    assert pl.optics_of(prj, mc2).no_ctf and mc2.params["stain"] is True
    # already imported: refused
    with pytest.raises(ValueError, match="in the project already"):
        _run(prj, "ImportMicrographs", ctf="none", micrographs=str(tdir), apix=APIX)


def test_settings_checked_when_made(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    with pytest.raises(ValueError, match="ctf_file"):
        jb.new_job(prj, "ImportMicrographs", {}, dict(ctf="cryosparc"))
    with pytest.raises(ValueError, match="micrographs"):
        jb.new_job(prj, "ImportMicrographs", {}, dict(ctf="fit"))
    with pytest.raises(ValueError, match="ctf"):
        jb.new_job(prj, "ImportMicrographs", {}, dict(ctf="ctffind", micrographs=str(tmp_path)))


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_relion_ctf_without_a_fit_resolution(tmp_path):
    """A micrographs star with defocus but no rlnCtfMaxResolution: the micrographs are imported with their CTF (the
    log line's fit resolution was None formatted as a number: every micrograph "skipped", the job failed)."""
    rl = tmp_path / "rl"
    os.makedirs(rl / "mics")
    rng = np.random.default_rng(3)
    names = [f"mics/m{i}.mrc" for i in range(6)]
    for n in names:
        _write(str(rl / n), _micrograph(rng, 256, 256, 6))
    star = str(rl / "micrographs_ctf.star")
    write_star(star, {"optics": pd.DataFrame(dict(rlnOpticsGroupName=["g1"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                                                  rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1],
                                                  rlnMicrographPixelSize=[APIX])),
                      "micrographs": pd.DataFrame(dict(rlnMicrographName=names, rlnOpticsGroup=[1] * 6,
                                                       rlnDefocusU=[12000.0 + 500 * i for i in range(6)],
                                                       rlnDefocusV=[11000.0 + 500 * i for i in range(6)],
                                                       rlnDefocusAngle=[20.0] * 6))})
    assert pl._fit_res_text(pl.pp.CTFFit(15000.0, 15000.0, 0.0, None, 0.0, {})) == "CTF fit resolution not given"
    prj = Project(str(tmp_path / "prj"))
    j = _run(prj, "ImportMicrographs", ctf="relion", ctf_file=star)
    assert j.status == "finished" and prj.summary_of(j)["micrographs"] == 6
    mi = prj.micrographs(prj.job(j.params["micrographs_job"]))
    assert sorted(mi["defocus_u"].tolist()) == [12000.0 + 500 * i for i in range(6)]


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_relion_tiff_micrographs_in_relions_row_order(tmp_path):
    """RELION and the CTFFIND it runs read a TIFF image y-flipped (measured black-box: the same rows as .mrc and .tif
    gave CTFFIND angles -51.8 / +51.0 deg, RELION's particles from the .tif matched the mirrored rows). A .tif
    imported with a RELION micrographs_ctf.star was written in file row order: the star's angle was applied to the
    mirror image of the one it was fitted on, and ExportPicks wrote coordinates that RELION, reading the .tif under the
    same name, put at y -> ny - 1 - y. Now the image is mirrored on import: the picks come back at the particles'
    positions in RELION's view, and a .tif without a RELION file keeps its rows."""
    import tifffile
    ny, nx = 240, 320
    rl = tmp_path / "rl"
    os.makedirs(rl / "mics")
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:ny, :nx]
    s = DIAM / APIX / 4
    rows = [(40, 50), (60, 150), (45, 250), (70, 100)]         # (row in the file, column): all in the top third
    img = rng.standard_normal((ny, nx)).astype(np.float32) * 0.3
    for r, c in rows:
        img -= 2.0 * np.exp(-((xx - c) ** 2 + (yy - r) ** 2) / (2 * s * s))
    tifffile.imwrite(str(rl / "mics" / "m0.tif"), img)
    star = str(rl / "micrographs_ctf.star")
    write_star(star, {"optics": pd.DataFrame(dict(rlnOpticsGroupName=["g1"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                                                  rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1],
                                                  rlnMicrographPixelSize=[APIX])),
                      "micrographs": pd.DataFrame(dict(rlnMicrographName=["mics/m0.tif"], rlnOpticsGroup=[1],
                                                       rlnDefocusU=[15000.0], rlnDefocusV=[14000.0],
                                                       rlnDefocusAngle=[30.0], rlnCtfMaxResolution=[4.0]))})
    prj = Project(str(tmp_path / "prj"))
    j = _run(prj, "ImportMicrographs", ctf="relion", ctf_file=star)
    mc = prj.job(j.params["micrographs_job"])
    mi = prj.micrographs(mc)
    assert len(mi) == 1 and mi["defocus_angle"].iloc[0] == pytest.approx(30.0)    # RELION's angle, RELION's view
    with mrcfile.open(prj.abs(mi["path"].iloc[0])) as f:
        np.testing.assert_allclose(np.asarray(f.data, np.float32), img[::-1], atol=2e-3)
    # picks made in RELION on the .tif (its view: row ny - 1 - r) land on the particles here and go back unchanged
    want = np.array([(col, ny - 1 - r) for r, col in rows], float)
    os.makedirs(rl / "picks")
    with open(rl / "picks" / "m0.txt", "w", encoding="utf-8") as f:
        f.write("".join(f"{x:.0f} {y:.0f}\n" for x, y in want))
    pk = jb.new_job(prj, "ImportPicks", {"micrographs": mc.id}, dict(files=str(rl / "picks"), format="text",
                                                                    diameter_a=DIAM, check="off"))
    jb.registry()["ImportPicks"].run(prj, pk, log=lambda *a: None)
    ex = pl.extract_job(prj, prj.job(pk.id), pl.ExtractSettings(raw_box=48, dtype="float32", particle_format="mrcs"))
    pl.run(prj, [ex], log=lambda *a: None)
    from celeris import particlestore as ps
    p = prj.particles(ex)
    assert len(p) == len(rows)
    b = 48
    r2 = np.hypot(*(np.mgrid[:b, :b] - b // 2))
    for r in p.itertuples():                                    # white protein (dark inverted) at every box centre
        im = ps.read_images(prj.abs(r.stack), rows=[int(r.slice)])[0]
        assert im[r2 < 5].mean() - im[r2 > 16].mean() > 1.0
    e = _run(prj, "ExportPicks", {"picks": pk.id})
    es = prj.summary_of(e)
    rel = read_star(prj.abs(es["files"]["relion"]))["coordinate_files"]
    assert list(rel["rlnMicrographName"]) == ["mics/m0.tif"]
    c = read_star(rel["rlnMicrographCoordinates"].iloc[0])
    c = next(iter(c.values())) if isinstance(c, dict) else c
    xy = np.c_[c["rlnCoordinateX"].astype(float), c["rlnCoordinateY"].astype(float)]
    assert np.sort(xy, 0) == pytest.approx(np.sort(want, 0), abs=0.6)
    # no RELION file: the rows stay in file order
    tdir = tmp_path / "tif2"
    os.makedirs(tdir)
    tifffile.imwrite(str(tdir / "n0.tif"), img)
    j2 = _run(prj, "ImportMicrographs", ctf="none", micrographs=str(tdir), apix=APIX)
    mi2 = prj.micrographs(prj.job(j2.params["micrographs_job"]))
    with mrcfile.open(prj.abs(mi2["path"].iloc[0])) as f:
        np.testing.assert_allclose(np.asarray(f.data, np.float32), img, atol=2e-3)


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_optics_of_the_imported_rows(tmp_path):
    """A CTF file with two optics groups (Cs 2.0 / 2.7 mm): each import took the median over ALL the file's rows, so
    the micrographs of the 2.7 mm group were given Cs 2.0 (measured on a cluster: a RELION star of two data sets, the
    second imported with Cs 2.0). Now each job takes its own rows' values and refuses a set that mixes them."""
    rl = tmp_path / "rl"
    rng = np.random.default_rng(4)
    names = ["g1/a.mrc", "g1/b.mrc", "g2/c.mrc"]
    for n in names:
        _write(str(rl / n), _micrograph(rng, 256, 256, 6))
    star = str(rl / "micrographs_ctf.star")
    write_star(star, {"optics": pd.DataFrame(dict(rlnOpticsGroupName=["g1", "g2"], rlnOpticsGroup=[1, 2],
                                                  rlnVoltage=[300.0, 300.0], rlnSphericalAberration=[2.0, 2.7],
                                                  rlnAmplitudeContrast=[0.1, 0.1], rlnMicrographPixelSize=[APIX, APIX])),
                      "micrographs": pd.DataFrame(dict(rlnMicrographName=names, rlnOpticsGroup=[1, 1, 2],
                                                       rlnDefocusU=[15000.0] * 3, rlnDefocusV=[14000.0] * 3,
                                                       rlnDefocusAngle=[30.0] * 3, rlnCtfMaxResolution=[4.0] * 3))})
    prj = Project(str(tmp_path / "prj"))
    for grp, cs in (("g2", 2.7), ("g1", 2.0)):
        j = _run(prj, "ImportMicrographs", ctf="relion", ctf_file=star, micrographs=str(rl / grp))
        assert prj.job(j.params["micrographs_job"]).params["cs_mm"] == pytest.approx(cs)
        assert prj.summary_of(j)["cs_mm"] == pytest.approx(cs)
    prj2 = Project(str(tmp_path / "prj2"))
    with pytest.raises(ValueError, match="several values of Cs"):
        _run(prj2, "ImportMicrographs", ctf="relion", ctf_file=star)


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_zero_in_a_phase_plate_series_reaches_the_panel_and_csv(tmp_path):
    import pandas as pd
    from celeris.curate import micrograph_table
    _, raw, cs = _cs_project(tmp_path)
    rows = np.load(cs)
    rows["ctf/phase_shift_rad"] = np.radians([0., 45., np.nan])
    with open(cs, "wb") as f:
        np.save(f, rows)
    prj = Project(str(tmp_path / "prj"))
    j = _run(prj, "ImportMicrographs", ctf="cryosparc", ctf_file=cs, micrographs=raw)
    mc = prj.job(j.params["micrographs_job"])
    pl.overview(prj, mc)
    for table in (micrograph_table(prj, mc), pd.read_csv(mc.find("micrographs.csv"))):
        assert sorted(table["phase_shift_deg"].dropna()) == [0., 45.]
        assert table["phase_shift_deg"].isna().sum() == 1


def test_relion_micrograph_export_keeps_the_phase_shift(tmp_path):
    """The micrographs_ctf.star a MotionCtf export (and a Starred set, same writer) writes left out rlnPhaseShift:
    imported phase-plate micrographs (90 deg here) read back at 0. ExportPicks already wrote it."""
    from celeris.export import export
    csdir, raw, cs = _cs_project(tmp_path)
    prj = Project(str(tmp_path / "prj"))
    j = _run(prj, "ImportMicrographs", ctf="cryosparc", ctf_file=cs[:-3] + ".csg", micrographs=raw)
    mc = prj.job(j.params["micrographs_job"])
    t = read_star(export(prj, mc, "relion"))["micrographs"]
    assert t["rlnPhaseShift"].astype(float).to_numpy() == pytest.approx(90.0, abs=1e-3)
    csdir2 = tmp_path / "nophase"
    csdir2.mkdir()
    _, raw2, cs2 = _cs_project(csdir2, phase=False)            # explicitly measured zeros
    j2 = _run(prj, "ImportMicrographs", ctf="cryosparc", ctf_file=cs2[:-3] + ".csg", micrographs=raw2)
    t2 = read_star(export(prj, prj.job(j2.params["micrographs_job"]), "relion"))["micrographs"]
    assert t2["rlnPhaseShift"].astype(float).tolist() == [0., 0., 0.]


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_relion_rows_without_a_defocus_are_left_out_and_named(tmp_path):
    """A RELION row with rlnDefocusV "?" matched its image and its NaN defocus went into given_ctf.json and the
    micrograph row (every particle's CTF). Such rows are left out now, named in the warnings."""
    rl = tmp_path / "rl"
    os.makedirs(rl / "mics")
    rng = np.random.default_rng(4)
    names = [f"mics/m{i}.mrc" for i in range(3)]
    for n in names:
        _write(str(rl / n), _micrograph(rng, 256, 256, 6))
    star = str(rl / "micrographs_ctf.star")
    write_star(star, {"optics": pd.DataFrame(dict(rlnOpticsGroupName=["g1"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                                                  rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1],
                                                  rlnMicrographPixelSize=[APIX])),
                      "micrographs": pd.DataFrame(dict(rlnMicrographName=names, rlnOpticsGroup=[1] * 3,
                                                       rlnDefocusU=[12000.0, 13000.0, 14000.0],
                                                       rlnDefocusV=["11000", "?", "13000"],
                                                       rlnDefocusAngle=[20.0] * 3))})
    prj = Project(str(tmp_path / "prj"))
    j = _run(prj, "ImportMicrographs", ctf="relion", ctf_file=star)
    s = prj.summary_of(j)
    assert j.status == "finished" and s["micrographs"] == 2
    assert any("no defocus" in w and "m1.mrc" in w for w in s["warnings"])
    mi = prj.micrographs(prj.job(j.params["micrographs_job"]))
    assert np.isfinite(mi["defocus_v"].to_numpy(float)).all() and len(mi) == 2


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_export_picks_relion_command_keeps_bright_particles(tmp_path):
    """ExportPicks' relion_preprocess command always added --invert_contrast: bright particles (a Pick with dark off,
    negative stain) came out of RELION dark, the other way round from Celeris' own Extract. The flag follows the
    picker's polarity now."""
    csdir, raw, cs = _cs_project(tmp_path)
    prj = Project(str(tmp_path / "prj"))
    j = _run(prj, "ImportMicrographs", ctf="cryosparc", ctf_file=cs[:-3] + ".csg", micrographs=raw)
    mc = prj.job(j.params["micrographs_job"])
    for dark in (True, False):
        pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, blob_shape="disk", region_filter=False,
                                                  dark=dark, threshold=-1e9))
        pl.run(prj, [pk], log=lambda *a: None)
        e = _run(prj, "ExportPicks", {"picks": pk.id}, format="relion")
        cmd = prj.summary_of(e)["import_steps"]["relion"]["commands"][0]
        assert ("--invert_contrast" in cmd) == dark, cmd


def test_export_picks_with_file_names_says_where_relion_runs(tmp_path):
    """micrograph_names = name writes bare file names, but the steps said the paths were absolute and the command
    could run anywhere; an output folder with a space broke the command's unquoted arguments."""
    import shlex
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_reviewpicks import _project as review_project
    prj, mc, pk = review_project(tmp_path)
    out = tmp_path / "my exports"
    e = _run(prj, "ExportPicks", {"picks": pk.id}, format="relion", micrograph_names="name", out_dir=str(out))
    rel = prj.summary_of(e)["import_steps"]["relion"]
    mic_dir = os.path.dirname(os.path.abspath(prj.abs(prj.micrographs(mc)["path"].iloc[0])))
    assert rel["where"] == mic_dir and not any("absolute" in x for x in rel["steps"])
    argv = shlex.split(rel["commands"][0])
    assert argv[argv.index("--i") + 1].startswith(str(out)) and argv[argv.index("--coord_list") + 1].endswith("autopick.star")
