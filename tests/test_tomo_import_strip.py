# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RELION tilt-series stars and the frame of their astigmatism angles (rlnDefocusAngle).

A TomoMotionCtf made before tomo_io.CTF_ANGLE_MODEL 2 stored the angle of every tilt fitted on a CTF strip in the
strip's frame (image angle = it + the tilt axis). Stars written from such jobs by an older Celeris carry those angles
and no note of it. Here: every star Celeris writes says which frame its angles are in (a header comment RELION skips);
TomoImport ctf_angle_frame auto follows that comment, and for a star without it the tilts whose tilt images and
astigmatism are an old TomoMotionCtf's (by path, as a CTF) - in the same project, in another one, or with the star
copied elsewhere -; strip also turns the tilts it cannot follow by the strip rule; a foreign star is never turned; an
old import keeps what it read and its readers warn. Axes 45 / 120 / -60, so that + axis and - axis differ by far
more than the tolerance. On the CPU, no GPU."""
import os
import shutil

import numpy as np
import pytest

TILTS = np.array([0.0, 15.0, 45.0, -60.0, 30.0, -50.0])     # side 2048 A, spread 1200: 45, -60, -50 on a strip
ANG = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
STRIP = [2, 3, 5]


def adiff(a, b):
    return np.abs((np.asarray(a, np.float64) - np.asarray(b, np.float64) + 90.0) % 180.0 - 90.0)


def _write_mics(root, job_id, n=6):
    """Tilt images of a series (1024 x 1024 at 2 A: side 2048 A), paths relative to the project."""
    import mrcfile
    d = os.path.join(root, "data", f"{job_id:03d}", "Tilts", "TS_01")
    os.makedirs(d, exist_ok=True)
    out = []
    for k in range(n):
        p = os.path.join(d, f"t{k}.mrc")
        with mrcfile.new(p, overwrite=True) as m:
            m.set_data(np.zeros((1024, 1024), np.int8))
            m.voxel_size = 2.0
        out.append(os.path.relpath(p, root))
    return out


def _set(axis, angles=None, mics=None, u=None, v=None):
    from celeris.tomo_io import TiltSeriesSet, tilt_uids
    n = len(TILTS)
    z = np.arange(n)
    t = dict(ts=np.zeros(n, np.int32), tilt_uid=tilt_uids("TS_01", z, TILTS), z_value=z.astype(np.int16),
             order=z.astype(np.int16), tilt_deg=TILTS.astype(np.float32), axis_deg=np.full(n, axis, np.float32),
             pre_exposure=(3.0 * z).astype(np.float32), dose=np.full(n, 3.0, np.float32),
             frames=np.full(n, 8, np.int16), defocus_nominal_um=np.full(n, -3.0, np.float32),
             enabled=np.ones(n, bool), has_movie=np.zeros(n, bool))
    if angles is not None:
        t.update(defocus_u=np.asarray(np.full(n, 31000.0) if u is None else u, np.float32),
                 defocus_v=np.asarray(np.full(n, 29000.0) if v is None else v, np.float32),
                 defocus_angle=np.asarray(angles, np.float32), ctf_fit_res_a=np.full(n, 9.0, np.float32),
                 ctf_from_series=np.zeros(n, np.float32))
    ser = dict(name="TS_01", apix=2.0, mic_apix=2.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1, hand=-1, axis_deg=axis,
               ctf=angles is not None, aligned=False, shape=[1024, 1024],
               files=dict(micrograph=list(mics), movie=[f"/movies/TS_01_{k:03d}.tif" for k in range(n)]) if mics else {})
    return TiltSeriesSet([ser], t)


def _job(P, type_, params, inputs, ts):
    j = P.new_job(type_, params, inputs)
    if ts is not None:
        ts.save(j)
    P.set_status(j, "finished", {})
    return P.job(j.id)


def _unmark(folder):
    """A star as an older Celeris wrote it: no header comments."""
    for root, _, files in os.walk(folder):
        for f in files:
            if f.endswith(".star"):
                p = os.path.join(root, f)
                lines = [x for x in open(p, encoding="utf-8").read().split("\n") if not x.startswith("#") or x.startswith("# version")]
                open(p, "w", encoding="utf-8").write("\n".join(lines))


@pytest.fixture(params=[45.0, 120.0, -60.0])
def old(tmp_path, request):
    """TomoImport (no CTF) -> TomoMotionCtf made before CTF_ANGLE_MODEL 2 (strip fits in the strip's frame, its
    tilt images in data/) -> TomoAlign carrying them, and the star an older Celeris wrote from the TomoAlign (in its
    relion/, no mark). want = the image-frame angles (image_frame_angles of the source job)."""
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet, image_frame_angles, write_relion_tilt_series
    from celeris.tomojobs import ensure_types
    ensure_types()
    axis = request.param
    P = Project(str(tmp_path / "prj"))
    imp = _job(P, "TomoImport", {}, [], _set(axis))
    tmc = P.new_job("TomoMotionCtf", dict(tilts=imp.id, ctf="fit"), [imp])
    mics = _write_mics(P.root, tmc.id)
    _set(axis, ANG, mics).save(tmc)
    P.set_status(tmc, "finished", {})
    ali = _job(P, "TomoAlign", dict(tilts=tmc.id), [P.job(tmc.id)], _set(axis, ANG, mics))
    src = TiltSeriesSet.load(P, tmc)
    image_frame_angles(P, src)
    want = np.asarray(src.tilts["defocus_angle"], np.float64)
    assert adiff(want[STRIP], np.array(ANG)[STRIP] + axis).max() < 1e-3     # 45, -60, -50: turned by + axis
    star = write_relion_tilt_series(P, TiltSeriesSet.load(P, ali), os.path.join(ali.path, "relion"),
                                    angles="as_read")
    _unmark(os.path.dirname(star))
    return P, axis, star, want, tmp_path


def _copy_star(star, dst, data_from=None, data_to=None):
    """The star's folder copied to dst with its own paths moved there (and, given, its tilt images' folder)."""
    shutil.copytree(os.path.dirname(star), dst)
    for root, _, files in os.walk(dst):
        for f in files:
            p = os.path.join(root, f)
            s = open(p, encoding="utf-8").read()
            fwd = (lambda x: str(x).replace("\\", "/")) if os.name == "nt" else str    # (one separator: text is replaced)
            s = fwd(s)
            if data_from:
                s = s.replace(fwd(data_from), fwd(data_to))
            open(p, "w", encoding="utf-8").write(s.replace(fwd(os.path.dirname(star)), fwd(dst)))
    return os.path.join(str(dst), os.path.basename(star))


def _import(P, star, mode="auto"):
    from celeris.tomo_io import TiltSeriesSet, TomoImportSettings, tomo_import_job
    j = tomo_import_job(P, TomoImportSettings(star=star, ctf_angle_frame=mode))
    return j, TiltSeriesSet.load(P, j)


def test_an_old_celeris_star_imported_with_auto_has_image_frame_angles(old):
    """The star in its job's folder, a copy outside the project naming its tilt images, and the copy imported into
    another project (the source read from its files, nothing written there): auto gives image_frame_angles of the
    source job; image reads them as written; the job records what it did."""
    from celeris.tomo_io import CTF_ANGLE_MODEL
    P, axis, star, want, tmp = old
    j, ts = _import(P, star)
    assert adiff(ts.tilts["defocus_angle"], want).max() < 1e-3
    assert ts.series[0]["ctf_angle_model"] == CTF_ANGLE_MODEL
    summ = P.summary_of(j)
    assert summ["ctf_angle_frame"]["turned"] == 3 and summ["ctf_angle_frame"]["mode"] == "auto"
    assert P.job(j.id).params["ctf_angle_frame"] == "auto"
    _, ts = _import(P, star, "image")
    assert adiff(ts.tilts["defocus_angle"], ANG).max() < 1e-3
    out = _copy_star(star, tmp / "copy")                      # (only its tilt images name the project)
    _, ts = _import(P, out)
    assert adiff(ts.tilts["defocus_angle"], want).max() < 1e-3
    from celeris.project import Project
    P2 = Project(str(tmp / "other"))
    before = sorted(os.listdir(P.root)), os.path.getmtime(os.path.join(P.root, "project.db"))
    _, ts = _import(P2, out)
    assert adiff(ts.tilts["defocus_angle"], want).max() < 1e-3
    assert (sorted(os.listdir(P.root)), os.path.getmtime(os.path.join(P.root, "project.db"))) == before


def test_strip_turns_the_tilts_it_cannot_follow_by_the_strip_rule(old):
    """The star and its tilt images copied away from the project (nothing to follow): auto reads them as written,
    strip turns the tilts fitted on a strip by the star's axis - here the same as the source job's record."""
    P, axis, star, want, tmp = old
    alone = tmp / "alone"
    shutil.copytree(os.path.join(P.root, "data"), alone / "mics" / "data")
    st = _copy_star(star, alone / "star", os.path.join(P.root, "data"), str(alone / "mics" / "data"))
    shutil.rmtree(P.root)
    from celeris.project import Project
    P2 = Project(str(tmp / "p2"))
    _, ts = _import(P2, st)
    assert adiff(ts.tilts["defocus_angle"], ANG).max() < 1e-3
    j, ts = _import(P2, st, "strip")
    assert adiff(ts.tilts["defocus_angle"], want).max() < 1e-3
    assert P2.summary_of(j)["ctf_angle_frame"]["turned"] == 3


def test_a_foreign_star_is_never_turned(old, tmp_path):
    """RELION's own CTF of the same tilt images (another astigmatism) and a star with no Celeris tilt images: as
    written under auto; the first is named in a warning."""
    from celeris.star import read_star, write_star
    P, axis, star, want, tmp = old
    ser = os.path.join(os.path.dirname(star), "tilt_series", "TS_01.star")
    d = read_star(ser)["TS_01"]
    d["rlnDefocusU"] = d["rlnDefocusU"] + 300.0                # (a refit by RELION's CtfFind)
    d["rlnDefocusAngle"] = [12.0, 22.0, 33.0, 44.0, 55.0, 66.0]
    write_star(ser, {"TS_01": d})
    j, ts = _import(P, star)
    assert adiff(ts.tilts["defocus_angle"], d["rlnDefocusAngle"]).max() < 1e-3
    assert any("another astigmatism" in w for w in P.summary_of(j)["warnings"])
    d["rlnMicrographName"] = [str(tmp_path / f"elsewhere_{k}.mrc") for k in range(len(d))]
    d["rlnDefocusAngle"] = ANG
    write_star(ser, {"TS_01": d})
    _, ts = _import(P, star)
    assert adiff(ts.tilts["defocus_angle"], ANG).max() < 1e-3


def test_new_stars_say_their_frame_and_it_round_trips(old):
    """write_relion_tilt_series: image (default) = image-frame angles of an old job's set, marked image; as_read (an
    extraction's CTF) = as held, marked strip with each row's turn. Imported with auto: image-frame angles, never
    turned twice; RELION reads the files as before (our reader on the same table; the comments are before the first
    block and hold none of the words RELION's reader looks for)."""
    from celeris.star import header_comments, read_star, write_star
    from celeris.tomo_io import ANGLE_MARK, TiltSeriesSet, star_angle_mark, write_relion_tilt_series
    P, axis, star, want, tmp = old
    ali = P.job(os.path.basename(os.path.dirname(os.path.dirname(star))))
    for angles, frame in (("image", "image"), ("as_read", "strip")):
        g = write_relion_tilt_series(P, TiltSeriesSet.load(P, ali), str(tmp / f"new_{angles}"), angles=angles)
        ser = os.path.join(os.path.dirname(g), "tilt_series", "TS_01.star")
        m = star_angle_mark(ser)
        assert m["frame"] == frame
        if frame == "strip":
            assert np.allclose(m["turns"], [0, 0, axis, axis, 0, axis])
        d = read_star(ser)["TS_01"]
        assert len(d) == 6 and "rlnDefocusAngle" in d
        assert adiff(d["rlnDefocusAngle"], want if frame == "image" else ANG).max() < 1e-3
        text = open(ser, encoding="utf-8").read()
        head = text[:text.index("data_TS_01")]
        assert all(x.startswith("#") for x in head.split("\n") if x.strip())
        assert "loop_" not in head and head.count("data_") == 0 and head.count("# version ") == 1
        assert any(c.startswith(ANGLE_MARK) for c in header_comments(ser))
        _, ts = _import(P, g)
        assert adiff(ts.tilts["defocus_angle"], want).max() < 1e-3
    with pytest.raises(ValueError):
        write_star(str(tmp / "x.star"), {"a": read_star(ser)["TS_01"]}, comments=["see data_TS_01"])


def _old_import(P, star, **params):
    """A TomoImport of `star` as one made before ctf_angle_frame: params without it (version 3), series as read and
    unrecorded (what legacy reads)."""
    from celeris.tomo_io import TomoImportSettings, read_tilt_series
    ts = read_tilt_series(TomoImportSettings(star=star, ctf_angle_frame="legacy"))
    assert all("ctf_angle_model" not in x for x in ts.series)
    return _job(P, "TomoImport", dict(star=star, settings_version=3, **params), [], ts)


def test_an_old_import_keeps_its_angles_and_its_readers_warn(old):
    """A TomoImport of that star made before ctf_angle_frame (no parameter) keeps what it read; a new reader of it,
    and a refinement of particles extracted from it, say how to get corrected angles; an old job's settings migrate
    to legacy (as written, nothing recorded), not to image."""
    from celeris.jobspec import settings_of
    from celeris.tomo_io import TiltSeriesSet, TomoImportSettings, extraction_angle_warning, image_frame_angles
    P, axis, star, want, tmp = old
    imp = _old_import(P, star)
    assert settings_of(imp, TomoImportSettings).ctf_angle_frame == "legacy"
    s = TiltSeriesSet.load(P, imp)
    out = image_frame_angles(P, s)
    assert adiff(s.tilts["defocus_angle"], ANG).max() < 1e-3      # (not turned: the job keeps what it read)
    assert out and any(imp.name in w and "ctf_angle_frame auto" in w for w in out["warnings"])
    assert "ctf_angle_model" not in s.series[0]                  # (not recorded: the next reader warns too)
    ex = _job(P, "TomoExtract", dict(tilts=imp.id), [imp], TiltSeriesSet.load(P, imp))
    w = extraction_angle_warning(P, ex)
    assert imp.name in w and "3 tilts" in w
    new = _job(P, "TomoImport", dict(star=star, ctf_angle_frame="auto"), [], _set(axis, ANG))
    assert extraction_angle_warning(P, _job(P, "TomoExtract", dict(tilts=new.id), [new], _set(axis, ANG))) == ""


def test_a_rerun_or_restart_of_an_old_import_stays_an_old_import(old):
    """Run again (queue_rerun: a copy made from the migrated settings) and a restart in place
    (run_tomo_import on the old job) read the star as written and record nothing, so every reader still warns -
    and the import says so in its own summary and run log. Migrating to image recorded the strip-frame angles as
    image frame and silenced all of them."""
    from celeris.scheduler import queue_rerun
    from celeris.tomo_io import TiltSeriesSet, extraction_angle_warning, image_frame_angles, run_tomo_import
    P, axis, star, want, tmp = old
    imp = _old_import(P, star)
    new = P.job(queue_rerun(P, imp.id).id)
    assert new.id != imp.id and new.params["ctf_angle_frame"] == "legacy"
    for j in (new, imp):
        if j is imp:
            run_tomo_import(P, imp.id, log=lambda *m: None)
        s = TiltSeriesSet.load(P, j.id)
        assert all("ctf_angle_model" not in x for x in s.series)
        assert adiff(s.tilts["defocus_angle"], ANG).max() < 1e-3                # (as written: kept)
        out = image_frame_angles(P, s)
        assert out and any(j.name in w for w in out["warnings"])
        assert any(j.name in w and "ctf_angle_frame auto" in w for w in P.summary_of(j.id)["warnings"])
        assert "ctf_angle_frame auto" in open(P.job(j.id).log_path, encoding="utf-8").read()
        ex = _job(P, "TomoExtract", dict(tilts=j.id), [P.job(j.id)], TiltSeriesSet.load(P, j.id))
        assert j.name in extraction_angle_warning(P, ex)


def test_a_new_import_writes_its_note_and_warnings_into_its_run_log(old):
    """A TomoImport is finished when made (tomo_import_job), so what the import did to the angles and
    its warnings go into its run log there, not only into its summary."""
    P, axis, star, want, tmp = old
    j, _ = _import(P, star)
    log = open(P.job(j.id).log_path, encoding="utf-8").read()
    assert "turned into the image frame" in log and "ctf_angle_frame auto" in log


def test_auto_follows_through_an_old_import_by_its_known_turns(old):
    """An old import A of the old star -> a TomoAlign B carrying its tilts, B's star unmarked (written
    before the mark, or the comment dropped by RELION): auto follows the tilts to B, whose angles came from A in the
    strip's frame - they take A's known turns, not turn 0. With A's star gone the turns cannot be known: the tilts
    are followed to the TomoMotionCtf that holds their tilt images instead."""
    from celeris.tomo_io import TiltSeriesSet, write_relion_tilt_series
    from celeris.tomo_io_star import _OLD_IMPORTS                # (moved: the cache old_star_import_turns keeps)
    P, axis, star, want, tmp = old
    a = _old_import(P, star)
    b = _job(P, "TomoAlign", dict(tilts=a.id, ctf_angle_read=2), [a], TiltSeriesSet.load(P, a))
    g = write_relion_tilt_series(P, TiltSeriesSet.load(P, b.id), os.path.join(P.job(b.id).path, "relion"),
                                 angles="as_read")
    _unmark(os.path.dirname(g))
    j, t = _import(P, g)
    assert adiff(t.tilts["defocus_angle"], want).max() < 1e-3
    assert P.summary_of(j)["ctf_angle_frame"]["turned"] == 3
    os.remove(star)
    _OLD_IMPORTS.clear()
    j, t = _import(P, g)
    assert adiff(t.tilts["defocus_angle"], want).max() < 1e-3
    assert any("TomoMotionCtf" in k or "tomomotionctf" in k for k in P.summary_of(j)["ctf_angle_frame"]["jobs"])


def test_an_export_of_an_old_import_carries_its_turns_and_an_unknown_mark_is_followed(old):
    """A chain from an old import exported as_read (an extraction's CTF) is marked strip with the import's
    known turns, exported in the image frame is turned and marked image - not "unknown"; and a star marked
    unknown is followed like an unmarked one (auto), and takes the strip rule (strip)."""
    from celeris.star import header_comments, read_star, write_star
    from celeris.tomo_io import (TiltSeriesSet, angle_mark_lines, image_frame_angles, star_angle_mark,
                                 write_relion_tilt_series)
    P, axis, star, want, tmp = old
    imp = _old_import(P, star)
    src = TiltSeriesSet.load(P, imp)
    image_frame_angles(P, src)                                     # (as a new extraction reads it: warned, kept)
    for angles, frame in (("as_read", "strip"), ("image", "image")):
        g = write_relion_tilt_series(P, src, str(tmp / f"exp_{angles}"), angles=angles)
        ser = os.path.join(os.path.dirname(g), "tilt_series", "TS_01.star")
        m = star_angle_mark(ser)
        assert m["frame"] == frame
        if frame == "strip":
            assert np.allclose(m["turns"], [0, 0, axis, axis, 0, axis])
        else:
            assert adiff(read_star(ser)["TS_01"]["rlnDefocusAngle"], want).max() < 1e-3
        _, t = _import(P, g)
        assert adiff(t.tilts["defocus_angle"], want).max() < 1e-3
    ser = os.path.join(os.path.dirname(star), "tilt_series", "TS_01.star")     # the old star, marked unknown
    write_star(ser, {"TS_01": read_star(ser)["TS_01"]}, comments=angle_mark_lines("unknown"))
    assert star_angle_mark(ser)["frame"] == "unknown"
    _, t = _import(P, star)
    assert adiff(t.tilts["defocus_angle"], want).max() < 1e-3
    alone = tmp / "alone_u"                                        # (nothing to follow: strip applies its rule)
    shutil.copytree(os.path.join(P.root, "data"), alone / "mics" / "data")
    st = _copy_star(star, alone / "star", os.path.join(P.root, "data"), str(alone / "mics" / "data"))
    from celeris.project import Project
    P2 = Project(str(tmp / "p_u"))
    os.rename(P.root, str(tmp / "gone"))
    try:
        assert star_angle_mark(os.path.join(os.path.dirname(st), "tilt_series", "TS_01.star"))["frame"] == "unknown"
        _, t = _import(P2, st, "strip")
        assert adiff(t.tilts["defocus_angle"], want).max() < 1e-3
    finally:
        os.rename(str(tmp / "gone"), P.root)


def test_strip_never_turns_tilts_a_job_holds_with_another_astigmatism(old):
    """A star written from a reader that had already turned the angles (image frame, unmarked) and copied
    out of its project names tilt images of the old TomoMotionCtf with another astigmatism (the turned one): auto
    and strip read it as written (strip warns); so does strip for RELION's own refit of those tilt images."""
    from celeris.star import read_star, write_star
    from celeris.tomo_io import TiltSeriesSet, image_frame_angles, write_relion_tilt_series
    P, axis, star, want, tmp = old
    ali = P.job(os.path.basename(os.path.dirname(os.path.dirname(star))))
    s = TiltSeriesSet.load(P, ali.id)
    image_frame_angles(P, s)
    new = _job(P, "TomoAlign", dict(tilts=ali.inputs[0], ctf_angle_read=2), [P.job(ali.inputs[0])], s)
    g = write_relion_tilt_series(P, TiltSeriesSet.load(P, new.id), os.path.join(P.job(new.id).path, "relion"),
                                 angles="as_read")
    _unmark(os.path.dirname(g))
    cp = _copy_star(g, tmp / "mainera_copy")
    for mode in ("auto", "strip"):
        j, t = _import(P, cp, mode)
        assert adiff(t.tilts["defocus_angle"], want).max() < 1e-3, mode
        if mode == "strip":
            assert any("another astigmatism" in w for w in P.summary_of(j)["warnings"])
    ser = os.path.join(os.path.dirname(star), "tilt_series", "TS_01.star")      # RELION's refit
    d = read_star(ser)["TS_01"]
    d["rlnDefocusU"] = d["rlnDefocusU"] + 300.0
    d["rlnDefocusAngle"] = [12.0, 22.0, 33.0, 44.0, 55.0, 66.0]
    write_star(ser, {"TS_01": d})
    _, t = _import(P, star, "strip")
    assert adiff(t.tilts["defocus_angle"], d["rlnDefocusAngle"]).max() < 1e-3


def test_a_strip_mark_is_read_by_row_when_the_rows_are_not_in_dose_order(old):
    """The mark's turns are in the file's row order; the reader sorts the rows by pre-exposure. A star whose
    rows are reversed, turns reversed with them, gives the same image-frame angles."""
    from celeris.star import header_comments, read_star, write_star
    from celeris.tomo_io import TiltSeriesSet, write_relion_tilt_series
    P, axis, star, want, tmp = old
    ali = P.job(os.path.basename(os.path.dirname(os.path.dirname(star))))
    g = write_relion_tilt_series(P, TiltSeriesSet.load(P, ali), str(tmp / "permx"), angles="as_read")
    ser = os.path.join(os.path.dirname(g), "tilt_series", "TS_01.star")
    d = read_star(ser)["TS_01"]
    com = header_comments(ser)
    w = com[1].split()
    assert w[2] == "turns_deg" and len(set(w[3:])) > 1
    com[1] = " ".join(w[:3] + w[3:][::-1])
    write_star(ser, {"TS_01": d.iloc[::-1].reset_index(drop=True)}, comments=com)
    _, t = _import(P, g)
    assert adiff(t.tilts["defocus_angle"], want).max() < 1e-3


def test_a_mark_says_nan_for_rows_whose_frame_is_not_known(old):
    """A star written from a set with a row an old Tilt CTF refinement refitted from a strip-frame angle
    (in neither frame) marks that row nan, not 0; the importer reads it as written and says so. Tilt CTF
    refinement writes its star judged as the job itself (its own refits), not as its input job."""
    from celeris import tomo_ctfrefine
    from celeris.tomo_io import TiltSeriesSet, star_angle_mark
    P, axis, star, want, tmp = old
    ali = P.job(os.path.basename(os.path.dirname(os.path.dirname(star))))
    tmc = P.job(ali.inputs[0])
    s = TiltSeriesSet.load(P, tmc.id)
    ang = np.asarray(s.tilts["defocus_angle"], np.float64).copy()
    ang[3] += 7.0                                                    # (tilt 3, a strip fit, refitted)
    s.tilts["defocus_angle"] = ang.astype(np.float32)
    ref = P.new_job("TomoCtfRefine", dict(tilts=tmc.id, astigmatism=True, ctf_angle_read=1), [tmc])
    tomo_ctfrefine._save(P, P.job(ref.id), s, log=lambda *m: None)
    m = star_angle_mark(os.path.join(P.job(ref.id).path, "relion", "tilt_series", "TS_01.star"))
    assert m["frame"] == "strip" and np.isnan(m["turns"][3])         # (written in the image frame: the other
    assert np.allclose(np.asarray(m["turns"])[[0, 1, 2, 4, 5]], 0)    # strip fits turned, turn 0 left)
    j, t = _import(P, os.path.join(P.job(ref.id).path, "relion", "tomograms.star"))
    exp = want.copy()
    exp[3] = ang[3]
    assert adiff(t.tilts["defocus_angle"], exp).max() < 1e-3
    assert any("could not be followed when it was written" in w for w in P.summary_of(j)["warnings"])


def test_old_import_lookups_skip_stars_outside_any_project(old, monkeypatch):
    """An old import of a star with its tilt images outside every Celeris project (RELION's own) is not
    read again by each reader; a tilt image whose header cannot be read gives a warning, not a failed
    strip import."""
    import mrcfile
    from celeris import tomo_io, tomo_io_star
    from celeris.tomo_io import TiltSeriesSet, image_frame_angles
    P, axis, star, want, tmp = old
    alone = tmp / "foreign"
    shutil.copytree(os.path.join(P.root, "data"), alone / "mics" / "data")
    st = _copy_star(star, alone / "star", os.path.join(P.root, "data"), str(alone / "mics" / "data"))
    imp = _old_import(P, st)
    calls = []
    real = tomo_io.read_relion_tilt_series
    for m in (tomo_io, tomo_io_star):                               # (moved: each module reading it)
        monkeypatch.setattr(m, "read_relion_tilt_series", lambda *a, **k: calls.append(a) or real(*a, **k))
    tomo_io_star._OLD_IMPORTS.clear()
    assert image_frame_angles(P, TiltSeriesSet.load(P, imp)) is None
    assert calls == []
    monkeypatch.undo()
    monkeypatch.setattr(mrcfile, "open", lambda *a, **k: (_ for _ in ()).throw(EOFError("cut short")))
    j, t = _import(P, st, "strip")
    assert adiff(t.tilts["defocus_angle"], ANG).max() < 1e-3
    assert any("cannot be read for their size" in w for w in P.summary_of(j)["warnings"])


def test_old_import_lookups_are_not_memoised_on_failure_nor_reentered(old, monkeypatch):
    """A lookup that fails (a star that cannot be read just then) gives None and is asked again next time
    instead of being remembered as "nothing to turn"; a lookup reached again while it runs (a star whose
    tilts lead back to the same import) gives {} at once instead of recursing."""
    from celeris import tomo_io, tomo_io_star
    from celeris.tomo_io import TiltSeriesSet, old_star_import_turns
    P, axis, star, want, tmp = old
    imp = _old_import(P, star)
    ts = TiltSeriesSet.load(P, imp)
    real = tomo_io.read_relion_tilt_series
    fail = [True]

    def flaky(*a, **k):
        if fail.pop() if fail else False:
            raise OSError("transient")
        return real(*a, **k)
    for m in (tomo_io, tomo_io_star):                               # (moved: each module reading it)
        monkeypatch.setattr(m, "read_relion_tilt_series", flaky)
    tomo_io_star._OLD_IMPORTS.clear()
    assert old_star_import_turns(P, imp, ts) is None
    assert len(old_star_import_turns(P, imp, ts)) == 3
    inner = []
    real_frames = tomo_io.star_angle_frames

    def reenter(project, star_, parts, mode="auto"):
        inner.append(old_star_import_turns(P, imp, ts))
        return real_frames(project, star_, parts, mode)
    for m in (tomo_io, tomo_io_star):                               # (moved: each module reading it)
        monkeypatch.setattr(m, "star_angle_frames", reenter)
    tomo_io_star._OLD_IMPORTS.clear()
    assert len(old_star_import_turns(P, imp, ts)) == 3 and inner == [{}]
