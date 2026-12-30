# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A tilt series that no alignment engine can align (or one the user leaves out: exclude_series) is left out, not the
job: TomoAlign aligns the others and lists it (summary not_aligned + warning), TomoReconstruct and TomoPick skip it
with a warning, and only a job with no series left fails (EMPIAR-11983: one lamella series of 48 failed TomoAlign and every job after it)."""
import mrcfile
import numpy as np
import pytest

from celeris import tomo_engines, tomojobs
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet

from tomo_sim import phantom, tilt_series

APIX = 10.0
TILTS = np.arange(-45, 46, 5.0)


def _write_series(root, name, seed):
    vol, _ = phantom((40, 160, 160), n_beads=16, n_blobs=100, seed=seed)
    order = np.argsort(np.abs(TILTS), kind="stable")
    tilts = TILTS[order]
    ims, _ = tilt_series(vol, APIX, tilts, 85.0, np.zeros((len(tilts), 2)), (180, 180), noise=0.5)
    names = []
    for i, (a, im) in enumerate(zip(tilts, ims)):
        f = root / "frames" / f"{name}_{i:03d}_{a:.1f}.mrc"
        with mrcfile.new(str(f)) as m:
            m.set_data(im[None].astype(np.float32))
            m.voxel_size = APIX
        names.append(str(f))
    lines = ["PixelSpacing = 10.0", "", "[T =     Tilt axis angle = 85.0, binning = 1]", ""]
    for z, (a, f) in enumerate(zip(tilts, names)):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", "ExposureDose = 3.0", f"SubFramePath = {f}",
                  "NumSubFrames = 1", ""]
    (root / "mdoc" / f"{name}.mdoc").write_text("\n".join(lines), encoding="utf-8")


def test_unalignable_series_is_left_out(tmp_path, monkeypatch):
    (tmp_path / "frames").mkdir()
    (tmp_path / "mdoc").mkdir()
    _write_series(tmp_path, "TS_a", 0)
    _write_series(tmp_path, "TS_b", 1)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(tmp_path / "mdoc") + "/", apix=APIX))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", measure_gradient=False))
    reg["TomoMotionCtf"].run(P, j2)
    names = [s["name"] for s in TiltSeriesSet.load(P, j2).series]
    bad = names[1]
    real = tomo_engines.run_engines
    calls = []

    def flaky(images, *a, **k):                    # the second series: every engine fails, as TS_046 did
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("every alignment engine failed: gold: 0 landmarks left after tracking")
        return real(images, *a, **k)
    monkeypatch.setattr(tomo_engines, "run_engines", flaky)
    j3 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0))
    s3 = reg["TomoAlign"].run(P, j3)
    assert P.job(j3.id).status == "finished"
    assert s3["aligned"] == 1 and [x["name"] for x in s3["not_aligned"]] == [bad]
    assert any("could not be aligned" in w and bad in w for w in s3["warnings"])
    ts3 = TiltSeriesSet.load(P, j3)
    assert [bool(s.get("aligned")) for s in ts3.series] == [True, False]
    j4 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j3.id), dict(apix=APIX, thickness_a=500.0, halves=False))
    s4 = reg["TomoReconstruct"].run(P, j4)
    assert s4["tomograms"] == 1 and any(bad in w for w in s4["warnings"])
    j5 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j4.id), dict(mode="blob", diameter_a=60.0))
    s5 = reg["TomoPick"].run(P, j5)
    assert s5["tilt_series"] == 1 and any(bad in w and "not picked" in w for w in s5["warnings"])

    calls.clear()
    monkeypatch.setattr(tomo_engines, "run_engines",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("every alignment engine failed")))
    j6 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0))
    with pytest.raises(ValueError, match="no tilt series could be aligned"):
        reg["TomoAlign"].run(P, j6)

    # whole series left out by hand (exclude_series): shown and passed on as not aligned
    monkeypatch.setattr(tomo_engines, "run_engines", real)
    j7 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0,
                                                                  exclude_series=(bad,)))
    s7 = reg["TomoAlign"].run(P, j7)
    assert s7["aligned"] == 1 and s7["not_aligned"] == [dict(name=bad, why="left out by hand (exclude_series)")]
    ser7 = TiltSeriesSet.load(P, j7).series[1]
    assert ser7["aligned"] is False and ser7["alignment"]["excluded"]
    j8 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j3.id), dict(apix=APIX, thickness_a=500.0, halves=False,
                                                                       exclude_series=(names[0],)))
    with pytest.raises(ValueError, match="no tilt series is aligned"):
        reg["TomoReconstruct"].run(P, j8)
    j9 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j4.id), dict(mode="blob", diameter_a=60.0,
                                                                     exclude_series=(names[0],)))
    with pytest.raises(ValueError, match="no tomograms to pick in"):
        reg["TomoPick"].run(P, j9)


def test_series_with_fewer_than_three_tilts_is_left_out(tmp_path):
    """A series left with 2 enabled tilts (exclude, max_tilt_deg, a Live series taken in with movies missing) is left
    out and listed; the other series is aligned. Before, it was "aligned" and the job's jump statistics raised
    "All-NaN slice encountered" for the whole job: no series was saved."""
    (tmp_path / "frames").mkdir()
    (tmp_path / "mdoc").mkdir()
    _write_series(tmp_path, "TS_a", 0)
    _write_series(tmp_path, "TS_b", 1)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(tmp_path / "mdoc") + "/", apix=APIX))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", measure_gradient=False))
    reg["TomoMotionCtf"].run(P, j2)
    names = [s["name"] for s in TiltSeriesSet.load(P, j2).series]
    few = names[1]
    j3 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id),
                          dict(apix=APIX, fiducial_nm=10.0, exclude=tuple(f"{few}:{z}" for z in range(2, len(TILTS)))))
    s3 = reg["TomoAlign"].run(P, j3)
    assert P.job(j3.id).status == "finished"
    assert s3["aligned"] == 1 and [x["name"] for x in s3["not_aligned"]] == [few], s3
    assert "at least 3" in s3["not_aligned"][0]["why"]
    ts = TiltSeriesSet.load(P, j3)
    assert [bool(s.get("aligned")) for s in ts.series] == [n != few for n in names]


def test_digit_series_names_stay_text_through_coerce_and_forms():
    """A tilt series named by digits ("00258") stays that text in every setting that lists series, micrographs, tags
    or file patterns: coerce made "00258" the number 258, and exclude_series then matched no series - a run meant to
    leave out 61 of 65 tomograms processed all 65. Numeric lists (classes, rescue_iters) still become numbers."""
    from celeris.jobspec import coerce, schema
    from celeris.tomo_align import TomoAlignSettings
    from celeris.tomo_io import TomoImportSettings, series_left_out
    from celeris.tomo_pick import TomoPickSettings
    from celeris.tomo_reconstruct import TomoReconstructSettings
    from celeris.jobs import Refine3DSettings
    for cls, k in ((TomoAlignSettings, "exclude_series"), (TomoReconstructSettings, "exclude_series"),
                   (TomoPickSettings, "exclude_series"), (TomoPickSettings, "train_series"),
                   (TomoImportSettings, "names"), (TomoImportSettings, "exclude"), (TomoAlignSettings, "exclude")):
        assert {f["name"]: f.get("items") for f in schema(cls)}[k] == "str", (cls, k)
        assert coerce(cls, {k: "00258, 00260;TS_0*"})[k] == ("00258", "00260", "TS_0*")     # a form's text
        assert coerce(cls, {k: ["00258", " 0042 "]})[k] == ("00258", "0042")                # JSON / the API
        assert coerce(cls, {k: coerce(cls, {k: "00258"})[k]})[k] == ("00258",)              # stored, coerced again
        with pytest.raises(ValueError, match=k):
            coerce(cls, {k: [["00258"]]})
    assert coerce(TomoAlignSettings, dict(exclude="00258:39, 39"))["exclude"] == ("00258:39", "39")
    assert series_left_out("00258", ("00258",)) and not series_left_out("00258", ("258",))
    assert not series_left_out("00258", (258,))           # what the number made of it matched (nothing)
    assert series_left_out("00258", "002*")
    # numeric lists are unchanged
    assert coerce(Refine3DSettings, dict(rescue_iters="2, 4", classes="1,3")) == dict(rescue_iters=(2, 4),
                                                                                      classes=(1, 3))
    assert "items" not in {f["name"]: f for f in schema(Refine3DSettings)}["rescue_iters"]
    # the workflow page's form keeps a names list as text (workflows.js readField)
    from pathlib import Path
    js = (Path(__file__).resolve().parents[1] / "celeris" / "web" / "workflows.js").read_text(encoding="utf-8")
    assert "f.items !== 'str' && /^-?\\d+$/.test(x) ? +x : x" in js


def test_digit_named_series_is_left_out_through_the_api(tmp_path, monkeypatch):
    """exclude_series "00258" given as text through the Python API (cel.open().run) leaves out exactly the series
    named 00258: stored as text, the other series aligned."""
    import celeris as cel
    (tmp_path / "frames").mkdir()
    (tmp_path / "mdoc").mkdir()
    _write_series(tmp_path, "00258", 0)
    _write_series(tmp_path, "00260", 1)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(tmp_path / "mdoc") + "/", apix=APIX))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", measure_gradient=False))
    reg["TomoMotionCtf"].run(P, j2)
    names = [s["name"] for s in TiltSeriesSet.load(P, j2).series]
    assert sorted(names) == ["00258", "00260"]
    prj = cel.open(str(tmp_path / "proj"))
    r = prj.run("TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0, exclude_series="00258"),
                inline=True, log=False)
    j3 = Project(str(tmp_path / "proj")).job(r.id)
    assert j3.status == "finished" and list(j3.params["exclude_series"]) == ["00258"]
    s3 = r.summary
    assert s3["aligned"] == 1 and s3["not_aligned"] == [dict(name="00258", why="left out by hand (exclude_series)")]
    assert {s["name"]: bool(s.get("aligned")) for s in TiltSeriesSet.load(P, j3).series} == {"00258": False,
                                                                                            "00260": True}
