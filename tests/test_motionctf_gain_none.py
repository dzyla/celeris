# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MotionCtf gain "none" (a quick run): no gain applied - also not a gain file found beside the movies -, no orientation
search, no fixed-pattern check, no gain defect report; motion correction as without a gain; the summary, the Live
card line and the gain card say the gain was off; Polish of such a job reads the movies without a gain; only the exact
"none" (a legacy file named "None" is read). A default run (gain empty) still runs the check.
    pytest -q tests/test_motionctf_gain_none.py       (CPU: CELERIS_DEVICE=cpu)
"""
import json
import sys

import numpy as np
import pytest
import torch

from celeris import gainest as ge
from celeris import gpu
from celeris import preprocess as pp

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

NY, NX = 160, 192


def _sens(seed=3, shape=(NY, NX)):
    r = np.random.default_rng(seed)
    return np.clip(1 + 0.08 * r.standard_normal(shape), 0.4, None)


def _write(path, a, dtype=np.uint16):
    import mrcfile
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(np.asarray(a).astype(dtype))
        m.voxel_size = 1.0


def _project(tmp_path, n=8, frames=6, shape=(NY, NX)):
    """n uncorrected counting movies of one detector, its gain reference beside them (what Import lists as
    gain_files)."""
    from celeris.project import Project
    raw = tmp_path / "raw"
    raw.mkdir()
    s = _sens(shape=shape)
    paths = []
    for i in range(n):
        r = np.random.default_rng(100 + i)
        p = raw / f"movie_{i:03d}.mrc"
        _write(p, r.poisson(3.0 * s[None].repeat(frames, 0)))
        paths.append(str(p))
    _write(raw / "gain_ref.mrc", 1.0 / s, np.float32)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    return prj, imp, paths, str(raw / "gain_ref.mrc")


def _motion(prj, imp, gain, label):
    from celeris import pipeline as pl
    return pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=18.0, gain=gain, patches=0, ctf="none",
                                                     junk_mask="off", figures="none"), label=label)


def _mics(prj, job):
    rows = prj.micrographs(job).sort_values("movie_id")
    return [_read(prj.abs(p)) for p in rows["path"]]


def _read(path):
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        return np.array(m.data, dtype=np.float32)


GAIN_WORK = ((pp, "orient_gain"), (pp, "orientation_scores"), (pp, "oriented_gain"), (pp, "read_gain"),
             (pp, "gain_defects"), (ge, "check_add"), (ge, "check_flush"), (ge, "evaluate"), (ge, "movie_gain"),
             (ge, "estimate"), (ge, "live_due"), (ge, "live_step"))


def _record_gain_work(monkeypatch):
    """Every gain function wrapped to record its call and then run as it does (nothing raised that production code
    could catch); motion correction recorded when it is given the fixed-pattern check's hook. The list must stay
    empty."""
    from celeris import pipeline_movie
    calls = []

    def wrap(mod, name):
        orig = getattr(mod, name)

        def f(*a, **k):
            calls.append(name)
            return orig(*a, **k)
        monkeypatch.setattr(mod, name, f)
    for mod, name in GAIN_WORK + ((pipeline_movie, "gain_report"), (pipeline_movie, "gain_for")):
        wrap(mod, name)
    init = ge.PatternCheck.__init__

    def pc_init(self, *a, **k):
        calls.append("PatternCheck")
        init(self, *a, **k)
    monkeypatch.setattr(ge.PatternCheck, "__init__", pc_init)
    mc_orig = pp.motion_correct

    def mc(*a, **k):
        if k.get("on_sum") is not None:
            calls.append("motion_correct(on_sum)")
        return mc_orig(*a, **k)
    monkeypatch.setattr(pp, "motion_correct", mc)
    return calls


def test_gain_none_runs_motion_without_any_gain_work(tmp_path, monkeypatch):
    from celeris import pipeline as pl
    from celeris.moviejobs import gain_files
    from celeris.gaincheck_api import card
    prj, imp, paths, gfile = _project(tmp_path)
    assert gain_files(paths) == [gfile]                 # the gain Import finds beside the movies
    ref = _motion(prj, imp, "", "ref")                  # the default run (gain empty): the check runs as before
    pl.run(prj, [prj.job(ref.id)], log=lambda *a: None)
    s_ref = prj.summary_of(prj.job(ref.id))
    assert s_ref["fixed_pattern"]["verdict"] == "uncorrected" and not s_ref.get("gain_off")
    assert pl.gain_line(s_ref, prj.job(ref.id).params)["warn"]

    mc = _motion(prj, imp, "none", "quick")
    calls = _record_gain_work(monkeypatch)
    pl.run(prj, [prj.job(mc.id)], log=lambda *a: None)
    assert calls == []
    j = prj.job(mc.id)
    assert j.status == "finished", j.status
    s = prj.summary_of(j)
    assert s.get("gain_off") is True and "not measured" in s.get("gain_note", "")
    assert "fixed_pattern" not in s and "gain_defects" not in s
    assert not any("fixed pattern" in w or "gain-corrected" in w for w in s.get("warnings") or []), s.get("warnings")
    assert "gain_orientation" not in j.params
    assert not j.find(ge.REPORT) and not j.find(pl.GAIN_REPORT)
    a, b = _mics(prj, ref), _mics(prj, j)               # the same micrographs as without a gain, bit for bit
    assert len(a) == len(b) == len(paths) and all(np.array_equal(x, y) for x, y in zip(a, b))
    line = pl.gain_line(s, j.params)
    assert not line["warn"] and "off" in line["text"]
    c = card(prj, j)
    assert c["gain_off"] is True and c["fixed_pattern"] is None and c["defects"] is None
    assert "gain_off" not in card(prj, prj.job(ref.id))   # (other answers as before: no new key)


@pytest.mark.parametrize("stored", [False, True])
def test_polish_of_a_gain_none_job_reads_no_gain(tmp_path, monkeypatch, stored):
    from celeris import polish as po
    prj, imp, paths, gfile = _project(tmp_path, n=1)
    mid = int(prj.movies(imp)["id"].iloc[0])
    fr = pp.read_movie(paths[0])
    out = {}
    for gain in ("", "none"):
        mc = prj.new_job("MotionCtf", dict(apix=1.0, dose_total=18.0, bin=1.0, patches=0, gain=gain), [imp])
        pj = prj.new_job("Polish", dict(micrographs=mc.id), [mc])
        if stored:                                      # the job's stored motion (Polish does not correct it again)
            m = pp.motion_correct(fr, None, 1.0, 3.0, patches=0, keep_frames=True)
            with open(mc.per_movie("Stats", prj.movie(mid), ".json"), "w", encoding="utf-8") as f:
                json.dump(dict(shifts=m.shifts.tolist(), local=None), f)
        calls = _record_gain_work(monkeypatch) if gain == "none" else []
        before = dict(prj.job(mc.id).params)
        got = po._movie_frames(prj, mc, mid, fr, job=pj)
        assert calls == []
        out[gain] = got.frames()
        assert prj.job(mc.id).params == before          # nothing written upstream
        assert "gain_orientation" not in prj.job(pj.id).params
    assert torch.equal(out[""], out["none"])


def test_gain_none_kept_by_presets_and_accepted_at_make(tmp_path):
    from celeris import jobpresets as jp
    from celeris import pipeline as pl
    from celeris import pipeline_jobs
    vals, dropped = jp.non_default("MotionCtf", {"gain": "none"})
    assert vals == {"gain": "none"} and dropped == []
    pipeline_jobs.check_motion(pl.MotionSettings(apix=1.0, dose_total=10.0, gain="none"))
    with pytest.raises(Exception):                      # gain_base is read only by gain estimate: refused with none
        pipeline_jobs.check_motion(pl.MotionSettings(apix=1.0, dose_total=10.0, gain="none", gain_base="/x/gain.mrc"))
    assert ge.gain_off("none") and not ge.gain_off("") and not ge.gain_off("estimate")
    assert not ge.gain_off("/data/none/gain.mrc")
    from celeris.uimeta import TYPES
    assert "none" in [c[0] for c in TYPES["MotionCtf"]["fields"]["gain"]["choices"]]


def test_gain_none_with_the_jobs_default_settings(tmp_path, monkeypatch):
    """Only pixel size, dose and gain given: local motion (patches 5), the CTF fit, junk masking and figures as the
    defaults set them. No gain work is reached, and the micrographs are those of the same job with gain empty."""
    from celeris import pipeline as pl
    prj, imp, paths, gfile = _project(tmp_path, n=3, frames=8, shape=(1024, 1024))
    ref = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=24.0), label="ref")
    pl.run(prj, [prj.job(ref.id)], log=lambda *a: None)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=24.0, gain="none"), label="quick")
    d = pl.MotionSettings(apix=1.0, dose_total=24.0)
    assert (d.patches, d.ctf, d.junk_mask) == (5, "fit", "auto")
    calls = _record_gain_work(monkeypatch)
    pl.run(prj, [prj.job(mc.id)], log=lambda *a: None)
    assert calls == []
    j = prj.job(mc.id)
    assert j.status == "finished" and prj.summary_of(j).get("gain_off") is True
    a, b = _mics(prj, prj.job(ref.id)), _mics(prj, j)
    assert len(a) == len(b) == 3 and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_a_legacy_gain_named_None_is_still_a_file(tmp_path, monkeypatch):
    """Only the exact "none" turns the gain off: a job made before it with gain "None" named a file (here in the
    working directory) and reads it as before."""
    from celeris import pipeline_movie
    prj, imp, paths, gfile = _project(tmp_path, n=1)
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "None", 1.0 / _sens(), np.float32)
    mc = prj.new_job("MotionCtf", dict(apix=1.0, dose_total=18.0, patches=0, gain="None"), [imp])
    calls = _record_gain_work(monkeypatch)
    mv = prj.movie(int(prj.movies(imp)["id"].iloc[0]))
    g, name, _ = pipeline_movie.movie_gain(prj, mc, mv, pp.read_movie(paths[0]), log=lambda *a: None)
    assert "read_gain" in calls and g is not None and name not in (None, pp.GAIN_UNMATCHED), (calls, name)



def test_a_missing_gain_file_is_refused_when_the_movies_are_there(tmp_path):
    """A gain path that names no file, on movies already on disk: refused when the job is made (not after
    NONE_READ_STOP movies of a run). A tutorial project (tutorial.json: its chain is made before the download ends) and
    an Import whose movies are not there yet are made and checked by the run."""
    import os
    from celeris import pipeline as pl
    from celeris import tutorial as tut
    from celeris.project import Project
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "m0.tif").write_bytes(b"x" * 64)
    s = pl.MotionSettings(apix=1.0, dose_total=40, figures="none", gain=str(raw / "gain_typo.mrc"))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies([str(raw / "m0.tif")])
    with pytest.raises(ValueError, match="gain_typo.mrc"):
        pl.motion_job(prj, imp, s)
    (raw / "gain_typo.mrc").write_bytes(b"\0")                         # the file there: made
    assert pl.motion_job(prj, imp, s).type == "MotionCtf"
    os.remove(raw / "gain_typo.mrc")
    tp = Project(str(tmp_path / "tut"))                                # a tutorial project: made
    with open(os.path.join(tp.root, tut.STATE), "w", encoding="utf-8") as f:
        json.dump(dict(dataset="betagal"), f)
    assert pl.motion_job(tp, tp.import_movies([str(raw / "m0.tif")]), s).type == "MotionCtf"
    later = Project(str(tmp_path / "later"))                           # movies not there yet: made
    assert pl.motion_job(later, later.import_movies([str(tmp_path / "coming" / "m1.tif")]), s).type == "MotionCtf"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes run on POSIX")
def test_motion_accepts_a_gain_path_only_on_the_worker(tmp_path, monkeypatch):
    from celeris import lanes, scheduler

    p, imp, _, _ = _project(tmp_path, n=1)
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    dashboard, worker = tmp_path / "dashboard", tmp_path / "worker"
    worker.mkdir()
    _write(worker / "gain.mrc", np.ones((4, 4)), np.float32)
    lanes.save(p, dict(name="worker", kind="slurm", queue="gpu", path_map=[[str(dashboard), str(worker)]]),
               scope="project")
    gain = str(dashboard / "gain.mrc")
    settings = dict(apix=1.0, dose_total=18.0, gain=gain)
    with pytest.raises(ValueError, match="gain.mrc"):
        scheduler.queue_job(p, "MotionCtf", {"movies": imp.id}, settings, queue=False)
    j = scheduler.queue_job(p, "MotionCtf", {"movies": imp.id}, settings, lane="worker", queue=False)
    assert p.job(j.id).params["gain"] == gain and p.job(j.id).params["lane"]["name"] == "worker"

    replacement = tmp_path / "raw" / "other_movie.mrc"
    _write(replacement, np.ones((2, 4, 4)))
    other = p.import_movies([str(replacement)])
    scheduler.queue_made(p, j)
    edited = scheduler.edit_job(p, j, inputs={"movies": other.id})
    assert edited.inputs == [other.id]
    assert edited.params["gain"] == gain and edited.params["lane"]["name"] == "worker"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows strips trailing spaces from filenames")
def test_motion_checks_the_exact_gain_filename(tmp_path):
    p, imp, _, plain = _project(tmp_path, n=1)
    gain = plain + " "
    with pytest.raises(ValueError, match="gain_ref.mrc"):
        _motion(p, imp, gain, "missing")

    _write(gain, np.ones((4, 4)), np.float32)
    (tmp_path / "raw" / "gain_ref.mrc").unlink()
    j = _motion(p, imp, gain, "present")
    assert j.params["gain"] == gain
    np.testing.assert_array_equal(pp.read_gain(j.params["gain"]), np.ones((4, 4)))
