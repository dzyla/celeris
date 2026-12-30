# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live used wrongly: the safeguards (a damaged live.json, a wrong pixel size / dose / particle size, a stage on another
collection's job, a vanished movie folder, options out of range, a cleared or deleted stage job, a template applied
twice). CPU only, instant."""
import json
import os

import mrcfile
import numpy as np
import pytest

from celeris import livesession as L
from celeris import livestream as S
from celeris import pipeline as pl
from celeris.moviejobs import ImportSettings, folder_problem, import_job, movie_paths
from celeris.project import Project


def _movies(folder, n=2, frames=1, apix=None):
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        if frames > 1 or apix:
            with mrcfile.new(str(folder / f"m{i}.mrc"), overwrite=True) as m:
                m.set_data(rng.integers(0, 3, (frames, 16, 16)).astype(np.int8))
                if apix:
                    m.voxel_size = apix
        else:
            (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    return folder


def _chain(tmp_path, folder="movies"):
    p = Project(str(tmp_path / "prj"))
    imp = import_job(p, ImportSettings(movies=str(_movies(tmp_path / folder))))
    mc = pl.motion_job(p, imp, pl.MotionSettings(apix=1.0, dose_total=40, figures="none"))
    return p, imp, mc


def test_damaged_live_json_uses_its_previous_copy(tmp_path):
    p = Project(str(tmp_path / "prj"))
    L.set_stage(p, "class2d", options=dict(min_particles=1234))
    L.set_stage(p, "class2d", options=dict(min_particles=4321))        # (the first write kept as live.json.prev)
    path = L.path(p)
    assert os.path.exists(path + ".prev")
    with open(path, "w") as f:
        f.write('{"stages": {"class2d": ')                               # a write cut short
    d = L.load(p)
    assert d["stages"]["class2d"]["options"]["min_particles"] == 1234    # not an empty session
    assert "previous copy" in d["events"][0]["text"]
    with open(path + ".prev") as f:
        prev = json.load(f)
    prev["stages"]["class2d"]["state"] = "running"                      # (the copy older than a stop)
    with open(path + ".prev", "w") as f:
        json.dump(prev, f)
    d = L.load(p)                                                       # (one save older: its states as they were)
    assert d["stages"]["class2d"]["state"] == "running" and "check each card" in d["events"][0]["text"]
    with open(path, "w") as f:
        f.write('{"stages": null}')                                    # JSON, not a session
    assert L.load(p)["stages"]["class2d"]["options"]["min_particles"] == 1234
    with open(path, "w") as f:
        f.write('{"branches": [1]}')
    assert L.load(p)["stages"]["class2d"]["options"]["min_particles"] == 1234
    with open(path + ".prev", "w") as f:
        f.write("[1, 2")
    with pytest.raises(L.state.Damaged, match="cannot be read"):
        L.load(p)
    with pytest.raises(L.state.Damaged):
        L.tick(p)                                                        # nothing written over it
    assert open(path).read() == '{"branches": [1]}'
    assert L.running_stages(p) == []                                     # (the queue's poll goes on)


def test_pixel_size_against_the_movie_header():
    assert pl.apix_mismatch(0.83, 0.83, 1) is None and pl.apix_mismatch(0.832, 0.83, 1) is None
    assert pl.apix_mismatch(0, 0.83, 1) is None and pl.apix_mismatch(1.0, 0.83, 1) is None   # no / placeholder header
    assert pl.apix_mismatch(1.66, 0.83, 2) is None            # super-resolution movies, physical pixel in the header
    w = pl.apix_mismatch(0.415, 0.83, 2)                     # physical pixel given for super-resolution movies
    assert w.startswith("apix ") and "twice" in w and "apix 0.415" in w and "bin 2" in w
    assert "half" in pl.apix_mismatch(1.66, 0.83, 1)
    assert "1.20 x" in pl.apix_mismatch(1.1, 1.32, 1)


def test_motion_card_shows_the_pixel_size_warning(tmp_path):
    p = Project(str(tmp_path / "prj"))
    imp = import_job(p, ImportSettings(movies=str(_movies(tmp_path / "mv", n=1, frames=24, apix=0.5))))
    mc = pl.motion_job(p, imp, pl.MotionSettings(apix=1.0, dose_total=40, figures="none"))
    mv = int(p.movies(imp)["id"].iloc[0])
    p.add_micrograph(mc, mv, str(tmp_path / "x.mrc"), 1.0, (64, 64))
    p.write_summary(mc, pl._movie_summary(p, mc, "running"))
    assert any("twice the 0.5 A" in w for w in p.summary_of(mc)["warnings"])
    L.set_stage(p, "import", job=imp.id)
    L.set_stage(p, "motion", job=mc.id)
    row = next(r for r in L.status(p)["stages"] if r["stage"] == "motion")
    assert "twice the 0.5 A" in row["warn"]


def test_a_dose_per_frame_given_as_the_total_is_refused(tmp_path):
    p = Project(str(tmp_path / "prj"))
    imp = import_job(p, ImportSettings(movies=str(_movies(tmp_path / "mv", n=1, frames=24))))
    with pytest.raises(ValueError, match="looks like the dose of one frame.*24 e/A"):
        pl.motion_job(p, imp, pl.MotionSettings(apix=1.0, dose_total=1.0, figures="none"))
    pl.motion_job(p, imp, pl.MotionSettings(apix=1.0, dose_total=40.0, figures="none"))


def test_check_job_says_the_dose_refusal_the_make_says(tmp_path):
    """prj.check / MCP check_job of a MotionCtf on movies without dose_total answered ok, and the job was then refused
    when made ("total dose (dose_total) is needed for movies"): a new user's check passed and the run did not. The
    check now gives the make's refusals in its words, and a total dose passes both."""
    from celeris.jobs import check_job
    p = Project(str(tmp_path / "prj"))
    imp = import_job(p, ImportSettings(movies=str(_movies(tmp_path / "mv", n=1, frames=24))))
    c = check_job(p, "MotionCtf", {"movies": imp.id}, {"apix": 1.0})
    assert not c["ok"] and "total dose (dose_total) is needed for movies" in c["error"]
    c = check_job(p, "MotionCtf", {"movies": imp.id}, {"apix": 1.0, "dose_total": 1.0})
    assert not c["ok"] and "looks like the dose of one frame" in c["error"]
    assert check_job(p, "MotionCtf", {"movies": imp.id}, {"apix": 1.0, "dose_total": 40.0})["ok"]


def test_a_motion_job_without_voltage_or_cs_says_what_it_assumed(tmp_path, monkeypatch):
    """A MotionCtf made without kv or cs_mm (API / MCP / a script) fitted the CTF at 300 kV / 2.7 mm and said nothing:
    on 200 kV data every defocus is wrong. Its run log and summary now say what was assumed, and quote the voltage of
    an acquisition file beside the movies when one states it; given values (the form sends both) give no warning."""
    from celeris import jobs, moviejobs
    from celeris.pipeline import _movie_summary, optics_note
    p = Project(str(tmp_path / "prj"))
    mv = _movies(tmp_path / "mv", n=1, frames=24)
    imp = import_job(p, ImportSettings(movies=str(mv)))
    j = jobs.new_job(p, "MotionCtf", {"movies": imp.id}, {"apix": 1.0, "dose_total": 40.0})
    w = optics_note(p, p.job(j.id))
    assert "300 kV and Cs 2.7 mm" in w and "kv and cs_mm" in w and w.count(". ") == 0
    assert w in _movie_summary(p, p.job(j.id), "running")["warnings"]
    logged = []
    monkeypatch.setattr("celeris.pipeline.run", lambda *a, **k: {})      # (the run itself is not tested here)
    moviejobs._run_movies(p, p.job(j.id), log=logged.append)
    assert any(w in str(x) for x in logged)
    first = p.movies(imp)["path"].tolist()[0]
    with open(os.path.splitext(first)[0] + ".mdoc", "w") as f:
        f.write("PixelSpacing = 1.0\nVoltage = 200\n")
    assert "states 200 kV" in optics_note(p, p.job(j.id))
    given = jobs.new_job(p, "MotionCtf", {"movies": imp.id}, {"apix": 1.0, "dose_total": 40.0, "kv": 200.0})
    assert optics_note(p, p.job(given.id)) == ""


def test_particle_size_the_micrographs_cannot_hold(tmp_path):
    p, imp, mc = _chain(tmp_path)
    with pytest.raises(ValueError, match="pixels across.*in A"):
        pl.pick_job(p, mc, pl.PickSettings(diameter_a=2.0, figures="none"))      # (apix 1: under 3 pixels)
    mv = int(p.movies(imp)["id"].iloc[0])
    p.add_micrograph(mc, mv, str(tmp_path / "x.mrc"), 2.0, (400, 500))   # (the catalog's pixel size judges)
    with pytest.raises(ValueError, match="pixels across"):
        pl.pick_job(p, mc, pl.PickSettings(diameter_a=5.0, figures="none"))
    pk = pl.pick_job(p, mc, pl.PickSettings(diameter_a=150.0, figures="none"))
    with pytest.raises(ValueError, match="pixels across"):                          # changed on its page
        from celeris.scheduler import _settings_checks
        _settings_checks(p, pk, "Pick", pl.PickSettings(diameter_a=1.5, figures="none"))
    with pytest.raises(ValueError, match="pixels across"):                          # changed from now on (Live)
        S.checked(p, pk, {"diameter_a": [150.0, 1.5]})
    with pytest.raises(ValueError, match="pixels across"):                          # filament: its width judges
        pl.pick_job(p, mc, pl.PickSettings(diameter_a=200.0, filament_width_a=4.0, figures="none"))
    pl.pick_job(p, mc, pl.PickSettings(diameter_a=4.0, filament_width_a=80.0, figures="none"))


def test_a_pixel_size_change_keeps_the_pickers_able_to_see(tmp_path):
    p, imp, mc = _chain(tmp_path)
    pk = pl.pick_job(p, mc, pl.PickSettings(diameter_a=10.0, figures="none"))
    L.set_stage(p, "import", job=imp.id)
    L.set_stage(p, "motion", job=mc.id)
    L.set_stage(p, "pick", job=pk.id)
    with pytest.raises(ValueError, match="change its particle size first"):
        S.checked(p, mc, {"bin": [1.0, 4.0]})                     # 4 A/px: 10 A is 2.5 pixels
    S.checked(p, mc, {"bin": [1.0, 2.0]})


def test_more_settings_need_every_item_again():
    for k in ("dose_total", "first_frame", "last_frame", "gain", "phase_shift", "stain"):
        assert k in S.ONLY_AGAIN["MotionCtf"]
    assert {"diameter_a", "templates", "pick_on"} <= S.ONLY_AGAIN["Pick"]
    assert {"dark", "select", "recenter", "membrane_subtract"} <= S.ONLY_AGAIN["Extract"]


def test_stage_on_another_collection(tmp_path):
    p, imp, mc = _chain(tmp_path)
    imp2 = import_job(p, ImportSettings(movies=str(_movies(tmp_path / "other"))))
    L.set_stage(p, "import", job=imp2.id)
    with pytest.raises(ValueError, match="corrects the movies of"):
        L.set_stage(p, "motion", job=mc.id)
    L.set_stage(p, "import", job=imp.id)
    L.set_stage(p, "motion", job=mc.id, state="running")
    with pytest.raises(ValueError, match="stop the line"):       # the Import replaced while Motion runs on the old one
        L.set_stage(p, "import", job=imp2.id)
    L.set_stage(p, "motion", state="stopped")
    L.set_stage(p, "import", job=imp2.id, state="running")      # stopped: allowed, and the Motion card says why it waits
    L.set_stage(p, "motion", state="running")
    L.tick(p)
    row = next(r for r in L.status(p)["stages"] if r["stage"] == "motion")
    assert "corrects the movies of" in (row.get("why") or "")


def test_folder_gone_is_said(tmp_path):
    p, imp, mc = _chain(tmp_path)
    L.set_stage(p, "import", job=imp.id, state="running")
    os.rename(tmp_path / "movies", tmp_path / "moved")
    L.tick(p)
    st = L.status(p)
    imp_row = next(r for r in st["stages"] if r["stage"] == "import")
    assert "not there" in st["movies"]["missing"] and "not there" in imp_row["warn"]
    (tmp_path / "empty").mkdir()
    assert folder_problem(str(tmp_path / "empty")) is None                       # empty: the microscope has not written
    with pytest.raises(ValueError, match="yet"):
        import_job(p, ImportSettings(movies=str(tmp_path / "empty")))
    with pytest.raises(ValueError, match="not there"):
        import_job(p, ImportSettings(movies=str(tmp_path / "nowhere" / "*.tif")))


def test_glob_takes_movies_only(tmp_path):
    f = _movies(tmp_path / "mv")
    (f / "m0.mdoc").write_text("x")
    (f / "m0.xml").write_text("x")
    got = [os.path.basename(x) for x in movie_paths(str(f / "m0*"))]
    assert got == ["m0.tif"]
    (f / "m9.st").write_bytes(b"x" * 64)                                   # (an MRC movie of another name)
    assert [os.path.basename(x) for x in movie_paths(str(f / "m9*"))] == ["m9.st"]


def test_card_options_out_of_range(tmp_path):
    p = Project(str(tmp_path / "prj"))
    for stage, opt in (("import", dict(end_after_s=5.0)), ("import", dict(stable_s=-1.0)),
                       ("class2d", dict(every_s=0.0)), ("class2d", dict(grow=0.9)),
                       ("select", dict(min_share=5.0)), ("class2d", dict(min_particles=-10)),
                       ("class2d", dict(step=float("nan")))):
        with pytest.raises(ValueError):
            L.set_stage(p, stage, options=opt)
    assert L.load(p)["stages"]["import"]["options"]["end_after_s"] == 3600.0     # nothing stored
    L.set_stage(p, "abinitio", options=dict(settings=dict(sym="d 7")))
    assert L.load(p)["stages"]["abinitio"]["options"]["settings"]["sym"] == "D7"
    with pytest.raises(ValueError, match="not a point group"):
        L.set_stage(p, "abinitio", options=dict(settings=dict(sym="C2x")))
    d = L.load(p)
    d["route"] = "template"                                              # (the template route's own stage)
    L.save(p, d)
    with pytest.raises(ValueError, match="not a point group"):
        L.set_stage(p, "reconstruct", options=dict(sym="X5"))
    L.set_stage(p, "reconstruct", options=dict(sym="c 3"))
    assert L.load(p)["stages"]["reconstruct"]["options"]["sym"] == "C3"


def test_a_running_movie_stage_job_is_not_cleared(tmp_path):
    p, imp, mc = _chain(tmp_path)
    L.set_stage(p, "import", job=imp.id)
    L.set_stage(p, "motion", job=mc.id)
    p.set_status(mc, "running", {})
    p.update_params(p.job(mc.id), live=False)
    L.set_stage(p, "motion", job="")                                     # (a regular job: taken off, it ends alone)
    L.set_stage(p, "motion", job=mc.id)
    p.update_params(p.job(mc.id), live=True, run_live=True)              # runs live, waits for new input: refused
    with pytest.raises(ValueError, match="stop the Motion"):
        L.set_stage(p, "motion", job="")
    assert L.load(p)["stages"]["motion"]["job"] == mc.id
    p.set_status(mc, "cancelled", {})
    L.set_stage(p, "motion", job="")
    assert L.load(p)["stages"]["motion"]["job"] is None


def test_a_bad_option_changes_nothing_else(tmp_path, monkeypatch):
    p, imp, mc = _chain(tmp_path)
    L.set_stage(p, "import", job=imp.id)
    retired = []
    monkeypatch.setattr(L.replace, "_retire", lambda project, jid, *a, **k: retired.append(jid))
    with pytest.raises(ValueError, match="end_after_s"):
        L.set_stage(p, "import", job=imp.id, options=dict(end_after_s=1.0))
    assert retired == []


def test_a_running_stage_job_is_not_deleted(tmp_path):
    p, imp, mc = _chain(tmp_path)
    p.set_status(mc, "finished", {})
    L.set_stage(p, "import", job=imp.id)
    L.set_stage(p, "motion", job=mc.id, state="running")
    d = L.load(p)
    d["stages"]["motion"]["state"] = "running"
    L.save(p, d)
    with pytest.raises(ValueError, match="Live session's motion stage"):
        p.delete_job(p.job(mc.id))
    d["stages"]["motion"]["state"] = "stopped"
    L.save(p, d)
    p.delete_job(p.job(mc.id))


def test_template_pickers_not_added_twice(tmp_path):
    from celeris import livetemplates as T
    p = Project(str(tmp_path / "prj"))
    d = L.load(p)
    d["stages"]["pick"]["tpl_pickers"] = [dict(type="Pick", settings={}, template="two-pickers", key="k1")]
    assert T._has_pickers(p, d, "two-pickers") and not T._has_pickers(p, d, "other")
    with open(L.path(p), "w") as f:
        json.dump(d, f)
    name = next(t["name"] for t in T.listing() if t.get("pickers") and not t.get("nodes"))
    d["stages"]["pick"]["tpl_pickers"][0]["template"] = name
    L.save(p, d)
    with pytest.raises(ValueError, match="already has"):                 # (a pickers-only template: the check
        T.apply(p, name)                                                 # under the lock catches it)


def test_a_worker_whose_input_will_not_come_back_is_said(tmp_path):
    import time
    p, imp, mc = _chain(tmp_path)
    pk = pl.pick_job(p, mc, pl.PickSettings(diameter_a=150.0, figures="none"))
    L.set_stage(p, "import", job=imp.id)
    L.set_stage(p, "motion", job=mc.id)
    L.set_stage(p, "pick", job=pk.id)
    p.set_status(mc, "failed", {})
    p.update_params(p.job(mc.id), run_finished=time.time())
    d = L.load(p)
    d["stages"]["motion"]["gave_up"] = "waits for disk space"            # (a wait that goes on by itself: not gone)
    L.save(p, d)
    p.update_params(p.job(mc.id), run_finished=time.time() - 2 * L.movies.INPUT_GONE_S)
    assert L.movies._input_gone(L.ticker._Tick(p, L.load(p)), "pick") is None
    p.update_params(p.job(mc.id), run_finished=time.time())
    d["stages"]["motion"]["terminal_failure"] = "x"
    L.save(p, d)
    t = L.ticker._Tick(p, L.load(p))
    assert L.movies._input_gone(t, "pick") is None                       # (ended just now: it may still be resumed)
    p.update_params(p.job(mc.id), run_finished=time.time() - 2 * L.movies.INPUT_GONE_S)
    t = L.ticker._Tick(p, L.load(p))
    assert "will not be started again" in L.movies._input_gone(t, "pick")
    d = L.load(p)
    d["stages"]["motion"].pop("terminal_failure")
    d["stages"]["motion"]["state"] = "running"                          # the session will start it again: wait
    L.save(p, d)
    assert L.movies._input_gone(L.ticker._Tick(p, L.load(p)), "pick") is None
    p.update_params(p.job(mc.id), live_yield=True)                      # (made room on its GPU: it resumes)
    d["stages"]["motion"]["state"] = "stopped"
    L.save(p, d)
    assert L.movies._input_gone(L.ticker._Tick(p, L.load(p)), "pick") is None


def test_the_fullest_disk_the_session_writes_to(tmp_path, monkeypatch):
    import shutil
    from collections import namedtuple
    p, imp, mc = _chain(tmp_path)
    L.set_stage(p, "import", job=imp.id)
    L.set_stage(p, "motion", job=mc.id)
    other = tmp_path / "bulk" / "002"
    other.mkdir(parents=True)
    os.makedirs(os.path.join(p.root, "data"), exist_ok=True)
    data = os.path.join(p.root, "data", f"{mc.id:03d}")
    if os.path.isdir(data):
        shutil.rmtree(data)
    os.symlink(other, data)                                             # (data/NNN on another disk)
    real_stat, real_usage = os.stat, shutil.disk_usage

    def stat(path, *a, **k):
        r = real_stat(path, *a, **k)
        if os.path.realpath(path) == str(other):
            v = list(r[:10])
            v[2] = r.st_dev + 1
            return os.stat_result(v)
        return r
    U = namedtuple("U", "total used free")
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: U(1, 1, 3e9 if str(other) in str(path) else 500e9)
                        if os.path.exists(path) else real_usage(path))
    free, where = L.counts._fullest_disk(p, L.load(p))
    assert free == 3.0 and where == str(other)
    st = L.status(p)
    assert st["low_disk"] and st["disk_path"] == str(other)


def test_a_persons_changes_to_the_session_are_in_the_audit_trail(tmp_path):
    """Start / pause / stop of a stage, its options, the session's choices and the review switch leave an audit entry
    (live.stage_changed / live.session_changed), as a Live node's changes do; the tick's own changes leave none."""
    from celeris import audit, livereview
    from celeris import livesession as L
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))

    def entries(action):
        return [e["details"] for e in audit.entries(p, action=action)]
    L.set_stage(p, "class2d", state="running")
    L.set_stage(p, "select", options=dict(rule="auto"))
    L.set_stage(p, "class2d", state="stopped")
    got = entries("live.stage_changed")
    assert [(e["stage"], e.get("state"), e.get("options")) for e in got] == [
        ("class2d", "running", None), ("select", None, {"rule": "auto"}), ("class2d", "stopped", None)]
    with pytest.raises(ValueError):
        L.set_stage(p, "select", options=dict(rule="no such rule"))       # refused: nothing recorded
    assert len(entries("live.stage_changed")) == 3
    L.configure(p, gpu_yield=True)
    livereview.answer(p, "unattended", on=True)
    assert [sorted(e) for e in entries("live.session_changed")] == [["gpu_yield"], ["on", "review"]]
    n = len(entries("live.stage_changed"))
    L.tick(p)                                                             # the session's own look: not a person's
    assert len(entries("live.stage_changed")) == n


def test_a_stop_with_a_refused_option_stops_nothing_and_the_job_form_is_recorded(tmp_path, monkeypatch):
    """A Stop sent with an option that is refused stopped the stage's job first and then raised: the job stopped, the
    stage's change neither saved nor recorded. The options go first, whole. And a continuous 2D job made through its
    job form becomes the stage's job as a person's change: recorded like set_stage's."""
    from celeris import audit, scheduler
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "select", state="running")
    p.set_status(p.job(ex.id), "queued", {})
    stopped = []
    monkeypatch.setattr(scheduler, "cancel", lambda project, job: stopped.append(1))
    with pytest.raises(ValueError, match="rule"):
        L.set_stage(p, "select", state="stopped", options=dict(rule="nonsense"))
    assert L.load(p)["stages"]["select"]["state"] == "running"
    with pytest.raises(ValueError):
        L.set_stage(p, "extract", state="stopped", options=dict(nonsense=1))
    assert not stopped and L.load(p)["stages"]["extract"]["state"] != "stopped"
    monkeypatch.undo()
    L.set_stage(p, "class2d", state="running")
    n0 = len(audit.entries(p, action="live.stage_changed"))
    p.set_status(p.job(ex.id), "running", {})
    p.update_params(p.job(ex.id), live=True, run_live=True)
    monkeypatch.setattr(L.movies, "_cluster_forms", lambda: True)
    assert L.movies.requested_stream(p, "Class2D", dict(particles=ex.id), dict(stream=True, n_classes=10))
    j = L.movies.queue_user_job(p, "Class2D", dict(particles=ex.id), dict(stream=True, n_classes=10), "form")
    assert L.load(p)["stages"]["class2d"]["job"] == j.id
    new = [e["details"] for e in audit.entries(p, action="live.stage_changed")]
    assert len(new) == n0 + 1 and any(e["stage"] == "class2d" and e["stage_job"] == j.id for e in new), new


def test_a_request_with_a_job_and_a_refused_part_does_nothing(tmp_path, monkeypatch):
    """A stage's job chosen together with an option or a state that is refused: the job change was done first (the
    former job retired, the new one marked the session's), then the request raised and nothing was saved - the old job
    stopped under a stage that still named it. Every part is asked before any is done."""
    from celeris.livesession import replace as rp
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    ex2 = p.new_job("Extract", dict(picks=pk.id), [pk], "second")
    p.set_status(ex2, "queued", {})
    retired = []
    monkeypatch.setattr(rp, "_retire", lambda project, old, **k: retired.append(old))
    before = L.load(p)["stages"]["extract"]
    for bad in (dict(options=dict(nonsense=1)), dict(state="going"), dict(options=dict(lane=3.5, nonsense=2))):
        with pytest.raises(ValueError):
            L.set_stage(p, "extract", job=ex2.id, **bad)
        assert not retired, bad
        assert not p.job(ex2.id).params.get("live"), bad
        assert L.load(p)["stages"]["extract"] == before, bad
    pk2 = p.new_job("Pick", dict(micrographs=mc.id), [mc], "second")
    p.set_status(pk2, "queued", {})
    for bad in (dict(merge_rule="nonsense"), dict(merge_min_sources=5), dict(also=[pk2.id])):
        with pytest.raises(ValueError):                      # (its own job named as an extra picker: refused first too)
            L.set_stage(p, "pick", job=pk2.id, options=bad)
        assert not retired and not p.job(pk2.id).params.get("live"), bad
    L.set_stage(p, "extract", job=ex2.id, state="running")               # (the whole request, when nothing is refused)
    assert retired == [ex.id] and L.load(p)["stages"]["extract"]["job"] == ex2.id


def test_a_tick_that_fails_every_time_says_why_on_the_page(tmp_path, monkeypatch):
    """live.json that cannot be written (a disk quota, a full disk, the folder's permissions): every tick raised, the
    dashboard logged it once, and the page read only "not ticking (dashboard restarted? another project open?)" - the
    session did nothing and the user was given the wrong cause. status() now carries the tick's error until a tick
    goes through."""
    p = Project(str(tmp_path / "prj"))
    L.set_stage(p, "class2d", state="running")
    real = L.state.save

    def quota(project, d):
        raise OSError(122, "Disk quota exceeded")
    monkeypatch.setattr(L.state, "save", quota)
    for _ in range(2):
        with pytest.raises(OSError):
            L.tick(p)
    s = L.status(p)
    assert s["running"] and s["ticked_s"] is None
    assert "Disk quota exceeded" in s["tick_error"]["text"] and s["tick_error"]["since_s"] >= 0
    monkeypatch.setattr(L.state, "save", real)
    L.tick(p)
    assert L.status(p)["tick_error"] is None
