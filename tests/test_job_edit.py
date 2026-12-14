# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's Change settings or inputs… is one change, all or nothing (scheduler.edit_job, /api/project/edit).

It was two calls: /api/project/inputs made the job again under a new number and queued it with its old settings, then
/api/project/settings wrote the form's settings. A refused setting (or a page closed in between) left the remade job
queued with the old settings, and the queue ran it so.

    CELERIS_DEVICE=cpu pytest -q tests/test_job_edit.py
"""
import pytest

from celeris.project import Project
from celeris.scheduler import queue_job


def _job(p, type_, label, status="finished"):
    j = p.new_job(type_, {}, [], label)
    p.set_status(j, status, {})
    return j


@pytest.fixture
def chain(tmp_path, monkeypatch):
    """Two finished particle jobs and a map; a Refine3D queued on the first, a second Refine3D queued on it (its
    particles, poses and reference); a TestClient on the project."""
    from fastapi.testclient import TestClient
    from celeris import scheduler, webapp
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(scheduler, "next_job", lambda *a, **k: None)     # (the dashboard's queue starts nothing here)
    p = Project(str(tmp_path / "prj"))
    x, y, m = _job(p, "Extract", "x"), _job(p, "Extract", "y"), _job(p, "ImportMap", "m")
    a = queue_job(p, "Refine3D", dict(particles=x.id, reference=m.id), dict(sym="C1"))
    b = queue_job(p, "Refine3D", dict(particles=a.id, reference=a.id), {})
    c = TestClient(webapp.create(str(tmp_path / "wd"), p.root))
    return dict(p=p, x=x, y=y, m=m, a=a, b=b, c=c, h={"X-Celeris-Project": p.root})


def _ids(p):
    return sorted(int(i) for i in p.jobs()["id"])


def _edit(t, **body):
    return t["c"].post("/api/project/edit", json=dict(job=t["a"].name, **body), headers=t["h"])


@pytest.mark.parametrize("bad", [dict(sym="Q7"),                          # refused by the settings' own checks
                                 dict(n_iter="abc"),
                                 dict(reference_map="/nowhere/map.mrc"),  # refused against the inputs (jobs.check_job)
                                 dict(mask="2")])                         # a setting naming another job
def test_refused_setting_leaves_the_job_as_it_was(chain, bad):
    """New inputs with a setting that is refused: the job stays queued under its number with its inputs and settings,
    no job is made (no number taken), and the job queued on it still names it."""
    p, a, b = chain["p"], chain["a"], chain["b"]
    before = _ids(p)
    params, inputs = dict(p.job(a.id).params), list(p.job(a.id).inputs)
    b_before = (list(p.job(b.id).inputs), dict(p.job(b.id).params))
    r = _edit(chain, inputs=dict(particles=chain["y"].id), settings=bad)
    assert r.status_code == 400, r.text
    assert _ids(p) == before                                  # nothing made, nothing deleted
    cur = p.job(a.id)
    assert cur.status == "queued" and cur.inputs == inputs
    assert {k: v for k, v in cur.params.items() if k != "updated"} == {k: v for k, v in params.items()
                                                                       if k != "updated"}
    assert (list(p.job(b.id).inputs), dict(p.job(b.id).params)) == b_before
    n = p.new_job("Extract", {}, [], "next")                  # the counter did not move
    assert n.id == max(before) + 1


def test_good_edit_makes_one_job_with_inputs_and_settings(chain):
    """New inputs and new settings: one new job holding both, queued; the old one gone; settings it was not given stay
    as they were."""
    p, a, y = chain["p"], chain["a"], chain["y"]
    before = _ids(p)
    old_res = p.job(a.id).params["max_res_a"]
    r = _edit(chain, inputs=dict(particles=y.id), settings=dict(sym="C2", n_iter="7"))
    assert r.status_code == 200, r.text
    after = _ids(p)
    made = sorted(set(after) - set(before))
    assert len(made) == 1 and set(before) - set(after) == {a.id}
    n = p.job(made[0])
    assert n.name == r.json()["job"] and n.status == "queued"
    assert n.params["particles"] == y.id and y.id in n.inputs and chain["x"].id not in n.inputs
    assert n.params["sym"] == "C2" and n.params["n_iter"] == 7 and n.params["max_res_a"] == old_res
    from celeris import audit
    assert len(audit.entries(p, action="job.inputs_changed")) == 1


def test_downstream_job_is_repointed_once(chain):
    """The job queued on the edited one takes the new job, once: its own number, its inputs naming the new job a
    single time, its poses and reference from it."""
    p, a, b, y = chain["p"], chain["a"], chain["b"], chain["y"]
    r = _edit(chain, inputs=dict(particles=y.id), settings=dict(sym="C3"))
    assert r.status_code == 200, r.text
    n = p.job(r.json()["job"])
    cur = p.job(b.id)
    assert cur.id == b.id and cur.status == "queued"
    assert cur.inputs.count(n.id) == 1 and a.id not in cur.inputs
    assert cur.params["poses"] == n.id and cur.params["reference"] == n.id and cur.params["particles"] == y.id
    assert sum(1 for k in p.jobs().itertuples() if p.job(int(k.id)).type == "Refine3D") == 2


def test_settings_only_and_refused_lane(chain, monkeypatch):
    """The same inputs: the settings change in place (same number). A lane the job cannot run on is refused before
    the settings are written."""
    p, a = chain["p"], chain["a"]
    r = _edit(chain, settings=dict(sym="D2"))
    assert r.status_code == 200, r.text
    assert r.json()["job"] == a.name and p.job(a.id).params["sym"] == "D2"
    from celeris import cluster

    def refuse(*args, **kw):
        raise ValueError("not on that lane")
    monkeypatch.setattr(cluster, "check_queueable", refuse)
    r = _edit(chain, settings=dict(sym="C4"), lane="elsewhere")
    assert r.status_code == 400 and "not on that lane" in r.text
    assert p.job(a.id).params["sym"] == "D2"
    r = _edit(chain, inputs=dict(particles=chain["y"].id), settings=dict(sym="C4"), lane="elsewhere")
    assert r.status_code == 400 and p.job(a.id).status == "queued" and p.job(a.id).params["sym"] == "D2"


def test_a_failure_after_the_old_job_left_the_queue_finishes_the_edit(chain, monkeypatch):
    """Once the old job is out of the queue the edit is made whatever fails after (here the downstream jobs'
    job.json): the new job queued, every job queued on the old one pointing at it, the old one gone, no refusal, the
    failure in the audit entry."""
    p, a, b, y, m = chain["p"], chain["a"], chain["b"], chain["y"], chain["m"]
    b2 = queue_job(p, "Refine3D", dict(particles=a.id, reference=m.id), {})
    down = {b.id, b2.id}
    real = Project._write_job_json

    def broken(self, job):
        if job.id in down:
            raise OSError("disk full")
        return real(self, job)
    monkeypatch.setattr(Project, "_write_job_json", broken)
    r = _edit(chain, inputs=dict(particles=y.id), settings=dict(sym="C2"))
    assert r.status_code == 200, r.text
    n = p.job(r.json()["job"])
    assert n.status == "queued" and n.params["particles"] == y.id and n.params["sym"] == "C2"
    assert a.id not in set(int(i) for i in p.jobs()["id"])
    for d in (b, b2):
        cur = p.job(d.id)
        assert cur.status == "queued" and n.id in cur.inputs and a.id not in cur.inputs, cur.inputs
    assert p.job(b.id).params["poses"] == n.id and p.job(b2.id).params["particles"] == y.id
    from celeris import audit
    e = audit.entries(p, action="job.inputs_changed")
    assert len(e) == 1 and "disk full" in str(e[0]), e


def test_the_queue_starting_the_job_meanwhile_leaves_nothing(chain, monkeypatch):
    """The queue took the old job between the checks and the change (_unqueue refuses): the new job is deleted, the
    old one and the job queued on it are as they were, and the edit is refused."""
    from celeris import scheduler
    p, a, b = chain["p"], chain["a"], chain["b"]
    before, b_inputs = _ids(p), list(p.job(b.id).inputs)
    monkeypatch.setattr(scheduler, "_unqueue", lambda *a_, **k: False)
    r = _edit(chain, inputs=dict(particles=chain["y"].id), settings=dict(sym="C2"))
    assert r.status_code == 400 and "started before its inputs could change" in r.text
    assert _ids(p) == before and p.job(a.id).params["sym"] == "C1" and p.job(b.id).inputs == b_inputs


def test_a_refused_lane_does_not_restart_a_stopped_job(chain, monkeypatch):
    """A failed job's settings with a lane it cannot run on: refused before change_settings would run
    it again in place."""
    from celeris import cluster
    p, a = chain["p"], chain["a"]
    p.set_status(p.job(a.id), "failed", dict(error="test"))

    def refuse(*args, **kw):
        raise ValueError("not on that lane")
    monkeypatch.setattr(cluster, "check_queueable", refuse)
    r = _edit(chain, settings=dict(sym="C4"), lane="elsewhere")
    assert r.status_code == 400 and "not on that lane" in r.text
    assert p.job(a.id).status == "failed" and p.job(a.id).params["sym"] == "C1"


@pytest.mark.parametrize("where", ["plan", "unqueue"])
def test_a_failure_before_the_unqueue_leaves_nothing(chain, monkeypatch, where):
    """Any error up to the old job leaving the queue (a repoint plan, the catalog in _unqueue)
    is a refusal in its own words (400, not a 500), the new job deleted, the old one and the job queued on it as they
    were."""
    import sqlite3
    from celeris import scheduler
    p, a, b = chain["p"], chain["a"], chain["b"]
    before, a_params, b_inputs = _ids(p), dict(p.job(a.id).params), list(p.job(b.id).inputs)

    def broken(*args, **kw):
        raise (RuntimeError("plan broke") if where == "plan" else sqlite3.OperationalError("database is locked"))
    monkeypatch.setattr(scheduler, "_repoint_plan" if where == "plan" else "_unqueue", broken)
    r = _edit(chain, inputs=dict(particles=chain["y"].id), settings=dict(sym="C2"))
    assert r.status_code == 400, r.text
    assert ("plan broke" if where == "plan" else "database is locked") in r.text
    assert _ids(p) == before
    cur = p.job(a.id)
    assert cur.status == "queued" and cur.params["sym"] == a_params["sym"] and p.job(b.id).inputs == b_inputs


def test_a_repoint_failure_keeps_the_old_job_cancelled(chain, monkeypatch):
    """The catalog refusing the repoint after the old job left the queue: the change is made
    (200, the new job queued), the old job stays - cancelled, saying why - so the job still queued on it shows why it
    waits; the problem comes back in the answer and in the new job's summary warnings."""
    from celeris import scheduler
    p, a, b = chain["p"], chain["a"], chain["b"]

    def broken(*args, **kw):
        raise RuntimeError("catalog said no")
    monkeypatch.setattr(scheduler, "_repoint_apply", broken)
    r = _edit(chain, inputs=dict(particles=chain["y"].id), settings=dict(sym="C2"))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["problems"] and "catalog said no" in d["problems"][0], d
    n = p.job(d["job"])
    assert n.status == "queued" and n.params["sym"] == "C2"
    assert any("catalog said no" in w for w in p.summary_of(n).get("warnings") or []), p.summary_of(n)
    old = p.job(a.id)
    assert old.status == "cancelled" and "could not be moved" in p.summary_of(old)["error"]
    assert a.id in p.job(b.id).inputs
    assert d["old_kept"] == a.name and old.params["replaced_by"] == n.id
    # the old job kept never runs again (its inputs were replaced): Restart, Run again, Resume refuse it
    assert f"replaced by {n.name}" in scheduler.replace_refusal(p, old)
    for f in (scheduler.restart_in_place, scheduler.queue_rerun, scheduler.resume_job):
        with pytest.raises(ValueError, match=f"replaced by {n.name}"):
            f(p, old)
    r = chain["c"].post("/api/project/rerun", json=dict(job=a.name), headers=chain["h"])
    assert r.status_code == 400 and "replaced by" in r.text, r.text
    assert p.job(a.id).status == "cancelled" and _ids(p).count(a.id) == 1


def test_good_edit_answers_without_problems(chain):
    r = _edit(chain, inputs=dict(particles=chain["y"].id))
    assert r.status_code == 200 and r.json()["problems"] == [] and r.json()["old_kept"] is None


def test_a_picks_extract_follows_the_edit(tmp_path, monkeypatch):
    """A Pick job edited to other micrographs (another pixel size) and a new diameter: the Extract queued on it takes
    the new job and its micrographs, and its automatic particle size (stored resolved, 1.3 x the diameter) and box
    follow the new diameter at the new pixel size."""
    import dataclasses
    from fastapi.testclient import TestClient
    from celeris import pipeline as pl
    from celeris import scheduler, webapp
    from test_scheduler import _movie_project
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(scheduler, "next_job", lambda *a, **k: None)
    p, imp, (m1, m2) = _movie_project(tmp_path)
    pk = queue_job(p, "Pick", dict(micrographs=m1.id), dict(diameter_a=100.0, figures="none"))
    ex = queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=0.0))
    ex0 = p.job(ex.id).params
    assert abs(float(ex0["particle_a"]) - 130.0) < 1e-6, ex0
    c = TestClient(webapp.create(str(tmp_path / "wd"), p.root))
    r = c.post("/api/project/edit", json=dict(job=pk.name, inputs=dict(micrographs=m2.id),
                                              settings=dict(diameter_a=150.0)), headers={"X-Celeris-Project": p.root})
    assert r.status_code == 200 and r.json()["problems"] == [] and r.json()["old_kept"] is None, r.text
    n = p.job(r.json()["job"])
    e = p.job(ex.id)
    assert e.params["picks"] == n.id and e.params["micrographs"] == m2.id and e.inputs == [n.id]
    assert abs(float(e.params["particle_a"]) - 195.0) < 1e-6, e.params
    want = pl.extract_box(p, n, dataclasses.replace(pl.extract_settings(p, e), particle_a=0.0))
    assert e.params["box"] == want["box"] and e.params["box"] != ex0["box"], (e.params, want)


def test_set_params_past_the_function_argument_limit(tmp_path, monkeypatch):
    """Project.set_params with more keys than one json_set call takes on SQLite before 3.48 (127 arguments: a Refine3D
    job's 116 settings are 233; the runner's SQLite refused the edit): nested calls, one transaction - the _when
    check refuses all of them, an allowed write lands every key and keeps the keys it does not name."""
    import sqlite3
    from celeris import catalogdb
    connect = catalogdb.connect

    def capped(*a, **k):                         # (the limit of an older SQLite, on this one)
        c = connect(*a, **k)
        c.setlimit(sqlite3.SQLITE_LIMIT_FUNCTION_ARG, 127)
        return c
    monkeypatch.setattr(catalogdb, "connect", capped)
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Select", dict(kept="yes"), [], "s")         # (running)
    with catalogdb.connect(p.db_path) as c:      # (the cap is in force: one call with 130 pairs is refused)
        with pytest.raises(sqlite3.OperationalError, match="too many arguments"):
            c.execute("SELECT json_set('{}', " + ", ".join(["'$.a', 1"] * 130) + ")")
    kw = {f"k{i}": i for i in range(130)}
    with pytest.raises(ValueError, match="started before"):
        p.set_params(j, _when=("queued",), **kw)
    assert "k0" not in p.job(j.id).params
    p.set_params(j, _when=(j.status,), **kw, nested=dict(a=[1, 2]))
    got = p.job(j.id).params
    assert all(got[f"k{i}"] == i for i in range(130)) and got["nested"] == dict(a=[1, 2]) and got["kept"] == "yes"
    many = {f"m{i}": i for i in range(2500)}     # (more pairs than one statement holds: nesting stays shallow)
    with pytest.raises(ValueError, match="started before"):
        p.set_params(j, _when=("queued",), **many)
    assert "m0" not in p.job(j.id).params and "m2499" not in p.job(j.id).params   # (refused: no statement wrote)
    p.set_params(j, _when=(j.status,), **many)
    got = p.job(j.id).params
    assert all(got[f"m{i}"] == i for i in range(2500)) and got["k129"] == 129 and got["kept"] == "yes"


def test_failed_job_edited_with_new_inputs_runs_again_as_itself(chain):
    """Edit and restart of a failed job with new inputs and settings (one /api/project/edit): with the job queued on
    it at its poses (its particles taken from its inputs when it was made) a new job, the two left as they were; once
    that one is gone the same job - number, a Sharpen queued on it still on it - with the new particles, the settings
    given, queued; its folder renamed with the default label of the new input; no other job made. A refused setting
    leaves it failed, as it was."""
    p, a, b, y = chain["p"], chain["a"], chain["b"], chain["y"]
    p.update_params(p.job(a.id), run_pid=999999999)                # (a process long gone)
    p.set_status(p.job(a.id), "failed", dict(error="test"))
    before = _ids(p)
    r = _edit(chain, inputs=dict(particles=y.id), settings=dict(sym="Q7"))
    assert r.status_code == 400, r.text
    cur = p.job(a.id)
    assert (cur.status, cur.inputs, cur.name) == ("failed", a.inputs, a.name) and _ids(p) == before
    b_was = p.job(b.id)
    r = _edit(chain, inputs=dict(particles=y.id), settings=dict(sym="C2"))      # (b took a's particles: a new job)
    assert r.status_code == 200, r.text
    n = p.job(r.json()["job"])
    assert n.id not in before and (n.status, n.params["particles"], n.params["sym"]) == ("queued", y.id, "C2")
    cur = p.job(a.id)
    assert (cur.status, cur.inputs, cur.name) == ("failed", a.inputs, a.name)
    assert (p.job(b.id).inputs, p.job(b.id).params, p.job(b.id).status) == (b_was.inputs, b_was.params, "queued")
    p.delete_job(n, force=True)
    p.delete_job(p.job(b.id), force=True)
    sh = queue_job(p, "Sharpen", dict(refine=a.id), {})
    before = _ids(p)
    r = _edit(chain, inputs=dict(particles=y.id), settings=dict(sym="C2"))
    assert r.status_code == 200, r.text
    n = p.job(a.id)
    assert r.json()["job"] == n.name and _ids(p) == before
    assert (n.status, n.params["particles"], n.params["sym"]) == ("queued", y.id, "C2") and y.id in n.inputs
    assert n.name != a.name and f"{y.id:03d}" in n.name
    assert a.id in p.job(sh.id).inputs and p.job(sh.id).status == "queued"
