# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One job per class (jobeach.py): Refine3D on several classes of a 3D classification makes one Refine3D per class,
each as the same job made alone from that class; all checked first, all made before any is queued, all or none (a job
that cannot be taken back is named, never hidden). CPU only, nothing runs (the synthetic project of
tests/fidelity_project.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import fidelity_project as fp                      # noqa: E402

from celeris import jobeach, jobs, scheduler       # noqa: E402


@pytest.fixture()
def P(tmp_path):
    return fp.build(tmp_path / "prj")


def _client(P, tmp_path):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    return TestClient(create(str(tmp_path / "web"), project_dir=P["prj"].root), follow_redirects=False)


def _post(c, P, path, body):
    return c.post(path, json=body, headers={"X-Celeris-Project": P["prj"].root})


def test_one_refinement_per_class_as_if_made_alone(P):
    prj, c3 = P["prj"], P["c3"]
    n0 = len(prj.jobs())
    made = jobeach.queue_each(prj, "Refine3D", {"particles": [f"{c3.id}:1", f"{c3.id}:3", f"{c3.id}:4"]}, {}, "rc")
    assert len(made) == 3 and len(prj.jobs()) == n0 + 3              # no ParticleSets join
    for j, k in zip(made, (1, 3, 4)):
        j = prj.job(j.id)
        alone = jobs.check_job(prj, "Refine3D", {"particles": f"{c3.id}:{k}"})
        assert j.type == "Refine3D" and j.status == "queued" and j.label == f"rc_c{c3.id:03d}_k{k}"
        assert j.params["classes"] == [k] and j.params["poses"] == c3.id and j.params["particles"] == P["sel"].id
        assert alone["ok"] and list(alone["settings"]["classes"]) == [k]          # (check_job: a tuple)


def test_a_refused_class_makes_none(P):
    prj, c3 = P["prj"], P["c3"]
    n0 = len(prj.jobs())
    with pytest.raises(ValueError, match="no job was made"):
        jobeach.queue_each(prj, "Refine3D", {"particles": [f"{c3.id}:1", f"{c3.id}:9"]})
    assert len(prj.jobs()) == n0


def test_each_needs_several_references_for_one_particles_input(P):
    prj, c3 = P["prj"], P["c3"]
    with pytest.raises(ValueError, match="two or more"):
        jobeach.plan(prj, "Refine3D", {"particles": f"{c3.id}:1"})
    p = jobeach.plan(prj, "Refine3D", {"particles": f"{c3.id}:1, {c3.id}:2"}, label="")
    assert [x["label"] for x in p] == [f"c{c3.id:03d}_k1", f"c{c3.id:03d}_k2"] and all(x["ok"] for x in p)


def test_labels_name_the_source_job(P):
    """Class 1 of two classifications: two labels (not both class1); a whole job: of<NNN>."""
    prj, c3, het = P["prj"], P["c3"], P["het"]
    a, b = jobeach._label(prj, "", f"{c3.id}:1"), jobeach._label(prj, "", f"{het.id}:1")
    assert a == f"c{c3.id:03d}_k1" and b == f"c{het.id:03d}_k1" and a != b
    assert jobeach._label(prj, "x", str(P["sel"].id)) == f"x_of{P['sel'].id:03d}"


def test_all_made_before_any_is_queued_and_a_failure_in_the_third_of_four_leaves_none(P, monkeypatch):
    """No job of the set is queued while the others are still being made (a dashboard in another process would start
    it): the third of four failing leaves no job, queued or not."""
    prj, c3 = P["prj"], P["c3"]
    n0 = len(prj.jobs())
    real, calls, seen, top = jobs.new_job, [], [], int(prj.jobs()["id"].max())

    def flaky(project, job_type, *a, **k):
        calls.append(job_type)
        seen.extend(r.status for r in prj.jobs().itertuples() if int(r.id) > top)     # the set's jobs made so far
        if len(calls) == 3:
            raise ValueError("the catalog refused the write")
        return real(project, job_type, *a, **k)

    monkeypatch.setattr(jobs, "new_job", flaky)
    with pytest.raises(ValueError, match="no job was made"):
        jobeach.queue_each(prj, "Refine3D", {"particles": [f"{c3.id}:{k}" for k in (1, 2, 3, 4)]})
    assert len(calls) == 3 and "queued" not in seen
    assert len(prj.jobs()) == n0                                     # the two made: in the Trash


def test_a_job_whose_params_could_not_be_written_is_taken_back(P, monkeypatch):
    """new_job made it, then writing its params failed: it is taken back with the others (it was left before)."""
    prj, c3 = P["prj"], P["c3"]
    n0 = len(prj.jobs())
    real, n = prj.update_params, []

    def flaky(job, **kw):
        if "request_id" in kw:
            n.append(job.id)
            if len(n) == 2:
                raise ValueError("the catalog refused the write")
        return real(job, **kw)

    monkeypatch.setattr(prj, "update_params", flaky)
    with pytest.raises(ValueError, match="no job was made"):
        jobeach.queue_each(prj, "Refine3D", {"particles": [f"{c3.id}:1", f"{c3.id}:2", f"{c3.id}:3"]},
                           params={"request_id": "r1"})
    assert len(n) == 2 and len(prj.jobs()) == n0


def test_a_failure_while_queueing_names_a_job_a_queue_started(P, monkeypatch):
    """Queueing the third of four fails after a queue (another process) started the first: that job cannot be taken
    back - the error names it instead of "no job was made"; the others are in the Trash."""
    prj, c3 = P["prj"], P["c3"]
    n0 = len(prj.jobs())
    real, calls = getattr(scheduler, "queue_made", None), []

    def flaky(project, j):
        calls.append(j.id)
        if len(calls) == 3:
            project.set_status(project.job(calls[0]), "running")       # as a queue starting it
            raise ValueError("the catalog refused the write")
        return real(project, j)

    monkeypatch.setattr(scheduler, "queue_made", flaky, raising=False)
    with pytest.raises(ValueError) as e:
        jobeach.queue_each(prj, "Refine3D", {"particles": [f"{c3.id}:{k}" for k in (1, 2, 3, 4)]})
    first = prj.job(calls[0])
    assert "could not be taken back" in str(e.value) and first.name in str(e.value)
    assert "no job was made" not in str(e.value)
    assert first.status == "running" and len(prj.jobs()) == n0 + 1      # only the started one is left


def test_dashboard_each(P, tmp_path):
    prj, c3 = P["prj"], P["c3"]
    n0 = len(prj.jobs("Refine3D"))
    c = _client(P, tmp_path)
    r = _post(c, P, "/api/project/new", dict(type="Refine3D", inputs={"particles": [f"{c3.id}:2", f"{c3.id}:3"]},
                                             settings={}, label="", each=True))
    assert r.status_code == 200, r.text
    assert len(r.json()["jobs"]) == 2 and len(prj.jobs("Refine3D")) == n0 + 2


def test_dashboard_each_false_string_is_false(P, tmp_path):
    """each "false" (a form or client sending strings) makes the plain job (not read as true)."""
    prj, c3 = P["prj"], P["c3"]
    r = _post(_client(P, tmp_path), P, "/api/project/new",
              dict(type="Refine3D", inputs={"particles": f"{c3.id}:2"}, settings={}, label="", each="false"))
    assert r.status_code == 200, r.text
    assert "jobs" not in r.json() and prj.job(r.json()["job"]).params["classes"] == [2]


def test_request_retried_after_a_restart_answers_every_job(P, tmp_path):
    """A request_id seen again by a new dashboard process (nothing remembered): every job it made, as jobs."""
    prj, c3 = P["prj"], P["c3"]
    body = dict(type="Refine3D", inputs={"particles": [f"{c3.id}:1", f"{c3.id}:2"]}, settings={}, label="", each=True,
                request_id="each-rid-1")
    n0 = len(prj.jobs("Refine3D"))
    first = _post(_client(P, tmp_path / "a"), P, "/api/project/new", body).json()
    again = _post(_client(P, tmp_path / "b"), P, "/api/project/new", body).json()
    assert again["again"] and again["jobs"] == first["jobs"] and again["job"] == first["jobs"][0]
    assert len(prj.jobs("Refine3D")) == n0 + 2                       # nothing made the second time


def test_resolve_each_checks_every_job_and_plans_no_join(P, tmp_path):
    """The form's line with One job per class on: every job checked alone, the refused one named, no join (a join
    planned and described would block the form when refused)."""
    c3 = P["c3"]
    c = _client(P, tmp_path)
    ok = _post(c, P, "/api/project/resolve", dict(type="Refine3D", inputs={"particles": [f"{c3.id}:1", f"{c3.id}:2"]},
                                                  each=True)).json()
    assert "__join" not in ok and ok["__each"]["particles"]["ok"]
    assert [x["label"] for x in ok["__each"]["particles"]["jobs"]] == [f"c{c3.id:03d}_k1", f"c{c3.id:03d}_k2"]
    bad = _post(c, P, "/api/project/resolve", dict(type="Refine3D", inputs={"particles": [f"{c3.id}:1", f"{c3.id}:9"]},
                                                   each=True)).json()
    assert not bad["__each"]["particles"]["ok"] and f"{c3.id}:9" in bad["particles"]
    one = jobeach.resolve(P["prj"], "Refine3D", {"particles": f"{c3.id}:1"})
    assert not one["__each"]["particles"]["ok"] and "two or more" in one["particles"]


def test_gallery_button_only_where_refine3d_takes_the_classes(P):
    """The 3D gallery's Refine each class... is asked of jobinputs.input_refusal."""
    from celeris import gallery
    assert gallery._refine_takes(P["prj"], P["c3"]) is True
    assert gallery._refine_takes(P["prj"], P["mask"]) is False


def test_api_run_each_takes_the_run_options(P):
    """run_each takes run's GPU options (jobs_per_gpu is not an unknown setting)."""
    import celeris as cel
    prj, c3 = P["prj"], P["c3"]
    p = cel.open(prj.root)
    rs = p.run_each("Refine3D", particles=[f"{c3.id}:1", f"{c3.id}:2"], gpus=[0], jobs_per_gpu=2, gpu_busy_ok=True,
                    label="g")
    assert len(rs) == 2
    for r in rs:
        j = prj.job(r.id if hasattr(r, "id") else r.job.id)
        assert j.params["jobs_per_gpu"] == 2 and j.params["gpu_busy_ok"] is True and str(j.params["gpus"]) == "0"
        assert j.status == "queued" and j.label.startswith("g_c")
