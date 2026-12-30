# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A setting that names another job (a refinement's mask, a picker's templates, a network) set to another job in
Change settings or inputs… is a change of the job's inputs (scheduler.edit_job, change_settings).

The form of a stopped Refine3D after a 3D classification offered a MaskCreate job as its mask, said the job would run
again under its number, and Save answered "mask names another job: make a new job for that": the mask of a
refinement is a setting, not an input, and change_settings refused every such setting pointed at another job.

    CELERIS_DEVICE=cpu pytest -q tests/test_edit_job_references.py
"""
import os

import pytest

from celeris import jobs, scheduler


@pytest.fixture
def P(tmp_path, monkeypatch):
    from fidelity_project import build
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(scheduler, "next_job", lambda *a, **k: None)     # (nothing starts here)
    return build(tmp_path / "p")


def _refine(P, status="failed", **settings):
    """A Refine3D on the Select of a 3D class (its poses: the classification's), run once and stopped."""
    prj = P["prj"]
    r = jobs.new_job(prj, "Refine3D", {"particles": P["sel3"].id}, settings)
    if status == "queued":
        prj.set_status(r, "queued")
        return prj.job(r.id)
    prj.update_params(r, run_pid=999999999)                     # (a process long gone)
    with open(os.path.join(r.path, "half1_unfil.mrc"), "w", encoding="utf-8") as f:
        f.write("x")
    prj.set_status(r, status, dict(error="stopped"))
    return prj.job(r.id)


def _trash(prj, r):
    return os.path.join(prj.root, "Trash", f"{r.name}_run1")


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_stopped_refinement_takes_a_mask_job_under_its_number(P, status):
    """The reported case: the job runs again as itself with the mask, which is now one of its inputs (the queue runs
    it after the mask exists); another setting in the same edit is taken too; a job queued on it stays on it."""
    prj, mk = P["prj"], P["mask"]
    r = _refine(P, status)
    assert r.params["poses"] == P["c3"].id and r.params["mask"] == "auto" and mk.id not in r.inputs
    after = prj.new_job("Sharpen", dict(refine=r.id), [r], "after")
    prj.set_status(after, "queued")
    notes = []
    j = scheduler.edit_job(prj, r.id, settings={"mask": str(mk.id), "sym": "C2"}, notes=notes)
    assert (j.id, j.status, j.name) == (r.id, "queued", r.name.replace("C1", "C2")) and not notes    # (default label)
    assert j.params["mask"] == str(mk.id) and j.params["sym"] == "C2" and mk.id in j.inputs
    assert (j.params["particles"], j.params["poses"]) == (r.params["particles"], r.params["poses"])
    assert os.path.exists(os.path.join(_trash(prj, r), "job", "half1_unfil.mrc"))
    assert prj.job(after.id).inputs == [r.id] and prj.jobs()["id"].max() == after.id


def test_the_form_route_and_the_inputs_it_sends_unchanged(P):
    """/api/project/edit with the settings only, and with the inputs as they are beside them: the same edit."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, mk = P["prj"], P["mask"]
    c = TestClient(webapp.create(os.path.join(prj.root, "..", "wd"), prj.root))
    h = {"X-Celeris-Project": prj.root}
    for inputs in (None, {"particles": P["sel3"].id, "poses": P["c3"].id}):
        r = _refine(P)
        body = dict(job=r.name, settings={"mask": str(mk.id)}, **({"inputs": inputs} if inputs else {}))
        a = c.post("/api/project/edit", json=body, headers=h)
        assert a.status_code == 200, a.text
        assert a.json()["job"] == r.name and a.json()["status"] == "queued" and not a.json().get("note")
        assert prj.job(r.id).params["mask"] == str(mk.id) and mk.id in prj.job(r.id).inputs


def test_queued_job_is_made_again_and_the_jobs_on_it_follow(P):
    prj, mk = P["prj"], P["mask"]
    r = _refine(P, "queued")
    after = scheduler.queue_job(prj, "Sharpen", dict(refine=r.id), {})
    n = scheduler.edit_job(prj, r.id, settings={"mask": str(mk.id)})
    assert n.id > after.id and n.status == "queued" and n.params["mask"] == str(mk.id) and mk.id in n.inputs
    assert n.label == r.label and n.params["particles"] == r.params["particles"]
    assert prj.job(after.id).inputs == [n.id] and prj.job(after.id).params["refine"] == n.id
    assert prj.job(r.id).status == "deleted" and os.path.isdir(os.path.join(prj.root, "Trash", r.name))
    from celeris import audit
    e = [x["details"] for x in audit.entries(prj, action="job.inputs_changed") if x["details"].get("replaces")][-1]
    assert e["settings"] == {"mask": ["auto", str(mk.id)]} and e["replaces"] == r.name
    mine = jobs.new_job(prj, "Refine3D", {"particles": P["sel3"].id}, {}, label="mine")     # (a label of the user's)
    prj.set_status(mine, "queued")
    assert scheduler.edit_job(prj, mine.id, settings={"mask": str(mk.id)}).label == "mine"


def test_stopped_job_another_job_used_runs_as_a_new_job(P):
    """What the form's note says: a job used what it made - the mask goes to a new job, the old one stays."""
    prj, mk = P["prj"], P["mask"]
    r = _refine(P)
    used = prj.new_job("Sharpen", dict(refine=r.id), [r], "used")
    prj.set_status(used, "finished", {})
    notes = []
    n = scheduler.edit_job(prj, r.id, settings={"mask": str(mk.id)}, notes=notes)
    assert n.id > used.id and n.status == "queued" and n.params["mask"] == str(mk.id) and mk.id in n.inputs
    old = prj.job(r.id)
    assert (old.status, old.params["mask"], old.inputs) == ("failed", "auto", r.inputs) and not os.path.exists(_trash(prj, r))
    assert notes and "a new job" in notes[0] and "used what" in notes[0]


def test_mask_moved_from_one_job_to_another_and_cleared(P):
    """From one mask job to another: made again with it, the old one no longer an input. Cleared (a mode word): the
    settings' own change, under its number also when queued."""
    import torch
    from celeris import abinitio as ab
    prj, mk = P["prj"], P["mask"]
    m2 = prj.new_job("MaskCreate", dict(map=P["r3"].id), [P["r3"]], "m2")
    ab._save_mrc(m2.out("mask.mrc"), torch.ones(24, 24, 24), 2.0)
    prj.set_status(m2, "finished", {})
    r = _refine(P, mask=str(mk.id))
    assert mk.id in r.inputs
    j = scheduler.edit_job(prj, r.id, settings={"mask": str(m2.id)})
    assert j.id == r.id and j.params["mask"] == str(m2.id) and m2.id in j.inputs and mk.id not in j.inputs
    q = _refine(P, "queued", mask=str(mk.id))
    k = scheduler.edit_job(prj, q.id, settings={"mask": "auto"})
    assert (k.id, k.status, k.params["mask"]) == (q.id, "queued", "auto") and mk.id not in k.inputs
    prj.set_status(j, "failed", dict(error="again"))
    k = scheduler.edit_job(prj, j.id, settings={"mask": "none"})
    assert (k.id, k.status, k.params["mask"]) == (j.id, "queued", "none") and m2.id not in k.inputs


@pytest.mark.parametrize("status", ["failed", "queued"])
def test_a_job_that_holds_no_mask_is_refused_and_nothing_changes(P, status):
    prj = P["prj"]
    r = _refine(P, status)
    top = prj.jobs()["id"].max()
    for bad, why in ((str(P["ex"].id), "holds no mask"), ("999", "no job")):
        with pytest.raises(ValueError, match=why):
            scheduler.edit_job(prj, r.id, settings={"mask": bad, "sym": "C2"})
        back = prj.job(r.id)
        assert (back.status, back.params, back.inputs, back.name) == (status, r.params, r.inputs, r.name)
        assert prj.jobs()["id"].max() == top and not os.path.exists(_trash(prj, r))


def test_change_settings_goes_the_same_way(P):
    """scheduler.change_settings (the settings route, the API): the change is made, and the job returned is the one
    that runs - never "make a new job for that"."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, mk = P["prj"], P["mask"]
    r = _refine(P)
    j = scheduler.change_settings(prj, r.id, {"mask": str(mk.id)})
    assert (j.id, j.status, j.params["mask"]) == (r.id, "queued", str(mk.id)) and mk.id in j.inputs
    q = _refine(P, "queued")
    c = TestClient(webapp.create(os.path.join(prj.root, "..", "wd"), prj.root))
    a = c.post("/api/project/settings", json=dict(job=q.name, settings={"mask": str(mk.id)}),
               headers={"X-Celeris-Project": prj.root})
    assert a.status_code == 200, a.text
    n = prj.job(a.json()["job"])
    assert n.id > q.id and n.params["mask"] == str(mk.id) and prj.job(q.id).status == "deleted"
    with pytest.raises(ValueError, match="holds no mask"):
        scheduler.change_settings(prj, n.id, {"mask": str(P["ex"].id)})


def test_a_job_that_started_and_a_live_job_say_what_to_do(P):
    prj, mk = P["prj"], P["mask"]
    r = _refine(P, "queued")
    prj.set_status(r, "running")
    with pytest.raises(ValueError, match="is running: only the settings of a queued or waiting job"):
        scheduler.edit_job(prj, r.id, settings={"mask": str(mk.id)})
    lv = _refine(P, "queued")
    prj.update_params(lv, live=True)
    with pytest.raises(ValueError, match="Live session's job: mask set to another job changes its inputs"):
        scheduler.edit_job(prj, lv.id, settings={"mask": str(mk.id)})
    assert prj.job(lv.id).params["mask"] == "auto"


def test_a_mask_kept_by_the_edit_is_shared_not_derived(P):
    """A job after the stopped one that uses the same mask job: the mask is kept by an edit of another input, so the
    job after it took nothing from the inputs that change and the stopped one runs again as itself."""
    prj, mk = P["prj"], P["mask"]
    r = _refine(P, mask=str(mk.id))
    a = prj.new_job("Sharpen", dict(refine=r.id, mask=str(mk.id)), [r, mk], "shared")
    prj.set_status(a, "queued")
    j = scheduler.edit_job(prj, r.id, inputs={"reference": P["sh"].id})
    assert j.id == r.id and j.status == "queued" and j.params["reference"] == P["sh"].id


def test_settings_of_a_stopped_job_another_job_used_go_to_a_new_job(P):
    """The form's note for a stopped job ("if a job used what it made ... it runs as a new job instead"): so also with
    new settings only - it was refused "its settings change in a new job"."""
    prj = P["prj"]
    r = _refine(P)
    used = prj.new_job("Sharpen", dict(refine=r.id), [r], "used")
    prj.set_status(used, "finished", {})
    notes = []
    n = scheduler.edit_job(prj, r.id, settings={"sym": "C2"}, notes=notes)
    assert n.id > used.id and n.status == "queued" and n.params["sym"] == "C2" and n.inputs == r.inputs
    old = prj.job(r.id)
    assert (old.status, old.params["sym"], old.name) == ("failed", "C1", r.name) and not os.path.exists(_trash(prj, r))
    assert notes and "used what" in notes[0]
    with pytest.raises(ValueError, match="sym"):                   # (a refused value: nothing made)
        scheduler.edit_job(prj, r.id, settings={"sym": "Q7"})
    assert prj.jobs()["id"].max() == n.id


def test_a_mask_job_made_on_the_job_itself_is_refused(P):
    """Each would wait for the other: a MaskCreate queued on a queued refinement as that refinement's mask (the cycle
    check covers the mask setting, not only the inputs)."""
    prj = P["prj"]
    r = _refine(P, "queued")
    mk = scheduler.queue_job(prj, "MaskCreate", dict(map=r.id), {})
    top = prj.jobs()["id"].max()
    with pytest.raises(ValueError, match=f"{mk.name} is queued on {r.name}"):
        scheduler.edit_job(prj, r.id, settings={"mask": str(mk.id)})
    assert prj.job(r.id).status == "queued" and prj.job(r.id).params["mask"] == "auto"
    assert prj.jobs()["id"].max() == top and prj.job(mk.id).inputs == [r.id]


def test_a_mask_made_from_the_jobs_earlier_output_says_so(P):
    """A stopped refinement whose mask is set to a MaskCreate made from its own earlier output: not "queued on" (that
    job is not queued) but what it is - made from this job's output, so it cannot become its input in place; once the
    MaskCreate finished it used that output and the edit makes a new job that reads it."""
    prj = P["prj"]
    r = _refine(P, "failed")
    mk = prj.new_job("MaskCreate", dict(map=r.id), [r], "from_r")
    prj.set_status(mk, "failed", dict(error="stopped"))
    top = prj.jobs()["id"].max()
    with pytest.raises(ValueError, match=f"{mk.name} was made from {r.name}'s earlier output"):
        scheduler.edit_job(prj, r.id, settings={"mask": str(mk.id)})
    assert prj.job(r.id).status == "failed" and prj.jobs()["id"].max() == top
    prj.set_status(prj.job(mk.id), "finished", {})
    n = scheduler.edit_job(prj, r.id, settings={"mask": str(mk.id)})
    assert n.id != r.id and n.params["mask"] == str(mk.id) and mk.id in n.inputs
    assert prj.job(r.id).status == "failed"


def test_a_queued_job_another_job_used_is_not_made_again(P):
    """A job queued again whose last run a finished job used: made again under a new number it would go to the Trash
    under that job - refused, nothing changes."""
    prj, mk = P["prj"], P["mask"]
    r = _refine(P, "queued")
    used = prj.new_job("Sharpen", dict(refine=r.id), [r], "used")
    prj.set_status(used, "finished", {})
    top = prj.jobs()["id"].max()
    for kw in (dict(settings={"mask": str(mk.id)}), dict(inputs={"reference": P["sh"].id})):
        with pytest.raises(ValueError, match="used what"):
            scheduler.edit_job(prj, r.id, **kw)
        assert prj.job(r.id).status == "queued" and prj.jobs()["id"].max() == top
    assert scheduler.edit_job(prj, r.id, settings={"sym": "C2"}).id == r.id      # (its settings: in place)


def test_a_mask_from_a_job_that_is_not_a_mask_create_is_an_input(P):
    """jobs_refine3d.mask_jobs: any job the mask names (the check says it holds one) is an input, so the queue runs the
    job after it, not only a MaskCreate job."""
    from celeris.jobs_refine3d import mask_jobs
    prj = P["prj"]
    q = _refine(P, "queued")
    assert mask_jobs(prj, str(q.id)) == [prj.job(q.id)] and mask_jobs(prj, "auto") == []
    assert mask_jobs(prj, "/data/m.mrc") == [] and mask_jobs(prj, str(P["mask"].id)) == [prj.job(P["mask"].id)]


def test_a_mask_in_the_trash_is_refused(P):
    prj, mk = P["prj"], P["mask"]
    r = _refine(P)
    prj.delete_job(prj.job(mk.id), force=True)
    with pytest.raises(ValueError, match="in the Trash"):
        scheduler.edit_job(prj, r.id, settings={"mask": str(mk.id)})
    assert prj.job(r.id).status == "failed" and not os.path.exists(_trash(prj, r))


def test_a_path_with_a_number_in_it_names_no_job(P):
    """'/data/run 12 mask.mrc' is a file: a settings change under the job's number, not a remake on job 12."""
    prj = P["prj"]
    q = _refine(P, "queued")
    assert scheduler._named_jobs(prj, f"/data/run {P['mask'].id} mask.mrc") == set()
    assert scheduler._named_jobs(prj, f"{P['mask'].id}, /data/b {P['r3'].id}.mrc") == {P["mask"].id}
    path = f"/data/run {P['mask'].id} mask.mrc"
    assert scheduler._moved_references(prj, q, {"mask": path}) == {}


def test_make_refusals_of_the_settings_come_before_the_run_is_cleared(P, monkeypatch):
    """A helical rise with a mask job: refused by check_refine3d before the last run goes to the Trash (it was refused
    by make after, then put back)."""
    prj, mk = P["prj"], P["mask"]
    r = _refine(P)
    monkeypatch.setattr(type(prj), "clear_run", lambda *a, **k: pytest.fail("the last run was cleared first"))
    with pytest.raises(ValueError, match="helical"):
        scheduler.edit_job(prj, r.id, settings={"mask": str(mk.id), "helical_rise_a": 4.7, "helical_twist_deg": -3.0})
    assert prj.job(r.id).status == "failed" and not os.path.exists(_trash(prj, r))


def test_settings_route_refuses_a_bad_lane_before_the_mask_change(P):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, mk = P["prj"], P["mask"]
    q = _refine(P, "queued")
    top = prj.jobs()["id"].max()
    c = TestClient(webapp.create(os.path.join(prj.root, "..", "wd"), prj.root))
    a = c.post("/api/project/settings", json=dict(job=q.name, settings={"mask": str(mk.id)}, lane="no-such-lane"),
               headers={"X-Celeris-Project": prj.root})
    assert a.status_code == 400, a.text
    assert prj.job(q.id).status == "queued" and prj.job(q.id).params["mask"] == "auto" and prj.jobs()["id"].max() == top


def test_change_settings_of_a_used_stopped_job_makes_a_new_job_as_edit_job(P):
    """The same request through change_settings and edit_job: a new job, the old one kept (change_settings
    does not refuse it)."""
    prj = P["prj"]
    r = _refine(P)
    used = prj.new_job("Sharpen", dict(refine=r.id), [r], "used")
    prj.set_status(used, "finished", {})
    n = scheduler.change_settings(prj, r.id, {"sym": "C2"})
    assert n.id > used.id and n.params["sym"] == "C2" and prj.job(r.id).params["sym"] == "C1"


def test_new_inputs_and_a_mask_in_one_edit_audit_both(P):
    from celeris import audit
    prj, mk = P["prj"], P["mask"]
    r = _refine(P, "queued")
    n = scheduler.edit_job(prj, r.id, inputs={"reference": P["sh"].id}, settings={"mask": str(mk.id)})
    assert n.params["mask"] == str(mk.id) and mk.id in n.inputs
    e = [x["details"] for x in audit.entries(prj, action="job.inputs_changed") if x["details"].get("replaces")][-1]
    assert e["settings"] == {"mask": ["auto", str(mk.id)]}
    f = _refine(P)
    scheduler.edit_job(prj, f.id, settings={"mask": str(mk.id)})
    e = audit.entries(prj, action="job.settings_changed")[-1]["details"]
    assert e["changed"] == {"mask": ["auto", str(mk.id)]} and e["restarted"]


def test_an_input_kept_as_a_setting_given_among_the_settings_is_an_input(P):
    """HeteroRefine's references (an input stored as the setting of its name) sent as a setting: the job is made again
    with them as its inputs, not written in place with its inputs as they were."""
    prj = P["prj"]
    h = jobs.new_job(prj, "HeteroRefine", {"particles": P["sel"].id, "poses": P["r3"].id,
                                            "references": f"{P['het'].id}:1,{P['het'].id}:2"}, {})   # (two different
    # maps: one map given twice is refused, jobs_hetero.repeated_maps)
    prj.set_status(h, "queued")
    n = scheduler.change_settings(prj, h.id, {"references": [str(P["sh"].id), str(P["r3"].id)]})
    assert n.id != h.id and P["sh"].id in n.inputs


def test_live_node_refuses_a_job_number_that_is_not_there(P):
    from celeris import livebranch, livesession as L
    prj = P["prj"]
    bid = "n1"
    with L._locked(prj):
        d = L.load(prj)
        d.setdefault("branches", {})[bid] = dict(id=bid, type="Refine3D", settings={"mask": "auto"}, inputs={}, trigger={})
        L.save(prj, d)
    with pytest.raises(ValueError, match="there is no job 999"):
        livebranch.set_settings(prj, bid, {"mask": "999"})
    assert L.load(prj)["branches"][bid]["settings"]["mask"] == "auto"
    b = livebranch.set_settings(prj, bid, {"mask": str(P["mask"].id)})
    assert b["settings"]["mask"] == str(P["mask"].id)
