# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What a job form shows is what runs: a job is made with the inputs and settings it was given, a class setting that
names nothing in the chosen input is dropped (stored empty, so the job's settings show what runs), and anything that
would fail at run time or run on something other than was asked is refused when the job is made, with what to choose
instead (jobinputs.apply / check_made, jobs.new_job). CPU only: a synthetic project of catalog entries
(tests/fidelity_project.py), nothing runs."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import fidelity_project as fp                      # noqa: E402

from celeris import jobs, scheduler                # noqa: E402


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    return fp.build(tmp_path_factory.mktemp("fid") / "prj")


def made(P, typ, ins, st=None):
    j = jobs.new_job(P["prj"], typ, ins, st or {})
    P["prj"].set_status(j, "cancelled")             # never queued: the next case starts from the same project
    return j.params


def refused(P, typ, ins, st=None, *words):
    with pytest.raises(ValueError) as e:
        jobs.new_job(P["prj"], typ, ins, st or {})
    msg = str(e.value)
    for w in words:
        assert w in msg, msg
    return msg


# ----------------------------------------------------------------------------------- classes of particles / poses
def test_class_card_gives_class_and_its_poses(P):
    p = made(P, "Refine3D", {"particles": f"{P['c3'].id}:2"})
    assert p["classes"] == [2] and p["poses"] == P["c3"].id and p["particles"] == P["sel"].id


def test_class_out_of_range_refused(P):
    refused(P, "Refine3D", {"particles": f"{P['c3'].id}:5"}, None, "class 5", "classes 1 - 4")
    refused(P, "Refine3D", {"particles": P["c3"].id}, {"classes": "7"}, "class 7", "classes 1 - 4")
    refused(P, "Refine3D", {"particles": P["c3"].id}, {"classes": [0]}, "class 0")


def test_listed_classes_of_whole_job_kept(P):
    assert made(P, "Refine3D", {"particles": P["c3"].id}, {"classes": "2,3"})["classes"] == [2, 3]


def test_classes_on_poses_without_classes_dropped(P):
    assert made(P, "Refine3D", {"particles": P["r3"].id}, {"classes": [2]})["classes"] == []
    assert made(P, "Modes3D", {"particles": P["r3"].id}, {"classes": [2]})["classes"] == []


def test_class_card_and_contradicting_classes_refused(P):
    refused(P, "Refine3D", {"particles": f"{P['c3'].id}:2"}, {"classes": [3]}, "class 2", "says 3")


def test_class_card_with_other_classified_poses_refused(P):
    refused(P, "Refine3D", {"particles": f"{P['c3'].id}:2", "poses": P["het"].id}, None, "classes of its own")


def test_class_card_without_poses_refused(P):
    refused(P, "Refine3D", {"particles": f"{P['c3'].id}:2", "poses": "none"}, None, 'poses "none"', "Select")


def test_class_card_on_input_taking_whole_jobs_refused(P):
    refused(P, "ClassAverages", {"class2d": P["c2"].id, "particles": f"{P['c3'].id}:1"}, None, "Select job")
    refused(P, "VolumeTools", {"map": P["r3"].id, "reference": f"{P['c3'].id}:1"}, {"operation": "align"},
            "whole job")


# --------------------------------------------------------------------------------- one class of a map input
def test_cls_of_single_map_dropped(P):
    assert made(P, "Sharpen", {"refine": P["r3"].id}, {"cls": 2})["cls"] == 0


def test_cls_range(P):
    refused(P, "Sharpen", {"refine": P["het"].id}, {"cls": 4}, "class 4", "classes 1 - 3")
    assert made(P, "Sharpen", {"refine": f"{P['het'].id}:2"})["cls"] == 2


def test_reference_class(P):
    ins = {"particles": P["r3"].id}
    assert made(P, "Refine3D", dict(ins, reference=P["im"].id), {"reference_class": 2})["reference_class"] == 0
    refused(P, "Refine3D", dict(ins, reference=P["im2"].id), {"reference_class": 3}, "class 3", "classes 1 - 2")
    p = made(P, "Refine3D", dict(ins, reference=f"{P['im2'].id}:2"))
    assert p["reference"] == P["im2"].id and p["reference_class"] == 2


def test_hetero_references(P):
    h = P["het"].id
    refused(P, "HeteroRefine", {"particles": P["r3"].id, "references": [h]}, None, "class maps", f"{h}:1")
    refused(P, "HeteroRefine", {"particles": P["r3"].id, "references": [f"{h}:1", f"{h}:4"]}, None, "class 4")
    assert made(P, "HeteroRefine", {"particles": P["r3"].id, "references": [f"{h}:1", f"{h}:2"]})["references"] \
        == [f"{h}:1", f"{h}:2"]


# --------------------------------------------------------------------------------------------- 2D classes
def test_2d_classes(P):
    refused(P, "ClassAverages", {"class2d": P["c2"].id}, {"classes": [9]}, "class 9", "classes 1 - 5")
    refused(P, "InitialModel", {"class2d": P["c2"].id}, {"classes": [6]}, "class 6")
    refused(P, "InitialModel", {"class2d": P["sel"].id}, {"classes": [1, 2]}, "selection of classes 1, 2, 3, 4")
    assert made(P, "InitialModel", {"class2d": P["sel"].id}, {"classes": [1, 2, 3, 4]})["classes"] == []


def test_class2d_on_alignment_of_some_classes_refused(P):
    q = jobs.new_job(P["prj"], "Refine3D", {"particles": f"{P['c3'].id}:2"})
    try:
        refused(P, "Class2D", {"particles": q.id}, None, "only class 2", "Select job")
    finally:
        P["prj"].set_status(q, "cancelled")
    assert made(P, "Class2D", {"particles": P["ex"].id})["particles"] == P["ex"].id


# ---------------------------------------------------------------------------- settings naming jobs / files
def test_pick_templates(P):
    mc, st = P["mc"].id, {"diameter_a": 40}
    refused(P, "Pick", {"micrographs": mc}, dict(st, templates=str(P["ex"].id)), "templates must be")
    refused(P, "Pick", {"micrographs": mc}, dict(st, templates=str(P["c2"].id), template_classes=[6]), "class 6")
    refused(P, "Pick", {"micrographs": mc}, dict(st, templates=str(P["sel"].id), template_classes=[5]),
            "kept classes 1, 2, 3, 4")
    assert made(P, "Pick", {"micrographs": mc}, dict(st, templates=str(P["r3"].id), template_classes=[2])
                )["template_classes"] == []
    assert made(P, "Pick", {"micrographs": mc}, dict(st, template_classes=[2]))["template_classes"] == []
    assert made(P, "ManualPick", {"micrographs": mc}, dict(st, templates=4))["templates"] == 4   # a count there


def test_pick_templates_from_projections(P):
    """A Generate projections job as Pick's templates: template_classes are its projection numbers, 1..n."""
    mc, st = P["mc"].id, {"diameter_a": 40, "templates": str(P["pj"].id)}
    assert made(P, "Pick", {"micrographs": mc}, dict(st, template_classes=[2, 5]))["template_classes"] == [2, 5]
    refused(P, "Pick", {"micrographs": mc}, dict(st, template_classes=[7]), "projection 7", "projections 1 - 6")
    refused(P, "Pick", {"micrographs": mc}, dict(st, template_classes=[0]), "projection 0")


def test_projections_inputs(P):
    assert made(P, "Projections", {"map": f"{P['het'].id}:2"}, {"mode": "views"})["cls"] == 2
    refused(P, "Projections", {"map": P["r3"].id}, {"mask_mode": "inside"}, "choose a mask")
    refused(P, "Projections", {"map": P["r3"].id, "mask": P["ex"].id}, {"mask_mode": "inside"})
    refused(P, "Projections", {"map": P["ex"].id}, None)


def test_mask_setting_must_hold_a_mask(P):
    refused(P, "Refine3D", {"particles": P["r3"].id}, {"mask": str(P["ex"].id)}, "holds no mask")
    assert made(P, "Refine3D", {"particles": P["r3"].id}, {"mask": str(P["mask"].id)})["mask"] == str(P["mask"].id)


def test_input_and_file_both_given_refused(P):
    refused(P, "VolumeTools", {"map": P["r3"].id}, {"map_path": "/x/y.mrc"}, "both", "map_path")


def test_structor_edit_rejects_start_file_with_a_start_job(P, tmp_path):
    prj = P["prj"]
    start = prj.new_job("FitModel", {}, [], "start")
    mp = P["r3"]
    queued = prj.new_job("Structor", {"map": mp.id, "start": start.id}, [mp, start], "build")
    prj.set_status(queued, "queued")
    settings = {"start_file": str(tmp_path / "replacement.cif")}
    refused(P, "Structor", {"map": mp.id, "start": start.id}, settings, "start_file")
    with pytest.raises(ValueError, match="start_file"):
        scheduler.edit_job(prj, queued.id, settings=settings)
    assert prj.job(queued.id).params["start"] == start.id
    assert not prj.job(queued.id).params.get("start_file")

    replacement = tmp_path / "replacement.pdb"
    replacement.write_text("ATOM      1  CA  ALA A   1      12.000  12.000  12.000  1.00 20.00           C  \nEND\n",
                           encoding="ascii")
    changed = scheduler.edit_job(prj, queued.id, inputs={"start": ""}, settings={
        "start_file": str(replacement), "sequences": "none",
    })
    assert not changed.params.get("start")
    assert changed.params["start_file"] == str(replacement)
    assert start.id not in changed.inputs
    prj.set_status(changed, "cancelled")


def test_curate_must_be_a_micrograph_set(P):
    refused(P, "Pick", {"micrographs": P["mc"].id}, {"curate": str(P["ex"].id), "diameter_a": 40}, "Curate")


def test_subparticles_of_a_refinement(P):
    """SubParticles: the refinement's particles and map by default, the parent's group stored apart from the
    sub-particle map's own symmetry; expanded poses, an odd box and a sign other than +-1 refused."""
    p = made(P, "SubParticles", {"poses": P["r3"].id}, {"vectors": "0, 0, 10", "origin": "centre", "group": "d 2"})
    assert p["poses"] == P["r3"].id and p["particles"] == P["sel"].id and p["map"] == P["r3"].id
    assert p["group"] == "D2" and p["sym"] == "C1" and p["height_sign"] == 1
    assert made(P, "SubParticles", {"poses": P["r3"].id}, {"vectors": "1, 2, 3", "local_sym": "c5"})["sym"] == "C5"
    refused(P, "SubParticles", {"poses": P["r3"].id}, {"vectors": "0, 0, 10", "box": 41}, "even")
    refused(P, "SubParticles", {"poses": P["r3"].id}, {"vectors": "0, 0, 10", "height_sign": 0}, "height_sign")
    refused(P, "SubParticles", {"poses": P["sx"].id}, {"vectors": "0, 0, 10"})


# -------------------------------------------------------------------------------------- inputs changed later
def test_change_inputs_takes_the_new_class_and_its_poses(P):
    prj = P["prj"]
    q = jobs.new_job(prj, "Refine3D", {"particles": f"{P['c3'].id}:2"})
    prj.set_status(q, "queued")
    n = scheduler.change_inputs(prj, q, {"particles": f"{P['het'].id}:1"})
    assert n.params["classes"] == [1] and n.params["poses"] == P["het"].id
    prj.set_status(n, "cancelled")


# ------------------------------------------------------------------------------------------- prefill
def test_prefill_leaves_optional_particles_empty(P):
    from celeris import jobinputs
    pf = jobinputs.prefill(P["prj"], "ModelMap", {"grid": P["r3"].id})
    assert pf["inputs"].get("particles") in (None, "", 0)


# ------------------------------------------------------------------------------- through the dashboard API
def test_api_new_drops_and_refuses(P, tmp_path):
    from fastapi.testclient import TestClient
    import celeris.webapp as w
    c = TestClient(w.create(str(tmp_path / "web"), project_dir=P["prj"].root))
    w.stop_background()                             # no queue thread: the jobs made here never start
    r = c.post("/api/project/new", json={"type": "Sharpen", "inputs": {"refine": P["r3"].id}, "settings": {"cls": 2}})
    assert r.status_code == 200, r.text
    j = P["prj"].job(r.json()["job"])
    assert j.params["cls"] == 0
    P["prj"].set_status(j, "cancelled")
    r = c.post("/api/project/new", json={"type": "Sharpen", "inputs": {"refine": P["het"].id}, "settings": {"cls": 4}})
    assert r.status_code >= 400 and "classes 1 - 3" in str(r.json().get("detail"))


def test_form_file_pairs_match_the_server():
    """inputs.js FILE_PAIRS (giving one clears the other in the form) = jobinputs.EXCLUSIVE's input / file pairs."""
    import re
    from pathlib import Path
    from celeris import jobinputs
    js = (Path(jobinputs.__file__).parent / "web" / "inputs.js").read_text(encoding="utf-8")
    m = re.search(r"const FILE_PAIRS = \[(.*?)\];", js, re.S)
    pairs = set(re.findall(r"\['(\w+)', '(\w+)'\]", m.group(1)))
    server = {p for p in jobinputs.EXCLUSIVE if p[1].endswith(("_path", "_map", "_file"))}
    assert pairs == server
    m = re.search(r"const JOB_PAIRS = \[(.*?)\];", js, re.S)        # an input and a setting naming a job
    jobs_ = set(re.findall(r"\['(\w+)', '(\w+)'\]", m.group(1)))
    assert jobs_ and jobs_ <= set(jobinputs.EXCLUSIVE)


def test_pick_templates_the_runner_cannot_read_refused(P):
    """A Select of 3D classes passed as Pick's templates (it holds a map) but the runner reads every Select as 2D
    classes (selected_classes.mrcs, which it does not have); CTF-modulated projections passed and template_images
    refused them when the job ran. Both are refused when the job is made, as the template chooser leaves them out."""
    mc, st = P["mc"].id, {"diameter_a": 40}
    refused(P, "Pick", {"micrographs": mc}, dict(st, templates=str(P["sel3"].id)), "Select", "2D class")
    prj = P["prj"]
    pc = prj.new_job("Projections", dict(map=P["r3"].id, mode="views", ctf=True), [P["r3"]], "pjctf")
    try:
        refused(P, "Pick", {"micrographs": mc}, dict(st, templates=str(pc.id)), "CTF")
    finally:
        prj.set_status(pc, "cancelled")
