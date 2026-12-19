# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reproducers for the job-connection change (InitialModel taking any particle job): copies of
one particle, half sets, a refinement queued on a queued ab initio, class references, the connection page. No GPU or
background jobs."""
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from celeris import classavg, jobinputs as ji, jobs, jobs_initial, jobspec, jobworkflows, scheduler
from celeris.project import Project
from test_job_inputs import P
from test_particle_sets import APIX, BOX, P as data_with_stacks, _extract, _movies

import functools

COPIES = "ab initio needs one image per particle"
UNFINISHED = "has not finished"
PRE_EXISTING = "pre-existing and not changed by this change"


def refused_now(match: str):
    """A case of the first reviews that no longer applies: InitialModel now refuses its input (copies of each
    particle's image; a class of a classification still to run). The case runs as written and must end in that
    refusal."""
    def deco(f):
        @functools.wraps(f)
        def wrapper(*a, **kw):
            with pytest.raises(ValueError, match=match):
                f(*a, **kw)
        return wrapper
    return deco


def test_initial_model_external_class_not_saved_in_workflow(P):
    prj, het = P["prj"], P["het"]
    j = jobs.new_job(prj, "InitialModel", {"class2d": f"{het.id}:2"})
    captured = jobworkflows.capture(prj, [j.id], name="External source")
    step = captured["workflow"]["jobs"][0]
    assert "slot" in step["inputs"]["class2d"]
    assert "classes" not in step.get("choose", {})


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_initial_model_replace_class_in_form():
    t = jobspec.describe(jobs.registry()["InitialModel"])
    js = Path(jobs.__file__).parent / "web" / "inputs.js"
    run = """
const t = JSON.parse(__T__), i = t.inputs[0];
const elements = {'#in_class2d': {value: '5', dispatchEvent() {}}, '#f_classes': {value: '2'}};
const $ = id => elements[id], Event = function() {};
setInput(t, i, '7');
const whole = $('#f_classes').value;
setInput(t, i, '7:3');
console.log(JSON.stringify([whole, $('#f_classes').value]));
"""
    # through stdin, not `node -e`: the page script is past Windows' 32,767-character command line (WinError 206)
    script = js.read_text(encoding="utf-8") + run.replace("__T__", json.dumps(json.dumps(t)))
    proc = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8", capture_output=True, check=True)
    assert json.loads(proc.stdout) == ["", "3"]


def test_initial_model_change_to_whole_job(P):
    prj, het = P["prj"], P["het"]
    j = jobs.new_job(prj, "InitialModel", {"class2d": f"{het.id}:2"})
    prj.set_status(j, "queued")
    changed = scheduler.change_inputs(prj, j, {"class2d": het.id})
    assert not changed.params.get("classes")


def test_initial_model_check_join_rejects_nonexistent_second_class(P):
    prj, het = P["prj"], P["het"]
    ins = {"class2d": [f"{het.id}:1", f"{het.id}:9"]}
    result = jobs.check_job(prj, "InitialModel", ins)
    assert not result["ok"] and "class 9" in result["error"], result


def test_initial_model_mcp_class_reference(P, monkeypatch):
    pytest.importorskip("mcp.server.mcpserver")
    from celeris import mcp_server
    prj, het = P["prj"], P["het"]
    monkeypatch.setattr(mcp_server, "_p", lambda: prj)
    monkeypatch.setattr(mcp_server, "_background_job", lambda *args: None)
    result = json.loads(mcp_server.initial_model(f"{het.name}:2"))
    assert prj.job(result["job"]).params["classes"] == [2]


def test_initial_model_check_start_classes_on_3d(P):
    prj, het = P["prj"], P["het"]
    ins = {"class2d": f"{het.id}:1"}
    result = jobs.check_job(prj, "InitialModel", ins, {"start": "classes"})
    with pytest.raises(ValueError, match="no 2D classes"):
        jobs.new_job(prj, "InitialModel", ins, {"start": "classes"})
    assert not result["ok"] and "no 2D classes" in result["error"]


def test_initial_model_join_rejects_nonexistent_second_class(data_with_stacks):
    prj, c3 = data_with_stacks["prj"], data_with_stacks["c3"]
    prj.set_status(c3, "finished", dict(particles=len(data_with_stacks["uid"]), classes=3))
    ins = {"class2d": [f"{c3.id}:1", f"{c3.id}:9"]}
    with pytest.raises(ValueError, match="class 9"):
        jobs.new_job(prj, "InitialModel", ins)


def test_initial_model_rejects_zero_class(P):
    with pytest.raises(ValueError, match="class"):
        jobs.new_job(P["prj"], "InitialModel", {"class2d": f"{P['het'].id}:0"})


@pytest.mark.parametrize("explicit", [False, True])
def test_initial_model_queued_refine_uses_all_of_input_class(tmp_path, monkeypatch, explicit):
    """Make the child before the model runs, then load its particles after the parent finishes."""
    from test_initial_model_all_particles import _rows

    prj = Project(str(tmp_path / "queue"))
    mc, mids = _movies(prj, tmp_path, "movie", 6)
    ex, uids, _ = _extract(prj, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    c = prj.new_job("Class3D", dict(particles=ex.id, n_classes=2), [ex], "classes")
    prj.table(c, "particles").write(dict(uid=uids, cls=np.arange(600) % 2), np.repeat(mids, 100))
    prj.set_status(c, "finished", dict(particles=600, classes=2))
    j = jobs.new_job(prj, "InitialModel", {"class2d": f"{c.id}:2"}, {"max_particles": 200})
    prj.set_status(j, "queued")
    r = jobs.new_job(prj, "Refine3D", {"particles": j.id}, {"search_new": True} if explicit else {})
    expected = uids[1::2]
    np.save(j.out(jobs_initial.INPUT_UIDS), np.unique(expected))
    z = np.zeros(200, np.float32)
    prj.table(j, "particles").write(dict(uid=expected[:200], rot=z, tilt=z, psi=z, shift_x_a=z, shift_y_a=z,
                                          used=np.ones(200, bool), half=np.arange(200) % 2), np.repeat(mids[:4], 50))
    prj.set_status(j, "finished", dict(particles=200, particles_input=300))
    actual, _ = _rows(prj, r, monkeypatch)
    assert len(actual) == 300
    assert np.array_equal(actual, np.sort(expected))


@pytest.mark.parametrize("kind", ["series", "path"])
@pytest.mark.parametrize("consumer,slot", [("InitialModel", "class2d"), ("DeepPick", "positives")])
def test_mode_maps_without_particle_table(tmp_path, kind, consumer, slot):
    p = Project(str(tmp_path / "p"))
    ex = p.new_job("Extract", {}, [], "ex")
    p.set_status(ex, "finished", dict(particles=1000))
    r = p.new_job("Refine3D", dict(particles=ex.id), [ex], "r")
    p.set_status(r, "finished", dict(particles=1000))
    v = p.new_job("Modes3D", dict(particles=ex.id, poses=r.id, n_modes=2), [ex, r], "modes")
    p.set_status(v, "finished", dict(particles=1000))
    m = p.new_job("ModeMaps", dict(kind=kind, modes3d=v.id, particles=ex.id, poses=r.id), [v], kind)
    p.set_status(m, "finished", dict(kind=kind, n_frames=10))
    assert m.id not in {c["id"] for c in ji.candidates(p, consumer, slot)}


@pytest.mark.parametrize("producer", ["Reconstruct", "Sieve"])
def test_classavg_uses_the_copy_whose_pose_was_kept(tmp_path, monkeypatch, producer):
    p = Project(str(tmp_path / "p"))
    sub = p.new_job("Subtract", {}, [], "sub")
    p.set_status(sub, "finished", dict(images=2))
    r = p.new_job(producer, dict(particles=sub.id, poses=sub.id), [sub], "r")
    # Two distinct images of one particle. Only the second copy has a surviving pose.
    p.table(r, "particles").write(dict(uid=np.array([8]), copy=np.array([1]),
                                      rot=np.array([0.]), tilt=np.array([30.]), psi=np.array([0.])),
                                  np.ones(1, np.uint32))
    p.set_status(r, "finished", dict(particles=1))
    j = jobs.new_job(p, "ClassAverages", dict(class2d=r.id), dict(shifts="zero", invert="no"))
    src = SimpleNamespace(parts=pd.DataFrame(dict(celUid=[8, 8], celCopy=[0, 1])), apix=1., box=8)
    monkeypatch.setattr(jobs, "particle_source", lambda *a: src)

    class Done(Exception):
        pass

    def average(idx, *a, **kw):
        assert src.parts.celCopy.iloc[idx].tolist() == [1]
        raise Done

    clf = SimpleNamespace(N=2, _wait_loaded=lambda *a: None, ensure_polarity=lambda: None, flip=False, average=average)
    monkeypatch.setattr(jobs, "_session", lambda *a, **kw: (SimpleNamespace(clf=clf, unload=lambda: None), None))
    with pytest.raises(Done):
        classavg._run_views(p, j, classavg.ClassAveragesSettings(shifts="zero", invert="no"), lambda *a: None)


@pytest.fixture(scope="module")
def expanded(tmp_path_factory, request):
    """Real stacks. Each of 200 parents has two different images and one pose per copy."""
    tmp = tmp_path_factory.mktemp("jobconn")
    prj = Project(str(tmp / "p"))
    mc, mids = _movies(prj, tmp, "m", 4)
    rng = np.random.default_rng(4)
    xs = 100. + 60 * np.arange(50)
    ex, uid, _ = _extract(prj, mc, mids, "ex", xs, rng)
    copies = np.tile([0, 1], len(uid))
    sub = prj.new_job(request.param, dict(ex.params, particles=ex.id), [ex], "sub")
    for mid, parents in zip(mids, uid.reshape(-1, 50)):
        xy = np.column_stack((np.repeat(xs, 2) + copies[:100] * 20., np.full(100, 400.)))
        prj.add_particles(sub, mid, xy, rng.normal(size=(100, BOX, BOX)).astype(np.float32), APIX,
                          uid=np.repeat(parents, 2), columns=dict(copy=copies[:100], score=np.ones(100)))
    prj.consolidate(sub)
    prj.set_status(sub, "finished", dict(images=400, particles=200))     # (as subtract.py: particles = uids)
    c = prj.new_job("Class3D", dict(particles=sub.id, n_classes=2, poses=sub.id), [sub], "classes")
    prj.table(c, "particles").write(dict(uid=np.repeat(uid, 2), copy=copies, cls=copies,
                                         half=np.repeat(np.arange(200) % 2, 2)), np.repeat(mids, 100))
    prj.consolidate(c)
    prj.set_status(c, "finished", dict(particles=400, classes=2))
    return prj, c


def _before_sgd(prj, ref, monkeypatch):
    """Run actual source, class filter, centre lookup and dedup, stopping before projection matching."""
    from celeris import sgd3d

    j = jobs.new_job(prj, "InitialModel", {"class2d": ref})
    s = jobs.settings_of(j, jobs.InitialModelSettings)
    monkeypatch.setattr(jobs_initial, "session_3d", lambda p, job, src, *a: (None, src, None))
    seen = {}

    def capture(src, path, prm, rs, *, dedup, half_of, log):
        rows = np.arange(src.N)
        keep = dedup(np.zeros((src.N, 2)), np.ones(src.N), rows)
        seen.update(src=src, rows=rows[keep], half_of=half_of)
        return {}

    monkeypatch.setattr(sgd3d, "run_particles", capture)
    jobs_initial._initial_model_from_particles(prj, j, s, lambda *a: None)
    return seen["src"], seen["rows"], seen["half_of"]


@pytest.mark.parametrize("expanded", ["SubParticles", "Subtract"], indirect=True)
@pytest.mark.parametrize("via", ["direct", "Select", "ParticleSets"])
@refused_now(COPIES)
def test_initial_model_only_reads_chosen_image_copies(expanded, monkeypatch, via):
    prj, c = expanded
    ref = f"{c.id}:2"
    if via == "Select":
        ref = jobs.select_classes(prj, c, [2]).id
    elif via == "ParticleSets":
        from celeris.particlesets import run_particlesets
        ps = jobs.new_job(prj, "ParticleSets", {"particles": [ref]})
        run_particlesets(prj, ps, log=lambda *a: None)
        ref = ps.id
    src, rows, _ = _before_sgd(prj, ref, monkeypatch)
    assert src.parts.celCopy.iloc[rows].value_counts().to_dict() == {1: 200}


@pytest.mark.parametrize("expanded", ["SubParticles"], indirect=True)
@refused_now(COPIES)
def test_initial_model_keeps_parent_copies_in_one_half(expanded, monkeypatch):
    import torch
    from celeris import validation

    prj, c = expanded
    src, rows, half_of = _before_sgd(prj, c.id, monkeypatch)
    # abinitio.run.hf and refine_particles (abinitio.py:9301,5220) without running the GPU searches.
    half = None if half_of is None else half_of(rows)
    if half is None:
        half = torch.randperm(len(rows), generator=torch.Generator().manual_seed(1)) % 2
    assert validation.split_leaks(src, rows, half)["particles"] == 0


def test_queued_particle_sets_can_still_feed_initial_model(P):
    prj = P["prj"]
    ps = jobs.new_job(prj, "ParticleSets", {"particles": [P["ex"].id]})
    prj.set_status(ps, "queued")
    # InitialModel needs no inherited poses at make time.
    j = jobs.new_job(prj, "InitialModel", {"class2d": ps.id})
    assert j.params["class2d"] == ps.id


def test_api_latest_skips_maps_without_particles(P):
    from celeris import api
    p = P["prj"]
    ref = p.new_job("VolumeTools", dict(operation="filter", map=P["r3"].id, move_poses=False), [P["r3"]], "map")
    p.set_status(ref, "finished", dict(box=24, apix=2.))
    result = api.Project(p.root).check("InitialModel", class2d="latest")
    assert result["ok"], result["error"]
    assert result["inputs"]["class2d"] == P["sel3"].id


@pytest.mark.parametrize("page", ["index", "overview"])
def test_github_wiki_links_to_published_job_connections(page):
    import importlib.util                 # (scripts/ is no package: loaded by path, as tests/test_site_wiki.py does)
    spec = importlib.util.spec_from_file_location("export_github_wiki",
                                                  Path(__file__).parent.parent / "scripts" / "export_github_wiki.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    md = mod.convert(page, "0123456789")
    assert "](/docs/job-connections)" not in md
    assert "https://dzyla.github.io/celeris/job-connections.html" in md


# Group 2. Keep the original reproducers above intact.
@pytest.mark.parametrize("expanded", ["Subtract", "SubParticles"], indirect=True)
@pytest.mark.parametrize("via", ["Select", "ParticleSets"])
@refused_now(COPIES)
def test_r2_particlesets_retains_input_copy_selection(expanded, monkeypatch, via):
    from celeris.particlesets import run_particlesets
    p, c = expanded

    def subset(ref):
        ps = jobs.new_job(p, "ParticleSets", {"particles": [ref]})
        run_particlesets(p, ps, log=lambda *a: None)
        return ps.id

    selected = jobs.select_classes(p, c, [2]).id if via == "Select" else subset(f"{c.id}:2")
    src, rows, _ = _before_sgd(p, subset(selected), monkeypatch)
    assert src.parts.celCopy.iloc[rows].value_counts().to_dict() == {1: 200}


@pytest.mark.parametrize("expanded", ["Subtract", "SubParticles"], indirect=True)
@refused_now(COPIES)
def test_r2_drawn_refinement_only_loads_images_in_class(expanded, monkeypatch):
    """Supply the poses and full UID file of a completed capped draw, then load the actual child."""
    from test_initial_model_all_particles import _rows
    p, c = expanded
    j = jobs.new_job(p, "InitialModel", {"class2d": f"{c.id}:2"}, {"max_particles": 150})
    t = p.table(c, "particles").read()
    sel = np.flatnonzero(t["cls"] == 1)
    np.save(j.out(jobs_initial.INPUT_UIDS), np.unique(t["uid"][sel]))
    draw = sel[:150]
    z = np.zeros(len(draw), np.float32)
    p.table(j, "particles").write(dict(uid=t["uid"][draw], copy=t["copy"][draw], rot=z, tilt=z, psi=z,
                                       shift_x_a=z, shift_y_a=z, used=np.ones(len(draw), bool),
                                       half=np.arange(len(draw)) % 2), t["movie"][draw])
    p.set_status(j, "finished", dict(particles=150, particles_input=200))
    r = jobs.new_job(p, "Refine3D", {"particles": j.id})
    _, loaded = _rows(p, r, monkeypatch)
    assert loaded.src.parts.celCopy.iloc[loaded.img].value_counts().to_dict() == {1: 200}
    assert loaded.new.sum() == 50


@pytest.mark.parametrize("expanded", ["Subtract"], indirect=True)
@refused_now(COPIES)
def test_r2_duplicate_check_uses_selected_copy_centres(expanded, monkeypatch):
    from celeris.jobs_sources import _centres
    p, c = expanded
    actual = {}
    remove = jobs_initial.remove_duplicates

    def observe(*args, **kwargs):
        actual["picked"] = kwargs["picked"]
        return remove(*args, **kwargs)

    monkeypatch.setattr(jobs_initial, "remove_duplicates", observe)
    src, _, _ = _before_sgd(p, f"{c.id}:2", monkeypatch)
    expected = _centres(p, c.params["particles"], src.parts.celUid, src.parts.celCopy)
    np.testing.assert_allclose(actual["picked"], expected)


@pytest.mark.parametrize("explicit", [False, True])
@refused_now(UNFINISHED)
def test_r2_queue_before_classification_finishes(tmp_path, monkeypatch, explicit):
    """The same chain as the original queue test, submitted one job earlier."""
    from test_initial_model_all_particles import _rows
    p = Project(str(tmp_path / "chain"))
    mc, mids = _movies(p, tmp_path, "movie", 6)
    ex, u, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    c = p.new_job("Class3D", dict(particles=ex.id, n_classes=2), [ex], "classification")
    p.set_status(c, "queued")
    j = jobs.new_job(p, "InitialModel", {"class2d": f"{c.id}:2"}, {"max_particles": 200})
    p.set_status(j, "queued")
    r = jobs.new_job(p, "Refine3D", {"particles": j.id}, {"search_new": True} if explicit else {})
    p.table(c, "particles").write(dict(uid=u, cls=np.arange(600) % 2), np.repeat(mids, 100))
    p.set_status(c, "finished", dict(particles=600, classes=2))
    expected = u[1::2]
    np.save(j.out(jobs_initial.INPUT_UIDS), np.unique(expected))
    z = np.zeros(200, np.float32)
    p.table(j, "particles").write(dict(uid=expected[:200], rot=z, tilt=z, psi=z, shift_x_a=z, shift_y_a=z,
                                       used=np.ones(200, bool), half=np.arange(200) % 2), np.repeat(mids[:4], 50))
    p.set_status(j, "finished", dict(particles=200, particles_input=300))
    actual, _ = _rows(p, r, monkeypatch)
    assert len(actual) == 300
    np.testing.assert_array_equal(actual, np.sort(expected))


def test_r2_change_inputs_rejects_zero(P):
    p, h = P["prj"], P["het"]
    j = jobs.new_job(p, "InitialModel", {"class2d": f"{h.id}:2"})
    p.set_status(j, "queued")
    with pytest.raises(ValueError, match="class"):
        scheduler.change_inputs(p, j, {"class2d": f"{h.id}:0"})


def test_r2_particlesets_rejects_zero(P):
    with pytest.raises(ValueError, match="class"):
        jobs.new_job(P["prj"], "ParticleSets", {"particles": [f"{P['het'].id}:0"]})


def test_r2_named_class_with_punctuation(P):
    p = P["prj"]
    h = p.rename(P["het"], "run-3.1")
    j = jobs.new_job(p, "InitialModel", {"class2d": f"{h.name}:2"})
    assert j.params["classes"] == [2]


def test_r2_reject_fractional_class(P):
    with pytest.raises(ValueError):
        jobs.new_job(P["prj"], "InitialModel", {"class2d": P["het"].id}, {"classes": [1.5]})


def test_r2_join_checks_map_only_producer(data_with_stacks):
    p, ex = data_with_stacks["prj"], data_with_stacks["ex"]
    v = p.new_job("Modes3D", dict(particles=ex.id), [ex], "modes")
    p.set_status(v, "finished", dict(particles=len(data_with_stacks["uid"])))
    m = p.new_job("ModeMaps", dict(kind="path", modes3d=v.id, particles=ex.id), [v], "path")
    p.set_status(m, "finished", dict(kind="path", n_frames=10))
    ins = {"class2d": [ex.id, m.id]}
    result = jobs.check_job(p, "InitialModel", ins)
    assert not result["ok"], result["join"]
    with pytest.raises(ValueError, match="path"):
        jobs.new_job(p, "InitialModel", ins)


def test_r2_start_check_on_3d(P):
    p, h = P["prj"], P["het"]
    ins, st = {"class2d": f"{h.id}:2"}, {"start_check": True}
    with pytest.raises(ValueError, match="start_check"):
        jobs.new_job(p, "InitialModel", ins, st)
    assert not jobs.check_job(p, "InitialModel", ins, st)["ok"]


def test_r2_change_class_updates_queued_refinements_selection(P):
    p, h = P["prj"], P["het"]
    j = jobs.new_job(p, "InitialModel", {"class2d": f"{h.id}:2"}, {"max_particles": 10})
    p.set_status(j, "queued")
    child = jobs.new_job(p, "Refine3D", {"particles": j.id})
    p.set_status(child, "queued")
    after = scheduler.change_inputs(p, j, {"class2d": f"{h.id}:3"})
    r = p.job(child.id)
    assert r.params["poses"] == after.id
    t = p.table(h, "particles").read()
    expected = np.unique(t["uid"][t["cls"] == 2])
    np.testing.assert_array_equal(np.sort(p.selected_uids(r.params["particles"])), expected)


def test_r2_workflow_slot_rejects_zero(P):
    p, h = P["prj"], P["het"]
    j = jobs.new_job(p, "InitialModel", {"class2d": f"{h.id}:2"})
    wf = jobworkflows.capture(p, [j.id], name="Initial model")["workflow"]
    with pytest.raises(ValueError, match="class"):
        jobworkflows.apply(p, wf, {wf["slots"][0]["name"]: f"{h.id}:0"})


def test_r2_latest_respects_class_start(P):
    """A Python request which succeeded before the set of producers was widened."""
    from celeris import api
    p, ex = P["prj"], P["ex"]
    c = p.new_job("Class2D", P["c2"].params, [ex], "classes")
    p.set_status(c, "finished", dict(particles=1000, classes=12))
    r = p.new_job("Refine3D", dict(particles=ex.id), [ex], "newest")
    p.set_status(r, "finished", dict(particles=1000))
    result = api.Project(p.root).check("InitialModel", class2d="latest", start="classes")
    assert result["ok"], result["error"]
    assert result["inputs"]["class2d"] == c.id


@pytest.mark.parametrize("producer", ["Reconstruct", "Sieve"])
def test_r2_classavg_shift_follows_pose_copy(tmp_path, monkeypatch, producer):
    """An override stack has one image per parent, centred where copy 0 was."""
    p = Project(str(tmp_path / "p"))
    ex = p.new_job("Extract", {}, [], "images")
    sub = p.new_job("Subtract", dict(particles=ex.id), [ex], "copies")
    for j, x in [(ex, [100.]), (sub, [100., 120.])]:
        n = len(x)
        cols = dict(uid=np.full(n, 8), x_a=np.array(x), y_a=np.zeros(n))
        if n == 2:
            cols["copy"] = np.arange(2)
        p.table(j, "particles").write(cols, np.ones(n, np.uint32))
        p.set_status(j, "finished", dict(particles=n))
    q = p.new_job(producer, dict(particles=sub.id, poses=sub.id), [sub], "poses")
    p.table(q, "particles").write(dict(uid=np.array([8]), copy=np.array([1]), rot=np.zeros(1),
                                      tilt=np.array([30.]), psi=np.zeros(1)), np.ones(1, np.uint32))
    p.set_status(q, "finished", dict(particles=1))
    j = jobs.new_job(p, "ClassAverages", dict(class2d=q.id, particles=ex.id), dict(invert="no"))
    src = SimpleNamespace(parts=pd.DataFrame(dict(celUid=[8])), apix=1., box=64)
    monkeypatch.setattr(jobs, "particle_source", lambda *a: src)

    class Done(Exception):
        pass

    def average(*args, **kwargs):
        np.testing.assert_allclose(kwargs["offsets"], [[20., 0.]])
        raise Done

    clf = SimpleNamespace(N=1, _wait_loaded=lambda *a: None, ensure_polarity=lambda: None, flip=False, average=average)
    monkeypatch.setattr(jobs, "_session", lambda *a, **kw: (SimpleNamespace(clf=clf, unload=lambda: None), None))
    with pytest.raises(Done):
        classavg._run_views(p, j, classavg.ClassAveragesSettings(invert="no"), lambda *a: None)


@pytest.mark.skip(reason="no longer applicable: the ab initio refuses inputs whose images are copies, and copies of "
                  "poses read one image per uid, so input_rows never sees copy rows")
def test_r2_distinct_63_bit_uids_do_not_alias_when_matching_copies(tmp_path):
    p = Project(str(tmp_path / "pairs"))
    c = p.new_job("Class3D", dict(n_classes=2), [], "classes")
    uid = np.repeat(np.array([1, 2**62 + 1], np.int64), 4)
    copy = np.tile(np.arange(4), 2)
    cls = np.zeros(8, np.int16)
    cls[1] = 1
    p.table(c, "particles").write(dict(uid=uid, copy=copy, cls=cls), np.ones(8, np.uint32))
    p.set_status(c, "finished", dict(particles=8, classes=2))
    parts = pd.DataFrame(dict(celUid=uid, celCopy=copy))
    assert jobs_initial.input_rows(p, c, [2], parts).tolist() == [1]


# Group 3. These tests exercise the inputs that reach the loaders, including queued and edited jobs.
def _r3_finish_model(p, j, uid, movie, copies=None):
    z = np.zeros(len(uid), np.float32)
    cols = dict(uid=uid, rot=z, tilt=z, psi=z, shift_x_a=z, shift_y_a=z, used=np.ones(len(uid), bool),
                half=np.arange(len(uid)) % 2)
    if copies is not None:
        cols["copy"] = copies
    p.table(j, "particles").write(cols, movie)
    manifest = jobs_initial.input_uids_of(j)
    p.set_status(j, "finished", dict(particles=len(uid), particles_input=len(uid) if manifest is None else len(manifest),
                                     **({} if manifest is None else {jobs_initial.INPUT_RECORD: "all"})))


def test_r3_queued_uncapped_draw_excludes_later_movies(tmp_path, monkeypatch):
    """The default cap was never reached. An Extract grows between the model and its child."""
    from test_initial_model_all_particles import _rows
    p = Project(str(tmp_path / "live"))
    mc, mids = _movies(p, tmp_path, "m", 4)
    rng = np.random.default_rng(1)
    ex, uid, _ = _extract(p, mc, mids[:3], "ex", 100. + 36 * np.arange(100), rng)
    j = jobs.new_job(p, "InitialModel", dict(class2d=ex.id))
    p.set_status(j, "queued")
    early = jobs.new_job(p, "Refine3D", dict(particles=j.id))
    _r3_finish_model(p, j, uid, np.repeat(mids[:3], 100))
    p.add_particles(ex, mids[3], np.array([[100., 400.], [160., 400.]]),
                    rng.normal(size=(2, BOX, BOX)).astype(np.float32), APIX, columns=dict(score=np.ones(2)))
    p.consolidate(ex)
    late = jobs.new_job(p, "Refine3D", dict(particles=j.id))
    np.testing.assert_array_equal(_rows(p, late, monkeypatch)[0], np.sort(uid))
    np.testing.assert_array_equal(_rows(p, early, monkeypatch)[0], np.sort(uid))


@pytest.mark.parametrize("expanded", ["SubParticles", "Subtract"], indirect=True)
@pytest.mark.parametrize("via", ["early", "ParticleSets"])
@refused_now(COPIES)
def test_r3_whole_draw_uses_one_copy_per_newcomer(expanded, monkeypatch, via):
    """Two eligible copies each. Let the actual random-start loader choose and record the pairs."""
    from celeris import sgd3d
    from test_initial_model_all_particles import _rows
    from test_particle_sets import run
    p, c = expanded
    ref = c.id if via == "early" else run(p, dict(particles=[c.id])).id
    j = jobs.new_job(p, "InitialModel", dict(class2d=ref), dict(max_particles=150))
    p.set_status(j, "queued")
    if via == "early":
        r = jobs.new_job(p, "Refine3D", dict(particles=j.id))
    monkeypatch.setattr(jobs_initial, "session_3d", lambda p, job, src, *a: (None, src, None))
    monkeypatch.setattr(sgd3d, "run_particles", lambda *a, **kw: {})
    _, src, *_ = jobs_initial._initial_model_from_particles(
        p, j, jobs.settings_of(j, jobs.InitialModelSettings), lambda *a: None)
    assert src.N == 150
    _r3_finish_model(p, j, src.parts.celUid.to_numpy(), src.parts.celMovie.to_numpy(), src.parts.celCopy.to_numpy())
    if via == "ParticleSets":
        r = jobs.new_job(p, "Refine3D", dict(particles=j.id))
    manifest = jobs_initial.input_copies_of(j)
    assert len(manifest[0]) == 200 and not manifest[1].any()
    _, loaded = _rows(p, r, monkeypatch)
    assert loaded.src.parts.celCopy.iloc[loaded.img].value_counts().to_dict() == {0: 200}
    assert loaded.new.sum() == 50


@pytest.mark.parametrize("expanded", ["SubParticles", "Subtract"], indirect=True)
@pytest.mark.parametrize("via", ["Select", "ParticleSets"])
@refused_now(COPIES)
def test_r3_value_selection_preserves_parent_copies(expanded, monkeypatch, via):
    from celeris.filtersel import select_by_values
    from test_particle_sets import run
    p, c = expanded
    parent = jobs.select_classes(p, c, [2]) if via == "Select" else run(p, dict(particles=[f"{c.id}:2"]))
    filtered = select_by_values(p, parent, [dict(col="x_a", min=0.)])
    src, rows, _ = _before_sgd(p, filtered.id, monkeypatch)
    assert src.parts.celCopy.iloc[rows].value_counts().to_dict() == {1: 200}


@pytest.mark.parametrize("expanded", ["SubParticles"], indirect=True)
@pytest.mark.xfail(strict=True, reason=PRE_EXISTING)
def test_r3_particlesets_restack_writes_chosen_images(expanded):
    from test_particle_sets import run
    p, c = expanded
    ps = run(p, dict(particles=[f"{c.id}:2"], stacks="write", dtype="float32"))
    written = p.particles(ps.params["source"]).set_index("uid").sort_index()
    sub = p.particles(c.params["particles"])
    wanted = sub[sub["copy"] == 1].set_index("uid").sort_index()
    np.testing.assert_array_equal(written.index, wanted.index)
    np.testing.assert_allclose(written.x_a, wanted.x_a)


@pytest.mark.parametrize("previous", ["sel3", "sel", "class_setting"])
def test_r3_edited_model_moves_implicit_particles(P, previous):
    p, h = P["prj"], P["het"]
    ref = f"{h.id}:3" if previous == "class_setting" else P[previous].id
    j = jobs.new_job(p, "InitialModel", {"class2d": ref}, {"max_particles": 10})
    p.set_status(j, "queued")
    child = jobs.new_job(p, "Refine3D", {"particles": j.id})
    p.set_status(child, "queued")
    if previous == "class_setting":
        after = scheduler.edit_job(p, j, settings={"classes": [2]})
    else:
        after = scheduler.change_inputs(p, j, {"class2d": f"{h.id}:2"})
    r = p.job(child.id)
    assert r.params["poses"] == after.id and after.params["classes"] == [2]
    t = p.table(h, "particles").read()
    np.testing.assert_array_equal(np.sort(p.selected_uids(r.params["particles"])), np.unique(t["uid"][t["cls"] == 1]))


@pytest.mark.parametrize("k", [0, 1.5, 4])
def test_r3_edit_validates_typed_classes(P, k):
    p, h = P["prj"], P["het"]
    j = jobs.new_job(p, "InitialModel", dict(class2d=h.id))
    p.set_status(j, "queued")
    with pytest.raises(ValueError):
        scheduler.edit_job(p, j, settings=dict(classes=[k]))


@pytest.mark.parametrize("preset", [True, False])
def test_r3_latest_takes_effective_settings(P, preset):
    from celeris import api, jobpresets
    p, ex = P["prj"], P["ex"]
    c = p.new_job("Class2D", P["c2"].params, [ex], "classes")
    p.set_status(c, "finished", dict(particles=1000, classes=12))
    if preset:
        jobpresets.save("InitialModel", "2d start", dict(start="classes"), scope="project", project=p)
        kw = dict(preset="2d start")
        r = p.new_job("Refine3D", dict(particles=ex.id), [ex], "newest")
    else:
        kw = dict(classes=[3])
        r = p.new_job("Class3D", dict(particles=ex.id, n_classes=2), [ex], "newest")
    p.set_status(r, "finished", dict(particles=1000, classes=2))
    out = api.Project(p.root).check("InitialModel", class2d="latest", **kw)
    assert out["ok"], out["error"]
    assert out["inputs"]["class2d"] == c.id


def test_r3_capture_keeps_implicit_draw_internal(P):
    p, h = P["prj"], P["het"]
    j = jobs.new_job(p, "InitialModel", {"class2d": f"{h.id}:2"}, {"max_particles": 10})
    p.set_status(j, "queued")
    child = jobs.new_job(p, "Refine3D", {"particles": j.id})
    p.set_status(child, "queued")
    wf = jobworkflows.capture(p, [j.id, child.id], name="model and refinement")["workflow"]
    assert len(wf["slots"]) == 1, wf["slots"]
    assert wf["jobs"][1]["inputs"]["particles"] == {"job": wf["jobs"][0]["key"]}


@refused_now(UNFINISHED)
def test_r3_dashboard_default_for_deferred_draw(P):
    p, h = P["prj"], P["het"]
    p.set_status(h, "queued")
    j = jobs.new_job(p, "InitialModel", {"class2d": f"{h.id}:2"}, {"max_particles": 10})
    p.set_status(j, "queued")
    ins = {"particles": j.id}
    note = ji.resolve_text(p, "Refine3D", ins)
    check = jobs.check_job(p, "Refine3D", ins)
    assert check["ok"] and check["settings"]["search_new"]
    assert note.get("__search_new", False), note


def test_r3_class_numbers_readable_after_validation(P):
    p, h = P["prj"], P["het"]
    st, ins = dict(classes="2.0"), dict(class2d=h.id)
    if not jobs.check_job(p, "InitialModel", ins, st)["ok"]:
        return  # Rejecting this syntax at preflight would also be correct.
    j = jobs.new_job(p, "InitialModel", ins, st)
    t = p.table(h, "particles").read()
    np.testing.assert_array_equal(jobs_initial.class_particle_uids(p, h, j.params["classes"]),
                                  np.unique(t["uid"][t["cls"] == 1]))


def test_r3_preflight_checks_populated_2d_classes(P):
    p, c = P["prj"], P["c2"]
    p.set_status(c, "finished", dict(particles=60, classes=5, table=[dict(cls=i, particles=12) for i in range(1, 6)]))
    ins, st = dict(class2d=c.id), dict(classes=[1])
    with pytest.raises(jobs_initial.TooFewClasses):
        jobs.new_job(p, "InitialModel", ins, st)
    assert not jobs.check_job(p, "InitialModel", ins, st)["ok"]


@refused_now(UNFINISHED)
def test_r3_deferred_select_is_an_input_of_its_refinement(data_with_stacks, monkeypatch):
    from test_initial_model_all_particles import _rows
    d = data_with_stacks
    p, ex, uid, movie = d["prj"], d["ex"], d["uid"], d["movie"]
    c = p.new_job("Class3D", dict(particles=ex.id, n_classes=2), [ex], "pending")
    p.set_status(c, "queued")
    j = jobs.new_job(p, "InitialModel", dict(class2d=f"{c.id}:2"), dict(max_particles=10))
    p.set_status(j, "queued")
    r = jobs.new_job(p, "Refine3D", dict(particles=j.id))
    p.table(c, "particles").write(dict(uid=uid, cls=np.arange(len(uid)) % 2), movie)
    p.set_status(c, "finished", dict(particles=len(uid), classes=2))
    np.save(j.out(jobs_initial.INPUT_UIDS), np.unique(uid[1::2]))
    _r3_finish_model(p, j, uid[1:21:2], movie[1:21:2])
    np.testing.assert_array_equal(_rows(p, r, monkeypatch)[0], np.sort(uid[1::2]))
    loaded = p.job(r.id)
    assert loaded.name in p.dependents(loaded.params["particles"]), (loaded.params["particles"], loaded.inputs)


@pytest.mark.parametrize("via", [pytest.param("direct", marks=pytest.mark.xfail(strict=True, reason=PRE_EXISTING)),
                                 pytest.param("Select", marks=pytest.mark.xfail(strict=True, reason=PRE_EXISTING)),
                                 pytest.param("ParticleSets", marks=pytest.mark.skip(
                                     reason="no longer applicable: the ParticleSets copy record was removed"))])
def test_r3_classavg_respects_copy_before_best_pose(tmp_path, via):
    from celeris.rebalance import pose_rows
    p = Project(str(tmp_path / "p"))
    ex = p.new_job("Extract", {}, [], "ex")
    p.table(ex, "particles").write(dict(uid=np.array([8])), np.ones(1, np.uint32))
    p.set_status(ex, "finished", dict(particles=1))
    q = p.new_job("Class3D", dict(particles=ex.id, n_classes=2), [ex], "classes")
    p.table(q, "particles").write(dict(uid=np.array([8, 8]), copy=np.arange(2), cls=np.arange(2),
                                       fit=np.array([.9, .8]), rot=np.array([0., 90.]), tilt=np.ones(2),
                                       psi=np.ones(2)), np.ones(2, np.uint32))
    p.set_status(q, "finished", dict(particles=2, classes=2))
    ref = f"{q.id}:2"
    if via == "Select":
        ref = jobs.select_classes(p, q, [2]).id
    elif via == "ParticleSets":
        from celeris import particlepairs
        ps = p.new_job("ParticleSets", dict(poses=q.id, source=ex.id, poses_classes=[2]), [ex, q], "kept")
        p.table(ps, "particles").write(dict(uid=np.array([8])), np.ones(1, np.uint32))
        particlepairs.write(p, ps, (np.array([8]), np.array([1])))
        p.set_status(ps, "finished", dict(particles=1))
        ref = ps.id
    j = jobs.new_job(p, "ClassAverages", dict(class2d=ref))
    got = pose_rows(p, p.job(j.params["poses_from"]), p.job(j.params["poses"]), j.params["classes"], lambda *a: None)
    np.testing.assert_array_equal(got["rot"], [90.])


def test_r3_join_preflight_uses_joined_scope(data_with_stacks):
    p, c = data_with_stacks["prj"], data_with_stacks["c3"]
    p.set_status(c, "finished", dict(particles=len(data_with_stacks["uid"]), classes=3))
    ins = {"class2d": [f"{c.id}:1", f"{c.id}:2"]}
    check = jobs.check_job(p, "InitialModel", ins)
    made = jobs.new_job(p, "InitialModel", ins)
    assert check["ok"] and check["join"]["class2d"]["particles"] == 20
    assert list(check["settings"]["classes"]) == made.params["classes"] == []


# Group 4 (first reviewer, stopped mid-run; kept, marked by the second). Compare accepted jobs with the rows they can
# actually read.
from test_join_inputs import P as join_data


def test_r4_workflow_preserves_external_2d_classes(join_data):
    p, c = join_data["prj"], join_data["c2"]
    j = jobs.new_job(p, "InitialModel", dict(class2d=c.id), dict(classes=[1, 2, 3]))
    wf = jobworkflows.capture(p, [j.id], name="2D classes")["workflow"]
    replay = jobworkflows.apply(p, wf, {wf["slots"][0]["name"]: c.id})
    assert p.job(replay["jobs"][0]["name"]).params["classes"] == [1, 2, 3]


def test_r4_edit_cannot_take_pending_class(P):
    p, h = P["prj"], P["het"]
    p.set_status(h, "queued")
    j = jobs.new_job(p, "InitialModel", dict(class2d=h.id))
    p.set_status(j, "queued")
    assert not jobs.check_job(p, "InitialModel", dict(class2d=h.id), dict(classes=[2]))["ok"]
    with pytest.raises(ValueError, match=UNFINISHED):
        scheduler.edit_job(p, j, settings=dict(classes=[2]))


def test_r4_edit_cannot_override_select_classes(P):
    """NIT 1 (pre-existing on the earlier code): fixed - an edit refuses classes a Select's own contradict, as make."""
    p, h = P["prj"], P["het"]
    sel = jobs.select_classes(p, h, [1])
    j = jobs.new_job(p, "InitialModel", dict(class2d=sel.id))
    p.set_status(j, "queued")
    assert not jobs.check_job(p, "InitialModel", dict(class2d=sel.id), dict(classes=[2]))["ok"]
    with pytest.raises(ValueError, match="class"):
        scheduler.edit_job(p, j, settings=dict(classes=[2]))


@pytest.mark.xfail(strict=False, reason="NIT (design): a particles job given by hand that equals the model's own input "
                   "cannot be told from the implicit one; it follows the edited model")
def test_r4_edit_model_keeps_explicit_particles(P):
    p, sel = P["prj"], P["sel"]
    j = jobs.new_job(p, "InitialModel", dict(class2d=sel.id), dict(max_particles=10))
    p.set_status(j, "queued")
    r = jobs.new_job(p, "Refine3D", dict(particles=sel.id, poses=j.id), dict(search_new=True))
    p.set_status(r, "queued")
    changed = scheduler.change_inputs(p, j, dict(class2d=P["sel3"].id))
    assert p.job(r.id).params["poses"] == changed.id
    assert p.job(r.id).params["particles"] == sel.id


@pytest.mark.parametrize("search", [None, True])
def test_r4_whole_queued_alignment_retains_its_draw(tmp_path, monkeypatch, search):
    """A whole alignment job on a subset of the extraction, chosen before it wrote its rows."""
    from test_initial_model_all_particles import _rows
    p = Project(str(tmp_path / "queued"))
    mc, mids = _movies(p, tmp_path, "m", 6)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    movie = np.repeat(mids, 100)
    q = p.new_job("Refine3D", dict(particles=ex.id), [ex], "pending")
    p.set_status(q, "queued")
    j = jobs.new_job(p, "InitialModel", dict(class2d=q.id), dict(max_particles=200))
    p.set_status(j, "queued")
    st = {} if search is None else dict(search_new=search)
    r = jobs.new_job(p, "Refine3D", dict(particles=j.id), st)
    _r3_finish_model(p, q, uid[1::2], movie[1::2])
    np.save(j.out(jobs_initial.INPUT_UIDS), np.unique(uid[1::2]))
    _r3_finish_model(p, j, uid[1:401:2], movie[1:401:2])
    late = jobs.new_job(p, "Refine3D", dict(particles=j.id))
    np.testing.assert_array_equal(_rows(p, late, monkeypatch)[0], np.sort(uid[1::2]))
    np.testing.assert_array_equal(_rows(p, r, monkeypatch)[0], np.sort(uid[1::2]))


def test_r4_statepathway_class_needs_only_uids_and_images(tmp_path, monkeypatch):
    from test_particle_sets import _poses
    p = Project(str(tmp_path / "pathway"))
    mc, mids = _movies(p, tmp_path, "m", 6)
    rng = np.random.default_rng(1)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), rng)
    movie = np.repeat(mids, 100)
    r = _poses(p, ex, uid, movie, "Refine3D", "poses", rng)
    m = p.new_job("Modes3D", dict(particles=ex.id, poses=r.id), [ex, r], "modes")
    p.set_status(m, "finished", dict(particles=600))
    q = p.new_job("StatePathway", dict(latent=m.id, reconstruct=False, noise="stored"), [m], "states")
    p.table(q, "particles").write(dict(uid=uid, cls=np.arange(600) % 2), movie)
    p.set_status(q, "finished", dict(particles=600, classes=2))
    assert ji.images_of(p, q).id == ex.id
    np.testing.assert_array_equal(jobs_initial.class_particle_uids(p, p.job(q.id), [2]), np.sort(uid[1::2]))
    src, rows, _ = _before_sgd(p, f"{q.id}:2", monkeypatch)
    np.testing.assert_array_equal(np.sort(src.parts.celUid.iloc[rows]), np.sort(uid[1::2]))


@pytest.mark.parametrize("keep", [False, True])
def test_r4_queued_subtract_at_expanded_poses(tmp_path, monkeypatch, keep):
    """SymExpand supplies the copies. The Subtract's own sym_expand is correctly C1."""
    import torch
    from celeris import sgd3d, validation
    p = Project(str(tmp_path / "subtraction"))
    mc, mids = _movies(p, tmp_path, "m", 4)
    rng = np.random.default_rng(4)
    xs = 100. + 60 * np.arange(50)
    ex, uid, _ = _extract(p, mc, mids, "ex", xs, rng)
    q = p.new_job("SymExpand", dict(particles=ex.id, sym="C2"), [ex], "copies")
    p.set_status(q, "finished", dict(particles=200, rows=400, copies=2))
    mask = p.new_job("MaskCreate", {}, [], "mask")
    p.set_status(mask, "finished", {})
    sub = jobs.new_job(p, "Subtract", dict(particles=ex.id, poses=q.id, mask=mask.id))
    p.set_status(sub, "queued")
    ins = dict(class2d=sub.id)
    if not jobs.check_job(p, "InitialModel", ins)["ok"]:
        assert COPIES in jobs.check_job(p, "InitialModel", ins)["error"]
        return
    j = jobs.new_job(p, "InitialModel", ins, dict(keep_duplicates=keep))
    for mid, parents in zip(mids, uid.reshape(-1, 50)):
        copies = np.tile([0, 1], 50)
        xy = np.column_stack((np.repeat(xs, 2) + copies * 20., np.full(100, 400.)))
        p.add_particles(sub, mid, xy, rng.normal(size=(100, BOX, BOX)).astype(np.float32), APIX,
                        uid=np.repeat(parents, 2), columns=dict(copy=copies, score=np.ones(100)))
    p.consolidate(sub)
    p.set_status(sub, "finished", dict(images=400, particles=200, copies=2))
    assert COPIES in jobs.check_job(p, "InitialModel", ins)["error"]
    monkeypatch.setattr(jobs_initial, "session_3d", lambda p, job, src, *a: (None, src, None))

    def stop(src, *a, dedup, half_of, **kw):
        rows = np.arange(src.N)
        rows = rows[dedup(np.zeros((src.N, 2)), np.ones(src.N), rows)]
        # Repeat the default refinement split, as in test_initial_model_keeps_parent_copies_in_one_half.
        assert half_of is None
        half = torch.randperm(len(rows), generator=torch.Generator().manual_seed(1)) % 2
        leaks = validation.split_leaks(src, rows, half)["particles"]
        pytest.fail(f"SGD received {src.N} images, {len(rows)} after dedup, {leaks} parents in both halves")

    monkeypatch.setattr(sgd3d, "run_particles", stop)
    with pytest.raises(ValueError, match=COPIES):
        jobs_initial._initial_model_from_particles(p, j, jobs.settings_of(j, jobs.InitialModelSettings), lambda *a: None)


def test_r4_join_checks_contradictory_2d_classes(join_data):
    p = join_data["prj"]
    ins = dict(class2d=[join_data["s2a"].id, join_data["s2b"].id])
    st = dict(classes=[2])
    with pytest.raises(ValueError, match="joins the classes"):
        jobs.new_job(p, "InitialModel", ins, st)
    assert not jobs.check_job(p, "InitialModel", ins, st)["ok"]


@pytest.mark.xfail(strict=True, reason=PRE_EXISTING)
def test_r4_join_preflight_uses_actual_start(data_with_stacks):
    p, ex, uid = (data_with_stacks[k] for k in ("prj", "ex", "uid"))
    c = p.new_job("Class2D", dict(particles=ex.id), [ex], "c")
    p.set_status(c, "finished", dict(particles=len(uid), classes=5))
    sel = p.select(c, uid[:10], "sel")
    ins, st = dict(class2d=[sel.id, ex.id]), dict(start="classes")
    with pytest.raises(ValueError, match="no 2D classes"):
        jobs.new_job(p, "InitialModel", ins, st)
    assert not jobs.check_job(p, "InitialModel", ins, st)["ok"]


def test_r4_latest_false_as_text(tmp_path):
    from celeris import api
    p = Project(str(tmp_path / "api"))
    ex = p.new_job("Extract", {}, [], "images")
    p.set_status(ex, "finished", dict(particles=1000))
    prj = api.Project(p.root)
    assert prj.check("InitialModel", class2d=ex.id, start_check="false")["ok"]
    assert prj.check("InitialModel", class2d="latest", start_check=False)["ok"]
    out = prj.check("InitialModel", class2d="latest", start_check="false")
    assert out["ok"], out["error"]


def test_r4_pose_only_selection_has_one_image_per_parent(tmp_path, monkeypatch):
    """The class contains one pose per parent. Its actual images live in an unexpanded Extract."""
    p = Project(str(tmp_path / "poses"))
    mc, mids = _movies(p, tmp_path, "m", 4)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 60 * np.arange(50), np.random.default_rng(4))
    q = p.new_job("Class3D", dict(particles=ex.id, sym_expand="C2", n_classes=2), [ex], "classes")
    copy = np.tile([0, 1], len(uid))
    p.table(q, "particles").write(dict(uid=np.repeat(uid, 2), cls=copy, copy=copy), np.repeat(mids, 100))
    p.set_status(q, "finished", dict(particles=400, images=200, classes=2))
    sel = jobs.select_classes(p, q, [2])
    source = jobs.particle_source(p, sel.id)
    assert source.N == source.parts.celUid.nunique() == 200 and "celCopy" not in source.parts
    src, rows, _ = _before_sgd(p, sel.id, monkeypatch)
    np.testing.assert_array_equal(np.sort(src.parts.celUid.iloc[rows]), np.sort(uid))


# Group 4 (second reviewer). A whole alignment job chosen while it is still queued, with no cap reached.
@pytest.mark.parametrize("search", [None, True, False])
def test_r4b_queued_alignment_uncapped_child_reads_alignment_particles(tmp_path, monkeypatch, search):
    """Refine3D (queued, will hold 300 of the extraction's 600) -> InitialModel (default cap, not reached) -> Refine3D
    queued on the model before either ran. The child must refine the 300 particles the model was given, never the
    extraction's 600 (the 300 the upstream refinement never had would come back)."""
    from test_initial_model_all_particles import _rows
    p = Project(str(tmp_path / "queued_uncapped"))
    mc, mids = _movies(p, tmp_path, "m", 6)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    movie = np.repeat(mids, 100)
    q = p.new_job("Refine3D", dict(particles=ex.id), [ex], "pending")
    p.set_status(q, "queued")
    j = jobs.new_job(p, "InitialModel", dict(class2d=q.id))
    p.set_status(j, "queued")
    st = {} if search is None else dict(search_new=search)
    r = jobs.new_job(p, "Refine3D", dict(particles=j.id), st)
    _r3_finish_model(p, q, uid[1::2], movie[1::2])
    np.save(j.out(jobs_initial.INPUT_UIDS), np.unique(uid[1::2]))     # (every run from particles writes it)
    _r3_finish_model(p, j, uid[1::2], movie[1::2])
    late = jobs.new_job(p, "Refine3D", dict(particles=j.id), st)
    np.testing.assert_array_equal(_rows(p, late, monkeypatch)[0], np.sort(uid[1::2]))
    np.testing.assert_array_equal(_rows(p, r, monkeypatch)[0], np.sort(uid[1::2]))


def test_r4b_change_input_of_model_on_two_3d_classes(P):
    """InitialModel on a whole HeteroRefine with classes [1, 2] in its settings (check_made accepts a list of 3D
    classes), queued; its input changed to the Extract. _input_plan writes the old scope as "het:1,2", which parse_ref
    refuses."""
    p, h = P["prj"], P["het"]
    j = jobs.new_job(p, "InitialModel", dict(class2d=h.id), dict(classes=[1, 2]))
    assert list(j.params["classes"]) == [1, 2]
    p.set_status(j, "queued")
    new = scheduler.change_inputs(p, j, dict(class2d=P["ex"].id))
    assert new.params["class2d"] == P["ex"].id and not new.params.get("classes")


def test_r4b_edit_settings_of_model_on_two_3d_classes(P):
    p, h = P["prj"], P["het"]
    j = jobs.new_job(p, "InitialModel", dict(class2d=h.id), dict(classes=[1, 2]))
    p.set_status(j, "queued")
    out = scheduler.edit_job(p, j, settings=dict(sym="C2"))
    assert out.params["sym"] == "C2" and list(out.params["classes"]) == [1, 2]


@pytest.mark.parametrize("ref", ["class", "whole_localrefine"])
def test_r4b_expanded_poses_over_single_images_are_taken(tmp_path, monkeypatch, ref):
    """A finished classification / refinement of symmetry copies whose images are an ordinary extraction (one image
    per particle): the ab initio reads each uid once from the Extract (particle_source: np.unique), so the rule
    "any finished particle job, or one class of it" holds. The branch refuses both as "copies of each particle's
    image"."""
    p = Project(str(tmp_path / "expanded_poses"))
    mc, mids = _movies(p, tmp_path, "m", 4)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 60 * np.arange(50), np.random.default_rng(4))
    copy = np.tile([0, 1], len(uid))
    if ref == "class":
        q = p.new_job("Class3D", dict(particles=ex.id, sym_expand="C2", n_classes=2), [ex], "classes")
        p.table(q, "particles").write(dict(uid=np.repeat(uid, 2), cls=copy, copy=copy), np.repeat(mids, 100))
        p.set_status(q, "finished", dict(particles=400, images=200, classes=2))
        r = f"{q.id}:2"
    else:
        sx = p.new_job("SymExpand", dict(particles=ex.id, sym="C2"), [ex], "sx")
        p.set_status(sx, "finished", dict(particles=200, rows=400, copies=2))
        q = p.new_job("LocalRefine", dict(particles=ex.id, poses=sx.id), [ex, sx], "local")
        z = np.zeros(400, np.float32)
        p.table(q, "particles").write(dict(uid=np.repeat(uid, 2), copy=copy, rot=z, tilt=z, psi=z, shift_x_a=z,
                                           shift_y_a=z, half=np.repeat(np.arange(200) % 2, 2)), np.repeat(mids, 100))
        p.set_status(q, "finished", dict(particles=400))
        r = q.id
    out = jobs.check_job(p, "InitialModel", dict(class2d=r))
    assert out["ok"], out["error"]
    src, rows, _ = _before_sgd(p, r, monkeypatch)
    got = src.parts.celUid.iloc[rows].to_numpy()
    assert len(got) == len(np.unique(got)) == 200
