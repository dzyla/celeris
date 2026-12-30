# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Issues found by an end-to-end beta-gal run through the dashboard: one resolution in the job list (the corrected
masked FSC); an InitialModel made from a Select run again keeps the Select as its input; no local resolution for a
map at its Nyquist; Import / Select / movie jobs record their run time; run-log times carry their UTC offset (CPU)."""
import json
import os
import re
import time

import numpy as np
import pytest

from celeris import jobs, jobspec
from celeris.project import Project


def test_key_numbers_show_the_corrected_masked_resolution():
    s = dict(resolution_a=10.4, resolution_solvent_mask_a=9.46, sym="C1")
    assert jobspec.key_of("InitialModel", s).startswith("9.46 Å C1")
    assert jobspec.key_of("Refine3D", dict(resolution_a=5.24, resolution_solvent_mask_a=4.76, sym="D2")).startswith(
        "4.76 Å D2")
    assert jobspec.key_of("Refine3D", dict(resolution_a=3.1, sym="C1")).startswith("3.10 Å")     # older summaries


def test_initial_model_from_a_select_reruns_from_the_select(tmp_path):
    from celeris.scheduler import change_inputs, queue_rerun
    p = Project(str(tmp_path / "p"))
    c = p.new_job("Class2D", dict(particles=1, n_classes=4), [], "K4")
    p.set_status(c, "finished", dict(particles=7384, classes=4))
    sel = p.new_job("Select", dict(source=c.id, classes=[1, 3], particles=5802), [c], "2cls")
    p.set_status(sel, "finished", dict(particles=5802, source=c.name))
    im = jobs.new_job(p, "InitialModel", {"class2d": sel.id}, {})
    assert im.inputs == [sel.id] and im.params["select"] == sel.id and im.params["class2d"] == c.id
    sp = jobs.registry()["InitialModel"]
    assert jobspec.input_refs(sp, im.params) == [sel.id]
    again = queue_rerun(p, im)
    assert again.inputs == [sel.id] and again.params["select"] == sel.id, (again.inputs, again.params)
    assert change_inputs(p, again, {"class2d": sel.id}).id == again.id          # the same input: nothing to change


def _halves(b=48, apix=2.0, res_a=0.0, seed=0):
    """Two half maps of a blob particle: the same signal up to res_a (0: Nyquist) plus a little independent noise."""
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[:b, :b, :b] - b // 2
    v = np.zeros((b, b, b))
    for _ in range(40):
        c = rng.uniform(-9, 9, 3)
        v += np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / 2.0)
    v += 0.3 * rng.normal(size=v.shape) * (np.sqrt(x ** 2 + y ** 2 + z ** 2) < 12)    # detail up to Nyquist
    if res_a:
        k = np.sqrt(sum(f ** 2 for f in np.meshgrid(*[np.fft.fftfreq(b)] * 3, indexing="ij"))) / apix
        v = np.real(np.fft.ifftn(np.fft.fftn(v) * np.exp(-(k * res_a) ** 2 * 2)))
    n = 0.02 * v.std()
    return [(v + n * rng.normal(size=v.shape)).astype(np.float32) for _ in range(2)]


def _sharpen(tmp_path, res_a):
    from celeris import sharpen
    p = Project(str(tmp_path / f"p{res_a:g}"))
    rj = p.new_job("Refine3D", {}, [], "r")
    for k, h in enumerate(_halves(res_a=res_a), 1):
        p.write_mrc(rj.out(f"half{k}_unfil.mrc"), h, 2.0, "float32")
    lines = []
    s = sharpen.SharpenSettings(mask="auto", local_res=True)
    summ = sharpen.sharpen_maps(p, p.job(rj.id), s, sharpen._InJob(p.job(rj.id)), log=lambda *a: lines.append(" ".join(map(str, a))))
    return summ, lines


def test_no_local_resolution_at_nyquist(tmp_path):
    """A map whose corrected FSC never falls below 0.143 before Nyquist: every voxel would read Nyquist, skipped."""
    summ, lines = _sharpen(tmp_path, 0.0)
    assert summ["resolution_a"] <= 1.1 * 4.0, summ["resolution_a"]
    assert "local_resolution" not in summ and any("local resolution skipped" in x for x in lines), lines


def test_local_resolution_near_nyquist(tmp_path):
    """A map within 1.1 x its Nyquist whose FSC does cross 0.143 (a refinement of a binned box: 3.56 A at Nyquist 3.46
    A) gets a local resolution; the values within 1.1 x Nyquist are bounds, counted and warned about (not
    skipped)."""
    from celeris import sharpen
    b = 48
    v = _halves()[0].astype(np.float64)
    k = np.sqrt(sum(f ** 2 for f in np.meshgrid(*[np.fft.fftfreq(b)] * 3, indexing="ij"))) * b
    rng = np.random.default_rng(3)
    p = Project(str(tmp_path / "near"))
    rj = p.new_job("Refine3D", {}, [], "r")
    for i in (1, 2):                                  # independent noise in the last shells only: crossing at ~22
        n = np.real(np.fft.ifftn(np.fft.fftn(rng.normal(size=v.shape)) * (k > 22.5)))
        p.write_mrc(rj.out(f"half{i}_unfil.mrc"), (v + 5 * v.std() * n / n.std()).astype(np.float32), 2.0, "float32")
    lines = []
    summ = sharpen.sharpen_maps(p, p.job(rj.id), sharpen.SharpenSettings(mask="auto", local_res=True),
                                sharpen._InJob(p.job(rj.id)), log=lambda *a: lines.append(" ".join(map(str, a))))
    assert 4.0 < summ["resolution_a"] <= sharpen.LOCALRES_NYQUIST * 4.0, summ["resolution_a"]
    lr = summ["local_resolution"]
    assert lr["assessed"] and lr["nyquist_bound_a"] == pytest.approx(4.4) and 0.05 < lr["at_bound"] <= 1, lr
    assert lr["median_a"] >= 4.0 and p.job(rj.id).find("localres.mrc") and p.job(rj.id).find("localres_filtered.mrc")
    assert any("are bounds" in w for w in summ["warnings"]), summ["warnings"]
    assert not any("skipped" in x for x in lines)
    assert sharpen.localres_measurable([1.0, 0.9, 0.1]) and not sharpen.localres_measurable([1.0, 0.9, 0.5])
    assert not sharpen.localres_measurable([1.0, 0.9, float("nan"), 0.0])      # past the content: not a crossing


def test_import_select_and_movie_jobs_record_their_run_time(tmp_path):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    rng = np.random.default_rng(0)
    movies = []
    for i in range(2):
        f = tmp_path / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rng.bytes(4096))
        movies.append(str(f))
    p = Project(str(tmp_path / "p"))
    imp = p.import_movies(movies)
    assert isinstance(p.summary_of(imp).get("seconds"), float)
    mc = pl.motion_job(p, imp, pl.MotionSettings(apix=1.0, dose_total=40, figures="none"))
    p.set_status(mc, "running")                                   # as the queue starts it (run_started)
    for mid in p.movies()["id"]:
        img = rng.normal(size=(256, 256)).astype(np.float32)
        path = mc.per_movie("Micrographs", p.movie(mid), ".mrc")
        p.write_mrc(path, img, 1.0, "float16")
        p.add_micrograph(mc, mid, path, 1.0, img.shape, pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
    pl.finish(p, mc)
    assert isinstance(p.summary_of(mc).get("seconds"), float)
    ex = p.new_job("Extract", {}, [mc], "x")                      # a particle table to select from
    uids = np.arange(1, 11, dtype=np.int64)
    p.table(ex, "particles").write(dict(uid=uids), np.ones(10, np.uint32))
    sel = p.select(ex, uids[:6], rejected=uids[6:])
    assert isinstance(p.summary_of(sel).get("seconds"), float)


def test_run_log_times_are_plain_local_time(tmp_path):
    from celeris.project import log_stamp, run_log
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", log_stamp())
    p = Project(str(tmp_path / "p"))
    j = p.new_job("Sharpen", {}, [], "t")
    with run_log([j], log=lambda *a: None) as lg:
        lg("hello")
    first = open(p.job(j.id).log_path, encoding="utf-8").read().splitlines()[0]
    assert re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d started", first), first
    assert os.path.getsize(p.job(j.id).log_path) > 0


def test_run_log_names_the_host_and_the_gpus(tmp_path, monkeypatch):
    """The run log says where the job ran: host (started line) and the GPUs its process sees, with the cluster lane
    when it ran on one."""
    import socket
    from celeris.project import run_log
    p = Project(str(tmp_path / "p"))
    j = p.new_job("Sharpen", dict(lane=dict(name="gpu-lane"), run_device="cluster"), [], "t")
    with run_log([j], log=lambda *a: None):
        pass
    lines = open(p.job(j.id).log_path, encoding="utf-8").read().splitlines()
    assert f"on {socket.gethostname()})" in lines[0]
    gl = next(ln for ln in lines if " GPUs: " in ln)
    assert "(cluster lane gpu-lane)" in gl, gl


def test_local_resolution_below_nyquist(tmp_path):
    summ, lines = _sharpen(tmp_path, 10.0)
    assert summ["resolution_a"] > 1.1 * 4.0 and "local_resolution" in summ, (summ["resolution_a"], lines)


def test_a_stopped_job_runs_again_as_itself(tmp_path):
    """Restart / Change settings of a stopped or failed job nothing used: the same job (number, inputs, label, the jobs
    queued on it), its last run's files in Trash/<name>_run1, new settings in place; a job whose output another job
    used is copied instead, and a movie job is refused (it resumes)."""
    from celeris import scheduler
    p = Project(str(tmp_path / "p"))
    c = p.new_job("Class2D", dict(particles=1, n_classes=4), [], "K4")
    p.set_status(c, "finished", dict(particles=7384, classes=4))
    r = jobs.new_job(p, "InitialModel", {"class2d": c.id}, {}, label="mine")
    p.update_params(r, run_pid=999999999)                       # (a process long gone)
    with open(os.path.join(r.path, "half1_unfil.mrc"), "w", encoding="utf-8") as f:
        f.write("x")
    os.makedirs(r.data_path, exist_ok=True)
    p.set_status(r, "cancelled", dict(error="stopped", resolution_a=8.0))
    after = p.new_job("Refine3D", dict(particles=r.id), [r])    # queued on it: stays queued on the same job
    p.set_status(after, "queued")
    assert scheduler.replace_refusal(p, p.job(r.id)) is None
    again = scheduler.queue_rerun(p, r.id)
    assert (again.id, again.name, again.status, again.inputs, again.label) == (r.id, r.name, "queued", r.inputs, "mine")
    assert not os.path.exists(os.path.join(again.path, "half1_unfil.mrc"))
    assert os.path.exists(os.path.join(p.root, "Trash", f"{r.name}_run1", "job", "half1_unfil.mrc"))
    assert p.summary_of(again) == {} and os.path.exists(os.path.join(again.path, "job.json"))
    assert p.job(after.id).inputs == [r.id]
    # stopped again, new settings: in place, queued, the second run's files in _run2
    p.set_status(p.job(r.id), "failed", dict(error="out of memory"))
    j = scheduler.change_settings(p, r.id, dict(sym="D2"))
    assert (j.id, j.status, j.params["sym"]) == (r.id, "queued", "D2")
    assert os.path.isdir(os.path.join(p.root, "Trash", f"{r.name}_run2"))
    # used by a finished job: copied, the old one stays
    p.set_status(p.job(r.id), "cancelled", {})
    p.set_status(p.job(after.id), "finished", {})
    assert "used what" in scheduler.replace_refusal(p, p.job(r.id))
    c = scheduler.change_settings(p, r.id, dict(sym="C1"))      # (new settings: a new job, as edit_job makes one)
    assert c.id != r.id and c.params["sym"] == "C1" and p.job(r.id).params["sym"] == "D2"
    assert p.job(r.id).status == "cancelled"
    new = scheduler.queue_rerun(p, r.id)
    assert new.id != r.id and p.job(r.id).status == "cancelled"
    # a movie job resumes, never cleared
    m = p.new_job("MotionCtf", dict(), [])
    p.set_status(m, "cancelled", {})
    assert "resume" in scheduler.replace_refusal(p, m)


def test_a_job_marked_running_whose_start_failed_can_be_stopped_and_is_reaped(tmp_path, monkeypatch):
    """scheduler.start marks a job running under its own pid before the job's process exists; a start that failed in
    between (Windows refused a rename of JOBS.md) left the job "running" under the dashboard's pid: Stop refused it
    ("runs inside the dashboard") and reap_stale skipped it (that pid lives). Now Stop marks it, reap_stale fails it
    after a minute, and a job this process really runs is still refused / left alone."""
    import time
    from celeris import scheduler
    p = Project(str(tmp_path / "p"))
    ghost = p.new_job("Sharpen", {}, [], "ghost")
    p.set_status(ghost, "running", pid=os.getpid())
    p.update_params(ghost, run_started=time.time() - 120)      # (set_status running starts its clock)
    assert p.job(ghost.id).params["run_pid"] == os.getpid() and p.is_running(p.job(ghost.id))   # the pid lives
    assert scheduler.stop(p, ghost.id).status == "cancelled"
    assert "never started" in p.summary_of(p.job(ghost.id))["error"]

    ghost2 = p.new_job("Sharpen", {}, [], "ghost2")
    p.set_status(ghost2, "running", pid=os.getpid())
    p.update_params(ghost2, run_started=time.time() - 120)      # (set_status running starts its clock)
    inside = p.new_job("Sharpen", {}, [], "inside")
    p.set_status(inside, "running", pid=os.getpid())
    p.update_params(inside, run_started=time.time() - 120)      # (set_status running starts its clock)
    fresh = p.new_job("Sharpen", {}, [], "fresh")               # marked a moment ago: its process may be starting
    p.update_params(fresh, run_started=time.time())
    p.set_status(fresh, "running", pid=os.getpid())
    on_cluster = p.new_job("Extract", {}, [], "lsf")            # submitted to a cluster lane by this dashboard: its
    p.set_status(on_cluster, "running", pid=os.getpid())        # pid, but cluster.poll follows it (a cluster Extract was
    p.update_params(on_cluster, run_started=time.time() - 600, run_device="cluster", cluster_lane="lsf")  # reaped)
    monkeypatch.setattr(scheduler, "_RUNNING_HERE", {scheduler._here_key(p, inside.id)})
    assert p.reap_stale() == [p.job(ghost2.id).name]
    assert p.job(on_cluster.id).status == "running"
    assert p.job(ghost2.id).status == "failed" and "never started" in p.summary_of(p.job(ghost2.id))["error"]
    assert p.job(inside.id).status == "running" and p.job(fresh.id).status == "running"
    try:
        scheduler.stop(p, inside.id)
        raise AssertionError("a job run inside this process was stopped from it")
    except ValueError as e:
        assert "inside the dashboard" in str(e)


def test_finishing_keeps_parameters_the_run_recorded(tmp_path):
    """set_status(finished) with the Job object the run started with wrote its whole parameters back: what the run had
    recorded since through another object (a Pick job's chosen blob_shape and shape_votes) went back to the old values."""
    p = Project(str(tmp_path / "p"))
    j = p.new_job("Pick", dict(blob_shape="auto"), [], "x")
    p.set_status(j, "running")
    p.update_params(p.job(j.id), shape_votes={"disk 0.4": 8}, blob_shape="disk 0.4")     # (pipeline._vote_shape)
    p.set_status(j, "finished", dict(seconds=1.0))                                           # j: the stale object
    now = p.job(j.id).params
    assert now["blob_shape"] == "disk 0.4" and now["shape_votes"] == {"disk 0.4": 8}
    assert now["run_finished"] >= now["run_started"]
    assert j.params["blob_shape"] == "disk 0.4"                       # the caller's object is the catalog's afterwards


@pytest.mark.parametrize("change", ["gpu_params", "lane", "follow"])
def test_queued_job_changes_refused_once_the_queue_started_it(tmp_path, monkeypatch, change):
    """change_gpu_params / change_lane / change_follow must not read the job and then write its whole parameters:
    a queue that claimed it in between (run_pid, run_host) would be erased - the reaper then reads a live job as dead -
    and the running job gets a setting it did not start with. Only their keys, in a statement that requires the job
    still queued / waiting (as change_settings)."""
    from celeris import scheduler as sc
    p = Project(str(tmp_path / "p"))
    j = p.new_job("Pick", dict(micrographs=1), [], "x")
    p.set_status(j, "queued")
    real, seen = p.job, []

    def read_then_claimed(ref):
        out = real(ref)
        if not seen:                                # the queue claims the job right after the change read it
            seen.append(1)
            assert sc._claim(p, out)
        return out
    monkeypatch.setattr(p, "job", read_then_claimed)
    call = dict(gpu_params=lambda: sc.change_gpu_params(p, j.id, {"jobs_per_gpu": 3}),
                lane=lambda: sc.change_lane(p, j.id, "local"),
                follow=lambda: sc.change_follow(p, j.id, True))[change]
    with pytest.raises(ValueError, match="running"):
        call()
    now = real(j.id)
    assert now.status == "running" and now.params.get("run_pid") == os.getpid(), now.params
    assert "jobs_per_gpu" not in now.params and "follow" not in now.params and "lane" not in now.params

    q = p.new_job("Pick", dict(micrographs=1), [], "y")      # not started: the change is written, its key only
    p.set_status(q, "queued")
    p.set_params(q, other=5)
    sc.change_follow(p, q.id, True)
    sc.change_gpu_params(p, q.id, {"jobs_per_gpu": 2})
    assert real(q.id).params["follow"] is True and real(q.id).params["jobs_per_gpu"] == 2
    assert real(q.id).params["other"] == 5


def _failed_refine(P, label=""):
    """A Refine3D on fidelity_project's Refine3D r3 (its particles and poses) that ran, wrote a file, and failed."""
    prj = P["prj"]
    r = jobs.new_job(prj, "Refine3D", {"particles": P["r3"].id}, {}, label=label)
    prj.update_params(r, run_pid=999999999)                     # (a process long gone)
    with open(os.path.join(r.path, "half1_unfil.mrc"), "w", encoding="utf-8") as f:
        f.write("x")
    os.makedirs(r.data_path, exist_ok=True)
    prj.set_status(r, "failed", dict(error="none of the particles have poses"))
    return prj.job(r.id)


def test_edit_and_restart_changes_the_inputs_of_a_stopped_job(tmp_path):
    """Edit and restart of a failed job with new inputs (scheduler.edit_job, the form's /api/project/edit): run again as
    itself - same number, the jobs queued on it still on it, the last run in Trash/<name>_run1 - with the inputs given,
    resolved as a new job's (jobinputs.apply: "job:class" -> poses + classes), the settings given with them, a default
    label naming the new input; nothing changes when the make fails after the run was cleared."""
    from fidelity_project import build
    from celeris import scheduler
    P = build(tmp_path / "p")
    prj = P["prj"]
    r = _failed_refine(P)
    prj.update_params(r, fsc_bridge_rule=1, fsc_leakage=0)           # (rules of an older job: kept)
    r = prj.job(r.id)
    assert r.params["poses"] == P["r3"].id and str(P["sel"].id).zfill(3) in r.name
    after = prj.new_job("Sharpen", dict(refine=r.id), [r], "after")       # queued on it: stays on it
    prj.set_status(after, "queued")
    j = scheduler.edit_job(prj, r.id, inputs={"particles": P["sel3"].id, "poses": ""},      # a 3D class's Select, poses
                           settings={"sym": "C2"})                                        # from it (the form's "none")
    assert (j.id, j.status, j.type) == (r.id, "queued", "Refine3D")
    assert j.params["particles"] == P["sel3"].id and j.params["poses"] == P["c3"].id and not j.params.get("classes")
    assert j.params["sym"] == "C2" and P["sel3"].id in j.inputs
    assert str(P["sel3"].id).zfill(3) in j.name and j.name != r.name and os.path.isdir(j.path)    # (default label)
    assert not os.path.exists(os.path.join(j.path, "half1_unfil.mrc")) and not os.path.exists(j.data_path)
    assert os.path.exists(os.path.join(prj.root, "Trash", f"{r.name}_run1", "job", "half1_unfil.mrc"))
    assert prj.job(after.id).inputs == [r.id] and prj.job(after.id).status == "queued"
    assert prj.jobs()["id"].max() == after.id                      # no job made beside it
    # what the form shows is what runs: the job made new on these inputs (its reference kept) has the same parameters
    fresh = jobs.new_job(prj, "Refine3D", {"particles": P["sel3"].id, "reference": P["r3"].id}, {"sym": "C2"})
    skip = {"run_pid", "run_host", "run_proc", "requested_by", "fsc_bridge_rule", "fsc_leakage", "fsc_relion"}
    assert {k: v for k, v in j.params.items() if k not in skip} == {k: v for k, v in fresh.params.items() if k not in skip}
    assert (j.params["fsc_bridge_rule"], j.params["fsc_leakage"]) == (1, 0) != (fresh.params["fsc_bridge_rule"], fresh.params["fsc_leakage"])
    assert j.inputs == fresh.inputs


def test_edit_and_restart_refused_after_the_clear_puts_the_job_back(tmp_path, monkeypatch):
    from fidelity_project import build
    from celeris import scheduler
    P = build(tmp_path / "p")
    prj = P["prj"]
    r = _failed_refine(P, label="mine")
    with pytest.raises(ValueError):                                # refused by the checks: nothing touched
        scheduler.edit_job(prj, r.id, inputs={"particles": P["mask"].id})
    assert not os.path.exists(os.path.join(prj.root, "Trash", f"{r.name}_run1"))

    def boom(*a, **k):
        raise RuntimeError("make failed")
    monkeypatch.setattr(jobs, "_new_job", boom)                    # (after clear_run: the make itself fails)
    with pytest.raises(ValueError, match="make failed"):
        scheduler.edit_job(prj, r.id, inputs={"particles": f"{P['c3'].id}:2"})
    back = prj.job(r.id)
    assert (back.name, back.status, back.inputs, back.params["poses"]) == (r.name, "failed", r.inputs, P["r3"].id)
    assert os.path.exists(os.path.join(back.path, "half1_unfil.mrc")) and os.path.isdir(back.data_path)
    assert prj.summary_of(back).get("error") == "none of the particles have poses"


def test_edit_with_new_inputs_of_a_used_failed_job_makes_a_new_job(tmp_path):
    """A stopped / failed job whose output a finished job used is not cleared: new inputs make a new job (as Duplicate
    and run), the old one stays as it was; change_inputs on a failed job goes the same way."""
    from fidelity_project import build
    from celeris import scheduler
    P = build(tmp_path / "p")
    prj = P["prj"]
    r = _failed_refine(P)
    used = prj.new_job("Sharpen", dict(refine=r.id), [r], "used")
    prj.set_status(used, "finished", {})
    assert "used what" in scheduler.replace_refusal(prj, r)
    n = scheduler.change_inputs(prj, r.id, {"particles": f"{P['c3'].id}:2"})
    assert n.id > used.id and n.status == "queued" and n.params["poses"] == P["c3"].id and n.params["classes"] == [2]
    old = prj.job(r.id)
    assert (old.status, old.inputs, old.name) == ("failed", r.inputs, r.name)
    assert os.path.exists(os.path.join(old.path, "half1_unfil.mrc"))


def test_edit_of_a_failed_job_with_jobs_derived_from_it_makes_a_new_job(tmp_path):
    """Jobs queued on a failed job (or failed for it) that took values from its inputs when they were made - a
    CtfRefine on it names its particles' extraction and Select, a Refine3D at its poses its particles - would run on
    the old inputs at poses found on the new ones if it ran again as itself with new inputs: the edit makes a new job,
    the old one and the jobs on it stay as they were. A job naming only it (a Sharpen) does not stop it."""
    from fidelity_project import build
    from celeris import ctfrefine, scheduler
    P = build(tmp_path / "p")
    prj = P["prj"]
    r = _failed_refine(P)
    sh = prj.new_job("Sharpen", dict(refine=r.id), [r], "after")
    prj.set_status(sh, "queued")
    assert scheduler._derived_from(prj, r) == []
    ct = prj.new_job("CtfRefine", dict(refine=r.id, particles=P["ex"].id, select=P["sel"].id), [r, P["sel"]], "ctf")
    prj.set_status(ct, "queued")
    on = jobs.new_job(prj, "Refine3D", {"particles": r.id}, {}, label="on")
    assert on.params["particles"] == P["sel"].id and on.params["poses"] == r.id
    prj.set_status(on, "failed", dict(error=f"input {r.name} did not finish"))
    assert [d.id for d in scheduler._derived_from(prj, r)] == [ct.id, on.id]
    before = {d.id: (prj.job(d.id).params, prj.job(d.id).inputs, prj.job(d.id).status) for d in (sh, ct, on)}
    problems, notes = [], []
    n = scheduler.edit_job(prj, r.id, inputs={"particles": P["sel3"].id, "poses": ""}, problems=problems, notes=notes)
    assert n.id != r.id and n.status == "queued" and n.params["particles"] == P["sel3"].id
    assert problems == [] and len(notes) == 1 and all(x.name in notes[0] for x in (ct, on, r))
    old = prj.job(r.id)
    assert (old.status, old.inputs, old.name) == ("failed", r.inputs, r.name)
    assert os.path.exists(os.path.join(old.path, "half1_unfil.mrc"))
    assert {d: (prj.job(d).params, prj.job(d).inputs, prj.job(d).status) for d in before} == before


def test_edit_undone_when_putting_the_row_back_fails_too(tmp_path, monkeypatch):
    """The undo of a refused in-place edit tries every step: its catalog row could not be put back, yet its last run
    comes back and it is failed again (not running under the dashboard's process), and the outside files the make
    registered as its settings' inputs are dropped."""
    from fidelity_project import build
    from celeris import integrity, project as project_mod, scheduler
    P = build(tmp_path / "p")
    prj = P["prj"]
    r = _failed_refine(P, label="mine")
    outside = tmp_path / "outside_mask.mrc"
    outside.write_bytes(b"x")
    monkeypatch.setattr(integrity, "param_inputs", lambda params, root: {"mask": str(outside)})

    def boom(*a, **k):
        raise RuntimeError("carry failed")

    def no_row(*a, **k):
        raise OSError("catalog busy")
    monkeypatch.setattr(scheduler, "_carry_run_params", boom)           # (after the make wrote its row)
    monkeypatch.setattr(project_mod.Project, "_put_row", no_row)
    with pytest.raises(ValueError, match="carry failed.*catalog busy"):
        scheduler.edit_job(prj, r.id, inputs={"particles": P["sel3"].id, "poses": ""})
    back = prj.job(r.id)
    assert back.status == "failed" and back.params["run_pid"] == 999999999
    assert os.path.exists(os.path.join(prj.job(r.id).path, "half1_unfil.mrc")) or os.path.exists(
        os.path.join(prj.root, "jobs", r.name, "half1_unfil.mrc"))
    assert scheduler._setting_files(prj, r.id) == set()


def test_jobs_sharing_a_mask_or_naming_a_path_are_not_derived(tmp_path):
    """A job after the edited one that names, besides it, a mask both use (kept by the edit), or a file path whose
    folders hold digits (.../data/012/mask.mrc: no job reference), took nothing from its inputs."""
    from fidelity_project import build
    from celeris import scheduler
    P = build(tmp_path / "p")
    prj = P["prj"]
    r = _failed_refine(P)
    mk = P["mask"]
    prj.update_params(r, mask=str(mk.id))
    with prj._db() as c:                                           # (a mask input: in its lineage)
        c.execute("UPDATE jobs SET inputs=? WHERE id=?", (json.dumps(r.inputs + [mk.id]), r.id))
    r = prj.job(r.id)
    assert mk.name in prj.lineage(r)
    a = prj.new_job("Sharpen", dict(refine=r.id, mask=str(mk.id)), [r, mk], "shared")
    path = os.path.join(prj.root, "data", f"{P['sel'].id:03d}", "mask.mrc")
    b = prj.new_job("Sharpen", dict(refine=r.id, mask=path), [r], "path")
    for d in (a, b):
        prj.set_status(d, "queued")
    want = {"particles": P["sel3"].id, "mask": str(mk.id)}
    assert scheduler._derived_from(prj, r, want) == []
    assert [d.id for d in scheduler._derived_from(prj, r, {"particles": P["sel3"].id})] == [a.id]   # (mask dropped)


def test_jobs_after_a_job_whose_particles_stay_are_not_derived(tmp_path):
    """Only the reference changes: a CtfRefine after the job names the extraction behind the job's kept Select - still
    the job's particles - so the job runs again as itself; a Select's "particles" (its particle count) names no job."""
    from fidelity_project import build
    from celeris import scheduler
    P = build(tmp_path / "p")
    prj = P["prj"]
    r = _failed_refine(P)
    ct = prj.new_job("CtfRefine", dict(refine=r.id, particles=P["ex"].id, select=P["sel"].id), [r, P["sel"]], "ctf")
    prj.set_status(ct, "queued")
    keep = dict(particles=r.params["particles"], poses=r.params.get("poses"), reference=P["sh"].id)
    assert scheduler._derived_from(prj, r, keep) == []
    assert [d.id for d in scheduler._derived_from(prj, r, dict(keep, particles=P["sel3"].id))] == [ct.id]
    s = prj.new_job("Select", dict(source=P["c3"].id, particles=P["ex"].id), [P["c3"]], "count")   # (a count equal
    assert P["ex"].id not in scheduler._jobs_named_by(prj, s)                                       # to a job number)


def test_a_job_keeps_its_fsc_leakage_when_made_again(tmp_path):
    """A job made with an earlier FSC leakage-correction version (fsc_leakage 1) keeps it when it is run again
    (jobs.rerun, scheduler.queue_rerun), restarted (restart_in_place) or made again with new inputs (edit_job: a queued
    job -> _remake, a failed one used by a finished job -> _restart_with_inputs' copy, a failed one nothing used ->
    _remake_in_place); a job made new gets today's (maputil.FSC_LEAKAGE, and RELION's correction reported beside it:
    fsc_relion maputil.RELION_CURVE), a copy the other's (a job without fsc_relion: 0). The two edit_job copies take
    new_job's bridge rule, as before (a job without fsc_bridge_rule is not given rule 1 there)."""
    from fidelity_project import build
    from celeris import maputil, scheduler
    P = build(tmp_path / "p")
    prj = P["prj"]
    old = dict(fsc_bridge_rule=1, fsc_leakage=1, fsc_relion=0)
    rules = lambda j: (prj.job(j.id).params["fsc_bridge_rule"], prj.job(j.id).params["fsc_leakage"],
                       prj.job(j.id).params["fsc_relion"])
    new_rule = maputil.BRIDGE_RULE
    fresh = jobs.new_job(prj, "Refine3D", {"particles": P["r3"].id}, {}).params
    assert (fresh["fsc_leakage"], fresh["fsc_relion"]) == (maputil.FSC_LEAKAGE, maputil.RELION_CURVE)
    # a queued job made again with new inputs (a new number)
    q = jobs.new_job(prj, "Refine3D", {"particles": P["r3"].id}, {}, label="queued")
    prj.update_params(q, **old)
    prj.set_status(prj.job(q.id), "queued")
    n = scheduler.edit_job(prj, q.id, inputs={"particles": P["sel3"].id, "poses": ""})
    assert n.id != q.id and rules(n) == (new_rule, 1, 0)
    # a failed job a finished job used: a copy with the new inputs
    r = _failed_refine(P, label="used")
    prj.update_params(r, **old)
    used = prj.new_job("Sharpen", dict(refine=r.id), [r], "user")
    prj.set_status(used, "finished")
    notes = []
    c = scheduler.edit_job(prj, r.id, inputs={"particles": P["sel3"].id, "poses": ""}, notes=notes)
    assert c.id != r.id and notes and rules(c) == (new_rule, 1, 0)
    # a failed job nothing used: made again as itself
    s = _failed_refine(P, label="alone")
    prj.update_params(s, **old)
    a = scheduler.edit_job(prj, s.id, inputs={"particles": P["sel3"].id, "poses": ""})
    assert a.id == s.id and rules(a) == (1, 1, 0)
    # run again: copies of a finished job, and a failed one restarted in place
    f = jobs.new_job(prj, "Refine3D", {"particles": P["r3"].id}, {}, label="done")
    prj.update_params(f, **old)
    prj.set_status(prj.job(f.id), "finished")
    j, _ = jobs.rerun(prj, f.id, log=lambda *a: None)
    assert j.id != f.id and rules(j) == (1, 1, 0)
    k = scheduler.queue_rerun(prj, f.id, queue=False)
    assert k.id != f.id and rules(k) == (1, 1, 0)
    t = _failed_refine(P, label="restart")
    prj.update_params(t, **old)
    t2 = scheduler.restart_in_place(prj, t.id, log=lambda *a: None)
    assert t2.id == t.id and rules(t2) == (1, 1, 0)


def test_version_from_the_source_tree_without_installed_metadata(tmp_path, monkeypatch):
    """The package run from a copy on PYTHONPATH (no installed metadata, no .git: a cluster lane's code copy) said
    "Celeris ?" in run logs and the report. project.code_version reads the version from the pyproject.toml beside the
    package then; another project's pyproject.toml there is not taken."""
    import importlib.metadata as md
    from celeris import project as pr

    def none(name):
        raise md.PackageNotFoundError(name)
    monkeypatch.setattr(md, "version", none)
    pr.code_version.cache_clear()                       # (cached per process)
    root = os.path.dirname(os.path.dirname(os.path.abspath(pr.__file__)))
    if not os.path.isfile(os.path.join(root, "pyproject.toml")):
        pytest.skip("an installed wheel: no source tree beside the package")
    want = re.search(r'(?m)^version\s*=\s*"([^"]+)"', open(os.path.join(root, "pyproject.toml"), encoding="utf-8").read()).group(1)
    assert pr.code_version()["version"] == want and pr.version_line().startswith(f"Celeris {want}")
    (tmp_path / "pyproject.toml").write_text('[build-system]\nversion = "9"\n[project]\nname = "other"\nversion = "1.2.3"\n', encoding="utf-8")
    assert pr._pyproject_version(str(tmp_path)) == ""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "celeris"\nversion = "1.2.3"\n[tool.x]\nversion = "7"\n', encoding="utf-8")
    assert pr._pyproject_version(str(tmp_path)) == "1.2.3" and pr._pyproject_version(str(tmp_path / "none")) == ""
    pr.code_version.cache_clear()                       # (the next caller reads the installed metadata again)


def test_version_of_a_checkout_updated_without_pip(monkeypatch):
    """A git install that updated itself (a fast-forward; pip runs again only when dependencies or scripts change)
    kept its editable metadata's old version, and run logs named that version next to the new commit (a release dry
    run). The checkout's pyproject.toml wins; without one beside the package (a wheel) the metadata is read."""
    import importlib.metadata as md
    from celeris import project as pr

    monkeypatch.setattr(md, "version", lambda name: "0.0.1-stale")
    root = os.path.dirname(os.path.dirname(os.path.abspath(pr.__file__)))
    want = pr._pyproject_version(root)
    pr.code_version.cache_clear()
    try:
        if want:                                        # (a checkout: the source tree's version, not the metadata's)
            assert pr.code_version()["version"] == want != "0.0.1-stale"
        monkeypatch.setattr(pr, "_pyproject_version", lambda folder: "")    # (a wheel: no pyproject.toml beside it)
        pr.code_version.cache_clear()
        assert pr.code_version()["version"] == "0.0.1-stale"
        assert pr.version_line().startswith("Celeris 0.0.1-stale")
    finally:
        pr.code_version.cache_clear()


@pytest.mark.parametrize("where", ["settings", "after"])
def test_change_settings_refused_after_the_clear_puts_the_run_back(tmp_path, monkeypatch, where):
    """change_settings of a failed job cleared its last run to the Trash
    (restart_in_place) and then wrote the settings, renamed, queued - with no undo: a catalog write refused there (busy
    past BUSY_S) left the job failed with an empty folder, its run in Trash/<name>_run1 and, when the settings had been
    written, new settings beside no run. Now the row and the run go back, as _remake_in_place's do."""
    import sqlite3
    from fidelity_project import build
    from celeris import scheduler
    P = build(tmp_path / "p")
    prj = P["prj"]
    r = _failed_refine(P, label="mine")
    before = dict(prj.job(r.id).params)
    real_set, real_queue = Project.set_params, Project.set_status

    def set_params(self, job, _audit=None, _when=None, **kw):
        if where == "settings" and _audit and _audit[0] == "job.settings_changed":
            raise sqlite3.OperationalError("database is locked")
        return real_set(self, job, _audit, _when, **kw)

    def set_status(self, job, status, *a, **k):
        if where == "after" and status == "queued":
            raise sqlite3.OperationalError("database is locked")
        return real_queue(self, job, status, *a, **k)
    monkeypatch.setattr(Project, "set_params", set_params)
    monkeypatch.setattr(Project, "set_status", set_status)
    with pytest.raises(Exception):
        scheduler.change_settings(prj, r.id, {"n_iter": 7})
    monkeypatch.undo()
    back = prj.job(r.id)
    assert back.status == "failed" and back.name == r.name
    assert os.path.exists(os.path.join(back.path, "half1_unfil.mrc")) and os.path.isdir(back.data_path)
    assert not os.path.exists(os.path.join(prj.root, "Trash", f"{r.name}_run1"))
    assert back.params.get("n_iter") == before.get("n_iter")
    assert prj.summary_of(back).get("error") == "none of the particles have poses"


def test_continue_does_not_queue_a_movie_job_another_request_started(tmp_path, monkeypatch):
    """Continue on a finished movie job (queue_rerun) checked is_running
    on the job as it read it, then wrote queued with no condition: a job another request had queued and the queue had
    started meanwhile was written queued over its run, and could be started a second time. Forced: the job is started
    between queue_rerun's read and its write."""
    from celeris import scheduler
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("MotionCtf", {}, [], "m")
    prj.set_status(prj.job(j.id), "finished", dict(micrographs=1))
    real = Project.is_running
    hit = []

    def is_running(self, job):
        if not hit and job.id == j.id:
            hit.append(1)
            other = Project(self.root)
            other.set_status(other.job(j.id), "running")      # another Continue, and the queue started it
        return real(self, job)
    monkeypatch.setattr(Project, "is_running", is_running)
    with pytest.raises(ValueError):
        scheduler.queue_rerun(prj, j.id)
    assert hit and prj.job(j.id).status == "running"


def test_a_movie_chain_starting_leaves_another_threads_movie_job_running(tmp_path, monkeypatch):
    """_not_mine (a movie chain starting in this process puts back in the
    queue the movie jobs marked running under this process's pid that it does not run) took a movie job another thread
    of the same process runs (api inline=True, run_job: _RUNNING_HERE) for a stale claim and queued it while it ran."""
    import socket
    from celeris import scheduler
    prj = Project(str(tmp_path / "p"))
    a = prj.new_job("MotionCtf", {}, [], "a")
    b = prj.new_job("MotionCtf", {}, [], "b")
    prj.set_status(prj.job(a.id), "running")
    prj.update_params(prj.job(a.id), run_pid=os.getpid(), run_host=socket.gethostname())
    key = scheduler._here_key(prj, a.id)
    monkeypatch.setattr(scheduler, "_RUNNING_HERE", {key})      # (another thread's run_job runs it)
    scheduler._not_mine(prj, [prj.job(b.id)], log=lambda *x: None)
    assert prj.job(a.id).status == "running"
    monkeypatch.setattr(scheduler, "_RUNNING_HERE", set())       # (a claim nobody here runs: queued again, as before)
    scheduler._not_mine(prj, [prj.job(b.id)], log=lambda *x: None)
    assert prj.job(a.id).status == "queued"


def test_a_restart_between_a_settings_change_s_clear_and_its_queueing_is_refused(tmp_path, monkeypatch):
    """If clear_run released its reservation when its moves were done, before Change settings wrote the settings and
    queued the job, a Restart there (another tab) could clear and queue the job, the queue claim it, and Change
    settings then write queued over the running job (a second worker into the same folder). The whole transition -
    clear, settings, queueing, undo - is under one reservation. Forced: the Restart
    and the claim run just after Change settings' clear."""
    from fidelity_project import build
    from celeris import scheduler
    P = build(tmp_path / "p")
    prj = P["prj"]
    r = _failed_refine(P, label="mine")
    real = Project.clear_run
    other = {}

    def clear_run(self, ref, reason="restart in place", **kw):
        dst = real(self, ref, reason, **kw)
        if not other:
            other["at"] = True
            try:
                scheduler.restart_in_place(Project(self.root), r.id, log=lambda *a: None)
                other["claimed"] = scheduler._claim(self, self.job(r.id))
            except ValueError as e:
                other["refused"] = str(e)
        return dst
    monkeypatch.setattr(Project, "clear_run", clear_run)
    try:
        scheduler.change_settings(prj, r.id, {"n_iter": 7})
    except ValueError:
        pass
    monkeypatch.undo()
    assert "refused" in other, f"a Restart went ahead inside a settings change: {other}"
    j = prj.job(r.id)
    assert j.status == "queued" and j.params.get("n_iter") == 7 and "clearing" not in j.params


def test_continue_on_a_dead_run_does_not_requeue_a_run_started_since(tmp_path, monkeypatch):
    """Continue on a movie job left "running" by a process that is gone passes its check; a write only over the status
    "running" would go over a run the reaper and Resume started meanwhile - "running" again, so the check holds. The
    write also needs the run it judged (run_pid, run_started)."""
    from celeris import scheduler
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "i")
    prj.set_status(imp, "finished", {})
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "m")
    prj.set_status(mc, "running", {}, pid=2 ** 22 + 4321)          # (a run whose process is gone)
    old = prj.job(mc.id)
    real = prj.is_running

    def is_running(j, *a, **k):
        out = real(j, *a, **k)
        prj.update_params(prj.job(mc.id), run_pid=os.getpid(), run_started=time.time() + 5)   # (resumed meanwhile)
        return out
    monkeypatch.setattr(prj, "is_running", is_running)
    with pytest.raises(ValueError, match="changed meanwhile"):
        scheduler.queue_rerun(prj, old)
    assert prj.job(mc.id).status == "running"


def test_a_leftover_claim_check_does_not_requeue_an_inline_run_that_ended(tmp_path, monkeypatch):
    """_not_mine reads the running movie jobs once, then for each one asks whether another thread of the process (an
    inline job) runs it; an inline run that finishes between the two looks must not be written "queued" over its
    finished status and run again. The write needs the status and run read."""
    from celeris import scheduler
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "i")
    prj.set_status(imp, "finished", {})
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "m")
    prj.set_status(mc, "running", {})
    snap = prj.jobs()                                              # (the look: running, for this process)
    prj.set_status(prj.job(mc.id), "finished", {})                 # (the inline run ends)
    monkeypatch.setattr(prj, "jobs", lambda *a, **k: snap)
    scheduler._not_mine(prj, [], log=lambda *a: None)
    assert prj.job(mc.id).status == "finished"


def test_continue_on_a_dead_run_the_reaper_marks_failed_meanwhile_queues_it(tmp_path, monkeypatch):
    """Continue reads a dead movie job as running; the reaper marks that same run failed before Continue's write, which
    (only over "running") would refuse. The write takes the same run (run_pid, run_started) as running or failed."""
    from celeris import scheduler
    prj = Project(str(tmp_path / "p"))
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "i")
    prj.set_status(imp, "finished", {})
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "m")
    prj.set_status(mc, "running", {}, pid=2 ** 22 + 4321)          # (a run whose process is gone)
    old = prj.job(mc.id)
    real = prj.is_running

    def is_running(j, *a, **k):
        out = real(j, *a, **k)
        prj.set_status(prj.job(mc.id), "failed", dict(error="process gone"))     # (the reaper, meanwhile)
        return out
    monkeypatch.setattr(prj, "is_running", is_running)
    scheduler.queue_rerun(prj, old)
    assert prj.job(mc.id).status == "queued"
