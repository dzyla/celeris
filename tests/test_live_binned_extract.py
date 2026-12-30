# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A Live session extracts binned so that its refinements run padded (pipeline_jobs.live_box): the
saved box is the largest FFT-friendly box at which a refinement fits pad 2 on the session's GPU (livesession
refine_budget: engine.planned_free, the 3D loader's store), a box that fits is never binned, a box_px the user set
wins, every Live extraction path (the extract stage's job, the refine stage's re-extraction, a node's round, the
job's own run) takes it, and the decision is made once per job (the budget recorded where the session makes it). The RC panel's case: 0.4 A/px, a 576 px box (working 546) on a 24 GB card refined
at pad 1."""
import numpy as np
import pytest

from celeris import abinitio as ab
from celeris import engine, gpu, gpulock
from celeris import livesession as L
from celeris import pipeline as pl
from celeris import pipeline_jobs as pjobs
from celeris import scheduler
from celeris.livesession import gpus as lgpus

A5000_GB = 24564 / 1024          # nvidia-smi's MiB as gpulock.gpu_table's GiB: a 24 GB card


def _gpus(monkeypatch, sizes=(A5000_GB,)):
    """The machine's GPU table (gpulock.gpu_table) and the session's GPUs as given."""
    monkeypatch.delenv("CELERIS_VRAM_GB", raising=False)
    monkeypatch.setattr(lgpus, "_on_cpu", lambda: False)    # (the session's jobs on GPUs: CPU tests run with cpu)
    table = [dict(index=i, uuid=f"GPU-{i}", name="card", total_gb=g, free_gb=g, used_gb=0.0, procs=[])
             for i, g in enumerate(sizes)]
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: table)
    monkeypatch.setattr(lgpus, "_session_gpus", lambda project: list(range(len(sizes))))


def _free_at(budget):
    """refine_pad's free memory (abinitio._free) as the refinement will find it: the budget's."""
    return lambda dev, release=True: float(budget["free"])


def _pad_at(monkeypatch, budget, box) -> int:
    """The pad refine_particles chooses for a working box on this budget (its own refine_pad, local_reg)."""
    monkeypatch.setattr(ab, "_free", _free_at(budget))
    return ab.refine_pad(box, 1, "cpu", local_reg=True, own=True)


def _prj(tmp_path):
    """A 50 A pick on 0.4 A/px micrographs: the automatic raw box 576 px (the RC panel's case)."""
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    mc = p.new_job("MotionCtf", dict(apix=0.4, bin=1, kv=300, cs_mm=2.7, amp_contrast=0.1), [], "mc")
    p.set_status(mc, "running")
    pick = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=50.0), [mc], "blob")
    return p, mc, pick


def test_planned_free_is_gpu_free_of_an_idle_card(monkeypatch):
    """engine.planned_free = gpu_free's arithmetic for a card nothing holds yet (_plan_free with all of it free):
    the headroom, CELERIS_VRAM_GB - one rule, so the binning plans with what the refinement will find alone on it."""
    total = int(A5000_GB * 2 ** 30)
    monkeypatch.delenv("CELERIS_VRAM_GB", raising=False)
    monkeypatch.delenv("CELERIS_GPU_SHARE", raising=False)
    monkeypatch.setattr(gpu, "cap_bytes", lambda dev: 0)
    monkeypatch.setattr(gpu, "memory_reserved", lambda dev: 0)
    assert engine.planned_free(total) == engine._plan_free(None, total, total) == total - int(0.1 * total)
    monkeypatch.setenv("CELERIS_VRAM_GB", "8")
    assert engine.planned_free(total) == engine._plan_free(None, total, total) == int(8e9)


def test_refine_budget(monkeypatch, tmp_path):
    """The session's refinement budget: the smallest of its cards, less the headroom and the 3D loader's GPU store -
    the whole card (the movie jobs' share ends with the collection); no GPU table or the CPU: None (not binned)."""
    from celeris.jobs_sources import GPU_STORE_3D_GB
    p, _, _ = _prj(tmp_path)
    _gpus(monkeypatch, sizes=(A5000_GB, 31.86, 23.0))
    b = lgpus.refine_budget(p)
    total = int(23.0 * 2 ** 30)
    assert b["free"] == engine.planned_free(total) - int(GPU_STORE_3D_GB * 1e9) and b["gpus"] == [0, 1, 2]
    monkeypatch.setattr(lgpus, "_on_cpu", lambda: True)
    assert lgpus.refine_budget(p) is None                    # (the jobs on the CPU: no GPU to fit)
    monkeypatch.setattr(lgpus, "_on_cpu", lambda: False)
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [])
    assert lgpus.refine_budget(p) is None


@pytest.mark.parametrize("gb", [A5000_GB, 31.86, 95.6])
def test_factor_is_the_largest_box_that_refines_at_pad_2(monkeypatch, tmp_path, gb):
    """The saved box: the largest even FFT-friendly box <= the raw one whose refinement (own estimate, local
    regularisation, the active set's accumulators) fits pad 2 in the budget - refine_particles then chooses pad 2 for
    it, and the next larger candidate would not fit. 576 px at 0.4 A/px refines at pad 1 on 24 GB unbinned."""
    from celeris.jobs_sources import GPU_STORE_3D_GB, LIVE_CONTEXT_GB, live_pad2_footprint
    p, _, _ = _prj(tmp_path)
    _gpus(monkeypatch, sizes=(gb,))
    budget = lgpus.refine_budget(p)
    box = pl.live_refine_box(p, 576, 0.4, budget)
    b3, g = live_pad2_footprint(True, False, True)            # (a round's own test, engine.pad2_box)
    alone = 0.9 * (budget["free"] + (GPU_STORE_3D_GB - LIVE_CONTEXT_GB) * 1e9)
    fits = lambda b: engine.pad2_need(b, b3, g) < alone
    assert box in pl.EVEN_BOXES and box <= 576 and fits(box)
    assert ab.refine_peak(box, 1, 2, local_reg=True, own=True, active=True) < 0.9 * budget["free"]
    assert all(not fits(b) for b in pl.EVEN_BOXES if box < b <= 576)
    assert _pad_at(monkeypatch, budget, box) == 2
    if gb < 30:
        assert box < 576 and _pad_at(monkeypatch, budget, 546) == 1   # (the RC panel: pad 1 unbinned)
    if gb > 90:
        assert box == 576                                              # fits as it is: never binned


def test_no_box_that_fits_leaves_the_particles_as_they_are(monkeypatch, tmp_path):
    """A budget no box fits (CELERIS_VRAM_GB 2: less than the refinement's fixed part): the raw box - the refinement
    runs at pad 1 and is flagged, rather than on particles binned to the smallest box."""
    p, _, _ = _prj(tmp_path)
    _gpus(monkeypatch)
    monkeypatch.setenv("CELERIS_VRAM_GB", "2")
    assert pl.live_refine_box(p, 576, 0.4, lgpus.refine_budget(p)) == 576


def test_a_box_that_fits_is_not_binned_and_the_refine_settings_count(monkeypatch, tmp_path):
    """A box that refines at pad 2 stays (288 px on 24 GB); the refine stage's max_res_a lowers the working box first
    (no binning when that box fits); its pad 1 is the user's choice (no binning); without the active set
    (large_set off) a larger box fits; the template route also fits Reconstruct's estimate."""
    p, _, _ = _prj(tmp_path)
    _gpus(monkeypatch)
    budget = lgpus.refine_budget(p)
    assert pl.live_refine_box(p, 288, 1.0, budget) == 288
    auto = pl.live_refine_box(p, 576, 0.4, budget)
    assert auto < 576

    def refine(**st):
        L.set_stage(p, "refine", options=dict(settings=dict(dict(max_res_a=0.0, pad=0, large_set="auto"), **st)))
        assert L.load(p)["stages"]["refine"]["options"]["settings"]["max_res_a"] == st.get("max_res_a", 0.0)
        return pl.live_refine_box(p, 576, 0.4, budget)
    assert refine() == auto
    assert refine(max_res_a=2.0) == 576                       # working box 236 px: fits as it is
    assert refine(max_res_a=1.0) < 576                         # working box 464 px: binned
    assert refine(pad=1) == 576
    assert auto < refine(large_set="off") < 576
    L.set_stage(p, "refine", options=dict(settings=dict(max_res_a=0.0, pad=0, large_set="auto")))
    d = L.load(p)
    d["route"] = "template"
    L.save(p, d)
    tm = pl.live_refine_box(p, 576, 0.4, budget)
    assert tm <= auto and ab.refine_peak(tm, 1, 2) < 0.9 * budget["free"]
    tm2 = refine(max_res_a=2.0)                                # (Reconstruct reconstructs to Nyquist: the whole box)
    assert tm2 < 576 and ab.refine_peak(tm2, 1, 2) < 0.9 * budget["free"] <= ab.refine_peak(576, 1, 2)


def test_the_refine_stage_job_settings_count(monkeypatch, tmp_path):
    """The settings of the stage's refinement job count under the stage's own: a Refine3D at pad 1 - the user's
    choice - leaves the box as it is; the stage's settings on top of it win."""
    p, _, _ = _prj(tmp_path)
    _gpus(monkeypatch)
    budget = lgpus.refine_budget(p)
    rf = p.new_job("Refine3D", dict(pad=1, sym="C1"), [], "live")
    d = L.load(p)
    d["stages"]["refine"]["job"] = rf.id
    L.save(p, d)
    assert pl.live_refine_box(p, 576, 0.4, budget) == 576
    L.set_stage(p, "refine", options=dict(settings=dict(pad=2)))
    assert pl.live_refine_box(p, 576, 0.4, budget) < 576


def test_live_stage_extract_is_binned_and_a_set_box_wins(monkeypatch, tmp_path):
    """The extract stage's job made live while queued: its box (and automatic label) binned to the fitted box, the
    decision recorded (live_bin); a box_px the user set is kept - also one as large as the raw box (the micrographs'
    pixel); an Extract outside the session is not touched."""
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    budget = lgpus.refine_budget(p)
    want = pl.live_refine_box(p, 576, 0.4, budget)
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    plain = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings(), label="plain")
    typed = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings(box_px=576), label="typed")
    for j in (ex, typed):
        p.set_status(p.job(j.id), "queued")
    assert ex.params["box"] == 576
    L._make_live(p, "extract", p.job(ex.id))
    j = p.job(ex.id)
    assert j.params["box"] == want < 576 and j.params["out_apix"] == pytest.approx(576 * 0.4 / want)
    assert j.params["live_bin"]["raw"] == 576 and j.params["live_bin"]["box"] == want and j.params["live_budget"]
    assert f"576px_to{want}" in j.label
    assert _pad_at(monkeypatch, budget, j.params["box"]) == 2
    L._make_live(p, "extract", p.job(typed.id))
    assert p.job(typed.id).params["box"] == 576 and "live_bin" not in p.job(typed.id).params
    assert pl.live_box(p, p.job(plain.id), rename=True).params["box"] == 576       # (not a session's job)


def test_extract_with_particles_keeps_its_box(monkeypatch, tmp_path):
    """A Live Extract that has cut particles keeps their box (the GPU changed meanwhile, the job restarted)."""
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_params(ex, live=True)
    with p._db() as c:
        c.execute("INSERT INTO movies (id, path, stem) VALUES (1, '/m1.tif', 'm1')")
    p.add_particles(p.job(ex.id), 1, np.zeros((2, 2)), np.zeros((2, 8, 8), np.float32), 0.4)
    j = pl.live_box(p, p.job(ex.id))
    assert j.params["box"] == 576 and j.params["live_bin"] == dict(raw=576, box=576, apix=0.4, kept=True)
    with p._db() as c:                                     # (its chunks forgotten - a remake: the box stays)
        c.execute("DELETE FROM chunks WHERE job_id=?", (ex.id,))
    assert pl.live_box(p, p.job(ex.id)).params["box"] == 576


def test_an_edit_of_a_job_with_particles_keeps_their_sampling(monkeypatch, tmp_path):
    """A binned Live Extract resumed with particles cut, then edited (its box made again at the raw size): the box its
    particles have comes back, recorded as kept - no chunk at another sampling."""
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_params(ex, live=True)
    p.set_status(p.job(ex.id), "queued")
    want = pl.live_box(p, p.job(ex.id), rename=True).params["box"]
    assert want < 576
    with p._db() as c:
        c.execute("INSERT INTO movies (id, path, stem) VALUES (1, '/m1.tif', 'm1')")
    p.add_particles(p.job(ex.id), 1, np.zeros((2, 2)), np.zeros((2, want, want), np.float32), 576 * 0.4 / want)
    p.update_params(p.job(ex.id), box=576, out_apix=0.4)            # (the edit: extract_box at the raw size)
    j = pl.live_box(p, p.job(ex.id), rename=True)
    assert j.params["box"] == want and j.params["live_bin"]["kept"] and j.params["live_bin"]["box"] == want


def test_other_micrographs_are_decided_again(monkeypatch, tmp_path):
    """The same raw and saved box on micrographs of another pixel size (a node round's inputs changed): the recorded
    pixel no longer matches, so the job is decided again."""
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_params(ex, live=True)
    p.set_status(p.job(ex.id), "queued")
    j = pl.live_box(p, p.job(ex.id), rename=True)
    assert pjobs._decided(j)
    p.update_params(j, out_apix=2 * float(j.params["out_apix"]))
    assert not pjobs._decided(p.job(ex.id))


def test_a_cluster_part_plans_only_with_a_recorded_budget(monkeypatch, tmp_path):
    """A part of a cluster job (its node's GPU is not the session's; the parts must agree) decides only with the
    budget the dashboard recorded; a session whose refinements run on a cluster lane records none (this machine's
    GPUs do not tell)."""
    from celeris.cluster import ATTEMPT_ENV
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    budget = lgpus.refine_budget(p)
    want = pl.live_refine_box(p, 576, 0.4, budget)
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_params(ex, live=True)
    p.set_status(p.job(ex.id), "running")
    monkeypatch.setenv(ATTEMPT_ENV, "abc")
    assert pl.live_box(p, p.job(ex.id)).params["box"] == 576 and "live_bin" not in p.job(ex.id).params
    p.set_params(p.job(ex.id), live_budget=budget)
    assert pl.live_box(p, p.job(ex.id)).params["box"] == want
    L.set_stage(p, "refine", options=dict(lane="gpu-test"))
    assert lgpus.refine_budget(p) is None


def test_a_saved_box_typed_meanwhile_wins(monkeypatch, tmp_path):
    """The user's saved box written while the dashboard decides (between its read and its write): the job keeps the
    user's box, no decision recorded."""
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_params(ex, live=True)
    p.set_status(p.job(ex.id), "queued")
    fitted = pl.live_refine_box

    def typed_meanwhile(project, raw, mic, budget):
        project.set_params(project.job(ex.id), box_px=576)
        return fitted(project, raw, mic, budget)
    monkeypatch.setattr(pjobs, "live_refine_box", typed_meanwhile)
    j = pl.live_box(p, p.job(ex.id), rename=True)
    assert j.params["box_px"] == 576 and j.params["box"] == 576 and "live_bin" not in j.params


def test_the_decision_is_made_once(monkeypatch, tmp_path):
    """The budget is recorded where the session makes the job (the dashboard sees the session's GPUs) and the box once
    the job has one: the job's own process - which sees only the GPU it was given, here a 96 GB card - decides with
    the recorded budget, and a decided box stays when the GPUs change (a restart, a cluster part)."""
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    want = pl.live_refine_box(p, 576, 0.4, lgpus.refine_budget(p))
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_status(p.job(ex.id), "queued")
    p.update_params(p.job(ex.id), box=None)               # (no particle size yet: the box comes at its start)
    L._make_live(p, "extract", p.job(ex.id))
    j = p.job(ex.id)
    assert j.params["live_budget"]["gpu_gb"] == 24 and "live_bin" not in j.params
    _gpus(monkeypatch, sizes=(95.6,))                     # (the job's process: its own GPU only)
    p.set_status(j, "running")
    j = pl.live_box(p, pl.ensure_box(p, p.job(ex.id)))
    assert j.params["box"] == want < 576 and j.params["live_bin"]["box"] == want
    assert pl.live_box(p, p.job(ex.id)).params["box"] == want  # (decided: kept on the larger card)
    p.set_status(p.job(ex.id), "queued")
    assert pl.live_box(p, p.job(ex.id), rename=True).params["box"] == want
    p.update_params(p.job(ex.id), box=576, out_apix=0.4)  # (an edit made the box again: decided again)
    assert pl.live_box(p, p.job(ex.id), rename=True).params["box"] == want


def test_an_unknown_budget_or_session_record_decides_nothing_yet(monkeypatch, tmp_path):
    """No GPU table now (nvidia-smi failing) or a session record that cannot be read: nothing is recorded, the box
    stays; once both can be read the job is decided as usual."""
    from celeris.livesession import state as lstate
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    want = pl.live_refine_box(p, 576, 0.4, lgpus.refine_budget(p))
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_params(ex, live=True)
    p.set_status(p.job(ex.id), "queued")
    table = gpulock.gpu_table()
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [])
    j = pl.live_box(p, p.job(ex.id), rename=True)
    assert j.params["box"] == 576 and "live_budget" not in j.params and "live_bin" not in j.params
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: table)
    load = lstate.load

    def unreadable(project):
        raise OSError("live.json")
    monkeypatch.setattr(lstate, "load", unreadable)
    j = pl.live_box(p, p.job(ex.id), rename=True)
    assert j.params["box"] == 576 and j.params["live_budget"] and "live_bin" not in j.params
    monkeypatch.setattr(lstate, "load", load)
    assert pl.live_box(p, p.job(ex.id), rename=True).params["box"] == want


def test_the_dashboard_never_waits_for_the_queue_hold(monkeypatch, tmp_path):
    """The dashboard's decision takes scheduler.HOLD only to rename, and only if it is free at once: callers hold the
    live.json lock (a node's round) while set_stage takes HOLD first - waiting for it could deadlock. The box is
    decided all the same; the label stays."""
    import threading
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    want = pl.live_refine_box(p, 576, 0.4, lgpus.refine_budget(p))
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_params(ex, live=True)
    p.set_status(p.job(ex.id), "queued")
    held, done = threading.Event(), threading.Event()

    def hold():
        with scheduler.HOLD:
            held.set()
            done.wait(30)
    t = threading.Thread(target=hold)
    t.start()
    held.wait(10)
    out = {}
    w = threading.Thread(target=lambda: out.update(j=pl.live_box(p, p.job(ex.id), rename=True)))
    w.start()
    w.join(20)
    done.set()
    t.join()
    assert not w.is_alive() and out["j"].params["box"] == want and "576px_to" not in out["j"].label


def test_a_cluster_batch_lane_extract_is_binned(monkeypatch, tmp_path):
    """The extract stage's job on a cluster lane run in batches (not made live: _keeps_running false) is binned all
    the same - one decision for every batch, recorded before they are submitted."""
    from celeris.livesession import jobs as ljobs
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    want = pl.live_refine_box(p, 576, 0.4, lgpus.refine_budget(p))
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_status(p.job(ex.id), "queued")
    d = L.load(p)
    d["stages"]["extract"].update(job=ex.id, state="running")
    L.save(p, d)
    monkeypatch.setattr(ljobs, "_keeps_running", lambda project, j: False)
    L._make_live(p, "extract", p.job(ex.id))
    j = p.job(ex.id)
    assert not j.params.get("live") and j.params["box"] == want and j.params["live_bin"]["box"] == want


def test_a_successor_keeps_an_automatic_box_automatic(tmp_path):
    """A successor Extract carries the session's binned box as its saved box (its 2D classes stay valid) marked
    automatic (live_auto_box_px): a later successor on picks of another size takes the box of that size."""
    from celeris.livesession import control
    p, mc, pick = _prj(tmp_path)
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings(box_px=384), label="succ")
    assert control._typed_boxes(p, ex)["box_px"] == 384
    p.set_params(ex, live_auto_box_px=384)
    assert control._typed_boxes(p, p.job(ex.id))["box_px"] == 0


def test_a_started_job_is_not_changed_from_the_dashboard(monkeypatch, tmp_path):
    """The dashboard writes the decision only while the job is queued (one statement with that condition): a job the
    queue has started meanwhile keeps its parameters for its own run to decide."""
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_params(ex, live=True)
    p.set_status(p.job(ex.id), "running")
    j = pl.live_box(p, p.job(ex.id), rename=True)
    assert j.params["box"] == 576 and "live_budget" not in j.params and "live_bin" not in j.params


def test_run_bins_and_says_it_once(monkeypatch, tmp_path):
    """The job's own run (pipeline._run, every Live extraction - also one on a lane the dashboard did not bin) fixes
    the binned box before its first particle and says so in one plain sentence, once."""
    p, mc, pick = _prj(tmp_path)
    _gpus(monkeypatch)
    want = pl.live_refine_box(p, 576, 0.4, lgpus.refine_budget(p))
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    p.set_params(ex, live=True)

    class Stop(Exception):
        pass

    def stop(params):
        raise Stop()
    monkeypatch.setattr(pl.pickon, "wanted", stop)
    said = []
    for _ in range(2):
        with pytest.raises(Stop):
            pl._run(p, [p.job(pick.id), p.job(ex.id)], log=said.append)
    assert p.job(ex.id).params["box"] == want
    lines = [s for s in said if "Fourier-cropped" in s]
    assert len(lines) == 1 and f"from 576 to {want} px" in lines[0] and "box_px" in lines[0]


def test_reextraction_and_node_rounds_are_binned(monkeypatch, tmp_path):
    """The refine stage's full-size re-extraction (reextract_box_a: the selection cut again at the micrographs' pixel
    size) and an Extract node round take the same box rule: binned where the full size would refine at pad 1."""
    from test_live_control import _session as collected
    p, imp, mc, pk, ex, folder = collected(tmp_path)
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0])
    _gpus(monkeypatch)
    budget = lgpus.refine_budget(p)
    p.set_status(pk, "running")
    sel = p.select(ex, L._extracted_uids(p, ex))
    j = p.job(L._reextract(L._Tick(p, print), sel, 576.0).id)          # 576 A at 1.0 A/px: a 576 px raw box
    assert j.params["src_box"] == 576 and j.params["box"] < 576 and j.params["live_budget"] == budget
    assert j.params["box"] == pl.live_refine_box(p, 576, 1.0, budget) and _pad_at(monkeypatch, budget,
                                                                                    j.params["box"]) == 2
    node = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(raw_box=576), label="node",
                               params=dict(live_branch="b1"))
    assert L._binned(p, p.job(node.id)).params["box"] == j.params["box"]


def test_near_nyquist_proposes_a_reextraction_only_when_it_is_finer(monkeypatch, tmp_path):
    """A map near the particles' Nyquist proposes a re-extraction only where it would refine at a finer pixel: an
    extraction binned for the GPU (576 px at 1 A/px cropped to the fitted box) would be cut again at the same pixel -
    no proposal; one binned by the user's saved box (box_px) below the fitted box is proposed, at the fitted pixel."""
    from test_livebranch import _live_refine, _session, _set_round
    p, s = _session(tmp_path)
    _gpus(monkeypatch)
    rf = _live_refine(p, s, 1, 7.0)
    fit = pl.live_refine_box(p, 576, 1.0, lgpus.refine_budget(p))     # (as the stage's refinement is set)
    pix = 576.0 / fit
    p.set_params(p.job(s["ex"].id), out_apix=pix, box=fit)
    _set_round(p, rf, 2, 2.2 * pix)
    t = L._Tick(p, log=lambda *a: None)
    L._reextract_ask(t, rf)
    t.flush()
    assert "reextract_ask" not in L.load(p)["stages"]["refine"]
    p.set_params(p.job(s["ex"].id), out_apix=576.0 / 192, box=192)            # (the user's 192 px: 3 A/px)
    _set_round(p, rf, 3, 6.5)
    t = L._Tick(p, log=lambda *a: None)
    L._reextract_ask(t, rf)
    t.flush()
    ask = L.load(p)["stages"]["refine"]["reextract_ask"]
    assert ask["box_px"] == 576 and ask["new_apix"] == pytest.approx(pix, abs=1e-3) and ask["mic_apix"] == 1.0


# A continuous refinement's round during the collection: the session's other jobs hold most of the card, so the
# whole-card budget the extraction was binned for is not there. RC rerun (A5000, 24 GB; binned 576 -> 384 px at
# 0.6 A/px, reference 3.54 A): 6.8 GB free (its share), the loader's pad-1 box 364 px, refined at pad 1.
ROUND_FREE = 6.8e9
ROUND_BOX_A = 384 * 0.6


def _round_job(**params):
    """A Live round's Refine3D as the RC rerun's first round (115,599 particles: the active set on)."""
    from types import SimpleNamespace
    from celeris.jobs_refine3d import Refine3DSettings
    from celeris.jobspec import version_of
    return SimpleNamespace(params={"live": True, "live_ref_res_a": 3.54, "live_round": {"n": 115599},
                                   "settings_version": version_of(Refine3DSettings), **params}, type="Refine3D")


def test_a_live_round_during_the_collection_refines_padded(monkeypatch):
    """The round's working box is cut until its refinement fits PADDED (engine.pad2_box with live_round_fit's
    footprint), not left at the pad-1 box: at 6.8 GB the 364 px box needs more than there is at pad 2. At the box kept,
    refine_pad - read after the particle store (1.5 GB) and the refinement's own volumes took their memory - chooses
    pad 2, and the round's peak with its active set fits what is left."""
    from celeris.jobs_sources import GPU_STORE_3D_GB, LIVE_RESIDENT_B3, live_round_fit
    assert ab.refine_peak(364, 1, 2, local_reg=True, own=True) > 0.9 * ROUND_FREE     # (the RC rerun's round: pad 1)
    fit = live_round_fit(_round_job())
    box, fits = engine.pad2_box(364, fit["fit_pad2_b3"], fit["fit_pad2_gb"], 0.9 * ROUND_FREE, ROUND_BOX_A,
                                fit["fit_pad2_min_a"])
    assert fits and box < 364 and 2 * ROUND_BOX_A / box <= 0.8 * 3.54
    later = ROUND_FREE - GPU_STORE_3D_GB * 1e9 - LIVE_RESIDENT_B3 * box ** 3      # (abinitio._free at refine_pad)
    assert _pad_at(monkeypatch, dict(free=later), box) == 2
    assert ab.refine_peak(box, 1, 2, local_reg=True, own=True, active=True) < later
    big = engine.pad2_box(364, fit["fit_pad2_b3"], fit["fit_pad2_gb"], 0.9 * 22e9, ROUND_BOX_A, fit["fit_pad2_min_a"])
    assert big == (364, True)                     # (the whole card free: the box as loaded)


def test_a_round_is_not_cut_below_its_reference_resolution():
    """No padded box down to Nyquist 0.8 x the reference's resolution -> (that box, False): the round keeps the pad-1
    box (said in the log, flagged) rather than working coarser than the map it starts from."""
    from celeris.jobs_sources import live_round_fit
    fit = live_round_fit(_round_job())
    box, fits = engine.pad2_box(364, fit["fit_pad2_b3"], fit["fit_pad2_gb"], 3.0e9, ROUND_BOX_A, fit["fit_pad2_min_a"])
    assert not fits and box == 164                 # (ceil(2 x 230.4 / 2.832) -> 164 px)


def test_live_round_fit_follows_the_round(monkeypatch):
    """jobs_sources.live_round_fit: the round's own footprint (a reference prior with ref_denmod, the active set unless
    large_set off and active_set 0); nothing for a stated pad, a helical round, a Refine3D that is not a Live round or
    another job type; no floor for an unknown reference resolution. session_3d passes it to the loader."""
    from types import SimpleNamespace
    from celeris import jobs_sources as JS
    base = JS.live_round_fit(_round_job())
    assert base["fit_pad2_min_a"] == pytest.approx(0.8 * 3.54)
    assert JS.live_round_fit(_round_job(ref_denmod=True))["fit_pad2_b3"] > base["fit_pad2_b3"]
    assert JS.live_round_fit(_round_job(large_set="off"))["fit_pad2_b3"] < base["fit_pad2_b3"]
    small = JS.live_round_fit(_round_job(live_round={"n": 20000}))     # (large_set auto from 50,000: no active set)
    assert small["fit_pad2_b3"] == pytest.approx(JS.live_round_fit(_round_job(large_set="off"))["fit_pad2_b3"])
    box, fits = engine.pad2_box(364, small["fit_pad2_b3"], small["fit_pad2_gb"], 0.9 * ROUND_FREE, ROUND_BOX_A,
                                small["fit_pad2_min_a"])
    assert fits and box > engine.pad2_box(364, base["fit_pad2_b3"], base["fit_pad2_gb"], 0.9 * ROUND_FREE,
                                          ROUND_BOX_A, base["fit_pad2_min_a"])[0]
    assert JS.live_round_fit(_round_job(live_ref_res_a=float("nan")))["fit_pad2_min_a"] == 0.0
    assert JS.live_round_fit(_round_job(live_ref_res_a="?"))["fit_pad2_min_a"] == 0.0
    for job in (_round_job(pad=1), _round_job(pad=2), _round_job(helical_rise_a=4.75),
                SimpleNamespace(params=dict(live_ref_res_a=3.5), type="Refine3D"),
                SimpleNamespace(params=dict(live=True), type="Class3D")):
        assert JS.live_round_fit(job) == {}
    seen = {}

    class Stop(Exception):
        pass

    def fake(project, job, src, diameter_a, max_res_a, gpus, log, **params):
        seen.update(params)
        raise Stop

    monkeypatch.setattr(JS, "_session", fake)
    with pytest.raises(Stop):
        JS.session_3d(None, _round_job(), None, 50.0, 1.2, "auto", print)
    assert seen["fit_pad2_b3"] == pytest.approx(base["fit_pad2_b3"]) and seen["fit_box_b3"] > 0


def test_round_reference_resolution(tmp_path):
    """A round starts from its best round's resolution, else its reference / poses job's (a multi-class
    InitialModel's best_resolution_a); 0 when none is known or it is not a finite positive number."""
    from celeris.jobs_refine3d import _round_reference_res
    p, mc, _ = _prj(tmp_path)
    im = p.new_job("InitialModel", {}, [], "im")
    p.write_summary(im, dict(resolution_a=3.54))
    im2 = p.new_job("InitialModel", {}, [], "im2")
    p.write_summary(im2, dict(best_resolution_a=6.1))
    bad = p.new_job("InitialModel", {}, [], "bad")
    p.write_summary(bad, dict(resolution_a="nan"))
    assert _round_reference_res(p, dict(resolution_a=2.9), (im, None)) == 2.9
    assert _round_reference_res(p, None, (None, im)) == 3.54
    assert _round_reference_res(p, None, (im2,)) == 6.1
    assert _round_reference_res(p, None, (bad, None)) == 0.0


def test_a_round_takes_the_whole_card_only_alone(monkeypatch):
    """_round_alone: on a shared card (CELERIS_GPU_SHARE > 1) after the collection, engine.elastic_share before the
    round - the GPUs it found alone go back to the share after it (_round_shared); nothing on an unshared GPU or while
    the collection runs (the session's own jobs start on the card at any time)."""
    from celeris import jobs_refine3d as R
    calls = []
    over = [False]
    monkeypatch.setattr(R, "_collection_over", lambda project: over[0])
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "usable", lambda: [0, 1])
    monkeypatch.setattr(gpu, "device", lambda i: f"cuda:{i}")
    monkeypatch.setattr(engine, "elastic_share", lambda d, log=print: calls.append(("share", d)) or d == "cuda:1")
    monkeypatch.setattr(engine, "elastic_release", lambda d: calls.append(("release", d)))
    monkeypatch.setenv("CELERIS_GPU_SHARE", "3")
    assert R._round_alone(None, print) == [] and calls == []
    over[0] = True
    monkeypatch.setenv("CELERIS_GPU_SHARE", "1")
    assert R._round_alone(None, print) == [] and calls == []
    monkeypatch.setenv("CELERIS_GPU_SHARE", "3")
    devs = R._round_alone(None, print)
    assert devs == ["cuda:1"]
    R._round_shared(devs)
    assert calls == [("share", "cuda:0"), ("share", "cuda:1"), ("release", "cuda:1")]


def test_after_the_collection_a_cropped_best_gets_one_full_box_round():
    """The session ended the refinement (live_end) and its best round was cropped during the collection: one more round
    on the selection (_needs_full_round), loaded without the crop (live_round_fit: {} after live_end), and that round
    becomes the job's map whatever its resolution (_takes_best) - the final map is never the crop. Not again once it
    ran, not for an uncropped best, not before live_end."""
    from celeris import jobs_sources as JS
    from celeris.jobs_refine3d import _needs_full_round, _takes_best
    cropped = dict(round=3, select=40, resolution_a=2.9, cropped=True)
    full = dict(round=2, select=31, resolution_a=3.1)
    assert _needs_full_round(dict(live_end=True), 40, cropped, False)
    assert not _needs_full_round(dict(live_end=True), 40, cropped, True)
    assert not _needs_full_round(dict(live_end=True), 40, full, False)
    assert not _needs_full_round({}, 40, cropped, False)
    assert JS.live_round_fit(_round_job(live_end=True)) == {}
    last = dict(round=4, select=40, resolution_a=3.2, final=True)
    assert _takes_best(cropped, last)                                 # (coarser, but the whole box)
    assert not _takes_best(cropped, dict(last, final=False))          # (an ordinary round: the resolution rule)
    assert not _takes_best(full, last)                                # (a best that was not cropped stays)
    assert _takes_best(full, dict(round=5, resolution_a=3.0))


def test_a_binned_box_is_not_cropped_again_by_its_rounds(monkeypatch, tmp_path):
    """The extraction's plan (live_refine_box) and a round's crop (engine.pad2_box with live_round_fit) use one
    footprint (jobs_sources.live_pad2_footprint): a round alone on the card the box was binned for keeps the binned
    box. Planned without what the refinement holds before refine_pad (LIVE_RESIDENT_B3), 24 GB with the active set gave
    384 px, which such a round cut again. A crop steps through FFT-friendly boxes only (not 382 px)."""
    from celeris.jobs_sources import GPU_STORE_3D_GB, LIVE_CONTEXT_GB, live_pad2_footprint
    p, _, _ = _prj(tmp_path)
    b3, g = live_pad2_footprint(True, False, True)
    for gb in (A5000_GB, 31.86, 47.5, 95.6):
        _gpus(monkeypatch, sizes=(gb,))
        budget = lgpus.refine_budget(p)
        box = pl.live_refine_box(p, 576, 0.4, budget)
        alone = engine.planned_free(int(gb * 2 ** 30)) - LIVE_CONTEXT_GB * 1e9     # (the round's gpu_free)
        assert budget["free"] + GPU_STORE_3D_GB * 1e9 == pytest.approx(engine.planned_free(int(gb * 2 ** 30)), abs=1)
        assert engine.pad2_box(box, b3, g, 0.9 * alone, box * 0.6) == (box, True), (gb, box)
    tight = engine.pad2_need(383, b3, g)                       # (free for 382 px, not for 384)
    box, fits = engine.pad2_box(384, b3, g, tight, 384 * 0.6)
    assert fits and box == 360 and engine.nice_box(box) and box in pl.EVEN_BOXES
    assert [b for b in range(32, 1025, 2) if engine.nice_box(b)] == [b for b in pl.EVEN_BOXES if b <= 1024]


def test_a_live_crop_has_its_own_sentence_and_only_a_lifted_cap_asks_for_a_full_round():
    """refinecore.box_capped_summary: a Live round's padded crop (cause padded_round) says the round was lowered to refine
    padded beside the session's other jobs (not that its volumes do not fit, not to extract coarser); the loader's cap
    keeps its sentence; the GB figure is the tuple's on both. jobs_refine3d._round_cropped: a crop or a cap by memory
    in use asks for the full-box round after the collection; a box the card cannot hold even alone (cause gpu) does not
    (every round has it: one more round would change nothing)."""
    from celeris import refinecore as rc
    from celeris.jobs_refine3d import _round_cropped
    live = rc.box_capped_summary({}, (384, 360, 18.2, "padded_round"), 384 * 0.6)
    cap = rc.box_capped_summary({}, (384, 360, 18.2, "in_use"), 384 * 0.6)
    assert live["box_capped"]["cause"] == "padded_round" and live["box_capped"]["gpu_gb"] == cap["box_capped"]["gpu_gb"]
    w, wc = live["warnings"][0], cap["warnings"][0]
    assert "refined padded" in w and "18.2 GB" in w and "do not fit" not in w and "coarser" not in w
    assert "do not fit" in wc and "18.2 GB" in wc
    assert "cause" not in rc.box_capped_summary({}, (384, 360, 18.2), 384 * 0.6)["box_capped"]
    for cause, want in (("padded_round", True), ("in_use", True), ("gpu", False), (None, True)):
        summ = rc.box_capped_summary({}, (384, 360, 18.2) + ((cause,) if cause else ()), 384 * 0.6)
        assert _round_cropped(summ) is want, cause
    assert not _round_cropped({})


def _live_job(tmp_path, **params):
    """A continuous refinement (Refine3D live) on a finished Extract, as the session makes it."""
    from celeris.project import Project
    p = Project(str(tmp_path / "live"))
    images = p.new_job("Extract", {}, [], "images")
    p.set_status(images, "finished", {})
    j = p.new_job("Refine3D", dict(sym="C1", live=True, particles=images.id, **params), [images], "live")
    return p, images, j


def _loop_guard(monkeypatch, jr, passes=30):
    """_live_refine3d's passes counted (_needs_full_round is asked once per pass): a loop that never ends fails
    after `passes` instead of hanging the test; its sleeps counted, none slept."""
    import time as _time
    from types import SimpleNamespace
    seen = dict(passes=0, sleeps=0)
    real = jr._needs_full_round

    def counted(*a, **kw):
        seen["passes"] += 1
        if seen["passes"] > passes:
            raise RuntimeError("the refinement loop did not end")
        return real(*a, **kw)

    def sleep(s):
        seen["sleeps"] += 1
    monkeypatch.setattr(jr, "_needs_full_round", counted)
    monkeypatch.setattr(jr, "time", SimpleNamespace(**dict({k: getattr(_time, k) for k in dir(_time)
                                                            if not k.startswith("_")}, sleep=sleep)))
    return seen


def test_a_failed_reextraction_does_not_spin_the_final_round(monkeypatch, tmp_path):
    """The best round was cropped during the collection, the session ended the refinement (live_end) and the round's
    particles are a re-extraction that failed (or was cancelled): the round is skipped once - the full-box round is
    not asked again on those particles, the loop sleeps before it looks again - and the job ends with its best round.
    Before, the skip branch ran again at once on every pass: a busy loop and a run log without end. Other particles
    for the selection handed meanwhile run as the full-box round."""
    import os
    from celeris import jobs_refine3d as jr
    p, images, j = _live_job(tmp_path, live_end=True)
    full = p.new_job("Extract", {}, [images], "full")
    p.set_status(full, "failed", {})
    p.update_params(j, live_round=dict(select=7, particles=full.id))
    hist = [dict(round=1, select=7, source=images.id, resolution_a=4.0, cropped=True)]
    p.set_status(p.job(j.id), "running", dict(live=dict(history=hist, best_round=1, rounds=1), resolution_a=4.0,
                                              directional_fsc=dict(measured=False)))
    jr._keep_round(p.job(j.id), os.path.join(j.data_path, "live", "best"))
    seen = _loop_guard(monkeypatch, jr)
    monkeypatch.setattr(jr, "_refine3d_round", lambda *a, **kw: pytest.fail("no round runs on failed particles"))
    said = []
    out = jr._live_refine3d(p, p.job(j.id), said.append)
    assert out["live"]["state"] == "ended" and out["resolution_a"] == 4.0
    assert sum("this round is skipped" in x for x in said) == 1 and seen["sleeps"] >= 1 and seen["passes"] == 2
    again = p.new_job("Extract", {}, [images], "again")        # (a new re-extraction while the job still waited)
    p.set_status(again, "finished", {})
    p.update_params(p.job(j.id), live_round=dict(select=7, particles=again.id))
    p.set_status(p.job(j.id), "running", dict(live=dict(history=hist, best_round=1, rounds=1), resolution_a=4.0,
                                              directional_fsc=dict(measured=False)))
    ran = []

    def fake(project, job, log, s, inputs, **kw):
        ran.append(inputs[0].id)
        project.table(job, "particles").write(dict(uid=np.arange(4), half=np.arange(4) % 2), np.ones(4, np.int64))
        return dict(resolution_a=4.6, particles=4, directional_fsc=dict(measured=False))
    monkeypatch.setattr(jr, "_refine3d_round", fake)
    out = jr._live_refine3d(p, p.job(j.id), said.append)
    assert ran == [again.id] and out["live"]["history"][-1].get("final") and out["live"]["best_round"] == 2


def test_a_cropped_best_after_a_resumed_collection_gets_its_own_full_round(monkeypatch, tmp_path):
    """The collection resumed during the full-box round (live_end back to False), and a later cropped round became the
    best: at the next live_end the job runs the full-box round again (final_done cleared; _final_done counts only a
    final round at or after the best one, as after a restart). Before, the flag stayed set and the job ended with the
    cropped round as its map."""
    import numpy as np
    from celeris import jobs_refine3d as jr
    p, images, j = _live_job(tmp_path)
    p.update_params(p.job(j.id), live_round=dict(select=1, particles=images.id))
    p.set_status(p.job(j.id), "running", {})
    _loop_guard(monkeypatch, jr)
    plan = [  # (resolution, cropped, the session's change after the round)
        (4.0, True, dict(live_end=True)),                                        # 1: during the collection
        (4.5, False, dict(live_end=False, live_round=dict(select=2, particles=images.id))),   # 2: final; resumed
        (3.5, True, dict(live_end=True)),                                        # 3: cropped, the best
        (3.8, False, {}),                                                        # 4: its full-box round
    ]
    ran = []

    def fake(project, job, log, s, inputs, **kw):
        res, cropped, then = plan[len(ran)]
        ran.append(bool(job.params.get("live_end")))
        project.table(job, "particles").write(dict(uid=np.arange(4), half=np.arange(4) % 2), np.ones(4, np.int64))
        if then:
            project.update_params(project.job(job.id), **then)
        cap = dict(box=384, working_box=360, gpu_gb=6.8, cause="padded_round") if cropped else None
        return dict(resolution_a=res, particles=4, directional_fsc=dict(measured=False),
                    **({"box_capped": cap} if cap else {}))
    monkeypatch.setattr(jr, "_refine3d_round", fake)
    out = jr._live_refine3d(p, p.job(j.id), lambda *a: None)
    hist = out["live"]["history"]
    assert ran == [False, True, False, True] and [bool(r.get("final")) for r in hist] == [False, True, False, True]
    assert out["live"]["best_round"] == 4 and out["resolution_a"] == 3.8
    from celeris.jobs_refine3d import _final_done             # (the restart's reading of the same history)
    assert _final_done(hist, hist[1]) and not _final_done(hist[:3], hist[2]) and _final_done(hist, hist[2])


def test_a_full_box_round_the_loader_still_cropped_is_not_the_final_one(monkeypatch, tmp_path):
    """A round asked as the full-box one (_needs_full_round) that the loader cropped all the same (live_end set back
    while it started: box_capped cause padded_round) is an ordinary round: the job's next live_end asks for the
    full-box round again. Before, it was recorded final and the job ended with the crop as its map."""
    import os
    import numpy as np
    from celeris import jobs_refine3d as jr
    p, images, j = _live_job(tmp_path, live_end=True)
    p.update_params(j, live_round=dict(select=7, particles=images.id))
    hist = [dict(round=1, select=7, source=images.id, resolution_a=4.0, cropped=True)]
    p.set_status(p.job(j.id), "running", dict(live=dict(history=hist, best_round=1, rounds=1), resolution_a=4.0,
                                              directional_fsc=dict(measured=False)))
    jr._keep_round(p.job(j.id), os.path.join(j.data_path, "live", "best"))
    _loop_guard(monkeypatch, jr)
    plan = [(3.9, True), (4.2, False)]           # (resolution, cropped by the loader)
    ran = []

    def fake(project, job, log, s, inputs, **kw):
        res, cropped = plan[len(ran)]
        ran.append(res)
        project.table(job, "particles").write(dict(uid=np.arange(4), half=np.arange(4) % 2), np.ones(4, np.int64))
        cap = dict(box=384, working_box=360, gpu_gb=6.8, cause="padded_round") if cropped else None
        return dict(resolution_a=res, particles=4, directional_fsc=dict(measured=False),
                    **({"box_capped": cap} if cap else {}))
    monkeypatch.setattr(jr, "_refine3d_round", fake)
    out = jr._live_refine3d(p, p.job(j.id), lambda *a: None)
    hist = out["live"]["history"]
    assert ran == [3.9, 4.2] and [bool(r.get("final")) for r in hist] == [False, False, True]
    assert hist[1].get("cropped") and out["live"]["best_round"] == 3 and out["resolution_a"] == 4.2
