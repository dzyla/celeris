# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An InitialModel whose particles sit in a narrow range of views says so in its summary: abinitio.run measures the
poses' view coverage (diagnostics.angular_stats: view_coverage, scf and the "narrow range of views" warning that the
review flag views_narrow reads), and the job's summary - which replaces abinitio.run's summary.json - keeps them. Small
synthetic project, CPU: the projection matching and refinement (sgd3d.run_particles) stubbed by one that writes an
abinitio.run result of 240 particles all seen from one direction.

    CELERIS_DEVICE=cpu pytest -q tests/test_initial_model_view_warning.py
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from celeris import abinitio as ab
from celeris import diagnostics as dg
from celeris import jobs, jobs_initial, sgd3d
from test_initial_model_band import _project


def _result(job, n, box=16, apix=1.0):
    """abinitio.run's files and summary for n particles, every one viewed along z (tilt 0, random in-plane angle)."""
    g = torch.linspace(-1, 1, box)
    r = torch.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    rng = np.random.default_rng(1)
    for nm in ("map", "map_nomask", "mask"):
        ab._save_mrc(os.path.join(job.path, f"{nm}.mrc"), torch.exp(-(r / 0.4) ** 2), apix)
    for h in (1, 2):
        ab._save_mrc(os.path.join(job.path, f"half{h}_unfil.mrc"),
                     torch.exp(-(r / 0.4) ** 2) + 0.01 * torch.as_tensor(rng.normal(size=(box,) * 3), dtype=torch.float32),
                     apix)
    rot = rng.uniform(-180, 180, n).astype(np.float32)
    tilt = np.zeros(n, np.float32)
    psi = rng.uniform(-180, 180, n).astype(np.float32)
    np.savez(os.path.join(job.path, "poses.npz"), idx=np.arange(n), rot=rot, tilt=tilt, psi=psi,
             shift_a=np.zeros((n, 2), np.float32), model=np.zeros(n, np.int64), used=np.ones(n, bool),
             fit=np.ones(n, np.float32))
    A = ab.euler_to_matrix(torch.as_tensor(rot), torch.as_tensor(tilt), torch.as_tensor(psi))
    vs = dg.angular_stats(A, "C1")
    cov = ab.view_coverage(A, "C1")
    return dict(particles=n, apix=apix, box=box, seconds_total=1.0, start="particles", resolution_a=8.0,
                resolution_solvent_mask_a=8.0, resolution_unmasked_a=9.0, particles_used=n, particles_dropped=0,
                view_coverage=dict(cov, warning=True), scf=vs["scf"], warnings=vs["warnings"],
                models=[dict(model=1, particles=n, classes=0, resolution_a=8.0)])


def test_narrow_views_reach_the_job_summary(tmp_path, monkeypatch):
    prj, ex = _project(tmp_path)
    clf = SimpleNamespace(dev=torch.device("cpu"), box_a=16.0, p=SimpleNamespace(diameter_a=12.0), envelope_a=0.0,
                          N=240, nonfinite=None)

    def ses3d(project, job, src, *a, **k):
        clf.N = src.N
        return SimpleNamespace(clf=clf), clf, {}

    def run(clf_, outdir, prm, rs, **k):
        return _result(SimpleNamespace(path=outdir), clf.N)
    from celeris import jobs_class2d, jobs_hetero, jobs_refine3d, jobs_sources
    for mod in (jobs, jobs_initial, jobs_hetero):
        monkeypatch.setattr(mod, "session_3d", ses3d)
    for mod in (jobs, jobs_sources, jobs_initial, jobs_refine3d):
        monkeypatch.setattr(mod, "duplicate_distance", lambda project, pj: 1.0)
    monkeypatch.setattr(sgd3d, "run_particles", run)
    monkeypatch.setattr(jobs_class2d, "blanked_count", lambda clf_: 0)
    j = jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(diameter_a=12.0, band="standard", start_check=False))
    summ = jobs_initial.run_initial_model(prj, j, log=lambda *a: None)
    assert any(w.startswith("narrow range of views: the map may be wrong") for w in summ.get("warnings", [])), \
        summ.get("warnings")
    assert summ["view_coverage"]["occupied"] < dg.VIEWS_WRONG_OCC and summ.get("scf") is not None
    on_disk = json.load(open(os.path.join(prj.job(j.id).path, "summary.json")))
    codes = [r["code"] for r in (on_disk.get("review") or {}).get("reasons", [])]
    assert "views_narrow" in codes, on_disk.get("review")


def _result_two(job, n, box=16, apix=1.0):
    """abinitio.run's flat files of two models (seeds consensus: classified at the consensus poses), model 1 the larger;
    each class's resolution_a the engine's (classify3d: the particle sphere's), resolution_solvent_mask_a the corrected
    FSC of the half maps written, in the mask written."""
    g = torch.linspace(-1, 1, box)
    r = torch.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    rng = np.random.default_rng(2)
    m_ = torch.exp(-(r / 0.4) ** 2)
    for sfx in ("_1", "_2"):
        for nm in ("map", "map_nomask", "mask", "from_classes"):
            ab._save_mrc(os.path.join(job.path, f"{nm}{sfx}.mrc"), m_, apix)
        for h in (1, 2):
            ab._save_mrc(os.path.join(job.path, f"half{h}_unfil{sfx}.mrc"),
                         m_ + 0.01 * torch.as_tensor(rng.normal(size=(box,) * 3), dtype=torch.float32), apix)
    for nm in ("map", "consensus", "consensus_map", "consensus_mask"):
        ab._save_mrc(os.path.join(job.path, f"{nm}.mrc"), m_, apix)
    rot = rng.uniform(-180, 180, n).astype(np.float32)
    tilt = np.degrees(np.arccos(rng.uniform(-1, 1, n))).astype(np.float32)
    psi = rng.uniform(-180, 180, n).astype(np.float32)
    model = (np.arange(n) % 3 == 0).astype(np.int64)            # model 1 (0): two thirds
    np.savez(os.path.join(job.path, "poses.npz"), idx=np.arange(n), rot=rot, tilt=tilt, psi=psi,
             shift_a=np.zeros((n, 2), np.float32), model=model, used=np.ones(n, bool), fit=np.ones(n, np.float32))
    n1 = int((model == 0).sum())
    return dict(particles=n, apix=apix, box=box, seconds_total=1.0, start="particles", resolution_a=9.5,
                resolution_solvent_mask_a=8.0, resolution_unmasked_a=11.0, particles_used=n, particles_dropped=0,
                warnings=[], consensus=dict(resolution_a=7.5, resolution_solvent_mask_a=7.5, particles_used=n),
                models=[dict(model=1, particles=n1, classes=0, resolution_a=9.5, resolution_solvent_mask_a=8.0),
                        dict(model=2, particles=n - n1, classes=0, resolution_a=12.0, resolution_solvent_mask_a=10.5)],
                class_history=[])


def test_several_models_class_resolution_is_the_written_masks(tmp_path, monkeypatch):
    """InitialModel with several models: each class's resolution_a is the corrected FSC of its written half maps in its
    written mask (resolution_solvent_mask_a), as one model's (initial_model_resolutions) and as Class3D's and
    HeteroRefine's class tables - not the engine's particle-sphere number, which is kept beside it."""
    prj, ex = _project(tmp_path)
    clf = SimpleNamespace(dev=torch.device("cpu"), box_a=16.0, p=SimpleNamespace(diameter_a=12.0), envelope_a=0.0,
                          N=240, nonfinite=None)

    def ses3d(project, job, src, *a, **k):
        clf.N = src.N
        return SimpleNamespace(clf=clf), clf, {}

    def run(clf_, outdir, prm, rs, **k):
        return _result_two(SimpleNamespace(path=outdir), clf.N)
    from celeris import jobs_class2d, jobs_hetero, jobs_refine3d, jobs_sources
    for mod in (jobs, jobs_initial, jobs_hetero):
        monkeypatch.setattr(mod, "session_3d", ses3d)
    for mod in (jobs, jobs_sources, jobs_initial, jobs_refine3d):
        monkeypatch.setattr(mod, "duplicate_distance", lambda project, pj: 1.0)
    monkeypatch.setattr(sgd3d, "run_particles", run)
    monkeypatch.setattr(jobs_class2d, "blanked_count", lambda clf_: 0)
    j = jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(diameter_a=12.0, band="standard", n_models=2,
                                                                  seeds="consensus"))
    summ = jobs_initial.run_initial_model(prj, j, log=lambda *a: None)
    t = summ["class_table"]
    assert [r["cls"] for r in t] == [1, 2]
    assert [r["resolution_a"] for r in t] == [8.0, 10.5], t
    assert [r["resolution_solvent_mask_a"] for r in t] == [8.0, 10.5]
    assert [r.get("resolution_last_iteration_a") for r in t] == [9.5, 12.0]


class _Stop(Exception):
    pass


def test_class_start_judges_duplicates_among_its_own_classes(tmp_path, monkeypatch):
    """InitialModel from 2D classes (start "classes", classes 1-3 of 4): a particle picked twice whose second pick sits
    in the rejected class 4 is not a duplicate of the job's particles - the duplicates are judged among the particles of
    the chosen classes (the rule's rows are the job's input, as for every job from a selection). Before, the rule ran on
    every classified particle: the class-1 pick was dropped for its better-scoring twin in class 4, which the class
    choice then dropped too (the particle lost), and duplicates_removed counted pairs outside the job's input."""
    from celeris import jobs_sources
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.jobspec import params_of
    from celeris.project import Project
    box, apix, per = 16, 2.0, 40
    prj = Project(str(tmp_path / "prj"))
    f = tmp_path / "mov" / "m_0.tif"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"m" * 600)
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, bin=1, dose_total=40, figures="none"))
    mid = int(prj.movies()["id"].iloc[0])
    prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), apix, (2048, 2048),
                       pp.CTFFit(15000.0, 14000.0, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=box, out_apix=apix, box_a_used=box * apix, particle_a=20.0,
                                     dark=False, picks=0), [mc], "ex")
    # 40 particles 100 A apart; particles 30-39 picked a second time 2 A from particles 0-9 (rows 30-39)
    xy = np.stack([100.0 + 100 * np.arange(per), np.full(per, 400.0)], 1)
    xy[30:] = xy[:10] + [2.0, 0.0]
    uid = prj.add_particles(ex, mid, xy, np.random.default_rng(0).normal(size=(per, box, box)).astype(np.float32),
                            apix, columns=dict(score=np.ones(per)))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=per, box=box))
    cls = np.zeros(per, np.int16)
    cls[10:20], cls[20:30], cls[30:] = 1, 2, 3                      # the second picks in class 4
    c2 = prj.new_job("Class2D", params_of(jobs.Class2DSettings()) | dict(particles=ex.id, n_classes=4), [ex], "c2")
    prj.table(c2, "particles").write(dict(uid=np.asarray(uid, np.int64), cls=cls), np.full(per, mid, np.uint32))
    prj.consolidate(c2)
    prj.write_mrc(c2.out("classes.mrcs"), np.zeros((4, 8, 8), np.float32), 1.0)
    prj.set_status(c2, "finished", dict(particles=per, classes=4, max_res_a=8.0))
    maxprob = np.full(per, 0.5)
    maxprob[30:] = 0.9                                              # the junk twins score better
    r2d = SimpleNamespace(pops=np.bincount(cls, minlength=4), labels=cls.astype(np.int64), idx=np.arange(per),
                          maxprob=maxprob, offsets=np.zeros((per, 2)), images=np.zeros((4, 8, 8), np.float32),
                          psi=np.zeros(per))
    seen = {}

    def session(project, c, src, *a, **k):
        return SimpleNamespace(results={"2d": r2d}, clf=SimpleNamespace(p=SimpleNamespace(diameter_a=20.0))), None

    def run(clf, r, outdir, prm, classes=None, log=print, **k):
        seen.update(labels=np.asarray(r.labels).copy(), classes=np.asarray(classes))
        raise _Stop
    monkeypatch.setattr(jobs_initial, "_session", session)
    monkeypatch.setattr(jobs_initial, "_as_classified", lambda *a, **k: None)
    for mod in (jobs, jobs_sources, jobs_initial):
        monkeypatch.setattr(mod, "duplicate_distance", lambda project, pj: 10.0)
    monkeypatch.setattr(ab, "run", run)
    logs = []
    j = prj.new_job("InitialModel", params_of(jobs.InitialModelSettings(start="classes", classes=(1, 2, 3))) |
                    dict(class2d=c2.id), [c2], "im")
    import pytest
    with pytest.raises(_Stop):
        jobs_initial.run_initial_model(prj, j, log=logs.append)
    used = (seen["labels"] >= 0) & seen["classes"][np.maximum(seen["labels"], 0)]
    assert used.sum() == 30, (used.sum(), [x for x in logs if "dup" in x])    # every particle of classes 1-3 kept
    assert not any("duplicate" in x and "left out" in x for x in logs), logs


def test_particle_start_says_when_duplicates_are_not_checked(tmp_path, monkeypatch):
    """start particles: when the duplicate distance cannot be found the duplicates are not checked, and the log says so
    (before: the distance was set to 0 silently, and remove_duplicates with 0 checks nothing without a word)."""
    import pytest
    prj, ex = _project(tmp_path)
    clf = SimpleNamespace(dev=torch.device("cpu"), box_a=16.0, p=SimpleNamespace(diameter_a=12.0), envelope_a=0.0, N=240)

    def ses3d(project, job, src, *a, **k):
        return SimpleNamespace(clf=clf), clf, {}

    def run(clf_, outdir, prm, rs, dedup=None, **k):
        keep = dedup(np.zeros((240, 2)), np.ones(240), np.arange(240))
        assert keep.all()
        raise _Stop

    def no_distance(project, pj):
        raise KeyError("diameter_a")
    from celeris import jobs_hetero, jobs_refine3d, jobs_sources
    for mod in (jobs, jobs_initial, jobs_hetero):
        monkeypatch.setattr(mod, "session_3d", ses3d)
    for mod in (jobs, jobs_sources, jobs_initial, jobs_refine3d):
        monkeypatch.setattr(mod, "duplicate_distance", no_distance)
    monkeypatch.setattr(sgd3d, "run_particles", run)
    logs = []
    j = jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(diameter_a=12.0, band="standard"))
    with pytest.raises(_Stop):
        jobs_initial.run_initial_model(prj, j, log=logs.append)
    assert any("duplicates not checked" in x for x in logs), logs
