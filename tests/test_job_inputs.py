# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Job inputs (jobinputs.py, docs/job-inputs.md): a particles input takes any job holding particles or poses and
resolves it to particle images + poses + classes; maps may be one class ("job:class"); many inputs take lists; old
parameters (particles = an Extract job, poses = a Refine3D job) keep working; CtfRefine / Polish take any refinement.
A synthetic project of catalog entries and particle tables: nothing runs, no GPU.

    pytest -q tests/test_job_inputs.py
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from celeris import jobinputs as ji
from celeris import jobs, jobspec, plotstyle, scheduler
from celeris.project import Project

N = 60


def _poses(n, rng, **extra):
    return dict(uid=np.arange(n, dtype=np.int64), rot=rng.uniform(-180, 180, n).astype(np.float32),
                tilt=rng.uniform(0, 180, n).astype(np.float32), psi=rng.uniform(-180, 180, n).astype(np.float32),
                shift_x_a=np.zeros(n, np.float32), shift_y_a=np.zeros(n, np.float32),
                half=(np.arange(n) % 2).astype(np.uint8), fit=np.ones(n, np.float32), **extra)


def _maps(job, prefix="", box=24, apix=2.0, fsc_none=False):
    from celeris import abinitio as ab
    g = torch.linspace(-1, 1, box)
    r = torch.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    v = torch.exp(-(r / 0.4) ** 2)
    for nm in ("map", "map_nomask", "half1_unfil", "half2_unfil"):
        ab._save_mrc(job.out(f"{prefix}{nm}.mrc"), v, apix)
    ab._save_mrc(job.out(f"{prefix}mask.mrc"), (r < 0.8).float(), apix)


@pytest.fixture()
def P(tmp_path):
    rng = np.random.default_rng(1)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.new_job("Extract", dict(picks=99, micrographs=98, box=24, out_apix=2.0, box_a_used=48.0, particle_a=30.0,
                                     dark=True), [], "fake")
    prj.table(ex, "particles").write(dict(uid=np.arange(N, dtype=np.int64), x_a=np.arange(N, dtype=np.float32) * 100,
                                          y_a=np.zeros(N, np.float32)), np.ones(N, np.uint32))
    prj.set_status(ex, "finished", dict(particles=N, box=24))
    c2 = prj.new_job("Class2D", jobspec.params_of(jobs.Class2DSettings()) | dict(particles=ex.id), [ex], "c2")
    prj.table(c2, "particles").write(dict(uid=np.arange(N, dtype=np.int64), cls=np.zeros(N, np.int16)),
                                     np.ones(N, np.uint32))
    prj.set_status(c2, "finished", dict(particles=N, classes=5))
    sel = prj.select(c2, np.arange(50), "kept")                                  # Select of 2D classes
    r3 = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(particles=sel.id), [sel], "r3")
    prj.table(r3, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    _maps(r3)
    prj.set_status(r3, "finished", dict(resolution_a=3.2, sym="C1", particles=50, box=24, apix=2.0,
                                        fsc_solvent=[1.0] * 13))
    het = prj.new_job("HeteroRefine", dict(particles=sel.id, poses=r3.id, references=[str(r3.id)] * 3), [sel, r3],
                      "het")
    prj.table(het, "particles").write(_poses(50, rng, cls=(np.arange(50) % 3).astype(np.int16)), np.ones(50, np.uint32))
    tab = []
    for k in (1, 2, 3):
        _maps(het, f"class{k:02d}_")
        tab.append(dict(cls=k, particles=[17, 17, 16][k - 1], share=0.33, resolution_a=[3.5, 6.0, 9.0][k - 1]))
        with open(het.out(f"class{k:02d}_fsc.json"), "w", encoding="utf-8") as f:
            json.dump(dict(box_a=48.0, resolution_a=tab[-1]["resolution_a"], curves=dict(corrected=[1.0] * 13)), f)
    prj.set_status(het, "finished", dict(particles=50, classes=3, class_table=tab))
    mask = prj.new_job("MaskCreate", dict(map=r3.id), [r3], "m")
    prj.set_status(mask, "finished", {})
    lr = prj.new_job("LocalRefine", dict(particles=ex.id, poses=r3.id, mask=mask.id, reference=r3.id), [ex, r3, mask],
                     "lr")
    prj.table(lr, "particles").write(_poses(N, rng), np.ones(N, np.uint32))
    _maps(lr)
    fsc = [1.0] * 10 + [0.5, None, None]                             # LocalRefine: None where the FSC is NaN
    prj.set_status(lr, "finished", dict(resolution_a=3.6, particles=N, box=24, apix=2.0, fsc_box_a=40.0,
                                        fsc_solvent=fsc))
    ctf = prj.new_job("CtfRefine", dict(refine=r3.id, particles=ex.id, select=sel.id, picks=99, micrographs=98, box=24,
                                        out_apix=2.0), [r3, sel], "ctf")
    prj.set_status(ctf, "finished", dict(refined=50))
    pol = prj.new_job("Polish", dict(refine=r3.id, particles=ex.id, picks=99, micrographs=98, box=24, out_apix=2.0),
                      [r3, sel], "pol")
    prj.set_status(pol, "finished", dict(particles=50, box=24))
    sx = prj.new_job("SymExpand", dict(poses=r3.id, particles=sel.id, sym="C2"), [sel, r3], "sx")
    prj.table(sx, "particles").write(_poses(50, rng, copy=np.zeros(50, np.int16)), np.ones(50, np.uint32))
    prj.set_status(sx, "finished", dict(particles=50, rows=100, copies=2))
    sub = prj.new_job("Subtract", dict(particles=sel.id, poses=r3.id, mask=mask.id, source=ex.id, picks=99,
                                       micrographs=98, box=24, out_apix=2.0), [sel, r3, mask], "sub")
    prj.table(sub, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    prj.set_status(sub, "finished", dict(images=50, box=24))
    lrs = prj.new_job("LocalRefine", dict(particles=sub.id, poses=sub.id, mask=mask.id, reference=r3.id),
                      [sub, mask, r3], "lr_sub")
    prj.table(lrs, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    _maps(lrs)
    prj.set_status(lrs, "finished", dict(resolution_a=3.7, particles=50, box=24, apix=2.0, fsc_solvent=[1.0] * 13))
    im = prj.new_job("InitialModel", dict(class2d=c2.id, n_models=1), [c2], "im")
    prj.table(im, "particles").write(_poses(40, rng), np.ones(40, np.uint32))
    _maps(im)
    prj.set_status(im, "finished", dict(resolution_a=8.0, particles=40))
    sel3 = prj.select(het, np.arange(0, 50, 3), "het_class1")                       # Select of 3D classes
    return dict(prj=prj, ex=ex, c2=c2, sel=sel, r3=r3, het=het, mask=mask, lr=lr, ctf=ctf, pol=pol, sx=sx, sub=sub,
                lrs=lrs, im=im, sel3=sel3)


def test_resolve_each_job(P):
    prj = P["prj"]
    want = {   # chosen: (images, poses)
        "ex": ("ex", None), "sel": ("sel", None), "r3": ("sel", "r3"), "het": ("sel", "het"), "lr": ("ex", "lr"),
        "ctf": ("ctf", "r3"), "pol": ("pol", "r3"), "sx": ("sel", "sx"), "sub": ("sub", "sub"), "lrs": ("sub", "lrs"),
        "im": ("ex", "im"), "sel3": ("sel3", "het"),
    }
    for k, (im, q) in want.items():
        r = ji.resolve_particles(prj, P[k].id)
        assert r["images"].id == P[im].id, k
        assert (r["poses"].id if r["poses"] is not None else None) == (P[q].id if q else None), k
    r = ji.resolve_particles(prj, f"{P['het'].id}:2")
    assert r["classes"] == (2,) and r["poses"].id == P["het"].id
    with pytest.raises(ValueError, match="no classes"):
        ji.resolve_particles(prj, f"{P['r3'].id}:2")


def test_alignment_jobs_as_particles(P):
    prj, r3, het, sel = P["prj"], P["r3"], P["het"], P["sel"]
    j = jobs.new_job(prj, "Refine3D", {"particles": r3.id})
    assert (j.params["particles"], j.params["poses"], j.params["reference"]) == (sel.id, r3.id, r3.id)
    j = jobs.new_job(prj, "Refine3D", {"particles": f"{het.id}:2"})                 # one class: its particles and map
    assert (j.params["particles"], j.params["poses"]) == (sel.id, het.id)
    assert list(j.params["classes"]) == [2] and j.params["reference_class"] == 2
    # a class chosen with a poses job without classes given too (the form's prefill): the class's own job's poses
    j = jobs.new_job(prj, "Refine3D", {"particles": f"{het.id}:2", "poses": r3.id})
    assert (j.params["particles"], j.params["poses"]) == (sel.id, het.id) and list(j.params["classes"]) == [2]
    j = jobs.new_job(prj, "Modes3D", {"particles": f"{het.id}:2", "poses": r3.id})
    assert j.params["poses"] == het.id and list(j.params["classes"]) == [2]
    # a class left in the settings (copied from an earlier job) with poses without classes: dropped, all particles
    j = jobs.new_job(prj, "Modes3D", {"particles": sel.id, "poses": r3.id}, {"classes": [4]})
    assert (j.params["particles"], j.params["poses"]) == (sel.id, r3.id) and not j.params.get("classes")
    j = jobs.new_job(prj, "Modes3D", {"particles": r3.id}, {"classes": [4]})
    assert j.params["poses"] == r3.id and not j.params.get("classes")
    assert ji.resolve_text(prj, "Modes3D", {"particles": r3.id})["__pose_classes"] is False
    assert ji.resolve_text(prj, "Modes3D", {"particles": f"{het.id}:2"})["__pose_classes"] is True
    j = jobs.new_job(prj, "Refine3D", {"particles": P["ctf"].id})                  # CTF-refined: its refinement's poses
    assert (j.params["particles"], j.params["poses"]) == (P["ctf"].id, r3.id)
    j = jobs.new_job(prj, "Refine3D", {"particles": P["ctf"].id, "poses": "none"}, {"reference_map": "x.mrc"})
    assert j.params["poses"] is None                                                 # explicitly no poses
    j = jobs.new_job(prj, "Class3D", {"particles": P["sel3"].id})                     # Select of 3D classes
    assert (j.params["particles"], j.params["poses"]) == (P["sel3"].id, het.id)
    j = jobs.new_job(prj, "LocalRefine", {"particles": P["sub"].id, "mask": P["mask"].id})
    assert (j.params["particles"], j.params["poses"]) == (P["sub"].id, P["sub"].id)
    j = jobs.new_job(prj, "Subtract", {"particles": r3.id, "mask": P["mask"].id})
    assert (j.params["particles"], j.params["poses"]) == (sel.id, r3.id)
    j = jobs.new_job(prj, "SymExpand", {"poses": f"{het.id}:3"}, {"sym": "C2"})
    assert j.params["poses"] == het.id and list(j.params["classes"]) == [3]
    j = jobs.new_job(prj, "Class2D", {"particles": r3.id})                           # poses irrelevant: the images
    assert j.params["particles"] == sel.id
    with pytest.raises(ValueError, match="Select job of that class"):
        jobs.new_job(prj, "Class2D", {"particles": f"{het.id}:1"})
    with pytest.raises(ValueError, match="holds 2D classes: choose a Select"):
        jobs.new_job(prj, "Class2D", {"particles": P["c2"].id})
    j = jobs.new_job(prj, "Modes3D", {"particles": P["lr"].id})       # a LocalRefine's poses: its region (modes.Posed)
    assert j.params["poses"] == P["lr"].id
    j = jobs.new_job(prj, "Modes3D", {"particles": r3.id})
    assert (j.params["particles"], j.params["poses"]) == (sel.id, r3.id)


def test_initial_model_takes_any_particle_job(P):
    """Ab initio takes the particles of every job holding particle images or poses (docs/job-inputs.md: a particles
    input takes any such job), stored as the job chosen: it reads that job's own particles (a refinement of one class
    holds only that class), ignores the poses and grows the map from the particles; 2D classes only when the input has
    them. A class of a job with 3D classes ("job:class") takes that class's particles."""
    prj, r3, het, sel = P["prj"], P["r3"], P["het"], P["sel"]
    for k in ("r3", "het", "lr", "sub", "lrs", "im", "sel3", "ctf", "pol", "sel", "ex", "sx"):   # (sx: symmetry copies
        #                                         of poses of one image each - each particle read once)
        j = jobs.new_job(prj, "InitialModel", {"class2d": P[k].id})
        if k == "sel":                          # a Select of 2D classes: stored as ever (its Class2D, select = it)
            assert (j.params["class2d"], j.params["select"]) == (P["c2"].id, sel.id)
        else:
            assert j.params["class2d"] == P[k].id, k
        assert j.params["start"] == "particles", k
        assert ji.resolve_particles(prj, j.id)["poses"].id == j.id, k        # its own poses for the next job
    j = jobs.new_job(prj, "InitialModel", {"class2d": P["c2"].id})       # a 2D classification: as before
    assert j.params["class2d"] == P["c2"].id
    j = jobs.new_job(prj, "InitialModel", {"class2d": f"{het.id}:2"})     # one 3D class: its particles
    assert j.params["class2d"] == het.id and list(j.params["classes"]) == [2] and j.params["start"] == "particles"
    with pytest.raises(ValueError, match="class 5"):
        jobs.new_job(prj, "InitialModel", {"class2d": f"{het.id}:5"})
    j = jobs.new_job(prj, "InitialModel", {"class2d": r3.id}, {"classes": [2]})   # no classes in a Refine3D: dropped
    assert not j.params.get("classes")
    with pytest.raises(ValueError, match="no 2D classes"):
        jobs.new_job(prj, "InitialModel", {"class2d": r3.id}, {"start": "classes"})
    # the chooser offers what make takes, the classification's classes inside its card
    ids = {c["id"] for c in ji.candidates(prj, "InitialModel", "class2d")}
    assert {P[k].id for k in ("r3", "het", "lr", "sub", "im", "sel3", "ctf", "pol", "sel", "ex", "c2", "sx")} <= ids
    spec = ji._reg()["InitialModel"]
    i = next(x for x in spec.inputs if x.name == "class2d")
    assert jobspec.describe_input(spec, i)["classes"] is True
    for t in ("Refine3D", "HeteroRefine", "Class3D", "LocalRefine", "Reconstruct", "Sieve", "InitialModel",
              "ModeMaps", "SymExpand", "ImportParticles", "Subtract", "SubParticles", "ParticleSets", "Select"):
        assert t in i.types, t
    assert "TemplateMatch" not in i.types and "MaskCreate" not in i.types


def test_initial_model_reads_the_input_job_particles(P):
    """The particles an ab initio from an alignment job uses: that job's own (by uid), a class's only; images from
    the job that holds them."""
    from celeris import jobs_initial
    prj, r3, het = P["prj"], P["r3"], P["het"]
    assert jobs_initial.class_particle_uids(prj, r3, ()) is None                     # every particle of the job
    u = jobs_initial.class_particle_uids(prj, het, (2,))
    assert np.array_equal(u, np.arange(50)[np.arange(50) % 3 == 1])                    # cls is 0-based in the table
    assert np.array_equal(jobs_initial.class_particle_uids(prj, P["c2"], (1,)), np.arange(N))   # 2D classes as before
    j = jobs.new_job(prj, "InitialModel", {"class2d": f"{het.id}:3"})
    assert ji.images_of(prj, j).id == P["sel"].id
    assert prj.aligned_particles(j).id == P["ex"].id
    assert ji._drawn_fixed(prj, j) is None        # a class's particles are no fixed set of their own (a Select)


def test_initial_model_class_of_an_old_modemaps(tmp_path):
    """A ModeMaps job written before cls_base: its table may be 1-based; class k of it is the class its page shows as
    k (latent.page_classes), not label k - 1."""
    from celeris import jobs_initial
    prj = Project(str(tmp_path / "mm"))
    for base, base_key in ((1, None), (0, 0)):
        m = prj.new_job("ModeMaps", dict(kind="bins"), [], f"mm{base}")
        prj.table(m, "particles").write(dict(uid=np.arange(9, dtype=np.int64), cls=np.repeat([0, 1, 2], 3) + base),
                                        np.ones(9, np.uint32))
        summ = dict(kind="bins", classes=3, class_table=[dict(cls=k, particles=3) for k in (1, 2, 3)])
        if base_key is not None:
            summ["cls_base"] = base_key
        prj.set_status(m, "finished", summ)
        assert jobs_initial.class_particle_uids(prj, prj.job(m.id), [2]).tolist() == [3, 4, 5], base


def test_class_averages_and_learned_picker_take_every_pose_job(P):
    """ClassAverages (classes by viewing direction from 3D poses) and DeepPick's good particles take every job holding
    3D poses of particles, not a hand-made list: a Reconstruct's poses (it holds them with their half sets) as a
    Refine3D's."""
    prj, sel = P["prj"], P["sel"]
    rng = np.random.default_rng(3)
    rec = prj.new_job("Reconstruct", dict(particles=sel.id, poses=P["r3"].id), [sel, P["r3"]], "rec")
    prj.table(rec, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    _maps(rec)
    prj.set_status(rec, "finished", dict(resolution_a=3.4, particles=50, box=24, apix=2.0))
    j = jobs.new_job(prj, "ClassAverages", {"class2d": rec.id})
    assert (j.params["poses_from"], j.params["poses"]) == (rec.id, rec.id)
    reg = ji._reg()
    for t in ("Reconstruct", "Sieve"):
        assert t in next(i for i in reg["ClassAverages"].inputs if i.name == "class2d").types, t
    pos = next(i for i in reg["DeepPick"].inputs if i.name == "positives").types
    for t in ("Refine3D", "HeteroRefine", "Class3D", "LocalRefine", "Reconstruct", "Sieve", "InitialModel", "SymExpand",
              "ModeMaps"):
        assert t in pos, t


def test_old_style_params(P):
    prj, ex, r3 = P["prj"], P["ex"], P["r3"]
    j = jobs.new_job(prj, "Refine3D", {"particles": ex.id, "poses": r3.id})           # as the dashboard made them
    assert (j.params["particles"], j.params["poses"], j.params["reference"]) == (ex.id, r3.id, r3.id)
    j = jobs.new_job(prj, "Refine3D", {"particles": P["sel"].id, "poses": P["lr"].id})  # override: other poses
    assert j.params["poses"] == P["lr"].id
    # a job stored before input kinds (no settings_version keys beyond the old ones) reruns with the same inputs
    old = prj.new_job("Refine3D", dict(particles=ex.id, poses=r3.id, reference=r3.id, sym="C1", classes=[]), [ex, r3])
    new, _ = jobs.rerun(prj, old.id)
    assert (new.params["particles"], new.params["poses"], new.params["reference"]) == (ex.id, r3.id, r3.id)
    with pytest.raises(ValueError, match="make an InitialModel"):                    # one map K times: refused now
        scheduler.queue_rerun(prj, P["het"].id)
    h2 = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, poses=r3.id, references=[str(r3.id), "decoy", "decoy"]),
                     [P["sel"], r3], "het2")
    q = scheduler.queue_rerun(prj, h2.id)                                            # references kept in the settings
    assert q.params["references"] == [str(r3.id), "decoy", "decoy"]
    lab = jobs.new_job(prj, "Refine3D", {"particles": ex.id, "poses": r3.id}, label="agent_x")
    assert scheduler.queue_rerun(prj, lab.id).label == "agent_x"                     # run again: the label stays


def test_reruns_keep_the_fsc_bridge_rule(P):
    """jobs.rerun and scheduler.queue_rerun copy the FSC bridge rule the old job ran with (a parameter, not a setting:
    settings_of drops it): explicit 1 -> 1, no key (a job made before it) -> 1, 2 -> 2; a new job gets 2."""
    prj, ex, r3 = P["prj"], P["ex"], P["r3"]
    made = []
    for rule in (1, None, 2):
        old = prj.new_job("Refine3D", dict(particles=ex.id, poses=r3.id, reference=r3.id, sym="C1", classes=[]),
                          [ex, r3])
        with prj._db() as c:
            if rule is None:
                c.execute("UPDATE jobs SET params=json_remove(params, '$.fsc_bridge_rule') WHERE id=?", (old.id,))
            else:
                c.execute("UPDATE jobs SET params=json_set(params, '$.fsc_bridge_rule', ?) WHERE id=?", (rule, old.id))
        prj.set_status(old, "finished", {})
        made.append((rule, prj.job(old.id)))
    for rule, old in made:
        want = 1 if rule in (1, None) else 2
        assert ("fsc_bridge_rule" in old.params) == (rule is not None)
        new, _ = jobs.rerun(prj, old.id)
        assert prj.job(new.id).params["fsc_bridge_rule"] == want, (rule, new.params)
        q = scheduler.queue_rerun(prj, old.id)
        assert q.id != old.id and prj.job(q.id).params["fsc_bridge_rule"] == want, (rule, q.params)
    assert jobs.new_job(prj, "Refine3D", {"particles": ex.id, "poses": r3.id}).params["fsc_bridge_rule"] == 2


def test_many_inputs_round_trip(P):
    prj, r3, het, lr = P["prj"], P["r3"], P["het"], P["lr"]
    spec = jobs.registry()["HeteroRefine"]
    d = {i["name"]: i for i in jobspec.describe(spec)["inputs"]}
    assert d["references"]["many"] and d["references"]["setting"] and d["references"]["kind"] == "map"
    assert d["references"]["special"] == ["decoy", "lattice"] and "Sharpen" in d["references"]["types"]
    assert [i.name for i in jobspec.make_inputs(spec)] == ["particles", "poses"]
    j0 = jobs.new_job(prj, "HeteroRefine", {"particles": P["sel"].id, "references": [r3.id, "decoy"]})
    assert j0.params.get("poses") in (None, "", "none")    # a 2D selection brings no poses: the global search finds them
    with pytest.raises(ValueError, match="global_search off"):
        jobs.new_job(prj, "HeteroRefine", {"particles": P["sel"].id, "references": [r3.id, "decoy"]},
                     {"global_search": False})
    j = jobs.new_job(prj, "HeteroRefine", {"particles": r3.id, "references": f"{r3.id}, {het.id}:2, decoy"})
    assert j.params["poses"] == r3.id and j.params["references"] == [str(r3.id), f"{het.id}:2", "decoy"]
    s = jobspec.settings_of(prj.job(j.id), spec.settings)
    assert tuple(str(x) for x in s.references) == (str(r3.id), f"{het.id}:2", "decoy")
    with pytest.raises(ValueError, match="required"):
        jobs.new_job(prj, "HeteroRefine", {"particles": r3.id})
    with pytest.raises(ValueError, match="references takes a map; .* holds particle images"):
        jobs.new_job(prj, "HeteroRefine", {"particles": r3.id, "references": [P["ex"].id, r3.id]})
    v = jobs.new_job(prj, "VolumeTools", {"map": r3.id, "locals": [lr.id]}, {"operation": "composite"})
    assert list(v.params["locals"]) == [lr.id]
    # a queued job's many input follows a repointed job
    prj.set_status(j, "queued")
    n = scheduler.change_inputs(prj, j.id, {"references": [r3.id, f"{het.id}:3"]})
    assert n.id != j.id and n.params["references"] == [str(r3.id), f"{het.id}:3"]


def test_ctfrefine_polish_from_any_refinement(P):
    from celeris import polish
    prj, lr, het, ex = P["prj"], P["lr"], P["het"], P["ex"]
    c = jobs.new_job(prj, "CtfRefine", {"refine": lr.id})
    assert (c.params["refine"], c.params["particles"]) == (lr.id, ex.id)
    p = jobs.new_job(prj, "Polish", {"refine": lr.id})                                # 3.6 A
    assert (p.params["refine"], p.params["particles"]) == (lr.id, ex.id)
    c = jobs.new_job(prj, "CtfRefine", {"refine": f"{het.id}:1"})                     # one class: cls
    assert c.params["cls"] == 1 and c.params["particles"] == ex.id and c.params["select"] == P["sel"].id
    with pytest.raises(ValueError, match="has classes"):
        jobs.new_job(prj, "CtfRefine", {"refine": het.id})
    with pytest.raises(ValueError, match="worse than"):                               # class 2 at 6 A: refused only
        jobs.new_job(prj, "Polish", {"refine": f"{het.id}:2"}, {"min_resolution_a": 4.5})   # with a limit set
    with pytest.raises(ValueError, match="subtracted"):
        jobs.new_job(prj, "Polish", {"refine": P["lrs"].id})
    with pytest.raises(ValueError, match="holds no map: its map is the one of"):
        jobs.new_job(prj, "CtfRefine", {"refine": P["sx"].id})
    # what they read: the class's poses, the half maps (LocalRefine: FSC over its local box, None where NaN)
    q = jobs.refinement_poses(prj, het, 2)
    assert len(q["uid"]) == 17 and set(np.asarray(q["cls"]).tolist()) == {1}
    vols = polish._half_maps(prj, lr, 24, 2.0, 8.0, torch.device("cpu"))
    assert len(vols) == 2
    vols = polish._half_maps(prj, het, 24, 2.0, 8.0, torch.device("cpu"), cls=2)
    assert len(vols) == 2
    t = set(jobs.registry()["CtfRefine"].inputs[0].types)
    assert {"Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "InitialModel"} <= t and "SymExpand" not in t


def test_ctfrefine_from_particle_jobs(P):
    """An earlier CtfRefine or a Polish: their images, at the poses and half maps of the refinement behind them; a
    rerun keeps that input. An Extract has neither poses nor maps."""
    from celeris.jobspec import input_refs
    prj, r3, ex = P["prj"], P["r3"], P["ex"]
    for src in (P["ctf"], P["pol"]):
        c = jobs.new_job(prj, "CtfRefine", {"refine": src.id})
        assert (c.params["refine"], c.params["particles"], c.params["input_job"]) == (r3.id, src.id, src.id)
        assert src.name in prj.lineage(c)
        assert input_refs(jobs.registry()["CtfRefine"], c.params) == [src.id]
    assert ji.refinement_behind(prj, ex) is None
    with pytest.raises(ValueError, match="holds no 3D poses"):
        jobs.new_job(prj, "CtfRefine", {"refine": ex.id})
    c = jobs.new_job(prj, "CtfRefine", {"refine": r3.id})                             # from a refinement: as before
    assert c.params["particles"] != r3.id and "input_job" not in c.params


def test_2d_selection_has_two_outputs(tmp_path):
    """Choosing 2D classes makes the Select of the kept classes and one of the rest: both particle inputs, with the
    right particles; no next-step suggestion on the rejected one, nor a second job per Live round."""
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(box=24, out_apix=2.0), [], "ex")
    uid = np.arange(1, 41, dtype=np.int64)
    prj.table(ex, "particles").write(dict(uid=uid), np.ones(40, np.uint32))
    prj.set_status(ex, "finished", dict(particles=40))
    c = prj.new_job("Class2D", dict(particles=ex.id), [ex], "c")
    cls = np.arange(40) % 4
    prj.table(c, "particles").write(dict(uid=uid, cls=cls), np.ones(40, np.uint32))
    prj.set_status(c, "finished", dict(particles=40, classes=4))
    s = jobs.select_classes(prj, c, [1, 3])
    r = prj.job(s.params["rejected_job"])
    assert r.params["rejected_of"] == s.id and r.params["classes"] == [2, 4] and r.status == "finished"
    assert "_rejected_" in r.name and r.params["rejected_of"] == s.id
    from celeris.jobspec import key_of                         # the job list's key: left out, not "kept"
    assert key_of("Select", prj.summary_of(r)) == "20 left out" and key_of("Select", prj.summary_of(s)) == "20 kept"
    s2 = prj.select(c, uid[:5], note="classes left out by hand earlier")   # a note's words decide nothing
    assert key_of("Select", prj.summary_of(s2)) == "5 kept"
    from celeris.gallery import class_gallery                  # the left-out output says so: its "kept" are not the user's
    prj.write_mrc(c.out("classes.mrcs"), np.zeros((4, 8, 8), np.float32), 1.0)
    assert "rejected_of" not in class_gallery(prj, s.id)
    g = class_gallery(prj, r.id)
    assert g["rejected_of"] == s.name and g["chosen"] == [2, 4]
    assert set(prj.selected_uids(s)) == set(uid[np.isin(cls, [0, 2])])
    assert set(prj.selected_uids(r)) == set(uid[np.isin(cls, [1, 3])]) == set(prj.selected_uids(s, rejected=True))
    assert {s.id, r.id} <= {x["id"] for x in ji.candidates(prj, "Refine3D", "particles")}
    assert jobs.new_job(prj, "Class2D", {"particles": r.id}).params["particles"] == r.id
    assert ji.suggest_next(prj, r) == []                    # not even ExportParticles
    assert [x["type"] for x in ji.suggest_next(prj, s)][:2] == ["Class2D", "InitialModel"]   # (no picks: no Extract)
    n = len(prj.jobs())
    jobs.select_classes(prj, c, [1], label="live_of001")
    assert len(prj.jobs()) == n + 1
    jobs.select_classes(prj, c, [1, 2, 3, 4])                        # nothing left out: one job
    assert len(prj.jobs()) == n + 2


def test_cards_prefill_and_next(P):
    prj, r3, het, ex = P["prj"], P["r3"], P["het"], P["ex"]
    cards = {c["id"]: c for c in ji.candidates(prj, "Refine3D", "particles")}
    assert {r3.id, het.id, ex.id, P["sel"].id} <= set(cards) and P["c2"].id not in cards
    assert cards[r3.id]["poses"]["id"] == r3.id and cards[r3.id]["resolution_a"] == 3.2
    assert [c["cls"] for c in cards[het.id]["classes"]] == [1, 2, 3]
    assert cards[P["ctf"].id]["poses"]["id"] == r3.id and "poses from Refine3D" in cards[P["ctf"].id]["text"]
    assert {r3.id, het.id, P["lr"].id, P["lrs"].id, P["im"].id, P["ctf"].id, P["pol"].id} \
        == {c["id"] for c in ji.candidates(prj, "CtfRefine", "refine")} - {P["sel"].id}
    # the newest alignments: the newest refinement of these particles (a classification: its best class)
    pf = ji.prefill(prj, "Refine3D", {}, from_ref=ex.id)          # LocalRefine 7 refined these very particles (not
    assert pf["inputs"] == {"particles": P["lr"].id}                # the newer one of subtracted particles)
    assert "poses from LocalRefine" in pf["notes"]["particles"]
    pf = ji.prefill(prj, "Refine3D", {}, from_ref=P["sel"].id)      # a 2D selection: the refinement of it ... or of a
    assert pf["inputs"]["particles"] in (P["lr"].id, P["sel"].id)   # superset, with these particles
    pf = ji.prefill(prj, "CtfRefine", {}, from_ref=r3.id)
    assert pf["inputs"]["refine"] == r3.id and "poses from Refine3D" in pf["notes"]["refine"]
    pf = ji.prefill(prj, "Class3D", {})
    assert pf["inputs"]["particles"] and "particles" in pf["notes"]["particles"]
    nx = ji.suggest_next(prj, r3.id)                # CTF-refined and polished already; a mask of it exists
    assert {"CtfRefine", "Polish", "MaskCreate"}.isdisjoint(x["type"] for x in nx)
    assert nx[0]["type"] == "LocalRefine" and nx[0]["inputs"] == {"particles": r3.id, "mask": P["mask"].id}
    nx = ji.suggest_next(prj, P["lr"].id)          # 3.6 A, nothing made from it yet
    assert nx[0]["type"] == "CtfRefine" and nx[0]["inputs"] == {"refine": P["lr"].id} and "3.60 Å" in nx[0]["why"]
    nx = ji.suggest_next(prj, het.id)
    assert nx[0]["type"] == "Select" and any(x["inputs"].get("particles") == f"{het.id}:1" for x in nx)
    nx = [x["type"] for x in ji.suggest_next(prj, ex.id) if x["type"] not in ("ExportParticles", "ParticleSets")]
    assert nx[0] == "Class2D" and nx[-1] == "InitialModel"     # a plain extraction: 2D first (refinement of it after)


def _refinement_on(prj, mc_params, res, label, ex_params=None, between=None):
    """MotionCtf (mc_params) -> Extract (+ ex_params) [-> a particle job of type `between` on it] -> Refine3D at res
    A: a chain of catalog entries with tables, nothing run."""
    rng = np.random.default_rng(2)
    mc = prj.new_job("MotionCtf", dict(mc_params), [], f"mc_{label}")
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(picks=99, micrographs=mc.id, box=24, out_apix=2.0, box_a_used=48.0,
                                     particle_a=30.0, dark=True, **(ex_params or {})), [mc], f"ex_{label}")
    prj.table(ex, "particles").write(dict(uid=np.arange(N, dtype=np.int64), x_a=np.arange(N, dtype=np.float32) * 100,
                                          y_a=np.zeros(N, np.float32)), np.ones(N, np.uint32))
    prj.set_status(ex, "finished", dict(particles=N, box=24))
    if between:                                     # (a Subtract / SubParticles of the extraction: its own images)
        b = prj.new_job(between, dict(particles=ex.id, source=ex.id), [ex], f"{between.lower()}_{label}")
        prj.table(b, "particles").write(dict(uid=np.arange(N, dtype=np.int64), x_a=np.arange(N, dtype=np.float32) * 100,
                                             y_a=np.zeros(N, np.float32)), np.ones(N, np.uint32))
        prj.set_status(b, "finished", dict(particles=N, box=24))
        ex = b
    r = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(particles=ex.id), [ex], f"r_{label}")
    prj.table(r, "particles").write(_poses(N, rng), np.ones(N, np.uint32))
    _maps(r)
    prj.set_status(r, "finished", dict(resolution_a=res, sym="C1", particles=N, box=24, apix=2.0,
                                       fsc_solvent=[1.0] * 13))
    return r


def test_next_ctfrefine_band_on_a_coarse_map(P):
    """After a 24 A refinement both CtfRefine suggestions can be made and have a fit band (res_lo_a coarser than the
    map: the default 20 A to the map's 24 A held no frequency and the job failed when it ran); a CtfRefine made with
    that empty band is refused when made, with what to change."""
    prj = P["prj"]
    r = _refinement_on(prj, {}, 24.0, "coarse")
    ctf = [x for x in ji.suggest_next(prj, r.id, limit=20) if x["type"] == "CtfRefine"]
    assert {x.get("preset", "") for x in ctf} == {"", ji.HIGHRES_CTF[1]}
    for x in ctf:
        assert float(x["settings"]["res_lo_a"]) >= 24.0 * 1.5, x
        j = jobs.new_job(prj, "CtfRefine", x["inputs"], x["settings"])
        assert float(j.params["res_lo_a"]) > 24.0
    with pytest.raises(ValueError, match="res_lo_a"):
        jobs.new_job(prj, "CtfRefine", {"refine": r.id}, {})
    r3 = _refinement_on(prj, {}, 3.0, "fine_band")                 # a fine map: the default band, as before
    ctf = [x for x in ji.suggest_next(prj, r3.id, limit=20) if x["type"] == "CtfRefine"]
    assert ctf and all("res_lo_a" not in x["settings"] or x["settings"]["res_lo_a"] == 20.0 for x in ctf)


def test_next_no_ctfrefine_on_refocused_particles(P):
    """A refinement of particles a refocusing Extract cut gets no CtfRefine suggestion (CtfRefine refuses them when
    made: jobs.refuse_refocused)."""
    prj = P["prj"]
    r = _refinement_on(prj, {}, 4.0, "refocused", ex_params=dict(refocus=2))   # (within Next's Polish threshold)
    with pytest.raises(ValueError, match="refocus"):
        jobs.new_job(prj, "CtfRefine", {"refine": r.id}, {"res_lo_a": 30.0})
    nx = ji.suggest_next(prj, r.id, limit=20)
    assert "CtfRefine" not in [x["type"] for x in nx]
    assert "Polish" in [x["type"] for x in nx]                     # (Polish takes refocused particles)
    # (its text says what the default Polish fits: tracks, not the Bayesian model - motion "tracks" is the default)
    from celeris.polish import PolishSettings
    why = next(x["why"] for x in nx if x["type"] == "Polish")
    assert PolishSettings().motion == "tracks" and "track" in why and "Bayesian" not in why, why


@pytest.mark.parametrize("between", ["Subtract", "SubParticles"])
def test_next_polish_as_the_job_checks(P, between):
    """Polish is suggested only where polish_job would make it: a refinement of subtracted particles or sub-particles
    (whose extraction has movies) gets none."""
    prj = P["prj"]
    r = _refinement_on(prj, {}, 4.0, f"sub_{between}", between=between)   # (within Next's Polish threshold)
    with pytest.raises(ValueError, match="subtracted"):
        jobs.new_job(prj, "Polish", {"refine": r.id}, {})
    assert "Polish" not in [x["type"] for x in ji.suggest_next(prj, r.id, limit=20)]


def test_polish_accepts_a_coarse_refinement_by_default(P):
    """Polish sets no resolution limit by default: a refinement at 8 A is accepted by the chooser and made; with
    min_resolution_a 4.5 the make refuses it. Next still does not offer Polish there (advice, POLISH_SUGGEST_A)."""
    from celeris.polish import PolishSettings
    prj = P["prj"]
    r8 = _refinement_on(prj, {}, 8.0, "coarse8")
    assert PolishSettings().min_resolution_a == 0
    spec = jobs.registry()["Polish"]
    assert ji.input_refusal(prj, spec, spec.inputs[0], r8) is None
    with pytest.raises(ValueError, match="worse than 4.5"):
        jobs.new_job(prj, "Polish", {"refine": r8.id}, {"min_resolution_a": 4.5})
    assert "Polish" not in [x["type"] for x in ji.suggest_next(prj, r8.id, limit=20)]
    j = jobs.new_job(prj, "Polish", {"refine": r8.id}, {})
    assert j.type == "Polish"


def test_next_ctfrefine_polish_at_any_resolution(P):
    """CtfRefine is suggested after a refinement at any resolution (it applies its optics only when a held-out test
    supports them, and says that the defocus planes are applied as fitted), Polish only at POLISH_SUGGEST_A or better
    (advice: no gain at 6.8 - 8.9 A), with the high-resolution route beside them; never CtfRefine on negative stain or
    micrographs without a CTF."""
    from celeris.jobpresets import BUILTIN
    prj = P["prj"]
    r6 = _refinement_on(prj, {}, 6.0, "cryo")
    nx = ji.suggest_next(prj, r6.id, limit=20)
    kinds = [(x["type"], x.get("preset", "")) for x in nx]
    assert nx[0]["type"] == "Class3D"                              # a coarse map: heterogeneity first, as before
    assert ("CtfRefine", "") in kinds and "Polish" not in [k for k, _ in kinds]
    assert 6.0 > ji.POLISH_SUGGEST_A                                # (Next does not lead with Polish here)
    ctf = next(x for x in nx if x["type"] == "CtfRefine" and not x.get("preset"))
    assert ctf["inputs"] == {"refine": r6.id} and "6.00 Å" in ctf["why"] and "held-out test" in ctf["why"]
    assert "plane is applied as fitted" in ctf["why"]               # (no held-out test on the micrograph planes)
    assert "keeps only the terms" not in " ".join(x["why"] for x in nx)
    r45 = _refinement_on(prj, {}, 4.4, "near4")                     # within the threshold: suggested, accepted as is
    pol = next(x for x in ji.suggest_next(prj, r45.id, limit=20) if x["type"] == "Polish")
    assert "min_resolution_a" not in pol["settings"]
    jobs.new_job(prj, "Polish", pol["inputs"], pol["settings"])          # the suggestion can be made
    hi = next(x for x in nx if x.get("preset") == ji.HIGHRES_CTF[1])
    want = next(p for p in BUILTIN if (p["type"], p["name"]) == ji.HIGHRES_CTF)["values"]
    assert hi["type"] == "CtfRefine" and hi["inputs"] == {"refine": r6.id} and hi["title"]
    assert all(hi["settings"][k] == v for k, v in want.items())
    assert hi["preset_keys"] == sorted(want)       # (the dashboard opens the form on the rest and applies the preset)
    assert ji.HIGHRES_REFINE[1] in hi["why"]
    # at 3 A: CtfRefine first (no Class3D; a finer extraction may come before it), Polish, then the route; Polish
    # without a changed check
    r3a = _refinement_on(prj, {}, 3.0, "fine")
    nx = [x for x in ji.suggest_next(prj, r3a.id, limit=20) if x["type"] != "Extract"]
    assert [(x["type"], x.get("preset", "")) for x in nx[:3]] == [("CtfRefine", ""), ("Polish", ""),
                                                                   ("CtfRefine", ji.HIGHRES_CTF[1])]
    assert "min_resolution_a" not in next(x for x in nx if x["type"] == "Polish")["settings"]
    assert ji.HIGHRES_CTF[1] in {x.get("preset") for x in ji.suggest_next(prj, r3a.id)}       # within the 6 shown
    # after a CtfRefine: Refine3D as before, then Refine3D with the High resolution preset
    nx = ji.suggest_next(prj, P["ctf"].id, limit=20)
    r = [x for x in nx if x["type"] == "Refine3D" and x["inputs"] == {"particles": P["ctf"].id}]
    assert [x.get("preset", "") for x in r] == ["", ji.HIGHRES_REFINE[1]]
    want = next(p for p in BUILTIN if (p["type"], p["name"]) == ji.HIGHRES_REFINE)["values"]
    assert all(r[1]["settings"][k] == v for k, v in want.items()) and r[1]["title"]
    # negative stain, and micrographs without a CTF: no CtfRefine (nor its route, nor Polish)
    for mc, label in ((dict(stain=True), "stain"), (dict(ctf="none"), "noctf")):
        nx = ji.suggest_next(prj, _refinement_on(prj, mc, 6.0, label).id, limit=20)
        assert {"CtfRefine", "Polish"}.isdisjoint(x["type"] for x in nx), label
        assert "Class3D" in [x["type"] for x in nx]


def test_next_after_a_2d_selection(P):
    """A Select of 2D classes goes on to 2D classification of its particles, a re-centred extraction of them (the
    picks, re-centred on the Class2D's alignment, only the selected particles) and ab initio 3D; Export stays last."""
    prj, sel, c2 = P["prj"], P["sel"], P["c2"]
    nx = ji.suggest_next(prj, sel.id)
    kinds = [x["type"] for x in nx]
    assert kinds[:3] == ["Class2D", "Extract", "InitialModel"] and kinds[-1] == "ExportParticles"
    assert nx[0]["inputs"] == {"particles": sel.id} and nx[2]["inputs"] == {"class2d": sel.id}
    assert nx[1]["inputs"] == {"picks": 99} and nx[1]["settings"] == {"recenter": c2.id, "select": sel.id}
    # the Class2D form keeps the selection (prefill does not swap it for the refinement of it: 2D takes no 3D poses)
    assert ji.prefill(prj, "Class2D", {"particles": sel.id}, from_ref=sel.id)["inputs"] == {"particles": sel.id}
    assert ji.prefill(prj, "Refine3D", {"particles": sel.id}, from_ref=sel.id)["inputs"] != {"particles": sel.id}
    # a selection of that selection (MapScore keeps a subset of a particle job) is still a 2D selection
    sub = prj.select(sel, np.arange(20), "sub")
    assert ji.selection_origin(prj, sub).id == c2.id
    nx = ji.suggest_next(prj, sub.id)
    assert [x["type"] for x in nx][:3] == ["Class2D", "Extract", "InitialModel"]
    assert nx[1]["settings"] == {"recenter": c2.id, "select": sub.id}
    # of particles without poses (an extraction): no 3D refinement "from their poses"
    raw = prj.select(P["ex"], np.arange(10), "raw")
    assert [x["type"] for x in ji.suggest_next(prj, raw.id)] == ["Class2D", "InitialModel", "ParticleSets", "ExportParticles"]
    # of 3D classes: refine / classify in 3D
    assert [x["type"] for x in ji.suggest_next(prj, P["sel3"].id)][:2] == ["Refine3D", "Class3D"]


def test_next_steps_table(P):
    """The plain next steps (jobinputs.FOLLOW) name registered types and their inputs, each taking this job's type;
    the fixed ones: pickers extract first, a curation picks like motion correction, models are validated (not refined
    again), the tomography route goes on past the tomograms, a mask of a sharpened map refines its refinement."""
    reg = ji._reg()
    for t, steps in ji.FOLLOW.items():
        assert t in reg, t
        for step in steps:
            nt, tmpl, why = step[:3]
            assert nt in reg and why, (t, nt)
            if len(step) > 3:                       # (settings the suggested job opens with: its own fields)
                fields = {f.name for f in __import__("dataclasses").fields(reg[nt].settings)}
                assert len(step) == 4 and set(step[3]) <= fields, (t, nt, step[3])
            ins = {i.name: i for i in reg[nt].inputs}
            for k, v in tmpl.items():
                assert k in ins, (t, nt, k)
                assert v != "." or t in ins[k].types, (t, nt, k)
    prj, r3 = P["prj"], P["r3"]

    def job(t, params, inputs=()):
        j = prj.new_job(t, params, list(inputs), t.lower())
        prj.set_status(j, "finished", {})
        return j

    def kinds(j):
        return [x["type"] for x in ji.suggest_next(prj, j.id)]

    mc = job("MotionCtf", dict(apix=1.0, bin=1))
    cu = job("Curate", dict(micrographs=mc.id), [mc])
    assert kinds(cu) == ["Pick", "DeepPick", "ManualPick"]
    pk = job("Pick", dict(micrographs=mc.id, diameter_a=100.0), [mc])
    assert kinds(pk) == ["Extract", "ReviewPicks"]
    fm = job("FitModel", dict(map=r3.id), [r3])
    rm = job("RefineModel", dict(map=r3.id, model_job=fm.id), [r3, fm])
    nx = ji.suggest_next(prj, rm.id)
    assert "RefineModel" not in kinds(rm) and nx[0]["type"] == "ModelValidate"
    assert nx[0]["inputs"] == {"map": r3.id, "model_job": rm.id}
    assert next(x for x in ji.suggest_next(prj, fm.id) if x["type"] == "ModelValidate")["inputs"] == \
        {"map": r3.id, "model_job": fm.id}
    dm = job("DensityModify", dict(maps=r3.id), [r3])
    assert kinds(dm)[0] == "FitModel"
    sh = job("Sharpen", dict(refine=r3.id), [r3])
    mk = job("MaskCreate", dict(map=sh.id), [sh])
    assert ji.suggest_next(prj, mk.id)[0]["inputs"] == {"particles": r3.id, "mask": mk.id}
    tr = job("TomoReconstruct", {})
    assert kinds(tr) == ["TomoPick", "MembraneSegment", "TomoDewedge", "TomoHandPick"]
    assert kinds(job("Denoise", dict(tomograms=tr.id), [tr])) == ["TomoPick", "TomoHandPick", "MembraneSegment"]
    assert kinds(job("TomoDewedge", dict(tomograms=tr.id), [tr])) == ["TomoPick", "TomoHandPick", "MembraneSegment"]
    assert "MembraneSegment" not in kinds(job("Denoise", dict(micrographs=mc.id), [mc]))
    tp = job("TomoPick", dict(tomograms=tr.id), [tr])
    te = job("TomoExtract", dict(picks=tp.id), [tp])
    assert kinds(tp) == ["TomoExtract", "TomoCropSubvolumes", "TomoHandPick"] and kinds(te) == ["TomoReconstructParticle", "Class2D", "TomoRefine3D"]
    tf = job("TomoRefine3D", dict(stacks=te.id), [te])
    assert kinds(tf)[:3] == ["TomoCtfRefine", "TomoPolish", "TomoExtract"]
    tc = job("TomoCtfRefine", dict(stacks=tf.id, extract=te.id), [tf])
    nx = ji.suggest_next(prj, tc.id)
    assert [(x["type"], x["inputs"]) for x in nx] == [("TomoPolish", {"stacks": tf.id, "tilts": tc.id}),
                                                       ("TomoExtract", {"picks": tf.id, "tilts": tc.id}),
                                                       ("TomoReconstruct", {"tilts": tc.id})]
    assert nx[2]["settings"] == {"ctf": "flip"}     # (the refined defocus is used only with a CTF filter)
    vt = job("VolumeTools", dict(map=r3.id, op="flip_hand"), [r3])
    assert "VolumeTools" not in kinds(vt) and "MaskCreate" in kinds(vt)


def test_name_kinds_for_specs_without_kinds():
    """A spec written without kinds (e.g. a new module's) gets them from its input names; its particles input also
    takes the alignment jobs."""
    from celeris.jobspec import Input, JobSpec
    sp = JobSpec("NewJob", "x", jobs.Class2DSettings, (Input("particles", ("Extract", "Select")), Input("map", ("Refine3D",))),
                 lambda *a: None, lambda *a, **k: {})
    out = ji.fill([sp])[0]
    assert out.inputs[0].kind == "particles" and "Refine3D" in out.inputs[0].types and "SymExpand" not in out.inputs[0].types
    assert out.inputs[1].kind == "map" and out.inputs[1].types == ("Refine3D",)


def test_next_steps_follow_the_results(P):
    """Next steps from what a job found: a low cFAR -> Balance viewing directions; a curved Guinier plot -> Sharpen again with
    a B between the two halves' fits; a wide spread of local resolution with a mask -> LocalRefine first; <= 4.5 A ->
    DensityModify."""
    prj, r3 = P["prj"], P["r3"]

    def job(t, params, inputs, summary):
        j = prj.new_job(t, params, list(inputs), t.lower())
        prj.set_status(j, "finished", summary)
        return j

    def kinds(j):
        return [x["type"] for x in ji.suggest_next(prj, j.id, limit=12)]

    good = job("Refine3D", dict(particles=r3.id), [r3], dict(resolution_a=3.2, directional_fsc=dict(cfar=0.85)))
    bad = job("Refine3D", dict(particles=r3.id), [r3], dict(resolution_a=3.2, directional_fsc=dict(cfar=0.31)))
    assert "RebalanceViews" not in kinds(good)
    rb = next(x for x in ji.suggest_next(prj, bad.id, limit=12) if x["type"] == "RebalanceViews")
    assert rb["inputs"] == {"particles": bad.id} and rb.get("warn") and "0.31" in rb["why"]
    # a low cFAR that the job's isotropic noise null explains, or one read with most cones at Nyquist, is not a
    # preferred orientation (the job gives no anisotropy warning there): no suggestion either
    noise = job("Refine3D", dict(particles=r3.id), [r3], dict(resolution_a=3.2, directional_fsc=dict(
        cfar=0.31, noise_null=dict(ratio=1.14))))
    nyq = job("Refine3D", dict(particles=r3.id), [r3], dict(resolution_a=3.2, directional_fsc=dict(
        cfar=0.31, nyquist_cones=0.9)))
    real = job("Refine3D", dict(particles=r3.id), [r3], dict(resolution_a=3.2, directional_fsc=dict(
        cfar=0.31, noise_null=dict(ratio=2.6), nyquist_cones=0.0)))
    assert "RebalanceViews" not in kinds(noise) and "RebalanceViews" not in kinds(nyq)
    assert "RebalanceViews" in kinds(real)
    plain = job("Sharpen", dict(refine=r3.id), [r3], dict(resolution_a=6.0))
    assert "Sharpen" not in kinds(plain) and "DensityModify" not in kinds(plain)
    curved = job("Sharpen", dict(refine=r3.id), [r3], dict(
        resolution_a=3.0, guinier_fit=dict(b_lower=-20.4, b_upper=-70.9),
        local_resolution=dict(median_a=3.0, p95_a=6.9),
        warnings=["curved Guinier plot: B -20 Å² over the lower half of the fit range"]))
    nx = ji.suggest_next(prj, curved.id, limit=12)
    again = next(x for x in nx if x["type"] == "Sharpen")
    assert again["settings"] == {"b_factor": -46.0} and again["inputs"] == {"refine": r3.id}
    assert "DensityModify" in [x["type"] for x in nx]
    mk = job("MaskCreate", dict(map=r3.id), [r3], {})
    nx = [x["type"] for x in ji.suggest_next(prj, curved.id, limit=12)]
    assert nx.index("LocalRefine") < nx.index("FitModel")             # the weak region first


def test_missing_file_is_a_404(tmp_path):
    """A job's file that is gone (purged stacks, a project copied without data/) answers 404 naming the file, not 500."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    prj = Project(str(tmp_path / "prj"))
    app = create(str(tmp_path / "web"), project_dir=prj.root)

    @app.get("/api/test_missing")
    def missing():
        raise FileNotFoundError(2, "No such file or directory", "/x/data/074/Particles/a_frameImage.mrcs")

    r = TestClient(app, raise_server_exceptions=False).get("/api/test_missing")
    assert r.status_code == 404 and "a_frameImage.mrcs" in r.json()["detail"]


def test_job_page_cards(P, tmp_path):
    """A job page shows its inputs and its own result as the form's input cards (/api/project/jobcards)."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    prj, r3, ex, sel = P["prj"], P["r3"], P["ex"], P["sel"]
    c = TestClient(create(str(tmp_path / "web"), project_dir=prj.root))
    got = c.get("/api/project/jobcards", params={"jobs": f"{sel.name},{r3.name},nope,{ex.id}"}).json()
    by = {x["id"]: x for x in got}
    assert set(by) == {sel.id, r3.id, ex.id}                         # an unknown job is left out
    assert by[r3.id]["resolution_a"] == 3.2 and by[r3.id]["poses"]["id"] == r3.id and "map" in by[r3.id]["holds"]
    assert by[ex.id]["particles"] == N and by[ex.id]["box"] == 24 and by[ex.id]["poses"] is None
    assert by[sel.id]["text"].startswith("50 particles")


def test_pickers_take_a_curate_job_as_micrographs(tmp_path):
    """A Curate job as the micrographs input: offered, newest first, and stored as the micrographs job + curate, as before."""
    from celeris import jobinputs
    from celeris.curate import CurateSettings
    from celeris.pipeline import PickSettings
    from celeris.scheduler import change_inputs
    prj = Project(str(tmp_path / "p"))
    mc = prj.new_job("MotionCtf", dict(movies=99), [], "m")
    other = prj.new_job("MotionCtf", dict(movies=99), [], "other")
    for j in (mc, other):
        prj.set_status(j, "finished", dict(micrographs=3))
    cu = prj.new_job("Curate", jobspec.params_of(CurateSettings()) | dict(micrographs=mc.id), [mc], "c")
    prj.set_status(cu, "finished", dict(accepted=2))
    for t in ("Pick", "DeepPick", "FilamentNet", "TemplateMatch"):
        assert cu.id in [c["id"] for c in jobinputs.candidates(prj, t, "micrographs")]
    pk = jobs.new_job(prj, "Pick", {"micrographs": cu.id}, dict(diameter_a=100.0))
    assert pk.params["micrographs"] == mc.id and pk.params["curate"] == cu.id
    assert cu.id in pk.inputs                                       # it waits for the curation, in the lineage
    assert jobs.new_job(prj, "Pick", {"micrographs": mc.id}, dict(diameter_a=100.0)).params["curate"] == 0
    for none in ("0", "", 0, None):                                 # the form sends settings as text: "0" = no Curate
        j = scheduler.queue_job(prj, "Pick", {"micrographs": mc.name}, dict(diameter_a="100", blob_shape="log",
                                                                            curate=none))
        assert j.params["curate"] == 0 and j.params["blob_shape"] == "log"
    with pytest.raises(ValueError, match="curated other"):
        jobs.new_job(prj, "Pick", {"micrographs": other.id}, dict(diameter_a=100.0, curate=cu.id))
    prj.set_status(pk, "queued")
    n = change_inputs(prj, pk, {"micrographs": other.id})           # all of another job: the curation is dropped
    assert n.params["micrographs"] == other.id and n.params["curate"] == 0
    n = change_inputs(prj, n, {"micrographs": cu.id})
    assert n.params["micrographs"] == mc.id and n.params["curate"] == cu.id
    assert PickSettings().curate == 0


def test_many_duplicates_warn():
    assert jobs.duplicates_warning(100, 900, 60.0) == []
    w = jobs.duplicates_warning(10963, 22000, 60.0)
    assert len(w) == 1 and "10,963 of 32,963" in w[0]


def test_selection_cards_say_which_side_and_show_classes(tmp_path):
    """The particle chooser: a selection and its left-out output are labelled, each previews its own classes."""
    from celeris.gallery import class_preview
    prj = Project(tmp_path / "p")
    uid = np.arange(40, dtype=np.uint64) + 1
    ex = prj.new_job("Extract", {}, [], "e")
    prj.table(ex, "particles").write(dict(uid=uid), np.ones(40, np.uint32))
    prj.set_status(ex, "finished", dict(particles=40))
    c = prj.new_job("Class2D", dict(particles=ex.id), [ex], "c")
    prj.table(c, "particles").write(dict(uid=uid, cls=np.arange(40) % 4), np.ones(40, np.uint32))
    prj.write_mrc(c.out("classes.mrcs"), np.random.default_rng(0).normal(size=(4, 16, 16)).astype(np.float32), 1.0)
    prj.set_status(c, "finished", dict(particles=40, classes=4))
    s = jobs.select_classes(prj, c, [1, 3])
    r = prj.job(s.params["rejected_job"])
    cards = {x["id"]: x for x in ji.candidates(prj, "Class2D", "particles")}
    assert cards[s.id]["selection"] == "selected" and cards[r.id]["selection"] == "rejected"
    assert cards[r.id]["rejected_by"] == s.id and cards[s.id]["class_preview"] and cards[r.id]["class_preview"]
    assert "selection" not in cards[ex.id] and not cards[ex.id].get("class_preview")
    for j in (c, s, r):
        assert class_preview(prj, j)[0][:4] == b"\x89PNG"
    with pytest.raises(ValueError):
        class_preview(prj, ex)


def _class2d_of_40(tmp_path):
    prj = Project(tmp_path / "p")
    uid = np.arange(40, dtype=np.uint64) + 1
    ex = prj.new_job("Extract", {}, [], "e")
    prj.table(ex, "particles").write(dict(uid=uid), np.ones(40, np.uint32))
    prj.set_status(ex, "finished", dict(particles=40))
    c = prj.new_job("Class2D", dict(particles=ex.id), [ex], "c")
    prj.table(c, "particles").write(dict(uid=uid, cls=np.arange(40) % 4), np.ones(40, np.uint32))
    prj.write_mrc(c.out("classes.mrcs"), np.random.default_rng(0).normal(size=(4, 16, 16)).astype(np.float32), 1.0)
    prj.set_status(c, "finished", dict(particles=40, classes=4))
    return prj, c


def test_a_selection_that_fails_half_way_ends_failed(tmp_path, monkeypatch):
    """A Select is made in the dashboard's own process, so the reaper never ends one left "running": a failure while
    its tables are written marks it failed with the error (on a cluster two Selects once showed "running" for hours)."""
    from celeris import tables
    prj, c = _class2d_of_40(tmp_path)
    real = tables.ShardedTable.write
    calls = []

    def write(self, cols, movie):
        calls.append(1)
        if len(calls) == 3:                     # the rejected-classes Select's own particle table
            raise OSError("disk went away")
        return real(self, cols, movie)
    monkeypatch.setattr(tables.ShardedTable, "write", write)
    with pytest.raises(OSError):
        jobs.select_classes(prj, c, [1, 3])
    st = {r.name: r.status for r in prj.jobs().itertuples() if r.type == "Select"}
    assert sorted(st.values()) == ["failed", "finished"], st
    bad = next(n for n, s in st.items() if s == "failed")
    assert "_rejected_" in bad and "disk went away" in prj.summary_of(prj.job(bad))["error"]


@pytest.mark.parametrize("background", [False, True])
def test_a_selection_whose_catalog_row_was_not_kept_is_written_again(tmp_path, monkeypatch, capsys, background):
    """A cluster case: a Select's catalog row stayed as new_job made it (running, no classes) while its files were
    complete. select_classes reads its rows again at the end and writes what is missing, with the figures."""
    prj, c = _class2d_of_40(tmp_path)
    from contextlib import nullcontext
    real = Project.set_status

    def lost(self, job, status, summary=None, pid=None):
        if status == "finished" and job.type == "Select":
            assert job.find("kept.png") and job.find("rejected.png")
            if "_selected_" in job.name and not hasattr(lost, "done"):
                lost.done = True                    # the first "finished" of the chosen Select never reaches the catalog
                Path(job.find("rejected.png")).unlink()  # force the repair to render again
                return
        return real(self, job, status, summary, pid)
    monkeypatch.setattr(Project, "set_status", lost)
    with plotstyle.background_reports() if background else nullcontext():
        s = jobs.select_classes(prj, c, [1, 3])
    j = prj.job(s.id)
    assert j.status == "finished" and j.params["classes"] == [1, 3] and j.params["rejected_classes"] == [2, 4]
    assert j.find("kept.png") and "written again" in capsys.readouterr().err


def test_queue_pressure_does_not_fail_the_next_job() -> None:
    with pytest.raises(ValueError) as failure:
        with plotstyle.background_reports():
            plotstyle.report_figure(int, "bad-figure")
            for i in range(6):
                plotstyle.report_figure(int, str(i))
            drained = True
    assert drained and "bad-figure" in failure.value.__notes__[0]


def test_chain_and_render_failures_are_both_visible() -> None:
    with pytest.raises(ExceptionGroup) as failure, plotstyle.background_reports():
        plotstyle.report_figure(int, "invalid integer")
        raise RuntimeError("chain failed")
    assert [type(e) for e in failure.value.exceptions] == [RuntimeError, ValueError]


def test_fixed_pose_jobs_and_symmetry_copies(P):
    """Modes3D takes any job holding poses (a LocalRefine of a region, a SymExpand's copies); a SymExpand job is a card of the particles chooser wherever its rows are taken
    ("N symmetry copies (group) of M particles, from job X"), kept out (with the reason when given by API) where not."""
    prj, sx, sel = P["prj"], P["sx"], P["sel"]
    for k in ("lr", "lrs", "sx"):
        j = jobs.new_job(prj, "Modes3D", {"particles": str(P[k].id)})            # the chooser's ref = the API's
        assert j.params["poses"] == P[k].id, k
    j = jobs.new_job(prj, "Modes3D", {"particles": sel.id, "poses": sx.id})
    assert (j.params["particles"], j.params["poses"]) == (sel.id, sx.id)
    with pytest.raises(ValueError, match="sorts whole particles"):
        jobs.new_job(prj, "HeteroRefine", {"particles": sx.id}, {"references": [str(P["r3"].id)] * 2})
    with pytest.raises(ValueError, match="uses no 3D poses"):
        jobs.new_job(prj, "Class2D", {"particles": sx.id})
    tm = prj.new_job("TemplateMatch", {}, [], "tm")
    prj.set_status(tm, "finished", {})
    with pytest.raises(ValueError, match="defocus per pick"):
        jobs.new_job(prj, "Modes3D", {"particles": sel.id, "poses": tm.id})
    for t, i in (("Modes3D", "particles"), ("Modes3D", "poses"), ("LocalRefine", "particles"), ("LocalRefine", "poses"),
                 ("Refine3D", "particles"), ("Class3D", "particles"), ("Subtract", "particles"),
                 ("Reconstruct", "particles"), ("ParticleCurve", "particles")):
        c = next((c for c in ji.candidates(prj, t, i) if c["id"] == sx.id), None)
        assert c is not None, (t, i)
        assert c["copies"]["rows"] == 100 and "100 symmetry copies of 50 particles, from r3" in c["text"].replace(
            prj.job(P["r3"].id).name, "r3"), c["text"]
    for t, i in (("HeteroRefine", "particles"), ("HeteroRefine", "poses"), ("Class2D", "particles"),
                 ("ParticleSets", "particles")):
        assert sx.id not in [c["id"] for c in ji.candidates(prj, t, i)], (t, i)


def test_expanded_subtract_card(P):
    """A Subtract with sym_expand (one image per copy) reads as copies too, from the job it expanded."""
    prj, sel, sx = P["prj"], P["sel"], P["sx"]
    s2 = prj.new_job("Subtract", dict(particles=sel.id, poses=sx.id, mask=P["mask"].id, source=P["ex"].id, picks=99,
                                      micrographs=98, box=24, out_apix=2.0), [sel, sx, P["mask"]], "sub_x")
    prj.table(s2, "particles").write(_poses(50, np.random.default_rng(2)), np.ones(50, np.uint32))
    prj.set_status(s2, "finished", dict(particles=50, images=100, copies=2, sym_expand="C2", box=24))
    c = next(c for c in ji.candidates(prj, "LocalRefine", "particles") if c["id"] == s2.id)
    assert c["text"].startswith(f"100 symmetry copies (C2) of 50 particles, from {sx.name}"), c["text"]


def test_next_after_a_symmetric_refinement_is_the_symmetry_route(P):
    """A refinement in a point group offers symmetry expansion (its group preset) and the same refinement with the
    symmetry relaxed; a SymExpand job then a local refinement of every copy in a mask made on its consensus (a C1
    refinement offers neither)."""
    prj, sel = P["prj"], P["sel"]
    rng = np.random.default_rng(2)
    r4 = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(sym="D2")) | dict(particles=sel.id), [sel], "d2")
    prj.table(r4, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    _maps(r4)
    prj.set_status(r4, "finished", dict(resolution_a=3.2, sym="D2", particles=50, box=24, apix=2.0,
                                        fsc_solvent=[1.0] * 13, sharpened={"b": -50}))
    nx = ji.suggest_next(prj, r4.id, limit=40)
    sx = [x for x in nx if x["type"] == "SymExpand"]
    assert sx and sx[0]["inputs"] == {"poses": r4.id} and sx[0]["settings"]["sym"] == "D2"
    rx = [x for x in nx if x["type"] == "Refine3D" and x["settings"].get("sym_relax")]
    assert rx and rx[0]["settings"]["sym"] == "D2" and rx[0]["inputs"] == {"particles": r4.id, "reference": r4.id}
    assert not [x for x in ji.suggest_next(prj, P["r3"].id, limit=40) if x["type"] == "SymExpand"]   # C1: none
    e = prj.new_job("SymExpand", dict(poses=r4.id, particles=sel.id, sym="D2"), [sel, r4], "e")
    prj.table(e, "particles").write(_poses(50, rng, copy=np.zeros(50, np.int16)), np.ones(50, np.uint32))
    prj.set_status(e, "finished", dict(particles=50, rows=200, copies=4))
    assert [x["type"] for x in ji.suggest_next(prj, e.id, limit=40)][0] == "MaskCreate"     # no mask of it yet
    m = prj.new_job("MaskCreate", dict(map=r4.id), [r4], "sub")
    prj.set_status(m, "finished", {})
    nx = ji.suggest_next(prj, e.id, limit=40)
    assert nx[0]["type"] == "LocalRefine" and nx[0]["inputs"] == {"particles": e.id, "mask": m.id}
    assert nx[0]["settings"]["sym"] == "C1"
    assert all(x["menu"] is None for x in nx[1:] if x["type"] == "LocalRefine" and not x.get("title"))   # (one name once)
    lr = [x for x in ji.suggest_next(prj, m.id, limit=40) if x["type"] == "LocalRefine" and x["inputs"].get("particles") == e.id]
    assert lr, "a mask of the consensus offers the local refinement of the expansion's copies"
    from celeris.subtract import LocalRefineSettings, local_refine_job
    with pytest.raises(ValueError, match="in C1"):
        local_refine_job(prj, e, e, m, None, LocalRefineSettings(sym="D2"))
    from celeris.subtract import expanded_priors_warning
    lr = local_refine_job(prj, e, e, m, None, LocalRefineSettings())        # expanded copies: the 0.5 deg / A priors
    assert (lr.params["prior_angle_deg"], lr.params["prior_shift_a"]) == (0.5, 0.5)
    w = expanded_priors_warning(lr.params)                                  # said on the job's page (summary warning)
    assert "Rotation prior width 0.5° (default 1°)" in w and "Shift prior width 0.5 Å (default 1 Å)" in w
    lr = local_refine_job(prj, e, e, m, None, LocalRefineSettings(prior_angle_deg=2.0))   # a value given: kept
    assert (lr.params["prior_angle_deg"], lr.params["prior_shift_a"]) == (2.0, 0.5)
    w = expanded_priors_warning(lr.params)
    assert "Shift prior width" in w and "Rotation prior width" not in w
    assert expanded_priors_warning(dict(lr.params, prior_shift_a=2.0)) is None    # settings changed since: not said
    lr = local_refine_job(prj, r4, r4, m, None, LocalRefineSettings())      # whole particles: the plain defaults
    assert (lr.params["prior_angle_deg"], lr.params["prior_shift_a"]) == (1.0, 1.0)
    assert "expanded_priors" not in lr.params and expanded_priors_warning(lr.params) is None


def test_expansion_route_keeps_the_chosen_copies_and_chains_next(P):
    """SymExpand -> LocalRefine (mask) -> focused Class3D -> Select -> LocalRefine: Next offers each step with the mask,
    and a class choice of copies keeps those copies (copies.npz), not every copy of a particle with one kept."""
    prj, sel = P["prj"], P["sel"]
    rng = np.random.default_rng(3)
    r4 = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(sym="C2")) | dict(particles=sel.id), [sel], "c2")
    prj.table(r4, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    _maps(r4)
    prj.set_status(r4, "finished", dict(resolution_a=3.2, sym="C2", particles=50, box=24, apix=2.0))
    e = prj.new_job("SymExpand", dict(poses=r4.id, particles=sel.id, sym="C2"), [sel, r4], "e")
    two = lambda **x: {k: np.concatenate([v, v]) for k, v in _poses(50, rng, **x).items()}
    cp = np.r_[np.zeros(50, np.int16), np.ones(50, np.int16)]
    prj.table(e, "particles").write(dict(two(), copy=cp), np.ones(100, np.uint32))
    prj.set_status(e, "finished", dict(particles=50, rows=100, copies=2))
    m = prj.new_job("MaskCreate", dict(map=r4.id), [r4], "sub")
    prj.set_status(m, "finished", {})
    lr = prj.new_job("LocalRefine", dict(particles=e.id, poses=e.id, mask=m.id, sym="C1"), [e, m], "lr")
    prj.table(lr, "particles").write(dict(two(), copy=cp), np.ones(100, np.uint32))
    _maps(lr)
    prj.set_status(lr, "finished", dict(resolution_a=3.4, particles=50, box=24, apix=2.0))
    nx = ji.suggest_next(prj, lr.id, limit=40)
    assert nx[0]["type"] == "Class3D" and nx[0]["settings"]["mask"] == str(m.id) and nx[0]["settings"]["sym"] == "C1"
    assert not [x for x in nx if x["type"] in ("Refine3D", "HeteroRefine")]
    hr = [x for x in nx if x["type"] == "LocalRefine" and x["settings"].get("marginalize")]
    assert hr and hr[0]["inputs"] == {"particles": lr.id, "poses": e.id, "mask": m.id}
    k = prj.new_job("Class3D", dict(particles=lr.id, poses=lr.id, mask=str(m.id), sym="C1", n_classes=2), [lr], "k")
    cls = np.r_[np.zeros(50, np.int64), (np.arange(50) % 2)]     # copy 0 all class 1; copy 1 alternating
    prj.table(k, "particles").write(dict(two(), copy=cp, cls=cls.astype(np.int16)), np.ones(100, np.uint32))
    prj.set_status(k, "finished", dict(classes=2, class_table=[dict(cls=1, particles=75, share=0.75, resolution_a=3.5),
                                                               dict(cls=2, particles=25, share=0.25, resolution_a=8.0)]))
    nx = ji.suggest_next(prj, k.id, limit=40)
    assert nx[0]["type"] == "Select" and not [x for x in nx if x["type"] in ("LocalRefine", "Refine3D")]
    s = jobs.select_classes(prj, k, [2])
    u, c = jobs.selected_copies(prj, s)
    assert len(u) == 25 and (c == 1).all()                  # the 25 copies of class 2, not 50 rows of their particles
    assert prj.summary_of(s)["copies"] == 25 and jobs.selected_copies(prj, P["sel"]) is None
    assert len(jobs.selected_copies(prj, lr)[0]) == 100 and jobs.selected_copies(prj, e) is None   # a LocalRefine's rows
    assert len(prj.selected_uids(s)) == 25
    nx = ji.suggest_next(prj, s.id, limit=40)
    assert nx[0]["type"] == "LocalRefine" and nx[0]["inputs"] == {"particles": s.id, "poses": e.id, "mask": m.id}
    assert nx[0]["settings"].get("marginalize") == 4
    from celeris.subtract import LocalRefineSettings, local_refine_job
    l2 = local_refine_job(prj, s, k, m, None, LocalRefineSettings())         # copies down the route: their priors
    assert (l2.params["prior_angle_deg"], l2.params["prior_shift_a"]) == (0.5, 0.5)
    assert any(x["type"] == "Class3D" and x["settings"].get("mask") == str(m.id) for x in nx)


def test_partner_at_one_site_next(P):
    """A partner at one of n symmetric sites: copies' classes drained into one offer the particles' classification over
    all sites (n classes); a focused C1 classification of a symmetric refinement's particles offers one map of its
    classes turned onto one site (Reconstruct align_classes)."""
    prj, sel = P["prj"], P["sel"]
    rng = np.random.default_rng(4)
    r4 = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(sym="C4")) | dict(particles=sel.id), [sel], "c4")
    prj.table(r4, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    _maps(r4)
    prj.set_status(r4, "finished", dict(resolution_a=3.2, sym="C4", particles=50, box=24, apix=2.0))
    e = prj.new_job("SymExpand", dict(poses=r4.id, particles=sel.id, sym="C4"), [sel, r4], "e")
    prj.table(e, "particles").write(_poses(50, rng, copy=np.zeros(50, np.int16)), np.ones(50, np.uint32))
    prj.set_status(e, "finished", dict(particles=50, rows=200, copies=4))
    m = prj.new_job("MaskCreate", dict(map=r4.id), [r4], "site")
    prj.set_status(m, "finished", {})
    lr = prj.new_job("LocalRefine", dict(particles=e.id, poses=e.id, mask=m.id, sym="C1"), [e, m], "lr")
    prj.table(lr, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    _maps(lr)
    prj.set_status(lr, "finished", dict(resolution_a=3.4, particles=50, box=24, apix=2.0))
    k = prj.new_job("Class3D", dict(particles=lr.id, poses=lr.id, mask=str(m.id), sym="C1", n_classes=2), [lr], "k")
    prj.set_status(k, "finished", dict(classes=2, class_table=[dict(cls=1, particles=196, share=0.98, resolution_a=3.5),
                                                               dict(cls=2, particles=4, share=0.02, resolution_a=9.0)]))
    nx = ji.suggest_next(prj, k.id, limit=40)
    c = [x for x in nx if x["type"] == "Class3D" and x["inputs"] == {"particles": r4.id}]
    assert c and c[0]["settings"]["n_classes"] == 4 and c[0]["warn"] and "drained" in c[0]["why"]
    prj.set_status(k, "finished", dict(classes=2, class_table=[dict(cls=1, particles=150, share=0.75, resolution_a=3.5),
                                                               dict(cls=2, particles=50, share=0.25, resolution_a=8.0)]))
    assert not [x for x in ji.suggest_next(prj, k.id, limit=40) if x["type"] == "Class3D" and x["inputs"] == {"particles": r4.id}]
    four = dict(classes=4, class_table=[dict(cls=i, particles=12, share=0.25) for i in (1, 2, 3, 4)])
    w = jobs.new_job(prj, "Class3D", {"particles": r4.id}, {"mask": str(m.id), "sym": "C1", "n_classes": 4})
    assert (w.params["particles"], w.params["poses"]) == (sel.id, r4.id)        # as the form makes it (apply)
    prj.set_status(w, "finished", four)
    rc = [x for x in ji.suggest_next(prj, w.id, limit=40) if x["type"] == "Reconstruct"]
    assert rc and rc[0]["inputs"] == {"particles": sel.id, "poses": w.id}
    assert rc[0]["settings"]["align_classes"] == "C4" and rc[0]["settings"]["sym"] == "C1"
    assert rc[0]["menu"] == 1                       # (asked for by the classes: first in the page's short menu)
    from celeris.reconstruct import ReconstructSettings, reconstruct_job
    reconstruct_job(prj, sel.id, w.id, None, ReconstructSettings(align_classes="C4"))     # makes
    with pytest.raises(ValueError, match="align_classes"):
        reconstruct_job(prj, sel.id, r4.id, None, ReconstructSettings(align_classes="C4"))    # no classes
    prj.set_status(w, "finished", dict(classes=4, class_table=[dict(cls=1, particles=48, share=1.0)] +
                                       [dict(cls=i, particles=0, share=0.0) for i in (2, 3, 4)]))
    assert not [x for x in ji.suggest_next(prj, w.id, limit=40) if x["settings"].get("align_classes")]   # one class
    w2 = jobs.new_job(prj, "Class3D", {"particles": r4.id}, {"sym": "C1", "n_classes": 4})     # no mask
    prj.set_status(w2, "finished", four)
    assert not [x for x in ji.suggest_next(prj, w2.id, limit=40) if x["settings"].get("align_classes")]
    r1 = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(sym="C1")) | dict(particles=sel.id), [sel], "c1")
    prj.table(r1, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    _maps(r1)
    prj.set_status(r1, "finished", dict(resolution_a=3.2, sym="C1", particles=50, box=24, apix=2.0))
    w3 = jobs.new_job(prj, "Class3D", {"particles": r1.id}, {"mask": str(m.id), "sym": "C1", "n_classes": 4})
    prj.set_status(w3, "finished", four)                                             # C1 poses: nothing to turn by
    assert not [x for x in ji.suggest_next(prj, w3.id, limit=40) if x["settings"].get("align_classes")]
    e1 = prj.new_job("SymExpand", dict(poses=r1.id, particles=sel.id, sym="C4"), [sel, r1], "e1")   # C1 poses, C4
    prj.table(e1, "particles").write(_poses(50, rng, copy=np.zeros(50, np.int16)), np.ones(50, np.uint32))
    prj.set_status(e1, "finished", dict(particles=50, rows=200, copies=4))
    k1 = prj.new_job("Class3D", dict(particles=e1.id, poses=e1.id, mask="site.mrc", sym="C1", n_classes=2), [e1], "k1")
    prj.set_status(k1, "finished", dict(classes=2, class_table=[dict(cls=1, particles=196, share=0.98),
                                                                dict(cls=2, particles=4, share=0.02)]))
    c = [x for x in ji.suggest_next(prj, k1.id, limit=40) if x["type"] == "Class3D" and x["inputs"] == {"particles": r1.id}]
    assert c and c[0]["settings"]["n_classes"] == 4          # the expansion's group, an .mrc focus mask
    assert ji._group_order("I3") == 60 and ji._group_order("D3") == 6 and ji._group_order("X") == 0


def test_the_whole_particle_map_behind_local_refinements(P):
    """A LocalRefine's map holds its region only: every subtraction of the rest of the particle (LocalRefine chained on
    LocalRefine, Class3D, Subtract, Modes3D, SubParticles) takes the whole particle's map behind it (jobs.whole_map_job)."""
    import inspect
    from celeris import class3d, modes, subparticles, subtract
    prj, sel = P["prj"], P["sel"]
    r = prj.new_job("Refine3D", dict(particles=sel.id, sym="C2"), [sel], "c2w")
    prj.set_status(r, "finished", dict(resolution_a=3.2))
    e = prj.new_job("SymExpand", dict(poses=r.id, particles=sel.id, sym="C2"), [sel, r], "ew")
    prj.set_status(e, "finished", {})
    m = prj.new_job("MaskCreate", dict(map=r.id), [r], "mw")
    prj.set_status(m, "finished", {})
    l1 = prj.new_job("LocalRefine", dict(particles=e.id, poses=e.id, mask=m.id), [e, m], "l1w")
    prj.set_status(l1, "finished", {})
    l2 = prj.new_job("LocalRefine", dict(particles=l1.id, poses=l1.id, mask=m.id), [l1, m], "l2w")
    prj.set_status(l2, "finished", {})
    k = prj.new_job("Class3D", dict(particles=l2.id, poses=l2.id, mask=str(m.id)), [l2], "kw")
    prj.set_status(k, "finished", {})
    s_ = prj.new_job("Select", dict(source=k.id), [k], "sw")
    prj.set_status(s_, "finished", {})
    l3 = prj.new_job("LocalRefine", dict(particles=s_.id, poses=e.id, mask=m.id), [s_, e, m], "l3w")
    prj.set_status(l3, "finished", {})
    assert [jobs.whole_map_job(prj, j.id).id for j in (r, e, l1, l2, l3, k, s_)] == [r.id, r.id, r.id, r.id, r.id,
                                                                                      k.id, k.id]
    for mod, fn in ((subtract, "run_local_refine"), (subtract, "_rows"), (subtract, "run_subtract"),
                    (class3d, "run_class3d"), (subparticles, "subparticles_job")):
        src = inspect.getsource(getattr(mod, fn))       # (Subtract: through subtraction_map_job, which calls it)
        assert "whole_map_job" in src or "subtraction_map_job" in src, (mod.__name__, fn)
    assert "whole_map_job" in inspect.getsource(subtract.subtraction_map_job)
    assert "whole_map_job" in inspect.getsource(modes)


def test_review_route_fixes(P):
    """Routes of copies: a CtfRefine of copies keeps its LocalRefine's copies and its Next is the route's LocalRefine
    only; Subtract of a class choice of copies subtracts those copies only; LocalRefine applies the region's height
    after the subtraction, which stays off for copies sharing an image."""
    import inspect
    from celeris import subtract
    prj, sel = P["prj"], P["sel"]
    rng = np.random.default_rng(5)
    r4 = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(sym="C2")) | dict(particles=sel.id), [sel], "c2r")
    prj.table(r4, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    _maps(r4)
    prj.set_status(r4, "finished", dict(resolution_a=3.2, sym="C2", particles=50, box=24, apix=2.0))
    e = prj.new_job("SymExpand", dict(poses=r4.id, particles=sel.id, sym="C2"), [sel, r4], "er")
    two = lambda **x: {k: np.concatenate([v, v]) for k, v in _poses(50, rng, **x).items()}
    cp = np.r_[np.zeros(50, np.int16), np.ones(50, np.int16)]
    prj.table(e, "particles").write(dict(two(), copy=cp), np.ones(100, np.uint32))
    prj.set_status(e, "finished", dict(particles=50, rows=100, copies=2))
    m = prj.new_job("MaskCreate", dict(map=r4.id), [r4], "mr")
    prj.set_status(m, "finished", {})
    keep = np.r_[np.arange(50), 50 + np.arange(0, 50, 2)]          # every copy 0, half the copies 1
    lr = prj.new_job("LocalRefine", dict(particles=e.id, poses=e.id, mask=m.id, sym="C1"), [e, m], "lrr")
    prj.table(lr, "particles").write({k: v[keep] for k, v in dict(two(), copy=cp).items()}, np.ones(len(keep), np.uint32))
    _maps(lr)
    prj.set_status(lr, "finished", dict(resolution_a=3.4, particles=50, box=24, apix=2.0))
    ct = prj.new_job("CtfRefine", dict(refine=lr.id, particles=sel.id), [lr], "ctr")
    prj.set_status(ct, "finished", dict(refined=50))
    u, c = jobs.selected_copies(prj, ct)
    assert len(u) == 75 and int((c == 1).sum()) == 25
    nx = ji.suggest_next(prj, ct.id, limit=40)
    assert [x["type"] for x in nx if x["type"] in ("LocalRefine", "Refine3D", "Class2D")] == ["LocalRefine"]
    assert nx[0]["inputs"] == {"particles": ct.id, "poses": e.id, "mask": m.id}
    only0 = prj.new_job("LocalRefine", dict(particles=e.id, poses=e.id, mask=m.id, sym="C1"), [e, m], "lr0")
    prj.table(only0, "particles").write({k: v[:50] for k, v in dict(two(), copy=cp).items()}, np.ones(50, np.uint32))
    prj.set_status(only0, "finished", {})
    u0, c0 = jobs.selected_copies(prj, only0)                       # copy 0 only is a choice too
    assert len(u0) == 50 and (c0 == 0).all()
    src = inspect.getsource(subtract.run_local_refine)
    assert src.index("subtract_loaded(") < src.index("clf.ctf_p[ii, 0] +=") and "own_copies" in src
    assert "selected_copies" in inspect.getsource(subtract._rows)
    with pytest.raises(ValueError):                                 # a 2D job behind a Select holds no 3D map
        jobs.whole_map_job(prj, sel.id)
    assert ji._job_no("12:1") == 12 and ji._job_no(None) == -1 and ji._job_no("x") == -1


def test_registration_keeps_the_subgroup_in_place():
    """Half-set registration of a relaxation to H turns half 2 only by operators of H's normaliser (I -> C5: 2 of 12,
    O -> C4: 2 of 6); every operator when H is normal (C1, C2 in D2)."""
    from celeris import abinitio as ab
    for sym, to, n_keep in (("I3", "C5", 2), ("O", "C4", 2), ("D2", "C2", None), ("C4", "C1", None)):
        ops = jobs.relax_copies(sym, to)
        k = ab.normaliser_ops(ops, to)
        assert (k is None) if n_keep is None else (len(k) == n_keep and int(k[0]) == 0), (sym, to, k)


def test_log_notices_reach_the_summary():
    """Notices of the run log are summary warnings too: a working box below the
    loaded one (max_box / GPU memory, the loader's cap folded in: one warning with box, pixel size and Nyquist),
    particles the loader blanked (a count read before a 3D job lets its Classifier2D go), fewer 2D classes than asked,
    HeteroRefine's final classes not applied."""
    from types import SimpleNamespace
    import torch
    from celeris import abinitio as ab
    from celeris.refinecore import reduced_box_note, reduced_box_summary
    clf = SimpleNamespace(bmax=120, box_a=240.0, dev=torch.device("cpu"), box_capped=None)
    assert ab.working_box(clf, 2, 2, log=lambda *a: None) == 120 and clf.working_box_cut is None
    assert reduced_box_note(clf) is None and reduced_box_summary({}, reduced_box_note(clf)) == {}
    assert ab.working_box(clf, 2, 2, log=lambda *a: None, max_box=100) == 100
    s = reduced_box_summary({"warnings": ["x"]}, reduced_box_note(clf))
    assert s["box_reduced"]["working_box"] == 100 and s["box_reduced"]["nyquist_a"] == 4.8
    assert len(s["warnings"]) == 2 and "Maps made at 100 px (2.400 A/px, Nyquist 4.80 A) instead of 120 px" in s["warnings"][1]
    assert "Largest map size (px) is set to 100" in s["warnings"][1]
    clf.box_capped = (160, 120, 11.5)            # the loader's cap too: one warning from the particles' box
    s = reduced_box_summary({}, reduced_box_note(clf))
    assert s["box_reduced"]["box"] == 160 and s["box_reduced"]["gpu_gb"] == 11.5 and len(s["warnings"]) == 1
    assert "instead of 160 px" in s["warnings"][0] and "11.5 GB of GPU memory" in s["warnings"][0]

    from celeris.jobs_class2d import Class2DSettings, blanked_count, class2d_k, fewer_classes_warning, note_blanked
    c = SimpleNamespace(nonfinite=[torch.tensor([1, 2]), torch.tensor([7])])
    assert blanked_count(c) == 3
    s = {}
    assert note_blanked(3, s) == 3 and note_blanked(c, s) == 3        # (once, however often it is asked)
    assert s["nonfinite_particles"] == 3 and len(s["warnings"]) == 1 and s["warnings"][0].startswith("3 particle images")
    assert note_blanked(0, {}) == 0
    cs = Class2DSettings(n_classes=50, min_per_class=100)
    k = class2d_k(cs, 1234)
    assert k == 12 and fewer_classes_warning(cs, 1234, k).startswith("12 classes instead of the 50 asked: 1,234")


def test_hetero_refine_takes_particles_without_poses(P):
    """2D-selected particles (a Select of 2D classes: no 3D poses) and K reference maps make a HeteroRefine whose
    poses are none - every particle's pose and class from the global search (heterogeneous refinement as cryoSPARC's);
    "none" chosen on the form too. global_search off is refused, and so is one map given K times."""
    prj, sel, r3, het = P["prj"], P["sel"], P["r3"], P["het"]
    refs = [f"{het.id}:1", f"{het.id}:2"]
    j = jobs.new_job(prj, "HeteroRefine", {"particles": sel.id, "references": refs})
    assert j.params["particles"] == sel.id and j.params["poses"] is None
    j = jobs.new_job(prj, "HeteroRefine", {"particles": sel.id, "poses": "none", "references": refs})
    assert j.params["poses"] is None
    j = jobs.new_job(prj, "HeteroRefine", {"particles": r3.id, "poses": "none", "references": refs})
    assert (j.params["particles"], j.params["poses"]) == (sel.id, None)    # a refinement's images, its poses not taken
    with pytest.raises(ValueError, match="global_search off"):
        jobs.new_job(prj, "HeteroRefine", {"particles": sel.id, "references": refs}, {"global_search": False})
    with pytest.raises(ValueError, match="make an InitialModel"):
        jobs.new_job(prj, "HeteroRefine", {"particles": sel.id, "references": [str(r3.id)] * 2})
    # the form's poses input offers "none" for HeteroRefine (an optional poses input)
    from celeris.jobs import registry
    pin = next(i for i in registry()["HeteroRefine"].inputs if i.name == "poses")
    assert pin.optional and "global search" in pin.doc


def test_held_halves_follow_files_added_in_the_maps_folder(tmp_path):
    """_optional_held's memo of a finished job: a half map added to or removed from maps/ is seen at once (the key held
    only the job folder's time, which a file in a subfolder does not change)."""
    import os
    import types
    from celeris import jobinputs_core as jc
    d = tmp_path / "jobs" / "005_VolumeTools"
    (d / "maps").mkdir(parents=True)
    job = types.SimpleNamespace(root=str(tmp_path), id=5, status="finished", type="VolumeTools", path=str(d), params={},
                                find=lambda n: str(d / "maps" / n) if (d / "maps" / n).exists() else None)
    assert jc._optional_held(job, "halves") is False
    for n in ("half1_unfil.mrc", "half2_unfil.mrc"):
        (d / "maps" / n).write_bytes(b"x")
    os.utime(d / "maps", ns=(1, 10 ** 18))                  # (a folder time that surely moved)
    assert jc._optional_held(job, "halves") is True
    (d / "maps" / "half2_unfil.mrc").unlink()
    os.utime(d / "maps", ns=(1, 2 * 10 ** 18))
    assert jc._optional_held(job, "halves") is False


# ------------------------------------------------------------------------------ the job page's short "more" menu
def _menu_rows(nx):
    """The rows of the job page's short menu (`menu` 1, 2, ...), in menu order."""
    return sorted((x for x in nx[1:] if x["menu"] is not None), key=lambda x: x["menu"])


def _d2_refinement(P):
    """A finished 3.2 A D2 refinement, sharpened (the menu of the screenshot the owner sent: a symmetric map)."""
    prj, sel = P["prj"], P["sel"]
    r4 = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(sym="D2")) | dict(particles=sel.id), [sel], "d2")
    prj.table(r4, "particles").write(_poses(50, np.random.default_rng(2)), np.ones(50, np.uint32))
    _maps(r4)
    prj.set_status(r4, "finished", dict(resolution_a=3.2, sym="D2", particles=50, box=24, apix=2.0,
                                        fsc_solvent=[1.0] * 13, sharpened={"b": -50}))
    return r4


def test_next_menu_is_the_counted_short_list(P):
    """Each suggestion's place in the job page's short menu (`menu`, jobinputs.COMMON_NEXT): the first row is the Next
    button (0); after a refinement another refinement, density modification, CTF refinement, polishing, a local
    refinement (no mask yet: chosen or made in the form) and 3D classes, in the counted order; rare steps (symmetry
    expansion, sub-particles, sieve, best micrographs, export) and the mask (the page's own Make a mask... button) are
    not in it, but stay suggestions; the rows keep the rules' order (the API's)."""
    prj = P["prj"]
    for r, chain in ((_refinement_on(prj, {}, 3.0, "menu"), True), (_d2_refinement(P), False)):
        nx = ji.suggest_next(prj, r.id, limit=20)
        assert nx[0]["menu"] == 0 and all("lift" not in x for x in nx)
        menu = _menu_rows(nx)
        assert [x["menu"] for x in menu] == list(range(1, len(menu) + 1)) and len(menu) <= ji.MENU_MAX
        kinds = [x["type"] for x in menu]
        shown = {nx[0]["type"], *kinds}
        want = {"Refine3D", "DensityModify", "Class3D"} | ({"CtfRefine", "Polish", "LocalRefine"} if chain
                                                          else {"LocalRefine"})
        assert want <= shown, (want - shown, kinds)
        plain = [x["type"] for x in menu if not x.get("warn") and x["type"] != "Extract"]   # (a finer extraction: lifted)
        assert plain == sorted(plain, key=ji.COMMON_NEXT["Refine3D"].index), plain
        assert {"SymExpand", "SubParticles", "MaskCreate", "ExportParticles", "BestMicrographs", "Sieve"}.isdisjoint(kinds)
        lr = next(x for x in menu if x["type"] == "LocalRefine")
        assert lr["inputs"] == {"particles": r.id}                         # (no mask of this map yet)
    assert {"SymExpand", "MaskCreate"} <= {x["type"] for x in nx}           # still suggested (API, New job page)
    c2 = ji.suggest_next(prj, P["c2"].id, limit=20)                         # 2D classes: Select, then ab initio only
    assert c2[0]["type"] == "Select" and [x["type"] for x in _menu_rows(c2)] == ["InitialModel"]
    assert any(x["type"] == "ExportParticles" and x["menu"] is None for x in c2)


def test_next_menu_table_names_job_types():
    """COMMON_NEXT names registered job types only, each once per list."""
    reg = ji._reg()                                  # (movie job types too: suggest_next's registry)
    for t, nxt in ji.COMMON_NEXT.items():
        assert t in reg and len(set(nxt)) == len(nxt), t
        assert all(x in reg for x in nxt), (t, [x for x in nxt if x not in reg])


@pytest.mark.skipif(__import__("shutil").which("node") is None, reason="needs node")
def test_next_menu_html_is_names_only(P):
    """The job page draws the short menu from the served rows (dash.js nextSteps): names only - no reason text, no
    paragraph - in the rows' menu order, without the step that has its own button (Make a mask...), and last Other job
    types...; the page foot shows the same names."""
    import re
    import shutil
    import subprocess
    from pathlib import Path
    prj = P["prj"]
    from celeris.uimeta import TYPES
    names = {t: re.sub(r"\s*\([^)]*\)\s*$", "", TYPES.get(t, {}).get("name", t)) for t in ji._reg()}
    label = lambda x: (re.sub("^" + x["type"] + "(?=,|$)", names[x["type"]], x["title"]) if x.get("title")
                       else names[x["type"]])
    dash = (Path(__file__).resolve().parents[1] / "celeris" / "web" / "dash.js").read_text(encoding="utf-8")
    code = dash[dash.index("const NEXT_LIMIT ="):dash.index("// a multi-class 3D job's classes")]
    served = {t: {"inputs": [{"types": list(i.types)} for i in sp.inputs]} for t, sp in ji._reg().items()}
    taken = {x for d in served.values() for i in d["inputs"] for x in i["types"]}
    for job, mask_button in ((_d2_refinement(P), True), (P["c2"], False)):
        rows = ji.suggest_next(prj, job.id, limit=20)
        if mask_button:                             # (a mask row placed in the menu: the page's own button wins)
            next(x for x in rows if x["type"] == "MaskCreate")["menu"] = 1
        menu_rows = [x for x in _menu_rows(rows) if not (mask_button and x["type"] == "MaskCreate")]
        script = ("(async () => {\nconst esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/\"/g, '&quot;');"
                  f"const NAMES = {json.dumps(names)}, ROWS = {json.dumps(rows)}, types = {json.dumps(served)};"
                  "const jobTypeName = t => NAMES[t] || t, icon = t => '<i class=\"ico\"></i>', shownSuggestion = () => true;"
                  f"let current = {json.dumps(job.name)}, pageGen = 0; const jobs = [], PROJECT = '/p';"   # (pageGen: the page's
                  # generation, declared outside the slice - nextSteps draws only the page it was asked for)
                  "const els = {}, $ = s => els[s] || (els[s] = {innerHTML: '', hidden: true, querySelectorAll: () => []});"
                  f"const document = {{querySelector: s => s === '.jhead #me-act' && {json.dumps(mask_button)} ? {{}} : null}};"
                  "const suggestionsFor = async () => JSON.parse(JSON.stringify(ROWS)), openSuggestion = () => {}, jobPicker = () => {};\n"
                  + code +
                  f"\nawait nextSteps({{name: {json.dumps(job.name)}, status: 'finished', type: {json.dumps(job.type)}}});"
                  "return {slot: $('#nextslot').innerHTML, foot: $('#jnext').innerHTML};"
                  "\n})().then(x => console.log(JSON.stringify(x)), e => { console.error(e); process.exitCode = 1; });")
        r = subprocess.run([shutil.which("node"), "-"], input=script, capture_output=True, text=True, timeout=20, encoding="utf-8")
        assert r.returncode == 0, r.stderr
        out = json.loads(r.stdout)
        menu = out["slot"][out["slot"].index('class="menu-list"'):]
        labels = [re.sub(r"<[^>]+>", "", b).strip() for b in re.findall(r"<button[^>]*>(.*?)</button>", menu)]
        assert labels[-1] == "Other job types…" and len(labels) == len(menu_rows) + 1, labels
        assert labels[:-1] == [label(x) for x in menu_rows]               # in the rows' menu order
        assert all(len(t) <= 40 for t in labels), labels
        for html in (out["slot"].split('id="nextj"')[1].split("</button>", 1)[1], out["foot"]):
            assert 'class="why"' not in html and "jtb" not in html
            assert not any(x["why"][:30] in html for x in rows), html      # no reason text: names only
        if mask_button:
            assert "Create mask" not in menu and "MaskCreate" not in menu
        foot = [re.sub(r"<[^>]+>", "", b).strip() for b in re.findall(r'<span class="jtn">(.*?)</span></button>', out["foot"])]
        assert foot[1:-1] == labels[:-1] and foot[-1] == "Other job types…"
    # a job no job type takes as an input (a download: its next steps take its files): no Other job types...
    lone = next(t for t in served if t not in taken)
    script = script.replace(f"type: {json.dumps(job.type)}}});", f"type: {json.dumps(lone)}}});")
    r = subprocess.run([shutil.which("node"), "-"], input=script, capture_output=True, text=True, timeout=20, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert "Other job types" not in out["slot"] and "Other job types" not in out["foot"], lone


def test_a_chooser_builds_the_job_registry_once(P, monkeypatch):
    """The particles chooser (candidates: input_refusal / card / the frame checks per job) and Pick's template list
    (template_jobs: holds per job) and the job page's Next suggestions (suggest_next: the frame check of every job
    made from it) asked jobs.registry() again for every job - a build is a few ms, so a few hundred jobs took seconds
    per chooser (330 jobs: 6.0 s, 0.9 s, 0.15 - 0.27 s). One build per call now, and the same cards."""
    from celeris import picktemplates
    prj = P["prj"]
    before = (ji.candidates(prj, "Refine3D", "particles"), picktemplates.template_jobs(prj))
    real, calls = jobs.registry, []
    monkeypatch.setattr(jobs, "registry", lambda: calls.append(1) or real())
    for fn in (lambda: ji.candidates(prj, "Refine3D", "particles"), lambda: picktemplates.template_jobs(prj),
               lambda: ji.suggest_next(prj, P["ex"].id)):
        calls.clear()
        fn()
        assert len(calls) == 1
    assert (ji.candidates(prj, "Refine3D", "particles"), picktemplates.template_jobs(prj)) == before
    calls.clear()                                   # nothing kept between calls: a changed registry is read
    ji._reg()
    ji._reg()
    assert len(calls) == 2
