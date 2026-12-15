# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A refinement started from an InitialModel that drew max_particles at random from its input refines every particle of
that input - exactly that input - from the InitialModel's map: its poses where it has them, a global search for the rest
(search_new), whether made from the job page's Next proposal (jobinputs.suggest_next), through the API without that
setting, or with the InitialModel as particles; set off, only the drawn ones. Covers a Select input (a fixed set), an
unfiltered Class2D whose extraction grew since and a Class2D with classes chosen (a Select made for the input:
jobinputs.make_drawn), several models (HeteroRefine), and duplicates between a posed particle's aligned centre and a
newcomer's pick (one rule before the half split). Small synthetic project, CPU, no images loaded beyond the tables
(jobs.session_3d stubbed).

    CELERIS_DEVICE=cpu pytest -q tests/test_initial_model_all_particles.py
"""
from types import SimpleNamespace

import numpy as np
import pytest

from celeris import jobinputs, jobs
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris import refinecore as rc
from celeris.jobspec import params_of
from celeris.project import Project

BOX, APIX, MICS, PER = 16, 2.0, 4, 30
N = MICS * PER                  # extracted
DRAWN = 40                      # InitialModel max_particles (< the selection)
STEP_A = 60.0                    # picks 60 A apart along x


def _maps(job, prefix="", box=16, apix=APIX):
    import torch
    from celeris import abinitio as ab
    g = torch.linspace(-1, 1, box)
    r = torch.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    for nm in ("map", "map_nomask", "half1_unfil", "half2_unfil"):
        ab._save_mrc(job.out(f"{prefix}{nm}.mrc"), torch.exp(-(r / 0.4) ** 2), apix)


def _build(tmp):
    prj = Project(str(tmp / "prj"))
    rng = np.random.default_rng(0)
    files = []
    for i in range(MICS + 1):                               # (the last one: no particles until a test adds some)
        f = tmp / "mov" / f"m_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"m" * 512 + bytes([i]) * 64)
        files.append(str(f))
    imp = prj.import_movies(files)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies().set_index("path").loc[files]["id"]]
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (2048, 2048),
                           pp.CTFFit(15000.0 + 100 * i, 14000.0 + 100 * i, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=20.0,
                                     dark=False, picks=0), [mc], "ex")
    uids, movie = [], []
    for k, mid in enumerate(mids[:MICS]):
        xy = np.stack([60.0 + 60 * np.arange(PER), np.full(PER, 400.0 + 10 * k)], 1)
        uids.append(prj.add_particles(ex, mid, xy, rng.normal(size=(PER, BOX, BOX)).astype(np.float32), APIX,
                                      columns=dict(score=np.arange(PER) + 10.0 * k)))
        movie.append(np.full(PER, mid, np.uint32))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    uid, movie = np.concatenate(uids), np.concatenate(movie)
    c2 = prj.new_job("Class2D", params_of(jobs.Class2DSettings()) | dict(particles=ex.id, n_classes=4), [ex], "c2")
    cls = (np.arange(N) % 4).astype(np.int16)
    prj.table(c2, "particles").write(dict(uid=uid, cls=cls), movie)
    prj.consolidate(c2)
    prj.write_mrc(c2.out("classes.mrcs"), np.zeros((4, 8, 8), np.float32), 1.0)
    prj.set_status(c2, "finished", dict(particles=N, classes=4))
    kept = uid[cls < 3]                                     # classes 1-3 kept, class 4 rejected
    sel = prj.select(c2, kept, "kept")
    prj.update_params(sel, classes=[1, 2, 3])
    return dict(prj=prj, mc=mc, mids=mids, ex=ex, c2=c2, sel=sel, uid=uid, movie=movie, cls=cls, kept=kept, rng=rng)


def _initial_model(P, label, params, n_input, drawn, shift_x=None, models=1):
    """An InitialModel as initial_model_job stores a particle start, finished with poses for the drawn uids
    (jobs._initial_model_from_particles); models > 1: that many classes (cls / model columns, class maps)."""
    prj, uid, movie, rng = P["prj"], P["uid"], P["movie"], P["rng"]
    s = jobs.InitialModelSettings(max_particles=len(drawn), n_models=models,      # several models: an older job's
                                  seeds="joint" if models > 1 else "independent")  # seeds (no longer offered), read
    src = prj.job(params.get("select") or params["class2d"])
    im = prj.new_job("InitialModel", dict(params_of(s), start="particles", **params), [src], label)
    n = len(drawn)
    dm = movie[[int(np.flatnonzero(uid == u)[0]) for u in drawn]]
    model = (np.arange(n) % models).astype(np.int16)
    cols = dict(uid=np.asarray(drawn, np.int64), rot=rng.uniform(-180, 180, n).astype(np.float32),
                tilt=rng.uniform(5, 175, n).astype(np.float32), psi=rng.uniform(-180, 180, n).astype(np.float32),
                shift_x_a=np.zeros(n, np.float32) if shift_x is None else np.asarray(shift_x, np.float32),
                shift_y_a=np.zeros(n, np.float32), half=(np.arange(n) % 2).astype(np.uint8),
                fit=np.ones(n, np.float32), used=np.ones(n, bool), model=model)
    if models > 1:
        cols["cls"] = model
    prj.table(im, "particles").write(cols, dm)
    prj.consolidate(im)
    summ = dict(particles=n, particles_input=int(n_input), particles_used=n, sym="C1", start="particles", box=BOX,
                apix=APIX)
    if models == 1:
        _maps(im)
        summ.update(resolution_a=12.0, resolution_solvent_mask_a=12.0, map=prj.rel(im.find("map.mrc")))
    else:
        for k in range(1, models + 1):
            _maps(im, f"class{k:02d}_")
        summ.update(classes=models, class_table=[dict(cls=k, particles=int((model == k - 1).sum()), share=1 / models,
                                                      resolution_a=12.0) for k in range(1, models + 1)])
        _maps(im, "consensus_")
    prj.set_status(im, "finished", summ)
    return prj.job(im.id)


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    P = _build(tmp_path_factory.mktemp("imall"))
    kept = P["kept"]
    d = np.sort(P["rng"].permutation(len(kept))[:DRAWN])
    P["drawn"] = kept[d]
    P["im"] = _initial_model(P, "im", dict(class2d=P["c2"].id, select=P["sel"].id), len(kept), P["drawn"])
    return P


def _rows(prj, job, monkeypatch, settings=jobs.Refine3DSettings):
    """The particles the job would refine (its loading stage, refinecore.load, as jobs._refine3d_round /
    run_hetero_refine call it; the images themselves not read): (sorted uids, the Loaded)."""
    from celeris import jobs_sources, jobs_initial, jobs_refine3d  # (split: patched where used)
    for _mod in (jobs, jobs_sources, jobs_initial, jobs_refine3d):
        monkeypatch.setattr(_mod, "duplicate_distance", lambda project, pj: 1.0)
    from celeris import jobs_initial, jobs_hetero  # (split: patched where used)
    for _mod in (jobs, jobs_initial, jobs_hetero):
        monkeypatch.setattr(_mod, "session_3d", lambda project, job, src, *a, **k:
                            (None, SimpleNamespace(N=src.N, box_capped=None), {}))
    s = jobs.settings_of(job, settings)
    pj, qj = (prj.job(job.params[k]) if job.params.get(k) not in (None, "", 0) else None for k in ("particles", "poses"))
    L = rc.load(prj, job, s, pj, qj, expand=qj is not None and qj.type not in jobs.CLASS_JOBS, with_img=True,
                classes=getattr(s, "classes", ()), log=lambda *a: None, search_new=bool(s.search_new))
    return np.unique(L.src.parts["celUid"].to_numpy(np.int64)[L.img]), L


def _next(prj, im, t="Refine3D"):
    props = [x for x in jobinputs.suggest_next(prj, im) if x["type"] == t]
    assert props, f"InitialModel's Next proposes {t}"
    return props[0]


def test_next_refine3d_takes_every_particle_of_the_initial_models_input(P, monkeypatch):
    prj, im = P["prj"], P["im"]
    p = _next(prj, im)
    r3 = jobs.new_job(prj, "Refine3D", p["inputs"], p["settings"], "next")
    assert int(r3.params["poses"]) == im.id and int(r3.params["reference"] or im.id) == im.id
    u, L = _rows(prj, r3, monkeypatch)
    assert len(u) == len(P["kept"]) and set(u) == set(P["kept"].tolist())     # all selected, not the rejected class
    assert int(L.new.sum()) == len(P["kept"]) - DRAWN                         # the ones it did not align search first
    drawn = np.isin(L.src.parts["celUid"].to_numpy(np.int64)[L.img], P["drawn"])
    assert not L.new[drawn].any()                                             # the drawn ones start from their poses


def test_api_refine3d_from_initial_model_takes_all_unless_limited(P, monkeypatch):
    prj, im = P["prj"], P["im"]
    r3 = jobs.new_job(prj, "Refine3D", dict(particles=im.id), {}, "api")
    assert r3.params["search_new"] is True
    assert len(_rows(prj, r3, monkeypatch)[0]) == len(P["kept"])
    lim = jobs.new_job(prj, "Refine3D", dict(particles=im.id), dict(search_new=False), "limited")   # the user's limit
    assert len(_rows(prj, lim, monkeypatch)[0]) == DRAWN
    # the form's line says what the particles input comes to
    txt = jobinputs.resolve_text(prj, "Refine3D", dict(particles=im.id))
    assert f"{len(P['kept']):,}" in txt["particles"] and txt.get("__search_new") is True
    # a job without search_new keeps the drawn subset, and its line says so
    txt = jobinputs.resolve_text(prj, "Class3D", dict(particles=im.id))
    assert txt["particles"].startswith(f"{DRAWN:,} particles") and "Refine3D first" in txt["particles"]
    assert "__search_new" not in txt


def test_initial_model_images_are_its_own_selection(P):
    """images_of an InitialModel made on a Select of 2D classes: that Select (not the Class2D's whole extraction)."""
    assert jobinputs.images_of(P["prj"], P["im"]).id == P["sel"].id


def test_a_posed_particle_shifted_onto_a_newcomer_is_one_particle(P, monkeypatch):
    """Duplicates by picked OR aligned centres before the half split: a drawn particle whose shift put it on an undrawn
    neighbour's pick is that neighbour - the newcomer is left out, not refined in the other half."""
    prj, uid, kept = P["prj"], P["uid"], P["kept"]
    left, right = uid[0], uid[1]                         # micrograph 1, picks 1 and 2 (classes 1 and 2: both kept)
    drawn = np.sort(kept[kept != right])
    shift = np.where(drawn == left, STEP_A, 0.0)         # the left one aligned exactly onto the right one's pick
    im = _initial_model(P, "im_shift", dict(class2d=P["c2"].id, select=P["sel"].id), len(kept), drawn, shift_x=shift)
    r3 = jobs.new_job(prj, "Refine3D", dict(particles=im.id), {}, "dup")
    u, L = _rows(prj, r3, monkeypatch)
    assert right not in u and left in u and len(u) == len(kept) - 1
    assert int(L.n_dup) >= 1


def test_class2d_input_is_exactly_its_table_even_after_the_extraction_grew(tmp_path, monkeypatch):
    """An InitialModel on a whole Class2D (no Select): the refinement takes the particles the Class2D classified, not
    ones extracted since; on a Class2D with classes chosen in its settings, those classes' particles. Both through a
    Select made for the input (params drawn_for), made once."""
    P = _build(tmp_path)
    prj, c2, uid, cls = P["prj"], P["c2"], P["uid"], P["cls"]
    rng = P["rng"]
    im_all = _initial_model(P, "im_c2", dict(class2d=c2.id), N, np.sort(rng.permutation(uid)[:DRAWN]))
    in12 = uid[cls < 2]
    im_12 = _initial_model(P, "im_c2_12", dict(class2d=c2.id, classes=[1, 2]), len(in12),
                           np.sort(rng.permutation(in12)[:DRAWN]))
    xy = np.stack([60.0 + 60 * np.arange(5), np.full(5, 900.0)], 1)    # the extraction grows afterwards (another
    n_ex = len(prj.table(P["ex"], "particles").read(["uid"])["uid"])  # micrograph)
    prj.add_particles(P["ex"], P["mids"][MICS], xy, rng.normal(size=(5, BOX, BOX)).astype(np.float32), APIX,
                      columns=dict(score=np.arange(5) + 100.0))
    prj.consolidate(P["ex"])
    assert len(prj.table(P["ex"], "particles").read(["uid"])["uid"]) == n_ex + 5
    for im, want in ((im_all, uid), (im_12, in12)):
        p = _next(prj, im)
        r3 = jobs.new_job(prj, "Refine3D", p["inputs"], p["settings"], f"next_{im.id}")
        sel = prj.job(r3.params["particles"])
        assert sel.type == "Select" and sel.params.get("drawn_for") == im.id and r3.params["search_new"] is True
        u, _ = _rows(prj, r3, monkeypatch)
        assert set(u) == set(want.tolist())
        again = jobs.new_job(prj, "Refine3D", dict(particles=im.id), {}, f"again_{im.id}")
        assert int(again.params["particles"]) == sel.id                  # the same Select, not a second one
    # the user's limit: no Select made, the drawn ones only
    n_sel = sum(r.type == "Select" for r in prj.jobs().itertuples())
    lim = jobs.new_job(prj, "Refine3D", dict(particles=im_all.id), dict(search_new=False), "limited")
    assert len(_rows(prj, lim, monkeypatch)[0]) == DRAWN
    assert sum(r.type == "Select" for r in prj.jobs().itertuples()) == n_sel


def test_next_heterorefine_of_several_models_takes_every_particle(P, monkeypatch):
    prj, kept = P["prj"], P["kept"]
    im = _initial_model(P, "im_k2", dict(class2d=P["c2"].id, select=P["sel"].id), len(kept),
                        np.sort(P["rng"].permutation(kept)[:DRAWN]), models=2)
    p = _next(prj, im, "HeteroRefine")
    assert p["settings"].get("search_new") is True
    het = jobs.new_job(prj, "HeteroRefine", p["inputs"], p["settings"], "het")
    assert het.params["search_new"] is True and int(het.params["poses"]) == im.id
    u, L = _rows(prj, het, monkeypatch, jobs.HeteroRefineSettings)
    assert set(u) == set(kept.tolist()) and int(L.new.sum()) == len(kept) - DRAWN
    with pytest.raises(ValueError, match="global_search"):              # newcomers get poses only from that search
        jobs.new_job(prj, "HeteroRefine", p["inputs"], dict(p["settings"], global_search=False), "het_local")
    old = jobs.settings_of(SimpleNamespace(params=dict(references=["1", "2"]), type="HeteroRefine"),
                           jobs.HeteroRefineSettings)
    assert old.search_new is False                                       # a version 1 job: as it ran


def test_halves_drawn_keep_theirs_newcomers_by_uid(P, monkeypatch):
    """Gold standard with newcomers: each drawn particle stays in the half the InitialModel gave it (so it meets only
    that half map when the halves start from the InitialModel's: half_maps_start), each newcomer - in neither half map
    - in the half fixed by its uid (the same in every refinement), no particle in both."""
    prj, im = P["prj"], P["im"]
    r3 = jobs.new_job(prj, "Refine3D", dict(particles=im.id), {}, "halves")
    _, L = _rows(prj, r3, monkeypatch)
    u = L.src.parts["celUid"].to_numpy(np.int64)[L.img]
    t = prj.table(im, "particles").read(["uid", "half"])
    own = dict(zip(t["uid"].tolist(), t["half"].tolist()))
    assert len(np.unique(u)) == len(u)
    assert all(int(h) == own[int(x)] for x, h in zip(u[~L.new], L.half[~L.new]))
    assert (L.half[L.new] == jobs.uid_half(u[L.new])).all() and set(np.unique(L.half)) == {0, 1}


def test_input_select_lifecycle(tmp_path, monkeypatch):
    """The Select made for an InitialModel's input: no lineage edge that keeps the InitialModel from being deleted,
    not reused once the InitialModel's input changed (a rerun as itself), and check_job says what new_job makes."""
    P = _build(tmp_path)
    prj, c2, uid = P["prj"], P["c2"], P["uid"]
    im = _initial_model(P, "im_c2", dict(class2d=c2.id), N, np.sort(P["rng"].permutation(uid)[:DRAWN]))
    n_jobs = len(prj.jobs())
    chk = jobs.check_job(prj, "Refine3D", dict(particles=im.id), {})
    assert chk["ok"] and chk["settings"]["search_new"] is True and chk["drawn"]["particles"] == N
    assert len(prj.jobs()) == n_jobs                                          # (nothing written by the check)
    r3 = jobs.new_job(prj, "Refine3D", dict(particles=im.id), {}, "first")
    sel = prj.job(r3.params["particles"])
    assert set(prj.selected_uids(sel).tolist()) == set(uid.tolist())
    # rerun as itself on fewer particles: its recorded input differs, the old Select is not taken again
    np.save(im.out(jobs.INPUT_UIDS), np.sort(uid[:100]))
    r3b = jobs.new_job(prj, "Refine3D", dict(particles=im.id), {}, "second")
    sel2 = prj.job(r3b.params["particles"])
    assert sel2.id != sel.id and set(prj.selected_uids(sel2).tolist()) == set(uid[:100].tolist())
    for j in (r3b, r3):
        prj.set_status(j, "cancelled")
        prj.delete_job(j.id)
    prj.delete_job(im.id)                       # (its input's Selects stay, holding their own particles)
    assert prj.job(sel.id).status == "finished"
