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
(jobs.session_3d stubbed). Below them: InitialModel on any particle job (copies of one particle refused, caps, a model
still to run) and its settings changed in place / run again for every input form.

    CELERIS_DEVICE=cpu pytest -q tests/test_initial_model_all_particles.py
"""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from celeris import jobinputs, jobs, jobs_initial
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris import refinecore as rc
from celeris.jobspec import params_of
from celeris.project import Project
from test_particle_sets import _extract, _movies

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
    assert het.params["search_new"] is True and int(het.params["poses"]) == im.id   # (accepted, not used: every
    # particle searches every map)
    from celeris.jobs_sources import particle_source
    u = particle_source(prj, prj.job(het.params["particles"])).parts["celUid"].to_numpy(np.int64)
    assert set(u.tolist()) == set(kept.tolist())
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

# --- InitialModel on any particle job: model_input_scope for class starts, unfinished inputs, copies of one particle
# (symmetry / subtraction copies refused), caps set before and after the refinements made on a model. Each case states
# what the code did before the change. A model run by this code records summary input_record "all" beside
# input_uids.npy (jobs_initial.INPUT_RECORD): _finish(..., input_record="all") stands for one. (BOX / APIX here equal
# test_particle_sets', whose _movies / _extract make these projects.)
COPIES = "ab initio needs one image per particle"


def _finish(p, j, uid, movie, **summary):
    z = np.zeros(len(uid), np.float32)
    p.table(j, "particles").write(dict(uid=uid, rot=z, tilt=z, psi=z, shift_x_a=z, shift_y_a=z,
                                       used=np.ones(len(uid), bool), half=np.arange(len(uid)) % 2), movie)
    p.set_status(j, "finished", dict(dict(particles=len(uid)), **summary))


def _two_class_2d(p, tmp_path, n_mics=6):
    mc, mids = _movies(p, tmp_path, "m", n_mics)
    ex, uid, _ = _extract(p, mc, mids[:6], "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    movie = np.repeat(mids[:6], 100)
    c = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2d")
    p.table(c, "particles").write(dict(uid=uid, cls=np.arange(len(uid)) % 2), movie)
    p.set_status(c, "finished", dict(particles=len(uid), classes=2))
    return mc, mids, ex, uid, movie, c


# --- 1. model_input_scope reaches InitialModels that never drew from particles (start "classes") --------------------
@pytest.mark.parametrize("particles", ["model", "extract"])
def test_r5_class_start_model_search_new_unchanged(tmp_path, monkeypatch, particles):
    """An InitialModel from 2D classes (start "classes", as the dashboard makes it from two Selects of one Class2D:
    class2d = the Class2D, classes in its settings - images_of gives the Extract), finished with poses for class 1.
    A Refine3D with search_new on and the Extract (given as the model or by hand) as particles: the earlier code refines every
    particle of the Extract (search_new: "particles of the particles job without any pose in the poses job join").
    The branch's model_input_scope cuts the newcomers to class 1 (drawn_uids' Class2D fallback) though this model drew
    nothing and has no input_uids.npy - a Refine3D unrelated to InitialModel-from-particles behaves differently."""
    p = Project(str(tmp_path / "p"))
    mc, mids, ex, uid, movie, c = _two_class_2d(p, tmp_path)
    m = p.new_job("InitialModel", dict(class2d=c.id, classes=[1], start="classes", sym="C1"), [c], "im2d")
    _finish(p, m, uid[0::2][:200], movie[0::2][:200])           # (the class start's particles: some of class 1)
    ins = dict(particles=m.id) if particles == "model" else dict(particles=ex.id, poses=m.id, reference=m.id)
    r = jobs.new_job(p, "Refine3D", ins, dict(search_new=True))
    assert int(r.params["particles"]) == ex.id and int(r.params["poses"]) == m.id
    got, L = _rows(p, r, monkeypatch)
    assert len(got) == 600, f"the earlier code: all 600 of the Extract; here {len(got)}"


def test_r5_class_start_model_on_growing_extraction(tmp_path, monkeypatch):
    """Same model kind (start classes, whole Class2D, no classes chosen = every class). The Extract grows afterwards
    (a streamed extraction). Refine3D on the model with search_new on: the earlier code takes the grown particles too (they
    search first); the branch drops them (scope = the Class2D's table)."""
    p = Project(str(tmp_path / "p"))
    mc, mids, ex, uid, movie, c = _two_class_2d(p, tmp_path, n_mics=7)
    # (the Class2D classified the first 600; a seventh micrograph is extracted later)
    m = p.new_job("InitialModel", dict(class2d=c.id, start="classes", sym="C1"), [c], "im2d")
    _finish(p, m, uid[:300], movie[:300])
    rng = np.random.default_rng(2)
    p.add_particles(ex, mids[-1], np.column_stack((100. + 36 * np.arange(50), np.full(50, 900.))),
                    rng.normal(size=(50, BOX, BOX)).astype(np.float32), APIX, columns=dict(score=np.ones(50)))
    p.consolidate(ex)
    r = jobs.new_job(p, "Refine3D", dict(particles=m.id), dict(search_new=True))
    got, _ = _rows(p, r, monkeypatch)
    assert len(got) == 650, f"the earlier code: 650 (600 + 50 grown); here {len(got)}"


# --- 2. Live-like continuous refine (model on a Select, round on a larger Select): unchanged on both ------------------
def test_r5_live_round_from_ab_initio_unchanged(tmp_path, monkeypatch):
    """Live: ab initio on round 1's selection S1 (stored class2d = Class2D, select = S1), the refinement on a larger
    selection S2 from the ab initio poses with search_new (livesession._refine: poses = ab, search_new when
    _ab_selection(ab) != sel). images_of(ab) = S1 != S2: no scope. Both refine all of S2."""
    p = Project(str(tmp_path / "p"))
    mc, mids, ex, uid, movie, c = _two_class_2d(p, tmp_path)
    s1 = p.select(c, uid[:200], "s1")
    s2 = p.select(c, uid[:500], "s2")
    m = p.new_job("InitialModel", dict(class2d=c.id, select=s1.id, start="classes", sym="C1"), [s1], "ab")
    _finish(p, m, uid[:200], movie[:200])
    r = jobs.new_job(p, "Refine3D", dict(particles=s2.id, poses=m.id, reference=m.id), dict(search_new=True))
    got, L = _rows(p, r, monkeypatch)
    assert len(got) == 500 and int(L.new.sum()) == 300


# --- 3. search_new turned on by apply for a helical HeteroRefine: refused at make -----------------------------------
def test_r5_pending_model_hetero_helical_not_refused(tmp_path):
    """InitialModel (from particles, default cap) on a queued Refine3D; a helical HeteroRefine (helical_rise_a set)
    made on the queued model. apply's _pending_model_input turns search_new on (not given), and HeteroRefine's make
    then refuses: 'search_new: ... (not with helical classes)' - a setting the user never chose. New path (the earlier code
    takes no InitialModel on a Refine3D: skipped there); the earlier drawn_from branch does the same for a finished model
    that drew (pre-existing)."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 6)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    q = p.new_job("Refine3D", dict(particles=ex.id), [ex], "pending")
    p.set_status(q, "queued")
    try:
        m = jobs.new_job(p, "InitialModel", dict(class2d=q.id), dict(n_models=2))
    except ValueError as e:
        if "class2d takes" in str(e):
            pytest.skip("the earlier code: InitialModel takes no Refine3D")
        raise
    p.set_status(m, "queued")
    h = jobs.new_job(p, "HeteroRefine", dict(particles=m.id, references=[f"{m.id}:1", f"{m.id}:2"]),
                     dict(helical_rise_a=[4.75, 4.75], helical_twist_deg=[-1.0, -1.0]))
    assert not h.params.get("search_new")


# --- 4. the copies judgement: a Subtract with one image per particle --------------------------------------------------
@pytest.mark.parametrize("when", ["finished", "queued_then_run"])
def test_r5_subtract_of_one_copy_per_particle(tmp_path, monkeypatch, when):
    """A Subtract at the poses of a Select of one class of a C2-expanded Class3D where every particle has ONE copy in
    the class (rows (uid, copy), each uid once; copies 0 and 1 both occur): one subtracted image per particle. The
    branch refuses it as 'one subtracted image per symmetry copy of each particle' (a copy column = copies); the earlier code
    takes it and the ab initio reads each uid once. Same at the run-time re-check for a queued Subtract."""
    from celeris import sgd3d
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 4)
    rng = np.random.default_rng(4)
    xs = 100. + 60 * np.arange(50)
    ex, uid, _ = _extract(p, mc, mids, "ex", xs, rng)
    copy = np.tile([0, 1], len(uid))
    k3 = p.new_job("Class3D", dict(particles=ex.id, sym_expand="C2", n_classes=2), [ex], "classes")
    # class 2: copy 1 of even particles, copy 0 of odd ones - each particle once
    cls = np.where(np.repeat(np.arange(len(uid)) % 2, 2) == copy, 1, 0)
    p.table(k3, "particles").write(dict(uid=np.repeat(uid, 2), copy=copy, cls=cls, half=np.repeat(np.arange(200) % 2, 2),
                                        rot=np.zeros(400), tilt=np.zeros(400), psi=np.zeros(400),
                                        shift_x_a=np.zeros(400), shift_y_a=np.zeros(400)), np.repeat(mids, 100))
    p.set_status(k3, "finished", dict(particles=400, images=200, classes=2))
    sel = jobs.select_classes(p, k3, [2])
    sub = p.new_job("Subtract", dict(ex.params, particles=sel.id, poses=sel.id, sym_expand="C1"), [sel], "sub")

    def write_sub():
        for mid, parents in zip(mids, uid.reshape(-1, 50)):
            cp = np.tile([1, 0], 25)                      # (the copy each parent kept)
            p.add_particles(sub, mid, np.column_stack((xs, np.full(50, 400.))),
                            rng.normal(size=(50, BOX, BOX)).astype(np.float32), APIX, uid=parents,
                            columns=dict(copy=cp, score=np.ones(50)))
        p.consolidate(sub)
        p.set_status(sub, "finished", dict(images=200, particles=200))

    if when == "finished":
        write_sub()
    else:
        p.set_status(sub, "queued")
    ok = jobs.check_job(p, "InitialModel", dict(class2d=sub.id))
    assert ok["ok"], ok.get("error")
    j = jobs.new_job(p, "InitialModel", dict(class2d=sub.id))
    if when != "finished":
        write_sub()
    monkeypatch.setattr(jobs_initial, "session_3d", lambda p_, job, src, *a: (None, src, None))
    seen = {}

    def capture(src, path, prm, rs, *, dedup, half_of, log):
        seen.update(n=src.N, uids=src.parts.celUid.nunique())
        return {}

    monkeypatch.setattr(sgd3d, "run_particles", capture)
    jobs_initial._initial_model_from_particles(p, j, jobs.settings_of(j, jobs.InitialModelSettings), lambda *a: None)
    assert seen["n"] == seen["uids"] == 200


# --- 5. a finished from-particles model below the cap, input = the Extract that grows: the earlier code's behaviour ----------
def test_r5_uncapped_particles_model_growing_extraction(tmp_path, monkeypatch):
    """InitialModel start particles on an Extract (600 < cap: drew nothing), finished (input_uids.npy = the 600). The
    Extract grows by 50. Refine3D on the model with search_new on (by hand): 650, as on the earlier code - an uncapped model on
    its images job itself sets no limit (model_input_scope)."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 7)
    ex, uid, _ = _extract(p, mc, mids[:6], "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    m = jobs.new_job(p, "InitialModel", dict(class2d=ex.id))
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid))
    _finish(p, m, uid, np.repeat(mids[:6], 100), particles_input=600, input_record="all")
    rng = np.random.default_rng(2)
    p.add_particles(ex, mids[-1], np.column_stack((100. + 36 * np.arange(50), np.full(50, 900.))),
                    rng.normal(size=(50, BOX, BOX)).astype(np.float32), APIX, columns=dict(score=np.ones(50)))
    p.consolidate(ex)
    r = jobs.new_job(p, "Refine3D", dict(particles=m.id), dict(search_new=True))
    got, _ = _rows(p, r, monkeypatch)
    assert len(got) == 650


def test_r5_queued_subtract_at_select_of_copies_refused_at_make(tmp_path):
    """A Select of class 2 of a C2-expanded Class3D holding BOTH copies of every particle (its copies in copies.npz,
    no copy column in its table), a Subtract queued at its poses (sym_expand C1): when it runs it writes one subtracted
    image per (uid, copy) - two per particle - and the run-time re-check refuses the InitialModel. Predictable at make
    (jobs_class2d.selected_copies reads copies.npz), but _rows_are_copies looks only for a `copy` column in a finished
    job's table, so check_job / new_job accept it and the job fails after queueing. (The earlier code takes it and reads 400
    images of 200 particles: no regression, the branch's own 'refused at make when predictable' claim.)"""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 4)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 60 * np.arange(50), np.random.default_rng(4))
    copy = np.tile([0, 1], len(uid))
    k3 = p.new_job("Class3D", dict(particles=ex.id, sym_expand="C2", n_classes=2), [ex], "classes")
    cls = np.where(np.repeat(np.arange(len(uid)) < 100, 2), 1, 0)        # class 2: both copies of the first 100
    p.table(k3, "particles").write(dict(uid=np.repeat(uid, 2), copy=copy, cls=cls, half=np.repeat(np.arange(200) % 2, 2),
                                        rot=np.zeros(400), tilt=np.zeros(400), psi=np.zeros(400),
                                        shift_x_a=np.zeros(400), shift_y_a=np.zeros(400)), np.repeat(mids, 100))
    p.set_status(k3, "finished", dict(particles=400, images=200, classes=2))
    sel = jobs.select_classes(p, k3, [2])
    assert sel.find("copies.npz")
    sub = p.new_job("Subtract", dict(ex.params, particles=sel.id, poses=sel.id, sym_expand="C1"), [sel], "sub")
    p.set_status(sub, "queued")
    out = jobs.check_job(p, "InitialModel", dict(class2d=sub.id))
    assert not out["ok"] and COPIES in out["error"]


def test_r5_cap_set_by_edit_after_child_was_made(tmp_path, monkeypatch):
    """Refine3D Q queued (will hold 300 of 600) -> InitialModel without a cap (max_particles 0) -> Refine3D R queued on
    the model: _pending_model_input is False (ab_drew needs a cap), so R keeps search_new off. The model's settings are
    then edited to max_particles 200 (allowed while queued). R is not revisited: it refines only the 200 drawn
    particles, while a Refine3D made after the model ran refines all 300 (make_drawn / search_new). New path (the earlier code
    takes no InitialModel on a Refine3D)."""
    from celeris import scheduler
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 6)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    movie = np.repeat(mids, 100)
    q = p.new_job("Refine3D", dict(particles=ex.id), [ex], "pending")
    p.set_status(q, "queued")
    try:
        m = jobs.new_job(p, "InitialModel", dict(class2d=q.id), dict(max_particles=0))
    except ValueError as e:
        if "class2d takes" in str(e):
            pytest.skip("the earlier code: InitialModel takes no Refine3D")
        raise
    p.set_status(m, "queued")
    r = jobs.new_job(p, "Refine3D", dict(particles=m.id))
    m = scheduler.edit_job(p, m, settings=dict(max_particles=200))
    assert int(m.params["max_particles"]) == 200
    _finish(p, q, uid[1::2], movie[1::2])
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid[1::2]))
    _finish(p, m, uid[1:401:2], movie[1:401:2], particles_input=300, input_record="all")
    late = jobs.new_job(p, "Refine3D", dict(particles=m.id))
    np.testing.assert_array_equal(_rows(p, late, monkeypatch)[0], np.sort(uid[1::2]))
    np.testing.assert_array_equal(_rows(p, p.job(r.id), monkeypatch)[0], np.sort(uid[1::2]))


# --- Further fixes: the limit where it applies, and its log line ----------------------------------------------------
def _load_logged(p, r, monkeypatch):
    """_rows with the loader's log kept."""
    from types import SimpleNamespace
    from celeris import jobs_hetero, jobs_refine3d, jobs_sources, refinecore as rc
    for _mod in (jobs, jobs_sources, jobs_initial, jobs_refine3d):
        monkeypatch.setattr(_mod, "duplicate_distance", lambda project, pj: 1.0)
    for _mod in (jobs, jobs_initial, jobs_hetero):
        monkeypatch.setattr(_mod, "session_3d", lambda project, job, src, *a, **k:
                            (None, SimpleNamespace(N=src.N, box_capped=None), {}))
    s = jobs.settings_of(r, jobs.Refine3DSettings)
    pj, qj = p.job(r.params["particles"]), p.job(r.params["poses"])
    lines = []
    L = rc.load(p, r, s, pj, qj, expand=False, with_img=True, classes=(), log=lambda *a: lines.append(" ".join(
        str(x) for x in a)), search_new=bool(s.search_new))
    return np.unique(L.src.parts["celUid"].to_numpy(np.int64)[L.img]), lines


def test_r5f_model_on_a_refinement_limits_and_says_so(tmp_path, monkeypatch):
    """InitialModel from particles on a Refine3D holding 300 of the Extract's 600 (an input other than its images job),
    finished; a Refine3D on the Extract at its poses with search_new: the 300 the model was never given stay out, and
    the run log says how many and why."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 6)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    movie = np.repeat(mids, 100)
    q = p.new_job("Refine3D", dict(particles=ex.id), [ex], "q")
    _finish(p, q, uid[1::2], movie[1::2])
    m = jobs.new_job(p, "InitialModel", dict(class2d=q.id), dict(max_particles=0))
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid[1::2]))
    _finish(p, m, uid[1::2], movie[1::2], particles_input=300, input_record="all")
    r = jobs.new_job(p, "Refine3D", dict(particles=ex.id, poses=m.id, reference=m.id), dict(search_new=True))
    got, lines = _load_logged(p, r, monkeypatch)
    np.testing.assert_array_equal(got, np.sort(uid[1::2]))
    assert any("300 particles of" in x and "not given them" in x for x in lines), lines


def test_r5f_capped_model_on_its_extraction_keeps_its_input(tmp_path, monkeypatch):
    """InitialModel from particles on the Extract itself with a cap it reached (drew 200 of 600), finished; the Extract
    grows by 50. A Refine3D on the Extract (chosen by hand) at its poses with search_new: the 600 the model was given
    (a capped draw is limited to its input; the 50 grown later are not added)."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 7)
    ex, uid, _ = _extract(p, mc, mids[:6], "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    m = jobs.new_job(p, "InitialModel", dict(class2d=ex.id), dict(max_particles=200))
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid))
    _finish(p, m, uid[:200], np.repeat(mids[:6], 100)[:200], particles_input=600, input_record="all")
    rng = np.random.default_rng(2)
    p.add_particles(ex, mids[-1], np.column_stack((100. + 36 * np.arange(50), np.full(50, 900.))),
                    rng.normal(size=(50, BOX, BOX)).astype(np.float32), APIX, columns=dict(score=np.ones(50)))
    p.consolidate(ex)
    r = jobs.new_job(p, "Refine3D", dict(particles=ex.id, poses=m.id, reference=m.id), dict(search_new=True))
    got, lines = _load_logged(p, r, monkeypatch)
    np.testing.assert_array_equal(got, np.sort(uid))
    assert any("50 particles of" in x for x in lines), lines


def test_r5f_subtract_of_one_copy_per_particle_at_make_when_queued(tmp_path):
    """A Subtract queued at the poses of a Select holding ONE copy of each particle (copies.npz, each uid once):
    accepted at make (the earlier code takes it); the Select holding both copies (BUG 1's case) is refused."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 4)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 60 * np.arange(50), np.random.default_rng(4))
    copy = np.tile([0, 1], len(uid))
    k3 = p.new_job("Class3D", dict(particles=ex.id, sym_expand="C2", n_classes=2), [ex], "classes")
    cls = np.where(np.repeat(np.arange(len(uid)) % 2, 2) == copy, 1, 0)
    p.table(k3, "particles").write(dict(uid=np.repeat(uid, 2), copy=copy, cls=cls, half=np.repeat(np.arange(200) % 2, 2),
                                        rot=np.zeros(400), tilt=np.zeros(400), psi=np.zeros(400),
                                        shift_x_a=np.zeros(400), shift_y_a=np.zeros(400)), np.repeat(mids, 100))
    p.set_status(k3, "finished", dict(particles=400, images=200, classes=2))
    sel = jobs.select_classes(p, k3, [2])
    sub = p.new_job("Subtract", dict(ex.params, particles=sel.id, poses=sel.id, sym_expand="C1"), [sel], "sub")
    p.set_status(sub, "queued")
    ok = jobs.check_job(p, "InitialModel", dict(class2d=sub.id))
    assert ok["ok"], ok.get("error")


# --- (cases of the sixth pass)
def _grow(p, ex, mid, n=50):
    rng = np.random.default_rng(2)
    p.add_particles(ex, mid, np.column_stack((100. + 36 * np.arange(n), np.full(n, 900.))),
                    rng.normal(size=(n, BOX, BOX)).astype(np.float32), APIX, columns=dict(score=np.ones(n)))
    p.consolidate(ex)


def _queued_refine3d_input(p, tmp_path):
    """Extract of 600, a Refine3D queued on it (it will hold 300) - the input of a queued InitialModel."""
    mc, mids = _movies(p, tmp_path, "m", 6)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    q = p.new_job("Refine3D", dict(particles=ex.id), [ex], "pending")
    p.set_status(q, "queued")
    return mids, ex, uid, np.repeat(mids, 100), q


def _model_on(p, q, **st):
    try:
        m = jobs.new_job(p, "InitialModel", dict(class2d=q.id), st)
    except ValueError as e:
        if "class2d takes" in str(e):
            pytest.skip("the earlier code: InitialModel takes no Refine3D")
        raise
    p.set_status(m, "queued")
    return m


# --- 1. models made by the earlier code that drew (input_uids.npy written by the earlier code) are limited too ---------------------------
def test_r6_1a_dev_made_capped_model_on_extract_hand_chosen(tmp_path, monkeypatch):
    """A model as the earlier code leaves it: start particles on its Extract, max_particles 200 reached (the earlier code wrote
    input_uids.npy because it drew), finished; nothing on disk says which version ran it. The Extract grows by 50, a
    Refine3D is made (made by the earlier code and re-run in place, or new) on the Extract chosen by hand at the model's poses with
    search_new: the earlier code 650 (every particle without a pose joins). The branch: 600 - indistinguishable from a model
    the branch ran (test_r5f_capped_model_on_its_extraction_keeps_its_input asserts 600 for those)."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 7)
    ex, uid, _ = _extract(p, mc, mids[:6], "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    m = jobs.new_job(p, "InitialModel", dict(class2d=ex.id), dict(max_particles=200))
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid))          # (the earlier code: written because it drew)
    _finish(p, m, uid[:200], np.repeat(mids[:6], 100)[:200], particles_input=600)
    _grow(p, ex, mids[-1])
    r = jobs.new_job(p, "Refine3D", dict(particles=ex.id, poses=m.id, reference=m.id), dict(search_new=True))
    got, _ = _rows(p, r, monkeypatch)
    assert len(got) == 650, f"the earlier code: 650; here {len(got)}"


def test_r6_1b_dev_made_capped_model_on_class2d_classes(tmp_path, monkeypatch):
    """the earlier code: InitialModel start particles on a whole Class2D with classes [1] chosen in its settings (class2d = the
    Class2D, images = the Extract), cap 100 reached of class 1's 300 (the earlier code wrote input_uids.npy = class 1). Refine3D on
    the Extract by hand at its poses with search_new: the earlier code 600 (both classes); the branch 300 (class 1 only)."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 6)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    movie = np.repeat(mids, 100)
    c = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2d")
    p.table(c, "particles").write(dict(uid=uid, cls=np.arange(len(uid)) % 2), movie)
    p.set_status(c, "finished", dict(particles=len(uid), classes=2))
    m = p.new_job("InitialModel", dict(class2d=c.id, classes=[1], start="particles", sym="C1", max_particles=100),
                  [c], "im")
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid[0::2]))
    _finish(p, m, uid[0::2][:100], movie[0::2][:100], particles_input=300)
    r = jobs.new_job(p, "Refine3D", dict(particles=ex.id, poses=m.id, reference=m.id), dict(search_new=True))
    got, _ = _rows(p, r, monkeypatch)
    assert len(got) == 600, f"the earlier code: 600; here {len(got)}"


# --- 2. a queued whole Class2D as a from-particles model's input: apply now turns search_new on ---------------------
def test_r6_2_queued_whole_class2d_capped_child_made_before(tmp_path, monkeypatch):
    """Class2D (no classes chosen) queued on an Extract of 600 -> InitialModel start particles, max_particles 200,
    queued -> Refine3D on the model made through the API (search_new not given) before either ran. the earlier code: apply
    leaves search_new off (drawn_from finds nothing yet) and the refinement refines the 200 drawn. The branch:
    _pending_model_input is True (the Class2D is not the images job) -> search_new on -> 600. The model was given the
    whole extraction (no class chosen), not a subset of it."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 6)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    movie = np.repeat(mids, 100)
    c = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2d")
    p.set_status(c, "queued")
    m = jobs.new_job(p, "InitialModel", dict(class2d=c.id), dict(start="particles", max_particles=200))
    p.set_status(m, "queued")
    r = jobs.new_job(p, "Refine3D", dict(particles=m.id))
    p.table(c, "particles").write(dict(uid=uid, cls=np.arange(len(uid)) % 2), movie)
    p.set_status(c, "finished", dict(particles=len(uid), classes=2))
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid))          # (written on both: it drew)
    _finish(p, m, uid[:200], movie[:200], particles_input=600)
    assert not p.job(r.id).params.get("search_new"), "the earlier code: search_new stays off"
    got, _ = _rows(p, p.job(r.id), monkeypatch)
    assert len(got) == 200, f"the earlier code: the 200 drawn; here {len(got)}"


# --- 3. the dashboard form sends search_new=False: the queued-chain binding never happens from the dashboard -----------
def test_r6_3_form_made_refinement_on_queued_chain(tmp_path, monkeypatch):
    """Refine3D Q queued (will hold 300 of 600) -> InitialModel max_particles 200 queued on it -> Refine3D R made from
    the dashboard form, which sends every setting (dash.js: settings[f.name] = val), so search_new=False is given and
    apply leaves it off; the form's note gives no __search_new for a model not run yet (resolve_text: drawn_uids None),
    so the box shows off. R then refines the 200 drawn particles; one made after the model ran refines all 300
    (test_r4_whole_queued_alignment_retains_its_draw covers search_new None / True only)."""
    from celeris import jobinputs_cards as cards
    p = Project(str(tmp_path / "p"))
    mids, ex, uid, movie, q = _queued_refine3d_input(p, tmp_path)
    m = _model_on(p, q, max_particles=200)
    note = cards.resolve_text(p, "Refine3D", dict(particles=m.id), {})
    assert note.get("__search_new"), note        # the form ticks the box (inputs.js: data-auto, shown checked)
    assert "once" in note["particles"] and m.name in note["particles"], note["particles"]
    # the poses input given apart (particles = the Extract, poses = the model): the same
    assert cards.resolve_text(p, "Refine3D", dict(particles=ex.id, poses=m.id), {}).get("__search_new")
    # a HeteroRefine with helical classes: not ticked (apply leaves it off: its make refuses search_new)
    assert not cards.resolve_text(p, "HeteroRefine", dict(particles=m.id), dict(helical_rise_a=4.75)) \
        .get("__search_new")
    r = jobs.new_job(p, "Refine3D", dict(particles=m.id), dict(search_new=bool(note.get("__search_new"))))
    _finish(p, q, uid[1::2], movie[1::2])
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid[1::2]))
    _finish(p, m, uid[1:401:2], movie[1:401:2], particles_input=300, input_record="all")
    late = jobs.new_job(p, "Refine3D", dict(particles=m.id))
    np.testing.assert_array_equal(_rows(p, late, monkeypatch)[0], np.sort(uid[1::2]))
    got = _rows(p, p.job(r.id), monkeypatch)[0]
    np.testing.assert_array_equal(got, np.sort(uid[1::2]))


# --- 4. "uncapped: search_new changes nothing" - not when the model left some of its input out ----------------------
def test_r6_4_uncapped_pending_model_dropped_some(tmp_path, monkeypatch):
    """Q queued (300 of 600) -> InitialModel without a cap, queued -> Refine3D R through the API (search_new set by
    apply: BUG 2's fix). The model records the 300 it was given but its table holds 290 (10 removed as duplicates by
    its own placed-centre rule, or gone with a remade micrograph). R (search_new on, scope 300) takes the 10 back as
    newcomers that search first; a Refine3D made after the model ran (search_new off) refines 290. Kept and documented
    (NIT 1: model_input_scope, Refine3DSettings.search_new, docs/job-inputs.md): the scope is the model's whole input."""
    p = Project(str(tmp_path / "p"))
    mids, ex, uid, movie, q = _queued_refine3d_input(p, tmp_path)
    m = _model_on(p, q, max_particles=0)
    r = jobs.new_job(p, "Refine3D", dict(particles=m.id))
    _finish(p, q, uid[1::2], movie[1::2])
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid[1::2]))
    _finish(p, m, uid[1::2][10:], movie[1::2][10:], particles_input=300, duplicates_removed=10, input_record="all")
    late = jobs.new_job(p, "Refine3D", dict(particles=m.id))
    a = _rows(p, late, monkeypatch)[0]
    b = _rows(p, p.job(r.id), monkeypatch)[0]
    assert (len(a), len(b)) == (290, 300), f"made after the model ran: {len(a)}; made before (search_new on): {len(b)}"


# --- 5. _uid_repeats: the chooser reads a big Subtract's uid column once per candidate ------------------------------
def test_r6_5_chooser_reads_subtract_rows_once(tmp_path, monkeypatch):
    """A finished Subtract (copy column, one copy per particle) and 4 Selects of it: the InitialModel class2d chooser
    (jobinputs_cards.candidates) runs _check_one_image per candidate, and each reads the Subtract's whole uid column
    (_uid_repeats): 5 reads per chooser call (1M rows: ~0.3 s each on this machine). An earlier version read only the table's
    columns; the Subtract's summary has images / particles."""
    from celeris import jobinputs_cards as cards
    from celeris.tables import ShardedTable
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 4)
    sub = p.new_job("Subtract", dict(particles=0, poses=0, sym_expand="C1"), [mc], "sub")
    n = 400
    uid = np.arange(1, n + 1, dtype=np.int64)
    z = np.zeros(n, np.float32)
    p.table(sub, "particles").write(dict(uid=uid, copy=np.arange(n) % 2, rot=z, tilt=z, psi=z, shift_x_a=z,
                                         shift_y_a=z, half=np.arange(n) % 2), np.repeat(mids, 100))
    p.set_status(sub, "finished", dict(particles=n, images=n))
    for k in range(4):
        s = p.new_job("Select", dict(source=sub.id), [sub], f"s{k}")
        p.table(s, "particles").write(dict(uid=uid[:200]), np.repeat(mids, 100)[:200])
        p.set_status(s, "finished", dict(particles=200))
    reads = []
    orig = ShardedTable.read

    def counting(self, *a, **k):
        if f"{sub.id:03d}" in str(getattr(self, "path", getattr(self, "root", ""))):
            reads.append(1)
        return orig(self, *a, **k)
    monkeypatch.setattr(ShardedTable, "read", counting)
    out = cards.candidates(p, "InitialModel", "class2d")
    assert len(out) == 5
    assert len(reads) <= 1, f"{len(reads)} reads of {sub.name}'s table for one chooser call"


# --- 6. symmetry copies: SymExpand formats (sanity, should pass) ----------------------------------------------------
def test_r6_6_symexpand_and_subtract_at_its_poses(tmp_path):
    """A finished SymExpand C2 (rows (uid, copy), two per uid): taken as InitialModel input (copies of poses of one
    image). A Subtract queued at its poses (subtracted per copy): refused at make (_rows_are_copies -> _uid_repeats on
    the SymExpand's rows). the earlier code takes both."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 4)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 60 * np.arange(50), np.random.default_rng(4))
    se = p.new_job("SymExpand", dict(particles=ex.id, poses=ex.id, sym="C2"), [ex], "se")
    n = 2 * len(uid)
    z = np.zeros(n, np.float32)
    p.table(se, "particles").write(dict(uid=np.repeat(uid, 2), copy=np.tile([0, 1], len(uid)), rot=z, tilt=z, psi=z,
                                        shift_x_a=z, shift_y_a=z, half=np.repeat(np.arange(len(uid)) % 2, 2)),
                                   np.repeat(mids, 100))
    p.set_status(se, "finished", dict(particles=len(uid), copies=2))
    assert jobs.check_job(p, "InitialModel", dict(class2d=se.id))["ok"]
    sub = p.new_job("Subtract", dict(ex.params, particles=se.id, poses=se.id, sym_expand="C1"), [se], "sub")
    p.set_status(sub, "queued")
    out = jobs.check_job(p, "InitialModel", dict(class2d=sub.id))
    if not hasattr(__import__("celeris.jobinputs_core", fromlist=["x"]), "_uid_repeats"):
        pytest.skip("the earlier code: no copies refusal")
    assert not out["ok"] and COPIES in out["error"]


# --- what stays bound, the reverted Subtract's words, the record key ---------------------------------
def test_r6_2b_queued_class2d_classes_chosen_stays_bound(tmp_path):
    """REGRESSION 2's fix covers a whole Class2D only: the same queued Class2D with classes [1] chosen in the queued
    model's settings is a subset of the Extract, so a Refine3D made before they ran is bound (search_new on), as a
    queued Refine3D is (test_r6_3)."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 6)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    c = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2d")
    p.set_status(c, "queued")
    whole = jobs.new_job(p, "InitialModel", dict(class2d=c.id), dict(start="particles", max_particles=200))
    p.set_status(whole, "queued")
    some = p.new_job("InitialModel", dict(class2d=c.id, classes=[1], start="particles", sym="C1", max_particles=200),
                     [c], "im")
    p.set_status(some, "queued")
    assert not jobs.new_job(p, "Refine3D", dict(particles=whole.id)).params.get("search_new")
    assert jobs.new_job(p, "Refine3D", dict(particles=some.id)).params.get("search_new")


def test_r6_7_reverted_subtract_named(tmp_path):
    """NIT 3: a reverted Subtract keeping every copy (rows > particles in its summary) is refused in a revert's words,
    not a subtraction's."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 2)
    sub = p.new_job("Subtract", dict(particles=0, poses=0, revert=True, copies="all"), [mc], "rev")
    n = 200
    uid = np.repeat(np.arange(1, n // 2 + 1, dtype=np.int64), 2)
    z = np.zeros(n, np.float32)
    p.table(sub, "particles").write(dict(uid=uid, copy=np.tile([0, 1], n // 2), rot=z, tilt=z, psi=z, shift_x_a=z,
                                         shift_y_a=z, half=np.zeros(n, int)), np.repeat(mids, 100))
    p.set_status(sub, "finished", dict(reverted=True, particles=n // 2, images=n // 2, rows=n))
    out = jobs.check_job(p, "InitialModel", dict(class2d=sub.id))
    assert not out["ok"] and COPIES in out["error"] and "reverted" in out["error"], out


def test_r6_8_uid_repeats_without_summary_reads_once(tmp_path, monkeypatch):
    """A job whose summary does not say (a Select keeping copies, copies.npz; a Subtract of an old summary) is read
    once per state of its file: asked again, no read; rewritten, read again."""
    from celeris import jobinputs_core as core
    from celeris.tables import ShardedTable
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 2)
    sub = p.new_job("Subtract", dict(particles=0, poses=0, sym_expand="C2"), [mc], "sub")
    n = 200
    z = np.zeros(n, np.float32)
    cols = dict(rot=z, tilt=z, psi=z, shift_x_a=z, shift_y_a=z, half=np.zeros(n, int), copy=np.arange(n) % 2)
    p.table(sub, "particles").write(dict(cols, uid=np.arange(1, n + 1, dtype=np.int64)), np.repeat(mids, 100))
    p.set_status(sub, "finished", dict(copies=2))                     # (no particles / images: read the rows)
    reads = []
    orig = ShardedTable.read
    monkeypatch.setattr(ShardedTable, "read", lambda self, *a, **k: (reads.append(1), orig(self, *a, **k))[1])
    sub = p.job(sub.id)
    assert not core._uid_repeats(p, sub) and not core._uid_repeats(p, sub)
    assert len(reads) == 1
    p.table(sub, "particles").write(dict(cols, uid=np.repeat(np.arange(1, n // 2 + 1, dtype=np.int64), 2)),
                                    np.repeat(mids, 100))
    assert core._uid_repeats(p, sub) and len(reads) == 2


# --- (cases of the seventh pass)
def _whole_class2d_model(p, tmp_path, max_particles):
    """Extract of 600 on 6 of 7 movies, a finished Class2D of all of it (no class chosen), an InitialModel start
    particles on that Class2D as the branch leaves it (input_uids.npy = its whole input, input_record "all")."""
    mc, mids = _movies(p, tmp_path, "m", 7)
    ex, uid, _ = _extract(p, mc, mids[:6], "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    movie = np.repeat(mids[:6], 100)
    c = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2d")
    p.table(c, "particles").write(dict(uid=uid, cls=np.arange(len(uid)) % 2), movie)
    p.set_status(c, "finished", dict(particles=len(uid), classes=2))
    m = jobs.new_job(p, "InitialModel", dict(class2d=c.id), dict(start="particles", max_particles=max_particles))
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid))
    n = max_particles or len(uid)
    _finish(p, m, uid[:n], movie[:n], particles_input=len(uid), input_record="all")
    return mids, ex, uid, c, m


# --- 1. REGRESSION: an uncapped model on a whole Class2D limits search_new, as one on the Extract itself does not -----
def test_r7_1_uncapped_model_on_whole_class2d_made_after(tmp_path, monkeypatch):
    """InitialModel start particles, no cap, on a finished Class2D of a whole Extract (no class chosen) - a path the earlier code
    has. The Extract grows by 50; a Refine3D is made after the model ran, on the Extract at the model's poses with
    search_new: the earlier code 650 (every particle without a pose joins). The branch: model_input_scope limits it to the
    model's input, 600 - though a later change treats a whole Class2D as the images job itself in _pending_model_input, and
    an uncapped model on the Extract itself is not limited (test_r5_uncapped_particles_model_growing_extraction: 650)."""
    p = Project(str(tmp_path / "p"))
    mids, ex, uid, c, m = _whole_class2d_model(p, tmp_path, 0)
    _grow(p, ex, mids[-1])
    r = jobs.new_job(p, "Refine3D", dict(particles=ex.id, poses=m.id, reference=m.id), dict(search_new=True))
    got, _ = _rows(p, r, monkeypatch)
    assert len(got) == 650, f"the earlier code: 650 (as for an uncapped model on the Extract itself); here {len(got)}"


def test_r7_1b_uncapped_model_on_extract_itself_reference(tmp_path, monkeypatch):
    """Reference for 1 (passes on both): the same uncapped model made on the Extract itself -> 650."""
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 7)
    ex, uid, _ = _extract(p, mc, mids[:6], "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    m = jobs.new_job(p, "InitialModel", dict(class2d=ex.id), dict(start="particles", max_particles=0))
    np.save(m.out(jobs_initial.INPUT_UIDS), np.unique(uid))
    _finish(p, m, uid, np.repeat(mids[:6], 100), particles_input=600, input_record="all")
    _grow(p, ex, mids[-1])
    r = jobs.new_job(p, "Refine3D", dict(particles=ex.id, poses=m.id, reference=m.id), dict(search_new=True))
    assert len(_rows(p, r, monkeypatch)[0]) == 650


def test_r7_1c_capped_model_on_whole_class2d_still_limited(tmp_path, monkeypatch):
    """A capped model (300 of 600) on the same whole Class2D still limits search_new to its input
    through ab_drew -> 600, as a capped model on the Extract itself does (r5f)."""
    p = Project(str(tmp_path / "p"))
    mids, ex, uid, c, m = _whole_class2d_model(p, tmp_path, 300)
    _grow(p, ex, mids[-1])
    r = jobs.new_job(p, "Refine3D", dict(particles=ex.id, poses=m.id, reference=m.id), dict(search_new=True))
    assert len(_rows(p, r, monkeypatch)[0]) == 600


# --- checks that pass (kept as guards) ------------------------------------------------------------------------------
def test_r7_2_whole_class2d_pending_form_not_ticked(tmp_path):
    """The round-6 exception holds on the form too: resolve_text does not tick search_new for a pending model on a
    queued whole Class2D, and does for chosen classes - apply and the form agree."""
    from celeris import jobinputs_cards as cards
    if not hasattr(__import__("celeris.jobinputs_apply", fromlist=["x"]), "_pending_model_input"):
        pytest.skip("the earlier code: no queued-chain binding")
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 6)
    ex, uid, _ = _extract(p, mc, mids, "ex", 100. + 36 * np.arange(100), np.random.default_rng(1))
    c = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2d")
    p.set_status(c, "queued")
    whole = jobs.new_job(p, "InitialModel", dict(class2d=c.id), dict(start="particles", max_particles=200))
    p.set_status(whole, "queued")
    some = p.new_job("InitialModel", dict(class2d=c.id, classes=[1], start="particles", sym="C1", max_particles=200),
                     [c], "im")
    p.set_status(some, "queued")
    assert not cards.resolve_text(p, "Refine3D", dict(particles=whole.id), {}).get("__search_new")
    assert cards.resolve_text(p, "Refine3D", dict(particles=some.id), {}).get("__search_new")
    # a Select of the Extract as particles, the pending model as poses: not the images job -> neither apply nor form
    s = p.new_job("Select", dict(source=ex.id), [ex], "sel")
    p.table(s, "particles").write(dict(uid=uid[:300]), np.repeat(mids, 100)[:300])
    p.set_status(s, "finished", dict(particles=300))
    assert not cards.resolve_text(p, "Refine3D", dict(particles=s.id, poses=some.id), {}).get("__search_new")
    assert not jobs.new_job(p, "Refine3D", dict(particles=s.id, poses=some.id)).params.get("search_new")


def _subtract(p, mc, mids, n_uid, ncopy, params=None, **summary):
    sub = p.new_job("Subtract", dict(particles=0, poses=0, sym_expand="C2" if ncopy > 1 else "C1", **(params or {})),
                    [mc], "sub")
    n = n_uid * ncopy
    z = np.zeros(n, np.float32)
    p.table(sub, "particles").write(dict(uid=np.repeat(np.arange(1, n_uid + 1, dtype=np.int64), ncopy),
                                         copy=np.tile(np.arange(ncopy), n_uid), rot=z, tilt=z, psi=z, shift_x_a=z,
                                         shift_y_a=z, half=np.zeros(n, int)),
                                    np.repeat(mids, n // len(mids)))
    p.set_status(sub, "finished", summary)
    return sub


@pytest.mark.parametrize("case,refused", [
    ("symexpand_subtract", True),        # images (rows) 2 x particles
    ("one_copy_subtract", False),        # images == particles (one class of an expanded classification)
    ("reverted_best", False),            # revert, copies best: rows == particles
    ("reverted_all", True),              # revert, copies all: rows 2 x particles
    ("old_summary_copies", True),        # no counts in the summary: the table's rows decide
    ("old_summary_one_copy", False),
])
def test_r7_3_subtract_summary_rule(tmp_path, case, refused):
    """_uid_repeats by a finished Subtract's summary agrees with its rows in every summary shape subtract.py writes
    (and an old summary without counts falls back to the rows)."""
    if not hasattr(__import__("celeris.jobinputs_core", fromlist=["x"]), "_uid_repeats"):
        pytest.skip("the earlier code: no copies refusal")
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 2)
    sub = {
        "symexpand_subtract": lambda: _subtract(p, mc, mids, 100, 2, particles=100, images=200, copies=2),
        "one_copy_subtract": lambda: _subtract(p, mc, mids, 200, 1, particles=200, images=200, copies=1),
        "reverted_best": lambda: _subtract(p, mc, mids, 200, 1, reverted=True, particles=200, images=200, rows=200,
                                           params=dict(revert=True, copies="best")),
        "reverted_all": lambda: _subtract(p, mc, mids, 100, 2, reverted=True, particles=100, images=100, rows=200,
                                          params=dict(revert=True, copies="all")),
        "old_summary_copies": lambda: _subtract(p, mc, mids, 100, 2, copies=2),
        "old_summary_one_copy": lambda: _subtract(p, mc, mids, 200, 1),
    }[case]()
    out = jobs.check_job(p, "InitialModel", dict(class2d=sub.id))
    assert (not out["ok"]) == refused, out
    if refused:
        assert COPIES in out["error"]


def test_r7_4_select_copies_cache_after_rewrite(tmp_path):
    """The (path, inode, mtime, size) cache: a Select's copies.npz replaced by one of the SAME size and other content
    (a new file, as a re-run writes) is read again; only an in-place rewrite that also keeps the mtime could be stale."""
    from celeris import jobinputs_core as core
    if not hasattr(core, "_REPEATS"):
        pytest.skip("the earlier code: no cache")
    p = Project(str(tmp_path / "p"))
    mc, mids = _movies(p, tmp_path, "m", 2)
    s = p.new_job("Select", dict(source=mc.id), [mc], "sel")
    p.table(s, "particles").write(dict(uid=np.arange(1, 101, dtype=np.int64)), np.repeat(mids, 50))
    p.set_status(s, "finished", dict(particles=100))
    f = s.out("copies.npz")
    np.savez(f, uid=np.arange(1, 101, dtype=np.int64), copy=np.zeros(100, np.int16))        # one copy each
    s = p.job(s.id)
    assert not core._uid_repeats(p, s)
    tmp = f + ".new.npz"
    np.savez(tmp, uid=np.repeat(np.arange(1, 51, dtype=np.int64), 2), copy=np.tile([0, 1], 50).astype(np.int16))
    os.replace(tmp, f)                                                                         # same size, new inode
    assert core._uid_repeats(p, s)


# --- an InitialModel made on any particle job: its settings changed in place (queued, or stopped and cleared) and its
# rerun (a copy with the same input) work for every input form - a Class2D with classes, a Select of its classes, a
# refinement, a ParticleSets job, an extraction, and a record that names no input (scheduler._initial_model_classes
# read params["class2d"] and raised KeyError for that one)
@pytest.mark.parametrize("via", ["class2d", "select", "refine3d", "particlesets", "extract", "bare"])
def test_initial_model_settings_edit_and_rerun_on_any_input(tmp_path, monkeypatch, via):
    from celeris import scheduler
    from celeris.particlesets import run_particlesets
    from test_particle_sets import _poses
    P = _build(tmp_path)
    prj, ex, c2, sel = P["prj"], P["ex"], P["c2"], P["sel"]
    monkeypatch.setattr(Project, "clear_run", lambda self, *a, **k: "")
    classes = ()
    if via == "class2d":
        ref, classes = c2.id, (1, 2)
    elif via == "select":
        ref = sel.id
    elif via == "refine3d":
        ref = _poses(prj, ex, P["uid"], P["movie"], "Refine3D", "r3d", P["rng"]).id
    elif via == "particlesets":
        ps = jobs.new_job(prj, "ParticleSets", {"particles": [ex.id]})
        run_particlesets(prj, ps, log=lambda *a: None)
        ref = ps.id
    else:
        ref = ex.id
    if via == "bare":                       # (an older record: neither class2d nor select stored)
        im = prj.new_job("InitialModel", dict(start="particles", max_particles=30), [ex], "bare")
    else:
        im = jobs.new_job(prj, "InitialModel", {"class2d": ref},
                          dict(start="particles", max_particles=30, classes=classes))
    prj.set_status(im, "queued")
    assert int(prj.job(im.id).params.get("select") or prj.job(im.id).params.get("class2d") or ex.id) \
        in {ref, c2.id, ex.id}
    out = scheduler.change_settings(prj, im.id, dict(max_particles=20))
    assert int(out.params["max_particles"]) == 20
    if via in ("refine3d", "particlesets", "extract"):      # (no classes in these: a class number is refused, unhurt)
        with pytest.raises(ValueError, match="has no classes"):
            scheduler.change_settings(prj, im.id, dict(classes="2"))
        assert int(prj.job(im.id).params["max_particles"]) == 20
    if via == "class2d":                                   # (classes as numbers, in range)
        assert tuple(scheduler.change_settings(prj, im.id, dict(classes="2.0, 3")).params["classes"]) == (2, 3)
        with pytest.raises(ValueError):
            scheduler.change_settings(prj, im.id, dict(classes="9"))
    prj.set_status(prj.job(im.id), "failed", dict(error="stopped"))     # (stopped: edited, its run cleared, queued)
    out = scheduler.change_settings(prj, im.id, dict(max_particles=25))
    assert int(out.params["max_particles"]) == 25
    if via == "bare":
        return                                             # (a record without its input is not copied)
    prj.set_status(prj.job(im.id), "finished", dict(particles=25))
    copy, _ = jobs.rerun(prj, im.id, log=lambda *a: None)
    assert copy.id != im.id
    for k in ("class2d", "select", "max_particles", "start"):
        assert copy.params.get(k) == prj.job(im.id).params.get(k), k
