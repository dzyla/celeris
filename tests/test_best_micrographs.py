# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Best micrographs (bestmics.py), the micrograph-feature report (micfeatures.py) and the purge into a quarantine
(storage.py) on a simulated project: 120 micrographs of one white object whose "quality" q sets how many particles
each gave (0 - 60), how noisy they are, its CTF fit resolution and its ice. Known: the ranking, the set, the subset's
poses, that best-first micrographs reconstruct finer than random ones with as many particles, that the CTF fit and the
ice predict the yield and a shuffled yield is predicted by nothing, and every purge rule (dry run first, the count
typed, quarantine + manifest, restore, empty, refusals). CPU: CELERIS_DEVICE=cpu, ~1 min.

    pytest -q tests/test_best_micrographs.py
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from celeris import abinitio as ab
from celeris import bestmics as bm
from celeris import gpu
from celeris import micfeatures as mf
from celeris import storage as sg
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

BOX, APIX, M = 48, 2.0, 120
Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log


def _object(b, radius, seed=3):
    g = torch.Generator().manual_seed(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    return torch.randn(b, b, b, generator=g) * (torch.sqrt(x * x + y * y + z * z) < radius).float()


def _simulate(tmp):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    rng = np.random.default_rng(7)
    q = rng.random(M)
    count = np.floor(60 * q ** 2).astype(int)                       # ~13 % under 1, the best ~60
    n = int(count.sum())
    mic = np.repeat(np.arange(M), count)
    dev = gpu.default()
    g = torch.Generator().manual_seed(5)
    truth = _object(BOX, 16)
    V = ab.Volume(BOX, dev)
    V.set_real(truth.to(dev))
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = torch.zeros(n, 2)
    dfc = 12000.0 + 8000.0 * rng.random(M)
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.as_tensor(dfc[mic], dtype=torch.float32)
    ctf_p[:, 5] = 1
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    env = torch.exp(-60.0 * (fy[:, None] ** 2 + fx[None, :] ** 2) / box_a ** 2 / 4)
    op = Optics(300.0, 2.7, 0.1)
    xs = []
    for i in range(0, n, 256):
        c = ctf_2d(ctf_p[i:i + 256].to(dev), op, fy, fx, box_a)
        xs.append(torch.fft.irfft2(V.project(A[i:i + 256].to(dev)) * c * env, s=(BOX, BOX), norm="forward").cpu())
    x = torch.cat(xs)
    x = x / float(x.std())
    noise = torch.as_tensor(14.0 / (0.25 + q[mic]), dtype=torch.float32)  # worse micrographs: noisier particles too
    x = (x + noise[:, None, None] * torch.randn(x.shape, generator=g)).numpy()
    prj = Project(str(tmp / "prj"))
    raw = tmp / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    movies = []
    for i in range(M):
        f = raw / f"FoilHole_{1000 + i}_Data_{i % 4}_1_20260101.tif"
        f.write_bytes(np.random.default_rng(i).bytes(2048))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none"))
    mids = np.asarray(prj.movies()["id"], np.int64)
    fit_res = 3.5 + 6.0 * (1 - q) + rng.normal(0, 0.3, M)
    exposure = 30.0 + 20.0 * q + rng.normal(0, 1.0, M)             # more electrons through: thinner ice
    for i, mid in enumerate(mids):
        p = mc.per_movie("Micrographs", prj.movie(int(mid)), ".mrc")
        with open(p, "wb") as fh:
            fh.write(b"\0" * 4096)
        prj.add_micrograph(mc, int(mid), p, APIX, (2000, 2000), pp.CTFFit(dfc[i], dfc[i], 0.0, float(fit_res[i]), 0.1, {}),
                           meta=dict(exposure_e_a2=float(exposure[i]), motion_path_a=float(rng.uniform(5, 30))))
    prj.set_status(mc, "finished", {})
    pk = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=60.0), [mc], "sim")
    for i, mid in enumerate(mids):
        k = int(count[i]) + 8
        prj.add_picks(pk, int(mid), dict(xy_a=np.stack([100.0 + 70 * np.arange(k), np.full(k, 200.0)], 1),
                                         score=np.linspace(1, 0, k)), np.ones(k, bool), 0.0)
    prj.set_status(pk, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, picks=pk.id, box=BOX, out_apix=APIX, box_a_used=box_a,
                                     particle_a=60.0, dark=True), [pk], "sim")
    uid = np.zeros(n, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic == i)
        if not len(sel):
            continue
        xy = np.stack([100.0 + 70 * np.arange(len(sel)), np.full(len(sel), 200.0)], 1)
        uid[sel] = prj.add_particles(ex, int(mid), xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=n, box=BOX))
    half = (np.arange(n) % 2).astype(np.uint8)
    tj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    fit = (q[mic] + rng.normal(0, 0.05, n)).astype(np.float32)
    prj.table(tj, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half, fit=fit, used=np.ones(n, bool)),
                                     mids[mic].astype(np.uint32))
    ab._save_mrc(tj.out("map_nomask.mrc"), truth, APIX)
    prj.set_status(tj, "finished", dict(resolution_a=6.0, sym="C1",
                                        sharpened=dict(b_factor=-60.0, guinier_fit=dict(b_lower=-50.0, b_upper=-70.0))))
    return dict(prj=prj, mc=mc, pk=pk, ex=ex, truth=tj, q=q, count=count, mids=mids, uid=uid, mic=mic, raw=raw, tmp=tmp)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _simulate(tmp_path_factory.mktemp("best"))


def _make(sim, **kw):
    from celeris import jobs
    s = bm.BestMicrographsSettings(**dict(dict(mask="none", max_res_a=4.0, n_counts=3, random_draws=2), **kw))
    spec = jobs.registry()["BestMicrographs"]
    j = spec.make(sim["prj"], sim["truth"].id, None, None, None, s)
    spec.run(sim["prj"], j, log=Q)
    return sim["prj"].job(j.id)


@pytest.fixture(scope="module")
def ranked(sim):
    return _make(sim, n_best=30, measure=False)


def test_ranking_and_the_set(sim, ranked):
    prj, s = sim["prj"], sim["prj"].summary_of(ranked)
    cnt = sim["count"]
    assert s["good_particles"] == int(cnt.sum()) and s["micrographs"] == M
    assert s["micrographs_without_good"] == int((cnt == 0).sum())
    order = np.argsort(-cnt, kind="stable")
    cum = np.cumsum(cnt[order]) / cnt.sum()
    assert s["mics_80"] == int(np.searchsorted(cum, 0.8 - 1e-12) + 1)
    ids = bm._set_data(ranked)["movie_ids"]
    assert len(ids) == 30 == s["set_micrographs"]
    assert sorted(cnt[np.isin(sim["mids"], ids)])[0] >= sorted(cnt)[-30]       # the 30 largest counts (ties aside)
    assert s["set_particles"] == int(cnt[np.isin(sim["mids"], ids)].sum())
    inside, out = int(ids[0]), int(sim["mids"][np.argmin(cnt)])
    from celeris import curate
    assert curate.accepted(prj, ranked, inside) and not curate.accepted(prj, ranked, out)
    # the CSV ranking and the per-micrograph counts
    df = pd.read_csv(ranked.find("bestmics.csv"))
    assert list(df["rank"][:3]) == [1, 2, 3] and df["good"].is_monotonic_decreasing
    assert int(df["in_set"].sum()) == 30
    assert (df.set_index("movie_id").loc[sim["mids"], "picks"].to_numpy() == cnt + 8).all()
    assert os.path.exists(prj.abs(s["files"]["relion"]))
    # the purge's dry run is in the summary and nothing moved
    assert s["purge"]["micrographs"] == int((cnt < 2).sum()) and s["purge"]["files"] > 0
    assert not sg.purged_movies(prj)
    # predicted without a measurement: the map's B anchored at the refinement
    assert s["prediction"] and s["prediction"]["b_a2"] == pytest.approx(60.0)


def test_the_set_feeds_the_pickers(sim, ranked):
    from celeris import jobs
    from celeris.jobinputs import apply
    reg = jobs.registry()
    for t in ("Pick", "ManualPick", "DeepPick", "TemplateMatch"):
        if t not in reg:
            continue
        ins, st = apply(sim["prj"], reg[t], {"micrographs": ranked.id}, {}, reg)
        assert ins["micrographs"] == sim["mc"].id and st["curate"] == ranked.id, t


def test_set_choice_in_place_then_a_copy(sim, ranked):
    prj = sim["prj"]
    j = bm.set_choice(prj, ranked, 50, log=Q)
    assert j.id == ranked.id and len(bm._set_data(j)["movie_ids"]) == 50
    # a started job uses it: the next choice is a new job, the old set unchanged
    pick = prj.new_job("Pick", dict(micrographs=sim["mc"].id, curate=ranked.id), [ranked], "user")
    prj.set_status(pick, "running")
    try:
        j2 = bm.set_choice(prj, ranked, 10, log=Q)
        assert j2.id != ranked.id and len(bm._set_data(j2)["movie_ids"]) == 10
        assert len(bm._set_data(prj.job(ranked.id))["movie_ids"]) == 50
        assert j2.params["micrographs"] == sim["mc"].id
    finally:
        prj.set_status(pick, "finished", {})
        prj.delete_job(pick, force=True)
    bm.set_choice(prj, ranked, 30, log=Q)


def test_subset_keeps_the_poses(sim, ranked):
    from celeris.jobinputs import holds, poses_of
    prj = sim["prj"]
    sel = bm.subset(prj, ranked)
    ids = bm._set_data(prj.job(ranked.id))["movie_ids"]
    want = sim["uid"][np.isin(sim["mids"][sim["mic"]], ids)]
    assert sorted(prj.selected_uids(sel)) == sorted(want)
    assert "poses" in holds(prj, sel) and poses_of(prj, sel).id == sim["truth"].id
    assert len(prj.selected_uids(sel, rejected=True)) == len(sim["uid"]) - len(want)


def test_measured_best_first_beats_random(sim):
    j = _make(sim, n_best=40, measure=True, n_counts=3, random_draws=2)
    s = sim["prj"].summary_of(j)
    rows = [r for r in s["measured"]["rows"] if r["best_a"]]
    assert rows, s["measured"]
    for r in rows:
        assert r["best_a"] <= np.mean(r["random_a"]) + 0.05, rows
    assert s["measured"]["best_vs_random_a"] > 0
    assert s["full_set_resolution_a"] > 2 * APIX * 0.99
    assert s["prediction"]["m"] > 0 and "note_fixed_poses" in s
    assert s.get("set_measured_a"), s


def test_features_predict_the_yield_and_shuffled_says_nothing(sim, ranked):
    df, _, d = bm.table_of(ranked)
    rep = d["features"]
    top = {r["key"]: r for r in rep["features"]}
    assert rep["verdict"] in ("moderate", "strong"), rep["says"]
    assert top["ctf_fit_a"]["r2_cv"] > 0.3 and top["ctf_fit_a"]["rho"] < -0.5
    assert top["ice_a"]["rho"] < -0.5
    assert "80 % of the good particles" in rep["where"]
    sug = d["suggestion"]
    assert "ctf_fit_a" in sug["limits"] and sug["kept_good"] >= 0.85 * sug["of_good"]
    assert any(g["col"] == "ctf_fit_res" for g in sug["gate"]) and "ctf_fit_a" in sug["curate"]
    # EPU names: grid holes / shots found in the movie names
    assert "hole" in df and "shot" in df
    sh = df.copy()
    sh["good"] = np.random.default_rng(3).permutation(sh["good"].to_numpy())
    r0 = mf.report(sh, "good", 0)
    assert r0["verdict"] == "none" and "Nothing here predicts" in r0["says"]
    assert not mf.suggest(sh, r0)["limits"]


def test_curate_from_the_features(sim, ranked):
    from celeris import curate
    out = bm.curate_from_features(sim["prj"], ranked, mode="auto")
    cj = sim["prj"].job(out["id"])
    s = curate.CurateSettings(**{k: v for k, v in cj.params.items() if k in curate.CurateSettings.__dataclass_fields__})
    # the suggested CTF-fit limit over the default ones (Curate v3: no near-focus limit, a flag)
    assert s.max_ctf_fit_a == pytest.approx(out["limits"]["ctf_fit_a"][1])
    assert s.min_defocus_a == curate.CurateSettings().min_defocus_a == 0.0
    with pytest.raises(ValueError, match="Live session"):
        bm.live_gate(sim["prj"], ranked)


def _held(prj, tag):
    return [r for r in sg.purged_rows(prj, tag) if r["kind"] != "none"]


def _quiet(prj):
    """Jobs an earlier test left queued (a Curate of the micrographs) would read these files: a purge keeps every file
    a running or queued job reads, so the purge tests run on a project with none."""
    t = prj.jobs()
    for i, st in zip(t["id"], t["status"]):
        if st in ("queued", "waiting", "running"):
            prj.set_status(prj.job(int(i)), "cancelled", {})


def test_purge_dry_run_confirm_quarantine_restore(sim, ranked):
    prj = sim["prj"]
    _quiet(prj)
    plan = bm.purge_plan(prj, ranked)
    low = sim["mids"][sim["count"] < 2]
    assert plan["micrographs"] == len(low) and plan["by_kind"]["micrograph"]["files"] == len(low)
    assert plan["raw_movies"] == len(low) and "movie" not in plan["kinds"]       # raw only reported
    with pytest.raises(ValueError, match="to confirm"):
        bm.purge(prj, ranked, confirm=len(low) + 1, log=Q)
    with pytest.raises(ValueError, match="to confirm"):
        bm.purge(prj, ranked, confirm="", log=Q)
    assert not sg.purged_movies(prj)
    files = sg.micrograph_files(prj, low)
    out = bm.purge(prj, ranked, confirm=len(low), log=Q)
    assert out["moved"] == plan["files"] and out["micrographs"] == len(low)
    for f in files:
        assert not os.path.exists(f["path"]), f
    raw = [str(sim["raw"] / p) for p in os.listdir(sim["raw"])]
    assert len(raw) == M                                              # raw movies untouched
    assert set(sg.purged_movies(prj)) == {int(m) for m in low}
    man = json.load(open(os.path.join(prj.root, sg.QUARANTINE, out["tag"], "manifest.json"), encoding="utf-8"))
    assert len([r for r in man["files"] if r["kind"] != "none"]) == out["moved"]
    assert all(r["bytes"] > 0 and r["held"] for r in man["files"] if r["kind"] != "none")
    # the catalog says purged (not missing): the micrograph panel, new chains and readers of the stacks know
    from celeris.micview import mic_state
    st = mic_state(prj.root, sim["mc"].id, prj.movie(int(low[0]))["stem"])
    assert st.get("purged") and not st.get("ok")
    if any(f["kind"] == "stack" for f in files):
        from celeris.export import job_source
        with pytest.raises(ValueError, match="purged"):
            job_source(sim["ex"].path)
        keep = sim["uid"][~np.isin(sim["mids"][sim["mic"]], low)]
        assert len(job_source(sim["ex"].path, uids=keep).parts) == len(keep)   # (a subset without them loads)
    # a second purge of the same micrographs finds nothing new
    assert bm.purge_plan(prj, ranked)["micrographs"] == 0 and bm.purge_plan(prj, ranked)["already"] == len(low)
    # restore: every file back, nothing purged
    sg.restore(prj, out["tag"], log=Q)
    for f in files:
        assert os.path.exists(f["path"]), f
    assert not sg.purged_movies(prj)
    assert sg.quarantines(prj)[0]["state"] == "restored"


def test_empty_quarantine_and_refusals(sim, ranked):
    prj = sim["prj"]
    _quiet(prj)
    m = [int(sim["mids"][np.argmin(sim["count"])])]
    # a file that is a link, and one outside the project: never moved
    p = sg.micrograph_files(prj, m, ("micrograph",))[0]["path"]
    keep = p + ".orig"
    os.rename(p, keep)
    os.symlink(keep, p)
    try:
        assert sg.plan_purge(prj, m, ("micrograph",))["refused_why"] == {"a link: not followed": 1}
    finally:
        os.remove(p)
        os.rename(keep, p)
    # raw movies only when asked, and then only files you own in a folder you own
    plan = sg.plan_purge(prj, m, raw=True)
    assert "movie" in plan["kinds"] and plan["by_kind"]["movie"]["files"] == 1
    # a cluster node never purges
    prj.remote = True
    try:
        with pytest.raises(PermissionError):
            sg.quarantine(prj, m, "nope", confirm=1)
    finally:
        prj.remote = False
    out = sg.quarantine(prj, m, "test_empty", confirm=1, log=Q)
    held = _held(prj, "test_empty")
    assert held and all(os.path.exists(r["held"]) for r in held)
    with pytest.raises(ValueError, match="exists already"):
        sg.quarantine(prj, m, "test_empty", confirm=1)
    with pytest.raises(ValueError, match="to confirm"):
        sg.empty_quarantine(prj, "test_empty", confirm=0)
    sg.empty_quarantine(prj, "test_empty", confirm=len(held), log=Q)
    assert not any(os.path.exists(r["held"]) for r in held)
    assert sg.purged_movies(prj) == {m[0]: "test_empty"}            # deleted: still purged, for good
    assert out["moved"] == len(held)
    # Purged/ counts in the storage card as trash, never as a job's data
    assert os.path.isdir(os.path.join(prj.root, sg.QUARANTINE))


def test_api_page_and_purge_need_the_typed_count(sim, ranked):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from celeris.bestmics_api import router
    app = FastAPI()
    app.include_router(router(lambda: sim["prj"]))
    c = TestClient(app)
    r = c.get("/api/project/bestmics", params=dict(job=ranked.id))
    assert r.status_code == 200
    d = r.json()
    assert len(d["columns"]["movie_id"]) == M and sum(d["in_set"]) == 30 and len(d["order"]) == M
    r = c.post("/api/project/bestmics/purge", json=dict(job=ranked.id))
    assert r.status_code == 400 and "confirm" in r.json()["detail"]
    r = c.get("/api/project/bestmics/plan", params=dict(job=ranked.id, below=1))
    p = r.json()
    assert r.status_code == 200 and p["micrographs"] + p["already"] == int((sim["count"] < 1).sum())
    assert p["already"] == 1                         # (the one emptied above: purged for good)


def test_files_read_by_running_jobs_and_imported_files_stay(sim, ranked):
    """A running job reading a finished Extract keeps that Extract's stacks (and the micrographs it was cut from) out
    of a purge - only the owning job's status was checked; an imported job's files are never moved (another
    program's, as Project.purge refuses them)."""
    prj = sim["prj"]
    m = [int(x) for x in sim["mids"][sim["count"] >= 2][:2]]
    reader = prj.new_job("Class2D", dict(particles=sim["ex"].id), [sim["ex"]], "reader")
    prj.set_status(reader, "running", {})
    try:
        plan = sg.plan_purge(prj, m, ("micrograph", "stack"))
        assert plan["files"] == 0 and plan["refused"] > 0
        assert set(plan["refused_why"]) == {"its job, or a job reading it, is running or queued"}, plan["refused_why"]
    finally:
        prj.set_status(reader, "finished", {})
    assert sg.plan_purge(prj, m, ("micrograph", "stack"))["files"] > 0
    prj.update_params(prj.job(sim["ex"].id), imported=True)
    try:
        why = {f["why"] for f in sg.micrograph_files(prj, m, ("stack",))}
        assert why == {"imported: another program's file (not made by Celeris)"}, why
    finally:
        prj.update_params(prj.job(sim["ex"].id), imported=False)


def test_the_ranking_counts_only_particles_of_the_image_input(sim, ranked):
    """particles = an Extract holding the particles of one micrograph, poses = a refinement of every micrograph: the
    ranking counts the particles of that micrograph alone, as the measurement does (the poses job's others counted)."""
    prj, mids, mic = sim["prj"], sim["mids"], sim["mic"]
    i0 = int(np.bincount(mic).argmax())
    sel = np.flatnonzero(mic == i0)
    ex1 = prj.new_job("Extract", dict(sim["ex"].params), [sim["pk"]], "one_mic")
    xy = np.stack([100.0 + 70 * np.arange(len(sel)), np.full(len(sel), 200.0)], 1)
    u = prj.add_particles(ex1, int(mids[i0]), xy, np.zeros((len(sel), BOX, BOX), np.float32), APIX)
    assert set(np.asarray(u).tolist()) == set(sim["uid"][sel].tolist())
    prj.consolidate(ex1)
    prj.set_status(ex1, "finished", dict(particles=len(sel), box=BOX))
    ch = dict(bm._chain(prj, ranked), pj=prj.job(ex1.id), qj=sim["truth"])
    gp = bm.good_particles(prj, ranked, ch=ch)
    assert set(np.unique(gp["movie"]).tolist()) == {int(mids[i0])} and len(gp["uid"]) == len(sel)


def test_a_set_a_stopped_picker_resumes_on_is_not_changed_in_place(sim, ranked):
    """A stopped DeepPick keeps the picks of the set's micrographs it did: another n makes a new job, the set stays."""
    prj = sim["prj"]
    n0 = len(bm._set_data(prj.job(ranked.id))["movie_ids"])
    dp = prj.new_job("DeepPick", dict(micrographs=sim["mc"].id, curate=ranked.id, run_started=1.0e9), [ranked], "stop")
    prj.set_status(dp, "cancelled", {})
    try:
        j2 = bm.set_choice(prj, ranked, 7, log=Q)
        assert j2.id != ranked.id and len(bm._set_data(prj.job(ranked.id))["movie_ids"]) == n0
    finally:
        prj.delete_job(dp, force=True)


def test_a_ranking_without_measuring_takes_no_gpu(sim, ranked):
    """measure off reconstructs nothing: the queue starts it on the CPU beside GPU jobs (it waited for a GPU slot)."""
    from celeris import scheduler
    assert ranked.params["measure"] is False
    assert scheduler.cpu_only(ranked) and scheduler.light(ranked)
    j = sim["prj"].job(ranked.id)
    j.params["measure"] = True
    assert not scheduler.cpu_only(j)


def test_the_pages_preview_is_the_set_its_buttons_make():
    """bestmics.js: the slider's numbers took the ranking's first N (rank quality puts micrographs with fewer than
    min_good good particles among them), while the buttons' set skips those (bestmics.choose); min_good 0 read as 1.
    The page's set (setOf) is now choose's, with min_good 0 kept."""
    import json
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    import pandas as pd
    js = os.path.join(os.path.dirname(bm.__file__), "web", "bestmics.js")
    good = [1, 2, 0, 5, 1, 3]
    df = pd.DataFrame(dict(movie_id=np.arange(10, 16), good=good))
    order = np.array([0, 1, 2, 3, 4, 5])                     # rank quality: not by good particles
    src = ("const B = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify(D.cases.map(c => [B.setOf(D.order, D.good, B.minGoodOf(c.p), c.n),"
           " B.minGoodOf(c.p)])));")
    cases = [dict(p=dict(min_good=2), n=1), dict(p=dict(min_good=2), n=2), dict(p=dict(min_good=0), n=3),
             dict(p=dict(min_good=1), n=0), dict(p={}, n=2)]
    r = subprocess.run([node, "-e", src, js], input=json.dumps(dict(order=order.tolist(), good=good, cases=cases)),
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    for c, (rows, mg) in zip(cases, json.loads(r.stdout)):
        want = bm.choose(df, order, c["n"], c["p"].get("min_good", 1))
        assert mg == c["p"].get("min_good", 1)
        assert (df["movie_id"].to_numpy()[rows] == want).all(), (c, rows, want)
