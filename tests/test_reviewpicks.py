# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ReviewPicks: a picking job's candidates gone through by hand - picks removed, restored and added, a micrograph
rejected, thresholds for all micrographs and for one - then confirmed into a Pick job's output that Extract reads;
reopened while nothing used it. Also the DeepPick job's page data (micrograph panel, job view, rethreshold). CPU, a
few seconds: noise micrographs, candidates written directly (no picking)."""
import os

import numpy as np
import pytest

from celeris import reviewpicks as rp
from celeris.project import Project

APIX, D, N_CAND = 2.0, 60.0, 40


def _project(tmp_path, n_mics=3, pick_type="Pick"):
    """Import + MotionCtf jobs with noise micrographs and a finished picking job: N_CAND candidates per micrograph,
    scores 0.0 .. 0.975, the input keeping those >= 0.5 (and not the one at index 0, outside its contamination
    filter: local_std 5)."""
    from celeris.preprocess import CTFFit
    prj = Project(str(tmp_path / "prj"))
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "syn")
    mc = prj.new_job("MotionCtf", dict(apix=APIX, dose_total=50.0, bin=1.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1,
                                       patch_ctf="off", movies=imp.id), [imp], "syn")
    rng = np.random.default_rng(0)
    for i in range(1, n_mics + 1):
        with prj._db() as c:
            c.execute("INSERT INTO movies VALUES (?,?,?,?,?,?,?)", (i, f"/syn/mic{i:02d}.tif", f"mic{i:02d}", "",
                                                                     f"{i:064x}", imp.id, 0.0))
        path = os.path.join(mc.data_path, "Micrographs", f"mic{i:02d}.mrc")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        mic = rng.standard_normal((512, 512)).astype(np.float32)
        prj.write_mrc(path, mic, APIX, "float32")
        prj.add_micrograph(mc, i, path, APIX, mic.shape, CTFFit(15000.0, 15000.0, 0.0, 6.0, 0.0, {}))
    prj.set_status(imp, "finished", dict(movies=n_mics))
    prj.set_status(mc, "finished", dict(micrographs=n_mics))
    pk = prj.new_job(pick_type, dict(diameter_a=D, dark=True, threshold=0.5, max_std=2.0, max_mean=3.0,
                                     micrographs=mc.id, figures="none"), [mc], "syn")
    for i in range(1, n_mics + 1):
        # a grid 100 x 175 A apart: Extract drops picks closer than the duplicate distance (half the diameter, 30 A)
        # - one row of 40 across the micrograph put them 20.5 A apart and Extract kept 20 of 36
        gx, gy = np.meshgrid(np.linspace(150, 850, 8), np.linspace(150, 850, N_CAND // 8))
        xy = np.stack([gx.ravel(), gy.ravel() + 10.0 * i], 1)
        score = np.arange(N_CAND) / N_CAND
        lstd = np.ones(N_CAND)
        lstd[N_CAND - 1] = 5.0                         # the best-scoring one sits on carbon: never kept by a threshold
        keep = (score >= 0.5) & (lstd <= 2.0)
        prj.add_picks(pk, i, dict(xy_a=xy, score=score, local_std=lstd, local_mean=np.zeros(N_CAND),
                                  inside=np.ones(N_CAND)), keep, 0.5)
    prj.consolidate(pk)
    prj.set_status(pk, "finished", dict(picks=int(n_mics * 19)))
    return prj, mc, prj.job(pk.id)


def test_review_flow(tmp_path):
    from celeris import pipeline as pl
    from celeris.jobs import new_job
    from celeris.micview import family
    from celeris.scheduler import LIGHT_JOBS, queue_job
    prj, mc, pk = _project(tmp_path)
    assert "ReviewPicks" in LIGHT_JOBS
    rv = queue_job(prj, "ReviewPicks", {"picks": pk.id}, {})
    assert rv.status == "waiting" and rv.params["diameter_a"] == D and rv.params["micrographs"] == mc.id
    r = rp.review(prj, rv)
    assert [m["stem"] for m in r["mics"]] == ["mic01", "mic02", "mic03"]
    assert [m["picks"] for m in r["mics"]] == [19, 19, 19] and r["input_picks"] == 57 and r["threshold"] is None
    assert r["input_threshold"] == 0.5 and r["score_lo"] == 0.0
    # mic01: two picks removed, one candidate below the threshold restored, one pick added by hand
    assert rp.set_mic(prj, rv, "mic01", dict(off=[25, 30], on=[3], add=[[50.0, 60.0]], seen=True))["picks"] == 19
    rp.set_mic(prj, rv, "mic02", dict(reject=True))           # the whole micrograph
    m3 = rp.set_mic(prj, rv, "mic03", dict(th=0.8))            # its own threshold: 0.8 .. 0.95 (index 39 is off)
    assert m3["picks"] == 7
    r = rp.review(prj, rv)
    assert [m["picks"] for m in r["mics"]] == [19, 0, 7] and r["seen"] == 1 and r["rejected"] == 1
    m = rp.mic(prj, rv, "mic01")
    assert len(m["xy"]) == N_CAND and m["elig"][N_CAND - 1] == 0 and m["edit"]["off"] == [25, 30]
    # every micrograph's threshold: mic01 now 0.25 and up (30 candidates, 1 off the filter, 2 removed, 1 restored;
    # + 1 added)
    r = rp.set_threshold(prj, rv, 0.25)
    assert [m["picks"] for m in r["mics"]] == [29, 0, 7]
    with pytest.raises(ValueError):
        rp.reopen(prj, rv)                                     # not finished yet
    # Extract queued on the review: it waits for the confirmation
    ex = queue_job(prj, "Extract", {"picks": rv.id}, {"particle_a": str(D)})
    assert ex.status == "queued"
    s = rp.confirm(prj, rv)
    rv = prj.job(rv.id)
    assert rv.status == "finished" and s["picks"] == 36 and s["added"] == 1 and s["rejected_micrographs"] == 1
    assert s["removed"] == 2 + 19 + 12 and s["restored"] == 1 + 10 and rv.find("review.png")
    p1 = prj.picks(rv, 1)
    assert len(p1["xy_a"]) == N_CAND + 1 and int(p1["keep"].sum()) == 29
    assert not p1["keep"][[25, 30, N_CAND - 1]].any() and p1["keep"][3] and p1["manual"][-1] == 1
    assert np.allclose(p1["xy_a"][-1], [50.0, 60.0])
    assert int(prj.picks(rv, 2)["keep"].sum()) == 0
    assert prj.pick_table(rv)["n_kept"].tolist() == [29, 0, 7]
    # Extract takes it as a Pick job's output; the micrograph panel follows the chain
    pl.run(prj, [prj.job(ex.id)])
    assert prj.summary_of(ex)["particles"] == 36
    assert family(prj, ex)["pick"].id == rv.id and family(prj, rv)["pick"].id == rv.id
    with pytest.raises(ValueError, match="already used"):
        rp.reopen(prj, rv)
    # a second review, confirmed and opened again: edits kept, editable again
    rv2 = new_job(prj, "ReviewPicks", {"picks": pk.id}, {"threshold": "0.9"})
    assert rp.review(prj, rv2)["picks"] == 3 * 3                 # 0.9 .. 0.95 (0.975 is off the filter)
    rp.confirm(prj, rv2)
    assert prj.job(rv2.id).status == "finished"
    with pytest.raises(ValueError):
        rp.set_mic(prj, rv2, "mic01", dict(reject=True))       # finished: not editable
    rv2 = rp.reopen(prj, rv2)
    assert rv2.status == "waiting" and not rv2.params["confirmed"]
    rp.set_mic(prj, rv2, "mic01", dict(reject=True))
    rp.confirm(prj, rv2)
    assert prj.pick_table(rv2)["n_kept"].tolist() == [0, 3, 3]


def test_review_api_and_queue(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import scheduler
    from celeris.webapp import create
    prj, mc, pk = _project(tmp_path, n_mics=2)
    c = TestClient(create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.post("/api/project/new", json={"type": "ReviewPicks", "inputs": {"picks": pk.id}, "settings": {}})
    assert r.status_code == 200 and r.json()["status"] == "waiting"
    j = r.json()["job"]
    st = c.get("/api/project/reviewpicks/state", params={"job": j}).json()
    assert [m["picks"] for m in st["mics"]] == [19, 19] and st["source_type"] == "Pick"
    m = c.get("/api/project/reviewpicks/mic", params={"job": j, "stem": "mic02"}).json()
    assert m["bin"] == 1 and m["shape"] == [512, 512] and len(m["score"]) == N_CAND
    e = c.post("/api/project/reviewpicks/edit", json={"job": j, "stem": "mic02", "edit": {"off": [39, 38, 38]}}).json()
    assert e["picks"] == 18 and e["edit"]["off"] == [38, 39]
    st = c.post("/api/project/reviewpicks/threshold", json={"job": j, "threshold": 0.9}).json()
    assert [m["picks"] for m in st["mics"]] == [3, 2]
    assert c.get("/api/project/micraw.png", params={"job": j, "stem": "mic01"}).headers["content-type"] == "image/png"
    assert c.post("/api/project/reviewpicks/confirm", json={"job": j}).status_code == 200
    assert c.get("/api/project/jobview", params={"job": j}).json()["method"] == "reviewed"
    assert "picks" in [x for x in c.get("/api/project").json()["jobs"] if x["name"] == j][0]["key"]
    assert c.post("/api/project/reviewpicks/reopen", json={"job": j}).json()["status"] == "waiting"
    # made on a picking job that has not run: queued, then a light job that starts waiting for the user
    pk2 = prj.new_job("Pick", dict(pk.params), [mc], "later")
    prj.set_status(pk2, "queued")
    rv = scheduler.queue_job(prj, "ReviewPicks", {"picks": pk2.id}, {})
    assert rv.status == "queued"
    assert scheduler.next_job(prj, light_only=True) is None          # its input has not finished
    with prj._db() as db:                                        # the Pick job "runs": the same candidates
        db.execute("INSERT INTO picks SELECT ?, movie_id, path, n_candidates, n_kept, threshold, created FROM picks "
                   "WHERE job_id=?", (pk2.id, pk.id))
    import shutil
    shutil.copytree(os.path.join(pk.path, "picks"), os.path.join(pk2.path, "picks"), dirs_exist_ok=True)
    prj.set_status(pk2, "finished", {})
    nj = scheduler.next_job(prj, light_only=True)
    assert nj is not None and nj.id == rv.id
    scheduler.run_job(prj, nj)
    assert prj.job(rv.id).status == "waiting" and prj.summary_of(rv)["input_picks"] == 38


def test_deeppick_page(tmp_path):
    """A DeepPick job's picks: the micrograph panel draws them (micview family / picks_of), the job view has its
    numbers, and Apply to all changes its threshold in place (pickthreshold.py; new=true: a Pick job on its
    candidates)."""
    from fastapi.testclient import TestClient
    from celeris.micview import family, picks_of
    from celeris.webapp import create
    prj, mc, dp = _project(tmp_path, n_mics=2, pick_type="DeepPick")
    assert family(prj, dp)["pick"].id == dp.id
    p = picks_of(prj, dp, "mic01")
    assert len(p["xy"]) == N_CAND and sum(p["keep"]) == 19 and p["diameter_a"] == D
    c = TestClient(create(str(tmp_path / "web"), project_dir=prj.root))
    v = c.get("/api/project/jobview", params={"job": dp.name}).json()
    assert v["method"] == "learned" and v["candidates"] == 2 * N_CAND and v["kept"] == 38
    r = c.post("/api/project/rethreshold", json={"job": dp.name, "threshold": 0.8})
    assert r.status_code == 200 and r.json()["job"] == dp.name and r.json()["in_place"]
    assert int(prj.pick_table(dp)["n_kept"].sum()) == 2 * 7 and prj.job(dp.id).params["threshold"] == 0.8
    r = c.post("/api/project/rethreshold", json={"job": dp.name, "threshold": 0.8, "new": True})
    assert r.status_code == 200
    nj = prj.job(r.json()["job"])
    assert nj.type == "Pick" and int(prj.pick_table(nj)["n_kept"].sum()) == 2 * 7
    assert c.get("/api/project/micpicks", params={"job": dp.name, "stem": "mic02"}).json()["job"] == dp.name


def test_a_review_cancelled_during_confirm_is_not_finished(tmp_path, monkeypatch):
    """The scheduler cancelled the waiting review while Confirm wrote its picks, and the finalizer then set it
    finished, releasing an Extract queued on it. Finishing is now conditional on the job still being waiting / running."""
    from celeris import scheduler
    prj, mc, pk = _project(tmp_path)
    rv = scheduler.queue_job(prj, "ReviewPicks", {"picks": pk.id}, {})
    real = rp.load_state

    def cancelled_meanwhile(job):
        if prj.job(rv.id).status == "waiting":
            scheduler.cancel(prj, rv.id)
        return real(job)
    monkeypatch.setattr(rp, "load_state", cancelled_meanwhile)
    with pytest.raises(ValueError, match="cancelled"):
        rp.confirm(prj, rv)
    assert prj.job(rv.id).status == "cancelled"


def test_a_review_whose_extract_was_stopped_is_not_reopened(tmp_path):
    """An Extract on the review stopped after some micrographs keeps the particles it cut and skips those micrographs
    when resumed: the review is in use, so reopening it in place is refused (it went back to waiting, and a removed
    pick stayed in the resumed extraction)."""
    from celeris.jobs import new_job
    prj, mc, pk = _project(tmp_path)
    rv = new_job(prj, "ReviewPicks", {"picks": pk.id}, {})
    rp.review(prj, rv)
    rp.confirm(prj, rv)
    ex = new_job(prj, "Extract", {"picks": rv.id}, {"box_px": 64, "raw_box": 64})
    prj.update_params(ex, run_started=1.0e9)
    prj.set_status(prj.job(ex.id), "cancelled", {})
    with pytest.raises(ValueError, match="already used"):
        rp.reopen(prj, rv)


def test_a_review_threshold_keeps_the_inputs_membrane_veto_and_rules(tmp_path):
    """The input Pick left out a high-scoring candidate by its membrane mask and another by a rule on local_mean: a
    review threshold below their scores keeps them out (it restored them: its eligibility read five columns only)."""
    from celeris.jobs import new_job
    prj, mc, pk0 = _project(tmp_path, n_mics=1)
    pk = prj.new_job("Pick", dict(pk0.params, rules=[dict(col="local_mean", min=None, max=0.5)]), [mc], "veto")
    xy = np.stack([150.0 + 100 * np.arange(6), np.full(6, 300.0)], 1)
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.3, 0.2])
    memb = np.array([0.0, 1, 1, 1, 1, 1])
    lmean = np.array([0.0, 0.9, 0, 0, 0, 0])
    keep = (score >= 0.5) & (memb > 0) & (lmean <= 0.5)
    prj.add_picks(pk, 1, dict(xy_a=xy, score=score, local_std=np.ones(6), local_mean=lmean, inside=np.ones(6),
                              membrane_ok=memb), keep, 0.5)
    prj.consolidate(pk)
    prj.set_status(pk, "finished", dict(picks=int(keep.sum())))
    rv = new_job(prj, "ReviewPicks", {"picks": pk.id}, {"threshold": "0.1"})
    assert rp.review(prj, rv)["picks"] == 4                       # 0.7 0.6 0.3 0.2: not the vetoed 0.9 / 0.8


def test_template_matching_is_not_listed_as_a_review_input():
    """The job's input list (job_types, the form, MCP) named TemplateMatch, which the job refuses (its poses and depths
    a review would drop): it is left out of the list, and the refusal still says why."""
    from celeris import jobinputs
    from celeris.jobs import registry
    (inp,) = [i for i in registry()["ReviewPicks"].inputs if i.name == "picks"]
    assert "TemplateMatch" not in inp.types and "Pick" in inp.types
    assert "poses and depths" in jobinputs.refused("ReviewPicks", "TemplateMatch")


def test_the_starting_threshold_is_not_changed_after_the_review_started(tmp_path):
    """Change settings of a waiting review: before anything is saved the new starting threshold is used; once
    review.json holds the review it is refused with where to change it (it was stored and silently not used)."""
    from celeris import scheduler
    from celeris.jobs import new_job
    prj, mc, pk = _project(tmp_path)
    rv = new_job(prj, "ReviewPicks", {"picks": pk.id}, {})
    rp.review(prj, rv)
    assert prj.job(rv.id).status == "waiting"
    scheduler.change_settings(prj, rv, {"threshold": "0.9"})
    assert rp.load_state(prj.job(rv.id))["threshold"] == pytest.approx(0.9)
    rp.set_mic(prj, rv, "mic01", dict(seen=True))
    with pytest.raises(ValueError, match="review page"):
        scheduler.change_settings(prj, rv, {"threshold": "0.6"})
