# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Clearing jobs and running them again (clearing.py, storage_api.py, web/space.js): a clear moves exactly the heavy
files the plan lists into the Trash and keeps the job's record, tables, figures and catalog rows; it refuses imports,
running / queued jobs, jobs a queued job reads and links into another project; restore puts the files back; Empty
Trash deletes them and marks the jobs; a job needing a cleared input is refused at make, waits while the input runs
again and fails with what to do when it does not; Run again queues a MotionCtf / Extract as itself and checks the
rerun against the snapshot (same uids), runs any other job again in place (its earlier run to Trash/<job>_runK) only
when confirmed if finished jobs used it, and never in place under the users of a job with classes. CPU only, seconds.

    pytest -q tests/test_clearing.py
"""
import json
import os
import sys
import time

import numpy as np
import pytest

from celeris import clearing, storage
from celeris.project import Project


def _file(path, n):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\1" * n)
    return n


def build(base):
    """MotionCtf -> Pick -> Extract -> {Class2D, Refine3D -> Sharpen}, an ImportMap, sizes known."""
    prj = Project(os.path.join(base, "prj"))
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "syn")
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "syn")
    with prj._db() as c:
        for m in range(3):
            mv = os.path.join(base, "movies", f"m{m}.tif")
            _file(mv, 10)
            c.execute("INSERT INTO movies (id, stem, path, import_job) VALUES (?,?,?,?)", (m + 1, f"m{m}", mv, imp.id))
            c.execute("INSERT INTO micrographs (job_id, movie_id, path, defocus_u, defocus_v) VALUES (?,?,?,?,?)",
                      (mc.id, m + 1, prj.rel(os.path.join(mc.data_path, "Micrographs", f"m{m}.mrc")), 10000.0 + m, 11000.0))
    for m in range(3):
        _file(os.path.join(mc.data_path, "Micrographs", f"m{m}.mrc"), 100_000)
        _file(os.path.join(mc.data_path, "Preview", f"m{m}.png"), 3_000)
        _file(os.path.join(mc.data_path, "Stats", f"m{m}.json"), 500)
    pk = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=100), [mc], "syn")
    ex = prj.new_job("Extract", dict(picks=pk.id, micrographs=mc.id), [pk], "syn")
    _file(os.path.join(ex.data_path, "Particles", "m0.mrcs"), 250_000)
    _file(os.path.join(ex.data_path, "Particles", "m1.mrcs"), 150_000)
    _file(os.path.join(ex.data_path, "snapshots", "v.json"), 4_000)
    prj.table(ex, "particles").write(dict(uid=np.arange(10, 20, dtype=np.int64), x=np.zeros(10)),
                                     np.repeat([1, 2], 5))
    c2 = prj.new_job("Class2D", dict(particles=ex.id), [ex], "k")
    _file(os.path.join(c2.path, "maps", "classes.mrcs"), 40_000)       # class images: kept by a clear
    rf = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "r")
    for n in ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc"):
        _file(os.path.join(rf.path, "maps", n), 80_000)
    _file(os.path.join(rf.path, "figures", "fsc.png"), 2_000)
    _file(os.path.join(rf.path, "data", "fsc.json"), 300)
    prj.table(rf, "particles").write(dict(uid=np.arange(10, 20, dtype=np.int64), rot=np.zeros(10)), np.repeat([1, 2], 5))
    sh = prj.new_job("Sharpen", dict(refinement=rf.id), [rf], "s")
    _file(os.path.join(sh.path, "maps", "sharpened.mrc"), 80_000)
    im = prj.new_job("ImportMap", dict(path="/elsewhere/m.mrc"), [], "imp")
    _file(os.path.join(im.path, "maps", "map.mrc"), 50_000)
    for j in (imp, mc, pk, ex, c2, rf, sh, im):
        prj.set_status(j, "finished", dict(resolution_a=4.2) if j.type == "Refine3D" else {})
    return prj, {n: prj.job(j.id) for n, j in dict(imp=imp, mc=mc, pk=pk, ex=ex, c2=c2, rf=rf, sh=sh, im=im).items()}


def test_plan_and_clear_keep_the_record(tmp_path):
    prj, J = build(str(tmp_path))
    p = clearing.plan(prj, [J["ex"].id, J["rf"].id, J["c2"].id, J["im"].id, J["imp"].id])
    by = {x["job"]: x for x in p["jobs"]}
    why = {x["job"]: x["why"] for x in p["refused"]}
    assert by[J["ex"].name]["bytes"] == 400_000 and by[J["ex"].name]["rerun"] == "exact"
    assert by[J["rf"].name]["bytes"] == 240_000 and by[J["rf"].name]["rerun"] == "new"
    assert "nothing heavy" in why[J["c2"].name] and "imported" in why[J["im"].name] and "imported" in why[J["imp"].name]
    assert p["files"] == 5 and p["bytes"] == 640_000
    with pytest.raises(ValueError, match="not 4"):
        clearing.clear(prj, [J["ex"].id, J["rf"].id], confirm=4)
    assert os.path.exists(os.path.join(J["ex"].data_path, "Particles", "m0.mrcs"))      # nothing moved
    before = storage.measure(prj, wait=True)["result"]
    out = clearing.clear(prj, [J["ex"].id, J["rf"].id], confirm=5, log=lambda *a: None)
    assert out["bytes"] == 640_000 and out["files"] == 5
    ex, rf = prj.job(J["ex"].id), prj.job(J["rf"].id)
    assert clearing.state(ex) == "cleared" and ex.params["purged"] and ex.params["cleared"]["kinds"]["particles"] == 400_000
    assert clearing.state(rf) == "cleared" and "purged" not in rf.params
    # gone from their places, in the Trash with a manifest; record, tables, figures, statistics kept
    assert not os.path.exists(os.path.join(ex.data_path, "Particles", "m0.mrcs"))
    assert not os.path.exists(os.path.join(ex.data_path, "snapshots", "v.json"))          # caches deleted
    tr = prj.abs(ex.params["cleared"]["trash"])
    man = json.load(open(os.path.join(tr, "cleared.json"), encoding="utf-8"))
    assert len(man["files"]) == 2 and all(os.path.exists(prj.abs(f["held"])) for f in man["files"])
    for p_ in (os.path.join(rf.path, "figures", "fsc.png"), os.path.join(rf.path, "data", "fsc.json"),
               os.path.join(rf.path, "job.json"), os.path.join(rf.path, "summary.json")):
        assert os.path.exists(p_), p_
    assert len(prj.table(rf, "particles").read()["uid"]) == 10 and len(prj.table(ex, "particles").read()["uid"]) == 10
    with prj._db() as c:
        assert c.execute("SELECT COUNT(*) FROM micrographs WHERE job_id=?", (J["mc"].id,)).fetchone()[0] == 3
    assert os.path.exists(os.path.join(ex.path, "data", f"j{ex.id:03d}_clear_snapshot.json"))
    assert prj.job(J["sh"].id).status == "finished" and rf.name in prj.jobs()["name"].tolist()
    after = storage.measure(prj, wait=True)["result"]
    jb = {j["name"]: j for j in after["jobs"]}
    was = {j["name"]: j for j in before["jobs"]}[ex.name]["bytes"]
    assert 0 < jb[ex.name]["bytes"] < was - 400_000            # (its job.json and the uid snapshot grew a little)
    assert jb[ex.name]["clear_state"] == "cleared" and jb[ex.name]["cleared"]["held"] and not jb[ex.name]["clear_ok"]
    assert 640_000 <= after["trash"] - before["trash"] < 645_000      # (+ the two manifests)
    assert any(e["what"] == "cleared files" for e in after["trash_entries"])


def test_refusals(tmp_path):
    prj, J = build(str(tmp_path))
    q = prj.new_job("Class2D", dict(particles=J["ex"].id), [J["ex"]], "queued")
    prj.set_status(q, "queued", {})
    p = clearing.plan(prj, [J["ex"].id, J["mc"].id, q.id])
    why = {x["job"]: x["why"] for x in p["refused"]}
    assert "reads it" in why[J["ex"].name] and "reads it" in why[J["mc"].name]         # a queued job reads them
    assert "queued" in why[q.name]
    prj.set_status(q, "cancelled", {})
    # a data folder linked into another project: refused, never cleared through
    other = Project(str(tmp_path / "other"))
    oj = other.new_job("Extract", {}, [], "theirs")
    _file(os.path.join(oj.data_path, "Particles", "t.mrcs"), 60_000)
    ln = prj.new_job("Extract", dict(picks=J["pk"].id), [J["pk"]], "linked")
    os.makedirs(os.path.dirname(ln.data_path), exist_ok=True)
    os.symlink(oj.data_path, ln.data_path)
    prj.set_status(ln, "finished", {})
    p = clearing.plan(prj, [ln.id])
    assert not p["jobs"] and "another project" in p["refused"][0]["why"]
    assert os.path.exists(os.path.join(oj.data_path, "Particles", "t.mrcs"))


def test_restore_and_empty_trash(tmp_path):
    prj, J = build(str(tmp_path))
    clearing.clear(prj, [J["rf"].id], confirm=3, log=lambda *a: None)
    r = clearing.restore(prj, J["rf"].id, log=lambda *a: None)
    rf = prj.job(J["rf"].id)
    assert r["restored"] == 3 and clearing.state(rf) is None
    assert os.path.getsize(os.path.join(rf.path, "maps", "map.mrc")) == 80_000
    clearing.clear(prj, [J["rf"].id, J["ex"].id], confirm=5, log=lambda *a: None)
    ents = clearing.trash_entries(prj)
    with pytest.raises(ValueError, match="entries now"):
        clearing.empty_trash(prj, confirm=len(ents) + 1)
    out = clearing.empty_trash(prj, confirm=len(ents), log=lambda *a: None)
    assert out["deleted"] == len(ents) and out["bytes"] >= 640_000 and not os.listdir(os.path.join(prj.root, "Trash"))
    rf = prj.job(J["rf"].id)
    assert rf.params["cleared"]["deleted"] and clearing.state(rf) == "cleared"
    with pytest.raises(ValueError, match="deleted"):
        clearing.restore(prj, rf.id)


def test_cleared_inputs_are_said(tmp_path):
    from celeris import scheduler
    prj, J = build(str(tmp_path))
    clearing.clear(prj, [J["ex"].id, J["mc"].id], confirm=5, log=lambda *a: None)
    # a Class2D on the cleared extraction: refused at make, with what to do
    with pytest.raises(ValueError, match="Run it again first"):
        clearing.refuse_cleared_inputs(prj, "Class2D", {"particles": J["ex"].id}, [J["ex"].id])
    clearing.refuse_cleared_inputs(prj, "Select", {"particles": J["ex"].id}, [J["ex"].id])     # tables only: fine
    n = clearing.needs(prj, "Extract", {"picks": J["pk"].id}, [J["pk"].id])
    assert [x["name"] for x in n] == [J["mc"].name] and n[0]["what"] == ["micrographs"]      # through the Pick job
    # the input chooser's card says it
    from celeris import jobinputs
    card = jobinputs.card(prj, prj.job(J["ex"].id), {}, "particles")
    assert card["cleared"]["state"] == "cleared" and "cleared" in card["text"]
    # queued on it (made before the clear, e.g.): fails with the reason; while it runs again: waits
    q = prj.new_job("Class2D", dict(particles=J["ex"].id), [J["ex"]], "q")
    prj.set_status(q, "queued", {})
    scheduler.next_job(prj)
    assert prj.job(q.id).status == "failed" and "cleared" in prj.summary_of(q)["error"]
    # run the chain again: MotionCtf first, then the Extract (exact, in place)
    with pytest.raises(ValueError, match="chain"):
        clearing.run_again(prj, J["ex"].id)
    out = clearing.run_again(prj, J["ex"].id, chain=True, log=lambda *a: None)
    assert out["queued"] == [J["mc"].name, J["ex"].name]
    assert prj.job(J["mc"].id).status == "queued" and clearing.state(prj.job(J["ex"].id)) == "rerunning"
    q2 = prj.new_job("Class2D", dict(particles=J["ex"].id), [J["ex"]], "q2")   # allowed: its input is being made again
    prj.set_status(q2, "queued", {})
    nxt = scheduler.next_job(prj)
    assert nxt is not None and nxt.id == J["mc"].id                              # the Extract waits for its micrographs
    assert prj.job(q2.id).status == "queued"


def test_run_again_exact_is_checked(tmp_path):
    prj, J = build(str(tmp_path))
    clearing.clear(prj, [J["ex"].id], confirm=2, log=lambda *a: None)
    out = clearing.run_again(prj, J["ex"].id, log=lambda *a: None)
    ex = prj.job(J["ex"].id)
    assert out["queued"] == [ex.name] and ex.status == "queued" and ex.id == J["ex"].id
    # the movie pipeline makes the stacks again (simulated) with the same picks -> the same uids
    _file(os.path.join(ex.data_path, "Particles", "m0.mrcs"), 250_000)
    _file(os.path.join(ex.data_path, "Particles", "m1.mrcs"), 150_000)
    prj.update_params(ex, purged=False)
    prj.set_status(ex, "finished", {})
    r = clearing.after_run(prj, ex)
    ex = prj.job(ex.id)
    assert r["done"] and r["check"]["exact_uids"] and "cleared" not in ex.params and clearing.state(ex) is None
    # a different uid set is said, not hidden
    clearing.clear(prj, [ex.id], confirm=2, log=lambda *a: None)
    clearing.run_again(prj, ex.id, log=lambda *a: None)
    ex = prj.job(ex.id)
    prj.table(ex, "particles").write(dict(uid=np.arange(10, 19, dtype=np.int64), x=np.zeros(9)), np.repeat([1, 2], [5, 4]))
    prj.update_params(ex, purged=False)
    prj.set_status(ex, "finished", {})
    r = clearing.after_run(prj, ex)
    assert {k: r["check"][k] for k in ("exact_uids", "particles_before", "particles_after", "lost", "added")} == \
        dict(exact_uids=False, particles_before=10, particles_after=9, lost=1, added=0)


def test_run_again_in_place_rules(tmp_path):
    prj, J = build(str(tmp_path))
    clearing.clear(prj, [J["rf"].id], confirm=3, log=lambda *a: None)
    with pytest.raises(ValueError, match="Confirm"):                 # Sharpen used its maps
        clearing.run_again(prj, J["rf"].id)
    st = clearing.job_state(prj, J["rf"].id)
    assert st["state"] == "cleared" and st["needs_confirm"] and st["refusal"] is None and st["rerun"] == "new"
    assert [x["name"] for x in clearing.job_state(prj, J["sh"].id)["needs"]] == [J["rf"].name]
    out = clearing.run_again(prj, J["rf"].id, confirm=True, log=lambda *a: None)
    rf = prj.job(J["rf"].id)
    assert out["queued"] == [rf.name] and rf.status == "queued" and rf.id == J["rf"].id
    rec = rf.params["rerun_after_clear"]
    assert rec["before"]["resolution_a"] == 4.2 and os.path.isdir(prj.abs(rec["old_run"]))
    assert prj.job(J["sh"].id).inputs == [rf.id]                     # the Sharpen keeps its input
    assert clearing.state(rf) == "rerunning"
    prj.set_status(rf, "finished", dict(resolution_a=4.25))
    r = clearing.after_run(prj, rf)
    assert r["done"] and r["after"]["resolution_a"] == 4.25 and clearing.state(prj.job(rf.id)) is None
    # a job with classes another job chose from: never in place
    c3 = prj.new_job("Class3D", dict(particles=J["ex"].id), [J["ex"]], "c3")
    _file(os.path.join(c3.path, "maps", "class01_map.mrc"), 30_000)
    prj.set_status(c3, "finished", {})
    sel = prj.new_job("Select", dict(source=c3.id, classes=[1]), [c3], "sel")
    prj.set_status(sel, "finished", {})
    clearing.clear(prj, [c3.id], confirm=1, log=lambda *a: None)
    assert clearing.job_state(prj, c3.id)["rerun"] == "as_new"
    with pytest.raises(ValueError, match="new job"):
        clearing.run_again(prj, c3.id, confirm=True)


def test_api(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, J = build(str(tmp_path))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    p = c.post("/api/project/storage/clear/plan", json={"jobs": [J["rf"].id]}).json()
    assert p["files"] == 3 and p["bytes"] == 240_000
    assert c.post("/api/project/storage/clear", json={"jobs": [J["rf"].id], "confirm": 2}).status_code == 400
    r = c.post("/api/project/storage/clear", json={"jobs": [J["rf"].id], "confirm": 3}).json()
    assert r["bytes"] == 240_000
    for _ in range(200):
        if r["state"]["status"] != "measuring":
            break
        time.sleep(0.05)
        r["state"] = c.get("/api/project/storage").json()
    lst = {j["name"]: j for j in c.get("/api/project").json()["jobs"]}
    assert lst[J["rf"].name]["cleared"]["bytes"] == 240_000
    s = c.get("/api/project/storage/job", params={"job": J["sh"].id}).json()
    assert s["needs"][0]["name"] == J["rf"].name
    assert c.post("/api/project/storage/rerun", json={"job": J["rf"].id}).status_code == 400   # needs confirm
    assert c.post("/api/project/storage/restore", json={"job": J["rf"].id}).json()["restored"] == 3
    assert c.get("/web/space.js").status_code == 200


def test_python_api_and_mcp(tmp_path, monkeypatch):
    import celeris as cel
    prj, J = build(str(tmp_path))
    p = cel.open(prj.root)
    assert p.clear_plan(J["rf"].id)["files"] == 3
    assert p.clear(J["rf"].id)["bytes"] == 240_000
    r = p.job(J["rf"].id)
    assert r.cleared["bytes"] == 240_000
    assert r.restore_cleared()["restored"] == 3 and p.job(J["rf"].id).cleared is None
    with pytest.raises(ValueError, match="confirm"):
        p.clear(J["ex"].id, delete=True)
    from celeris import mcp_server
    monkeypatch.setattr(mcp_server, "_p", lambda: prj)
    plan = json.loads(mcp_server.clear_plan([J["ex"].name]))
    out = json.loads(mcp_server.clear_jobs([J["ex"].name], plan["files"]))
    assert out["bytes"] == 400_000 and json.loads(mcp_server.project_trash())
    assert json.loads(mcp_server.run_again(J["ex"].name))["queued"] == [J["ex"].name]


def test_movies_gone(tmp_path):
    """A MotionCtf whose movies were deleted since: the plan warns, Run again refuses (Restore instead), and a run again
    stopped halfway is put back as it was by Restore."""
    prj, J = build(str(tmp_path))
    assert clearing.missing_movies(prj, J["mc"]) is None
    import shutil
    shutil.rmtree(str(tmp_path / "movies"))                            # deleted by someone since
    mv = clearing.missing_movies(prj, J["mc"])
    assert mv["missing"] == 3 and mv["total"] == 3
    p = clearing.plan(prj, [J["mc"].id])
    assert p["jobs"][0]["rerun"] == "none" and "no longer on disk" in p["jobs"][0]["warning"]
    clearing.clear(prj, [J["mc"].id], confirm=3, log=lambda *a: None)
    with pytest.raises(ValueError, match="Restore from Trash"):
        clearing.run_again(prj, J["mc"].id)
    # a run again that started and was stopped (e.g. the movies went missing while it ran): Restore = as before
    prj.update_params(prj.job(J["mc"].id), rerun_after_clear=dict(started=1.0, exact=True))
    prj.set_status(prj.job(J["mc"].id), "running", prj.summary_of(prj.job(J["mc"].id)))
    with pytest.raises(ValueError, match="being made again"):
        clearing.restore(prj, J["mc"].id)
    prj.set_status(prj.job(J["mc"].id), "cancelled", dict(error="stopped"))
    assert clearing.restore(prj, J["mc"].id, log=lambda *a: None)["restored"] == 3
    mc = prj.job(J["mc"].id)
    assert mc.status == "finished" and clearing.state(mc) is None and not mc.params.get("purged")
    assert "error" not in prj.summary_of(mc)


def test_run_again_after_a_stopped_run_again(tmp_path):
    from celeris import scheduler
    prj, J = build(str(tmp_path))
    clearing.clear(prj, [J["rf"].id], confirm=3, log=lambda *a: None)
    clearing.run_again(prj, J["rf"].id, confirm=True, log=lambda *a: None)
    first = prj.job(J["rf"].id).params["rerun_after_clear"]
    scheduler.cancel(prj, J["rf"].id)
    rf = prj.job(J["rf"].id)
    assert clearing.state(rf) == "cleared" and clearing.info(rf)["bytes"] == 240_000       # the record survives
    clearing.run_again(prj, rf.id, confirm=True, log=lambda *a: None)
    rec = prj.job(rf.id).params["rerun_after_clear"]
    assert rec["before"] == first["before"] and rec["old_run"] == first["old_run"] and len(rec["stopped_runs"]) == 1
    assert rec["cleared"]["bytes"] == 240_000


def test_quarantined_micrographs_stay(tmp_path):
    """Micrographs a Best micrographs purge set aside beside a data folder on another disk (.celeris_purged) belong
    to that purge's record: a clear of the MotionCtf leaves them where its restore looks for them."""
    prj, J = build(str(tmp_path))
    q = os.path.join(J["mc"].data_path, "Micrographs", storage._SIBLING, "best1", "m9.mrc")
    _file(q, 5_000)
    heavy, _ = clearing.files_of(prj, J["mc"])
    assert len(heavy) == 3 and not any(storage._SIBLING in h[0] for h in heavy)
    clearing.clear(prj, [J["mc"].id], confirm=3, log=lambda *a: None)
    assert os.path.getsize(q) == 5_000


def test_cleared_files_on_another_disk_after_a_run_again(tmp_path, monkeypatch):
    """Files cleared beside a data folder on another disk (.celeris_cleared/<tag>) stay in the Trash's list after a
    run again has taken the job's clear mark off: Empty Trash deletes them, and the next clear takes a new tag."""
    import errno
    prj, J = build(str(tmp_path))
    real = clearing._move

    def cross(src, dst):                                # data/NNN on another disk: the rename into Trash/ fails
        if os.sep + clearing.TRASH + os.sep in dst and os.sep + "data" + os.sep in src:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real(src, dst)
    monkeypatch.setattr(clearing, "_move", cross)
    ex = J["ex"]
    clearing.clear(prj, [ex.id], confirm=2, log=lambda *a: None)
    sib = os.path.join(ex.data_path, clearing.SIBLING)
    assert os.listdir(sib) == [f"{ex.name}_cleared1"]
    clearing.run_again(prj, ex.id, log=lambda *a: None)                  # made again (simulated), checked, unmarked
    _file(os.path.join(ex.data_path, "Particles", "m0.mrcs"), 250_000)
    _file(os.path.join(ex.data_path, "Particles", "m1.mrcs"), 150_000)
    prj.update_params(prj.job(ex.id), purged=False)
    prj.set_status(prj.job(ex.id), "finished", {})
    assert clearing.after_run(prj, prj.job(ex.id))["done"]
    ents = clearing.trash_entries(prj)
    assert any(e["what"] == "cleared files (another disk)" and e["bytes"] == 400_000 for e in ents)
    out = clearing.empty_trash(prj, len(ents), log=lambda *a: None)
    assert out["deleted"] == len(ents) and not out["failed"] and not os.listdir(sib)
    _file(os.path.join(sib, f"{ex.name}_cleared1", "Particles", "m1.mrcs"), 10)   # (left by someone: not reused)
    r = clearing.clear(prj, [ex.id], confirm=2, log=lambda *a: None)
    assert r["files"] == 2 and prj.job(ex.id).params["cleared"]["tag"] == f"{ex.name}_cleared2"


def test_restore_offered_only_when_it_can_run(tmp_path):
    """After a run again in place of a Refine3D was stopped, its folder holds that run and the cleared run is in
    Trash/<job>_runK: Restore puts that run back first (restore_refusal: offered while the run and its catalog rows are
    in the Trash, refused once they are gone); a stopped MotionCtf / Extract run again keeps its own record."""
    import shutil
    from celeris import scheduler
    prj, J = build(str(tmp_path))
    for j, n in ((J["rf"], 3), (J["ex"], 2)):
        clearing.clear(prj, [j.id], confirm=n, log=lambda *a: None)
        clearing.run_again(prj, j.id, confirm=True, log=lambda *a: None)
        scheduler.cancel(prj, j.id)
    assert clearing.job_state(prj, J["rf"].id)["restorable"] is True
    old = prj.abs(prj.job(J["rf"].id).params["rerun_after_clear"]["old_run"])
    keep = old + ".kept"
    shutil.move(old, keep)                                 # the cleared run gone from the Trash: not offered, refused
    st_ = clearing.job_state(prj, J["rf"].id)
    assert st_["restorable"] is False and "no longer in the Trash" in st_["restore_refusal"]
    with pytest.raises(ValueError, match="no longer in the Trash"):
        clearing.restore(prj, J["rf"].id)
    shutil.move(keep, old)
    assert clearing.restore(prj, J["rf"].id, log=lambda *a: None)["restored"] == 3
    assert clearing.state(prj.job(J["rf"].id)) is None and prj.job(J["rf"].id).status == "finished"
    assert clearing.job_state(prj, J["ex"].id)["restorable"] is True
    assert clearing.restore(prj, J["ex"].id, log=lambda *a: None)["restored"] == 2


def test_tomography_readers_need_their_cleared_inputs(tmp_path):
    """Tilt images (a TomoMotionCtf's .mrc) and tilt stacks (a TomoExtract's .mrcs) cleared: the jobs that read them
    are refused at make like their single-particle counterparts, not left to fail on a missing file."""
    prj = Project(str(tmp_path / "prj"))
    imp = prj.new_job("TomoImport", {}, [], "t")
    mc = prj.new_job("TomoMotionCtf", dict(tilts=imp.id), [imp], "t")
    _file(os.path.join(mc.data_path, "Tilts", "TS_01", "TS_01_z000.mrc"), 1_000)
    al = prj.new_job("TomoAlign", dict(tilts=mc.id), [mc], "t")
    rc = prj.new_job("TomoReconstruct", dict(tilts=al.id), [al], "t")
    pk = prj.new_job("TomoPick", dict(tomograms=rc.id), [rc], "t")
    te = prj.new_job("TomoExtract", dict(picks=pk.id, tilts=al.id), [pk, al], "t")
    _file(os.path.join(te.data_path, "Stacks", "TS_01", "1.mrcs"), 1_000)
    tr = prj.new_job("TomoRefine3D", dict(stacks=te.id), [te], "t")
    for j in (imp, mc, al, rc, pk, te, tr):
        prj.set_status(j, "finished", {})
    clearing.clear(prj, [mc.id, te.id], confirm=2, log=lambda *a: None)

    def need(t, prm, ins):
        return {x["name"]: x["what"] for x in clearing.needs(prj, t, prm, ins)}
    for t, prm, ins in (("TomoAlign", dict(tilts=mc.id), [mc.id]), ("TomoReconstruct", dict(tilts=al.id), [al.id]),
                        ("TomoExtract", dict(picks=pk.id, tilts=al.id), [pk.id, al.id])):
        assert need(t, prm, ins) == {mc.name: ["micrographs"]}, t
    assert need("TomoRefine3D", dict(stacks=te.id), [te.id]) == {te.name: ["particles"]}
    assert need("TomoReconstructParticle", dict(stacks=tr.id), [tr.id]) == {te.name: ["particles"]}
    assert need("TomoCtfRefine", dict(stacks=tr.id), [tr.id]) == {te.name: ["particles"], mc.name: ["micrographs"]}
    with pytest.raises(ValueError, match="Run it again first"):
        clearing.refuse_cleared_inputs(prj, "TomoRefine3D", {"stacks": te.id}, [te.id])


def test_one_clearing_at_a_time_across_processes(tmp_path):
    """clear / restore / run_again / empty_trash take the project's clearing lock (an flock, every process): while
    another process holds it (a dashboard tab, the api, MCP), a clear waits and then checks the job again."""
    import subprocess
    import sys
    import threading
    prj, J = build(str(tmp_path))
    lock = os.path.join(prj.root, clearing.LOCK)
    holder = subprocess.Popen([sys.executable, "-c", "import os, sys, time\nfrom celeris import flocks as fcntl\n"
                               f"fd = os.open({lock!r}, os.O_RDWR | os.O_CREAT)\nfcntl.flock(fd, fcntl.LOCK_EX)\n"
                               "print('held', flush=True)\nsys.stdin.readline()\n"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "held"
    out = {}
    def run():
        try:
            out["r"] = clearing.clear(prj, [J["rf"].id], confirm=3, log=lambda *a: None)
        except ValueError as e:
            out["e"] = str(e)
    t = threading.Thread(target=run)
    t.start()
    t.join(1.0)
    assert t.is_alive() and os.path.exists(os.path.join(J["rf"].path, "maps", "map.mrc"))   # waits, nothing moved
    q = prj.new_job("Sharpen", dict(refinement=J["rf"].id), [J["rf"]], "late")              # queued meanwhile
    prj.set_status(q, "queued", {})
    holder.stdin.write("\n")
    holder.stdin.flush()
    holder.wait(10)
    t.join(10)
    assert not t.is_alive() and "hold 0 files to clear now, not 3" in out["e"]          # checked under the lock
    assert os.path.exists(os.path.join(J["rf"].path, "maps", "map.mrc"))


def test_a_clear_or_restore_cut_short(tmp_path, monkeypatch):
    """A clear killed halfway (here after its first file): the journal written before anything moved lists every file,
    the job is marked cleared (cut short) and Restore brings back what moved; a restore killed halfway is completed by
    the next one. Nothing is left in the Trash with the job unmarked."""
    prj, J = build(str(tmp_path))
    rf = J["rf"]
    maps = {n: os.path.join(rf.path, "maps", n) for n in ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc")}
    real, calls = clearing._move, []

    def dies_after(n):
        def move(src, dst):
            if len(calls) == n:
                raise KeyboardInterrupt("killed")      # (not an OSError: nothing in clear catches it)
            calls.append(src)
            real(src, dst)
        return move
    monkeypatch.setattr(clearing, "_move", dies_after(1))
    with pytest.raises(KeyboardInterrupt):
        clearing.clear(prj, [rf.id], confirm=3, log=lambda *a: None)
    j = prj.job(rf.id)
    assert clearing.state(j) == "cleared" and j.params["cleared"]["state"] == "clearing"
    assert sum(os.path.exists(p) for p in maps.values()) == 2
    st_ = clearing.job_state(prj, rf.id)
    assert st_["interrupted"] and st_["restorable"]
    assert any(e["name"] == j.params["cleared"]["tag"] and e["what"] == "cleared files" for e in clearing.trash_entries(prj))
    with pytest.raises(ValueError, match="Run it again first"):                # its readers wait as for any clear
        clearing.refuse_cleared_inputs(prj, "Sharpen", {"refinement": rf.id}, [rf.id])
    monkeypatch.setattr(clearing, "_move", real)
    r = clearing.restore(prj, rf.id, log=lambda *a: None)
    assert r["restored"] == 1 and r["already_there"] == 2 and not r["failed"]
    assert all(os.path.getsize(p) == 80_000 for p in maps.values()) and clearing.state(prj.job(rf.id)) is None
    # a restore cut short: the next restore completes it
    clearing.clear(prj, [rf.id], confirm=3, log=lambda *a: None)
    calls.clear()
    monkeypatch.setattr(clearing, "_move", dies_after(1))
    with pytest.raises(KeyboardInterrupt):
        clearing.restore(prj, rf.id, log=lambda *a: None)
    monkeypatch.setattr(clearing, "_move", real)
    assert clearing.state(prj.job(rf.id)) == "cleared"
    r = clearing.restore(prj, rf.id, log=lambda *a: None)
    assert r["restored"] == 2 and r["already_there"] == 1 and clearing.state(prj.job(rf.id)) is None
    assert all(os.path.getsize(p) == 80_000 for p in maps.values())
    assert not os.listdir(os.path.join(prj.root, clearing.TRASH))


def test_run_the_chain_again_all_or_nothing(tmp_path, monkeypatch):
    """run_again(chain=True): every job of the chain is made ready first and queued only when all were; a step that
    fails puts back the ones before it (parameters, an earlier run moved to the Trash, a new job) and says "nothing
    was queued"."""
    from celeris import scheduler
    from celeris.project import Project as P
    prj, J = build(str(tmp_path))
    ex, rf, sh = J["ex"], J["rf"], J["sh"]
    clearing.clear(prj, [ex.id], confirm=2, log=lambda *a: None)
    clearing.clear(prj, [rf.id, sh.id], confirm=4, log=lambda *a: None)
    before = {k.id: (prj.job(k.id).status, prj.job(k.id).params) for k in (ex, rf, sh)}
    files_rf = sorted(os.listdir(rf.path))
    real, n = P.clear_run, []

    def second_fails(self, ref, reason=""):
        n.append(ref)
        if len(n) == 2:
            raise OSError("disk full (test)")
        return real(self, ref, reason=reason)
    monkeypatch.setattr(P, "clear_run", second_fails)
    with pytest.raises(ValueError, match="nothing was queued"):
        clearing.run_again(prj, sh.id, chain=True, confirm=True, log=lambda *a: None)    # Extract, Refine3D, Sharpen
    for k in (ex, rf, sh):
        assert (prj.job(k.id).status, prj.job(k.id).params) == before[k.id], k.name
    assert sorted(os.listdir(rf.path)) == files_rf and len(prj.table(rf, "particles").read()["uid"]) == 10
    assert not [e for e in clearing.trash_entries(prj) if e["what"] == "an earlier run"]
    # a new job (as_new) that cannot be made: the inputs marked before it are put back too
    monkeypatch.setattr(P, "clear_run", real)
    c3 = prj.new_job("Class3D", dict(particles=ex.id), [ex], "c3")
    _file(os.path.join(c3.path, "maps", "class01_map.mrc"), 30_000)
    prj.set_status(c3, "finished", {})
    sel = prj.new_job("Select", dict(source=c3.id, classes=[1]), [c3], "sel")
    prj.set_status(sel, "finished", {})
    clearing.clear(prj, [c3.id], confirm=1, log=lambda *a: None)
    n_jobs = len(prj.jobs())

    def cannot(*a, **k):
        raise ValueError("cannot be made (test)")
    monkeypatch.setattr(scheduler, "queue_rerun", cannot)
    with pytest.raises(ValueError, match="nothing was queued"):
        clearing.run_again(prj, c3.id, chain=True, as_new=True, log=lambda *a: None)
    assert prj.job(ex.id).params == before[ex.id][1] and prj.job(ex.id).status == "finished" and len(prj.jobs()) == n_jobs
    monkeypatch.undo()
    out = clearing.run_again(prj, sh.id, chain=True, confirm=True, log=lambda *a: None)    # nothing fails: all queued
    assert out["queued"] == [ex.name, rf.name, sh.name] and all(prj.job(q).status == "queued" for q in out["queued"])


def test_rebuild_of_a_cleared_job_takes_its_mark_off(tmp_path):
    """A cleared Extract made again by the storage page's / MCP's rebuild (pipeline.rebuild -> finish -> rebuilt), not
    by Run again: once it is no longer purged its clear mark comes off, so the jobs after it are not refused."""
    from celeris import pipeline
    prj, J = build(str(tmp_path))
    ex = J["ex"]
    clearing.clear(prj, [ex.id], confirm=2, log=lambda *a: None)
    assert pipeline.check_rebuild(prj, ex.id).id == ex.id                  # rebuild takes it (purged)
    _file(os.path.join(ex.data_path, "Particles", "m0.mrcs"), 250_000)     # (what the movie pipeline makes again)
    _file(os.path.join(ex.data_path, "Particles", "m1.mrcs"), 150_000)
    prj.update_params(prj.job(ex.id), purged=False)                       # (pipeline.finish: every movie done)
    assert clearing.rebuilt(prj, ex.id)                                     # (then finish calls this)
    ex = prj.job(ex.id)
    assert not ex.params.get("purged") and clearing.state(ex) is None and "cleared" not in ex.params
    assert ex.params["rebuilt_after_clear"]["check"]["exact_uids"]
    clearing.refuse_cleared_inputs(prj, "Class2D", {"particles": ex.id}, [ex.id])          # not refused
