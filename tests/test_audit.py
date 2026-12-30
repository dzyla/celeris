# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The audit trail, checksums and finalised records (audit.py, integrity.py, records.py, audit_api.py; docs/audit-trail.md):
every action type writes one entry; the hash chain's verify() catches an edited, deleted or reordered entry, and the
anchors a cut tail or a rewritten chain; several processes append to one chain; the background hasher, resumable, and the
check that re-reads files; finalise / sign / second-person review / supersede; cluster ingest of node-side events; a
project made before the trail opens unchanged with no invented history; the API, CLI and dashboard endpoints. CPU only.

    CELERIS_DEVICE=cpu pytest -q tests/test_audit.py
"""
import contextlib
import json
import multiprocessing as mp
import os
import sqlite3
import shutil
import stat
import subprocess
import sys
import time

import numpy as np
import pytest

from celeris import audit, integrity, records
from celeris.project import Project

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


@pytest.fixture(autouse=True)
def _no_background(monkeypatch):
    monkeypatch.setattr(audit, "_default", dict(frontend="python"))      # (a test's dashboard sets the process's)
    monkeypatch.setenv("CELERIS_AUDIT_HASH", "off")
    monkeypatch.delenv("CELERIS_WEB_PASSWORD", raising=False)
    monkeypatch.delenv("CELERIS_WEB_PASSWORD_FILE", raising=False)
    monkeypatch.delenv("CELERIS_AUDIT_ANCHOR_DIR", raising=False)


def _count(prj, action):
    with prj._db() as c:
        return c.execute("SELECT COUNT(*) FROM audit WHERE action=?", (action,)).fetchone()[0]


def _file(path, data=b"x" * 1000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def _mrc(path, n=16, apix=2.0):
    from celeris.maputil import write_mrc
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rng = np.random.default_rng(0)
    write_mrc(path, rng.normal(size=(n, n, n)).astype(np.float32), apix)
    return path


def _finished(prj, type_="Sharpen", label="", params=None, inputs=(), files=("maps/j_map.mrc",)):
    j = prj.new_job(type_, dict(params or {}), list(inputs), label)
    for f in files:
        _file(os.path.join(j.path, f), os.urandom(512))
    prj.set_status(j, "finished", dict(resolution_a=4.0))
    return prj.job(j.id)


# ------------------------------------------------------------------------------------------------------- each action
def _importmap(prj, tmp):
    from celeris.scheduler import queue_job, run_job
    src = _mrc(os.path.join(str(tmp), "outside", "emd.mrc"))
    j = queue_job(prj, "ImportMap", {}, dict(path=src, apix=2.0))
    run_job(prj, j, log=lambda *a: None)
    return prj.job(j.id), src


def _status(to):
    def f(prj, tmp):
        j = prj.new_job("Sharpen", {}, [], "")
        if to != "queued":
            prj.set_status(j, "queued")
        prj.set_status(j, to, dict(error="boom") if to in ("failed", "cancelled") else {})
    return f


def _t_made(prj, tmp):
    prj.new_job("Sharpen", dict(b=1), [], "lbl")


def _t_started(prj, tmp):
    _importmap(prj, tmp)


def _t_settings(prj, tmp):
    from celeris.scheduler import change_settings, queue_job
    src = _mrc(os.path.join(str(tmp), "outside", "emd.mrc"))
    j = queue_job(prj, "ImportMap", {}, dict(path=src, apix=2.0))
    change_settings(prj, j, dict(apix=2.5))


def _t_inputs(prj, tmp):
    from celeris.scheduler import change_inputs, queue_job
    a, _ = _importmap(prj, tmp)
    b, _ = _importmap(prj, tmp)
    m = queue_job(prj, "MaskCreate", {"map": a.id}, {})
    change_inputs(prj, m, {"map": b.id})


def _t_lane(prj, tmp):
    from celeris.scheduler import change_lane
    j = prj.new_job("Sharpen", {}, [], "")
    prj.set_status(j, "queued")
    change_lane(prj, j, "local")


def _t_gpu(prj, tmp):
    from celeris.scheduler import change_gpu_params
    j = prj.new_job("Sharpen", {}, [], "")
    prj.set_status(j, "queued")
    change_gpu_params(prj, j, dict(jobs_per_gpu=2))


def _t_renamed(prj, tmp):
    j = _finished(prj)
    prj.rename(j, "newname")


def _t_summary(prj, tmp):
    j = _finished(prj)
    prj.write_summary(j, dict(prj.summary_of(j), regrouped=3))
    prj.write_summary(j, dict(prj.summary_of(j)))                       # the same again: no entry


def _t_final(prj, tmp):
    prj.mark_final(_finished(prj), True, "for the paper")


def _t_cleared(prj, tmp):
    from celeris.scheduler import restart_in_place
    j = prj.new_job("Sharpen", {}, [], "")
    prj.set_status(j, "failed", dict(error="x"))
    restart_in_place(prj, j, log=lambda *a: None)


def _t_run_restored(prj, tmp):
    j = prj.new_job("Sharpen", {}, [], "")
    prj.set_status(j, "failed", dict(error="x"))
    prj.restore_run(j, prj.clear_run(j))


def _t_deleted(prj, tmp):
    prj.delete_job(_finished(prj))


def _t_tree(prj, tmp):
    a = _finished(prj)
    _finished(prj, inputs=[a.id])
    prj.delete_tree(a, confirm=2)


def _mic_project(prj, tmp):
    from celeris import preprocess as pp
    raw = os.path.join(str(tmp), "raw")
    movies = [_file(os.path.join(raw, f"m{i}.tif"), os.urandom(2048)) for i in range(2)]
    imp = prj.import_movies(movies)
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "syn")
    mids = [int(m) for m in prj.movies()["id"]]
    for m in mids:
        p = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
        _file(p, b"\0" * 4096)
        prj.add_micrograph(mc, m, p, 1.0, (100, 100), pp.CTFFit(15000.0, 15000.0, 0.0, 5.0, 0.1, {}), meta={})
    prj.set_status(mc, "finished", {})
    return imp, mc, mids, movies


def _t_purged(prj, tmp):
    _, mc, _, _ = _mic_project(prj, tmp)
    prj.purge(mc)


def _t_space_cleared(prj, tmp):
    from celeris import clearing
    j = _finished(prj)
    clearing.clear(prj, [j.id], clearing.plan(prj, [j.id])["files"], log=lambda *a: None)
    return j


def _t_clear_restored(prj, tmp):
    from celeris import clearing
    clearing.restore(prj, _t_space_cleared(prj, tmp).id, log=lambda *a: None)


def _t_trash_emptied(prj, tmp):
    from celeris import clearing
    _t_space_cleared(prj, tmp)
    clearing.empty_trash(prj, len(clearing.trash_entries(prj)), log=lambda *a: None)


def _t_storage_claimed(prj, tmp):
    from celeris import storage
    storage.claim_storage(prj, storage.claim_plan(prj)["to_mark"])


def _t_storage_forgot(prj, tmp):
    import json
    from celeris import storage
    pj = os.path.join(prj.root, "project.json")
    d = json.load(open(pj, encoding="utf-8"))
    gone = os.path.join(str(tmp), "unmounted_disk", "old_place")       # (its folder above missing: not reachable)
    d[storage.EARLIER_KEY] = [gone]
    json.dump(d, open(pj, "w", encoding="utf-8"))
    storage.forget_earlier(prj, [gone])


def _t_caches(prj, tmp):
    from celeris import storage
    j = _finished(prj)
    _file(os.path.join(j.data_path, "Preview", "a.png"))
    storage.clear_caches(prj, None)


def _quarantine(prj, tmp):
    from celeris import storage
    _, mc, mids, _ = _mic_project(prj, tmp)
    storage.quarantine(prj, mids[:1], "q1", confirm=1, log=lambda *a: None)
    return storage


def _t_quarantined(prj, tmp):
    _quarantine(prj, tmp)


def _t_restored(prj, tmp):
    _quarantine(prj, tmp).restore(prj, "q1", log=lambda *a: None)


def _t_emptied(prj, tmp):
    from celeris import storage
    storage_ = _quarantine(prj, tmp)
    held = [r for r in storage.purged_rows(prj, "q1") if r["kind"] != "none"]
    storage_.empty_quarantine(prj, "q1", confirm=len(held), log=lambda *a: None)


def _t_threshold(prj, tmp):
    from celeris import pickthreshold as pt
    imp, mc, mids, _ = _mic_project(prj, tmp)
    pk = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=60.0), [mc], "p")
    for m in mids:
        prj.add_picks(pk, m, dict(xy_a=np.array([[100.0, 100.0], [300.0, 300.0]]), score=np.array([1.0, 0.2])),
                      np.ones(2, bool), 0.0)
    prj.set_status(pk, "finished", {})
    pt.set_threshold(prj, pk, 0.5)


def _waiting(prj, type_):
    j = prj.new_job(type_, {}, [], "")
    prj.set_status(j, "waiting", dict(waiting="you"))
    return j


def _t_review_confirm(prj, tmp, monkeypatch):
    from celeris import reviewpicks
    j = _waiting(prj, "ReviewPicks")
    monkeypatch.setattr(reviewpicks, "run_reviewpicks", lambda p, jj: dict(picks=5, removed=1))
    reviewpicks.confirm(prj, j)


def _t_review_reopen(prj, tmp, monkeypatch):
    from celeris import reviewpicks
    reviewpicks.reopen(prj, _finished(prj, "ReviewPicks"))


def _t_tomo_review_confirm(prj, tmp, monkeypatch):
    from celeris import tomohandpick
    j = prj.new_job("TomoHandPick", dict(diameter_a=80.0), [], "")
    prj.set_status(j, "waiting", dict(waiting="you"))
    monkeypatch.setattr(tomohandpick, "_finish", lambda p, jj: dict(picks=5, models={"sphere": 1}))
    tomohandpick.confirm(prj, j)


def _t_tomo_review_reopen(prj, tmp, monkeypatch):
    from celeris import tomohandpick
    tomohandpick.reopen(prj, _finished(prj, "TomoHandPick"))


def _t_filaments(prj, tmp, monkeypatch):
    from celeris import filamentpick
    j = _waiting(prj, "FilamentPick")
    monkeypatch.setattr(filamentpick, "run_filamentpick", lambda p, jj: dict(filaments=3))
    filamentpick.confirm(prj, j)


def _t_selection(prj, tmp):
    from celeris.jobs import select_classes
    ex = prj.new_job("Extract", {}, [], "e")
    uid = np.arange(1, 41, dtype=np.int64)
    prj.table(ex, "particles").write(dict(uid=uid), np.zeros(40, np.uint32))
    prj.set_status(ex, "finished", {})
    c = prj.new_job("Class2D", dict(particles=ex.id), [ex], "c")
    prj.table(c, "particles").write(dict(uid=uid, cls=np.arange(40) % 4), np.zeros(40, np.uint32))
    prj.set_status(c, "finished", {})
    select_classes(prj, c, [1, 2])


def _t_curate_confirm(prj, tmp, monkeypatch):
    from celeris import curate
    j = _waiting(prj, "Curate")
    monkeypatch.setattr(curate, "run_curate", lambda p, jj: dict(accepted=3, rejected=1))
    curate.confirm(prj, j)


def _t_curate_reopen(prj, tmp, monkeypatch):
    from celeris import curate
    curate.reopen(prj, _finished(prj, "Curate"))


def _t_curate_limits(prj, tmp, monkeypatch):
    from celeris import curate
    j = _finished(prj, "Curate")
    prj.update_params(j, live=True)
    monkeypatch.setattr(curate, "_judged", lambda p, jj, lim=None, figure=True: dict(micrographs=1, accepted=1))
    monkeypatch.setattr(curate, "review", lambda p, jj: {})
    curate.set_live_settings(prj, j, dict(max_ctf_fit_a=6.0))


def _t_mask(prj, tmp, monkeypatch):
    from celeris import maskedit
    a, _ = _importmap(prj, tmp)

    class Ed:
        ref = a.id

        def job_settings(self, s):
            return dict(local_res_mask="off")
    monkeypatch.setattr(maskedit, "editor", lambda p, ref: Ed())
    monkeypatch.setattr(maskedit, "settings_of_params", lambda s: dict(variability=""), raising=False)
    maskedit.save(prj, a.id, {})


def _t_model(prj, tmp, monkeypatch):
    from celeris import modelval, modelzone, scheduler
    src = _finished(prj, "RefineModel")
    monkeypatch.setattr(modelval, "write_cif", lambda path, m, name="": _file(path, b"data_x\n"))
    monkeypatch.setattr(scheduler, "queue_job", lambda p, t, i, s, l="": p.new_job("RefineModel", dict(s), [], l))

    class Atoms:
        n = 10

    class R:
        def to_json(self):
            return {}

        def counts(self):
            return {}

    class Eng:
        history = [dict(what="tug")]
        T, T0, restr = Atoms(), Atoms(), R()

        def edited_model(self):
            return None

        def written_model(self):                  # (save_as_job writes the model with its bonded disulfides)
            return None

        def ss_pairs(self):
            return []

        def edit_count(self):
            return len(self.history)

        def changed_atoms(self):
            return [1, 2]
    modelzone.save_as_job(prj, src, Eng())


def _t_job_launched(prj, tmp, monkeypatch):
    from celeris import exemplarjobs, modelval, scheduler
    src = _finished(prj, "RefineModel")
    monkeypatch.setattr(modelval, "write_cif", lambda path, m, name="": _file(path, b"data_x\n"))
    monkeypatch.setattr(scheduler, "queue_job", lambda p, t, i, s, l="": p.new_job(t, dict(s), [], l))
    monkeypatch.setattr(exemplarjobs, "plan", lambda p, j, e, k, rel, given=None: ("ModelValidate", {}, dict(model=rel)))

    class Atoms:
        n = 10

    class Eng:
        pending = live = build_open = None
        T = Atoms()

        def written_model(self):
            return None

        def edit_count(self):
            return 3
    exemplarjobs.launch(prj, src, Eng(), "validate")


def _t_residues_built(prj, tmp, monkeypatch):
    from celeris import modelgrow
    src = _finished(prj, "RefineModel")
    monkeypatch.setattr(modelgrow, "_grow_step_and_close", lambda *a, **k: dict(built=3, stopped=None))
    modelgrow.grow_step(prj, src, None, residue=0)


def _t_movies(prj, tmp):
    _mic_project(prj, tmp)


def _t_files(prj, tmp):
    _importmap(prj, tmp)


def _t_upload(prj, tmp):
    from fastapi.testclient import TestClient
    from celeris import webapp
    c = TestClient(webapp.create(str(tmp / "wd"), prj.root))
    r = c.post("/api/project/upload?kind=model&name=x.pdb", content=b"ATOM\n", headers={"X-Celeris-Project": prj.root})
    assert r.status_code == 200, r.text


def _t_export(prj, tmp):
    from celeris.export import export
    imp, _, _, _ = _mic_project(prj, tmp)
    export(prj, imp, "relion")


def _t_deposition(prj, tmp, monkeypatch):
    from celeris import onedep
    j = _finished(prj)
    f = _file(os.path.join(str(tmp), "map.mrc"), os.urandom(64))
    monkeypatch.setattr(onedep, "plan", lambda *a, **k: dict(
        map=j.name, files=[dict(path=f, type="fsc-xml", name="map.mrc", bytes=64, md5="")], problems=[],
        coordinates=False, dir=str(tmp)))

    class Fake:
        site = "https://deposit.wwpdb.org/deposition"
        tokens = type("T", (), dict(available=lambda self: True))()

        def create_deposition(self, *a, **k):
            return dict(id="D_1", site_url="")

        def upload_file(self, *a, **k):
            return dict(id=1)

        def process(self, *a):
            return dict(status="ok")
    onedep.start(prj, j.id, "a@example.org", "0000-0002-1825-0097", "France", 1.0, client=Fake(), log=lambda *a: None)


def _t_report(prj, tmp):
    from celeris.jobreport import export
    export(prj, _finished(prj), "html", pictures=False)


def _t_update(prj, tmp, monkeypatch):
    from celeris import selfupdate, webapp
    monkeypatch.setattr(selfupdate, "_restart_state", None)
    monkeypatch.setenv(selfupdate.RESTART_ENV, json.dumps(dict(project=prj.root, from_commit="a" * 40,
                                                               to_commit="b" * 40, at=time.time())))
    webapp.create(str(tmp / "wd"), prj.root)
    monkeypatch.setattr(selfupdate, "_restart_state", None)


def _t_restarted(prj, tmp, monkeypatch):
    """The process after a Restart dashboard (selfupdate.begin_restart: restart state kind "restart") writes it."""
    from celeris import selfupdate, webapp
    monkeypatch.setattr(selfupdate, "_restart_state", None)
    monkeypatch.setenv(selfupdate.RESTART_ENV, json.dumps(dict(project=prj.root, kind="restart", from_commit="a" * 40, to_commit="a" * 40,
                                                               at=time.time(), requested_by=dict(name="ana"), files_changed=2)))
    webapp.create(str(tmp / "wd"), prj.root)
    monkeypatch.setattr(selfupdate, "_restart_state", None)
    e = audit.entries(prj, action="dashboard.restarted")[-1]["details"]
    assert e["requested_by"] == dict(name="ana") and e["files_changed"] == 2 and not audit.entries(prj, action="software.updated")


def _t_update_setting(prj, tmp, monkeypatch):
    """The update switches of Project > Compute & storage (selfupdate_api /setting): one entry per change."""
    from fastapi.testclient import TestClient

    from celeris import webapp
    monkeypatch.setenv("CELERIS_LANES", str(tmp / "lanes.yaml"))
    monkeypatch.delenv("CELERIS_UPDATE_REQUESTS", raising=False)
    c = TestClient(webapp.create(str(tmp / "wd"), prj.root))
    webapp.stop_background()
    r = c.post("/api/project/update/setting", json={"requests": True}, headers={"X-Celeris-Update": "1", "X-Celeris-Project": prj.root})
    assert r.status_code == 200, r.text
    e = audit.entries(prj, action="dashboard.update_setting")[-1]["details"]
    assert e["setting"] == "update_requests" and e["on"] is True


def _t_update_refused(prj, tmp, monkeypatch):
    """An update check refused by the administrator's policy (siteconfig updates: off): 403, one entry."""
    import os

    from fastapi.testclient import TestClient

    from celeris import siteconfig, webapp
    f = tmp / "admin" / "celeris.yaml"
    f.parent.mkdir()
    f.write_text("updates: off\n")
    monkeypatch.setattr(siteconfig, "_TEST_PATH", str(f))
    monkeypatch.setattr(siteconfig, "TRUSTED_UIDS", (0, os.getuid()) if hasattr(os, "getuid") else (0,))
    c = TestClient(webapp.create(str(tmp / "wd"), prj.root))
    webapp.stop_background()
    r = c.post("/api/project/update/check", json={}, headers={"X-Celeris-Update": "1", "X-Celeris-Project": prj.root})
    assert r.status_code == 403, r.text
    e = audit.entries(prj, action="software.update_refused")[-1]["details"]
    assert e["asked"] == "check" and e["policy"] == "off"


def _t_checked(prj, tmp):
    _finished(prj)
    integrity.hash_pending(prj)
    integrity.check(prj)


def _t_mismatch(prj, tmp):
    j = _finished(prj)
    integrity.hash_pending(prj)
    _file(os.path.join(j.path, "maps", "j_map.mrc"), b"changed")
    integrity.check(prj)


def _t_completed(prj, tmp):
    m = os.path.join(tmp, "half_written.tif")
    _file(m, b"x" * 500)                           # taken in while still being written
    prj.import_movies([m])
    _file(m, b"x" * 1000)                          # the copy finished
    integrity.completed_after_registration(prj, m)


def _t_finalised(prj, tmp):
    records.finalise(prj, _finished(prj), pdf=False)


def _t_signed(prj, tmp):
    r = records.finalise(prj, _finished(prj), pdf=False)
    records.sign(prj, r["id"], audit.os_user(), "authored")


def _t_review_req(prj, tmp):
    r = records.finalise(prj, _finished(prj), signer=audit.os_user(), pdf=False)
    records.request_review(prj, r["id"], "Second Person")


def _t_superseded(prj, tmp):
    j = _finished(prj)
    records.finalise(prj, j, pdf=False)
    prj.rename(j, "changed")


def _t_ingested(prj, tmp, monkeypatch):
    _node_run(prj, tmp, monkeypatch)


def _t_submitted(prj, tmp, monkeypatch):
    from celeris import cluster, lanes
    monkeypatch.setenv("CELERIS_LANES", str(tmp / "lanes.yaml"))
    lanes.save(prj, dict(name="c", kind="custom", submit="echo 77 # {script}", status="true", cancel="true {id}",
                         job_id=r"(\d+)", parse="simple"))
    j = prj.new_job("MaskCreate", dict(lane=dict(name="c")), [], "x")
    prj.set_status(j, "queued")
    assert [x.id for x in cluster.submit(prj, j, log=lambda *a: None)] == [j.id]


def _t_stop_ack(prj, tmp, monkeypatch):
    from celeris import access, cluster, lanes
    monkeypatch.setenv("CELERIS_LANES", str(tmp / "lanes.yaml"))
    lanes.save(prj, dict(name="c", kind="custom", submit="echo 77 # {script}", status="true", cancel="true {id}",
                         job_id=r"(\d+)", parse="simple"))
    j = prj.new_job("MaskCreate", dict(lane=dict(name="c"), run_device="cluster", cluster_attempt="abc",
                                       **{cluster.STOP_UNCONFIRMED: "the stop could not be confirmed"}), [], "x")
    prj.set_status(j, "cancelled")
    with pytest.raises(cluster.NeedsAck):
        cluster.need_ack(prj, prj.job(j.id))
    with access.acknowledging("stop_unconfirmed"):
        cluster.need_ack(prj, prj.job(j.id))


def _t_exported(prj, tmp):
    audit.export(prj, "csv")


def _t_verified(prj, tmp):
    audit.verify_and_record(prj)


def _t_repaired(prj, tmp):
    from celeris import catalogdb                    # (a damage record on a sound file: repair finds it intact)
    catalogdb.mark_damaged(prj.root, ["a read error"], "test")
    assert catalogdb.repair(prj.root, wait_s=0.5, log=lambda *a: None)["status"] == "intact"


def _t_rebuilt(prj, tmp):
    from celeris import catalogdb
    _finished(prj)
    assert catalogdb.rebuild(prj.root, wait_s=0.5, force=True, log=lambda *a: None)["status"] == "rebuilt"


def _t_copied(prj, tmp):
    from celeris import catalogdb                    # (prj's folder emptied and made a copy of another project)
    src = Project(str(tmp / "src"))
    src.set_status(src.new_job("Import", {}, [], "a"), "finished", {})
    shutil.rmtree(prj.root)
    os.makedirs(prj.root)
    catalogdb.copy_project(src.root, prj.root, log=lambda *a: None)


def _t_copy_made(prj, tmp):
    from celeris import catalogdb
    catalogdb.copy_project(prj.root, str(tmp / "copy"), log=lambda *a: None)


def _two(prj):
    from celeris import users
    users.add_user(prj, "Ana", "ana-secret-1")
    return users, users.add_user(prj, "Ben", "ben-secret-1")


def _t_user_added(prj, tmp):
    from celeris import users
    users.add_user(prj, "Ana", "ana-secret-1")


def _t_user_changed(prj, tmp):
    users, b = _two(prj)
    users.update_user(prj, b["id"], role="viewer")


def _t_user_disabled(prj, tmp):
    users, b = _two(prj)
    users.update_user(prj, b["id"], disabled=True)


def _t_user_enabled(prj, tmp):
    users, b = _two(prj)
    users.update_user(prj, b["id"], disabled=True)
    users.update_user(prj, b["id"], disabled=False)


def _t_password_reset(prj, tmp):
    users, b = _two(prj)
    users.set_password(prj, b["id"], "ben-other-pass-2")


def _t_password_changed(prj, tmp):
    users, b = _two(prj)
    users.set_password(prj, b["id"], "ben-other-pass-2", old="ben-secret-1")


def _t_users_settings(prj, tmp):
    users, _ = _two(prj)
    users.set_settings(prj, session_timeout_min=30)


def _t_users_confirmed(prj, tmp):
    users, _ = _two(prj)
    users.confirm(prj, "as it is")


def _t_handover(prj, tmp, monkeypatch):
    users, _ = _two(prj)
    monkeypatch.setattr(users, "os_account", lambda: "another-account")
    users.handover(prj.root, "Fay", "fay-secret-1")


def _t_lease(prj, tmp):
    from celeris import access
    users, b = _two(prj)
    j = prj.new_job("ReviewPicks", {}, [], "")
    assert access.LEASES.claim(access.lease_key(prj.root, "review", j.id), b)[0]
    assert access.take_over(prj, "review", j.id, users.find(prj.root, "Ana"))["name"] == "Ben"


def _t_dashboard_stopped(prj, tmp_path, monkeypatch):
    """The page's Stop of another dashboard of this account (dashboards.stop_own: proven own only - stood in for)."""
    from fastapi.testclient import TestClient
    from celeris import dashboards, webapp
    monkeypatch.setattr(dashboards, "stop_own", lambda pid, port: (True, ""))
    os.makedirs(tmp_path / "wd", exist_ok=True)
    r = TestClient(webapp.create(str(tmp_path / "wd"), password="acct-pw-123"),            # (the dashboard's own
                   headers={"X-Celeris-Password": "acct-pw-123"}).post(                     # login: the account)
        "/api/dashboards/stop", json=dict(pid=4242, port=8766, open=prj.root))
    assert r.status_code == 200 and r.json() == dict(stopped=4242), r.text


def _t_lane_approved(prj, tmp_path, monkeypatch):
    from celeris import lanes
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "cfg" / "lanes.yaml"))
    with open(os.path.join(prj.root, "project.json"), "w", encoding="utf-8") as f:
        json.dump(dict(lanes=[dict(name="theirs", kind="slurm", setup="module load x")]), f)
    assert [a["name"] for a in lanes.approve(prj)] == ["theirs"]


def _flagged(prj):
    """A finished Refine3D a check flagged (review.py)."""
    j = prj.new_job("Refine3D", {}, [], "flagged")
    prj.set_status(j, "finished", dict(resolution_a=4.0, warnings=[
        "narrow range of views: the map may be wrong - 99% of the particles are in the busiest 10% of directions and "
        "2% are occupied at all"]))
    return prj.job(j.id)


def _t_review_accepted(prj, tmp):
    from celeris import review
    review.use_anyway(prj, _flagged(prj))


def _t_review_overridden(prj, tmp):
    from celeris import review
    src = _flagged(prj)
    j = prj.new_job("Sharpen", dict(refine=src.id), [src], "held")
    prj.set_status(j, "queued")
    review.use_anyway(prj, j)


def _t_review_gate(prj, tmp):
    from celeris import review
    review.set_gate(prj, True)                      # (off by default: on is the change)


def _t_quota(prj, tmp):
    from celeris import livequota
    livequota.set_quota(prj, max_gpus=1)


def _t_node(prj, tmp):
    from celeris import livebranch, livesession
    with livesession._locked(prj):                       # a session holding one Live node, written as the page does
        d = livesession.load(prj)
        livebranch._all(d)["b1"] = dict(id="b1", type="Sharpen", label="", settings={}, inputs={}, state="running",
                                        trigger=livebranch.default_trigger("Sharpen"), jobs=[])
        livesession.save(prj, d)
    livebranch.set_state(prj, "b1", "paused")


def _t_stage(prj, tmp):
    from celeris import livesession
    livesession.set_stage(prj, "class2d", options=dict(min_particles=1000))


def _t_session(prj, tmp):
    from celeris import livesession
    livesession.configure(prj, rounds="parallel")


def _t_stream(prj, tmp, monkeypatch):
    from celeris import livestream
    j = prj.new_job("Extract", {}, [], "ex")
    monkeypatch.setattr(livestream, "preview", lambda project, stage, settings: dict(
        job=j.id, changed={"box_px": [200, 256]}, done=12, recut=False))   # (a setting Extract has: apply checks it)
    monkeypatch.setattr(livestream, "_every_item_again", lambda *a: dict(catchup=99, catchup_name="099_x"))
    livestream.apply(prj, "extract", {"box_px": 256}, "again")


def _t_fsc_refreshed(prj, tmp):
    import importlib.util
    spec = importlib.util.spec_from_file_location("_trd", os.path.join(os.path.dirname(__file__), "test_refreshdiag.py"))
    trd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trd)
    from celeris import refreshdiag
    _, job, _ = trd._fsc_job(tmp, k_end=10, P=prj)
    refreshdiag.refresh(prj, job.id, log=lambda *_: None, only_fsc=True)
    return job


def _t_fsc_undone(prj, tmp):
    from celeris import refreshdiag
    job = _t_fsc_refreshed(prj, tmp)
    refreshdiag.undo_fsc(prj, job.id, log=lambda *_: None)


def _t_redrawn(prj, tmp):
    import test_redraw
    from celeris import redraw
    job = test_redraw.old_job(prj)
    assert redraw.redraw(prj, job.id, log=lambda *_: None)["drawn"]
    return job


def _t_redraw_undone(prj, tmp):
    from celeris import redraw
    assert redraw.undo(prj, _t_redrawn(prj, tmp).id, log=lambda *_: None)["restored"]


TRIGGERS = {
    "job.figures_redrawn": _t_redrawn, "job.figures_redraw_undone": _t_redraw_undone,
    "job.made": _t_made, "job.queued": _status("queued"), "job.waiting": _status("waiting"),
    "job.running": _status("running"), "job.finished": _status("finished"), "job.failed": _status("failed"),
    "job.cancelled": _status("cancelled"), "job.started": _t_started, "job.settings_changed": _t_settings,
    "job.inputs_changed": _t_inputs, "job.lane_changed": _t_lane, "job.gpu_params_changed": _t_gpu,
    "job.renamed": _t_renamed, "job.summary_changed": _t_summary, "job.fsc_refreshed": _t_fsc_refreshed, "job.fsc_refresh_undone": _t_fsc_undone, "job.marked_final": _t_final, "job.run_cleared": _t_cleared, "job.run_restored": _t_run_restored,
    "job.deleted": _t_deleted,
    "job.tree_deleted": _t_tree, "data.purged": _t_purged, "data.caches_cleared": _t_caches,
    "data.quarantined": _t_quarantined, "data.restored": _t_restored, "data.quarantine_emptied": _t_emptied,
    "data.cleared": _t_space_cleared, "data.clear_restored": _t_clear_restored, "data.trash_emptied": _t_trash_emptied,
    "data.storage_claimed": _t_storage_claimed, "data.storage_forgot_root": _t_storage_forgot,
    "picks.threshold_changed": _t_threshold, "picks.review_confirmed": _t_review_confirm,
    "picks.review_reopened": _t_review_reopen, "picks.tomo_review_confirmed": _t_tomo_review_confirm,
    "picks.tomo_review_reopened": _t_tomo_review_reopen, "filaments.confirmed": _t_filaments, "selection.made": _t_selection,
    "curation.confirmed": _t_curate_confirm, "curation.reopened": _t_curate_reopen,
    "curation.limits_changed": _t_curate_limits, "mask.saved": _t_mask,
    "model.edits_saved": _t_model, "model.job_launched": _t_job_launched, "model.residues_built": _t_residues_built, "import.movies": _t_movies, "import.files": _t_files, "import.upload": _t_upload,
    "export.files": _t_export, "report.exported": _t_report, "deposition.started": _t_deposition, "software.updated": _t_update,
    "dashboard.stopped": _t_dashboard_stopped, "dashboard.restarted": _t_restarted, "dashboard.update_setting": _t_update_setting, "software.update_refused": _t_update_refused,
    "integrity.checked": _t_checked, "file.mismatch": _t_mismatch,
    "file.completed_after_registration": _t_completed, "record.finalised": _t_finalised,
    "record.signed": _t_signed, "record.review_requested": _t_review_req, "record.superseded": _t_superseded,
    "cluster.submitted": _t_submitted, "cluster.ingested": _t_ingested, "cluster.stop_acknowledged": _t_stop_ack,
    "audit.exported": _t_exported, "audit.verified": _t_verified,
    "catalog.repaired": _t_repaired, "catalog.rebuilt": _t_rebuilt,
    "project.copied": _t_copied, "project.copy_made": _t_copy_made,
    "user.added": _t_user_added, "user.changed": _t_user_changed, "user.disabled": _t_user_disabled,
    "user.enabled": _t_user_enabled, "user.password_reset": _t_password_reset, "user.password_changed": _t_password_changed,
    "users.settings_changed": _t_users_settings, "users.confirmed": _t_users_confirmed, "project.handover": _t_handover,
    "lease.taken_over": _t_lease, "lane.approved": _t_lane_approved,
    "review.accepted": _t_review_accepted, "review.overridden": _t_review_overridden,
    "review.gate_changed": _t_review_gate, "live.quota_changed": _t_quota, "live.node_changed": _t_node, "live.stream_changed": _t_stream,
    "live.stage_changed": _t_stage, "live.session_changed": _t_session,
}


def test_every_action_has_a_trigger():
    assert set(audit.ACTIONS) - {"project.created", "audit.started"} == set(TRIGGERS)


@pytest.mark.parametrize("action", sorted(TRIGGERS))
def test_each_action_writes_one_entry(action, tmp_path, monkeypatch):
    prj = Project(str(tmp_path / "prj"))
    before = _count(prj, action)
    fn = TRIGGERS[action]
    if "monkeypatch" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
        fn(prj, tmp_path, monkeypatch)
    else:
        fn(prj, tmp_path)
    assert _count(prj, action) == before + 1, [(e["action"], e["details"]) for e in audit.entries(prj)]
    e = audit.entries(prj, action=action)[-1]
    assert e["actor"]["user"] == audit.os_user() and e["actor"]["host"] and e["actor"]["frontend"]
    assert e["utc"].endswith("Z")
    assert audit.verify(prj)["ok"]


def test_started_records_the_environment(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    j, src = _importmap(prj, tmp_path)
    e = audit.entries(prj, job=j, action="job.started")[0]["details"]
    assert e["host"] and e["pid"] and "gpus" in e and e["params"]["path"] == src
    assert set(e["code"]) >= {"version", "commit", "dirty", "python", "torch"}
    made = audit.entries(prj, job=j, action="job.made")[0]["details"]
    assert made["type"] == "ImportMap" and made["params"]["path"] == src
    # the outside map it read: registered as an input, hashed by the hasher; its result maps as outputs
    assert any(f["role"] == "input" and f["path"] == src for f in integrity.files(prj, j))
    assert any(f["role"] == "output" and f["path"].endswith(".mrc") for f in integrity.files(prj, j))
    integrity.hash_pending(prj)
    assert integrity.status(prj, j)["state"] == "ok"


def test_settings_change_diff_and_who(tmp_path):
    from celeris.scheduler import change_settings, queue_job
    prj = Project(str(tmp_path / "prj"))
    src = _mrc(str(tmp_path / "o" / "a.mrc"))
    j = queue_job(prj, "ImportMap", {}, dict(path=src, apix=2.0))
    with audit.acting(frontend="dashboard", login="ana", client="192.0.2.3"):
        change_settings(prj, j, dict(apix=2.5))
    e = audit.entries(prj, action="job.settings_changed")[0]
    assert e["details"]["changed"]["apix"] == [2.0, 2.5]
    assert e["actor"]["login"] == "ana" and e["actor"]["frontend"] == "dashboard" and e["actor"]["client"] == "192.0.2.3"
    assert audit.entries(prj, user="ana")[0]["seq"] == e["seq"]


# ------------------------------------------------------------------------------------------------------- the chain
def _chain(tmp_path, n=8):
    prj = Project(str(tmp_path / "prj"))
    for i in range(n):
        audit.record(prj, "audit.exported", None, i=i)
    assert audit.verify(prj)["ok"]
    return prj


def _sql(prj, q, *a):
    c = sqlite3.connect(prj.db_path)
    c.execute(q, a)
    c.commit()
    c.close()


def test_verify_catches_an_edit(tmp_path):
    prj = _chain(tmp_path)
    _sql(prj, "UPDATE audit SET details='{\"i\":99}' WHERE seq=4")
    v = audit.verify(prj)
    assert not v["ok"] and [p["seq"] for p in v["problems"]] == [4]
    prj = _chain(tmp_path / "b")
    _sql(prj, "UPDATE audit SET actor=json_set(actor, '$.user', 'mallory') WHERE seq=3")
    assert [p["seq"] for p in audit.verify(prj)["problems"]] == [3]


def test_verify_catches_a_delete_and_a_reorder(tmp_path):
    prj = _chain(tmp_path)
    _sql(prj, "DELETE FROM audit WHERE seq=5")
    v = audit.verify(prj)
    assert not v["ok"] and any("missing" in p["problem"] for p in v["problems"])
    prj = _chain(tmp_path / "b")
    c = sqlite3.connect(prj.db_path)                 # swap the contents of 3 and 4 (each keeps its own hash and prev)
    r3 = c.execute("SELECT t, action, job_id, actor, details, ext_key, prev, hash FROM audit WHERE seq=3").fetchone()
    r4 = c.execute("SELECT t, action, job_id, actor, details, ext_key, prev, hash FROM audit WHERE seq=4").fetchone()
    for seq, r in ((3, r4), (4, r3)):
        c.execute("UPDATE audit SET t=?, action=?, job_id=?, actor=?, details=?, ext_key=?, prev=?, hash=? WHERE seq=?",
                  (*r, seq))
    c.commit()
    c.close()
    v = audit.verify(prj)
    assert not v["ok"] and {p["seq"] for p in v["problems"]} >= {3, 4}


def test_anchors_catch_a_cut_tail_and_a_rewrite(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_AUDIT_ANCHOR_DIR", str(tmp_path / "worm"))
    prj = _chain(tmp_path)
    audit.anchor(prj, why="test")
    assert os.path.exists(audit.anchor_files(prj)[1])
    _sql(prj, "DELETE FROM audit WHERE seq >= (SELECT MAX(seq) - 1 FROM audit)")     # the newest two: chain still valid
    v = audit.verify(prj)
    assert not v["ok"] and v["anchors"]["bad"] and not v["problems"]
    # a rewrite from entry 2 on, every hash recomputed: the chain reads valid, the anchors do not
    prj = _chain(tmp_path / "b")
    audit.anchor(prj)
    c = sqlite3.connect(prj.db_path)
    rows = c.execute("SELECT seq, t, action, job_id, actor, details, ext_key FROM audit ORDER BY seq").fetchall()
    prev = audit.GENESIS
    for seq, t, a, j, ac, d, x in rows:
        d = d.replace('"i":3', '"i":33')
        h = audit.entry_hash(prev, seq, t, a, j, ac, d, x)
        c.execute("UPDATE audit SET details=?, prev=?, hash=? WHERE seq=?", (d, prev, h, seq))
        prev = h
    c.commit()
    c.close()
    v = audit.verify(prj)
    assert not v["problems"] and not v["ok"] and v["anchors"]["bad"]


def _writer(root, k, n):
    from celeris import audit as a
    from celeris.project import Project as P
    p = P(root)
    for i in range(n):
        a.record(p, "audit.exported", None, writer=k, i=i)
        j = p.new_job("Sharpen", {}, [], f"w{k}")
        p.set_status(j, "queued")


def test_concurrent_writers(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_writer, args=(prj.root, k, 15)) for k in range(4)]
    for p in ps:
        p.start()
    end = time.monotonic() + 900                    # (seconds on a local disk; GPFS: 90-240 s, its commits slow)
    for p in ps:
        p.join(max(1.0, end - time.monotonic()))
        assert p.exitcode == 0
    v = audit.verify(prj)
    assert v["ok"], v["problems"][:5]
    assert _count(prj, "audit.exported") == 60 and _count(prj, "job.made") == 60 and _count(prj, "job.queued") == 60
    with prj._db() as c:
        seqs = [r[0] for r in c.execute("SELECT seq FROM audit ORDER BY seq")]
    assert seqs == list(range(1, len(seqs) + 1))


# ------------------------------------------------------------------------------------------------------- old projects
def test_a_project_made_before_the_trail_opens_unchanged(tmp_path):
    from celeris.project import SCHEMA
    root = tmp_path / "old"
    (root / "jobs" / "001_sharpen").mkdir(parents=True)
    c = sqlite3.connect(root / "project.db")
    c.executescript(SCHEMA)
    c.execute("INSERT INTO jobs VALUES (1, 'Sharpen', '001_sharpen', '', '{}', '[]', 'finished', 1.0, 1.0)")
    c.commit()
    c.close()
    (root / "project.json").write_text(json.dumps(dict(name="old")), encoding="utf-8")
    prj = Project(str(root))
    assert prj.job(1).status == "finished" and len(prj.jobs()) == 1
    rows = audit.entries(prj)
    assert [e["action"] for e in rows] == ["audit.started"]
    assert rows[0]["details"]["jobs_before"] == 1 and rows[0]["job_id"] is None
    Project(str(root))                                 # opened again: no second start
    assert len(audit.entries(prj)) == 1
    assert integrity.status(prj)["state"] == "none"   # no checksums invented for the old job either
    j = prj.new_job("Sharpen", {}, [], "")
    assert [e["action"] for e in audit.entries(prj)] == ["audit.started", "job.made"] and audit.verify(prj)["ok"]
    assert j.id == 2


def test_new_project_starts_with_project_created(tmp_path):
    prj = Project(str(tmp_path / "new"))
    assert [e["action"] for e in audit.entries(prj)] == ["project.created"]


# ------------------------------------------------------------------------------------------------------- checksums
def test_hasher_resumes_and_check_finds_changes(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    j = _finished(prj, files=[f"maps/m{i}.mrc" for i in range(5)])
    assert integrity.status(prj, j)["counts"] == {"pending": 6}               # 5 maps + summary.json
    r = integrity.hash_pending(prj, limit=2)                                   # stopped after two ...
    assert r["hashed"] == 2 and r["left"] == 4
    r = integrity.hash_pending(prj)                                            # ... carries on with the rest
    assert r["hashed"] == 4 and r["left"] == 0 and integrity.status(prj, j)["state"] == "ok"
    rows = {f["path"]: f for f in integrity.files(prj, j)}
    p = os.path.join(j.path, "maps", "m1.mrc")
    import hashlib
    assert rows[prj.rel(p)]["sha256"] == hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert integrity.check(prj)["mismatch"] == 0
    with open(p, "r+b") as f:                                                  # same size, other bytes
        b0 = f.read(1)
        f.seek(0)
        f.write(bytes([b0[0] ^ 0xFF]))                                         # (a fixed byte equals the random one 1 time in 256)
    os.remove(os.path.join(j.path, "maps", "m2.mrc"))
    r = integrity.check(prj, j)
    assert r["mismatch"] == 1 and r["missing"] == 1
    st = integrity.status(prj, j)
    assert st["state"] == "problems" and {x["status"] for x in st["problems"]} == {"mismatch", "missing"}
    assert _count(prj, "file.mismatch") == 1                                   # one entry for the job


def test_rewritten_summary_keeps_a_recorded_mismatch(tmp_path):
    """A finished job's summary written again by Celeris follows its checksum row (pending a new SHA-256) only from a
    good state; a recorded mismatch (the evidence of a change by hand) and trashed / purged rows stay as they were."""
    prj = Project(str(tmp_path / "prj"))
    j = _finished(prj)
    integrity.hash_pending(prj)
    p = os.path.join(j.path, "summary.json")
    key = prj.rel(p)
    row = lambda: next(f for f in integrity.files(prj, j) if f["path"] == key)   # noqa: E731
    assert row()["status"] == "done"
    prj.write_summary(j, dict(prj.summary_of(j), regrouped=1))                 # by Celeris: pending again, then done
    assert row()["status"] == "pending"
    integrity.hash_pending(prj)
    assert row()["status"] == "done"
    with open(p, "a", encoding="utf-8") as f:                                                    # by hand: found by check
        f.write(" ")
    assert integrity.check(prj, j)["mismatch"] == 1 and row()["status"] == "mismatch"
    sha = row()["sha256"]
    prj.write_summary(j, dict(prj.summary_of(j), regrouped=2))
    assert row()["status"] == "mismatch" and row()["sha256"] == sha
    with prj._db() as c:
        c.execute("UPDATE files SET status='trashed' WHERE path=?", (key,))
    prj.write_summary(j, dict(prj.summary_of(j), regrouped=3))
    assert row()["status"] == "trashed"


def test_movies_registered_at_once_hashed_later(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    imp, _, _, movies = _mic_project(prj, tmp_path)
    rows = integrity.files(prj, imp, role="input")
    assert {r["path"] for r in rows} == set(movies) and all(r["size"] == 2048 and r["status"] == "pending" for r in rows)
    with open(movies[0], "ab") as f:                       # changed after import, before it was hashed
        f.write(b"more")
    integrity.hash_pending(prj)
    st = {r["path"]: r["status"] for r in integrity.files(prj, imp, role="input")}
    assert st[movies[0]] == "mismatch" and st[movies[1]] == "done"


def test_background_hasher_process(tmp_path, monkeypatch):
    prj = Project(str(tmp_path / "prj"))
    _finished(prj, files=[f"maps/m{i}.mrc" for i in range(3)])
    monkeypatch.setenv("CELERIS_AUDIT_HASH", "background")
    assert integrity.maybe_start(prj, force=True)
    t0 = time.time()
    while integrity.status(prj)["counts"].get("pending") and time.time() - t0 < 60:
        time.sleep(0.3)
    assert integrity.status(prj)["state"] == "ok"
    assert not integrity.maybe_start(prj, force=True)        # nothing pending: none started
    assert "hashed 4 files" in open(os.path.join(prj.root, "audit", "hasher.log"), encoding="utf-8").read()


def _waiting_hasher_project(tmp_path):
    """A project with files to hash and a movie job running in this process: a hasher waits for it (yielder)."""
    prj = Project(str(tmp_path / "prj"))
    _finished(prj, files=[f"maps/m{i}.mrc" for i in range(2)])
    m = prj.new_job("MotionCtf", {}, [], "m")
    prj.set_status(m, "running")
    return prj


def _hasher_ends(pid, wait_s):
    t0 = time.time()
    while time.time() - t0 < wait_s:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:                                                  # (ended, not reaped: re-parented to a PID 1 that does
            with open(f"/proc/{pid}/stat") as f:              # not reap - a container's)
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except (OSError, IndexError):
            pass
        try:                                                  # (a child of this process: reaped here)
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return True
        except ChildProcessError:
            pass
        time.sleep(0.2)
    return False


@pytest.mark.skipif(os.name != "posix", reason="the hasher's parent test is POSIX's")
def test_a_hasher_ends_with_the_dashboard_that_started_it(tmp_path, monkeypatch):
    """The hasher waits while a job reading the disk runs (yielder). Started by a process that has ended since (a
    dashboard, or a test whose project has jobs "running" in the pytest process), it waited for as long as those ran:
    hashers of test projects stayed tens of minutes on the test machine. Now it ends with the process that started
    it; the next dashboard starts it again where it stopped."""
    prj = _waiting_hasher_project(tmp_path)
    env = dict(os.environ, CELERIS_AUDIT_HASH="background", PYTHONPATH=REPO)
    code = ("import sys; from celeris import integrity; from celeris.project import Project; seen = []; "
            "P = integrity.subprocess.Popen; integrity.subprocess.Popen = lambda *a, **k: seen.append(P(*a, **k)) "
            "or seen[-1]; p = Project(sys.argv[1]); assert integrity.maybe_start(p, force=True); "
            "import os, time; log = os.path.join(p.root, 'audit', 'hasher.log'); t0 = time.time(); "
            "exec('while time.time() - t0 < 30 and \\'waiting: \\' not in open(log).read(): time.sleep(0.2)'); "
            "print(seen[-1].pid, flush=True)")     # (it ends once the hasher waits for the movie job)
    out = subprocess.run([sys.executable, "-c", code, prj.root], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    pid = int(out.stdout.split()[-1])
    try:
        assert _hasher_ends(pid, 30), "the hasher outlived the process that started it"
        log = open(os.path.join(prj.root, "audit", "hasher.log"), encoding="utf-8").read()
        assert "waiting: " in log                                # (it had waited for the job; it ends at once -
        # by its watch on the dashboard, or between reads saying what it did)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, 9)


def test_the_hasher_parent_check_without_reparenting(monkeypatch):
    """Windows has no re-parenting to tell that the dashboard ended: the hasher looks whether the dashboard's pid still
    runs the same process (its start, catalogdb._proc_start - Windows reuses pids soon). The check that path takes,
    on every system: the running parent is there; one with another start, or ended, is gone."""
    from celeris import catalogdb
    me = os.getpid()
    st = catalogdb._proc_start(me)
    monkeypatch.setenv(integrity.PARENT_ENV, str(me))
    monkeypatch.setenv(integrity.PARENT_START_ENV, "" if st is None else str(st))
    assert not integrity._parent_gone(posix=False)
    if st is not None:                                           # (macOS: no start to tell; the pid alone)
        monkeypatch.setenv(integrity.PARENT_START_ENV, str(st) + "1")
        assert integrity._parent_gone(posix=False)               # (the pid of another process now)
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait(30)
    monkeypatch.setenv(integrity.PARENT_ENV, str(gone.pid))
    monkeypatch.setenv(integrity.PARENT_START_ENV, "")
    assert integrity._parent_gone(posix=False)
    monkeypatch.delenv(integrity.PARENT_ENV)
    assert not integrity._parent_gone(posix=False)               # (started by hand: no parent to end with)


def test_windows_liveness_of_a_process_this_account_may_not_open(monkeypatch):
    """On Windows a process that cannot be opened (access denied: another account's, a protected one) or whose wait
    fails was read as ended: a living dashboard looked gone and its hasher stopped. Only "no process with this pid"
    (ERROR_INVALID_PARAMETER) and a finished wait mean ended."""
    import ctypes
    from types import SimpleNamespace
    from celeris.project import is_process_alive
    state = {}
    kernel = SimpleNamespace(OpenProcess=lambda *a: state["handle"], GetLastError=lambda: state["error"],
                             WaitForSingleObject=lambda h, ms: state["wait"], CloseHandle=lambda h: None)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    for handle, error, wait, alive in ((0, 5, None, True), (0, 87, None, False), (7, 0, 0xFFFFFFFF, True),
                                       (7, 0, 0x102, True), (7, 0, 0, False)):
        state.update(handle=handle, error=error, wait=wait)
        assert is_process_alive(4242) is alive, (handle, error, wait)


def test_a_hasher_started_here_is_stopped_with_the_dashboards(tmp_path, monkeypatch):
    """webapp.stop_background (tests/conftest.py after each test) ends the hashers this process started - a test's
    hasher waited for that test's "running" jobs, whose process is the test session's, for the rest of the session."""
    from celeris import webapp_start
    prj = _waiting_hasher_project(tmp_path)
    monkeypatch.setenv("CELERIS_AUDIT_HASH", "background")
    seen, P = [], integrity.subprocess.Popen
    monkeypatch.setattr(integrity.subprocess, "Popen", lambda *a, **k: seen.append(P(*a, **k)) or seen[-1])
    assert integrity.maybe_start(prj, force=True)
    proc = seen[-1]
    time.sleep(1.0)
    assert proc.poll() is None                                   # (waiting for the movie job)
    try:
        webapp_start.stop_background()
        assert proc.wait(15) is not None
    finally:
        if proc.poll() is None:
            proc.kill()


def test_two_starts_keep_every_hasher_to_stop(tmp_path, monkeypatch):
    """Two forced starts before either hasher held the lock each made a process, and the second took the first's
    place in the record: the stop after a test ended only that one, and the other - the one hashing - ran on."""
    prj = Project(str(tmp_path / "prj"))
    _finished(prj)
    monkeypatch.setenv("CELERIS_AUDIT_HASH", "background")
    monkeypatch.setattr(integrity, "_locked", lambda project: False)          # (neither holds the lock yet)
    made = []

    class P:
        pid = 0

        def __init__(self, cmd, **kw):
            self.ended = None
            made.append(self)

        def poll(self):
            return self.ended

        def terminate(self):
            self.ended = -15

        kill = terminate

        def wait(self, timeout=None):
            return self.ended
    monkeypatch.setattr(integrity.subprocess, "Popen", P)
    integrity.maybe_start(prj, force=True)
    integrity.maybe_start(prj, force=True)
    integrity.stop_started()
    assert made and all(p.ended is not None for p in made), [p.ended for p in made]


def test_a_start_that_ends_during_the_stop_is_stopped_too(tmp_path, monkeypatch):
    """stop_started (a test's end, the dashboard's) ran while a start was still in Popen: the process it made was
    recorded after the record had been emptied, and ran on after the stop."""
    prj = Project(str(tmp_path / "prj"))
    _finished(prj)
    monkeypatch.setenv("CELERIS_AUDIT_HASH", "background")
    made = []

    class P:
        pid = 0

        def __init__(self, cmd, **kw):
            self.ended = None
            made.append(self)
            integrity.stop_started()                              # (the stop, while this start is in Popen)

        def poll(self):
            return self.ended

        def terminate(self):
            self.ended = -15

        kill = terminate

        def wait(self, timeout=None):
            return self.ended
    monkeypatch.setattr(integrity.subprocess, "Popen", P)
    integrity.maybe_start(prj, force=True)
    assert made and all(p.ended is not None for p in made)


def test_the_hasher_ends_between_a_status_and_its_audit_flag_never(monkeypatch):
    """The watch on the dashboard ended the process at once - also between a file's "missing" / "mismatch" status
    and its audit flag: the next hasher skipped the row and the event was never recorded. It waits for the pair."""
    import threading
    ended = []
    with integrity._whole:                                       # (a status written, its flag not yet)
        t = threading.Thread(target=integrity._end_with_parent,
                             kwargs=dict(every_s=0.05, gone=lambda: True, end=ended.append), daemon=True)
        t.start()
        time.sleep(0.5)
        assert ended == []
    t.join(5)
    assert ended == [0]
    ended.clear()
    with integrity._whole:                                       # (a catalog that stalls inside the pair: ended anyway)
        integrity._end_with_parent(every_s=0.01, gone=lambda: True, end=ended.append, pair_s=0.2)
    assert ended == [0]


def test_a_start_waiting_for_the_start_lock_during_a_stop_starts_nothing(tmp_path, monkeypatch):
    """A start that waited for the project's start lock behind another read the stop count only once it had the
    lock: a stop_started meanwhile was missed and its process ran on after the stop."""
    import threading
    prj = Project(str(tmp_path / "prj"))
    _finished(prj)
    monkeypatch.setenv("CELERIS_AUDIT_HASH", "background")
    made = []

    class P:
        pid = 0

        def __init__(self, cmd, **kw):
            self.ended = None
            made.append(self)

        def poll(self):
            return self.ended

        def terminate(self):
            self.ended = -15

        kill = terminate

        def wait(self, timeout=None):
            return self.ended
    monkeypatch.setattr(integrity.subprocess, "Popen", P)
    with integrity._procs_guard:
        lk = integrity._start_locks.setdefault(prj.root, threading.Lock())
    with lk:                                                     # (another start of this project, still going)
        t = threading.Thread(target=integrity.maybe_start, args=(prj,), kwargs=dict(force=True))
        t.start()
        time.sleep(0.5)                                          # (waiting for the lock)
        integrity.stop_started()
    t.join(10)
    assert all(p.ended is not None for p in made), made


def test_a_start_during_a_stalled_log_open_is_stopped_with_the_stop(tmp_path, monkeypatch):
    """The stop counter was read just before Popen: a start whose log open stalled across stop_started read the new
    count and its process ran on after the stop."""
    prj = Project(str(tmp_path / "prj"))
    _finished(prj)
    monkeypatch.setenv("CELERIS_AUDIT_HASH", "background")
    made, real_open = [], open

    def stalled_open(path, *a, **kw):
        if str(path).endswith("hasher.log"):
            integrity.stop_started()                              # (the stop, while the log is being opened)
        return real_open(path, *a, **kw)

    class P:
        pid = 0

        def __init__(self, cmd, **kw):
            self.ended = None
            made.append(self)

        def poll(self):
            return self.ended

        def terminate(self):
            self.ended = -15

        kill = terminate

        def wait(self, timeout=None):
            return self.ended
    monkeypatch.setattr(integrity, "open", stalled_open, raising=False)
    monkeypatch.setattr(integrity.subprocess, "Popen", P)
    integrity.maybe_start(prj, force=True)
    assert made and all(p.ended is not None for p in made)


_BLOCKED_HASHER = """
import os, sys, time
from celeris import integrity
root, flag, reading = sys.argv[1:4]
integrity._parent_gone = lambda *a, **k: os.path.exists(flag)
def blocked(*a, **k):                                     # (a read of a stalled file system: it does not come back)
    open(reading, "w").close()
    time.sleep(600)
integrity.sha256_file = blocked
os.environ[integrity.PARENT_ENV] = "1"
sys.exit(integrity.main(["hash", root]))
"""


def test_a_hasher_blocked_in_a_read_ends_when_its_dashboard_has(tmp_path):
    """The hasher looked at its dashboard only between reads: one blocked in a read of a stalled file system held its
    lock after the dashboard had ended, and the next dashboard's hasher could not have it. It watches the dashboard
    in a thread of its own and ends at once."""
    prj = Project(str(tmp_path / "prj"))
    _finished(prj, files=[f"maps/m{i}.mrc" for i in range(2)])
    flag, reading = str(tmp_path / "parent_gone"), str(tmp_path / "reading")
    env = dict(os.environ, CELERIS_AUDIT_HASH="background", PYTHONPATH=REPO, CELERIS_AUDIT_HASH_YIELD="off")
    proc = subprocess.Popen([sys.executable, "-c", _BLOCKED_HASHER, prj.root, flag, reading], env=env)
    try:
        t0 = time.time()
        while not os.path.exists(reading) and time.time() - t0 < 60 and proc.poll() is None:
            time.sleep(0.1)
        assert os.path.exists(reading), "the hasher did not start reading"
        open(flag, "w").close()                                  # (its dashboard has ended)
        proc.wait(15)
        assert not integrity._locked(prj)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(15)


def test_a_hasher_started_while_another_ends_waits_for_its_lock(tmp_path):
    """A hasher started while the one before still held the lock (ending: its dashboard gone, its last read under
    way) ended at once, "another hasher runs", and nothing hashed until the next look. It waits for the lock."""
    from celeris import flocks
    prj = Project(str(tmp_path / "prj"))
    _finished(prj, files=[f"maps/m{i}.mrc" for i in range(2)])
    lock = integrity.lock_path(prj)
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    flocks.flock(fd, flocks.LOCK_EX)                             # (the one before, ending)
    env = dict(os.environ, CELERIS_AUDIT_HASH="background", PYTHONPATH=REPO, CELERIS_AUDIT_HASH_YIELD="off")
    env.pop(integrity.PARENT_ENV, None)
    proc = subprocess.Popen([sys.executable, "-m", "celeris.integrity", "hash", prj.root], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        time.sleep(2.0)
        flocks.flock(fd, flocks.LOCK_UN)
        out = proc.communicate(timeout=90)[0]
    finally:
        os.close(fd)
        if proc.poll() is None:
            proc.kill()
    assert "another hasher runs" not in out and " hashed " in out and " hashed 0 files" not in out, out


def test_background_hasher_started_without_preexec(tmp_path, monkeypatch):
    """The dashboard (many threads) starts the hasher with no preexec_fn (fork-unsafe there): its priority comes from
    `nice -n 19` (and `ionice -c 2 -n 7` on Linux: best effort, never idle - test_hasher_io_classes) in front of the
    command."""
    import shutil
    prj = Project(str(tmp_path / "prj"))
    _finished(prj)
    monkeypatch.setenv("CELERIS_AUDIT_HASH", "background")
    seen = {}

    class P:
        pid = 0

        def __init__(self, cmd, **kw):
            seen.update(cmd=cmd, kw=kw)

        def poll(self):                                       # (ended: integrity.stop_started after the test)
            return 0
    monkeypatch.setattr(integrity.subprocess, "Popen", P)
    assert integrity.maybe_start(prj, force=True)
    assert "preexec_fn" not in seen["kw"], seen["kw"]
    if shutil.which("nice"):
        i = seen["cmd"].index(shutil.which("nice"))
        assert seen["cmd"][i + 1:i + 3] == ["-n", "19"] and seen["cmd"][i + 3] == sys.executable
    if sys.platform.startswith("linux") and shutil.which("ionice"):
        i = seen["cmd"].index(shutil.which("ionice"))
        assert seen["cmd"][i + 1:i + 5] == ["-c", "2", "-n", "7"]


def test_hasher_io_classes(tmp_path):
    """The hasher's file reads in the idle I/O class, its catalog transactions never - also when a dashboard of an
    earlier version started it under `ionice -c 3`. The reason (a workstation's single HDD, mq-deadline, prio_aging_expire 10 s, 4 O_DIRECT
    writers of 1 MiB, a reproduction script): an idle-class 4 KiB read waited
    median 10.2 s / max 21.8 s, a best-effort-7 one 0.18 / 7.2 s; a hasher started idle held the catalog's write lock
    112 s in one `_set` and a writer beside it (an UPDATE every 0.5 s) failed twice on "database is locked"; with this
    change `_set` took 1.8 s median / 3.6 s max, the writer's lock wait <= 2.0 s, 0 failures in 367 writes."""
    import threading
    if integrity.io_class() is None:
        pytest.skip("no ioprio_get here")
    prj = Project(str(tmp_path / "prj"))
    _finished(prj, files=[f"maps/m{i}.mrc" for i in range(3)])
    seen = dict(read=set(), write=set())
    orig_set = integrity._set

    orig_idle = integrity.idle_io

    from contextlib import contextmanager

    @contextmanager
    def idle_io(on=True):                               # each file read: the thread's class while it reads
        with orig_idle(on):
            seen["read"].add(integrity.io_class()[0])
            yield

    def _set(*a, **k):
        seen["write"].add(integrity.io_class()[0])
        return orig_set(*a, **k)

    def run():                                          # (a thread of its own: the test's thread keeps its class)
        if not integrity.set_io_class(integrity.IO_IDLE):
            seen["skip"] = True
            return
        integrity.run_hasher(prj.root)
    integrity._set, integrity.idle_io = _set, idle_io
    try:
        t = threading.Thread(target=run)
        t.start()
        t.join(60)
    finally:
        integrity._set, integrity.idle_io = orig_set, orig_idle
    if seen.get("skip"):
        pytest.skip("ioprio_set refused here")
    assert integrity.status(prj)["state"] == "ok"
    assert seen["read"] == {integrity.IO_IDLE}, seen
    assert seen["write"] and integrity.IO_IDLE not in seen["write"], seen
    before = integrity.io_class()                       # idle_io gives the thread back what it had
    with integrity.idle_io():
        assert integrity.io_class()[0] == integrity.IO_IDLE
    assert integrity.io_class() == before
    with integrity.idle_io(False):
        assert integrity.io_class() == before


def test_idle_io_gives_back_the_class_on_an_older_kernel(monkeypatch):
    """An older kernel (4.18) reads a thread that never set its I/O priority as (none, 4) - IOPRIO_NORM - and refuses
    none with a level, so idle_io's restore set (none, 0) and io_class no longer matched what it read before."""
    state = {}

    def ioprio(name, *args):
        if name == "get":
            return state.get("v", (integrity.IO_NONE << integrity.IOPRIO_CLASS_SHIFT) | 4)
        v = args[0]
        if v >> integrity.IOPRIO_CLASS_SHIFT == integrity.IO_NONE and v & ((1 << integrity.IOPRIO_CLASS_SHIFT) - 1):
            return None                                 # (EINVAL)
        state["v"] = v
        return 0
    monkeypatch.setattr(integrity, "_ioprio", ioprio)
    before = integrity.io_class()
    assert before == (integrity.IO_NONE, 0)
    with integrity.idle_io():
        assert integrity.io_class()[0] == integrity.IO_IDLE
    assert integrity.io_class() == before
    assert integrity.set_io_class(integrity.IO_BE, 7) and integrity.io_class() == (integrity.IO_BE, 7)


def test_hasher_waits_for_movie_jobs(tmp_path, monkeypatch):
    """The background hasher reads nothing while a job of the project that reads movies / particle stacks runs here
    (YIELD_TO; a cluster job reads another disk), and goes on when it ends."""
    import threading
    prj = Project(str(tmp_path / "prj"))
    _finished(prj, files=["maps/m0.mrc"])
    mc = prj.new_job("MotionCtf", {}, [], "busy")
    prj.set_status(mc, "running")
    monkeypatch.setattr(Project, "is_running", lambda self, j: j.status == "running")
    assert integrity.io_jobs(prj) == [mc.name]
    lines = []
    pause = integrity.yielder(prj, lines.append, poll_s=0.05)
    out = {}
    t = threading.Thread(target=lambda: out.update(integrity.hash_pending(prj, pause=pause)))
    t.start()
    time.sleep(0.5)
    assert t.is_alive() and integrity.status(prj)["counts"].get("pending")      # waiting: nothing hashed
    assert any("waiting" in x and mc.name in x for x in lines)
    prj.set_status(mc, "finished")
    t.join(30)
    assert out["hashed"] >= 1 and integrity.status(prj)["state"] == "ok"
    assert any("going on" in x for x in lines)
    cl = prj.new_job("Extract", dict(run_device="cluster"), [], "remote")       # on a cluster: not waited for
    prj.set_status(cl, "running")
    assert integrity.io_jobs(prj) == []
    stop = integrity.yielder(prj, None, should_stop=lambda: True, poll_s=0.01)  # stopped while it waits: False
    prj.set_status(cl, "running")
    prj.set_status(prj.new_job("Polish", {}, [], "p"), "running")
    assert stop() is False


# ------------------------------------------------------------------------------------------------------- records
def test_finalise_sign_review_supersede(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    j = _finished(prj, files=["maps/j_map.mrc", "figures/j_fsc.png"])
    me = audit.os_user()
    rec = records.finalise(prj, j, title="Map for review", signer=me, pdf=False)
    d = prj.abs(rec["path"])
    assert rec["status"] == "final" and {"report.html", "manifest.json", "signoff.html", "signatures"} <= set(rec["files"])
    man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
    assert {f["path"] for f in man["files"]} >= {prj.rel(os.path.join(j.path, "maps", "j_map.mrc"))}
    assert man["audit"]["verified"] and man["audit"]["seq"] > 0
    assert not os.stat(os.path.join(d, "report.html")).st_mode & stat.S_IWUSR       # read-only
    page = open(os.path.join(d, "report.html"), encoding="utf-8").read()
    assert "Record and sign-off" in page and man["audit"]["hash"] in page
    s0 = rec["signatures"][0]
    # the OS account's own name, no password: recorded as such, but no credential was checked - not authenticated
    assert s0["meaning"] == "authored" and s0["auth"] == dict(method="os_account", authenticated=False)
    assert "(UNAUTHENTICATED)" in open(os.path.join(d, "signoff.html"), encoding="utf-8").read()
    with pytest.raises(ValueError, match="another person"):
        records.sign(prj, rec["id"], me, "reviewed")
    with pytest.raises(ValueError, match="no review yet"):
        records.sign(prj, rec["id"], "Bea Reviewer", "approved")
    records.request_review(prj, rec["id"], "Bea Reviewer")
    r2 = records.sign(prj, rec["id"], "Bea Reviewer", "reviewed", comment="checked the FSC")
    assert r2["status"] == "reviewed" and r2["signatures"][-1]["auth"]["authenticated"] is False
    r3 = records.sign(prj, rec["id"], "Cy Approver", "approved")
    assert r3["status"] == "approved"
    sheet = open(os.path.join(d, "signoff.html"), encoding="utf-8").read()
    assert "Bea Reviewer" in sheet and "UNAUTHENTICATED" in sheet and rec["manifest_sha256"] in sheet
    assert records.verify_record(prj, rec["id"])["ok"]
    # a change to the job: superseded, the record's files untouched, no more signatures
    before = {f: open(os.path.join(d, f), "rb").read() for f in ("report.html", "manifest.json")}
    from celeris.scheduler import change_lane
    prj.set_status(j, "failed", dict(error="re-run"))
    r4 = records.get(prj, rec["id"])
    assert r4["status"] == "superseded" and r4["superseded"]["action"] == "job.failed"
    assert before == {f: open(os.path.join(d, f), "rb").read() for f in ("report.html", "manifest.json")}
    with pytest.raises(ValueError, match="superseded"):
        records.sign(prj, rec["id"], "Dee", "reviewed")
    assert audit.verify(prj)["ok"]
    _ = change_lane


def test_record_verify_finds_changed_files_and_tampered_record(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    j = _finished(prj)
    rec = records.finalise(prj, j, pdf=False)
    with open(os.path.join(j.path, "maps", "j_map.mrc"), "ab") as f:
        f.write(b"!")
    v = records.verify_record(prj, rec["id"])
    assert not v["ok"] and v["files_changed"][0]["problem"] == "changed"
    d = prj.abs(rec["path"])
    os.chmod(os.path.join(d, "manifest.json"), 0o644)
    with open(os.path.join(d, "manifest.json"), "a", encoding="utf-8") as f:
        f.write(" ")
    assert any("manifest.json was changed" in p for p in records.verify_record(prj, rec["id"])["problems"])


def test_signature_with_the_dashboard_password(tmp_path, monkeypatch):
    prj = Project(str(tmp_path / "prj"))
    rec = records.finalise(prj, _finished(prj), pdf=False)
    monkeypatch.setenv("CELERIS_WEB_PASSWORD", "s3cret")
    with pytest.raises(PermissionError, match="typed again"):
        records.sign(prj, rec["id"], "Ann", "authored")
    with pytest.raises(PermissionError, match="wrong password"):
        records.sign(prj, rec["id"], "Ann", "authored", password="nope")
    r = records.sign(prj, rec["id"], "Ann", "authored", password="s3cret")
    assert r["signatures"][-1]["auth"] == dict(method="dashboard_password", authenticated=True)
    assert len(audit.entries(prj, action="record.signed")) == 1


def test_finalise_refuses_unfinished_jobs(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Sharpen", {}, [], "")
    prj.set_status(j, "queued")
    with pytest.raises(ValueError, match="ended"):
        records.finalise(prj, j, pdf=False)
    assert not records.list_records(prj)


# ------------------------------------------------------------------------------------------------------- cluster
def _node_run(prj, tmp, monkeypatch):
    """A job run on a 'cluster node': a copy of the catalog, opened as the node's (remote), its events in audit_node;
    then the dashboard ingests the copy (twice: each event once)."""
    from celeris import cluster
    j = prj.new_job("Sharpen", {}, [], "node")
    prj.set_status(j, "running")
    copy = os.path.join(j.path, "cluster", "catalog.db")
    cluster._copy_catalog(prj.db_path, copy)
    monkeypatch.setenv("CELERIS_CATALOG", copy)
    monkeypatch.setenv("CELERIS_CATALOG_ROOT", prj.root)
    node = Project(prj.root)
    assert node.remote
    with audit.acting(frontend="cluster"):
        audit.record(node, "job.started", node.job(j.id), host="node7", gpus={"cuda_visible": "0"})
        node.set_status(node.job(j.id), "finished", dict(resolution_a=3.0))
    monkeypatch.delenv("CELERIS_CATALOG")
    monkeypatch.delenv("CELERIS_CATALOG_ROOT")
    with sqlite3.connect(copy) as c:
        assert c.execute("SELECT COUNT(*) FROM audit_node").fetchone()[0] == 2
    head = audit.head(prj)["seq"]
    done = cluster.ingest(prj, [j.id], copy, final=True)
    assert done == {j.id: "finished"}
    cluster.ingest(prj, [j.id], copy, final=True)
    return j, head


def test_cluster_ingest_takes_node_events_once(tmp_path, monkeypatch):
    prj = Project(str(tmp_path / "prj"))
    j, head = _node_run(prj, tmp_path, monkeypatch)
    new = audit.entries(prj, after=head)
    acts = [e["action"] for e in new]
    assert acts.count("job.started") == 1 and acts.count("job.finished") == 1 and acts.count("cluster.ingested") == 1
    st = [e for e in new if e["action"] == "job.started"][0]
    assert st["actor"]["frontend"] == "cluster" and st["actor"]["via"] == "cluster ingest"
    assert st["details"]["host"] == "node7" and st["details"]["node_utc"].endswith("Z") and st["ext_key"].startswith("node:")
    assert audit.verify(prj)["ok"]
    assert integrity.status(prj, j)["counts"].get("pending")       # its results registered on ingest


# ------------------------------------------------------------------------------------------------------- front ends
def test_api_cli_and_dashboard(tmp_path):
    import celeris as cel
    from celeris import webapp
    from fastapi.testclient import TestClient
    p = cel.open(str(tmp_path / "prj"), create=True)
    j = _finished(p.store)
    r = p.job(j.id)
    rec = r.finalise(pdf=False)
    r.sign("authored")
    assert p.records(j.id)[0]["signatures"][0]["signer"] == audit.os_user()
    df = p.audit(job=j.id)
    assert list(df["action"])[:2] == ["job.made", "job.finished"] and (df["job"] == j.name).all()
    assert p.verify_audit()["ok"]
    out = p.export_audit(str(tmp_path / "a.csv"), "csv")
    assert "record.finalised" in open(out, encoding="utf-8").read()
    # CLI
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    cp = subprocess.run([sys.executable, "-m", "celeris", "audit", p.root, "--verify"], capture_output=True, text=True,
                        env=env, timeout=120)
    assert cp.returncode == 0 and "chain OK" in cp.stdout, cp.stdout + cp.stderr
    cp = subprocess.run([sys.executable, "-m", "celeris", "audit", p.root, "--job", str(j.id)], capture_output=True,
                        text=True, env=env, timeout=120)
    assert "record.signed" in cp.stdout
    cli = [e for e in audit.entries(p.store, action="audit.verified") if e["actor"]["frontend"] == "cli"]
    assert cli
    # the dashboard
    c = TestClient(webapp.create(str(tmp_path / "wd"), p.root))
    h = {"X-Celeris-Project": p.root}
    d = c.get("/api/project/audit", headers=h).json()
    assert d["total"] == len(audit.entries(p.store)) and d["entries"][0]["seq"] > d["entries"][-1]["seq"]
    assert c.get(f"/api/project/audit?job={j.id}&action=record.", headers=h).json()["entries"]
    n0 = len(audit.entries(p.store))                     # a GET never writes the chain: verify / export record by POST
    assert c.get("/api/project/audit/verify", headers=h).json()["ok"]
    assert c.get("/api/project/audit/verify?record=1", headers=h).status_code == 405
    assert c.get("/api/project/audit/export?format=csv", headers=h).status_code == 405
    assert len(audit.entries(p.store)) == n0
    assert c.post("/api/project/audit/verify", headers=h).json()["ok"]
    t = c.post("/api/project/audit/export", json=dict(format="csv"), headers=h)
    assert t.status_code == 200 and t.text.startswith("seq,utc,action")
    assert [e["action"] for e in audit.entries(p.store)[n0:]] == ["audit.verified", "audit.exported"]
    jj = c.get(f"/api/project/audit/job?job={j.id}", headers=h).json()
    assert jj["records"][0]["id"] == rec["id"] and jj["integrity"]["counts"]
    rr = c.post("/api/project/records/sign", json=dict(id=rec["id"], signer="Rev Iewer", meaning="reviewed"), headers=h)
    assert rr.status_code == 200 and rr.json()["status"] == "reviewed"
    assert rr.json()["signatures"][-1]["auth"]["authenticated"] is False      # no password: nothing identifies them
    rr = c.post("/api/project/records/sign", json=dict(id=rec["id"], signer=audit.os_user(), meaning="rejected"), headers=h)
    assert rr.status_code == 400                         # the author: not a reviewer (and the dashboard is not the account)
    e = audit.entries(p.store, action="record.signed")[-1]
    assert e["actor"]["frontend"] == "dashboard" and e["actor"].get("client")
    assert c.get(f"/api/project/records/file?id={rec['id']}&name=report.html", headers=h).status_code == 200
    assert c.get(f"/api/project/records/verify?id={rec['id']}", headers=h).json()["ok"]


def test_upload_kept_when_its_bookkeeping_fails(tmp_path, monkeypatch):
    """An upload written to the project answers 200 with its path even when the checksum row / audit entry cannot be
    recorded (catalog refusal, audit lock): the failure is a warning field, so the user does not upload it again."""
    from celeris import webapp
    from fastapi.testclient import TestClient
    prj = Project(str(tmp_path / "prj"))
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root))

    def refused(*a, **k):
        raise sqlite3.OperationalError("attempt to write a readonly database")
    monkeypatch.setattr(integrity, "register", refused)
    r = c.post("/api/project/upload?kind=model&name=x.pdb", content=b"ATOM\n", headers={"X-Celeris-Project": prj.root})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["path"] == "models/x.pdb" and "readonly" in d["warning"] and os.path.exists(prj.abs(d["path"]))


def test_dashboard_login_name_and_password_signature(tmp_path, monkeypatch):
    from celeris import webapp
    from fastapi.testclient import TestClient
    prj = Project(str(tmp_path / "prj"))
    rec = records.finalise(prj, _finished(prj), pdf=False)
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root, password="pw1"))
    r = c.post("/login", data=dict(password="pw1", name="Ana Lab", next="/project"), follow_redirects=False)
    assert r.status_code == 303
    h = {"X-Celeris-Project": prj.root}
    bad = c.post("/api/project/records/sign", json=dict(id=rec["id"], signer="Ana Lab", meaning="authored",
                                                        password="nope"), headers=h)
    assert bad.status_code == 403
    ok = c.post("/api/project/records/sign", json=dict(id=rec["id"], signer="Ana Lab", meaning="authored",
                                                       password="pw1"), headers=h)
    assert ok.status_code == 200, ok.text
    e = audit.entries(prj, action="record.signed")[-1]
    assert e["actor"]["login"] == "Ana Lab" and e["details"]["method"] == "dashboard_password"
    sess = c.cookies.get("celeris_session")
    c.cookies.clear()                                         # a forged name cookie is not a login name
    c.cookies.set("celeris_session", sess)
    c.cookies.set(webapp.NAME_COOKIE, "Mallory.0000")
    assert c.post("/api/project/audit/verify", headers=h).status_code == 200
    assert "login" not in audit.entries(prj, action="audit.verified")[-1]["actor"]


def test_mcp_tools(tmp_path, monkeypatch):
    mcp = pytest.importorskip("celeris.mcp_server")
    prj = Project(str(tmp_path / "prj"))
    j = _finished(prj)
    monkeypatch.setattr(mcp, "_p", lambda: prj)
    d = json.loads(mcp.audit_log(job=str(j.id), verify=True))
    assert d["entries"] and d["verification"]["ok"]
    r = json.loads(mcp.finalise_report(str(j.id), pdf=False))
    assert r["status"] == "final"
    s = json.loads(mcp.sign_record(r["id"], "authored", "Mo Del"))
    assert s["signatures"][0]["signer"] == "Mo Del"
    assert json.loads(mcp.records_list())[0]["id"] == r["id"]
    assert json.loads(mcp.file_integrity())["counts"]


def test_signatures_at_once_and_roles(tmp_path):
    """Two identical signatures sent at the same moment: one is taken (checked again under the write lock); a reviewer
    cannot sign as the author afterwards."""
    import threading
    prj = Project(str(tmp_path / "prj"))
    rec = records.finalise(prj, _finished(prj), pdf=False)
    out, gate = [], threading.Barrier(4)

    def go():
        gate.wait()
        try:
            records.sign(prj, rec["id"], "Same Person", "authored")
            out.append("ok")
        except ValueError as e:
            out.append(str(e))
    ts = [threading.Thread(target=go) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert out.count("ok") == 1 and len(records.get(prj, rec["id"])["signatures"]) == 1
    records.sign(prj, rec["id"], "Other Person", "reviewed")
    with pytest.raises(ValueError, match="cannot also be its author"):
        records.sign(prj, rec["id"], "other  person", "authored")
    assert audit.verify(prj)["ok"]


def test_record_signature_rows_are_checked_against_files_and_trail(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    rec = records.finalise(prj, _finished(prj), signer=audit.os_user(), pdf=False)
    records.sign(prj, rec["id"], "Rev One", "reviewed")
    assert records.verify_record(prj, rec["id"])["ok"]
    _sql(prj, "UPDATE signatures SET authenticated=1, method='dashboard_password' WHERE signer='Rev One'")
    v = records.verify_record(prj, rec["id"])
    assert not v["ok"] and any("differs from its file" in p for p in v["problems"])
    _sql(prj, "DELETE FROM signatures WHERE signer='Rev One'")
    v = records.verify_record(prj, rec["id"])
    assert any("missing from the catalog" in p for p in v["problems"])
    assert any("without a catalog row" in p for p in v["problems"])


def test_changes_while_finalising_and_unexpected_changes_supersede(tmp_path, monkeypatch):
    from celeris import jobreport
    prj = Project(str(tmp_path / "prj"))
    j = _finished(prj)
    real = jobreport.build

    def build(project, job, options=None):            # the job is re-queued while its report is being made
        project.set_status(project.job(job), "queued")
        return real(project, job, options)
    monkeypatch.setattr(jobreport, "build", build)
    rec = records.finalise(prj, j, pdf=False)
    assert rec["status"] == "superseded"
    monkeypatch.setattr(jobreport, "build", real)
    # a result changed by hand after it was hashed, then the job finalised again: the change is entered (file.mismatch)
    j2 = _finished(prj)
    r1 = records.finalise(prj, j2, pdf=False)
    integrity.hash_pending(prj)
    time.sleep(0.01)
    _file(os.path.join(j2.path, "maps", "j_map.mrc"), b"edited by hand")
    r2 = records.finalise(prj, j2, pdf=False)
    assert records.get(prj, r1["id"])["status"] == "superseded" and r2["status"] == "final"
    assert audit.entries(prj, job=j2, action="file.mismatch")
    # a result gone before it was hashed: entered, and its record superseded
    j3 = _finished(prj)
    r3 = records.finalise(prj, j3, pdf=False)
    with prj._db() as c:
        c.execute("UPDATE files SET status='pending' WHERE job_id=?", (j3.id,))
    os.remove(os.path.join(j3.path, "maps", "j_map.mrc"))
    integrity.hash_pending(prj)
    assert records.get(prj, r3["id"])["status"] == "superseded"
    assert audit.verify(prj)["ok"]


def test_quarantine_supersedes_records_of_its_jobs(tmp_path):
    from celeris import storage
    prj = Project(str(tmp_path / "prj"))
    _, mc, mids, _ = _mic_project(prj, tmp_path)
    rec = records.finalise(prj, mc, pdf=False)
    storage.quarantine(prj, mids[:1], "q1", confirm=1, log=lambda *a: None)
    assert records.get(prj, rec["id"])["status"] == "superseded"
    e = audit.entries(prj, action="data.quarantined")[-1]
    assert mc.id in e["details"]["jobs"]


def test_settings_and_threshold_entries_share_the_change_transaction(tmp_path, monkeypatch):
    """If the entry cannot be written, the change is not made either (one transaction)."""
    from celeris.scheduler import change_lane
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Sharpen", {}, [], "")
    prj.set_status(j, "queued")

    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(audit, "append", boom)
    with pytest.raises(RuntimeError):
        change_lane(prj, j, "local")
    monkeypatch.undo()
    assert "lane" not in prj.job(j.id).params


def test_job_made_names_its_preset_and_workflow(tmp_path, monkeypatch):
    from celeris import webapp
    from fastapi.testclient import TestClient
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("CELERIS_PRESETS", str(tmp_path / "cfg" / "presets.yaml"))
    prj = Project(str(tmp_path / "prj"))
    with audit.making(workflow="My chain", workflow_key="sharpen"):
        j = prj.new_job("Sharpen", {}, [], "")
    d = audit.entries(prj, job=j, action="job.made")[0]["details"]
    assert d["workflow"] == "My chain" and d["workflow_key"] == "sharpen" and "preset" not in d
    src = _mrc(str(tmp_path / "o" / "a.mrc"))
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root))
    r = c.post("/api/project/new", json=dict(type="ImportMap", inputs={}, settings=dict(path=src, apix=2.0),
                                             preset="Lab default"), headers={"X-Celeris-Project": prj.root})
    assert r.status_code == 200, r.text
    e = audit.entries(prj, action="job.made")[-1]
    assert e["details"]["preset"] == "Lab default" and e["actor"]["frontend"] == "dashboard"


def test_record_forgeries_are_found(tmp_path):
    """A swapped manifest with its catalog hash rewritten, a forged status, a forged signature time: verify_record
    reports each; a record still being made takes no signature; an output gone at a later finalisation is entered."""
    import hashlib
    prj = Project(str(tmp_path / "prj"))
    j = _finished(prj)
    rec = records.finalise(prj, j, signer=audit.os_user(), pdf=False)
    d = prj.abs(rec["path"])
    assert records.verify_record(prj, rec["id"])["ok"]
    _sql(prj, "UPDATE signatures SET t=0")
    assert any("differs from its file" in p for p in records.verify_record(prj, rec["id"])["problems"])
    _sql(prj, "UPDATE signatures SET t=?", int(audit.entries(prj, action="record.signed")[0]["t"]))
    _sql(prj, "UPDATE records SET status='approved'")
    assert any("does not follow" in p for p in records.verify_record(prj, rec["id"])["problems"])
    _sql(prj, "UPDATE records SET status='final'")
    os.chmod(d, 0o755)
    os.chmod(os.path.join(d, "manifest.json"), 0o644)
    raw = open(os.path.join(d, "manifest.json"), "rb").read().replace(b'"title"', b'"title" ', 1)
    open(os.path.join(d, "manifest.json"), "wb").write(raw)
    _sql(prj, "UPDATE records SET manifest_sha256=?", hashlib.sha256(raw).hexdigest())
    v = records.verify_record(prj, rec["id"])
    assert any("not the one the audit trail recorded" in p for p in v["problems"])
    assert any("another manifest" in p for p in v["problems"])
    _sql(prj, "UPDATE records SET status='making'")
    with pytest.raises(ValueError, match="still being made"):
        records.sign(prj, rec["id"], "Someone Else", "reviewed")
    _sql(prj, "UPDATE records SET status='final'")
    # an output hashed, then gone: the next finalisation enters it and supersedes the first record
    j2 = _finished(prj, files=("maps/a.mrc", "maps/b.mrc"))
    r1 = records.finalise(prj, j2, pdf=False)
    integrity.hash_pending(prj)
    os.remove(os.path.join(j2.path, "maps", "b.mrc"))
    records.finalise(prj, j2, pdf=False)
    assert records.get(prj, r1["id"])["status"] == "superseded"
    assert audit.entries(prj, job=j2, action="file.mismatch")


def test_csv_cells_never_start_a_formula(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    with audit.acting(frontend="=1+1", login="+cmd"):
        audit.record(prj, "audit.exported", None, x=1)
    text, _ = audit.export(prj, "csv")
    assert ",=1+1" not in text and ",+cmd" not in text and "'=1+1" in text


def test_a_job_queued_on_one_being_replaced_is_moved_to_the_new_one(tmp_path, monkeypatch):
    """change_inputs (_remake) listed the jobs queued on the old job, then
    unqueued it; a job queued on it in between (another tab, the Live session) was not repointed, and the old job went
    to the Trash: the late job waited on a deleted input. The jobs on it are listed again once it is out of the queue."""
    from celeris import scheduler
    from celeris.scheduler import change_inputs, queue_job
    prj = Project(str(tmp_path / "p"))
    a, _ = _importmap(prj, tmp_path)
    b, _ = _importmap(prj, tmp_path)
    m = queue_job(prj, "MaskCreate", {"map": a.id}, {})
    real = scheduler._unqueue
    late = []

    def unqueue(project, j, summary):
        if not late and j.id == m.id:            # a job queued on it while its replacement is made
            d = project.new_job("Sharpen", {}, [m.id], "late")
            project.set_status(d, "queued")
            late.append(d.id)
        return real(project, j, summary)
    monkeypatch.setattr(scheduler, "_unqueue", unqueue)
    n = change_inputs(prj, m, {"map": b.id})
    d = prj.job(late[0])
    assert n.id in d.inputs and m.id not in d.inputs, (d.inputs, n.id, m.id)
    assert prj.job(m.id).status == "deleted"


def test_a_project_copy_is_recorded_in_both_trails(tmp_path):
    """A project copy carries the source's chain and verifies in both projects, so both trails must say so. The copy
    records project.copied (source, the head as copied, users kept), the source project.copy_made; both verify and
    are anchored, and the copy's later entries follow its fork entry."""
    from celeris import catalogdb, users
    src = Project(str(tmp_path / "src"))
    users.add_user(src, "Ana", "ana-secret-1")
    src.set_status(src.new_job("Import", {}, [], "a"), "finished", {})
    dst = str(tmp_path / "copy")
    catalogdb.copy_project(src.root, dst, log=lambda *a: None)
    q = Project(dst)
    cp = audit.entries(q, action="project.copied")
    assert len(cp) == 1 and cp[0]["details"]["source"] == src.root and cp[0]["details"]["users_kept"] is True
    made = audit.entries(src, action="project.copy_made")
    assert len(made) == 1 and made[0]["details"]["copy"] == dst
    assert made[0]["details"]["head"] == cp[0]["details"]["source_head"] == dict(seq=cp[0]["seq"] - 1, hash=cp[0]["prev"])
    assert os.path.isfile(os.path.join(dst, ".celeris", "users.json"))       # (users kept)
    q.new_job("Import", {}, [], "in-copy")
    assert audit.verify(q)["ok"] and audit.verify(src)["ok"]
    anchored = [json.loads(x)["why"] for x in open(os.path.join(dst, "audit", "anchors.jsonl"), encoding="utf-8")]
    assert "project.copied" in anchored
