# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Request values of the dashboard's destructive endpoints are taken as they are written, never coerced: a flag must be
a JSON boolean (the string "false" is not true), a job reference a whole number or a name (3.9 is not job 3, true is
not job 1), and a malformed list is refused before any job is touched. CPU only, seconds.

    pytest -q tests/test_web_request_values.py
"""
import os

import pytest

from test_clearing import build
from test_multiuser import session2d  # noqa: F401 - the fixture


@pytest.fixture()
def client(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, J = build(str(tmp_path))
    return TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root)), prj, J


def _trash_has(prj, name):
    tr = os.path.join(prj.root, "Trash")
    return os.path.isdir(tr) and any(name in e for e in os.listdir(tr))


@pytest.mark.parametrize("value", ["false", "0", "", 1, "no"])
def test_clear_delete_must_be_a_json_boolean(client, value):
    c, prj, J = client
    p = c.post("/api/project/storage/clear/plan", json={"jobs": [J["rf"].id]}).json()
    r = c.post("/api/project/storage/clear", json={"jobs": [J["rf"].id], "confirm": p["files"], "delete": value})
    assert r.status_code == 400 and "delete" in r.json()["detail"]
    for n in ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc"):        # nothing moved, nothing deleted
        assert os.path.isfile(os.path.join(J["rf"].path, "maps", n))


def test_clear_delete_false_moves_to_trash(client):
    c, prj, J = client
    p = c.post("/api/project/storage/clear/plan", json={"jobs": [J["rf"].id]}).json()
    r = c.post("/api/project/storage/clear", json={"jobs": [J["rf"].id], "confirm": p["files"], "delete": False})
    assert r.status_code == 200, r.text
    assert c.post("/api/project/storage/restore", json={"job": J["rf"].id}).json()["restored"] == p["files"]


@pytest.mark.parametrize("key", ["chain", "confirm", "as_new"])
def test_rerun_flags_must_be_json_booleans(client, key):
    c, prj, J = client
    r = c.post("/api/project/storage/rerun", json={"job": J["rf"].id, key: "false"})
    assert r.status_code == 400 and key in r.json()["detail"]


@pytest.mark.parametrize("jobs", [[3.9], [True], [False], [1.0e300], [None], [[1]], [{"a": 1}], ["x", 2.5]])
def test_job_lists_refuse_non_job_values(client, jobs):
    c, prj, J = client
    for path in ("/api/project/storage/purge", "/api/project/storage/clear/plan", "/api/project/storage/delete",
                 "/api/project/storage/caches"):
        r = c.post(path, json={"jobs": jobs})
        assert r.status_code == 400, (path, jobs, r.status_code, r.text)


def test_job_lists_take_numbers_digits_and_names(client):
    c, prj, J = client
    for jobs in ([J["rf"].id], [str(J["rf"].id)], [J["rf"].name], [float(J["rf"].id)]):
        r = c.post("/api/project/storage/clear/plan", json={"jobs": jobs})
        assert r.status_code == 200, (jobs, r.text)


@pytest.mark.parametrize("path", ["/api/project/storage/restore", "/api/project/storage/rerun"])
def test_one_job_requests_refuse_non_job_values(client, path):
    c, prj, J = client
    for job in (J["rf"].id + 0.5, True):
        r = c.post(path, json={"job": job, "confirm": True})
        assert r.status_code == 400 and "job" in r.json()["detail"], (path, job, r.text)


def test_free_refuses_a_fractional_job(client):
    """int(2.5) was the MotionCtf job 2: the plan (and free) of a job never named."""
    c, prj, J = client
    assert c.post("/api/project/storage/free/plan", json={"job": J["mc"].id}).status_code == 200
    r = c.post("/api/project/storage/free/plan", json={"job": J["mc"].id + 0.5})
    assert r.status_code == 400 and "job" in r.json()["detail"], r.text


@pytest.mark.parametrize("key", ["raw", "outside"])
def test_bestmics_purge_flags_must_be_json_booleans(client, key):
    c, prj, J = client
    r = c.post("/api/project/bestmics/purge", json={"job": J["mc"].id, "confirm": 1, key: "false"})
    assert r.status_code == 400 and key in r.json()["detail"]


def test_a_repeated_project_selector_is_refused(tmp_path):
    """/api/project?root=A&root=B: the access checks read the first root (parse_qs) and the handler the last
    (FastAPI), so a request authorised for A listed (and reaped) B. Any request naming its project twice in the query
    (root or project) with two different values is refused before any check or handler."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    a, b = Project(str(tmp_path / "a")), Project(str(tmp_path / "b"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=a.root))
    assert c.get("/api/project", params={"root": b.root}).json()["root"] == b.root
    for url, key in (("/api/project", "root"), ("/api/project/open", "root"), ("/api/project/jobs", "project")):
        r = c.get(url, params=[(key, a.root), (key, b.root)])
        assert r.status_code == 400 and key in r.json()["detail"], (url, r.status_code, r.text)
    r = c.post("/api/project/open", params=[("root", a.root), ("root", b.root)])
    assert r.status_code == 400
    assert c.get("/api/project", params=[("root", b.root), ("root", b.root)]).json()["root"] == b.root   # one project


def _map(path):
    import numpy as np
    from celeris.maputil import write_mrc
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_mrc(path, np.zeros((8, 8, 8), np.float32), 2.0)
    return path


@pytest.mark.parametrize("share", [{"apix": 9.0}, {"jobs_per_gpu": 2, "path": "/elsewhere.mrc"},
                                   {"gpu_busy_ok": "false"}, {"gpu_busy_ok": 1}, {"jobs_per_gpu": "two"},
                                   {"jobs_per_gpu": -1}, {"jobs_per_gpu": True}, {"jobs_per_gpu": 2.5}, ["jobs_per_gpu"]])
def test_new_job_gpu_share_takes_only_the_gpu_options(tmp_path, share):
    """/api/project/new merged every key of gpu_share into the job's params after its settings were checked: a
    setting could be overwritten unchecked, and gpu_busy_ok "false" was true for the queue. Only jobs_per_gpu (a whole
    number >= 0) and gpu_busy_ok (a JSON boolean) are taken; anything else is refused and no job is made."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    src = _map(str(tmp_path / "o" / "a.mrc"))
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root))
    r = c.post("/api/project/new", json=dict(type="ImportMap", inputs={}, settings=dict(path=src, apix=2.0),
                                             gpu_share=share))
    assert r.status_code == 400 and "gpu_share" in r.json()["detail"], r.text
    assert len(Project(prj.root).jobs()) == 0


def test_new_job_gpu_share_options_are_kept(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    src = _map(str(tmp_path / "o" / "a.mrc"))
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root))
    r = c.post("/api/project/new", json=dict(type="ImportMap", inputs={}, settings=dict(path=src, apix=2.0),
                                             gpu_share=dict(jobs_per_gpu=2, gpu_busy_ok=False)))
    assert r.status_code == 200, r.text
    p = Project(prj.root).job(r.json()["job"]).params
    assert p["jobs_per_gpu"] == 2 and p["gpu_busy_ok"] is False and p["apix"] == 2.0


def test_queued_job_settings_with_a_bad_gpu_share_change_nothing(tmp_path):
    """/api/project/settings changed the settings first and refused the GPU options after: half a change."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    src = _map(str(tmp_path / "o" / "a.mrc"))
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root))
    j = c.post("/api/project/new", json=dict(type="ImportMap", inputs={}, settings=dict(path=src, apix=2.0))).json()
    r = c.post("/api/project/settings", json=dict(job=j["job"], settings=dict(apix=3.0),
                                                  gpu_share=dict(gpu_busy_ok="false")))
    assert r.status_code == 400 and "gpu_share" in r.json()["detail"], r.text
    p = Project(prj.root).job(j["job"]).params
    assert p["apix"] == 2.0 and "gpu_busy_ok" not in p


def test_importmap_reuses_a_job_only_with_the_same_settings(tmp_path):
    """/api/project/importmap compared only the keys a request gave: a file imported with apix 1.1 and D7 was
    "reused" for a request with only its path (header pixel size, C1). Now every setting counts, defaults filled in."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    src = _map(str(tmp_path / "o" / "a.mrc"))
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root))
    first = c.post("/api/project/importmap", json=dict(path=src, apix=1.1, sym="D7")).json()
    plain = c.post("/api/project/importmap", json=dict(path=src)).json()
    assert not plain["reused"] and plain["id"] != first["id"]
    assert c.post("/api/project/importmap", json=dict(path=src)).json() == dict(plain, reused=True)
    assert c.post("/api/project/importmap", json=dict(path=src, apix=1.1, sym="d7")).json() == dict(first, reused=True)
    assert c.post("/api/project/importmap", json=dict(path=src, sym="C1", apix=0)).json()["id"] == plain["id"]


def test_2d_tile_takes_class_numbers_1_to_k(tmp_path, session2d):
    """/api/result/{name}/tile/{k}.png indexed images[k - 1]: class 0 answered the last class's picture, a class past
    the end and an unknown result were server errors. Now 1..K only, else 404."""
    from fastapi.testclient import TestClient
    from celeris.project import Project
    from test_multiuser import _app, _load_2d
    prj = Project(str(tmp_path / "prj"))
    c = TestClient(_app(tmp_path, prj.root), raise_server_exceptions=False)
    _load_2d(c, tmp_path, session2d[-1])
    for k in (1, 2):
        assert c.get(f"/api/result/r1/tile/{k}.png").headers["content-type"] == "image/png"
    for url in ("/api/result/r1/tile/0.png", "/api/result/r1/tile/3.png", "/api/result/r1/tile/-1.png",
                "/api/result/nope/tile/1.png"):
        assert c.get(url).status_code == 404, url


def test_python_api_refuses_a_job_of_another_project(tmp_path):
    """api._ids took a JobResult / Job's number without its project: B.delete(a_job) moved B's job of that number to
    the Trash, and B.run(..., particles=a_job) used B's job. Now a job of another project is refused."""
    from celeris import api
    a, b = api.Project(str(tmp_path / "a")), api.Project(str(tmp_path / "b"))
    ja = a.store.new_job("Sharpen", {}, [], "a")
    jb = b.store.new_job("Sharpen", {}, [], "b")
    assert ja.id == jb.id
    for ref in (a.job(ja.id), ja, [a.job(ja.id)]):
        with pytest.raises(ValueError, match="another project"):
            b.delete(ref[0] if isinstance(ref, list) else ref, force=True)
        with pytest.raises(ValueError, match="another project"):
            api._ids(b.store, ref)
    assert b.store.job(jb.id).status != "deleted" and os.path.isdir(b.store.job(jb.id).path)
    assert b.job(b.job(jb.id)).id == jb.id and api._ids(b.store, [jb, b.job(jb.id), 3, "x"]) == [jb.id, jb.id, 3, "x"]
    alias = str(tmp_path / "alias")
    os.symlink(b.root, alias)
    assert api._ids(api.Project(alias).store, b.job(jb.id)) == jb.id       # the same project by another path


def test_cold_cache_writers_use_their_own_temporary_files(tmp_path, monkeypatch):
    """Two cold requests for the same particle sheet wrote the same <png>.tmp: one could truncate the file the other
    was publishing, and a reader got a part. Each writer now has a temporary name of its own (project._atomic)."""
    import threading
    from fastapi.testclient import TestClient
    from celeris import results_api, webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Sharpen", {}, [], "s")
    gate = threading.Barrier(2, timeout=20)

    def sheet(project, job, *a, **k):
        gate.wait()                                  # both requests cold at once
        return b"\x89PNG" + threading.current_thread().name.encode() * 1000
    monkeypatch.setattr(results_api, "particle_sheet", sheet)
    srcs, real = [], os.replace

    def rec(src, dst):
        if dst.endswith(".png"):
            srcs.append(src)
        return real(src, dst)
    monkeypatch.setattr(os, "replace", rec)
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root))
    got = []
    ts = [threading.Thread(target=lambda: got.append(c.get("/api/project/results/particles.png",
                                                            params={"job": j.name}).content)) for _ in range(2)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert len(got) == 2 and len(set(srcs)) == 2, srcs         # (Windows: a replace refused while the file is open is repeated)
    snaps = os.path.join(prj.job(j.id).data_path, "snapshots")
    (name,) = [f for f in os.listdir(snaps) if f.startswith("particles_")]
    assert open(os.path.join(snaps, name), "rb").read() in got


def test_results_particle_sheet_shows_only_the_selected_particles(tmp_path):
    """A Select made on an Extract holds uids, not stack chunks: particle_sheet found no tiles of its own and drew a
    random handful of the whole extraction - a one-particle selection showed eight other particles. It now draws from
    the selection's uids only (fewer tiles when it holds fewer), and never the whole extraction for a subset."""
    import io
    import numpy as np
    from PIL import Image
    from celeris import jobview
    from celeris import results_api as ra
    from test_live_gate import _session
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 2, picked=(0, 1), extracted=(0, 1), gate=None)
    t = p.table(ex, "particles").read(["uid"])
    one = int(np.asarray(t["uid"])[7])
    sel = p.select(ex, np.asarray([one]), label="one")
    shown = []
    real = jobview.particle_gallery
    jobview.particle_gallery = lambda *a, **k: (lambda g: shown.extend(x["uid"] for x in g.get("tiles") or []) or g)(
        real(*a, **k))
    try:
        png = ra.particle_sheet(p, sel, n=8)
    finally:
        jobview.particle_gallery = real
    assert shown == [one], shown
    assert Image.open(io.BytesIO(png)).height == 76                    # one row: one particle



def test_results_particle_sheet_never_shows_a_whole_extraction_for_a_selection(tmp_path):
    """Two more ways could show other particles: the endpoint could serve the sheet cached by an
    older version (keyed by the job's catalog time only), and an unreadable selection table could fall back to the
    whole extraction. The cache key carries the sheet's version, and a selection whose particles cannot be read gives
    "preview unavailable" (404), never the unfiltered sheet."""
    import numpy as np
    import pytest
    from fastapi.testclient import TestClient
    from celeris import results_api as ra, webapp
    from test_live_gate import _session
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 2, picked=(0, 1), extracted=(0, 1), gate=None)
    one = int(np.asarray(p.table(ex, "particles").read(["uid"])["uid"])[7])
    sel = p.select(ex, np.asarray([one]), label="one")
    rows = p.jobs()
    upd = float(rows.loc[rows["id"] == sel.id, "updated"].iloc[0])
    d = os.path.join(p.job(sel.id).data_path, "snapshots")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"particles_{int(upd * 1000)}.png"), "wb") as fh:   # an older version's sheet
        fh.write(b"old sheet")
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    r = c.get("/api/project/results/particles.png", params=dict(job=sel.id), headers={"X-Celeris-Project": p.root})
    assert r.status_code == 200 and r.content != b"old sheet"
    with open(os.path.join(p.table(sel, "particles").path, "index.json"), "w", encoding="utf-8") as fh:
        fh.write("{ cut short")                                            # its table unreadable now
    with pytest.raises(ValueError, match="unavailable"):
        ra.particle_sheet(p, p.job(sel.id), n=8)


def test_results_particle_sheet_cached_before_the_version_is_served_when_it_cannot_be_drawn_again(tmp_path,
                                                                                                    monkeypatch):
    """With SHEET_VERSION in the cache name, a sheet cached before it was ignored; when the sheet could not be drawn
    again (the extraction's stacks purged) the endpoint answered 404 where main served the cached sheet. It serves
    that sheet then, as main did; a sheet that can be drawn is drawn again."""
    import numpy as np
    from fastapi.testclient import TestClient
    from celeris import results_api as ra, webapp
    from test_live_gate import _session
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 2, picked=(0, 1), extracted=(0, 1), gate=None)
    one = int(np.asarray(p.table(ex, "particles").read(["uid"])["uid"])[7])
    sel = p.select(ex, np.asarray([one]), label="one")
    rows = p.jobs()
    upd = float(rows.loc[rows["id"] == sel.id, "updated"].iloc[0])
    d = os.path.join(p.job(sel.id).data_path, "snapshots")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"particles_{int(upd * 1000)}.png"), "wb") as fh:
        fh.write(b"cached sheet")

    def purged(prj, job, *a, **k):
        raise ValueError(f"{job.name} has no particle images to show")
    monkeypatch.setattr(ra, "particle_sheet", purged)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    r = c.get("/api/project/results/particles.png", params=dict(job=sel.id), headers={"X-Celeris-Project": p.root})
    assert r.status_code == 200 and r.content == b"cached sheet", (r.status_code, r.content[:40])
    os.remove(os.path.join(d, f"particles_{int(upd * 1000)}.png"))       # none cached: 404, as before
    r = c.get("/api/project/results/particles.png", params=dict(job=sel.id), headers={"X-Celeris-Project": p.root})
    assert r.status_code == 404

def test_mcp_background_jobs_of_two_projects_with_one_name_are_both_followed(tmp_path):
    """MCP's background record (_bg) was keyed by job name only: a job 001_class2d_c started in project A and one of the
    same name in B replaced A's entry - A's progress was lost and, on shutdown, A's running job was not marked
    failed. The record is keyed by project and name now."""
    import json
    import threading
    import pytest
    pytest.importorskip("mcp")
    from celeris import mcp_server as ms
    from celeris.project import Project
    go = threading.Event()
    saved = dict(ms._bg), ms._project
    ms._bg.clear()
    try:
        jobs = []
        for name in ("a", "b"):
            ms.project_open(str(tmp_path / name))
            prj = ms._p()
            j = prj.new_job("Class2D", dict(n_classes=2), [], "c")
            prj.set_status(j, "running")
            ms._background_job(j, lambda: go.wait(10), prj)
            jobs.append((prj, j))
        (pa, ja), (pb, jb) = jobs
        assert ja.name == jb.name
        live = [st for st in ms._bg.values() if st["thread"].is_alive()]
        assert sorted(os.path.basename(st["project"].root) for st in live) == ["a", "b"]
        ms.project_open(pa.root)
        assert json.loads(ms.job_status())[ja.name]["running"] is True
    finally:
        go.set()
        for st in ms._bg.values():
            st["thread"].join(10)
        ms._bg.clear()
        ms._bg.update(saved[0])
        ms._project = saved[1]


def test_the_python_queue_driver_waits_for_a_cleared_input_like_the_dashboards(tmp_path, monkeypatch):
    """A MotionCtf being made again after a clear failed after one micrograph: input_status counts a failed movie job
    with a row as finished, so api's _drive (JobResult.wait) started the Extract queued on it on a part of its
    micrographs, while the dashboard's next_job sees the clear record and holds it. Both drivers use one check now."""
    from types import SimpleNamespace
    import celeris as cel
    from celeris import clearing, scheduler
    from test_clearing import build
    prj, J = build(str(tmp_path))
    clearing.clear(prj, [J["ex"].id, J["mc"].id], confirm=5, log=lambda *a: None)
    clearing.run_again(prj, J["ex"].id, chain=True, log=lambda *a: None)
    with prj._db() as c:                                     # its rebuild failed after one micrograph
        c.execute("DELETE FROM micrographs WHERE job_id=? AND movie_id>1", (J["mc"].id,))
    prj.set_status(prj.job(J["mc"].id), "failed", dict(error="out of memory"))
    assert scheduler.input_status(prj)[J["mc"].id] == "finished"          # (a stopped movie job keeps its rows)
    started = []
    monkeypatch.setattr(scheduler, "claim_job", lambda *a, **k: SimpleNamespace(gpus=None, hold=None,
                                                                                 release=lambda: None))
    monkeypatch.setattr(scheduler, "can_ever_start", lambda *a, **k: True)
    monkeypatch.setattr(scheduler, "start", lambda st, jid, **k: started.append(jid) or SimpleNamespace(pid=-1))
    p = cel.open(prj.root)
    p._drive(prj.job(J["ex"].id))
    assert started == [], started
    ex = prj.job(J["ex"].id)                                             # (as next_job: failed, saying why)
    assert ex.status == "failed" and "cleared" in prj.summary_of(ex)["error"], (ex.status, prj.summary_of(ex))


def test_browse_reads_a_relative_path_in_the_requests_project(client, tmp_path, monkeypatch):
    """A field filled by an upload holds a project path (models/reference.cif); Browse sent it to /api/browse, which
    resolved it against the dashboard process's working directory - another file of that name, or an unrelated
    folder. A relative path is now the project's the page names; a request naming none reads it in the working
    directory, as before (a dashboard without a project)."""
    c, prj, J = client
    mine = os.path.join(prj.root, "models", "reference.cif")
    os.makedirs(os.path.dirname(mine), exist_ok=True)
    open(mine, "w", encoding="utf-8").close()
    elsewhere = tmp_path / "cwd"
    (elsewhere / "models").mkdir(parents=True)
    (elsewhere / "models" / "reference.cif").write_text("", encoding="utf-8")
    monkeypatch.chdir(elsewhere)
    r = c.get("/api/browse", params=dict(path="models/reference.cif"), headers={"X-Celeris-Project": prj.root})
    assert r.status_code == 200 and r.json()["selected"] == mine, r.json().get("selected")
    r = c.get("/api/browse", params=dict(path=str(elsewhere / "models")))       # whole paths: as before
    assert r.status_code == 200 and r.json()["path"] == str(elsewhere / "models")
    from fastapi.testclient import TestClient
    from celeris import webapp
    bare = TestClient(webapp.create(str(tmp_path / "web2")))                   # no project open: the working
    r = bare.get("/api/browse", params=dict(path="models/reference.cif"))      # directory's, as before
    assert r.status_code == 200 and r.json()["selected"] == str(elsewhere / "models" / "reference.cif")
    assert bare.get("/api/browse", params=dict(path=str(elsewhere))).status_code == 200


def test_browse_of_a_project_not_served_is_the_closed_answer_not_another_project(tmp_path):
    """Tab A sends its project and the relative path an upload gave; A is no longer served and B is: /api/browse is not
    an /api/project* call, so the request's project fell back to B and Browse showed B's models/reference.cif. A
    relative path is read only in the project the page names, and a project not served gets the 409 closed answer."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    a, _ = build(str(tmp_path / "a"))
    b, _ = build(str(tmp_path / "b"))
    for prj in (a, b):
        os.makedirs(os.path.join(prj.root, "models"), exist_ok=True)
        open(os.path.join(prj.root, "models", "reference.cif"), "w", encoding="utf-8").close()
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=b.root))      # serves B only
    r = c.get("/api/browse", params=dict(path="models/reference.cif"), headers={"X-Celeris-Project": a.root})
    assert r.status_code == 409 and r.headers.get("X-Celeris-Project-Closed") == "1", (r.status_code, r.text[:200])
    r = c.get("/api/browse", params=dict(path="models/reference.cif"), headers={"X-Celeris-Project": b.root})
    assert r.status_code == 200 and r.json()["selected"] == os.path.join(b.root, "models", "reference.cif")


def test_mcp_background_helpers_keep_the_project_the_tool_made_the_job_in(tmp_path, monkeypatch):
    """MCP runs synchronous tools on worker threads: a project_open(B) between new_job's _p() (the job made in A) and
    its background helper registered A's job under B, and a failure was written to B's job of that number. The tool's
    project is passed to the helpers."""
    import threading
    import pytest
    pytest.importorskip("mcp")
    from celeris import jobs as jobs_mod, mcp_server as ms, scheduler
    from celeris.project import Project
    a, b = Project(str(tmp_path / "a")), Project(str(tmp_path / "b"))
    b.new_job("Class2D", dict(n_classes=2), [], "other")                 # B's job 1: must stay as it is
    calls = []
    monkeypatch.setattr(ms, "_p", lambda: calls.append(1) or (a if len(calls) == 1 else b))
    monkeypatch.setattr(jobs_mod, "new_job", lambda prj, t, i, s, label: prj.new_job("Class2D", dict(n_classes=2),
                                                                                     [], label))
    go = threading.Event()

    def boom(prj, jid, **k):
        go.wait(10)
        raise RuntimeError("out of memory")
    monkeypatch.setattr(scheduler, "run_job", boom)
    saved = dict(ms._bg)
    ms._bg.clear()
    try:
        ms.new_job("NotARegisteredType", {}, {}, "mine")
        (key, st), = ms._bg.items()
        go.set()
        st["thread"].join(10)
        assert key[0] == os.path.realpath(a.root) and st["project"] is a, key
        assert a.job(1).status == "failed" and b.job(1).status != "failed"
    finally:
        go.set()
        ms._bg.clear()
        ms._bg.update(saved)


def test_python_api_sample_fasta_reads_a_file(tmp_path):
    """Project.sample_fasta(path) read the file with `open`, which in celeris/api.py is the module's own open(project)
    (cel.open): any FASTA path raised TypeError. It reads with the built-in open."""
    import celeris as cel
    from celeris.project import Project
    Project(str(tmp_path / "prj"))
    fa = tmp_path / "s.fasta"
    fa.write_text(">test protein copies=2\nMKKLLPTAAAGLLLLAAQPAMA\n", encoding="utf-8")
    prj = cel.open(str(tmp_path / "prj"))
    smp, added, updated = prj.sample_fasta(str(fa))
    assert added and not updated
