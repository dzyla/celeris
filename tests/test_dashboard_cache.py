# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's polling costs: the preview worker (micview.warm) remembers what it made and does almost no file
system calls on a pass with nothing to do, yet sees new micrographs, re-runs and deleted previews; the job list
(/api/project) reads summaries again when the catalog row changes, reads a project's summaries when it opens (threads
at once), and shares one Project per root.

    pytest -q tests/test_dashboard_cache.py
"""
import json
import os
import time

import pytest

from celeris import micview
from celeris.project import Project


def _stats(prj, mc, stem, sub="movies"):
    d = os.path.join(prj.root, "data", f"{mc.id:03d}", "Stats", sub)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, stem + ".json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(dict(defocus_u=1e4, defocus_v=1.1e4), f)
    return p


@pytest.fixture
def warm_env(tmp_path, monkeypatch):
    """A project with a running MotionCtf job; the preview makers write placeholder files (no micrographs here)
    and count; every file-system stat of the worker is counted."""
    prj = Project(str(tmp_path / "p"))
    mc = prj.new_job("MotionCtf", dict(apix=1.0))
    prj.set_status(mc, "running")
    made, stats = [], []

    def maker(kind):
        def f(project, job, stem):
            made.append((kind, stem))
            p = micview._preview(project, job, stem, kind)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as fh:
                fh.write(b"x")
        return f
    monkeypatch.setattr(micview, "_detail", maker(".json"))
    monkeypatch.setattr(micview, "_spectrum_png", maker(".ps.png"))
    monkeypatch.setattr(micview, "_raw_png", maker(".png"))
    real = micview._mtime_ns
    monkeypatch.setattr(micview, "_mtime_ns", lambda p: stats.append(p) or real(p))
    micview._warmed.clear()
    return prj, mc, made, stats


def test_warm_skips_done_micrographs(warm_env):
    prj, mc, made, stats = warm_env
    for i in range(3):
        _stats(prj, mc, f"mic{i}")
    assert micview.warm(prj) == 3 and len(made) == 9
    stats.clear()
    assert micview.warm(prj) == 0
    assert len(stats) == 2                       # the Preview folder only: no stats file, no preview file

    _stats(prj, mc, "mic3")                      # a new micrograph of the running job
    stats.clear()
    assert micview.warm(prj) == 1 and made[-1][1] == "mic3"
    assert len([p for p in stats if p.endswith(".json") and "Stats" in p]) == 1     # only the new stats file

    prj.set_status(mc, "finished")               # finished: every stats file looked at once, then skipped
    assert micview.warm(prj) == 0
    stats.clear()
    assert micview.warm(prj) == 0 and len(stats) == 1     # the Preview folder


def test_warm_sees_deleted_previews_and_reruns(warm_env):
    prj, mc, made, stats = warm_env
    st = [_stats(prj, mc, f"mic{i}") for i in range(2)]
    prj.set_status(mc, "finished")
    assert micview.warm(prj) == 2
    assert micview.warm(prj) == 0

    time.sleep(0.05)       # folder mtimes tick with the kernel's coarse clock (4-10 ms on ext4): a delete in the
    # same tick as the last write leaves the folder's mtime unchanged, which no deletion by hand can do
    os.remove(micview._preview(prj, mc, "mic1", ".png"))         # deleted by hand: made again
    assert micview.warm(prj) == 1 and made[-1] == (".png", "mic1")
    assert micview.warm(prj) == 0

    later = time.time() + 30                     # run again: its stats files rewritten, newer than the previews
    os.utime(st[0], (later, later))
    prj.set_status(mc, "running")
    prj.set_status(mc, "finished")
    assert micview.warm(prj) == 1 and made[-1][1] == "mic0"


def test_warm_gives_up_on_failing_micrograph(warm_env, monkeypatch):
    prj, mc, made, stats = warm_env
    _stats(prj, mc, "bad")
    prj.set_status(mc, "finished")
    calls = []
    monkeypatch.setattr(micview, "_detail", lambda *a: calls.append(1) or (_ for _ in ()).throw(OSError("half")))
    monkeypatch.setattr(micview, "_RETRY_S", 0.0)
    for _ in range(6):
        assert micview.warm(prj) == 0
    assert len(calls) == micview._TRIES
    stats.clear()
    micview.warm(prj)
    assert len(stats) == 1                       # given up: the job is skipped


def test_job_list_summaries_follow_the_catalog(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import webapp
    monkeypatch.setattr("celeris.webapp_routes.JOBS_SHARE_S", 0.0)     # (each call its own answer: the sweep is what is tested)
    prj = Project(str(tmp_path / "p"))
    jobs = [prj.new_job("Select", {}) for _ in range(12)]
    for i, j in enumerate(jobs):
        prj.set_status(j, "finished", dict(n=i))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    H = {"x-celeris-project": prj.root}

    def summ():
        return {j["id"]: j["summary"] for j in c.get("/api/project", headers=H).json()["jobs"]}
    assert summ()[jobs[3].id] == dict(n=3)
    prj.write_summary(jobs[3], dict(n=33))       # through the project: `updated` changes, read at once
    assert summ()[jobs[3].id] == dict(n=33)

    with prj._db() as con:                       # an old job, written some other way: seen by the sweep
        con.execute("UPDATE jobs SET updated=? WHERE id IN (%s)" % ",".join(str(j.id) for j in jobs),
                    (time.time() - 3600,))
    summ()
    with open(os.path.join(jobs[5].path, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(n=55), f)
    os.utime(os.path.join(jobs[5].path, "summary.json"), (time.time() + 5, time.time() + 5))
    seen = [summ()[jobs[5].id] for _ in range(4)]
    assert seen[-1] == dict(n=55)


def test_first_job_list_reads_summaries_ahead_and_in_threads(tmp_path, monkeypatch):
    """A project's summaries are read when its Project is made (a thread: _after_open), by threads at once when there
    are many (a network disk: ~5 ms a file), so the first click on the project reads none; the answer is the same."""
    import threading
    from fastapi.testclient import TestClient
    from celeris import webapp
    monkeypatch.setattr("celeris.webapp_routes.JOBS_SHARE_S", 0.0)
    prj = Project(str(tmp_path / "p"))
    jobs = [prj.new_job("Select", {}) for _ in range(40)]
    for i, j in enumerate(jobs):
        prj.set_status(j, "finished", dict(n=i))
    reads = []
    real_open = open

    def counting_open(f, *a, **k):
        if str(f).endswith("summary.json"):
            reads.append(threading.current_thread().name)
        return real_open(f, *a, **k)
    monkeypatch.setattr("celeris.webapp_reads.open", counting_open, raising=False)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    H = {"x-celeris-project": prj.root}
    assert c.get("/api/projects/served", headers=H).status_code == 200
    t0 = time.time()
    while time.time() - t0 < 20 and (len(reads) < 40 or any(t.name in ("project-opened", "project-summaries") for t in threading.enumerate())):
        time.sleep(0.05)
    assert len(reads) == 40 and all(n.startswith("summaries") for n in reads)     # ahead, by the pool's threads
    reads.clear()
    got = {j["id"]: j["summary"] for j in c.get("/api/project", headers=H).json()["jobs"]}
    assert got == {j.id: dict(n=i) for i, j in enumerate(jobs)} and reads == []


def test_one_project_per_root(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import project as project_mod, webapp
    prj = Project(str(tmp_path / "p"))
    made = []
    orig = project_mod.Project.__init__

    def init(self, *a, **k):
        made.append(1)
        orig(self, *a, **k)
    monkeypatch.setattr(project_mod.Project, "__init__", init)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    H = {"x-celeris-project": prj.root}
    for _ in range(5):
        assert c.get("/api/project", headers=H).status_code == 200
    first = len(made)
    for _ in range(5):
        assert c.get("/api/project", headers=H).status_code == 200
    assert len(made) == first


def _chain(prj, n=5):
    """Select jobs, each made from the one before (a lineage of n), finished."""
    jobs = []
    for i in range(n):
        j = prj.new_job("Select", {}, inputs=[jobs[-1].id] if jobs else ())
        prj.set_status(j, "finished", dict(n=i))
        jobs.append(j)
    return jobs


def test_job_page_from_one_catalog_read(tmp_path, monkeypatch):
    """/api/project/job: the job, its lineage and dependents from one read of the catalog (it was a query per
    ancestor: ~1 s on a Windows drive), its folder listed again only when a folder in it changed."""
    from fastapi.testclient import TestClient
    from celeris import project as project_mod, webapp, webapp_jobs
    monkeypatch.setattr(webapp_jobs, "LISTING_SETTLE_S", 0.0)   # (folders made just now: else walked again at once)
    prj = Project(str(tmp_path / "p"))
    jobs = _chain(prj)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    H = {"x-celeris-project": prj.root}
    assert c.get("/api/project", headers=H).status_code == 200
    opened, walked = [], []
    orig_db, orig_walk = project_mod.Project._db, os.walk
    monkeypatch.setattr(project_mod.Project, "_db", lambda self: opened.append(1) or orig_db(self))
    monkeypatch.setattr(webapp.os, "walk", lambda *a, **k: walked.append(a[0]) or orig_walk(*a, **k))

    def page():
        r = c.get("/api/project/job", params=dict(job=jobs[2].name), headers=H)
        assert r.status_code == 200, r.text
        return r.json()
    d = page()
    assert d["lineage"] == [j.name for j in jobs[2::-1]] and d["dependents"] == [jobs[3].name]
    assert d["summary"] == dict(n=2) and d["final"] is False
    assert len(opened) == 0 and len(walked) == 1          # the dashboard's open read connection; one walk
    page()
    assert len(walked) == 1 and len(opened) == 0          # nothing changed: the listing kept

    os.makedirs(os.path.join(jobs[2].path, "figures"), exist_ok=True)      # a figure added: listed at once
    with open(os.path.join(jobs[2].path, "figures", "x.png"), "wb") as f:
        f.write(b"png")
    later = time.time() + 5                               # (a coarse clock: the folder's time moves)
    os.utime(jobs[2].path, (later, later))
    d = page()
    assert any(f["path"].endswith("figures/x.png") for f in d["files"]) and len(walked) == 2, (walked, d["files"])
    with open(os.path.join(jobs[2].path, "figures", "y.png"), "wb") as f:   # in a sub-folder already listed
        f.write(b"png")
    os.utime(os.path.join(jobs[2].path, "figures"), (later + 5, later + 5))
    assert any(f["path"].endswith("figures/y.png") for f in page()["files"])

    prj.write_summary(jobs[2], dict(n=22))                # through the project: seen at once
    prj.mark_final(jobs[2], note="x")
    os.utime(os.path.join(prj.root, "final.json"), (later + 10, later + 10))
    d = page()
    assert d["summary"] == dict(n=22) and d["final"] is True
    new = prj.new_job("Select", {}, inputs=[jobs[2].id])  # a new job made from it: a dependent at once
    assert page()["dependents"] == [jobs[3].name, new.name]


def test_volume_payload_cached_in_the_jobs_data_folder(tmp_path, monkeypatch):
    """/api/project/volume and /api/project/mapviews: made once per map version and options, kept in the map's own
    job's data folder (a dashboard started again reads them there), made again when the map changes."""
    import numpy as np
    from fastapi.testclient import TestClient
    from celeris import gallery, webapp
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Refine3D", {})
    prj.set_status(j, "finished", {})
    vol = np.random.default_rng(0).normal(size=(32, 32, 32)).astype(np.float32)
    vol[10:22, 10:22, 10:22] += 4
    mp = j.out("map.mrc")
    prj.write_mrc(mp, vol, 2.0)
    rel = prj.rel(mp)
    made = []
    real_payload, real_views = gallery.volume_payload, gallery.map_views
    monkeypatch.setattr(gallery, "volume_payload", lambda *a, **k: made.append("v") or real_payload(*a, **k))
    monkeypatch.setattr(gallery, "map_views", lambda *a, **k: made.append("m") or real_views(*a, **k))
    H = {"x-celeris-project": prj.root}

    def get(c, size=64):
        r = c.get("/api/project/volume", params=dict(path=rel, size=size), headers=H)
        assert r.status_code == 200, r.text
        return r.content

    def on_disk(n):
        d = os.path.join(j.data_path, "volumes")
        for _ in range(100):                              # written by a thread after the answer
            if os.path.isdir(d) and len([f for f in os.listdir(d) if f.endswith(".bin")]) == n:
                return sorted(os.listdir(d))
            time.sleep(0.05)
        raise AssertionError(os.listdir(d) if os.path.isdir(d) else "no volumes folder")

    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    a = get(c)
    assert get(c) == a and made == ["v"]
    # the browser's revisit: the payload's ETag gives a 304 and no body (another encoding: another tag)
    r = c.get("/api/project/volume", params=dict(path=rel, size=64), headers=dict(H, **{"accept-encoding": "gzip"}))
    tag = r.headers["etag"]
    r = c.get("/api/project/volume", params=dict(path=rel, size=64),
              headers=dict(H, **{"accept-encoding": "gzip", "if-none-match": tag}))
    assert r.status_code == 304 and not r.content
    r = c.get("/api/project/volume", params=dict(path=rel, size=64),
              headers=dict(H, **{"accept-encoding": "identity", "if-none-match": tag}))
    assert r.status_code == 200 and r.content == a
    first = on_disk(1)
    get(c, 48)                                            # other options: another payload beside it
    on_disk(2)
    views = c.get("/api/project/mapviews", params=dict(path=rel), headers=H).json()
    assert made == ["v", "v", "m"]

    c2 = TestClient(webapp.create(str(tmp_path / "web2"), project_dir=prj.root))     # started again: from disk
    assert get(c2) == a
    assert c2.get("/api/project/mapviews", params=dict(path=rel), headers=H).json() == views
    assert made == ["v", "v", "m"]

    later = time.time() + 5                               # the map written again: made anew, the old ones dropped
    prj.write_mrc(mp, vol * 2, 2.0)
    os.utime(mp, (later, later))
    get(c2)
    assert made[-1] == "v"
    assert on_disk(1) != first
def test_mic_rows_reparse_only_changed_stats(tmp_path):
    """The dashboard polls mic_rows while a movie job runs: a stats file is parsed again only when it changed."""
    import json
    import os
    import time
    from celeris import micview
    p = Project(str(tmp_path / "prj"))
    mc = p.new_job("MotionCtf", {}, [], "mc")
    d = os.path.join(p.root, "data", f"{mc.id:03d}", "Stats")
    os.makedirs(d)
    for i, df in enumerate((10000.0, 20000.0)):
        with open(os.path.join(d, f"m{i}.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(defocus_u=df, defocus_v=df, fit_res_a=3.0, frames=40), fh)
    a = micview.mic_rows(p, mc)
    assert [r["defocus_a"] for r in a] == [10000, 20000]
    time.sleep(0.01)
    with open(os.path.join(d, "m1.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(defocus_u=25000.0, defocus_v=25000.0, fit_res_a=3.5, frames=40), fh)
    b = {r["stem"]: r for r in micview.mic_rows(p, mc)}
    assert b["m1"]["defocus_a"] == 25000 and b["m1"]["ctf_fit_a"] == 3.5 and b["m0"]["defocus_a"] == 10000


def test_one_way_view_searched_once(tmp_path, monkeypatch):
    """A gallery load does not search the classes' angles again for the same class file and populations."""
    import numpy as np
    from celeris import gallery, orient2d
    calls = []
    monkeypatch.setattr(orient2d, "class_angles", lambda imgs, pops: calls.append(1) or np.zeros(len(imgs)))
    monkeypatch.setattr(orient2d, "rotate", lambda imgs, turn: imgs)
    monkeypatch.setattr(gallery, "_one_way_cache", {})
    p = tmp_path / "classes.mrcs"
    p.write_bytes(b"x")
    imgs, pops = np.zeros((2, 4, 4)), np.array([3, 1])
    gallery._one_way(str(p), imgs, pops)
    gallery._one_way(str(p), imgs, pops)
    assert len(calls) == 1
    gallery._one_way(str(p), imgs, np.array([1, 3]))         # other populations: the largest class differs
    assert len(calls) == 2


def test_mic_state_says_why_a_micrograph_cannot_be_shown(tmp_path):
    import json
    import os
    from celeris import micview
    p = Project(str(tmp_path / "prj"))
    mc = p.new_job("MotionCtf", {}, [], "mc")
    d = os.path.join(p.root, "data", f"{mc.id:03d}", "Stats")
    os.makedirs(d)
    mic = os.path.join(p.root, "m0.mrc")
    with open(os.path.join(d, "m0.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(micrograph=mic), fh)
    open(mic, "w", encoding="utf-8").close()
    assert micview.mic_state(p.root, mc.id, "m0")["ok"]
    os.remove(mic)                                              # gone, and nothing recorded it
    s = micview.mic_state(p.root, mc.id, "m0")
    assert not s["ok"] and not s["purged"] and "missing" in s["message"] and "cannot be made again" in s["message"]
    p.update_params(mc, purged=True)
    s = micview.mic_state(p.root, mc.id, "m0")
    assert not s["ok"] and s["purged"] and "purged" in s["message"]


def test_file_browser_sorts_by_name_or_time(tmp_path):
    """The file browser (/api/browse): name order (folders, particle files, the rest) or newest first, sorted before
    the listing cap so the newest are never the ones left out."""
    import os
    from celeris import webapp
    (tmp_path / "sub_b").mkdir(); (tmp_path / "sub_a").mkdir()
    for i, n in enumerate(("c.txt", "a.txt", "b.txt")):
        p = tmp_path / n; p.write_text("x", encoding="utf-8"); os.utime(p, (1e9 + i * 100, 1e9 + i * 100))   # c oldest, b newest
    os.utime(tmp_path / "sub_a", (1e9, 1e9)); os.utime(tmp_path / "sub_b", (2e9, 2e9))
    by_name = webapp.list_dir(str(tmp_path))
    assert [d["name"] for d in by_name["dirs"]] == ["sub_a", "sub_b"] and [f["name"] for f in by_name["files"]] == ["a.txt", "b.txt", "c.txt"]
    by_time = webapp.list_dir(str(tmp_path), sort="time")
    assert by_time["sort"] == "time"
    assert [d["name"] for d in by_time["dirs"]] == ["sub_b", "sub_a"] and [f["name"] for f in by_time["files"]] == ["b.txt", "a.txt", "c.txt"]
    from celeris import webapp_browse
    old = webapp_browse.LIST_CAP
    try:
        webapp_browse.LIST_CAP = 3
        cut = webapp.list_dir(str(tmp_path), sort="time")
        assert cut["truncated"] and [f["name"] for f in cut["files"]] == ["b.txt"]          # the newest file kept
    finally:
        webapp_browse.LIST_CAP = old


def test_file_browser_filters_by_kind_and_opens_a_typed_file(tmp_path):
    """Browse… of a map field lists folders and map files only (filtered before the listing cap; the others counted);
    a typed or pasted file path comes back as `selected` (the dialog then uses it at once)."""
    from celeris import webapp
    (tmp_path / "sub").mkdir()
    for n in ("a.mrc", "b.MAP", "emd_1.map.gz", "notes.md", "x.csv", "c.ccp4"):
        (tmp_path / n).write_text("x", encoding="utf-8")
    d = webapp.list_dir(str(tmp_path), ext=".mrc,.map,.ccp4,.map.gz")
    assert [f["name"] for f in d["files"]] == ["a.mrc", "b.MAP", "c.ccp4", "emd_1.map.gz"] and d["hidden_files"] == 2
    assert [x["name"] for x in d["dirs"]] == ["sub"]
    assert len(webapp.list_dir(str(tmp_path))["files"]) == 6
    t = webapp.list_dir(str(tmp_path / "a.mrc"), ext=".star")
    assert t["selected"] == str(tmp_path / "a.mrc") and t["path"] == str(tmp_path)


def test_class_thumbnails_are_kept_by_content(monkeypatch):
    """A gallery's PNGs (gallery._thumb) are encoded once per image: the same pixels give the kept data URI (a Class2D of
    50 classes: 100 PNGs, 0.24 of 0.35 s on every load of its page), other pixels or another size a new one."""
    import numpy as np
    from celeris import gallery
    made = []
    real = gallery._thumb_png
    monkeypatch.setattr(gallery, "_thumb_png", lambda a, px: made.append(px) or real(a, px))
    monkeypatch.setattr(gallery, "_thumb_cache", type(gallery._thumb_cache)())
    rng = np.random.default_rng(0)
    x = rng.random((3, 64, 64), dtype=np.float32)
    first = [gallery._thumb(i) for i in x]
    again = [gallery._thumb(i.astype(np.float64)) for i in x]           # (the same pixels as another dtype)
    assert first == again and len(made) == 3 and first[0].startswith("data:image/png;base64,")
    y = x[0].copy()
    y[5, 5] += 1.0
    assert gallery._thumb(y) != first[0] and gallery._thumb(x[0], 32) != first[0] and len(made) == 5
    monkeypatch.setattr(gallery, "THUMB_CACHE", 2)
    gallery._thumb(rng.random((64, 64)))
    assert len(gallery._thumb_cache) == 2


def test_a_read_answer_looks_up_each_job_row_once(tmp_path, monkeypatch):
    """Project.reading() (a tomogram page's answers: tomoview_api.call): job() reads each row once inside the block -
    an overview asked for 249 rows, each a connection opened and closed, 1.8 of 2.0 s on a network file system -
    and as before outside it."""
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    a = prj.new_job("Select", {"x": 1}, [], "one")
    b = prj.new_job("Select", {}, [a], "two")
    opened = []
    real = Project._db
    monkeypatch.setattr(Project, "_db", lambda self, *x, **k: opened.append(1) or real(self, *x, **k))
    with prj.reading():
        for _ in range(3):
            assert prj.job(a.name).params["x"] == 1 and prj.job(b.id).inputs == [a.id]
        assert prj.lineage(b.name) == [b.name, a.name]
        n = len(opened)
        prj.job(a.name).params["x"] = 2                  # (each call its own Job: a change made to one is not shared)
        assert prj.job(a.name).params["x"] == 1
    assert n <= 4, n
    opened.clear()
    prj.job(a.name), prj.job(a.name)
    assert len(opened) == 2


def _closure_value(fn, name):
    """The value a closure variable `name` has, searched through the closures of fn and the functions they hold."""
    seen, todo = set(), [fn]
    while todo:
        f = todo.pop()
        if id(f) in seen or not hasattr(f, "__code__"):
            continue
        seen.add(id(f))
        for var, cell in zip(f.__code__.co_freevars, f.__closure__ or ()):
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if var == name:
                return v
            if callable(v):
                todo.append(v)
    raise KeyError(name)


def test_payload_build_locks_are_given_back(tmp_path, monkeypatch):
    """The per-payload build lock (webapp_views._cached_payload vol_busy) is taken back after a failed build and after
    an answer from memory: a map that fails to load left one lock per request key for the dashboard's life, and each
    payload served from memory one more."""
    import numpy as np
    from fastapi.testclient import TestClient
    from celeris import gallery, webapp
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Refine3D", {})
    prj.set_status(j, "finished", {})
    mp = j.out("map.mrc")
    prj.write_mrc(mp, np.random.default_rng(0).normal(size=(24, 24, 24)).astype(np.float32), 2.0)
    H = {"x-celeris-project": prj.root}
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    ep = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/api/project/volume")
    busy = _closure_value(ep, "vol_busy")
    c = TestClient(app, raise_server_exceptions=False)
    real = gallery.volume_payload

    def broken(*a, **k):
        raise ValueError("the map cannot be read")
    monkeypatch.setattr(gallery, "volume_payload", broken)
    for size in (40, 48, 56):
        assert c.get("/api/project/volume", params=dict(path=prj.rel(mp), size=size), headers=H).status_code >= 400
    assert busy == {}
    monkeypatch.setattr(gallery, "volume_payload", real)
    for _ in range(3):                                    # made, then from memory
        assert c.get("/api/project/volume", params=dict(path=prj.rel(mp), size=64), headers=H).status_code == 200
    assert busy == {}
