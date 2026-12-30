# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Starred micrographs (stars.py, starred.py, stars_api.py): stars belong to the project and the movie (one star seen
from every MotionCtf / picking job of that movie), tags and notes, the revision readers poll, the Starred job's snapshot
as a micrographs input restricted to the starred set (Pick, ManualPick, the movie pipeline's Pick / Extract run),
RELION export, rendered figures, the endpoints, and stars written while a running job writes the catalog. CPU only."""
import json
import os
import subprocess
import sys
import threading
import zipfile

import numpy as np
import pytest

from celeris import jobs, stars
from celeris.project import Project


def _project(tmp_path, n=6, two_mc=True, apix=1.0, bin=1):
    import mrcfile
    from celeris import preprocess as pp
    p = Project(str(tmp_path / "prj"))
    movies = []
    for i in range(n):
        f = tmp_path / "raw" / f"mov{i:02d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(bytes([i]) * 64)
        movies.append(str(f))
    imp = p.import_movies(movies)
    rng = np.random.default_rng(0)
    mcs = []
    for k in range(2 if two_mc else 1):
        mc = p.new_job("MotionCtf", {"apix": apix, "bin": bin, "kv": 300.0, "cs_mm": 2.7, "amp_contrast": 0.1}, [imp], f"mc{k}")
        ids = p.movies()["id"].tolist()
        for m, mid in enumerate(ids if k == 0 else ids[:3]):    # the second MotionCtf job: only the first 3 movies
            path = tmp_path / "prj" / "data" / f"{mc.id:03d}" / f"mov{m:02d}.mrc"
            path.parent.mkdir(parents=True, exist_ok=True)
            with mrcfile.new(str(path), overwrite=True) as f:
                f.set_data(rng.normal(size=(200, 300)).astype(np.float32))
            p.add_micrograph(mc, int(mid), str(path), 2.0, (200, 300), pp.CTFFit(15000, 14000, 10.0, 4.0, 1.0, {}),
                             meta=dict(motion_path_a=5.0))
        p.set_status(mc, "finished", {})
        mcs.append(mc)
    return p, imp, mcs


def test_star_unstar_tags_across_jobs(tmp_path):
    p, imp, (mc0, mc1) = _project(tmp_path)
    r0 = stars.rev(p)
    s = p.star("mov01", tags="publication", job=mc0.name)            # starred on mc0's page
    assert s["stem"] == "mov01" and s["tags"] == ["publication"] and s["job"] == mc0.name and s["movie_id"]
    assert stars.rev(p) == r0 + 1
    # the same micrograph from another job's page: one star, tags added, where it was first starred kept
    s = p.star("mov01", add_tags=["picking", "Publication"], job=mc1.name)
    assert s["tags"] == ["publication", "picking"] and s["job"] == mc0.name
    s = p.star("mov01", remove_tags="publication", note="nice views")
    assert s["tags"] == ["picking"] and s["note"] == "nice views"
    p.star("mov03")
    df = p.stars()
    assert list(df["stem"]) == ["mov01", "mov03"]
    assert list(p.stars(tags="picking")["stem"]) == ["mov01"] and list(p.stars(tags="untagged")["stem"]) == ["mov03"]
    assert p.unstar("mov03") and not p.unstar("mov03")
    with pytest.raises(ValueError):
        p.star("no_such_movie")
    # the cached read: the same rows object while the revision is the same
    a, b = stars.read(p), stars.read(p)
    assert a is b
    p.star("mov02")
    assert stars.read(p)[0] == a[0] + 1
    # tilt series stars: their own kind, not micrographs
    p.star("TS_01", kind="tilt_series", tags=["example"])
    assert "TS_01" not in list(p.stars()["name"]) and list(p.stars(kind="tilt_series")["name"]) == ["TS_01"]
    # another Project object (another process) sees the same stars
    assert set(Project(p.root).stars()["stem"]) == {"mov01", "mov02"}


def test_cluster_node_never_writes_stars(tmp_path, monkeypatch):
    p, _, _ = _project(tmp_path, two_mc=False)
    node = tmp_path / "node.db"
    import shutil
    shutil.copy(p.db_path, node)
    monkeypatch.setenv("CELERIS_CATALOG", str(node))
    monkeypatch.setenv("CELERIS_CATALOG_ROOT", p.root)
    q = Project(p.root)
    assert q.remote
    with pytest.raises(ValueError):
        q.star("mov00")


def _starred(p, settings=None, inputs=None):
    from celeris.starred import run_starred
    j = jobs.new_job(p, "Starred", inputs or {}, settings or {})
    run_starred(p, j)
    return p.job(j.id)


def test_starred_job_is_a_micrographs_input(tmp_path, monkeypatch):
    from celeris import curate, manualpick, pipeline
    from celeris.starred import data_of
    p, imp, (mc0, mc1) = _project(tmp_path)
    for s in ("mov00", "mov02", "mov04"):
        p.star(s, tags=["picking"] if s != "mov04" else ["publication"])
    j = _starred(p)
    assert j.status == "finished" and j.params["micrographs"] == mc0.id          # mc0 holds all three
    d = data_of(j)
    assert [r["stem"] for r in d["rows"]] == ["mov00", "mov02", "mov04"] and all(r["in_set"] for r in d["rows"])
    s = p.summary_of(j)
    assert s["micrographs"] == 3 and s["in_set"] == 3 and s["tags"] == {"picking": 2, "publication": 1}
    # tags: only picking; the MotionCtf job chosen by hand: mc1 (has mov00..02) - mov04 shown, not in the set
    j2 = _starred(p, {"tags": "picking"}, {"micrographs": mc1.id})
    assert [r["stem"] for r in data_of(j2)["rows"]] == ["mov00", "mov02"]
    j3 = _starred(p, {}, {"micrographs": mc1.id})
    rows = {r["stem"]: r for r in data_of(j3)["rows"]}
    assert rows["mov00"]["mc"] == mc1.id and rows["mov04"]["mc"] == mc0.id and not rows["mov04"]["in_set"]
    assert p.summary_of(j3)["in_set"] == 2 and p.summary_of(j3)["warnings"]
    # Pick on the Starred job: micrographs = its MotionCtf job, curate = the Starred job
    pk = jobs.new_job(p, "Pick", {"micrographs": j.id}, {"diameter_a": 100})
    assert pk.params["micrographs"] == mc0.id and pk.params["curate"] == j.id and j.id in pk.inputs
    ids = dict(zip(p.movies()["stem"], p.movies()["id"]))
    assert [curate.accepted(p, j, ids[f"mov{i:02d}"]) for i in range(6)] == [True, False, True, False, True, False]
    # ManualPick on it: only the starred micrographs are shown and picked
    mp = jobs.new_job(p, "ManualPick", {"micrographs": j.id}, {"diameter_a": 100})
    assert mp.params["micrographs"] == mc0.id and mp.params["curate"] == j.id
    assert list(manualpick.micrographs(p, mp)["stem"]) == ["mov00", "mov02", "mov04"]
    # the movie pipeline (Pick and Extract of these picks) runs only the starred micrographs
    seen = {"pick": [], "extract": []}
    def pick(project, job, i, **k):                  # (a pick kept on each, as a Pick writes them: Extract takes
        seen["pick"].append(int(i))                  # only micrographs with kept picks)
        project.add_picks(job, int(i), dict(xy_a=np.full((1, 2), 100.0), score=np.ones(1), local_std=np.ones(1)),
                          np.ones(1, bool), 0.0)
    monkeypatch.setattr(pipeline, "process_movie_pick", pick)
    monkeypatch.setattr(pipeline, "process_movie_extract", lambda project, job, i, **k: seen["extract"].append(int(i)))
    monkeypatch.setattr(pipeline, "ensure_box", lambda project, job: job)
    pipeline.run(p, [pk], finish_jobs=False, log=lambda *a: None)
    assert sorted(seen["pick"]) == sorted(ids[s] for s in ("mov00", "mov02", "mov04"))
    ex = p.new_job("Extract", {"picks": pk.id, "box_px": 64}, [pk], "ex")
    pipeline.run(p, [ex], finish_jobs=False, log=lambda *a: None)
    assert sorted(seen["extract"]) == sorted(seen["pick"])
    # DeepPick / TemplateMatch / FilamentNet take it the same way (their curate setting)
    x = jobs.new_job(p, "DeepPick", {"micrographs": j.id}, {"diameter_a": 100})
    assert x.params["curate"] == j.id and x.params["micrographs"] == mc0.id
    reg = jobs.registry()
    for t in ("TemplateMatch", "FilamentNet"):
        assert "Starred" in next(i for i in reg[t].inputs if i.name == "micrographs").types
    # a Starred job without micrographs (no stars at all) is refused as an input
    for s in ("mov00", "mov02", "mov04"):
        p.unstar(s)
    empty = _starred(p)
    with pytest.raises(ValueError):
        jobs.new_job(p, "Pick", {"micrographs": empty.id}, {"diameter_a": 100})


def test_starred_relion_export_and_refresh(tmp_path):
    from celeris import export, starred
    p, imp, (mc0, _) = _project(tmp_path)
    p.star("mov01")
    p.star("mov05")
    j = _starred(p)
    path = export.export(p, j, "relion")
    from celeris.star import read_star
    b = read_star(path)
    mics = b["micrographs"]
    assert len(mics) == 2 and all(x.endswith(("mov01.mrc", "mov05.mrc")) for x in mics["rlnMicrographName"])
    assert "rlnDefocusU" in mics
    assert p.summary_of(j)["files"]["relion"].endswith("starred_micrographs_ctf.star")
    # stars added since: Update in place while nothing uses it
    p.star("mov03")
    n = starred.refresh(p, j)
    assert n.id == j.id and len(starred.data_of(n)["rows"]) == 3
    g = starred.gallery(p, j)
    assert g["new"] == [] and g["updatable"] and g["rows"][0]["apix"] == 2.0 and g["rows"][0]["nx"] == 300
    # a job uses it (started): Update makes a new Starred job, the old one keeps its snapshot
    pk = jobs.new_job(p, "Pick", {"micrographs": j.id}, {"diameter_a": 100})
    p.set_status(pk, "running")
    p.star("mov04")
    assert starred.gallery(p, j)["new"] == ["mov04"] and not starred.gallery(p, j)["updatable"]
    n2 = starred.refresh(p, j)
    assert n2.id != j.id and n2.type == "Starred" and len(starred.data_of(n2)["rows"]) == 4
    assert len(starred.data_of(j)["rows"]) == 3


def test_relion_accumulated_motion_in_movie_pixels(tmp_path):
    """rlnAccumMotionTotal is the drift in pixels of the movie, also for binned micrographs: the unit RELION's own
    motion correction writes (measured on a movie of known drift; not Angstrom, and not pixels of the micrograph)."""
    from celeris import export
    from celeris.star import read_star
    p, imp, (mc0,) = _project(tmp_path, two_mc=False, apix=0.8, bin=2)
    for name in ("corrected_micrographs.star", "micrographs_ctf.star"):
        export.export(p, mc0, "relion")
        mics = read_star(mc0.out(name))["micrographs"]
        assert np.allclose(mics["rlnAccumMotionTotal"], 5.0 / 0.8), name     # (motion_path_a 5 A, movie pixel 0.8 A)


def test_render_png_and_zip(tmp_path):
    from PIL import Image
    from celeris import starred
    p, imp, (mc0, _) = _project(tmp_path)
    p.star("mov00", tags="publication")
    p.star("mov01")
    j = _starred(p)
    im = Image.open(__import__("io").BytesIO(starred.render_png(p, mc0, "mov00", size=150, lowpass_a=10, bar_a=0)))
    assert max(im.size) == 150 and im.mode == "RGB"
    a = np.asarray(im)
    assert (a == 255).all(axis=2).sum() > 20                      # the white scale bar
    full = Image.open(__import__("io").BytesIO(starred.render_png(p, mc0, "mov00", bar_a=-1, bar="dark")))
    assert full.size == (300, 200)
    assert starred.nice_bar_a(600) == 100 and starred.nice_bar_a(3000) == 500 and starred.bar_label(500) == "50 nm"
    z = starred.zip_all(p, j, size=100)
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
    assert sorted(n for n in names if n.endswith(".png")) == [f"j{j.id:03d}_mov00_100px.png", f"j{j.id:03d}_mov01_100px.png"]
    assert starred.zip_all(p, j, size=100) == z                   # the same options: the same file


def test_endpoints(tmp_path):
    pytest.importorskip("httpx")                     # (fastapi's TestClient)
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    p, imp, (mc0, mc1) = _project(tmp_path)
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    h = {"X-Celeris-Project": p.root}
    d = c.get("/api/project/stars", headers=h).json()
    assert d["stars"] == [] and "publication" in d["tags"]
    r = c.post("/api/project/stars", json={"stem": "mov02", "tags": ["picking"], "job": mc0.name}, headers=h).json()
    assert r["star"]["tags"] == ["picking"] and r["rev"] > d["rev"]
    assert c.get(f"/api/project/stars?since={r['rev']}", headers=h).json() == {"rev": r["rev"], "unchanged": True}
    assert [x["stem"] for x in c.get(f"/api/project/stars?since={d['rev']}", headers=h).json()["stars"]] == ["mov02"]
    assert c.post("/api/project/stars", json={"stem": "nope"}, headers=h).status_code == 400
    c.post("/api/project/stars", json={"stem": "mov03"}, headers=h)
    assert c.post("/api/project/stars", json={"stem": "mov03", "on": False}, headers=h).json()["star"] is None
    assert c.delete("/api/project/stars?stem=mov02", headers=h).status_code == 200
    assert c.get("/api/project/stars", headers=h).json()["stars"] == []
    c.post("/api/project/stars", json={"stem": "mov02"}, headers=h)
    name = c.post("/api/project/starred/make", json={}, headers=h).json()["job"]
    g = c.get(f"/api/project/starred?job={name}", headers=h).json()
    assert [x["stem"] for x in g["rows"]] == ["mov02"] and g["micrographs"] == mc1.name      # (the newest holding them all)
    im = c.get(f"/api/project/starred/image.png?job={name}&stem=mov02&size=120", headers=h)
    assert im.status_code == 200 and im.headers["content-type"] == "image/png" and "attachment" in im.headers["content-disposition"]
    assert c.get(f"/api/project/starred/image.png?job={name}&stem=mov04", headers=h).status_code == 404
    z = c.get(f"/api/project/starred/images.zip?job={name}&size=64", headers=h)
    assert z.status_code == 200 and z.content[:2] == b"PK"
    c.post("/api/project/stars", json={"stem": "mov04"}, headers=h)
    assert c.get(f"/api/project/starred?job={name}", headers=h).json()["new"] == ["mov04"]
    u = c.post("/api/project/starred/update", json={"job": name}, headers=h).json()
    assert u["job"] == name and not u["new"]
    # another project opened since (another tab): this tab's star still goes into its own project, not that one
    other = Project(str(tmp_path / "other"))
    c.post("/api/project/open", json={"root": other.root}, headers=h)
    r = c.post("/api/project/stars", json={"stem": "mov05"}, headers=h)
    assert r.status_code == 200 and "mov05" in list(p.stars()["stem"]) and not len(other.stars())


_WRITER = r"""
import sys, time
from celeris.project import Project
from celeris import preprocess as pp
p = Project(sys.argv[1]); mc = p.job(int(sys.argv[2]))
ids = p.movies()["id"].tolist()
t0 = time.time(); n = 0
while time.time() - t0 < float(sys.argv[3]):
    for m in ids:
        p.add_micrograph(mc, int(m), p.root + "/x.mrc", 1.0, (10, 10), pp.CTFFit(1e4, 1e4, 0, 4, 1, {}), meta={"n": n})
        n += 1
    p.write_summary(mc, {"micrographs": n})
print(n)
"""


def test_stars_while_a_job_writes_the_catalog(tmp_path):
    """A running MotionCtf job (another process) writes micrographs and its summary non-stop; stars from two threads of
    the dashboard land meanwhile, none lost, no "database is locked"."""
    p, imp, (mc0,) = _project(tmp_path, two_mc=False)
    run = p.new_job("MotionCtf", {"apix": 1.0}, [imp], "running")
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    w = subprocess.Popen([sys.executable, "-c", _WRITER, p.root, str(run.id), "4"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    errors, stems = [], [f"mov{i:02d}" for i in range(6)]

    def worker(k):
        q = Project(p.root)                          # (the dashboard's threads: their own connections)
        try:
            for it in range(40):
                s = stems[(it + k) % len(stems)]
                q.star(s, add_tags=[f"t{k}"])
                if it % 3 == 0:
                    q.unstar(s)
                    q.star(s, tags=[f"t{k}"])
                stars.read(q)
        except Exception as e:                       # noqa: BLE001
            errors.append(repr(e))
    ts = [threading.Thread(target=worker, args=(k,)) for k in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    out, err = w.communicate(timeout=60)
    assert w.returncode == 0, err
    assert not errors, errors
    assert int(out.strip()) > 0                      # the job wrote meanwhile
    df = p.stars()
    assert set(df["stem"]) == set(stems)             # every micrograph starred, none lost
    rv, rows = stars.read(p)
    assert rv == stars.rev(p) and len(rows) == 6


def test_starred_names_a_tag_no_star_carries(tmp_path):
    """A Starred job with a tag no star has (a typo) gave 0 micrographs and no word: its summary says so, with the tags
    in use."""
    p, _, _ = _project(tmp_path)
    p.star("mov01", tags=["picking"])
    s = p.summary_of(_starred(p, dict(tags="pickng")))
    assert s["micrographs"] == 0 and any("pickng" in w and "picking" in w for w in s.get("warnings", []))
    assert not any("no star carries" in w for w in p.summary_of(_starred(p, dict(tags="picking"))).get("warnings", []))


def test_a_set_a_stopped_picker_resumes_on_is_not_changed_in_place(tmp_path):
    """A DeepPick on the snapshot stopped after some micrographs keeps their picks and skips them when resumed: Update
    makes a new Starred job (it changed the set under it in place)."""
    from celeris import starred
    p, imp, (mc0, _) = _project(tmp_path)
    p.star("mov01")
    j = _starred(p)
    dp = p.new_job("DeepPick", {"micrographs": j.id, "diameter_a": 100.0, "run_started": 1.0e9}, [j], "stopped")
    p.set_status(dp, "cancelled", {})
    p.star("mov03")
    assert not starred.gallery(p, j)["updatable"]
    n = starred.refresh(p, j)
    assert n.id != j.id and len(starred.data_of(j)["rows"]) == 1


def test_tilt_series_and_tag_edits_count_as_changes_since_the_snapshot(tmp_path):
    """The page offered Update only for micrographs starred / unstarred since the snapshot; a tilt series starred, or
    a tag / note edited, left the snapshot stale with no Update. The gallery now lists those too."""
    from celeris import starred
    p, imp, (mc0, _) = _project(tmp_path)
    p.star("mov01")
    j = _starred(p)
    g = starred.gallery(p, j)
    assert not (g["new"] or g["gone"] or g["new_tilt_series"] or g["edited"])
    p.star("TS_07", kind="tilt_series")
    p.star("mov01", note="best one")
    g = starred.gallery(p, j)
    assert g["new_tilt_series"] == ["TS_07"] and g["edited"] == ["mov01"] and g["new"] == []
    n = starred.refresh(p, j)
    g = starred.gallery(p, n)
    assert not (g["new_tilt_series"] or g["edited"])


def test_a_snapshot_made_before_any_star_updates_with_its_micrographs_job(tmp_path):
    """A Starred job made with nothing starred, updated after a star: its set names a MotionCtf job but its inputs
    were empty, so the Python API's micrographs() found no MotionCtf job behind it (NotAvailable)."""
    from celeris import starred
    from celeris import api
    p, imp, (mc0, _) = _project(tmp_path)
    j = _starred(p)
    assert not starred.data_of(j)["rows"]
    p.star("mov02")
    n = starred.refresh(p, j)
    n = p.job(n.id)
    assert n.id == j.id and n.params["micrographs"] in n.inputs
    df = api.open(p.root).job(n.id).micrographs()
    assert int(df["accepted"].sum()) == 1


def test_save_all_with_picks_follows_the_pickers_threshold(tmp_path):
    """Save all with a picker's picks drawn: the zip was kept by the snapshot and options alone, so after the picker's
    threshold changed in place the same (old) picks came back. The picker's state is in the key now."""
    from celeris import pickthreshold, starred
    p, imp, (mc0,) = _project(tmp_path, two_mc=False)
    p.star("mov00")
    j = _starred(p)
    pk = p.new_job("Pick", dict(micrographs=mc0.id, diameter_a=40.0, threshold=0.5), [mc0], "pk")
    mid = int(p.movies()["id"].iloc[0])
    score = np.linspace(0, 1, 10)
    p.add_picks(pk, mid, dict(xy_a=np.stack([50.0 + 40 * np.arange(10), np.full(10, 200.0)], 1), score=score,
                              local_std=np.ones(10), local_mean=np.zeros(10), inside=np.ones(10)), score >= 0.5, 0.5)
    p.consolidate(pk)
    p.set_status(pk, "finished", {})
    z1 = starred.zip_all(p, j, size=100, picks=pk.name)
    assert starred.zip_all(p, j, size=100, picks=pk.name) == z1
    pickthreshold.set_threshold(p, pk, 0.8)
    z2 = starred.zip_all(p, j, size=100, picks=pk.name)
    assert z2 != z1


def test_picks_of_another_motion_job_are_not_drawn_on_this_image(tmp_path):
    """A movie in two MotionCtf jobs: the picks of a picker on one were drawn on the other's micrograph of it (whose
    frame may differ: binning, TIFF flip). Only picks made on the image's own MotionCtf job are drawn."""
    from celeris import starred
    p, imp, (mc0, mc1) = _project(tmp_path)
    mid = int(p.movies()["id"].iloc[1])
    pk = p.new_job("Pick", dict(micrographs=mc1.id, diameter_a=40.0), [mc1], "on_mc1")
    p.add_picks(pk, mid, dict(xy_a=np.array([[100.0, 100.0], [300.0, 200.0]]), score=np.ones(2)), np.ones(2, bool), 0.5)
    p.consolidate(pk)
    p.set_status(pk, "finished", {})
    plain = starred.render_png(p, mc0, "mov01", size=150, lowpass_a=0, bar_a=-1)
    assert starred.render_png(p, mc0, "mov01", size=150, lowpass_a=0, bar_a=-1, picks=pk.name) == plain
    assert starred.render_png(p, mc1, "mov01", size=150, lowpass_a=0, bar_a=-1, picks=pk.name) != \
        starred.render_png(p, mc1, "mov01", size=150, lowpass_a=0, bar_a=-1)
