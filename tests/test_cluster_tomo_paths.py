# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Paths in the jobs' result files on a cluster lane with path_map (lanepaths.py, Project.abs / stored,
tomo_io.stored_series): a TomoImport writes its tilt movies into tilt_series.json as the dashboard machine sees
them; a node that sees the data under the lane's other folder read none of them (TomoMotionCtf: "no movie and no
micrograph - left out" for every tilt). Covered: the helpers, paths inside the project stored relative, old files
with absolute paths, a node's own paths mapped back, no change without path_map, and TomoMotionCtf run "on the
node" (tests/fake_sched) on movies that exist only under the lane's mapped folder. CPU, ~30 s.

    CELERIS_DEVICE=cpu pytest -q tests/test_cluster_tomo_paths.py
"""
import json
import os
import shutil
import sys

import mrcfile
import numpy as np
import pytest

from celeris import cluster, gpu, lanes, lanepaths, scheduler, tomojobs
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet

from tomo_sim import phantom, tilt_series

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FAKE = os.path.join(HERE, "fake_sched")
APIX = 10.0
TILTS = np.arange(-30, 31, 10.0)
needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    """No path_map unless a test sets one; lanes and the fake schedulers as in test_cluster.py."""
    monkeypatch.delenv(lanepaths.ENV, raising=False)
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    monkeypatch.setenv("PATH", FAKE + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_SCHED_DIR", str(tmp_path / "sched"))
    monkeypatch.setenv("FAKE_SCHED_PYTHON", sys.executable)
    monkeypatch.setenv("FAKE_SCHED_PENDING", "0.3")
    monkeypatch.delenv("FAKE_SCHED_KILL", raising=False)
    monkeypatch.setattr(cluster, "GRACE_S", 2.0)
    monkeypatch.setattr(cluster, "PUBLISH_S", 1.0)
    monkeypatch.setattr(cluster, "SETTLE_S", 0.0)
    cluster._asked.clear()
    cluster._seen.clear()


def _write_series(root, name="TS_a", seed=0):
    """root/frames/<name>_NNN_<tilt>.mrc (one-frame tilt movies) and root/mdoc/<name>.mdoc naming them by their
    absolute paths."""
    os.makedirs(os.path.join(root, "frames"), exist_ok=True)
    os.makedirs(os.path.join(root, "mdoc"), exist_ok=True)
    vol, _ = phantom((24, 96, 96), n_beads=8, n_blobs=40, seed=seed)
    order = np.argsort(np.abs(TILTS), kind="stable")
    tilts = TILTS[order]
    ims, _ = tilt_series(vol, APIX, tilts, 85.0, np.zeros((len(tilts), 2)), (96, 96), noise=0.5)
    lines = ["PixelSpacing = 10.0", "", "[T =     Tilt axis angle = 85.0, binning = 1]", ""]
    for z, (a, im) in enumerate(zip(tilts, ims)):
        f = os.path.join(root, "frames", f"{name}_{z:03d}_{a:.1f}.mrc")
        with mrcfile.new(f) as m:
            m.set_data(im[None].astype(np.float32))
            m.voxel_size = APIX
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", "ExposureDose = 3.0", f"SubFramePath = {f}",
                  "NumSubFrames = 1", ""]
    p = os.path.join(root, "mdoc", f"{name}.mdoc")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return p


def _import(p, mdoc):
    return tomojobs.new_job(p, "TomoImport", {}, dict(mdoc=mdoc, apix=APIX))


def _stored(j):
    with open(os.path.join(j.path, "tilt_series.json"), encoding="utf-8") as f:
        return json.load(f)["series"]


# ------------------------------------------------------------------------------------------------- the helpers
@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_lanepaths_helpers(tmp_path, monkeypatch):
    p = Project(str(tmp_path / "prj"))
    assert lanepaths.pairs() == [] and lanepaths.here("/dash/data/a.tif") == "/dash/data/a.tif"     # no map: unchanged
    assert p.abs("/dash/data/a.tif") == "/dash/data/a.tif" and p.abs("jobs/x") == os.path.join(p.root, "jobs/x")
    monkeypatch.setenv(lanepaths.ENV, json.dumps([["/dash/data", "/node/data"], ["/a", "/a/node"]]))
    assert lanepaths.here("/dash/data/a.tif") == "/node/data/a.tif"
    assert lanepaths.here("/dash/data2/a.tif") == "/dash/data2/a.tif"              # whole folder names only
    assert lanepaths.here("/node/data/a.tif") == "/node/data/a.tif"                # mapped already (catalog copy)
    assert lanepaths.here("/a/x") == "/a/node/x" and lanepaths.here("/a/node/x") == "/a/node/x"   # never twice
    assert lanepaths.stored("/node/data/a.tif") == "/dash/data/a.tif" and lanepaths.stored("/a/node/x") == "/a/x"
    assert p.abs("/dash/data/a.tif") == "/node/data/a.tif"                       # on a node: through the map
    assert p.abs("jobs/x") == os.path.join(p.root, "jobs/x")                     # in the project: as before
    assert p.stored("/node/data/a.tif") == "/dash/data/a.tif"
    assert p.stored(os.path.join(p.root, "data", "1", "x.mrc")) == "data/1/x.mrc"
    assert p.stored("data/1/x.mrc") == "data/1/x.mrc" and p.stored("") == ""
    assert cluster.map_paths({"g": ["/dash/data/g.mrc", 3]}, [("/dash/data", "/n")]) == {"g": ["/n/g.mrc", 3]}


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_paths_out_of_the_project_relative_to_it(tmp_path, monkeypatch):
    """A micrograph read in place is stored relative to the project ("../"): on a node that sees the project and the
    data under folders laid out otherwise, it is resolved from the dashboard's project folder, and a node's own such
    path is stored as the dashboard reads it."""
    p = Project(str(tmp_path / "x" / "prj"))
    rel = "../../data/mics/a.mrc"                                            # /dash/home/prj -> /dash/data
    assert p.abs(rel) == os.path.join(p.root, rel)                          # no map: as before
    assert p.rel(str(tmp_path / "x" / "m.mrc")) == "../m.mrc"
    monkeypatch.setenv(lanepaths.ENV, json.dumps([["/dash/home/prj", p.root], ["/dash/data", "/node/data"]]))
    assert p.abs(rel) == "/node/data/mics/a.mrc"
    assert p.rel("/node/data/mics/a.mrc") == rel
    assert p.rel(os.path.join(p.root, "jobs", "a")) == "jobs/a" and p.abs("jobs/a") == os.path.join(p.root, "jobs/a")


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes run on POSIX")
@pytest.mark.parametrize("rel, link, destination, map_dir", [
    ("link/../../map.mrc", "node/prj/link", "data/inner/deep", "data"),
    ("link/../../map.mrc", "node/prj/link", "node/prj/deep", "node"),
    ("../link/../map.mrc", "lane/link", "data/inner/deep", "data/inner"),
])
def test_lane_relative_path_keeps_symlink_before_parent(tmp_path, monkeypatch, rel, link, destination, map_dir):
    p = Project(str(tmp_path / "node" / "prj"))
    target = tmp_path / destination
    target.mkdir(parents=True)
    (tmp_path / map_dir / "map.mrc").write_bytes(b"right map")
    lane = tmp_path / "lane"
    lane.mkdir()
    (lane / "map.mrc").write_bytes(b"wrong map")
    (tmp_path / link).symlink_to(target, target_is_directory=True)
    monkeypatch.setenv(lanepaths.ENV, json.dumps([["/dash/prj", p.root], ["/dash", str(lane)]]))

    with open(p.abs(rel), "rb") as f:
        assert f.read() == b"right map"
    assert p.abs("jobs/../../map.mrc") == str(lane / "map.mrc")


def test_submission_carries_the_lanes_path_map(tmp_path, monkeypatch):
    """cluster/path_map.json beside the catalog copy; the node runner puts it in the environment of its jobs."""
    d = tmp_path / "cluster"
    d.mkdir()
    assert lanepaths.node_env(str(d)) == [] and lanepaths.ENV not in os.environ          # older submission: no file
    (d / lanepaths.FILE).write_text(json.dumps(dict(pairs=[["/dash/data", "/node/data"]])), encoding="utf-8")
    monkeypatch.setenv(lanepaths.ENV, "")                                          # (monkeypatch restores it)
    assert lanepaths.node_env(str(d)) == [["/dash/data", "/node/data"]]
    assert lanepaths.here("/dash/data/m.tif") == "/node/data/m.tif"


# ------------------------------------------------------------------------------------------------- tilt_series.json
def test_paths_inside_the_project_are_stored_relative(tmp_path):
    """Tilt movies (and the .mdoc) inside the project folder are stored relative to it: the project read under another
    folder (moved, or a node's mount without a path_map pair for it) still finds them."""
    p = Project(str(tmp_path / "prj"))
    mdoc = _write_series(os.path.join(p.root, "raw"))
    j = _import(p, mdoc)
    (ser,) = _stored(j)
    assert ser["source"] == "raw/mdoc/TS_a.mdoc" and all(m.startswith("raw/frames/") for m in ser["files"]["movie"])
    shutil.move(p.root, str(tmp_path / "moved"))
    q = Project(str(tmp_path / "moved"))
    s = TiltSeriesSet.load(q, j.id)
    movies = s.tilt_files(q, 0, "movie")
    assert len(movies) == len(TILTS) and all(m.startswith(q.root) and os.path.isfile(m) for m in movies)
    assert s.series_file(q, 0, "source") == os.path.join(q.root, "raw/mdoc/TS_a.mdoc")
    assert s.file(q, 0, "movie", int(s.rows(0)[0])) == movies[0]


def test_no_path_map_no_change(tmp_path):
    """Off a cluster node, movies outside the project are stored and read exactly as before: absolute, as written."""
    p = Project(str(tmp_path / "prj"))
    mdoc = _write_series(str(tmp_path / "data"))
    j = _import(p, mdoc)
    (ser,) = _stored(j)
    frames = os.path.join(str(tmp_path / "data"), "frames")
    assert ser["source"] == os.path.abspath(mdoc)
    assert all(os.path.dirname(m) == frames and os.path.isabs(m) for m in ser["files"]["movie"])
    s = TiltSeriesSet.load(p, j.id)
    assert s.tilt_files(p, 0, "movie") == ser["files"]["movie"] and s.series[0]["files"] == ser["files"]
    assert s.series_file(p, 0, "source") == ser["source"] and s.series_file(p, 0, "stack") == ""


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_old_absolute_files_load_and_map(tmp_path, monkeypatch):
    """A tilt_series.json of an earlier version (every path absolute, the project's own tilt images too) loads
    as it did, and on a node its paths outside the project go through the lane's path_map."""
    p = Project(str(tmp_path / "prj"))
    j = _import(p, _write_series(str(tmp_path / "data")))
    path = os.path.join(j.path, "tilt_series.json")
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    mic = os.path.join(p.root, "data", "001", "Tilts", "TS_a", "x.mrc")
    doc["series"][0]["files"]["micrograph"] = [mic] * len(TILTS)          # (an absolute path in the project)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    s = TiltSeriesSet.load(p, j.id)
    old = doc["series"][0]["files"]["movie"]
    assert s.tilt_files(p, 0, "movie") == old and s.tilt_files(p, 0, "micrograph") == [mic] * len(TILTS)
    dash = str(tmp_path / "data")
    monkeypatch.setenv(lanepaths.ENV, json.dumps([[dash, "/node/data"]]))
    assert s.tilt_files(p, 0, "movie") == [m.replace(dash, "/node/data", 1) for m in old]
    assert s.tilt_files(p, 0, "micrograph") == [mic] * len(TILTS)          # not under the map: as written
    assert s.series_file(p, 0, "source") == "/node/data/mdoc/TS_a.mdoc"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_nodes_own_paths_are_stored_as_the_dashboard_sees_them(tmp_path, monkeypatch):
    """A TomoImport run on a node reads its .mdoc at the nodes' folder (its settings were mapped in the catalog copy):
    the tilt_series.json it writes names the dashboard's folder, which the dashboard and later nodes map again."""
    p = Project(str(tmp_path / "prj"))
    node = str(tmp_path / "node")
    mdoc = _write_series(node)
    monkeypatch.setenv(lanepaths.ENV, json.dumps([["/dash/data", node]]))
    j = _import(p, mdoc)
    (ser,) = _stored(j)
    assert ser["source"] == "/dash/data/mdoc/TS_a.mdoc"
    assert all(m.startswith("/dash/data/frames/") for m in ser["files"]["movie"])
    s = TiltSeriesSet.load(p, j.id)
    assert all(os.path.isfile(m) and m.startswith(node) for m in s.tilt_files(p, 0, "movie"))
    monkeypatch.delenv(lanepaths.ENV)
    assert s.tilt_files(p, 0, "movie") == ser["files"]["movie"]           # the dashboard: its own folder


# ------------------------------------------------------------------------------------------------- on a lane
def _lane(**kw):
    return dict(dict(name="fake", kind="slurm", queue="gpu", account="mylab", gpus=0, cpus=1, mem_gb=2,
                     time="00:10:00", python=sys.executable, poll_s=5,
                     setup=f"export PYTHONPATH={REPO}\nexport CELERIS_DEVICE=cpu"), **kw)


def _follow(p, ids, timeout=180.0):
    import time
    t0 = time.time()
    while time.time() - t0 < timeout:
        cluster.submit_ready(p, log=lambda *a: None)
        cluster.poll(p, force=True, log=lambda *a: None)
        if all(p.job(i).status in ("finished", "failed", "cancelled") for i in ids):
            return [p.job(i) for i in ids]
        time.sleep(0.4)
    raise AssertionError(f"still {[p.job(i).status for i in ids]} after {timeout} s")


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@needs_device
def test_tomo_motion_on_a_mapped_lane_finds_the_movies(tmp_path):
    """Issue #9: Tomo Import on the dashboard with the tilt movies under a path_map folder, then Tomo Motion & CTF on
    the lane: the node, which sees the movies only under the mapped folder, motion-corrects every tilt."""
    p = Project(str(tmp_path / "prj"))
    dash, node = str(tmp_path / "dash"), str(tmp_path / "node")
    imp = _import(p, _write_series(dash))
    assert all(m.startswith(dash + "/") for m in _stored(imp)[0]["files"]["movie"])
    os.rename(dash, node)                          # the dashboard's folder does not exist "on the node"
    lanes.save(p, _lane(path_map=[[dash, node]]))
    j = scheduler.queue_job(p, "TomoMotionCtf", dict(tilts=imp.id),
                            dict(ctf="none", measure_gradient=False, axis_search=False), lane="fake")
    (j,) = _follow(p, [j.id])
    log = open(cluster.cluster_log(j), encoding="utf-8").read()
    assert j.status == "finished", (p.summary_of(j), log[-2000:])
    assert "path_map" in log
    assert not any("left out" in w for w in p.summary_of(j).get("warnings") or []), p.summary_of(j)
    s = TiltSeriesSet.load(p, j.id)
    assert bool(np.asarray(s.tilts["enabled"]).all()) and p.job(j.id).params["movies_read"] is True
    mics = s.tilt_files(p, 0, "micrograph")
    assert len(mics) == len(TILTS) and all(os.path.isfile(m) for m in mics)
    assert s.series[0]["files"]["movie"] == _stored(imp)[0]["files"]["movie"]     # passed on as stored: the dashboard's
    with open(os.path.join(cluster.cluster_dir(j), lanepaths.FILE), encoding="utf-8") as f:
        assert json.load(f) == dict(pairs=[[dash, node]])


# ------------------------------------------------------------------------------------------------- mapping rules
@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_pairs_apply_once_by_longest_prefix(tmp_path):
    """Chained pairs ([/mnt/e -> /data], [/data -> /scratch/data]) move a path once - in the catalog copy
    (movies and parameters) as in map_paths and the lane's to_node - and nested prefixes take the longest match
    whatever their order; a prefix with a non-ASCII character (stored JSON escapes it) maps the parameters too."""
    import sqlite3
    chained = [("/mnt/e", "/data"), ("/data", "/scratch/data")]
    assert cluster.map_paths("/mnt/e/x.tiff", chained) == "/data/x.tiff"
    assert cluster.map_paths("/data/y.tiff", chained) == "/scratch/data/y.tiff"
    for order in ([("/data", "/n1"), ("/data/sub", "/n2")], [("/data/sub", "/n2"), ("/data", "/n1")]):
        assert cluster.map_paths(["/data/sub/x", "/data/x", "/data/subx"], order) == ["/n2/x", "/n1/x", "/n1/subx"]
        assert lanes.to_node(dict(path_map=[list(p) for p in order]), "/data/sub/x") == "/n2/x"
    p = Project(str(tmp_path / "prj"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for n in ("a", "b"):
        (raw / f"{n}.tif").write_bytes(n.encode() * 100)
    p.import_movies([str(raw / "a.tif"), str(raw / "b.tif")])
    acc = "/home/José Müller/em"
    j = p.new_job("MotionCtf", dict(gain=acc + "/gain.mrc", mask=str(raw) + "/m.mrc"), [], "g")
    j2 = p.new_job("MotionCtf", dict(gain=acc + "/gain2.mrc"), [], "g2")         # (only the non-ASCII pair holds it)
    lane = dict(path_map=[[str(raw), "/data"], ["/data", "/scratch/data"], [acc, "/node/em"]])
    dst = str(tmp_path / "copy" / "catalog.db")
    cluster._copy_catalog(p.db_path, dst, lane)
    c = sqlite3.connect(dst)
    movies = sorted(r[0] for r in c.execute("SELECT path FROM movies"))
    node = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (j.id,)).fetchone()[0])
    node2 = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (j2.id,)).fetchone()[0])
    c.close()
    assert node["gain"] == "/node/em/gain.mrc" and node["mask"] == "/data/m.mrc"
    assert node2["gain"] == "/node/em/gain2.mrc"
    assert movies == ["/data/a.tif", "/data/b.tif"]
    assert sorted(p.movies()["path"]) == [str(raw / "a.tif"), str(raw / "b.tif")]      # the project's own: unchanged


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_here_maps_a_dashboard_prefix_inside_the_nodes_one(tmp_path, monkeypatch):
    """The cluster's home mounted in a sub-folder of the local home ([/home/u/cluster -> /home/u]): a
    dashboard path /home/u/cluster/... was left unmapped because it also lies under the nodes' /home/u. The more
    specific prefix decides: a dashboard path is moved, a node's own path stays, and the reverse nesting
    (/a -> /a/node) still never moves a path twice."""
    monkeypatch.setenv(lanepaths.ENV, json.dumps([["/home/u/cluster", "/home/u"], ["/a", "/a/node"]]))
    assert lanepaths.here("/home/u/cluster/prj/movies/a.tiff") == "/home/u/prj/movies/a.tiff"
    assert lanepaths.here("/home/u/cluster") == "/home/u"
    assert lanepaths.here("/home/u/prj/movies/a.tiff") == "/home/u/prj/movies/a.tiff"       # the node's: stays
    assert lanepaths.here("/a/x") == "/a/node/x" and lanepaths.here("/a/node/x") == "/a/node/x"
    assert lanepaths.stored("/home/u/prj/x") == "/home/u/cluster/prj/x"
    assert lanepaths.here(lanepaths.stored("/home/u/prj/x")) == "/home/u/prj/x"            # round trip
    p = Project(str(tmp_path / "prj"))
    assert p.abs("/home/u/cluster/data/s.mrcs") == "/home/u/data/s.mrcs"                   # stacks.json, tilt_series.json
    monkeypatch.setenv(lanepaths.ENV, json.dumps([["/mnt/e", "/data"], ["/data", "/scratch/data"]]))
    assert lanepaths.here("/mnt/e/x") == "/data/x" and lanepaths.here("/data/x") == "/data/x"   # (a tie: as mapped)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_ingest_keeps_settings_the_node_did_not_change(tmp_path):
    """A setting of this machine under the nodes' prefix (pair [<raw> -> /nodes/data], this machine's own
    /nodes/data/refs/gain.mrc) is not mapped on the way out, and taking the node's parameters back must not map it
    "back" onto <raw>: running a job on a lane changed its recorded parameter. Values the node did not change come
    back as they were (lists element by element); values it changed or added are mapped back."""
    import sqlite3
    p = Project(str(tmp_path / "prj"))
    here = str(tmp_path / "raw")
    lanes.save(p, _lane(path_map=[[here, "/nodes/data"]]), scope="project")
    own = "/nodes/data/refs/gain.mrc"                                          # this machine's own /nodes/data
    j = p.new_job("MotionCtf", dict(gain=own, mask=here + "/m.mrc", extra=[here + "/a", own], n=2,
                                    lane=dict(name="fake")), [], "g")
    p.update_params(j, cluster_lane="fake", run_device="cluster")
    p.set_status(j, "running")
    dst = str(tmp_path / "copy" / "catalog.db")
    cluster._copy_catalog(p.db_path, dst, lanes.get(p, "fake"))
    c = sqlite3.connect(dst)
    node = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (j.id,)).fetchone()[0])
    assert node["gain"] == own and node["mask"] == "/nodes/data/m.mrc" and node["extra"] == ["/nodes/data/a", own]
    node["written"] = "/nodes/data/out/w.mrc"                                 # the node's own new value
    node["mask"] = "/nodes/data/m2.mrc"                                       # and one it changed
    c.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(node), j.id))
    c.commit()
    c.close()
    cluster.ingest(p, [j.id], dst)
    got = p.job(j.id).params
    assert got["gain"] == own and got["extra"] == [here + "/a", own] and got["n"] == 2
    assert got["mask"] == here + "/m2.mrc" and got["written"] == here + "/out/w.mrc"
