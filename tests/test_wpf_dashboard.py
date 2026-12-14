# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard details: interactive figures (twin axes, horizontal bars), the project a page shows (several tabs),
project files behind links, the curation cache per project, the 3D viewer's mask volume.

    pytest -q tests/test_wpf_dashboard.py
"""
import json
import os
import struct

import numpy as np


def test_twinx_and_barh_in_plot_json(tmp_path):
    from celeris import plots3d
    hist = [dict(it=i, pops=[50 + i, 50 - i], changed=0.2 / (i + 1), max_posterior=0.6 + 0.03 * i) for i in range(1, 8)]
    post = np.random.default_rng(0).dirichlet([1, 1], 300)
    plots3d.class3d_progress_figure(str(tmp_path / "c3.png"), hist, post, "test")
    j = json.load(open(str(tmp_path / "c3.plot.json"), encoding="utf-8"))
    twins = [p for p in j["panels"] if p.get("twin") is not None]
    assert len(twins) == 1 and twins[0]["yside"] == "right"                       # the mean max posterior axis
    host = j["panels"][twins[0]["twin"]]
    assert host["title"] == "Convergence" and "twin" not in host and host.get("yside") != "right"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from celeris import figjson
    fig, ax = plt.subplots()
    ax.barh(np.arange(3), [5.0, 7.0, 2.0], height=0.75)
    ax.set_yticks(np.arange(3))
    ax.set_yticklabels(["movie_a", "movie_b", "movie_c"])
    ax2 = fig.add_axes([0.6, 0.6, 0.3, 0.3])
    ax2.bar([1, 2], [3, 4])
    spec = figjson.figure_spec(fig)
    plt.close(fig)
    bars = spec["panels"][0]["bars"]
    assert all(b.get("horiz") for b in bars) and sorted(b["w"] for b in bars) == [2.0, 5.0, 7.0]
    assert not any(b.get("horiz") for b in spec["panels"][1]["bars"])
    assert "twin" not in spec["panels"][1]                                      # an inset is not a twin


def _client(tmp_path, root=None):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    return TestClient(create(str(tmp_path / "web"), project_dir=root))


def _project(path):
    from celeris.project import Project
    prj = Project(str(path))
    return prj


def test_page_project_checked(tmp_path):
    """Each tab acts on its own project: another tab opening B leaves A served and A's calls on A; a call naming a
    project closed here is refused (409 X-Celeris-Project-Closed), never answered from another project."""
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    c = _client(tmp_path, a.root)
    assert c.get("/api/project").json()["root"] == a.root                         # no header: the open project
    assert c.get("/api/project", headers={"X-Celeris-Project": a.root}).status_code == 200
    c.post("/api/project/open", json={"root": b.root}, headers={"X-Celeris-Project": a.root})   # another tab
    r = c.get("/api/project/queue", headers={"X-Celeris-Project": a.root})
    assert r.status_code == 200                                                   # A still served: its own queue
    assert c.get("/api/project", headers={"X-Celeris-Project": a.root}).json()["root"] == a.root
    assert c.get("/api/project", headers={"X-Celeris-Project": b.root}).json()["root"] == b.root
    assert c.get("/api/project").json()["root"] == b.root                         # no header: the one opened last
    assert c.post("/api/project/close", json={"root": a.root}).status_code == 200
    r = c.post("/api/project/delete", json={"job": "001"}, headers={"X-Celeris-Project": a.root})
    assert r.status_code == 409 and r.headers.get("X-Celeris-Project-Closed")    # nothing done to project b
    assert c.get("/api/project/file", params={"path": "x.png", "project": a.root}).status_code == 409
    assert c.get("/api/project", headers={"X-Celeris-Project": b.root}).json()["root"] == b.root
    assert c.get("/api/projects", headers={"X-Celeris-Project": a.root}).status_code == 200   # not project-bound


def test_page_project_opened_when_none_open(tmp_path):
    a = _project(tmp_path / "a")
    c = _client(tmp_path)
    r = c.get("/api/project")                          # none open: a plain answer (the page's start), not a 404
    assert r.status_code == 200 and r.json()["root"] is None and r.json()["jobs"] == []
    assert c.get("/api/project", headers={"X-Celeris-Project": a.root}).json()["root"] == a.root


def test_project_files_through_links(tmp_path):
    """A job or data folder that is a link to another disk is still served; '..' out of the project is not."""
    a = _project(tmp_path / "a")
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "f.json").write_text("{}", encoding="utf-8")
    os.makedirs(os.path.join(a.root, "data"), exist_ok=True)
    os.symlink(str(other), os.path.join(a.root, "data", "007"))
    (tmp_path / "secret.json").write_text("{}", encoding="utf-8")
    c = _client(tmp_path, a.root)
    r = c.get("/api/project/file", params={"path": "data/007/f.json"})
    assert r.status_code == 200 and 'filename="f.json"' in r.headers["content-disposition"]    # saved by its own name
    assert r.headers["content-disposition"].startswith("inline")
    d = c.get("/api/project/file", params={"path": "data/007/f.json", "download": 1})
    assert d.headers["content-disposition"].startswith("attachment") and d.content == r.content
    assert c.get("/api/project/file", params={"path": "../secret.json"}).status_code == 404
    assert c.get("/api/project/file", params={"path": "data/007/../../../secret.json"}).status_code == 404


def test_volume_payload_with_mask(tmp_path):
    from celeris.gallery import volume_payload
    import mrcfile
    n = 48
    z, y, x = np.mgrid[:n, :n, :n] - n / 2
    r = np.sqrt(x * x + y * y + z * z)
    vol = np.exp(-r ** 2 / 50).astype(np.float32)
    mask = (r < 14).astype(np.float32)
    for name, v in (("map.mrc", vol), ("mask.mrc", mask), ("localres.mrc", 3 + r.astype(np.float32) / 10)):
        with mrcfile.new(str(tmp_path / name), overwrite=True) as m:
            m.set_data(v)
            m.voxel_size = 1.5
    b = volume_payload(str(tmp_path / "map.mrc"), 48, str(tmp_path / "localres.mrc"), True, False,
                       str(tmp_path / "mask.mrc"))
    k = struct.unpack("<I", b[:4])[0]
    head = json.loads(b[4:4 + k])
    size = int(np.prod(head["shape"]))
    assert head["color"] and head["mask"]["name"] == "mask.mrc" and len(b) == 4 + k + 3 * size
    m = np.frombuffer(b[4 + k + 2 * size:], np.uint8).reshape(head["shape"])
    c = np.array(head["shape"]) // 2
    assert m[tuple(c)] == 255 and m[0, 0, 0] == 0


def test_curate_cache_per_project(tmp_path):
    """Curate job 001 of two projects: each project's own verdicts (the cache was keyed by job id only), and a verdict
    changed on disk (by another process) is seen."""
    from celeris import curate
    verdicts = {}
    for name, keep in (("a", True), ("b", False)):
        prj = _project(tmp_path / name)
        j = prj.new_job("Curate", dict(micrographs=0), [], "t")
        curate._save_decisions(j, {5: keep})
        prj.set_status(j, "finished", dict(limits={}))
        verdicts[name] = (prj, j)
    assert curate.accepted(*verdicts["a"], 5) is True
    assert curate.accepted(*verdicts["b"], 5) is False
    prj, j = verdicts["a"]
    import time
    time.sleep(0.01)
    curate._save_decisions(j, {5: False})
    assert curate.accepted(prj, j, 5) is False
