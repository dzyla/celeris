# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The TomoHandPick dashboard routes (tomohandpick_api.py): models put and deleted, a series with its samples, confirm
and reopen, refusals on a finished job, and the permission table entries."""
import pytest

from celeris import tomo_pick as tk
from celeris import tomohandpick as th

from test_tomohandpick import project, rim_points      # noqa: F401  (the module's simulated tomogram project)

BASE = "/api/project/tomo/handpick"


@pytest.fixture
def client(project, tmp_path):        # noqa: F811
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    P, _, j2 = project
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
    return TestClient(create(str(tmp_path / "web"), project_dir=P.root)), j.name, P


def test_handpick_routes(client):
    c, j, P = client
    sphere = dict(kind="sphere", ts="TS_v", clicks=rim_points([0, 0, 0], 100, 6))
    r = c.post(f"{BASE}/model", json=dict(job=j, model=sphere))
    assert r.status_code == 200, r.text
    assert len(r.json()["samples"]["X"]) == tk.n_on_sphere(100, 60)          # (outside ones kept)
    mid = r.json()["id"]
    bad = c.post(f"{BASE}/model", json=dict(job=j, model=dict(kind="sphere", ts="TS_v", clicks=[[0, 0, 0]])))
    assert bad.status_code == 400 and "at least 4" in bad.json()["detail"]
    st = c.get(f"{BASE}/state", params=dict(job=j)).json()
    assert st["models"][0]["n_samples"] > 0 and "samples" not in st["models"][0]
    assert st["series"][0]["name"] == "TS_v" and st["series"][0]["models"] == 1 and st["status"] == "waiting"
    s = c.get(f"{BASE}/series", params=dict(job=j, ts="TS_v")).json()
    assert s["models"][0]["samples"]["X"] and "candidates" in s and "edits" in s
    assert c.get(f"{BASE}/series", params=dict(job=j, ts="nope")).status_code == 404
    c.post(f"{BASE}/model", json=dict(job=j, model=dict(kind="point", ts="TS_v", clicks=[[300, 200, 0]])))
    assert c.post(f"{BASE}/model/delete", json=dict(job=j, id=mid)).json()["models"][0]["kind"] == "point"
    assert c.post(f"{BASE}/model/delete", json=dict(job=j, id=999)).status_code == 400
    assert c.post(f"{BASE}/confirm", json=dict(job=j)).json()["picks"] > 0
    assert c.post(f"{BASE}/reopen", json=dict(job=j)).json()["status"] == "waiting"


def test_series_samples_each_model_once(client, monkeypatch):
    """/series samples each of its series' models once (it sampled them twice: in state() and again for the page)."""
    c, j, P = client
    for ctr in ([0, 0, 0], [400, 0, 0]):
        assert c.post(f"{BASE}/model", json=dict(job=j, model=dict(kind="sphere", ts="TS_v",
                                                                   clicks=rim_points(ctr, 100, 6)))).status_code == 200
    calls = []
    orig = th.sample_model
    monkeypatch.setattr(th, "sample_model", lambda m, *a, **k: calls.append(m["id"]) or orig(m, *a, **k))
    s = c.get(f"{BASE}/series", params=dict(job=j, ts="TS_v")).json()
    assert len(s["models"]) == 2 and all(len(m["samples"]["X"]) == tk.n_on_sphere(100, 60) for m in s["models"])
    assert sorted(calls) == sorted(m["id"] for m in s["models"])
    assert all(m["n_samples"] == len(m["samples"]["X"]) for m in s["models"])


def test_routes_refuse_finished_job(client):
    c, j, P = client
    c.post(f"{BASE}/model", json=dict(job=j, model=dict(kind="point", ts="TS_v", clicks=[[0, 0, 0]])))
    assert c.post(f"{BASE}/confirm", json=dict(job=j)).status_code == 200
    for path, body in (("model", dict(model=dict(kind="point", ts="TS_v", clicks=[[5, 5, 5]]))),
                       ("edit", dict(ts="TS_v", edit={})), ("threshold", dict(threshold=0.5))):
        r = c.post(f"{BASE}/{path}", json=dict(job=j, **body))
        assert r.status_code == 400 and "finished" in r.json()["detail"], path
    assert c.get(f"{BASE}/state", params=dict(job=j)).status_code == 200


def test_not_a_handpick_job(client):
    c, j, P = client
    assert c.get(f"{BASE}/state", params=dict(job="nonexistent")).status_code == 404
