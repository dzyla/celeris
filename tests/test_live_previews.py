# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live card previews use the last completed catalog row of each stage, independent of job summaries."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from celeris import livesession as L
from celeris import micview, pickthreshold
from test_live_gate import _mic, _rows, _session


@pytest.mark.parametrize("kind", ["Pick", "DeepPick", "TemplateMatch"])
def test_card_previews_follow_each_stage(tmp_path, kind):
    p, mc, pk, _, movies, _ = _session(tmp_path, fits=(4., 5., 6.), gate=None)
    if kind != "Pick":
        pk = p.new_job(kind, dict(micrographs=mc.id, diameter_a=10.), [mc], "live")
        p.set_status(pk, "finished", {})
        L.set_stage(p, "pick", job=pk.id)
    assert "preview" not in _rows(p)["pick"]
    # Finish out of import order. The latest motion result has not been picked yet.
    _mic(p, mc, movies[1], 3.5)
    for m, kept in [(movies[2], [True, True]), (movies[0], [True, False])]:
        p.add_picks(pk, m, dict(xy_a=np.array([[16., 24.], [32., 32.]]), score=np.array([.9, .4])),
                    np.array(kept), .5 if m == movies[0] else .3)
    rows = _rows(p)
    motion = rows["motion"]["preview"]
    assert motion["stem"] == p.movie(movies[1])["stem"] and motion["ctf_fit_a"] == 3.5
    pick = rows["pick"]
    assert (pick["done"], pick["picks"], pick["picks_per_mic"]) == (2, 3, 1.5)
    view = pick["preview"]
    assert view["stem"] == p.movie(movies[0])["stem"] and view["mc"] == mc.id
    assert view["picks"] == 1 and view["threshold"] == .5
    assert micview.picks_of(p, pk, view["stem"])["keep"] == [1, 0]
    assert "preview" not in rows["extract"]
    # Zero kept is a completed micrograph too. Nonfinite thresholds must not break the session's JSON.
    p.add_picks(pk, movies[1], dict(xy_a=np.zeros((0, 2)), score=np.zeros(0)), np.zeros(0, bool), float("inf"))
    latest = _rows(p)["pick"]
    assert latest["picks_per_mic"] == 1.0
    assert latest["preview"]["stem"] == motion["stem"] and latest["preview"]["picks"] == 0
    assert latest["preview"]["threshold"] is None
    json.dumps(latest, allow_nan=False)


def test_preview_changes_after_reflag_without_reading_picks_in_poll(tmp_path, monkeypatch):
    p, _, pk, _, _, _ = _session(tmp_path, picked=(0,), gate=None)
    before = _rows(p)["pick"]["preview"]
    pickthreshold.set_threshold(p, pk, 2., None, choice="here")
    monkeypatch.setattr(p, "picks", lambda *a: pytest.fail("poll read picks"))
    monkeypatch.setattr(p, "pick_table", lambda *a: pytest.fail("poll read every micrograph"))
    after = _rows(p)["pick"]["preview"]
    assert after["stem"] == before["stem"] and after["rev"] > before["rev"]
    assert after["threshold"] == 2. and after["picks"] == 0


def test_session_references_load_through_preview_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    from celeris.webapp import create

    p, mc, _, _, movies, rng = _session(tmp_path, fits=(4.,), picked=(0,), gate=None)
    # The CTF preview uses 512 px tiles. Give it a full tile and the fit stored by MotionCtf.
    movie = p.movie(movies[0])
    path = mc.per_movie("Micrographs", movie, ".mrc")
    p.write_mrc(path, rng.standard_normal((512, 512)).astype(np.float32), 1.)
    p.add_micrograph(mc, movies[0], path, 1., (512, 512))
    stats = dict(micrograph=p.rel(path), apix=1., defocus_u=15000., defocus_v=15000., angle=0., fit_res_a=4.)
    Path(mc.per_movie("Stats", movie, ".json")).write_text(json.dumps(stats))
    client = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    rows = {s["stage"]: s for s in client.get("/api/project/session").json()["stages"]}
    motion, pick = rows["motion"]["preview"], rows["pick"]
    q = dict(job=motion["mc"], stem=motion["stem"], v=motion["image_t"])
    raw = client.get("/api/project/micraw.png", params=q)
    assert raw.content.startswith(b"\x89PNG")
    check = client.get("/api/project/micraw.png", params=q, headers={"If-None-Match": raw.headers["etag"]})
    assert check.status_code == 304
    assert client.get("/api/project/ps.png", params=q).content.startswith(b"\x89PNG")
    pk = client.get("/api/project/micpicks", params=dict(job=pick["job"], stem=pick["preview"]["stem"])).json()
    assert sum(pk["keep"]) == pick["preview"]["picks"] and pk["shape"] == [512, 512]


def _node(script):
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    src = Path(L.__file__).parent.with_name("web").joinpath("live.js").read_text(encoding="utf-8")
    subprocess.run([node, "-"], input=src + script, encoding="utf-8", check=True)


def test_card_preview_draws_kept_picks_only():
    _node("""
const assert = require('node:assert/strict');
const arcs = [], g = {beginPath(){}, moveTo(){}, arc(x, y, r){arcs.push([x, y, r]);}};
const cv = {getContext: () => g};
const CelerisMicDisplay = {draw(c, im, o){c.width = o.width; c.height = o.height;}};
const CelerisPickStyle = {picks: {stroke(){}}};
liveDrawPreview(cv, {naturalWidth: 256, naturalHeight: 128},
                {shape:[512, 1024], apix:2, diameter_a:64, xy:[[512, 256],[128, 16]], keep:[1, 0]});
assert.deepEqual(arcs, [[64, 32, 4]]);
""")


def test_hidden_and_unchanged_previews_make_no_requests():
    _node("""
const assert = require('node:assert/strict');
const document = {hidden:true, createElement: () => ({append(){}, setAttribute(){}})};
const slots = {}, grid = {querySelector: k => slots[k] ||= {replaceChildren(box){this.firstChild = box;}}};
const raw = [], ctf = [], picks = [];
const withProject = u => u + '&project=here', api = u => picks.push(u);
class Image {set src(u){ctf.push(u);}}
const CelerisMicImg = {show: (_, u) => raw.push(u)};
const view = {mc:2, stem:'m & 3', image_t:1};
const stages = [{stage:'motion',job:'002_mc',preview:view},
                {stage:'pick',job:'003_pk',preview:{...view, picks:2, rev:0}}];
const poll = () => {livePreviews(grid, stages); return [raw.length, ctf.length, picks.length];};
assert.deepEqual(poll(), [0, 0, 0]);
document.hidden = false;
assert.deepEqual(poll(), [2, 1, 1]);
assert.equal(raw[0], raw[1]);  // same URL, shared by the image loader
assert.ok(raw[0].endsWith('&project=here') && ctf[0].endsWith('&project=here'));
assert.ok(picks[0].includes('job=003_pk&stem=m+%26+3'));
Object.values(slots).forEach(s => s.firstChild = null);  // another card's numbers changed; the grid was replaced
assert.deepEqual(poll(), [2, 1, 1]);
assert.ok(Object.values(slots).every(s => s.firstChild));
stages[1].preview.rev++;
assert.deepEqual(poll(), [3, 1, 2]);
""")
