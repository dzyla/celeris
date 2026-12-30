# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Structor stage view (web/structorview.js) in a real browser on files the real writers made (structor_view.py) from a
small synthetic map: the page of a running job polls view.json while the job goes on - first the map and the stage list,
then the called peaks, the links and the chains appear without a reload - the slices are drawn with the probability in
colour and move with their sliders, the 3D view draws and turns, a stage's facts open on a click, and once the job has
ended the polling stops. Set CELERIS_TEST_SHOTS=DIR to keep screenshots."""
import json
import os

import numpy as np
import pytest

from celeris import progress
from celeris import structor_view as sv

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")


class FakeJob:
    name = "007_structor_test"

    def __init__(self, root):
        self.root = str(root)

    def file(self, *parts):
        p = os.path.join(self.root, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p


class FakeTiles:
    def __init__(self, shape, prob):
        self.shp = np.array(shape)
        self.prob = np.pad(prob, [(0, 5)] * 3)


def _chromium(pw):
    try:
        return pw.chromium.launch()
    except Exception as ex:                              # noqa: BLE001
        if "Executable doesn't exist" in str(ex) or "playwright install" in str(ex):
            pytest.skip("needs playwright's Chromium")
        raise


ITEMS = [("load", "Map and weights"), ("detect", "Find C-alphas"), ("trace", "Trace and thread"), ("backbone", "Backbone")]


def _helix(n, r=6.0, rise=1.5, step=100 * np.pi / 180):
    k = np.arange(n)
    return np.stack([r * np.cos(k * step), r * np.sin(k * step), rise * k], 1)


def _run_to(job, phase):
    """The writer of a job through `phase`: 1 = the map and the detector running, 2 = the peaks, links and chains."""
    v = sv.StageView(job, log=lambda *a: None)
    v.declare(ITEMS)
    off = progress.on_stage(v.stage)
    try:
        progress.begin(os.path.join(job.root, "progress.json"))
        progress.stages(ITEMS)
        progress.stage("load")
        g = np.indices((64, 64, 64)).astype(np.float32)
        vol = np.exp(-(((g[1] - 32) ** 2 + (g[2] - 32) ** 2) / 90.0)) * (g[0] > 8) * (g[0] < 56)
        v.frame(vol.astype(np.float32), 1.5, (0, 0, 0), 4.0, "sequence-free", "test device")
        progress.stage("detect")
        v.detect_begin("as given", vol.astype(np.float32), (1.5,) * 3)
        prob = np.zeros((64, 64, 64), np.float32)
        prob[16:48, 28:36, 28:36] = 0.8
        t = FakeTiles((64, 64, 64), prob)
        v._last_tick = 0.0
        v.detect_tick(t, 5, 8)
        if phase >= 2:
            pos = _helix(40) + [48.0, 48.0, 20.0]
            pos = pos[:, [0, 1, 2]].astype(np.float64)
            c = dict(ca=pos, score=np.linspace(0.3, 1.0, len(pos)).astype(np.float32))
            v.detected("as given", c, t, 0.05, 0.1, 2.0, dict(tiles=8, tiles_skipped=0))
            progress.stage("trace")
            v.edges(pos.astype(np.float32), np.array([[i, i + 1] for i in range(39)] + [[i, i + 3] for i in range(37)]),
                    np.concatenate([np.full(39, 0.95), np.full(37, 0.3)]), 40)
            stats = dict(fragments=1, fragments_kept=1, fragments_pruned=0, residues_pruned=0, residues=40, chains=1,
                         residues_placed=0, residues_guessed=40, copies_found={}, seconds=dict(link=1.0, register=0.5))
            v.traced([list(range(40))], pos, np.array(["A"] * 40, dtype=object), [], stats, None)
            progress.stage("backbone")
            v.end()
    finally:
        off()
        progress.end()
    return v


def test_the_stage_view_follows_a_running_job(tmp_path):
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    job = FakeJob(tmp_path / "job")
    _run_to(job, 1)
    d = os.path.join(job.root, sv.VIEW_DIR)
    state = dict(status="running", polls=0, bins=set())
    mounted = {}

    def serve(route):
        u = route.request.url
        path = u.split("?")[0]
        if path.endswith("/api/project/structor/view"):
            state["polls"] += 1
            with open(os.path.join(d, sv.VIEW_FILE), encoding="utf-8") as f:
                body = json.load(f)
            body.update(dir="jobs/007/structor_view", status=state["status"])
            route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
        elif path.endswith("/api/project/file"):
            name = u.split("structor_view%2F")[-1].split("&")[0] if "structor_view%2F" in u else u.split("structor_view/")[-1].split("&")[0]
            state["bins"].add(name)
            with open(os.path.join(d, name), "rb") as f:
                route.fulfill(status=200, content_type="application/octet-stream", body=f.read())
        elif path.endswith("/api/project/log"):
            route.fulfill(status=200, content_type="application/json", body=json.dumps(dict(text="2026-12-20 13:00:00 [structor] tile 5 of 8\n", offset=40, status="running")))
        elif path.endswith("/structorview.js"):
            with open(os.path.join(WEB, "structorview.js"), encoding="utf-8") as f:
                route.fulfill(status=200, content_type="text/javascript", body=f.read())
        else:
            route.fulfill(status=200, content_type="text/html", body='<meta charset="utf-8"><body style="background:#16181f;color:#eee;--ink:#eee;--ink2:#bbb;--ink3:#999;--line:#333;--surface:#16181f;--data:#4cc;--good:#4c4;--you:#ec4;--serious:#e55">'
                          '<div id="box" style="width:1500px"></div><script src="/structorview.js"></script></body>')
    with sync_playwright() as pw:
        b = _chromium(pw)
        pg = b.new_page(viewport={"width": 1600, "height": 1300})
        pg.set_default_timeout(20000)
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.route("**/*", lambda route: serve(route))
        pg.goto("http://panel.test/")
        pg.evaluate("""() => { window.__reloaded = 0;
          CelerisStructorView.mount(document.getElementById('box'), {job: {name: '007_structor_test'}, running: true, every: 150,
            api: async u => { const r = await fetch(u); return r.json(); }, file: p => '/api/project/file?path=' + encodeURIComponent(p),
            alive: () => true, reload: () => { window.__reloaded++; }}); }""")
        # phase 1: the map and the stage list, the probability filling in, no peaks yet
        pg.wait_for_function("() => document.querySelectorAll('canvas[data-p]').length === 3 && document.querySelectorAll('#sv-stages .sv-st').length === 4")
        pg.wait_for_function("""() => { const cv = document.querySelector('canvas[data-p="0"]'); if (!cv.width) return false;
          const d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data; let col = 0;
          for (let i = 0; i < d.length; i += 4) if (d[i] !== d[i + 1] || d[i + 1] !== d[i + 2]) col++; return col > 20; }""")
        assert pg.locator("#sv-stages .sv-st.running").count() == 1 and "Find C-alphas" in pg.locator("#sv-stages .sv-st.running").inner_text()
        assert pg.locator("#sv-cv").count() == 0                         # (no peaks yet: no 3D view)
        # the slice slider moves the section: the picture changes
        before = pg.evaluate("() => document.querySelector('canvas[data-p=\"2\"]').toDataURL()")
        pg.evaluate("() => { const r = document.querySelector('input[data-s=\"2\"]'); r.value = 10; r.dispatchEvent(new Event('input')); }")
        pg.wait_for_function("(b) => document.querySelector('canvas[data-p=\"2\"]').toDataURL() !== b", arg=before)
        # phase 2: the job goes on - the peaks, links and chains arrive in the same page
        _run_to(job, 2)
        pg.wait_for_function("() => !!document.querySelector('#sv-cv') && document.querySelector('#sv-3s').textContent.includes('links')")
        t = pg.locator("#sv-3s").inner_text()
        assert "40 peaks" in t and " 39 links" in t and "40 residues in 1 traced pieces" in t, t     # (links from probability 0.5: the 39 strong ones of 76)
        px = """() => { const cv = document.querySelector('#sv-cv'), d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data; let n = 0;
          for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 0) n++; return n; }"""
        drawn = pg.evaluate(px)
        assert drawn > 300
        # the link slider shows the weak links too, or hides all; the layers switch off
        pg.evaluate("() => { const r = document.querySelector('#sv-ml'); r.value = 0; r.dispatchEvent(new Event('input')); }")
        pg.wait_for_function("() => document.querySelector('#sv-3s').textContent.includes(' 76 links')")
        pg.evaluate("() => { const r = document.querySelector('#sv-ml'); r.value = 99; r.dispatchEvent(new Event('input')); }")
        pg.wait_for_function("() => document.querySelector('#sv-3s').textContent.includes(' 0 links')")
        pg.evaluate("() => { const r = document.querySelector('#sv-ml'); r.value = 50; r.dispatchEvent(new Event('input')); }")
        pg.wait_for_function("() => document.querySelector('#sv-3s').textContent.includes(' 39 links')")
        pg.locator("[data-l=points]").uncheck()
        pg.locator("[data-l=links]").uncheck()
        pg.wait_for_function("() => document.querySelector('#sv-3s').textContent.startsWith('Drawn: 0 peaks, 0 links')")
        pg.locator("[data-l=points]").check()
        # dragging turns the view
        img = pg.evaluate("() => document.querySelector('#sv-cv').toDataURL()")
        box = pg.locator("#sv-cv").bounding_box()
        pg.mouse.move(box["x"] + 200, box["y"] + 200)
        pg.mouse.down()
        pg.mouse.move(box["x"] + 320, box["y"] + 230, steps=4)
        pg.mouse.up()
        pg.wait_for_function("(b) => document.querySelector('#sv-cv').toDataURL() !== b", arg=img)
        # a stage's facts open on a click; the histogram is the detector's
        pg.locator("#sv-stages [data-k=detect]").click()
        pg.wait_for_function("() => document.querySelector('#sv-f').textContent.includes('C-alpha candidates') && !!document.querySelector('#sv-hc')")
        assert "40" in pg.locator("#sv-f").inner_text()
        pg.locator("#sv-stages [data-k=trace]").click()
        pg.wait_for_function("() => document.querySelector('#sv-f').textContent.includes('Longest fragment')")
        # the job ended (its status says so too): the page asks once more and stops polling, then reloads the job's page
        state["status"] = "finished"
        pg.wait_for_function("() => window.__reloaded === 1")
        n = state["polls"]
        pg.wait_for_timeout(600)                                         # (a negative check: a poll would come within 150 ms)
        assert state["polls"] == n
        assert {"map.u8z", "prob.u8z", "cloud.f32z", "graph.f32z", "chains.f32z"} <= state["bins"]
        shots = os.environ.get("CELERIS_TEST_SHOTS")
        if shots:
            os.makedirs(shots, exist_ok=True)
            pg.screenshot(path=os.path.join(shots, "structor_view.png"))
        b.close()
    assert not errors, errors


def test_a_peak_is_drawn_on_the_voxel_it_was_called_in(tmp_path):
    """One bright voxel at an off-centre place (z 8, y 14, x 27 of a 40-voxel map at 2 A), the probability there and a
    peak called at that voxel's position (x y z in A, the centre of voxel 0 at 0): on each of the three sections the
    map's brightest pixel, the only coloured pixel and the peak's ring are the same pixel. The ring was drawn half a map
    voxel towards the origin (on the pixel's corner) and the section's position was written half a voxel too high."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    job = FakeJob(tmp_path / "job")
    z, y, x, apix = 8, 14, 27, 2.0
    vol = np.zeros((40, 40, 40), np.float32)
    vol[z, y, x] = 1.0
    prob = np.zeros_like(vol)
    prob[z, y, x] = 0.9
    v = sv.StageView(job, log=lambda *a: None)
    v.declare(ITEMS)
    v.frame(vol, apix, (0, 0, 0), 4.0, "sequence-free", "test device")
    v.detect_begin("as given", vol, (apix,) * 3)
    v.detected("as given", dict(ca=np.array([[x * apix, y * apix, z * apix]]), score=np.array([0.9], np.float32)),
               FakeTiles(vol.shape, prob), 0.05, 0.1, 1.0, {})
    v.end()
    d = os.path.join(job.root, sv.VIEW_DIR)

    def serve(route):
        u = route.request.url
        path = u.split("?")[0]
        if path.endswith("/api/project/structor/view"):
            with open(os.path.join(d, sv.VIEW_FILE), encoding="utf-8") as f:
                body = json.load(f)
            body.update(dir="jobs/007/structor_view", status="finished")
            route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
        elif path.endswith("/api/project/file"):
            with open(os.path.join(d, u.split("structor_view/")[-1].split("&")[0]), "rb") as f:
                route.fulfill(status=200, content_type="application/octet-stream", body=f.read())
        elif path.endswith("/structorview.js"):
            with open(os.path.join(WEB, "structorview.js"), encoding="utf-8") as f:
                route.fulfill(status=200, content_type="text/javascript", body=f.read())
        else:
            route.fulfill(status=200, content_type="text/html", body='<meta charset="utf-8"><body style="background:#16181f;color:#eee">'
                          '<div id="box" style="width:1500px"></div><script src="/structorview.js"></script></body>')
    read = """() => { const st = document.getElementById('box'), S = st._structorview.state, out = [];
        const px = cv => cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
        const set = (over, peaks) => { const o = st.querySelector('#sv-ov'); o.value = over; o.oninput({target: o}); const p = st.querySelector('#sv-pk'); p.checked = peaks; p.onchange({target: p}); };
        st.querySelectorAll('[data-s]').forEach(r => { r.value = [8, 14, 27][+r.dataset.s]; r.oninput(); });
        st.querySelectorAll('canvas[data-p]').forEach((cv, i) => {
          const W = cv.width, o = {W, H: cv.height, label: st.querySelector(`[data-v="${i}"]`).textContent};
          set(0, false); const a = px(cv);                       // the map alone (the two guide lines are on every picture)
          set(100, false); const b = px(cv);                     // + the probability
          set(0, true); const c = px(cv);                        // the map + the peaks
          let best = -1; const col = [], ring = [0, 0, 0];
          for (let k = 0; k < a.length; k += 4) { const u = (k / 4) % W, w = Math.floor(k / 4 / W);
            if (a[k] === a[k + 1] && a[k] === a[k + 2] && a[k] > best) { best = a[k]; o.bright = [u, w]; }
            if (b[k] !== a[k] || b[k + 1] !== a[k + 1] || b[k + 2] !== a[k + 2]) col.push([u, w]);
            const dd = Math.abs(c[k] - a[k]) + Math.abs(c[k + 1] - a[k + 1]) + Math.abs(c[k + 2] - a[k + 2]);
            ring[0] += dd * (u + 0.5); ring[1] += dd * (w + 0.5); ring[2] += dd; }
          o.coloured = col; o.ring = [ring[0] / ring[2], ring[1] / ring[2]]; out.push(o); });
        return out; }"""
    with sync_playwright() as pw:
        b = _chromium(pw)
        pg = b.new_page(viewport={"width": 1600, "height": 1300})
        pg.set_default_timeout(20000)
        pg.route("**/*", lambda route: serve(route))
        pg.goto("http://view.test/")
        pg.evaluate("""() => CelerisStructorView.mount(document.getElementById('box'), {job: {name: '007_structor_test'}, running: false,
            api: async u => (await fetch(u)).json(), file: p => '/api/project/file?path=' + p})""")
        pg.wait_for_function("() => { const s = document.getElementById('box')._structorview.state; return s.cloud && s.map && document.querySelector('canvas[data-p]'); }")
        got = pg.evaluate(read)
        b.close()
    # sections at z, y, x: picture axes (across, down) = (x, y), (x, z), (y, z)
    for o, (u, w, at) in zip(got, [(x, y, z), (x, z, y), (y, z, x)]):
        assert (o["W"], o["H"]) == (40, 40) and o["bright"] == [u, w] and o["coloured"] == [[u, w]], o
        assert abs(o["ring"][0] - (u + 0.5)) < 0.1 and abs(o["ring"][1] - (w + 0.5)) < 0.1, o      # the ring's centre = the pixel's
        assert o["label"] == f"{at * apix:.0f} Å", o
