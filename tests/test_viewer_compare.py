# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The 3D viewer's payloads (gallery.py, webapp /api/project/volume and /api/project/compare): a big map's staged read
(the preview's planes first, the full map from the same read, equal to read_mrc), the preview payload in the map
file's voxels, 204 for a preview that would not help, gzip-encoded answers; the comparison payload (maps scaled to the
first, one range, RGBA blocks; a difference A - B' and B' - A); the class table's posterior histogram. CPU, ~10 s."""
import gzip
import json
import os
import struct
import threading

import numpy as np
import pytest

from celeris import gallery
from celeris.jobs import posterior_hist
from celeris.maputil import read_mrc, write_mrc
from celeris.project import Project
import volumejs


def _blob_map(n, centers, apix=2.0, seed=0, noise=0.02):
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[:n, :n, :n].astype(np.float32) - n / 2
    v = sum(a * np.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * s ** 2)) for c, s, a in centers)
    return (v + noise * rng.standard_normal(v.shape)).astype(np.float32)


def _parse(b):
    n = struct.unpack("<I", b[:4])[0]
    return json.loads(b[4:4 + n]), b[4 + n:]


def test_staged_read_and_preview(tmp_path):
    n = 200                                                   # > 1.5 x PREVIEW_BOX: read in two passes (k = 2)
    v = _blob_map(n, [((0, 0, 0), 12, 1.0), ((20, -10, 5), 6, 0.8)])
    p = write_mrc(str(tmp_path / "big.mrc"), v, 1.5)
    pre, apix, k = gallery.read_preview(p)
    assert k == 2 and pre.shape == (100, 100, 100) and abs(apix - 3.0) < 1e-6
    assert np.allclose(pre, v[::2].reshape(100, 100, 2, 100, 2).mean((2, 4)), atol=1e-6)
    full, a2 = gallery.read_map(p)
    assert np.array_equal(full, read_mrc(p)[0]) and abs(a2 - 1.5) < 1e-6
    head, data = _parse(gallery.volume_payload(p, 96, preview=True))
    assert head["preview"] == 2 and head["box"] == n and abs(head["apix_file"] - 1.5) < 1e-6
    assert all(s % 2 == 0 for s in head["crop_start"]) and len(data) == int(np.prod(head["shape"]))
    small = write_mrc(str(tmp_path / "small.mrc"), _blob_map(40, [((0, 0, 0), 5, 1.0)]), 2.0)
    assert gallery.read_preview(small)[2] == 1


def test_compare_payload_scales_and_differences(tmp_path):
    n = 48
    a = _blob_map(n, [((0, 0, 0), 5, 1.0), ((0, 0, 10), 3, 0.6)], seed=1)
    b = 0.5 * _blob_map(n, [((0, 0, 0), 5, 1.0)], seed=2)           # A without its second blob, half as strong
    pa, pb = (write_mrc(str(tmp_path / f"{x}.mrc"), m, 2.0) for x, m in (("a", a), ("b", b)))
    head, data = _parse(gallery.compare_payload([pa, pb, pa], 64))
    assert head["kind"] == "maps" and head["n"] == 3 and head["names"] == ["a.mrc", "b.mrc", "a.mrc"]
    assert abs(head["scale"][1] - 2.0) < 0.3 and abs(head["scale"][2] - 1.0) < 1e-6
    assert head["lo"][0] == head["lo"][1] and head["hi"][0] == head["hi"][2]          # one range
    vox = int(np.prod(head["shape"]))
    assert len(data) == vox * 4                                      # one RGBA block (3 maps + an empty channel)
    rgba = np.frombuffer(data, np.uint8).reshape(*head["shape"], 4)
    assert np.array_equal(rgba[..., 0], rgba[..., 2]) and rgba[..., 3].max() == 0
    head, data = _parse(gallery.compare_payload([pa, pb], 64, diff=True))
    assert head["kind"] == "diff" and head["n"] == 3 and head["diff_lowpass_a"] > 0
    rgba = np.frombuffer(data, np.uint8).reshape(*head["shape"], 4)
    c = np.array(head["shape"]) // 2
    sh = head["shape"][0] / n                                        # (the crop may change the grid)
    blob2 = tuple(int(round(c[i] + d * sh)) for i, d in enumerate((0, 0, 10)))
    assert rgba[blob2][1] > 100 and rgba[blob2][2] == 0             # more in A at A's second blob, not more in B


def test_endpoints_preview_and_compare(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Class3D", {})
    for k, cen in ((1, (0, 0, 0)), (2, (0, 0, 6))):
        prj.write_mrc(j.out(f"class{k:02d}_map.mrc"), _blob_map(40, [(cen, 5, 1.0)], seed=k), 2.0)
    prj.set_status(j, "finished", {})
    rel = [prj.rel(j.find(f"class{k:02d}_map.mrc")) for k in (1, 2)]
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    H = {"x-celeris-project": prj.root}
    r = c.get("/api/project/volume", params=dict(path=rel[0], size=64, preview=1), headers=H)
    assert r.status_code == 204                                       # small: read whole at once, no preview
    r = c.get("/api/project/volume", params=dict(path=rel[0], size=64), headers=H)
    assert r.status_code == 200 and r.headers.get("content-encoding") == "gzip"
    raw = c.get("/api/project/volume", params=dict(path=rel[0], size=64), headers=dict(H, **{"accept-encoding": "identity"}))
    assert raw.content == r.content and "content-encoding" not in raw.headers
    r = c.get("/api/project/compare", params=dict(paths="\n".join(rel), size=48), headers=H)
    assert r.status_code == 200, r.text
    head, _ = _parse(r.content)
    assert head["n"] == 2 and head["names"] == [os.path.basename(x) for x in rel] and "paths" not in head
    d = c.get("/api/project/compare", params=dict(paths="\n".join(rel), size=48, diff=1), headers=H)
    assert _parse(d.content)[0]["kind"] == "diff"
    assert c.get("/api/project/compare", params=dict(paths=rel[0]), headers=H).status_code == 400
    # the disk copies are written after the answer, on threads of their own (temp file + replace): wait for them, and
    # read the finished files only (a listing taken while one was written named its temporary file, gone by the open)
    for th in [t for t in threading.enumerate() if t.name == "volume-cache"]:
        th.join(60)
        assert not th.is_alive(), "a volume cache write still running after 60 s"
    vols = [f for f in os.listdir(os.path.join(j.data_path, "volumes")) if f.endswith(".bin")]
    assert vols, os.listdir(os.path.join(j.data_path, "volumes"))
    for f in vols:                                                     # cached gzip-compressed
        with open(os.path.join(j.data_path, "volumes", f), "rb") as fh:
            assert gzip.decompress(fh.read())[:4]
    # a motion's frames (morphview.js through volume.js loadFrames): more than the comparison's 8 maps, one range
    many = rel * 6
    f = c.get("/api/project/compare", params=dict(paths="\n".join(many), size=384, frames=1), headers=H)
    assert f.status_code == 200, f.text
    head, data = _parse(f.content)
    assert head["n"] == 12 and len(set(head["lo"])) == 1 and len(data) == 3 * 4 * int(np.prod(head["shape"]))
    assert _parse(c.get("/api/project/compare", params=dict(paths="\n".join(many), size=48), headers=H).content)[0]["n"] == 8


def test_frames_size_budget():
    assert gallery.frames_size(3, 384) == 355 and gallery.frames_size(11, 384) == 230 and gallery.frames_size(32, 384) == 161
    assert gallery.frames_size(3, 160) == 160 and gallery.frames_size(10 ** 6, 384) == 48
    assert 32 * gallery.frames_size(32, 384) ** 3 <= gallery.FRAME_VOXELS


def test_posterior_hist():
    post = np.array([[0.95, 0.05], [0.55, 0.45], [0.25, 0.75], [0.02, 0.98]])
    z = post.argmax(1)
    assert posterior_hist(post, z, 0) == [0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    assert posterior_hist(post, z, 1) == [0, 0, 0, 0, 0, 0, 0, 1, 0, 1]


def test_crop_holds_what_the_default_level_shows():
    """A map whose cleanest level shows only its core (outer pieces apart from it, as a virus's outer layer at a
    lowered level) is cropped so that those pieces fit: cut at the core's reach they ran into the cube's faces
    (a 74 px cube of a 200 px box)."""
    import numpy as np
    from celeris import gallery
    n = 128
    z, y, x = (np.indices((n, n, n)) - n // 2).astype(np.float32)
    v = (np.sqrt(x * x + y * y + z * z) < 24).astype(np.float32)
    for c in [(40, 0, 0), (-40, 0, 0), (0, 40, 0), (0, -40, 0), (0, 0, 40), (0, 0, -40)]:
        v += 0.5 * (np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) < 7)
    look = gallery._coarse_look(v, False)
    assert look["reach"] >= 45 / 64, look["reach"]                 # the outer pieces reach 47 px of 64 (the core 24)
    cut = gallery._cube(v.shape, look["reach"])
    assert all(sl.start <= n // 2 - 47 and sl.stop >= n // 2 + 47 for sl in cut)


def _tiles_page(tmp_path, maps):
    """A static page with volume.js and a comparison payload of `maps` (served by a thread); returns its base URL and
    the server."""
    import http.server
    import shutil
    import threading
    web = os.path.join(os.path.dirname(gallery.__file__), "web")
    site = tmp_path / "site"
    site.mkdir()
    volumejs.copy_to(site)
    paths = [write_mrc(str(tmp_path / f"class{k + 1:02d}.mrc"), m, 2.0) for k, m in enumerate(maps)]
    (site / "cmp.pay").write_bytes(gallery.compare_payload(paths, 96))
    (site / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><style>body{margin:0;background:#000}#w{position:relative;width:900px;'
        'height:600px}#w canvas{position:absolute;inset:0;width:100%;height:100%}</style><div id="w"><canvas id="c">'
        '</canvas></div>' + volumejs.tags(), encoding="utf-8")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(site), **kw)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}", srv


def test_side_by_side_high_quality_lights_each_tile_by_its_own_map(tmp_path):
    """Class maps side by side under Soft occlusion (ambient occlusion from the occupancy volume): every tile is lit about
    as brightly as under flat lighting. With one occupancy of all shown maps (the union), a small map's tile was
    shaded by the bigger maps' density around it - near black (0.24 x flat here) while the biggest maps looked right;
    without a stored occupancy verdict a comparison never got its occlusion at all (0.6 x flat everywhere). Both
    occupancy paths (GPU pass, CPU fallback), with and without the stored verdict. SwiftShader, ~1 min."""
    pytest.importorskip("playwright.sync_api")
    import io
    from PIL import Image
    from playwright.sync_api import sync_playwright
    n = 64
    z, y, x = np.indices((n, n, n), dtype=np.float32) - n // 2
    rng = np.random.default_rng(0)
    maps = []
    for r, (ex, ey, ez) in [(10, (14, 0, 0)), (16, (0, 12, 0)), (9, (0, 0, 14)), (11, (-12, 0, 0)), (17, (0, -10, 8))]:
        v = np.exp(-(x * x + y * y + z * z) / (r * r / 2)) + 0.8 * np.exp(-((x - ex) ** 2 + (y - ey) ** 2 + (z - ez) ** 2) / 18)
        maps.append((v + 0.02 * rng.standard_normal(v.shape)).astype(np.float32))
    base, srv = _tiles_page(tmp_path, maps)
    mode = "(k) => { const m = CelerisVolume.renderMode(k); V.setLighting(m.light); V.setGraphics(m.graphics); }"

    def tiles(pg):
        pg.evaluate("() => new Promise(r => { V.redraw(); requestAnimationFrame(() => requestAnimationFrame(r)); })")
        pg.wait_for_function("() => !V.state.oTimer", timeout=120000)
        pg.wait_for_timeout(600)
        pg.evaluate("() => new Promise(r => { V.redraw(); requestAnimationFrame(() => requestAnimationFrame(r)); })")
        pg.wait_for_timeout(400)
        img = np.asarray(Image.open(io.BytesIO(pg.locator("#c").screenshot())).convert("RGB"), float)
        H, W = img.shape[:2]
        out = []
        for t in pg.evaluate("V.tiles"):
            sub = img[int(t["y"] * H):int((t["y"] + t["h"]) * H), int(t["x"] * W):int((t["x"] + t["w"]) * W)]
            fg = np.abs(sub - sub[2, 2]).sum(2) > 30
            out.append(sub.sum(2)[fg].mean() / 3 if fg.sum() > 500 else 0.0)
        return np.array(out)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            for path in ("gpu", "cpu"):
                for verdict in (False, True):
                    pg = b.new_page(viewport={"width": 940, "height": 640})
                    errs = []
                    pg.on("pageerror", lambda e: errs.append(str(e)))
                    pg.goto(base + "/index.html")
                    pg.evaluate("""([path, verdict]) => {
                      const g = document.createElement('canvas').getContext('webgl2'), e = g.getExtension('WEBGL_debug_renderer_info');
                      const r = String(g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER));
                      localStorage.clear(); if (verdict) localStorage.setItem('celeris-v3-occ1:' + r, path); }""", [path, verdict])
                    opts = "{}" if verdict else "{occupancy: '%s'}" % path
                    pg.evaluate("async (u) => { window.V = CelerisVolume.create(document.getElementById('c'), %s); "
                                "await V.loadMulti(u); V.setMulti({tiles: true}); }" % opts, base + "/cmp.pay")
                    pg.evaluate(mode, "simple")
                    flat = tiles(pg)
                    pg.evaluate(mode, "high")
                    high = tiles(pg)
                    pg.close()
                    assert not errs, errs
                    assert len(flat) == 5 and flat.min() > 50, flat
                    ratio = high / flat
                    assert ratio.min() > 0.65 and ratio.max() / ratio.min() < 1.6, (path, verdict, flat, high)
            b.close()
    finally:
        srv.shutdown()
