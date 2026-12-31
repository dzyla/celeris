# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Studio movies (web/studiomovie.js, studio_movie.py, render.movie; docs/studio.md "Movies"): camera interpolation
(quaternion slerp, centre, shift, distance), the timed commands' forms and the script's timeline in node; a movie
played on a stand-in page (turn, rock, roll, a view transition, a morph's positions, an instant command at its frame);
the encoder (ffmpeg) on made frames; the routes (view-only: none; a project: frames in, an MP4 in studio/movies);
the spec's views and movie keys; and - with playwright and its Chromium (SwiftShader) - a short movie recorded in the
Studio page from commands and encoded (an MP4 when this machine has ffmpeg, else the browser's WebM), a morph scrubbed
there, and cel.render.movie's frames."""
import json
import math
import os
import shutil
import subprocess
import time

import numpy as np
import pytest

from celeris import studio_movie, viewspec
from test_studiocmd import NODE, WEB

DATA = os.path.join(os.path.dirname(__file__), "data")
node_only = pytest.mark.skipif(NODE is None, reason="needs node")
HAVE_FFMPEG = bool(studio_movie.encoder()["encoder"])


def node(body, data=None):
    src = ("const M = require(process.argv[1]);\nconst D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"(async () => {{ const out = await (async () => {{ {body} }})(); process.stdout.write(JSON.stringify(out)); }})();")
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiomovie.js")], input=json.dumps(data or {}),
                       capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@node_only
def test_camera_interpolation():
    """slerp: the endpoints exactly, unit length, the shorter way (q and -q are one turn), half the angle at 0.5; a
    camera: centre and shift in proportion, the distance geometrically (an even zoom); ease: sinusoidal from 0 to 1."""
    got = node("""
      const h = Math.SQRT1_2, a = [0, 0, 0, 1], b = [0, h, 0, h], nb = b.map(x => -x);
      const s0 = M.slerp(a, b, 0), s1 = M.slerp(a, b, 1), m = M.slerp(a, b, 0.5), mn = M.slerp(a, nb, 0.5);
      const c0 = {rotation: a, center: [0, 0, 0], shift: [0, 0], distance: 10}, c1 = {rotation: b, center: [10, -4, 2], shift: [2, 6], distance: 40};
      const c = M.interpCamera(c0, c1, 0.5), e = M.interpCamera(c0, c1, 1);
      return {s0, s1, m, mn, norm: Math.hypot(...m), c, e, ease: [0, 0.25, 0.5, 1].map(t => M.ease('sinusoidal', t)), lin: M.ease('linear', 0.3)};""")
    assert got["s0"] == [0, 0, 0, 1] and max(abs(x - y) for x, y in zip(got["s1"], [0, 0.5 ** 0.5, 0, 0.5 ** 0.5])) < 1e-12
    half = [0, math.sin(math.pi / 8), 0, math.cos(math.pi / 8)]
    assert max(abs(x - y) for x, y in zip(got["m"], half)) < 1e-12 and abs(got["norm"] - 1) < 1e-12
    assert max(abs(x - y) for x, y in zip(got["mn"], half)) < 1e-12          # (-q: the same turn, the shorter way)
    assert got["c"]["center"] == [5, -2, 1] and got["c"]["shift"] == [1, 3] and abs(got["c"]["distance"] - 20) < 1e-9
    assert got["e"]["distance"] == 40 and got["e"]["center"] == [10, -4, 2]
    assert got["ease"][0] == 0 and abs(got["ease"][1] - (0.5 - 0.5 * math.cos(math.pi / 4))) < 1e-12 and got["ease"][3] == 1
    assert got["lin"] == 0.3


@node_only
def test_timed_command_forms_and_timeline():
    got = node("""
      const P = l => { try { return M.parse(l, {wide: {}}); } catch (e) { return 'ERR ' + e.message; } };
      const C = l => M.compile(l, {wide: {}});
      return {
        turn: P('turn y 2 180'), plain: P('turn y 90'), pairs: P('turn x 10 y 20'), kw: P('turn x 3 frames 10'),
        rock: P('rock y 30 60'), rock2: P('rock x 20 40 cycles 2'), roll: P('roll y 120'), move: P('move x 0.5 40'), zoom: P('zoom 2 frames 60'),
        zoom1: P('zoom 2'), view: P('view wide frames 60'), viewi: P('view wide'), viewo: P('view other frames 5'), side: P('view front'),
        wait: P('wait'), wait5: P('wait 5'), morph: P('morph #1 #2/A frames 120 method linear rate sinusoidal'),
        fade: P('fade #2 out frames 30'), color: P('color /A red'),
        bad1: P('turn y 2 frames 0'), bad2: P('morph #1'), bad3: P('morph #1 #2 method spline'), bad4: P('fade #2 sideways'), bad5: P('wait 0'),
        t1: C(['turn y 2 180', 'wait 180']).frames,
        t2: C(['turn y 2 90', 'morph #1 #2 frames 120', 'wait']).frames,
        t3: C(['wait 10', 'color red', 'turn y 1 5']),
        t4: C(['view name a', 'turn y 1 30', 'view a frames 20', 'wait 25', 'movie encode x.mp4']),
        t5: C(['morph #1 #2 frames 0', 'color red']).frames};""")
    assert got["turn"] == {"kind": "turn", "axis": "y", "step": 2, "frames": 180}
    assert got["plain"] is None and got["pairs"] is None and got["kw"]["frames"] == 10 and got["zoom1"] is None
    assert got["rock"]["frames"] == 60 and got["rock"]["degrees"] == 30 and got["rock2"]["frames"] == 80
    assert got["roll"]["step"] == 3 and got["roll"]["frames"] == 120
    assert got["move"] == {"kind": "move", "axis": "x", "step": 0.5, "frames": 40}
    assert got["zoom"]["factor"] == 2 and got["zoom"]["frames"] == 60
    assert got["view"]["frames"] == 60 and got["view"]["rate"] == "sinusoidal" and got["viewi"]["instant"]
    assert got["viewo"] is None and got["side"] is None              # (not a saved view; a side: studiocmd's own view)
    assert got["wait"] == {"kind": "wait", "frames": None} and got["wait5"]["frames"] == 5
    assert got["morph"]["recipe"] == {"models": [0, 1], "method": "linear", "chains": [None, ["A"]]}
    assert got["morph"]["frames"] == 120 and got["morph"]["rate"] == "sinusoidal"
    assert got["fade"] == {"kind": "fade", "object": 1, "dir": "out", "frames": 30} and got["color"] is None
    for k in ("bad1", "bad2", "bad3", "bad4", "bad5"):
        assert str(got[k]).startswith("ERR"), (k, got[k])
    assert got["t1"] == 180 and got["t2"] == 120
    ev = got["t3"]["events"]
    assert got["t3"]["frames"] == 15 and [e["frame"] for e in ev] == [10, 10] and ev[0]["line"] == "color red"
    assert got["t4"]["frames"] == 30 and [e["frame"] for e in got["t4"]["events"]] == [0, 0, 0]   # (movie lines: not events)
    assert got["t5"] == 0


@node_only
def test_movie_on_a_stand_in_page():
    """A script played on a stand-in page: the instant command runs at its frame; a turn of 2 degrees a frame; a rock
    ends where it began; a roll makes 360 degrees; a view transition ends on the saved camera exactly; a morph's
    positions run 0 -> 1 (the last frame at 1) by its rate."""
    got = node("""
      const ops = [], cam = {rotation: [0, 0, 0, 1], center: [0, 0, 0], shift: [0, 0], distance: 50};
      let morph = [], ran = [];
      const views = {far: {rotation: [0, 0.6, 0, 0.8], center: [5, 5, 5], shift: [1, 1], distance: 100}};
      M.mount({views: () => views, camera: () => JSON.parse(JSON.stringify(cam)), setCamera: c => { Object.assign(cam, JSON.parse(JSON.stringify(c))); ops.push(['cam', c.distance]); },
        turn: (ax, d) => ops.push(['turn', ax, d]), move: () => {}, zoom: () => {}, run: async l => { ran.push([l, frame]); },
        restore: async () => {}, morphSetup: async (r, s) => { morph.push(['setup', s]); }, morphAt: async s => { morph.push(s); }, log: () => {}});
      let frame = 0;
      const L = (lines) => { M.load(lines, {spec: {}, camera: cam}); };
      L(['color red', 'turn y 2 3', 'wait 3', 'rock x 20 12', 'wait', 'roll z 8', 'wait', 'color blue', 'view far frames 4', 'morph #1 #2 frames 5 rate sinusoidal', 'wait', 'color green']);
      const n = await M.playFrames({onFrame: f => { frame = f + 1; }});
      const sum = ax => ops.filter(o => o[0] === 'turn' && o[1] === ax).reduce((s, o) => s + o[2], 0);
      return {n, ran, y: sum('y'), x: sum('x'), z: sum('z'), cam, morph, xs: ops.filter(o => o[0] === 'turn' && o[1] === 'x').map(o => o[2])};""")
    assert got["n"] == 3 + 12 + 8 + 5
    assert got["ran"] == [["color red", 0], ["color blue", 23]]          # (one after the last frame: never drawn, not run)
    assert abs(got["y"] - 6) < 1e-12 and abs(got["x"]) < 1e-9 and abs(got["z"] - 360) < 1e-9
    assert max(abs(v) for v in got["xs"]) < 20 * math.pi / 12 + 1e-9                     # (each step a part of the swing)
    assert got["cam"]["distance"] == 100 and got["cam"]["center"] == [5, 5, 5] and got["cam"]["rotation"] == [0, 0.6, 0, 0.8]
    m = got["morph"]
    assert m[0] == ["setup", 0] and len(m) == 6 and abs(m[-1] - 1) < 1e-12 and all(a < b for a, b in zip(m[1:], m[2:]))
    assert abs(m[1] - (0.5 - 0.5 * math.cos(math.pi / 5))) < 1e-12


def _frames(d, n=6, w=64, h=48):
    from PIL import Image
    os.makedirs(d, exist_ok=True)
    for i in range(n):
        a = np.zeros((h, w, 3), np.uint8)
        a[:, :] = (20, 30, 40)
        a[10:30, 5 + 6 * i:20 + 6 * i] = (240, 180, 60)
        Image.fromarray(a).save(os.path.join(d, f"frame_{i:05d}.png"))


def _count(path, w=None, h=None):
    """The frames of a video: decoded to 8-bit grey 16 x 16 pictures, counted by their bytes."""
    info = studio_movie.encoder()
    r = subprocess.run([info["exe"], "-v", "error", "-i", path, "-vf", "scale=16:16", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                       capture_output=True, timeout=120)
    return len(r.stdout) // 256 if r.returncode == 0 else -1


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg (PATH or imageio-ffmpeg)")
def test_encode_frames(tmp_path):
    """Made frames -> an H.264 MP4 (each frame), a VP9 WebM, the temporal denoise; an odd size padded."""
    d = str(tmp_path / "f")
    _frames(d, 6, 65, 47)
    r = studio_movie.encode_dir(d, str(tmp_path / "m.mp4"), fps=24, quality="high")
    assert os.path.getsize(r["path"]) > 500 and r["frames"] == 6 and "H.264" in r["codec"]
    assert _count(r["path"]) == 6
    if studio_movie.encoder()["vp9"]:
        r2 = studio_movie.encode_dir(d, str(tmp_path / "m.webm"), fps=24, quality="medium", denoise="temporal")
        assert os.path.getsize(r2["path"]) > 200 and "VP9" in r2["codec"] and "atadenoise" in r2["codec"]
    with pytest.raises(ValueError, match="no frames"):
        studio_movie.encode_dir(str(tmp_path), str(tmp_path / "x.mp4"))
    base = str(tmp_path / "movies")
    mid = studio_movie.begin(base)
    with pytest.raises(ValueError, match="PNG"):
        studio_movie.add_frame(base, mid, 0, b"not a png")
    with pytest.raises(ValueError, match="movie id"):
        studio_movie.add_frame(base, "../x", 0, b"")
    for i in range(3):
        with open(os.path.join(d, f"frame_{i:05d}.png"), "rb") as fh:
            studio_movie.add_frame(base, mid, i, fh.read())
    with pytest.raises(ValueError, match="name"):
        studio_movie.finish(base, mid, "../evil")
    out = studio_movie.finish(base, mid, "three", fps=10)
    assert out["frames"] == 3 and os.path.isfile(os.path.join(base, "three.mp4")) and not os.path.isdir(os.path.join(base, ".frames", mid))


NOFOLLOW = {"follow_symlinks": False} if os.utime in os.supports_follow_symlinks else {}   # (Windows: utime has no such option)


def test_only_frame_folders_begin_made_are_removed(tmp_path):
    """begin drops frame folders older than a day, and cancel / finish drop a movie's: only folders begin made (a movie
    id holding its mark). Another folder under .frames, one named like an id without the mark, and a link were
    removed with everything in them."""
    base = str(tmp_path / "movies")
    root = os.path.join(base, ".frames")
    os.makedirs(os.path.join(root, "notes"))
    open(os.path.join(root, "notes", "keep.txt"), "w").close()
    os.makedirs(os.path.join(root, "0123456789abcdef"))                  # (an id's name, no mark)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "data.bin").write_bytes(b"x")
    os.symlink(str(outside), os.path.join(root, "fedcba9876543210"))
    old = studio_movie.begin(base)
    for d in ("notes", "0123456789abcdef", "fedcba9876543210", old):
        os.utime(os.path.join(root, d), (1.0, 1.0), **NOFOLLOW)
    new = studio_movie.begin(base)                                       # (cleans up what is older than a day)
    assert not os.path.exists(os.path.join(root, old)) and os.path.isdir(os.path.join(root, new))
    assert os.path.isfile(os.path.join(root, "notes", "keep.txt")) and os.path.isdir(os.path.join(root, "0123456789abcdef"))
    assert (outside / "data.bin").exists() and os.path.islink(os.path.join(root, "fedcba9876543210"))
    studio_movie.cancel(base, "0123456789abcdef")
    studio_movie.cancel(base, "fedcba9876543210")
    assert os.path.isdir(os.path.join(root, "0123456789abcdef")) and (outside / "data.bin").exists()
    studio_movie.cancel(base, new)
    assert not os.path.exists(os.path.join(root, new))


def test_routes(tmp_path):
    """A view-only server encodes nothing (writable false, frames refused); a project's dashboard takes frames and
    makes studio/movies/<name>.mp4, served back as a download."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    vo = TestClient(webapp.create(str(tmp_path / "w1"), project_dir=prj.root, view_only=True))
    e = vo.get("/api/project/studio/movie/encoder").json()
    assert e["writable"] is False and "exe" not in e
    assert vo.post("/api/project/studio/movie/begin", json={}).status_code == 403
    if not HAVE_FFMPEG:
        return
    c = TestClient(webapp.create(str(tmp_path / "w2"), project_dir=prj.root))
    assert c.get("/api/project/studio/movie/encoder").json()["writable"] is True
    mid = c.post("/api/project/studio/movie/begin", json={}).json()["id"]
    d = str(tmp_path / "f")
    _frames(d, 4)
    for i in range(4):
        with open(os.path.join(d, f"frame_{i:05d}.png"), "rb") as fh:
            assert c.post(f"/api/project/studio/movie/frame?id={mid}&i={i}", content=fh.read(), headers={"Content-Type": "image/png"}).status_code == 200
    assert c.post(f"/api/project/studio/movie/frame?id={mid}&i=9", content=b"xx").status_code == 400
    r = c.post("/api/project/studio/movie/encode", json={"id": mid, "name": "clip", "fps": 12, "quality": "medium"}).json()
    assert r["path"] == "studio/movies/clip.mp4" and r["frames"] == 4 and os.path.isfile(os.path.join(prj.root, r["path"]))
    f = c.get("/api/project/studio/movie/file?name=clip.mp4")
    assert f.status_code == 200 and f.headers["content-type"] == "video/mp4" and len(f.content) == r["bytes"]
    assert c.get("/api/project/studio/movie/file?name=../project.db").status_code == 400


def _fake_ffmpeg(tmp_path, ok: bool) -> dict:
    """An encoder() answer whose ffmpeg is a stand-in: one that fails (exit 1, an error on stderr) or one that writes a
    small file where the real one would write the movie (its last argument)."""
    import sys
    exe = tmp_path / ("ffmpeg_ok" if ok else "ffmpeg_bad")
    body = ("import sys\nopen(sys.argv[-1], 'wb').write(b'\\x00' * 1000)\n" if ok
            else "import sys\nsys.stderr.write('Unknown encoder: stand-in failure\\n')\nsys.exit(1)\n")
    exe.write_text(f"#!{sys.executable}\n" + body)
    exe.chmod(0o755)
    return {"encoder": "ffmpeg", "exe": str(exe), "version": "stand-in", "h264": True, "vp9": False, "mpeg4": False}


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@pytest.mark.skipif(os.name == "nt", reason="the stand-in ffmpeg is a script started by its #! line")
def test_a_failed_encode_keeps_the_frames_and_the_same_render_reuses_them(tmp_path, monkeypatch):
    """A failing ffmpeg: the encode raises, saying the frames are kept, and they are (marked failed). open_movie with
    the render's key reopens that folder and lists its frames; another key, or the same key while a render is going on
    there, gets a new folder. A good encode then drops them. A failed folder outlives the day-old sweep, not a week."""
    base = str(tmp_path / "movies")
    key, other = "ab" * 8, "cd" * 8
    m = studio_movie.open_movie(base, key)
    assert m["reused"] == 0 and m["have"] == []
    mid = m["id"]
    for i in range(3):
        studio_movie.add_frame(base, mid, i, PNG)
    d = os.path.join(base, ".frames", mid)
    bad = _fake_ffmpeg(tmp_path, ok=False)
    monkeypatch.setattr(studio_movie, "encoder", lambda refresh=False: dict(bad))
    with pytest.raises(RuntimeError) as e:
        studio_movie.finish(base, mid, "clip", fps=10)
    assert "stand-in failure" in str(e.value) and "3 rendered frames are kept" in str(e.value)
    assert studio_movie.frames_in(d) == [0, 1, 2] and os.path.isfile(os.path.join(d, studio_movie.FAILED))
    assert not os.path.exists(os.path.join(base, "clip.mp4")) and not os.path.exists(os.path.join(base, "clip.mp4.part.mp4"))
    assert studio_movie.open_movie(base, other)["id"] != mid                       # (another render: a new folder)
    again = studio_movie.open_movie(base, key)
    assert again["id"] == mid and again["have"] == [0, 1, 2] and again["reused"] == 3 and "stand-in failure" in again["failed"]
    assert not os.path.isfile(os.path.join(d, studio_movie.FAILED))
    busy = studio_movie.open_movie(base, key)                                      # (being rendered again just now)
    assert busy["id"] != mid and busy["reused"] == 0
    studio_movie.cancel(base, busy["id"])
    old = time.time() - 2 * studio_movie.BUSY_S
    os.utime(d, (old, old))
    assert studio_movie.open_movie(base, key)["id"] == mid                         # (an interrupted render: reopened)
    studio_movie.add_frame(base, mid, 3, PNG)
    good = _fake_ffmpeg(tmp_path, ok=True)
    monkeypatch.setattr(studio_movie, "encoder", lambda refresh=False: dict(good))
    out = studio_movie.finish(base, mid, "clip", fps=10)
    assert out["frames"] == 4 and os.path.getsize(os.path.join(base, "clip.mp4")) == 1000 and not os.path.exists(d)
    # the sweep: a failed folder kept past a day, dropped after a week; a plain one dropped after a day
    monkeypatch.setattr(studio_movie, "encoder", lambda refresh=False: dict(bad))
    f1, f2 = studio_movie.open_movie(base, key)["id"], studio_movie.begin(base)
    for f in (f1, f2):
        studio_movie.add_frame(base, f, 0, PNG)
    with pytest.raises(RuntimeError):
        studio_movie.finish(base, f1, "x")
    two_days = time.time() - 2 * 86400
    for f in (f1, f2):
        os.utime(os.path.join(base, ".frames", f), (two_days, two_days))
    studio_movie.begin(base)
    assert os.path.isdir(os.path.join(base, ".frames", f1)) and not os.path.exists(os.path.join(base, ".frames", f2))
    week = time.time() - 8 * 86400
    os.utime(os.path.join(base, ".frames", f1), (week, week))
    studio_movie.begin(base)
    assert not os.path.exists(os.path.join(base, ".frames", f1))


@pytest.mark.skipif(os.name == "nt", reason="the stand-in ffmpeg is a script started by its #! line")
def test_routes_keep_the_frames_of_a_failed_encode(tmp_path, monkeypatch):
    """The routes with a failing ffmpeg: encode answers 400 saying the frames are kept; begin with the render's key
    gets the same movie and its frames back; encoding again (a working ffmpeg) needs no frame sent again."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    c = TestClient(webapp.create(str(tmp_path / "w"), project_dir=prj.root))
    bad = _fake_ffmpeg(tmp_path, ok=False)
    monkeypatch.setattr(studio_movie, "encoder", lambda refresh=False: dict(bad))
    key = "0123abcd" * 2
    b = c.post("/api/project/studio/movie/begin", json={"key": key}).json()
    assert b["reused"] == 0
    for i in range(2):
        assert c.post(f"/api/project/studio/movie/frame?id={b['id']}&i={i}", content=PNG).status_code == 200
    r = c.post("/api/project/studio/movie/encode", json={"id": b["id"], "name": "clip", "fps": 12})
    assert r.status_code == 400 and "kept on the server" in r.json()["detail"]
    old = time.time() - 2 * studio_movie.BUSY_S
    os.utime(os.path.join(prj.root, "studio", "movies", ".frames", b["id"]), (old, old))
    b2 = c.post("/api/project/studio/movie/begin", json={"key": key}).json()
    assert b2["id"] == b["id"] and b2["have"] == [0, 1] and b2["reused"] == 2
    assert c.post("/api/project/studio/movie/begin", json={"key": "../x"}).status_code == 400
    k2 = "fedc0987" * 2                                        # (a render stopped by an error in the page: kept, marked)
    b3 = c.post("/api/project/studio/movie/begin", json={"key": k2}).json()
    assert c.post(f"/api/project/studio/movie/frame?id={b3['id']}&i=0", content=PNG).status_code == 200
    assert c.post("/api/project/studio/movie/cancel", json={"id": b3["id"], "keep": "the tracer lost its context"}).json()["ok"]
    b4 = c.post("/api/project/studio/movie/begin", json={"key": k2}).json()
    assert b4["id"] == b3["id"] and b4["have"] == [0] and "lost its context" in b4["failed"]
    good = _fake_ffmpeg(tmp_path, ok=True)
    monkeypatch.setattr(studio_movie, "encoder", lambda refresh=False: dict(good))
    r = c.post("/api/project/studio/movie/encode", json={"id": b["id"], "name": "clip", "fps": 12, "format": "mp4"})
    assert r.status_code == 200 and r.json()["frames"] == 2 and r.json()["path"] == "studio/movies/clip.mp4"


@node_only
def test_the_page_keeps_a_failed_movies_frames_and_reuses_them():
    """studiomovie.js on a stand-in page and server: the server's encode fails -> the command fails saying the frames
    are kept, and the frames are not cancelled; movie encode again sends the same key, renders no frame anew (the
    server holds them all) and says how many it reused; another size is another render (key); a stop discards; a
    render error keeps (and marks) the frames made, and the next encode renders only the rest."""
    got = node("""
      const cam = {rotation: [0, 0, 0, 1], center: [0, 0, 0], shift: [0, 0], distance: 50};
      const store = {}, calls = [];
      let shots = 0, fail = true, stopAt = 0, failShot = 0;
      const kept = [];
      globalThis.fetch = async (url, o) => {
        if (o && o.method === 'POST') { const m = /id=([^&]+)&i=(\\d+)/.exec(url); store[m[1]].add(+m[2]); return {ok: true, text: async () => ''}; }
        return {blob: async () => 'png'};
      };
      const ids = {};
      M.mount({views: () => ({}), camera: () => JSON.parse(JSON.stringify(cam)), setCamera: c => Object.assign(cam, c),
        turn: () => {}, move: () => {}, zoom: () => {}, run: async () => {}, restore: async () => {}, log: () => {},
        snapshotState: async () => ({spec: {objects: [1]}}), viewer: () => ({software: false, graphics: {}}),
        frameBegin: async () => null, frameShot: async () => { shots++; if (stopAt && shots === stopAt) M.state.abort.abort(); if (failShot && shots === failShot) throw new Error('the tracer lost its context'); return 'data:image/png;base64,'; }, url: u => u,
        api: async (path, body) => {
          calls.push([path.split('/').pop(), body]);
          if (path.endsWith('/encoder')) return {encoder: 'ffmpeg', writable: true};
          if (path.endsWith('/begin')) {
            const k = body.key || 'none'; if (!ids[k]) { ids[k] = 'f'.repeat(15) + Object.keys(ids).length; store[ids[k]] = new Set(); }
            return {id: ids[k], have: [...store[ids[k]]].sort((a, b) => a - b)};
          }
          if (path.endsWith('/encode')) {
            if (fail) throw new Error(`ffmpeg failed: stand-in; the ${store[body.id].size} rendered frames are kept on the server, and encoding the same movie again uses them instead of rendering them anew`);
            return {path: 'studio/movies/' + body.name + '.mp4', bytes: 10, encoder: 'stand-in', codec: 'H.264'};
          }
          if (path.endsWith('/cancel')) { if (body.keep) kept.push(body.keep); else delete store[body.id]; return {ok: true}; }
          return {};
        }});
      M.load(['turn y 2 4', 'wait 4'], {spec: {objects: [1]}});
      const out = {};
      try { out.first = await M.encode({name: 'm', width: 32, height: 32}); } catch (e) { out.firstErr = e.message; }
      out.shots1 = shots; out.cancels1 = calls.filter(c => c[0] === 'cancel').length;
      fail = false;
      out.second = await M.encode({name: 'm', width: 32, height: 32, quality: 'low'});
      out.shots2 = shots; out.reused = M.state.last.reused;
      const keys = calls.filter(c => c[0] === 'begin').map(c => c[1].key);
      out.sameKey = keys[0] === keys[1] && /^[0-9a-f]{16}$/.test(keys[0]);
      out.third = await M.encode({name: 'm', width: 48, height: 32});
      out.shots3 = shots;
      out.newKey = calls.filter(c => c[0] === 'begin').map(c => c[1].key)[2] !== keys[0];
      stopAt = shots + 2;
      out.stopped = await M.encode({name: 'm', width: 64, height: 32});
      out.cancels2 = calls.filter(c => c[0] === 'cancel').length;
      failShot = shots + 3;                                       // (a render error at the third frame)
      try { await M.encode({name: 'm', width: 80, height: 32}); } catch (e) { out.renderErr = e.message; }
      out.kept = kept.slice();
      failShot = 0; const s0 = shots;
      out.resumed = await M.encode({name: 'm', width: 80, height: 32});
      out.shots5 = shots - s0;
      return out;""")
    assert "first" not in got and "kept on the server" in got["firstErr"], got
    assert got["shots1"] == 4 and got["cancels1"] == 0
    assert got["shots2"] == 4 and got["reused"] == 4 and "4 frames reused" in got["second"] and got["sameKey"], got
    assert got["shots3"] == 8 and got["newKey"]
    assert got["stopped"] == "movie rendering stopped" and got["cancels2"] == 1
    assert "lost its context" in got["renderErr"] and "kept on the server" in got["renderErr"], got
    assert len(got["kept"]) == 1 and "lost its context" in got["kept"][0]
    assert got["shots5"] == 2 and "2 frames reused" in got["resumed"], got                # (2 kept, 2 rendered now)


def test_spec_views_and_movie():
    base = {"version": viewspec.SPEC_VERSION, "objects": [{"model": {"path": "a.pdb"}}]}
    cam = {"rotation": [0, 0, 0, 1.2], "center": [1, 2, 3], "shift": [0, 1], "distance": 40}
    s = viewspec.normalize(dict(base, views={"top": cam}, movie={"script": ["turn y 2 180", " ", "wait 180"], "fps": 24,
                                                                  "width": 640, "height": 360, "trace": True, "start": dict(base)}))
    assert s["views"]["top"]["rotation"] == [0, 0, 0, 1.0]                     # (normalised to a unit quaternion)
    assert s["movie"]["script"] == ["turn y 2 180", "wait 180"] and s["movie"]["start"]["objects"][0]["source"]["path"] == "a.pdb"
    assert s["movie"]["start"]["movie"] is None and viewspec.normalize(s) == s
    for bad in ({"views": {"9x": cam}}, {"views": {"a": dict(cam, distance=-1)}}, {"movie": {"script": "turn y"}},
                {"movie": {"script": [], "fps": 0}}, {"movie": {"script": [], "quality": "ultra"}}, {"movie": {"script": [], "start": {"maps": []}}}):
        with pytest.raises(ValueError):
            viewspec.normalize(dict(base, **bad))


# ---------------------------------------------------------------- the page
from test_studio import _chromium                                          # noqa: E402


def _moved_bpti(path):
    """frag_bpti.pdb with psi of residue 25 turned 50 degrees (the rest of the chain swings): a second conformation."""
    from test_studio_morph import read_pdb, rotate
    A = read_pdb(os.path.join(DATA, "frag_bpti.pdb"))
    g = lambda num, nm: next(x["xyz"] for x in A if x["num"] == num and x["name"] == nm)
    B = rotate(A, lambda x: x["num"] > 25 or (x["num"] == 25 and x["name"] == "O"), g(25, "CA"), g(25, "C"), 50)
    with open(path, "w", encoding="utf-8") as fh:
        for i, x in enumerate(B, 1):
            fh.write("ATOM  %5d %-4s %3s %1s%4d    %8.3f%8.3f%8.3f  1.00 20.00          %2s\n"
                     % (i, x["name"] if len(x["name"]) == 4 else " " + x["name"], x["rn"], x["ch"], x["num"], *x["xyz"], x["el"]))
        fh.write("END\n")


def _server(tmp_path, view_only=False):
    import socket
    import threading
    import time
    import uvicorn
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"), exist_ok=True)
    shutil.copy(os.path.join(DATA, "frag_bpti.pdb"), os.path.join(prj.root, "models", "bpti.pdb"))
    _moved_bpti(os.path.join(prj.root, "models", "bpti_b.pdb"))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=view_only)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    return prj, srv, sock.getsockname()[1]


SOFT = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_record_and_encode_a_movie_in_the_page(tmp_path):
    """In the Studio page (SwiftShader): two conformations of BPTI, morph scrubbed (align false: atoms moved, the end
    the second model exactly, morph off puts them back; its panel's slider shown), a view saved; then movie record, timed commands (turn, morph, view transition), wait, movie
    encode at 96 x 64: an MP4 of every frame in studio/movies (this machine has ffmpeg), else the browser's WebM."""
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    prj, srv, port = _server(tmp_path)
    url = f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}"
    scene = {"version": viewspec.SPEC_VERSION, "render_mode": "crisp", "objects": [{"model": {"path": "models/bpti.pdb"}, "style": "cartoon"},
                                                                                   {"model": {"path": "models/bpti_b.pdb"}, "style": "cartoon"}]}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=SOFT)
            pg = b.new_page(viewport={"width": 1200, "height": 800})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.set_default_timeout(300000)
            pg.goto(url)
            pg.wait_for_function("() => window.celerisStudio && window.celerisStudio.movie", timeout=60000)
            pg.evaluate("async s => { await window.celerisStudio.apply(s); }", scene)
            pg.wait_for_function("() => window.celerisStudio.drawn > 0 && !window.celerisStudio.busy", timeout=180000)
            got = pg.evaluate("""async () => {
              const st = window.celerisStudio, T = st.scene.trace, x0 = Array.from(T.xyz), run = async l => { try { return await st.command(l); } catch (e) { return 'ERR ' + e.message; } };
              const R = T.residues, a26 = T.name.findIndex((n, i) => n === 'CA' && +R.num[T.res[i]] === 40 && R.obj[T.res[i]] === 0);
              const b26 = T.name.findIndex((n, i) => n === 'CA' && +R.num[T.res[i]] === 40 && R.obj[T.res[i]] === 1);
              const out = {setup: await run('morph #1 #2 frames 0 align false')};     // (as drawn: no superposition)
              out.mid = await run('morph position 0.5');
              const mid = [0, 1, 2].map(c => T.xyz[3 * a26 + c]);
              await run('morph position 1');
              out.panel = !!document.querySelector('#mvmorph');
              const end = [0, 1, 2].map(c => T.xyz[3 * a26 + c]);
              out.off = await run('morph off');
              out.back = T.xyz.every((v, i) => Math.abs(v - x0[i]) < 1e-3);
              out.moved = Math.hypot(...mid.map((v, c) => v - x0[3 * a26 + c]));
              out.endGap = Math.hypot(...end.map((v, c) => v - x0[3 * b26 + c]));     // (align false: the end is the second model as drawn)
              for (const l of ['view name start', 'movie record', 'turn y 5 4', 'morph #1 #2 frames 4', 'wait 4', 'view start frames 2', 'wait 2', 'movie stop'])
                out[l] = await run(l);
              out.frames = st.movie.state.frames;
              out.script = st.movie.state.script;
              out.enc = await run('movie encode clip.mp4 width 96 height 64 framerate 10');
              out.last = st.movie.state.last;
              return out;
            }""")
            b.close()
        assert got["setup"].startswith("morph #1 → #2 (corkscrew, 58 residues matched"), got["setup"]
        assert got["moved"] > 0.5 and got["endGap"] < 1e-3 and got["back"] and got["panel"]
        assert got["script"] == ["turn y 5 4", "morph #1 #2 frames 4", "wait 4", "view start frames 2", "wait 2"]
        assert got["frames"] == 6, got
        last = got["last"]
        assert last and last["frames"] == 6 and last["width"] == 96 and last["height"] == 64, got["enc"]
        if HAVE_FFMPEG:
            f = os.path.join(prj.root, "studio", "movies", "clip.mp4")
            assert os.path.isfile(f) and "encoded on the server" in last["how"]
            assert _count(f) == 6
        else:
            assert "WebM" in last["how"]
        assert not errs, errs
    finally:
        srv.should_exit = True


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_render_movie_frames(tmp_path):
    """cel.render.movie on a view-only server (SwiftShader): a scene and a script -> every frame at the size asked
    (kept in frames_dir), encoded when ffmpeg is here; two renders of a frame are the same picture (nothing random)."""
    from celeris import render
    prj, srv, port = _server(tmp_path)
    srv.should_exit = True
    scene = {"version": viewspec.SPEC_VERSION, "render_mode": "crisp", "objects": [{"model": {"path": "models/bpti.pdb"}, "style": "cartoon"}]}
    info = {}
    fd = str(tmp_path / "frames")
    try:
        out = render.movie(prj.root, scene, script="view\nturn y 10 3\nwait 3", out=str(tmp_path / "m.mp4"), width=80, height=60,
                           fps=10, frames_dir=fd, browser="software", info=info)
    except RuntimeError as e:
        assert not HAVE_FFMPEG and "no ffmpeg" in str(e)
        out = None
    from PIL import Image
    fs = sorted(os.listdir(fd))
    assert fs == [f"frame_{i:05d}.png" for i in range(3)] and Image.open(os.path.join(fd, fs[0])).size == (80, 60)
    if HAVE_FFMPEG:
        assert os.path.isfile(out) and info["frames"] == 3 and info["renderer"] == "software" and _count(out) == 3
    render.close()


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_movie_frames_of_a_scene_exported_on_transparent_are_opaque(tmp_path):
    """A scene whose export background is transparent (a figure's setting): a video keeps no alpha (H.264 / VP9
    yuv420p), so its frames are drawn on the background as shown - before, they were transparent PNGs and every movie
    of such a scene came out on black."""
    from PIL import Image
    from celeris import render
    prj, srv, port = _server(tmp_path)
    srv.should_exit = True
    scene = {"version": viewspec.SPEC_VERSION, "render_mode": "crisp", "export": {"background": "transparent"},
             "objects": [{"model": {"path": "models/bpti.pdb"}, "style": "cartoon"}]}
    fd = str(tmp_path / "frames")
    try:
        render.movie(prj.root, scene, script="view\nturn y 10 2\nwait 2", out=str(tmp_path / "m.mp4"), width=80, height=60,
                     fps=10, frames_dir=fd, browser="software")
    except RuntimeError as e:
        assert not HAVE_FFMPEG and "no ffmpeg" in str(e)
    fs = sorted(os.listdir(fd))
    assert fs
    for f in fs:
        a = np.asarray(Image.open(os.path.join(fd, f)).convert("RGBA"))
        assert a[..., 3].min() == 255, f"{f}: {float((a[..., 3] < 255).mean()):.0%} of its pixels see-through"
    render.close()
