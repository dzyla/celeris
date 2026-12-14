# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio view's mouse moves as commands: one gesture - a drag that turns or shifts, a wheel
burst, a pinch, a click that centres - logs ONE command (web/studiocmd.js viewLine: turn / move / zoom / view center /
view camera) that, typed from the camera the gesture started at, gives the camera it ended at (within 1e-4); commands
log only themselves. Node part: viewLine's forms and their replay on the pure camera; browser part (SwiftShader):
real gestures on the page."""
import json
import os
import subprocess

import pytest

from test_studiocmd import NODE, WEB

pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def node(body, data=None):
    src = ("const C = require(process.argv[1]);\n"
           f"const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n(async () => {{ const out = await (async () => {{ {body} }})(); "
           "process.stdout.write(JSON.stringify(out)); })();")
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js")], input=json.dumps(data or {}),
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# a stand-in camera driven by the commands as the page's ctx drives the viewer (studio.js moveView / zoomView /
# centreView / setView / turn), in the units viewLine reads (Å; the rotation the viewer's quaternion)
REPLAY = """
const qa = (ax, r) => { const s = Math.sin(r / 2); return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(r / 2)]; };
const qm = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
const AX = {x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1]};
function ctxOf(cam) {
  return {turn: (a, d) => { cam.rotation = qm(cam.rotation, qa(AX[a], d * Math.PI / 180)); },
    moveView: (x, y) => { cam.shift = [cam.shift[0] + x, cam.shift[1] + y]; }, zoomView: f => { cam.distance /= f; },
    centreView: c => { cam.center = c.slice(); cam.shift = [0, 0]; },
    setView: c => { if (c.rotation) cam.rotation = c.rotation; if (c.center) cam.center = c.center; if (c.shift) cam.shift = c.shift; if (c.distance != null) cam.distance = c.distance; },
    objects: () => [], spec: () => ({})};
}
// (the quaternion's largest difference, up to its sign; Å of the centre and shift; the distance's relative difference)
const gap = (a, b) => [Math.min(...[1, -1].map(s => Math.max(...a.rotation.map((v, i) => Math.abs(v - s * b.rotation[i]))))),
  Math.max(...a.center.map((v, i) => Math.abs(v - b.center[i])), ...a.shift.map((v, i) => Math.abs(v - b.shift[i]))), Math.abs(a.distance / b.distance - 1)];
let seed = 7; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
const unitq = () => { const q = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5, rnd() - 0.5], l = Math.hypot(...q); return q.map(x => x / l); };
const cam = () => ({rotation: unitq(), center: [rnd() * 80 - 40, rnd() * 80 - 40, rnd() * 80 - 40], shift: [rnd() * 20 - 10, rnd() * 20 - 10], distance: 50 + rnd() * 300});
"""


def test_view_lines_replay_to_the_end_camera():
    got = node(REPLAY + """
      const out = [], worst = {};
      const check = (kind, a, b) => {
        const line = C.viewLine(a, b), c = JSON.parse(JSON.stringify(a));
        return C.run(line, ctxOf(c)).then(() => { const g = gap(c, b); worst[kind] = (worst[kind] || [0, 0, 0]).map((v, i) => Math.max(v, g[i])); out.push([kind, line, g]); });
      };
      for (let n = 0; n < 60; n++) {
        const a = cam(), r = (ax, d) => Object.assign({}, a, {rotation: qm(a.rotation, qa(AX[ax], d))});
        await check('y alone', a, r('y', (rnd() - 0.5) * 6));
        await check('x alone', a, r('x', (rnd() - 0.5) * 3));
        let q = a.rotation;                                   // (a drag: many small turns about x and y)
        for (let k = 0; k < 40; k++) q = qm(q, qm(qa(AX.y, (rnd() - 0.3) * 0.05), qa(AX.x, (rnd() - 0.4) * 0.05)));
        await check('drag', a, Object.assign({}, a, {rotation: q}));
        await check('roll', a, Object.assign({}, a, {rotation: qm(a.rotation, qa(AX.z, 0.7))}));
        await check('shift', a, Object.assign({}, a, {shift: [a.shift[0] + rnd() * 9, a.shift[1] - rnd() * 9]}));
        await check('zoom', a, Object.assign({}, a, {distance: a.distance * Math.exp((rnd() - 0.5) * 2)}));
        await check('centre', a, Object.assign({}, a, {center: [rnd() * 30, rnd() * 30, rnd() * 30], shift: [0, 0]}));
        await check('mixed', a, cam());
      }
      // the readable forms
      const a = {rotation: [0, 0, 0, 1], center: [1, 2, 3], shift: [0, 0], distance: 100};
      const forms = {
        y: C.viewLine(a, Object.assign({}, a, {rotation: qa(AX.y, -30.2 * Math.PI / 180)})),
        xy: C.viewLine(a, Object.assign({}, a, {rotation: qm(qa(AX.x, 0.2), qa(AX.y, 0.3))})),
        move: C.viewLine(a, Object.assign({}, a, {shift: [4.25, 0]})), zoom: C.viewLine(a, Object.assign({}, a, {distance: 80})),
        centre: C.viewLine(Object.assign({}, a, {shift: [3, 1]}), Object.assign({}, a, {center: [10.5, -2, 0.125]})),
        none: C.viewLine(a, JSON.parse(JSON.stringify(a))), tiny: C.viewLine(a, Object.assign({}, a, {distance: 100.000001}))};
      return {worst, forms, kinds: [...new Set(out.map(x => x[0] + ': ' + x[1].split(' ').slice(0, 2).join(' ')))].slice(0, 40)};""")
    w = got["worst"]
    # the printed precision (0.001 deg, 1e-4 Å, 7 digits): the quaternion within 2e-5, Å within 5e-5 (the viewer's box
    # units: x ~0.01 per Å), the distance within 1e-6 of itself - all well inside 1e-4 of the camera
    assert all(q < 2e-5 and a <= 5.01e-5 and d < 1e-6 for q, a, d in w.values()), w
    f = got["forms"]
    assert f["y"] == "turn y -30.2" and f["move"] == "move x 4.25" and f["zoom"] == "zoom 1.25"
    assert f["xy"].startswith("turn x 11.459") and " y 17.189" in f["xy"] and " z " not in f["xy"]
    assert f["centre"] == "view center 10.5,-2,0.125" and f["none"] == "" and f["tiny"] == ""
    kinds = {k.split(":")[0]: k.split(": ")[1] for k in got["kinds"]}
    assert kinds["y alone"].startswith("turn y") and kinds["x alone"].startswith("turn x") and kinds["roll"].startswith("turn z")
    assert kinds["shift"].startswith("move") and kinds["zoom"].startswith("zoom") and kinds["centre"].startswith("view center")
    assert kinds["mixed"].startswith("view camera")


def test_view_commands_parse_and_refuse():
    got = node(REPLAY + """
      const out = [];
      for (const line of D.lines) {
        const c = {rotation: [0, 0, 0, 1], center: [0, 0, 0], shift: [0, 0], distance: 100};
        try { await C.run(line, ctxOf(c)); out.push(['ok', c]); } catch (e) { out.push(['err', e.message]); }
      }
      return out;""", dict(lines=["turn x 90 y 90", "turn y", "move x 2 y -3", "move y 1", "zoom 2", "view center 1,2,3",
                                  "view camera rotation 0,0,0,1 distance 50 shift 1,2", "turn x 10 y", "move", "move z 3",
                                  "zoom", "zoom out", "view center 1,2", "view camera", "view camera rotation 1,2"]))
    ok = [x[1] for x in got[:7]]
    assert all(x[0] == "ok" for x in got[:7]), got[:7]
    h = 0.5 ** 0.5
    assert max(abs(a - b) for a, b in zip(ok[0]["rotation"], [0.5, 0.5, 0.5, 0.5])) < 1e-12    # (x then y: q x qx x qy)
    assert max(abs(a - b) for a, b in zip(ok[1]["rotation"], [0, h, 0, h])) < 1e-12
    assert ok[2]["shift"] == [2, -3] and ok[3]["shift"] == [0, 1] and ok[4]["distance"] == 50
    assert ok[5]["center"] == [1, 2, 3] and ok[5]["shift"] == [0, 0]
    assert ok[6]["distance"] == 50 and ok[6]["shift"] == [1, 2]
    assert all(x[0] == "err" for x in got[7:]), got[7:]


# ---------------------------------------------------------------- the page
from test_studio import _chromium                                         # noqa: E402

CAM = "() => window.celerisStudio.scene.camera()"
LOG = "() => [...document.querySelectorAll('#cmdlog .in')].map(d => d.textContent.replace(/^› /, ''))"
IDLE = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
# the camera put back as it was (box units: the viewer's own setters, no command)
PUT = """(c) => { const v = window.celerisStudio.scene.viewer; v.orientation = c.quat; v.setCenter(c.center); v.setPan(c.pan[0], c.pan[1]); v.setDist(c.dist); }"""


def _gap(a, b):
    dq = min(max(abs(x - s * y) for x, y in zip(a["quat"], b["quat"])) for s in (1, -1))
    return max([dq, abs(a["dist"] - b["dist"])] + [abs(x - y) for x, y in zip(a["pan"], b["pan"])]
               + [abs(x - y) for x, y in zip(a["center"], b["center"])])


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_mouse_gestures_log_one_replayable_command(tmp_path):
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import viewspec, webapp
    from test_studio_panelcmd import _server
    prj, app, srv, th, port = _server(tmp_path)
    url = f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}"
    base = {"version": viewspec.SPEC_VERSION, "render_mode": "crisp", "objects": [{"model": {"path": "models/bpti.pdb"}, "style": "cartoon"}]}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 800})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(url)
            pg.wait_for_function("() => window.celerisStudio", timeout=60000)
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }", base)
            pg.wait_for_function(IDLE, timeout=180000)
            box = pg.evaluate("() => { const r = window.celerisStudio.scene.viewer.gl.canvas.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }")
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2

            def drag(dx, dy, button="left", shift=False, steps=12):
                if shift:
                    pg.keyboard.down("Shift")
                pg.mouse.move(cx, cy)
                pg.mouse.down(button=button)
                for k in range(1, steps + 1):
                    pg.mouse.move(cx + dx * k / steps, cy + dy * k / steps)
                pg.mouse.up(button=button)
                if shift:
                    pg.keyboard.up("Shift")

            def wheel():
                pg.mouse.move(cx, cy)
                for _ in range(5):
                    pg.mouse.wheel(0, -120)
                    pg.wait_for_timeout(40)

            def pinch():
                pg.evaluate("""() => { const c = window.celerisStudio.scene.viewer.gl.canvas, r = c.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
                  const ev = (t, id, dx) => c.dispatchEvent(new PointerEvent(t, {pointerId: id, pointerType: 'touch', clientX: x + dx, clientY: y, bubbles: true, isPrimary: id === 11}));
                  ev('pointerdown', 11, -40); ev('pointerdown', 12, 40);
                  for (let k = 1; k <= 8; k++) ev('pointermove', 12, 40 + 10 * k);
                  ev('pointerup', 12, 120); ev('pointerup', 11, -40); }""")

            gestures = [("turn along y", lambda: drag(160, 0), r"^turn y -?[\d.]+$"),
                        ("turn diagonal", lambda: drag(120, 90), r"^turn x -?[\d.]+ y -?[\d.]+( z -?[\d.]+)?$"),
                        ("shift drag", lambda: drag(80, -50, shift=True), r"^move x -?[\d.]+ y -?[\d.]+$"),
                        ("right drag", lambda: drag(-60, 0, button="right"), r"^move x -?[\d.]+$"),
                        ("wheel burst", wheel, r"^zoom [\d.]+$"),
                        ("pinch", pinch, r"^zoom 2$"),                  # (fingers 80 -> 160 px apart: twice as large)
                        ("middle click", lambda: pg.mouse.click(cx, cy, button="middle"), r"^view (center|camera) ")]
            import re
            report = []
            for what, act, form in gestures:
                cam0, n0 = pg.evaluate(CAM), len(pg.evaluate(LOG))
                act()
                pg.wait_for_timeout(700)
                cam1, lines = pg.evaluate(CAM), pg.evaluate(LOG)[n0:]
                if what == "middle click" and _gap(cam0, cam1) < 1e-9:
                    assert lines == [], lines                    # (no residue under the pointer: nothing moved, nothing logged)
                    continue
                assert len(lines) == 1, (what, lines)
                assert re.match(form, lines[0]), (what, lines[0])
                pg.evaluate(PUT, cam0)
                r = pg.evaluate("async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }", lines[0])
                assert not str(r).startswith("ERROR"), (what, lines[0], r)
                again = pg.evaluate(CAM)
                assert _gap(again, cam1) < 1e-4, (what, lines[0], cam1, again)
                report.append((what, lines[0], _gap(again, cam1)))
            # a command while a drag is held: the drag's part before it, the command, the rest as a gesture of its own
            n0 = len(pg.evaluate(LOG))
            pg.mouse.move(cx, cy)
            pg.mouse.down()
            pg.mouse.move(cx + 60, cy, steps=4)
            pg.evaluate("async () => { await window.celerisStudio.command('zoom 1.1'); }")
            pg.mouse.move(cx + 120, cy, steps=4)
            pg.mouse.up()
            pg.wait_for_timeout(700)
            got = pg.evaluate(LOG)[n0:]
            assert len(got) == 3 and got[0].startswith("turn y ") and got[1] == "zoom 1.1" and got[2].startswith("turn y "), got
            # a click that moves nothing, a command's own turn: no view line
            n0 = len(pg.evaluate(LOG))
            pg.mouse.click(cx + 200, cy + 150)
            pg.wait_for_timeout(500)
            pg.evaluate("async () => { await window.celerisStudio.command('turn y 30'); }")
            pg.wait_for_timeout(500)
            assert pg.evaluate(LOG)[n0:] == ["turn y 30"]
            print("\n".join(f"{w}: {l} ({g:.1e})" for w, l, g in report))
            assert len(report) >= 6
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
