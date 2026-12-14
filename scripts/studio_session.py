# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A user's session in the Studio, measured (docs/studio.md).

Starts `celeris studio` (the Studio's own project in a fresh CELERIS_CONFIG_DIR, or --config to reuse one: the fetched
entries are then on disk), drives the page in headless Chromium with real mouse, wheel and keyboard events the way a
user would, and records for each task: the clicks and keystrokes it took, the wall time to the visible result (the
last request, scene rebuild or long task after the action), requestAnimationFrame intervals while the view is dragged,
long tasks (PerformanceObserver 'longtask'), slow input events ('event' entries over 16 ms), layout shifts, WebGL draw
calls, page errors and console errors, and a screenshot. Then the same tasks again from the command line.

    python scripts/studio_session.py --out OUT [--config DIR] [--gpu] [--label before] [--port 8791]

Writes OUT/<label>.json and OUT/<label>_<task>.png. Needs network access to RCSB and the EMDB (6CVM, EMD-7770) unless
--config names a folder where a session fetched them before.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

INIT = r"""
(() => {
  const P = window.__perf = {long: [], ls: [], ev: [], errs: [], draws: 0, inflight: 0, last: 0, req: 0, rec: null, drawsRec: 0};
  const obs = (type, fn, o = {}) => { try { new PerformanceObserver(l => l.getEntries().forEach(fn)).observe(Object.assign({type, buffered: true}, o)); } catch (e) { /* not supported */ } };
  obs('longtask', e => { P.long.push([e.startTime, e.duration]); P.last = Math.max(P.last, e.startTime + e.duration); });
  obs('layout-shift', e => { if (!e.hadRecentInput) P.ls.push([e.startTime, e.value]); });
  obs('event', e => P.ev.push([e.name, e.startTime, e.duration, e.processingStart - e.startTime, e.processingEnd - e.processingStart]), {durationThreshold: 16});
  const f0 = window.fetch;
  window.fetch = function (...a) { P.inflight++; P.req++; P.last = performance.now(); return f0.apply(this, a).then(r => r, e => { throw e; }).finally(() => { P.inflight--; P.last = performance.now(); }); };
  const xs = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send = function (...a) { P.inflight++; P.req++; P.last = performance.now(); this.addEventListener('loadend', () => { P.inflight--; P.last = performance.now(); }); return xs.apply(this, a); };
  for (const C of [window.WebGL2RenderingContext, window.WebGLRenderingContext]) {
    if (!C) continue;
    for (const m of ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced']) {
      const f = C.prototype[m]; if (!f) continue;
      C.prototype[m] = function (...a) { P.draws++; return f.apply(this, a); };
    }
  }
  const tick = () => { const s = window.celerisStudio; if ((s && s.busy) || P.inflight > 0) P.last = performance.now(); requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
  window.__frames = on => {
    if (on) { P.rec = []; P.drawsRec = P.draws; let t = performance.now(); const f = now => { if (!P.rec) return; P.rec.push(now - t); t = now; requestAnimationFrame(f); }; requestAnimationFrame(f); return null; }
    const r = P.rec || []; P.rec = null; return {dt: r, draws: P.draws - P.drawsRec};
  };
  window.addEventListener('error', e => P.errs.push(String(e.message)));
})();
"""


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def stats(dt):
    if not dt:
        return {}
    d = sorted(dt[1:] or dt)
    q = lambda f: d[min(len(d) - 1, int(f * len(d)))]
    return {"n": len(dt), "median_ms": round(q(0.5), 1), "p95_ms": round(q(0.95), 1), "max_ms": round(d[-1], 1),
            "fps": round(1000 * len(dt) / max(sum(dt), 1), 1)}


class Session:
    def __init__(self, pg, out, label):
        self.pg, self.out, self.label = pg, Path(out), label
        self.rows = []
        self.console = []
        pg.on("console", lambda m: self.console.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: self.console.append("pageerror: " + str(e)))
        self.clicks = self.keys = 0

    # user actions, counted
    def click(self, sel, **kw):
        self.clicks += 1
        self.pg.click(sel, **kw)

    def select(self, sel, value):
        self.clicks += 2                                  # open the menu, choose
        self.pg.select_option(sel, value)

    def type(self, sel, text, enter=False):
        self.clicks += 1
        self.pg.click(sel)
        self.pg.keyboard.press("Control+a")
        self.pg.keyboard.type(text, delay=15)
        self.keys += len(text) + 2
        if enter:
            self.pg.keyboard.press("Enter")

    def key(self, k):
        self.keys += 1
        self.pg.keyboard.press(k)

    def command(self, line):
        self.type("#cmd", line, enter=True)

    def idle(self, cond=None, quiet_ms=500, timeout=180):
        """Wait until the page is quiet (no request, scene rebuild or long task for quiet_ms) and cond holds."""
        t = time.time()
        self.pg.wait_for_timeout(150)
        while time.time() - t < timeout:
            ok = self.pg.evaluate("""([q, c]) => { const s = window.celerisStudio, P = window.__perf;
                const quiet = performance.now() - P.last > q && !(s && s.busy) && P.inflight === 0;
                let cc = true; if (c) { try { cc = !!(new Function('return (' + c + ')'))(); } catch (e) { cc = false; } }
                return quiet && cc; }""", [quiet_ms, cond])
            if ok:
                return True
            self.pg.wait_for_timeout(100)
        return False

    def task(self, name, fn, cond=None, quiet_ms=500, shot=True, timeout=180):
        pg = self.pg
        mark = pg.evaluate("() => { const P = window.__perf; P.mark = performance.now(); P.last = 0; P.reqMark = P.req; P.drawMark = P.draws; P.lN = P.long.length; P.eN = P.ev.length; P.sN = P.ls.length; P.errN = P.errs.length; return P.mark; }")
        c0, k0, n0 = self.clicks, self.keys, len(self.console)
        extra = fn() or {}
        ok = self.idle(cond, quiet_ms, timeout)
        m = pg.evaluate("""() => { const P = window.__perf, L = P.long.slice(P.lN), E = P.ev.slice(P.eN), S = P.ls.slice(P.sN);
            return {wall_ms: Math.max(0, P.last - P.mark), requests: P.req - P.reqMark, draws: P.draws - P.drawMark,
              long_n: L.length, long_sum_ms: Math.round(L.reduce((a, x) => a + x[1], 0)), long_max_ms: Math.round(L.reduce((a, x) => Math.max(a, x[1]), 0)),
              slow_events: E.length, event_max_ms: Math.round(E.reduce((a, x) => Math.max(a, x[2]), 0)),
              event_worst: E.sort((a, b) => b[2] - a[2]).slice(0, 3).map(x => `${x[0]} ${Math.round(x[2])} ms (handler ${Math.round(x[4])})`),
              layout_shift: +S.reduce((a, x) => a + x[1], 0).toFixed(4), errors: P.errs.slice(P.errN),
              focus: (document.activeElement && document.activeElement !== document.body) ? (document.activeElement.id || document.activeElement.tagName) : 'body'}; }""")
        m.update({"task": name, "ok": ok, "clicks": self.clicks - c0, "keys": self.keys - k0,
                  "console_errors": self.console[n0:]})
        m.update(extra)
        if shot:
            p = self.out / f"{self.label}_{name}.png"
            pg.screenshot(path=str(p))
            m["shot"] = p.name
        self.rows.append(m)
        print(json.dumps(m), flush=True)
        return m

    # gestures on the view, with the frames recorded
    def view_box(self):
        return self.pg.locator("#vp canvas").first.bounding_box()

    def drag(self, dx, dy, ms=3000, button="left", mod=None):
        b = self.view_box()
        x0, y0 = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
        pg = self.pg
        pg.evaluate("() => window.__frames(true)")
        if mod:
            pg.keyboard.down(mod)
        pg.mouse.move(x0, y0)
        pg.mouse.down(button=button)
        n = max(2, ms // 16)
        t0 = time.time()
        for i in range(1, n + 1):
            pg.mouse.move(x0 + dx * i / n, y0 + dy * i / n)
            lag = t0 + i * 0.016 - time.time()
            if lag > 0:
                time.sleep(lag)
        pg.mouse.up(button=button)
        if mod:
            pg.keyboard.up(mod)
        r = pg.evaluate("() => window.__frames(false)")
        self.clicks += 1
        return {"frames": stats(r["dt"]), "draw_calls": r["draws"], "gesture_s": round(time.time() - t0, 2)}

    def wheel(self, notches=20, ms=1500):
        b = self.view_box()
        pg = self.pg
        pg.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
        pg.evaluate("() => window.__frames(true)")
        t0 = time.time()
        for i in range(notches):
            pg.mouse.wheel(0, -100 if i < notches // 2 else 100)
            time.sleep(ms / 1000 / notches)
        r = pg.evaluate("() => window.__frames(false)")
        self.clicks += 1
        return {"frames": stats(r["dt"]), "draw_calls": r["draws"], "gesture_s": round(time.time() - t0, 2)}

    def rest(self, s=3.0):
        """Draw calls and frames while nothing happens (after the picture has refined)."""
        self.pg.evaluate("() => window.__frames(true)")
        self.pg.wait_for_timeout(int(s * 1000))
        r = self.pg.evaluate("() => window.__frames(false)")
        return {"idle_draw_calls_per_s": round(r["draws"] / s, 1), "idle_frames": stats(r["dt"])}


def gui_session(S, view_w):
    pg = S.pg
    st = "window.celerisStudio"
    # a. fetch the entry with its map
    def a():
        S.type("#fid", "6CVM")
        S.click("#fmap")
        S.click("#fetch")
    S.task("a_fetch", a, cond=f"{st}.spec().objects.length >= 2 && {st}.scene.viewer && {st}.drawn > 0", quiet_ms=1500, timeout=900)
    S.rows[-1].update(S.rest(5))
    # b. rotate, zoom, pan
    S.task("b_rotate", lambda: S.drag(300, 60, 3000), quiet_ms=400)
    S.task("b_zoom", lambda: S.wheel(20, 1500), quiet_ms=400)
    S.task("b_pan", lambda: S.drag(-120, 40, 1500, mod="Shift"), quiet_ms=400)
    # c. colour by chain (from secondary structure), cartoon -> surface -> cartoon
    S.task("c_select_model", lambda: S.click('#objs li[data-i="0"] .nm'), shot=False)
    S.task("c_colour_ss", lambda: S.select("#ocby", "ss"), shot=False)
    S.task("c_colour_chain", lambda: S.select("#ocby", "chain"))
    S.task("c_surface", lambda: S.select("#ostyle", "surface"), cond=f"{st}.spec().objects[0].style === 'surface'", quiet_ms=1000, timeout=300)
    S.task("c_cartoon", lambda: S.select("#ostyle", "cartoon"), cond=f"{st}.spec().objects[0].style === 'cartoon'", quiet_ms=1000)
    # d. the map: its level by the slider, mesh, zone around chain A
    S.task("d_select_map", lambda: S.click('#objs li[data-i="1"] .nm'), shot=False)

    def slider():
        b = pg.locator("#mlr").bounding_box()
        v = float(pg.eval_on_selector("#mlr", "e => e.value")) / 1000
        x = b["x"] + 8 + v * (b["width"] - 16)
        y = b["y"] + b["height"] / 2
        pg.evaluate("() => window.__frames(true)")
        pg.mouse.move(x, y)
        pg.mouse.down()
        t0 = time.time()
        for i in range(1, 61):
            pg.mouse.move(x + 40 * i / 60, y)
            time.sleep(max(0, t0 + i * 0.02 - time.time()))
        pg.mouse.up()
        r = pg.evaluate("() => window.__frames(false)")
        S.clicks += 1
        return {"frames": stats(r["dt"]), "draw_calls": r["draws"]}
    S.task("d_level_slider", slider, quiet_ms=800)
    S.task("d_mesh", lambda: S.select("#osurf", "mesh"), quiet_ms=800)
    S.task("d_level_mesh", slider, quiet_ms=800)               # (the threshold dragged with the map as a mesh)

    def zone():
        S.type("#oz", "A")
        S.click("#ozset")
    S.task("d_zone_A", zone, cond=f"!!{st}.spec().objects[1].zone", quiet_ms=1000)
    # e. a ligand clicked in the view, then its site
    S.task("e_tab", lambda: S.click('.tabs button[data-t="sel"]'), shot=False)
    lig = pg.evaluate("""() => { const sc = window.celerisStudio.scene, T = sc.trace, R = T.residues, xy = sc.residueScreens();
        const prot = new Set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL HOH MG NA'.split(' '));
        const vp = document.querySelector('#vp').getBoundingClientRect();
        let first = null;
        for (let r = 0; r < R.key.length; r++) { const n = String(R.name[r]); if (prot.has(n)) continue;
          const x = xy[2 * r], y = xy[2 * r + 1]; if (!isFinite(x) || x < 30 || y < 60 || x > vp.width - 30 || y > vp.height - 60) continue;
          const hit = {r, name: n, chain: R.chain0[r], num: R.num[r], x: x + vp.left, y: y + vp.top};
          if (hit.chain !== 'A') return hit; first = first || hit; }
        return first; }""")
    if lig:
        def click_lig():
            S.clicks += 1
            pg.mouse.click(lig["x"], lig["y"])
        m = S.task("e_click_ligand", click_lig, shot=False)
        m["picked"] = pg.evaluate("() => window.celerisStudio.selection")
        m["wanted"] = f"{lig['chain']}:{lig['num']} {lig['name']}"
        m["site_list"] = pg.input_value("#lslig")              # (the ligand the site's button would draw)
    S.task("e_ligand_site", lambda: S.click("#lsgo"), quiet_ms=1000)
    # f. the interface between two chains, with labels
    # (the tab may find the interfaces itself: then its wait is the find's)
    S.task("f_tab", lambda: S.click('.tabs button[data-t="ifc"]'), cond="document.querySelector('#iflist tr.click') || !document.querySelector('#iffind').disabled",
           quiet_ms=800, timeout=300, shot=False)
    if not pg.evaluate("() => !!document.querySelector('#iflist tr.click')"):
        S.task("f_find", lambda: S.click("#iffind"), cond="document.querySelector('#iflist tr.click')", quiet_ms=800, timeout=300)
    S.task("f_choose", lambda: S.click("#iflist tr.click"), cond=f"!!{st}.spec().interface", quiet_ms=800)
    S.task("f_labels", lambda: S.click("#ifl-on"), quiet_ms=800)
    # g. a PNG at twice the view's size
    S.task("g_tab", lambda: S.click('.tabs button[data-t="exp"]'), shot=False)

    def export():
        if pg.evaluate("() => !!document.querySelector('#rsize option[value=\"view:2\"]')"):
            S.select("#rsize", "view:2")
            with pg.expect_download(timeout=300000) as d:
                S.click("#vsave")
            return {"download": d.value.suggested_filename, "size": [pg.input_value("#rw"), pg.input_value("#rh")]}
        S.select("#rsize", "custom")
        b = S.view_box()
        S.type("#rw", str(int(2 * b["width"])))
        S.type("#rh", str(int(2 * b["height"])))
        with pg.expect_download(timeout=300000) as d:
            S.click("#rexport")
        return {"download": d.value.suggested_filename}
    S.task("g_export", export, quiet_ms=800, timeout=400)
    # h. undo / redo
    pg.mouse.click(5, 5)                                   # (the header: no input has the keys)
    for k in range(3):
        S.task(f"h_undo{k + 1}", lambda: S.key("Control+z"), quiet_ms=600, shot=(k == 2))
    for k in range(2):
        S.task(f"h_redo{k + 1}", lambda: S.key("Control+Shift+z"), quiet_ms=600, shot=(k == 1))
    # i. window sizes, light / dark
    for w, h in ((1280, 800), (1920, 1080), (1440, 900)):
        S.task(f"i_{w}", lambda w=w, h=h: pg.set_viewport_size({"width": w, "height": h}), quiet_ms=600)
    S.task("i_theme1", lambda: S.click("#theme"), quiet_ms=600)
    S.task("i_theme2", lambda: S.click("#theme"), quiet_ms=600)


def cli_session(S):
    st = "window.celerisStudio"
    S.task("cl_open", lambda: S.command("open 6CVM map"), cond=f"{st}.spec().objects.length >= 2 && {st}.drawn > 0", quiet_ms=1500, timeout=900)
    for name, line, q in (("cl_color_chain", "color #1 bychain", 600), ("cl_surface", "surface #1", 1000), ("cl_cartoon", "style #1 cartoon", 1000),
                          ("cl_level", "volume #2 sdLevel 4", 800), ("cl_mesh", "volume #2 style mesh", 800), ("cl_zone", "volume #2 zone /A radius 3", 1000),
                          ("cl_ligand_site", "ligand site", 1000), ("cl_interface", "interface show #1 /A /B", 1000), ("cl_iflabels", "interface label on", 800),
                          ("cl_undo", "undo", 600), ("cl_redo", "redo", 600)):
        S.task(name, lambda line=line: S.command(line), quiet_ms=q, timeout=300)
    S.task("cl_save", lambda: S.command("save cli2x.png width 2400"), quiet_ms=1000, timeout=400)


def login(base, cfg):
    """The Studio's address through a login link (the dashboard asks for its password; the link logs this browser in)."""
    from celeris import webauth
    pw = Path(cfg, "dashboard", "password").read_text().split()[0]
    return webauth.login_url(base, pw, 3600, nxt="/studio")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--label", default="before")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--only", default="", help="gui or cli")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = a.config or str(out / f"config_{a.label}")
    os.makedirs(cfg, exist_ok=True)
    port = a.port or free_port()
    env = dict(os.environ, CELERIS_CONFIG_DIR=cfg, CELERIS_ACCEPT_LICENSE="1")
    srv = subprocess.Popen([sys.executable, "-m", "celeris", "studio", "--port", str(port), "--no-open"], env=env,
                           stdout=open(out / f"{a.label}_server.log", "w"), stderr=subprocess.STDOUT)
    from playwright.sync_api import sync_playwright
    import urllib.request
    for _ in range(600):
        if srv.poll() is not None:
            raise SystemExit(f"the server ended: see {out / (a.label + '_server.log')}")
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/api/studio/home", headers={"X-Celeris-Client": "script"}), timeout=2)
            break
        except Exception:                                   # noqa: BLE001 - not up yet
            time.sleep(0.5)
    args = (["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"] if a.gpu
            else ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    result = {"label": a.label, "gpu": a.gpu, "sessions": {}}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=args)
            for kind in ("gui", "cli"):
                if a.only and a.only != kind:
                    continue
                ctx = b.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
                ctx.add_init_script(INIT)
                pg = ctx.new_page()
                t0 = time.time()
                pg.goto(login(f"http://127.0.0.1:{port}", cfg))
                pg.wait_for_function("() => window.celerisStudio && window.__perf", timeout=60000)
                result["renderer"] = pg.evaluate("""() => { const g = document.createElement('canvas').getContext('webgl2'); if (!g) return 'none';
                    const e = g.getExtension('WEBGL_debug_renderer_info'); return g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER); }""")
                S = Session(pg, out, f"{a.label}_{kind}")
                S.rows.append({"task": "page_load", "wall_ms": round(1000 * (time.time() - t0)),
                               "tab_rows": pg.evaluate("() => new Set([...document.querySelectorAll('.tabs button')].map(b => Math.round(b.getBoundingClientRect().top))).size")})
                try:
                    if kind == "gui":
                        gui_session(S, 0)
                    else:
                        cli_session(S)
                except Exception as e:                      # noqa: BLE001 - recorded, the rest of the report still written
                    S.rows.append({"task": "ABORTED", "error": repr(e)[:2000]})
                    pg.screenshot(path=str(out / f"{a.label}_{kind}_aborted.png"))
                result["sessions"][kind] = {"rows": S.rows, "console": S.console[:200]}
                ctx.close()
            b.close()
    finally:
        srv.terminate()
        (out / f"{a.label}.json").write_text(json.dumps(result, indent=1))
    print("renderer", result.get("renderer"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
