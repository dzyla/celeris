# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's looks side by side: scenes opened by commands, each drawn under a list of looks (each a list of
commands after `graphics reset all`), exported as PNG, with the time each export took and the interactive frame time
while the view turns.

    python scripts/studio_looks.py CONFIG.json --out OUT [--gpu] [--uncapped] [--studio-config DIR] [--only SCENE,...] [--looks L,...]

CONFIG.json: {"size": [1600, 1200], "scenes": {"bgal": ["open 6CVM map", ...]}, "looks": {"before": [], "after":
["graphics chainColors okabe_ito", ...]}}. A look's lines run after `graphics reset all` (a new scene's look); "before"
with no lines is a new scene as it opens. Writes OUT/<scene>__<look>.png and OUT/results.json (export seconds, frame
times, the renderer, page errors). The entries are fetched into the Studio's own project (--studio-config: a
CELERIS_CONFIG_DIR where a run fetched them before, so no network is needed).
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import base64
from pathlib import Path

GPU_FLAGS = ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"]
UNCAPPED = ["--disable-gpu-vsync", "--disable-frame-rate-limit"]       # (--uncapped: frames not held to the display's rate)
SOFT_FLAGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def login(base, cfg):
    from celeris import webauth
    pw = Path(cfg, "dashboard", "password").read_text().split()[0]
    return webauth.login_url(base, pw, 3600, nxt="/studio")


def idle(pg, timeout=120):
    """Until the page has no scene rebuild running for 1 s (timeout: said on stderr)."""
    t0, calm = time.time(), 0
    while time.time() - t0 < timeout:
        b = pg.evaluate("() => !window.celerisStudio || window.celerisStudio.busy")
        calm = 0 if b else calm + 1
        if calm >= 5:
            return True
        pg.wait_for_timeout(200)
    print(f"idle: still busy after {timeout} s", file=sys.stderr, flush=True)
    return False


def command(pg, line):
    return pg.evaluate("async l => { try { return String(await window.celerisStudio.command(l)); } catch (e) { return 'ERROR ' + e.message; } }", line)


def frame_times(pg, seconds=2.0):
    """requestAnimationFrame intervals while the view is dragged (ms): median and p95."""
    box = pg.locator("#vp canvas").first.bounding_box()
    if not box:
        return None
    pg.evaluate("() => { window.__rf = []; let t = performance.now(); const f = n => { window.__rf.push(n - t); t = n; if (window.__rfOn) requestAnimationFrame(f); }; window.__rfOn = true; requestAnimationFrame(f); }")
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    pg.mouse.move(cx, cy)
    pg.mouse.down()
    t0, k = time.time(), 0
    while time.time() - t0 < seconds:
        k += 1
        pg.mouse.move(cx + 120 * ((k % 40) / 20 - 1), cy, steps=1)
        pg.wait_for_timeout(16)
    pg.mouse.up()
    d = sorted(pg.evaluate("() => { window.__rfOn = false; return window.__rf.slice(2); }"))
    if not d:
        return None
    return {"median_ms": round(d[len(d) // 2], 1), "p95_ms": round(d[min(len(d) - 1, int(0.95 * len(d)))], 1), "n": len(d)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--uncapped", action="store_true", help="frames not held to the display rate (frame times measure the drawing)")
    ap.add_argument("--studio-config", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--looks", default="")
    ap.add_argument("--no-frames", action="store_true", help="skip the frame-time drag")
    ap.add_argument("--viewport", default="1440x900")
    ap.add_argument("--passes", type=int, default=0,
                    help="this many still frames with per-pass times (window.celerisPassTimes: gl.finish() after each pass)")
    a = ap.parse_args(argv)
    conf = json.load(open(a.config))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = a.studio_config or str(out / "config")
    os.makedirs(cfg, exist_ok=True)
    port = free_port()
    env = dict(os.environ, CELERIS_CONFIG_DIR=cfg, CELERIS_ACCEPT_LICENSE="1")
    srv = subprocess.Popen([sys.executable, "-m", "celeris", "studio", "--port", str(port), "--no-open"], env=env,
                           stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT)
    import urllib.request
    for _ in range(600):
        if srv.poll() is not None:
            raise SystemExit(f"the server ended: see {out / 'server.log'}")
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/api/studio/home", headers={"X-Celeris-Client": "script"}), timeout=2)
            break
        except Exception:                                   # noqa: BLE001 - not up yet
            time.sleep(0.5)
    from playwright.sync_api import sync_playwright
    W, H = conf.get("size", [1600, 1200])
    vw, vh = (int(x) for x in a.viewport.split("x"))
    only = set(filter(None, a.only.split(",")))
    looks = [k for k in conf["looks"] if not a.looks or k in a.looks.split(",")]
    res = {"gpu": a.gpu, "size": [W, H], "rows": []}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=(GPU_FLAGS if a.gpu else SOFT_FLAGS) + (UNCAPPED if a.uncapped else []))
            for scene, setup in conf["scenes"].items():
                if only and scene not in only:
                    continue
                ctx = b.new_context(viewport={"width": vw, "height": vh}, color_scheme="light")
                ctx.add_init_script("try { localStorage.setItem('celeris-studio-theme', 'light'); } catch (e) {}")
                pg = ctx.new_page()
                errs = []
                pg.on("pageerror", lambda e: errs.append("pageerror: " + str(e)))
                pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
                pg.goto(login(f"http://127.0.0.1:{port}", cfg))
                pg.wait_for_function("() => window.celerisStudio", timeout=120000)
                res["renderer"] = pg.evaluate("""() => { const g = document.createElement('canvas').getContext('webgl2'); if (!g) return 'none';
                    const e = g.getExtension('WEBGL_debug_renderer_info'); return g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER); }""")
                setup_out = []
                for line in setup:
                    setup_out.append([line, command(pg, line)])
                    print(scene, setup_out[-1], flush=True)
                    idle(pg)
                for look in looks:
                    lines = conf["looks"][look]
                    n0 = len(errs)
                    print(time.strftime("%H:%M:%S"), scene, look, "start", flush=True)
                    msgs = [["graphics reset all", command(pg, "graphics reset all")]]
                    idle(pg)
                    for line in lines:
                        msgs.append([line, command(pg, line)])
                    idle(pg)
                    pg.wait_for_timeout(1500)
                    row = {"scene": scene, "look": look, "setup": setup_out, "commands": msgs}
                    if not a.no_frames:
                        try:
                            row["frames"] = frame_times(pg)
                        except Exception as e:              # noqa: BLE001
                            row["frames"] = repr(e)[:200]
                        idle(pg)
                        pg.wait_for_timeout(1500)
                        # the GPU time of the still frame after the drag (EXT_disjoint_timer_query_webgl2; 0: not measured)
                        row["gpu_still_ms"] = pg.evaluate("() => { const v = window.celerisStudio.scene.viewer; const st = v && v.state; return st ? Math.round(1000 * (st.stillMs || 0)) / 1000 : null; }")
                        # the still frame's wall time (submit to fence) and its pixels (a software renderer's budget)
                        row["still"] = pg.evaluate("() => { const v = window.celerisStudio.scene.viewer, st = v && v.state, c = document.querySelector('#vp canvas'); return st ? {wall_ms: Math.round(st.stillLate || 0), px: c ? c.width * c.height : null, soft_px: Math.round(st.softPx || 0)} : null; }")
                    if a.passes:
                        # each pass's time in a still frame (volume.js st.passMs: before the scene, the page scene, the screen
                        # pass; modelview.js stats.passMs: its targets, lighting maps, ribbon, sticks, composite ...)
                        row["passes"] = pg.evaluate("""async n => { const S = window.celerisStudio.scene, v = S.viewer, out = [];
                            window.celerisPassTimes = true;
                            try { for (let i = 0; i < n; i++) { v.still(); out.push({frame: v.state.passMs || null, scene: (S.model && S.model.stats.passMs) || null, kept_tiles: S.model ? S.model.stats.kept_tiles : null,
                                    occupancy: {made: !!v.state.texO, pending: !!v.state.oTimer, ms: v.state.oMs, path: v.state.oPath}, t: Math.round(performance.now())});
                                await new Promise(r => setTimeout(r, 50)); } }
                            finally { window.celerisPassTimes = false; }
                            const c = document.querySelector('#vp canvas');
                            return {frames: out, px: c ? [c.width, c.height] : null, atoms: S.model ? S.model.stats.atoms : null}; }""", a.passes)
                        print(json.dumps({"scene": scene, "look": look, "passes": row["passes"]}), flush=True)
                    eff = pg.evaluate("() => { const s = window.celerisStudio, E = window.CelerisStudioScene.effective(s.spec()); return {raytrace: E.graphics.raytrace, samples: E.graphics.rtSamples, render_mode: s.spec().render_mode, chain_colors: E.chain_colors}; }")
                    row["effective"] = eff
                    print(time.strftime("%H:%M:%S"), scene, look, "export", eff, flush=True)
                    t0 = time.time()
                    url = pg.evaluate("async ([w, h]) => await window.celerisStudio.exportPng({width: w, height: h, download: false})", [W, H])
                    row["export_s"] = round(time.time() - t0, 2)
                    if url and url.startswith("data:image/png;base64,"):
                        f = out / f"{scene}__{look}.png"
                        f.write_bytes(base64.b64decode(url.split(",", 1)[1]))
                        row["png"] = f.name
                    pg.screenshot(path=str(out / f"page_{scene}__{look}.png"))
                    row["errors"] = errs[n0:]
                    res["rows"].append(row)
                    print(json.dumps({k: row[k] for k in ("scene", "look", "export_s", "frames", "gpu_still_ms", "still", "effective", "errors") if k in row}), flush=True)
                    json.dump(res, open(out / "results.json", "w"), indent=1)
                ctx.close()
            b.close()
    finally:
        srv.terminate()
        json.dump(res, open(out / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
