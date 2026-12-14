# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio on a large model, measured: load, a look / light change, a colour change, a selection, a change of
representation, a focus, a middle-click recentre and a turn of the view (docs/studio.md).

Starts `celeris studio` on a project holding the files, opens /studio?load=MODEL,MAP in headless Chromium and times
each action from the event to the page at rest (no request, scene rebuild or long task for quiet_ms: the
studio_session.py measure), with the main thread's long tasks and, with --profile, the JavaScript functions that took
the time (the DevTools CPU profile of that action, by self time). The view's frames while it turns: requestAnimationFrame
intervals and the viewer's per-pass times (window.celerisPassTimes).

    python scripts/studio_scale_bench.py PROJECT --model uploads/8URM.cif --map uploads/emd_42495.map --out OUT
        [--label before] [--gpu] [--profile] [--spec /B:50] [--spec2 /B:80] [--only TASK,...]
        [--extra "name=command;..."] [--port N]

PROJECT: a Celeris project (the Studio's own: CELERIS_CONFIG_DIR/studio-project) with the files under it. Writes
OUT/<label>.json, a screenshot per task and, with --profile, OUT/<label>_<task>.cpuprofile. --spec: the residue the
selection, the focus and the focus fog use; the middle click goes to --spec2 when it is on the screen, else to a drawn
residue near a point off the screen's centre, and its row records where the focus fog is then (fog_vs_centre_a: the
fog's residue's distance from the view's centre, ~0 when the fog followed the click). --extra: more commands, each timed
(with the path tracer's first sample and its BVH build / recolour statistics when it is on).
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("studio_session", HERE / "studio_session.py")
SS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SS)


MEASURE = r"""() => {
  const P = window.__perf, M = window.__m = {};
  window.__mStart = () => { M.t0 = performance.now(); M.L0 = P.long.length; window.celerisPassTimes = true; };
  window.__mEnd = async () => {
    const t1 = performance.now(), fr = []; let last = t1, quietFrom = t1, pass = null;
    while (performance.now() - M.t0 < 30000) {
      await new Promise(r => requestAnimationFrame(r));
      const n = performance.now(); fr.push(+(n - last).toFixed(1));
      if (fr.length === 1) { try { const s = window.celerisStudio.scene.model.stats; pass = s.passMs || null; } catch (e) { /* none */ } }
      if (n - last > 50) quietFrom = n;
      last = n;
      if (n - quietFrom > 600 && !window.celerisStudio.busy) break;
    }
    window.celerisPassTimes = false;
    // a path-traced look: until its first samples (the tracer prepared, its scene built)
    let rt = null;
    const R = () => { try { return window.celerisStudio.scene.viewer.raytrace; } catch (e) { return null; } };
    const r0 = R();
    if (r0 && (r0.active || r0.preparing)) {
      let r = r0, s0 = -1, tS = 0;
      while (performance.now() - M.t0 < 90000) {
        await new Promise(res => requestAnimationFrame(res));
        r = R(); if (!r) break;
        if (r.samples >= 1 && s0 < 0) { s0 = r.samples; tS = performance.now(); }
        if (s0 >= 0 && performance.now() - tS > 1000) break;
        if (!r.active && !r.preparing) break;
      }
      rt = {first_sample_ms: s0 >= 0 ? +(tS - M.t0).toFixed(1) : null, samples_per_s: s0 >= 0 ? r.samples - s0 : 0, timeline: (r.timeline || []).slice(-8)};
      try { rt.trace = window.celerisStudio.scene.model.traceStats; } catch (e) { /* none */ }
    }
    const L = P.long.slice(M.L0);
    let light = null; try { light = window.celerisStudio.scene.model.stats.lighting; } catch (e) { /* none */ }
    return {cmd_ms: +(t1 - M.t0).toFixed(1), settled_ms: +(quietFrom - M.t0).toFixed(1), first_frame_ms: +(t1 - M.t0 + fr[0]).toFixed(1),
      max_frame_ms: Math.max(...fr), frames_over_50: fr.filter(x => x > 50).length, long_n: L.length,
      long_sum_ms: Math.round(L.reduce((a, x) => a + x[1], 0)), long_max_ms: Math.round(L.reduce((a, x) => Math.max(a, x[1]), 0)),
      first_pass_ms: pass, lighting: light, rt};
  };
}"""


def top_functions(prof: dict, n: int = 12) -> list:
    """A DevTools CPU profile -> the n functions with the most self time: [ms, name, url:line]."""
    nodes = {x["id"]: x for x in prof["nodes"]}
    self_us = defaultdict(float)
    ts = prof.get("timeDeltas", [])
    for sid, dt in zip(prof.get("samples", []), ts[1:] + [0]):
        cf = nodes[sid]["callFrame"]
        key = (cf["functionName"] or "(anonymous)", os.path.basename(cf["url"]), cf["lineNumber"] + 1)
        self_us[key] += dt
    rows = sorted(self_us.items(), key=lambda kv: -kv[1])[:n]
    return [[round(us / 1000, 1), k[0], f"{k[1]}:{k[2]}"] for k, us in rows if us > 0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--model", required=True)
    ap.add_argument("--map", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="before")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--spec", default="/B:50", help="a residue for the selection, the focus and the middle click")
    ap.add_argument("--spec2", default="/B:80", help="a second residue (the focus fog moved off the first)")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--server-python", default=sys.executable, help="the Python that runs the dashboard (one with torch)")
    ap.add_argument("--only", default="", help="comma-separated task names (load always)")
    ap.add_argument("--extra", default="", help="more tasks: name=command;name=command (after the colour, selection and focus tasks)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    port = a.port or SS.free_port()
    cfg = os.environ.get("CELERIS_CONFIG_DIR", "")
    env = dict(os.environ, CELERIS_ACCEPT_LICENSE="1")
    srv = subprocess.Popen([a.server_python, "-m", "celeris", "studio", a.project, "--port", str(port), "--no-open"], env=env,
                           stdout=open(out / f"{a.label}_server.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        if srv.poll() is not None:
            raise SystemExit(f"the server ended: see {out / (a.label + '_server.log')}")
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/api/studio/home", headers={"X-Celeris-Client": "script"}), timeout=2)
            break
        except urllib.error.HTTPError:                     # (401: up, asking for its login)
            break
        except Exception:                                   # noqa: BLE001 - not up yet
            time.sleep(0.5)
    from playwright.sync_api import sync_playwright
    args = (["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"] if a.gpu
            else ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    load = ",".join(x for x in (a.model, a.map) if x)
    only = set(x for x in a.only.split(",") if x)
    result = {"label": a.label, "gpu": a.gpu, "model": a.model, "map": a.map, "rows": []}
    st = "window.celerisStudio"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=args)
            ctx = b.new_context(viewport={"width": 1440, "height": 900})
            ctx.add_init_script(SS.INIT)
            pg = ctx.new_page()
            cdp = ctx.new_cdp_session(pg) if a.profile else None
            if cdp:
                cdp.send("Profiler.enable")
                cdp.send("Profiler.setSamplingInterval", {"interval": 200})
            S = SS.Session(pg, out, a.label)
            reqs = []
            pg.on("requestfinished", lambda r: reqs.append(r))

            def timed(name, fn, cond=None, quiet_ms=600, timeout=600):
                if only and name != "load" and name not in only:
                    return None
                n0 = len(reqs)
                if cdp:
                    cdp.send("Profiler.start")
                m = S.task(name, fn, cond=cond, quiet_ms=quiet_ms, timeout=timeout, shot=True)
                if cdp:
                    prof = cdp.send("Profiler.stop")["profile"]
                    (out / f"{a.label}_{name}.cpuprofile").write_text(json.dumps(prof))
                    m["top"] = top_functions(prof)
                rq = []
                for r in reqs[n0:]:
                    try:
                        sz = r.sizes()
                        t = r.timing
                        rq.append({"url": r.url.split("?")[0].replace(f"http://127.0.0.1:{port}", ""), "body": sz.get("responseBodySize", 0),
                                   "ms": round(t["responseEnd"] - t["requestStart"], 1) if t.get("responseEnd", -1) > 0 else None})
                    except Exception:                       # noqa: BLE001 - a request the page dropped
                        pass
                m["requests_detail"] = rq
                m["stats"] = pg.evaluate("() => { try { const s = window.celerisStudio.scene.model.stats; return s && s.lighting ? {lighting: s.lighting} : null; } catch (e) { return null; } }")
                print(json.dumps({k: m[k] for k in ("task", "wall_ms", "long_sum_ms", "long_max_ms") if k in m}), flush=True)
                return m

            t0 = time.time()
            from celeris import webauth
            pw = Path(cfg, "dashboard", "password").read_text().split()[0]
            pg.goto(webauth.login_url(f"http://127.0.0.1:{port}", pw, 3600, nxt="/studio?load=" + load))
            pg.wait_for_function("() => window.celerisStudio && window.__perf", timeout=60000)
            result["renderer"] = pg.evaluate("""() => { const g = document.createElement('canvas').getContext('webgl2'); if (!g) return 'none';
                const e = g.getExtension('WEBGL_debug_renderer_info'); return g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER); }""")
            m = timed("load", lambda: None, cond=f"{st}.scene && {st}.scene.viewer && {st}.drawn > 0 && {st}.scene.trace", quiet_ms=2000, timeout=900)
            m["page_s"] = round(time.time() - t0, 2)
            m["atoms"] = pg.evaluate(f"() => {st}.scene.trace.n_atoms")
            result["rows"].append(m)
            pg.evaluate(MEASURE)

            def screen_of(spec):
                return pg.evaluate("""(q) => { const sc = window.celerisStudio.scene, xy = sc.residueScreens(), r = sc.residueOf(q);
                    const vp = document.querySelector('#vp canvas').getBoundingClientRect();
                    return r < 0 || !isFinite(xy[2 * r]) ? null : {r, x: xy[2 * r] + vp.left, y: xy[2 * r + 1] + vp.top}; }""", spec)

            def measured(name, act, always=False):
                """act() runs the change (returns when the page has applied it); then frames until 600 ms of frames under 50 ms."""
                if only and name not in only and not always:
                    return None
                n0 = len(reqs)
                if cdp:
                    cdp.send("Profiler.start")
                pg.evaluate("() => window.__mStart()")
                extra = act() or {}
                m = pg.evaluate("() => window.__mEnd()")
                if cdp:
                    prof = cdp.send("Profiler.stop")["profile"]
                    (out / f"{a.label}_{name}.cpuprofile").write_text(json.dumps(prof))
                    m["top"] = top_functions(prof)
                m.update(extra)
                m["task"] = name
                m["requests_detail"] = [{"url": r.url.split("?")[0].replace(f"http://127.0.0.1:{port}", ""), "body": r.sizes().get("responseBodySize", 0)} for r in reqs[n0:]]
                pg.screenshot(path=str(out / f"{a.label}_{name}.png"))
                print(json.dumps({k: m.get(k) for k in ("task", "cmd_ms", "settled_ms", "long_sum_ms", "max_frame_ms", "error")} | {"rt_first": (m.get("rt") or {}).get("first_sample_ms")}), flush=True)
                result["rows"].append(m)
                return m

            def cmd(line):
                def run():
                    try:
                        return {"message": str(pg.evaluate("(l) => window.celerisStudio.command(l)", line))[:200]}
                    except Exception as e:                  # noqa: BLE001 - recorded
                        return {"error": str(e)[:300]}
                return run
            sel = a.spec.lstrip("/")
            chain = sel.split(":")[0]
            for name, line in (("look_flat", "graphics preset flat_outline"), ("look_soft", "graphics preset soft_outline"),
                               ("light_full", "lighting full"), ("light_soft", "lighting soft"), ("light_simple", "lighting simple"),
                               ("light_soft2", "lighting soft"),
                               ("colour_ss", "color bysecondary"), ("colour_chain", "color bychain"), ("colour_one", f"color /{chain} red"),
                               ("select", f"select /{sel}"), ("select_clear", "select clear"),
                               ("rep_atoms", f"show /{chain} atoms"), ("rep_hide", f"hide /{chain} atoms"),
                               ("focus", f"focus /{sel}"), ("fog_focus", f"fog focus /{sel}")):
                measured(name, cmd(line))
            for x in filter(None, a.extra.split(";")):
                name, line = x.split("=", 1)
                r = measured(name.strip(), cmd(line.strip()), always=True)
                if r:
                    r["trace"] = pg.evaluate("() => { try { return window.celerisStudio.scene.model.traceStats; } catch (e) { return null; } }")

            # a middle click on another residue: the view centres on it (and the focus fog moves to it). The residue: a drawn
            # one near a point off the screen's centre (spec2 when it is on the screen)
            def mid():
                p2 = screen_of(a.spec2.lstrip("/")) or pg.evaluate("""() => { const sc = window.celerisStudio.scene, xy = sc.residueScreens(), sh = sc.shownResidues();
                    const vp = document.querySelector('#vp canvas').getBoundingClientRect(), tx = 0.62 * vp.width, ty = 0.4 * vp.height;
                    let best = null, bd = Infinity;
                    for (let r = 0; r < xy.length / 2; r++) { if (sh && !sh[r] || !isFinite(xy[2 * r])) continue; const d = Math.hypot(xy[2 * r] - tx, xy[2 * r + 1] - ty); if (d < bd) { bd = d; best = r; } }
                    return best == null ? null : {r: best, x: xy[2 * best] + vp.left, y: xy[2 * best + 1] + vp.top}; }""")
                if not p2:
                    return {"error": "no residue on the screen"}
                pg.mouse.click(p2["x"], p2["y"], button="middle")
                pg.wait_for_timeout(400)                    # (the fly to it: 280 ms)
                return {"clicked": p2}
            r = measured("middle_click", mid)
            if r:
                pg.wait_for_timeout(500)
                r["focus_fog"] = pg.evaluate(f"() => {st}.spec().focus_fog || null")
                # the focus fog's residues' centre against the view's centre (A): ~0 when the focus followed the click
                r["fog_vs_centre_a"] = pg.evaluate("""(ff) => { if (!ff || !ff.select) return null; const sc = window.celerisStudio.scene, T = sc.trace, v = sc.viewer;
                    const r = sc.residueOf(ff.select.replace(/^#\\d+\\//, '').replace(/^\\//, '')); if (r < 0) return 'no residue ' + ff.select;
                    let c = [0, 0, 0], k = 0; for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === r) { for (let j = 0; j < 3; j++) c[j] += T.xyz[3 * i + j]; k++; }
                    const G = window.CelerisModelGeom, {s, o} = G.voxToBox(v.head); c = c.map((x, j) => x / k * s[j] + o[j]);
                    return Math.hypot(...c.map((x, j) => x - v.state.ctr[j])) / s[0] * (v.head.apix_file || 1); }""", r["focus_fog"])
                print("middle click: focus", r["focus_fog"], "fog residue vs centre (A)", r["fog_vs_centre_a"], flush=True)
            measured("fog_off", cmd("fog off"))
            r = measured("rotate", lambda: S.drag(300, 60, 3000))
            result["console"] = S.console[:50]
            b.close()
    finally:
        srv.terminate()
        (out / f"{a.label}.json").write_text(json.dumps(result, indent=1))
    print("renderer", result.get("renderer"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
