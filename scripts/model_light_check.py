# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A model job's light first screen (web/modelreport.js lightScreen) in a real browser: the page opens without the map,
the 3D view or the editing process, and stays responsive; Open in Exemplar then loads the editor.

    python scripts/model_light_check.py --url http://127.0.0.1:8765 --job 002 [--chromium PATH] [--gl swiftshader|gpu]
        [--size 1600x1000] [--quiet-s 3] [--measure-only] [--case ID] [--out result.json]

Three page loads, each in a fresh browser page, the requests and WebGL contexts counted from the navigation:
  plain    /project#NNN: the light screen (#mrlight) shows; no request to /api/project/volume (the map payload),
           /api/project/modelzone/map* (Exemplar's maps) or /api/project/modelzone/open (the editing process), and no
           WebGL context, for --idle-s seconds (the dashboard's idle warm-up of the 3D view's programs, volume.js
           prewarm, makes its own on canvases of class v3-warmup that never enter the document, and drops them:
           counted apart, gl_warmup);
  address  /project#NNN/exemplar (a reload, a link, Back): the same light screen with Open in Exemplar marked
           (#mrlex.mrl-hi) and the line saying the editor was open (#mrlresume), nothing heavy loaded;
  pick     on the plain load, then a click on the first To check row: the 3D page opens with that residue chosen;
  open     on the address load, then a click on Open in Exemplar: the editor opens (the stage's _ex and _edit.info), the editing process is
           asked for (/modelzone/open) and the address keeps /exemplar.
With --measure-only the checks are skipped and only the times are taken (for a dashboard of older code, which has no
light screen): time to interactive = the end of the last long task (> 50 ms of the main thread) before a quiet stretch
of --quiet-s seconds, the page watched at least --watch-s and at most --window-s seconds; the longest task and the total
blocking time (the sum of each task's time over 50 ms), from the navigation. Exit 1 on a failed check. A result file records the arguments through
scripts/public_record.public_arguments (no paths).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# WebGL contexts made by the page (with whether their canvas was in the document then), and its long tasks
INIT = r"""
(() => {
  window.__glc = []; window.__long = [];
  const get = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (kind, ...rest) {
    const c = get.call(this, kind, ...rest);
    if (c && /webgl/i.test(String(kind)) && !window.__glc.some(x => x[0] === this)) window.__glc.push([this, this.isConnected]);
    return c;
  };
  try {
    new PerformanceObserver(l => { for (const e of l.getEntries()) window.__long.push([Math.round(e.startTime), Math.round(e.duration)]); })
      .observe({type: 'longtask', buffered: true});
  } catch (e) { /* no long-task timing: times not taken */ }
})();
"""
# [WebGL contexts, those of the idle warm-up (volume.js prewarm: canvases of class v3-warmup, never in the document)]
GL = ("() => { const w = window.__glc.filter(([c, was]) => c.className === 'v3-warmup' && !was && !c.isConnected).length;"
      " return [window.__glc.length - w, w]; }")
HEAVY = {"volume": re.compile(r"/api/project/volume\b"), "zone_map": re.compile(r"/api/project/modelzone/map"),
         "zone_open": re.compile(r"/api/project/modelzone/open\b")}


def _browser(pw, a):
    args = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
    env = None
    if a.gl == "gpu":
        args = ["--use-angle=gl", "--ignore-gpu-blocklist", "--enable-gpu"]
        env = dict(os.environ, GALLIUM_DRIVER=os.environ.get("GALLIUM_DRIVER", "d3d12"))
        if os.path.isdir("/usr/lib/wsl/lib"):
            env["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib" + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    return pw.chromium.launch(executable_path=a.chromium or None, args=args, env=env)


def _page(b, a):
    w, h = (int(v) for v in a.size.split("x"))
    ctx = b.new_context(viewport=dict(width=w, height=h))
    try:
        from celeris.terms import browser_seen
        ctx.add_init_script(browser_seen())
    except Exception:                                # noqa: BLE001 - an older checkout: no licence dialog
        pass
    ctx.add_init_script(INIT)
    page = ctx.new_page()
    seen = {k: 0 for k in HEAVY}
    errs = []
    page.on("pageerror", lambda e: errs.append(str(e)))

    def req(r):
        for k, rx in HEAVY.items():
            if rx.search(r.url):
                seen[k] += 1
    page.on("request", req)
    return ctx, page, seen, errs


def responsiveness(page, a) -> dict:
    """Times from the navigation (ms): the end of the last long task before a quiet stretch, the longest, the total
    blocking time; waits until the quiet stretch or --window-s."""
    quiet = a.quiet_s * 1000
    t_end = time.time() + a.window_s
    while True:
        now, L = page.evaluate("() => [performance.now(), window.__long]")
        last = max([s + d for s, d in L], default=0)
        if (now - last >= quiet and now >= a.watch_s * 1000) or time.time() >= t_end:
            break
        page.wait_for_timeout(250)
    return dict(tti_ms=last, longest_ms=max([d for _, d in L], default=0), tbt_ms=sum(max(0, d - 50) for _, d in L),
                long_tasks=len(L), quiet=now - last >= quiet)


def run(pw, a) -> dict:
    out, probs = {}, []
    base = a.url.rstrip("/") + "/project"
    b = _browser(pw, a)
    try:
        for name, hash_ in (("plain", f"#{a.job}"), ("address", f"#{a.job}/exemplar")):
            ctx, page, seen, errs = _page(b, a)
            t0 = time.time()
            page.goto(base + hash_, wait_until="commit")
            light = None
            if not a.measure_only:
                try:
                    page.wait_for_selector("#mrlight", timeout=int(a.timeout * 1000))
                    light = round(page.evaluate("() => performance.now()"))
                except Exception:                    # noqa: BLE001 - reported
                    probs.append(f"{name}: the light first screen did not show")
            r = responsiveness(page, a)
            if not a.measure_only:
                page.wait_for_timeout(int(a.idle_s * 1000))
            gl, warm = page.evaluate(GL)
            r.update(light_ms=light, gl=gl, gl_warmup=warm, requests=dict(seen), wall_s=round(time.time() - t0, 2), errors=errs[:5])
            if not a.measure_only:
                if any(seen.values()):
                    probs.append(f"{name}: heavy requests before a click: {seen}")
                if r["gl"]:
                    probs.append(f"{name}: {r['gl']} WebGL context(s) before a click")
                if name == "plain" and page.locator("#mrlight tr[data-r]").count():
                    k = int(page.locator("#mrlight tr[data-r]").first.get_attribute("data-r"))
                    page.click("#mrlight tr[data-r]")         # a To check row: the 3D page, that residue chosen
                    try:
                        page.wait_for_function("k => { const s = document.querySelector('#stage'); return s && s._overlay && s._sel === k && !s._light; }",
                                               arg=k, timeout=int(a.timeout * 1000))
                        out["pick"] = dict(residue=k, volume_requests=seen["volume"])
                    except Exception:                # noqa: BLE001 - reported
                        probs.append(f"plain: a To check row ({k}) did not open the model in its map on that residue")
                if name == "address":
                    if not page.locator("#mrlex.mrl-hi").count():
                        probs.append("address: Open in Exemplar is not marked")
                    if not page.locator("#mrlresume").count():
                        probs.append("address: no line saying the editor was open")
                    t1 = time.time()
                    page.click("#mrlex")
                    try:
                        page.wait_for_function("() => { const s = document.querySelector('#stage'); return s && s._ex && s._edit && s._edit.info; }",
                                               timeout=int(a.timeout * 1000))
                        h = page.evaluate("() => location.hash")
                        out["open"] = dict(editor_s=round(time.time() - t1, 2), requests=dict(seen), gl=page.evaluate(GL)[0],
                                           address_keeps_exemplar=h.endswith("/exemplar"))
                        if not seen["zone_open"]:
                            probs.append("open: the editing process was not asked for")
                        if not out["open"]["address_keeps_exemplar"]:
                            probs.append(f"open: the address lost /exemplar ({h})")
                    except Exception:                # noqa: BLE001 - reported
                        probs.append("open: Open in Exemplar did not open the editor")
                if errs:
                    probs.append(f"{name}: JavaScript errors: {' | '.join(e[:160] for e in errs[:3])}")
            out[name] = r
            ctx.close()
    finally:
        b.close()
    out["problems"] = probs
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--job", required=True, help="the model job's number (e.g. 002)")
    ap.add_argument("--size", default="1600x1000")
    ap.add_argument("--chromium", default=os.environ.get("CELERIS_CHROMIUM", ""))
    ap.add_argument("--gl", default="swiftshader", choices=("swiftshader", "gpu"))
    ap.add_argument("--quiet-s", type=float, default=3.0, help="the quiet stretch that ends the time to interactive")
    ap.add_argument("--watch-s", type=float, default=20.0, help="the page is watched at least this long (the map and the "
                    "editor of older code load seconds after the first paint)")
    ap.add_argument("--window-s", type=float, default=90.0, help="the longest wait for it")
    ap.add_argument("--idle-s", type=float, default=3.0, help="seconds the light screen is watched for heavy requests")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--measure-only", action="store_true", help="times only (older code: no light screen)")
    ap.add_argument("--case", default="", help="an anonymous ID of the data set (recorded)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        r = run(pw, a)
    print(json.dumps(r, indent=1))
    if a.out:
        from public_record import public_arguments
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(arguments=public_arguments(a, case=a.case or None), result=r), f, indent=1)
    return 1 if r["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
