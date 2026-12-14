# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Tomogram view over a slow link: a dashboard reached through a proxy that delays every packet (and optionally
caps the bandwidth), timed in a real browser - first picture, scrolling through z planes, oblique moves, hand picks.

    python scripts/tomo_remote_bench.py --dash http://127.0.0.1:8801 --job 006 [--delay-ms 150] [--mbit 0]
        [--browser chromium] [--planes 50] [--moves 20] [--picks 20] [--label after] [--json OUT]

The proxy (test only: started here, off otherwise) listens on --proxy-port and forwards to --dash, holding every chunk
half of --delay-ms on its way in and half on its way out (a request and its answer: --delay-ms more, as a VPN + ssh
tunnel of that round trip), and with --mbit > 0 shares that many Mbit/s among every connection, each way. The job must
be a waiting TomoHandPick (its Tomogram view: Slices, Oblique, Pick by hand). Measured, each in a fresh browser
context (the HTTP cache and IndexedDB empty, as on a first visit):
  first     navigation to /project#JOB until the three slices (XY, XZ, YZ) all show a picture (canvas not blank)
  scroll    --planes wheel steps over the XY view, one every --wheel-ms: per step the time to the next new picture,
            the pictures shown, and the time from the last step to the last new picture (measured once no
            tomogram request is out and nothing changed for 1.5 s: the last plane at its final quality)
  oblique   --moves changes of the oblique plane's tilt, one after the other: the time to a picture of each new plane
            (the page's _shown) and, where the page says so (q), to its final quality
  picks     --picks Point clicks on empty places of the XY view, one after the other: the time until the circle is drawn;
            then a burst of --picks clicks one every --burst-ms: how many the server holds afterwards (/handpick/state)
It writes to the job (points): use a project made for it. Prints a table; --json saves the numbers. Needs python
playwright and a running dashboard (CELERIS_CONFIG_DIR as the dashboard's, for its password).
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ------------------------------------------------------------------ the delaying proxy
class Proxy:
    """A TCP proxy on 127.0.0.1:port to (host, dport): each chunk forwarded delay / 2 s after it came (in order per
    connection and direction), and through one shared bandwidth cap per direction (bytes / s; 0: none)."""

    def __init__(self, port, host, dport, delay_s, rate_bps=0.0):
        self.port, self.host, self.dport, self.half, self.rate = port, host, dport, delay_s / 2, rate_bps
        self.free = {"up": 0.0, "down": 0.0}        # when each direction's link is free again (loop time)
        self.loop = None

    async def _pipe(self, reader, writer, way):
        q = asyncio.Queue()

        async def pump_in():
            while True:
                data = await reader.read(65536)
                await q.put((self.loop.time(), data))
                if not data:
                    return

        async def pump_out():
            while True:
                t, data = await q.get()
                due = t + self.half
                if data and self.rate:
                    start = max(due, self.free[way])
                    self.free[way] = start + len(data) / self.rate
                    due = self.free[way]
                wait = due - self.loop.time()
                if wait > 0:
                    await asyncio.sleep(wait)
                if not data:
                    try:
                        writer.write_eof()
                    except OSError:
                        pass
                    return
                writer.write(data)
                await writer.drain()
        await asyncio.gather(pump_in(), pump_out(), return_exceptions=True)

    async def _client(self, cr, cw):
        try:
            sr, sw = await asyncio.open_connection(self.host, self.dport)
        except OSError:
            cw.close()
            return
        await asyncio.gather(self._pipe(cr, sw, "up"), self._pipe(sr, cw, "down"), return_exceptions=True)
        for w in (cw, sw):
            try:
                w.close()
            except OSError:
                pass

    def start(self):
        ready = threading.Event()

        def run():
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            srv = self.loop.run_until_complete(asyncio.start_server(self._client, "127.0.0.1", self.port))
            ready.set()
            self.loop.run_until_complete(srv.serve_forever())
        threading.Thread(target=run, daemon=True).start()
        ready.wait(10)


# ------------------------------------------------------------------ the browser
BLANK = r"""v => {
  const c = document.querySelector(`.ov[data-v=${v}] canvas`); if (!c || !c.width) return true;
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
  let lo = 255, hi = 0; for (let i = 0; i < d.length; i += 4 * 97) { lo = Math.min(lo, d[i]); hi = Math.max(hi, d[i]); }
  return hi - lo < 8;
}"""
# a watcher of the XY picture: a hash of a sparse sample of its pixels, every animation frame; each change timed
WATCH = r"""() => {
  const c = document.querySelector('.ov[data-v=xy] canvas'), g = c.getContext('2d');
  const W = window.__watch = {changes: [], last: null, on: true};
  const tick = () => {
    if (!W.on) return;
    const d = g.getImageData(0, 0, c.width, c.height).data;
    let h = 0; for (let i = 0; i < d.length; i += 4 * 131) h = (h * 31 + d[i]) | 0;
    if (h !== W.last) { W.last = h; W.changes.push(performance.now()); }
    requestAnimationFrame(tick);
  };
  tick();
}"""
INK = r"""([x, y, r]) => {                // painted overlay pixels in a box about (x, y), CSS px of the XY view
  const c = document.querySelector('.ov[data-v=xy] canvas.o'), s = c.width / c.clientWidth;
  const d = c.getContext('2d').getImageData(Math.round((x - r) * s), Math.round((y - r) * s), Math.round(2 * r * s), Math.round(2 * r * s)).data;
  let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 60) n++;
  return n;
}"""


def clear_points(dash, job):
    """Remove the job's point models (a click on an earlier run's pick would remove it instead of adding one)."""
    with urllib.request.urlopen(f"{dash}/api/project/tomo/handpick/state?" + urllib.parse.urlencode(dict(job=job)), timeout=30) as r:
        st = json.load(r)
    for m in st.get("models", []):
        if m.get("kind") == "point":
            req = urllib.request.Request(f"{dash}/api/project/tomo/handpick/model/delete", method="POST",
                                         data=json.dumps(dict(job=job, id=m["id"])).encode(), headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=30).close()


def state_points(dash, job):
    with urllib.request.urlopen(f"{dash}/api/project/tomo/handpick/state?" + urllib.parse.urlencode(dict(job=job)), timeout=30) as r:
        st = json.load(r)
    return sum(len(m.get("clicks") or []) for m in st.get("models", []) if m.get("kind") == "point")


def run(a):
    from playwright.sync_api import sync_playwright

    from celeris import webauth
    from celeris.terms import browser_seen
    dash = a.dash.rstrip("/")
    webauth.script_auth(dash)
    up = urllib.parse.urlsplit(dash)
    Proxy(a.proxy_port, up.hostname, up.port, a.delay_ms / 1000, a.mbit * 1e6 / 8).start()
    via = f"http://127.0.0.1:{a.proxy_port}"
    out = dict(label=a.label, delay_ms=a.delay_ms, mbit=a.mbit, browser=a.browser)
    with sync_playwright() as pw:
        browser = getattr(pw, a.browser).launch()

        def context():
            ctx = browser.new_context(viewport={"width": a.width, "height": a.height})
            ctx.add_init_script(browser_seen())
            webauth.browser_login(ctx, via)
            page = ctx.new_page()
            errs = []
            page.on("pageerror", lambda e: errs.append(str(e)))
            page.on("response", lambda r: errs.append(f"HTTP {r.status} {r.url.split('?')[0].split('/', 3)[-1]}")
                    if r.status >= 400 and "favicon" not in r.url else None)
            return ctx, page, errs

        def open_tomo(page):
            t0 = time.perf_counter()
            page.goto(f"{via}/project#{a.job}", wait_until="domcontentloaded")
            page.wait_for_selector(".tomo [data-m]", timeout=120000)
            tab = page.locator('.tomo [role=tab][data-v="tomo"]')
            if tab.count() and tab.first.get_attribute("aria-selected") != "true":
                tab.first.click()
            page.wait_for_function(f"() => ['xy', 'xz', 'yz'].every(v => !({BLANK})(v))", timeout=120000, polling="raf")
            return time.perf_counter() - t0

        # ---- first picture
        ctx, page, errs = context()
        flying = [0]                              # tomogram requests out (pictures, bricks)

        def _out(r, d):
            if "/api/project/tomo/" in r.url:
                flying[0] += d
        page.on("request", lambda r: _out(r, 1))
        page.on("requestfinished", lambda r: _out(r, -1))
        page.on("requestfailed", lambda r: _out(r, -1))
        out["first_s"] = round(open_tomo(page), 2)
        # ---- scrolling through z planes
        page.evaluate("() => { const m = document.querySelector('#main'), e = document.querySelector('.ov[data-v=xy]');"
                      " if (m && e) m.scrollTop += e.getBoundingClientRect().top - m.getBoundingClientRect().top - 8; }")
        page.keyboard.press("Escape")
        page.wait_for_timeout(1500)
        box = page.locator(".ov[data-v=xy]").bounding_box()
        page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
        page.evaluate(WATCH)
        steps = []
        for i in range(a.planes):
            steps.append(page.evaluate("() => performance.now()"))
            page.mouse.wheel(0, 100)
            page.wait_for_timeout(a.wheel_ms)
        t_last = steps[-1]
        # settled: no tomogram request out and no new picture for 1.5 s (requests still on their way may draw later)
        quiet = time.perf_counter()
        while time.perf_counter() - quiet < 180:
            page.wait_for_timeout(250)
            last = page.evaluate("() => { const c = window.__watch.changes; return performance.now() - (c[c.length - 1] || 0); }")
            if flying[0] or last < 1500:
                continue
            page.wait_for_timeout(1500)
            if not flying[0] and page.evaluate("() => { const c = window.__watch.changes; return performance.now() - (c[c.length - 1] || 0); }") >= 1500:
                break
        ch = page.evaluate("() => { window.__watch.on = false; return window.__watch.changes; }")
        lat = []
        for i, t in enumerate(steps):
            nxt = [c for c in ch if c > t]
            lat.append(nxt[0] - t if nxt else float("nan"))
        shown = len([c for c in ch if c > steps[0]])
        out["scroll"] = dict(steps=a.planes, wheel_ms=a.wheel_ms, step_to_picture_ms=round(statistics.median(lat), 1),
                             pictures=shown, settled_after_last_ms=round(max([c for c in ch if c > t_last] or [t_last]) - t_last, 1),
                             total_s=round((max(ch[-1], t_last) - steps[0]) / 1000, 2))
        # ---- oblique moves
        page.locator('.tomo [data-m="ob"]').click()
        page.wait_for_function("() => { const s = (document.querySelector('.ov[data-v=ob]') || {})._shown; return !!s; }", timeout=120000)
        page.wait_for_timeout(1000)
        first, final = [], []
        for k in range(a.moves):
            tilt = 20 + (k * 7) % 140
            t0 = page.evaluate("""t => { const s = document.querySelector('#tobt'); s.value = t; window.__t0 = performance.now();
                s.dispatchEvent(new Event('input', {bubbles: true})); return window.__t0; }""", tilt)
            page.wait_for_function("t => { const s = (document.querySelector('.ov[data-v=ob]') || {})._shown; return s && s.ang[1] === t && s.t > window.__t0; }",
                                   arg=tilt, timeout=60000, polling="raf")
            first.append(page.evaluate("() => document.querySelector('.ov[data-v=ob]')._shown.t") - t0)
            try:                                  # (the final quality: q 3 from the bricks, or a server picture)
                page.wait_for_function("t => { const s = document.querySelector('.ov[data-v=ob]')._shown; return s.ang[1] === t && !(s.q < 2); }",
                                       arg=tilt, timeout=60000, polling="raf")
                final.append(page.evaluate("() => document.querySelector('.ov[data-v=ob]')._shown.t") - t0)
            except Exception:                     # noqa: BLE001
                final.append(float("nan"))
        out["oblique"] = dict(moves=a.moves, first_ms=round(statistics.median(first), 1), first_max_ms=round(max(first), 1),
                              final_ms=round(statistics.median(final), 1), final_max_ms=round(max(final), 1))
        # ---- picks, one after the other
        page.locator('.tomo [data-m="2d"]').click()
        page.wait_for_function(f"() => !({BLANK})('xy')", timeout=60000)
        page.wait_for_timeout(1500)
        page.evaluate("() => { const m = document.querySelector('#main'), e = document.querySelector('.ov[data-v=xy]');"
                      " if (m && e) m.scrollTop += e.getBoundingClientRect().top - m.getBoundingClientRect().top - 8; }")
        page.wait_for_timeout(500)
        box = page.locator(".ov[data-v=xy]").bounding_box()
        page.mouse.move(box["x"] + 5, box["y"] + 5)
        page.keyboard.press("p")
        clear_points(dash, a.job)
        page.reload(wait_until="domcontentloaded")             # (the page's shapes as the server now has them)
        page.wait_for_selector(".tomo [data-m]", timeout=120000)
        page.wait_for_function(f"() => !({BLANK})('xy')", timeout=120000)
        page.wait_for_timeout(1500)
        page.evaluate("() => { const m = document.querySelector('#main'), e = document.querySelector('.ov[data-v=xy]');"
                      " if (m && e) m.scrollTop += e.getBoundingClientRect().top - m.getBoundingClientRect().top - 8; }")
        page.wait_for_timeout(500)
        box = page.locator(".ov[data-v=xy]").bounding_box()
        page.mouse.move(box["x"] + 5, box["y"] + 5)
        page.keyboard.press("p")
        n0 = state_points(dash, a.job)
        R = 14
        spots = [(box["width"] * (0.12 + 0.76 * ((i * 7) % 20) / 19), box["height"] * (0.15 + 0.7 * ((i * 3) % 10) / 9)) for i in range(2 * a.picks)]
        lat = []
        for x, y in spots[:a.picks]:
            base = page.evaluate(INK, [x, y, R])
            t0 = page.evaluate("() => performance.now()")
            page.mouse.click(box["x"] + x, box["y"] + y)
            page.wait_for_function(f"([x, y, r, b]) => ({INK})([x, y, r]) > b + 12", arg=[x, y, R, base], timeout=60000, polling="raf")
            lat.append(page.evaluate("() => performance.now()") - t0)
        time.sleep(a.delay_ms / 1000 * 3 + 1)
        n1 = state_points(dash, a.job)
        # a burst: one click every burst_ms, then what the server holds
        for x, y in spots[a.picks:]:
            page.mouse.click(box["x"] + x + 9, box["y"] + y + 9)
            page.wait_for_timeout(a.burst_ms)
        deadline = time.time() + 60
        n2 = state_points(dash, a.job)
        while time.time() < deadline:            # (until the queue is empty: no change for 3 round trips)
            time.sleep(max(1.0, 3 * a.delay_ms / 1000))
            n3 = state_points(dash, a.job)
            if n3 == n2:
                break
            n2 = n3
        msg = page.evaluate("() => (document.querySelector('#hpmsg') || {}).textContent || ''")
        out["picks"] = dict(picks=a.picks, click_to_drawn_ms=round(statistics.median(lat), 1), max_ms=round(max(lat), 1),
                            saved=n1 - n0, burst=a.picks, burst_ms=a.burst_ms, burst_saved=n2 - n1, message=msg)
        out["errors"] = errs[:10]
        ctx.close()
        browser.close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dash", required=True)
    ap.add_argument("--job", required=True, help="a waiting TomoHandPick job (its number)")
    ap.add_argument("--proxy-port", type=int, default=8811)
    ap.add_argument("--delay-ms", type=float, default=150.0, help="added round trip per request (ms)")
    ap.add_argument("--mbit", type=float, default=0.0, help="bandwidth cap each way (Mbit/s; 0: none)")
    ap.add_argument("--browser", default="chromium")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--planes", type=int, default=50)
    ap.add_argument("--wheel-ms", type=int, default=60)
    ap.add_argument("--moves", type=int, default=20)
    ap.add_argument("--picks", type=int, default=20)
    ap.add_argument("--burst-ms", type=int, default=120)
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    out = run(a)
    print(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
