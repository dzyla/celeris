# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Check the Tomogram view's oblique slicer in a real browser: its layout at several window sizes, the time from a
change of angle to the new plane on the screen, and that its tools work.

    python scripts/tomoslice_check.py --url http://127.0.0.1:8765 --job 012 [--sizes 1280x720 1920x1080 2560x1440]
        [--scales 1 1.5] [--shots DIR] [--browser chromium] [--executable PATH]

The job is any tomography job whose page has a Tomogram view with picks that carry an axis (a TomoPick of spheres or
templates, a TomoRefine3D). At each window size (and device scale) it opens /project#NNN, chooses the Tomogram view
and its Oblique mode and fails (exit 1) on:
  - a JavaScript error or a failed request;
  - a horizontal scroll of the page or the job area, or an element sticking out of it (dashboard_layout.CHECK);
  - an oblique control (angles, plane presets, slab, contrast) outside the window when the side panel stands beside
    the picture (windows at least --fold-h px tall);
  - no plane drawn: the picture's canvas blank;
  - a change of tilt that does not bring a new plane within 5 s;
  - a click on a pick that does not show its panel, or its "along its axis" / "across its axis" that does not turn the
    plane (the angles shown must change, the pick stay at the centre);
  - the wheel that does not move the plane along its normal, Ctrl+wheel that does not zoom.
It prints, per size, the time from each angle change to the plane on the screen (the request, its decoding and the
draw; the page's own "N ms" is the request and decoding). --shots saves DIR/<size>@<scale>.png. Needs python
playwright and a running dashboard with the project open (it only reads).
"""
import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dashboard_layout import CHECK  # noqa: E402
from celeris.terms import browser_seen  # noqa: E402 - the licence dialog's acknowledgement in a checking browser

LAB = "() => (document.querySelector('.ov[data-v=ob] .lab') || {}).textContent || ''"
BLANK = r"""() => {
  const c = document.querySelector('.ov[data-v=ob] canvas'); if (!c || !c.width) return true;
  const g = c.getContext('2d'), d = g.getImageData(0, 0, c.width, c.height).data;
  let lo = 255, hi = 0; for (let i = 0; i < d.length; i += 4 * 97) { lo = Math.min(lo, d[i]); hi = Math.max(hi, d[i]); }
  return hi - lo < 8;
}"""
OUTSIDE = r"""() => {
  const side = document.querySelector('.tomo .tside'), main = document.querySelector('.tomo .tmain');
  if (!side || !main || side.getBoundingClientRect().left < main.getBoundingClientRect().right - 2) return null;  // stacked
  const out = [];
  for (const el of document.querySelectorAll('#tobctl input, #tobctl button, #t2dctl input')) {
    const r = el.getBoundingClientRect();
    if (r.width && (r.bottom > window.innerHeight + 1 || r.top < 0)) out.push(el.id || el.textContent.trim());
  }
  return out;
}"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--job", required=True, help="the tomography job's number")
    ap.add_argument("--sizes", nargs="*", default=["1280x720", "1440x900", "1920x1080", "2560x1440"])
    ap.add_argument("--scales", nargs="*", type=float, default=[1.0])
    ap.add_argument("--fold-h", type=int, default=900)
    ap.add_argument("--shots", default="")
    ap.add_argument("--browser", default="chromium")
    ap.add_argument("--executable", default="", help="a browser binary (e.g. a Playwright chromium build)")
    a = ap.parse_args(argv)
    from celeris import webauth
    webauth.script_auth(a.url)
    from playwright.sync_api import sync_playwright
    bad = 0
    with sync_playwright() as pw:
        kw = dict(executable_path=a.executable) if a.executable else {}
        browser = getattr(pw, a.browser).launch(**kw)
        for size in a.sizes:
            for scale in a.scales:
                w, h = (int(x) for x in size.split("x"))
                ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=scale)
                ctx.add_init_script(browser_seen())   # the licence dialog would cover the page
                webauth.browser_login(ctx, a.url)
                page = ctx.new_page()
                errs, probs, times = [], [], []
                page.on("pageerror", lambda e: errs.append(str(e)))
                page.on("console", lambda m: errs.append(m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)
                page.on("response", lambda r: errs.append(f"HTTP {r.status} {r.url.split('?')[0].split('/', 3)[-1]}")
                        if r.status >= 400 and "favicon" not in r.url else None)
                page.goto(a.url.rstrip("/") + "/project#" + a.job, wait_until="domcontentloaded")
                try:
                    page.wait_for_selector(".tomo .tbar, .tomo [data-m]", timeout=40000)
                    tab = page.locator('.tomo [role=tab][data-v="tomo"]')
                    page.wait_for_timeout(500)
                    if tab.count() and tab.first.get_attribute("aria-selected") != "true":
                        tab.first.click()
                    for _ in range(3):            # (a view still being drawn replaces its buttons: click until it shows)
                        page.wait_for_selector('.tomo [data-m="ob"]', timeout=40000)
                        page.locator('.tomo [data-m="ob"]').click()
                        try:
                            page.wait_for_function(f"() => / ms$/.test(({LAB})())", timeout=8000)
                            break
                        except Exception:     # noqa: BLE001 - tried again
                            pass
                    page.wait_for_function(f"() => / ms$/.test(({LAB})())", timeout=8000)
                except Exception as e:      # noqa: BLE001 - reported
                    probs.append(f"the oblique view did not open: {e}")
                    if a.shots:
                        os.makedirs(a.shots, exist_ok=True)
                        page.screenshot(path=os.path.join(a.shots, f"{size}@{scale:g}_failed.png"))
                    bad += 1
                    print(f"FAIL {size}@{scale}: " + "; ".join(probs + errs))
                    ctx.close()
                    continue
                page.wait_for_timeout(800)
                if page.evaluate(BLANK):
                    probs.append("the oblique picture is blank")
                res = page.evaluate(CHECK)
                if res["page"]:
                    probs.append(f"page scrolls sideways by {res['page']} px")
                if res["main"]:
                    probs.append(f"job area scrolls sideways by {res['main']} px")
                if res["stick"]:
                    probs.append("sticks out: " + ", ".join(res["stick"]))
                out = page.evaluate(OUTSIDE)
                if out and h >= a.fold_h:
                    probs.append("oblique controls outside the window: " + ", ".join(out))
                # angle changes: the time until the new plane is drawn
                for tilt in (30, 55, 80, 105, 140):
                    t = page.evaluate("""t => { const s = document.querySelector('#tobt'); s.value = t; window.__t0 = performance.now();
                        s.dispatchEvent(new Event('input', {bubbles: true})); return t; }""", tilt)
                    try:
                        page.wait_for_function("t => { const s = (document.querySelector('.ov[data-v=ob]') || {})._shown;"
                                               " return s && s.ang[1] === t && s.t > window.__t0; }", arg=t, timeout=5000)
                        times.append(page.evaluate(f"() => [document.querySelector('.ov[data-v=ob]')._shown.t - window.__t0,"
                                                   f" +(({LAB})().match(/(\\d+) ms$/) || [0, 0])[1]]"))
                    except Exception:         # noqa: BLE001 - reported
                        probs.append(f"no new plane within 5 s of tilt {tilt}")
                # a pick: its panel, then the plane along and across its axis
                try:
                    hits = page.evaluate("() => (document.querySelector('.ov[data-v=ob]') || {})._hits || []")
                    if not hits:                  # (none on this plane: the XY preset through the middle has some)
                        page.locator('#tobctl [data-obp="xy"]').click()
                        page.wait_for_timeout(1500)
                        hits = page.evaluate("() => (document.querySelector('.ov[data-v=ob]') || {})._hits || []")
                    if not hits:
                        probs.append("no pick on the plane to click")
                    else:
                        i, px, py, _ = hits[len(hits) // 2]
                        box = page.locator(".ov[data-v=ob]").bounding_box()
                        page.mouse.click(box["x"] + px, box["y"] + py)
                        page.wait_for_selector("#tppanel:not([hidden])", timeout=5000)
                        for how in ("along", "across"):
                            before = page.evaluate(LAB)
                            page.locator(f'#tppanel [data-oba="{how}"]').click()
                            page.wait_for_function(f"b => {{ const l = ({LAB})(); return l !== b && / ms$/.test(l); }}", arg=before, timeout=5000)
                            page.wait_for_timeout(300)
                            st = page.evaluate("""() => { const el = document.querySelector('.ov[data-v=ob]'), r = el.getBoundingClientRect();
                                return {lab: (el.querySelector('.lab') || {}).textContent, hits: el._hits || [], w: r.width, h: r.height}; }""")
                            mine = [x for x in st["hits"] if x[0] == i]
                            if not mine or abs(mine[0][1] - st["w"] / 2) > 2 or abs(mine[0][2] - st["h"] / 2) > 2:
                                probs.append(f"{how} its axis: the pick is not at the centre of the view ({mine[:1]})")
                            print(f"     {size}@{scale}: pick {i} {how} its axis -> {st['lab'].split(' · ')[1]}")
                except Exception as e:            # noqa: BLE001 - reported
                    probs.append(f"pick and its axis: {e}")
                # the wheel: along the normal; Ctrl+wheel: zoom
                page.evaluate("() => { const m = document.querySelector('#main'), e = document.querySelector('.ov[data-v=ob]');"
                              " if (m && e) m.scrollTop += e.getBoundingClientRect().top - m.getBoundingClientRect().top - 8; }")
                page.wait_for_timeout(300)
                box = page.locator(".ov[data-v=ob]").bounding_box()
                page.mouse.move(box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.3)
                before = page.evaluate(LAB)
                page.mouse.wheel(0, 120)
                try:
                    page.wait_for_function(f"b => ({LAB})().split(' · ')[2] !== b.split(' · ')[2]", arg=before, timeout=5000)
                except Exception:                 # noqa: BLE001 - reported
                    probs.append("the wheel did not move the plane")
                z0 = page.evaluate("() => document.querySelector('#tvstat').textContent")
                page.keyboard.down("Control")
                page.mouse.wheel(0, -120)
                page.keyboard.up("Control")
                page.wait_for_timeout(400)
                if page.evaluate("() => document.querySelector('#tvstat').textContent") == z0:
                    probs.append("Ctrl+wheel did not zoom")
                if a.shots:
                    os.makedirs(a.shots, exist_ok=True)
                    page.evaluate("() => { const m = document.querySelector('#main'), e = document.querySelector('.tomo .thero');"
                                  " if (m && e) m.scrollTop += e.getBoundingClientRect().top - m.getBoundingClientRect().top - 8; }")
                    page.wait_for_timeout(600)
                    page.screenshot(path=os.path.join(a.shots, f"{size}@{scale:g}.png"))
                probs += errs
                if times:
                    sc = [t[0] for t in times]
                    print(f"     {size}@{scale}: angle change -> plane on screen {statistics.median(sc):.0f} ms median "
                          f"(max {max(sc):.0f}; request + decoding {statistics.median(t[1] for t in times):.0f} ms)")
                if probs:
                    bad += 1
                    print(f"FAIL {size}@{scale}: " + "; ".join(probs))
                else:
                    print(f"ok   {size}@{scale}")
                ctx.close()
        browser.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
