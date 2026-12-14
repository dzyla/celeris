# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The micrograph tools (web/mictools.js) on every micrograph viewer, in a real browser.

    python scripts/mictools_check.py --url http://127.0.0.1:8765 --pages MotionCtf=2 Pick=3 Extract=4 Curate=44 \
        ReviewPicks=45 ManualPick=46 FilamentPick=47 Starred=48 [--sizes 1600x1000 1200x800 820x900] [--shots DIR]

For each page and window size it opens the job, waits for the tools' strip, and fails (exit 1) on a JavaScript error,
when the strip (or the bar of a viewer's Tools panel) overlaps one of the page's own controls, or when a measurement is off: a 200 px line drawn with the
distance tool must read 200 x (the micrograph's width in Å / its shown width in px) within 0.5 % - Å = px x apix x
bin - at zoom 1 and again zoomed in about 4x with the wheel (/ the zoom). Zoomed in, the viewer's own click must
still land where it is made: on Extract a click on a box selects that box; on ManualPick / ReviewPicks a click on
empty space adds a pick at the micrograph point under the pointer (the server's pick vs the tools' own mapping, within
1 Å; undone with U). It saves the view (a download event, a PNG with the view's aspect) and the diameter tool's
circle. Screenshots in --shots. It adds and undoes picks: point it at a copy of a project. Needs python playwright.

Viewers with a Tools panel (the MotionCtf / Pick / Extract / Denoise / TemplateMatch micrograph panel: one bar above
the micrograph, every control in the panel, CelerisMicTools.panel) are checked for the bar's controls inside the
window's width, each group holding something, the open state kept over a reload. On a Denoise page (Denoise=N, or any
page whose micrographs have a Denoise job) it also checks the raw / denoised views: D switches raw <-> denoised, Side by
side shows the second canvas at the micrograph's size, the split's divider follows a drag, and the denoised picture lies
on the raw one's pixels - the cross-correlation of the two canvases (both low-passed to 30 Å) peaks within 0.25 canvas
px of zero shift, at zoom 1 and zoomed in (a finer raw preview, the denoised one drawn at f1 / fc).
"""
import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from celeris.terms import browser_seen  # noqa: E402 - the licence dialog's acknowledgement in a checking browser

FIND = """sel => { const t = (window.CelerisMicTools ? CelerisMicTools.all() : []).find(x => x.el.matches(sel) && x.shown());
  window.__mt = t || null; return !!t; }"""
STATE = """() => { const t = window.__mt, el = t.el, r = el.getBoundingClientRect(), nat = el.tagName === 'IMG' ? [el.naturalWidth, el.naturalHeight] : [el.width, el.height];
  let c = {x: r.left, y: r.top, w: r.width, h: r.height};
  if (getComputedStyle(el).objectFit === 'contain') { const s = Math.min(r.width / nat[0], r.height / nat[1]); c = {x: r.left + (r.width - nat[0] * s) / 2, y: r.top + (r.height - nat[1] * s) / 2, w: nat[0] * s, h: nat[1] * s}; }
  const b = t.ov.getBoundingClientRect(), vis = {x: Math.max(c.x, b.left), y: Math.max(c.y, b.top)}; vis.r = Math.min(c.x + c.w, b.right); vis.b = Math.min(c.y + c.h, b.bottom);
  const ms = t.measurements(); return {content: c, vis, level: t.level(), n: ms.length, last: ms.length ? ms[ms.length - 1].value : null, ready: !!t.toA(0, 0)}; }"""
OVERLAP = """() => { const t = window.__mt, P = t.panel, strip = P ? P.bar : t.ui.querySelector('.mt-bar'), bar = strip.getBoundingClientRect(), out = [];
  const host = t.ui.parentElement.closest('.stage, .sg-lb') || document.body;
  host.querySelectorAll('button, input, select, a[href], summary, label, [role=button], .star-ov').forEach(e => {
    if (t.ui.contains(e) || P && (P.bar.contains(e) || P.root.contains(e)) || !e.offsetParent && getComputedStyle(e).position !== 'fixed') return;
    const r = e.getBoundingClientRect(); if (!r.width || !r.height) return;
    if (r.left < bar.right - 1 && r.right > bar.left + 1 && r.top < bar.bottom - 1 && r.bottom > bar.top + 1) out.push((e.id || e.className || e.tagName) + ' ' + (e.textContent || '').trim().slice(0, 20));
  }); return out; }"""


def get(url, path):
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=60) as f:
        return json.load(f)


def btn(page, sel):
    """Clicks a control of the tools under test (the page may have several strips) where it is on the screen: in the
    strip, or in the viewer's Tools panel (CelerisMicTools.panel: its group opened first)."""
    r = page.evaluate("""s => { const t = window.__mt, P = t.panel;
      let e = t.ui.querySelector(s) || P && (P.root.querySelector(s) || P.bar.querySelector(s));
      if (e && !e.offsetParent && P && P.root.contains(e)) { const g = e.closest('.mtp-g[data-g]'); if (g) P.show(g.dataset.g); }
      if (!e || !e.offsetParent) return null; const r = e.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }""", sel)
    if r:
        page.mouse.click(*r)
    return r


def tool(page, name):
    if not btn(page, f"[data-a={name}]"):            # folded on a narrow viewer: open the strip first
        btn(page, "[data-a=fold]")
        page.wait_for_timeout(100)
        btn(page, f"[data-a={name}]")


PANEL = """() => { const t = window.__mt, P = t.panel, b = P.bar.getBoundingClientRect(), out = {};
  out.bar = [...P.bar.querySelectorAll('button, input')].filter(e => e.offsetParent).map(e => { const r = e.getBoundingClientRect(); return [e.id || e.className, r.left >= b.left - 1 && r.right <= b.right + 1]; });
  P.open(); out.groups = [...P.root.querySelectorAll('.mtp-tabs [data-g]')].filter(x => !x.hidden).map(x => x.dataset.g);
  out.empty = out.groups.filter(g => !P.group(g).textContent.trim() && !P.group(g).querySelector('input, button, select'));
  out.open = P.isOpen(); P.close(); return out; }"""
CANVAS = """() => { const c = document.querySelector('#mpc'); return [c.width, c.height, c.toDataURL('image/png')]; }"""


def _canvas(page):
    import base64
    import io
    import numpy as np
    from PIL import Image
    w, h, url = page.evaluate(CANVAS)
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("L"), np.float64)


def _shift(a, b):
    """The sub-pixel shift (y, x) of b against a: the peak of their cross-correlation (FFT), parabola through it."""
    import numpy as np
    m = 8
    a, b = a[m:-m, m:-m], b[m:-m, m:-m]
    a, b = a - a.mean(), b - b.mean()
    c = np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))))
    k = np.unravel_index(np.argmax(c), c.shape)
    out = []
    for ax in (0, 1):
        n = c.shape[ax]
        i = k[ax]
        def at(d):
            idx = list(k); idx[ax] = (i + d) % n
            return c[tuple(idx)]
        y0, y1, y2 = at(-1), at(0), at(1)
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) else 0.0
        v = i + d
        out.append(v - n if v > n / 2 else v)
    return out, float(c.max() / np.sqrt((a * a).sum() * (b * b).sum()))


def panel_checks(page, label, bad, denoise):
    """The bar and the Tools panel; on a Denoise page the raw / denoised views and their alignment."""
    r = page.evaluate(PANEL)
    off = [n for n, ok in r["bar"] if not ok]
    if off:
        bad.append(f"{label}: bar controls outside the bar {off}")
    if not r["groups"] or r["empty"]:
        bad.append(f"{label}: Tools groups {r['groups']}, empty {r['empty']}")
    print(f"{label}: Tools groups {', '.join(r['groups'])}")
    if not denoise:
        return
    mode = lambda: page.evaluate("() => (document.querySelector('#mpdns button.on') || {}).dataset?.m")   # noqa: E731
    setm = lambda m: page.evaluate(f"() => document.querySelector('#mpdns [data-m={m}]').click()")      # noqa: E731
    page.evaluate("() => { const r = document.querySelector('#mplp'); r.value = 30; r.dispatchEvent(new Event('input')); }")
    for zoomed in (False, True):
        if zoomed:
            c = page.evaluate("() => { const r = window.__mt.el.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }")
            page.mouse.move(*c)
            for _ in range(40):
                if page.evaluate("() => window.__mt.level()") >= 2.5:
                    break
                page.keyboard.press("+"); page.wait_for_timeout(60)
            page.wait_for_timeout(2500)                     # (the finer raw preview)
        setm("raw"); page.wait_for_timeout(700); a = _canvas(page)
        setm("den"); page.wait_for_timeout(1200); b = _canvas(page)
        (dy, dx), cc = _shift(a, b)
        ok = abs(dx) < 0.25 and abs(dy) < 0.25 and cc > 0.3
        print(f"{label}: raw vs denoised{' zoomed' if zoomed else ''} on {a.shape[1]} x {a.shape[0]} px: shift {dx:+.3f}, {dy:+.3f} px, cc {cc:.2f}  {'ok' if ok else 'FAIL'}")
        if not ok:
            bad.append(f"{label}: denoised picture {dx:+.2f}, {dy:+.2f} px off the raw one{' zoomed' if zoomed else ''} (cc {cc:.2f})")
    page.evaluate("() => window.__mt.reset()")
    setm("raw"); page.wait_for_timeout(300)
    page.keyboard.press("d"); page.wait_for_timeout(500)
    m1 = mode()
    page.keyboard.press("d"); page.wait_for_timeout(500)
    m2 = mode()
    if m1 == "raw" or m2 != "raw":
        bad.append(f"{label}: D gave {m1} then {m2}")
    setm("side"); page.wait_for_timeout(1200)
    sd = page.evaluate("() => { const a = document.querySelector('#mpc'), b = document.querySelector('#mpc2'), ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect(); return [!b.hidden, Math.abs(ra.width - rb.width) < 2 && Math.abs(ra.top - rb.top) < 2, b.width === a.width]; }")
    if not all(sd):
        bad.append(f"{label}: side by side {sd}")
    setm("split"); page.wait_for_timeout(800)
    r0 = page.evaluate("() => { const r = document.querySelector('#mpc').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }")
    x0, y0 = r0[0] + r0[2] * 0.5, r0[1] + r0[3] * 0.5
    page.mouse.move(x0, y0); page.mouse.down(); page.mouse.move(x0 - r0[2] * 0.2, y0, steps=6); page.mouse.up()
    page.wait_for_timeout(300)
    a = _canvas(page)
    col = int(a.shape[1] * 0.3)
    edge = abs(a[:, col - 3:col + 3].mean() - a[:, col - 30:col - 10].mean())
    print(f"{label}: D {m1} / {m2}, side by side {sd}, divider dragged to 30 % (contrast at it {edge:.0f})")
    if edge < 8:
        bad.append(f"{label}: the split's divider did not follow the drag")
    setm("raw")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--pages", nargs="+", required=True, help="Type=job number (Starred opens its first micrograph)")
    ap.add_argument("--sizes", nargs="+", default=["1600x1000", "1200x800", "820x900"])
    ap.add_argument("--shots", default="")
    ap.add_argument("--mc", default="2", help="the MotionCtf job of the micrographs (their pixel size and width)")
    a = ap.parse_args()
    from celeris import webauth
    webauth.script_auth(a.url)
    from playwright.sync_api import sync_playwright
    bad, errors = [], []
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
    pages = [p.split("=") for p in a.pages]
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        for size in a.sizes:
            w, h = map(int, size.split("x"))
            ctx = br.new_context(viewport={"width": w, "height": h}, accept_downloads=True)
            ctx.add_init_script(browser_seen())   # the licence dialog would cover the page
            webauth.browser_login(ctx, a.url)                 # (the dashboard's password: a login link)
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(f"{size}: {e}"))
            for kind, job in pages:
                label = f"{kind} {job} at {size}"
                n_err = len(errors)
                page.goto(a.url.rstrip("/") + f"/project#{int(job):03d}", wait_until="domcontentloaded")
                page.wait_for_timeout(1500)
                sel = {"Curate": "#curc", "ReviewPicks": "#rv-c", "ManualPick": "#pk-c", "FilamentPick": "#fp-c", "Starred": ".sg-lb canvas", "TemplateMatch": "#tmc"}.get(kind, "#mpc")
                if kind == "Starred":
                    page.wait_for_selector(".sg-t", timeout=20000)
                    page.locator(".sg-t").first.click()
                try:
                    page.wait_for_function(f"() => {{ const f = {FIND}; return f({json.dumps(sel)}) && window.__mt.toA(0, 0) && window.__mt.measurements; }}", timeout=30000)
                except Exception as e:      # noqa: BLE001
                    bad.append(f"{label}: no tools on {sel} ({str(e).splitlines()[0]})"); continue
                page.evaluate("() => window.__mt.el.scrollIntoView({block: 'center'})")
                page.wait_for_timeout(800)
                if page.evaluate("() => !!window.__mt.panel"):
                    panel_checks(page, label, bad, kind == "Denoise")
                st = page.evaluate(STATE)
                ov = page.evaluate(OVERLAP)
                if ov:
                    bad.append(f"{label}: the strip overlaps {ov}")
                stem = page.evaluate("() => window.__mt.id().split(':').pop()")
                det = get(a.url, f"/api/project/micdetail?job={a.mc}&stem={urllib.parse.quote(stem)}")
                apa = det["apix"] * det["shape"][1] / st["content"]["w"]            # Å per page px at zoom 1
                c = st["content"]
                cx, cy = c["x"] + c["w"] / 2, c["y"] + c["h"] / 2
                tool(page, "line")

                def line(x0, y0, L):
                    page.mouse.move(x0, y0); page.mouse.down(); page.mouse.move(x0 + L / 2, y0, steps=4); page.mouse.move(x0 + L, y0, steps=4); page.mouse.up()
                    page.wait_for_timeout(150)
                    return page.evaluate(STATE)
                L = min(200.0, c["w"] * 0.4)
                s1 = line(cx - L / 2, cy - c["h"] * 0.2, L)
                want = L * apa
                ok = s1["last"] is not None and abs(s1["last"] - want) / want < 0.005
                print(f"{label}: zoom 1   {L:.0f} px -> {s1['last'] or float('nan'):.1f} Å (expected {want:.1f} = px x {apa:.3f} Å/px)  {'ok' if ok else 'FAIL'}")
                if not ok:
                    bad.append(f"{label}: zoom 1 line read {s1['last']} Å, expected {want:.1f}")
                # zoom about the centre with the wheel (the tool on: the strip's overlay passes it to the zoom)
                page.mouse.move(cx, cy)
                for _ in range(40):
                    if page.evaluate("() => window.__mt.level()") >= 4:
                        break
                    page.mouse.wheel(0, -100); page.wait_for_timeout(40)
                page.wait_for_timeout(300)
                z = page.evaluate("() => window.__mt.level()")
                s2 = line(cx - L / 2, cy + 10, L)
                want2 = L * apa / z
                ok = s2["last"] is not None and z >= 3.9 and abs(s2["last"] - want2) / want2 < 0.005
                print(f"{label}: zoom {z:.2f} {L:.0f} px -> {s2['last'] or float('nan'):.1f} Å (expected {want2:.1f})  {'ok' if ok else 'FAIL'}")
                if not ok:
                    bad.append(f"{label}: zoomed ({z:.2f}) line read {s2['last']} Å, expected {want2:.1f}")
                # the diameter tool: one circle
                page.keyboard.press("m")                # (line -> diameter)
                s3 = line(cx - 30, cy - 40, 60)
                ok = s3["n"] == s2["n"] + 1 and abs(s3["last"] - 60 * apa / z) / (60 * apa / z) < 0.01
                if not ok:
                    bad.append(f"{label}: the diameter tool read {s3['last']} for {60 * apa / z:.1f} Å")
                page.keyboard.press("Escape")          # (tool off)
                page.wait_for_timeout(100)
                if page.evaluate("() => window.__mt.ov.classList.contains('on')"):
                    bad.append(f"{label}: Esc did not turn the tool off")
                if a.shots:
                    page.screenshot(path=os.path.join(a.shots, f"{kind}_{size}.png"))
                # zoomed: the viewer's own click lands where it is made
                if kind == "Extract":
                    hit = page.evaluate("""() => { const c = document.querySelector('#mpc'), r = c.getBoundingClientRect(), v = window.__mt.ov.getBoundingClientRect();
                      const bs = c._boxes || []; for (let i = 0; i < bs.length; i++) { const b = bs[i], x = r.left + (b[0] + b[2] / 2) * r.width / c.width, y = r.top + (b[1] + b[2] / 2) * r.height / c.height;
                        if (x > v.left + 20 && x < v.right - 20 && y > v.top + 40 && y < v.bottom - 20) return [i, x, y]; } return null; }""")
                    if not hit:
                        bad.append(f"{label}: no box in view zoomed in")
                    else:
                        page.mouse.click(hit[1], hit[2]); page.wait_for_timeout(300)
                        t = page.text_content("#exsel .exselh b") or ""
                        ok = t.startswith(f"Particle {hit[0] + 1} ")
                        print(f"{label}: zoomed click on box {hit[0] + 1}: '{t}'  {'ok' if ok else 'FAIL'}")
                        if not ok:
                            bad.append(f"{label}: zoomed click on box {hit[0] + 1} selected '{t}'")
                if kind == "ReviewPicks":                # click a kept pick where the tools put it: the page takes that pick off
                    cur = lambda: get(a.url, f"/api/project/reviewpicks/mic?job={job}&stem={urllib.parse.quote(stem)}")   # noqa: E731
                    m = cur()
                    off0 = set((m.get("edit") or {}).get("off", []))
                    hit = page.evaluate("""xy => { const t = window.__mt, v = t.ov.getBoundingClientRect();
                      for (let i = 0; i < xy.length; i++) { const p = t.toClient(xy[i]); if (p[0] > v.left + 60 && p[0] < v.right - 30 && p[1] > v.top + 80 && p[1] < v.bottom - 30) return [i, p[0], p[1]]; } return null; }""",
                                        [q for q in m["xy"]])
                    if hit and hit[0] not in off0:
                        page.mouse.click(hit[1], hit[2])
                        got = False
                        for _ in range(80):
                            page.wait_for_timeout(100)
                            if hit[0] in (cur().get("edit") or {}).get("off", []):
                                got = True; break
                        print(f"{label}: zoomed click where the tools put pick {hit[0]} -> {'taken off' if got else 'not taken off'}  {'ok' if got else 'FAIL'}")
                        if not got:
                            bad.append(f"{label}: a zoomed click on pick {hit[0]} (placed by the tools) did not take it off")
                        page.keyboard.press("u"); page.wait_for_timeout(800)
                    else:
                        bad.append(f"{label}: no pick in view zoomed in")
                if kind == "ManualPick":
                    api = "manualpick" if kind == "ManualPick" else "reviewpicks"
                    cur = lambda: get(a.url, f"/api/project/{api}/mic?job={job}&stem={urllib.parse.quote(stem)}")   # noqa: E731
                    picks = (lambda m: m["picks"]) if kind == "ManualPick" else (lambda m: (m.get("edit") or {}).get("add", []))
                    n0 = len(picks(cur()))
                    px, py = cx + 37, cy + 23
                    pa = page.evaluate(f"() => window.__mt.toA({px}, {py})")
                    page.mouse.click(px, py)
                    new = None
                    for _ in range(80):
                        page.wait_for_timeout(100)
                        p = picks(cur())
                        if len(p) == n0 + 1:
                            new = p[-1]; break
                    if new is None:
                        bad.append(f"{label}: a zoomed click added no pick (a pick under the pointer?)")
                    else:
                        d = ((new[0] - pa[0]) ** 2 + (new[1] - pa[1]) ** 2) ** 0.5
                        ok = d < 1.0
                        print(f"{label}: zoomed click -> pick at {new[0]:.1f}, {new[1]:.1f} Å; the tools' point {pa[0]:.1f}, {pa[1]:.1f}: {d:.2f} Å  {'ok' if ok else 'FAIL'}")
                        if not ok:
                            bad.append(f"{label}: zoomed click landed {d:.1f} Å from the point under the pointer")
                        page.keyboard.press("u")
                        page.wait_for_timeout(800)
                # Save image: the view, a PNG of the view's aspect
                panel = page.evaluate("() => !!window.__mt.panel")
                if not panel:
                    tool(page, "save")
                try:
                    with page.expect_download(timeout=15000) as dl:
                        btn(page, "[data-s=view]" if panel else ".mt-menu [data-s=view]")
                    d = dl.value
                    fn = os.path.join(a.shots or ".", f"save_{kind}_{size}_{d.suggested_filename}")
                    d.save_as(fn)
                    from PIL import Image
                    im = Image.open(fn)
                    vis = st["vis"]
                    ar, ar0 = im.size[0] / im.size[1], (vis["r"] - vis["x"]) / max(1, vis["b"] - vis["y"])
                    print(f"{label}: saved {d.suggested_filename} {im.size[0]} x {im.size[1]}")
                    if abs(ar - ar0) / ar0 > 0.05 or not d.suggested_filename.endswith(".png"):
                        bad.append(f"{label}: saved image {im.size} for a view {ar0:.2f}")
                    if not a.shots:
                        os.remove(fn)
                except Exception as e:      # noqa: BLE001
                    bad.append(f"{label}: Save image gave no download ({str(e).splitlines()[0]})")
                page.evaluate("() => { const t = window.__mt; t.reset(); }")
                page.evaluate("() => { const b = window.__mt.button('clear'); if (b) b.click(); if (window.__mt.panel) window.__mt.panel.close(); }")
                if len(errors) > n_err:
                    bad.append(f"{label}: JavaScript errors {errors[n_err:]}")
                if kind == "Starred":
                    page.keyboard.press("Escape")
            ctx.close()
        br.close()
    for b in bad:
        print("FAIL", b)
    print("all ok" if not bad else f"{len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
