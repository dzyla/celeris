# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Review picks page (web/review.js) as a workspace: nothing cut, at any window size, in a real browser.

    python scripts/review_layout.py --url http://127.0.0.1:8765 --job 201 [--sizes 2576x980 1280x720 ...]
        [--browsers chromium firefox] [--chromium PATH] [--shots DIR] [--drive]

For each window size (WxH or WxH@scale: 2061x784@1.25 = 2576x980 at a browser zoom of 125 %) it opens the job and fails
(exit 1) when the page or the job area scrolls, when the micrograph, Prev, Next, Next not seen, Reject, Finish / Reopen
or the number seen are not wholly in the window (with the side panel shown and hidden), when the panel scrolls sideways,
or on a JavaScript error. It then clicks a known pick and checks that the server got that pick (at every size, and
zoomed with the wheel on it): the picks stay on their particles. That click is undone.

The micrograph opened is the first with a picture and an isolated pick. It writes to the job's review (a click and its
undo, the micrographs it looks at are marked seen), so point it at a copy of a project, not at someone's review.

--drive also goes through the gestures once, at the first size, on the same micrograph: box, eraser, restore, add, reject,
keys, both thresholds, list filters, panel, finish and reopen. It leaves the edits it makes in the job's review.
Needs python playwright (--chromium: a browser binary of its own, e.g. a headless shell).
"""
import argparse
import json
import time
import sys
import urllib.parse
import urllib.request

from celeris import terms as _terms
# the browser has acknowledged the current licence terms, as a user does once (web/terms.js, localStorage)
TERMS_SEEN = _terms.browser_seen()   # the licence dialog (web/terms.js) acknowledged in the checking browser

BOXES = {"micrograph": "#rv-c", "Prev": "#rv-prev", "Next": "#rv-nextm", "Next not seen": "#rv-unseen", "Reject": "#rv-reject",
         "Finish": "#rv-done, #rv-reopen", "seen": "#rv-seen", "caption": ".rv-cap"}
CHECK = r"""boxes => {
  const de = document.documentElement, main = document.querySelector('#main'), side = document.querySelector('.rv-side');
  const out = {vw: innerWidth, vh: innerHeight, page: [de.scrollWidth - de.clientWidth, de.scrollHeight - de.clientHeight],
               main: main ? [main.scrollWidth - main.clientWidth, main.scrollHeight - main.clientHeight] : [0, 0],
               side: side && side.offsetParent ? side.scrollWidth - side.clientWidth : 0, boxes: {}};
  for (const [name, sel] of Object.entries(boxes)) {
    const e = document.querySelector(sel);
    if (!e) { out.boxes[name] = null; continue; }
    const r = e.getBoundingClientRect();
    out.boxes[name] = [r.left, r.top, r.right, r.bottom].map(x => Math.round(x * 10) / 10);
  }
  const c = document.querySelector('#rv-c'), w = document.querySelector('#rv-wrap');
  out.canvas = [c.clientWidth, c.clientHeight, c.width, c.height, w.clientWidth, w.clientHeight];
  return out;
}"""
CANVAS = """() => { const r = document.querySelector('#rv-c').getBoundingClientRect();
  return {left: r.left, top: r.top, width: r.width, height: r.height}; }"""


def get(url, path):
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=60) as f:
        return json.load(f)


def post(url, path, body):
    q = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=60) as f:
        return json.load(f)


def problems(res, label):
    out = []
    if res["page"][0] > 0 or res["page"][1] > 0:
        out.append(f"{label}: the page scrolls by {res['page']}")
    if res["main"][0] > 0 or res["main"][1] > 0:
        out.append(f"{label}: the job area scrolls by {res['main']}")
    if res["side"] > 0:
        out.append(f"{label}: the side panel scrolls sideways by {res['side']}")
    for name, b in res["boxes"].items():
        if b is None:
            out.append(f"{label}: no {name}")
        elif b[0] < -0.5 or b[1] < -0.5 or b[2] > res["vw"] + 0.5 or b[3] > res["vh"] + 0.5 or b[2] <= b[0] or b[3] <= b[1]:
            out.append(f"{label}: {name} {b} is not inside {res['vw']}x{res['vh']}")
    return out


def known_pick(url, job):
    """A micrograph whose picture loads, and a kept pick of it with no other candidate within a diameter."""
    st = get(url, f"/api/project/reviewpicks/state?job={job}")
    d = st["diameter_a"]
    for row in sorted(st["mics"], key=lambda r: -r["picks"]):
        if row["reject"]:
            continue
        q = urllib.parse.quote(row["stem"])
        try:
            urllib.request.urlopen(url.rstrip("/") + f"/api/project/micraw.png?job={job}&stem={q}", timeout=60).read(1)
        except Exception:                     # noqa: BLE001 - no picture: the next
            continue
        m = get(url, f"/api/project/reviewpicks/mic?job={job}&stem={q}")
        off = set((m["edit"] or {}).get("off", ()))
        th = m["edit"].get("th", st["threshold"]) if m["edit"] else st["threshold"]
        kept = [i for i, s in enumerate(m["score"]) if i not in off and m["elig"][i] and s is not None and (th is None and m["keep0"][i] or th is not None and s >= th)]
        xy = m["xy"]
        for i in kept:
            if 0.2 * m["shape"][1] * m["apix"] < xy[i][0] < 0.8 * m["shape"][1] * m["apix"] and all(k == i or (xy[k][0] - xy[i][0]) ** 2 + (xy[k][1] - xy[i][1]) ** 2 > d * d for k in range(len(xy))):
                return row["stem"], i, xy[i], m
    sys.exit("no micrograph with a picture and an isolated pick")


def css_of(page, xy, m):
    """The pick's place on the screen at zoom 1 (image px = (x / apix + 0.5) / bin; the canvas shows the whole image)."""
    r = page.evaluate(CANVAS)
    H, W = m["shape"][0] // m["bin"], m["shape"][1] // m["bin"]
    u, v = (xy[0] / m["apix"] + 0.5) / m["bin"], (xy[1] / m["apix"] + 0.5) / m["bin"]
    return r["left"] + u * r["width"] / W, r["top"] + v * r["height"] / H


def edit_of(url, job, stem):
    return get(url, f"/api/project/reviewpicks/mic?job={job}&stem={urllib.parse.quote(stem)}")["edit"] or {}


def settled(page, url, job, stem, i, off, s=8.0):
    """Wait for the server to hold pick i off / on (saves are debounced, a busy machine takes its time); False if it never does."""
    t0 = time.time()
    while time.time() - t0 < s:
        if (i in edit_of(url, job, stem).get("off", [])) == off:
            return True
        page.wait_for_timeout(100)
    return False


def click_test(page, url, job, stem, i, xy, m, label):
    """Click the pick at zoom 1, then again zoomed in on it with the wheel: each time the server has that pick off."""
    out = []
    page.keyboard.press("0")
    page.wait_for_timeout(100)
    x, y = css_of(page, xy, m)
    page.mouse.click(x, y)
    if not settled(page, url, job, stem, i, True):
        out.append(f"{label}: a click on pick {i} at zoom 1 did not remove it")
    page.keyboard.press("u")
    if not settled(page, url, job, stem, i, False):
        out.append(f"{label}: undo did not bring pick {i} back")
    page.mouse.move(x, y)
    for _ in range(5):
        page.mouse.wheel(0, -100)
        page.wait_for_timeout(30)
    page.mouse.click(x, y)                 # the wheel zooms about the pointer: the pick is still under it
    if not settled(page, url, job, stem, i, True):
        out.append(f"{label}: a click on pick {i} zoomed in did not remove it")
    page.keyboard.press("u")
    settled(page, url, job, stem, i, False)
    page.keyboard.press("0")
    return out


def drive(page, url, job, stem, i, xy, m):
    """Every gesture once, checked against what the server stored."""
    bad = []

    def ok(cond, what):
        print(("  ok   " if cond else "  FAIL ") + what)
        if not cond:
            bad.append("drive: " + what)
    E = lambda: edit_of(url, job, stem)    # noqa: E731

    def soon(cond, what, s=8.0):             # a save takes its time on a busy machine
        t0 = time.time()
        while not cond() and time.time() - t0 < s:
            page.wait_for_timeout(100)
        ok(cond(), what)
    r = page.evaluate(CANVAS)
    x, y = css_of(page, xy, m)
    page.locator("#rv-c").focus()
    # add, on empty space near a corner of the micrograph, and remove it by clicking it
    n0 = len(E().get("add", []))
    free = (r["left"] + 3, r["top"] + 3)
    page.mouse.click(*free)
    soon(lambda: len(E().get("add", [])) == n0 + 1, "click on empty space adds a pick")
    page.mouse.click(*free)
    soon(lambda: len(E().get("add", [])) == n0, "click on an added pick removes it")
    # a pick: off, and back
    page.mouse.click(x, y)
    soon(lambda: i in E().get("off", []), "click on a pick removes it")
    page.mouse.click(x, y)
    soon(lambda: i not in E().get("off", []), "click on its cross restores it")
    # a slow save must not land after a later one: the first request held back 1.5 s, a click, then its undo
    page.evaluate("""() => { const f = window.fetch; let n = 0; window.__f = f; window.__held = 0;
      window.fetch = async (u, o) => { if (String(u).includes('/edit') && n++ === 0) { window.__held = 1; await new Promise(r => setTimeout(r, 1500)); } return f(u, o); }; }""")
    page.mouse.click(x, y)
    page.wait_for_timeout(600)
    held = page.evaluate("() => window.__held")
    page.keyboard.press("u")
    page.wait_for_timeout(3500)
    ok(held == 1 and i not in E().get("off", []), "a slow save does not overwrite the later undo")
    page.evaluate("() => { window.fetch = window.__f; }")
    # Shift-drag box
    d = 60
    page.keyboard.down("Shift")
    page.mouse.move(x - d, y - d)
    page.mouse.down()
    page.mouse.move(x + d, y + d, steps=4)
    page.mouse.up()
    page.keyboard.up("Shift")
    soon(lambda: i in E().get("off", []), "Shift-drag box removes the pick inside")
    page.keyboard.press("u")
    soon(lambda: i not in E().get("off", []), "U undoes the box")
    # eraser
    page.keyboard.press("e")
    ok(page.locator("#rv-brush").inner_text().startswith("Eraser on"), "E: eraser on")
    page.mouse.move(x - 10, y)
    page.mouse.down()
    page.mouse.move(x + 10, y, steps=3)
    page.mouse.up()
    soon(lambda: i in E().get("off", []), "eraser drag removes the pick")
    page.keyboard.press("Escape")
    ok(page.locator("#rv-brush").inner_text() == "Eraser (E)", "Esc: eraser off")
    page.keyboard.press("Control+z")
    soon(lambda: i not in E().get("off", []), "Ctrl Z undoes the eraser")
    # pictures: hold Space, H, C, low-pass
    grab = lambda: page.evaluate("() => { const c = document.querySelector('#rv-c'); return c.toDataURL('image/jpeg', 0.5).length + ':' + c.toDataURL('image/png').slice(-400); }")   # noqa: E731
    a = grab()
    page.keyboard.down(" ")
    page.wait_for_timeout(120)
    b = grab()
    page.keyboard.up(" ")
    page.wait_for_timeout(120)
    ok(a != b and grab() == a, "Space held hides the picks, let go they are back")
    page.keyboard.press("h")
    page.wait_for_timeout(100)
    ok(not page.locator("#rv-show").is_checked(), "H hides the picks")
    page.keyboard.press("h")
    page.keyboard.press("c")
    page.wait_for_timeout(100)
    ok(grab() != a, "C shows the candidates below the threshold")
    page.keyboard.press("c")
    # loupe
    page.keyboard.press("l")
    page.mouse.move(x, y)
    page.wait_for_timeout(120)
    ok(page.evaluate("() => getComputedStyle(document.querySelector('#rv-lpc')).display") == "block", "L: the loupe follows the pointer")
    page.keyboard.press("l")
    # help
    page.keyboard.press("?")
    ok(page.locator("#rv-help").is_visible(), "? opens the keys")
    page.keyboard.press("Escape")
    ok(not page.locator("#rv-help").is_visible(), "Esc closes them")
    # outlines
    page.locator("#rv-look summary").click()
    page.locator("#rv-pr").fill("0.5")
    ok(json.loads(page.evaluate("() => localStorage.getItem('celeris-rv-look')"))["r"] == 0.5, "circle size is kept")
    page.locator("#rv-pr").fill("1")
    page.locator("#rv-look summary").click()               # closes it (a click on the header line could open the
    #                                                        sample drawer, whose dialog then takes every key)
    ok(not page.evaluate("() => !!document.querySelector('dialog[open]')"), "no dialog left open")
    # thresholds
    st0 = get(url, f"/api/project/reviewpicks/state?job={job}")
    page.keyboard.press("]")
    soon(lambda: E().get("th") is not None, "] gives this micrograph its own threshold")
    ok(page.locator("#rv-tmx").count() == 1, "the link back to every micrograph's shows")
    page.locator("#rv-tmx").click()
    soon(lambda: E().get("th") is None, "use every micrograph's: its own threshold goes")
    page.evaluate("v => { const s = document.querySelector('#rv-tm'); s.value = v; s.dispatchEvent(new Event('input', {bubbles: true})); s.dispatchEvent(new Event('change', {bubbles: true})); }", st0["score_lo"] + 0.3 * (st0["score_hi"] - st0["score_lo"]))
    soon(lambda: abs(E().get("th", -1) - (st0["score_lo"] + 0.3 * (st0["score_hi"] - st0["score_lo"]))) < 0.01, "This micrograph slider is saved")
    page.locator("#rv-tmx").click()
    page.wait_for_timeout(600)
    page.evaluate("v => { const s = document.querySelector('#rv-tg'); s.value = v; s.dispatchEvent(new Event('input', {bubbles: true})); s.dispatchEvent(new Event('change', {bubbles: true})); }", (st0["threshold"] or st0["input_threshold"] or 0) + 0.01)
    page.wait_for_timeout(1000)
    t1 = get(url, f"/api/project/reviewpicks/state?job={job}")["threshold"]
    ok(t1 is not None and abs(t1 - ((st0["threshold"] or st0["input_threshold"] or 0) + 0.01)) < 0.01, "All micrographs slider is saved")
    post(url, "/api/project/reviewpicks/threshold", dict(job=job, threshold=st0["threshold"]))
    # navigation
    pos = lambda: page.locator("#rv-pos").inner_text()     # noqa: E731
    p0 = pos()
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(500)
    p1 = pos()
    ok(p1 != p0, f"→ next micrograph ({p0} -> {p1})")
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(500)
    ok(pos() == p0, "← back")
    page.locator("#rv-reject").click()
    soon(lambda: E().get("reject") is True, "Reject button rejects")
    page.keyboard.press("x")
    soon(lambda: not E().get("reject"), "X takes it back (keys work right after a click on the button)")
    # list filters: what each shows; a row opens its micrograph
    n = len(get(url, f"/api/project/reviewpicks/state?job={job}")["mics"])
    for f in ("new", "edited", "rej", "few", "all"):
        page.locator(f'#rv-filt button[data-f="{f}"]').click()
        page.wait_for_timeout(120)
        ok(page.locator("#rv-filt button.on").get_attribute("data-f") == f, f"list filter {f}: {page.locator('#rv-lcount').inner_text()} of {n}")
    row = page.locator(".rv-row[data-i]").nth(2)
    want = int(row.get_attribute("data-i")) + 1
    row.click()
    page.wait_for_timeout(500)
    ok(pos().startswith(f"{want} of"), "a list row opens its micrograph")
    # Enter: the next one not seen
    seen0 = page.locator("#rv-seen").inner_text()
    page.locator("#rv-c").focus()
    page.keyboard.press("Enter")
    page.wait_for_timeout(700)
    ok(page.locator("#rv-seen").inner_text() != seen0 or seen0.split(" / ")[0] == seen0.split(" / ")[1].split()[0], f"Enter: next not seen ({seen0} -> {page.locator('#rv-seen').inner_text()})")
    # panel
    page.keyboard.press("p")
    page.wait_for_timeout(300)
    ok(not page.locator(".rv-side").is_visible() and page.locator("#rv-barfin #rv-done").is_visible(), "P hides the panel, Finish moves to the controls")
    page.keyboard.press("p")
    page.wait_for_timeout(300)
    ok(page.locator(".rv-side").is_visible(), "P shows the panel")
    # details and back
    page.locator("#rv-more").click()
    page.wait_for_timeout(200)
    ok(page.locator(".tabs").is_visible() and not page.locator("#rv-c").is_visible(), "Details shows the page's other parts")
    page.locator("#rv-more").click()
    page.wait_for_timeout(300)
    ok(page.locator("#rv-c").is_visible() and not page.locator(".tabs").is_visible(), "and back")
    # finish, read only, reopen; on the known micrograph (Enter may have gone to one without a picture)
    k = [r["stem"] for r in get(url, f"/api/project/reviewpicks/state?job={job}")["mics"]].index(stem) + 1
    page.evaluate("v => { const s = document.querySelector('#rv-nav'); s.value = v; s.dispatchEvent(new Event('change', {bubbles: true})); }", k)
    page.wait_for_function("s => document.querySelector('#rv-stem').textContent === s", arg=stem)
    page.wait_for_timeout(1200)
    page.locator("#rv-done").click()
    page.locator("dialog button[value=yes]").click()
    page.wait_for_selector("#rv-reopen", timeout=60000)
    page.wait_for_timeout(1500)
    ok(get(url, f"/api/project/reviewpicks/state?job={job}")["status"] == "finished", "Finish: the job is finished")
    ok(page.locator("#rv-ro").is_visible() and page.locator("#rv-reject").is_disabled(), "finished: read only, Reject off")
    res = page.evaluate(CHECK, {**BOXES, "Finish": "#rv-reopen"})
    bad += problems({**res, "boxes": {k: v for k, v in res["boxes"].items() if k != "Reject"}}, "finished")
    x, y = css_of(page, xy, m)
    before = E()
    page.mouse.click(x, y)
    page.wait_for_timeout(500)
    ok(E() == before and "Reopen" in page.locator("#rv-err").inner_text(), "finished: a click changes nothing, says why")
    page.locator("#rv-reopen").click()
    page.wait_for_selector("#rv-done", timeout=30000)
    page.wait_for_timeout(1000)
    ok(get(url, f"/api/project/reviewpicks/state?job={job}")["status"] == "waiting", "Reopen: waiting again")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--job", required=True, help="the ReviewPicks job's number")
    ap.add_argument("--sizes", nargs="*", default=["2576x980", "1920x1080", "1440x900", "1280x720", "1100x700", "700x800", "2061x784@1.25", "1280x720@1.5"])
    ap.add_argument("--browsers", nargs="*", default=["chromium"])
    ap.add_argument("--chromium", default="", help="path of a chromium binary")
    ap.add_argument("--shots", default="", help="folder for screenshots")
    ap.add_argument("--drive", action="store_true", help="also every gesture once (writes to the job's review)")
    a = ap.parse_args(argv)
    from celeris import webauth
    webauth.script_auth(a.url)
    from playwright.sync_api import sync_playwright
    stem, i, xy, m = known_pick(a.url, a.job)
    print(f"micrograph {stem}, pick {i} at {xy}")
    bad = 0
    with sync_playwright() as pw:
        for bname in a.browsers:
            kw = dict(executable_path=a.chromium) if bname == "chromium" and a.chromium else {}
            browser = getattr(pw, bname).launch(**kw)
            for n, size in enumerate(a.sizes):
                dim, _, sc = size.partition("@")
                w, h = (int(x) for x in dim.split("x"))
                opts = dict(viewport=dict(width=w, height=h))
                if bname != "firefox" or float(sc or 1) == 1:      # Firefox takes no scale factor from playwright
                    opts["device_scale_factor"] = float(sc or 1)
                ctx = browser.new_context(**opts)
                ctx.add_init_script(TERMS_SEEN)                       # the licence dialog (web/terms.js) would cover the page
                webauth.browser_login(ctx, a.url)                 # (the dashboard's password: a login link)
                page = ctx.new_page()
                errs = []
                page.on("pageerror", lambda e: errs.append(str(e)))
                page.on("console", lambda c: errs.append(c.text) if c.type == "error" and "Failed to load resource" not in c.text else None)
                page.add_init_script(f"try {{ localStorage.setItem('celeris-rv-' + {json.dumps(get(a.url, f'/api/project/reviewpicks/state?job={a.job}')['job'])}, {json.dumps(stem)}); }} catch (e) {{}}")
                page.goto(a.url.rstrip("/") + f"/project#{a.job}", wait_until="domcontentloaded")
                page.wait_for_selector("#rv-c", timeout=30000)
                page.wait_for_function("s => document.querySelector('#rv-stem') && document.querySelector('#rv-stem').textContent === s && document.querySelector('#rv-c').width > 300", arg=stem, timeout=30000)
                page.wait_for_timeout(1200)
                tag = f"{bname} {size}"
                probs = problems(page.evaluate(CHECK, BOXES), "panel")
                res = page.evaluate(CHECK, BOXES)
                if a.shots:
                    import os
                    os.makedirs(a.shots, exist_ok=True)
                    page.screenshot(path=f"{a.shots}/{bname}_{size}.png")
                probs += click_test(page, a.url, a.job, stem, i, xy, m, "panel")
                page.keyboard.press("p")
                page.wait_for_timeout(500)
                res2 = page.evaluate(CHECK, BOXES)
                probs += problems(res2, "no panel")
                probs += click_test(page, a.url, a.job, stem, i, xy, m, "no panel")
                if a.shots:
                    page.screenshot(path=f"{a.shots}/{bname}_{size}_nopanel.png")
                page.keyboard.press("p")
                page.wait_for_timeout(300)
                if page.locator("#railfold").is_visible():          # the rail folded: the room goes to the micrograph
                    page.locator("#railfold").click()
                    page.wait_for_timeout(500)
                    res3 = page.evaluate(CHECK, BOXES)
                    probs += problems(res3, "rail folded")
                    if res3["canvas"][0] < res["canvas"][0]:
                        probs.append(f"rail folded: the micrograph shrank, {res['canvas'][0]} -> {res3['canvas'][0]} px wide")
                    probs += click_test(page, a.url, a.job, stem, i, xy, m, "rail folded")
                    page.locator("#railgrip .railopen").click()
                    page.wait_for_timeout(500)
                if a.drive and n == 0:
                    probs += drive(page, a.url, a.job, stem, i, xy, m)
                probs += [f"js: {e[:200]}" for e in errs]
                print(("FAIL " if probs else "ok   ") + f"{tag}: micrograph {res['canvas'][0]}x{res['canvas'][1]} of a {res['canvas'][4]}x{res['canvas'][5]} box, without the panel {res2['canvas'][0]}x{res2['canvas'][1]}"
                      + "".join("\n     " + p for p in probs))
                bad += bool(probs)
                ctx.close()
            browser.close()
    print(f"{bad} size(s) with problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
