# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard keeps the page the user is on while jobs land behind it, in a real browser.

    python scripts/dashboard_keep.py --url http://127.0.0.1:8883 --review 004 --pick 003 --map 005 [--chromium PATH]
        [--shots DIR]

On a copy of a project (it adds jobs, queues a Create mask job and writes the review's view state), with a finished
picking job (--pick), a waiting Review picks job on it (--review) and a finished map job (--map). For each page it
marks the page's DOM node, adds a job through the API (the job list's poll sees it), waits for two polls and fails
(exit 1) when the page was drawn again or lost what the user did:

  1. a job page (the picking job's micrograph panel): the same .jpage node, scroll kept;
  2. the Review picks workspace: the same node and canvas, its zoom and micrograph unchanged;
  3. a New job form (Create mask) with typed values: the same form node, the values as typed;
  4. the draft: the form left for a job page, the page reloaded: "Draft: Create mask (not queued)" in the Queue, Open
     gives every value back; Add to the queue removes the draft, and the queued job stays in the job list at every poll;
  5. the mask editor (from the form and from the map job's page): Back without changes closes at once, with a change it
     asks (Stay keeps it open, Esc + Leave closes), the page under it the same node, no preview asked for after it closed.

Also fails on a JavaScript error. Needs python playwright (--chromium: a browser binary of its own).
"""
import argparse
import json
import sys
import time
import urllib.request
from celeris.terms import browser_seen  # noqa: E402 - the licence dialog's acknowledgement in a checking browser

FAIL = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAIL.append(what)


def post(url, path, body):
    q = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=60) as f:
        return json.load(f)


def get(url, path):
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=60) as f:
        return json.load(f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--review", required=True)
    ap.add_argument("--pick", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--chromium", default="")
    ap.add_argument("--shots", default="")
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright

    from celeris import webauth
    url = a.url.rstrip("/")
    webauth.script_auth(url)                         # (every dashboard has a password: webauth.py)
    jobs = {j["name"][:3]: j for j in get(url, "/api/project")["jobs"]}
    rv, pk, mp = (jobs[x[:3]]["name"] for x in (a.review, a.pick, a.map))
    errors, polls, previews = [], [0], [0]

    def landing(kind):
        """A job added behind the page: an Extract queued on the review (it waits for it: the queue is busy, the list
        polls every 4 s), then Review picks jobs on the picking job (waiting)."""
        if kind == 0:
            try:
                return post(url, "/api/project/new", {"type": "Extract", "inputs": {"picks": rv}, "settings": {"particle_a": 60}, "label": "landed"})["job"]
            except Exception as e:                      # noqa: BLE001
                print("  (Extract refused:", e, "- a Review picks job instead)")
        return post(url, "/api/project/new", {"type": "ReviewPicks", "inputs": {"picks": pk}, "settings": {}, "label": f"landed{kind}"})["job"]

    with sync_playwright() as p:
        b = p.chromium.launch(**({"executable_path": a.chromium} if a.chromium else {}), args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
        ctx = b.new_context(viewport={"width": 1600, "height": 1000})
        ctx.add_init_script(browser_seen())   # the licence dialog would cover the page
        webauth.browser_login(ctx, url)
        pg = ctx.new_page()
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" and "favicon" not in m.text else None)
        pg.on("response", lambda r: polls.__setitem__(0, polls[0] + 1) if r.url.split("?")[0].endswith("/api/project") else None)
        pg.on("request", lambda r: previews.__setitem__(0, previews[0] + 1) if "/maskedit/preview" in r.url else None)

        def two_polls(job_hint):
            n0, t0 = polls[0], time.time()
            while polls[0] < n0 + 2 and time.time() - t0 < 60:
                pg.wait_for_timeout(250)
            pg.wait_for_timeout(1200)                       # what a poll would draw, drawn
            check(polls[0] >= n0 + 2, f"two polls of the job list after {job_hint} landed ({polls[0] - n0} seen)")
            check(pg.evaluate("n => !!document.querySelector(`#list .job[data-n=\"${n}\"]`)", job_hint), f"{job_hint} in the job list")

        def mark(sel):
            return pg.evaluate("s => { const e = document.querySelector(s); if (!e) return false; window.__keep = e; return true; }", sel)

        def same(sel):
            return pg.evaluate("s => window.__keep && document.querySelector(s) === window.__keep && window.__keep.isConnected", sel)

        pg.goto(url + "/project#" + pk[:3])
        pg.wait_for_selector("#stage .hero, #stage canvas, #stage img", timeout=30000)
        pg.wait_for_timeout(1500)
        # ---------------------------------------------------------------- 1. a job page
        check(mark(".jpage"), "job page drawn")
        pg.evaluate("() => { const m = document.querySelector('#main'); m.scrollTop = 120; window.__st = m.scrollTop; }")
        j1 = landing(0)
        two_polls(j1)
        check(same(".jpage"), "job page: the same DOM node after a job landed")
        check(pg.evaluate("() => document.querySelector('#main').scrollTop === window.__st"), "job page: scroll kept")
        # ---------------------------------------------------------------- 2. the review workspace
        pg.evaluate("n => document.querySelector(`#list .job[data-n=\"${n}\"]`).click()", rv)
        pg.wait_for_selector("#rv-c", timeout=30000)
        pg.wait_for_function("() => document.querySelector('#rv-stem') && document.querySelector('#rv-stem').textContent.trim()", timeout=30000)
        pg.wait_for_timeout(800)
        pg.evaluate("() => document.activeElement && document.activeElement.blur && document.activeElement.blur()")
        pg.keyboard.press("+")
        pg.keyboard.press("+")
        pg.wait_for_timeout(300)
        zoom = pg.inner_text("#rv-zoom")
        stem = pg.inner_text("#rv-stem")
        check("zoom" in zoom, f"review: zoomed in ({zoom!r})")
        check(mark(".jpage.rvws") and pg.evaluate("() => (window.__cv = document.querySelector('#rv-c'), true)"), "review workspace drawn")
        j2 = landing(1)
        two_polls(j2)
        check(same(".jpage.rvws") and pg.evaluate("() => document.querySelector('#rv-c') === window.__cv"), "review: the same workspace and canvas after a job landed")
        check(pg.inner_text("#rv-zoom") == zoom and pg.inner_text("#rv-stem") == stem, f"review: zoom and micrograph kept ({pg.inner_text('#rv-zoom')!r}, {pg.inner_text('#rv-stem')!r})")
        # ---------------------------------------------------------------- 3. a New job form with typed values
        pg.click("#newjob")
        pg.fill("#jtq", "MaskCreate")                 # search reveals the folded All tools catalog
        pg.click('.jtpane .jt[data-t="MaskCreate"]')
        pg.wait_for_selector("#f_extend_a")
        pg.select_option("#in_map", value=str(int(mp[:3]))) if pg.query_selector("select#in_map") else None
        pg.fill("#f_extend_a", "7.5")
        pg.fill("#f_soft_a", "9")
        pg.fill("#flabel", "keepme")
        pg.click("#f_invert + span") if pg.query_selector("#f_invert + span") else pg.check("#f_invert")
        pg.wait_for_timeout(500)
        vals = lambda: pg.evaluate("() => [document.querySelector('#f_extend_a').value, document.querySelector('#f_soft_a').value, document.querySelector('#flabel').value, document.querySelector('#f_invert').checked, (document.querySelector('#in_map') || {}).value]")
        typed = vals()
        check(typed[:4] == ["7.5", "9", "keepme", True], f"form: values typed {typed}")
        check(mark(".form2"), "form drawn")
        j3 = landing(2)
        two_polls(j3)
        check(same(".form2"), "form: the same DOM node after a job landed")
        check(vals() == typed, f"form: values kept {vals()}")
        # ---------------------------------------------------------------- 5a. the mask editor from the form
        pg.click("#me-open")
        pg.wait_for_selector(".me-ov #me-x")
        check("Back to the form" in pg.inner_text("#me-x"), f"editor: Back names the form ({pg.inner_text('#me-x')!r})")
        pg.wait_for_function("() => !document.querySelector('#me-save').disabled", timeout=60000)
        pg.click("#me-x")                                # no change: closes at once
        pg.wait_for_timeout(400)
        check(not pg.query_selector(".me-ov") and not pg.query_selector("dialog.askdlg"), "editor: Back without changes closes, no question")
        check(same(".form2") and vals() == typed, "editor closed: the same form, its values")
        pg.click("#me-open")
        pg.wait_for_function("() => document.querySelector('#me-n-extend_a') && !document.querySelector('#me-save').disabled", timeout=60000)
        pg.fill("#me-n-extend_a", "12")
        pg.dispatch_event("#me-n-extend_a", "change")
        pg.wait_for_timeout(150)
        pg.click("#me-x")
        pg.wait_for_selector("dialog.askdlg", timeout=5000)
        check("not saved" in pg.inner_text("dialog.askdlg"), "editor: Back with a change asks first")
        pg.click("dialog.askdlg button[value=no]")
        pg.wait_for_timeout(300)
        check(bool(pg.query_selector(".me-ov")), "editor: Stay keeps it open")
        pg.fill("#me-n-extend_a", "13")
        pg.dispatch_event("#me-n-extend_a", "change")      # a recompute in flight as it closes
        pg.wait_for_timeout(130)
        pg.focus("#me-c")
        pg.keyboard.press("Escape")
        pg.wait_for_selector("dialog.askdlg", timeout=5000)
        pg.click("dialog.askdlg button[value=yes]")
        pg.wait_for_timeout(300)
        n_prev = previews[0]
        pg.wait_for_timeout(1500)
        check(not pg.query_selector(".me-ov"), "editor: Esc + Leave without saving closes it")
        check(previews[0] == n_prev, "editor: no preview asked for after it closed")
        check(same(".form2") and vals() == typed, "editor left: the same form, its values (nothing saved into it)")
        # ---------------------------------------------------------------- 4. the draft
        pg.evaluate("n => document.querySelector(`#list .job[data-n=\"${n}\"]`).click()", mp)
        pg.wait_for_selector(".jpage")
        pg.reload()
        pg.wait_for_selector("#queue .qdraft", timeout=20000)
        txt = pg.inner_text("#queue .qdraft")
        check("Draft: Create mask" in txt and "not queued" in txt, f"draft listed in the Queue after a reload ({txt.strip()!r})")
        pg.click("#queue .qdraft button[data-dopen]")
        pg.wait_for_selector("#f_extend_a")
        pg.wait_for_timeout(800)
        check(vals() == typed, f"draft opened: every value back {vals()} vs {typed}")
        pg.click("#frun")
        pg.wait_for_selector(".jpage .jhead", timeout=30000)
        name = pg.evaluate("() => location.hash.slice(1)")
        check(not pg.query_selector("#queue .qdraft"), "queued: the draft is gone from the Queue")
        check(pg.evaluate("() => { for (let i = 0; i < localStorage.length; i++) { const k = localStorage.key(i); if (k.startsWith('celeris-drafts|') && Object.keys(JSON.parse(localStorage.getItem(k))).length) return false; } return true; }"),
              "queued: the draft is gone from localStorage")
        seen = []
        for _ in range(4):
            n0 = polls[0]
            t0 = time.time()
            while polls[0] == n0 and time.time() - t0 < 30:
                pg.wait_for_timeout(200)
            seen.append(pg.evaluate("n => !!document.querySelector(`#list .job[data-n^=\"${n}\"]`)", name))
        check(all(seen), f"the queued job {name} in the job list at every poll {seen}")
        # ---------------------------------------------------------------- 5b. the mask editor from a job page
        pg.evaluate("n => document.querySelector(`#list .job[data-n=\"${n}\"]`).click()", mp)
        pg.wait_for_selector("#me-act", timeout=30000)
        check(mark(".jpage"), "map job page drawn")
        pg.click("#me-act")
        pg.wait_for_selector(".me-ov #me-x")
        check("Back to" in pg.inner_text("#me-x") and mp[:3] in pg.inner_text("#me-x"), f"editor: Back names the job page ({pg.inner_text('#me-x')!r})")
        pg.keyboard.press("Escape")                     # no change (maybe still opening): closes at once
        pg.wait_for_timeout(400)
        check(not pg.query_selector(".me-ov") and not pg.query_selector("dialog.askdlg"), "editor from the job page: Esc closes")
        check(same(".jpage"), "editor closed: the same job page")
        if a.shots:
            pg.screenshot(path=a.shots.rstrip("/") + "/dashboard_keep.png")
        b.close()
    errs = [e for e in errors if "Failed to load resource" not in e and "AbortError" not in e]
    check(not errs, f"no JavaScript errors {errs[:5]}")
    print("FAILED: " + "; ".join(FAIL) if FAIL else "all kept")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
