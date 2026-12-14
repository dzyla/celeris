# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Two (three) people in one project, in real browsers: a dashboard (tests/multiuser_server.py: its queue holds every job)
on a new project with an owner, an editor and a viewer, each logged in in a browser context of their own.

    python scripts/multiuser_browser_check.py [--keep DIR] [--browser chromium] [--shots DIR] [--executable CHROME]

Checks (exit 1 on a failure): the login page names the project and refuses a wrong password; each header shows who is
logged in and their role; the viewer's page has no New job button and its job page says read only; the editor makes a
job through the page's api() and the job list says who asked for it; the owner's People page lists the three users and
adds a fourth; the editor takes the edit lease of a picking job's threshold, the owner's page of that job shows "Being
edited by" with Take over, the owner takes it over (recorded: lease.taken_over) and the editor's next threshold change is
refused; JavaScript errors of the pages are listed (the fabricated picking job has no micrographs: its own panel's
errors are expected and only printed). Needs python playwright and a browser (`playwright install chromium`).
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from celeris.terms import browser_seen  # noqa: E402 - the licence dialog's acknowledgement in a checking browser

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
PW = dict(Ana="ana-secret-1", Ben="ben-secret-1", Cy="cy-secret-11")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--keep", default="", help="make the project here (default: a temporary folder)")
    ap.add_argument("--browser", default="chromium")
    ap.add_argument("--shots", default="", help="save a screenshot of each person's page here")
    ap.add_argument("--executable", default="", help="the browser program (chromium only), e.g. another playwright "
                    "install's chrome")
    a = ap.parse_args(argv)
    from celeris import audit, users
    from celeris.project import Project
    base = a.keep or tempfile.mkdtemp(prefix="celeris_mu_")
    os.environ.setdefault("CELERIS_SESSION_KEYS", os.path.join(base, "keys"))     # (not the account's own folder)
    os.environ.setdefault("CELERIS_PROJECTS", os.path.join(base, "projects.json"))
    prj = Project(os.path.join(base, "people_check"))
    users.add_user(prj, "Ana", PW["Ana"])
    users.add_user(prj, "Ben", PW["Ben"])
    users.add_user(prj, "Cy", PW["Cy"], role="viewer")
    pick = prj.new_job("Pick", {}, [], "")
    prj.set_status(pick, "finished", {})
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    proc = subprocess.Popen([sys.executable, os.path.join(HERE, "tests", "multiuser_server.py"), "--project", prj.root,
                             "--port", str(port), "--workdir", os.path.join(base, "wd")],
                            env=dict(os.environ, PYTHONPATH=HERE, CELERIS_WEB_NO_PASSWORD="1"),   # (the project's users
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)                    # log in, no shared one)
    url = f"http://127.0.0.1:{port}"
    fails, notes = [], []

    def check(ok, what):
        print(("ok    " if ok else "FAIL  ") + what, flush=True)
        if not ok:
            fails.append(what)
    try:
        import urllib.request
        for _ in range(300):
            try:
                urllib.request.urlopen(url + "/favicon.svg", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=a.executable) if a.executable and a.browser == "chromium" \
                else getattr(p, a.browser).launch()
            pages, errs = {}, {}
            for n in ("Ana", "Ben", "Cy"):
                ctx = browser.new_context(viewport={"width": 1440, "height": 900})
                ctx.add_init_script(browser_seen())   # the licence dialog would cover the page
                pg = ctx.new_page()
                errs[n] = []
                pg.on("pageerror", lambda e, n=n: errs[n].append(str(e)))
                pg.on("dialog", lambda d: d.accept())
                pg.goto(url + "/project", wait_until="domcontentloaded")
                if n == "Ana":
                    check("/login" in pg.url and "people_check" in pg.content(), "no session: the login page, naming the project")
                    pg.fill("input[name=user]", "Ana")
                    pg.fill("input[name=password]", "wrong-pass-1")
                    pg.click("button")
                    pg.wait_for_load_state("domcontentloaded")
                    check("Wrong name or password" in pg.content(), "a wrong password is refused")
                pg.fill("input[name=user]", n)
                pg.fill("input[name=password]", PW[n])
                pg.click("button")
                pg.wait_for_url("**/project**")
                pg.wait_for_selector("#whochip", timeout=30000)
                check(n in pg.inner_text("#whochip summary"), f"{n}'s header shows who is logged in")
                pages[n] = pg
            ana, ben, cy = pages["Ana"], pages["Ben"], pages["Cy"]
            check(cy.is_hidden("#newjob") and ana.is_visible("#newjob"), "the viewer has no New job button, the owner has")
            src = os.path.join(base, "m.mrc")
            import numpy as np
            from celeris.maputil import write_mrc
            write_mrc(src, np.zeros((16, 16, 16), np.float32), 2.0)
            made = ben.evaluate("""async src => (await api('/api/project/new', {type: 'ImportMap', inputs: {}, settings: {path: src, apix: 2}, label: 'bens'})).job""", src)
            check(audit.entries(prj, job=made, action="job.made")[-1]["actor"].get("login") == "Ben", "the editor's job is his in the trail")
            ana.evaluate("async () => { await load(); }")
            ana.wait_for_selector(f'#list .job[data-n="{made}"] .bytag', timeout=30000)
            check("Ben" in ana.inner_text(f'#list .job[data-n="{made}"] .bytag'), "the job list says who asked for the job")
            cy.evaluate("async n => { await load(); showJob(n); }", made)
            cy.wait_for_selector(".jhead .roview", timeout=30000)
            check("read only" in cy.inner_text(".jhead .roview") and cy.is_hidden("#del"), "the viewer's job page is read only")
            r = cy.evaluate("""async n => { try { await api('/api/project/delete', {job: n}); return 'deleted'; } catch (e) { return e.message; } }""", made)
            check("viewer" in r, f"the viewer's delete is refused ({r[:60]})")
            ana.evaluate("() => CelerisPeople.page()")
            ana.wait_for_selector("#pplbody .pplt", timeout=30000)
            check(len(ana.query_selector_all("#pplbody .pplt tbody tr")) == 3, "the People page lists the three users")
            ana.fill("#ppladd input[name=name]", "Dee")
            ana.fill("#ppladd input[name=password]", "dee-secret-1")
            ana.fill("#ppladd input[name=password2]", "dee-secret-1")
            ana.click("#ppladd button")
            ana.wait_for_function("() => document.querySelectorAll('#pplbody .pplt tbody tr').length === 4", timeout=30000)
            check(users.find(prj.root, "Dee")["role"] == "editor", "the owner adds a user (editor by default)")
            if a.shots:
                os.makedirs(a.shots, exist_ok=True)
                ana.screenshot(path=os.path.join(a.shots, "people.png"))
            got = ben.evaluate("""async n => (await api('/api/project/lease', {kind: 'threshold', job: n, op: 'take'})).ok""", pick.name)
            check(got, "the editor takes the threshold's lease")
            ana.evaluate("async n => { await load(); showJob(n); }", pick.name)
            ana.wait_for_selector("#leaseban", timeout=40000)
            check("Being edited by Ben" in ana.inner_text("#leaseban") and ana.is_visible("#leasetake"),
                  "the owner's page says who edits it, with Take over")
            if a.shots:
                ana.screenshot(path=os.path.join(a.shots, "lease.png"))
            ana.click("#leasetake")
            ana.wait_for_selector("#leaseban", state="detached", timeout=30000)
            e = audit.entries(prj, action="lease.taken_over")
            check(bool(e) and e[-1]["actor"].get("login") == "Ana", "the takeover is recorded as Ana's")
            r = ben.evaluate("""async n => { try { await api('/api/project/pickthreshold', {job: n, threshold: 1}); return 'changed'; } catch (e) { return e.message; } }""", pick.name)
            check("being edited by Ana" in r, f"the editor's next change is refused ({r[:60]})")
            for n, es in errs.items():
                for x in es[:10]:
                    notes.append(f"{n}: js {x[:160]}")
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
    for x in notes:
        print("note  " + x)
    v = audit.verify(prj, anchors=False)
    check(v["ok"], "the audit chain verifies")
    print(json.dumps(dict(failed=fails, project=prj.root)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
