# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's navigation in a real browser (headless Chromium; skipped without playwright): a page the user opens
gets a history entry of its own, so Back and Forward move between the home page, job pages and Results; the branch the
home page follows is chosen from grouped results; an alert is a notice in the page's corner, not a dialog that stops
the page."""
import os
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

N, APIX = 32, 2.0


def _project(root):
    """A project with two finished refinements (half maps, map, FSC) and a Select, as the jobs write them."""
    from celeris import diagnostics as dg
    import celeris as cel
    prj = cel.open(root, create=True)
    st = prj.store
    rng = np.random.default_rng(0)
    z, y, x = np.meshgrid(*(np.arange(N) - N / 2,) * 3, indexing="ij")
    truth = np.exp(-(z ** 2 + y ** 2 + x ** 2) / (2 * 4.0 ** 2)).astype(np.float32)
    names = []
    for k in range(2):
        h1, h2 = (truth + 0.05 * rng.standard_normal(truth.shape).astype(np.float32) for _ in range(2))
        j = st.new_job("Refine3D", dict(sym="C1"), [], f"nav{k}")
        for name, v in (("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("map.mrc", 0.5 * (h1 + h2))):
            st.write_mrc(j.out(name), v, APIX)
        f = cel.fsc(h1, h2, APIX)
        dg.write_fsc(j.out("fsc.json")[:-5], dict(unmasked=f.curves["unmasked"].to_numpy()), N * APIX,
                     resolution_a=f.resolution_a)
        st.set_status(j, "finished", dict(resolution_a=round(f.resolution_a, 2), sym="C1"))
        names.append(j.name)
    st.mark_final(names[1], note="the better one")
    return names


def test_back_forward_branch_groups_and_notices(tmp_path):
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    root = str(tmp_path / "prj")
    names = _project(root)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                          "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in p.stdout:
            if "Celeris dashboard on" in line:
                break
        time.sleep(1.0)
        try:
            with sync_playwright() as pw:
                b = pw.chromium.launch()
                pg = b.new_page(viewport={"width": 1400, "height": 900})
                errors = []
                pg.on("pageerror", lambda e: errors.append(str(e)))
                pg.goto(f"http://127.0.0.1:{port}/project", wait_until="domcontentloaded")
                pg.wait_for_selector("#homeoverview .stc", timeout=30000)

                def where():
                    pg.wait_for_timeout(700)
                    return (pg.evaluate("location.hash"), bool(pg.query_selector("#homeoverview")),
                            bool(pg.query_selector("#rgpage")))
                groups = pg.eval_on_selector("#home-target", "s => [...s.querySelectorAll('optgroup')].map(g => g.label)")
                pg.click(f'.rail [data-n="{names[0]}"]'); a = where()
                pg.click(f'.rail [data-n="{names[1]}"]'); b2 = where()
                pg.click("#resultsbtn"); c = where()
                pg.go_back(); d = where()
                pg.go_back(); e = where()
                pg.go_back(); f = where()
                pg.go_forward(); g = where()
                pg.evaluate("alert('a message for the corner')")
                notice = pg.inner_text(".notices .notice") if pg.query_selector(".notices .notice") else ""
                modal = pg.evaluate("!!document.querySelector('dialog[open]')")
                pg.click(".notices .notice button")
                closed = not pg.query_selector(".notices .notice")
                # compare mode: a click chooses a job; the compare page says where its numbers come from
                pg.click("#cmpmode")                     # the open job (names[0]) is chosen already
                pg.click(f'.rail [data-n="{names[1]}"]')
                chosen = pg.eval_on_selector_all('#list .job[aria-checked="true"]', "r => r.map(e => e.dataset.n)")
                pg.click("#cmpgo"); pg.wait_for_selector(".cmpt", timeout=15000)
                cmp_text = pg.inner_text("#main")
                pg.click("#cmpclr"); pg.wait_for_timeout(300)
                left_mode = pg.evaluate("!document.querySelector('#list .job[role=checkbox]')")
                # keyboard: arrows move along the list, focus survives the list being drawn again (polls), Enter opens
                pg.focus(f'#list .job[data-n="{names[1]}"]'); pg.keyboard.press("ArrowDown")
                moved = pg.evaluate("document.activeElement.dataset.n")
                pg.evaluate("renderList()")
                kept = pg.evaluate("document.activeElement.dataset.n")
                pg.keyboard.press("Enter"); opened = where()
                # a map input's chooser: ★ Starred shows the job marked final only
                pg.evaluate("jobForm('Sharpen')"); pg.wait_for_selector('[data-choose]', timeout=15000)
                pg.click('[data-choose]'); pg.wait_for_selector('#indb .icard', timeout=15000)
                star_chip = bool(pg.query_selector('#indc .chip[data-f="star"]'))
                if star_chip:
                    pg.click('#indc .chip[data-f="star"]'); pg.wait_for_timeout(200)
                starred = pg.eval_on_selector_all('#indb .icard', "c => c.map(e => e.dataset.ref)")
                badge = pg.eval_on_selector_all('#indb .icard .istar', "c => c.length")
                pg.click('#indcancel')
                b.close()
        except Exception as ex:                          # noqa: BLE001 - no browser installed
            if "Executable doesn't exist" in str(ex) or "playwright install" in str(ex):
                pytest.skip("needs playwright's Chromium")
            raise
    finally:
        p.terminate()
        p.wait(timeout=30)
    assert "Maps" in groups, groups
    assert a[0] == "#" + names[0][:3] and b2[0] == "#" + names[1][:3] and c[0] == "#results" and c[2]
    assert d[0] == "#" + names[1][:3] and e[0] == "#" + names[0][:3]             # Back: the pages in reverse
    assert f[0] == "" and f[1]                                                     # ... to the project's home
    assert g[0] == "#" + names[0][:3]                                              # Forward
    assert "a message for the corner" in notice and not modal and closed
    assert sorted(chosen) == sorted(names), chosen
    assert "Where the numbers come from" in cmp_text and left_mode
    assert star_chip and badge == 1 and [r.split(":")[0] for r in starred] == [names[1].split("_")[0].lstrip("0")], (star_chip, starred, badge)
    assert moved == names[0] and kept == names[0] and opened[0] == "#" + names[0][:3]
    assert not errors, errors
