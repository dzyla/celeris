# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's objects in a browser (playwright + Chromium, SwiftShader): a model moved, hidden, shown, renamed and
grouped makes no request to the server (its atoms are the page's: studio.py object traces, ssviewload.js placeOwn), the
moved atoms are where the server would put them, and the model list shows the group with its member under it
(web/studiotree.js)."""
from test_studio_ux import pytestmark, settle, studio  # noqa: F401  (the module's page fixture and its skip without
#                                                                      node, playwright and Chromium)

# the server requests started since time t (performance.now()): a request asked while the page opened (the Studio's
# start-up asks) and answered during the commands was counted as theirs when all /api/ entries were counted
ASKED = "t => performance.getEntriesByType('resource').filter(e => e.name.includes('/api/') && e.startTime >= t).map(e => e.name)"
ATOM0 = "() => { const T = window.celerisStudio.scene.model.trace; return [T.xyz[0], T.xyz[1], T.xyz[2], T.n_atoms]; }"


def test_move_hide_show_rename_group_make_no_request(studio):  # noqa: F811
    pg, open_, _ = studio
    open_("models/pair.pdb")
    apix = pg.evaluate("() => window.celerisStudio.scene.resolved.frame.apix")
    x0 = pg.evaluate(ATOM0)
    t0 = pg.evaluate("() => performance.now()")
    for line in ("move #1 x 5", "hide #1", "show #1", "rename #1 pair model", "group #1 complex"):
        pg.evaluate(f"() => window.celerisStudio.command({line!r})")
        settle(pg)
    asked = pg.evaluate(ASKED, t0)
    assert asked == [], asked                                          # (no resolve, no trace fetched again)
    x1 = pg.evaluate(ATOM0)
    assert x1[3] == x0[3] and abs((x1[0] - x0[0]) * apix - 5.0) < 0.02 and abs(x1[1] - x0[1]) < 1e-3
    spec = pg.evaluate("() => window.celerisStudio.spec().objects[0]")
    assert spec["name"] == "pair model" and spec["group"] == "complex" and spec["visible"] is not False
    rows = pg.evaluate("() => [...document.querySelectorAll('#objs li')].map(li => li.className + '|' + li.innerText.replace(/\\s+/g, ' ').trim())")
    assert rows[0].startswith("grp|") and "complex" in rows[0] and "ingrp" in rows[1] and "pair model" in rows[1], rows
    # a new object: the server is asked again, the moved model keeps its place (its transform applied to its trace)
    pg.evaluate("() => window.celerisStudio.command('undo')")       # (the group)
    settle(pg)
    pg.evaluate("() => window.celerisStudio.command('close #1')")
    pg.wait_for_timeout(300)
    open_("models/pair.pdb")
    assert pg.evaluate(ATOM0) == x0
