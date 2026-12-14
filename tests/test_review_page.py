# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Review picks page's pure pieces (web/review.js, run with node) and what it must keep: the list draws only its
visible rows, the micrograph fits its box at its own aspect, picks' positions convert as the server's binning does. The
page itself in a browser, at every window size: scripts/review_layout.py against a running dashboard."""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from celeris import micview

JS = os.path.join(os.path.dirname(micview.__file__), "web", "review.js")
NODE = shutil.which("node")
RUN = """
global.window = {};
require(process.argv[1]);
const P = window.CelerisReview.pure, row = i => ({stem: 'm' + i, picks: (i * 7) % 11, seen: i % 2 === 0, edited: i % 5 === 0, th: i === 3 ? 0.5 : null, reject: i % 7 === 0});
const mics = Array.from({length: 3000}, (_, i) => row(i));
const out = {row: P.LIST_ROW, win: {}, fit: [], back: []};
for (const [top, view] of [[0, 300], [22000, 300], [65978, 300], [1e6, 300]]) out.win[top] = P.listWindow(top, P.LIST_ROW, view, 3000);
out.empty = P.listWindow(0, P.LIST_ROW, 300, 0);
out.stay = P.listScrollTo(100, 2200 - 100, P.LIST_ROW, 300);
out.jump = P.listScrollTo(2000, 0, P.LIST_ROW, 300);
out.top = P.listScrollTo(0, 500, P.LIST_ROW, 300);
for (const f of ['all', 'new', 'edited', 'rej', 'few']) out[f] = P.filterRows(mics, f).map(r => r[1]);
out.fewPicks = P.filterRows(mics, 'few').map(r => r[0].picks);
for (const [bw, bh, W, H] of [[1112, 790, 960, 682], [532, 452, 960, 682], [668, 366, 960, 682], [300, 900, 1024, 1024], [1999, 1001, 1024, 1024], [701, 433, 3, 2]]) out.fit.push([bw, bh, W, H, ...P.fitBox(bw, bh, W, H)]);
for (const [xa, apix, bin] of [[1234.5, 1.32, 3], [0, 1.32, 3], [2673.0, 0.66, 4], [99.9, 2.0, 1]]) { const u = P.imgOfA(xa, apix, bin); out.back.push([xa, u, P.aOfImg(u, apix, bin), apix, bin]); }
process.stdout.write(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def pure():
    if NODE is None:
        pytest.skip("needs node to run the page's script")
    return json.loads(subprocess.run([NODE, "-e", RUN, JS], capture_output=True, text=True, check=True, encoding="utf-8").stdout)


def test_list_draws_only_what_shows(pure):
    row = pure["row"]
    for top, (a, b) in pure["win"].items():
        top = float(top)
        assert 0 <= a <= b <= 3000
        assert b - a <= 300 / row + 14                       # at most the view and the spare rows, of 3,000
        if top + 300 <= 3000 * row:                          # every row in view is drawn
            assert a * row <= top and b * row >= top + 300
    assert pure["win"]["1000000.0" if "1000000.0" in pure["win"] else "1000000"][1] == 3000
    assert pure["empty"] == [0, 0]


def test_list_follows_the_shown_micrograph(pure):
    assert pure["stay"] == 2200 - 100                         # in view already: the list does not move
    assert pure["jump"] > 0 and pure["jump"] <= 2000 * pure["row"] < pure["jump"] + 300
    assert pure["top"] == 0


def test_list_filters(pure):
    n = 3000
    assert pure["all"] == list(range(n))
    assert pure["new"] == [i for i in range(n) if i % 2]
    assert pure["edited"] == [i for i in range(n) if i % 5 == 0 or i == 3]
    assert pure["rej"] == [i for i in range(n) if i % 7 == 0]
    assert sorted(pure["few"]) == list(range(n)) and pure["fewPicks"] == sorted(pure["fewPicks"])


def test_micrograph_fits_its_box_at_its_aspect(pure):
    for bw, bh, W, H, cw, ch in pure["fit"]:
        assert cw <= bw and ch <= bh                          # never cut
        assert cw == bw or ch == bh or abs(cw - bw) <= 1 or abs(ch - bh) <= 1      # as large as fits
        assert abs(cw / ch - W / H) < 2.5 * (1 / ch + cw / ch ** 2) + 1e-3   # not stretched: within rounding


def test_positions_agree_with_the_servers_binning(pure):
    for xa, u, back, apix, b in pure["back"]:
        assert abs(back - xa) <= 0.051
        assert u == pytest.approx((xa / apix + 0.5) / b)
    for shape in [(4092, 5760), (2046, 2880), (1024, 1024), (512, 512), (1500, 2100)]:   # the display bin reviewpicks.mic sends
        small, f = micview._bin(np.zeros(shape, np.float32), 1024)
        assert f == max(1, int(np.ceil(max(shape) / 1024)))
        assert small.shape == (shape[0] // f, shape[1] // f)


def test_page_keeps_its_controls_and_keys():
    with open(JS, encoding="utf-8") as fh:
        s = fh.read()
    for i in ("rv-prev", "rv-nextm", "rv-unseen", "rv-reject", "rv-nav", "rv-seen", "rv-tm", "rv-tg", "rv-hist", "rv-filt", "rv-list", "rv-brush", "rv-brs", "rv-mdc",
              "rv-show", "rv-lp", "rv-pw", "rv-pa", "rv-pr", "rv-ph", "rv-pd", "rv-loupeb", "rv-panel", "rv-helpb", "rv-more", "rv-fit"):
        assert f'id="{i}"' in s, i
    keys = re.search(r"const map = \{(.*?)\n    \};", s, re.S).group(1)
    for k in ("ArrowLeft", "ArrowRight", "Enter", "x:", "h:", "c:", "e:", "p:", "l:", "Escape", "'['", "']'", "'{'", "'}'", "u:", "z:", "'0'", "'+'", "'-'"):
        assert k in keys, k
    assert "k === ' '" in s and "k === '?'" in s               # Space held, the keys' overlay
    assert s.count("<kbd>Space</kbd>") == 1 and "<kbd>P</kbd>" in s and "<kbd>L</kbd>" in s
    assert "celeris-rv-panel" in s and "celeris-rv-look" in s  # remembered


def test_review_page_served(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.get("/web/review.js")
    assert r.status_code == 200 and "CelerisReview" in r.text and "jpage.rvws" in r.text
