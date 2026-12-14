# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The shared look of picks and of the tomogram's slice lines (web/pickstyle.js, run with node): defaults that stand out,
bad stored values replaced, a second colour apart from the first, the dark outline drawn under the colour, and every
page that draws picks using it."""
import json
import os
import shutil
import subprocess

import pytest

WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")
JS = os.path.join(WEB, "pickstyle.js")
NODE = shutil.which("node")
RUN = r"""
const store = {};
global.localStorage = {getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }};
global.window = {addEventListener() {}};
require(process.argv[1]);
const S = window.CelerisPickStyle, P = S.picks, out = {};
out.defaults = P.get(); out.guides = S.guides.get();
store['celeris-pick-style'] = JSON.stringify({color: 'javascript:1', width: 99, opacity: -3, outline: 0});
delete require.cache[require.resolve(process.argv[1])]; require(process.argv[1]);
out.fixed = window.CelerisPickStyle.picks.get();
const Q = window.CelerisPickStyle.picks;
const alts = {};
for (const c of ['#FFE600', '#22E8FF', '#FF4AF0', '#8BFF3C', '#FF4040', '#FFFFFF']) { Q.set({color: c}); alts[c] = Q.alt(); }
out.alts = alts; out.saved = JSON.parse(store['celeris-pick-style']);
let seen = 0; const off = Q.on(() => seen++); Q.set({width: 3}); off(); Q.set({width: 2}); out.seen = seen;
Q.set({color: '#FFE600', outline: true, opacity: 1});
const calls = []; const g = {globalAlpha: 1, setLineDash(d) { calls.push(['dash', d]); }, stroke() { calls.push(['stroke', this.strokeStyle, this.lineWidth, this.globalAlpha]); }};
Q.stroke(g, 2, {mult: 1.5}); Q.dim(g, 1);
out.calls = calls; out.alpha = g.globalAlpha;
out.menu = Q.menu('x');
process.stdout.write(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def run():
    if NODE is None:
        pytest.skip("needs node to run the page's script")
    return json.loads(subprocess.run([NODE, "-e", RUN, JS], capture_output=True, text=True, check=True, encoding="utf-8").stdout)


def test_defaults_stand_out(run):
    d = run["defaults"]
    assert d == {"color": "#FFE600", "width": 2, "opacity": 1, "outline": True}     # bright yellow over a dark outline
    assert run["guides"]["outline"] and run["guides"]["color"] != d["color"]


def test_stored_values_are_checked(run):
    f = run["fixed"]
    assert f["color"] == "#FFE600" and 0.5 <= f["width"] <= 6 and 0.2 <= f["opacity"] <= 1 and f["outline"] is False
    assert run["saved"]["color"] == "#FFFFFF"                      # set() writes the one key every page reads


def test_second_colour_is_apart(run):
    for c, a in run["alts"].items():
        assert a.upper() != c.upper()
    assert run["alts"]["#FFFFFF"] == "#22E8FF" and run["alts"]["#22E8FF"] == "#FFE600"


def test_listeners_and_two_tone_stroke(run):
    assert run["seen"] == 1
    strokes = [c for c in run["calls"] if c[0] == "stroke"]
    halo, colour, dim_halo, dim = strokes
    assert halo[1].startswith("rgba(0,0,0") and colour[1] == "#FFE600"
    assert colour[2] == pytest.approx(2 * 2 * 1.5) and halo[2] > colour[2]           # width in CSS px x units, halo wider
    assert dim[1] == "#DCDCDC" and dim_halo[1].startswith("rgba(0,0,0") and dim[3] < 1
    assert ["dash", [3, 3]] in run["calls"] and run["alpha"] == 1                      # dashed; alpha put back
    assert 'data-pskey="celeris-pick-style"' in run["menu"] and 'type="color"' in run["menu"]


def test_every_pick_page_uses_it():
    with open(os.path.join(WEB, "project.html"), encoding="utf-8") as fh:
        html = fh.read()
    assert html.index("/web/pickstyle.js") < html.index("/web/dash.js")
    for name in ("dash.js", "picker.js", "review.js", "filamentpick.js", "tm.js", "tomoview.js"):
        with open(os.path.join(WEB, name), encoding="utf-8") as fh:
            s = fh.read()
        assert "CelerisPickStyle" in s and ".bind(" in s, name
    with open(os.path.join(WEB, "tomoview.js"), encoding="utf-8") as fh:
        assert "CelerisPickStyle.guides" in fh.read()                                 # the slice lines
