# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The FSC curves by age (web/fscage.js, run with node: the live FSC card keeps every iteration's curve, the newest
brightest, older ones darker and greyer towards the card's background, in a dark and in a light theme) and the views
scale shared by the angular distribution figure (plotstyle views, plots3d) and the live Orientations card
(project.html --views-*). The page itself: tests/test_live3d_evidence.py."""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from celeris import gallery

WEB = os.path.join(os.path.dirname(gallery.__file__), "web")
JS = os.path.join(WEB, "fscage.js")
NODE = shutil.which("node")
node = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    """Runs JS with G = fscage, D = the data; it returns a JSON value."""
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@node
@pytest.mark.parametrize("base,bg", [("#3CCFE0", "#161920"), ("#2a78d6", "#fcfcfb"), ("#F2B33D", "#161920")])
def test_age_ramp_newest_brightest_older_towards_the_background(base, bg):
    """The newest is the base colour itself; each older step is further from it - lightness towards the background's,
    chroma down - on a dark page (older darker) and on a light one (older paler)."""
    out = run("const c = G.ageColors(D.base, D.bg, 8); return {c, lch: c.map(G.lch), base: G.lch(D.base), bg: G.lch(D.bg)};",
              dict(base=base, bg=bg))
    c, lch, b, g = out["c"], out["lch"], out["base"], out["bg"]
    assert len(c) == 8 and c[-1].lower() == base.lower()
    gap = [abs(x[0] - g[0]) for x in lch]                       # lightness distance from the background, oldest first
    assert all(a < b_ for a, b_ in zip(gap, gap[1:])), gap      # the newest stands out most
    chroma = [x[1] for x in lch]
    assert all(a < b_ for a, b_ in zip(chroma, chroma[1:])), chroma
    assert chroma[0] < 0.25 * b[1] and gap[0] > 0.15 * abs(b[0] - g[0])   # the oldest grey, but still off the background
    assert run("return G.ageColors(D, '#000000', 1);", base) == [base.lower()]


@node
def test_history_traces_newest_on_top_with_iterations_named():
    hist = [dict(it=k, stage="sgd", box_a=100.0, step=1, curves=[[1, 0.5, 0.1]]) for k in (1, 2)]
    hist += [dict(it=k, stage="refine", box_a=200.0, step=2, curves=[[1, 0.9, 0.6 - 0.1 * k, 0.1], [1, 0.8, 0.3, 0.0]])
             for k in (1, 2, 3)]
    hist.append(dict(it=4, stage="refine", box_a=200.0, step=2, curves=[[1, 0.95, 0.7, 0.2], None]))   # (a class gone)
    tr = run("return G.historyTraces(D, {colors: ['#3ccfe0', '#f2b33d'], bg: '#161920'});", hist)
    # only the newest's stage and model count; per entry its models; the newest last, widest, "(now)"
    its = [t["meta"]["it"] for t in tr]
    assert its == [1, 1, 2, 2, 3, 3, 4] and all(t["meta"]["it"] > 0 for t in tr)
    assert tr[-1]["name"] == "class 1, iteration 4 (now)" and tr[-1]["line"]["width"] > tr[0]["line"]["width"]
    assert tr[0]["name"] == "class 1, iteration 1" and "iteration 1" in tr[0]["hovertemplate"]
    assert tr[0]["x"][1] == pytest.approx(2 / 200.0)             # shell k of a thinned curve at k * step / box_a
    assert tr[0]["line"]["color"] != tr[1]["line"]["color"]       # each class its own hue
    # the finished card: the earlier ones only, one legend entry, hidden until clicked
    tr = run("return G.historyTraces(D, {colors: ['#3ccfe0'], bg: '#161920', legend: true, visible: 'legendonly', last: false});",
             [dict(it=k, stage="refine", box_a=100.0, step=1, curves=[[1, 0.5, 0.1]]) for k in range(1, 6)])
    assert len(tr) == 4 and sum(t["showlegend"] for t in tr) == 1 and tr[0]["name"] == "earlier iterations (4)"
    assert all(t["legendgroup"] == "earlier" and t["visible"] == "legendonly" for t in tr)
    assert run("return G.historyTraces([], {});") == []
    assert run("return G.crossing([1, 0.5, 0.1, 0.0], 1, 100);") == pytest.approx((1 + 0.357 / 0.4) / 100, rel=1e-3)
    assert run("return G.crossing([1, 0.9, 0.5], 1, 100);") is None


def test_views_scale_shared_by_figure_and_page():
    """project.html's --views-0..6 are plotstyle's dark views stops; both themes' stops rise / fall in lightness
    monotonically (the order reads without colour) with a grey at uniform."""
    from celeris.plotstyle import _TOKENS
    html = open(os.path.join(WEB, "project.html"), encoding="utf-8").read()
    css = {int(k): v.lower() for k, v in re.findall(r"--views-(\d): (#[0-9a-fA-F]{6})", html)}
    assert [css[k] for k in range(7)] == _TOKENS["dark"]["views"]

    def L(h):
        r = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
        r = np.where(r <= 0.04045, r / 12.92, ((r + 0.055) / 1.055) ** 2.4)
        return float(np.cbrt(np.array([0.2119, 0.6807, 0.1074]) @ r))       # ~OKLab L (the M row of it)
    dark, light = [L(c) for c in _TOKENS["dark"]["views"]], [L(c) for c in _TOKENS["light"]["views"]]
    assert all(a < b for a, b in zip(dark, dark[1:])) and all(a > b for a, b in zip(light, light[1:]))


def test_relative_map_empty_bins_apart(tmp_path):
    """No views is not the darkest colour of the scale: _relative gives NaN there (hatched in the figure), 1x = 0."""
    from celeris import plots3d
    H = np.zeros((4, 2))
    H[0, 0], H[1, 0], H[2, 0] = 1, 2, 5                       # 8 particles in 8 bins: 1 per bin uniform
    r = plots3d._relative(H)
    assert np.isnan(r[3, 0]) and np.isnan(r[0, 1]) and r[0, 0] == 0 and r[1, 0] == 1 and r[2, 0] == pytest.approx(np.log2(5))
    rng = np.random.default_rng(0)
    rot, tilt = rng.normal(0, 30, 3000), np.clip(rng.normal(90, 15, 3000), 0, 180)
    p = str(tmp_path / "views.png")
    plots3d.views_figure(p, rot, tilt, "test", {"scf": 0.4})
    plots3d.views_grid_figure(str(tmp_path / "grid.png"), [("class 1", rot, tilt, {}), ("class 2", rot[:500], tilt[:500], {})], "t")
    assert os.path.getsize(p) > 0 and os.path.getsize(str(tmp_path / "grid.png")) > 0
    spec = json.load(open(str(tmp_path / "views.plot.json"), encoding="utf-8"))
    assert any("hatched: none" in t["text"] for t in spec["texts"])
    assert sum("raster" in q for q in spec["panels"]) >= 3     # the sky, the colour bar, its "none" swatch


@node
def test_cut_short_flags_curves_that_stop_before_their_own_crossing():
    """An FSC file whose curves stop shells before the crossing it reports (earlier versions: sharpen.content_end cut
    them at a noise dip) is flagged with where they stop; curves to Nyquist, and band-limited ones that end after
    their crossing, are not."""
    box_a, n = 481.4, 82
    full = [1.0] * 40 + [0.1] * (n - 40)
    cut = full[:22] + [None] * (n - 22)
    band = full[:60] + [None] * (n - 60)
    out = run("return D.map(d => G.cutShort(d));", [
        dict(box_a=box_a, resolution_a=9.26, curves=dict(corrected=cut)),
        dict(box_a=box_a, resolution_a=9.26, curves=dict(corrected=full)),
        dict(box_a=box_a, resolution_a=9.26, curves=dict(corrected=band)),
        dict(box_a=box_a, resolution_a=None, curves=dict(corrected=cut))])
    assert out[0]["last"] == 21 and abs(out[0]["end_a"] - box_a / 21) < 1e-6 and out[0]["resolution_a"] == 9.26
    assert out[1:] == [None, None, None]


@node
def test_refresh_note_only_where_refreshdiag_would_act():
    """The cut-short note is shown for a finished one-model job's own fsc.json only - not for a class file,
    a class job or class type (StatePathway without a class table), an unfinished job; a job refreshdiag refused gets
    its reason (the skip file beside fsc.json) instead; a redrawn job gets the redrawn note."""
    box_a, n = 481.4, 82
    cut = [1.0] * 22 + [None] * (n - 22)
    full = [1.0] * 40 + [0.1] * (n - 40)
    d_cut = dict(box_a=box_a, resolution_a=9.26, curves=dict(corrected=cut, loose=cut))
    d_full = dict(box_a=box_a, resolution_a=9.26, curves=dict(corrected=full, loose=full))
    fin = dict(status="finished", summary={})
    cases = [(d_cut, fin, "jobs/005/data/j005_fsc.json"),
             (d_cut, fin, "jobs/005/data/j005_class01_fsc.json"),
             (d_cut, dict(status="finished", summary=dict(class_table=[{}, {}])), "j005_fsc.json"),
             (d_cut, dict(status="running", summary={}), "j005_fsc.json"),
             (d_cut, dict(status="finished", type="StatePathway", summary={}), "j005_fsc.json"),
             (d_cut, dict(status="finished", summary={}), "j005_fsc.json", dict(reason="grid")),
             (d_full, dict(status="finished", summary=dict(fsc_refreshed=dict(date="x"))), "j005_fsc.json"),
             (d_full, fin, "j005_fsc.json")]
    out = run("return D.map(([d, j, p, k]) => { const r = G.refreshNote(d, j, p, 'corrected', k || null); "
              "return r && (r.reason || r.kind); });", cases)
    assert out == ["cut", None, None, None, None, "grid", "redrawn", None]
