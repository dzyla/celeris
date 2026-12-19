# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One description per chart (celeris/web/charts.json) drawn by the saved figure and the page's live card alike.

    CELERIS_DEVICE=cpu pytest -q tests/test_charts_shared.py
"""
import json
import os
import re

import numpy as np
import pytest

from celeris import plotstyle
from celeris.jobs_report import fsc_set_curves

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(HERE, "celeris", "web")
SPEC = json.load(open(os.path.join(WEB, "charts.json"), encoding="utf-8"))


def test_tokens_and_styles_are_known():
    for name, c in SPEC.items():
        if name.startswith("_"):
            continue
        for r in c.get("curves", []) + c.get("lines", []):
            assert r["dash"] in plotstyle.DASHES and r.get("show", "yes") in ("yes", "legend", "warn")
            assert plotstyle.chart_colour(r["colour"]).startswith("#") or plotstyle.chart_colour(r["colour"])


def test_the_saved_fsc_draws_the_live_cards_curves_with_their_names(tmp_path):
    keys = [r["key"] for r in SPEC["fsc"]["curves"]]
    p = tmp_path / "fsc.json"
    p.write_text(json.dumps(dict(curves={k: list(np.linspace(1, 0, 20)) for k in keys})), encoding="utf-8")
    _, curves, styles = fsc_set_curves(str(p))
    # what the card shows and keeps in its legend (phase randomisation only, spherical: in the saved figure before), not randomised
    want = [r for r in SPEC["fsc"]["curves"] if r["show"] in ("yes", "legend") and r.get("figure", True)]
    assert {"spherical", "corrected_relion"} <= {r["key"] for r in want} and "randomised" not in {r["key"] for r in want}
    # FSC bridge rule 2 (corrected_masked beside it): the reported curve is the unmasked FSC and is named so
    names = [r["label_fallback"] if r["key"] == "corrected" else r["label"] for r in want]
    assert [lab for lab, _ in curves] == names and "no mask" in names[0]
    # colours as tokens, resolved in the theme being drawn (a light copy of a figure is not drawn in dark blue)
    assert [s[:2] for s in styles] == [(r["colour"], plotstyle.DASHES[r["dash"]]) for r in want]
    p.write_text(json.dumps(dict(curves={k: list(np.linspace(1, 0, 20)) for k in keys if k != "corrected_masked"})),
                 encoding="utf-8")
    assert fsc_set_curves(str(p))[1][0][0] == SPEC["fsc"]["curves"][0]["label"]


def test_the_live_card_names_no_curve_of_its_own():
    """sideFSC takes the half-map set's names and styles from charts.json (no list of its own to drift)."""
    js = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    body = js[js.index("async function sideFSC("):js.index("// a sharpened map's Guinier plot")]
    for r in SPEC["fsc"]["curves"]:
        assert f"'{r['label']}'" not in body, r["label"]
    assert "spec.curves" in body and "spec.yticks" in body and "spec.lines" in body


def test_the_dashboard_serves_the_description():
    from celeris import webapp
    src = open(webapp.__file__, encoding="utf-8").read()
    assert re.search(r'"\.json": "application/json"', src)
    pj = open(os.path.join(HERE, "pyproject.toml"), encoding="utf-8").read()
    assert '"web/*.json"' in pj


def test_the_guinier_panel_and_the_live_card_read_one_description():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from celeris import sharpen
    s2 = np.linspace(0, 1 / 9.0, 60)
    ln = dict(ln_amplitude=-30 * s2, ln_amplitude_sharpened=-5 * s2, ln_amplitude_fit=-28 * s2)
    fit = dict(slope=-28.0, intercept=0.0, from_a=10.0, to_a=3.5, r2=0.99, mtf=True)
    fig, ax = plt.subplots()
    sharpen.guinier_axes(ax, s2, ln, fit, 3.0, -112.0)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    plt.close(fig)
    spec = SPEC["guinier"]
    assert labels[0] == spec["curves"][0]["label"] + " (masked)" and labels[1] == "MTF-corrected (fitted)"
    assert labels[2] == spec["curves"][2]["label"] and labels[3].startswith(spec["fit"]["label"] + " 10-3.5 Å")
    js = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    body = js[js.index("async function sideGuinier("):js.index("// a helical refinement's screw")]
    assert "spec.curves" in body and "spec.fit" in body and "spec.x_to_resolution" in body and "'sharpened'" not in body


def test_the_cone_histogram_reads_one_description():
    from celeris import diagnostics
    src = open(diagnostics.__file__, encoding="utf-8").read()
    assert 'chart("cones")' in src and "bins=30" not in src
    js = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    body = js[js.index("async function sideCFAR("):]
    body = body[:body.index("\n}\n")]
    assert "c => c.cones" in body and "nbinsx: 24" not in body


def test_the_progress_figure_and_the_running_jobs_charts_read_one_description(tmp_path):
    from celeris import plots3d
    h = [dict(it=i, res=[9.0 - i, 10.0 - i], align_res=12, step=7.5, moved=0.5, pops=[3.0, 1.0], seconds=4.0, switched=0.1)
         for i in range(1, 4)]
    p = str(tmp_path / "progress.png")
    plots3d.refine_history_figure(p, h, "t", classes=True)
    spec = json.load(open(p[:-4] + ".plot.json", encoding="utf-8"))
    titles = [x.get("title") or "" for x in spec["panels"]]
    assert titles[0].startswith(SPEC["resolution_history"]["title"])
    assert titles[3] == f"{SPEC['class_sizes']['title']} ({SPEC['class_sizes']['subtitle']})"
    js = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    assert "C.resolution_history" in js and "C.class_sizes" in js and "'<b>Particles per class</b>'" not in js


def test_kept_and_dropped_scores_wear_one_pair_of_colours():
    """Saved figures (particles, picks, template matching) and the page's pick / z-score histograms."""
    kept, dropped = plotstyle.split_colours()
    # at the description's opacity over the surface (the live histograms' look), so not the bare token's colour
    sp = SPEC["score_split"]
    assert kept != dropped and kept.startswith("#") and len(kept) == 7
    assert (kept == plotstyle.chart_colour(sp["kept"]["colour"])) == (sp["kept"]["opacity"] == 1)
    for mod in ("plots3d.py", "plots_preprocess.py", "tm2d.py"):
        assert "split_colours()" in open(os.path.join(HERE, "celeris", mod), encoding="utf-8").read(), mod
    tm = open(os.path.join(WEB, "tm.js"), encoding="utf-8").read()
    assert tm.count("color: SP.d") >= 3 and tm.count("color: SP.k") >= 3
    js = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    assert "sp.dropped.colour" in js and "charts: chartSpec, chartColour" in js


def test_every_numbers_card_leaves_out_what_the_key_number_strip_shows():
    """The design audit: Numbers repeated the strip above it (ImportMap, MaskCreate, Refine3D, SymmetryHint ...)."""
    js = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    assert "function besideStrip(" in js
    # by the summary keys each side shows (matching values hid a different quantity of the same value)
    body = js[js.index("function besideStrip("):js.index("function numsHtml(")]
    assert "keys.every(k => inStrip.has(k))" in body and "function keyOf(" in js and "function tracked(" in js
    # (numbers() and its helpers in one stretch: tests run that stretch alone, tests/test_sets_sieve_review.py)
    assert js.index("function resolution(s)") < js.index("function tracked(") < js.index("function keyOf(") < js.index("function numbers(j)")
    # a strip cell claims a key only for the very value it shows; a row names the values it shows (keyOf)
    assert "(raw || [v]).map(r => keyOf(j.summary || {}, read, r))" in js and "out.push([k, v, t, ok ? keys : []])" in js
    assert "s.b_factor === B ? ['b_factor'] : []" in js        # (a nested sharpened B names no key)
    assert "nums.every(x => seen.has(x))" in js     # (and in the same digits)


def test_the_density_modification_fsc_and_the_running_fsc_read_the_description():
    js = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    assert "fsc_density_modified.curves" in js and "'after (cross-validated)'" not in js
    assert "denmod.py" and 'chart("fsc_density_modified")' in open(os.path.join(HERE, "celeris", "denmod.py"), encoding="utf-8").read()
    body = js[js.index("function liveFsc("):js.index("// a running 3D job's orientations")]
    assert "spec.lines" in body and "spec.yticks" in body


def test_the_pick_panel_and_the_shared_descriptions_do_not_share_a_name():
    """The micrograph panel has a charts() of its own; the descriptions' loader is chartSpec (the pick-score
    histograms read .score_split from the panel's function and failed)."""
    js = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    assert "const chartSpec = () =>" in js and "(await charts()).score_split" not in js and "charts: chartSpec" in js


def test_the_bar_label_contrasts_with_its_bar_in_both_themes():
    try:
        for theme in ("dark", "light"):
            plotstyle.apply(theme)
            for m in range(10):
                c = plotstyle.label_on(plotstyle.cat(m))
                assert c in SPEC["class_sizes"]["label_colours"]
                # 4.5:1 or better for every class colour (class 6 was at 4.3 in the dark theme, the light
                # theme's blue at 4.46 with near black)
                L = lambda h: sum(w * ((v / 12.92) if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
                                  for w, v in zip((0.2126, 0.7152, 0.0722), (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))))
                a, b = L(c), L(plotstyle.cat(m))
                assert (max(a, b) + 0.05) / (min(a, b) + 0.05) >= 4.5, (theme, m)
    finally:
        plotstyle.apply(plotstyle.DEFAULT)


def test_numbers_rows_are_left_out_only_for_values_the_strip_shows_as_they_are():
    """dash.js keyOf / besideStrip on the review cases: a translation of 0.9 Å beside a 0.923 score, a signed and an
    absolute defocus change of one value, formatted hand scores, 8,300 of 10,000, a symmetry D7, a caption's 0.5
    beside a pixel size of 0.5 (node, if installed)."""
    import shutil
    import subprocess
    import pytest
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    r = subprocess.run([node, os.path.join(HERE, "tests", "data", "strip_match_cases.js"), os.path.join(WEB, "dash.js")],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, (r.stdout, r.stderr)


def test_key_numbers_are_never_cut_by_an_ellipsis():
    """The Numbers card leaves out rows the strip shows, so a strip value wraps in a narrow cell instead of ending in an
    ellipsis (a 380 px page cut '12.34 → 10.93 Å' to '12.34 → 1…' while the After row was left out)."""
    css = open(os.path.join(WEB, "layout.css"), encoding="utf-8").read()
    assert ".kc .v { white-space: normal; overflow: visible; text-overflow: clip;" in css
    assert "-webkit-line-clamp" not in css.split(".kc .c {", 1)[1].split("}", 1)[0]     # (nor its caption)


def test_review_round_13_readouts_and_colours():
    """A 1/d² axis in Å reads in Å on hover (Sharpen's Guinier: shell 40 of a 200 Å box
    is 5 Å); an off-scale mark says its own value (BestMicrographs); class 9 keeps its colour in the 3D comparison;
    class_history stays in Results."""
    import shutil
    import subprocess
    js = open(os.path.join(WEB, "plots.js"), encoding="utf-8").read()
    assert "if (sq) return q > 0 ? num(Math.sqrt(K2 / q)) + ' Å' : '∞';" in js and "l.says" in js
    if shutil.which("node"):
        code = ("const src=require('fs').readFileSync(process.argv[1],'utf8');"
                "eval(src.slice(src.indexOf('  function num(v)'), src.indexOf('  const say = ')));"
                "const d=[10,6,5,4]; const r=reader('resolution (Å), on a 1/d² axis', {v:d.map(x=>1/(x*x)), text:d.map(String)});"
                "process.stdout.write(r.name + '|' + r.read(0.04));")
        out = subprocess.run([shutil.which("node"), "-e", code, os.path.join(WEB, "plots.js")], capture_output=True,
                             text=True, encoding="utf-8", timeout=60).stdout
        assert out == "resolution|5 Å", out
    dash = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    assert "const C10 = [...CelerisVolume.MAPCOLORS.slice(0, 8), '#9c755f', '#bab0ac'];" in dash
    assert "b(f) === 'class_history'" not in dash
    assert "if (seen.has(cs[i])) cs[i] = C10.find(x => !cs.includes(x)) || cs[i];" in dash and "sort((x, y) => x[0] - y[0])" in dash
    cs = open(os.path.join(WEB, "classstats.js"), encoding="utf-8").read()
    assert "[...COLORS().slice(0, 8), '#9c755f', '#bab0ac']" in cs


def test_an_off_scale_mark_says_its_value_in_the_figure_data():
    """figjson: a line with gid "hover:a|b" carries those words per point (bestmics' marks past 50 Å)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from celeris import figjson
    fig, ax = plt.subplots()
    ax.plot([1, 2], [3, 4], "o")
    ax.plot([4, 8], [6.7, 6.7], "^", gid="hover:4 micrographs: 60 Å (off the scale)|8 micrographs: 75 Å (off the scale)")
    d = figjson.figure_spec(fig)
    plt.close(fig)
    lines = [ln for p in d["panels"] for ln in p["lines"]]
    assert [ln.get("says") for ln in lines] == [None, ["4 micrographs: 60 Å (off the scale)", "8 micrographs: 75 Å (off the scale)"]]


def test_a_guinier_axis_reads_in_angstrom_with_one_tick_or_none():
    """plots.js: the label 'resolution (Å), on a 1/d² axis' names the axis: a point at 1/d² = 0.01 reads 10 Å even
    with a single tick label (a tick rule that needs two fails here)."""
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("needs node")
    code = ("const src=require('fs').readFileSync(process.argv[1],'utf8');"
            "eval(src.slice(src.indexOf('  function num(v)'), src.indexOf('  const say = ')));"
            "const a=reader('resolution (Å), on a 1/d² axis', {v:[0.04], text:['5']}), b=reader('resolution (Å), on a 1/d² axis', null);"
            "process.stdout.write(a.read(0.01) + '|' + b.read(0.04));")
    out = subprocess.run([shutil.which("node"), "-e", code, os.path.join(WEB, "plots.js")], capture_output=True,
                         text=True, encoding="utf-8", timeout=60).stdout
    assert out == "10 Å|5 Å", out
