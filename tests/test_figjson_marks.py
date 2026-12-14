# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The interactive figure shows what the saved picture shows: every kind of mark the figure functions use is in
x.plot.json where the PNG has it, and web/plots.js draws it there (build() run with node).

    CELERIS_DEVICE=cpu pytest -q tests/test_figjson_marks.py
"""
import json
import os
import shutil
import subprocess

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import EllipseCollection, LineCollection, PatchCollection  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from celeris import figjson, figlight, jobdata  # noqa: E402

JS = os.path.join(os.path.dirname(figjson.__file__), "web", "plots.js")
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="needs node")


def panel(draw, **kw):
    fig, ax = plt.subplots(**kw)
    draw(ax)
    spec = json.loads(json.dumps(figjson._clean(figjson.figure_spec(fig))))
    plt.close(fig)
    return spec, spec["panels"][0]


def build(spec, width=800):
    src = ("global.window = {}; global.document = {}; eval(require('fs').readFileSync(process.argv[1], 'utf8'));\n"
           "const a = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           "const th = {surface: '#161920', ink: '#fff', ink2: '#ccc', ink3: '#888', axis: '#555', grid: '#333', line: '#444',"
           " well: '#111', font: 'sans-serif'};\n"
           "process.stdout.write(JSON.stringify(window.CelerisPlots.build(a.spec, th, a.width, {})));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(dict(spec=spec, width=width)), capture_output=True,
                       text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _limits(ax):
    ax.plot([1, 10, 100], [5, 50, 500], color="#3987e5")
    ax.set_xscale("log")
    ax.set_ylim(0, 600)
    ax.axvline(20, color="#d95926", ls="--", label="limit")
    ax.axhline(143, color="#767a86")


def test_reference_lines_say_which_side_spans_the_panel():
    _, p = panel(_limits)
    data, v, h = p["lines"]
    assert "xfrac" not in data and "yfrac" not in data
    assert v["yfrac"] and "xfrac" not in v and v["x"] == [20, 20] and v["y"] == [0, 1]
    assert h["xfrac"] and "yfrac" not in h and h["y"] == [143, 143]


@needs_node
def test_reference_lines_cross_the_whole_panel():
    spec, _ = panel(_limits)
    for sp in (spec, _as_version_1(spec)):             # (figures saved before the sides were recorded too)
        b = build(sp)
        v = next(s for s in b["layout"]["shapes"] if s["line"]["color"] == "#d95926")
        h = next(s for s in b["layout"]["shapes"] if s["line"]["color"] == "#767a86")
        assert (v["xref"], v["yref"], v["x0"], v["x1"], v["y0"], v["y1"]) == ("x", "y domain", 20, 20, 0, 1)
        assert v["line"]["dash"] == "dash"
        assert (h["xref"], h["yref"], h["y0"], h["y1"], h["x0"], h["x1"]) == ("x domain", "y", 143, 143, 0, 1)
        assert len([t for t in b["traces"] if t.get("line", {}).get("color") == "#3987e5"]) == 1


def _as_version_1(spec):
    s = json.loads(json.dumps(spec))
    s["version"] = 1
    for p in s["panels"]:
        for ln in p["lines"]:
            ln.pop("xfrac", None), ln.pop("yfrac", None)
    return s


@needs_node
def test_a_measured_line_from_0_to_1_stays_a_line():
    spec, _ = panel(lambda ax: (ax.plot([0, 1], [3, 3], color="#3987e5"), ax.set_xlim(0, 5)))
    b = build(spec)
    assert not b["layout"]["shapes"] and any(t["x"] == [0, 1] for t in b["traces"])


def test_circles_on_a_picture():
    def draw(ax):
        ax.imshow(np.zeros((64, 64)), cmap="gray")
        ax.add_patch(Circle((20, 30), 5, fill=False, color="#3987e5", lw=0.8, ls="--"))
        ax.add_patch(Circle((40, 10), 5, fill=False, color="#3987e5", lw=0.8, ls="--"))
        ax.add_collection(PatchCollection([Circle((50, 50), 4)], facecolor="none", edgecolor="#d95926", lw=1.8))
    _, p = panel(draw)
    by = {s["color"]: s for s in p["segments"]}
    blue, red = by["#3987e5"], by["#d95926"]
    assert len(p["segments"]) == 2 and blue["dash"] == "--" and blue["x"].count(None) == 2
    x = np.array([v for v in blue["x"][:blue["x"].index(None)]])
    y = np.array([v for v in blue["y"][:blue["y"].index(None)]])
    assert np.allclose(np.hypot(x - 20, y - 30), 5, atol=0.05) and len(x) > 12
    assert max(v for v in red["x"] if v is not None) == pytest.approx(54, abs=0.05)
    assert "lines" in p and not p["lines"]              # still a picture (no axes drawn round it)


@needs_node
def test_marks_on_a_picture_are_drawn_over_it():
    def draw(ax):
        ax.imshow(np.zeros((64, 64)), cmap="gray")
        ax.set_xticks([]), ax.set_yticks([])
        ax.add_patch(Circle((20, 30), 5, fill=False, color="#3987e5", lw=1))
    spec, _ = panel(draw)
    b = build(spec)
    assert b["layout"]["images"][0]["layer"] == "below"
    assert any(t.get("line", {}).get("color") == "#3987e5" for t in b["traces"])


def test_step_histograms():
    rng = np.random.default_rng(0)
    v = rng.normal(size=500)
    n, e = np.histogram(v, 20)

    def draw(ax):
        ax.hist(v, 20, histtype="step", lw=1.8, color="#d95926", label="measured")
        ax.stairs(n * 2, e, lw=1.2, color="#199e70", label="twice")
        ax.hist(v, 20, histtype="stepfilled", color="#767a86", alpha=0.4, label="filled")
    _, p = panel(draw)
    by = {ln["label"]: ln for ln in p["lines"]}
    assert set(by) == {"measured", "twice"}
    assert max(y for y in by["measured"]["y"] if y is not None) == n.max()
    assert max(y for y in by["twice"]["y"] if y is not None) == 2 * n.max()
    f, = p["fills"]
    assert f["label"] == "filled" and f["alpha"] == pytest.approx(0.4) and max(f["y"]) == n.max()


@needs_node
def test_hatched_bars_are_seen():
    spec, p = panel(lambda ax: ax.bar([0, 1], [3, 4], color="none", edgecolor="#767a86", hatch="////"))
    assert all(b["edge"] == "#767a86" and b["hatch"] and b["alpha"] == 0 for b in p["bars"])
    t, = [t for t in build(spec)["traces"] if t["type"] == "bar"]
    assert t["marker"]["line"]["color"] == "#767a86" and t["marker"]["line"]["width"] > 0
    assert t["marker"]["pattern"]["shape"] == "/" and t["marker"].get("opacity", 1) == 1 and t["y"] == [3, 4]


@needs_node
def test_marker_shapes_open_markers_and_sizes():
    def draw(ax):
        ax.scatter([1, 2], [1, 2], s=40, marker="s", facecolors="none", edgecolors="#d03b3b", label="missed")
        ax.scatter([1, 2], [2, 1], s=18, marker="x", color="#d95926")
        ax.scatter([1, 2, 3], [3, 3, 3], s=[10, 40, 90], color="#3987e5")
    spec, p = panel(draw)
    a, x, o = p["scatter"]
    assert (a["marker"], a["open"], a["colors"]) == ("s", True, ["#d03b3b"]) and x["marker"] == "x" and o["marker"] == "o"
    assert x["colors"] == ["#d95926"] and o["sizes"] == [10, 40, 90]
    t = [t for t in build(spec)["traces"] if t.get("mode") == "markers"]
    assert [q["marker"]["symbol"] for q in t] == ["square-open", "x-thin-open", "circle"]
    assert t[0]["marker"]["color"] == "#d03b3b" and len(t[2]["marker"]["size"]) == 3


def test_line_sets_keep_their_colours_and_step_curves_their_steps():
    def draw(ax):
        ax.add_collection(LineCollection([[(0, 0), (1, 1)], [(1, 1), (2, 0)], [(2, 0), (3, 1)]],
                                         colors=["#3987e5", "#d95926", "#3987e5"]))
        ax.step([0, 1, 2], [1, 2, 3], where="mid")
        ax.set_xlim(0, 3)
    _, p = panel(draw)
    assert {s["color"]: s["x"].count(None) for s in p["segments"]} == {"#3987e5": 2, "#d95926": 1}
    assert p["lines"][0]["step"] == "mid"


@needs_node
def test_labels_beside_a_point_stand_at_the_point():
    """annotate(text, xy, xytext=(6, 4), textcoords="offset points"): (6, 4) was exported as the place in the data."""
    def draw(ax):
        ax.plot([100, 200], [10, 20])
        ax.annotate("frame 1", (100, 10), xytext=(6, 4), textcoords="offset points")
    spec, p = panel(draw)
    t, = p["texts"]
    assert (t["x"], t["y"], t["dx"], t["dy"], t["ref"]) == (100, 10, 6, 4, "data")
    a, = [a for a in build(spec)["layout"]["annotations"] if a["text"] == "frame 1"]
    assert (a["x"], a["y"]) == (100, 10) and a["xshift"] > 0 and a["yshift"] > 0


def test_a_panel_with_a_mark_the_format_lacks_is_a_picture():
    def draw(ax):
        ax.add_collection(EllipseCollection([5], [3], [0], units="points", offsets=[(0.5, 0.5)],
                                            offset_transform=ax.transData))
    _, p = panel(draw)
    assert p["raster"].startswith("data:image/png")


def test_the_light_redraw_and_the_data_readers_follow(tmp_path):
    def draw(ax):
        _limits(ax)
        ax.add_patch(Circle((20, 300), 5, fill=False, color="#199e70", lw=1))
        ax.annotate("peak", (10, 50), xytext=(6, 4), textcoords="offset points")
    spec, _ = panel(draw)
    assert figlight.redraw(spec, dpi=60)[:4] == b"\x89PNG"
    f = tmp_path / "x.plot.json"
    f.write_text(json.dumps(spec), encoding="utf-8")
    s = jobdata.figure_data(str(f))["panels"][0]["series"]
    assert [q["kind"] for q in s] == ["line", "limit", "limit", "segments"]
    v, h = s[1], s[2]
    assert (v["axis"], v["at"], v["label"]) == ("x", 20, "limit") and (h["axis"], h["at"]) == ("y", 143)


@needs_node
def test_hover_names_the_axes_with_their_units():
    """FSC over spatial frequency labelled in Å: the hover box read "0.25, 0.143" (1/Å) under an axis in Å."""
    from celeris import plotstyle

    def fsc(ax):
        ax.plot([0.1, 0.25, 0.4], [1, 0.5, 0.143], label="corrected", color="#3987e5")
        ax.axhline(0.143, color="#767a86", ls="--")
        plotstyle.res_axis(ax, nyquist=0.5)
        ax.set_ylabel("FSC")
    b = build(panel(fsc)[0])
    t = next(t for t in b["traces"] if t.get("name") == "corrected")
    assert t["customdata"][1] == "resolution 4 Å<br>FSC 0.5" and t["hovertemplate"].startswith("<b>corrected</b>")
    assert any("FSC 0.143" in t["hovertemplate"] for t in b["traces"])          # the limit says its value

    def hist(ax):
        ax.bar([0.5, 1.5, 2.5], [1200, 30, 4], width=1.0)
        ax.set_xlabel("motion (Å)"), ax.set_ylabel("micrographs")
    t = next(t for t in build(panel(hist)[0])["traces"] if t["type"] == "bar")
    assert t["customdata"][0] == "motion 0 to 1 Å<br>micrographs 1,200"

    def named(ax):
        ax.bar([0, 1], [10, 20], width=0.6)
        ax.set_xticks([0, 1], ["class 1", "class 2"]), ax.set_ylabel("share (%)")
    t = next(t for t in build(panel(named)[0])["traces"] if t["type"] == "bar")
    assert t["customdata"] == ["class 1<br>share 10%", "class 2<br>share 20%"]


@needs_node
def test_labels_on_logarithmic_axes_stand_at_their_value():
    """Plotly takes an annotation's place on a logarithmic axis as the exponent: the labels were outside the panel."""
    def draw(ax):
        ax.plot([1, 2], [1, 100])
        ax.set_yscale("log")
        ax.text(1.5, 10, "cap")
    a, = [a for a in build(panel(draw)[0])["layout"]["annotations"] if a["text"] == "cap"]
    assert (a["x"], a["y"]) == (1.5, pytest.approx(1))


@needs_node
def test_hollow_markers_of_a_line_stay_hollow():
    spec, p = panel(lambda ax: ax.plot([1], [2], "o", ms=8, mfc="none", mec="#d95926", mew=1.3))
    assert p["lines"][0]["open"] and p["lines"][0]["edge"] == "#d95926"
    m, = [t["marker"] for t in build(spec)["traces"] if t.get("marker")]
    assert m["symbol"] == "circle-open" and m["line"]["color"] == "#d95926"
    assert "open" not in panel(lambda ax: ax.plot([1, 2], [2, 3], "o-"))[1]["lines"][0]


@needs_node
@pytest.mark.parametrize("ticks", [(30, 20), (20,)])
def test_hover_reads_resolution_with_few_ticks(ticks):
    def draw(ax):
        ax.plot([0.03, 0.04, 0.05], [1, 2, 3])
        ax.set_xticks([1 / r for r in ticks], [str(r) for r in ticks])
        ax.set_xlabel("resolution (Å)")
    t = next(t for t in build(panel(draw)[0])["traces"] if t.get("customdata"))
    assert "25 Å" in t["customdata"][1]


@needs_node
def test_small_things_as_in_the_picture():
    """No ticks made up on a picture, two-line tick labels, the ring round a marker, a bold title, small values."""
    def draw(ax):
        ax.scatter([1], [1], s=70, marker="X", color="#199e70", edgecolors="#ffffff", linewidths=0.8)
        ax.set_xticks([0, 1], ["mode 1\nreproducible", "mode 2\nnoise"])
        ax.set_yticks([])
        ax.figure.text(0.01, 0.98, "Modes", fontweight="bold")
        ax.plot([0, 1, 2], [1.234567e-6, 2e-7, 0.5])
    spec, p = panel(draw)
    assert p["yticks"] == dict(v=[], text=[]) and p["lines"][0]["y"] == [1.234567e-06, 2e-07, 0.5]
    b = build(spec)
    assert b["layout"]["yaxis"]["tickvals"] == []
    assert b["layout"]["xaxis"]["ticktext"] == ["mode 1<br>reproducible", "mode 2<br>noise"]
    assert b["layout"]["annotations"][0]["text"] == "<b>Modes</b>"
    m = next(t for t in b["traces"] if t.get("mode") == "markers")["marker"]
    assert (m["symbol"], m["line"]["color"]) == ("x", "#ffffff")


@needs_node
def test_hover_reads_fourier_shells_labelled_in_angstrom_with_two_ticks():
    """Polish: shells of a 120 Å box, ticks at shells 6 and 12 labelled 20 and 10 Å: shell 8 reads 15 Å."""
    def draw(ax):
        ax.plot([4, 8, 16], [1, 2, 3])
        ax.set_xticks([6, 12], ["20", "10"])
        ax.set_xlabel("resolution (Å)")
    t = next(t for t in build(panel(draw)[0])["traces"] if t.get("customdata"))
    assert "15 Å" in t["customdata"][1]
