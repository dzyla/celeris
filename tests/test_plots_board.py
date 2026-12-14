# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of many panels as boards of cards (web/plots.js split, run with node on figure specs made by figjson):
which panels become one card, the card captions, the layout for a card's width, and what figjson records for them
(frames, spans, contour lines). The drawn page is checked by scripts/dashboard_layout.py."""
import json
import os
import shutil
import subprocess

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from celeris import figjson  # noqa: E402

JS = os.path.join(os.path.dirname(figjson.__file__), "web", "plots.js")
NODE = shutil.which("node")


def split(spec, card_in=None):
    """plots.js split(spec) -> [{title, pictures, n, width, height, pos}] (or None), each plot card laid out for card_in
    inches when given."""
    src = ("global.window = {}; global.document = {}; eval(require('fs').readFileSync(process.argv[1], 'utf8'));\n"
           "const spec = JSON.parse(require('fs').readFileSync(0, 'utf8')), cin = +process.argv[2];\n"
           "const r = window.CelerisPlots.split(spec);\n"
           "process.stdout.write(JSON.stringify(r && r.map(c => { const s = c.free && cin ? c.make(cin) : c.spec;\n"
           "  return {title: c.title, pictures: c.pictures, n: s.panels.length, width: s.width, height: s.height,\n"
           "          pos: s.panels.map(p => p.pos), titles: s.panels.map(p => p.title)}; })));")
    r = subprocess.run([NODE, "-e", src, JS, str(card_in or 0)], input=json.dumps(spec), capture_output=True, text=True,
                       timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _subtract_like():
    """Subtract's figure: three rows of particle | model | result (the particle framed), a histogram and a curve with a
    shaded band."""
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(14, 8.7))
    for r in range(3):
        for c in range(3):
            ax = fig.add_axes([0.02 + 0.2 * c, 0.68 - 0.3 * r, 0.15, 0.24])
            ax.imshow(rng.normal(size=(32, 32)), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(["particle", "subtracted model", "result"][c])
            if c == 0:
                ax.add_patch(Rectangle((-0.5, -0.5), 32, 32, fill=False, edgecolor="#d95926"))
    h = fig.add_axes([0.63, 0.08, 0.15, 0.83])
    h.hist(rng.normal(1, 0.1, 500), 40); h.set_title("Scale per image"); h.set_xlabel("scale"); h.set_ylabel("images")
    s = fig.add_axes([0.83, 0.08, 0.15, 0.83])
    s.plot(np.linspace(0, 0.35, 50), np.linspace(1, 2, 50)); s.axvspan(0.02, 0.3, alpha=0.2, color="#767a86")
    s.set_title("Per-shell scale"); s.set_xlabel("spatial frequency (1/Å)")
    spec = figjson.figure_spec(fig)
    plt.close(fig)
    return spec


def test_figjson_frames_spans_contours():
    spec = _subtract_like()
    frame = spec["panels"][0]["bars"]
    assert len(frame) == 1 and frame[0]["outline"] and frame[0]["color"] == "#d95926"
    band = spec["panels"][-1]["bars"]
    assert len(band) == 1 and band[0]["yfrac"] and band[0]["alpha"] == pytest.approx(0.2)
    fig, ax = plt.subplots()
    y, x = np.mgrid[:40, :40]
    ax.imshow(np.zeros((40, 40)))
    ax.contour((x - 20) ** 2 + (y - 20) ** 2, [100], colors="#199e70")
    seg = figjson.figure_spec(fig)["panels"][0]["segments"]
    plt.close(fig)
    assert len(seg) == 1 and seg[0]["color"] == "#199e70" and None in seg[0]["x"]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_board_cards():
    cards = split(_subtract_like())
    assert [c["pictures"] for c in cards] == [True, False, False]
    assert cards[0]["n"] == 9 and cards[0]["title"] == ""                # one grid of pictures, their own titles kept
    assert [c["title"] for c in cards[1:]] == ["Scale per image", "Per-shell scale"]
    assert all(t == "" for c in cards[1:] for t in c["titles"])          # the caption is the card's
    for c in cards[1:]:                                                  # a tall narrow plot takes a card's shape
        assert 0.45 <= c["height"] / c["width"] <= 0.8 + 1e-9
        for p in c["pos"]:
            assert 0 <= p[0] < p[2] <= 1 and 0 <= p[1] < p[3] <= 1
    wide = split(_subtract_like(), card_in=6.0)[1]
    assert wide["width"] == pytest.approx(6.0)                          # laid out for the card: inches = px / 96
    m_left = wide["pos"][0][0] * wide["width"]
    assert m_left == pytest.approx(0.62, abs=1e-6)                      # margin for tick labels + axis title kept in inches


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_labels_beside_the_rows_keep_a_figure_whole():
    """The labels naming each row (mode 1, mode 2) stand beside the panels: cards would leave them out."""
    from celeris.plotstyle import title, warnings_text
    spec = []
    for side in (False, True):
        fig, axs = plt.subplots(2, 3, figsize=(12, 7))
        fig.subplots_adjust(left=0.15, top=0.85, bottom=0.15)
        for ax in axs.flat:
            ax.plot([1, 2], [3, 4])
            ax.set_title("power")
        title(fig, "Modes", "2,000 particles")
        warnings_text(fig, ["few particles"])
        if side:
            fig.text(0.012, 0.7, "mode 1")
        spec.append(json.loads(json.dumps(figjson._clean(figjson.figure_spec(fig)))))
        plt.close(fig)
    assert len(split(spec[0])) == 6 and split(spec[1]) is None
    src = ("global.window = {}; global.document = {}; eval(require('fs').readFileSync(process.argv[1], 'utf8'));\n"
           "process.stdout.write(JSON.stringify(window.CelerisPlots.words(JSON.parse(require('fs').readFileSync(0, 'utf8')))));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(spec[1]), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert json.loads(r.stdout) == dict(sub=["2,000 particles"], side=["mode 1"], warn=["⚠ few particles"])


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_few_panels_drawn_whole():
    fig, (a, b) = plt.subplots(1, 2)
    a.plot([0, 1], [0, 1]); b.plot([0, 1], [1, 0])
    spec = figjson.figure_spec(fig)
    plt.close(fig)
    assert split(spec) is None


def row_labels(spec):
    """plots.js build(spec) drawn whole: the texts of its rotated annotations (row labels of pictures)."""
    src = ("global.window = {}; global.document = {}; eval(require('fs').readFileSync(process.argv[1], 'utf8'));\n"
           "const spec = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           "const th = {surface: '#000', well: '#000', line: '#111', ink: '#fff', ink2: '#ccc', ink3: '#999', axis: '#888',"
           " grid: '#222', font: 'sans-serif'};\n"
           "const r = window.CelerisPlots.build(spec, th, 800);\n"
           "process.stdout.write(JSON.stringify(r.layout.annotations.filter(a => a.textangle === -90).map(a => a.text)));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(spec), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_gallery_with_row_labels_is_one_card(tmp_path):
    """TomoClass3D's classes figure (3 projections x K classes, "along z / y / x" as the first column's axis titles) and
    Class3D's map views (a map per row, its name as the row's axis title): one grid of pictures, so drawn whole as the
    figure is, with its row labels - the labelled first column was taken for plots, cards of their own (uneven
    sizes), and the labels were not drawn (a picture's axes are hidden)."""
    from celeris import plots3d
    from celeris.plots_tomo_refine import tomo_classes_figure
    rng = np.random.default_rng(1)
    maps = [rng.normal(size=(24, 24, 24)).astype(np.float32) for _ in range(3)]
    table = [dict(cls=k + 1, particles=100 * (k + 1), share=(k + 1) / 6, resolution_a=8.0) for k in range(3)]
    tomo_classes_figure(str(tmp_path / "classes.png"), maps, table, 2.7, "TomoClass3D")
    with open(str(tmp_path / "classes.plot.json"), encoding="utf-8") as f:
        spec = json.load(f)
    assert sum(1 for q in spec["panels"] if q.get("ylabel")) == 3
    assert split(spec) is None                                           # one grid: the figure as it is
    assert row_labels(spec) == ["along z", "along y", "along x"]
    plots3d.map_views_figure(str(tmp_path / "views.png"), maps[:2], ["class 1", "class 2"], "Class3D")
    with open(str(tmp_path / "views.plot.json"), encoding="utf-8") as f:
        spec2 = json.load(f)
    assert split(spec2) is None and row_labels(spec2) == ["class 1", "class 2"]
    # beside plots, such a grid is one card with room for its labels
    spec3 = dict(spec, panels=spec["panels"] + _subtract_like()["panels"][-2:])
    cards = split(spec3)
    assert [c["pictures"] for c in cards] == [True, False, False] and cards[0]["n"] == 9
    assert min(q[0] for q in cards[0]["pos"]) * cards[0]["width"] >= 0.3 - 1e-6


def build_layout(spec, width, opts=None):
    """plots.js build(spec, theme, width, opts) -> the Plotly layout it makes."""
    src = ("global.window = {}; global.document = {}; eval(require('fs').readFileSync(process.argv[1], 'utf8'));\n"
           "const a = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           "const th = {surface: '#000', well: '#000', line: '#111', ink: '#fff', ink2: '#ccc', ink3: '#999', axis: '#888',"
           " grid: '#222', font: 'sans-serif'};\n"
           "process.stdout.write(JSON.stringify(window.CelerisPlots.build(a.spec, th, a.width, a.opts).layout));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(dict(spec=spec, width=width, opts=opts or {})),
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _panel(**kw):
    p = dict(pos=[0.15, 0.2, 0.95, 0.75], xlim=[0, 1], ylim=[0, 1], xscale="linear", yscale="linear", axis_on=True,
             lines=[dict(x=[0, 1], y=[0, 1], color="#3987e5", width=1.5, dash="-", marker="None", size=6)],
             scatter=[], bars=[], fills=[], segments=[], images=[], texts=[], title="", xlabel="", ylabel="")
    p.update(kw)
    return p


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_tick_labels_thinned_when_drawn_small():
    """A 1/resolution axis as Polish's "SNR gain" panel saves it (ticks 30, 15, 8, ... crowd at the low end): drawn in a
    narrow card, a tick whose label would stand on the last one kept is left out ("30" was drawn over "15"); at the
    figure's size every tick stays. Vertical axes the same by line height."""
    xt = dict(v=[16.544, 33.088, 62.04, 99.264, 124.08, 165.44, 198.528], text=["30", "15", "8", "5", "4", "3", "2.5"])
    yt = dict(v=[0, 1, 2, 3, 4, 5, 6], text=["0", "1", "2", "3", "4", "5", "6"])
    spec = dict(width=3.0, height=2.4, texts=[], panels=[_panel(xlim=[-10.9, 250.9], ylim=[0.85, 5.74], xticks=xt, yticks=yt)])
    big = build_layout(spec, 900, {"maxFontScale": 1.1})
    assert big["xaxis"]["ticktext"] == xt["text"]
    small = build_layout(spec, 200, {"minFont": 9.5})
    kept = small["xaxis"]["ticktext"]
    assert "30" in kept and "15" not in kept and len(kept) < len(xt["text"])
    pos = [(v + 10.9) / 261.8 * 0.8 * 200 for v in small["xaxis"]["tickvals"]]
    assert all(b - a >= 12 for a, b in zip(pos, pos[1:])), pos
    tiny = build_layout(dict(spec, height=0.8), 200, {"minFont": 9.5})
    assert len(tiny["yaxis"]["ticktext"]) < len(small["yaxis"]["ticktext"])


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_figure_titles_stacked_above_panel_titles():
    """Import's beam-tilt figure (a bold title and a subtitle over two titled panels) drawn in a 420 px card with text
    no smaller than 11 px: the subtitle ran into the first panel's title. The panels move down by a top margin and the
    figure's lines keep their order; at the figure's own size nothing moves."""
    spec = dict(width=8.4, height=4.0, texts=[
        dict(text="Beam-tilt groups", x=0.012, y=0.975, color="#fff", size=12.0, weight="bold"),
        dict(text="001_import_data · 100 movies · one group", x=0.012, y=0.91, color="#aaa", size=9.0)],
        panels=[_panel(pos=[0.09, 0.14, 0.5162, 0.8], title="Beam-shift positions"),
                _panel(pos=[0.639, 0.14, 0.98, 0.8], title="Movies per group")])
    full = build_layout(spec, 806)
    assert full["margin"]["t"] == 0 and full["height"] == round(4.0 * 96)
    small = build_layout(spec, 420, {"minFont": 11})
    t = small["margin"]["t"]
    assert t > 0 and small["height"] == round(4.0 * 96 * 420 / 806) + t
    head, sub, title = small["annotations"][0], small["annotations"][1], small["annotations"][2]
    H = small["height"] - t
    top = lambda a: t + (1 - a["y"]) * H - a.get("yshift", 0)       # noqa: E731 - px from the figure's top
    assert top(head) + 1.25 * head["font"]["size"] <= top(sub) + 0.5
    title_top = t + (1 - title["y"]) * H - title["yshift"] - 1.3 * title["font"]["size"]
    assert top(sub) + 1.25 * sub["font"]["size"] <= title_top + 0.5
