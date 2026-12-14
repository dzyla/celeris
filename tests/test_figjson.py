# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every themed figure also writes x.plot.json for the dashboard's interactive plot: curves with their colours and
legend, images, and a picture of panels the format does not describe (map projections, colour bars).

    pytest -q tests/test_figjson.py
"""
import json
import os

import numpy as np

from celeris import plots3d


def test_plot_json_next_to_png(tmp_path):
    p = str(tmp_path / "fsc.png")
    plots3d.fsc_figure(p, [("soft sphere", np.linspace(1, 0, 50)), ("no mask", np.linspace(1, 0, 50) ** 2)],
                       300.0, 1.2, "test")
    j = json.load(open(str(tmp_path / "fsc.plot.json"), encoding="utf-8"))
    panel = next(q for q in j["panels"] if q.get("lines"))
    assert any(len(l["x"]) >= 49 for l in panel["lines"]) and panel["xticks"]["text"]     # shells 1 .. 49
    assert [i["label"].split()[0] for i in panel["legend"]["items"]] == ["soft", "no"]


def test_projection_panels_are_pictures(tmp_path):
    rng = np.random.default_rng(0)
    plots3d.views_figure(str(tmp_path / "views.png"), rng.uniform(-180, 180, 500),
                         np.degrees(np.arccos(rng.uniform(-1, 1, 500))), "test", None)
    j = json.load(open(str(tmp_path / "views.plot.json"), encoding="utf-8"))
    pics = [q for q in j["panels"] if "raster" in q]
    assert len(pics) == 3                                       # the sky map, its colour bar and the bar's "none" swatch
    assert all(q["raster"].startswith("data:image/png;base64,") for q in pics)
    bars = [q for q in j["panels"] if "raster" not in q]                          # particles per latitude band
    assert len(bars) == 1 and bars[0]["bars"] and all(b["horiz"] for b in bars[0]["bars"])
    assert os.path.exists(str(tmp_path / "views.png"))


def test_error_bars_of_missing_values():
    """Bars with error bars where a value is NaN (a metric a row lacks): the panel is still described, not an error
    (the gains-by-step figure's left panel was left blank on the page)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from celeris.figjson import figure_spec
    fig, a = plt.subplots()
    a.bar(np.arange(3), [0.05, 0.03, np.nan], 0.4, yerr=[0.016, 0.006, 0.0], capsize=3)
    spec = figure_spec(fig)
    plt.close(fig)
    p = spec["panels"][0]
    assert "error" not in p and len(p["bars"]) == 3 and p["segments"]


def test_quiver_arrows_reach_the_interactive_figure():
    """A quiver in data units (the frame-warp field: angles="xy", scale_units="xy") becomes line segments from each
    point to point + (u, v) / scale with a two-stroke head; before, a Quiver was taken for a plain PolyCollection and
    the interactive panel drew no arrows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from celeris.figjson import figure_spec
    fig, a = plt.subplots()
    a.quiver([10.0, 50.0], [20.0, 60.0], [3.0, -2.0], [4.0, 1.0], angles="xy", scale_units="xy", scale=0.5)
    a.set_xlim(0, 100)
    a.set_ylim(100, 0)
    spec = figure_spec(fig)
    plt.close(fig)
    seg = spec["panels"][0]["segments"]
    assert len(seg) == 1 and not spec["panels"][0]["fills"]
    xs, ys = seg[0]["x"], seg[0]["y"]
    assert (xs[0], ys[0], xs[1], ys[1]) == (10.0, 20.0, 16.0, 28.0)          # shaft: (3, 4) / 0.5
    assert xs.count(None) == 6                                               # 2 arrows x (shaft + 2 head strokes)
