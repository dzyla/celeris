# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What figures and pages say is what was measured: no best and worst direction where the directional FSC was not
measured, no histogram of a fit nobody computed, particles counted once, the symmetry of the poses in export commands.

    CELERIS_DEVICE=cpu pytest -q tests/test_figures_say.py
"""
import json
import types

import numpy as np
import pytest

from celeris import exportjob, mapscore, plots3d
from celeris.plots_dewedge import training_figure


def _spec(path):
    return json.load(open(str(path)[:-4] + ".plot.json", encoding="utf-8"))


def _words(spec):
    out = [t["text"] for t in spec["texts"]]
    for p in spec["panels"]:
        out += [t["text"] for t in p.get("texts", ())] + [p.get("title", ""), p.get("ylabel", ""), p.get("xlabel", "")]
        out += [i["label"] for i in (p.get("legend") or {}).get("items", ())]
    return " | ".join(out)


def _cones(status):
    rng = np.random.default_rng(0)
    u = rng.normal(size=(60, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = rng.uniform(3, 5, 60)
    k = np.arange(40) / 160.0
    f = np.clip(1.2 - k[None] * r[:, None], 0, 1)
    return dict(res_a={0.143: r}, directions=u, fsc=f, fsc_global=f.mean(0), box_a=160.0, shells=40, half_angle_deg=20.0,
                global_res_a={0.143: 3.6}, sphericity={0.143: 0.9, 0.5: 0.9}, cfar=0.6, anisotropy=1.6, status=status,
                cone_measured=np.full(60, status == "measured"), measured_share=0.0)


@pytest.mark.parametrize("status", ["measured", "not measured"])
def test_directional_fsc_names_a_best_direction_only_when_measured(tmp_path, monkeypatch, status):
    from celeris import diagnostics as dg
    monkeypatch.setattr(dg, "directional_summary", lambda d: dict(status=status, warnings=[]))
    p = tmp_path / "d.png"
    dg.directional_fsc_figure(str(p), _cones(status), "test")
    w = _words(_spec(p))
    assert ("worst cone" in w) == ("best cone" in w) == (status == "measured")
    assert ("not measured" in w) == (status != "measured") and "mask too small" not in w
    assert bool(_spec(p)["panels"][1]["bars"]) == (status == "measured")


@pytest.mark.parametrize("fit", [np.ones(500, np.float32), np.zeros(500), None, np.full(500, np.nan)])
def test_no_histogram_of_a_fit_nobody_computed(tmp_path, fit):
    sh = np.random.default_rng(0).normal(size=(500, 2))
    p = tmp_path / "p.png"
    plots3d.particle_stats_figure(str(p), fit, np.ones(500, bool), sh, None, "test")
    s = _spec(p)
    assert not s["panels"][0]["bars"] and s["panels"][1]["bars"] and not s["panels"][2]["bars"]
    w = _words(s)
    assert "measures no fit" in w and "were not refined" in w
    plots3d.particle_stats_figure(str(p), sh[:, 0], np.arange(500) > 50, sh, np.abs(sh[:, 0]), "test")
    s = _spec(p)
    assert all(q["bars"] for q in s["panels"]) and "used (449)" in _words(s)


def test_rebalanced_bins_count_each_particle_once_in_the_legend(tmp_path):
    p = tmp_path / "b.png"
    plots3d.bins_figure(str(p), np.array([40, 20, 0, 4]), np.array([10, 10, 0, 4]), 10, "test", 32, 12, 2)
    w = _words(_spec(p))
    assert "before (32 particles)" in w and "after (12 particles)" in w and "2 equivalent directions" in w


def test_cones_without_a_measurement_are_grey_on_the_map(tmp_path, monkeypatch):
    from celeris import diagnostics as dg
    monkeypatch.setattr(dg, "directional_summary", lambda d: dict(status="measured", warnings=[]))
    d = _cones("measured")
    d["cone_measured"] = np.arange(60) >= 15
    p = tmp_path / "d.png"
    sizes = []
    real = dg.plt.Axes.scatter if hasattr(dg, "plt") else __import__("matplotlib.axes", fromlist=["Axes"]).Axes.scatter
    monkeypatch.setattr("matplotlib.axes.Axes.scatter", lambda ax, x, y, *a, **k: (sizes.append((len(x), "c" in k)), real(ax, x, y, *a, **k))[1])
    dg.directional_fsc_figure(str(p), d, "test")
    assert sizes == [(30, False), (90, True)]


def test_scores_carried_with_the_poses_are_not_called_a_fit(tmp_path):
    sh, p = np.random.default_rng(0).normal(size=(500, 2)), tmp_path / "p.png"
    plots3d.particle_stats_figure(str(p), sh[:, 0] + 9, np.ones(500, bool), sh, None, "test", carried=True)
    s = _spec(p)
    plots3d.particle_stats_figure(str(p), np.ones(500), np.ones(500, bool), sh, None, "test", carried=True)
    assert "came without a score" in _words(_spec(p))
    plots3d.particle_stats_figure(str(p), sh[:, 0] + 9, np.ones(500, bool), sh, None, "test", carried=True)
    s = _spec(p)
    assert s["panels"][0]["bars"] and "correlation" not in s["panels"][0]["xlabel"] and "Fit to the map" not in _words(s)


def test_dewedge_names_cubes_that_also_chose_the_network(tmp_path):
    p, v = tmp_path / "t.png", [0.1, 0.2, 0.3]
    training_figure(str(p), dict(step=[1, 2, 3], train=v, val=v, val_identity=0.5),
                    dict(k=[0.01, 0.02, 0.03], wedge_cc=v, measured_cc=v, measured_cc_raw=v, internal=True, report_is_selection=True,
                         in_sample=False), 10.0)
    assert "in-sample" not in (w := _words(_spec(p))) and "chose the saved network" in w and "held-out cubes" in w


@pytest.mark.parametrize("internal", [False, True])
def test_dewedge_says_when_nothing_was_held_out(tmp_path, internal):
    p = tmp_path / "t.png"
    v = [0.1, 0.2, 0.3]
    training_figure(str(p), dict(step=[1, 2, 3], train=v, val=v, val_identity=0.5),
                    dict(k=[0.01, 0.02, 0.03], wedge_cc=v, measured_cc=v, measured_cc_raw=v, internal=internal, in_sample=internal), 10.0)
    w = _words(_spec(p))
    assert ("in-sample" in w) == internal and ("never saw" in w) == ("held-out cubes" in w) == (not internal)


def test_the_last_iteration_is_not_called_final(tmp_path):
    p = tmp_path / "h.png"
    h = [dict(it=i, res=[20.0 - i], align_res=25, step=7.5, moved=0.5) for i in range(3)]
    plots3d.refine_history_figure(str(p), h, "test")
    assert "last iteration 18.00" in _words(_spec(p)) and "final" not in _words(_spec(p))


def test_mapscore_examples_say_what_the_threshold_does():
    z = np.array([1.0, 2.0, 3.0])
    assert [mapscore._fate(z, t) for t in (0, 9, 2)] == [" (kept)", " (removed)", " (2 of 3 kept)"]


def test_export_commands_carry_the_poses_symmetry(monkeypatch):
    r = dict(star="p.star", out="/x", relative=True, no_ctf=False, kind="3d", diameter=180.0, sym="D2")
    cmds = exportjob.instructions(r)["relion"]["commands"]
    assert sum("--sym D2" in c for c in cmds) == 2 and not any("--sym C1" in c for c in cmds)
    from celeris import jobinputs, symalign
    monkeypatch.setattr(jobinputs, "poses_of", lambda p, j: j)
    for typ, sym, copies, want in (("Refine3D", "D2", False, "D2"), ("Refine3D", "I1", False, "I1"), ("Refine3D", "C7", True, "C1"),
                                   ("SubParticles", "C3", True, "C3"), ("SymExpand", "D2", False, "C1"), ("HelicalRefine", "H", False, "C1")):
        monkeypatch.setattr(symalign, "applied_sym", lambda p, j, default="C1", s=sym: s)
        assert exportjob.poses_sym(None, types.SimpleNamespace(type=typ), None, copies) == want


def test_directional_fsc_panels_stay_below_the_title_whatever_the_warnings(tmp_path, monkeypatch):
    """Long warnings wrap to several lines; the figure grows for them and no panel reaches the title block."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from celeris import diagnostics as D
    from celeris.plotstyle import top
    rng = np.random.default_rng(0)
    u = rng.normal(size=(40, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    f = np.clip(1 - np.linspace(0, 1.2, 20)[None, :] + 0.05 * rng.normal(size=(40, 20)), -0.1, 1)
    d = dict(res_a={0.143: np.full(40, 8.0)}, directions=u, fsc=f, fsc_global=f.mean(0), shells=20, box_a=200.0,
             half_angle_deg=20.0, global_res_a={0.143: 8.0}, cfar=0.5, anisotropy=1.2, sphericity={0.143: 0.9})
    seen = []
    monkeypatch.setattr(plt, "close", lambda fig=None: seen.append(fig) if hasattr(fig, "axes") else None)
    D.directional_fsc_figure(str(tmp_path / "f.png"), d, "job", saved=dict(status="not measured", warnings=["x " * 300] * 3))
    fig = seen[-1]
    assert fig.get_figheight() > 4.2
    for ax in fig.axes:
        assert ax.get_position().y1 <= top(fig) + 1e-6, ax.get_position()
