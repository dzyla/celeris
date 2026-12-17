# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A running 3D job's live evidence (live.py, abinitio._live / _angle_hist, dash.js liveFsc / liveAngles): the half-map
FSC of each refinement step (and every step's before it: fsc_history, kept after the job as data/jNNN_fsc_history.json)
and the orientations as a tilt x rot histogram with how evenly
they cover the sphere. CPU only; the drawing in a browser when playwright is there."""
import json
import os
import time

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris.project import Project


def _random_rot(n, tilt_sd=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    rot = torch.rand(n, generator=g) * 360 - 180
    tilt = (torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)) if tilt_sd is None
            else (90 + tilt_sd * torch.randn(n, generator=g)).clamp(0, 180))
    return ab.euler_to_matrix(rot, tilt, torch.zeros(n))


def test_angle_hist_tells_even_from_preferred():
    even, side = ab._angle_hist(_random_rot(20000)), ab._angle_hist(_random_rot(20000, tilt_sd=8))
    assert even["n"] == 20000 and sum(map(sum, even["counts"])) == pytest.approx(20000)
    assert len(even["counts"]) == ab.ANGLE_BINS[0] and len(even["counts"][0]) == ab.ANGLE_BINS[1]
    assert even["coverage"] > 0.98 and even["half_in"] > 0.35
    assert side["coverage"] < 0.6 and side["half_in"] < 0.15
    w = ab._angle_hist(_random_rot(3), torch.tensor([10.0, 0.0, 5.0]))           # weighted: class averages by particles
    assert w["n"] == 15


def test_live_record_has_fsc_and_angles(tmp_path):
    from celeris.live import FSC_POINTS, live_dir, live_maps
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Refine3D", dict(sym="C1"), [], "live")
    vol = torch.zeros(16, 16, 16)
    n = 4
    with live_maps(p, j, every_s=0.0, size=16):
        for it in range(1, n + 1):
            f = torch.linspace(1, 0, 9) ** it
            ab._live("refine", it, n, [vol], [8.0 / it], 2.0, fsc=[f], box_a=32.0, poses=_random_rot(500, seed=it),
                     extra=dict(envelope_a=20.0 + it))
            time.sleep(0.3)
        rec = os.path.join(live_dir(j), "live3d.json")
        for _ in range(50):
            if os.path.exists(rec) and json.load(open(rec, encoding="utf-8"))["it"] == n:
                break
            time.sleep(0.1)
        d = json.load(open(rec, encoding="utf-8"))
    assert d["envelope_a"] == 24.0
    assert d["fsc"]["box_a"] == 32.0 and d["fsc"]["it"] == n and len(d["fsc"]["curves"][0]) == 9
    assert d["fsc"]["curves"][0][1] == pytest.approx(float((torch.linspace(1, 0, 9) ** n)[1]), abs=1e-3)
    # every iteration's curve, oldest first, survives in the record (a reload draws them all)
    h = d["fsc_history"]
    assert [e["it"] for e in h] == list(range(1, n + 1)) and all(e["stage"] == "refine" and e["box_a"] == 32.0 for e in h)
    for e in h:
        assert e["step"] == 1 and e["curves"][0][1] == pytest.approx(float((torch.linspace(1, 0, 9) ** e["it"])[1]), abs=1e-3)
    assert "fsc_prev" not in d
    assert d["angles"]["n"] == 500 and d["angles"]["stage"] == "refine"
    # the job keeps them when it ends (the finished FSC card's "earlier iterations"); the live folder goes
    assert not os.path.exists(live_dir(j))
    kept = json.load(open(j.find("fsc_history.json"), encoding="utf-8"))["fsc_history"]
    assert [e["it"] for e in kept] == list(range(1, n + 1))
    # steps between snapshots are kept too, and long curves are thinned to at most FSC_POINTS shells
    j2 = p.new_job("Refine3D", dict(sym="C1"), [], "live2")
    with live_maps(p, j2, every_s=3600.0, size=16):
        for it in range(1, 6):
            ab._live("refine", it, 10, [vol], [8.0], 2.0, fsc=[torch.linspace(1, 0, 2 * FSC_POINTS + 5)], box_a=500.0)
    kept = json.load(open(j2.find("fsc_history.json"), encoding="utf-8"))["fsc_history"]
    assert len(kept) == 5 and kept[0]["step"] == 3 and len(kept[0]["curves"][0]) <= FSC_POINTS


def test_live_cards_drawn_in_a_browser(tmp_path):
    """liveFsc / liveAngles on a page with the dashboard's scripts (the job's live record as the page receives it)."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    import socket
    import subprocess
    import sys
    root = str(tmp_path / "prj")
    Project(root)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    pr = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                           "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    cur = [1, 0.99, 0.9, 0.7, 0.4, 0.1, 0.0]
    rec = dict(it=3, fsc=dict(box_a=320.0, it=3, stage="refine", curves=[cur]),
               fsc_history=[dict(it=k, stage="refine", box_a=320.0, step=1, curves=[c]) for k, c in
                            ((1, [1, 0.95, 0.6, 0.3, 0.1, 0.0, 0.0]), (2, [1, 0.98, 0.8, 0.5, 0.2, 0.0, 0.0]), (3, cur))],
               angles=dict(ab._angle_hist(_random_rot(2000, tilt_sd=8)), it=3, stage="refine"))
    try:
        for line in pr.stdout:
            if "Celeris dashboard on" in line:
                break
        try:
            with sync_playwright() as pw:
                b = pw.chromium.launch()
                pg = b.new_page()
                errors = []
                pg.on("pageerror", lambda e: errors.append(str(e)))
                pg.goto(f"http://127.0.0.1:{port}/project", wait_until="domcontentloaded")
                pg.wait_for_function("typeof liveFsc === 'function' && !!window.CelerisPlots", timeout=30000)
                out = pg.evaluate("""async d => {
                    document.body.insertAdjacentHTML('beforeend', '<div id="l3f" style="width:400px"></div><div id="l3a" style="width:400px"></div><p id="l3an"></p>');
                    const P = await CelerisPlots.plotly(), T = THEME();
                    liveFsc(P, T, d); liveAngles(P, T, d);
                    const f = document.getElementById('l3f'), a = document.getElementById('l3a');
                    return [f.data.length, f.data.map(x => x.name), a.data[0].type, document.getElementById('l3an').textContent,
                            f.data.map(x => x.line.color), f.data.map(x => x.line.width), (f.layout.annotations || []).map(x => x.text),
                            a.data[0].colorscale.map(x => x[1])]; }""", rec)
                b.close()
        except Exception as ex:                          # noqa: BLE001 - no browser installed
            if "Executable doesn't exist" in str(ex) or "playwright install" in str(ex):
                pytest.skip("needs playwright's Chromium")
            raise
    finally:
        pr.terminate()
        pr.wait(timeout=30)
    assert out[0] == 3 and out[1] == ["iteration 1", "iteration 2", "iteration 3 (now)"], out
    assert len(set(out[4])) == 3 and out[5][-1] > out[5][0], out          # each age its own colour, the newest widest
    assert out[6] and out[6][0].startswith("it 3"), out                    # the newest labelled with its iteration
    assert out[2] == "heatmap" and "preferred orientation" in out[3], out
    from celeris.plotstyle import _TOKENS
    assert [c.lower() for c in out[7]] == _TOKENS["dark"]["views"], out    # the angular distribution figure's scale
    assert not errors, errors
