# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The key numbers of a running tomography job (web/tomoview.js liveKpis, run with node): the values are HTML (dash.js
kpiCells), so a tilt series name - taken from the user's file names - is escaped: a series named <img ... onerror=...>
would run script on a running TomoMotionCtf / TomoPick / TomoExtract page (shown in a browser)."""
import json
import os
import shutil
import subprocess

import pytest

from celeris import gallery

JS = os.path.join(os.path.dirname(gallery.__file__), "web", "tomoview.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")
EVIL = '<img src=x onerror="alert(1)">TS_01'


def kpis(type_, series, ls=None):
    src = ("globalThis.window = {}; require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify(window.CelerisTomo.liveKpis(D.type, D.series, D.ls)));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(dict(type=type_, series=series, ls=ls)),
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_series_names_are_escaped():
    ser = [dict(name=EVIL, state="running", tilts=41, done=7), dict(name="TS_02", state="done", tilts=41, done=41)]
    for k in (kpis("TomoMotionCtf", ser), kpis("TomoPick", ser, dict(done=1, total=2, picks=120, left=1, left_s=60)),
              kpis("TomoExtract", ser, dict(done=1, total=2, picks=0))):
        on = [x["v"] for x in k if x["c"] == "working on"]
        assert on and "<img" not in on[0] and "&lt;img" in on[0], k
    k = kpis("TomoMotionCtf", ser)
    assert k[0]["v"] == "1 / 2" and k[1]["v"] == "48 / 82"


def job_kpis(summary):
    src = ("globalThis.window = {}; require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify(window.CelerisTomo.kpis(D)));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(dict(type="SubtomoRefine", status="finished",
                                                                   summary=summary)),
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_subtomorefine_marks_not_a_test():
    """A SubtomoRefine whose crossing lies in the band the halves shared, or whose classes were assigned before the
    split, says so in its key numbers (they win over dash.js numbers() on the job page)."""
    nt = "not a test: the crossing lies in or near the band the halves shared"
    k = job_kpis(dict(resolution_a=20.0, resolution_not_a_test=nt, particles=10,
                      reproducibility=dict(not_a_test="assigned before the split", reproduced=2, pairs=[{}, {}])))
    assert k[0]["c"] == f"FSC 0.143, {nt}" and k[0]["warn"]
    rep = [x for x in k if "reproducib" in x["c"]]
    assert rep and rep[0]["v"] == "not a test"
    k = job_kpis(dict(resolution_a=20.0, particles=10, reproducibility=dict(reproduced=1, pairs=[{}, {}])))
    assert k[0]["c"] == "resolution, FSC 0.143" and not k[0].get("warn")
    assert any(x["v"] == "1 of 2" and "reproduced" in x["c"] for x in k)


def align_kpis(summary):
    src = ("globalThis.window = {}; require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify(window.CelerisTomo.kpis(D)));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(dict(type="TomoAlign", status="finished", summary=summary)),
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_tomoalign_shows_a_landmark_residual_only_with_landmarks():
    """A projection-matched series has no landmarks: the page showed its last pass's shift update as "landmark
    residual, mean". With landmarks the residual; without, the held-out correlation under its own name - also for a
    job run before (resid_mean_a set, landmarks 0)."""
    k = align_kpis(dict(tilt_series=2, tilts=80, landmarks=120, resid_mean_a=2.41, series=[dict(psi=85.0)]))
    assert [x["v"] for x in k if x["c"] == "landmark residual, mean"] == ["2.41"]
    k = align_kpis(dict(tilt_series=1, tilts=40, landmarks=0, resid_mean_a=None, held_out_cc=0.312,
                        series_without_landmarks=1, series=[dict(psi=85.0)]))
    assert not [x for x in k if x["c"] == "landmark residual, mean"]
    assert [x["v"] for x in k if x["c"] == "held-out correlation, mean"] == ["0.312"]
    old = align_kpis(dict(tilt_series=1, tilts=40, landmarks=0, resid_mean_a=1.37, series=[dict(psi=85.0)]))
    assert not [x for x in old if x["c"] == "landmark residual, mean"]
    assert [x["v"] for x in old if x["c"] == "landmark residual"] == ["none"]
    mixed = align_kpis(dict(tilt_series=2, tilts=80, landmarks=60, resid_mean_a=2.4, held_out_cc=0.3,
                            series_without_landmarks=1, series=[dict(psi=85.0)]))
    assert [x["v"] for x in mixed if x["c"] == "landmark residual, mean"] == ["2.40"]
    assert [x["v"] for x in mixed if x["c"] == "series without landmarks"] == ["1"]
