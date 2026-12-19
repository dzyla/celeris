# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The micrograph panel's limits (miclimits.py, web/miclimits.js): every plotted statistic has a Curate limit; where an
unsaved value comes from (defaults, the newest Curate job, another MotionCtf job's saved limits); saved limits and
micrographs kept / left out by hand go into the Curate job "Review with these limits..." makes, and that job judges
with them. The page's pure logic (judge, limits from a selection, Curate settings) runs in node."""
import json
import os
import random
import shutil
import subprocess
import threading

import numpy as np
import pytest

from celeris import curate as cu
from celeris import miclimits as ml
from celeris import preprocess as pp
from celeris.project import Project

JS = os.path.join(os.path.dirname(ml.__file__), "web", "miclimits.js")
NODE = shutil.which("node")


def test_settings_round_trip():
    """settings_for is the inverse of limits() for every statistic; no limit = 0; an unknown statistic is refused."""
    s = cu.CurateSettings(max_ctf_fit_a=6, min_defocus_a=5000, max_defocus_a=30000, max_astigmatism_a=900,
                          min_ctf_score=0.1, max_ctf_tilt_deg=12, max_drift_a=80, max_local_rms_a=1.5, min_ice_a=20,
                          max_ice_a=250, max_ice_ring=6)
    import pandas as pd
    back = cu.settings_for(cu.limits(s, pd.DataFrame()))
    for k, v in back.items():
        assert v == getattr(s, k), k
    assert set(back) == {f for c in cu._LIMITS.values() for f in c if f}
    assert cu.settings_for({"drift_a": [None, None]})["max_drift_a"] == 0.0
    with pytest.raises(ValueError):
        cu.settings_for({"picks": [1, None]})
    # every statistic the panel plots maps to one Curate limits
    assert set(ml.COLUMNS.values()) == set(cu._LIMITS) - cu._SWITCHES    # (a switch is a fixed rule, not plotted)


def _project(tmp_path, n=12, phases=None):
    p = Project(str(tmp_path / "prj"))
    movies = []
    for i in range(n):
        f = tmp_path / "raw" / f"m{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * 64)
        movies.append(str(f))
    imp = p.import_movies(movies)
    mc = p.new_job("MotionCtf", {"ice_mfp_a": 2000.0}, [imp], "mc")
    p.set_status(mc, "finished", {})
    # micrograph k: one statistic out of the way each (0 ok; 1 score 0.02; 2 drift 90; 3 local 3; 4 tilt 25; 5 ring 9)
    for k, mid in enumerate(p.movies()["id"]):
        meta = dict(exposure_e_a2=40.0, ice_ring=9.0 if k == 5 else 2.0, ctf_score=0.02 if k == 1 else 0.3,
                    motion_path_a=90.0 if k == 2 else 10.0, local_rms_a=3.0 if k == 3 else 0.5,
                    ctf_tilt_deg=25.0 if k == 4 else 2.0)
        if phases is not None and phases[k] is not None:
            meta["phase_shift_deg"] = phases[k]
        p.add_micrograph(mc, int(mid), str(tmp_path / f"m{k}.mrc"), 1.0, (64, 64),
                         pp.CTFFit(15000, 15000, 0.0, 4.0, 1.0, {}), meta=meta)
    return p, mc


def test_phase_shift_limits_reach_extract_and_review(tmp_path):
    """Signed phase ranges include their endpoints. Zero is a measurement and a valid bound, missing never rejects."""
    from celeris.livesession import _limits_text
    from celeris.report import _curate_sentence

    phases = [-10, 0, 42.25, 82, None]
    p, mc = _project(tmp_path, len(phases), phases)
    assert ml.state(p, mc)["limits"]["phase_shift_deg"] == [None, None]
    ml.save(p, mc, {"phase_shift_deg": [0, 42.25]})
    gate = ml.Gate(p, mc, _extract(p, mc))
    assert [gate.accepted(int(i)) for i in p.movies()["id"]] == [False, True, True, False, True]
    rv = ml.review_job(p, mc)
    cu.run_curate(p, rv)
    review = cu.review(p, rv)
    assert review["limits"]["phase_shift_deg"] == [0, 42.25]
    assert [r["phase_shift_deg"] for r in review["rows"]] == phases
    assert [r["reason"] for r in review["rows"]] == ["phase_shift_deg", "", "", "phase_shift_deg", ""]
    assert "phase shift" in _curate_sentence(cu.confirm(p, rv))
    live = cu.curate_job(p, mc, cu.CurateSettings(mode="panel"))
    cu.run_curate(p, live)
    changed = cu.set_live_settings(p, live, {"min_phase_shift_deg": None, "max_phase_shift_deg": 0})
    assert changed["limits"]["phase_shift_deg"] == [None, 0]
    assert any("phase shift" in label and "0 °" in label for label in _limits_text(changed["limits"]))
    assert [r["keep"] for r in changed["rows"]] == [True, True, False, False, True]


def test_state_sources_save_and_review(tmp_path):
    p, mc = _project(tmp_path)
    st = ml.state(p, mc)
    assert set(st["limits"]) == set(ml.COLUMNS) and set(st["source"].values()) == {"default"}
    assert st["limits"]["ctf_fit_a"] == [None, 10.0] and st["updated"] is None and st["hand"] == {}
    assert st["limits"]["defocus_a"] == [None, 40000.0]          # under 3,000 A flagged (curate.FLAGS), not limited
    assert st["flags"]["ctf_fit_a"] == [None, 8.0] and st["flags"]["defocus_a"] == [3000.0, None]
    # a Curate job of these micrographs: unsaved values come from it
    cur = cu.curate_job(p, mc, cu.CurateSettings(max_ctf_fit_a=5, max_drift_a=50))
    st = ml.state(p, mc)
    assert st["limits"]["ctf_fit_a"] == [None, 5.0] and st["limits"]["drift_a"] == [None, 50.0]
    assert st["source"]["drift_a"] == f"Curate {cur.name[:3]}"
    # saved: limits on every statistic, hand verdicts; the saved values say where they came from
    lim = {"ctf_score": [0.1, None], "drift_a": [None, 50.0], "local_rms_a": [None, 2.0], "tilt_deg": [None, 10.0],
           "ice_ring": [None, 6.0], "defocus_a": [3000.0, 40000.0]}
    st = ml.save(p, mc, lim, hand={"m0": False, "m5": True}, shown=["drift_a", "nonsense"],
                 source={"drift_a": "selection"})
    assert st["source"]["drift_a"] == "selection" and st["source"]["ctf_score"] == "typed"
    assert st["source"]["ctf_fit_a"] == f"Curate {cur.name[:3]}"       # not saved: still from the Curate job
    assert st["hand"] == {"m0": False, "m5": True} and st["shown"] == ["drift_a"] and st["updated"]
    with pytest.raises(ValueError):
        ml.save(p, mc, {"defocus_a": [5000, 1000]})
    with pytest.raises(ValueError):
        ml.save(p, mc, {"picks": [None, 3]})
    # Review with these limits: a Curate job with the limits as settings and the hand verdicts as its decisions
    rv = ml.review_job(p, mc)
    assert rv.type == "Curate" and rv.status == "queued" and rv.params["mode"] == "review"
    assert rv.params["min_ctf_score"] == 0.1 and rv.params["max_drift_a"] == 50 and rv.params["max_local_rms_a"] == 2
    assert rv.params["max_ctf_tilt_deg"] == 10 and rv.params["max_ice_ring"] == 6 and rv.params["max_ctf_fit_a"] == 5
    ids = dict(zip(p.movies()["stem"], p.movies()["id"].astype(int)))
    assert cu.decisions(rv) == {ids["m0"]: False, ids["m5"]: True}
    # the job judges with every limit; the hand verdicts win
    cu.run_curate(p, rv)
    r = cu.review(p, rv)
    by = {x["stem"]: x for x in r["rows"]}
    assert [by[f"m{k}"]["reason"] for k in range(1, 5)] == ["ctf_score", "drift_a", "local_rms_a", "ctf_tilt_deg"]
    assert by["m5"]["reason"] == "ice_ring" and by["m5"]["keep"] and by["m5"]["yours"] is True
    assert by["m0"]["by_limits"] and not by["m0"]["keep"]
    summ = cu.confirm(p, rv)
    assert summ["accepted"] == 12 - 5 and summ["kept_by_you"] == 1 and summ["rejected_by_you"] == 1
    # another MotionCtf job of the project starts from these saved limits
    mc2 = p.new_job("MotionCtf", {}, [mc], "mc2")
    st2 = ml.state(p, mc2)
    assert st2["limits"]["local_rms_a"] == [None, 2.0] and st2["source"]["local_rms_a"] == f"MotionCtf {mc.name[:3]}"
    assert st2["hand"] == {}


def test_review_endpoint(tmp_path):
    """The dashboard's endpoints: get, save, review (a queued Curate job)."""
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from celeris.miclimits_api import router
    p, mc = _project(tmp_path, n=4)
    app = FastAPI()
    app.include_router(router(lambda: p))
    c = TestClient(app)
    d = c.get("/api/project/miclimits", params={"job": mc.name}).json()
    assert d["job"] == mc.name and d["source"]["ctf_fit_a"] == "default"
    d = c.post("/api/project/miclimits", json={"job": mc.name, "limits": {"drift_a": [None, 50]},
                                               "hand": {"m1": False}}).json()
    assert d["limits"]["drift_a"] == [None, 50.0] and d["hand"] == {"m1": False}
    assert c.post("/api/project/miclimits", json={"job": mc.name, "limits": {"x": [1, 2]}}).status_code == 400
    r = c.post("/api/project/miclimits/review", json={"job": mc.name}).json()
    j = p.job(r["job"])
    assert j.type == "Curate" and j.params["max_drift_a"] == 50 and len(cu.decisions(j)) == 1


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_page_logic_in_node():
    src = r"""
const M = require(process.argv[1]);
const rows = [
  {stem: 'a', ctf_fit_a: 4, defocus_a: 15000, drift_a: 10},
  {stem: 'b', ctf_fit_a: 9, defocus_a: 15000, drift_a: 10},          // CTF fit
  {stem: 'c', ctf_fit_a: 4, defocus_a: 2000, drift_a: 90},           // defocus and drift
  {stem: 'd', ctf_fit_a: 12, defocus_a: 15000, drift_a: null},       // CTF fit, kept by hand
  {stem: 'e', ctf_fit_a: null, defocus_a: 15000, drift_a: 10},       // left out by hand
];
const lim = {ctf_fit_a: [null, 8], defocus_a: [3000, 40000], drift_a: [null, 50]};
const j = M.judge(rows, lim, {d: true, e: false});
const out = {
  out: j.out, n: j.n, by: j.by, byHand: j.byHand, rescued: j.rescued,
  failed: M.failed(rows[2], lim),
  sel: M.fromValues('defocus_a', [12345, 23456, 18000]),
  selHi: M.fromValues('ctf_fit_a', [3.21, 5.678]),
  selLo: M.fromValues('ctf_score', [0.1234, 0.5]),
  phase: M.fromValues('phase_shift_deg', [null, 0, 45.25]),
  phaseOut: M.judge([-5, 0, 45.25, 60, null].map(phase_shift_deg => ({phase_shift_deg})), {phase_shift_deg: [0, 45.25]}).out,
  phaseSettings: M.settings({phase_shift_deg: [-5, 0]}),
  range: M.inRange(rows, 'ctf_fit_a', 10, 3),
  settings: M.settings(lim),
  text: M.breakdown(j, lim),
  keys: M.DEFS.map(d => d.k),
  src: [M.srcText('typed'), M.srcText('Curate 012'), M.srcClass('selection'), M.srcClass('Curate 012'), M.srcClass('default')],
};
process.stdout.write(JSON.stringify(out));
"""
    r = subprocess.run([NODE, "-e", src, JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["out"] == [False, True, True, False, True] and o["n"] == 3
    assert o["by"] == {"ctf_fit_a": 2, "defocus_a": 1, "drift_a": 1} and o["byHand"] == 1 and o["rescued"] == 1
    assert o["failed"] == ["defocus_a", "drift_a"]
    assert o["sel"] == [12300, 23500]                    # outward, 3 significant digits: every selected value inside
    assert o["selHi"] == [None, 5.68] and o["selLo"] == [0.123, None]    # only the sides Curate has
    assert o["range"] == ["a", "b", "c"]
    s = o["settings"]
    assert s["max_ctf_fit_a"] == 8 and s["min_defocus_a"] == 3000 and s["max_drift_a"] == 50
    assert s["min_ctf_score"] == 0 and s["max_ice_ring"] == 0
    assert s["min_phase_shift_deg"] is None and s["max_phase_shift_deg"] is None
    assert o["phase"] == [0, 45.3] and o["phaseOut"] == [True, False, False, True, False]
    assert o["phaseSettings"]["min_phase_shift_deg"] == -5 and o["phaseSettings"]["max_phase_shift_deg"] == 0
    assert set(s) == set(ml.curate_settings({})) - {"drop_failed_ctf"}
    assert "CTF fit over 8 Å: 2" in o["text"] and "defocus under 0.3 µm" in o["text"]
    assert "Left out by hand: 1" in o["text"] and "Kept by hand although outside a limit: 1" in o["text"]
    assert set(o["keys"]) == set(ml.COLUMNS)              # the page and the server know the same statistics
    assert o["src"] == ["typed here", "from Curate 012", "own", "job", "def"]


def test_extract_gate_carries_the_panel_selection(tmp_path):
    """An Extract job (micrograph_limits "panel") takes the panel's selection: micrographs outside the limits it shows
    (unsaved: the defaults) or saved, and the hand verdicts, which win; left-out ones go to its left_out.json, which
    its page and summary read; a micrograph inside again comes off the list."""
    from celeris import extractview as xv
    p, mc = _project(tmp_path)
    ids = [int(i) for i in p.movies()["id"]]
    ex = _extract(p, mc)
    g = ml.Gate(p, mc, ex)                          # nothing saved: the defaults the panel shows
    keep = {i: g.accepted(i) for i in ids}
    assert all(keep.values())                        # the defaults limit none of the statistics changed above
    ml.save(p, mc, {"ctf_score": [0.1, None], "drift_a": [None, 50.0], "ice_ring": [None, 6.0]}, hand={"m0": False, "m5": True})
    g = ml.Gate(p, mc, ex)
    g.prefetch()
    keep = [g.accepted(i) for i in ids]
    assert keep[:6] == [False, False, False, True, True, True]   # m0 by hand, m1 score, m2 drift; m5 kept by hand
    lo = ml.left_out(ex)
    assert set(lo) == {"m0", "m1", "m2"} and lo["m0"] == "left out by hand" and "ctf_score" in lo["m1"]
    ml.save(p, mc, {"drift_a": [None, None]})       # loosened: m2 is in again, off the list
    g = ml.Gate(p, mc, ex)
    assert g.accepted(ids[2]) and "m2" not in ml.left_out(ex)
    assert xv._particle_a(p, ex) is None             # no particle size, no picks job: the page draws boxes


def _tilted_patch(tilt_deg, se=0.02, half=(2430.0, 2513.9)):
    """A MotionCtf ctf_patch whose plane rises along x at tilt_deg (slope standard error se), on a 4860 x 5028 A
    micrograph (EMPIAR-10097's size at 1.31 A/px)."""
    import math
    return dict(plane=[0.0, math.tan(math.radians(tilt_deg)), 0.0], plane_se=[100.0, se, se],
                tilt_deg=tilt_deg, measured=tilt_deg <= pp.MAX_TILT_DEG, centre_a=list(half))


def test_tilted_micrograph_ctf_fit_floor():
    """A tilted micrograph's global CTF fit cannot be finer than sqrt(lambda dz), dz its defocus spread: its CTF-fit
    limit is at least 1.3 x that (curate.tilt_fit_floor). EMPIAR-10097 (40 deg tilted grids): fits 8.7 - 10.9 A,
    fit / sqrt(lambda dz) 0.89 - 1.25, every micrograph out of the default 8 A limit before. A noisy plane (slope under
    5 standard errors) or a flat one gives no floor: an untilted data set is judged as before."""
    import numpy as np
    import pandas as pd
    lam = 0.019687                                  # A at 300 kV
    dz = np.tan(np.radians(42.0)) * 4860.0
    f = cu.tilt_fit_floor(_tilted_patch(42.0), 300)
    assert f == pytest.approx(1.3 * np.sqrt(lam * dz), rel=1e-3) and 11.5 < f < 12.5
    assert cu.tilt_fit_floor(_tilted_patch(42.0, se=0.3), 300) is None        # z 3.8: not believed
    assert cu.tilt_fit_floor(_tilted_patch(5.0), 300) is None                 # flat enough: the limit as it is
    assert cu.tilt_fit_floor(None, 300) is None and cu.tilt_fit_floor({"plane": [0, 0, 0]}, 300) is None
    assert cu.tilt_fit_floor(_tilted_patch(42.0), 200) > f                    # longer wavelength at 200 kV
    df = pd.DataFrame(dict(ctf_fit_a=[9.6, 9.6, 13.0, 4.0], ctf_fit_floor_a=[f, np.nan, f, np.nan]))
    ok, why = cu.judge(df, {"ctf_fit_a": [None, 8.0]})
    assert ok.tolist() == [True, False, False, True] and why[2] == "ctf_fit_a"
    ok, _ = cu.judge(df, {"ctf_fit_a": [None, 15.0]})                          # a looser limit stays the limit
    assert ok.all()


def _tilted_project(tmp_path, n=10, tilted=10, fit=9.6, astig=0.0):
    p = Project(str(tmp_path / "prj"))
    movies = []
    for i in range(n):
        f = tmp_path / "raw" / f"m{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * 64)
        movies.append(str(f))
    imp = p.import_movies(movies)
    mc = p.new_job("MotionCtf", {"ice_mfp_a": 2000.0, "kv": 300.0}, [imp], "mc")
    for k, mid in enumerate(p.movies()["id"]):
        meta = dict(exposure_e_a2=40.0, ctf_score=0.5, ctf_patch=_tilted_patch(42.0 if k < tilted else 2.0, se=0.02))
        p.add_micrograph(mc, int(mid), str(tmp_path / f"m{k}.mrc"), 1.31, (64, 64),
                         pp.CTFFit(20000 + astig, 20000 - astig, 0.0, fit, 1.0, {}), meta=meta)
    return p, mc


def _extract(p, mc, version=5):
    """An Extract job taking the panel's selection, of settings version `version` (pipeline.ExtractSettings)."""
    return p.new_job("Extract", dict(micrographs=mc.id, micrograph_limits="panel", settings_version=version), [mc], "ex")


def test_panel_on_a_tilted_collection_and_most_left_out(tmp_path):
    """The panel's limits on a tilted collection: the CTF fit of a 42 deg micrograph (9.6 A) is within its floor, so the
    default limit keeps it and the 8 A flag does not name it (the Extract Gate, the MotionCtf summary's check). Most micrographs outside a limit (here
    an astigmatism of 2,400 A on 10 of 10 with a 2,000 A limit typed on the panel): the check names the limit, the
    Extract's warning starts with it; all outside: the Extract job fails at once, naming the limit (pipeline.finish:
    NoParticles)."""
    p, mc = _tilted_project(tmp_path, tilted=10)
    ids = [int(i) for i in p.movies()["id"]]
    ex = _extract(p, mc)
    g = ml.Gate(p, mc, ex)
    g.prefetch()
    assert all(g.accepted(i) for i in ids) and ml.panel_report(p, mc) is None
    assert ml.flag_report(p, mc) is None
    # 3 of 10 untilted at the same 9.6 A fit: no floor - between the 8 A flag and the 10 A limit, flagged and kept
    p2, mc2 = _tilted_project(tmp_path / "b", tilted=7)
    assert ml.panel_report(p2, mc2) is None
    fr = ml.flag_report(p2, mc2)
    assert fr["n"] == 3 and fr["by"] == {"ctf_fit_a": 3} and "CTF fit" in fr["note"] and "over 8 Å" in fr["note"]
    df = cu.micrograph_table(p2, mc2)
    assert int(np.isfinite(df["ctf_fit_floor_a"]).sum()) == 7
    # astigmatism 2,400 A: by default flagged and kept (nothing outside), with a typed 2,000 A limit all outside - said
    # on the MotionCtf job, the limit named with its source
    p3, mc3 = _tilted_project(tmp_path / "c", astig=1200.0)
    assert ml.panel_report(p3, mc3) is None and ml.flag_report(p3, mc3)["n"] == 10
    ml.save(p3, mc3, {"astigmatism_a": [None, 2000.0]})
    pr = ml.panel_report(p3, mc3)
    assert pr["n"] == 10 and pr["total"] == 10 and pr["by"] == {"astigmatism_a": 10}
    assert pr["warning"].startswith("All 10 micrographs are outside") and "astigmatism_a <= 2000 (typed): 10" in pr["warning"]
    assert ml.flag_report(p3, mc3) is None                  # a limit on it: left out, not flagged
    assert ml.most_text(6, 10) == "Most micrographs (6 of 10)" and ml.most_text(5, 10) == ""
    ex3 = _extract(p3, mc3)
    g = ml.Gate(p3, mc3, ex3)
    g.prefetch()
    assert not any(g.accepted(i) for i in [int(i) for i in p3.movies()["id"]])
    lo = ml.left_out_report(p3.job(ex3.id), total=10)
    assert lo["most"] and lo["warning"].startswith("All 10 micrographs were left out")
    msg = ml.no_particles_message(p3, ex3, micrographs=0)
    assert "left out all 10 micrographs (astigmatism_a <= 2000 (typed): 10)" in msg
    assert f"micrograph panel of {mc3.name}" in msg and "micrograph_limits none" in msg
    # a few left out and the picks kept none on the rest: the picks are named
    assert "the picks kept none on its 4 micrographs (10 more left out" in ml.no_particles_message(p3, ex3, micrographs=4)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_tilt_floor_in_node():
    """The page judges a tilted micrograph's CTF fit against max(limit, ctf_fit_floor_a), as curate.judge."""
    src = r"""
const M = require(process.argv[1]);
const lim = {ctf_fit_a: [null, 8]};
const rows = [{stem: 'a', ctf_fit_a: 9.6, ctf_fit_floor_a: 12.2}, {stem: 'b', ctf_fit_a: 9.6},
              {stem: 'c', ctf_fit_a: 13, ctf_fit_floor_a: 12.2}];
process.stdout.write(JSON.stringify(M.judge(rows, lim, {}).out));
"""
    r = subprocess.run([NODE, "-e", src, JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [False, True, True]


def test_astigmatism_flagged_on_the_panel_the_extract_gate_and_the_live_gate(tmp_path):
    """Astigmatism over 2,000 A is flagged, not left out (curate.FLAGS): the panel's state names the flag; a new Extract
    job (settings version 4) extracts such micrographs and lists them as flagged (its summary / page); an Extract job
    made before (version 3) keeps the 2,000 A limit it was made with where the panel saved none; a panel Curate gate
    (the Live session's) passes them and counts them; the MotionCtf summary's note names the count."""
    p, mc = _tilted_project(tmp_path, tilted=0, fit=4.0, astig=1200.0)        # 2,400 A on every micrograph
    ids = [int(i) for i in p.movies()["id"]]
    st = ml.state(p, mc)
    assert st["limits"]["astigmatism_a"] == [None, None] and st["flags"]["astigmatism_a"] == [None, 2000.0]
    assert st["flag_defs"] == {"astigmatism_a": [None, 2000.0], "defocus_a": [3000.0, None], "ctf_fit_a": [None, 8.0]}
    assert st["flag_under_limit"] == ["ctf_fit_a"]
    ex = _extract(p, mc)
    g = ml.Gate(p, mc, ex)
    g.prefetch()
    assert all(g.accepted(i) for i in ids)
    assert ml.left_out(ex) == {} and len(ml.flagged_of(ex)) == 10
    fr = ml.flagged_report(p.job(ex.id), total=10)
    assert fr["n"] == 10 and fr["by"] == {"astigmatism_a": 10}
    assert fr["note"].startswith("10 of 10 micrographs flagged and kept (astigmatism over 2,000 Å: 10)")
    old = _extract(p, mc, version=3)                 # made before the flags: the limit it was made with
    g = ml.Gate(p, mc, old)
    g.prefetch()
    assert not any(g.accepted(i) for i in ids) and len(ml.left_out(old)) == 10
    assert ml.state(p, mc, legacy=True)["limits"]["astigmatism_a"] == [None, 2000.0]
    gate = cu.curate_job(p, mc, cu.CurateSettings(mode="panel"))             # the Live session's gate
    summ = cu.run_curate(p, gate)
    assert summ["accepted"] == 10 and summ["flagged"] == {"astigmatism_a": 10} and "flagged and kept" in summ["flag_note"]
    assert cu.accepted(p, p.job(gate.id), ids[0])
    fr = ml.flag_report(p, mc)
    assert fr["n"] == 10 and fr["total"] == 10 and "micrograph panel" in fr["note"]
    # a Curate job of its own (auto): kept, flagged in its summary and review rows
    cur = cu.curate_job(p, mc, cu.CurateSettings(mode="auto"))
    summ = cu.run_curate(p, cur)
    assert summ["accepted"] == 10 and summ["flagged"] == {"astigmatism_a": 10}
    assert any("flagged and kept" in w for w in summ["warnings"])
    r = cu.review(p, cur)
    assert all(x["flag"] == "astigmatism_a" and x["keep"] for x in r["rows"]) and r["flagged"] == {"astigmatism_a": 10}


def test_another_motionctf_jobs_saved_defaults_are_not_carried(tmp_path):
    """A new MotionCtf job's panel starts from another job's saved limits, but not from the defaults saved there (a gate
    pins the defaults it judged by): those are the defaults of now. An old panel's pinned 2,000 A astigmatism limit stays
    on that panel."""
    p, mc = _project(tmp_path, n=3)
    ml.save(p, mc, {"astigmatism_a": [None, 2000.0], "drift_a": [None, 40.0]}, source={"astigmatism_a": "default"})
    mc2 = p.new_job("MotionCtf", {}, [mc], "mc2")
    st = ml.state(p, mc2)
    assert st["limits"]["astigmatism_a"] == [None, None] and st["source"]["astigmatism_a"] == "default"
    assert st["limits"]["drift_a"] == [None, 40.0] and st["source"]["drift_a"] == f"MotionCtf {mc.name[:3]}"
    assert ml.state(p, mc)["limits"]["astigmatism_a"] == [None, 2000.0]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_flags_in_node():
    """The page counts the micrographs kept although flagged (curate.flag_limits / flagged): a flag applies only on a
    side without a limit, and a micrograph left out is not counted as flagged."""
    src = r"""
const M = require(process.argv[1]);
const defs = {astigmatism_a: [null, 2000]};
const rows = [{stem: 'a', astigmatism_a: 300}, {stem: 'b', astigmatism_a: 2500, ctf_fit_a: 4},
              {stem: 'c', astigmatism_a: 2600, ctf_fit_a: 12}, {stem: 'd', astigmatism_a: null}];
const lim = {ctf_fit_a: [null, 8]};
const j = M.judge(rows, lim, {});
const f = M.flagged(rows, lim, defs, j.out);
const g = M.flagged(rows, {ctf_fit_a: [null, 8], astigmatism_a: [null, 2000]}, defs, null);
process.stdout.write(JSON.stringify({n: f.n, by: f.by, flags: f.flags, g: g.n, text: M.flagText(f),
                                     fl: M.flagLimits({astigmatism_a: [100, null]}, defs)}));
"""
    r = subprocess.run([NODE, "-e", src, JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["n"] == 1 and o["by"] == {"astigmatism_a": 1}          # c is left out by the CTF fit: not counted
    assert o["flags"] == {"astigmatism_a": [None, 2000]} and o["g"] == 0     # a limit on it: no flag
    assert o["fl"] == {"astigmatism_a": [None, 2000]}               # a limit on the other side leaves the flag
    assert "astigmatism" in o["text"] and ": 1" in o["text"]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_band_flags_in_node():
    """As curate.flag_limits: a flag applies inside a looser limit (the band between them), a limit at the flag or
    inside it replaces it, a FLAG_UNDER_LIMIT statistic is flagged only under a limit."""
    src = r"""
const M = require(process.argv[1]);
const defs = {astigmatism_a: [null, 2000], defocus_a: [3000, null], ctf_fit_a: [null, 8]}, under = ['ctf_fit_a'];
const out = [M.flagLimits({ctf_fit_a: [null, 10], defocus_a: [null, 40000]}, defs, under),
             M.flagLimits({ctf_fit_a: [null, 8], defocus_a: [3000, 40000], astigmatism_a: [null, 1500]}, defs, under),
             M.flagLimits({defocus_a: [1000, null]}, defs, under)];
const rows = [{stem: 'a', ctf_fit_a: 9, defocus_a: 20000}, {stem: 'b', ctf_fit_a: 9.6, ctf_fit_floor_a: 12, defocus_a: 2000}];
const f = M.flagged(rows, {ctf_fit_a: [null, 10]}, defs, null, under);
process.stdout.write(JSON.stringify({out, by: f.by}));
"""
    r = subprocess.run([NODE, "-e", src, JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["out"][0] == {"astigmatism_a": [None, 2000], "defocus_a": [3000, None], "ctf_fit_a": [None, 8]}
    assert o["out"][1] == {}
    assert o["out"][2] == {"astigmatism_a": [None, 2000], "defocus_a": [3000, None]}
    assert o["by"] == {"ctf_fit_a": 1, "defocus_a": 1}          # b: within its tilt floor, flagged for defocus only


def test_a_default_carried_through_another_motionctf_job_is_not_carried_again(tmp_path):
    """Two hops: mc0 saved the old 2,000 A default, mc1 (made before the flags) carried it as "MotionCtf <mc0>" and
    saved it. A new mc2 follows that source back to mc0's "default" and does not take it: no limit, flagged. A value
    typed on mc0 and carried through mc1 still reaches mc2."""
    p, mc = _project(tmp_path, n=3)
    ml.save(p, mc, {"astigmatism_a": [None, 2000.0], "drift_a": [None, 40.0]},
            source={"astigmatism_a": "default", "drift_a": "typed"})
    mc1 = p.new_job("MotionCtf", {}, [mc], "mc1")
    carried = f"MotionCtf {mc.id:03d}"
    ml.save(p, mc1, {"astigmatism_a": [None, 2000.0], "drift_a": [None, 40.0]},
            source={"astigmatism_a": carried, "drift_a": carried})
    mc2 = p.new_job("MotionCtf", {}, [mc], "mc2")
    st = ml.state(p, mc2)
    assert st["limits"]["astigmatism_a"] == [None, None] and st["source"]["astigmatism_a"] == "default"
    assert st["flags"]["astigmatism_a"] == [None, 2000.0]
    assert st["limits"]["drift_a"] == [None, 40.0] and st["source"]["drift_a"] == f"MotionCtf {mc1.id:03d}"
    assert ml._origin(p, carried, "astigmatism_a") == "default" and ml._origin(p, "MotionCtf 999", "x") == ""


def test_former_default_named_and_an_old_extract_page_shows_its_limit(tmp_path):
    """A panel that pinned the old 2,000 A default keeps it, named "former default" (not today's default). An Extract
    job of settings version 3 shows on its page the limit its Gate applies (the panel through it is legacy), its
    left_out.json names it so, and saving that page does not write the earlier default into the MotionCtf job's panel.
    Change settings on it keeps that rule (param gate_legacy)."""
    p, mc = _tilted_project(tmp_path, tilted=0, fit=4.0, astig=1200.0)
    old = _extract(p, mc, version=3)
    st = ml.state(p, old)                            # the old Extract's page: what it applies
    assert st["limits"]["astigmatism_a"] == [None, 2000.0] and st["source"]["astigmatism_a"] == ml.FORMER
    assert ml.state(p, mc)["limits"]["astigmatism_a"] == [None, None]          # the MotionCtf page: today's
    g = ml.Gate(p, mc, old)
    g.prefetch()
    assert not any(g.accepted(int(i)) for i in p.movies()["id"])
    lo = ml.left_out_report(p.job(old.id), total=10)
    assert "astigmatism_a <= 2000 (former default)" in lo["warning"], lo["warning"]
    ml.save(p, old, st["limits"], source=st["source"])                    # saved from the old page
    assert ml.state(p, mc)["limits"]["astigmatism_a"] == [None, None]
    ml.save(p, mc, {"astigmatism_a": [None, 2000.0]}, source={"astigmatism_a": "default"})   # an older pin
    assert ml.state(p, mc)["source"]["astigmatism_a"] == ml.FORMER
    assert ml._legacy_of(p, old) and not ml._legacy_of(p, _extract(p, mc))
    p.update_params(p.job(old.id), settings_version=5, gate_legacy=True)    # (what change_settings wrote before)
    assert ml._legacy_of(p, p.job(old.id)) and ml._defaults_version(p, p.job(old.id)) == 1


def test_an_extract_of_version_4_keeps_the_defocus_and_ctf_fit_limits(tmp_path):
    """An Extract job of settings version 4 (astigmatism flagged; defocus 3,000 A and CTF fit 8 A still limits) judges
    by those where the panel saved no value, and its page shows them as former defaults; a version-5 job flags them.
    Change settings keeps the version-4 rule (param gate_defaults 2)."""
    p, mc = _tilted_project(tmp_path, tilted=0, fit=9.0)                    # 9 A fits: between the flag and the limit
    ids = [int(i) for i in p.movies()["id"]]
    v4 = _extract(p, mc, version=4)
    assert ml._defaults_version(p, v4) == 2 and ml.gate_defaults_version(3) == 1 and ml.gate_defaults_version(5) is None
    st = ml.state(p, v4)
    assert st["limits"]["ctf_fit_a"] == [None, 8.0] and st["source"]["ctf_fit_a"] == ml.FORMER
    assert st["limits"]["defocus_a"] == [3000.0, 40000.0] and st["limits"]["astigmatism_a"] == [None, None]
    g = ml.Gate(p, mc, v4)
    g.prefetch()
    assert not any(g.accepted(i) for i in ids)
    new = _extract(p, mc)
    g = ml.Gate(p, mc, new)
    g.prefetch()
    assert all(g.accepted(i) for i in ids) and len(ml.flagged_of(new)) == 10
    p.update_params(p.job(v4.id), settings_version=5, gate_defaults=2)      # (what change_settings writes)
    assert ml._defaults_version(p, p.job(v4.id)) == 2


def test_from_settings_migrates_an_old_curate_job():
    """A Curate job of settings version 1 without an astigmatism value gives the panel the 2,000 A limit it runs with."""
    assert ml._from_settings(dict(mode="auto"))["astigmatism_a"] == [None, 2000.0]
    assert ml._from_settings(dict(mode="auto", settings_version=2))["astigmatism_a"] == [None, None]
    assert ml._from_settings(dict(mode="auto", settings_version=2))["defocus_a"] == [3000.0, 40000.0]
    v3 = ml._from_settings(dict(mode="auto", settings_version=3))
    assert v3["defocus_a"] == [None, 40000.0] and v3["ctf_fit_a"] == [None, 10.0]


def test_report_names_only_the_statistics_a_curate_job_limited():
    from celeris.report import _curate_sentence
    t = _curate_sentence(dict(limits={"ctf_fit_a": [None, 8.0], "defocus_a": [3000.0, 40000.0]},
                              flagged={"astigmatism_a": 4}))
    assert t == ("Micrographs were curated by CTF fit resolution and defocus; micrographs flagged for astigmatism "
                 "were kept")
    assert _curate_sentence({}) == "Micrographs were curated"


def _write_panel(mc, doc):
    """A panel file as an older version wrote it (no "origin")."""
    with open(mc.out(ml._NAME), "w", encoding="utf-8") as fh:
        json.dump(dict(doc, updated=1.0), fh)


@pytest.mark.parametrize("recorded", [False, True])
def test_a_carried_old_default_whose_origin_is_gone_does_not_come_back(tmp_path, recorded):
    """mc1 carried mc0's old defaults (astigmatism 2,000 A, defocus 3,000 A, CTF fit 8 A) and saved them; then mc0 is deleted. A new panel (mc2) cannot read mc0 any
    more: the carried value equal to the former default is not carried (recorded: mc1 was saved with its origin, as save
    now writes; else an older file without one), and on mc1's own panel it reads as "former default". A typed value
    carried the same way still comes through."""
    p, mc0 = _project(tmp_path, n=3)
    old = {"astigmatism_a": [None, 2000.0], "defocus_a": [3000.0, 40000.0], "ctf_fit_a": [None, 8.0]}  # older defaults
    ml.save(p, mc0, {**old, "drift_a": [None, 40.0]},
            source={**{c: "default" for c in old}, "drift_a": "typed"})
    mc1 = p.new_job("MotionCtf", {}, [mc0], "mc1")
    lab = f"MotionCtf {mc0.id:03d}"
    if recorded:
        ml.save(p, mc1, {**old, "drift_a": [None, 40.0]}, source={**{c: lab for c in old}, "drift_a": lab})
        assert ml._read(mc1)["origin"] == {**{c: "default" for c in old}, "drift_a": "typed"}
    else:
        _write_panel(mc1, dict(limits={**old, "drift_a": [None, 40.0]},
                               source={**{c: lab for c in old}, "drift_a": lab}))
    p.delete_job(mc0.id, force=True)
    mc2 = p.new_job("MotionCtf", {}, [mc1], "mc2")
    st = ml.state(p, mc2)
    assert st["limits"]["astigmatism_a"] == [None, None] and st["flags"]["astigmatism_a"] == [None, 2000.0]
    assert st["limits"]["defocus_a"] == [None, 40000.0] and st["limits"]["ctf_fit_a"] == [None, 10.0]
    assert st["flags"]["defocus_a"] == [3000.0, None] and st["flags"]["ctf_fit_a"] == [None, 8.0]
    assert st["limits"]["drift_a"] == [None, 40.0] and st["source"]["drift_a"] == f"MotionCtf {mc1.id:03d}"
    st1 = ml.state(p, mc1)                           # mc1's own pinned value stays, named for what it is
    assert st1["limits"]["astigmatism_a"] == [None, 2000.0] and st1["source"]["astigmatism_a"] == ml.FORMER
    assert st1["limits"]["defocus_a"] == [3000.0, 40000.0] and st1["source"]["defocus_a"] == ml.FORMER


def test_carried_labels_name_the_whole_job_number(tmp_path):
    """Job 1000's label is "MotionCtf 1000", not "MotionCtf 100" (name[:3]); an older three-digit label of a longer
    number is still read (the one MotionCtf job with a saved panel whose number starts with it)."""
    p, mc0 = _project(tmp_path, n=3)
    os.makedirs(os.path.join(p.root, "jobs", "999_placeholder"))          # the next job is number 1000
    big = p.new_job("MotionCtf", {}, [mc0], "big")
    assert big.id == 1000
    ml.save(p, big, {"drift_a": [None, 40.0]}, source={"drift_a": "typed"})
    new = p.new_job("MotionCtf", {}, [mc0], "new")
    st = ml.state(p, new)
    assert st["source"]["drift_a"] == "MotionCtf 1000" and st["limits"]["drift_a"] == [None, 40.0]
    assert ml._label("MotionCtf", mc0) == f"MotionCtf {mc0.id:03d}"
    assert ml._carried_job(p, "MotionCtf 1000").id == 1000
    assert ml._carried_job(p, "MotionCtf 100").id == 1000             # an older label of job 1000
    assert ml._carried_job(p, f"MotionCtf {mc0.id:03d}").id == mc0.id   # an older label of a small number
    assert ml._carried_job(p, "MotionCtf 555") is None


BOUND = "defocus 1010 A at a bound of the search range (1000-50000 A)"
HALVES = "not reproduced by two halves of the micrograph (defocus 14000 vs 16000 A; ...): no better than a fit to noise"
RINGS = "no Thon rings agree with the fit (fit resolution 30 A = the fit band's low end)"


def _failed_project(tmp_path, ctf="fit", rows=None, stain=False, name=""):
    """Micrographs of a MotionCtf job with ctf `ctf`, rows (defocus, fit resolution, ctf_fit_failed reason or "", code
    or None = an older job's Stats without ctf_failed_code). Default: a failed fit at the search's 1,000 A bound
    (1,010 A, 6 A fit; with ctf flip its defocus set to 0 as pipeline._distrust does), one trusted at 2,500 A, one
    ordinary."""
    rows = rows or [(1010.0, 6.0, BOUND, "bound"), (2500.0, 6.0, "", None), (20000.0, 6.0, "", None)]
    p = Project(str(tmp_path / f"prj_{ctf}{name}"))
    movies = []
    for i in range(len(rows)):
        f = tmp_path / f"raw{name}" / f"m{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * 64)
        movies.append(str(f))
    imp = p.import_movies(movies)
    mc = p.new_job("MotionCtf", {"ctf": ctf, "kv": 300.0, "stain": stain}, [imp], "mc")
    for k, mid in enumerate(p.movies()["id"]):
        d, res, why, code = rows[k]
        meta = dict(ctf_score=0.5)
        if why:
            meta["ctf_failed"] = why
            if code:
                meta["ctf_failed_code"] = code
            if ctf == "flip":
                meta["ctf_failed_fit"] = dict(defocus_u=d, defocus_v=d, angle=0.0, fit_res_a=res)
                d = 0.0
        p.add_micrograph(mc, int(mid), str(tmp_path / f"m{ctf}{name}{k}.mrc"), 1.0, (64, 64),
                         pp.CTFFit(d, d, 0.0, res, 1.0, {}), meta=meta)
    return p, mc


def test_a_failed_ctf_fit_is_left_out_by_the_gate_and_never_flagged(tmp_path):
    """ctf fit: the failed fit at the 1,000 A bound is left out ("ctf_failed"), not flagged "defocus under 3,000 A";
    the trusted 2,500 A micrograph is flagged and kept; the panel's page gets the rule (state rules) and the panel's
    own limits never hold it. ctf flip: the failed fit (defocus 0, not phase-flipped) is left out too (kept by earlier
    versions). An Extract of settings version 4 leaves the failed fit out by its 3,000 A limit, as it did."""
    p, mc = _failed_project(tmp_path, "fit")
    ids = [int(i) for i in p.movies()["id"]]
    st = ml.state(p, mc)
    assert st["rules"] == {"ctf_failed": [None, 0.5]} and "ctf_failed" not in st["limits"]
    ex = _extract(p, mc)
    g = ml.Gate(p, mc, ex)
    assert [g.accepted(i) for i in ids] == [False, True, True]
    assert list(ml.left_out(ex).values()) == ["ctf_failed"]
    assert list(ml.flagged_of(ex).values()) == ["defocus_a"]
    fr = ml.flag_report(p, mc)
    assert fr["n"] == 1 and fr["by"] == {"defocus_a": 1}
    assert ml.panel_report(p, mc) is None                     # 1 of 3: not most
    v4 = _extract(p, mc, version=4)
    g = ml.Gate(p, mc, v4)
    assert [g.accepted(i) for i in ids] == [False, False, True] and ml.left_out(v4)
    assert set(ml.left_out(v4).values()) == {"defocus_a"} and ml.flagged_of(v4) == {}
    gate = cu.curate_job(p, mc, cu.CurateSettings(mode="panel"))            # the Live gate: the same verdicts
    summ = cu.run_curate(p, gate)
    assert summ["accepted"] == 2 and summ["rejected_by"] == {"ctf_failed": 1} and summ["flagged"] == {"defocus_a": 1}
    assert summ["limits"]["ctf_failed"] == [None, 0.5]          # (the Live card names the rule)
    pf, mcf = _failed_project(tmp_path, "flip")
    g = ml.Gate(pf, mcf, _extract(pf, mcf))
    assert [g.accepted(int(i)) for i in pf.movies()["id"]] == [False, True, True]


def test_an_old_extract_counts_the_flags_of_its_own_version(tmp_path):
    """An Extract of settings version 4 flagged astigmatism only: under a panel with a typed lower defocus limit of
    1,000 A, its micrographs at 1,000 - 3,000 A are kept and not counted as flagged (today's defocus flag is not its)."""
    p, mc = _failed_project(tmp_path, "fit")
    ml.save(p, mc, {"defocus_a": [1000.0, 40000.0]})
    ids = [int(i) for i in p.movies()["id"]]
    v4 = _extract(p, mc, version=4)
    g = ml.Gate(p, mc, v4)
    assert [g.accepted(i) for i in ids] == [True, True, True]    # (version 4: no failed-fit rule; 1,010 A within)
    assert ml.flagged_of(v4) == {} and ml.state(p, v4)["flag_defs"] == {"astigmatism_a": [None, 2000.0]}
    new = _extract(p, mc)
    g = ml.Gate(p, mc, new)
    assert [g.accepted(i) for i in ids] == [False, True, True] and list(ml.flagged_of(new).values()) == ["defocus_a"]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_failed_fit_rule_in_node():
    """The page leaves out a failed CTF fit by Curate's own rule, decided per row by the server (micview
    failed_drop_rows: ctf_failed_drop = curate.failed_drops on the fit's unrounded defocus) - codes rings / bound,
    without a code a defocus at a bound (the failed fit's own when ctf flip set it to 0), not a halves-only failure.
    Cases: an older flip fit failed by the halves' test at 15,000 A (no code) is kept, and a fit without a
    code at 1,030.4 A (above the 1,030 A cutoff; 1,030 once rounded) is kept by the page as by Curate."""
    from celeris import micview

    class MC:
        params = {}
    st = [dict(defocus_u=1010.0, defocus_v=1010.0, fit_res_a=6.0, ctf_failed=BOUND, ctf_failed_code="bound"),
          dict(defocus_u=0.0, defocus_v=0.0, fit_res_a=6.0, ctf_failed=BOUND, ctf_failed_code="bound",
               ctf_failed_fit=dict(defocus_u=1010.0, defocus_v=1010.0)),
          dict(defocus_u=2500.0, defocus_v=2500.0, fit_res_a=6.0),
          dict(defocus_u=15000.0, defocus_v=15000.0, fit_res_a=5.0, ctf_failed=HALVES, ctf_failed_code="halves"),
          dict(defocus_u=0.0, defocus_v=0.0, fit_res_a=5.0, ctf_failed=HALVES,
               ctf_failed_fit=dict(defocus_u=15000.0, defocus_v=15000.0)),
          dict(defocus_u=0.0, defocus_v=0.0, fit_res_a=6.0, ctf_failed=BOUND,
               ctf_failed_fit=dict(defocus_u=1010.0, defocus_v=1010.0)),
          dict(defocus_u=1030.4, defocus_v=1030.4, fit_res_a=6.0, ctf_failed=BOUND)]
    rows = [dict(stem="abcdefg"[i], **micview._ctf_row(x)) for i, x in enumerate(st)]
    micview.failed_drop_rows(rows, MC())
    b = cu.failed_bounds(MC())
    want = [cu.failed_drops(x, 0.5 * (x["defocus_u"] + x["defocus_v"]), b) for x in st]
    assert want == [True, True, False, False, False, True, False]
    src = r"""
const M = require(process.argv[1]);
const rows = JSON.parse(process.argv[2]);
const j = M.judge(rows, {ctf_fit_a: [null, 10], ctf_failed: [null, 0.5]}, {});
const k = M.judge(rows, {ctf_fit_a: [null, 10]}, {});
process.stdout.write(JSON.stringify({out: j.out, by: j.by, none: k.n, text: M.breakdown(j, {ctf_fit_a: [null, 10]})}));
"""
    r = subprocess.run([NODE, "-e", src, JS, json.dumps(rows)], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["out"] == want and o["by"] == {"ctf_failed": 3} and o["none"] == 0
    assert "CTF fit failed" in o["text"]


def test_only_ring_and_bound_failures_are_left_out(tmp_path):
    """drop_failed_ctf leaves out what the earlier 3,000 A / 8 A limits did: a fit failed with no Thon rings or at a
    search bound. A fit failed only by the halves' test (5 A at 15,000 A) is kept, with a code or (an older MotionCtf
    job) without one; an older job's failed fit without a code is left out only when its defocus is at a bound."""
    rows = [(15000.0, 5.0, HALVES, "halves"), (15000.0, 5.0, HALVES, None), (1010.0, 6.0, BOUND, None),
            (12000.0, 30.0, RINGS, "rings"), (8000.0, 5.0, "", None)]
    p, mc = _failed_project(tmp_path, "fit", rows)
    ids = [int(i) for i in p.movies()["id"]]
    g = ml.Gate(p, mc, _extract(p, mc))
    assert [g.accepted(i) for i in ids] == [True, True, False, False, True]
    df = cu.micrograph_table(p, mc)
    assert df["ctf_failed"].tolist() == [0.0, 0.0, 1.0, 1.0, 0.0]
    ok, why = cu.judge(df, cu.default_limits())
    assert ok.tolist() == [True, True, False, False, True] and why[2] == "ctf_failed"
    assert "ctf_failed" in why[3]


def test_a_failed_fit_on_negative_stain_is_kept(tmp_path):
    """Negative stain: no CTF-fit limit and no failed-fit rule (stain.DEFAULTS drop_failed_ctf False) - a fit without
    rings (30 A at 12,000 A) and one at the search bound are kept by the panel, the Extract gate and a stain Curate job's
    defaults, as before the rule."""
    rows = [(12000.0, 30.0, RINGS, "rings"), (1010.0, 6.0, BOUND, "bound"), (15000.0, 25.0, "", None)]
    p, mc = _failed_project(tmp_path, "fit", rows, stain=True, name="stain")
    ids = [int(i) for i in p.movies()["id"]]
    assert ml.state(p, mc)["rules"] == {"ctf_failed": [None, None]}
    g = ml.Gate(p, mc, _extract(p, mc))
    assert all(g.accepted(i) for i in ids)
    ok, _why = cu.judge(cu.micrograph_table(p, mc), cu.default_limits(stain=True))
    assert ok.all() and cu.default_limits(stain=True)["ctf_failed"] == [None, None]


def test_review_job_and_live_settings_keep_the_failed_fit_rule(tmp_path):
    """"Review with these limits" makes a Curate job with the panel's rules (drop_failed_ctf on: the failed fit it
    proposes to leave out is the one the panel counts outside); a panel-mode Live gate refuses to turn the fixed rule
    off and accepts the value it has."""
    p, mc = _failed_project(tmp_path, "fit")
    rv = ml.review_job(p, mc)
    assert rv.params["drop_failed_ctf"] is True
    s = cu.settings_of(rv, cu.CurateSettings)
    df = cu.micrograph_table(p, mc)
    ok, why = cu.judge(df, cu.limits(s, df))
    assert ok.tolist() == [False, True, True] and why[0] == "ctf_failed"
    gate = cu.curate_job(p, mc, cu.CurateSettings(mode="panel"))
    cu.run_curate(p, gate)
    with pytest.raises(ValueError, match="fixed"):
        cu.set_live_settings(p, gate, {"drop_failed_ctf": False})
    cu.set_live_settings(p, gate, {"drop_failed_ctf": True})


def test_a_failed_flip_fit_is_left_out_with_its_reason(tmp_path):
    """ctf flip: a fit failed at the search bound (not phase-flipped: defocus 0) is left out by Curate's default
    drop_failed_ctf, as with ctf fit - before, it was kept - and its reason is named: the review row
    ("CTF fit failed: defocus 1010 A at a bound ..."), micrographs.csv, the summary (ctf_failed_by and a note) and
    a panel gate's numbers. A fit failed only by the halves' test is kept; an older job's failed flip fit without a
    code is judged by the defocus it found (Stats ctf_failed_fit), not by the 0 it was set to. Negative stain keeps
    them all."""
    import pandas as pd
    rows = [(1010.0, 6.0, BOUND, "bound"), (15000.0, 5.0, HALVES, "halves"), (12000.0, 30.0, RINGS, "rings"),
            (15000.0, 5.0, HALVES, None), (1010.0, 6.0, BOUND, None), (20000.0, 6.0, "", None)]
    p, mc = _failed_project(tmp_path, "flip", rows)
    ids = [int(i) for i in p.movies()["id"]]
    df = cu.micrograph_table(p, mc)
    assert df["ctf_failed"].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    want = [True, False, True, False, True, False]
    ok, why = cu.judge(df, cu.default_limits())
    assert (~ok).tolist() == want and why[0] == "ctf_failed"
    g = ml.Gate(p, mc, _extract(p, mc))
    assert [not g.accepted(i) for i in ids] == want
    job = cu.curate_job(p, mc, cu.CurateSettings(mode="auto"))
    summ = cu.run_curate(p, job)
    assert summ["accepted"] == 3 and summ["rejected_by"] == {"ctf_failed": 3, "ctf_fit_a": 1}   # (rings: 30 A too)
    assert summ["ctf_failed_by"] == {"defocus at a bound of the search range": 2, "no Thon rings agree with the fit": 1}
    assert any("3 micrographs left out because their CTF fit failed" in w for w in summ["warnings"])
    assert p.summary_of(p.job(job.id))["ctf_failed_note"] == summ["ctf_failed_note"]
    csv = pd.read_csv(p.job(job.id).find("micrographs.csv"), keep_default_na=False)
    assert csv["ctf_failed_why"].tolist()[0] == "CTF fit failed: " + BOUND
    r = cu.review(p, job.id)
    assert r["rows"][0]["ctf_failed_why"] == "CTF fit failed: " + BOUND and "ctf_failed_why" not in r["rows"][1]
    assert r["labels"]["ctf_failed"].startswith("CTF fit failed") and r["ctf_failed_by"] == summ["ctf_failed_by"]
    gate = cu.curate_job(p, mc, cu.CurateSettings(mode="panel"))
    ps = cu.panel_summary(p, p.job(gate.id))
    assert ps["rejected_by"] == {"ctf_failed": 3, "ctf_fit_a": 1} and ps["ctf_failed_by"] == summ["ctf_failed_by"]
    assert ps["ctf_failed_note"] == summ["ctf_failed_note"]
    ps_, mcs = _failed_project(tmp_path, "flip", rows, stain=True, name="stain")
    g = ml.Gate(ps_, mcs, _extract(ps_, mcs))
    assert all(g.accepted(int(i)) for i in ps_.movies()["id"])


def test_failed_ctf_reporting_with_the_rule_off_is_as_before(tmp_path):
    """drop_failed_ctf off (negative stain; ctf flip): a 30 A failed flip fit under a typed 40 A CTF-fit limit is
    accepted and flagged as before the rule (flagged "ctf_fit_a"); a micrograph rejected by drift alone is not said to
    be left out by a failed CTF fit; the summary has no ctf_failed keys and micrographs.csv is as before (ctf_failed 0
    for the unflipped fit, no ctf_failed_why column)."""
    import pandas as pd
    rows = [(12000.0, 30.0, RINGS, "rings"), (15000.0, 30.0, RINGS, "rings"), (15000.0, 6.0, "", None)]
    p, mc = _failed_project(tmp_path, "flip", rows, stain=True, name="off")
    ids = [int(i) for i in p.movies()["id"]]
    with p._db() as c:                                 # drift: the second micrograph over the limit
        for mid, d in zip(ids, (1.0, 99.0, 1.0)):
            m = json.loads(c.execute("SELECT meta FROM micrographs WHERE movie_id=?", (mid,)).fetchone()[0] or "{}")
            m["motion_path_a"] = d
            c.execute("UPDATE micrographs SET meta=? WHERE movie_id=?", (json.dumps(m), mid))
    s = cu.CurateSettings(mode="auto", drop_failed_ctf=False, max_ctf_fit_a=40.0, max_drift_a=50.0)
    j = cu.curate_job(p, mc, s)
    summ = cu.run_curate(p, j)
    assert summ["accepted"] == 2 and summ["rejected_by"] == {"drift_a": 1}
    assert "ctf_failed_by" not in summ and "ctf_failed_note" not in summ
    assert summ["flagged"] == {"ctf_fit_a": 1}
    csv = pd.read_csv(p.job(j.id).find("micrographs.csv"))
    assert "ctf_failed_why" not in csv and "ctf_unflipped" not in csv and csv["ctf_failed"].tolist() == [0.0, 0.0, 0.0]
    r = cu.review(p, j.id)
    assert "ctf_failed" not in r["labels"] and "ctf_failed_by" not in r


def test_panel_counts_only_what_the_failed_fit_rule_left_out(tmp_path):
    """A panel gate with one fit left out by the rule and one failed fit left out by hand: the review and the panel's
    summary give the same reasons (both counted, as rejected_by counts the limits' reasons); the reasons come from the
    cached judgement - with them a second poll with nothing changed opens no more catalog connections than without."""
    rows = [(1010.0, 6.0, BOUND, "bound"), (12000.0, 6.0, RINGS, "rings"), (20000.0, 6.0, "", None)]
    p, mc = _failed_project(tmp_path, "fit", rows, name="hand")
    stems = list(p.movies()["stem"])
    ml.save(p, mc, hand={stems[1]: False})
    gate = cu.curate_job(p, mc, cu.CurateSettings(mode="panel"))
    ps = cu.panel_summary(p, p.job(gate.id))
    want = {"defocus at a bound of the search range": 1, "no Thon rings agree with the fit": 1}
    assert ps["rejected_by"] == {"ctf_failed": 1, ml.HAND: 1} and ps["ctf_failed_by"] == want
    assert cu.review(p, gate.id)["ctf_failed_by"] == want
    reads = []
    real_table, real_db = cu.micrograph_table, p._db

    def count_db(*a, **k):
        reads.append(1)
        return real_db(*a, **k)
    try:
        cu.micrograph_table = lambda *a, **k: reads.append("table") or real_table(*a, **k)
        p._db = count_db
        again = cu.panel_summary(p, p.job(gate.id))
        with_reasons = list(reads)
        reads.clear()
        real_fr = ml.failed_reasons
        ml.failed_reasons = lambda *a, **k: []
        try:
            cu.panel_summary(p, p.job(gate.id))
        finally:
            ml.failed_reasons = real_fr
    finally:
        cu.micrograph_table = real_table
        p._db = real_db
    assert again["ctf_failed_by"] == want and "table" not in with_reasons and len(with_reasons) == len(reads)


def test_a_waiting_review_summary_names_the_failed_fits(tmp_path):
    """A Curate job in mode review waits with the numbers its rows show: ctf_failed_by and the note too."""
    p, mc = _failed_project(tmp_path, "flip", name="wait")
    j = cu.curate_job(p, mc, cu.CurateSettings(mode="review"))
    summ = cu.run_curate(p, j)
    assert p.job(j.id).status == "waiting" and summ["rejected"] == 1
    assert summ["ctf_failed_by"] == {"defocus at a bound of the search range": 1}
    assert p.summary_of(p.job(j.id))["ctf_failed_note"].startswith("1 micrograph left out because its CTF fit failed")


def test_negative_stain_keeps_a_flip_fit_with_the_rule_on(tmp_path):
    """Negative stain with drop_failed_ctf set on by hand: a flip fit failed at the search bound (not phase-flipped)
    is kept as before - by Curate and the panel page's rows (micview ctf_failed_drop) alike; a ctf fit (not flip)
    failure is left out by the rule as before."""
    from celeris import micview
    p, mc = _failed_project(tmp_path, "flip", stain=True, name="stainon")
    j = cu.curate_job(p, mc, cu.CurateSettings(mode="auto", drop_failed_ctf=True, max_ctf_fit_a=0.0))
    summ = cu.run_curate(p, j)
    assert summ["accepted"] == 3 and "ctf_failed_by" not in summ
    st = dict(defocus_u=0.0, defocus_v=0.0, fit_res_a=6.0, ctf_failed=BOUND, ctf_failed_code="bound",
              ctf_failed_fit=dict(defocus_u=1010.0, defocus_v=1010.0))
    row = dict(stem="x", **micview._ctf_row(st))
    micview.failed_drop_rows([row], p.job(mc.id))
    assert row["ctf_failed_drop"] is False
    pf, mcf = _failed_project(tmp_path, "fit", stain=True, name="stainfit")
    j = cu.curate_job(pf, mcf, cu.CurateSettings(mode="auto", drop_failed_ctf=True, max_ctf_fit_a=0.0))
    assert cu.run_curate(pf, j)["rejected_by"] == {"ctf_failed": 1}


def test_the_failed_fit_help_says_flip_fits_are_left_out():
    """The form's help for drop_failed_ctf says what the job does now."""
    from celeris import jobs, jobspec, uimeta
    d = {x["type"]: x for x in uimeta.annotate([jobspec.describe(jobs.registry()["Curate"])])}
    cur = {f["name"]: f for f in d["Curate"]["settings"]}["drop_failed_ctf"]["help"]
    assert "left out too" in cur and "and are kept" not in cur



@pytest.mark.skipif(NODE is None, reason="needs node")
def test_phase_median_in_node():
    src = """
const M = require(process.argv[1]);
const rows = [{phase_shift_deg: 110}, {phase_shift_deg: 50}, {phase_shift_deg: 5, ctf_failed: 'no rings'}, {}];
console.log(JSON.stringify([M.phaseMedian(rows), M.phaseMedian(rows.slice(2)), M.phaseMedian(rows.concat({phase_shift_deg: 0}))]));
"""
    assert json.loads(subprocess.check_output([NODE, "-e", src, JS])) == [80, None, 50]


def test_live_curate_pending_and_replaced_movie_in_bulk(tmp_path):
    from celeris import curate as cu
    from celeris.jobs import new_job
    p, mc = _project(tmp_path, 2, [0., 0.])
    mid = int(p.movies()["id"].iloc[0])
    job = new_job(p, "Curate", {"micrographs": mc.id}, dict(mode="auto", max_phase_shift_deg=60.))
    cu.run_curate(p, job)
    p.update_params(job, live=True)
    job = p.job(job.id)
    assert not cu.rejected(p, job, [mid])
    fit = pp.CTFFit(8500., 8300., 30., 4., 1., {})
    cu.note_pending(mc, mid, "m0", fit, {"phase_shift_deg": 80.})
    try:
        assert cu.rejected(p, job, [mid]) == {mid}
        p.add_micrograph(mc, mid, str(tmp_path / "m0.mrc"), 1., (64, 64), fit, {"phase_shift_deg": 80.})
    finally:
        cu.forget_pending(mc, mid)
    assert cu.rejected(p, job, [mid]) == {mid}


# --- the live Curate gate's verdict cache (agrees with a fresh judgement through appends, replacements, removals,
# rows pending in this process, hand verdicts, limit changes by another process inside a batch(), decisions.json
# rewritten within one file-system clock tick) and the panel gate under an ice limit
QUIET = dict(min_ctf_score=0, max_drift_a=0, max_local_rms_a=0, max_ctf_tilt_deg=0, max_ice_ring=0)


def _live_gate(p, mc, **lim):
    from celeris.jobs import new_job
    g = new_job(p, "Curate", {"micrographs": mc.id}, dict(mode="auto", **lim))
    cu.run_curate(p, g, log=lambda *a: None)
    p.update_params(g, live=True)
    g = p.job(g.id)
    assert cu.is_live(g)
    return g


def _truth(p, gate, ids):
    """What a fresh process would answer: the gate's stored limits (read from the file), its decisions, every row of
    the job (pending rows of this process included) judged together, the ice above the job's thinnest ice."""
    gate = p.job(gate.id)
    lim = Project._summary_file(os.path.join(gate.path, "summary.json")).get("limits") or {}
    dec = cu.decisions(gate)
    df = cu.micrograph_table(p, gate.params["micrographs"], None, job_ice=True)
    v = {}
    if len(df):
        ok, _ = cu.judge(df, lim)
        v = dict(zip(df["movie_id"].astype(int).tolist(), ok.tolist()))
    return {i for i in ids if not dec.get(i, v.get(i, True))}


def _meta(rnd):
    return dict(exposure_e_a2=rnd.choice([40.0, 38.0, 30.0, 20.0, 45.0]), ice_ring=2.0,
                ctf_score=rnd.choice([0.3, 0.2, 0.02]), motion_path_a=rnd.choice([10.0, 40.0, 90.0]),
                local_rms_a=0.5, ctf_tilt_deg=2.0)


@pytest.mark.parametrize("ice", [False, True])
def test_r5_live_gate_matches_a_fresh_judgement(tmp_path, ice):
    """60 random steps (row replaced, row removed, a row pending in this process then committed, hand verdict, limits
    changed on the page): after each, rejected() over the pass and accepted() of one micrograph equal a fresh judgement.
    A replaced row is judged again."""
    rnd = random.Random(7 + ice)
    p, mc = _project(tmp_path, 16)
    ids = p.movies()["id"].astype(int).tolist()
    stems = dict(zip(p.movies()["id"].astype(int), p.movies()["stem"].astype(str)))
    gate = _live_gate(p, mc, **QUIET, **({"max_ice_a": 200.0} if ice else {}))
    pending = {}
    fit = pp.CTFFit(15000, 15000, 0.0, 4.0, 1.0, {})

    def put(m, meta):
        p.add_micrograph(mc, m, str(tmp_path / f"r{m}.mrc"), 1.0, (64, 64), fit, meta=meta)

    try:
        for step in range(60):
            op, m = rnd.choice(["replace", "replace", "forget", "pend", "commit", "decide", "limits"]), rnd.choice(ids)
            if op == "replace":
                put(m, _meta(rnd))
            elif op == "forget":
                p.forget(mc, [m])
            elif op == "pend":
                pending[m] = _meta(rnd)
                cu.note_pending(mc, m, stems[m], fit, pending[m])
            elif op == "commit" and pending:
                m = rnd.choice(sorted(pending))
                put(m, pending.pop(m))
                cu.forget_pending(mc, m)
            elif op == "decide":
                cu.set_decision(p, p.job(gate.id), [m], rnd.choice([True, False, None]))
            elif op == "limits":
                s = {"max_drift_a": rnd.choice([0.0, 50.0]), "min_ctf_score": rnd.choice([0.0, 0.1])}
                if ice:
                    s["max_ice_a"] = rnd.choice([200.0, 500.0, 0.0])
                cu.set_live_settings(p, gate.id, s)
            g = p.job(gate.id)
            want = _truth(p, g, ids)
            assert cu.rejected(p, g, ids) == want, (step, op, m)
            one = rnd.choice(ids)
            assert cu.accepted(p, g, one) == (one not in want), (step, op, one)
    finally:
        cu.forget_pending(mc)


def test_r5_live_gate_limit_change_read_inside_a_batch_is_kept_after_it(tmp_path):
    """INHERITED (the earlier code too). A live chain's pass runs in Project.batch() (pipeline._Looks), where each summary.json
    is read once. When the gate's summary was read earlier in the batch and the user tightens a limit from the
    dashboard meanwhile, _live_entry takes the new file's stamp (os.stat) with the batch's old limits - and keeps that
    pair after the batch, until the summary changes again or LIVE_FULL_S (the earlier code: until the summary changes)."""
    p, mc = _project(tmp_path, 12)
    ids = p.movies()["id"].astype(int).tolist()
    gate = _live_gate(p, mc, **QUIET)
    assert cu.rejected(p, gate, ids) == set()
    with p.batch():
        p.summary_of(gate)                               # (the pass looked at the gate: pipeline.gate_reasons)
        t = threading.Thread(target=lambda: cu.set_live_settings(Project(p.root), gate.id, {"max_drift_a": 50.0}))
        t.start()
        t.join()                                         # (the dashboard's request, another thread / process)
        cu.rejected(p, p.job(gate.id), ids)              # (inside the batch an old answer is acceptable)
    g = p.job(gate.id)
    assert cu.rejected(p, g, ids) == _truth(p, g, ids) == {ids[2]}      # micrograph 2 drifted 90 A


def test_r5_live_gate_sees_decisions_rewritten_within_one_clock_tick(tmp_path):
    """INHERITED (the earlier code too; NIT). curate._stamp keys the cache on the mtimes of summary.json and decisions.json
    alone; miclimits.stamp adds inode and size because a file replaced within one tick of a coarse file-system clock
    keeps its mtime. Two verdicts in one tick (both files rewritten): the second is not seen for LIVE_FULL_S."""
    p, mc = _project(tmp_path, 12)
    ids = p.movies()["id"].astype(int).tolist()
    gate = _live_gate(p, mc, **QUIET)
    cu.set_decision(p, gate, [ids[0]], False)
    g = p.job(gate.id)
    assert cu.rejected(p, g, ids) == {ids[0]}
    st = {n: os.stat(os.path.join(g.path, n)) for n in ("summary.json",)}
    dpath = g.find("decisions.json")
    st["decisions"] = os.stat(dpath)
    cu.set_decision(p, g, [ids[0]], None)                # the second click, in the same tick:
    os.utime(dpath, ns=(st["decisions"].st_atime_ns, st["decisions"].st_mtime_ns))
    sp = os.path.join(g.path, "summary.json")
    os.utime(sp, ns=(st["summary.json"].st_atime_ns, st["summary.json"].st_mtime_ns))
    g = p.job(gate.id)
    assert cu.rejected(p, g, ids) == _truth(p, g, ids) == set()


def test_r5_panel_gate_follows_a_new_thinnest_micrograph(tmp_path):
    """INHERITED (the earlier code too). An earlier change made the live Curate gate judge the whole job when any row changes under an
    ice limit (the thickness is above the job's thinnest ice). The panel gate (mode panel, the Extract's
    micrograph_limits panel) judges only the changed rows, so a new thinnest micrograph leaves every older verdict on
    the old reference until miclimits.FULL_S (300 s)."""
    from celeris import miclimits as ml
    p, mc = _project(tmp_path, 12)
    ids = p.movies()["id"].astype(int).tolist()
    ml.save(p, mc, {"ice_a": [None, 200.0]})
    before = ml.verdicts(p, mc)
    assert before[ids[0]][0]
    p.add_micrograph(mc, ids[1], str(tmp_path / "thin.mrc"), 1.0, (64, 64), pp.CTFFit(15000, 15000, 0.0, 4.0, 1.0, {}),
                     meta=dict(exposure_e_a2=4000.0, ice_ring=2.0, ctf_score=0.3, motion_path_a=10.0))
    fresh = cu.micrograph_table(p, mc, None, job_ice=True).set_index("movie_id")
    assert fresh.loc[ids[0], "ice_a"] > 200.0              # micrograph 0 is now 9,000 A above the thinnest ice
    assert not ml.verdicts(p, mc)[ids[0]][0]
