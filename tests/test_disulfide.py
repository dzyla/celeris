# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Disulfides (disulfide.py) on BPTI (5PTI, three disulfides, its SSBOND records in tests/data/frag_bpti.pdb) in its
synthetic map, on the CPU: detection (the deposited pairs found by distance, no false pairs, an opened one listed as one to
form), the files' records read and written (PDB SSBOND, mmCIF struct_conn), the restraints from the records whatever the
distance, the editor's Form / Break disulfide (SG-SG 2.03 A after the live refinement; undo / redo / the saved state replay
exactly), the To fix queue's kinds and fix, the report's disulfide table, RefineModel keeping the recorded pairs.

    CELERIS_DEVICE=cpu pytest -q tests/test_disulfide.py
"""
import json
import math
import os
import time

import numpy as np
import pytest
import torch

from celeris import disulfide as ds
from celeris import fixqueue as fq
from celeris import modelgeom as mg
from celeris import modelstats as ms
from celeris import modelval as mv
from celeris import modelzone as mz
from celeris import restraints as rs
from celeris.modeltools import residue_keys

from test_modelrefine import APIX, RES, SILENT, frag, synth

DEPOSITED = [("A:14", "A:38"), ("A:30", "A:51"), ("A:5", "A:55")]


def _rot(p, o, u, th):
    u = u / np.linalg.norm(u)
    w = p - o
    return o + w * math.cos(th) + np.cross(u, w) * math.sin(th) + u * (w @ u) * (1 - math.cos(th))


def opened(deg=160.0, keep_record=False):
    """BPTI with the SG of Cys 14 turned deg about CA - CB (SG - SG to Cys 38: 3.7 A at 160 deg) and, unless keep_record,
    its SSBOND record taken out."""
    m = frag("bpti")
    C = ds.cysteines(m)
    a = C["A:14"]
    x = m.xyz.copy()
    x[a["SG"]] = _rot(x[a["SG"]], x[a["CB"]], x[a["CB"]] - x[a["CA"]], math.radians(deg))
    m.xyz = x
    if not keep_record:
        m.ss = [p for p in m.ss if p != ("A:14", "A:38")]
    return m


def sg_sg(x, C, a, b):
    return float(np.linalg.norm(np.asarray(x)[C[a]["SG"]] - np.asarray(x)[C[b]["SG"]]))


@pytest.fixture(scope="module")
def bpti_map():
    return synth(frag("bpti"))


def engine(m, bpti_map):
    v, o = bpti_map
    return mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


def settle(eng, t_max=120.0):
    t0 = time.time()
    while time.time() - t0 < t_max:
        if eng.live_frame().get("phase") in ("settled", "failed"):
            return
        time.sleep(0.02)


def test_detection_finds_the_deposited_pairs_and_no_others():
    m = frag("bpti")
    assert sorted(m.ss) == sorted(DEPOSITED)                    # SSBOND read
    m.ss = None
    S = ds.survey(m)
    assert sorted((p["a"], p["b"]) for p in S["pairs"] if p["state"] == "formed") == sorted(ds.pair_key(*p) for p in DEPOSITED)
    assert S["counts"]["open"] == 0 and S["counts"]["broken"] == 0 and S["counts"]["outliers"] == 0
    assert S["counts"]["cysteines"] == 6
    # one opened: listed as a disulfide to form (reachable), the others still formed
    S = ds.survey(opened(), declared=[p for p in DEPOSITED if p != ("A:14", "A:38")])
    st = {(p["a"], p["b"]): p["state"] for p in S["pairs"]}
    assert st[ds.pair_key("A:14", "A:38")] == "open" and sum(v == "formed" for v in st.values()) == 2
    # recorded but apart: broken
    S = ds.survey(opened(keep_record=True), declared=DEPOSITED, bonded=[p for p in DEPOSITED if p != ("A:14", "A:38")])
    assert {(p["a"], p["b"]): p["state"] for p in S["pairs"]}[ds.pair_key("A:14", "A:38")] == "broken"


def test_restraints_follow_the_records():
    m = opened(keep_record=True)                               # SG - SG 3.7 A but recorded: bonded
    T = rs.build(m, log=SILENT)
    assert sorted(T.ss) == sorted(ds.pair_key(*p) for p in DEPOSITED)
    T = rs.build(m, disulfides="off", log=SILENT)
    assert T.ss == []
    m2 = opened()                                              # no record, 3.7 A: not bonded (auto never forms one)
    assert sorted(rs.build(m2, log=SILENT).ss) == sorted(ds.pair_key(*p) for p in DEPOSITED if p != ("A:14", "A:38"))


def test_write_and_read_keep_the_disulfides(tmp_path):
    m = frag("bpti")
    for ext, write in (("cif", mv.write_cif), ("pdb", mv.write_pdb)):
        p = str(tmp_path / f"bpti.{ext}")
        write(p, m)
        back = mv.read_model(p)
        assert sorted(back.ss) == sorted(m.ss), ext
    text = open(tmp_path / "bpti.cif", encoding="utf-8").read()
    assert "_struct_conn.conn_type_id" in text and text.count("disulf") >= 3


def test_form_disulfide_undo_redo_replay(bpti_map):
    m = opened()
    eng = engine(m, bpti_map)
    C = ds.cysteines(m)
    assert ds.pair_key("A:14", "A:38") not in eng.ss_pairs()
    ms.ensure(eng, cc=False)
    Q = fq.queue(eng)
    rows = {e["key"].rsplit(":", 1)[0]: e for e in Q["to_fix"]}
    assert any(i["kind"] == "disulfide" for i in rows["A:14"]["items"])
    assert rows["A:14"]["suggested"] == "ssform"
    r14 = [i for i, k in enumerate(residue_keys(eng.model)) if str(k) == "A:14"][0]
    P = mz.ss_partners(eng, r14)
    assert P["partners"][0]["key"] == "A:38" and P["partners"][0]["ok"]
    assert P["partners"][0]["density"][1] > 3                  # the map joins the SG atoms where they close it
    x0 = eng.x.copy()
    mz._disulfide(eng, "ss_form", dict(residue=r14))
    settle(eng)
    eng.accept()
    d = sg_sg(eng.x, C, "A:14", "A:38")
    assert abs(d - 2.04) < 0.05, d
    assert ds.pair_key("A:14", "A:38") in eng.ss_pairs()
    x1 = eng.x.copy()
    eng.undo()
    assert ds.pair_key("A:14", "A:38") not in eng.ss_pairs() and np.abs(eng.x - x0).max() < 1e-9
    eng.redo()
    assert ds.pair_key("A:14", "A:38") in eng.ss_pairs() and np.abs(eng.x - x1).max() < 1e-9
    st = json.loads(json.dumps(eng.state(), default=mz._json_default))
    e2 = engine(m, bpti_map)
    e2.restore(st)
    assert sorted(e2.ss_pairs()) == sorted(eng.ss_pairs()) and np.abs(e2.x - x1).max() < 1e-9
    # the written model holds it
    assert ds.pair_key("A:14", "A:38") in eng.written_model().ss
    # refused: already bonded, not a cysteine
    with pytest.raises(ValueError, match="already bonded"):
        mz._disulfide(eng, "ss_form", dict(residue=r14))
    with pytest.raises(ValueError, match="not a cysteine"):
        mz._disulfide(eng, "ss_form", dict(residue=0))


def test_break_disulfide_and_reject(bpti_map):
    eng = engine(frag("bpti"), bpti_map)
    r30 = [i for i, k in enumerate(residue_keys(eng.model)) if str(k) == "A:30"][0]
    mz._disulfide(eng, "ss_break", dict(residue=r30))
    assert ds.pair_key("A:30", "A:51") not in eng.ss_pairs()
    eng.reject()                                               # Reject takes the break back
    assert ds.pair_key("A:30", "A:51") in eng.ss_pairs()
    mz._disulfide(eng, "ss_break", dict(residue=r30))
    settle(eng)
    eng.accept()
    assert ds.pair_key("A:30", "A:51") not in eng.ss_pairs()
    ms.ensure(eng, cc=False)
    keys = {e["key"].rsplit(":", 1)[0] for e in fq.queue(eng)["to_fix"] if any(i["kind"] == "disulfide" for i in e["items"])}
    assert "A:30" not in keys                                  # a pair the user broke is not listed as one to form
    eng.undo()
    assert ds.pair_key("A:30", "A:51") in eng.ss_pairs()


def test_geometry_outlier_text():
    t = dict(ss_state=["formed"], ss_partner=["A:38"], ss_d=[2.3], ss_a1=[95.0], ss_a2=[93.0], ss_chi3=[-113.0])
    f = mg.residue_problems(t, 0, None)
    assert "ssgeom" in f and "2.30" in f["ssgeom"]
    t["ss_d"] = [2.03]
    t["ss_a1"], t["ss_a2"] = [104.0], [103.0]
    assert "ssgeom" not in mg.residue_problems(t, 0, None)
    assert (mg.SS_D, mg.SS_A, mg.SS_OUT_D, mg.SS_OUT_ANGLE, mg.SS_CHI3_MIN) == (ds.SS_BOND[0], ds.SS_ANGLE[0], ds.OUT_D_A,
                                                                         ds.OUT_ANGLE, ds.CHI3_MIN)
    js = open(os.path.join(os.path.dirname(mg.__file__), "web", "modelgeom.js"), encoding="utf-8").read()
    assert f"SS_D: {mg.SS_D:.3f}, SS_A: {mg.SS_A}," in js                # the page's copy of the same limits
    # the CB-SG-SG-CB term's wells (two-fold): the measured -85 and the one 180 deg away
    t0, s0, per = rs.SS_TORSION
    assert per == 2 and -95 < t0 < -75


def test_report_lists_the_disulfides(bpti_map):
    v, o = bpti_map
    m = frag("bpti")
    r = mv.report(v, m, APIX, o, res_a=RES, log=SILENT)
    assert r["summary"]["disulfides"] == 3 and r["summary"]["disulfides_open"] == 0
    assert len(r["disulfides"]) == 3 and all(abs(p["sg_sg"] - 2.03) < 0.1 for p in r["disulfides"])
    assert all(p["density"][1] > 3 for p in r["disulfides"])


def test_refine_model_keeps_recorded_disulfides(bpti_map):
    from celeris import modelrefine as mr
    v, o = bpti_map
    m = opened(keep_record=True)
    C = ds.cysteines(m)
    out = mr.refine_model(m, v, APIX, RES, origin_a=o, iters=40, trial_iters=10, rotamers=False, adp=False,
                          device=torch.device("cpu"), log=SILENT)
    assert sorted(out["model"].ss) == sorted(ds.pair_key(*p) for p in DEPOSITED)
    assert abs(sg_sg(out["model"].xyz, C, "A:14", "A:38") - 2.03) < 0.1
    assert out["summary"]["disulfides"]["bonded"] == 3


def test_open_disulfide_edit_has_an_effect(bpti_map):
    """The edit card's numbers before Accept (modelstats.effect) for a disulfide edit: the problem it fixes."""
    eng = engine(opened(), bpti_map)
    ms.ensure(eng, cc=False)
    r14 = [i for i, k in enumerate(residue_keys(eng.model)) if str(k) == "A:14"][0]
    mz._disulfide(eng, "ss_form", dict(residue=r14))
    settle(eng)
    t0, E = time.time(), None
    while E is None and time.time() - t0 < 60:              # (the numbers are written just after the phase turns settled)
        E = (eng.live_frame(nsince=-1).get("numbers") or {}).get("effect")
        time.sleep(0.05)
    assert E is not None and E["open"]
    assert {(d["key"], d["kind"]) for d in E["problems"]["fixed"]} >= {("A:14:CYS", "disulfide"), ("A:38:CYS", "disulfide")}
    eng.reject()


def test_saved_job_keeps_a_formed_disulfide(bpti_map, tmp_path):
    """A disulfide formed in the editor: Save makes a RefineModel job whose model has it bonded and recorded
    (struct_conn), and the editor of that job starts with it."""
    from celeris import jobs
    from celeris.project import Project
    from test_modelrefine import _map_job
    v, o = bpti_map
    p = Project(str(tmp_path / "prj"))
    m = opened()
    y = mv.subset(m, np.arange(len(m)))
    y.ss = m.ss
    y.xyz = m.xyz - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), y)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False))
    s = jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    assert s["disulfides"]["bonded"] == 2 and s["disulfides"]["open"] == 1      # listed as one to form, not bonded
    j = p.job(j.id)
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    r14 = [i for i, k in enumerate(residue_keys(eng.model)) if str(k) == "A:14"][0]
    mz._disulfide(eng, "ss_form", dict(residue=r14))
    settle(eng)
    eng.accept()
    mz.save_state(j, eng)
    nj = mz.save_as_job(p, j, eng, "edited")
    s2 = jobs.registry()["RefineModel"].run(p, p.job(nj.id), log=SILENT)
    nj = p.job(nj.id)
    out = mv.read_model(nj.find("fitted.cif"))
    assert ds.pair_key("A:14", "A:38") in out.ss and s2["disulfides"]["bonded"] == 3
    again = mz.open_engine(p, nj, device=torch.device("cpu"), log=SILENT)
    assert ds.pair_key("A:14", "A:38") in again.ss_pairs()


def test_renumbered_disulfides_survive_the_saved_state(bpti_map):
    """A chain renumbered (Build > Labels) renames its disulfide records; the saved state replayed (the page opened
    again) and an undo / redo after it keep them: the splice entry holds its rows' records. Before, the replayed model
    had no disulfide at all (the old keys named no residue), so none was restrained or written."""
    from celeris import modelbuild as mb
    eng = engine(frag("bpti"), bpti_map)
    d = mb.relabel(eng, chains=["A"], offset=100)
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=True)
    want = sorted(ds.pair_key(f"A:{int(a.split(':')[1]) + 100}", f"A:{int(b.split(':')[1]) + 100}") for a, b in DEPOSITED)
    assert sorted(eng.ss_pairs()) == want
    st = json.loads(json.dumps(eng.state(), default=mz._json_default))
    e2 = engine(frag("bpti"), bpti_map)
    e2.restore(st)
    assert sorted(e2.ss_pairs()) == want
    assert sorted(e2.written_model().ss) == want
    e2.undo()
    assert sorted(e2.ss_pairs()) == sorted(ds.pair_key(*p) for p in DEPOSITED)
    e2.redo()
    assert sorted(e2.ss_pairs()) == want
    # the same from a state with the edit undone (in the future list): redo after the replay
    eng.undo()
    e3 = engine(frag("bpti"), bpti_map)
    e3.restore(json.loads(json.dumps(eng.state(), default=mz._json_default)))
    assert sorted(e3.ss_pairs()) == sorted(ds.pair_key(*p) for p in DEPOSITED)
    e3.redo()
    assert sorted(e3.ss_pairs()) == want


def test_saved_edits_survey_with_alternate_conformers(tmp_path):
    """A saved-edits job (edited_result) of a model with alternate conformers: the returned model has them written
    back after their residues, and the disulfide survey reads the topology's own atoms (it read the first rows of the
    model with the conformers back: other atoms' coordinates from the first alternate on)."""
    from types import SimpleNamespace
    from celeris import modelrefine as mr
    lines = open(os.path.join(os.path.dirname(__file__), "data", "frag_bpti.pdb")).read().splitlines()
    out = []
    for ln in lines:                                    # Arg 1 with a second side-chain conformer, before every cysteine
        if ln.startswith("ATOM") and ln[22:26].strip() == "1" and ln[12:16].strip() not in ("N", "CA", "C", "O", "CB"):
            out.append(ln[:16] + "A" + ln[17:54] + "  0.60" + ln[60:])
            out.append(ln[:16] + "B" + ln[17:30] + f"{float(ln[30:38]) + 0.4:8.3f}" + ln[38:54] + "  0.40" + ln[60:])
        else:
            out.append(ln)
    with open(str(tmp_path / "with_alternates.pdb"), "w") as f:
        f.write("\n".join(out) + "\n")
    src = str(tmp_path / "with_alternates.cif")
    mv.write_cif(src, mv.read_model(str(tmp_path / "with_alternates.pdb")))
    given = mv.read_model(src)
    main, parked = mv.park_alternates(mr.input_model(given))
    assert parked is not None and len(parked["model"]) >= 5
    job = SimpleNamespace(out=lambda name: str(tmp_path / name), params={}, name="j", path=str(tmp_path))
    r = mr.edited_result(SimpleNamespace(root=str(tmp_path)), job, None, given, log=SILENT, src=src)
    T = r["topology"]
    assert len(r["model"]) == T.n + len(parked["model"])               # the conformers are back in the model
    want = ds.survey(T.model, x=T.x0, bonded=T.ss, declared=ds.pairs_of(T.ss))["counts"]
    got = r["summary"]["disulfides"]
    assert got["bonded"] == 3 and "outliers" in got, got
    assert (got["open"], got["outliers"]) == (want["open"], want["outliers"]) == (0, 0), (got, want)


def test_side_chain_stage_keeps_the_jobs_disulfide_setting(bpti_map, tmp_path, monkeypatch):
    """RefineModel's side-chain stage rebuilt the final topology with rs.build(m) - disulfides auto - so a job run with
    disulfides off had the three BPTI pairs bonded again by distance for the stage's B fit and the summary's final
    geometry, while the refinement had run without them."""
    from types import SimpleNamespace
    from celeris import modelrefine as mr
    from celeris import sidechains as sc
    v, o = bpti_map
    m = frag("bpti")
    m.ss = []                          # as refine_model leaves a disulfides-off model: no pair bonded
    monkeypatch.setattr(sc, "build_side_chains", lambda model, *a, **k: dict(model=model, table=[], summary={}))
    built = []
    real = rs.build
    monkeypatch.setattr(rs, "build", lambda *a, **k: built.append(real(*a, **k)) or built[-1])
    s = mr.RefineModelSettings(disulfides="off", adp=False, finalize=False, use_half=0, side_chain_sequence="")
    X = dict(tg=dict(origin=o, localres=None), vol=v, apix=APIX, res=RES, h1=None, h2=None)
    job = SimpleNamespace(out=lambda name: str(tmp_path / name))
    mr.side_chain_stage(None, job, s, X, m, dict(summary={}), log=SILENT)
    assert built and list(built[-1].ss) == []
    s.disulfides = "auto"
    built.clear()
    mr.side_chain_stage(None, job, s, X, m, dict(summary={}), log=SILENT)
    assert len(built[-1].ss) == 3
