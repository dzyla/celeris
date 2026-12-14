# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Low-density stretches and possibly misplaced chains (lowdensity.py, modelval.report) on synthetic maps of a known
answer, on the CPU:

    - BPTI (58 residues) in a map made from the model without an internal stretch (9 - 14) and the C-terminal residues
      (56 - 58): the rule removes exactly those, labelled internal / C-terminal, and keeps every residue the map holds;
    - in the map of the whole model nothing is removed;
    - min_run keeps a stretch shorter than it, protect keeps the user's residues, the pLDDT gate removes only residues
      under its limit, ss_guard keeps a helix residue whose own density is fine;
    - an unknown feature is refused;
    - the RefineModel job on the BPTI map without 9 - 14 and 56 - 58: the stretch 9 - 14 is reported (56 - 58 is
      shorter than the report's run of 5) in report.json, residues.csv and the summary, with a warning - and nothing is
      removed from the model;
    - a chain moved out of its density is flagged as possibly misplaced, the chain in its density is not; pLDDT given
      per residue is carried into the stretches;
    - jobs made with the experimental trim_unsupported setting still load.

    CELERIS_DEVICE=cpu pytest -q tests/test_lowdensity.py
"""
import numpy as np
import pytest
import torch

from celeris import modelgeom as mg
from celeris import modelval as mv
from celeris import lowdensity as rt

from test_model_delete import _heavy
from test_modelrefine import APIX, RES, SILENT, _map_job, frag

torch.set_num_threads(2)
GONE = list(range(9, 15)) + [56, 57, 58]


def _box(m, pad=16.0):
    n = int((np.ptp(m.xyz, axis=0).max() + 2 * pad) / APIX) // 2 * 2
    return n, m.xyz.mean(0) - (n // 2) * APIX


def _map(m, n, o, noise=0.05, seed=3):
    from celeris.modelfit import lowpass
    v = lowpass(mv.model_map(m, n, APIX, o), APIX, RES)
    g = torch.Generator(device=v.device).manual_seed(seed)
    return (v + noise * v.std() * torch.randn(v.shape, generator=g, device=v.device)).cpu().numpy()


@pytest.fixture(scope="module")
def bpti():
    m = _heavy(frag("bpti"))
    num = mg.resnum_int(m.resseq)
    n, o = _box(m)
    part = mv.subset(m, ~np.isin(num, GONE))
    F_cut = rt.features(m, _map(part, n, o), APIX, o, RES)
    F_all = rt.features(m, _map(m, n, o), APIX, o, RES)
    return dict(m=m, F_cut=F_cut, F_all=F_all)


RULE = rt.Rule("q_rel", 0.5, 0.0, window=3, min_run=3, ss_guard=True)


def test_features_separate(bpti):
    F = bpti["F_cut"]
    gone = np.isin(F["num"], GONE)
    assert np.nanmax(F["q_rel"][gone]) < np.nanmin(F["q_rel"][~gone][2:-2]) + 0.2
    assert np.nanmedian(F["q_rel"][~gone]) > 0.7 and np.nanmedian(F["q_rel"][gone]) < 0.4
    assert np.nanmedian(F["dens_rel"][~gone]) == pytest.approx(1.0, abs=0.15) and np.nanmedian(F["dens_rel"][gone]) < 0.3


def test_rule_removes_the_unsupported_stretches(bpti):
    F = bpti["F_cut"]
    rm = rt.low_mask(F, RULE)
    assert sorted(F["num"][rm].tolist()) == GONE
    runs = rt.stretches(F, rm)
    assert [(r["first"], r["last"], r["kind"]) for r in runs] == [(9, 14, "internal"), (56, 58, "C-terminal")]
    both = rt.Rule("both", 0.5, 0.3, window=3, min_run=3)
    assert sorted(F["num"][rt.low_mask(F, both)].tolist()) == GONE


def test_whole_map_keeps_everything(bpti):
    assert not rt.low_mask(bpti["F_all"], RULE).any()


def test_min_run_protect_plddt(bpti):
    F = bpti["F_cut"]
    long_run = rt.Rule("q_rel", 0.5, 0.0, window=1, min_run=4)
    assert sorted(F["num"][rt.low_mask(F, long_run)].tolist()) == list(range(9, 15))   # 56 - 58: a run of 3
    protect = np.isin(F["num"], [9, 10])
    rm = rt.low_mask(F, RULE, protect=protect)
    assert sorted(F["num"][rm].tolist()) == [11, 12, 13, 14, 56, 57, 58]
    protect = np.isin(F["num"], [11, 12])                        # what is left either side is shorter than min_run
    assert sorted(F["num"][rt.low_mask(F, RULE, protect=protect)].tolist()) == [56, 57, 58]
    plddt = np.where(np.isin(F["num"], [56, 57, 58]), 40.0, 95.0)
    gated = rt.Rule("q_rel", 0.5, 0.0, window=3, min_run=3, plddt_max=70.0)
    assert sorted(F["num"][rt.low_mask(F, gated, plddt=plddt)].tolist()) == [56, 57, 58]
    assert not rt.low_mask(F, gated).any()                      # no pLDDT: the gate removes nothing


def test_ss_guard_keeps_a_supported_helix_residue(bpti):
    F = dict(bpti["F_all"])
    i = int(np.flatnonzero(F["ss"] == "H")[0]) if (F["ss"] == "H").any() else 5
    F["ss"] = F["ss"].copy()
    F["ss"][i] = "H"
    q = F["q_rel"].copy()
    q[i - 3:i] = 0.1                                             # low neighbours: the running median pulls i under
    q[i + 1:i + 4] = 0.1
    F["q_rel"] = q
    smooth = rt.Rule("q_rel", 0.5, 0.0, window=3, min_run=1, ss_guard=False)
    guard = rt.Rule("q_rel", 0.5, 0.0, window=3, min_run=1, ss_guard=True)
    assert rt.low_mask(F, smooth)[i] and not rt.low_mask(F, guard)[i]


def test_unknown_feature_refused(bpti):
    with pytest.raises(ValueError):
        rt.low_mask(bpti["F_all"], rt.Rule("b_factor", 0.5))




def _project_with_map(tmp_path, m_map, m_model):
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    n, o = _box(m_model)
    v = _map(m_map, n, o)
    y = mv.subset(m_model, np.arange(len(m_model)))
    y.xyz = m_model.xyz - o                                      # the map's frame: origin 0
    mv.write_cif(p.abs("start.cif"), y)
    return p, _map_job(p, v)


def test_job_reports_the_stretch_and_removes_nothing(tmp_path):
    import csv
    import json
    from celeris import jobs
    m = _heavy(frag("bpti"))
    p, rj = _project_with_map(tmp_path, mv.subset(m, ~np.isin(mg.resnum_int(m.resseq), GONE)), m)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, build_side_chains=False))
    s = jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    rep = json.load(open(j.find("report.json"), encoding="utf-8"))
    runs = rep["low_density"]["stretches"]
    assert [(r["first"], r["last"], r["kind"]) for r in runs] == [(9, 14, "internal")]
    assert runs[0]["q"] is not None and runs[0]["plddt"] is None
    assert s["low_density_residues"] == 6 and s["low_density_stretches"] == 1 and not s["misplaced_chains"]
    assert any("low-density stretch" in w for w in s["warnings"])
    assert len(mg.residues(mv.read_model(j.find("fitted.cif")))["start"]) == 58            # nothing removed
    rows = list(csv.DictReader(open(j.find("residues.csv"), encoding="utf-8")))
    assert sorted(int(r["num"]) for r in rows if r["low_density"] == "1") == list(range(9, 15))
    assert not j.find("trimmed_residues.csv") and not j.find("fitted_untrimmed.cif")


def test_a_chain_out_of_its_density_is_flagged(bpti):
    from celeris.modelzone import cat_models
    a = bpti["m"]
    b = mv.subset(a, np.arange(len(a)))
    b.xyz = a.xyz + np.array([32.0, 0.0, 0.0])                  # a copy beside it, where the map has nothing
    b.chain = np.full(len(b), "B", dtype=a.chain.dtype)
    two = cat_models([a, b])
    n, o = _box(two)
    v = _map(a, n, o)                                            # the map holds chain A only
    plddt = {f"B:{k}": 90.0 for k in range(1, 59)}
    r = mv.report(v, two, APIX, o, res_a=RES, geometry=True, log=SILENT, plddt=plddt)
    ld = r["low_density"]
    assert r["summary"]["misplaced_chains"] == ["B"]
    flag = {c["chain"]: c["flagged"] for c in ld["chains"]}
    assert flag == {str(a.chain[0]): False, "B": True}
    assert any(st["chain"] == "B" and st["plddt"] == 90.0 for st in ld["stretches"])
    assert any("misplaced" in w for w in mv.warnings_for(r["summary"]))
    ch = {c["chain"]: c for c in r["chains"]}
    assert ch["B"]["misplaced"] and ch["B"]["low_density_share"] > 0.9


def test_old_jobs_with_the_trim_setting_load():
    from types import SimpleNamespace
    from celeris import modelrefine as mr
    from celeris import seqmodel as sm
    from celeris.jobspec import settings_of
    old = SimpleNamespace(params=dict(settings_version=5, trim_unsupported=True, rotamers=False))
    s = settings_of(old, mr.RefineModelSettings)
    assert s.rotamers is False and not hasattr(s, "trim_unsupported")
    assert "trim_unsupported" not in {f.name for f in __import__("dataclasses").fields(sm.ModelFromSequenceSettings)}
