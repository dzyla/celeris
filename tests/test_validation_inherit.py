# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A map job that only post-processes a refinement's half maps (DensityModify, Sharpen, VolumeTools keeping the halves)
carries the half-set record of the job those half maps came from (validation.inherited), resolved at the job's end:
status never upgraded, the source named; nothing to carry (imported half maps, POCS-filled halves, density-modified
halves) stays "not assessed" as before. CPU.

    CELERIS_DEVICE=cpu pytest -q tests/test_validation_inherit.py
"""
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import jobs
from celeris import validation as vl
from celeris.project import Project

QUIET = dict(log=lambda *a, **k: None)
N, APIX = 32, 2.0


def _halves(seed=0):
    g = torch.Generator().manual_seed(seed)
    z, y, x = torch.meshgrid(*(torch.arange(N, dtype=torch.float32) - N / 2,) * 3, indexing="ij")
    v = torch.exp(-((x - 3) ** 2 + y ** 2 + (z + 2) ** 2) / 18.0) + 0.7 * torch.exp(-((x + 4) ** 2 + (y - 3) ** 2 + z ** 2) / 10.0)
    h = [v + 0.05 * torch.randn(v.shape, generator=g) for _ in range(2)]
    r = torch.sqrt(x ** 2 + y ** 2 + z ** 2)
    return v, h, torch.clamp((13.0 - r) / 3.0, 0, 1)


def _be(box_a, res_a):
    k = int(round(box_a / res_a))
    return dict(reported_shell=k, crossing_shell=k, censored=None, bound_shell=None)


def _refine(p, status, label="r"):
    """A finished Refine3D with half maps and a record of `status` (verified / compromised), or none (None: a job from
    before the record)."""
    v, (h1, h2), m = _halves()
    j = p.new_job("Refine3D", dict(sym="C1"), [], label)
    for nm, x in (("map.mrc", v), ("map_nomask.mrc", v), ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2),
                  ("mask.mrc", m)):
        ab._save_mrc(j.out(nm), x, APIX)
    summ = dict(resolution_a=6.0, resolution_solvent_mask_a=6.0, band_edge=_be(N * APIX, 6.0))
    if status == "verified":
        vl.attach(p, j, summ, resolution_a=6.0, box_a=N * APIX, fresh=True, shared=[(30.0, "start")], **QUIET)
    elif status == "compromised":
        vl.attach(p, j, summ, resolution_a=6.0, box_a=N * APIX, fresh=True, lock=dict(final_joined=True), **QUIET)
    p.set_status(j, "finished", summ)
    assert status is None or summ["validation"]["status"] == status
    return p.job(j.id)


def _import(p, tmp_path):
    """An ImportMap job with half maps (the real run): no half-set record, not assessed."""
    from celeris.importmap import ImportMapSettings, import_map_job, run_import_map
    v, (h1, h2), _ = _halves()
    paths = {}
    for nm, x in (("m", v), ("h1", h1), ("h2", h2)):
        paths[nm] = str(tmp_path / f"{nm}.mrc")
        ab._save_mrc(paths[nm], x, APIX)
    j = import_map_job(p, ImportMapSettings(path=paths["m"], half1=paths["h1"], half2=paths["h2"]), "imp")
    run_import_map(p, j, **QUIET)
    return p.job(j.id)


def _denmod(p, src):
    j = jobs.new_job(p, "DensityModify", {"maps": src.id}, {"mask": "input"} if src.find("mask.mrc") else {})
    jobs.registry()["DensityModify"].run(p, j, **QUIET)
    return p.job(j.id), p.summary_of(j)


@pytest.fixture()
def prj(tmp_path):
    return Project(str(tmp_path / "prj"))


def test_density_modify_carries_a_verified_record(prj):
    rj = _refine(prj, "verified")
    dj, s = _denmod(prj, rj)
    v = s["validation"]
    assert v["status"] == "verified" and v["carried_from"] == rj.name and v["carried_label"] == f"{rj.id:03d} 3D refinement"
    assert v["step"] == vl.DENMOD_STEP and v["steps"][-1] == dict(job=dj.name, text=vl.DENMOD_STEP)
    assert v["summary"] == prj.summary_of(rj)["validation"]["summary"] and v["checks"]
    assert "validation_scope" not in s
    assert vl.headline(v) == f"Half sets kept apart, not a test of the map (record of {rj.id:03d} 3D refinement)"
    assert vl.report_line(s).startswith(vl.headline(v) + ": References shared only to") and vl.DENMOD_STEP in vl.report_line(s)
    assert prj.summary_of(rj)["validation"].get("carried_from") is None        # the source's record is not touched


def test_density_modify_of_a_compromised_refinement_stays_compromised(prj):
    rj = _refine(prj, "compromised")
    _, s = _denmod(prj, rj)
    v = s["validation"]
    assert v["status"] == "compromised" and v["carried_from"] == rj.name
    assert "halves_identical" in {r["code"] for r in v["reasons"]}
    assert s["warnings"][0].startswith(f"Record of {rj.id:03d} 3D refinement: The run ended while the halves")


def test_density_modify_on_imported_halves_is_not_assessed(prj, tmp_path):
    ij = _import(prj, tmp_path)
    _, s = _denmod(prj, ij)
    assert "validation" not in s
    sc = s["validation_scope"]
    assert sc["assessed"] is False and sc["status"] == "not_assessed" and sc["source"]["job"] == ij.name
    assert sc["summary"].startswith("Density modification does not assess half-set independence")
    old = _refine(prj, None, "old")                     # a refinement from before the record: the same
    _, s = _denmod(prj, old)
    assert "validation" not in s and s["validation_scope"]["assessed"] is False


def test_unknown_stays_unknown_and_a_class_carries_its_own_record(prj):
    """Never upgraded: an unknown source stays unknown. A per-class record (HeteroRefine) carries the chosen class's."""
    rj = _refine(prj, None, "u")
    summ = prj.summary_of(rj)
    vl.attach(prj, rj, summ, resolution_a=6.0, box_a=N * APIX, fresh=True, shared=[(5.0, "start")], **QUIET)
    prj.write_summary(rj, summ)
    out = {}
    vl.inherited(out, prj, rj, "x", why="y", **QUIET)
    assert summ["validation"]["status"] == "unknown" and out["validation"]["status"] == "unknown"
    het = prj.new_job("HeteroRefine", dict(sym="C1"), [], "h")
    table = [dict(cls=1, particles=500, resolution_solvent_mask_a=6.0, band_edge=_be(N * APIX, 6.0)),
             dict(cls=2, particles=300, resolution_solvent_mask_a=40.0)]
    hs = dict(class_table=table)
    vl.attach_classes(prj, het, hs, table, box_a=N * APIX, fresh=True, shared=[(30.0, "start")], **QUIET)
    prj.set_status(het, "finished", hs)
    assert hs["validation"]["status"] == "unknown"
    one, two = {}, {}
    vl.inherited(one, prj, het, "x", why="y", cls=1, **QUIET)
    vl.inherited(two, prj, f"{het.id}:2", "x", why="y", **QUIET)
    assert one["validation"]["status"] == "verified" and one["validation"]["carried_class"] == 1
    assert two["validation"]["status"] == "unknown" and "class 2" in vl.headline(two["validation"])


def _sharpen(p, rj, monkeypatch, pocs):
    """run_sharpen with the sharpening itself replaced (the record is decided after it): pocs = a POCS run."""
    from celeris import sharpen
    monkeypatch.setattr(sharpen, "sharpen_maps", lambda *a, **k: dict(resolution_a=6.0, warnings=[],
                                                                       **({"pocs": {"iters": 5}} if pocs else {})))
    j = p.new_job("Sharpen", dict(refine=rj.id, cls=0), [rj], "s")
    ab._save_mrc(j.out("sharpened.mrc"), _halves()[0], APIX)
    sharpen.run_sharpen(p, j, **QUIET)
    return p.job(j.id), p.summary_of(j)


def test_sharpen_carries_the_record_and_pocs_does_not(prj, monkeypatch):
    rj = _refine(prj, "verified")
    sj, s = _sharpen(prj, rj, monkeypatch, pocs=False)
    assert s["validation"]["status"] == "verified" and s["validation"]["step"] == vl.SHARPEN_STEP
    assert s["validation"]["carried_from"] == rj.name and "validation_scope" not in s
    # a DensityModify of the Sharpen job works on the refinement's half maps: the refinement's record, not "via" Sharpen
    _, d = _denmod(prj, sj)
    assert d["validation"]["carried_from"] == rj.name and d["validation"]["status"] == "verified"
    assert [x["text"] for x in d["validation"]["steps"]] == [vl.DENMOD_STEP]
    _, s = _sharpen(prj, rj, monkeypatch, pocs=True)
    from celeris.rebalance import POCS_WARNING
    assert "validation" not in s and s["validation_scope"]["assessed"] is False
    assert s["validation_scope"]["summary"] == POCS_WARNING


def _voltools(p, inputs, settings):
    from celeris import voltools as vt
    j = jobs.new_job(p, "VolumeTools", inputs, settings)
    vt.run_volume_tools(p, j, **QUIET)
    return p.job(j.id), p.summary_of(j)


def test_density_modified_halves_are_not_carried_further(prj):
    """A DensityModify's half maps are modified (not independent reconstructions): a map operation on them carries no
    record, though the DensityModify job itself carries its refinement's."""
    rj = _refine(prj, "verified")
    dj, d = _denmod(prj, rj)
    assert d["validation"]["status"] == "verified"
    _, s = _voltools(prj, {"map": dj.id}, dict(operation="flip_hand"))
    assert "validation" not in s and "not independent reconstructions" in s["validation_scope"]["summary"]


def test_volume_tools_carries_through_operations_that_keep_the_halves(prj):
    rj = _refine(prj, "verified")
    fj, s = _voltools(prj, {"map": rj.id}, dict(operation="flip_hand"))
    assert s["validation"]["status"] == "verified" and s["validation"]["carried_from"] == rj.name
    _, s2 = _voltools(prj, {"map": fj.id}, dict(operation="filter", filter_res_a=10.0))       # a chain of them
    v = s2["validation"]
    assert v["carried_from"] == rj.name and v["via"] == fj.name and len(v["steps"]) == 2
    _, s3 = _voltools(prj, {"map": rj.id, "reference": rj.id}, dict(operation="arithmetic", arith="subtract"))
    assert "validation" not in s3 and s3["validation_scope"]["assessed"] is False
    _, s4 = _voltools(prj, {"map": rj.id}, dict(operation="invert", halves=False))           # no halves written
    assert "validation" not in s4 and s4["validation_scope"]["assessed"] is False


def test_dashboard_and_report_name_the_source(prj):
    from test_validation import _note_js
    rj = _refine(prj, "verified")
    dj, s = _denmod(prj, rj)
    note, = _note_js([s], ["DensityModify"])
    assert f"Half sets kept apart, not a test of the map (record of {rj.id:03d} 3D refinement)." in note
    assert "This job: Density modification works on these half maps" in note and f"The record of {rj.name}" in note
    assert "not assessed" not in note
    from celeris.report import _validation
    r = _validation(s)
    assert r["headline"] == f"Half sets kept apart, not a test of the map (record of {rj.id:03d} 3D refinement)"
    assert r["carried_from"] == rj.name and vl.DENMOD_STEP in r["summary"]


def test_a_class_without_its_own_record_carries_none(prj):
    """A multi-class job's class carries only its own record - never the job's (least favourable / one for
    all models) or a sibling's: an empty HeteroRefine class, a multi-model InitialModel with a job-wide record."""
    het = prj.new_job("HeteroRefine", dict(sym="C1"), [], "h")
    table = [dict(cls=1, particles=500, resolution_solvent_mask_a=6.0, band_edge=_be(N * APIX, 6.0)),
             dict(cls=2, particles=0, resolution_solvent_mask_a=None)]
    hs = dict(class_table=table)
    vl.attach_classes(prj, het, hs, table, box_a=N * APIX, fresh=True, shared=[(30.0, "start")], **QUIET)
    prj.set_status(het, "finished", hs)
    assert hs["validation"]["status"] == "verified" and "validation" not in table[1]
    out = {}
    vl.inherited(out, prj, f"{het.id}:2", "x", why="y.", **QUIET)
    sc = out["validation_scope"]
    assert "validation" not in out and sc["assessed"] is False
    assert "Class 2 of" in sc["summary"] and "no half-set record of its own" in sc["summary"]
    im = prj.new_job("InitialModel", dict(sym="C1", n_models=2), [], "im")
    ims = dict(resolution_a=6.0, band_edge=_be(N * APIX, 6.0),
               class_table=[dict(cls=1, particles=500, resolution_a=6.0, band_edge=_be(N * APIX, 6.0)), dict(cls=2, particles=400, resolution_a=40.0)])
    vl.attach(prj, im, ims, resolution_a=6.0, box_a=N * APIX, fresh=True, shared=[(20.0, "start")], **QUIET)
    prj.set_status(im, "finished", ims)
    assert ims["validation"]["status"] == "verified"            # the job's record, about model 1's crossing
    out = {}
    vl.inherited(out, prj, im, "x", why="y.", cls=2, **QUIET)
    assert "validation" not in out and "no half-set record of its own" in out["validation_scope"]["summary"]


def test_a_failure_while_carrying_falls_back_to_not_assessed(prj):
    """Anything failing after the source is found (a malformed stored record, a lookup error), a chain
    with a missing job or a cycle: not assessed, logged, never a half-written record or a failed job."""
    rj = _refine(prj, "verified")
    s = prj.summary_of(rj)
    s["validation"]["checks"] = [None]
    prj.write_summary(rj, s)
    out, logs = {}, []
    vl.inherited(out, prj, rj, "x", why="y.", log=logs.append)
    assert "validation" not in out and out["validation_scope"]["assessed"] is False
    assert any("no record carried" in x for x in logs)
    gone = prj.new_job("Sharpen", dict(refine=999, cls=0), [], "gone")
    out = {}
    vl.inherited(out, prj, gone, "x", why="y.", **QUIET)
    assert "validation" not in out and out["validation_scope"]["assessed"] is False
    a = prj.new_job("Sharpen", dict(cls=0), [], "a")
    b = prj.new_job("Sharpen", dict(refine=a.id, cls=0), [], "b")
    prj.update_params(a, refine=b.id)
    out = {}
    vl.inherited(out, prj, a, "x", why="y.", **QUIET)
    assert "validation" not in out and out["validation_scope"]["assessed"] is False


def test_every_steps_caveat_is_shown(prj):
    """Refinement -> symmetrize -> filter: the symmetrize caveat stays in the report, methods.md and the
    dashboard note, not only the last step."""
    from test_validation import _note_js
    from celeris.report import _validation
    rj = _refine(prj, "verified")
    sj, _ = _voltools(prj, {"map": rj.id}, dict(operation="symmetrize", sym="C2"))
    fj, s = _voltools(prj, {"map": sj.id}, dict(operation="filter", filter_res_a=10.0))
    caveat = "not the crossing the record tested"
    assert s["validation"]["carried_from"] == rj.name and caveat not in s["validation"]["step"]
    assert caveat in vl.report_line(s) and caveat in _validation(s)["summary"]
    assert f"{sj.name}: Each half symmetrised" in vl.steps_text(s["validation"])
    note, = _note_js([s], ["VolumeTools"])
    assert caveat in note and "This job: Both halves filtered" in note


def test_density_modify_of_a_pocs_sharpen_carries_the_refinements_record(prj, monkeypatch):
    """A POCS Sharpen is itself not assessed (its filled halves share constraints), but its half maps for other jobs
    are the refinement's raw ones (half*_pocs.mrc are not read as half maps): a DensityModify of it carries the
    refinement's record."""
    rj = _refine(prj, "verified")
    sj, s = _sharpen(prj, rj, monkeypatch, pocs=True)
    assert "validation" not in s
    _, d = _denmod(prj, sj)
    assert d["validation"]["status"] == "verified" and d["validation"]["carried_from"] == rj.name
