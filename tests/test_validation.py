# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The half-set record (celeris/validation.py) of every 3D job: what an FSC can claim from its history. CPU, about a minute.

    CELERIS_DEVICE=cpu pytest -q tests/test_validation.py
"""
import inspect
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from celeris import abinitio as ab
from celeris import helical as hx
from celeris import validation as vl
from celeris.class3d import Class3DSettings, class3d_job, run_class3d
from celeris.importparticles import ImportParticlesSettings, import_job, run_import
from celeris.jobs import _posed_particles, half_maps_start, particle_source
from celeris.project import Project
from celeris.reconstruct import ReconstructSettings, reconstruct_job, run_reconstruct
from celeris.report import project_report
from celeris.star import read_star, write_star
from celeris.symexpand import SymExpandSettings, run_symexpand, symexpand_job
import test_wpe_interop
from test_wpe_interop import N_MIC as N_MIC_WPE, PER, _relion_set

QUIET = dict(log=lambda *a, **k: None)


def _imported(tmp_path, name, edit=None):
    star, _ = _relion_set(str(tmp_path / (name + "_r")), poses=True, groups=1, phase=False)
    if edit is not None:
        b = read_star(star)
        edit(b)
        write_star(star, b)
    prj = Project(str(tmp_path / name))
    j = import_job(prj, ImportParticlesSettings(path=star, particle_a=50, sym="C1"))
    run_import(prj, j, **QUIET)
    j = prj.job(j.id)
    return prj, j, prj.job(j.params["particles"])


def _reconstruct(prj, ex, poses, **kw):
    s = ReconstructSettings(sharpen=False, local_res=False, diameter_a=40, scratch="off", **kw)
    return run_reconstruct(prj, reconstruct_job(prj, ex, poses, None, s), **QUIET)


def _class3d(prj, ex, poses):
    s = Class3DSettings(n_classes=2, n_iter=1, res_a=12.0, sharpen=False, local_res=False, diameter_a=40, scratch="off")
    return run_class3d(prj, class3d_job(prj, ex, poses, None, s), **QUIET)


def _codes(rec):
    return {r["code"] for r in rec["reasons"]}


def _one_half(b):
    b["particles"]["rlnRandomSubset"] = 1


def _no_half(b):
    b["particles"] = b["particles"].drop(columns=["rlnRandomSubset"])


def _tubes(b):
    """Two filaments per micrograph, alternating half sets: the file's split cuts every filament."""
    p = b["particles"]
    p["rlnHelicalTubeID"] = (np.arange(len(p)) % PER < PER // 2).astype(int) + 1
    p["rlnHelicalTrackLengthAngst"] = 28.0 * (np.arange(len(p)) % PER)
    p["rlnAnglePsiPrior"] = 0.0
    p["rlnRandomSubset"] = 1 + np.arange(len(p)) % 2


def _posed(prj, ex, q, **kw):
    job = prj.new_job("Reconstruct", dict(particles=ex.id, poses=q.id), [ex, q], "probe")
    return _posed_particles(prj, job, ex, q, (), lambda *a, **k: None, **kw)


def test_one_half_import_stays_unverified_after_resplit(tmp_path):
    prj, imp, ex = _imported(tmp_path, "onehalf", _one_half)
    summ = _reconstruct(prj, ex, imp)
    rec = summ["validation"]
    assert rec["status"] == "unknown" and rec["split"] == "one_half" and "one_half_resplit" in _codes(rec)
    # the next job sees two healthy-looking half sets; the record still says where they came from
    q = prj.job(_last_reconstruct(prj))
    child = _reconstruct(prj, ex, q)["validation"]
    assert child["split"] == "kept" and child["status"] == "unknown"
    assert "one_half_resplit" in _codes(child) and child["lineage"] == rec["lineage"]


def _last_reconstruct(prj):
    df = prj.jobs()
    return int(df[df["type"] == "Reconstruct"]["id"].max())


def test_import_without_half_history_is_unknown_not_compromised(tmp_path):
    prj, imp, ex = _imported(tmp_path, "nohalf", _no_half)
    rec = _reconstruct(prj, ex, imp)["validation"]
    assert rec["status"] == "unknown" and "import_no_halves" in _codes(rec)


def test_import_with_half_sets_cannot_be_verified_here(tmp_path):
    prj, imp, ex = _imported(tmp_path, "both")
    rec = _reconstruct(prj, ex, imp)["validation"]
    assert rec["status"] == "unknown" and rec["split"] == "kept" and "import_halves" in _codes(rec)


def _last_class3d(prj):
    df = prj.jobs()
    return prj.job(int(df[df["type"] == "Class3D"]["id"].max()))


def test_expanded_copies_keep_their_parents_split(tmp_path):
    prj, imp, ex = _imported(tmp_path, "expand")
    _class3d(prj, ex, imp)
    q = _last_class3d(prj)
    pa = prj.table(q, "particles").read()
    half_of = dict(zip(pa["uid"].tolist(), pa["half"].tolist()))
    sx = symexpand_job(prj, q, ex, SymExpandSettings(sym="C4"))
    run_symexpand(prj, sx, **QUIET)
    src, poses, _, half, *_, img = _posed(prj, ex, sx, expand=True)
    assert len(img) == 4 * src.N
    assert [half_of[u] for u in poses["uid"].tolist()] == half.tolist()
    assert vl.split_leaks(src, img, half) == dict(particles=0)
    # a record through the SymExpand job looks at the refinement behind it
    kind, rec, name, _ = vl.parent_of(prj, sx)
    assert kind == "record" and name == q.name and rec["scope"] == "selection_dependent"


def test_copies_of_a_one_half_set_stay_together(tmp_path):
    """Refine3D / LocalRefine split their rows when given no halves: the same image would be in both half maps."""
    prj, imp, ex = _imported(tmp_path, "expand1")
    _class3d(prj, ex, imp)
    sx = symexpand_job(prj, _last_class3d(prj), ex, SymExpandSettings(sym="C4"))
    run_symexpand(prj, sx, **QUIET)
    t = prj.table(sx, "particles")
    d = t.read()
    d["half"] = np.zeros_like(d["half"])                    # one class's copies, all in one half set
    t.write(d, np.zeros(len(d["half"]), np.int64))
    src, _, _, half, *_, img = _posed(prj, ex, sx, expand=True)
    assert _posed_particles.half_history["rule"] == "one_half" and half is not None and len(np.unique(half)) == 2
    assert vl.split_leaks(src, img, half)["particles"] == 0
    assert src.filament_resplit                 # halves made again: no half set starts from the class's half maps


def test_filament_never_straddles(tmp_path):
    """Filament split by the file: redone. All in one half set: the resplit is by filament too (it was at random)."""
    prj, imp, ex = _imported(tmp_path, "fil", _tubes)
    src, _, _, half, *_ = _posed(prj, ex, imp)
    assert vl.split_leaks(src, np.arange(src.N), half)["filaments"] == 0
    assert _posed_particles.half_history["rule"] == "filament_redone" and src.filament_resplit

    def one(b):
        _tubes(b)
        _one_half(b)
    prj, imp, ex = _imported(tmp_path, "fil1", one)
    src, _, _, half, *_ = _posed(prj, ex, imp)
    assert half is not None and vl.split_leaks(src, np.arange(src.N), half)["filaments"] == 0
    assert len(np.unique(half)) == 2 and _posed_particles.half_history["rule"] == "one_half"
    assert src.filament_resplit                             # so nothing starts from the old half maps


def _collinear(b):
    """Per micrograph one filament traced as two tubes on one line, with a gap of two 28 A steps (shorter than the
    96 A box): tube 1 in half 1, tube 2 in half 2 - every tube in one half, but the pieces' boxes overlap."""
    p = b["particles"]
    k = np.arange(len(p)) % PER
    tube = 1 + (k >= PER // 2).astype(int)
    p["rlnCoordinateX"] = 100.0 + 28.0 * (k + 2 * (tube == 2))
    p["rlnCoordinateY"] = 100.0
    p["rlnHelicalTubeID"] = tube
    p["rlnHelicalTrackLengthAngst"] = 28.0 * (k % (PER // 2))
    p["rlnAnglePsiPrior"] = 0.0
    p["rlnOriginXAngst"] = p["rlnOriginYAngst"] = 0.0
    p["rlnRandomSubset"] = tube


def test_inherited_halves_never_separate_collinear_pieces(tmp_path):
    """Halves of the poses' job that keep each tube in one half but the two collinear pieces of one filament in
    opposite halves (a HeteroRefine made before the collinear rule, an import): made again by filament, so the job
    that inherits them has no group in both halves - the record's check (filament_checks: collinear) reads 0."""
    prj, imp, ex = _imported(tmp_path, "colin", _collinear)
    src, _, _, half, *_ = _posed(prj, ex, imp)
    img = np.arange(src.N)
    given = src.parts["rlnHelicalTubeID"].to_numpy(np.int64) - 1         # the file's split, by tube
    assert vl.split_leaks(src, img, given)["filaments"] == 0
    assert vl.filament_checks(src, img, given)["collinear"] == N_MIC_WPE
    assert _posed_particles.half_history["rule"] == "filament_redone" and src.filament_resplit
    assert vl.filament_checks(src, img, half)["collinear"] == 0 and vl.split_leaks(src, img, half)["filaments"] == 0
    assert len(np.unique(half)) == 2


def test_symexpand_of_resplit_halves_starts_from_no_half_maps(tmp_path):
    """A SymExpand whose halves were made again by filament holds halves that are not those of the map it names: a
    job at its poses starts from no half maps (resplit) and its record says the split was made again."""
    prj, imp, ex = _imported(tmp_path, "colsx", _collinear)
    _reconstruct(prj, ex, imp)
    q = prj.job(_last_reconstruct(prj))
    t = prj.table(q, "particles")
    d = t.read()
    parts = particle_source(prj, ex).parts
    tube = dict(zip(parts["celUid"].tolist(), parts["rlnHelicalTubeID"].tolist()))
    d["half"] = np.array([tube[u] - 1 for u in d["uid"].tolist()], np.uint8)   # a refinement made before the rule:
    mv = d.pop("movie")                                                          # tubes by half, pieces apart
    t.write(d, mv)
    sx = symexpand_job(prj, q, ex, SymExpandSettings(sym="C2"))
    run_symexpand(prj, sx, **QUIET)
    summ = prj.summary_of(sx)
    assert summ["halves_match_map"] is False and summ["split_rule"] == "filament_redone"
    from celeris.subtract import revert_split_refusal
    assert revert_split_refusal(prj, [prj.job(sx.id)]) and revert_split_refusal(prj, [q]) is None
    src, _, _, half, *_, img = _posed(prj, ex, prj.job(sx.id), expand=True)
    assert _posed_particles.half_history["rule"] == "filament_redone" and src.filament_resplit
    assert vl.filament_checks(src, img, half)["collinear"] == 0


def test_halves_made_again_at_existing_poses_start_from_a_coarse_common_map(tmp_path, monkeypatch):
    """A Refine3D at poses whose halves cut collinear pieces (filament_redone): both new halves start from one map at
    RESPLIT_START_A (18 A) - not at res_start_a or the reference's resolution - and the record says that the resolution
    after this re-split is measured from that coarse common start."""
    from celeris import jobs
    from celeris import refinecore as rc
    prj, imp, ex = _imported(tmp_path, "colref", _collinear)
    _reconstruct(prj, ex, imp)
    q = prj.job(_last_reconstruct(prj))
    t = prj.table(q, "particles")
    d = t.read()
    parts = particle_source(prj, ex).parts
    tube = dict(zip(parts["celUid"].tolist(), parts["rlnHelicalTubeID"].tolist()))
    d["half"] = np.array([tube[u] - 1 for u in d["uid"].tolist()], np.uint8)   # tubes by half, pieces apart
    mv = d.pop("movie")
    t.write(d, mv)
    logs, lowpassed = [], []
    from celeris import voltools
    filter_map = voltools.filter_map

    def spy(vol, apix, res_a=0.0, *a, **k):     # (the start map itself low-passed there, not only the first band)
        lowpassed.append(res_a)
        return filter_map(vol, apix, res_a, *a, **k)
    monkeypatch.setattr(voltools, "filter_map", spy)
    r = jobs.refine3d_job(prj, ex, q, q, jobs.Refine3DSettings(sym="C1", n_iter=2, diameter_a=40, res_start_a=8.0,
                                                               scratch="off"), label="resplit")
    summ = jobs.run_refine3d(prj, r, log=lambda *a, **k: logs.append(" ".join(map(str, a))))
    assert rc.RESPLIT_START_A == 18.0 and summ["res_start_a"] == 18.0 and 18.0 in lowpassed, lowpassed
    assert any("made again" in m and "18 A" in m for m in logs), logs
    rec = summ["validation"]
    assert rec["split"] == "filament_redone" and rec["start"]["common_start_a"] == 18.0, rec
    text = next(x["text"] for x in rec["reasons"] if x["code"] == "filament_redone")
    assert "low-passed to 18 Å" in text and "coarse common start" in text
    assert rc.resplit_start_res(25.0) == 25.0 and rc.resplit_start_res(8.0) == 18.0


def test_halves_made_again_upstream_are_known_through_a_subtract():
    # a SymExpand that split its copies anew, and a Subtract of it (its rows' halves pass on): not the map's halves;
    # a revert, or halves kept, are
    from celeris.validation import remade_halves
    assert remade_halves(dict(halves_match_map=False, split_rule="copies_resplit"), "SymExpand") == "copies_resplit"
    assert remade_halves(dict(halves_match_map=False, split_rule="copies_resplit"), "Subtract") == "copies_resplit"
    assert remade_halves(dict(halves_match_map=False), "Subtract") == "filament_redone"
    assert remade_halves(dict(halves_match_map=False), "Subtract", revert=True) is None
    assert remade_halves(dict(halves_match_map=True), "SymExpand") is None
    assert remade_halves(dict(), "Subtract") is None and remade_halves(dict(halves_match_map=False), "Refine3D") is None


def test_a_random_split_of_filament_segments_keeps_groups_together(tmp_path):
    """Reconstruct halves "random" on filament segments: whole groups (a tube, touching and collinear pieces) at
    random - never a filament cut in two."""
    prj, imp, ex = _imported(tmp_path, "colrnd", _collinear)
    rec = _reconstruct(prj, ex, imp, halves="random", seed=3)["validation"]
    assert rec["split"] == "random_requested", rec
    assert not _codes(rec) & {"filament_in_both_halves", "collinear_pieces_in_both_halves"}, rec
    assert {"one_half_per_filament", "one_half_per_collinear_group"} <= {c["code"] for c in rec["checks"]}, rec


def _one_line(b):
    """Every segment on one micrograph, one line: two tubes with a gap shorter than the box - one group."""
    p = b["particles"]
    n = len(p)
    k = np.arange(n)
    tube = 1 + (k >= n // 2).astype(int)
    p["rlnMicrographName"] = "MotionCorr/mic0.mrc"
    p["rlnCoordinateX"] = 100.0 + 28.0 * (k + 2 * (tube == 2))
    p["rlnCoordinateY"] = 100.0
    p["rlnHelicalTubeID"] = tube
    p["rlnHelicalTrackLengthAngst"] = 28.0 * np.where(tube == 1, k, k - n // 2)
    p["rlnAnglePsiPrior"] = 0.0
    p["rlnOriginXAngst"] = p["rlnOriginYAngst"] = 0.0
    p["rlnRandomSubset"] = tube


def test_one_group_of_filaments_cannot_be_split(tmp_path):
    """Segments that are all one group (touching or collinear tubes) cannot be split by filament: a Reconstruct is
    refused, not run with one empty half set."""
    prj, imp, ex = _imported(tmp_path, "oneline", _one_line)
    src, _, _, half, *_ = _posed(prj, ex, imp)            # (refinecore and search_new judge the final rows)
    assert _posed_particles.half_history["rule"] == "one_half" and src.filament_resplit and len(np.unique(half)) == 1
    with pytest.raises(ValueError, match="cannot be split by filament"):
        _reconstruct(prj, ex, imp)


def _dup_trace(b):
    """Per micrograph: filament 1 (half 1) and filament 2 (half 2), 28 A steps, 116 A apart; filament 3 a duplicate
    trace whose segments lie 2 A from segments of both, its psi prior across theirs (so the segments of it that stay
    after the duplicates go are not collinear pieces of either filament)."""
    p = b["particles"]
    k = np.arange(len(p)) % PER
    tube, j = 1 + k // 4, k % 4
    p["rlnCoordinateX"] = np.where(tube == 1, 100.0 + 28 * j, np.where(tube == 2, 300.0 + 28 * j,
                                                                      np.array([186.0, 158, 302, 330])[j]))
    p["rlnCoordinateY"] = np.where(tube == 3, 100.0 + j % 2, 100.0)
    p["rlnHelicalTubeID"] = tube
    p["rlnHelicalTrackLengthAngst"] = 28.0 * j
    p["rlnAnglePsiPrior"] = np.where(tube == 3, 90.0, 0.0)
    p["rlnOriginXAngst"] = p["rlnOriginYAngst"] = 0.0
    p["rlnRandomSubset"] = np.where(tube == 2, 2, 1)


def test_filament_halves_after_the_duplicates(tmp_path):
    """The one rule before any half split: a duplicate trace's segments go first, so the trace joins no filaments
    into one half-set group and the given halves (each filament in one) stay."""
    prj, imp, ex = _imported(tmp_path, "duptrace", _dup_trace)
    src, _, _, half, n_dup, _ = _posed(prj, ex, imp)
    assert n_dup == 4 * N_MIC_WPE and len(half) == src.N == (PER - 4) * N_MIC_WPE
    assert _posed_particles.half_history["rule"] == "kept" and not src.filament_resplit
    assert vl.split_leaks(src, np.arange(src.N), half)["filaments"] == 0


def test_a_split_that_cuts_filaments_is_compromised():
    src = SimpleNamespace(parts=pd.DataFrame(dict(celUid=np.arange(8), celMovie=0, rlnHelicalTubeID=[1, 1, 1, 1, 2, 2, 2, 2])))
    leaks = vl.split_leaks(src, np.arange(8), np.arange(8) % 2)
    assert leaks == dict(particles=0, filaments=2)
    rec = vl.decide(dict(job="009_x", fresh=True, leaks=leaks))
    assert rec["status"] == "compromised" and "filament_in_both_halves" in _codes(rec)


def test_class3d_is_labelled_selection_dependent(tmp_path):
    prj, imp, ex = _imported(tmp_path, "c3")
    summ = _class3d(prj, ex, imp)
    rec = summ["validation"]
    assert rec["status"] == "unknown" and rec["scope"] == "selection_dependent" and "selection_dependent" in _codes(rec)
    assert "refine the selected class independently" in rec["summary"] or \
        any("refine the selected class independently" in r["text"] for r in rec["reasons"])
    assert rec["start"]["kind"] in ("imported_map", "unknown", "none", "same_particles", "other_particles")


def _be(box_a, res_a):
    """A band-edge check that agrees with the crossing res_a (needed for verified past a shared band, VERSION 3)."""
    k = int(round(box_a / res_a))
    return dict(reported_shell=k, crossing_shell=k, censored=None, bound_shell=None)


def _parent(status="verified", reasons=(), shared=None, job="010_parent"):
    return vl.decide(dict(job=job, resolution_a=3.0, box_a=300.0, fresh=True, shared=[(shared, "start")] if shared else [],
                          extra=list(reasons), band_edge=_be(300.0, 3.0))) if status == "verified" else dict(
        version=1, status=status, summary="s", reasons=list(reasons), shared_reference_a=shared, lineage=job)


def test_clean_lineage_is_verified_and_fsc_inside_the_shared_band_is_not():
    p = _parent(shared=8.0)
    assert p["status"] == "verified" and p["shared_reference_a"] == 8.0 and "does not test whether the map is right" in p["summary"] and "gold-standard" not in p["summary"]
    low = vl.decide(dict(job="011", resolution_a=9.0, box_a=300.0, fresh=True, shared=[(8.0, "start")]))
    assert low["status"] == "unknown" and "fsc_in_shared_band" in _codes(low)


@pytest.mark.parametrize("resolution", [float("nan"), float("inf"), -float("inf"), 0., -1.])
def test_invalid_resolution_cannot_be_verified(resolution):
    rec = vl.decide(dict(job="probe", resolution_a=resolution, fresh=True, shared=[(8., "start")]))
    assert rec["status"] == "unknown" and "invalid_fsc_resolution" in _codes(rec)


def test_status_inherited_with_half_maps_and_a_clean_restart_starts_anew():
    sel = vl._reason("selection_dependent", "unknown", "picked by a pooled reference", halves_only=True)
    bad = vl._reason("one_half_resplit", "unknown", "one half")
    p = _parent("unknown", [sel, bad])
    frozen = dict(p)
    base = dict(job="020_c", resolution_a=3.0, box_a=300.0, parent_kind="record", parent=p, parent_job="010_p", split="kept")
    both = vl.decide(dict(base, own_half_start=True))
    assert _codes(both) == {"selection_dependent", "one_half_resplit"} and both["lineage"] == "010_parent"
    other_ref = vl.decide(dict(base))                       # refined from another map: the selection does not pass on
    assert _codes(other_ref) == {"one_half_resplit"}
    clean = vl.decide(dict(base, fresh=True))               # poses found again: a new lineage
    assert clean["status"] == "verified" and clean["lineage"] == "020_c" and clean["parent"]["inherited"] is False
    assert p == frozen                                      # the old run's record is not touched


def test_a_low_resolution_parent_does_not_hold_its_refinement_back():
    """An ab initio whose own crossing is inside its shared band: the band passes on, tested on the child's crossing."""
    p = vl.decide(dict(job="001_ab", resolution_a=16.0, box_a=300.0, fresh=True, shared=[(11.3, "start")]))
    assert p["status"] == "unknown" and _codes(p) == {"fsc_in_shared_band"}
    base = dict(job="002_r", box_a=300.0, parent_kind="record", parent=p, parent_job="001_ab", split="kept",
                own_half_start=True)
    fine = vl.decide(dict(base, resolution_a=4.0, band_edge=_be(300.0, 4.0)))
    assert fine["status"] == "verified" and fine["shared_reference_a"] == 11.3 and fine["lineage"] == "001_ab"
    low = vl.decide(dict(base, resolution_a=15.0))
    assert low["status"] == "unknown" and [r["code"] for r in low["reasons"]] == ["fsc_in_shared_band"]


def test_fixed_poses_resplit_inside_their_old_band_is_compromised():
    base = dict(job="030", box_a=300.0, parent_kind="record", parent=_parent(), parent_job="010_p", parent_res_a=4.0,
                split="random_requested", fixed=True)
    lim = vl.align_limit_a(300.0, 4.0)
    assert vl.decide(dict(base, resolution_a=lim + 0.1))["status"] == "compromised"
    assert vl.decide(dict(base, resolution_a=lim - 0.5))["status"] == "unknown"     # finer than that band: not proof
    # a refinement moves its poses: the same crossing is not proof
    assert vl.decide(dict(base, resolution_a=lim + 0.1, fixed=False, split="one_half"))["status"] == "unknown"


def test_lock_runs_past_its_declared_resolution_and_a_run_ending_joined_is_compromised():
    lim = vl.align_limit_a(360.0, 12.0)
    assert 9.0 < lim < 10.0                                 # 1.15 x + 3 shells past the declared 12 A
    lock = dict(iters=8, declared_res_a=12.0, passes=9, finest_align_a=round(lim, 2), final_joined=False)
    rec = vl.decide(dict(job="040", resolution_a=3.5, box_a=360.0, fresh=True, lock=lock, band_edge=_be(360.0, 3.5)))
    assert rec["status"] == "verified" and rec["shared_reference_a"] == round(lim, 2) and "helical_lock_band" in _codes(rec)
    rec = vl.decide(dict(job="041", resolution_a=3.5, box_a=360.0, fresh=True, lock=dict(lock, final_joined=True)))
    assert rec["status"] == "compromised" and "halves_identical" in _codes(rec)


@pytest.mark.parametrize("seed", [11, 1, 2])
@pytest.mark.parametrize("n_iter,joined", [(3, False), (2, True)])
def test_lock_record_from_refine_particles(n_iter, joined, seed):
    """What refine_particles really did while locked. box 48 at 2.5 A = box_a 120 A: 12 A runs to k 14.5 = 8.3 A."""
    from test_helical_refine import APIX, BOX, RISE, TWIST, _segments, UNIT_POLAR  # noqa: F401 (module's constants)
    import tempfile
    from pathlib import Path
    from celeris.filament import half_sets
    from celeris.session import Session

    class F:
        def mktemp(self, n):
            p = Path(tempfile.mkdtemp()) / n
            p.mkdir()
            return p
    seg = _segments(F(), UNIT_POLAR)
    s = Session(tempfile.mkdtemp(), log=lambda *a: None)
    s.load(seg["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    clf = s.clf
    # Session.load starts an asynchronous loader. Production session_3d waits before
    # refinement; this low-level test must do the same (slow scratch exposed reads
    # of uninitialized spectra, which could make the half maps NaN).
    clf._wait_loaded(clf.N)
    n = clf.N
    g = torch.Generator().manual_seed(seed)
    A0 = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.full((n,), 90.0),
                            torch.as_tensor(seg["prior"], dtype=torch.float32))
    hel = hx.HelicalRefine(RISE, TWIST, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0, psi_range_deg=10.0,
                           perp_range_a=8.0, psi_prior=seg["prior"], filament=seg["fil"], lock_iters=2, lock_res_a=12.0)
    start = hx.lattice_map(BOX, APIX, 60.0, RISE, TWIST, "C1")
    _, _, _, _, _, _, vols = ab.refine_particles(clf, torch.arange(n), A0, torch.zeros(n, 2), [start], n_iter=n_iter,
                                                 res_start=20.0, half=torch.as_tensor(half_sets(seg["fil"])), box=BOX,
                                                 global_at=(1,), global_res=12.0, helical=hel, log=lambda *a: None)
    r = hel.lock_record
    assert r["declared_res_a"] == 12.0 and r["iters"] == 2 and r["final_joined"] is joined
    assert r["finest_align_a"] == pytest.approx(vl.align_limit_a(clf.box_a, 12.0, BOX), abs=0.01)
    assert r["finest_align_a"] < 12.0
    # finite first: torch.equal of two NaN maps is False, so "not equal" alone passed on NaN halves
    assert all(bool(v.ft.isfinite().all()) for v in vols[0])
    if joined:      # the map behind the finding: the two half maps are one
        assert torch.equal(vols[0][0].ft, vols[0][1].ft)
    else:
        assert not torch.equal(vols[0][0].ft, vols[0][1].ft)


def _polar_segments():
    from test_helical_refine import _segments, UNIT_POLAR
    import tempfile
    from pathlib import Path

    class F:
        def mktemp(self, n):
            p = Path(tempfile.mkdtemp()) / n
            p.mkdir()
            return p
    return _segments(F(), UNIT_POLAR)


def test_particles_still_loading_are_waited_for(monkeypatch):
    """refine_particles & co. read any particle right after load(): a row the loader has not written yet is
    uninitialised memory (torch.empty: NaN / inf, in fp16 especially) - the NaN half maps of the lock test, CPU and GPU.
    _fetch waits for those rows."""
    import tempfile
    import time
    from celeris import engine
    from celeris.session import Session
    seg = _polar_segments()
    slow_ = engine.Classifier2D._load_worker

    def slow(self, source):
        time.sleep(1.0)
        return slow_(self, source)
    monkeypatch.setattr(engine.Classifier2D, "_load_worker", slow)
    s = Session(tempfile.mkdtemp(), log=lambda *a: None)
    s.load(seg["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    clf = s.clf
    assert clf._n_loaded == 0
    rows = torch.arange(clf.N - 5, clf.N)
    early = clf._fetch(rows, clf.dev, clf.bmax)
    assert bool(clf._row_loaded[rows].all())
    clf._wait_loaded(clf.N)
    assert torch.isfinite(torch.view_as_real(early)).all() and torch.equal(early, clf._fetch(rows, clf.dev, clf.bmax))


def test_nonfinite_half_maps_are_refused_before_anything_is_written():
    good = ab.Volume(8, torch.device("cpu"))
    bad = ab.Volume(8, torch.device("cpu"))
    bad.ft[0, 1, 2, 3] = float("nan")
    ab.require_finite_halves([[good, good]], "x")                   # finite: nothing
    with pytest.raises(ab.NonFiniteMapError, match=r"model 1 half 2: 1 of"):
        ab.require_finite_halves([[good, bad]], "3D refinement", lambda: "detail")


def test_a_fresh_run_without_any_resolution_is_never_verified():
    """No resolution at all with a known split: provenance, not a gold-standard FSC."""
    rec = vl.decide(dict(job="050", resolution_a=None, box_a=300.0, fresh=True, shared=[(9.0, "start")]))
    assert rec["status"] == "unknown" and _codes(rec) == {"no_usable_fsc"} and "No usable FSC" in rec["summary"]
    lock = dict(iters=8, declared_res_a=12.0, passes=9, finest_align_a=9.5, final_joined=False)
    rec = vl.decide(dict(job="051", box_a=360.0, fresh=True, lock=lock))
    assert rec["status"] == "unknown" and "no_usable_fsc" in _codes(rec)


@pytest.mark.parametrize("res", [None, float("nan")])
def test_a_parent_without_a_usable_fsc_does_not_hold_its_child_back(res):
    """About that run's own FSC (as fsc_in_shared_band): a child with its own crossing tests that one."""
    p = vl.decide(dict(job="060", resolution_a=res, box_a=300.0, fresh=True, shared=[(9.0, "start")]))
    assert p["status"] == "unknown"
    child = vl.decide(dict(job="061", resolution_a=4.0, box_a=300.0, parent_kind="record", parent=p, parent_job="060",
                           split="kept", own_half_start=True, band_edge=_be(300.0, 4.0)))
    assert child["status"] == "verified" and not _codes(child) & {"no_usable_fsc", "invalid_fsc_resolution"}


def test_old_jobs_load_and_show_nothing(tmp_path):
    """A summary from before the record: nothing false in the report, the export or the code reading it."""
    p = Project(str(tmp_path / "prj"))
    old = p.new_job("Refine3D", dict(sym="C1"), [], "old")
    p.set_status(old, "finished", dict(particles=100, resolution_a=4.0, resolution_solvent_mask_a=3.9))
    p.mark_final(old)
    text = open(p.abs(project_report(p)["methods"]), encoding="utf-8").read()
    assert "Half set" not in text and "Half-set" not in text and "3.9" in text
    assert vl.report_line(p.summary_of(old)) == "" and vl.carried(p, old) is None
    kind, rec, name, res = vl.parent_of(p, old)
    assert (kind, rec, name, res) == ("no_record", {}, old.name, 4.0)
    child = vl.assess(p, p.new_job("Reconstruct", dict(), [old], "c"), resolution_a=4.0, box_a=200.0, qj=old, fixed=True,
                      history=dict(rule="kept"))
    assert child["status"] == "unknown" and "parent_no_record" in _codes(child)
    fresh = vl.assess(p, p.new_job("Refine3D", dict(), [old], "r"), resolution_a=4.0, box_a=200.0, qj=old, fresh=True)
    assert fresh["status"] == "verified"                    # a clean restart is not held back by an old job


def test_report_and_export_show_the_record(tmp_path):
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Refine3D", dict(sym="C1"), [], "new")
    summ = dict(particles=100, resolution_solvent_mask_a=3.9, band_edge=_be(200.0, 3.9))     # (report_halves' check)
    vl.attach(p, j, summ, resolution_a=3.9, box_a=200.0, fresh=True, shared=[(9.0, "start")], **QUIET)
    p.set_status(j, "finished", summ)
    p.mark_final(j)
    text = open(p.abs(project_report(p)["methods"]), encoding="utf-8").read()
    assert "Half sets kept apart" in text
    c = vl.carried(p, j)
    assert c["status"] == "verified" and c["job"] == j.name and c["shared_reference_a"] == 9.0
    bad = p.new_job("Refine3D", dict(sym="C1"), [], "bad")
    summ = dict(particles=100, resolution_solvent_mask_a=3.9)
    vl.attach(p, bad, summ, resolution_a=3.9, box_a=200.0, fresh=True, lock=dict(final_joined=True), **QUIET)
    assert summ["warnings"][0].startswith("The run ended while the halves were joined")


def test_half_maps_start_refuses_a_redone_split(tmp_path):
    """A start from the reference's half maps is refused when the particles' half sets were made again by filament
    (resplit: the loaded source's own record) - and only then: a filament load before it, in the same process, leaves
    the next refinement's start as it is (the record was the function's: half_maps_start of another job read it and
    gave None)."""
    from test_wpe_interop import _half_maps_job
    prj, imp, ex = _imported(tmp_path, "hm", _tubes)
    src, _, _, half, *_ = _posed(prj, ex, imp)           # a filament split made again: this load's record
    assert src.filament_resplit
    p2 = Project(str(tmp_path / "other"))
    r = _half_maps_job(p2, "Refine3D", dict(sym="C1"), [])
    h = np.arange(10) % 2
    assert half_maps_start(p2, r, r, h) is not None        # another job's load: its own halves start from their maps
    assert half_maps_start(p2, r, r, h, resplit=True) is None


def test_record_failure_does_not_fail_the_job(tmp_path, monkeypatch):
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Refine3D", dict(sym="C1"), [], "x")
    monkeypatch.setattr(vl, "assess", lambda *a, **k: 1 / 0)
    summ = {}
    assert vl.attach(p, j, summ, **QUIET)["status"] == "unknown" and summ["validation"]["reasons"][0]["code"] == "record_failed"


def _note_js(summaries, types=None):
    """dash.js validationNote(s, type) run in node on each summary (the function and what it uses cut from the file);
    types: one job type per summary (default none)."""
    import json
    import re
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    web = open(os.path.join(os.path.dirname(vl.__file__), "web", "dash.js"), encoding="utf-8").read()
    esc = re.search(r"^const esc = .*$", web, re.M).group(0)
    word = re.search(r"^const VALWORD = .*$", web, re.M).group(0)
    jobs = ("const types = {Refine3D: {holds: ['poses', 'map', 'halves']}, HelicalSearch: {holds: ['map', 'helix']}};\n"
            + re.search(r"^const halfRecordType = .*$", web, re.M).group(0))
    fn = re.search(r"^function validationNote\(s, type\) \{.*?^\}", web, re.M | re.S).group(0)
    fn += "\n" + re.search(r"^function valHeadline\(v\) \{.*?^\}", web, re.M | re.S).group(0)
    types = json.dumps(types or [None] * len(summaries))
    js = (f"{esc}\n{word}\n{jobs}\n{fn}\nconst T = {types};\n"
          f"console.log(JSON.stringify({json.dumps(summaries)}.map((s, i) => validationNote(s, T[i]))));")
    return json.loads(subprocess.run([node, "-e", js], capture_output=True, text=True, check=True, encoding="utf-8").stdout)


def test_dashboard_guards_jobs_without_a_record():
    """No record and no scope (a job from before them): nothing, unless its type keeps a half-set record
    (it holds half maps: 'record unavailable'). A map job type without a record (validation_scope): 'not assessed', with
    its source's status. A carried record (RefineChain) names its job and how it was chosen; a per-class record lists
    every class."""
    plain, scoped, chain, het = _note_js([
        {"resolution_a": 3.0},
        {"validation_scope": {"assessed": False, "status": "not_assessed", "summary": "tilt series not tracked",
                              "source": {"job": "012_Refine3D", "status": "verified", "summary": "kept apart"}}},
        {"validation": {"status": "verified", "summary": "Best round's refinement 020: kept", "reasons": [],
                        "carried_from": "020_Refine3D", "chosen_by": "highest mean FSC"}},
        {"validation": {"status": "unknown", "summary": "Class 2 (the least favourable of 2): inside", "reasons": [],
                        "classes": [{"cls": 1, "status": "verified", "summary": "a"},
                                    {"cls": 2, "status": "unknown", "summary": "b"}]}}])
    assert plain == ""
    assert "Half-set record unavailable" in _note_js([{"resolution_a": 3.0}], ["Refine3D"])[0]
    assert _note_js([{"resolution_a": 3.0}], ["HelicalSearch"])[0] == ""        # (no half maps: nothing to say)
    assert "Half-set separation not assessed." in scoped and "tilt series not tracked" in scoped
    assert "012_Refine3D: Half sets kept apart" in scoped
    assert "The record of 020_Refine3D: highest mean FSC" in chain and "Half sets kept apart, not a test of the map." in chain
    assert "Class 1: Half sets kept apart" in het and "Class 2: Half-set separation unknown" in het


def test_verified_is_shown_with_what_it_does_not_test(tmp_path):
    """A "verified" record certifies how the half sets were kept apart, not the map (pure noise from a 30 A start read
    9.7 A with it): its headline says so, so every place that shows the record (card, Checks, class tables, report,
    methods, run log, export numbers, Results gallery) carries it - an old record too - and none shows the stored word."""
    import re
    from celeris import jobdata, jobreport
    old = dict(version=1, status="verified", summary="References shared only to 9.0 Å. This says the FSC is a "
                                                     "gold-standard one.", reasons=[])
    new = vl.decide(dict(job="010", resolution_a=3.0, box_a=300.0, fresh=True, shared=[(8.0, "start")],
                         band_edge=_be(300.0, 3.0)))
    assert new["status"] == "verified" and "does not test whether the map is right" in new["summary"]
    assert vl.HEADLINE["verified"] == "Half sets kept apart, not a test of the map"
    assert vl.short("verified") == "kept apart, not a test of the map" and vl.short("unknown") == "unknown"
    for v in (old, new):
        assert vl.report_line(dict(validation=v)).startswith("Half sets kept apart, not a test of the map: ")
        assert vl.status_text(v).startswith("Half sets kept apart, not a test of the map. ")
        j = SimpleNamespace(type="Refine3D", id=10, name="010_Refine3D", status="finished", params={})
        item = next(c for c in jobdata.checks(j, dict(validation=v)) if c["source"] == "validation")
        assert "not a test of the map" in item["text"] and "verified" not in item["text"]
    web = os.path.join(os.path.dirname(vl.__file__), "web")
    rd = lambda f: open(os.path.join(web, f), encoding="utf-8").read()
    dash = rd("dash.js")
    assert "verified: '" + vl.HEADLINE["verified"] + "'" in re.search(r"^const VALWORD = .*$", dash, re.M).group(0)
    assert "verified: '" + vl.SHORT["verified"] + "'" in re.search(r"^const VALSHORT = .*$", dash, re.M).group(0)
    assert "add(VALSHORT[s.validation.status]" in dash                     # ExportParticles' numbers
    assert "verified: '" + vl.SHORT["verified"] + "'" in rd("classstats.js")
    assert "verified: '" + vl.SHORT["verified"] + "'" in rd("statepath.js")
    assert "checkItems(" in rd("results.js")                               # (the gallery's line: valHeadline)
    note_old, note_new = _note_js([dict(validation=old), dict(validation=new)])
    assert "not a test of the map" in note_old and "not a test of the map" in note_new
    het = _note_js([dict(validation=dict(status="unknown", summary="x", classes=[
        dict(cls=1, status="verified", summary="y"), dict(cls=2, status="unknown", summary="z")]))])[0]
    assert "Class 1: Half sets kept apart, not a test of the map" in het                  # the nested history
    # the job report: a class's cell (a HeteroRefine with a verified class and an unknown overall record) and the cover
    prj = Project(str(tmp_path / "prj"))
    hj = prj.new_job("HeteroRefine", dict(sym="C1"), [], "het")
    rows = [dict(cls=1, particles=100, share=0.5, validation=dict(status="verified", summary="y")),
            dict(cls=2, particles=100, share=0.5, validation=dict(status="unknown", summary="z"))]
    sec = jobreport._classes3d_section(prj, hj, dict(class_table=rows))
    cells = [r[-1] for b in sec["blocks"] if b.get("type") == "table" for r in b["rows"]]
    assert cells == ["kept apart, not a test of the map", "unknown"]
    tiles = jobreport._Html._tiles(SimpleNamespace(), dict(summary={}, validation=dict(status="verified")))
    assert ("kept apart, not a test of the map", "half-set record") in tiles
    # the RefineChain round log and best line
    from celeris import refinechain
    src = inspect.getsource(refinechain.run_refine_chain) if hasattr(refinechain, "run_refine_chain") else \
        inspect.getsource(refinechain)
    assert "short(row['validation'])" in src and "status_text(summ['validation'])" in src


def test_run_log_shows_the_headline_not_the_stored_word(tmp_path):
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Refine3D", dict(sym="C1"), [], "new")
    summ = dict(particles=100, resolution_solvent_mask_a=3.9, band_edge=_be(200.0, 3.9))
    logged = []
    vl.attach(p, j, summ, resolution_a=3.9, box_a=200.0, fresh=True, shared=[(9.0, "start")], log=logged.append)
    assert summ["validation"]["status"] == "verified"           # the stored value stays (readers depend on it)
    line = next(x for x in logged if x.startswith("[validation]"))
    assert line.startswith("[validation] Half sets kept apart, not a test of the map.")


def test_one_class_cannot_qualify_another(tmp_path):
    """U05: a multi-class job's record per class, each from its own crossing: class 1 (3 A) is past the shared band and
    verified, class 2 (15 A) inside it and unknown, class 3 without a crossing unknown (never verified); the job's own
    record is the least favourable class's and lists them all; an empty class gets none."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("HeteroRefine", dict(sym="C1"), [], "x")
    table = [dict(cls=1, particles=500, resolution_solvent_mask_a=3.0, band_edge=_be(200.0, 3.0)),
             dict(cls=2, particles=300, resolution_solvent_mask_a=15.0),
             dict(cls=3, particles=50, resolution_solvent_mask_a=None),
             dict(cls=4, particles=0, resolution_solvent_mask_a=None)]
    summ = dict(class_table=table)
    rec = vl.attach_classes(p, j, summ, table, box_a=200.0, fresh=True, shared=[(10.0, "every class's halves from one map")],
                            **QUIET)
    assert [r.get("validation", {}).get("status") for r in table] == ["verified", "unknown", "unknown", None]
    assert "fsc_in_shared_band" in {r["code"] for r in table[1]["validation"]["reasons"]}
    assert "no_fsc_crossing" in {r["code"] for r in table[2]["validation"]["reasons"]}
    assert summ["validation"] is rec and rec["status"] == "unknown" and rec["summary"].startswith("Class 2 (the least")
    assert [(c["cls"], c["status"]) for c in rec["classes"]] == [(1, "verified"), (2, "unknown"), (3, "unknown")]
    # a job whose only class is past the band: verified, as before
    one = [dict(cls=1, particles=500, resolution_solvent_mask_a=3.0, band_edge=_be(200.0, 3.0))]
    assert vl.attach_classes(p, j, {}, one, box_a=200.0, fresh=True, shared=[(10.0, "x")], **QUIET)["status"] == "verified"


def test_maps_without_a_record_say_not_assessed(tmp_path):
    """U05: a map job type without a half-set record (Sharpen, DensityModify, ImportMap, VolumeTools, tomography) says
    so in validation_scope, quoting its source's status; report_line (methods.md) says it too, never a status."""
    p = Project(str(tmp_path / "prj"))
    src = p.new_job("Refine3D", dict(sym="C1"), [], "src")
    p.set_status(src, "finished", dict(validation=dict(status="verified", summary="kept apart", reasons=[])))
    summ = {}
    vl.not_assessed(summ, "works on another job's half maps", source=src, project=p)
    sc = summ["validation_scope"]
    assert sc["assessed"] is False and sc["source"] == dict(job=src.name, status="verified", summary="kept apart")
    assert vl.report_line(summ) == "Half-set separation not assessed: works on another job's half maps"
    assert "validation" not in summ


def test_import_map_says_not_assessed(tmp_path):
    """The real ImportMap run (a light job): its summary carries the not-assessed scope."""
    from celeris.importmap import ImportMapSettings, import_map_job, run_import_map
    from celeris.maputil import write_mrc
    p = Project(str(tmp_path / "prj"))
    g = np.linspace(-1, 1, 24, dtype=np.float32)
    v = np.exp(-(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2) / 0.1).astype(np.float32)
    path = str(tmp_path / "m.mrc")
    write_mrc(path, v, 2.0)
    j = import_map_job(p, ImportMapSettings(path=path), "m")
    summ = run_import_map(p, j, **QUIET)
    assert summ["validation_scope"]["assessed"] is False and "imported map" in summ["validation_scope"]["summary"]


def test_hetero_refine_writes_the_record(tmp_path, monkeypatch):
    """No other test runs this job: its record's arguments are evaluated outside attach's guard. (300 particles: with
    every class under its 50-particle floor refine_particles stops at an empty list of live classes.)"""
    monkeypatch.setattr(test_wpe_interop, "PER", 100)
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    prj, imp, ex = _imported(tmp_path, "het")
    _reconstruct(prj, ex, imp)
    r = _last_reconstruct(prj)
    st = HeteroRefineSettings(references=(str(r), "decoy"), n_iter=1, sharpen=False, local_res=False,
                              diameter_a=40, scratch="off")
    summ = run_hetero_refine(prj, hetero_refine_job(prj, ex, imp, st), **QUIET)
    rec = summ["validation"]
    # the imported poses' centres compared with the range the search reached (said in the log when some lie beyond)
    ups = summ["upstream_shifts"]
    assert ups["particles"] > 0 and 0 <= ups["share"] <= 1 and ups["reach_a"] == 4.0, ups
    # (the imported poses are accepted, not used: every particle searched every map - no pose parent, a new split)
    assert rec["start"]["kind"] == "same_particles" and rec["parent"] is None and rec["status"] == "unknown"
    assert "record_failed" not in _codes(rec) and rec["shared"]
    # U05: a record per class from its own crossing; the job's is the least favourable class's and lists them
    rows = [r for r in summ["class_table"] if r.get("particles")]
    assert rows and all(r["validation"]["status"] in ("verified", "unknown", "compromised") for r in rows)
    assert rec["per_class"] and [c["cls"] for c in rec["classes"]] == [r["cls"] for r in rows]
    rank = dict(verified=0, unknown=1, compromised=2)
    assert rank[rec["status"]] == max(rank[r["validation"]["status"]] for r in rows)
    assert prj.summary_of(_last_hetero(prj))["class_table"][0].get("validation") == summ["class_table"][0].get("validation")


def _last_hetero(prj):
    df = prj.jobs()
    return prj.job(int(df[df["type"] == "HeteroRefine"]["id"].max()))


def test_mode_maps_writes_the_record(tmp_path, monkeypatch):
    monkeypatch.setattr(test_wpe_interop, "PER", 100)
    from celeris.modes import (Modes3DSettings, ModeMapsSettings, mode_maps_job, modes3d_job, run_mode_maps, run_modes3d)
    prj, imp, ex = _imported(tmp_path, "modes")
    mj = modes3d_job(prj, ex, imp, None, Modes3DSettings(n_modes=1, filter_res_a=12.0, n_iter=1, half_check=False,
                                                         diameter_a=40, scratch="off"))
    run_modes3d(prj, mj, **QUIET)
    rec = run_mode_maps(prj, mode_maps_job(prj, mj, ModeMapsSettings(kind="bins", n_bins=2)), **QUIET)["validation"]
    assert rec["scope"] == "selection_dependent" and rec["status"] == "unknown" and "record_failed" not in _codes(rec)


def test_refine3d_refuses_a_run_ending_joined(tmp_path):
    from celeris import jobs
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", {}, [], "e")
    prj.set_status(ex, "finished")
    s = jobs.Refine3DSettings(helical_rise_a=1.4, helical_twist_deg=22.0, helical_start="cylinder", n_iter=8,
                              helical_lock_iters=8)
    with pytest.raises(ValueError, match="still be joined"):
        jobs.refine3d_job(prj, ex.id, None, None, s)


class _Job:
    def __init__(self, name, type_="Refine3D", params=None):
        self.name, self.type, self.params = name, type_, params or {}


class _Fits:
    """lineage / job / summary_of of a project: poses 094 -> 097 (split kept), CtfRefine 100 against 097's half maps."""

    def __init__(self, lineage_097="069_split", split_097="kept"):
        self.jobs = {"094": _Job("094"), "097": _Job("097"), "100": _Job("100", "CtfRefine", {"refine": "097"}),
                     "200": _Job("200")}
        self.recs = {"094": dict(lineage="069_split", split="kept"), "097": dict(lineage=lineage_097, split=split_097),
                     "200": dict(lineage="200", split="new")}
        self.anc = {"094": ["094"], "097": ["097", "094"], "100": ["100", "097", "094"], "200": ["200"]}

    def job(self, j):
        return j if isinstance(j, _Job) else self.jobs[j]

    def lineage(self, j):
        return self.anc[self.job(j).name]

    def summary_of(self, j):
        r = self.recs.get(self.job(j).name)
        return {"validation": r} if r else {}


def test_a_fit_under_the_same_split_is_not_another_split():
    """Poses of 094, particles CtfRefine'd against 097's half maps, 097 refined from 094 with the split kept: the
    fit compared each particle with its own half's map (such a refinement on our set B read 'unknown' before)."""
    assert vl._fit_reasons(_Fits(), "100", "094", "kept") == []
    other = vl._fit_reasons(_Fits(lineage_097="097"), "100", "094", "kept")        # 097 split anew: its halves differ
    assert "fit_under_other_split" in [r["code"] for r in other]
    redone = vl._fit_reasons(_Fits(split_097="one_half"), "100", "094", "kept")
    assert "fit_under_other_split" in [r["code"] for r in redone]
    assert "fit_under_other_split" in [r["code"] for r in vl._fit_reasons(_Fits(), "100", "094", "new")]


def test_child_that_resplits_does_not_inherit_its_parents_split_leak():
    """A parent whose halves cut filaments is compromised; a child that made its halves again by filament reports its
    own resplit (unknown: the poses' history shares references), not the parent's leak; one that kept them inherits it."""
    parent = vl.decide(dict(job="002", resolution_a=8.0, box_a=256.0, fresh=True, leaks=dict(filaments=12)))
    assert parent["status"] == "compromised"
    child = vl.decide(dict(job="003", resolution_a=6.0, box_a=256.0, split="filament_redone", parent_kind="record",
                           parent=parent, parent_job="002", parent_res_a=8.0))
    codes = {r["code"] for r in child["reasons"]}
    assert "filament_in_both_halves" not in codes and "filament_redone" in codes and child["status"] == "unknown"
    kept = vl.decide(dict(job="004", resolution_a=6.0, box_a=256.0, split="kept", parent_kind="record",
                          parent=parent, parent_job="002", parent_res_a=8.0))
    assert kept["status"] == "compromised"


def test_initial_model_resolution_in_the_shared_band_is_not_a_headline():
    """InitialModel on 6,000 images of pure noise reported 10.7-14.8 A as its resolution
    (record "unknown", fsc_in_shared_band; FSC 0.5 to any truth 101-111 A). Such a number is kept, labelled."""
    from celeris.jobs import _res_key
    from celeris.report import _result_phrases
    low = vl.decide(dict(job="011", resolution_a=12.8, box_a=192.0, fresh=True, shared=[(10.0, "SGD start")]))
    ok = vl.decide(dict(job="012", resolution_a=5.0, box_a=192.0, fresh=True, shared=[(10.0, "SGD start")],
                        band_edge=_be(192.0, 5.0)))
    assert vl.resolution_note(low) == vl.NOT_A_TEST and vl.resolution_note(ok) is None and vl.resolution_note(None) is None
    s = dict(resolution_solvent_mask_a=12.8, sym="C1", resolution_not_a_test=vl.NOT_A_TEST)
    assert "not a test" in _res_key(s) and "not a test" not in _res_key(dict(s, resolution_not_a_test=None))
    ph = _result_phrases(SimpleNamespace(type="InitialModel", params={}), s)
    assert any("12.8" in x and vl.NOT_A_TEST in x for x in ph), ph


def _edge(box_a, res_a, crossing=None, censored=None, bound=None):
    """A band-edge check (fscset.band_edge_curve's digest) about the crossing res_a: crossing_shell, default the
    reported shell itself (agreeing)."""
    k = int(round(box_a / res_a))
    return dict(reported_shell=k, crossing_shell=k if crossing is None and censored is None else crossing,
                censored=censored, bound_shell=bound)


@pytest.mark.parametrize("box_a", [None, 0, 0.0, float("nan"), -5.0, "x", float("inf")])
def test_missing_box_with_a_shared_band_is_unknown(box_a):
    """Resolution 8 A, shared band 10 A: box_a None / 0 / NaN must not make the margin check disappear and the record
    verified (box_a 160: unknown). A shared band with no valid box is unknown with its own
    reason; the record's version marks the rule."""
    rec = vl.decide(dict(job="j", fresh=True, resolution_a=8.0, box_a=box_a, shared=[(10.0, "start")]))
    assert rec["status"] == "unknown" and rec["version"] == vl.VERSION >= 3
    assert "shared_band_margin_unknown" in [r["code"] for r in rec["reasons"]]
    ok = vl.decide(dict(job="j", fresh=True, resolution_a=8.0, box_a=160.0, shared=[(10.0, "start")]))
    assert ok["status"] == "unknown" and "fsc_near_shared_band" in [r["code"] for r in ok["reasons"]]
    # no shared band: the box is not needed
    assert vl.decide(dict(job="j", fresh=True, resolution_a=8.0, box_a=box_a))["status"] == "verified"


def test_verified_past_a_shared_band_needs_the_band_edge_check():
    """Six shells past the band is a screen; verified also needs the band-edge check (each shell's FSC
    without the mask's spread from the shells below it, the job's own mask) to cross within EDGE_AGREE_SHELLS of the
    reported crossing."""
    box_a, band, res = 64.0, 64.0 / 12, 64.0 / 21                    # the construction: band to shell 12
    ev = dict(job="j", fresh=True, resolution_a=res, box_a=box_a, shared=[(band, "start")])
    codes = lambda r: [x["code"] for x in r["reasons"]]                  # noqa: E731
    none = vl.decide(ev)
    assert none["status"] == "unknown" and "band_edge_missing" in codes(none)
    agree = vl.decide(dict(ev, band_edge=_edge(box_a, res, crossing=19)))
    assert agree["status"] == "verified", agree
    assert any("band-edge check crosses at shell 19" in c["text"] for c in agree["checks"])
    leak = vl.decide(dict(ev, band_edge=_edge(box_a, res, crossing=13)))
    assert leak["status"] == "unknown" and "band_edge_disagrees" in codes(leak)
    r = next(x for x in leak["reasons"] if x["code"] == "band_edge_disagrees")
    assert r["band_edge_shell"] == 13 and r["reported_shell"] == 21.0
    assert vl.decide(dict(ev, band_edge=_edge(box_a, res, censored="right", bound=31)))["status"] == "verified"
    assert "band_edge_disagrees" in codes(vl.decide(dict(ev, band_edge=_edge(box_a, res, censored="left", bound=2))))
    assert "band_edge_missing" in codes(vl.decide(dict(ev, band_edge=_edge(box_a, res, censored="empty"))))
    # a child of an unknown-by-band-edge parent is judged on its own crossing (an own-crossing reason)
    child = vl.decide(dict(job="c", resolution_a=3.0, box_a=box_a, parent_kind="record", parent=leak, parent_job="j",
                           own_half_start=True, split="kept"))
    assert "band_edge_disagrees" not in codes(child)


def test_band_edge_found_in_the_summary():
    """attach takes the band-edge check of the job's own crossing: the summary's (one model), else that of every
    class / body row whose own resolution it is - each its own."""
    box_a = 200.0
    summ = dict(band_edge=_edge(box_a, 4.0), class_fsc=[dict(cls=1, resolution_a=5.0, band_edge=_edge(box_a, 5.0))])
    assert vl.job_band_edge(summ, box_a, 4.0)["reported_shell"] == 50
    assert vl.job_band_edge(summ, box_a, 5.0)["reported_shell"] == 40
    assert vl.job_band_edge(summ, box_a, 6.0) is None
    assert vl.job_band_edge(summ, None, 4.0) is None
    two = dict(classes=[dict(cls=1, resolution_a=5.0, band_edge=_edge(box_a, 5.0)), dict(cls=2, resolution_a=5.0)])
    assert vl.job_band_edge(two, box_a, 5.0) is None                 # class 2 at the same crossing has none
    row = dict(cls=2, band_edge=_edge(box_a, 4.0, crossing=30))
    assert vl.row_band_edge(summ, row, box_a, 4.0)["crossing_shell"] == 30


def test_a_sibling_class_does_not_supply_the_band_edge_check(tmp_path):
    """Two classes at the same crossing, only class 1 with a band-edge check (class 2's diagnostic failed): both must
    not be verified with class 1's check standing in for class 2's. Each class reads its own;
    class 2 is band_edge_missing."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("HeteroRefine", dict(sym="C1"), [], "x")
    table = [dict(cls=1, particles=500, resolution_solvent_mask_a=3.0, band_edge=_be(200.0, 3.0)),
             dict(cls=2, particles=400, resolution_solvent_mask_a=3.0)]
    vl.attach_classes(p, j, dict(class_table=table), table, box_a=200.0, fresh=True, shared=[(10.0, "one map")], **QUIET)
    assert [r["validation"]["status"] for r in table] == ["verified", "unknown"]
    assert "band_edge_missing" in {r["code"] for r in table[1]["validation"]["reasons"]}
    # the class's own entry in a per-class list (refinement_report's class_fsc) counts, a sibling's does not
    table = [dict(cls=1, particles=500, resolution_solvent_mask_a=3.0), dict(cls=2, particles=400,
                                                                              resolution_solvent_mask_a=3.0)]
    summ = dict(class_table=table, class_fsc=[dict(cls=2, band_edge=_be(200.0, 3.0))])
    vl.attach_classes(p, j, summ, table, box_a=200.0, fresh=True, shared=[(10.0, "one map")], **QUIET)
    assert [r["validation"]["status"] for r in table] == ["unknown", "verified"]


def test_near_band_crossing_is_not_a_headline():
    """resolution_note covers fsc_in_shared_band, and a crossing near the band
    (fsc_near_shared_band) or carried past it (band_edge_disagrees) is not a test either: InitialModel keeps the number
    with the note (resolution_not_a_test), its key numbers and the report say so."""
    from celeris.jobs import _res_key
    from celeris.report import _result_phrases
    near = vl.decide(dict(job="n", fresh=True, resolution_a=8.0, box_a=160.0, shared=[(10.0, "SGD start")]))
    assert [r["code"] for r in near["reasons"]][-1] == "fsc_near_shared_band"
    assert vl.resolution_note(near) == vl.NOT_A_TEST
    box_a, res = 64.0, 64.0 / 21
    leak = vl.decide(dict(job="l", fresh=True, resolution_a=res, box_a=box_a, shared=[(64.0 / 12, "start")],
                          band_edge=_edge(box_a, res, crossing=13)))
    assert vl.resolution_note(leak) == vl.NOT_A_TEST
    missing = vl.decide(dict(job="m", fresh=True, resolution_a=res, box_a=box_a, shared=[(64.0 / 12, "start")]))
    assert vl.resolution_note(missing) is None                 # (no evidence either way: unknown, not "not a test")
    s = dict(resolution_solvent_mask_a=8.0, sym="C1", resolution_not_a_test=vl.resolution_note(near))
    assert "not a test" in _res_key(s)
    ph = _result_phrases(SimpleNamespace(type="InitialModel", params={}), s)
    assert any("8" in x and vl.NOT_A_TEST in x for x in ph), ph


def _calibration():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import validation_band_edge_calibration as c
    return c


def _judge(kind, sigma, k0=None, r=10, w=4, seed=0, b=64, band=12):
    """The calibration's halves (scripts/validation_band_edge_calibration.py), the corrected masked FSC's crossing and
    the band-edge check about it in the same mask."""
    from celeris import fscset
    from celeris.maputil import resolution_from_fsc
    c = _calibration()
    h1, h2 = c.halves(kind, b, torch.Generator().manual_seed(seed), band, sigma, k0)
    m = c.soft_sphere(b, r, w)
    res = float(resolution_from_fsc(ab.corrected_masked_fsc(h1, h2, m), float(b)))
    kc = int(round(b / res))
    ev = dict(job="r", fresh=True, resolution_a=res, box_a=float(b), shared=[(b / band, "start")])
    return kc, ev, fscset.band_edge_curve(h1, h2, m, 1.0, kc)


def test_reviewer_construction_is_not_verified(monkeypatch):
    """A counterexample on the reported (corrected) curve: common signal only to shell 12
    at noise sd 1.5, independent noise past it, a narrow soft mask (radius 10, edge 4 px): the corrected FSC crosses
    at shell 20, 8 shells past the band, so the VERSION 2 rule (the margin alone) verified it; the band-edge check
    crosses at 13, and VERSION 3 says band_edge_disagrees. A genuine control (signal at every shell) stays verified."""
    band = 12
    kc_now = _judge("leak", 1.5)[0]     # abinitio.LEAK_TH's correction: the corrected curve crosses at the band
    assert kc_now - band <= 1, kc_now
    monkeypatch.setenv("CELERIS_FSC_LEAKAGE", "0")     # the curve as RELION's correction alone reads it (jobs before)
    kc, ev, be = _judge("leak", 1.5)
    assert kc - band >= vl.SHARED_MARGIN_SHELLS, kc
    old = vl.decide(dict(ev, band_edge=dict(be, crossing_shell=kc, censored=None)))   # (margin only: VERSION 2)
    assert old["status"] == "verified", old["reasons"]
    new = vl.decide(dict(ev, band_edge=be))
    assert new["status"] == "unknown" and "band_edge_disagrees" in [r["code"] for r in new["reasons"]], (kc, be)
    kc, ev, be = _judge("genuine", 1.0, k0=12.0)
    assert kc - band >= vl.SHARED_MARGIN_SHELLS and vl.decide(dict(ev, band_edge=be))["status"] == "verified", (kc, be)


def test_a_noise_dip_of_the_band_edge_curve_does_not_decide_the_record():
    """The band-edge crossing ended at the first shell below 0.143, so on a curve lying along the threshold one
    shell's noise decided the half-set record: a refinement whose band-edge curve read 0.1464, 0.1349, 0.1455, 0.1479
    at shells 128 - 131 (standard error 0.015) and fell for good at 132 - the reported crossing - was "unknown"
    (crossing 128, 4 shells coarser; limit 2) beside siblings of the same history that were verified.
    fscset.robust_crossing passes over such a dip: at most DIP_MAX_SHELLS shells, measured to DIP_SE_MAX or better,
    their mean within DIP_Z standard errors of the threshold, the curve at or above it again after them. Anything
    else ends the curve as before: a run of shells below (a second refinement of that chain: four shells at 0.125 -
    0.129, 3 shells coarser than reported - still unknown), a deep dip, a dip measured too poorly to tell (small masks:
    where a leak's noise reaches the threshold), a curve that is at zero past the band (a leak)."""
    from celeris import fscset
    def cross(first, vals, se):
        ks = list(range(first, first + len(vals)))
        return fscset.robust_crossing(ks, dict(zip(ks, vals)), dict(zip(ks, [se] * len(ks))))
    plateau = [0.1794, 0.1754, 0.1464, 0.1349, 0.1455, 0.1479, 0.1125, 0.0952, 0.0816, 0.0645]
    assert cross(126, plateau, 0.0154) == (131, [129])
    assert cross(126, plateau, 0.05) == (128, [])                       # measured too poorly to call it noise
    deep = list(plateau)
    deep[3] = 0.09
    assert cross(126, deep, 0.0154) == (128, [])                        # 3.4 standard errors under the threshold
    run = [0.2143, 0.1967, 0.1483, 0.1251, 0.1273, 0.129, 0.1201, 0.0979, 0.075]
    assert cross(131, run, 0.0144) == (133, [])                         # below for good: no dip
    two = [0.20, 0.16, 0.139, 0.137, 0.15, 0.16, 0.10, 0.05, 0.02]
    assert cross(40, two, 0.012) == (45, [42, 43])
    assert cross(40, [0.20, 0.16, 0.139, 0.137, 0.139, 0.16, 0.10, 0.05, 0.02], 0.012) == (41, [])   # three shells
    leak = [0.9, 0.8, 0.5, 0.01, 0.16, -0.02, 0.15, 0.03, 0.0]
    assert cross(10, leak, 0.012) == (12, []) and cross(10, leak, 0.2) == (12, [])
    assert cross(10, [0.1, 0.2, 0.3], 0.01) == (None, [])               # the first shell below: no initial run
    # the record: verified with the dip passed over, unknown with the strict crossing; a leak stays unknown
    box_a, k_rep = 398.25, 132
    ev = dict(job="013", fresh=True, resolution_a=box_a / k_rep, box_a=box_a, shared=[(8.0, "start")])
    strict = dict(reported_shell=k_rep, crossing_shell=128, censored=None)
    old = vl.decide(dict(ev, band_edge=strict))
    assert old["status"] == "unknown" and "band_edge_disagrees" in [r["code"] for r in old["reasons"]]
    new = vl.decide(dict(ev, band_edge=dict(strict, crossing_robust_shell=131, bridged=[129])))
    assert "band_edge_disagrees" not in [r["code"] for r in new["reasons"]], new["reasons"]
    assert any("shell 131" in c["text"] for c in new["checks"]), new["checks"]
    far = vl.decide(dict(ev, band_edge=dict(strict, crossing_robust_shell=128, bridged=[])))
    assert "band_edge_disagrees" in [r["code"] for r in far["reasons"]]
    # on maps: a leak's band-edge curve is not carried past the band by the rule (crossing as before: at the band)
    kc, ev2, be = _judge("leak", 0.3, r=18, w=4)
    assert be["crossing_robust_shell"] == be["crossing_shell"] and be["bridged"] == [] and len(be["se"]) == len(be["fsc"])


def test_a_helical_refinement_is_at_most_unknown(tmp_path):
    """The helical screw average carries content common to both halves past a band edge (binned TMV, content past 8 A
    removed in every image: C1 halves uncorrelated past the cut, helical halves 0.04-0.18 two shells past it; the record
    said verified every time). A helical refinement whose checks otherwise all pass is unknown with that reason, its
    checks kept; compromised stays compromised; a C1 child of its poses is judged on its own FSC; old records keep what
    they said."""
    p = Project(str(tmp_path / "prj"))
    lim = vl.align_limit_a(360.0, 12.0)
    lock = dict(iters=8, declared_res_a=12.0, passes=9, finest_align_a=round(lim, 2), final_joined=False)
    leaks = dict(particles=0, filaments=0, filaments_checked=40, touching=0)
    ev = dict(resolution_a=3.5, box_a=360.0, fresh=True, lock=lock, band_edge=_be(360.0, 3.5))
    plain = vl.decide(dict(ev, job="h0", leaks=leaks))
    assert plain["status"] == "verified"                    # what it said before
    j = p.new_job("Refine3D", dict(sym="C1", helical_rise_a=1.4), [], "hel")
    summ = dict(resolution_solvent_mask_a=3.5, band_edge=_be(360.0, 3.5))
    vl.attach(p, j, summ, extra=vl.helical_reasons(), **dict(ev, band_edge=_be(360.0, 3.5)), **QUIET)
    rec = summ["validation"]
    assert rec["status"] == "unknown" and rec["summary"] == vl.HELICAL_SCREW_TEXT and rec["version"] == vl.VERSION >= 4
    assert "helical_screw_shared" in _codes(rec) and "independent_after_lock" in {c["code"] for c in rec["checks"]}
    assert "read the map-model FSC" in vl.report_line(summ)
    bad = vl.decide(dict(ev, job="h1", lock=dict(lock, final_joined=True), extra=vl.helical_reasons()))
    assert bad["status"] == "compromised"
    child = vl.decide(dict(job="c1", resolution_a=3.6, box_a=360.0, parent_kind="record", parent=rec, parent_job="hel",
                           split="kept", own_half_start=True, band_edge=_be(360.0, 3.6)))
    assert "helical_screw_shared" not in _codes(child)
    # both helical refinements (Refine3D, HeteroRefine with helical classes) add it to their record
    import inspect
    from celeris import jobs_hetero, jobs_refine3d
    src = inspect.getsource(jobs_refine3d) + inspect.getsource(jobs_hetero)     # (split: their code moved there)
    assert "vl.helical_reasons() if hel is not None" in src and "vl.helical_reasons() if hel_info is not None" in src


def test_tomopick_parent_kind_follows_its_mode(tmp_path):
    """Only a template-matching TomoPick aligned its picks to one reference: template -> "template",
    a RELION particles.star -> "import", blob / spheres / annotations / learned / filament -> "none" (no reference
    behind their poses)."""
    p = Project(str(tmp_path / "prj"))
    want = dict(template="template", star="import", blob="none", spheres="none", annotations="none", learned="none",
                filament="none")
    for mode, kind in want.items():
        j = p.new_job("TomoPick", dict(mode=mode), [], mode)
        assert vl.parent_of(p, j)[0] == kind, mode
    old = p.new_job("TomoPick", dict(), [], "nomode")            # a job without the mode in its params: the default
    assert vl.parent_of(p, old)[0] == "template"


@pytest.mark.parametrize("status", ["verified", "unknown", "compromised"])
def test_poses_of_a_polish_carry_their_refinements_record(tmp_path, status):
    """A Reconstruct at a Polish's poses (warp / joint_rounds: jobinputs.polish_poses) takes the record of the
    refinement the Polish was made from - the half sets are its - with a note that the poses are the Polish's."""
    p = Project(str(tmp_path / "prj"))
    r = p.new_job("Refine3D", dict(sym="C1"), [], "r")
    bad = {"verified": [], "unknown": [vl._reason("one_half_resplit", "unknown", "one half")],
           "compromised": [vl._reason("split_leak", "compromised", "a particle in both halves")]}[status]
    p.set_status(r, "finished", dict(resolution_a=3.0, validation=_parent(status, bad, job=r.name)))
    pol = p.new_job("Polish", dict(refine=r.id, particles=r.id, warp=True, joint_rounds=2), [r], "pol")
    kind, rec, name, res = vl.parent_of(p, pol.id)
    assert (kind, name, res) == ("record", r.name, 3.0) and rec["status"] == status
    child = p.new_job("Reconstruct", dict(particles=pol.id, poses=pol.id), [pol], "rec")
    ev = vl.evidence(p, child, resolution_a=3.0, box_a=300.0, qj=pol.id, fixed=True)
    out = vl.decide(dict(ev, band_edge=_be(300.0, 3.0)))
    assert out["status"] == status, out
    note = next(x for x in out["reasons"] if x["code"] == "poses_from_polish")
    assert note["status"] == "note" and "joint fit" in note["text"] and r.name in note["text"]
    assert "parent_no_record" not in _codes(out)


# ------------------------------------------------- what the run's own references share (refine_particles' RefShare)
def _ref_case(n=40, mask_of="own", weight=True, seed=0):
    """Two half maps = one low-resolution map (shells <= 5, shared) + independent noise, at box n; their references
    as refine_particles makes them: FSC-weighted (shells past the shared band zeroed: their FSC is ~0), then masked -
    by one mask of the halves' average (shared) or each by a mask of its own half. Returns RefShare's result."""
    g = torch.Generator().manual_seed(seed)
    k = ab.kgrid3(n, torch.device("cpu"))
    low = torch.fft.irfftn(torch.fft.rfftn(torch.randn(n, n, n, generator=g)) * (k <= 5), s=(n, n, n))
    low = low / low.std()
    halves = [low + 0.7 * torch.randn(n, n, n, generator=g) for _ in range(2)]
    c = torch.arange(n) - n // 2
    r = torch.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2).float()
    sphere = (r < 0.3 * n).float()

    def mask_of_(x):            # a thresholded, smoothed map inside the sphere (auto_mask's shape)
        xs = torch.fft.irfftn(torch.fft.rfftn(x) * (k <= 4), s=(n, n, n)) * sphere
        return (xs > xs[sphere > 0].mean()).float()
    masks = [mask_of_(0.5 * (halves[0] + halves[1]))] * 2 if mask_of == "shared" else [mask_of_(h) for h in halves]
    rs = ab.RefShare(n, n // 2 - 1, torch.device("cpu"))
    for h, m in zip(halves, masks):
        ref = torch.fft.irfftn(torch.fft.rfftn(h) * (k <= 6), s=(n, n, n)) if weight else h
        rs.add(ref * m, h, m)
    return rs.result()


def test_references_sharing_content_their_halves_do_not_are_found():
    """Halves sharing only shells <= 5, their references FSC-weighted to shell 6 and masked by one mask of the halves'
    average: past the shared band the references agree (the mask spreads the shared shells and carries the average)
    while the masked halves do not - those shells are flagged; references that are the halves in their own masks: none."""
    shared = _ref_case(mask_of="shared")
    shells = vl.ref_shared_shells(shared["f_ref"], shared["f_half"], shared["n_eff"])
    assert shells and max(shells) > 8, (shells, np.round(shared["f_ref"][:14], 2), np.round(shared["f_half"][:14], 2))
    same = _ref_case(mask_of="own", weight=False)
    assert vl.ref_shared_shells(same["f_ref"], same["f_half"], same["n_eff"]) == []


def test_ref_shared_shells_margin():
    """An excess counts past REF_SHARE_Z standard errors of the difference of two FSCs (sqrt(2 / n_eff)); below it,
    or a deficit, does not. NaN shells are 0."""
    n_eff = np.full(20, 800.0)                  # sd of the difference 0.05
    f_half = np.zeros(20)
    f_ref = np.zeros(20)
    f_ref[5], f_ref[8], f_ref[11] = 0.19, 0.21, -0.5        # 3.8 sd, 4.2 sd, a deficit
    f_ref[0] = 1.0                                          # shell 0 (the mean) never counts
    assert vl.ref_shared_shells(f_ref, f_half, n_eff) == [8]
    f_half[8] = np.nan
    assert vl.ref_shared_shells(f_ref, f_half, n_eff) == [8]
    assert vl.ref_shared_shells(f_ref, f_half, n_eff, z=3.0) == [5, 8]
    # pure-noise particles from a 30 A start (a 243 A box, shells 11 - 15 of iteration 1): references 0.39 - 0.63,
    # their halves in the sphere -0.04 - 0.13
    fr = [1.0] * 11 + [0.39, 0.44, 0.61, 0.63, 0.51]
    fh = [1.0] * 11 + [0.13, 0.02, -0.035, -0.017, 0.016]
    ne = [2 * np.pi * k ** 2 * 0.25 for k in range(16)]     # half-spectrum shells x the sphere's 25 % of the box
    got = vl.ref_shared_shells(fr, fh, ne)
    assert {13, 14, 15} <= set(got) and max(got) == 15 and min(got) >= 11, got


def test_the_runs_shared_band_holds_the_record_at_unknown():
    """run_shared: the finest shell any iteration flagged becomes a shared band of the record; a crossing within
    SHARED_MARGIN_SHELLS of it is not verified (pure-noise C4 particles from a 30 A start read 8.1 A 'verified' at a
    243 A box, the start's band ending at shell 12), one well past it still is."""
    entries = [dict(call=1, it=1, model=1, shells=[11, 12, 13]), dict(call=1, it=6, model=1, shells=[20, 27]),
               dict(call=1, it=7, model=2, shells=[40])]
    sh = vl.run_shared(entries, 243.0)
    assert len(sh) == 1 and abs(sh[0][0] - 243.0 / 40) < 1e-9 and "iteration 7" in sh[0][1]
    assert abs(vl.run_shared(entries, 243.0, model=1)[0][0] - 243.0 / 27) < 1e-9
    assert vl.run_shared([dict(it=1, model=1, shells=[])], 243.0) == [] and vl.run_shared(None, 243.0) == []
    start = [(vl.align_limit_a(243.0, 30.0), "both halves started from one map")]
    ev = dict(job="006_refine3d", resolution_a=8.1, box_a=243.0, fresh=True, band_edge=_be(243.0, 8.1))
    assert vl.decide(dict(ev, shared=start))["status"] == "verified"
    out = vl.decide(dict(ev, shared=start + vl.run_shared(entries, 243.0, model=1)))
    assert out["status"] == "unknown" and "fsc_near_shared_band" in _codes(out), out
    assert out["shared_reference_a"] == round(243.0 / 27, 2)
    far = dict(ev, resolution_a=4.0, band_edge=_be(243.0, 4.0))
    assert vl.decide(dict(far, shared=start + vl.run_shared(entries, 243.0, model=1)))["status"] == "verified"


def test_refinement_jobs_measure_the_runs_shared_band(monkeypatch):
    """refine_particles' references-vs-halves entries reach the summary (refinecore.ref_shared_summary: every call since
    run_shared_reset) but not the half-set record while validation.REF_SHARE_APPLIED is off (it did not separate pure
    noise from real data); switched on, half_start_record adds the run's band and run_shared(last=True) reads the
    last call only."""
    from celeris import refinecore as rc
    rc.run_shared_reset()
    start = [(vl.align_limit_a(243.0, 30.0, 128), "both halves started from one map")]
    assert rc.half_start_record("map", 30.0, 243.0, 128)["shared"] == start and rc.ref_shared_summary(243.0) is None
    monkeypatch.setattr(ab.refine_particles, "ref_shared_runs",
                        [dict(call=3, it=1, model=1, k_top=14, shells=[]), dict(call=3, it=2, model=1, k_top=16,
                                                                                 shells=[14, 15])], raising=False)
    monkeypatch.setattr(ab.refine_particles, "last_ref_shared", [dict(call=4, it=1, model=1, shells=[12])],
                        raising=False)
    sm = rc.ref_shared_summary(243.0)
    assert sm["finest_shell"] == 15 and sm["finest_a"] == round(243.0 / 15, 2) and len(sm["iterations"]) == 2
    assert not vl.REF_SHARE_APPLIED and rc.half_start_record("map", 30.0, 243.0, 128)["shared"] == start
    monkeypatch.setattr(vl, "REF_SHARE_APPLIED", True)
    got = rc.half_start_record("half maps", 30.0, 243.0, 128)
    assert got["own_half_start"] and [round(a, 3) for a, _ in got["shared"]] == [round(243.0 / 15, 3)]
    assert [round(a, 3) for a, _ in rc.run_shared(243.0, last=True)] == [round(243.0 / 12, 3)]
