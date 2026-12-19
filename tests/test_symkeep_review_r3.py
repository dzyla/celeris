# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reproducers for the symmetry frame (CPU, CELERIS_DEVICE=cpu)."""
import torch

from celeris import abinitio as ab, jobs_refine3d as jr, symalign


def _noise16():
    return torch.randn((16, 16, 16), generator=torch.Generator().manual_seed(4))


# R1. The weak-D1 spin convention lives in symalign.sym_frame itself, so every caller gets it, not only the Refine3D
# retry that records a weak frame. Without the change this map turns 110.38 deg; with it 85.20 deg.
DEV_D1_DEG = 110.377


def test_initial_model_d1_intermediate_turns_as_on_dev(monkeypatch):
    """sgd3d._symmetric_start (InitialModel, Refine3D from particles) has no weak-frame record and no retry, yet it
    now applies the new D1 turn to the C1 map it continues from."""
    from celeris import sgd3d as sg
    from types import SimpleNamespace
    v1 = _noise16()

    class Map:
        b = 16
        halves = None

        def real(self):
            return v1

    def first(clf, idx, sym, rs, seed, **kw):
        sg._best_of_starts.last = {}
        return Map()

    seen = {}

    def grow(clf, idx, sym, rs, seed, init=None, **kw):
        seen["init"] = init
        return Map()
    monkeypatch.setattr(sg, "_best_of_starts", first)
    sg._best_of_starts.last = None
    monkeypatch.setattr(sg, "sgd_from_random", grow)
    monkeypatch.setattr(sg, "schedule", lambda *a, **k: (30.0, 12.0))
    real_frame = symalign.sym_frame

    def spy(*a, **k):
        R, info = real_frame(*a, **k)
        seen["R"] = R
        return R, info
    monkeypatch.setattr(symalign, "sym_frame", spy)
    clf = SimpleNamespace(p=SimpleNamespace(diameter_a=40.0), box_a=64.0, bmax=16, dev="cpu")
    sg._symmetric_start(clf, torch.arange(32), "D1", sg.RandomStart(sym_fallback=False), 0, log=lambda *_: None)
    assert abs(symalign._angle(seen["R"]) - DEV_D1_DEG) < 0.05, symalign._angle(seen["R"])


def test_sym_frame_default_call_keeps_dev_d1_turn():
    """Refine3D with symmetry_check off applies sym_frame's R directly (jobs_refine3d.py:3056-3064: no gate, no
    retry, no record): the default call must give the earlier code's frame; only the retry should opt into the new turn."""
    R, info = symalign.sym_frame(_noise16(), 4., "D1", log=lambda *_: None)
    assert not symalign.holds(info) and not info["kept_frame"]
    assert abs(symalign._angle(R) - DEV_D1_DEG) < 0.05, symalign._angle(R)


# B1. A continuation that takes the weak refinement's poses but a map derived from it as reference (here its
# Sharpen job) imposes the same group in the same weak frame without a search, but loses the warning: the call site
# (jobs_refine3d.py:3386-3387) passes rj = map_job(reference) = the Sharpen job, whose summary has no frame record.
def test_continuation_from_a_sharpened_weak_map_keeps_the_warning(tmp_path):
    from celeris.project import Project
    p = Project(str(tmp_path / "sharp"))
    parent = p.new_job("Refine3D", dict(sym="D2"), [], "weak")
    info = dict(scores_raw=dict(n_fold=0.957, control=0.5, two_fold=0.575, two_fold_median=0.524))
    w = symalign.frame_warning(info, "D2", after_c1=True)
    p.set_status(parent, "finished", dict(symmetry_frame=dict(sym="D2", applied="D2", warning=w,
                                                              after_c1=dict(info, holds=False)), warnings=[w]))
    sharp = p.new_job("Sharpen", dict(refine=parent.id), [parent], "sharp")
    p.set_status(sharp, "finished", dict(resolution_a=6.0))
    summ = dict(symmetry_frame=None, warnings=[])
    jr._inherit_weak_frame(p, jr.map_job(p, sharp.id), summ)
    assert any("0.575" in x for x in summ["warnings"]), summ


# Round-3 fixes: the warning follows through derived jobs, from InitialModel to its Refine3D and onto the Live card -
# display / record only (weak_frame and weak_moves, which decide every changed computation, never see the additions).
def _weak_parent(p, label="weak"):
    parent = p.new_job("Refine3D", dict(sym="D2"), [], label)
    info = dict(scores_raw=dict(n_fold=0.957, control=0.5, two_fold=0.575, two_fold_median=0.524))
    w = symalign.frame_warning(info, "D2", after_c1=True)
    p.set_status(parent, "finished", dict(sym="D2", symmetry_frame=dict(sym="D2", applied="D2", warning=w,
                                                                        after_c1=dict(info, holds=False)),
                                          warnings=[w]))
    return parent


def test_continuation_finds_the_warning_on_its_poses_job(tmp_path):
    from celeris.project import Project
    p = Project(str(tmp_path / "poses"))
    parent = _weak_parent(p)
    ref = p.new_job("ImportMap", dict(sym="D2"), [], "map")
    p.set_status(ref, "finished", dict(sym="D2"))
    summ = dict(symmetry_frame=None, warnings=["other"])
    jr._inherit_weak_frame(p, [ref, parent], summ)
    assert summ["inherited_symmetry_frame"]["source_job"] == parent.name
    assert summ["warnings"][0].startswith(f"From {parent.name}.") and summ["warnings"][1] == "other"


def test_reconstruct_through_a_polish_finds_the_refinement(tmp_path):
    from celeris.project import Project
    p = Project(str(tmp_path / "polish"))
    parent = _weak_parent(p)
    pol = p.new_job("Polish", dict(refine=parent.id), [parent], "pol")
    p.set_status(pol, "finished", {})
    assert jr._weak_source(p, pol)[0].id == parent.id
    plain = p.new_job("Refine3D", dict(sym="D2"), [], "strong")
    p.set_status(plain, "finished", dict(sym="D2", symmetry_frame=dict(sym="D2", holds=True)))
    assert jr._weak_source(p, plain) == (None, None)


def test_initial_model_warning_is_carried_for_display_only(tmp_path):
    from celeris.project import Project
    p = Project(str(tmp_path / "im"))
    im = p.new_job("InitialModel", dict(sym="D2"), [], "im")
    w = "D2 frame check after the C1 trial: perpendicular 2-fold 0.575 below its cutoff."
    p.set_status(im, "finished", dict(sym="D2", starts=dict(frame_warning=w), warnings=[w]))
    summ = dict(symmetry_frame=None, warnings=[])
    jr._inherit_weak_frame(p, [im], summ)
    assert summ["initial_model_frame"] == dict(source_job=im.name, warning=w)
    assert summ["warnings"] == [f"From {im.name}. {w}"]
    # nothing that depends on a weak frame sees it: no transform, no Live reference drop, no mask replay
    assert symalign.weak_frame(summ) is None and symalign.weak_moves(summ) == []
    # a Refine3D continuing that Refine3D in the same group repeats it, still naming the InitialModel
    r1 = p.new_job("Refine3D", dict(sym="D2"), [im], "r1")
    p.set_status(r1, "finished", dict(summ, sym="D2"))
    again = dict(symmetry_frame=None, warnings=[])
    jr._inherit_weak_frame(p, [r1], again)
    assert again["warnings"] == [f"From {im.name}. {w}"]
    # a strong InitialModel gives nothing
    ok = p.new_job("InitialModel", dict(sym="D2"), [], "ok")
    p.set_status(ok, "finished", dict(sym="D2", starts={}))
    none = dict(symmetry_frame=None, warnings=[])
    jr._inherit_weak_frame(p, [ok], none)
    assert none == dict(symmetry_frame=None, warnings=[])


def test_frame_warning_of_for_the_live_card():
    w = "the warning"
    assert symalign.frame_warning_of(dict(symmetry_frame=dict(warning=w, after_c1=dict(holds=False)))) == w
    assert symalign.frame_warning_of(dict(inherited_symmetry_frame=dict(warning=w, source_job="007_x"))) == \
        f"From 007_x. {w}"
    assert symalign.frame_warning_of(dict(initial_model_frame=dict(warning=w, source_job="003_im"))) == \
        f"From 003_im. {w}"
    assert symalign.frame_warning_of(dict(start_check=dict(chosen="particles", starts=dict(frame_warning=w)))) == w
    for strong in ({}, dict(symmetry_frame=dict(holds=True)), dict(symmetry_frame=dict(applied="C1", warning=w)),
                   dict(start_check=dict(chosen="classes", starts=dict(frame_warning=w)))):
        assert symalign.frame_warning_of(strong) is None, strong


def test_live_card_shows_the_weak_frame_warning(tmp_path):
    from celeris import livesession as live
    from celeris.project import Project
    p = Project(str(tmp_path / "card"))
    parent = _weak_parent(p)
    im = p.new_job("InitialModel", dict(sym="D2"), [], "im")
    p.set_status(im, "finished", dict(sym="D2", starts=dict(frame_warning="ab initio weak")))
    live.set_stage(p, "abinitio", job=im.id, state="running")
    live.set_stage(p, "refine", job=parent.id, state="running")
    rows = {r["stage"]: r for r in live.status(p)["stages"]}
    assert rows["abinitio"]["warn"] == "ab initio weak"
    assert "0.575" in rows["refine"]["warn"]


def test_fixed_mask_survives_an_unreadable_parent_summary(tmp_path):
    from celeris.project import Project
    p = Project(str(tmp_path / "corrupt"))
    mask = p.new_job("MaskCreate", {}, [], "fixed")
    m = torch.zeros((16,) * 3)
    m[4:12, 4:12, 4:12] = 1
    ab._save_mrc(mask.out("mask.mrc"), m, 4.)
    p.set_status(mask, "finished", {})
    parent = p.new_job("Refine3D", dict(sym="D2", mask=str(mask.id)), [], "parent")
    ab._save_mrc(parent.out("map.mrc"), torch.ones((16,) * 3), 4.)
    p.set_status(parent, "finished", dict(sym="D2"))
    with open(parent.path + "/summary.json", "w") as f:
        f.write("{not json")
    used = jr.solvent_mask_arg(p, str(mask.id), 16, 4., [], 8., 48., like=p.job(parent.id), log=lambda *_: None)
    torch.testing.assert_close(used, m)
