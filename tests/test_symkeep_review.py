# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Independent CPU reproducers for the symmetry-retention review. Run with CELERIS_DEVICE=cpu."""
import math

import pytest
import torch

from celeris import abinitio as ab, jobs_refine3d as jr, symalign


def _weak():
    return dict(scores_raw=dict(n_fold=0.957, control=0.500, two_fold=0.575, two_fold_median=0.524),
                scores={"C2 about its axis": 0.957, "control: 75 deg about it": 0.500,
                        "2-fold perpendicular": 0.575, "2-fold perpendicular, median over directions": 0.524})


@pytest.mark.parametrize("after_c1", [True, False])
def test_weak_axis_warning_reports_measurements_without_diagnosing_structure(after_c1):
    info = _weak()
    assert symalign.failed_axes(info) == ["2-fold"]
    text = symalign.frame_warning(info, "D2", after_c1=after_c1)
    assert all(str(x) in text for x in info["scores"].values())
    assert "perpendicular" in text and "0.643" in text and "median" in text
    assert ("two C1 iterations" in text) == after_c1
    assert "probably not the right structure" not in text and "shows no D2 symmetry" not in text, text


def test_second_search_decision_is_reproducible_from_saved_scores(monkeypatch):
    # 0.6249 fails the 0.625 cutoff, but the rounded score passes it.
    info = dict(scores_raw=dict(n_fold=0.6249, control=0.5),
                scores={"C3 about its axis": 0.625, "control: 50 deg about it": 0.5},
                kept_frame=True, rotation=torch.eye(3).tolist(), rotation_deg=0., axis_from_box_z_deg=0.)
    monkeypatch.setattr(symalign, "sym_frame", lambda *a, **k: (torch.eye(3), info))
    v = torch.ones(8, 8, 8)
    class Half:
        def real(self):
            return v
    frame = {}
    jr._symmetry_fallback(lambda init, A, t, *_: ([v], A, t, None, None, None, [[Half(), Half()]]),
                          v, torch.eye(3)[None], torch.zeros(1, 2), None, dict(sym="C3"), 2., "C3",
                          frame, [], lambda *_: None, centre=False)
    second = frame["after_c1"]
    assert not second["holds"]
    assert symalign.holds(second) == second["holds"], second


@pytest.fixture
def live_rounds(tmp_path, monkeypatch, request):
    """Drive two real small Live rounds. Prescribe a weak frame and make the second result win."""
    from test_refine_maps_review import _imported
    p, poses, images = _imported(tmp_path, "live")
    ref = p.new_job("ImportMap", dict(sym="C1"), [], "start")
    z, y, x = torch.meshgrid(*[torch.arange(-12, 12).float()] * 3, indexing="ij")
    v = torch.exp(-((x - 3)**2 + y**2 + z**2) / 12)
    ab._save_mrc(ref.out("map.mrc"), v, 4.)
    p.set_status(ref, "finished", dict(sym="C1"))
    mask = p.new_job("MaskCreate", dict(map=ref.id), [ref], "fixed")
    ab._save_mrc(mask.out("mask.mrc"), ((x / 9)**2 + (y / 5)**2 + (z / 7)**2 < 1).float(), 4.)
    p.set_status(mask, "finished", {})
    scenario = getattr(request, "param", None)
    file_start = scenario is True
    s = jr.Refine3DSettings(sym="D2", n_iter=1, max_res_a=8., res_start_a=16., local_reg=False,
                            reference_map=str(ref.find("map.mrc")) if file_start else "", mask=str(mask.id),
                            insertion="best", rescue_frac=0., sharpen=False, local_res=False, scratch="off")
    job = jr.refine3d_job(p, images, poses, ref, s)
    p.update_params(job, live=True, live_round=dict(select=1, particles=images.id), live_end=True)
    p.set_status(p.job(job.id), "running", {})
    R = symalign._rotmat(torch.tensor([[0., 0., 1.]]), math.pi / 6)[0]
    def search(*a, **kw):
        return R, dict(_weak(), kept_frame=False, rotation=R.tolist(), rotation_deg=30., axis_from_box_z_deg=0.)
    monkeypatch.setattr(symalign, "sym_frame", search)
    monkeypatch.setattr(symalign, "symmetry_centre", lambda *a, **kw: (torch.zeros(3), dict(moved=False)))
    monkeypatch.setattr(jr, "refinement_report", lambda *a, **kw: dict(directional_fsc={"measured": False}))
    actual = jr._refine3d_round
    rounds, masks = [], []
    def run(*a, **kw):
        out = actual(*a, **kw)
        masks.append(torch.tensor(jr.read_mrc(job.find("mask.mrc"))[0]))
        out["resolution_a"] = 12. - len(rounds)
        rounds.append(out)
        if len(rounds) == 1:
            out["warnings"].append("unrelated first-round warning")
        if len(rounds) == 2 and scenario in ("rollback", "confirmed"):
            # A measured compatible frame supersedes the original evidence only if this round wins.
            out["symmetry_frame"] = dict(sym="D2", holds=True, kept_frame=True)
            if scenario == "rollback":
                out["resolution_a"] = 14.
                ab._save_mrc(job.find("mask.mrc"), torch.zeros_like(masks[0]), 4.)
        if len(rounds) < (3 if scenario == "rollback" else 2):
            p.update_params(p.job(job.id), live_round=dict(select=len(rounds) + 1, particles=images.id))
        return out
    monkeypatch.setattr(jr, "_refine3d_round", run)
    out = jr._live_refine3d(p, p.job(job.id), lambda *_: None)
    assert out["live"]["best_round"] == len(rounds) and rounds[0]["symmetry_frame"]["after_c1"]["holds"] is False
    assert "unrelated first-round warning" not in out.get("warnings", [])
    return rounds, masks, out


def test_live_keeps_the_warning_when_the_next_round_wins(live_rounds):
    rounds, _, out = live_rounds
    assert rounds[1]["start"] == "half maps" and out["sym"] == "D2"
    assert any("D2" in w and "0.575" in w for w in rounds[0]["warnings"])
    assert any("D2" in w and "0.575" in w for w in out.get("warnings", [])), out.get("warnings")
    assert out["symmetry_frame"]["source_round"] == 1
    assert out["symmetry_frame"]["after_c1"] == rounds[0]["symmetry_frame"]["after_c1"]
    assert out["live"]["history"][0]["symmetry_frame"]["after_c1"]["scores_raw"] == _weak()["scores_raw"]


@pytest.mark.parametrize("live_rounds", ["rollback"], indirect=True)
def test_live_rollback_restores_mask_and_warning(live_rounds):
    rounds, masks, out = live_rounds
    assert out["live"]["history"][1]["worse"] and rounds[2]["start"] == "half maps"
    torch.testing.assert_close(masks[2], masks[0])
    assert any("Round 1" in w and "0.575" in w for w in out["warnings"])


@pytest.mark.parametrize("live_rounds", ["confirmed"], indirect=True)
def test_live_fresh_check_supersedes_a_weak_frame(live_rounds):
    _, _, out = live_rounds
    assert out["symmetry_frame"] == dict(sym="D2", holds=True, kept_frame=True)   # (a strong record as the earlier code wrote it)
    assert "symmetry_frame" not in out["live"]["history"][1]
    assert not any("0.575" in w for w in out.get("warnings", []))


def test_live_keeps_a_fixed_mask_in_the_rotated_frame(live_rounds):
    rounds, masks, _ = live_rounds
    assert rounds[1]["start"] == "half maps"
    torch.testing.assert_close(masks[1], masks[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("live_rounds", [True], indirect=True)
def test_live_reference_file_only_starts_the_first_round(live_rounds):
    rounds, _, _ = live_rounds
    assert rounds[0]["start"] == "one map"
    assert rounds[1]["start"] == "half maps", rounds[1]["validation"]["start"]


@pytest.mark.parametrize("shift", [0, 2])
def test_chain_measures_the_starting_mask_in_each_rounds_frame(tmp_path, monkeypatch, shift):
    """A C1 -> D2 chain. Isolate the mask the chain passes to corrected_masked_fsc."""
    from celeris import refinechain as chain
    from celeris.project import Project
    p = Project(str(tmp_path / "chain"))
    start = p.new_job("Refine3D", dict(sym="C1"), [], "start")
    child = p.new_job("Refine3D", dict(sym="D2"), [start], "turned")
    R = symalign._rotmat(torch.tensor([[0., 0., 1.]]), math.pi / 6)[0]
    z, y, x = torch.meshgrid(*[torch.arange(-12, 12).float()] * 3, indexing="ij")
    m = ((x / 9)**2 + (y / 5)**2 + (z / 7)**2 < 1).float()
    moved = torch.roll(m, (-shift // 2, shift // 2), (1, 2))
    turned = symalign.apply_frame(moved, torch.eye(3)[None], R)[0]
    for j, mask in ((start, m), (child, turned)):
        for f in ("mask", "half1_unfil", "half2_unfil"):
            ab._save_mrc(j.out(f + ".mrc"), mask, 2.)
    p.set_status(start, "finished", dict(sym="C1", resolution_a=8.))
    p.set_status(child, "finished", dict(sym="D2", resolution_a=8., symmetry_frame=dict(
        sym="D2", applied="D2", rotation=R.tolist(), rotation_deg=30., kept_frame=False,
        centre=dict(applied_a=[-shift, 0, 0]), after_c1=dict(holds=False, centre=dict(applied_a=[0, shift, 0])))))
    s = chain.RefineChainSettings(sym="D2", rounds=1, ctf=False, polish=False, attribute=False)
    job = chain.refine_chain_job(p, start, s)
    monkeypatch.setattr(chain, "_child", lambda *args, **kw: child)
    monkeypatch.setattr(chain, "_figure", lambda *args: None)
    seen = []
    def capture(h1, h2, mask):
        seen.append(mask.cpu())
        return torch.linspace(1, 0, 13)
    monkeypatch.setattr(ab, "corrected_masked_fsc", capture)
    chain.run_refine_chain(p, job, log=lambda *_: None)
    torch.testing.assert_close(seen[0], m)
    torch.testing.assert_close(seen[1], turned)


def test_d1_frame_record_has_no_nonfinite_placeholder():
    import json
    v = torch.randn((12, 12, 12), generator=torch.Generator().manual_seed(3))
    _, info = symalign.sym_frame(v, 3., "D1", n_axes=32, log=lambda *_: None)
    jr._symmetry_gate(info, "D1", lambda *_: None)
    json.dumps(info, allow_nan=False)
    assert "75 deg" in info["note"] and "median" not in info["note"]


def test_cyclic_alternate_wins_warning_describes_which_start_was_checked(monkeypatch):
    from celeris import sgd3d as sg
    from test_sgd3d_fallback import _clf
    class Map:
        b = 8
        def __init__(self, alternate):
            self.alternate = alternate
        def real(self):
            return torch.zeros(self.b, self.b, self.b)
    def grow(clf, idx, sym, rs, seed, **kw):
        return Map(sym == "C8" and "init" not in kw)
    monkeypatch.setattr(sg, "sgd_from_random", grow)
    monkeypatch.setattr(sg, "_heldout_fit", lambda clf, held, v, *a, **k: float(v.alternate))
    monkeypatch.setattr(symalign, "sym_frame", lambda *a, **k: (
        torch.eye(3), dict(scores={"C8 about its axis": 0.931, "control: 19 deg about it": 0.930})))
    monkeypatch.setattr(sg._best_of_starts, "last", None)
    rs = sg.RandomStart(sym_fallback=True, n_starts=1, holdout=16)
    v = sg._symmetric_start(_clf(), torch.arange(64), "C8", rs, 0, log=lambda *_: None)
    rec = sg._best_of_starts.last
    assert v.alternate and rec["sym_fallback"]["kept"] == "fallback"
    warning = rec["frame_warning"]
    assert "0.931" in warning and "0.93" in warning
    assert "from the first round" in warning or "alternate" in warning or "other start" in warning, warning


def test_d1_uses_the_shortest_rotation_to_the_unoriented_twofold():
    # D1 fixes only x, so any extra spin about x leaves its operators unchanged.
    v = torch.randn((16, 16, 16), generator=torch.Generator().manual_seed(4))
    R, info = symalign.sym_frame(v, 4., "D1", log=lambda *_: None, weak_d1_spin=True)
    assert not info["kept_frame"] and not symalign.holds(info)
    shortest = math.degrees(math.acos(abs(float(R[0, 0]))))
    assert symalign._angle(R) == pytest.approx(shortest, abs=1e-3)


# Group 2. Keep compatibility checks separate from the weak-frame tests above.
def test_strong_d1_keeps_dev_frame():
    from test_symalign import _blob
    v = _blob(20, [(3, 4, 1), (3, -4, -1), (-3, 1, 5), (-3, -1, -5), (0, -3, 2), (0, 3, -2)], sig=1.)
    M = ab.euler_to_matrix(torch.tensor([23.]), torch.tensor([37.]), torch.tensor([71.]))[0]
    w = ab._rotate_volumes(v, M[None])[0]
    R, info = symalign.sym_frame(w, 4., "D1", n_axes=150, log=lambda *_: None)
    assert symalign.holds(info) and not info["kept_frame"]
    # the earlier code, same passing twofold and input orientation.
    assert symalign._angle(R) == pytest.approx(113.41, abs=0.05)


@pytest.mark.parametrize("frame", [None, dict(holds=True), dict(holds=False, after_c1=dict(holds=True))])
def test_unturned_continuation_uses_original_mask_on_finer_grid(tmp_path, frame):
    from celeris.project import Project
    p = Project(str(tmp_path / "grids"))
    mask = p.new_job("MaskCreate", {}, [], "fixed")
    z, y, x = torch.meshgrid(*[torch.arange(-16, 16).float()] * 3, indexing="ij")
    original = ((x / 11)**2 + (y / 7)**2 + (z / 9)**2 < 1).float()
    ab._save_mrc(mask.out("mask.mrc"), original, 2.)
    p.set_status(mask, "finished", {})
    ref = p.new_job("Refine3D", dict(sym="D2", mask=str(mask.id)), [mask], "coarse")
    coarse = torch.tensor(jr.mask_to_box(original, 2., 16, 4.))
    ab._save_mrc(ref.out("mask.mrc"), coarse, 4.)
    ab._save_mrc(ref.out("map.mrc"), coarse, 4.)
    p.set_status(ref, "finished", dict(sym="D2", symmetry_frame=frame))
    used = jr.solvent_mask_arg(p, str(mask.id), 32, 2., [], 8., 48., like=ref, log=lambda *_: None)
    torch.testing.assert_close(used, original)


@pytest.mark.parametrize("weak", [False, True])
def test_fixed_mask_job_name_and_id_continue_in_the_same_frame(tmp_path, weak):
    from celeris.project import Project
    p = Project(str(tmp_path / "aliases"))
    mask = p.new_job("MaskCreate", {}, [], "fixed")
    z, y, x = torch.meshgrid(*[torch.arange(-12, 12).float()] * 3, indexing="ij")
    m = ((x / 9)**2 + (y / 5)**2 + (z / 7)**2 < 1).float()
    ab._save_mrc(mask.out("mask.mrc"), m, 4.)
    p.set_status(mask, "finished", {})
    ref = p.new_job("Refine3D", dict(sym="D2", mask=str(mask.id)), [mask], "rotated")
    R = symalign._rotmat(torch.tensor([[0., 0., 1.]]), math.pi / 6)[0]
    turned = symalign.apply_frame(m, torch.eye(3)[None], R)[0]
    ab._save_mrc(ref.out("map.mrc"), turned, 4.)
    ab._save_mrc(ref.out("mask.mrc"), torch.roll(turned, 2, 1), 4.)    # (never read: the mask comes from its source)
    frame = dict(rotation=R.tolist(), kept_frame=False, holds=not weak)
    summ = dict(sym="D2", symmetry_frame=frame)
    if weak:
        frame.update(applied="D2", after_c1=dict(holds=False))
        summ["mask_transforms"] = symalign.weak_moves(summ)
        assert summ["mask_transforms"] == [([0., 0., 0.], R.tolist())]
    p.set_status(ref, "finished", summ)
    assert p.job(mask.name).id == mask.id
    used = jr.solvent_mask_arg(p, mask.name, 24, 4., [], 8., 48., like=ref, log=lambda *_: None)
    torch.testing.assert_close(used, turned if weak else m)


@pytest.mark.xfail(strict=True, reason="pre-existing and outside the weak-frame case: the Live stage passes reference and reference_map together")
@pytest.mark.parametrize("continuous", [True, False])
def test_live_stage_can_queue_the_external_file_start(tmp_path, continuous):
    from celeris import livesession as live
    from test_live_control import _session, _fake_ab
    from test_live_gate import _round
    from test_live_faults import _choice
    p, _, _, _, ex, _ = _session(tmp_path)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1)
    sel = _choice(p, c2, [1, 2], 1)
    initial = _fake_ab(p, sel)
    file = str(tmp_path / "original.mrc")
    ab._save_mrc(file, torch.ones(16, 16, 16), 2.)
    live.set_stage(p, "class2d", job=c2.id, state="running")
    live.set_stage(p, "abinitio", job=initial.id, state="running")
    live.set_stage(p, "select", job=sel.id, state="running", options=dict(rule="hand"))
    live.set_stage(p, "refine", state="running", options=dict(continuous=continuous, min_particles=10,
                                                             settings=dict(sym="D2", reference_map=file)))
    live._t_refine(live._Tick(p, lambda *_: None))
    first = p.job(live.load(p)["stages"]["refine"]["job"])
    assert first.params["reference_map"] == file and first.params["sym"] == "D2"


def test_chain_preserves_starting_frame_warning_if_no_child_rechecks(tmp_path, monkeypatch):
    from celeris import refinechain as chain
    from celeris.project import Project
    p = Project(str(tmp_path / "inherit"))
    start = p.new_job("Refine3D", dict(sym="D2"), [], "start")
    warning = symalign.frame_warning(_weak(), "D2", after_c1=True)
    frame = dict(sym="D2", warning=warning, after_c1=dict(_weak(), holds=False))
    p.set_status(start, "finished", dict(sym="D2", resolution_a=8., symmetry_frame=frame, warnings=[warning]))
    child = p.new_job("Refine3D", dict(sym="D2"), [start], "continued")
    p.set_status(child, "finished", dict(sym="D2", resolution_a=7., symmetry_frame=None))
    job = chain.refine_chain_job(p, start, chain.RefineChainSettings(rounds=1, ctf=False, polish=False, attribute=False))
    monkeypatch.setattr(chain, "_child", lambda *a, **kw: child)
    monkeypatch.setattr(chain, "_start_mask", lambda *a: {})
    monkeypatch.setattr(chain, "_figure", lambda *a: None)
    monkeypatch.setattr(chain, "_measure", lambda j, *a: dict(mean_fsc=.5 if j.id == start.id else .6, res_a=8.))
    out = chain.run_refine_chain(p, job, log=lambda *_: None)
    assert out["best_round"] == 1
    assert any("0.575" in w for w in out.get("warnings", [])), out.get("warnings")


def test_weak_tied_search_logs_the_choice_without_asserting_symmetry():
    lines = []
    _, f = symalign.sym_frame(torch.zeros((12,) * 3), 4., "D2", n_axes=32, log=lines.append)
    assert f["kept_frame"] and not symalign.holds(f)
    assert not any("map is in a D2 frame already" in line for line in lines), lines


@pytest.mark.xfail(strict=True, reason="pre-existing and outside the weak-frame case: a restart reads the active folder, not live/best")
def test_live_restart_reads_best_files_after_interrupted_round(tmp_path, monkeypatch):
    from pathlib import Path
    from celeris.project import Project
    p = Project(str(tmp_path / "restart"))
    images = p.new_job("Extract", {}, [], "images")
    p.set_status(images, "finished", {})
    j = p.new_job("Refine3D", dict(sym="D2", live=True, live_end=True, particles=images.id, mask="fixed.mrc",
                                  live_round=dict(select=2, particles=images.id)), [images], "live")
    frame = dict(sym="D2", source_round=1, warning=symalign.frame_warning(_weak(), "D2", after_c1=True))
    hist = [dict(round=1, select=1, resolution_a=8., symmetry_frame=frame)]
    p.set_status(j, "running", dict(live=dict(history=hist, best_round=1, rounds=1), symmetry_frame=frame,
                                    resolution_a=8., sym="D2"))
    good = torch.zeros((12,) * 3)
    good[6, 5, 7] = 1.
    ab._save_mrc(p.abs("fixed.mrc"), good, 2.)
    ab._save_mrc(j.out("mask.mrc"), good, 2.)
    jr._keep_round(j, str(Path(j.data_path) / "live" / "best"))
    # Another round wrote its mask, then died before committing a new best or rolling back.
    ab._save_mrc(j.find("mask.mrc"), torch.roll(good, 2, 1), 2.)
    def inspect(project, job, log, s, inputs, **kw):
        assert inputs[1].id == inputs[2].id == j.id
        torch.testing.assert_close(torch.tensor(jr.read_mrc(job.find("mask.mrc"))[0]), good)
        return dict(resolution_a=7., particles=10, directional_fsc=dict(measured=False))
    monkeypatch.setattr(jr, "_refine3d_round", inspect)
    jr._live_refine3d(p, p.job(j.id), log=lambda *_: None)


@pytest.mark.parametrize("check", ["shared_band", "frame_warning"])
def test_live_new_job_continuation_records_its_start(tmp_path, monkeypatch, check):
    """A same-group continuation starts each half from its own half map; its newcomers are searched against their own
    half set's half map (not the merged map, which the validation record would not say)."""
    from test_refine_maps_review import _imported
    p, poses, images = _imported(tmp_path, "new")
    tab = p.table(poses, "particles").read()
    parent = p.new_job("Refine3D", dict(particles=images.id, sym="D2"), [images], "parent")
    p.table(parent, "particles").write({k: v[:-10] for k, v in tab.items() if k != "movie"}, tab["movie"][:-10])
    g = torch.Generator().manual_seed(42)
    h1, h2 = [torch.randn((24,) * 3, generator=g) for _ in range(2)]
    for name, v in (("map", (h1 + h2) / 2), ("half1_unfil", h1), ("half2_unfil", h2)):
        ab._save_mrc(parent.out(name + ".mrc"), v, 4.)
    warning = "D2 frame check after two C1 iterations. The perpendicular 2-fold scored 0.575."
    frame = dict(sym="D2", applied="D2", warning=warning, after_c1=dict(_weak(), holds=False))
    p.update_params(parent, live_select=1)
    p.set_status(p.job(parent.id), "finished", dict(sym="D2", resolution_a=10., symmetry_frame=frame,
                                                   warnings=[warning], validation=dict(status="verified", reasons=[])))
    s = jr.Refine3DSettings(sym="D2", n_iter=1, max_res_a=8., res_start_a=16., local_reg=False,
                            search_new=True, insertion="best", rescue_frac=0., sharpen=False, local_res=False,
                            scratch="off", mask="none")
    j = jr.refine3d_job(p, images, parent, parent, s)
    p.update_params(j, live_select=2)
    seen = []
    search = jr._search_from_map
    def observe(clf, idx, t, vol, *a, **kw):
        seen.append((len(idx), torch.is_tensor(vol)))
        return search(clf, idx, t, vol, *a, **kw)
    monkeypatch.setattr(jr, "_search_from_map", observe)
    monkeypatch.setattr(jr, "refinement_report", lambda *a, **kw: {})
    out = jr._refine3d_round(p, p.job(j.id), log=lambda *_: None)
    assert out["start"] == "half maps" and seen
    results = p.table(j, "particles").read()
    added = set(tab["uid"][-10:])
    assert {h for uid, h in zip(results["uid"], results["half"]) if uid in added} == {0, 1}
    if check == "frame_warning":
        assert any("0.575" in w for w in out.get("warnings", [])), out.get("warnings")
    else:                   # (one search per half set, on that half's map: nothing shared to record)
        assert len(seen) == 2 and sum(n for n, _ in seen) == 10, seen
        assert out["newcomer_search"]["reference"] == "each half set's own half map", out.get("newcomer_search")


def test_attribution_uses_the_same_physical_mask_as_chain(tmp_path, monkeypatch):
    """The starting mask is planted as half 1 in each frame, so the two must coincide at the FSC call."""
    import test_wpe_interop
    from test_refine_maps_review import _imported
    from test_gainattr import _refine_job
    from celeris import gainattr as ga
    monkeypatch.setattr(test_wpe_interop, "PER", 16)
    p, poses, images = _imported(tmp_path, "gains")
    tab = p.table(poses, "particles").read()
    A = ab.euler_to_matrix(*(torch.tensor(tab[k]) for k in ("rot", "tilt", "psi"))).float()
    R = symalign._rotmat(torch.tensor([[0., 0., 1.]]), math.pi / 6)[0]
    z, y, x = torch.meshgrid(*[torch.arange(-24, 24).float()] * 3, indexing="ij")
    m = ((x / 15)**2 + (y / 7)**2 + (z / 10)**2 < 1).float()
    turned = symalign.apply_frame(m, A, R)[0]
    prev = None
    for group, rot, support in (("C1", torch.eye(3), m), ("D2", R, turned)):
        params = dict(particles=images.id, sym=group, poses=prev.id if prev else None)
        j = _refine_job(p, group, params, [images] + ([prev] if prev else []), tab["uid"], tab["movie"],
                        A @ rot, torch.zeros(len(A), 2), tab["half"])
        for name in ("half1_unfil", "half2_unfil", "mask"):
            ab._save_mrc(j.out(name + ".mrc"), support, 2.)
        frame = dict(rotation=R.tolist(), kept_frame=False, applied="D2", after_c1=dict(holds=False)) if prev else None
        p.set_status(j, "finished", dict(sym=group, resolution_a=8., symmetry_frame=frame))
        if prev is None:
            prev = j
    s = ga.AttributeGainsSettings(order="as_run", mask="start", max_res_a=4., groups=2, draws=1, scratch="off")
    job = ga.attribute_gains_job(p, j, prev, None, s)
    seen = []
    def capture(h1, h2, mask, *args, **kw):
        if torch.equal(h1, h2):
            seen.append((h1.cpu(), mask.cpu()))
        return torch.linspace(1, 0, h1.shape[0] // 2 + 1).numpy()
    monkeypatch.setattr(ga, "state_fsc", capture)
    monkeypatch.setattr(ga, "_figure", lambda *a, **kw: None)
    ga.run_attribute_gains(p, job, log=lambda *_: None)
    assert len(seen) == 2
    for h, mask in seen:
        torch.testing.assert_close(mask, h.clamp(0, 1))


def test_live_helical_file_start_keeps_dev_settings(tmp_path, monkeypatch):
    """The point-group fix should leave the settings delivered to a helical map start unchanged."""
    from celeris.project import Project
    import numpy as np
    p = Project(str(tmp_path / "helix"))
    images = p.new_job("Extract", {}, [], "images")
    p.set_status(images, "finished", {})
    path = str(tmp_path / "helix.mrc")
    ab._save_mrc(path, torch.ones((12,) * 3), 2.)
    s = jr.Refine3DSettings(helical_rise_a=5., helical_twist_deg=22., helical_sym="C3", reference_map=path)
    job = jr.refine3d_job(p, images, "none", None, s)
    p.update_params(job, live=True, live_end=True, live_round=dict(select=1, particles=images.id))
    p.set_status(p.job(job.id), "running", {})
    seen = []
    def inspect(project, job, log, s, inputs, **kw):
        seen.append((s.helical_sym, s.reference_map))
        if len(seen) == 1:
            p.update_params(job, live_round=dict(select=2, particles=images.id))
        p.table(job, "particles").write(dict(uid=np.arange(4), half=np.arange(4) % 2), np.ones(4, np.int64))
        return dict(resolution_a=8., particles=4, directional_fsc=dict(measured=False))
    monkeypatch.setattr(jr, "_refine3d_round", inspect)
    jr._live_refine3d(p, p.job(job.id), log=lambda *_: None)
    assert seen == [("C3", path)] * 2


@pytest.mark.parametrize("weak", [False, True])
def test_reconstruct_particle_weights_and_fsc_use_the_same_fixed_mask(tmp_path, monkeypatch, weak):
    from celeris import jobs, pweights, reconstruct as rec
    from test_refine_maps_review import _imported
    p, poses, images = _imported(tmp_path, "pw")
    tab = p.table(poses, "particles").read()
    mask = p.new_job("MaskCreate", {}, [], "fixed")
    z, y, x = torch.meshgrid(*[torch.arange(-12, 12).float()] * 3, indexing="ij")
    m = ((x / 9)**2 + (y / 5)**2 + (z / 7)**2 < 1).float()
    ab._save_mrc(mask.out("mask.mrc"), m, 4.)
    p.set_status(mask, "finished", {})
    parent = p.new_job("Refine3D", dict(particles=images.id, sym="D2", mask=str(mask.id)), [images, mask])
    p.table(parent, "particles").write({k: v for k, v in tab.items() if k != "movie"}, tab["movie"])
    R = symalign._rotmat(torch.tensor([[0., 0., 1.]]), math.pi / 6)[0]
    turned = symalign.apply_frame(m, torch.eye(3)[None], R)[0]
    for name in ("mask", "map"):
        ab._save_mrc(parent.out(name + ".mrc"), turned, 4.)
    frame = dict(rotation=R.tolist(), kept_frame=False, holds=not weak, after_c1=dict(holds=False) if weak else None)
    summ = dict(sym="D2", resolution_a=8., symmetry_frame=frame)
    if weak:
        summ["mask_transforms"] = symalign.weak_moves(summ)
    p.set_status(parent, "finished", summ)
    s = rec.ReconstructSettings(sym="D2", mask=str(mask.id), particle_weights=True, max_res_a=8.,
                                sharpen=False, scratch="off")
    j = rec.reconstruct_job(p, images, p.job(parent.id), None, s)
    quarter, final = [], []
    make = jobs.solvent_mask_arg
    def observe(*args, **kw):
        final.append(make(*args, **kw))
        return final[-1]
    monkeypatch.setattr(jobs, "solvent_mask_arg", observe)
    monkeypatch.setattr(jobs, "refinement_report", lambda *a, **kw: {})
    monkeypatch.setattr(pweights, "fit", lambda *a, **kw: quarter.append(kw["mask"]))
    rec.run_reconstruct(p, j, log=lambda *_: None)
    torch.testing.assert_close(quarter[0], final[-1])
    source = jr.map_to_box(m, 4., final[-1].shape[0], p.summary_of(j)["apix"])
    expected = symalign.apply_frame(source.clamp(0, 1), A=torch.eye(3)[None], R=R)[0] if weak else source
    torch.testing.assert_close(final[-1], expected.clamp(0, 1), atol=1e-4, rtol=1e-4)


def test_inherited_weak_frame_warns_but_never_moves():
    """A record carried from another job (inherited_symmetry_frame) keeps its warning; its turn was never this job's."""
    R = symalign._rotmat(torch.tensor([[0., 0., 1.]]), math.pi / 6)[0]
    weak = dict(sym="D2", applied="D2", rotation=R.tolist(), kept_frame=False, after_c1=dict(holds=False),
                centre=dict(applied_a=[2., 0., 0.]))
    assert symalign.weak_moves(dict(symmetry_frame=weak)) == [([2., 0., 0.], R.tolist())]
    assert symalign.weak_frame(dict(inherited_symmetry_frame=weak)) is weak
    assert symalign.weak_moves(dict(inherited_symmetry_frame=weak)) == []
    for passed in (dict(weak, after_c1=dict(holds=True)), dict(weak, after_c1=None, holds=True),
                   dict(weak, applied="C1")):      # (strong, recovered, a job from before: C1 imposed)
        assert symalign.weak_frame(dict(symmetry_frame=passed)) is None
        assert symalign.weak_moves(dict(symmetry_frame=passed)) == []
