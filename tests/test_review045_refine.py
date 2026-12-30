# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refinement review 045, the job-layer findings: search_new particles searched against their own half set's half map
when each half starts from its own (never the merged map), a given mask turned with the map into a symmetry frame
whatever the frame check said (and through a Sharpen of the refinement), mode words in a poses job's mask setting,
new halves drawn for poses all in one half set. CPU, seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_review045_refine.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import abinitio as ab, jobs_refine3d as jr, symalign


# ------------------------------------------------------------------------------------------ search_new (2.2)
def _spy(monkeypatch):
    seen = []

    def fake(clf, idx, t, vol, b, res0, s, log=print, sigma2=None, check_sign=True):
        seen.append(dict(idx=idx.clone(), vol=vol, res=res0, check_sign=check_sign))
        n = len(idx)
        A = torch.eye(3).expand(n, 3, 3) * float(vol[0, 0, 0])      # (each row marked by the map it was searched on)
        return A, t + float(vol[0, 0, 0]), vol
    monkeypatch.setattr(jr, "_search_from_map", fake)
    return seen


def test_newcomers_search_their_own_half_map(monkeypatch):
    """With each half set starting from its own half map, a particle without a pose is searched against its own half's
    map only - half 1's against half map 1, half 2's against half map 2, never the merged start map."""
    seen = _spy(monkeypatch)
    vol, h1, h2 = (torch.full((4, 4, 4), float(v)) for v in (9.0, 1.0, 2.0))
    idx = torch.arange(10, 20)
    half = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1])
    A, t, what = jr._search_newcomers(None, idx, torch.zeros(10, 2), half, vol, [h1, h2], 16, 12.0,
                                      jr.Refine3DSettings(), log=lambda *a: None)
    assert len(seen) == 2 and not any(c["vol"] is vol for c in seen)
    by_map = {float(c["vol"][0, 0, 0]): set(c["idx"].tolist()) for c in seen}
    assert by_map == {1.0: set(idx[half == 0].tolist()), 2.0: set(idx[half == 1].tolist())}
    # every row gets the result of its own half's search, in the order given
    assert torch.equal(A[:, 0, 0], torch.as_tensor(half + 1, dtype=torch.float32))
    assert torch.equal(t[:, 0], torch.as_tensor(half + 1, dtype=torch.float32))
    assert "own half map" in what and all(not c["check_sign"] for c in seen)


def test_newcomers_search_the_start_map_when_both_halves_share_it(monkeypatch):
    """Without half maps (both halves start from one map: its band is recorded as shared already) one search on that
    map; a half set without newcomers is not searched."""
    seen = _spy(monkeypatch)
    vol = torch.full((4, 4, 4), 9.0)
    A, t, what = jr._search_newcomers(None, torch.arange(5), torch.zeros(5, 2), np.zeros(5, np.int64), vol, None, 16,
                                      12.0, jr.Refine3DSettings(), log=lambda *a: None)
    assert len(seen) == 1 and seen[0]["vol"] is vol and what == "the start map"
    seen.clear()
    jr._search_newcomers(None, torch.arange(5), torch.zeros(5, 2), np.zeros(5, np.int64), vol,
                         [torch.full((4, 4, 4), 1.0), torch.full((4, 4, 4), 2.0)], 16, 12.0, jr.Refine3DSettings(),
                         log=lambda *a: None)
    assert len(seen) == 1 and float(seen[0]["vol"][0, 0, 0]) == 1.0


def test_refine3d_passes_its_half_maps_to_the_newcomer_search():
    """The Refine3D round hands the newcomer search the half maps exactly when it starts each half from its own
    (halves0 with HALF_STARTS, the condition that makes start "half maps"), and records what they were searched on."""
    import inspect
    src = inspect.getsource(jr._refine3d_round)
    assert 'own_halves = halves0 is not None and getattr(ab, "HALF_STARTS", False)' in src
    assert "halves0 if own_halves else None" in src
    assert src.count('if halves0 is not None and getattr(ab, "HALF_STARTS", False):') == 1     # (the start's rule)
    assert '"newcomer_search": new_search' in src


# ------------------------------------------------------------------------------------------ mask in a frame (2.5)
def _mask_project(tmp_path, summ_of_parent, via_sharpen=False):
    from celeris.project import Project
    p = Project(str(tmp_path / "masks"))
    mask = p.new_job("MaskCreate", {}, [], "fixed")
    z, y, x = torch.meshgrid(*[torch.arange(-12, 12).float()] * 3, indexing="ij")
    m = ((x / 9) ** 2 + (y / 5) ** 2 + (z / 7) ** 2 < 1).float()
    ab._save_mrc(mask.out("mask.mrc"), m, 4.)
    p.set_status(mask, "finished", {})
    ref = p.new_job("Refine3D", dict(sym="D2", mask=str(mask.id)), [mask], "turned")
    R = symalign._rotmat(torch.tensor([[0., 0., 1.]]), math.pi / 6)[0]
    turned = symalign.apply_frame(m, torch.eye(3)[None], R)[0]
    ab._save_mrc(ref.out("map.mrc"), turned, 4.)
    p.set_status(ref, "finished", summ_of_parent(R))
    like = p.job(ref.id)
    if via_sharpen:
        sh = p.new_job("Sharpen", dict(refine=ref.id), [ref], "sharp")
        ab._save_mrc(sh.out("map_sharp.mrc"), turned, 4.)
        p.set_status(sh, "finished", {})
        like = p.job(sh.id)
    return p, mask, m, turned, like


def _passed_frame_summary(R):
    """A Refine3D that searched its D2 frame, the check passed, the map and its given mask turned by R: the summary
    as the job writes it (mask_transforms from symalign.frame_moves)."""
    summ = dict(sym="D2", symmetry_frame=dict(rotation=R.tolist(), kept_frame=False, holds=True))
    summ["mask_transforms"] = symalign.frame_moves(summ)
    return summ


def test_a_passed_frame_records_the_masks_turn():
    """frame_moves lists the turn (and centre shift) a passed frame search applied - weak_moves still lists it only for
    a weak frame; nothing for a job that kept its frame or searched none; a relaxation's turn with or without a frame
    search of its own."""
    R = symalign._rotmat(torch.tensor([[0., 0., 1.]]), math.pi / 6)[0]
    passed = dict(symmetry_frame=dict(rotation=R.tolist(), kept_frame=False, holds=True,
                                      centre=dict(applied_a=[2.0, 0.0, 0.0])))
    assert symalign.frame_moves(passed) == [([2.0, 0.0, 0.0], R.tolist())]
    assert symalign.weak_moves(passed) == []
    assert symalign.frame_moves(dict(symmetry_frame=dict(rotation=R.tolist(), kept_frame=True))) == []
    assert symalign.frame_moves({}) == symalign.frame_moves(None) == []
    rel = dict(sym_relax=dict(frame=dict(rotation=R.tolist())))
    assert symalign.frame_moves(rel) == [([0.0, 0.0, 0.0], R.T.tolist())]
    # weak_moves reads its own frame only: an inherited weak record and its own relaxation give nothing
    assert symalign.weak_moves(dict(rel, inherited_symmetry_frame=dict(after_c1=dict(holds=False)))) == []


@pytest.mark.parametrize("via_sharpen", [False, True])
def test_continuation_turns_the_given_mask_as_a_passed_frame_turned_it(tmp_path, via_sharpen):
    """MaskCreate on the start map -> Refine3D D2 whose frame check passed (map and mask turned) -> a continuation with
    the same mask: the mask is turned as the parent's map was, also when the reference is a Sharpen of the parent."""
    p, mask, m, turned, like = _mask_project(tmp_path, _passed_frame_summary, via_sharpen)
    used = jr.solvent_mask_arg(p, str(mask.id), 24, 4., [], 8., 48., like=like, log=lambda *_: None)
    torch.testing.assert_close(used, turned.clamp(0, 1))


def test_a_centring_held_by_the_frame_record_is_not_replayed():
    """A region-frame refinement started without poses writes its symmetry centring into its frame record (every
    map's header origin): a continuation's load_mask places the mask by that record (by coordinates, or frames.move
    for an originless one) BEFORE the recorded moves are replayed, so the record's shift is taken back first and every
    move then replays as the job made it - its parents' turns included (subtracting the shift from the job's own move
    put the mask off when a parent's turn came between); nothing changes without a recorded move of its own."""
    from celeris.symalign import move_volume
    R = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    parent = ([0.0, 0.0, 0.0], R)
    own = ([3.0, 0.0, 1.0], [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    shift = [3.0, 0.0, 1.0]
    z, y, x = torch.meshgrid(*[torch.arange(-12, 12).float()] * 3, indexing="ij")
    m = (((x - 4) ** 2 / 9 + (y + 2) ** 2 / 4 + (z - 1) ** 2 / 16) < 1).float()
    placed = move_volume(m, 1.0, [(shift, None)])               # (load_mask: placed by the frame record)
    moves = [parent, own]
    held = jr.header_held(moves, 1, shift)
    assert torch.allclose(move_volume(placed, 1.0, held), move_volume(m, 1.0, moves), atol=1e-5)
    assert jr.header_held([parent], 1, shift) == [parent]       # (no move of its own: nothing to take back)
    assert jr.header_held([parent, ([0.0, 0.0, 0.0], R)], 1, shift) == [parent, ([0.0, 0.0, 0.0], R)]
    import inspect
    src = inspect.getsource(jr._refine3d_round)
    assert "header_held(summ[\"mask_transforms\"], own_k, shift)" in src


def test_refine3d_records_every_frame_move_of_a_given_mask():
    """The Refine3D round writes mask_transforms from frame_moves (weak or passed frame), not weak_moves alone."""
    import inspect
    src = inspect.getsource(jr._refine3d_round)
    assert "mask_moves.extend(frame_moves(summ))" in src and "weak_moves(summ)" not in src


# ------------------------------------------------------------------------------------------ mask words (2.7)
def test_mode_words_name_no_mask():
    for w in ("auto", "dynamic", "static", "none", "sphere", "off", "", None, " Dynamic "):
        assert jr.given_mask(w) == "", w
    assert jr.given_mask(" 12 ") == "12" and jr.given_mask("masks/m.mrc") == "masks/m.mrc"


def test_align_classes_on_a_dynamic_mask_heterorefine(tmp_path):
    """Reconstruct align_classes on the poses of a HeteroRefine with mask "dynamic" (a mode, no mask job): the classes
    are turned without a mask (it raised KeyError looking for a job named "dynamic")."""
    from celeris.project import Project
    from celeris import reconstruct
    p = Project(str(tmp_path / "align"))
    h = p.new_job("HeteroRefine", dict(mask="dynamic", n_classes=2), [], "hetero")
    z, y, x = torch.meshgrid(*[torch.arange(-8, 8).float()] * 3, indexing="ij")
    blob = torch.exp(-((x - 3) ** 2 + y ** 2 + (z + 1) ** 2) / 8) + 0.5 * torch.exp(-((x + 2) ** 2 + (y - 3) ** 2) / 6)
    for k in (1, 2):
        ab._save_mrc(h.out(f"class{k:02d}_map.mrc"), blob, 4.)
    p.set_status(h, "finished", dict(particles=6, classes=2, class_table=[dict(cls=1, particles=4, share=0.67),
                                                                          dict(cls=2, particles=2, share=0.33)]))

    class S:
        align_classes = "C2"
    poses = dict(cls=np.array([0, 0, 0, 0, 1, 1]))
    op, ops, rec = reconstruct._align_classes(p, p.job(h.id), S, poses, np.arange(6) % 2, False, lambda *a: None)
    assert rec["masked"] is False and len(op) == 6 and len(ops) == 2


# ------------------------------------------------------------------------------------------ one half set (2.8)
class _Src:
    def __init__(self, n, tubes=False):
        import pandas as pd
        self.N = n
        cols = dict(celMovie=np.zeros(n, np.int64))
        if tubes:
            cols["rlnHelicalTubeID"] = np.arange(n) // 2 + 1
        self.parts = pd.DataFrame(cols)


def test_one_half_with_symmetry_copies_redraws_and_marks_the_resplit():
    """Poses all in one half set, symmetry copies (several rows per image), no filaments: halves drawn by image (the
    copies of one image together) AND resplit set, so half_maps_start hands over no half maps of the poses' refinement
    (its halves are another split)."""
    img = np.repeat(np.arange(20), 3)
    half, resplit = jr.one_half_split(_Src(20), img)
    assert half is not None and resplit is True and set(np.unique(half)) == {0, 1}
    for i in range(20):
        assert len(set(half[img == i])) == 1
    # one row per image: left to each job's split (no halves here, nothing handed over)
    half, resplit = jr.one_half_split(_Src(20), np.arange(20))
    assert half is None and resplit is False
    # filaments: their own rule (one filament in one half), resplit
    half, resplit = jr.one_half_split(_Src(20, tubes=True), np.arange(20))
    assert half is not None and resplit is True
    # symmetry-expanded images of their own (one image per copy, the copies sharing their particle's uid): by uid
    uid = np.repeat(np.arange(101), 2)
    half, resplit = jr.one_half_split(_Src(202), np.arange(202), uid)
    assert resplit is True and set(np.unique(half)) == {0, 1}
    for u in range(101):
        assert len(set(half[uid == u])) == 1


# --------------------------------------------------------------------------------------------------- newcomers' class
def test_newcomers_take_no_class_and_leave_the_class_choice_alone():
    """search_new rows (newcomers) get cls -1, not 0: 40 posed particles in class 1, 60 in class 2 and 100 newcomers
    choose class 2 (with zeros the newcomers counted as class 1: 140 vs 60)."""
    from celeris.refinecore import largest_class
    cls = np.r_[np.zeros(40, np.int64), np.ones(60, np.int64)]
    poses = dict(uid=np.arange(100, dtype=np.int64), cls=cls, rot=np.ones(100, np.float32))
    new = np.r_[np.zeros(100, bool), np.ones(100, bool)]
    out = jr.unposed_rows(poses, np.arange(100), new, np.arange(200, dtype=np.int64) + 1000)
    assert largest_class(out["cls"]) == 2 and (out["cls"][new] == -1).all()
    assert (out["uid"][new] == np.arange(1100, 1200)).all() and (out["rot"][new] == 0).all()
    assert (out["cls"][~new] == cls).all()
