# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The small-selection warning (autoselect.small_selection_*): an automatic 2D selection keeping < 10 % of the
classified particles warns that the picks / picker are likely wrong and names the other picker; never more. CPU."""
from types import SimpleNamespace

from celeris import autoselect as a


def _job(type_, **params):
    return SimpleNamespace(type=type_, params=params, id=7)


def test_message_threshold_and_wording():
    assert a.small_selection_message(1967, 35603, "DeepPick (general model)").startswith(
        "the automatic selection keeps 5.5 %")
    assert "try the blob Pick" in a.small_selection_message(1967, 35603, "DeepPick (general model)")
    assert "try DeepPick (general model)" in a.small_selection_message(5, 100, "the blob Pick")
    assert a.small_selection_message(10, 100, "the blob Pick") == ""            # exactly 10 %: no warning
    assert a.small_selection_message(0, 0) == ""
    assert "the blob Pick or DeepPick" in a.small_selection_message(1, 100, "")


def test_panel_blob_arms_do_not_warn():
    # Live-rule shares of the panel's blob arms (deeppick-default-2026-11.md, S1 table)
    for share in (0.837, 0.406, 0.603, 0.651, 0.462, 0.664, 0.259):
        assert a.small_selection_message(int(share * 10000), 10000, "the blob Pick") == ""


def test_picker_names():
    assert a.picker_name(_job("Pick", blob_shape="auto")) == "the blob Pick"
    assert a.picker_name(_job("Pick", blob_shape="log")) == "the LoG Pick"
    assert a.picker_name(_job("Pick", templates=5)) == "the template Pick"
    assert a.picker_name(_job("Pick", filament_width_a=90.0)) == "the filament Pick"
    assert a.picker_name(_job("DeepPick")) == "DeepPick (general model)"
    assert a.picker_name(_job("DeepPick", positives=12)) == "DeepPick (a trained network)"
    assert a.picker_name(None) == ""


class _Prj:
    def __init__(self, picker):
        self.picker, self.summaries, self.written = picker, {}, []

    def job(self, ref):
        return ref if isinstance(ref, SimpleNamespace) else SimpleNamespace(type="Select", params={}, id=int(ref))

    def ancestor(self, ref, types):
        return self.picker if self.picker is not None and self.picker.type in types else None

    def summary_of(self, job):
        return dict(self.summaries.get(job.id, {}))

    def write_summary(self, job, sm):
        self.summaries[job.id] = sm
        self.written.append(job.id)


def test_warning_from_the_lineage_and_once_in_the_summary():
    prj = _Prj(_job("DeepPick"))
    w = a.small_selection_warning(prj, 5, 100, 2000)
    assert "picked by DeepPick (general model)" in w and "try the blob Pick" in w
    a.add_warning(prj, 9, w)
    a.add_warning(prj, 9, w)                                              # once
    assert prj.summaries[9]["warnings"] == [w] and prj.written == [9]
    a.add_warning(prj, 9, "")                                             # nothing to add: nothing written
    assert prj.written == [9]
    assert a.small_selection_warning(_Prj(None), 5, 900, 2000) == ""      # 45 %: none


class _Jobs(_Prj):
    """jobs by id with summaries (rethreshold / network lineages)"""

    def __init__(self, jobs, summaries):
        super().__init__(None)
        self.jobs, self.summaries = jobs, summaries

    def job(self, ref):
        return self.jobs[int(ref)] if not isinstance(ref, SimpleNamespace) else ref


def _jid(type_, id_, **params):
    return SimpleNamespace(type=type_, params=params, id=id_)


def test_rethresholded_deeppick_and_reused_networks_are_named_right():
    dp = _jid("DeepPick", 3)                                         # the general model, no training
    rt = _jid("Pick", 4, learned=True, rethreshold_of=3)             # pipeline.rethreshold of its picks
    prj = _Jobs({3: dp, 4: rt}, {3: dict(model="general")})
    assert a.picker_name(rt, prj) == "DeepPick (general model)"
    assert "try the blob Pick" in a.small_selection_message(1, 100, a.picker_name(rt, prj))
    assert a.picker_name(rt) == "DeepPick (re-thresholded)"         # without the project: not the blob Pick
    assert "try the blob Pick" in a.small_selection_message(1, 100, a.picker_name(rt))
    blob = _jid("Pick", 5, blob_shape="disk 0.8")
    rb = _jid("Pick", 6, rethreshold_of=5)
    assert a.picker_name(rb, _Jobs({5: blob, 6: rb}, {})) == "the blob Pick"
    reuse_general = _jid("DeepPick", 7, network=3)                    # `network` = a job that ran the general model
    assert a.picker_name(reuse_general, _Jobs({7: reuse_general}, {7: dict(model="general")})) == \
        "DeepPick (general model)"
    reuse_trained = _jid("DeepPick", 8, network=2)
    assert a.picker_name(reuse_trained, _Jobs({8: reuse_trained}, {8: dict(model="reused")})) == \
        "DeepPick (a trained network)"
    assert a.picker_name(_jid("DeepPick", 9, network=2)) == "DeepPick"     # not known without its summary
    c2 = _jid("Class2D", 10)
    lin = _Jobs({3: dp, 4: rt, 10: c2}, {3: dict(model="general")})
    lin.ancestor = lambda ref, types: rt                              # the lineage's nearest picker: the re-threshold
    w = a.small_selection_warning(lin, 10, 100, 2000)
    assert "picked by DeepPick (general model)" in w and "try the blob Pick" in w


def test_a_selection_keeping_nearly_everything_notes_the_picks():
    """large_selection_message: a selection keeping >= 90 % of the classified particles notes that most picks may not
    be the particle and points to templates from hand picks; it is a note, not a review flag (no review CHECKS marker:
    the small-selection marker must not match it). Live's selection carries it in its warnings and notes. Shares of
    the Live panel (record retired: no rerun script): wrong sessions 0.919 - 0.994 note, right sessions up to 0.869 do not."""
    import inspect
    from celeris import review
    from celeris.livesession import select as ls
    m = a.large_selection_message(9840, 10000, "resolution rule")
    assert m.startswith("the selection by the resolution rule keeps 98.4 % of all 10,000 classified particles")
    assert "ManualPick" in m and "nothing was changed" in m
    assert a.large_selection_message(8999, 10000) == "" and a.large_selection_message(0, 0) == ""
    for share in (0.919, 0.94, 0.962, 0.994):
        assert a.large_selection_message(int(share * 10000), 10000)
    for share in (0.869, 0.824, 0.566, 0.18):
        assert a.large_selection_message(int(share * 10000), 10000) == ""
    assert review.reasons("Select", dict(warnings=[m])) == []
    assert all(marker not in m for marker, _ in review.CHECKS.values())
    src = inspect.getsource(ls)
    assert "large_selection_message(kept, tot, rule=rname)" in src and "warnings=[w for w in (small, large) if w]" in src
