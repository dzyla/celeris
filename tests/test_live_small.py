# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A small collection in a live session (livesession.py; CPU, instant): the end-to-end benchmark's Live run on 24
beta-gal movies (records/benchmarks/benchmark-e2e.md) never made a map. Its first 2D round waited for 20,000
particles, so it ran only after the end-of-collection wait; the select rule (10 A) kept no class of it (best 11.4 A)
and waited for a next round that could not come, and no stage reported a stall. An InitialModel on fewer than 3
classes was made and failed when it ran. Here, on the stand-in chain of test_live_control:

- the first 2D round starts on what there is once the extraction has paused (first_after_s, min_first);
- a rule keeping too few classes of the last round there will be makes a Select waiting for the user's choice, the
  select card and status() report the stall, and the session goes on to ab initio once the user has chosen;
- an InitialModel on fewer than 3 classes is refused when made, and the Live ab initio stage asks for a choice;
- a final selection below min_final is a stall that names what to change.

    pytest -q tests/test_live_small.py
"""
import time

import pytest

from celeris import livesession as L
from celeris import scheduler
from test_live_control import _finished_round, _jobs, _session


def _rows(p):
    return {s["stage"]: s for s in L.status(p)["stages"]}


def _paused(p, ex, seconds):
    """The extraction last grew `seconds` ago (its catalog rows' times)."""
    with p._db() as c:
        c.execute("UPDATE chunks SET created=? WHERE job_id=?", (time.time() - seconds, ex.id))


def _over(p, seconds=700):
    """The microscope stopped `seconds` ago (end_after_s 600 by default)."""
    with p._db() as c:
        c.execute("UPDATE movies SET added=?", (time.time() - seconds,))


@pytest.mark.parametrize("continuous", [True, False])
def test_first_2d_round_once_the_extraction_pauses(tmp_path, continuous):
    """Default min_particles (20,000) and 120 particles: no round while particles keep coming, a round on the 120 once
    none has come for first_after_s (here min_first 100: the 2,000 default scaled to the stand-in chain)."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=continuous, min_first=100))
    L.tick(p)
    assert not _jobs(p, "Class2D")
    row = _rows(p)["class2d"]
    assert "20,000" in row["why"] and "once none has come for" in row["why"], row["why"]
    _paused(p, ex, 100)                                          # a short pause: not yet
    L.tick(p)
    assert not _jobs(p, "Class2D")
    _paused(p, ex, 200)                                          # first_after_s 180 passed
    did = L.tick(p)
    assert _jobs(p, "Class2D"), did
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    assert [t for t in did if t.startswith("2D classes") and "no particle extracted for" in t], did
    if continuous:
        assert c2.params["live_min"] == 120                      # the job's own first round: on what there is
        L.tick(p)                                                # and it stays so (sticky per extraction)
        assert p.job(c2.id).params["live_min"] == 120


def test_too_few_particles_waits_for_min_particles(tmp_path):
    """Below min_first a pause starts nothing: the round waits for min_particles (or the collection's end)."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False))       # min_first 2,000 > 120
    _paused(p, ex, 1000)
    L.tick(p)
    assert not _jobs(p, "Class2D")


def _small_session(tmp_path, res, parts=None, abinitio=None):
    """A batch 2D round finished on the 120 particles, the default select rule (10 A, 0.5 %), ab initio and refine on."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running")
    L.set_stage(p, "abinitio", state="running", options=dict(min_final=50) if abinitio is None else abinitio)
    L.set_stage(p, "refine", state="running", options=dict(continuous=False, min_final=50))
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    _finished_round(p, c2, res=res, parts=parts or tuple(120 // len(res) for _ in res))
    return p, ex, c2


def test_rule_keeping_no_class_asks_for_a_choice_at_the_end(tmp_path):
    """The dead end: the rule keeps no class, more rounds may come (the line says so, no stall); once the collection is
    over and no round will come, a Select waits for the user's choice (mode wait) with the reason, the select and ab
    initio cards report the stall; the user's choice goes on to ab initio. Never an automatic choice."""
    p, ex, c2 = _small_session(tmp_path, res=(11.4, 12.0, 13.0, 25.0))
    did = L.tick(p)
    assert [t for t in did if "no class of" in t and "best 11.4" in t], did
    assert not [j for j in _jobs(p, "Select") if p.job(j).status == "waiting"]
    rows = _rows(p)
    assert "next 2D round is looked at" in rows["select"]["why"] and not rows["select"]["stall"]
    _over(p)                                                     # the collection is over: no round will come
    did = L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.type == "Select" and sel.status == "waiting" and sel.params["mode"] == "wait", did
    assert "no class of" in sel.params["live_ask"] and "best 11.4" in sel.params["live_ask"]
    assert not sel.params.get("classes")                         # nothing chosen for the user
    rows = _rows(p)
    assert rows["select"]["stall"] and "choose the classes to keep in " + sel.name in rows["select"]["stall"]
    assert rows["select"]["choose"] == sel.name
    assert rows["abinitio"]["stall"] and sel.name in rows["abinitio"]["why"]
    assert "waiting for" in rows["refine"]["why"]
    L.tick(p)                                                    # asked once
    assert len([j for j in _jobs(p, "Select") if p.job(j).status == "waiting"]) == 1
    assert not _jobs(p, "InitialModel")
    scheduler.complete_select(p, sel, [1, 2, 3])                 # the user's choice
    did = L.tick(p)
    assert [t for t in did if t.startswith("Ab initio:") and "queued" in t], did
    rows = _rows(p)
    assert not rows["select"]["stall"] and not rows["abinitio"]["stall"]


def test_unattended_dead_end_takes_the_automatic_rule_once(tmp_path, monkeypatch):
    """The review switch unattended: the resolution rule keeps no class of the last round - nobody would answer a
    waiting Select (a prospective panel session: best class 10.5 A, it ended without a map). The session's one
    automatic retry is used: the rule becomes auto, the same round is chosen by it, ab initio goes on. Attended, or
    with the retry used already, the user is asked as before."""
    from celeris import autoselect, livereview
    p, ex, c2 = _small_session(tmp_path, res=(11.4, 12.0, 13.0, 25.0))
    livereview.answer(p, "unattended", on=True)
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job: dict(classes=[1, 2, 3], warnings=[]))
    _over(p)
    did = L.tick(p)
    d = L.load(p)
    assert d["stages"]["select"]["options"]["rule"] == "auto" and d["review"]["auto_retried"], did
    assert [t for t in did if "unattended: the classes are chosen again with the automatic rule" in t], did
    assert not [j for j in _jobs(p, "Select") if p.job(j).status == "waiting"]
    did = L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.status == "finished" and sel.params["classes"] == [1, 2, 3], did
    L.tick(p)
    assert _jobs(p, "InitialModel")


def test_unattended_dead_end_after_the_retry_asks(tmp_path):
    """Unattended, but the session's one automatic retry was used already (by a flagged result): the dead end asks
    for a choice as an attended session does, and the rule stays resolution."""
    from celeris import livereview
    p, ex, c2 = _small_session(tmp_path, res=(11.4, 12.0, 13.0, 25.0))
    livereview.answer(p, "unattended", on=True)
    livereview._write(p, lambda r, d: r.update(auto_retried=True))
    _over(p)
    L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.status == "waiting" and L.load(p)["stages"]["select"]["options"]["rule"] == "resolution"


def test_unattended_earlier_round_keeps_the_retry(tmp_path):
    """Unattended, the rule keeps no class of a round while more rounds may come: no retry yet (the next round is
    looked at), the rule stays resolution and the retry stays unused."""
    from celeris import livereview
    p, ex, c2 = _small_session(tmp_path, res=(11.4, 12.0, 13.0, 25.0))
    livereview.answer(p, "unattended", on=True)
    did = L.tick(p)
    d = L.load(p)
    assert d["stages"]["select"]["options"]["rule"] == "resolution" and not d["review"]["auto_retried"], did
    assert "next 2D round is looked at" in _rows(p)["select"]["why"]


def test_unattended_too_few_classes_at_the_end_takes_the_retry(tmp_path, monkeypatch):
    """Unattended: two classes pass at the last round, fewer than ab initio needs - the same one retry with auto."""
    from celeris import autoselect, livereview
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 9.0, 13.0, 25.0))
    livereview.answer(p, "unattended", on=True)
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job: dict(classes=[1, 2, 3], warnings=[]))
    _over(p)
    did = L.tick(p)
    d = L.load(p)
    assert d["stages"]["select"]["options"]["rule"] == "auto" and d["review"]["auto_retried"], did
    assert [e for e in d["events"] if "unattended: the automatic rule chooses them, once" in e["text"]]
    L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.status == "finished" and sel.params["classes"] == [1, 2, 3]


def test_unattended_auto_also_keeping_too_few_asks_and_says_so(tmp_path, monkeypatch):
    """Unattended: after the retry the automatic rule keeps no class either - a Select waits for a choice, and the
    reason says the automatic retry was already used."""
    from celeris import autoselect, livereview
    p, ex, c2 = _small_session(tmp_path, res=(11.4, 12.0, 13.0, 25.0))
    livereview.answer(p, "unattended", on=True)
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job: dict(classes=[], warnings=[]))
    _over(p)
    L.tick(p)                                                    # the retry: the rule becomes auto
    L.tick(p)                                                    # auto keeps nothing: asked
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.status == "waiting" and "automatic retry was already used" in sel.params["live_ask"]
    assert "choice of classes is needed" in _rows(p)["select"]["stall"]


def test_unattended_retry_yields_to_a_choice_made_meanwhile(tmp_path):
    """The rule was changed (by the user) between the tick's read and the retry's write: the retry is not used."""
    from celeris import livereview
    p, ex, c2 = _small_session(tmp_path, res=(11.4, 12.0, 13.0, 25.0))
    livereview.answer(p, "unattended", on=True)
    _over(p)
    t = L._Tick(p, None)
    L.set_stage(p, "select", options=dict(rule="hand"))          # (the user's choice, written meanwhile)
    assert not L._unattended_auto(t)
    d = L.load(p)
    assert d["stages"]["select"]["options"]["rule"] == "hand" and not d["review"]["auto_retried"]


def test_rule_keeping_two_classes_at_the_end_asks(tmp_path):
    """Two classes pass at the last round: fewer than ab initio starts from - the user is asked, as with none."""
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 9.0, 13.0, 25.0))
    _over(p)
    for j in (ex,):
        p.set_status(p.job(j.id), "finished", {})
    L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.status == "waiting" and "kept 2 of 4" in sel.params["live_ask"] and "3" in sel.params["live_ask"]


def test_initial_model_refused_on_two_classes(tmp_path):
    """InitialModel from 2D classes on a selection of 2 classes: refused when made, with what to choose; from the
    particles it is made; on a Select still waiting for the choice it is made (the classes are not known yet)."""
    from celeris.jobs import TooFewClasses, select_classes
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(diameter_a=150.0))
    _finished_round(p, c2, res=(8.0, 9.0, 10.0), parts=(40, 40, 40))
    two = select_classes(p, c2, [1, 2])
    with pytest.raises(TooFewClasses, match="at least 3 classes.*keeps 2.*start to particles"):
        scheduler.queue_job(p, "InitialModel", dict(class2d=two.id), dict(sym="C1"))
    with pytest.raises(TooFewClasses, match="2 of the classes chosen"):
        scheduler.queue_job(p, "InitialModel", dict(class2d=c2.id), dict(sym="C1", classes=(1, 2)))
    assert scheduler.queue_job(p, "InitialModel", dict(class2d=two.id), dict(sym="C1", start="particles"))
    three = select_classes(p, c2, [1, 2, 3])
    assert scheduler.queue_job(p, "InitialModel", dict(class2d=three.id), dict(sym="C1"))
    wait = p.new_job("Select", dict(source=c2.id, waiting=True, mode="wait"), [c2], "wait")
    p.set_status(wait, "waiting", {})
    assert scheduler.queue_job(p, "InitialModel", dict(class2d=wait.id), dict(sym="C1"))


def test_ab_initio_refusal_asks_for_a_choice(tmp_path):
    """A selection of 2 classes (a round while more may come) reaching ab initio: the InitialModel refuses it, the
    stage makes a Select waiting for the user's choice and stalls; the choice of 3 classes starts ab initio."""
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 9.0, 13.0, 25.0), abinitio=dict(min_particles=10))
    did = L.tick(p)                     # select: 2 of 4 kept (more rounds may come); ab initio refuses them
    two = [p.job(j) for j in _jobs(p, "Select") if p.job(j).params.get("classes") == [1, 2]]
    assert len(two) == 1 and two[0].status == "finished", did
    assert [t for t in did if t.startswith("Ab initio: ab initio refused") and two[0].name in t], did
    assert not _jobs(p, "InitialModel")
    ask = p.job(L.load(p)["stages"]["select"]["job"])
    assert ask.status == "waiting" and ask.params["live_ask"]
    rows = _rows(p)
    assert rows["abinitio"]["stall"] and ask.name in rows["abinitio"]["why"]
    assert rows["select"]["stall"]
    L.tick(p)
    assert len([j for j in _jobs(p, "Select") if p.job(j).status == "waiting"]) == 1    # asked once
    scheduler.complete_select(p, ask, [1, 2, 3])
    did = L.tick(p)
    assert [t for t in did if t.startswith("Ab initio:") and "queued" in t], did


def test_final_selection_below_min_final_is_a_stall(tmp_path):
    """The collection over, the last round's selection below ab initio's min_final: a stall that says what to change
    (the default min_final is 2,000; the 120 stand-in particles stay below it)."""
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 8.0, 8.0), abinitio=dict())
    _over(p)
    L.tick(p)
    L.tick(p)
    assert not _jobs(p, "InitialModel")
    row = _rows(p)["abinitio"]
    assert row["stall"] and "min_final" in row["stall"] and "choose more classes" in row["stall"], row


def test_3d_takes_the_whole_gpu_after_the_collection(tmp_path, monkeypatch):
    """One 24 GB GPU: the session's jobs share it at a third each (gpu_share). The 24-movie replay's refinement (box 450,
    D2) ran out of memory at 7.04 GiB after the collection had ended, nothing else on the card. Once the collection is
    over and no movie job runs, 2D and 3D jobs take the whole card; a job made with the share loses it when started
    again; while a movie job runs they keep the share."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    monkeypatch.setattr(L, "gpu_share", lambda project=None: dict(movies=3, class2d=3, three_d=3))
    assert L._share_params(p, None, "three_d", new=True) == dict(jobs_per_gpu=3, live_share=True)
    with L._locked(p):
        d = L.load(p)
        d["stages"]["import"]["over"] = True
        L.save(p, d)
    assert L._share_params(p, None, "three_d", new=True) == {}
    assert L._share_params(p, None, "movies", new=True) == dict(jobs_per_gpu=3, live_share=True)
    rf = p.new_job("Refine3D", dict(jobs_per_gpu=3, live_share=True), [ex], "shared")
    assert L._share_params(p, rf, "three_d") == dict(jobs_per_gpu=None, live_share=None)
    own = p.new_job("Refine3D", dict(jobs_per_gpu=2), [ex], "own")         # the user's own share stays
    assert L._share_params(p, own, "three_d", new=True) == dict(jobs_per_gpu=2)
    p.set_status(p.job(ex.id), "running", {})                               # a movie job still running: shared
    assert L._share_params(p, None, "three_d", new=True) == dict(jobs_per_gpu=3, live_share=True)


def test_refinement_out_of_memory_after_the_collection_goes_on(tmp_path, monkeypatch):
    """The replay's continuous refinement failed (out of memory at a third of the card) after the collection had
    ended; the stage then waited for "the next selection", which could not come. Now a local continuous refinement
    failing on what may not happen again is started again as itself - with the whole card, the movie jobs done."""
    monkeypatch.setattr(L, "gpu_share", lambda project=None: dict(movies=3, class2d=3, three_d=3))
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 8.0, 8.0))
    L.set_stage(p, "refine", options=dict(continuous=True, min_final=50))
    L.tick(p)                                                    # select: 3 of 3 kept
    _over(p)
    did = L.tick(p)
    ab = p.job(L.load(p)["stages"]["abinitio"]["job"])
    assert ab.type == "InitialModel", did
    p.set_status(ab, "finished", dict(resolution_a=8.0, particles=120))
    did = L.tick(p)
    rf = p.job(L.load(p)["stages"]["refine"]["job"])
    assert rf.type == "Refine3D" and rf.params.get("live"), did
    for j in p.jobs()[["id", "type"]].values.tolist():          # the movie jobs' last pass done
        if j[1] in L.LIVE_MOVIE:
            p.set_status(p.job(int(j[0])), "finished", {})
    p.set_status(rf, "running", {})
    p.set_status(p.job(rf.id), "failed", dict(error="OutOfMemoryError: CUDA out of memory. Tried to allocate 350 MiB"))
    did = L.tick(p)
    rf = p.job(rf.id)
    assert rf.status == "queued" and not rf.params.get("jobs_per_gpu"), did
    assert [t for t in did if "started again" in t], did
    p.set_status(rf, "running", {})
    p.set_status(p.job(rf.id), "failed", dict(error="ValueError: no particle has a pose"))   # not transient: a stall
    L.tick(p)
    row = _rows(p)["refine"]
    assert p.job(rf.id).status == "failed" and row["stall"], row
