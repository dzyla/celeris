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


def _quiet(p, seconds):
    """No new movie for `seconds` (the movies' catalog times)."""
    with p._db() as c:
        c.execute("UPDATE movies SET added=?", (time.time() - seconds,))


def _chain_ended(p):
    """The live movie jobs ended, as they do once the collection is over and they have done everything (the stand-in
    chain has no queue to run them: they stay queued otherwise, and no selection is final while the extraction runs)."""
    for k in ("motion", "pick", "extract"):
        j = L.load(p)["stages"][k].get("job")
        if j is not None and p.job(j).status in ("queued", "running"):
            p.set_status(p.job(j), "finished", {})


def _over(p, seconds=700):
    """The microscope stopped `seconds` ago and the user pressed Collection finished (the end of the collection: a
    quiet period alone is a pause, review 045 E1); the movie jobs have ended."""
    _quiet(p, seconds)
    L.collection_finished(p)
    _chain_ended(p)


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


def _small_session(tmp_path, res, parts=None, abinitio=None, relax=False):
    """A batch 2D round finished on the 120 particles, the default select rule (10 A, 0.5 %; relax: its relaxation to
    15 / 20 A - off here unless asked: these tests are about the rule's limit itself), ab initio and refine on."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(relax=relax))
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
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job, **kw: dict(classes=[1, 2, 3], warnings=[]))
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
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job, **kw: dict(classes=[1, 2, 3], warnings=[]))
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
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job, **kw: dict(classes=[], warnings=[]))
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
    monkeypatch.setattr(L.gpus, "gpu_share", lambda project=None: dict(movies=3, class2d=3, three_d=3))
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
    monkeypatch.setattr(L.gpus, "gpu_share", lambda project=None: dict(movies=3, class2d=3, three_d=3))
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


def test_min_final_zero_starts_on_whatever_the_last_selection_holds(tmp_path):
    """min_final 0 = no floor: the collection over, ab initio starts on the last round's selection whatever it holds.
    It read as "never": the stage waited for ever and its card asked to lower a min_final that was 0."""
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 8.0, 8.0), abinitio=dict(min_final=0))
    _over(p)
    L.tick(p)
    L.tick(p)
    assert _jobs(p, "InitialModel"), _rows(p)["abinitio"]


def _asked_at_round_1(tmp_path):
    """A continuous 2D job whose round 1 has no class at the rule's 10 A, under an inferred end of the collection: the
    rule asks for a choice by hand (a Select waiting, source_round 1)."""
    from test_live_gate import _round
    p, imp, mc, pk, ex, folder = _session(tmp_path)              # 120 particles
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    _round(p, c2, 1, res=(11.4, 12.0, 13.0))
    p.set_status(p.job(c2.id), "finished", p.summary_of(c2))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", state="running", options=dict(relax=False))       # (the rule's own limit: 10 A)
    L.set_stage(p, "abinitio", state="running", options=dict(min_particles=10, min_final=10))
    _over(p)
    L.tick(p)
    ask = p.job(L.load(p)["stages"]["select"]["job"])
    assert ask.status == "waiting" and ask.params["live_ask"] and ask.params["source_round"] == 1
    return p, c2, ask


def _resumed(p, c2, rnd, res):
    """Movies came back: the same continuous 2D job runs again and has finished round rnd."""
    from test_live_gate import _round
    with p._db() as c:
        c.execute("UPDATE movies SET added=?", (time.time(),))
    p.set_status(p.job(c2.id), "running", p.summary_of(c2))
    _round(p, c2, rnd, res=res)


def test_a_later_round_that_passes_withdraws_the_waiting_choice(tmp_path):
    """Once the rule has asked for a choice by hand (round 1, an inferred end of the collection), later rounds are
    still looked at - a fault replay must not wait for the user for 55 min while rounds 2 - 4 come. A newer round
    is judged by the rule: it passes, the waiting Select is withdrawn and the rule's selection made."""
    p, c2, ask = _asked_at_round_1(tmp_path)
    _resumed(p, c2, 2, res=(8.0, 9.0, 9.5))
    did = L.tick(p)
    assert p.job(ask.id).status == "cancelled", did
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.id != ask.id and sel.status == "finished" and sel.params["classes"] == [1, 2, 3], did
    assert sel.params["source_round"] == 2
    assert [t for t in did if "passes the rule" in t and ask.name in t], did
    assert not _rows(p)["select"]["stall"]


def test_a_later_round_that_fails_too_keeps_asking(tmp_path):
    """A newer round that does not pass either leaves your choice waiting (the card says so), and once no round
    will come the newest round is asked for instead of round 1 (one waiting Select)."""
    p, c2, ask = _asked_at_round_1(tmp_path)
    _resumed(p, c2, 2, res=(11.0, 12.0, 13.0))
    did = L.tick(p)
    assert p.job(ask.id).status == "waiting" and L.load(p)["stages"]["select"]["job"] == ask.id, did
    assert [t for t in did if t.startswith("Select classes: no class of") and "round 2" in t], did
    assert ask.name in _rows(p)["select"]["stall"]
    L.tick(p)                                                    # (looked at once)
    assert p.job(ask.id).status == "waiting"
    p.set_status(p.job(c2.id), "finished", p.summary_of(c2))     # the collection over again: round 2 is the last
    _over(p)
    did = L.tick(p)
    new = p.job(L.load(p)["stages"]["select"]["job"])
    assert p.job(ask.id).status == "cancelled" and new.status == "waiting" and new.params["source_round"] == 2, did
    assert len([j for j in _jobs(p, "Select") if p.job(j).status == "waiting"]) == 1


def test_a_long_pause_is_not_the_end_of_the_collection(tmp_path):
    """A pause longer than end_after_s does not make the selection of that moment final, with ab initio - run once -
    started on it at min_final (here 50) instead of min_particles (50,000). 15 min without a
    movie marks the session paused - nothing final, ab initio waits for min_particles and the card says that
    Collection finished starts it -, and Collection finished ends the collection: ab initio starts on the last
    round's selection."""
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 8.0, 8.0))        # every class passes; 120 particles
    _quiet(p, 900)
    did = L.tick(p) + L.tick(p)
    assert not _jobs(p, "InitialModel"), did
    assert not L.load(p)["stages"]["import"].get("over")
    assert [t for t in did if t.startswith("Import: no new movie for") and "paused" in t], did
    st = L.status(p)
    rows = {s["stage"]: s for s in st["stages"]}
    assert st["collection"]["state"] == "paused", st["collection"]
    assert "paused" in rows["import"]["why"] and "Collection finished" in rows["import"]["why"]
    assert "50,000" in rows["abinitio"]["why"] and "Collection finished" in rows["abinitio"]["why"]
    out = L.collection_finished(p)                               # the user: the microscope has stopped
    assert out["collection"]["state"] == "finishing" and out["collection"]["finished_at"]
    _chain_ended(p)
    did = L.tick(p) + L.tick(p)
    assert _jobs(p, "InitialModel"), did
    assert [t for t in did if t.startswith("Import: the collection is over (Collection finished)")], did
    assert L.status(p)["collection"]["state"] == "over"
    from celeris import audit
    assert [e for e in audit.entries(p, action="live.session_changed")
            if e["details"].get("collection_finished") is True]


def test_without_collection_finished_the_collection_ends_after_end_after_s(tmp_path):
    """The fallback when nobody presses Collection finished: no new movie for end_after_s (60 min by default) - the
    data really ended; the session then ends the collection by itself, as before."""
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 8.0, 8.0))
    assert L.load(p)["stages"]["import"]["options"]["end_after_s"] >= 3600
    _quiet(p, L.load(p)["stages"]["import"]["options"]["end_after_s"] + 60)
    _chain_ended(p)
    did = L.tick(p) + L.tick(p)
    assert _jobs(p, "InitialModel"), did
    assert [t for t in did if "the collection is over - no new movie for a long time" in t], did


def test_collection_finished_waits_for_the_last_movies_and_movies_after_it_take_it_back(tmp_path):
    """Pressed while the last movies are still being copied: the end waits until none has come for FINISH_SETTLE_S.
    A movie that comes after the end it made takes it back (the collection goes on; the button is to be pressed
    again)."""
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 8.0, 8.0))
    _quiet(p, 10)                                                # the last movie 10 s ago
    L.collection_finished(p)
    L.tick(p)
    assert not L.load(p)["stages"]["import"].get("over") and not _jobs(p, "InitialModel")
    assert L.status(p)["collection"]["state"] == "finishing"
    _quiet(p, L.FINISH_SETTLE_S + 5)
    L.tick(p)
    assert L.load(p)["stages"]["import"].get("over")
    _quiet(p, 0)                                                 # movies again
    did = L.tick(p)
    s = L.load(p)["stages"]["import"]
    assert not s.get("over") and not s.get("finished"), s
    assert [t for t in did if "new movies after Collection finished" in t], did
    out = L.collection_finished(p, False)                        # (taking back what is not pressed: no change)
    assert out["collection"]["state"] == "collecting"
    with pytest.raises(ValueError):
        L.collection_finished(p, "yes")


def test_collection_finished_through_the_dashboard_and_mcp(tmp_path, monkeypatch):
    """The button's request (POST /api/project/session {collection_finished}) and the MCP tool reach the same switch;
    false takes it back."""
    from fastapi.testclient import TestClient
    from celeris import mcp_server
    from celeris.webapp import create
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 8.0, 8.0))
    import os
    from celeris import webapp
    web = str(tmp_path / "web")
    os.makedirs(web)
    c = TestClient(create(web, project_dir=p.root))
    webapp.stop_background()                         # (its queue would start the session's queued jobs)
    r = c.post("/api/project/session", json=dict(collection_finished=True))
    assert r.status_code == 200 and r.json()["collection"]["finished_at"], r.text
    assert L.load(p)["stages"]["import"].get("finished")
    r = c.post("/api/project/session", json=dict(collection_finished=False, brief=True))
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert not L.load(p)["stages"]["import"].get("finished")
    assert c.post("/api/project/session", json=dict(collection_finished="yes")).status_code == 400
    monkeypatch.setattr(mcp_server, "_project", p)
    import json
    out = json.loads(mcp_server.live_collection_finished(True))
    assert out["collection"]["state"] in ("finishing", "over")
    brief = json.loads(mcp_server.live_session())
    assert brief["collection"]["finished_at"] and [s for s in brief["stages"] if s["stage"] == "abinitio"]


def test_the_selection_is_final_only_once_the_last_movies_are_cut(tmp_path):
    """Collection finished ends the collection 60 s after the last movie; the movie chain may still be cutting the last
    movies then. A batch 2D round done meanwhile is not the last one: ab initio below its min_particles waits until
    the extraction has finished."""
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 8.0, 8.0))
    _over(p)
    p.set_status(p.job(ex.id), "running", {})
    L.tick(p)
    L.tick(p)
    assert L.load(p)["stages"]["import"].get("over") and not _jobs(p, "InitialModel")
    p.set_status(p.job(ex.id), "finished", {})
    L.tick(p)
    L.tick(p)
    assert _jobs(p, "InitialModel")


def test_a_file_being_written_after_the_end_does_not_take_it_back(tmp_path):
    """A file that appears after Collection finished but is not (yet) a movie taken in - being copied, or a duplicate
    the import leaves out - keeps the end; only a movie taken in after the press takes it back."""
    import shutil
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 8.0, 8.0))
    _over(p)
    L.tick(p)
    assert L.load(p)["stages"]["import"].get("over")
    shutil.copy(tmp_path / "movies" / "m0.tif", tmp_path / "movies" / "m0_copy.tif")
    did = L.tick(p)
    s = L.load(p)["stages"]["import"]
    assert s.get("over") and s.get("finished"), (s, did)
    assert not [t for t in did if "after Collection finished" in t], did


def test_the_rule_relaxes_to_15_then_20_a_when_too_few_classes_pass(tmp_path):
    """No class at 10 A (a small particle, thick ice) must not leave the whole collection without a selection. The
    resolution rule relaxes its limit to 15 A, then 20 A, when fewer classes pass than ab initio
    needs (3) - the rule the panel bench applied as a decision; 3 of its 6 correct maps needed it. One plain event,
    and the Select job records the limit that passed."""
    p, ex, c2 = _small_session(tmp_path, res=(11.4, 12.0, 13.0, 25.0), relax=True)     # best 11.4 A, collecting
    did = L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.status == "finished" and sel.params["classes"] == [1, 2, 3], did
    assert sel.params["live_rule_res_a"] == 15.0 and sel.params["relaxed_from_a"] == 10.0
    assert [t for t in did if t.startswith(f"Select classes: fewer than 3 classes of {c2.name} pass at 10 A - the "
                                           "limit is relaxed to 15 A")], did
    assert "relaxed from 10 A" in p.summary_of(sel).get("note", "") or "relaxed from 10 A" in sel.params.get("note", "")


def test_the_relaxation_goes_to_20_a_and_no_further(tmp_path):
    """Classes at 16 - 19 A pass at 20 A; at 21 A and worse nothing passes even relaxed - the dead end of before (a
    choice asked at the end), never a limit coarser than 20 A."""
    p, ex, c2 = _small_session(tmp_path, res=(16.0, 18.0, 19.0, 25.0), relax=True)
    L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.params["live_rule_res_a"] == 20.0 and sel.params["classes"] == [1, 2, 3]
    (tmp_path / "b").mkdir()
    p2, ex2, c22 = _small_session(tmp_path / "b", res=(21.0, 22.0, 23.0, 25.0), relax=True)
    did = L.tick(p2)
    sj = L.load(p2)["stages"]["select"]["job"]
    assert sj is None or p2.job(sj).status != "finished", did
    assert [t for t in did if "no class of" in t and "relaxed up to 20 A" in t], did
    (tmp_path / "c").mkdir()                     # two classes at 16 - 19 A: the message says they pass relaxed
    p3, ex3, c23 = _small_session(tmp_path / "c", res=(16.0, 18.0, 23.0, 25.0), relax=True)
    did = L.tick(p3)
    assert [t for t in did if "no class of" in t and "relaxed up to 20 A: 2 there" in t], did


def test_a_paused_ab_initio_stage_still_needs_its_classes(tmp_path):
    """Ab initio paused (by you, or by the review while it retries a threshold) resumes with an InitialModel that needs
    3 classes: the rule is relaxed for 3, not stopped at the 1 class a stage that does not run would need."""
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 12.0, 13.0, 25.0), relax=True)
    L.set_stage(p, "abinitio", state="paused")
    L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.params["classes"] == [1, 2, 3] and sel.params["live_rule_res_a"] == 15.0


def test_the_rule_passing_at_its_own_limit_is_not_relaxed(tmp_path):
    """Three classes at 10 A or better: the stage's limit, no relaxation (the controls keep their selections)."""
    p, ex, c2 = _small_session(tmp_path, res=(8.0, 9.0, 10.0, 14.0), relax=True)
    did = L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.params["classes"] == [1, 2, 3] and sel.params["live_rule_res_a"] == 10.0
    assert "relaxed_from_a" not in sel.params and not [t for t in did if "relaxed to" in t], did


def _hooked(monkeypatch):
    """The webhook's calls recorded, run at once (notify_step's thread: notify._spawn)."""
    from celeris.livesession import notify
    calls = []
    monkeypatch.setattr(notify, "_post", lambda root, url, items: calls.append((url, items)))
    monkeypatch.setattr(notify, "_spawn", lambda fn, *a: fn(*a))
    return calls


def test_a_session_waiting_for_a_choice_is_told_on_every_page_and_never_sent_without_a_webhook(tmp_path, monkeypatch):
    """A session that waits for a choice, ends or fails says so on every page, not only on the Live page.
    The tick keeps its open items in live.json (attention); the dashboard's poll carries them to every page (banner,
    browser notification). No webhook is set by default and nothing is sent."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    calls = _hooked(monkeypatch)
    p, ex, c2 = _small_session(tmp_path, res=(11.4, 12.0, 13.0, 25.0))    # nothing passes at 10 A (relax off)
    _over(p)
    L.tick(p)
    items = L.load(p)["attention"]
    ch = [i for i in items if i["kind"] == "choice"]
    assert ch and ("waits for your choice" in ch[0]["text"] or "choose" in ch[0]["text"]), items
    assert calls == [] and not (L.load(p).get("notify") or {}).get("webhook")
    import os
    from celeris import webapp
    web = str(tmp_path / "web")
    os.makedirs(web)
    c = TestClient(create(web, project_dir=p.root))
    webapp.stop_background()
    got = c.get("/api/project").json()["live_attention"]
    assert [i["key"] for i in got] == [i["key"] for i in items]
    st = c.get("/api/project/session").json()
    assert st["attention"] == items and st["webhook"] is None
    L.tick(p)                                                   # the same cause: the same key
    assert [i["key"] for i in L.load(p)["attention"]] == [i["key"] for i in items]


def test_a_webhook_gets_each_new_item_once(tmp_path, monkeypatch):
    """With a webhook set (POST /api/project/session {webhook}), each new item is sent once; an address that is not
    http(s) is refused; the audit records the host, never the path (it may hold a token)."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    from celeris import audit
    calls = _hooked(monkeypatch)
    p, ex, c2 = _small_session(tmp_path, res=(11.4, 12.0, 13.0, 25.0))
    import os
    from celeris import webapp
    web = str(tmp_path / "web")
    os.makedirs(web)
    c = TestClient(create(web, project_dir=p.root))
    webapp.stop_background()
    assert c.post("/api/project/session", json=dict(webhook="file:///etc/passwd")).status_code == 400
    r = c.post("/api/project/session", json=dict(webhook="https://hooks.example.org/T0K3N", brief=True))
    assert r.status_code == 200 and L.load(p)["notify"]["webhook"] == "https://hooks.example.org/T0K3N"
    assert c.get("/api/project/session").json()["webhook"] == "hooks.example.org"
    rows = audit.entries(p, action="live.session_changed")
    assert rows and any("hooks.example.org" in str(r) for r in rows) and all("T0K3N" not in str(r) for r in rows)
    _over(p)
    L.tick(p)
    assert len(calls) == 1 and calls[0][0] == "https://hooks.example.org/T0K3N"
    assert [i["kind"] for i in calls[0][1]] == ["choice"] and calls[0][1][0]["project"] == "prj", \
        [(i["base"], i["text"][:300]) for i in L.load(p)["attention"]]
    L.tick(p)
    L.tick(p)
    assert len(calls) == 1                                      # once per item
    assert c.post("/api/project/session", json=dict(webhook="", brief=True)).status_code == 200
    assert not L.load(p)["notify"]["webhook"]


def test_attention_says_failed_and_ended(tmp_path):
    """A stage's job that failed is a "failed" item; a collection over with every stage's job ended and no choice open
    is the session's end ("ended"), and not while a job still runs."""
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    d = L.load(p)
    d["stages"]["import"]["over"] = True
    assert [i["kind"] for i in L.attention(p, d)] == ["ended"]
    p.set_status(p.job(ex.id), "running", {})
    assert L.attention(p, d) == []
    p.set_status(p.job(ex.id), "failed", {})
    got = L.attention(p, d)
    assert [i["kind"] for i in got] == ["failed", "ended"] and ex.name in got[0]["text"], got
    again = L.attention(p, d, got)                              # still open: the same keys and times
    assert [(i["key"], i["t"]) for i in again] == [(i["key"], i["t"]) for i in got]


def test_one_item_per_choice_and_the_host_alone(tmp_path, monkeypatch):
    """Notifications: one review hold pauses ab initio and the refinement - one item, not two; the
    host shown and audited is the host name alone (no user, password or port); a failed post does not stop the
    others; "ended" is told only after ENDED_SETTLE_S (a node's end round comes after END_SETTLE_S)."""
    from types import SimpleNamespace
    from celeris.livesession import notify
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    d = L.load(p)
    for k in ("abinitio", "refine"):
        d["stages"][k].update(state="paused", review_paused=True, stall="the map is flagged: look at it")
    got = [i for i in L.attention(p, d) if i["kind"] == "choice"]
    assert len(got) == 1 and "flagged" in got[0]["text"], got
    assert notify._host("https://user:t0k3n@hooks.example.org:8443/p/T0K3N") == "hooks.example.org"
    tried = []

    def urlopen(req, timeout):
        tried.append(req)
        raise OSError("refused")
    monkeypatch.setattr(notify.urllib.request, "urlopen", urlopen)
    err = notify._post(p.root, "https://hooks.example.org/x", [dict(text="a"), dict(text="b")])
    assert err and len(tried) == 2
    d = L.load(p)
    d["stages"]["import"]["over"] = True
    L.save(p, d)
    t = SimpleNamespace(p=p, d=L.load(p), note=lambda *a, **k: None)
    notify.notify_step(t)
    assert not [i for i in L.load(p).get("attention") or () if i["kind"] == "ended"]
    idle = L.load(p)["notify"]["idle_at"]
    assert idle
    d = L.load(p)
    d["notify"]["idle_at"] = idle - notify.ENDED_SETTLE_S - 1
    L.save(p, d)
    t = SimpleNamespace(p=p, d=L.load(p), note=lambda *a, **k: None)
    notify.notify_step(t)
    assert [i["kind"] for i in L.load(p)["attention"]] == ["ended"]
