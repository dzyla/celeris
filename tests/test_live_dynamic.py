# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Live session's choices changed while it collects (livesession.py, pickthreshold.py, curate.py; CPU, ~10 s):

- the pick stage's threshold and contamination limits, previewed from the stored candidates and changed on the same
  job - "Apply to new micrographs" (what was extracted stays) or "Apply to all and re-extract" (a new Extract job of
  the stage once the pick job has applied it; the old one keeps its particles; continuous 2D starts again from the
  old 2D job's classes);
- the micrograph gate (Curate) as a live job: its limits and hand verdicts change at any time, applied to every
  micrograph, its numbers following new micrographs;
- the particle filter's rules on its card with what passed the last round;
- the select stage's rule hand carrying the user's choice on to every new 2D round (by the particles each class
  shares with the choice), until the user changes it; carry off = a waiting Select each round, as before.

Wanted from a Live session: adjust the picking threshold during live picking and apply it to new micrographs or to
all (re-extracting them); curate micrographs and particles as a live job with a dynamic selection, not a one-time
job; after every 2D round a live select gate (auto or by hand) that updates as the 2D runs and finishes.

    CELERIS_DEVICE=cpu pytest -q tests/test_live_dynamic.py
"""
import json
import os

import numpy as np
import pytest

from celeris import curate as cu
from celeris import gpu
from celeris import livesession as L
from celeris import pickthreshold as pt
from celeris import scheduler
from test_live_gate import _mic, _round, _rows, _session

needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


def _cands(p, pk, movies, rng, n=60):
    """Stored candidates of a blob Pick on these micrographs, as pipeline.process_movie_pick leaves them: score,
    local_std, local_mean, auto_th, keep at the automatic threshold 0.5."""
    for m in movies:
        sc = rng.uniform(0, 1, n)
        cols = dict(xy_a=rng.uniform(100, 4000, (n, 2)), score=sc, local_std=rng.uniform(0, 3, n),
                    local_mean=rng.uniform(-2, 2, n), auto_th=np.full(n, 0.5))
        keep = (sc >= 0.5) & (cols["local_std"] <= 2.0)
        p.add_picks(p.job(pk.id), int(m), cols, keep, 0.5)


def test_preview_matches_what_a_change_keeps(tmp_path):
    """preview() counts from the stored candidates exactly what set_threshold then keeps (threshold and max_std),
    next to what the job keeps now; nothing is changed by a preview."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, gate=None)
    _cands(p, pk, movies, rng)
    before = int(p.pick_table(pk)["n_kept"].sum())
    v = pt.preview(p, pk, 0.3, max_std=2.5)
    assert v["now"]["picks"] == before and v["sampled"] == 3 and not v["new"]["estimated"]
    assert v["values_new"]["threshold"] == 0.3 and v["values_new"]["max_std"] == 2.5
    assert v["score_range"][0] < 0.1 and v["score_range"][1] > 0.9 and v["auto_median"] == 0.5
    assert int(p.pick_table(pk)["n_kept"].sum()) == before                     # a preview changes nothing
    r = pt.set_threshold(p, pk, 0.3, None, choice="here", max_std=2.5)
    assert r["changed"]
    z = p.table(pk, "picks").read(["score", "keep", "local_std"])
    want = (z["score"] >= 0.3) & (z["local_std"] <= 2.5)
    assert np.array_equal(np.asarray(z["keep"], bool), want)
    assert int(p.pick_table(pk)["n_kept"].sum()) == v["new"]["picks"] == int(want.sum()) > before
    assert p.job(pk.id).params["max_std"] == 2.5
    assert pt.preview(p, pk, pt.SAME)["new"]["picks"] == v["new"]["picks"]     # as it is now
    pt.undo(p, pk, choice="here")
    assert p.job(pk.id).params["max_std"] == 2.0 and p.job(pk.id).params["threshold"] is None
    assert int(p.pick_table(pk)["n_kept"].sum()) == before                     # automatic per micrograph, exactly


def test_pick_limits_apply_to_new_or_all_and_reextract(tmp_path):
    """From the Live page: "new" changes the pick job only (the Extract keeps its job and particles); "all" also makes
    a new Extract job of the stage on the same picks once the pick job applied the change (the old one stopped as
    replaced, its particles kept, said on the card); continuous 2D then starts again on the new extraction from the
    old 2D job's last classes (live_start_classes)."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, gate=None)
    _cands(p, pk, movies, rng)
    for m in movies[:2]:
        z = p.table(pk, "picks").read(["x_a", "y_a", "keep"], movies=[m])
        xy = np.stack([z["x_a"], z["y_a"]], 1)[np.asarray(z["keep"], bool)]
        p.add_particles(p.job(ex.id), int(m), xy, rng.standard_normal((len(xy), 8, 8)).astype(np.float32), 4.0)
    n_ex = len(p.table(ex, "particles").read(["uid"])["uid"])
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    p.write_mrc(c2.out("classes.mrcs"), np.zeros((4, 16, 16), np.float32), 4.0)
    _round(p, c2, 1)
    L.set_stage(p, "class2d", job=c2.id, state="running", options=dict(min_particles=1))
    row = _rows(p)["pick"]["limits"]
    assert row["threshold"] is None and row["max_std"] == 2.0 and row["kind"] == "blob"
    r = L.set_pick_limits(p, threshold=0.4, apply="new")
    assert r["changed"] and r["reextract"] is None and p.job(pk.id).params["threshold"] == 0.4
    L.tick(p)
    assert L.load(p)["stages"]["extract"]["job"] == ex.id and len(p.jobs("Extract")) == 1
    assert len(p.table(ex, "particles").read(["uid"])["uid"]) == n_ex             # what was extracted stays
    assert any("micrographs extracted from now on" in e["text"] for e in L.load(p)["events"])
    r = L.set_pick_limits(p, threshold=0.2, max_std=3.0, apply="all")
    assert r["reextract"]["pick"] == pk.id and r["reextract"]["old"] == ex.id
    did = L.tick(p)
    st = L.load(p)["stages"]["extract"]
    new = p.job(st["job"])
    assert new.id != ex.id and new.type == "Extract" and int(new.params["picks"]) == pk.id, did
    assert int(new.params["live_reextract_of"]) == ex.id and new.params.get("live")
    assert p.job(ex.id).params.get("live_replaced") and "reextract" not in st
    assert st["reextracted"]["old_particles"] == n_ex and st["reextracted"]["new"] == new.id
    assert len(p.table(ex, "particles").read(["uid"])["uid"]) == n_ex             # the old job's particles kept
    assert _rows(p)["extract"]["reextracted"]["old"] == ex.id
    # continuous 2D on the new extraction: the old live job stopped (its extraction was), a new one from its classes
    p.set_status(p.job(ex.id), "cancelled", dict(error="stopped by the session"))
    for m in movies:
        z = p.table(pk, "picks").read(["x_a", "y_a", "keep"], movies=[m])
        xy = np.stack([z["x_a"], z["y_a"]], 1)[np.asarray(z["keep"], bool)]
        p.add_particles(p.job(new.id), int(m), xy, rng.standard_normal((len(xy), 8, 8)).astype(np.float32), 4.0)
    p.set_status(p.job(c2.id), "cancelled", dict(p.summary_of(c2), error="stopped by the session"))
    p.set_params(p.job(c2.id), live_replaced=True)
    did = L.tick(p)
    c2b = p.job(L.load(p)["stages"]["class2d"]["job"])
    assert c2b.id != c2.id and int(c2b.params["particles"]) == new.id, did
    assert int(c2b.params["live_start_classes"]) == c2.id
    assert any("starts from" in e["text"] for e in L.load(p)["events"])


def test_reextract_waits_for_a_running_pick_job_to_apply(tmp_path):
    """A running pick job applies a threshold before its next micrograph: the new Extract is made only once its
    threshold_applied has reached the revision of the request."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, gate=None)
    _cands(p, pk, movies, rng)
    p.set_status(p.job(pk.id), "running", {})
    r = L.set_pick_limits(p, threshold=0.3, apply="all")
    assert r["pending"]
    L.tick(p)
    assert L.load(p)["stages"]["extract"]["job"] == ex.id
    assert _rows(p)["extract"]["reextract"]["pick"] == pk.id                  # (the card: waiting for it)
    j = p.job(pk.id)
    p.set_params(j, threshold_applied=dict(rev=pt._rev(j.params), n=0))          # (the running job's reflag)
    L.tick(p)
    assert L.load(p)["stages"]["extract"]["job"] != ex.id


def test_micrograph_gate_is_a_live_job(tmp_path):
    """A one-time Curate (mode review, confirmed) chosen as the gate becomes live: its limits change on the Live page
    and apply at once to every micrograph (what the pick job passes), hand verdicts change on the finished job, the
    numbers follow new micrographs, each change is in the audit trail; the former gate is an ordinary job again."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0, 6.0, 7.0, 12.0), gate=None)
    g = p.new_job("Curate", dict(micrographs=mc.id, mode="review"), [mc], "ctf8A")
    p.set_status(g, "waiting", {})
    cu.confirm(p, g)
    assert [cu.accepted(p, g, m) for m in movies] == [True, True, True, False]
    L.set_stage(p, "micgate", job=g.id, state="running")
    did = L.tick(p)
    g = p.job(g.id)
    assert g.params.get("live") and cu.is_live(g) and int(p.job(pk.id).params["curate"]) == g.id, did
    row = _rows(p)["micgate"]
    assert row["editable"] and row["settings"]["max_ctf_fit_a"] == 8.0 and row["live"]["state"] == "judging"
    rev = cu.revision(p, g)
    out = cu.set_live_settings(p, g, dict(max_ctf_fit_a=6.5))
    assert out["live"] and out["settings"]["max_ctf_fit_a"] == 6.5
    assert [cu.accepted(p, g, m) for m in movies] == [True, True, False, False]
    assert cu.revision(p, g) != rev                               # a live pick job looks again at once
    assert p.summary_of(g)["accepted"] == 2 and _rows(p)["micgate"]["rejected"] == 2
    cu.set_decision(p, g, [movies[2]], True)                      # by hand, on the finished live job
    assert cu.accepted(p, g, movies[2]) and p.summary_of(g)["kept_by_you"] == 1
    from celeris import audit
    acts = [e["action"] for e in audit.entries(p)]
    assert "curation.limits_changed" in acts
    # a new micrograph: judged by the limits it has, its numbers up to date at the next refresh
    (tmp_path / "movies" / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(tmp_path / "movies" / "m9.tif")])
    m9 = int(p.movies()["id"].max())
    _mic(p, mc, m9, 5.5)
    cu.refresh_live(p, p.job(g.id), force=True)
    assert p.summary_of(g)["micrographs"] == 5 and p.summary_of(g)["accepted"] == 4
    assert cu.accepted(p, p.job(g.id), m9)
    # another gate chosen: this one is an ordinary job again (no live editing)
    L.set_stage(p, "micgate", job="panel")
    assert not p.job(g.id).params.get("live") and not cu.is_live(p.job(g.id))
    with pytest.raises(ValueError):
        cu.set_live_settings(p, g, dict(max_ctf_fit_a=9.0))


def test_panel_gate_limits_from_the_live_card(tmp_path):
    """The panel gate (the Motion & CTF page's micrograph panel): the card's limits are saved on that panel."""
    from celeris import miclimits as ml
    p, mc, pk, ex, movies, rng = _session(tmp_path)
    L.tick(p)
    g = p.job(L.load(p)["stages"]["micgate"]["job"])
    assert cu.is_panel(g) and _rows(p)["micgate"]["editable"]
    cu.set_live_settings(p, g, dict(max_ctf_fit_a=15.0))
    assert ml.state(p, mc)["limits"]["ctf_fit_a"] == [None, 15.0]
    assert all(cu.accepted(p, g, m) for m in movies)


def test_particle_filter_card_shows_rules_and_last_round(tmp_path):
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, picked=(0, 1, 2), extracted=(0, 1, 2), gate=None)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1)
    p.write_summary(p.job(c2.id), dict(p.summary_of(c2), gate=dict(rules=[dict(col="score", min=0.5)], passed=60,
                                                                    of=120)))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "gate", state="running", options=dict(rules=[dict(col="score", min=0.6, max=None)]))
    row = _rows(p)["gate"]
    assert row["rules"] == [dict(col="score", min=0.6, max=None)]
    assert row["last_round"] == dict(job=c2.name, round=1, passed=60, of=120, rules=[dict(col="score", min=0.5)])


def _hand(tmp_path, carry=True):
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, picked=(0, 1, 2), extracted=(0, 1, 2), gate=None)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1)
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", state="running", options=dict(rule="hand", carry=carry))
    L.tick(p)
    s1 = p.job(L.load(p)["stages"]["select"]["job"])
    assert s1.status == "waiting"
    return p, c2, s1


def test_hand_choice_is_carried_to_every_new_round(tmp_path, monkeypatch):
    """Your choice of round 1 goes on to round 2 by the particles: _round puts particle i in class (i + rnd) % 2, so
    round 1's class 1 (even i) is round 2's class 2 - kept, as a finished Select made by the session (carried_from:
    your choice), that ab initio / refine take. A choice made on the 2D page later is taken over the carried one and
    carried from then on. A carry that would keep nothing asks again (a waiting Select)."""
    p, c2, s1 = _hand(tmp_path)
    scheduler.complete_select(p, s1, [1], round=1)
    kept1 = set(np.asarray(p.selected_uids(s1)).tolist())
    _round(p, c2, 2)
    did = L.tick(p)
    s2 = p.job(L.load(p)["stages"]["select"]["job"])
    assert s2.id != s1.id and s2.status == "finished" and s2.params["classes"] == [2], did
    assert int(s2.params["carried_from"]) == s1.id and s2.params["source_round"] == 2
    assert set(np.asarray(p.selected_uids(s2)).tolist()) == kept1             # the same particles
    g = _rows(p)["select"]["gallery"]
    assert g["carried"] and g["chosen"] == [2] and g["round"] == 2 and g["carried_from"] == s1.name
    assert [r["by"] for r in g["rounds"]] == ["carried", "you"]
    L.tick(p)
    assert L.load(p)["stages"]["select"]["job"] == s2.id                      # once per round
    mine = scheduler.complete_select(p, c2, [1, 2], round=2)                  # changed on the gallery
    L.tick(p)
    assert L.load(p)["stages"]["select"]["job"] == mine.id
    _round(p, c2, 3)
    L.tick(p)
    s3 = p.job(L.load(p)["stages"]["select"]["job"])
    assert s3.params["classes"] == [1, 2] and int(s3.params["carried_from"]) == mine.id
    _round(p, c2, 4)                                                          # carried from a carried one: the
    L.tick(p)                                                                 # card names your own choice
    g4 = _rows(p)["select"]["gallery"]
    assert g4["carried_from"] == mine.name and g4["carried_round"] == 2, g4
    assert "your choice of round 2" in str(_rows(p)["select"].get("why")), _rows(p)["select"].get("why")
    # a carry that keeps nothing: your choice is asked for (a waiting Select)
    monkeypatch.setattr(L, "carry_choice", lambda prj, base, c: ([], "0 classes by their particles"))
    _round(p, c2, 5)
    did = L.tick(p)
    s4 = p.job(L.load(p)["stages"]["select"]["job"])
    assert s4.status == "waiting" and any("keeps no class" in t for t in did), did


def test_hand_without_carry_asks_every_round(tmp_path):
    p, c2, s1 = _hand(tmp_path, carry=False)
    scheduler.complete_select(p, s1, [1], round=1)
    _round(p, c2, 2)
    L.tick(p)
    s2 = p.job(L.load(p)["stages"]["select"]["job"])
    assert s2.id != s1.id and s2.status == "waiting" and not s2.params.get("carried_from")


def test_carry_after_reextraction_votes_by_particles(tmp_path):
    """A re-extraction gives a new 2D job started from the old one's classes: your choice of the old job's round goes
    on to the new job's first round by the particles (the uids of the same picks are the same in both)."""
    p, c2, s1 = _hand(tmp_path)
    scheduler.complete_select(p, s1, [2], round=1)
    ex = p.job(int(c2.params["particles"]))
    c2b = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True, live_start_classes=c2.id), [ex], "live2")
    p.set_status(c2b, "running", {})
    _round(p, c2b, 2)                                       # round 2's numbering: class 1 = round 1's class 2
    L.set_stage(p, "class2d", job=c2b.id, state="running")
    did = L.tick(p)
    s = p.job(L.load(p)["stages"]["select"]["job"])
    assert s.status == "finished" and int(s.params["source"]) == c2b.id and s.params["classes"] == [1], did
    keep, how = L.carry_choice(p, s1, p.job(c2b.id))
    assert keep == [1] and "2 classes by their particles" in how


def test_movie_stage_counts_read_in_the_users_terms(tmp_path):
    """A session's Pick: "running: 260 of 260 micrographs" while Motion & CTF had made 411 and Curate passed
    266 - nothing said that the denominator was the gate's. The cards and the job's progress now say done of what the
    gate passes, of how many made, how many it left out and why."""
    from celeris import pipeline as pl
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0, 5.0, 5.0, 12.0), picked=(0, 1), extracted=(0,))
    L.tick(p)
    g = p.job(L.load(p)["stages"]["micgate"]["job"])
    c = _rows(p)["pick"]["counts"]
    assert (c["done"], c["passed"], c["made"], c["gate"]) == (2, 3, 4, g.name), c
    assert c["text"].startswith(f"2 picked of 3 passed by {g.name} (4 micrographs made; 1 left out: 1 fail CTF fit"), c
    e = _rows(p)["extract"]["counts"]
    assert e["text"] == f"1 extracted of 2 passed by {g.name} (2 micrographs picked; none left out)", e
    m = pl.live_counts(p, p.job(mc.id))
    assert m["text"] == "4 made of 4 movies"
    pl._refresh(p, p.job(pk.id), 2, 2, live=True)              # the job's own progress (the rail, its page's header)
    pr = p.summary_of(pk)["progress"]
    assert (pr["movies_done"], pr["movies_to_do"], pr["made"]) == (2, 3, 4) and pr["text"] == c["text"]


def test_counts_say_what_was_picked_before_the_gate_left_it_out(tmp_path):
    """A limit tightened after a micrograph was picked: it counts as left out, not as passed, and the card says that
    it was picked before (the earlier count read "3 picked of 3 passed" while the gate passed 2)."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0, 5.0, 5.0, 12.0), picked=(0, 1, 3))
    L.tick(p)
    g = p.job(L.load(p)["stages"]["micgate"]["job"])
    c = _rows(p)["pick"]["counts"]
    assert (c["done"], c["passed"], c["made"], c["late"]) == (2, 3, 4, 1), c
    assert c["text"].endswith("1 picked before the gate left them out)") and f"passed by {g.name}" in c["text"], c


def _round_as(p, c2, rnd, cls):
    """A continuous Class2D's round with the given class of each particle (0-based, in the extraction's order)."""
    ex = p.job(int(c2.params["particles"]))
    t = p.table(ex, "particles").read(["uid"])
    cls = np.asarray(cls, np.int32)
    p.table(c2, "particles").write(dict(uid=np.asarray(t["uid"]), cls=cls), np.asarray(t["movie"], np.uint32))
    K = int(cls.max()) + 1
    rows = [dict(cls=str(k + 1), particles=int((cls == k).sum()), res_a=10.0) for k in range(K)]
    p.write_summary(p.job(c2.id), dict(particles=len(cls), table=rows, round=rnd, live=dict(state="waiting", round=rnd)))


def test_carried_choice_does_not_drift_round_by_round(tmp_path):
    """A carried choice is voted by the particles YOU judged, not by the carried selection of the round before. Each
    carry keeps a whole class where most of its voters were kept, minority included; voting with that carried
    selection next round counted those minorities as kept, so the kept set only grew: EMPIAR-10097 in Live, 17 of 50
    classes chosen (11,813 of 20,170 particles) became 30, 43 and then all 50 classes (94,040 particles, 100 %) by
    round 4; EMPIAR-10671 10 classes became 25 (5,228 particles you had left out inside). Here: round 2 keeps class 1
    (40 you kept + 30 you left out, a majority); round 3 puts those 30 with 20 more you left out - kept by the
    carried round 2's vote (30 against 20), left out by yours (0 against 50)."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, picked=(0, 1, 2), extracted=(0, 1, 2), gate=None)
    n = len(p.table(ex, "particles").read(["uid"])["uid"])
    assert n == 120
    i = np.arange(n)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round_as(p, c2, 1, i % 3)                                   # A = i % 3 == 0 (yours), B = 1, C = 2
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", state="running", options=dict(rule="hand", carry=True))
    L.tick(p)
    s1 = p.job(L.load(p)["stages"]["select"]["job"])
    scheduler.complete_select(p, s1, [1], round=1)
    A, B, C = i[i % 3 == 0], i[i % 3 == 1], i[i % 3 == 2]
    r2 = np.zeros(n, int)
    r2[B[30:]], r2[C[:30]], r2[C[30:]] = 1, 1, 2                 # class 1 = A + 30 B, 2 = 10 B + 30 C, 3 = 10 C
    _round_as(p, c2, 2, r2)
    L.tick(p)
    s2 = p.job(L.load(p)["stages"]["select"]["job"])
    assert s2.status == "finished" and s2.params["classes"] == [1] and int(s2.params["carried_from"]) == s1.id
    r3 = np.zeros(n, int)
    r3[B[:30]], r3[C[:20]] = 1, 1                                # class 2 = the 30 B round 2 kept + 20 C
    r3[B[30:]], r3[C[20:]] = 2, 2                                # class 3 = 10 B + 20 C
    _round_as(p, c2, 3, r3)
    L.tick(p)
    s3 = p.job(L.load(p)["stages"]["select"]["job"])
    assert s3.status == "finished" and s3.id != s2.id and int(s3.params["carried_from"]) == s2.id
    assert s3.params["classes"] == [1], s3.params
    assert set(np.asarray(p.selected_uids(s3)).tolist()) == set(np.asarray(p.selected_uids(s1)).tolist())


def test_choice_made_on_an_older_round_is_moved_to_the_newest(tmp_path):
    """A choice made on round 1's gallery while round 2 finished (EMPIAR-10671 in Live: a round every 80-120 s, four
    choices in a row refused) is applied to round 1's classes - kept by the job (jobs.keep_live_round) - and moved to
    round 2 by its particles: a class of round 2 is kept when most of its particles were in the chosen classes. A round
    no longer kept is refused as before."""
    from celeris import jobs
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, picked=(0, 1, 2), extracted=(0, 1, 2), gate=None)
    n = len(p.table(ex, "particles").read(["uid"])["uid"])
    i = np.arange(n)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round_as(p, c2, 1, i % 3)
    jobs.keep_live_round(p, p.job(c2.id), 1)
    s1 = scheduler.waiting_select(p, c2)
    r2 = np.where(i % 3 == 0, 2, np.where(i % 3 == 1, 0, 1))         # round 2: the same groups, numbered anew
    r2[:6] = 0                                                         # (a few particles moved)
    _round_as(p, c2, 2, r2)
    jobs.keep_live_round(p, p.job(c2.id), 2)
    sel = scheduler.complete_select(p, s1, [1], round=1)             # class 1 of round 1 = i % 3 == 0 = class 3 now
    assert sel.status == "finished" and sel.params["classes"] == [3], sel.params
    assert sel.params["chosen_round"] == 1 and sel.params["chosen_classes"] == [1] and sel.params["moved_to_round"] == 2
    assert sel.params["moved_classes"] == [3] and "moved to round 2" in sel.params.get("note", "") + str(
        p.summary_of(sel)), sel.params                                    # (the page and the Live card say so)
    kept = set(np.asarray(p.selected_uids(sel)).tolist())
    uid = np.asarray(p.table(ex, "particles").read(["uid"])["uid"])
    assert kept == set(uid[r2 == 2].tolist())
    with np.load(os.path.join(sel.data_path, "moved_voters.npz")) as z:  # a later carry votes with what you judged
        assert set(z["kept"].tolist()) == set(uid[i % 3 == 0].tolist())
    from celeris import livesession as ls
    d = ls.load(p)                                                       # Carry my choice off: each round is yours
    d["stages"]["class2d"]["job"], d["stages"]["select"]["options"]["carry"] = c2.id, False
    with open(ls.path(p), "w", encoding="utf-8") as f:
        json.dump(d, f)
    s3 = scheduler.waiting_select(p, c2)
    _round_as(p, c2, 3, r2)
    jobs.keep_live_round(p, p.job(c2.id), 3)
    try:
        scheduler.complete_select(p, s3, [3], round=2)
        raise AssertionError("a late choice was moved with carry off")
    except ValueError as e:
        assert "Carry my choice is off" in str(e), e
    d["stages"]["select"]["options"]["carry"] = True
    with open(ls.path(p), "w", encoding="utf-8") as f:
        json.dump(d, f)
    s2 = scheduler.waiting_select(p, c2)
    try:
        scheduler.complete_select(p, s2, [1], round=0)                   # not kept: refused
        raise AssertionError("a choice on a round that is not kept was taken")
    except ValueError as e:
        assert "while you chose" in str(e)
    for r in range(3, 3 + jobs.LIVE_ROUNDS_KEPT):                       # only the last rounds are kept
        jobs.keep_live_round(p, p.job(c2.id), r)
    assert jobs.live_round_table(p.job(c2.id), 1) is None and jobs.live_round_table(p.job(c2.id), r) is not None


def test_a_pause_while_the_tick_runs_is_not_undone(tmp_path):
    """The tick made a queued movie job live with the stage's state as it read it at its start: a Pause pressed after
    that read set live_paused, then the tick wrote live_paused False - the card said paused while the job took new
    movies. The state is now read again under the live.json lock, with the job's parameters written there."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 2, gate=None)
    p.set_status(p.job(mc.id), "queued", {})
    t = L._Tick(p, lambda *a: None)                              # the tick reads live.json: motion running
    L.set_stage(p, "motion", state="paused")                     # the Pause, while it runs
    assert p.job(mc.id).params.get("live_paused") is True
    L._t_chain(t)
    assert p.job(mc.id).params.get("live_paused") is True, "the tick undid the Pause"


def test_a_job_chosen_while_the_tick_makes_one_stays_the_stages(tmp_path):
    """A job the user gave the stage while the tick was making its own successor was overwritten by the tick's merge
    (its job field), and confirm() looked only at the stage's state. The tick's own job is now given up (cancelled)
    when the stage's job changed since the tick read live.json."""
    import pytest
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 2, gate=None)
    c2 = p.new_job("Class2D", dict(particles=ex.id, n_classes=2), [ex], "a")
    mine = p.new_job("Class2D", dict(particles=ex.id, n_classes=3), [ex], "mine")
    L.set_stage(p, "class2d", job=c2.id, state="running")
    t = L._Tick(p, lambda *a: None)
    L.set_stage(p, "class2d", job=mine.id)                       # the user's choice, while the tick runs
    made = p.new_job("Class2D", dict(particles=ex.id, n_classes=4), [ex], "tick's")
    p.set_status(made, "queued", {})
    with pytest.raises(L._Halted):
        t.use("class2d", made)
    t.flush(always=True)
    assert L.load(p)["stages"]["class2d"]["job"] == mine.id
    assert p.job(made.id).status == "cancelled"


def test_a_pause_while_the_tick_starts_continuous_2d_again_is_not_undone(tmp_path, monkeypatch):
    """The tick read the 2D stage as running, then (after its memory and retry checks) wrote live_paused False on the
    continuous Class2D it was starting again: a Pause pressed in between was undone on the job. The state is now read
    again under the live.json lock with the parameters written there."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 2, picked=(0, 1), extracted=(0, 1), gate=None)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True, n_classes=2), [ex], "live")
    p.set_status(c2, "failed", dict(error="the process ended without finishing"))
    L.set_stage(p, "class2d", job=c2.id, state="running", options=dict(min_particles=1))
    real = L._retry

    def retry(t, k, j):                                          # the Pause lands here, after act()
        L.set_stage(p, "class2d", state="paused")
        return real(t, k, j)
    monkeypatch.setattr(L, "_retry", retry)
    monkeypatch.setattr(L, "_mem_down", lambda *a, **k: None)
    t = L._Tick(p, lambda *a: None)
    try:
        L._t_class2d(t)
    except L._Halted:
        pass
    j = p.job(c2.id)
    assert j.params.get("live_paused") is True, (j.status, j.params.get("live_paused"), t.st["class2d"].get("why"))
    assert j.status != "queued"


def test_a_stage_cleared_while_the_tick_makes_its_job_gets_no_job(tmp_path):
    """confirm() took a stage whose job the user cleared meanwhile (job None) as the tick's own: the job it made stayed
    queued with no stage holding it. Only the tick's own job number counts as its own now."""
    import pytest
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 2, gate=None)
    c2 = p.new_job("Class2D", dict(particles=ex.id, n_classes=2), [ex], "a")
    L.set_stage(p, "class2d", job=c2.id, state="running")
    t = L._Tick(p, lambda *a: None)
    L.set_stage(p, "class2d", job="")                            # cleared by the user, while the tick runs
    made = p.new_job("Class2D", dict(particles=ex.id, n_classes=4), [ex], "tick's")
    p.set_status(made, "queued", {})
    with pytest.raises(L._Halted):
        t.use("class2d", made)
    t.flush(always=True)
    assert L.load(p)["stages"]["class2d"].get("job") is None
    assert p.job(made.id).status == "cancelled"
