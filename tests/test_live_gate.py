# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Live session's micrograph gate (between Motion & CTF and Pick) and the select stage's rule "hand"
(livesession.py; curate.py mode panel; miclimits.verdicts; deeppick.LiveGate; CPU, instant).

A Live session picked micrographs the Motion & CTF page's limits marked as bad: nothing between
motion correction and picking judged them. The gate makes the pick stage take only the micrographs the panel's limits
and hand verdicts pass, judged when each one is reached, so a limit changed mid-session applies at once.

    pytest -q tests/test_live_gate.py
"""
import json
import socket
import time
from types import SimpleNamespace

import numpy as np

from celeris import curate as cu
from celeris import livesession as L
from celeris import miclimits as ml
from celeris import scheduler
from celeris.project import Project


def _mic(p, mc, m, fit=5.0, astig=0.0):
    path = p.job(mc.id).per_movie("Micrographs", p.movie(int(m)), ".mrc")
    p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
    ctf = SimpleNamespace(defocus_u=15000.0 + astig, defocus_v=15000.0, angle=0.0, fit_res_a=fit)
    p.add_micrograph(p.job(mc.id), int(m), path, 1.0, (64, 64), ctf)


def _picks(p, pk, m, n, rng):
    xy = rng.uniform(100, 4000, (n, 2))
    p.add_picks(p.job(pk.id), int(m), dict(xy_a=xy, score=rng.uniform(0, 1, n)), np.ones(n, bool), 0.1)
    return xy


def _particles(p, ex, m, xy, rng):
    p.add_particles(p.job(ex.id), int(m), xy, rng.standard_normal((len(xy), 8, 8)).astype(np.float32), 4.0,
                    columns=dict(score=rng.uniform(0, 1, len(xy)).astype(np.float32)))


def _session(tmp_path, fits=(5.0, 5.0, 5.0, 12.0), picked=(), extracted=(), gate="running", n=40):
    """Import -> MotionCtf (micrographs with these CTF fits, Å) -> Pick -> Extract; picks on the movies `picked` (by
    index), particles on `extracted`; the stages running, the micrograph gate in state `gate`."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(len(fits)):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    movies = [int(m) for m in p.movies()["id"]]
    for i, (m, f) in enumerate(zip(movies, fits)):
        _mic(p, mc, m, f)
        if i in picked:
            xy = _picks(p, pk, m, n, rng)
            if i in extracted:
                _particles(p, ex, m, xy, rng)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    if gate:
        L.set_stage(p, "micgate", state=gate)
    L._sizes.clear()
    L._folder.clear()
    return p, mc, p.job(pk.id), p.job(ex.id), movies, rng


def _rows(p):
    return {r["stage"]: r for r in L.status(p)["stages"]}


def _over(p):
    """The collection over: no new movie for longer than the import stage's end_after_s."""
    L.set_stage(p, "import", options=dict(end_after_s=60.0))
    with p._db() as c:
        c.execute("UPDATE movies SET added=added-1000")


def test_gate_stage_follows_the_micrograph_panel(tmp_path):
    """The stage sits between Motion & CTF and Pick; its job (made by the session) is a Curate job in mode panel on the
    motion stage's MotionCtf, given to the pick job as its curate job. Its verdict is the panel's now: a limit saved on
    the panel changes what passes at once (no new job), and a stopped gate gives the pick job every micrograph again."""
    p, mc, pk, ex, movies, rng = _session(tmp_path)
    assert L.STAGES.index("micgate") == L.STAGES.index("motion") + 1 == L.STAGES.index("pick") - 1
    did = L.tick(p)
    g = p.job(L.load(p)["stages"]["micgate"]["job"])
    assert g.type == "Curate" and g.params["mode"] == "panel" and g.status == "finished"
    assert int(g.params["micrographs"]) == mc.id
    pk = p.job(pk.id)
    assert int(pk.params["curate"]) == g.id and g.id in pk.inputs, pk.params
    assert any("takes only the micrographs" in t for t in did), did
    assert [cu.accepted(p, g, m) for m in movies] == [True, True, True, False]     # CTF fit 12 Å > the default 10 Å
    row = _rows(p)["micgate"]
    assert (row["done"], row["rejected"], row["micrographs"]) == (3, 1, 4), row
    assert any(x.startswith("CTF fit ≤ 10") for x in row["limits"]), row["limits"]
    assert row["applied"] and row["rejected_by"] == {"ctf_fit_a": 1}
    # a limit tightened on the panel (Motion & CTF page): what passes changes at once, the gate job stays
    rev = cu.revision(p, g)
    ml.save(p, mc, limits={"ctf_fit_a": [None, 4.0]})
    assert cu.revision(p, g) != rev
    assert not any(cu.accepted(p, g, m) for m in movies)
    ml.save(p, mc, limits={"ctf_fit_a": [None, 8.0]}, hand={p.movie(movies[0])["stem"]: False,
                                                            p.movie(movies[3])["stem"]: True})
    assert [cu.accepted(p, g, m) for m in movies] == [False, True, True, True]      # hand verdicts win
    assert ml.state(p, mc)["used_by"] == [g.name]
    L.tick(p)
    assert L.load(p)["stages"]["micgate"]["job"] == g.id                            # no second gate job
    assert len(p.jobs("Curate")) == 1
    L.set_stage(p, "micgate", state="stopped")
    assert int(p.job(pk.id).params["curate"]) == 0                                  # off: every micrograph again


def test_pick_job_curate_of_its_own_is_adopted(tmp_path):
    """A picking job that already has a Curate job on these micrographs keeps it: the gate stage takes that job (no
    second gate), and stopping the gate leaves the user's own curate job on the pick job."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, gate=None)
    own = cu.curate_job(p, mc, cu.CurateSettings(mode="auto", max_ctf_fit_a=6.0))
    cu.run_curate(p, own, log=lambda *a, **k: None)
    p.update_params(p.job(pk.id), curate=own.id)
    L.set_stage(p, "micgate", state="running")
    did = L.tick(p)
    assert L.load(p)["stages"]["micgate"]["job"] == own.id, did
    assert len(p.jobs("Curate")) == 1
    L.set_stage(p, "micgate", state="stopped")
    assert int(p.job(pk.id).params["curate"]) == own.id                             # the user's own: kept


def test_old_session_gets_the_gate_in_the_pick_stages_state(tmp_path):
    """A live.json written before the gate existed (a session running at the time): the stage starts in the pick
    stage's state, and the next look makes the gate and gives it to the pick stage's job."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, gate=None)
    d = json.load(open(L.path(p), encoding="utf-8"))
    d["stages"].pop("micgate")
    json.dump(d, open(L.path(p), "w", encoding="utf-8"))
    assert L.load(p)["stages"]["micgate"]["state"] == "running"
    L.tick(p)
    g = L.load(p)["stages"]["micgate"]["job"]
    assert g and int(p.job(pk.id).params["curate"]) == g


def test_extract_left_out_by_the_gate_is_not_waiting(tmp_path):
    """A micrograph picked before the limits left it out is never extracted (the Extract's curate check): counted as
    "left" for the live Extract, it re-queued the finished Extract at every tick once the collection was over (and the
    card said "1 waiting"). Now it is not counted, and the gate's card says what happened to it."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 4, picked=(0, 1, 2, 3), extracted=(0, 1, 2))
    for j in (pk, ex):
        p.update_params(p.job(j.id), live=True)
    _over(p)
    ml.save(p, mc, hand={p.movie(movies[3])["stem"]: False})                       # left out after it was picked
    for _ in range(2):
        did = L.tick(p)
        assert not [t for t in did if "queued" in t or "Extract" in t.split(":")[0]], did
    assert p.job(ex.id).status == "finished" and p.job(pk.id).status == "finished"
    rows = _rows(p)
    assert rows["extract"].get("waiting", 0) == 0 and rows["pick"].get("waiting", 0) == 0, rows["extract"]
    assert "1 micrograph picked before the limits left them out" in rows["micgate"]["late"]
    assert "1 not extracted" in rows["micgate"]["late"]


def test_pick_not_waiting_for_rejected_micrographs(tmp_path):
    """Micrographs the gate rejects before the pick job reaches them are never picked: the live Pick is not "behind"
    by them (not re-queued once the collection is over), nor is the card's waiting count."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, picked=(0, 1, 2), extracted=(0, 1, 2))
    for j in (pk, ex):
        p.update_params(p.job(j.id), live=True)
    _over(p)
    did = L.tick(p)
    assert not [t for t in did if "queued" in t], did
    assert p.job(pk.id).status == "finished"
    assert _rows(p)["pick"].get("waiting", 0) == 0


def test_particles_of_micrographs_left_out_later_are_not_classified(tmp_path):
    """Micrographs picked and extracted before the limits left them out: their particles go to no later 2D round -
    a batch round's selection leaves them out (and says so), as does a continuous Class2D's round
    (jobs._live_round_source with its param live_gate)."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, picked=(0, 1, 2), extracted=(0, 1, 2))
    L.tick(p)
    g = L.load(p)["stages"]["micgate"]["job"]
    ml.save(p, mc, hand={p.movie(movies[1])["stem"]: False})
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=50))
    did = L.tick(p)
    assert any(t.startswith("Micrograph gate: 40 particles") for t in did), did
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    sel = p.job(int(c2.params["particles"]))
    assert len(p.selected_uids(sel)) == 80
    from celeris.jobs import _live_round_source
    out: dict = {}
    src, n_all = _live_round_source(p, ex.id, [], gate=g, out=out)
    assert (int(src.N), n_all, out["gated"], out["gated_micrographs"]) == (80, 120, 40, 1)
    assert not set(src.parts["celMovie"].astype(int)) & {movies[1]}
    L.set_stage(p, "class2d", job="", options=dict(continuous=True))      # continuous 2D: one job, the gate a param
    L.tick(p)
    c2b = p.job(L.load(p)["stages"]["class2d"]["job"])
    assert c2b.params.get("live") and int(c2b.params["live_gate"]) == g


def test_running_learned_picker_restarted_once_to_take_the_gate(tmp_path, monkeypatch):
    """A DeepPick running live in a process started before the gate (its code read its curate job once, at its start):
    it does not say it applies the gate (summary gate_applied), so REGATE_S after the gate was given it is stopped and
    resumed once (what it picked kept) - as a session's DeepPick was. A job that says it applies the gate, or that started
    after the gate was given, is left alone."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, gate=None)
    dp = scheduler.queue_job(p, "DeepPick", dict(micrographs=mc.id), dict(diameter_a=150.0))
    p.set_status(p.job(dp.id), "running", {})
    p.update_params(p.job(dp.id), live=True, run_pid=4_000_000 + dp.id, run_host=socket.gethostname(),
                    run_started=time.time() - 3600)
    L.set_stage(p, "pick", job=dp.id)
    stopped = []

    def stop(project, j, grace=15.0):
        j = project.job(j)
        stopped.append(j.id)
        project.set_status(j, "cancelled", dict(project.summary_of(j), error="stopped by the user"))
        return project.job(j.id)
    monkeypatch.setattr(scheduler, "stop", stop)
    L.set_stage(p, "micgate", state="running")
    L.tick(p)
    g = L.load(p)["stages"]["micgate"]["job"]
    assert int(p.job(dp.id).params["curate"]) == g
    L.tick(p)
    assert not stopped                                       # (given just now: it may take it at its next pass)
    monkeypatch.setattr(L.control, "REGATE_S", 0.0)
    p.write_summary(p.job(dp.id), dict(gate_applied=g))      # it says it applies it: left alone
    L.tick(p)
    assert not stopped
    p.write_summary(p.job(dp.id), {})                        # a job of an earlier version: says nothing
    did = L.tick(p)
    assert stopped == [dp.id], did
    assert any("started again so that it takes the gate" in t for t in did), did
    j = p.job(dp.id)                                         # resumed in the same look (its process gone): not
    assert j.status == "queued" and not j.params.get("live_regate")      # read as "stopped on its page" - the stage
    assert L.load(p)["stages"]["pick"]["state"] == "running"             # runs on
    p.set_status(j, "running", {})                           # the queue started it again (new code, after the gate)
    p.update_params(p.job(dp.id), run_started=time.time() + 1)
    L.tick(p)
    assert stopped == [dp.id]                                # once


def test_running_continuous_2d_restarted_between_rounds_to_take_the_gate(tmp_path, monkeypatch):
    """A continuous Class2D whose process started before the gate (its live summary never names the gate it applies)
    while particles of micrographs the gate now leaves out are extracted: stopped between rounds and started again as
    itself, once (its next rounds leave them out). Not while it classifies, not when it says it applies the gate, not
    when nothing extracted is left out."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, picked=(0, 1, 2), extracted=(0, 1, 2))
    for j in (pk, ex):
        p.update_params(p.job(j.id), live=True)
        p.set_status(p.job(j.id), "running", {})
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True, run_started=time.time() - 3600),
                   [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1)
    L.set_stage(p, "class2d", job=c2.id, state="running", options=dict(continuous=True, min_particles=50))
    stopped = []

    def stop(project, j, grace=15.0):
        j = project.job(j)
        stopped.append(j.id)
        project.set_status(j, "cancelled", dict(project.summary_of(j), error="stopped by the user"))
        return project.job(j.id)
    monkeypatch.setattr(scheduler, "stop", stop)
    monkeypatch.setattr(L.control, "REGATE_S", 0.0)
    L.tick(p)
    g = L.load(p)["stages"]["micgate"]["job"]
    assert int(p.job(c2.id).params["live_gate"]) == g and p.job(c2.id).params["live_gate_at"]
    L.tick(p)
    assert not stopped                                       # nothing extracted is left out: its rounds are right
    ml.save(p, mc, hand={p.movie(movies[1])["stem"]: False})
    sm = p.summary_of(p.job(c2.id))
    p.write_summary(p.job(c2.id), dict(sm, live=dict(sm["live"], state="classifying")))
    L.tick(p)
    assert not stopped                                       # (not inside a round)
    p.write_summary(p.job(c2.id), dict(sm, live=dict(sm["live"], gate=g)))
    L.tick(p)
    assert not stopped                                       # it says it applies the gate
    p.write_summary(p.job(c2.id), sm)
    did = L.tick(p)
    assert stopped == [c2.id], did
    assert any("between rounds" in t for t in did), did
    _particles(p, ex, movies[0], rng.uniform(100, 4000, (5, 2)), rng)    # (more particles: it goes on at once)
    did = L.tick(p)
    j = p.job(c2.id)
    assert j.status == "queued" and not j.params.get("live_regate"), did
    assert L.load(p)["stages"]["class2d"]["state"] == "running"


def test_live_gate_reads_the_curate_job_on_every_pass(tmp_path):
    """deeppick.LiveGate (DeepPick / FilamentNet): the gate given while the job runs is taken at its next pass, it says
    so (summary gate_applied), and micrographs it held back are looked at again at once when the gate's verdicts change
    (not after pipeline.LIVE_RETRY_S)."""
    from celeris.deeppick import LiveGate
    p, mc, pk, ex, movies, rng = _session(tmp_path, gate=None)
    dp = p.new_job("DeepPick", dict(micrographs=mc.id, curate=0, live=True), [mc], "net")
    lg = LiveGate(p, dp, log=lambda *a: None)
    assert all(lg.accepted(m) for m in movies)
    g = L.panel_gate(p, p.job(mc.id))
    p.set_params(p.job(dp.id), curate=g.id)
    lg.now()
    assert p.summary_of(p.job(dp.id))["gate_applied"] == g.id
    assert [lg.accepted(m) for m in movies] == [True, True, True, False]
    lg.tried[movies[3]] = time.time()
    lg.now()
    assert movies[3] in lg.tried                             # nothing changed: held back as before
    ml.save(p, mc, limits={"ctf_fit_a": [None, 15.0]})
    lg.now()
    assert not lg.tried and lg.accepted(movies[3])           # looser limits: it passes, looked at again now


# ------------------------------------------------------------------------------------------------ select by hand
def _round(p, c2, rnd, res=(8.0, 20.0)):
    """A continuous Class2D's round: its classes, particle table and summary (round) as jobs._live_class2d leaves
    them while it runs."""
    ex = p.job(int(c2.params["particles"]))
    t = p.table(ex, "particles").read(["uid"])
    uids = np.asarray(t["uid"])
    cls = (np.arange(len(uids)) + rnd) % len(res)
    p.table(c2, "particles").write(dict(uid=uids, cls=cls.astype(np.int32)), np.asarray(t["movie"], np.uint32))
    rows = [dict(cls=str(k + 1), particles=int((cls == k).sum()), res_a=r) for k, r in enumerate(res)]
    p.write_summary(p.job(c2.id), dict(particles=len(uids), table=rows, round=rnd,
                                       live=dict(state="waiting", round=rnd)))


def test_select_by_hand_one_waiting_select_at_a_time(tmp_path):
    """Rule hand: each 2D round gets a Select waiting for the user's choice - one at a time (no new one while it
    waits; the card says a newer round is done); once chosen, the next comes from the newest round. Ab initio takes
    the newest FINISHED choice, also while a newer Select waits. A choice made on a gallery of an older round is
    refused (classes are numbered anew each round)."""
    R3 = (8.0, 20.0, 20.0)                                       # (ab initio from 2D classes takes 3 or more)
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, picked=(0, 1, 2), extracted=(0, 1, 2),
                                          gate=None)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1, res=R3)
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", state="running", options=dict(rule="hand", carry=False))   # (carry: test_live_dynamic)
    L.set_stage(p, "abinitio", state="running", options=dict(min_particles=10))
    did = L.tick(p)
    s1 = p.job(L.load(p)["stages"]["select"]["job"])
    assert s1.status == "waiting" and s1.params["source"] == c2.id and s1.params["source_round"] == 1, did
    assert not p.jobs("InitialModel").shape[0]                     # nothing chosen yet: ab initio waits
    assert _rows(p)["select"]["choose"] == s1.name
    _round(p, c2, 2, res=R3)
    did = L.tick(p)
    assert L.load(p)["stages"]["select"]["job"] == s1.id and len(p.jobs("Select")) == 1, did
    assert "round 2 is done since" in _rows(p)["select"]["why"]
    try:
        scheduler.complete_select(p, s1, [1, 2, 3], round=1)             # the gallery of round 1, round 2 done since
        raise AssertionError("a choice on an older round's classes was taken")
    except ValueError as e:
        assert "while you chose" in str(e)
    scheduler.complete_select(p, s1, [1, 2, 3], round=2)
    assert p.job(s1.id).status == "finished" and p.job(s1.id).params["source_round"] == 2
    _round(p, c2, 3, res=R3)
    did = L.tick(p)
    s2 = p.job(L.load(p)["stages"]["select"]["job"])
    assert s2.id != s1.id and s2.status == "waiting" and s2.params["source_round"] == 3, did
    ab = p.jobs("InitialModel")
    assert len(ab) == 1, did                                       # from the finished choice, s2 waiting
    assert int(json.loads(ab["params"].iloc[0])["select"]) == s1.id
    L.tick(p)
    assert len(p.jobs("Select")) == 2                              # (still one waiting)
    L.set_stage(p, "select", options=dict(rule="resolution"))      # another rule: the waiting one is cancelled
    L.tick(p)
    assert p.job(s2.id).status == "cancelled"


def test_select_by_hand_takes_a_choice_made_on_the_2d_page(tmp_path):
    """A Select the user made on the 2D page (not through the waiting one) is the stage's choice; the session's
    waiting Select is cancelled."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=(5.0,) * 3, picked=(0, 1, 2), extracted=(0, 1, 2),
                                          gate=None)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1)
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", state="running", options=dict(rule="hand"))
    L.tick(p)
    s1 = p.job(L.load(p)["stages"]["select"]["job"])
    mine = scheduler.complete_select(p, c2, [2], round=1)
    did = L.tick(p)
    assert L.load(p)["stages"]["select"]["job"] == mine.id, did
    assert p.job(s1.id).status == "cancelled"


def test_gate_card_counts_astigmatic_micrographs_flagged_not_left_out(tmp_path):
    """Astigmatism over 2,000 A is a flag (curate.FLAGS): the Live gate passes such micrographs, and its card counts
    them as flagged with the note naming how to leave them out (a limit on the panel); a limit typed on the panel
    leaves them out and they are no longer flagged."""
    p, mc, pk, ex, movies, rng = _session(tmp_path)
    for m in movies[:2]:                              # 3,000 A astigmatism on two micrographs (CTF fit 5 A)
        _mic(p, mc, m, 5.0, astig=3000.0)
    L.tick(p)
    g = p.job(L.load(p)["stages"]["micgate"]["job"])
    assert [cu.accepted(p, g, m) for m in movies] == [True, True, True, False]
    row = _rows(p)["micgate"]
    assert row["rejected_by"] == {"ctf_fit_a": 1} and row["flagged"] == {"astigmatism_a": 2}, row
    assert row["flag_note"].startswith("2 of 4 micrographs flagged and kept"), row["flag_note"]
    ml.save(p, mc, limits={"astigmatism_a": [None, 2000.0]})
    assert [cu.accepted(p, g, m) for m in movies] == [False, False, True, False]
    row = _rows(p)["micgate"]
    assert row["rejected_by"].get("astigmatism_a") == 2 and not row["flagged"], row


def test_gate_card_flags_a_ctf_fit_between_8_and_10_a(tmp_path):
    """A CTF fit between 8 A (the flag) and 10 A (the limit) is flagged, not left out
    (curate.FLAGS, settings version 3): the Live gate passes them and its card counts them."""
    p, mc, pk, ex, movies, rng = _session(tmp_path)
    _mic(p, mc, movies[0], 9.0)
    L.tick(p)
    g = p.job(L.load(p)["stages"]["micgate"]["job"])
    assert [cu.accepted(p, g, m) for m in movies] == [True, True, True, False]       # (the fourth: 12 A, out)
    row = _rows(p)["micgate"]
    assert row["rejected_by"] == {"ctf_fit_a": 1} and row["flagged"] == {"ctf_fit_a": 1}, row
    assert "CTF fit resolution over 8 Å: 1" in row["flag_note"], row["flag_note"]


def test_the_gate_reaches_the_extra_pickers(tmp_path):
    """An extra picker merged with the stage's (options also) takes the micrograph gate as the stage's job does, and
    every micrograph again when the gate stops."""
    from celeris import scheduler
    p, mc, pk, ex, movies, rng = _session(tmp_path)
    pk2 = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"), "second")
    L.set_stage(p, "pick", options=dict(also=[pk2.id]))
    did = L.tick(p)
    g = L.load(p)["stages"]["micgate"]["job"]
    assert int(p.job(pk.id).params["curate"]) == g and int(p.job(pk2.id).params["curate"]) == g, did
    assert g in p.job(pk2.id).inputs
    L.set_stage(p, "micgate", state="stopped")
    assert int(p.job(pk2.id).params["curate"]) == 0
