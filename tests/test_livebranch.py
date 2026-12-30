# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live nodes beside the session's stages (livebranch.py, live-nodes-plan.md phase 6): the trigger menu, a draft made a
node, its rounds on a frozen snapshot of the extraction, ▶ ❚❚ ■, a failed round, the stages' triggers as their options,
the node on the Jobs graph (rounds folded in) and the route. CPU, a replayed collection.

    pytest -q tests/test_livebranch.py
"""
import os
import time

import numpy as np
import pytest

from celeris import jobgraph, livebranch as B, livesession as L, scheduler
from celeris.project import Project


def _session(tmp_path, n_movies=3, per_movie=40):
    """Import -> MotionCtf -> Pick -> Extract with per_movie particles on each movie, as a live chain leaves them."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n_movies):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    for m in p.movies()["id"]:
        _extract(p, mc, pk, ex, int(m), per_movie, rng)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    L._sizes.clear()
    L._folder.clear()
    return p, dict(imp=imp, mc=mc, pk=pk, ex=ex, folder=folder, rng=rng)


def _extract(p, mc, pk, ex, m, n, rng):
    path = mc.per_movie("Micrographs", p.movie(m), ".mrc")
    p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
    p.add_micrograph(mc, m, path, 1.0, (64, 64))
    xy = rng.uniform(100, 4000, (n, 2))
    score = rng.uniform(0, 1, n)
    p.add_picks(pk, m, dict(xy_a=xy, score=score), np.ones(n, bool), 0.1)
    p.add_particles(ex, m, xy, rng.standard_normal((n, 8, 8)).astype(np.float32), 4.0,
                    columns=dict(score=score.astype(np.float32)))


def _more(p, s, name, n=40):
    (s["folder"] / name).write_bytes(s["rng"].bytes(2048))
    p.import_movies([str(s["folder"] / name)], job=s["imp"], live=True)
    m = int(p.movies()["id"].max())
    _extract(p, s["mc"], s["pk"], s["ex"], m, n, s["rng"])


def _job_processes(root):
    """The processes a queue started for jobs of the project at root (python -m celeris.scheduler <root> <job>)."""
    out = []
    for pid in (x for x in os.listdir("/proc") if x.isdigit()) if os.path.isdir("/proc") else ():
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                args = fh.read().split(b"\0")
        except OSError:
            continue
        if b"celeris.scheduler" in args and os.fsencode(str(root)) in args:
            out.append(int(pid))
    return out


@pytest.fixture
def dashboard(tmp_path):
    """A test client of a dashboard on a project, its background loops stopped as soon as it is made: left running, its
    queue started the project's queued jobs as real processes, which outlived the test (and the run). Whatever a
    route starts all the same is ended with the test."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    roots = []

    def make(p, **kw):
        app = webapp.create(str(tmp_path / "web"), project_dir=p.root)
        webapp.stop_background()
        roots.append(p.root)
        return TestClient(app, **kw)
    yield make
    webapp.stop_background()
    left = [pid for r in roots for pid in _job_processes(r)]
    for pid in left:
        try:
            os.kill(pid, 9)
        except OSError:
            pass
    assert not left, f"job processes started by the test and left running: {left}"


def _rounds(p, bid, typ="Class2D"):
    return sorted(int(i) for i in p.jobs(typ)["id"] if p.job(int(i)).params.get("live_branch") == bid)


def _node(p, s, trigger):
    d = jobgraph.add_draft(p, "Class2D", {"particles": str(s["ex"].id)}, {"n_classes": 10}, label="side")
    return B.add(p, d["id"], trigger)["id"]


def _earlier(p, bid, by=60.0):
    """The node as started `by` seconds ago (what follows is after it whatever the wall clock does meanwhile: it
    steps back under load on some machines)."""
    def go(d, bs):
        bs[bid]["since"] = float(bs[bid]["since"]) - by
        return True
    B._change(p, go)


# ------------------------------------------------------------------ the menu
def test_the_trigger_menu_decides_rounds():
    now = 1000.0
    tr = B.coerce_trigger(dict(mode="n_or_t", n=100, t_min=5))
    b = dict(jobs=[], made=now)
    assert B.due(tr, b, 50, True, True, False, now)[0] is False         # first round at 100 (N) ...
    assert B.due(tr, b, 50, True, True, False, now + 301)[0] is True    # ... or after T with any
    assert B.due(tr, b, 0, True, True, False, now + 301)[0] is False    # (nothing to classify)
    b = dict(jobs=[1], last_n=100, last_t=now)
    go, why, _ = B.due(tr, b, 150, True, True, False, now + 60)
    assert not go and "next round at 200" in why and "or in" in why
    assert B.due(tr, b, 200, True, True, False, now + 60)[0]
    # last round at the end: the collection over and anything new
    assert B.due(tr, b, 101, True, True, True, now + 1)[0]
    assert not B.due(tr, dict(b, end_done=True), 101, True, True, True, now + 1)[0]
    g = B.coerce_trigger(dict(mode="grow", x=1.5, start_after=1000))
    assert "first round at 1,000" in B.due(g, dict(jobs=[], made=now), 999, True, True, False, now)[1]
    assert B.due(g, dict(jobs=[], made=now), 1000, True, True, False, now)[0]
    # a short collection never reached start_after: the node still gets its end round (it had none at all)
    assert B.due(g, dict(jobs=[], made=now), 999, True, True, True, now)[0]
    assert not B.due(g, dict(jobs=[], made=now), 0, True, True, True, now)[0]           # (nothing to run on)
    no_end = dict(g, last_at_end=False)
    go, why, _ = B.due(no_end, dict(jobs=[], made=now), 999, True, True, True, now)
    assert not go and "the collection is over with 999 particles" in why                # (said, not "first round at")
    assert not B.due(g, dict(jobs=[1], last_n=1000, last_t=now), 1499, True, True, False, now)[0]
    assert B.due(g, dict(jobs=[1], last_n=1000, last_t=now), 1500, True, True, False, now)[0]
    o = B.coerce_trigger(dict(mode="once_at", n=500, min_final=50))
    assert not B.due(o, dict(jobs=[]), 499, True, True, False, now)[0]
    assert B.due(o, dict(jobs=[]), 60, True, True, True, now)[0]        # the end: min_final is enough
    assert not B.due(o, dict(jobs=[7]), 9999, True, True, True, now)[0]  # once
    e = B.coerce_trigger(dict(mode="at_end"))
    assert not B.due(e, dict(jobs=[]), 10, True, True, False, now)[0]
    assert B.due(e, dict(jobs=[]), 10, True, True, True, now)[0]
    h = B.coerce_trigger(dict(mode="by_hand"))
    assert not B.due(h, dict(jobs=[]), 10 ** 6, True, True, True, now)[0]
    assert B.due(h, dict(jobs=[], run_now=True), 0, True, True, False, now)[0]
    # a map input (no count): a newer result is "new"
    assert B.due(tr, dict(jobs=[1], last_n=0, last_t=now), 0, False, True, False, now)[0]
    assert not B.due(tr, dict(jobs=[1], last_n=0, last_t=now), 0, False, False, False, now)[0]
    for bad in (dict(mode="live"), dict(mode="sometimes"), dict(x=1.0), dict(n=0), dict(t_min=0), dict(nope=1),
                dict(last_at_end="yes"), dict(n=float("nan"))):
        with pytest.raises(ValueError):
            B.coerce_trigger(bad)
    assert B.trigger_text(tr) == "every 100 new or 5 min · last round at the end"
    assert B.default_trigger("Class2D")["mode"] == "n_or_t" and B.default_trigger("Refine3D")["mode"] == "grow"
    assert B.default_trigger("InitialModel")["mode"] == "once_at" and B.default_trigger("Polish")["mode"] == "at_end"


def test_the_stages_show_and_take_the_same_menu(tmp_path):
    o = dict(L.OPTIONS["class2d"])
    v = B.stage_trigger("class2d", o)
    assert v["trigger"]["mode"] == "n_or_t" and v["trigger"]["n"] == 10000 and v["trigger"]["start_after"] == 20000
    assert v["text"].startswith("every 10,000 new or 5 min, first at 20,000")
    assert B.stage_options("class2d", o, dict(n=5000, t_min=2)) == dict(continuous=True, min_particles=20000,
                                                                        step=5000, every_s=120.0)
    assert B.stage_options("class2d", o, dict(mode="grow", x=2.0))["continuous"] is False
    with pytest.raises(ValueError):
        B.stage_options("class2d", o, dict(mode="at_end"))
    with pytest.raises(ValueError):
        B.stage_options("abinitio", L.OPTIONS["abinitio"], dict(t_min=3))      # not one of its fields
    with pytest.raises(ValueError):
        B.stage_options("extract", {}, dict(n=3))                              # live: fixed
    assert B.stage_trigger("extract", {})["text"] == "live"
    p, s = _session(tmp_path)
    B.set_stage_trigger(p, "refine", dict(x=1.5, start_after=30000))
    ro = L.load(p)["stages"]["refine"]["options"]
    assert ro["grow"] == 1.5 and ro["min_particles"] == 30000


def test_an_emptied_trigger_field_goes_back_to_its_usual_value(tmp_path):
    """The node's panel sends a number field the user emptied as None: the node type's usual value (it was never sent,
    and Save answered "nothing changed" with the old value kept); on a stage's node, the stage's usual option."""
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=100, better_than_a=6.0))
    B.set_trigger(p, bid, dict(n=None, better_than_a=None))
    tr, usual = B.branches(p)[bid]["trigger"], B.default_trigger("Class2D")
    assert tr["mode"] == "every_n" and tr["n"] == usual["n"] and tr["better_than_a"] == usual["better_than_a"] == 0.0
    with pytest.raises(ValueError):
        B.set_trigger(p, bid, dict(mode=None))                                 # (a mode is never emptied)
    c3 = B.default_trigger("Class3D")                                          # (the type's own, not the menu's)
    got = B.coerce_trigger(dict(x=None, start_after=None), dict(c3, x=3.0, start_after=5), usual=c3)
    assert (got["x"], got["start_after"]) == (2.0, 150000) != (B.TRIGGER["x"], B.TRIGGER["start_after"])
    B.set_stage_trigger(p, "class2d", dict(start_after=500))
    B.set_stage_trigger(p, "class2d", dict(start_after=None))
    assert L.load(p)["stages"]["class2d"]["options"]["min_particles"] == L.OPTIONS["class2d"]["min_particles"] == 20000
    B.set_stage_trigger(p, "refine", dict(x=1.5))
    B.set_stage_trigger(p, "refine", dict(x=None))
    assert L.load(p)["stages"]["refine"]["options"]["grow"] == L.OPTIONS["refine"]["grow"]
    assert L.state.usual_options(dict(route="template"), "refine")["grow"] == 1.0     # (the template route's own)


# ------------------------------------------------------------------ a node's rounds
def test_a_node_runs_rounds_on_a_snapshot_of_the_extraction(tmp_path):
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=100))
    b = B.branches(p)[bid]
    assert b["inputs"] == {"particles": {"stage": "extract"}} and b["state"] == "running" and not jobgraph.drafts(p)
    L.tick(p)
    r = _rounds(p, bid)
    assert len(r) == 1, L.load(p)["branches"][bid]
    j = p.job(r[0])
    sel = p.job(int(j.params["particles"]))
    assert sel.type == "Select" and sel.params.get("live_snapshot") == bid
    assert int(p.summary_of(sel)["particles"]) == 120
    assert j.params["n_classes"] == 10 and j.params.get("live_session")       # (the node's settings; in the quota)
    L.tick(p)                                                                  # its round is queued: no second
    assert len(_rounds(p, bid)) == 1 and "queued" in B.branches(p)[bid]["why"]
    p.set_status(p.job(r[0]), "finished", {})
    _more(p, s, "m3.tif")                                                     # 160: fewer than 100 new
    L.tick(p)
    assert len(_rounds(p, bid)) == 1 and "next round at 220" in B.branches(p)[bid]["why"]
    _more(p, s, "m4.tif")
    _more(p, s, "m5.tif")                                                     # 240
    L.tick(p)
    r = _rounds(p, bid)
    assert len(r) == 2 and int(p.summary_of(p.job(int(p.job(r[1]).params["particles"])))["particles"]) == 240


def test_play_pause_stop_and_a_failed_round(tmp_path):
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="by_hand"))
    L.tick(p)
    assert _rounds(p, bid) == [] and B.branches(p)[bid]["why"] == "runs on ▶"
    B.set_state(p, bid, "running", now=True)
    L.tick(p)
    (r,) = _rounds(p, bid)
    B.set_state(p, bid, "stopped")                                            # ■: its queued round is cancelled
    assert p.job(r).status == "cancelled"
    B.set_state(p, bid, "paused")
    B.set_state(p, bid, "running", now=True)
    L.tick(p)
    r2 = _rounds(p, bid)[-1]
    p.set_status(p.job(r2), "failed", {"error": "ValueError: a setting no job runs with"})
    L.tick(p)                                                                 # not transient: once more ...
    r3 = _rounds(p, bid)[-1]
    assert r3 != r2 and len(_rounds(p, bid)) == 3
    p.set_status(p.job(r3), "failed", {"error": "ValueError: a setting no job runs with"})
    L.tick(p)                                                                 # ... then it waits for ▶
    b = B.branches(p)[bid]
    assert "failed again: ▶ to try again" in b["why"] and b.get("stall") and len(_rounds(p, bid)) == 3
    B.set_state(p, bid, "running")                                            # ▶ after a failure: a round again
    L.tick(p)
    assert len(_rounds(p, bid)) == 4


def test_refusals_and_back_to_a_draft(tmp_path):
    p, s = _session(tmp_path)
    d = jobgraph.add_draft(p, "Pick", {"micrographs": str(s["mc"].id)})
    with pytest.raises(ValueError, match="runs live for the session"):
        B.add(p, d["id"])
    assert jobgraph.draft(p, d["id"])                                         # put back
    other = scheduler.queue_job(p, "Extract", dict(picks=s["pk"].id), dict(particle_a=180.0))
    p.set_status(p.job(other.id), "finished", {})
    d2 = jobgraph.add_draft(p, "Class2D", {"particles": str(other.id)})
    with pytest.raises(ValueError, match="follows the Live session"):
        B.add(p, d2["id"])
    with pytest.raises(ValueError):
        B.add(p, jobgraph.add_draft(p, "Class2D", {"particles": str(s["ex"].id)})["id"], dict(mode="live"))
    bid = _node(p, s, None)
    assert B.branches(p)[bid]["trigger"]["mode"] == "n_or_t"                  # the type's usual
    B.set_settings(p, bid, {"n_classes": 25})
    assert B.branches(p)[bid]["settings"]["n_classes"] == 25
    with pytest.raises(ValueError):
        B.set_settings(p, bid, {"no_such_setting": 1})
    dr = B.to_draft(p, bid)
    assert bid not in B.branches(p) and str(dr["inputs"]["particles"]) == str(s["ex"].id)
    assert dr["settings"]["n_classes"] == 25
    with pytest.raises(ValueError, match="Live node"):
        jobgraph.wire(p, "b9", "particles", s["ex"].id)


def test_a_node_on_another_node_and_at_the_end(tmp_path):
    p, s = _session(tmp_path)
    a = _node(p, s, dict(mode="every_n", n=50))
    L.tick(p)
    (r,) = _rounds(p, a)
    p.set_status(p.job(r), "finished", {})
    d = jobgraph.add_draft(p, "Select", {"source": str(r)})
    bb = B.add(p, d["id"], dict(mode="at_end"))["id"]
    assert B.branches(p)[bb]["inputs"]["source"] == {"branch": a}
    L.tick(p)
    assert B.branches(p)[bb]["why"] == "runs once the collection is over"
    L.set_stage(p, "import", options=dict(end_after_s=60.0))                  # the collection over
    with p._db() as c:
        c.execute("UPDATE movies SET added=?", (time.time() - 120,))
    L.tick(p)                                                               # the movie jobs told to end ...
    if B.branches(p)[bb]["jobs"] == []:                                     # (the end round waits for them)
        for k in ("mc", "pk", "ex"):
            p.set_status(p.job(s[k].id), "finished", {})
        L.tick(p)
    b = B.branches(p)[bb]
    assert len(b["jobs"]) == 1 and b.get("end_done"), b


def test_the_graph_folds_rounds_into_the_node(tmp_path):
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=50))
    L.tick(p)
    (r,) = _rounds(p, bid)
    stages, branches = B.graph_info(p)
    assert stages[s["ex"].id]["stage"] == "extract" and stages[s["ex"].id]["text"] == "live"
    g = jobgraph.build(p.jobs(), stages=stages, branches=branches, drafts=jobgraph.drafts(p))
    ids = {n["id"] for n in g["nodes"]}
    sel = int(p.job(r).params["particles"])
    assert bid in ids and r not in ids and sel not in ids
    node = next(n for n in g["nodes"] if n["id"] == bid)
    assert node["branch"] and node["rounds"][0]["id"] == r and node["newest"] is None   # (not finished yet)
    assert node["trigger_text"] == "every 50 new · last round at the end"
    assert any(e["source"] == s["ex"].id and e["target"] == bid and e["socket"] == "particles" for e in g["edges"])
    ex_node = next(n for n in g["nodes"] if n["id"] == s["ex"].id)
    assert ex_node["stage"] == "extract" and ex_node["trigger_text"] == "live"
    # a job on a round: its wire leaves the node
    p.set_status(p.job(r), "finished", {})
    sel2 = scheduler.queue_job(p, "Select", dict(source=r), {})
    g = jobgraph.build(p.jobs(), stages=stages, branches=B.graph_info(p)[1])
    assert any(e["source"] == bid and e["target"] == sel2.id and e["ref"] == str(r) for e in g["edges"])
    assert next(n for n in g["nodes"] if n["id"] == bid)["newest"] == r


def test_the_node_route(tmp_path, dashboard):
    p, s = _session(tmp_path)
    c = dashboard(p)
    d = jobgraph.add_draft(p, "Class2D", {"particles": str(s["ex"].id)})
    r = c.post("/api/project/jobgraph/draft/settings", json={"id": d["id"], "settings": {"n_classes": 12}})
    assert r.status_code == 200 and r.json()["settings"]["n_classes"] == 12
    r = c.post("/api/project/session/branch", json={"action": "add", "draft": d["id"], "trigger": {"mode": "by_hand"}})
    assert r.status_code == 200, r.text
    bid = r.json()["node"]
    for body in ({"action": "trigger", "id": bid, "trigger": {"mode": "every_n", "n": 500}},
                 {"action": "settings", "id": bid, "settings": {"n_classes": 20}},
                 {"action": "state", "id": bid, "state": "paused"},
                 {"action": "stage", "stage": "class2d", "trigger": {"n": 4000}}):
        assert c.post("/api/project/session/branch", json=body).status_code == 200, body
    b = B.branches(p)[bid]
    assert b["trigger"]["n"] == 500 and b["settings"]["n_classes"] == 20 and b["state"] == "paused"
    assert L.load(p)["stages"]["class2d"]["options"]["step"] == 4000
    for body in ({"action": "trigger", "id": bid, "trigger": {"mode": "live"}}, {"action": "nope", "id": bid},
                 {"action": "state", "id": "d1", "state": "running"}, {"action": "stage", "stage": "extract",
                                                                       "trigger": {"n": 3}}):
        r = c.post("/api/project/session/branch", json=body)
        assert r.status_code == 400 and r.json()["detail"], body
    r = c.post("/api/project/jobgraph/wire", json={"target": bid, "input": "particles", "source": s["ex"].id})
    assert r.status_code == 400 and "Live node" in r.json()["detail"]
    g = c.get("/api/project/jobgraph").json()
    assert any(n["id"] == bid for n in g["nodes"]) and g["modes"]["n_or_t"]
    assert c.post("/api/project/session/branch", json={"action": "drop", "id": bid}).status_code == 200
    assert bid not in B.branches(p)


def test_review_cases_of_the_nodes(tmp_path, monkeypatch):
    p, s = _session(tmp_path)
    n_sel = lambda: len(p.jobs("Select"))
    # ■ pressed between the trigger's check and the round: nothing made (the check is under live.json's lock)
    bid = _node(p, s, dict(mode="every_n", n=50))
    real = L._can_make

    def stop_now(*a, **k):
        B._change(p, lambda d, bs: bs[bid].update(state="stopped"))
        return real(*a, **k)
    monkeypatch.setattr(L.jobs, "_can_make", stop_now)
    L.tick(p)
    assert _rounds(p, bid) == [] and n_sel() == 0
    monkeypatch.setattr(L.jobs, "_can_make", real)
    # a lane that refuses the round: no snapshot Select is made (at any tick)
    B._change(p, lambda d, bs: bs[bid].update(state="running", lane="no_such_lane"))
    L.tick(p)
    L.tick(p)
    assert _rounds(p, bid) == [] and n_sel() == 0 and B.branches(p)[bid].get("error")
    B.drop(p, bid)
    # once at N: a round stopped before it ran does not count as the one
    bid = _node(p, s, dict(mode="once_at", n=50))
    L.tick(p)
    (r,) = _rounds(p, bid)
    B.set_state(p, bid, "stopped")
    B.set_state(p, bid, "running")
    L.tick(p)
    assert len(_rounds(p, bid)) == 2
    # a round the record lost (made just before a crash) is taken back: no second round meanwhile
    lost = L._make(p, "Class2D", None, {}, None, params=dict(live_branch=bid), particles=s["ex"].id)
    p.set_status(p.job(_rounds(p, bid)[-2]), "finished", {})
    B._change(p, lambda d, bs: bs[bid].update(jobs=[r]))
    L.tick(p)
    assert lost.id in B.branches(p)[bid]["jobs"] and "taken back" in " ".join(e["text"] for e in L.load(p)["events"][:5])
    assert "running" in L.running_stages(p) or "Live nodes" in L.running_stages(p)
    B.drop(p, bid)
    # by hand: ▶ (Start) makes a round
    bid = _node(p, s, dict(mode="by_hand"))
    B.set_state(p, bid, "paused")
    B.set_state(p, bid, "running")
    L.tick(p)
    assert len(_rounds(p, bid)) == 1
    # Edit as draft twice: the second is refused, one draft made
    B.to_draft(p, bid)
    with pytest.raises(KeyError):
        B.to_draft(p, bid)
    assert len(jobgraph.drafts(p)) == 1


def test_the_end_round_waits_for_the_extraction(tmp_path):
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="at_end"))
    L.set_stage(p, "import", options=dict(end_after_s=60.0))
    with p._db() as c:
        c.execute("UPDATE movies SET added=?", (time.time() - 120,))
    p.set_status(p.job(s["ex"].id), "queued")                          # still extracting
    over = {}
    from celeris.livebranch import _over

    class T:                                                           # (the tick's view the end check reads)
        def __init__(self):
            self.p, self.d, self.st = p, L.load(p), L.load(p)["stages"]

        def job(self, k):
            return L._stage_job(p, self.st[k])
    assert _over(T(), over) is False
    p.set_status(p.job(s["ex"].id), "finished", {})
    assert _over(T(), {}) is True
    B._change(p, lambda d, bs: bs[bid].update(end_done=True, jobs=[]))
    L.set_stage(p, "import", options=dict(end_after_s=10 ** 6))         # the collection goes on: a new end will come
    L.tick(p)
    assert not B.branches(p)[bid].get("end_done")


def test_the_graph_keeps_a_snapshot_another_job_uses(tmp_path):
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=50))
    L.tick(p)
    (r,) = _rounds(p, bid)
    sel = int(p.job(r).params["particles"])
    other = scheduler.queue_job(p, "Class2D", dict(particles=sel), {})
    g = jobgraph.build(p.jobs(), branches=B.graph_info(p)[1])
    ids = {n["id"] for n in g["nodes"]}
    assert sel in ids and other.id in ids and r not in ids
    assert any(e["source"] == sel and e["target"] == other.id for e in g["edges"])
    node = next(n for n in g["nodes"] if n["id"] == bid)
    assert any(x["key"] == "n_classes" for x in node["settings"])         # (shown with its value, default or not)


# ------------------------------------------------------------------ step A (owner 12-19): after a round, the chain
def test_after_a_round_and_its_conditions():
    now = 1000.0
    a = B.coerce_trigger(dict(mode="after", min_gain_a=0.1, better_than_a=4.0))
    assert B.due(a, dict(jobs=[]), 0, False, True, False, now)[0]                       # a new input round: due
    assert "first round" in B.due(a, dict(jobs=[]), 0, False, False, False, now)[1]
    assert "new round" in B.due(a, dict(jobs=[1]), 0, False, False, False, now)[1]
    assert B.failed_condition(a, dict(jobs=[]), 0, False, 4.5) == "4.50 Å, not better than 4 Å"
    assert B.failed_condition(a, dict(jobs=[]), 0, False, None) == "its input has no resolution yet"
    assert B.failed_condition(a, dict(jobs=[]), 0, False, 3.9) is None                  # (no last round: no gain asked)
    assert "under 0.1 Å" in B.failed_condition(a, dict(jobs=[1], last_res=3.9), 0, False, 3.85)
    assert B.failed_condition(a, dict(jobs=[1], last_res=3.9), 0, False, 3.7) is None
    g = B.coerce_trigger(dict(mode="every_n", n=10, min_grow=2.0))
    assert "under ×2" in B.failed_condition(g, dict(jobs=[1], last_n=100), 150, True, None)
    assert B.failed_condition(g, dict(jobs=[1], last_n=100), 200, True, None) is None
    assert B.trigger_text(a) == "after each new round of its input, if better than 4 Å, if 0.1 Å better"
    with pytest.raises(ValueError):
        B.coerce_trigger(dict(min_grow=1.0))                                            # (0: off; else more than 1)
    for t, mode in (("DensityModify", "after"), ("Sharpen", "after"), ("Structor", "after"), ("Select", "after"),
                    ("Class3D", "grow"), ("LocalRefine", "after"), ("Polish", "at_end")):
        assert B.default_trigger(t)["mode"] == mode, t
    st = B.default_trigger("Structor")
    assert st["better_than_a"] == 4.0 and st["min_gain_a"] == 0.2
    c3 = B.default_trigger("Class3D")
    assert c3["x"] == 2.0 and c3["start_after"] == 150000


def _live_refine(p, s, best_round=1, res=7.0, history=None, reference=None):
    """A running continuous refinement as the refine stage's job (stage paused: the tick leaves it alone), its best
    round's maps in data/NNN/live/best."""
    rf = p.new_job("Refine3D", dict(live=True, sym="C1", reference=reference), [], "live")
    _set_round(p, rf, best_round, res, history)
    d = L.load(p)
    d["stages"]["refine"].update(job=rf.id, state="paused")
    L.save(p, d)
    return rf


def _set_round(p, rf, b, res, history=None, mark=None):
    """Round b as the refinement's best: its files in data/NNN/live/best as jobs_refine3d._keep_round leaves them
    (the job folder's layout: maps/<prefix>name, and the round mark), its summary."""
    import os
    from celeris.jobs_refine3d import ROUND_MARK
    from celeris.project import _subdir
    best = os.path.join(rf.data_path, "live", "best")
    for n in ("map_nomask.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc"):
        q = os.path.join(best, _subdir(n) or "", rf.prefix + n)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        p.write_mrc(q, np.full((16, 16, 16), b, np.float32), 2.0)
    with open(os.path.join(best, ROUND_MARK), "w") as fh:
        fh.write(str(b if mark is None else mark))
    hist = history or [dict(round=i + 1, resolution_a=res) for i in range(b)]
    p.set_status(p.job(rf.id), "running", dict(resolution_a=res, particles=1000 * b,
                                                live=dict(best_round=b, rounds=len(hist), history=hist)))


def test_a_node_takes_each_refine_round_as_a_map_and_the_chain(tmp_path):
    p, s = _session(tmp_path)
    rf = _live_refine(p, s, 1, 7.0)
    d1 = jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})
    a = B.add(p, d1["id"])["id"]
    assert B.branches(p)[a]["inputs"]["maps"] == {"stage": "refine"}
    assert B.branches(p)[a]["trigger"]["mode"] == "after"
    d2 = jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)}, label="second")
    b2 = B.add(p, d2["id"], dict(min_gain_a=0.0))["id"]
    L.tick(p)
    (r1,) = _rounds(p, a, "DensityModify")
    im = p.job(int(p.job(r1).params["maps"]))
    assert im.type == "ImportMap" and im.params["live_map_round"] == f"{rf.id}:1"
    assert im.params["half1"].endswith("live/map_r01/half1_unfil.mrc") and im.params["resolution_a"] == 7.0
    assert im.params["link"] is False and L.load(p)["map_rounds"] == {f"{rf.id}:1": im.id}
    import os
    from celeris.maputil import read_mrc
    assert float(read_mrc(im.params["half1"])[0].mean()) == 1.0                         # (round 1's own file)
    assert _rounds(p, b2, "DensityModify") == []                                       # in a chain: waits its turn
    assert "waits its turn" in B.branches(p)[b2]["why"]
    assert any(n["id"] == b2 and "waits its turn" in n["why"] for n in L.status(p)["nodes"])
    # the node changed after a tick read it: its queued round is not taken back
    seen = dict(B.branches(p)[a])
    B.set_trigger(p, a, dict(seen["trigger"], min_gain_a=0.3))
    tick = type("T", (), {"p": p, "note": lambda self, x: None})()
    assert B._replace(tick, a, seen, p.job(r1)) is False and p.job(r1).status == "queued"
    B.set_trigger(p, a, seen["trigger"])
    # a newer best round while the first round has not started: it takes the queued round's place
    _set_round(p, rf, 2, 6.5)
    L.tick(p)
    r = _rounds(p, a, "DensityModify")
    assert len(r) == 2 and p.job(r[0]).status == "cancelled" and p.job(r[1]).status == "queued"
    assert p.job(int(p.job(r[1]).params["maps"])).params["live_map_round"] == f"{rf.id}:2"
    p.set_status(p.job(r[1]), "finished", {})
    im2 = p.job(int(p.job(r[1]).params["maps"]))
    for n_ in ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc"):            # (as the ImportMap leaves them)
        p.write_mrc(im2.out(n_), np.zeros((16, 16, 16), np.float32), 2.0)
    p.set_status(im2, "finished", {"resolution_a": 6.5})
    L.tick(p)                                                                          # b2's turn now, on round 2
    assert not os.path.isdir(os.path.dirname(im2.params["half1"]))                     # (its staging copy: gone)
    (q1,) = _rounds(p, b2, "DensityModify")
    assert p.job(int(p.job(q1).params["maps"])).params["live_map_round"] == f"{rf.id}:2"   # (the same map job)
    assert f"{rf.id}:2" not in L.load(p)["map_rounds"]      # (taken and done: not looked up at every tick from now on)
    p.set_status(p.job(q1), "finished", {})
    _set_round(p, rf, 3, 6.45)                                                         # 0.05 Å: under a's 0.1
    L.tick(p)
    assert len(_rounds(p, a, "DensityModify")) == 2 and "skipped round 3" in B.branches(p)[a]["why"]
    assert len(_rounds(p, b2, "DensityModify")) == 2                                   # (b2 asks no gain)
    p.set_status(p.job(_rounds(p, b2, "DensityModify")[-1]), "finished", {})
    _set_round(p, rf, 4, 6.2)
    L.configure(p, rounds="parallel")
    assert L.status(p)["rounds"] == "parallel"
    L.tick(p)
    assert len(_rounds(p, a, "DensityModify")) == 3 and len(_rounds(p, b2, "DensityModify")) == 3   # both at once
    with pytest.raises(ValueError):
        L.configure(p, rounds="sometimes")
    for k in (a, b2):                                                                  # a best round being replaced
        p.set_status(p.job(_rounds(p, k, "DensityModify")[-1]), "finished", {})
    _set_round(p, rf, 5, 5.0, mark=4)
    L.tick(p)
    assert len(_rounds(p, a, "DensityModify")) == 3 and "no longer its best" in B.branches(p)[a]["why"]
    _set_round(p, rf, 5, 5.0)
    L.tick(p)
    assert len(_rounds(p, a, "DensityModify")) == 4
    # finished, the refinement's best round is the one taken: not a round again
    p.set_status(p.job(_rounds(p, a, "DensityModify")[-1]), "finished", {})
    p.set_status(p.job(_rounds(p, b2, "DensityModify")[-1]), "finished", {})
    s_ = p.summary_of(rf)
    p.set_status(p.job(rf.id), "finished", s_)
    L.tick(p)
    assert len(_rounds(p, a, "DensityModify")) == 4
    stages, branches = B.graph_info(p)
    g = jobgraph.build(p.jobs(), stages=stages, branches=branches)                     # (map rounds folded away)
    assert not any(n.get("type") == "ImportMap" for n in g["nodes"])
    assert any(e["source"] == rf.id and e["target"] == a for e in g["edges"])


def test_ab_initio_again_when_the_refinement_stalls(tmp_path):
    p, s = _session(tmp_path)
    sel1 = p.new_job("Select", dict(source=s["ex"].id), [s["ex"]], "a")
    p.set_status(sel1, "finished", dict(particles=60000))
    ab = p.new_job("InitialModel", dict(class2d=sel1.id), [sel1], "ab")
    p.set_status(ab, "finished", dict(resolution_a=12.0))
    d = L.load(p)
    d["stages"]["abinitio"].update(job=ab.id, state="running")
    d["stages"]["select"].update(job=sel1.id)
    L.save(p, d)
    rf = _live_refine(p, s, 3, 7.9, [dict(round=1, resolution_a=8.0), dict(round=2, resolution_a=7.95),
                                     dict(round=3, resolution_a=7.92)], reference=ab.id)
    t = L._Tick(p, print)
    assert "stalled at 7.9 Å" in L._refine_stalled(t, ab)
    assert L._ab_again(t, ab, sel1) is None and "newer selection" in t.st["abinitio"]["why"]   # (same particles)
    sel2 = p.new_job("Select", dict(source=s["ex"].id), [s["ex"]], "b")
    assert "stalled" in L._ab_again(t, ab, sel2)
    t.st["abinitio"]["again_for"] = ab.id                                   # (once per session: a map made again)
    assert L._ab_again(t, ab, sel2) is None
    _set_round(p, rf, 3, 5.5, [dict(round=1, resolution_a=8.0), dict(round=2, resolution_a=5.6),
                               dict(round=3, resolution_a=5.5)])
    assert L._refine_stalled(L._Tick(p, print), ab) is None                            # gaining: no stall
    L.abinitio_again(p)
    assert L.load(p)["stages"]["abinitio"]["again"] is True and L.load(p)["stages"]["abinitio"]["once"] is True
    assert L._ab_again(L._Tick(p, print), ab, sel1) == "you asked for it again"
    # the new map finished: the refinement from the old one is stopped, the next starts from the new map
    ab2 = p.new_job("InitialModel", dict(class2d=sel2.id), [sel2], "ab2")
    p.set_status(ab2, "finished", dict(resolution_a=9.0))
    p.set_status(p.job(rf.id), "queued", {})
    d = L.load(p)
    d["stages"]["abinitio"].update(job=ab2.id, again_for=ab.id)
    d["stages"]["refine"].update(state="running", auto=True)
    L.save(p, d)
    t = L._Tick(p, print)
    assert L._restart_from_new_map(t, p.job(ab2.id), p.job(rf.id)) is None
    assert p.job(rf.id).status == "cancelled" and t.st["refine"]["from_ab"] == ab2.id
    assert t.st["refine"].get("job") is None and t.st["refine"]["old_start"] == rf.id
    p2 = L._Tick(p, print)
    p2.st["refine"]["from_ab"] = ab2.id
    assert L._restart_from_new_map(p2, p.job(ab2.id), None) is None                    # (once)


def _second_map(tmp_path):
    """The state the session itself writes after one stall restart: the stage's job = the second map,
    again_for = the first; the refinement from the second map stalled too."""
    p, s = _session(tmp_path)
    sel1 = p.new_job("Select", dict(source=s["ex"].id), [s["ex"]], "a")
    p.set_status(sel1, "finished", dict(particles=60000))
    ab = p.new_job("InitialModel", dict(class2d=sel1.id), [sel1], "ab")
    p.set_status(ab, "finished", dict(resolution_a=12.0))
    sel2 = p.new_job("Select", dict(source=s["ex"].id), [s["ex"]], "b")
    p.set_status(sel2, "finished", dict(particles=70000))
    ab2 = p.new_job("InitialModel", dict(class2d=sel2.id), [sel2], "ab2")
    p.set_status(ab2, "finished", dict(resolution_a=9.0))
    d = L.load(p)
    d["stages"]["abinitio"].update(job=ab2.id, state="running", again_for=ab.id)   # (as _t_abinitio leaves it)
    d["stages"]["select"].update(job=sel2.id)
    L.save(p, d)
    return p, s, ab, ab2


def test_a_second_map_that_stalls_asks_for_no_third(tmp_path):
    """A refinement from the second map that stalls too does not ask for a third ab initio (one every three rounds
    for the whole session): a stall restart is made once per session
    (▶ ab initio again still makes another); a gain of exactly STALL_GAIN_A is not a stall (float-safe)."""
    p, s, ab, ab2 = _second_map(tmp_path)
    rf = _live_refine(p, s, 3, 7.9, [dict(round=1, resolution_a=8.0), dict(round=2, resolution_a=7.95),
                                     dict(round=3, resolution_a=7.92)], reference=ab2.id)
    sel3 = p.new_job("Select", dict(source=s["ex"].id), [s["ex"]], "c")
    t = L._Tick(p, print)
    assert "stalled at 7.9 Å" in L._refine_stalled(t, p.job(ab2.id))
    assert L._ab_again(t, p.job(ab2.id), sel3) is None                   # (the reviewer's run asked for a third)
    assert "ran again once already" in t.st["abinitio"]["why"]
    L.abinitio_again(p)
    assert L._ab_again(L._Tick(p, print), p.job(ab2.id), sel3) == "you asked for it again"
    _set_round(p, rf, 3, 7.4, [dict(round=1, resolution_a=7.5), dict(round=2, resolution_a=7.45),
                               dict(round=3, resolution_a=7.4)])         # 7.5 - 7.4 = 0.0999... in floats
    assert L._refine_stalled(L._Tick(p, print), p.job(ab2.id)) is None


def test_the_old_refinement_stays_the_best_until_the_new_one_is_better(tmp_path):
    """The restart from the new map does not set the stage's best to None whatever the new map is worth: the
    old refinement's best is kept (old_best, the card's "best") and compared with the refinement from the new map: it
    stays while the new one is worse, and the new one is kept once it is better; the events say which."""
    p, s, ab, ab2 = _second_map(tmp_path)
    old = _live_refine(p, s, 3, 7.9, [dict(round=1, resolution_a=8.0), dict(round=2, resolution_a=7.85),
                                      dict(round=3, resolution_a=7.9)], reference=ab.id)   # (kept: 7.9, not 7.85)
    p.set_status(p.job(old.id), "queued", {k: v for k, v in p.summary_of(old).items()})
    d = L.load(p)
    d["stages"]["refine"].update(state="running", auto=True)
    L.save(p, d)
    t = L._Tick(p, print)
    assert L._restart_from_new_map(t, p.job(ab2.id), p.job(old.id)) is None
    assert t.st["refine"]["old_best"] == dict(job=old.id, res_a=7.9, kept=True) and t.st["refine"].get("best") is None
    assert [e for e in t.did if "stays the session's best map until the new refinement is better" in e], t.did
    new = p.new_job("Refine3D", dict(live=True, sym="C1", reference=ab2.id), [], "new")
    _set_round(p, new, 1, 8.4)
    L._old_best(t, p.job(new.id))                                        # worse: the old one stays
    assert t.st["refine"]["old_best"]["job"] == old.id and t.st["refine"]["old_best"]["kept"]
    assert [e for e in t.did if "is not better than" in e and f"{p.job(old.id).name} stays" in e], t.did
    n = len(t.did)
    L._old_best(t, p.job(new.id))
    assert len(t.did) == n                                               # (said once per result)
    d = L.load(p)                                                        # the card: the earlier map's refinement as
    d["stages"]["refine"].update(old_best=t.st["refine"]["old_best"], job=new.id)     # the best
    L.save(p, d)
    row = {r["stage"]: r for r in L.status(p)["stages"]}["refine"]
    assert row["last"]["job"] == p.job(old.id).name + " (best, from the earlier map)" and row["last"]["done"] == 7.9
    t2 = L._Tick(p, print)                                               # a further restart (C) while B is worse:
    ab3 = p.new_job("InitialModel", dict(class2d=ab2.params["class2d"]), [], "ab3")     # A stays the kept one
    p.set_status(ab3, "finished", dict(resolution_a=9.0))
    t2.st["abinitio"].update(job=ab3.id, again_for=ab2.id)
    p.set_status(p.job(new.id), "queued", p.summary_of(new))
    assert L._restart_from_new_map(t2, p.job(ab3.id), p.job(new.id)) is None
    assert t2.st["refine"]["old_best"] == dict(job=old.id, res_a=7.9, kept=True)
    _set_round(p, new, 2, 7.1)
    L._old_best(t, p.job(new.id))                                        # better: the new one is kept
    assert t.st["refine"]["old_best"]["kept"] is False
    assert [e for e in t.did if "is better than" in e and "the new refinement is kept" in e], t.did
    _set_round(p, new, 3, 8.0)                                           # (its kept map worse again: a full-box round
    L._old_best(t, p.job(new.id))                                        # after a cropped one) - the earlier one again
    assert t.st["refine"]["old_best"]["kept"] is True
    p.set_status(p.job(old.id), "deleted", p.summary_of(old))           # the earlier one moved to the Trash: dropped
    L._old_best(t, p.job(new.id))
    assert t.st["refine"].get("old_best") is None


def test_select_3d_classes_by_rule(tmp_path):
    from celeris.autoselect import auto_classes_3d
    p = Project(str(tmp_path / "prj"))
    c3 = p.new_job("Class3D", {}, [], "k4")
    p.set_status(c3, "finished", dict(class_table=[
        dict(cls=1, particles=4000, resolution_a=4.1), dict(cls=2, particles=3000, resolution_a=4.8),
        dict(cls=3, particles=2500, resolution_a=6.5), dict(cls=4, particles=300, resolution_a=4.3)]))
    a = auto_classes_3d(p, c3, 1.0, 0.05)
    assert a["classes"] == [1, 2] and a["particles"] == 7000 and a["of"] == 9800       # 4: too few particles
    assert auto_classes_3d(p, c3, 3.0, 0.0)["classes"] == [1, 2, 3, 4]
    assert auto_classes_3d(p, c3, 0.1, 0.5)["classes"] == [1]                          # none passes: the best one
    empty = p.new_job("Class3D", {}, [], "none")
    p.set_status(empty, "finished", {})
    with pytest.raises(ValueError):
        auto_classes_3d(p, empty)


def test_a_kept_best_round_carries_its_record(tmp_path):
    from celeris import jobs_refine3d as R
    p, s = _session(tmp_path)
    rf = _live_refine(p, s, 1, 7.0)
    dst = str(tmp_path / "best")
    R._keep_round(rf, dst, 2, dict(rec=dict(round=2, resolution_a=6.5), summ=dict(resolution_a=6.5)))
    assert open(os.path.join(dst, R.ROUND_MARK)).read() == "2"
    assert R._kept_record(dst)["rec"]["resolution_a"] == 6.5
    R._keep_round(rf, dst, 3)
    assert R._kept_record(dst) is None and not os.path.isdir(dst + ".old")


def test_ctf_refinement_once_after_a_round_better_than_4():
    tr = B.default_trigger("CtfRefine")
    assert tr["mode"] == "after" and tr["better_than_a"] == 4.0 and tr["max_rounds"] == 1
    assert "better than 4 Å" in B.trigger_text(tr) and B.trigger_text(tr).endswith("· once")
    now = time.time()
    assert B.due(tr, dict(jobs=[]), 0, False, True, False, now)[0]
    go, why, _ = B.due(tr, dict(jobs=[5]), 0, False, True, False, now)
    assert not go and "has run its 1 round" in why
    assert B.due(tr, dict(jobs=[5], run_now=True), 0, False, True, False, now)[0]       # (▶: one more)
    assert B.failed_condition(tr, dict(jobs=[]), 0, False, 4.5)                         # 4.5 Å: not yet
    with pytest.raises(ValueError):
        B.coerce_trigger(dict(max_rounds=-1))


def test_the_cards_list_the_nodes_under_their_stage(tmp_path):
    p, s = _session(tmp_path)
    rf = _live_refine(p, s, 1, 7.0)
    a = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])["id"]
    rows = {n["id"]: n for n in L.status(p)["nodes"]}
    assert rows[a]["stage"] == "refine" and rows[a]["trigger"].startswith("after each new round")


def test_a_map_near_nyquist_asks_for_the_reextraction_box(tmp_path):
    """Binned particles (2 Å/px from 1 Å/px micrographs, a 128 px box): a map within 1.2 x their Nyquist (4.8 Å)
    proposes a re-extraction in the extraction's own 256 Å box at the micrographs' pixel; confirming it sets the
    stage's reextract_box_a, Not now puts the proposal away for good."""
    p, s = _session(tmp_path)
    p.set_params(p.job(s["ex"].id), out_apix=2.0, box=128)
    rf = _live_refine(p, s, 1, 6.0)
    t = L._Tick(p, log=lambda *a: None)
    L._reextract_ask(t, rf)
    t.flush()
    assert "reextract_ask" not in L.load(p)["stages"]["refine"]                       # 6 Å: not near 4 Å yet
    _set_round(p, rf, 2, 4.5)
    t = L._Tick(p, log=lambda *a: None)
    L._reextract_ask(t, rf)
    t.flush()
    ask = L.load(p)["stages"]["refine"]["reextract_ask"]
    assert (ask["res_a"], ask["nyquist_a"], ask["box_a"], ask["box_px"], ask["mic_apix"]) == (4.5, 4.0, 256, 256, 1.0)
    row = {r["stage"]: r for r in L.status(p)["stages"]}["refine"]
    assert row["reextract_ask"]["box_a"] == 256
    L.confirm_reextract(p, 300)
    st = L.load(p)["stages"]["refine"]
    assert st["options"]["reextract_box_a"] == 300.0 and "reextract_ask" not in st
    t = L._Tick(p, log=lambda *a: None)
    L._reextract_ask(t, rf)                                                           # set: not asked again
    t.flush()
    assert "reextract_ask" not in L.load(p)["stages"]["refine"]
    L.set_stage(p, "refine", options=dict(reextract_box_a=0.0))
    L.confirm_reextract(p, None)
    t = L._Tick(p, log=lambda *a: None)
    L._reextract_ask(t, rf)
    t.flush()
    assert "reextract_ask" not in L.load(p)["stages"]["refine"]                       # Not now: for good


def test_stop_then_start_makes_the_stopped_round_again(tmp_path):
    """■ on a node cancels its round; ▶ after it: that round is due again on the same particles (the node's numbers go
    back to the round before it) - not only once new particles came, which never happens after the collection."""
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    p.set_status(p.job(r1), "finished", {})
    for k in ("m3.tif", "m4.tif", "m5.tif"):
        _more(p, s, k)                                                        # 240 particles
    L.tick(p)
    r2 = _rounds(p, bid)[-1]
    assert r2 != r1 and B.branches(p)[bid]["last_n"] == 240
    B.set_state(p, bid, "stopped")
    assert p.job(r2).status == "cancelled"
    B.set_state(p, bid, "running")
    L.tick(p)                                                                 # (the node's numbers: from its rounds in
    r3 = _rounds(p, bid)[-1]                                                  # the catalog, _baseline - the stopped one
    assert r3 not in (r1, r2), B.branches(p)[bid]["why"]                      # does not count)
    for _ in range(2):                                                        # twice: no older round to go back to
        B.set_state(p, bid, "stopped")
        B.set_state(p, bid, "running")
        L.tick(p)
    r5 = _rounds(p, bid)[-1]
    assert r5 not in (r1, r2, r3) and p.job(r5).params["live_n"] == 240 and p.job(r5).status == "queued"


def test_a_gpu_round_takes_the_sessions_share_of_a_card(tmp_path, monkeypatch):
    """A node's GPU round is made with the session's jobs per GPU (gpu_share, as the stages' 3D jobs), so it starts
    beside the movie job on a shared card. Made with the machine's limit (one job a card) it never fitted while the
    collection ran, and continuous 2D / the refinement were stopped for it at every wait all the same. The card is a
    24 GB one: the share is what a card holds at SHARE_MIN_GB a job (_fits), so the machine's own card decided it
    (an 11 GB RTX 2080 Ti holds one job: no share to take)."""
    from celeris import gpulock
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [3])            # one card: every session job shares it
    card = dict(index=3, uuid="GPU-fake-3", name="Fake 3", total_gb=24.0, free_gb=24.0, used_gb=0.0, procs=[],
                exclusive=False)
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [dict(card, total_gb=11.0, free_gb=11.0)])
    p, s = _session(tmp_path)
    assert L.gpu_share(p)["three_d"] == 1                                # (an 11 GB card: one session job)
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [card])
    monkeypatch.setattr(scheduler, "free_gb_nvidia", lambda g: 24.0)
    p.set_status(p.job(s["mc"].id), "running", {})                       # (the collection goes on)
    want = L.gpu_share(p)["three_d"]
    assert want == 3                                                     # (24 GB: three of >= 6 GB each)
    bid = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    (r,) = _rounds(p, bid)
    j = p.job(r)
    assert j.params.get("jobs_per_gpu") == want and j.params.get("live_share") is True
    sel = p.job(int(j.params["particles"]))                              # (its snapshot Select: a CPU job, no share)
    assert not sel.params.get("jobs_per_gpu")


def test_a_value_of_the_wrong_kind_is_a_400_of_the_session_route(tmp_path, dashboard):
    """POST /api/project/session with a value of the wrong kind (a number where a list goes, null for a box) answers
    400 with the reason - it answered 500."""
    p, s = _session(tmp_path)
    c = dashboard(p, raise_server_exceptions=False)
    for body in ({"stage": "gate", "options": {"regions": 3}}, {"refine_reextract": {"box_a": None}},
                 {"stage": "class2d", "options": {"min_particles": None}}):
        r = c.post("/api/project/session", json=body)
        assert r.status_code == 400 and r.json()["detail"], (body, r.status_code, r.text[:200])


def test_no_reextraction_is_proposed_or_taken_when_micrographs_were_freed(tmp_path, monkeypatch):
    """Micrographs freed once picked and extracted: an Extract leaves them out, so a full-size re-extraction is not
    proposed, and confirming one proposed earlier (or setting the box on the card) is refused with what to do. It was
    proposed and run, and the round refined the fraction that was left."""
    from celeris import micfree
    p, s = _session(tmp_path)
    p.set_params(p.job(s["ex"].id), out_apix=2.0, box=128)
    rf = _live_refine(p, s, 1, 4.5)
    freed = dict(n=0, bytes=0, rebuild=0)
    monkeypatch.setattr(micfree, "freed_counts", lambda project, job: freed)
    freed["n"] = 7
    t = L._Tick(p, log=lambda *a: None)
    L._reextract_ask(t, rf)
    t.flush()
    assert "reextract_ask" not in L.load(p)["stages"]["refine"]
    freed["n"] = 0                                 # proposed while nothing was freed ...
    t = L._Tick(p, log=lambda *a: None)
    L._reextract_ask(t, rf)
    t.flush()
    assert L.load(p)["stages"]["refine"]["reextract_ask"]
    freed["n"] = 7                                 # ... freed since: refused, the proposal stays
    with pytest.raises(ValueError, match="7 micrographs .* were freed"):
        L.confirm_reextract(p, 300)
    with pytest.raises(ValueError, match="were freed"):
        L.set_stage(p, "refine", options=dict(reextract_box_a=300.0))
    st = L.load(p)["stages"]["refine"]
    assert st["reextract_ask"] and not st["options"]["reextract_box_a"]
    freed["n"] = 0                                 # rebuilt: taken
    L.confirm_reextract(p, 300)
    assert L.load(p)["stages"]["refine"]["options"]["reextract_box_a"] == 300.0


def test_a_round_stopped_on_its_page_pauses_the_node_and_play_makes_it_again(tmp_path):
    """A node's round cancelled from the job's own page (the node running): the node is paused and says why; ▶ makes
    that round again on the same particles. The node stayed running and waited, without a word, for particles newer
    than the ones the stopped round never worked on (after the collection: for ever)."""
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    p.set_status(p.job(r1), "finished", {})
    for k in ("m3.tif", "m4.tif", "m5.tif"):
        _more(p, s, k)
    L.tick(p)
    r2 = _rounds(p, bid)[-1]
    assert r2 != r1
    _earlier(p, bid)
    scheduler.cancel(p, p.job(r2))                                  # on its page
    did = L.tick(p)
    b = B.branches(p)[bid]
    assert b["state"] == "paused" and "was stopped on its page" in b["why"], b
    assert any("was stopped on its page" in x for x in did)
    L.tick(p)
    assert "was stopped on its page" in B.branches(p)[bid]["why"] and len(_rounds(p, bid)) == 2   # (the reason stays)
    p.set_params(p.job(r2), ended_at=time.time() + 2.0)             # (the wall clock stepped back since the stop)
    B.set_state(p, bid, "running")
    L.tick(p)
    r3 = _rounds(p, bid)[-1]
    assert r3 not in (r1, r2) and B.branches(p)[bid]["state"] == "running", B.branches(p)[bid].get("why")


def test_the_ticks_pause_of_a_node_does_not_overwrite_a_play_pressed_meanwhile(tmp_path, monkeypatch):
    """The tick sees a node's round stopped on its page and decides to pause the node; ▶ is pressed before it writes.
    The pause was written over the Play. It is written only while the node is as the tick read it (its `since`)."""
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    _earlier(p, bid)
    scheduler.cancel(p, p.job(r1))
    real = B._change
    pressed = []

    def change(project, fn):                        # the Play lands just before the tick's write
        if fn.__name__ == "pause" and not pressed:
            pressed.append(1)
            B.set_state(project, bid, "running")
        return real(project, fn)
    monkeypatch.setattr(B, "_change", change)
    did = L.tick(p)
    assert pressed and B.branches(p)[bid]["state"] == "running"
    assert not any("was stopped on its page" in x for x in did)


def test_a_queued_node_round_follows_the_sessions_jobs_per_gpu(tmp_path, monkeypatch):
    """A node's GPU round queued under one share of a card keeps up with the session: the jobs per GPU lowered while
    it waits reach it (at once and at every tick), and it is one of the jobs an idle movie worker makes room for. It
    kept the share it was made with - a third job on a card set to two - and the movie workers never yielded to it."""
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [3])
    p, s = _session(tmp_path)
    p.set_status(p.job(s["mc"].id), "running", {})
    share = dict(movies=3, class2d=3, three_d=3)
    monkeypatch.setattr(L.gpus, "gpu_share", lambda project=None: dict(share))
    bid = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    (r,) = _rounds(p, bid)
    assert p.job(r).params.get("jobs_per_gpu") == 3 and p.job(r).status == "queued"
    assert [j.id for j in B.queued_gpu_rounds(p)] == [r]
    share.update(three_d=2)
    L.configure(p, jobs_per_gpu=2)
    assert p.job(r).params.get("jobs_per_gpu") == 2                       # at once
    share.update(three_d=1)
    L.tick(p)
    assert p.job(r).params.get("jobs_per_gpu") == 1                       # and at a tick
    t = L._Tick(p, log=lambda *a: None)
    assert r in [j.id for j in L._yield_candidates(t, []) if j is not None]


def test_freeing_micrographs_and_a_confirmed_reextraction_exclude_each_other(tmp_path, monkeypatch):
    """A tick that read reextract_box_a 0 went on to free micrographs after the user had confirmed the full-size
    re-extraction, whose Extract then left them out without a word. The freeing reads the option again under the
    session's lock (held when the box is set), a box asked for while a freeing pass is under way is refused, and a
    round whose re-extraction would leave freed micrographs out waits and says so."""
    from celeris import micfree
    p, s = _session(tmp_path)
    L.set_stage(p, "motion", options=dict(free_micrographs=True))
    freed, calls = dict(n=0, bytes=0, rebuild=0), []
    monkeypatch.setattr(micfree, "freed_counts", lambda project, job: freed)

    def auto_free(project, mc, **k):                  # while a pass is under way, the user confirms a box
        calls.append(1)
        with pytest.raises(ValueError, match="being freed"):
            L.confirm_reextract(project, 300)
        return None
    monkeypatch.setattr(micfree, "auto_free", auto_free)
    t = L._Tick(p, log=lambda *a: None)
    L.ticker._t_free(t)
    assert calls == [1] and not L.load(p)["stages"]["motion"].get("freeing")
    t = L._Tick(p, log=lambda *a: None)               # the tick has read the file: no box ...
    L.confirm_reextract(p, 300)                       # ... the user confirms one ...
    L.ticker._t_free(t)                               # ... and the tick's freeing is held
    assert calls == [1]
    freed["n"] = 4                                    # (freed all the same, by hand): the round waits, said
    t = L._Tick(p, log=lambda *a: None)
    sel = p.job(s["ex"].id)
    assert L._round_particles(t, sel, t.st["refine"]["options"]) is None
    t.flush()
    stall = L.load(p)["stages"]["refine"]["stall"]
    assert "4 micrographs" in stall and "waits" in stall


def test_a_tick_does_not_look_up_every_round_a_node_ever_made(tmp_path, monkeypatch):
    """Every round job of every node was read from the catalog at every tick (to leave out the stopped ones): a node
    with rounds every few minutes cost a lookup per round, per tick, growing through the collection. Rounds the
    tick's own read of the catalog shows ended are not read again; a round stopped is still left out."""
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    p.set_status(p.job(r1), "finished", {})
    old = []
    for i in range(30):                                           # (thirty rounds made and ended earlier)
        j = p.new_job("Class2D", dict(live_branch=bid), [s["ex"]], f"r{i}")
        p.set_status(j, "cancelled" if i == 7 else "finished", {})
        old.append(j.id)
    B._change(p, lambda d, bs: bs[bid].update(jobs=old + [r1]))
    asked = []
    real = B._status
    monkeypatch.setattr(B, "_status", lambda project, jid: asked.append(int(jid)) or real(project, jid))
    L.tick(p)
    assert not set(asked) & set(old), sorted(set(asked))
    seen = []
    real_due = B.due
    monkeypatch.setattr(B, "due", lambda tr, b, *a, **k: seen.append(list(b["jobs"])) or real_due(tr, b, *a, **k))
    L.tick(p)
    assert seen and old[7] not in seen[-1] and len(seen[-1]) == 30      # (the stopped round: not a round)


def test_the_staged_maps_of_an_importmap_restarted_since_the_tick_read_stay(tmp_path):
    """The tick's read of the catalog showed a map round's ImportMap failed; restarted in place before the staging
    copies were cleaned, its staged maps were removed while it needed them (the tick's read stood for its status)."""
    from types import SimpleNamespace
    p = Project(str(tmp_path / "prj"))
    rf = p.new_job("Refine3D", dict(sym="C1"), [], "live")
    im = p.new_job("ImportMap", {}, [], "r1")
    p.set_status(im, "queued")                                    # restarted since the tick read it
    dst = os.path.join(p.job(rf.id).data_path, "live", "map_r01")
    os.makedirs(dst)
    t = SimpleNamespace(p=p, d={"map_rounds": {f"{rf.id}:1": im.id}}, jobs=p.jobs(), _ended={im.id: "failed"})
    B._drop_staging(t)
    assert os.path.isdir(dst)


def test_play_after_a_round_stopped_once_it_ran_makes_it_again(tmp_path):
    """A round that ran and was stopped on its page pauses the node with "▶ makes that round again" - ▶ made none
    (the stopped round stood for the trigger's counts), and an end round stopped so never came."""
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    p.set_status(p.job(r1), "finished", {})
    for k in ("m3.tif", "m4.tif", "m5.tif"):
        _more(p, s, k)
    L.tick(p)
    r2 = _rounds(p, bid)[-1]
    _earlier(p, bid)
    p.set_params(p.job(r2), run_started=time.time() - 5)
    p.set_status(p.job(r2), "running")
    p.set_status(p.job(r2), "cancelled", dict(error="stopped by the user"))
    L.tick(p)
    b = B.branches(p)[bid]
    assert b["state"] == "paused" and "▶ makes that round again" in b["why"]
    B.set_state(p, bid, "running")
    L.tick(p)
    rs = _rounds(p, bid)
    assert len(rs) == 3 and p.job(rs[-1]).status == "queued"


def test_a_snapshot_is_not_reused_when_the_gate_passes_other_particles(tmp_path, monkeypatch):
    """The snapshot Select of the extraction was reused while the particle count stood: limits of the micrograph gate
    changed meanwhile were ignored by the next round."""
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    p.set_status(p.job(r1), "finished", {})
    sel1 = int(p.job(r1).params["particles"])
    B.set_state(p, bid, "running", now=True)         # the same particles, the same gate: the same Select
    L.tick(p)
    r2 = _rounds(p, bid)[-1]
    assert int(p.job(r2).params["particles"]) == sel1
    p.set_status(p.job(r2), "finished", {})
    monkeypatch.setattr(L.class2d, "_gated", lambda t, ex, uids: (uids[:80], len(uids) - 80))   # (40 left out now)
    B.set_state(p, bid, "running", now=True)
    L.tick(p)
    r3 = _rounds(p, bid)[-1]
    sel3 = int(p.job(r3).params["particles"])
    assert r3 != r2 and sel3 != sel1 and p.summary_of(p.job(sel3)).get("particles") == 80


def test_a_round_that_failed_on_a_full_disk_waits_for_space_and_goes_on(tmp_path, monkeypatch):
    """A node's round failed on a full disk: it was made again once at the next tick (the disk still full), then the
    node waited for ▶ for good, while the stages wait for space and go on by themselves."""
    err = "OSError: [Errno 28] No space left on device"
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    free = [0.5]
    monkeypatch.setattr(L.jobs, "_disk_of", lambda project, e: (project.root, free[0]))
    for _ in range(3):                               # the disk full: no new round, the node says what it waits for
        r = _rounds(p, bid)
        if p.job(r[-1]).status == "queued":
            p.set_status(p.job(r[-1]), "failed", {"error": err})
        L.tick(p)
    b = B.branches(p)[bid]
    assert len(_rounds(p, bid)) == 1 and "disk is full" in b["why"] and "by itself" in b["why"]
    free[0] = 500.0                                  # space again: made again without a press, more than once
    for want in (2, 3):
        L.tick(p)
        r = _rounds(p, bid)
        assert len(r) == want and p.job(r[-1]).status == "queued"
        p.set_status(p.job(r[-1]), "failed", {"error": err})
    for _ in range(4):                               # ... but not for ever (MAX_RETRIES in a row)
        L.tick(p)
        r = _rounds(p, bid)
        if p.job(r[-1]).status == "queued":
            p.set_status(p.job(r[-1]), "failed", {"error": err})
    L.tick(p)
    assert len(_rounds(p, bid)) == 1 + L.MAX_RETRIES and "▶ to try again" in B.branches(p)[bid]["why"]


def _collection_over(p, s):
    L.set_stage(p, "import", options=dict(end_after_s=60.0))
    with p._db() as c:
        c.execute("UPDATE movies SET added=?", (time.time() - 120,))
    for k in ("mc", "pk", "ex"):
        p.set_status(p.job(s[k].id), "finished", {})


def test_a_node_on_a_node_takes_that_nodes_end_round(tmp_path):
    """An at-the-end node on another node made its round at the first tick after the extraction's end, on the round
    the other node had finished by then, and never ran on that node's own end round."""
    p, s = _session(tmp_path)
    a = _node(p, s, dict(mode="every_n", n=50))
    L.tick(p)
    (r1,) = _rounds(p, a)
    p.set_status(p.job(r1), "finished", {})
    d = jobgraph.add_draft(p, "Select", {"source": str(r1)})
    bb = B.add(p, d["id"], dict(mode="at_end"))["id"]
    _more(p, s, "m3.tif", 20)                        # fewer than 50 new: a's next round is its end round
    _collection_over(p, s)
    for _ in range(3):
        L.tick(p)
    ra = _rounds(p, a)
    assert len(ra) == 2 and p.job(ra[-1]).status == "queued"          # a's end round, not started yet
    b = B.branches(p)[bb]
    assert _rounds(p, bb, "Select") == [] and not b.get("end_done") and "waiting for the last round" in b["why"]
    p.set_status(p.job(ra[-1]), "finished", {})
    for _ in range(3):
        L.tick(p)
    (rb,) = _rounds(p, bb, "Select")
    assert int(p.job(rb).params["source"]) == ra[-1] and B.branches(p)[bb].get("end_done")
    for _ in range(2):                               # once
        L.tick(p)
    assert _rounds(p, bb, "Select") == [rb]


def test_a_node_on_the_select_stage_takes_the_last_selection(tmp_path, monkeypatch):
    """A node on the Select stage made its end round on the selection there was when the extraction ended; the last
    2D round's selection, which came after, was never taken."""
    def stage_select(sel, prev=None):
        d = L.load(p)
        d["stages"]["select"].update(job=sel.id, state="paused", **({"prev": prev} if prev else {}))
        L.save(p, d)
    p, s = _session(tmp_path, n_movies=6)            # 240 particles
    ex = s["ex"]
    uids = L._extracted_uids(p, ex)
    sa = p.select(ex, uids[:150], label="round_a")
    stage_select(sa)
    d = jobgraph.add_draft(p, "Class2D", {"particles": str(sa.id)}, {"n_classes": 10}, label="on select")
    bid = B.add(p, d["id"], dict(mode="every_n", n=100))["id"]
    L.tick(p)
    (r1,) = _rounds(p, bid)
    p.set_status(p.job(r1), "finished", {})
    sb = p.select(ex, uids[:200], label="round_b")   # 50 new: no round
    stage_select(sb, sa.id)
    _collection_over(p, s)                           # the last 2D round and its selection are still to come
    for _ in range(3):
        L.tick(p)
    b = B.branches(p)[bid]
    assert _rounds(p, bid) == [r1] and not b.get("end_done") and "waiting for the last round" in b["why"]
    sc = p.select(ex, uids, label="final")           # the last selection: all 240
    stage_select(sc, sb.id)
    L.tick(p)
    assert _rounds(p, bid) == [r1]                   # (not at once: the stage may have more to do)
    monkeypatch.setattr(B, "END_SETTLE_S", 0.0)      # nothing under way and nothing changed for long enough
    L.tick(p)
    r = _rounds(p, bid)
    assert len(r) == 2 and int(p.job(r[-1]).params["particles"]) == sc.id and B.branches(p)[bid].get("end_done")


def test_a_queued_round_on_the_growing_extraction_is_not_made_again_every_tick(tmp_path, monkeypatch):
    """An "after" node on the Extract stage whose round waits in the queue was made again - a new job and a new
    snapshot Select - at every tick with new particles."""
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="after"))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    sels = len(p.jobs("Select"))
    for i in range(4):
        _more(p, s, f"x{i}.tif")
        L.tick(p)
    assert _rounds(p, bid) == [r1] and p.job(r1).status == "queued" and len(p.jobs("Select")) == sels
    j = p.job(r1)                                    # made long enough ago: once
    p.set_params(j, live_base=dict(j.params["live_base"], last_t=time.time() - B.SNAP_REPLACE_S - 1))
    L.tick(p)
    r = _rounds(p, bid)
    assert len(r) == 2 and p.job(r[0]).status == "cancelled" and p.job(r[1]).status == "queued"
    assert int(p.job(r[1]).params["live_n"]) == 120 + 4 * 40
    p.set_status(p.job(r[1]), "finished", {})        # ... and what came while a round ran is the next round's
    _more(p, s, "y.tif")
    L.tick(p)
    assert len(_rounds(p, bid)) == 3


def test_a_rounds_note_counts_the_particles_its_snapshot_holds(tmp_path, monkeypatch):
    """With the micrograph gate leaving particles out, a node's note and its round's live_n said the extraction's count
    ("queued on 120 particles") while the round's Select held 80."""
    p, s = _session(tmp_path)
    monkeypatch.setattr(L.class2d, "_gated", lambda t, ex, uids: (uids[:80], len(uids) - 80))
    bid = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    sel = p.job(int(p.job(r1).params["particles"]))
    assert p.summary_of(sel).get("particles") == 80
    assert p.job(r1).params["live_n"] == 80
    text = [e["text"] for e in L.load(p)["events"] if p.job(r1).name in e["text"] and "queued" in e["text"]]
    assert text and "on 80 particles" in text[-1], text
    assert B.branches(p)[bid]["last_n"] == 120       # (the trigger counts the extraction, as before)


def test_a_nodes_rounds_are_read_in_one_look_at_the_catalog(tmp_path, monkeypatch):
    """node_rounds read every round a node ever made with project.job, one catalog query each, at every tick (238 reads
    a tick for 4 nodes x 76 rounds). Now one query: the same jobs, statuses and parameters."""
    from celeris.project import Project as P_
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=40))
    for name in ("m3.tif", "m4.tif", "m5.tif"):
        L.tick(p)
        p.set_status(p.job(_rounds(p, bid)[-1]), "finished", {})
        _more(p, s, name)
    p.set_status(p.job(_rounds(p, bid)[0]), "deleted", {})
    t = type("T", (), {"p": p})()
    ids = sorted(int(i) for i in p.jobs("Class2D", include_deleted=True)["id"]
                 if p.job(int(i)).params.get("live_branch") == bid)
    want = [(i, p.job(i).status, p.job(i).params) for i in ids]
    calls = []
    real = P_.job
    monkeypatch.setattr(P_, "job", lambda self, ref: calls.append(ref) or real(self, ref))
    got = B.node_rounds(t, bid, B.branches(p)[bid], gone=True)
    assert [(j.id, j.status, j.params) for j in got] == want and len(want) >= 3
    assert calls == []
    assert [j.id for j in B.node_rounds(t, bid, B.branches(p)[bid])] == [i for i, st, _ in want if st != "deleted"]


def test_a_snapshots_particle_table_is_read_outside_the_sessions_lock(tmp_path, monkeypatch):
    """_snapshot read the extraction's particle table (twice) and the gate inside live.json's lock, so a press on the
    Live page waited for them. Now they are read before the lock; inside it only the count is checked and the Select
    written - the same Select."""
    import contextlib
    p, s = _session(tmp_path)
    bid = _node(p, s, dict(mode="every_n", n=100))
    held, inside = [0], []
    real_lock, real_read = L._locked, L._extracted_uids

    @contextlib.contextmanager
    def locked(project):
        with real_lock(project):
            held[0] += 1
            try:
                yield
            finally:
                held[0] -= 1
    monkeypatch.setattr(L.state, "_locked", locked)
    monkeypatch.setattr(L.counts, "_extracted_uids",
                        lambda project, ex: inside.append(held[0] > 0) or real_read(project, ex))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    assert p.summary_of(p.job(int(p.job(r1).params["particles"]))).get("particles") == 120
    assert inside and not any(inside), inside


def test_a_round_on_a_cluster_lane_does_not_hold_the_local_chain(tmp_path):
    """Round jobs in a chain take turns on this machine's GPUs; a node's round on a cluster lane, waiting in the
    cluster's queue, held every local round (queued_gpu_rounds already leaves lane rounds out)."""
    p, s = _session(tmp_path)
    a = _node(p, s, dict(mode="every_n", n=100))
    L.tick(p)
    (ra,) = _rounds(p, a)
    p.set_params(p.job(ra), lane={"name": "gpu-lane"})            # (its round sent to a cluster lane)
    d = jobgraph.add_draft(p, "Class2D", {"particles": str(s["ex"].id)}, {"n_classes": 12}, label="second")
    b = B.add(p, d["id"], dict(mode="every_n", n=100))["id"]
    L.tick(p)
    assert len(_rounds(p, b)) == 1, B.branches(p)[b].get("why")
    t = type("T", (), {"p": p, "d": L.load(p)})()
    assert B.chain_holder(t) == p.job(_rounds(p, b)[0]).name


def test_nodes_in_a_chain_take_turns(tmp_path):
    """Round jobs in a chain went by node number: a node due again after each of its rounds took the chain every time
    and a second node never ran (5 rounds to 0)."""
    p, s = _session(tmp_path)
    a = _node(p, s, dict(mode="every_n", n=40))
    d = jobgraph.add_draft(p, "Class2D", {"particles": str(s["ex"].id)}, {"n_classes": 12}, label="second")
    b = B.add(p, d["id"], dict(mode="every_n", n=40))["id"]
    for i in range(4):
        L.tick(p)
        for k in (a, b):
            for r in _rounds(p, k):
                if p.job(r).status == "queued":
                    p.set_status(p.job(r), "finished", {})
        _more(p, s, f"x{i}.tif")
    assert len(_rounds(p, a)) == 2 and len(_rounds(p, b)) == 2


def test_the_session_route_answers_briefly_when_asked(tmp_path, dashboard, monkeypatch):
    """Every press on the Live page (a stage's state, an option, Start all one stage at a time) made the route build
    the whole session status, which the page threw away and read again. With brief: true it answers {ok: true}."""
    from celeris.livesession import counts
    p, s = _session(tmp_path)
    c = dashboard(p)
    built, real = [], counts.status
    monkeypatch.setattr(counts, "status", lambda project, *a, **kw: built.append(1) or real(project, *a, **kw))
    r = c.post("/api/project/session", json={"stage": "class2d", "auto": False, "brief": True})
    assert r.status_code == 200 and r.json() == {"ok": True} and built == []
    assert L.load(p)["stages"]["class2d"]["auto"] is False
    r = c.post("/api/project/session", json={"rounds": "parallel", "brief": True})
    assert r.json() == {"ok": True} and built == []
    r = c.post("/api/project/session", json={"stage": "class2d", "auto": True})
    assert r.status_code == 200 and "stages" in r.json() and built == [1]     # (without it: the status, as before)


def test_a_round_the_quota_can_never_place_holds_no_chain(tmp_path):
    """With the session's quota at 1 GPU, a node whose gpus asks for 2 must not make a round that stays queued for
    ever ("queued", no stall) and holds the chain - the other node, ab initio and per-round refinements waiting
    behind it. No such round is made (the node says why and what to change), and a round queued before the quota
    was lowered holds no chain either."""
    from celeris import livequota
    p, s = _session(tmp_path)
    livequota.set_quota(p, max_gpus=1)
    d1 = jobgraph.add_draft(p, "Class2D", {"particles": str(s["ex"].id)}, {"n_classes": 10, "gpus": "0,1"}, label="two")
    a = B.add(p, d1["id"], dict(mode="every_n", n=10))["id"]
    d2 = jobgraph.add_draft(p, "Class2D", {"particles": str(s["ex"].id)}, {"n_classes": 10}, label="one")
    b = B.add(p, d2["id"], dict(mode="every_n", n=10))["id"]
    L.tick(p)
    na = B.branches(p)[a]
    assert _rounds(p, a) == [] and "asks for 2 GPUs" in na["stall"] and "change its gpus setting" in na["why"], na
    assert len(_rounds(p, b)) == 1, B.branches(p)[b].get("why")
    assert B.chain_holder(L._Tick(p, print)) == p.job(_rounds(p, b)[0]).name     # (b's round, which can run)
    # a round queued with no quota, the quota lowered after it: it holds no chain and its node says why
    (tmp_path / "second").mkdir()
    p2, s2 = _session(tmp_path / "second")
    d3 = jobgraph.add_draft(p2, "Class2D", {"particles": str(s2["ex"].id)}, {"n_classes": 10, "gpus": "0,1"},
                            label="two")
    a2 = B.add(p2, d3["id"], dict(mode="every_n", n=10))["id"]
    L.tick(p2)
    (ra,) = _rounds(p2, a2)
    livequota.set_quota(p2, max_gpus=1)
    d4 = jobgraph.add_draft(p2, "Class2D", {"particles": str(s2["ex"].id)}, {"n_classes": 10}, label="one")
    b2 = B.add(p2, d4["id"], dict(mode="every_n", n=10))["id"]
    L.tick(p2)
    assert p2.job(ra).status == "queued" and "cannot start" in B.branches(p2)[a2]["stall"]
    assert len(_rounds(p2, b2)) == 1 and B.chain_holder(L._Tick(p2, print)) != p2.job(ra).name


def test_a_3d_node_starts_at_the_refine_stage_s_own_count():
    """A Refine3D / LocalRefine node counting the extraction would be due at 1, 2, 3 ... particles (36 GPU
    rounds by 2,000). Its default trigger makes the first round at the refine stage's own start (50,000); a short
    collection still gets its end round."""
    now = 1000.0
    counted = [t for t in sorted(B.ROUNDS_3D) if B.default_trigger(t)["mode"] == "grow"]
    assert "Refine3D" in counted and "Reconstruct" in counted
    for typ in counted:
        tr = B.coerce_trigger(B.default_trigger(typ))
        first = int(tr["start_after"])
        assert first >= B.START_3D, typ
        assert not B.due(tr, {}, 5, True, True, False, now)[0], typ
        assert not B.due(tr, {}, first - 1, True, True, False, now)[0], typ
        assert B.due(tr, {}, first, True, True, False, now)[0], typ
        assert B.due(tr, {}, 2000, True, True, True, now)[0], typ          # (the collection over: its end round)
    made = [n for n in range(0, 2001) if B.due(B.coerce_trigger(B.default_trigger("Refine3D")),
                                               {}, n, True, True, False, now)[0]]
    assert made == []


def test_a_count_trigger_on_a_replaced_or_shrunk_input_counts_from_zero():
    """A round at 5,000 particles of the old Extract, the new one holding 400: every_n 1,000 does not wait for the
    retired job's count with the end round never coming. The count starts again from zero: due at 1,000
    new particles, and at the end of the collection."""
    tr = B.coerce_trigger(dict(mode="every_n", n=1000))
    now = time.time()
    b = dict(jobs=[1], last_n=5000, last_t=now - 3600, end_done=False)
    assert not B.due(tr, b, 400, True, True, False, now)[0]
    assert B.due(tr, b, 1000, True, True, False, now)[0]
    assert B.due(tr, b, 400, True, True, True, now)[0], "no end round on the replaced input"


def test_a_shrunk_input_is_a_first_round_again_for_grow_and_min_grow():
    """After a shrink, a grow trigger does not aim at 1 particle (the 50,000 start of a 3D node passed over), nor
    does min_grow compare the smaller replacement with the retired job's count for ever."""
    from types import SimpleNamespace
    from celeris import livequota
    now = time.time()
    tr = B.coerce_trigger(dict(mode="grow", x=1.5, start_after=50000))
    b = dict(jobs=[1], last_n=60000, last_t=now - 3600, end_done=False)
    go, why, _ = B.due(tr, b, 1000, True, True, False, now)
    assert not go and "50,000" in why
    assert B.due(tr, b, 50000, True, True, False, now)[0]
    g = B.coerce_trigger(dict(mode="every_n", n=100, min_grow=2.0))
    assert B.failed_condition(g, dict(jobs=[1], last_n=5000), 400, True, None) is None
    assert B.failed_condition(g, dict(jobs=[1], last_n=5000), 6000, True, None)     # (grew, but under x2)
    # the quota's GPUs bound a job's ask as max_gpus does: 2 asked, 1 GPU named - never placed
    q = dict(gpus=[0], max_gpus=0, cluster_jobs=0)
    assert livequota.never_placed(None, SimpleNamespace(type="Class2D", params=dict(gpus="any:2")), q)
    assert livequota.never_placed(None, SimpleNamespace(type="Class2D", params=dict(gpus="auto")), q) is None


def test_a_smaller_replacement_is_counted_from_zero(tmp_path, monkeypatch):
    """In a session: the node's end round made on the Extract stage's job (160 particles), then the
    stage's Extract replaced by a smaller one (a re-extraction): it is counted from zero - 30 particles wait for the
    50 of every_n, 60 make a round (counted from the retired job's 160, it would wait for 210)."""
    p, s = _session(tmp_path)                        # 120 particles
    bid = _node(p, s, dict(mode="every_n", n=50))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    p.set_status(p.job(r1), "finished", {})
    _more(p, s, "x.tif")                             # 160
    _collection_over(p, s)
    monkeypatch.setattr(B, "END_SETTLE_S", 0.0)
    for _ in range(4):
        L.tick(p)
        for j in _rounds(p, bid):
            if p.job(j).status in ("queued", "running"):
                p.set_status(p.job(j), "finished", {})
    assert B.branches(p)[bid].get("end_done"), B.branches(p)[bid]
    made = _rounds(p, bid)
    ex2 = scheduler.queue_job(p, "Extract", dict(picks=s["pk"].id), dict(particle_a=200.0))
    m = int(p.movies()["id"].min())
    rng = np.random.default_rng(1)
    p.add_particles(ex2, m, rng.uniform(100, 4000, (30, 2)), rng.standard_normal((30, 8, 8)).astype(np.float32), 4.0,
                    columns=dict(score=rng.uniform(0, 1, 30).astype(np.float32)))
    p.set_status(p.job(ex2.id), "finished", {})
    L.set_stage(p, "extract", job=ex2.id)
    L.tick(p)
    b = B.branches(p)[bid]
    assert _rounds(p, bid) == made and "(30 now)" in (b.get("why") or ""), b.get("why")
    m2 = int(p.movies()["id"].max())
    p.add_particles(ex2, m2, rng.uniform(100, 4000, (30, 2)), rng.standard_normal((30, 8, 8)).astype(np.float32), 4.0,
                    columns=dict(score=rng.uniform(0, 1, 30).astype(np.float32)))
    for _ in range(2):
        L.tick(p)
    b = B.branches(p)[bid]
    assert len(_rounds(p, bid)) == len(made) + 1, {k: b.get(k) for k in ("why", "stall", "last_n", "last_src",
                                                                         "end_done", "inputs", "jobs")}
