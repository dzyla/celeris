# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job rule book answers as today's code does (guard rail c of its design): the adapter's
rules reproduce the scheduler's, the node graph's and jobinputs' tables, and the walk over Carry rules
(jobrules.offers) reproduces holds / the poses a job holds or names (jobinputs_core._own_poses: poses_of's first step;
poses_of and default_poses walk on upstream, jobinputs_core.poses_lineage, which phase P2 writes as carries) /
images_of for every job of the fidelity project - except the listed disagreements between today's copies
(jobrules.KNOWN_DISAGREEMENTS)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import fidelity_project as fp                      # noqa: E402

from celeris import jobgraph, jobrules as jr, reconstruct      # noqa: E402
from celeris import scheduler as sc                             # noqa: E402
from celeris.jobinputs_core import _own_poses, _reg, holds, images_of, poses_of, type_holds   # noqa: E402
from celeris.project import Project                             # noqa: E402


def _own(ts) -> set:
    """Types of a rule, without the form types made as another type (jobrules.MADE_AS: they run by its rules)."""
    return set(ts) - set(jr.MADE_AS)


@pytest.fixture(scope="module")
def reg():
    return _reg()


@pytest.fixture(scope="module")
def book():
    return jr.book(refresh=True)


@pytest.fixture(scope="module")
def prj(tmp_path_factory):
    root = tmp_path_factory.mktemp("rules") / "prj"
    fp.build_all(root)
    return Project(str(root))


def _id(j):
    return getattr(j, "id", None)


def ask(fn, *a, **kw):
    """A lineage question's whole answer: the job's id, or the exception's type and words."""
    try:
        return "job", _id(fn(*a, **kw))
    except Exception as e:                          # noqa: BLE001 - whatever today's function raises is the answer
        return type(e).__name__, str(e)


def same_lineage(p, j, reg):
    assert jr.held(p, j) == holds(p, j, reg), j.name
    assert ask(jr.giver, p, j, "poses") == ask(_own_poses, p, j, reg), j.name
    assert ask(jr.giver, p, j, "images") == ask(images_of, p, j, reg), j.name
    # no carry is disputed since B5 (default_poses is poses_of): disputed=True answers the same
    assert ask(jr.giver, p, j, "poses", disputed=True) == ask(jr.giver, p, j, "poses"), j.name
    # poses_of: the job's own when it holds or names them, else found upstream (poses_lineage)
    own, up = ask(_own_poses, p, j, reg), ask(poses_of, p, j, reg)
    if own[0] == "job" and own[1] is not None:
        assert up == own and ask(reconstruct.default_poses, p, j) == own, j.name


# ------------------------------------------------------------------ tables
def test_scheduler_tables(book):
    from celeris import lanes
    from celeris.livesession import jobs as live_jobs
    assert _own(jr.types(resumable=True)) == set(sc.RESUMABLE)
    assert _own(jr.types(restart="copy")) == set(sc.RESTART_COPY)
    assert _own(jr.types(auto_select=True)) == set(sc.AUTO_SELECT)
    assert _own(jr.types(local_only=True)) == set(lanes.LOCAL_ONLY)
    assert _own(jr.types(gpu="optional")) == set(sc.GPU_OPTIONAL)
    assert _own(jr.types(gpu="shared")) == set(sc.SHARED_GPU)
    assert set(jr.PER_JOB) <= set(book) and {t for t, r in book.items() if r.run.per_job} == set(jr.PER_JOB)
    assert {t: set(v) for t, v in jr.follows().items()} == {t: set(v) for t, v in sc.FOLLOWS.items()}
    for t, v in jr.follows().items():
        assert tuple(v) == tuple(sc.FOLLOWS[t]), t                  # (the order too)
    st = {t: r.run.stream for t, r in book.items() if r.run.stream}
    # (default settings; a streaming Class2D starts at once and waits inside: beside counts nothing for it)
    assert {t: s.min_items for t, s in st.items() if s.min_items != 1} == dict(sc.FOLLOW_MIN, Class2D=0)
    assert {t for t, s in st.items() if s.live_any} == set(sc.LIVE_ANY_INPUT)
    assert {t: s.needs for t, s in st.items() if s.needs} == {t: tuple(v) for t, v in sc.LIVE_NEEDS.items()}
    assert {t: s.need_gb for t, s in st.items() if s.need_gb is not None} == dict(live_jobs.LIVE_NEED_GB)
    kept = {t: o.kept_when_stopped for t, r in book.items() for o in r.outs if o.kept_when_stopped}
    assert kept == dict(sc.KEPT_WHEN_STOPPED)


# the jobs the scheduler decides about by their own parameters, beside the default one of every type
VARIANTS = (("PlaceMolecules", dict(gpus="auto")), ("PlaceMolecules", dict(gpus="cpu")), ("PlaceMolecules", dict(gpus="1")),
            ("Subtract", dict(revert=True)), ("Subtract", dict(revert=False)), ("SymExpand", {}),
            ("BestMicrographs", dict(measure=False)), ("BestMicrographs", dict(measure=True)),
            ("Denoise", dict(micrographs=1, train_items=20)), ("Denoise", dict(tomograms=1, train_items=20)),
            ("Denoise", dict(micrographs=1, network="7")), ("Curate", {}))


def test_the_scheduler_decides_the_same_for_a_job_of_every_type(reg, book):
    cases = [(t, {}) for t in reg] + list(VARIANTS)
    for t, params in cases:
        if t in jr.MADE_AS:                         # (no job has the form's type: test_a_form_type_runs_by_...)
            continue
        j = jr.sample(t, reg, **params)
        run = jr.run_of(j)
        assert (run.gpu == "none") == sc.cpu_only(j), (t, params)
        assert run.light == sc.light(j), (t, params)
        if run.gpu == "one":
            assert sc.job_count(j) == 1, (t, params)
        if run.gpu == "shared":
            assert t in sc.SHARED_GPU and not sc.cpu_only(j), (t, params)
        if not params:                              # the type's own rule = the default job's
            typed = "none" if book[t].run.gpu == "optional" else book[t].run.gpu
            assert (typed, book[t].run.light) == (run.gpu, run.light), t
    assert jr.run_of(jr.sample("SymExpand", reg)).gpu == "none" and book["SymExpand"].run.light
    assert jr.run_of(jr.sample("PlaceMolecules", reg, gpus="auto")).gpu == "one"
    assert jr.run_of(jr.sample("Subtract", reg, revert=True)).gpu == "none"
    assert jr.run_of(jr.sample("Subtract", reg)).gpu == "many"


def test_the_queue_starts_a_follower_at_the_rule_books_count(reg, book, monkeypatch, tmp_path):
    """scheduler.beside itself, asked with 0, 1, 2 ... items made by the running input: the first count at which it
    starts the job is the rules' min_items (a Denoise job: its training items, not the type's 1)."""
    from celeris import cluster
    from celeris.project import Job
    monkeypatch.setattr(cluster, "lane_of", lambda j: None)
    made = {"n": 0}
    monkeypatch.setattr(sc, "done_count", lambda project, j: made["n"])
    cases = [(t, {}) for t in sc.FOLLOWS if t != "Class2D"]
    cases += [("Class2D", dict(stream=True))]                       # (a streaming Class2D: at once, it waits inside)
    cases += [("Denoise", dict(micrographs=1, train_items=20)), ("Denoise", dict(micrographs=1, train_items=7)),
              ("Denoise", dict(micrographs=1, network="7"))]
    seen = set()
    for t, params in cases:
        up = Job(1, sc.FOLLOWS[t][0], "001_up", "", {}, [], "running", str(tmp_path))
        base = jr.sample(t, reg, follow=True, **params)
        j = Job(2, t, f"002_{t.lower()}", "", base.params, [1], "queued", str(tmp_path))
        p = jr._Stub(up, j)
        first = None
        for n in range(0, 200):
            made["n"] = n
            if sc.beside(p, j, {1: "running", 2: "queued"}) is not None:
                first = n
                break
        assert first == jr.run_of(j).stream.min_items == jr.follow_min(j), (t, params, first)
        seen.add(first)
    assert {1, 20} <= seen and len(seen) >= 3       # Curate's 20, a Denoise's own count, the others' 1


def test_clearing_and_tag_lists(book):
    import importlib
    from celeris import clearing, project
    assert _own(jr.types(rebuild="exact")) == set(project.REBUILDABLE) == set(clearing.EXACT)
    assert _own(jr.types(clear="never")) == set(clearing.NEVER)
    assert _own(jr.types(clear="table")) == set(clearing.TABLE_ONLY) - set(clearing.NEVER)
    for tag, (mod, name) in jr.TAGS.items():
        today = getattr(importlib.import_module(f"celeris.{mod}"), name)
        assert set(jr.types(tag=tag)) == set(today) & set(book), tag


def test_live_tables(book):
    from celeris import livebranch, livesta
    from celeris.livesession import control, state
    for stage, ts in {**state.TYPES, **livesta.TYPES}.items():
        assert set(jr.types(stage=stage)) == set(ts), stage
    sta = {t for ts in livesta.TYPES.values() for t in ts}
    assert set(jr.types(live_mode="stream")) == set(state.LIVE_JOBS) | set(jr.LIVE_GATES) | sta
    assert jr.rules_of("Curate").live.mode == "stream"          # (the session makes its micrograph gate live)
    assert {t for t, r in book.items() if r.live.resumable} == set(state.RESUMABLE)
    assert {r.live.settings_stage: t for t, r in book.items() if r.live.settings_stage} == dict(control.SETTINGS_TYPE)
    for t, r in book.items():
        assert r.live.trigger == livebranch.default_trigger(t), t
    for name, word in (("ROUNDS_3D", "rounds3d"), ("AFTER_MAP", "after_map"), ("AT_END", "at_end"),
                       ("ONCE_AFTER", "once_after")):
        got = {t for t, r in book.items() if r.live.rounds == word}
        assert got <= set(getattr(livebranch, name)), name
    for t in book:                                  # (a type in two lists keeps the first: once_after, after_map, ...)
        lists = [w for n, w in (("ONCE_AFTER", "once_after"), ("AFTER_MAP", "after_map"), ("ROUNDS_3D", "rounds3d"),
                                ("AT_END", "at_end")) if t in getattr(livebranch, n)]
        assert book[t].live.rounds == (lists[0] if lists else ""), t


def test_next_steps(book):
    from celeris import jobinputs
    for t, r in book.items():
        rows = [(x.type, x.inputs, x.text) + ((x.settings,) if x.settings else ()) for x in r.then if x.when == ""]
        assert rows == [tuple(x) for x in jobinputs.FOLLOW.get(t, ())], t
        assert any(x.when == "last" for x in r.then) == (t in jobinputs.EXPORT_AFTER), t
    assert set(jobinputs.FOLLOW) <= set(book)


# ------------------------------------------------------------------ sockets
def test_type_holds_and_sockets(reg, book):
    for t in reg:
        static = [o.what for o in book[t].outs if o.when != "has_classes" and o.given != "never"]
        assert static == list(type_holds(t, reg)), t
        assert jr.out_sockets(t) == jobgraph.outputs(t, reg=reg), t
        for i in reg[t].inputs:
            assert book[t].in_sockets[i.name] == tuple(jobgraph.input_kinds(i)), (t, i.name)
    for t in ("Select", "ParticleSets", "Class2D", "Polish", "Refine3D"):
        for src in list(reg) + [None]:
            for params in ({}, {"poses": 7}, {"source": 3}):
                assert jr.out_sockets(t, params, src) == jobgraph.outputs(t, params, src, reg), (t, src, params)


# ------------------------------------------------------------------ the walk
def test_the_walk_answers_as_holds_and_poses_of(prj, reg):
    rows = prj.jobs()
    seen = set()
    for i in rows["id"].tolist():
        j = prj.job(int(i))
        seen.add(j.type)
        same_lineage(prj, j, reg)
    assert len(seen) >= 60                          # (the fidelity project: a job of nearly every particle-chain type)


def _job(i, t, status="finished", **params):
    from celeris.project import Job
    return Job(i, t, f"{i:03d}_{t.lower()}", "", params, [], status, os.devnull)


def test_the_walk_on_chains_the_fidelity_project_has_not(reg):
    # a Select of a Select of a 3D classification, a Polish and a CtfRefine of a refinement, a ParticleSets that kept
    # poses, an Extract of template matches (B5), an ab initio made from a Select
    p = jr._Stub(_job(1, "Extract"), _job(2, "Class3D", particles=1), _job(3, "Select", source=2),
                 _job(4, "Select", source=3), _job(5, "Refine3D", particles=4), _job(6, "CtfRefine", refine=5),
                 _job(7, "Polish", status="queued", refine=5, warp=True), _job(8, "ParticleSets", poses=5),
                 _job(9, "TemplateMatch"), _job(10, "Extract", picks=9), _job(11, "Class2D", particles=10),
                 _job(12, "Select", source=11), _job(13, "InitialModel", class2d=11, select=12),
                 _job(14, "Polish", status="queued", refine=5), _job(15, "ParticleSets"))
    for i in range(1, 16):
        same_lineage(p, p.job(i), reg)
    assert _id(jr.giver(p, p.job(4), "poses")) == 2 and "poses" in jr.held(p, p.job(4))     # (Select 3's table: uids)
    assert _id(jr.giver(p, p.job(7), "poses")) == 5 and "poses" in jr.held(p, p.job(7))
    assert "poses" not in jr.held(p, p.job(14)) and "poses" not in jr.held(p, p.job(6))
    assert _id(jr.giver(p, p.job(13), "images")) == 12
    assert jr.giver(p, p.job(10), "poses") is None and _id(poses_of(p, p.job(10), reg)) == 9   # (B5: found upstream)
    assert jr.giver(p, p.job(12), "poses") is None and _id(poses_of(p, p.job(12), reg)) == 9   # (the owner's case)


def test_the_walk_raises_and_holds_as_today_when_a_chain_is_broken(reg):
    # a job over several particle sets and a refinement of it, a job without particles, references to jobs that are
    # gone (a ParticleSets that kept poses still holds them; a Select of a missing source holds none), a source of 0
    p = jr._Stub(_job(1, "Extract"), _job(2, "PlaceMolecules", particles=[1, 1]), _job(3, "Refine3D", particles=2),
                 _job(4, "Refine3D"), _job(5, "ParticleSets", poses=99), _job(6, "Select", source=99),
                 _job(7, "Polish", status="queued", refine=99), _job(8, "CtfRefine", refine=99),
                 _job(9, "Select", source=0), _job(10, "Class2D", particles=99), _job(11, "Extract", picks=99),
                 _job(12, "Select", source=5), _job(13, "InitialModel", class2d=10))
    for i in range(1, 14):
        same_lineage(p, p.job(i), reg)
    assert ask(jr.giver, p, p.job(2), "images") == ("ValueError", "002_placemolecules is made from several particle sets")
    assert ask(jr.giver, p, p.job(3), "images") == ("ValueError", "002_placemolecules is made from several particle sets")
    assert ask(jr.giver, p, p.job(4), "images") == ("ValueError", "004_refine3d holds no particles")
    assert "poses" in jr.held(p, p.job(5)) and ask(jr.giver, p, p.job(5), "poses")[0] == "KeyError"
    assert "poses" not in jr.held(p, p.job(6)) and ask(jr.giver, p, p.job(6), "poses")[0] == "KeyError"
    # a Select of that ParticleSets: the poses are in the table of the job the set kept, which is gone
    assert "poses" in jr.held(p, p.job(12)) and ask(jr.giver, p, p.job(12), "poses")[0] == "KeyError"


# ------------------------------------------------------------------ disagreements
def beyond(now, pinned, where=""):
    """What `now` holds that `pinned` does not (lists as sets): the growth of a disagreement."""
    if isinstance(now, dict) and isinstance(pinned, dict):
        return [x for k, v in now.items() for x in
                (beyond(v, pinned[k], f"{where}/{k}") if k in pinned else [f"{where}/{k}: {v!r}"])]
    if isinstance(now, list) and isinstance(pinned, list):
        return [f"{where}: {x!r}" for x in now if x not in pinned]
    return [] if now == pinned else [f"{where}: {now!r} (was {pinned!r})"]


def test_no_disagreement_but_the_known_ones_as_pinned(capsys):
    now = jr.disagreements()
    known = {d["id"]: d["now"] for d in jr.KNOWN_DISAGREEMENTS}
    assert set(now) <= set(known), {k: now[k] for k in set(now) - set(known)}
    for k, v in known.items():
        assert v, k                                 # an entry pins what differs
        if k in now:
            assert not beyond(now[k], v, k), beyond(now[k], v, k)
    less = sorted(k for k, v in known.items() if now.get(k) != v)
    if less:                                        # fixed, wholly or partly: bring the entry's `now` down to it
        with capsys.disabled():
            print(f"\njobrules.KNOWN_DISAGREEMENTS: {', '.join(less)} differ less than pinned - update or remove")


def test_a_grown_or_new_disagreement_fails(monkeypatch):
    known = {d["id"]: d["now"] for d in jr.KNOWN_DISAGREEMENTS}
    assert beyond(dict(a=["x", "y"]), dict(a=["x"]), "B") == ["B/a: 'y'"]
    assert beyond(dict(a=["x"], b=1), dict(a=["x", "y"]), "B") == ["B/b: 1"]
    assert not beyond(dict(a=["x"]), dict(a=["x", "y"], b=1))
    # one more type the Live session's copy (livesession.state.RESUMABLE, imported before) does not have; the pages
    # have no copy (they read the served types: tests/test_job_rule_copies.py)
    monkeypatch.setattr(sc, "RESUMABLE", sc.RESUMABLE + ("Class2D",))
    now = jr.disagreements()
    assert "B1" in now and any("Class2D" in x for x in beyond(now["B1"], known.get("B1", {}), "B1"))


def test_a_copy_that_is_empty_or_unreadable_is_an_error(monkeypatch):
    assert jr._js_const("X", src="const X = {A: ['b', \"c\",], // why\n 'D': [],\n};") == {"A": ["b", "c"], "D": []}
    assert jr._js_const("X", src="const X = [\n  'a',\n  'b',\n];") == ["a", "b"]
    assert jr._js_const("X", src="const Y = [];") is None
    with pytest.raises(ValueError, match="not as a list or object"):
        jr._js_const("X", src="const X = new Set(['a']);")
    with pytest.raises(ValueError, match="plain data"):
        jr._js_const("X", src="const X = [a, 'b'];")
    for name in jr.JS_COPIES:                       # each copy the comparisons read is there, with data (none left
                                                    # today: the pages read the served types)
        assert jr._js_const(name), name
    monkeypatch.setattr(jr, "JS_COPIES", jr.JS_COPIES + ("NO_SUCH_LIST",))
    with pytest.raises(ValueError, match="NO_SUCH_LIST"):
        jr.disagreements()
    monkeypatch.undo()
    monkeypatch.setattr(sc, "RESUMABLE", ())
    with pytest.raises(ValueError, match="RESUMABLE is empty"):
        jr.disagreements()


def test_a_form_type_runs_by_the_rules_of_the_job_it_makes(book):
    """RefitCtf's form makes a MotionCtf job (refit_from): GPU, Resume, restart and rebuild are MotionCtf's; what it
    may start beside stays its own (scheduler.FOLLOWS)."""
    import dataclasses
    a, b = book["RefitCtf"].run, book["MotionCtf"].run
    assert dataclasses.replace(a, stream=None) == dataclasses.replace(b, stream=None)
    assert a.stream is not None and a.stream.follow == tuple(sc.FOLLOWS["RefitCtf"])
    j = jr.sample("RefitCtf")
    assert (jr.run_of(j).gpu, jr.run_of(j).light) == (b.gpu, b.light)       # (a job sampled from the form too)
