# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job rule book is complete (guard rail a of its design): every registered job type has
rules, every part of them is of the declared vocabulary, and the job-type JSON serves them."""
import json

import pytest

from celeris import jobgraph, jobrules as jr
from celeris.jobinputs_core import HOLDS, _reg


@pytest.fixture(scope="module")
def reg():
    return _reg()


@pytest.fixture(scope="module")
def book():
    return jr.book(refresh=True)


def test_every_registered_type_has_rules(reg, book):
    assert set(book) == set(reg)
    for t, r in book.items():
        assert r.type == t and isinstance(r.run, jr.Run) and isinstance(r.ui, jr.UI) and isinstance(r.live, jr.Live)


def test_outs_and_carries_use_the_vocabulary(reg, book):
    for t, r in book.items():
        whats = [o.what for o in r.outs]
        assert len(whats) == len(set(whats)), (t, whats)
        for o in r.outs:
            assert o.what in jr.TERMS, (t, o)
            assert o.when in jr.WHENS and (o.given is None or o.given in jr.WHENS), (t, o)
        assert sum(o.incremental for o in r.outs) <= 1, t
        for c in r.carries:
            assert c.what and set(c.what) <= set(jr.TERMS), (t, c)
            assert c.via and all(isinstance(k, str) and k for k in c.via), (t, c)
            assert c.check in ("", "holds", "type") and c.hop in ("near", "origin", "table"), (t, c)
            assert c.rows in ("same", "subset", "copies"), (t, c)
            assert (c.check == "type") == bool(c.types) and set(c.types) <= set(reg), (t, c)
            assert not c.disputed or c.disputed in {d["id"] for d in jr.KNOWN_DISAGREEMENTS}, (t, c)


def test_every_term_has_a_socket_and_every_held_word_is_a_term(reg):
    for w in jr.TERMS:
        assert (w in jobgraph.SOCKET) != (w in jr.NO_SOCKET), w
    assert set(jobgraph.SOCKET) <= set(jr.TERMS)
    held = {w for h in HOLDS.values() for w in h} | {w for s in reg.values() for w in (s.holds or ())}
    assert held <= set(jr.TERMS), held - set(jr.TERMS)


def test_run_rules_are_complete(reg, book):
    for t, r in book.items():
        assert r.run.gpu in jr.GPU_CLASSES, t
        assert r.run.restart in ("in_place", "copy") and r.run.rebuild in ("none", "exact"), t
        assert r.run.clear in ("files", "table", "never"), t
        if r.run.gpu == "none":
            assert r.run.light, t                   # a CPU job never waits for a GPU slot
        st = r.run.stream
        if st is not None:
            assert set(st.follow) <= set(reg), t
            for f in st.follow:                     # what it follows writes item by item
                assert any(o.incremental for o in book[f].outs), (t, f)
        if r.run.resumable:
            assert r.run.restart == "copy", t       # a job that resumes is never run again as itself


def test_then_rows_name_real_types_and_inputs(reg, book):
    for t, r in book.items():
        mine = {i.name for i in reg[t].inputs}
        for row in r.then:
            assert row.type in reg, (t, row.type)
            assert row.when in ("", "last"), (t, row)
            assert row.inputs, (t, row)
            theirs = {i.name for i in reg[row.type].inputs}
            for k, v in row.inputs.items():         # v: "." or a parameter of this job (an input, or one its run
                assert k in theirs, (t, row.type, k)    # writes: RebalanceViews' select)
                assert v == "." or (isinstance(v, str) and v.isidentifier()), (t, row.type, v)


def test_live_and_ui_rules_are_complete(reg, book):
    from celeris import livebranch, livesta, uimeta
    from celeris.livesession import state
    stages = set(state.ALL_STAGES) | set(livesta.STAGES)
    for t, r in book.items():
        assert set(r.live.stages) <= stages, t
        assert r.live.mode in ("stream", "round"), t
        assert r.live.rounds in ("", "rounds3d", "after_map", "at_end", "once_after"), t
        assert r.live.trigger.get("mode") in livebranch.MODE_NAMES, t
        assert r.ui.rail in uimeta.GROUP_NAMES, (t, r.ui.rail)
        assert set(r.tags) <= set(jr.TAGS), t
        assert set(r.in_sockets) == {i.name for i in reg[t].inputs}, t
        for ks in r.in_sockets.values():
            assert set(ks) <= set(jobgraph.KINDS), t


def test_the_job_type_json_serves_the_rules(reg, book):
    from celeris.jobspec import describe
    from celeris.uimeta import annotate
    out = annotate([describe(sp) for sp in reg.values()])
    assert {d["type"] for d in out} == set(reg)
    for d in out:
        rules = d["rules"]
        assert set(rules) == {"offers", "carries", "run", "then", "ui", "live", "sockets", "tags"}, d["type"]
        assert rules == json.loads(json.dumps(rules)), d["type"]        # plain data
        assert [o["what"] for o in rules["offers"]] == [o.what for o in book[d["type"]].outs]
        assert rules["sockets"]["out"] == jr.out_sockets(d["type"])
    assert jr.served("NoSuchType") == {}


def test_known_disagreements_are_named_once():
    ids = [d["id"] for d in jr.KNOWN_DISAGREEMENTS]
    assert len(ids) == len(set(ids))
    for d in jr.KNOWN_DISAGREEMENTS:
        assert d["id"][0] == "B" and d["id"][1:].isdigit() and d["what"], d
