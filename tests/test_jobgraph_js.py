# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The node graph's tidy views (web/jobgraph.js) run in node: chains fold into one card, "Used for the result" keeps the
final job's path and counts the rest where it branched off, and top to bottom puts each job under the one it was made
from."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "celeris" / "web"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")

STUBS = """
const store = {};
const localStorage = {getItem: k => k in store ? store[k] : null, setItem: (k, v) => { store[k] = String(v); }, removeItem: k => { delete store[k]; }};
const document = {addEventListener() {}, getElementById: () => null}, window = {addEventListener() {}};
const $ = () => null, esc = String, PROJECT = 'p';
"""


def _run(body):
    script = STUBS + (WEB / "jobgraph.js").read_text(encoding="utf-8") + "\n" + "console.log(JSON.stringify((() => {" + body + "})()));"
    r = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


HELPERS = """
const node = (id, type, extra) => Object.assign({id, type, name: String(id).padStart(3, '0') + '_' + type, title: type, status: 'finished',
  inputs: [{name: 'model', kinds: ['models']}, {name: 'map', kinds: ['maps']}], outputs: ['models'], settings: []}, extra || {});
const wire = (s, t, socket) => ({id: s + '>' + t + ':' + (socket || 'model'), source: s, target: t, socket: socket || 'model', kind: 'models'});
"""


def test_a_chain_of_three_or_more_folds_into_one_card_and_two_do_not():
    out = _run(HELPERS + """
    // (RefineModel as registered: the map its first input, every link on the same map - a chain, not 4 attempts)
    const rm = id => node(id, 'RefineModel', {inputs: [{name: 'map', kinds: ['maps']}, {name: 'model', kinds: ['models']}]});
    const ns = [node(1, 'ImportMap', {inputs: [], outputs: ['maps']}), rm(2), rm(3), rm(4), rm(5), node(6, 'ModelValidate'),
                node(7, 'Sharpen'), node(8, 'Sharpen')];
    const es = [wire(1, 2, 'map'), wire(1, 3, 'map'), wire(1, 4, 'map'), wire(1, 5, 'map'), wire(2, 3), wire(3, 4), wire(4, 5),
                wire(5, 6), wire(1, 7, 'map'), wire(7, 8, 'map')];
    jgJobs = {};
    const a = jgStack(ns.map(n => ({...n})), es);
    const card = a.nodes.find(n => n.stack);
    jgJobs = {'003_RefineModel': {final: true}};       // a final link is the one the card shows
    const b = jgStack(ns.map(n => ({...n})), es);
    return {ids: a.nodes.map(n => n.id), card: card && card.id, n: card && card.group.n, chain: card && card.group.chain,
            into6: a.edges.filter(e => e.target === 6).map(e => e.source), shownFinal: b.nodes.find(n => n.stack).id};
    """)
    assert out["card"] == 5 and out["n"] == 4 and out["chain"]
    assert out["ids"] == [1, 5, 6, 7, 8]                 # (the two Sharpen jobs stay two cards)
    assert out["into6"] == [5] and out["shownFinal"] == 3


def test_attempts_on_one_input_still_fold_as_attempts():
    out = _run(HELPERS + """
    const ns = [node(1, 'ImportMap', {inputs: [], outputs: ['maps']}), node(2, 'RefineModel'), node(3, 'RefineModel'), node(4, 'RefineModel')];
    const es = [wire(1, 2, 'map'), wire(1, 3, 'map'), wire(1, 4, 'map')];
    jgJobs = {};
    const card = jgStack(ns, es).nodes.find(n => n.stack);
    return [card.group.n, !!card.group.chain];
    """)
    assert out == [3, False]


def test_a_branching_line_is_not_a_chain():
    out = _run(HELPERS + """
    const ns = [node(1, 'RefineModel'), node(2, 'RefineModel'), node(3, 'RefineModel'), node(4, 'RefineModel')];
    const es = [wire(1, 2), wire(2, 3), wire(2, 4)];
    jgJobs = {};
    return jgStack(ns, es).nodes.map(n => [n.id, n.group ? [n.group.n, !!n.group.chain] : null]);
    """)
    # job 2 has two of its type made from it: no chain past it; 3 and 4 are attempts on job 2
    assert out == [[1, None], [2, None], [4, [2, False]]]


def test_a_running_job_made_from_a_link_ends_the_chain_there():
    out = _run(HELPERS + """
    const ns = [node(1, 'RefineModel'), node(2, 'RefineModel'), node(3, 'RefineModel'), node(4, 'RefineModel', {status: 'running'})];
    jgJobs = {};
    return jgStack(ns, [wire(1, 2), wire(2, 3), wire(2, 4)]).nodes.map(n => n.id);
    """)
    assert out == [1, 2, 3, 4]


def test_folding_never_makes_a_loop_through_another_card():
    # (review case: chains 2-6-7 and 3-8-9 of two types, 2 -> 4 -> 5 -> 9 and 3 -> 7: folding both would draw 7 -> 4 -> 5 -> 9 -> 7)
    out = _run(HELPERS + """
    const A = id => node(id, 'RefineModel'), B = id => node(id, 'Sharpen'), X = id => node(id, 'ModelValidate');
    const ns = [X(1), A(2), B(3), X(4), X(5), A(6), A(7), B(8), B(9)];
    const es = [wire(2, 6), wire(6, 7), wire(3, 8), wire(8, 9), wire(1, 5, 'map'), wire(2, 4, 'map'), wire(4, 5), wire(5, 9, 'map'), wire(3, 7, 'map')];
    jgJobs = {};
    const r = jgStack(ns, es), nx = {};
    r.edges.forEach(e => { (nx[e.source] = nx[e.source] || []).push(e.target); });
    const state = {}; let loop = false;
    const visit = x => { state[x] = 1; for (const y of nx[x] || []) { if (state[y] === 1) loop = true; else if (!state[y]) visit(y); } state[x] = 2; };
    Object.keys(nx).forEach(x => { if (!state[x]) visit(+x); });
    return {loop, cards: r.nodes.filter(n => n.stack).length};
    """)
    assert not out["loop"] and out["cards"] >= 1


def test_used_for_the_result_counts_on_the_newest_kept_job_and_shows_what_a_revealed_job_needs():
    out = _run(HELPERS + """
    // final path 1 -> 2 -> 3; branch 2 -> 4 -> 5 with 1 -> 5; 6 -> 7 unrelated; 8 feeds 4
    const ns = [1, 2, 3, 4, 5, 6, 7, 8].map(i => node(i, 'Refine3D'));
    const es = [wire(1, 2), wire(2, 3), wire(2, 4), wire(4, 5), wire(1, 5, 'map'), wire(6, 7), wire(8, 4, 'map')];
    jgJobs = {'003_Refine3D': {final: true}};
    const c = jgResultCut(ns, es);
    jgMoreOpen = new Set(['2']);
    const d = jgResultCut(ns, es);
    jgMoreOpen = new Set();
    return {more: c.more, open: [...d.keep].sort(), revealed: [...d.revealed].sort()};
    """)
    assert out["more"] == {"2": 2, "*": 3}             # 4 and 5 on job 2 (not 5 on job 1); 6, 7, 8 made from no kept job
    assert out["open"] == ["1", "2", "3", "4", "5", "8"] and out["revealed"] == ["4", "5", "8"]


def test_a_revealed_branch_is_not_folded_back_into_the_kept_chain():
    out = _run(HELPERS + """
    const ns = [1, 2, 3, 4, 5].map(i => node(i, 'RefineModel'));
    const es = [wire(1, 2), wire(2, 3), wire(3, 4), wire(4, 5)];
    jgJobs = {'003_RefineModel': {final: true}};
    jgMoreOpen = new Set(['3']);
    const c = jgResultCut(ns, es);
    const shown = ns.filter(n => c.keep.has(String(n.id))).map(n => ({...n, revealed: c.revealed.has(String(n.id))}));
    const r = jgStack(shown, es.filter(e => c.keep.has(String(e.source)) && c.keep.has(String(e.target))));
    jgMoreOpen = new Set();
    return r.nodes.map(n => [n.id, n.stack ? n.stack.length : 0]);
    """)
    assert out == [[3, 3], [4, 0], [5, 0]]


def test_used_for_the_result_keeps_the_path_and_counts_the_rest_where_it_branched():
    out = _run(HELPERS + """
    const ns = [1, 2, 3, 4, 5, 6, 7].map(i => node(i, 'Refine3D'));
    const es = [wire(1, 2), wire(2, 3), wire(3, 4), wire(2, 5), wire(5, 6), wire(1, 7)];
    jgJobs = {'004_Refine3D': {final: true}};
    const c = jgResultCut(ns, es);
    jgMoreOpen = new Set(['2']);
    const d = jgResultCut(ns, es);
    jgJobs = {};
    return {keep: [...c.keep].sort(), more: c.more, open: [...d.keep].sort(), moreOpen: d.moreOpen, none: jgResultCut(ns, es)};
    """)
    assert out["keep"] == ["1", "2", "3", "4"]          # (7 made from 1 only; 5 from 2 only)
    assert out["more"] == {"1": 1, "2": 2}               # 7 off job 1; 5 and 6 (made from 5) off job 2
    assert out["open"] == ["1", "2", "3", "4", "5", "6"] and out["moreOpen"] == {"2": 2}
    assert out["none"] is None                           # (no final job: the view has nothing to keep)


def test_top_to_bottom_puts_each_job_under_the_one_it_was_made_from():
    out = _run(HELPERS + """
    jgTB(true);
    const ns = [1, 2, 3, 4, 5].map(i => node(i, 'Refine3D'));
    const es = [wire(1, 2), wire(2, 3), wire(3, 4), wire(2, 5)];
    ns.forEach(n => jgSize(n, {ins: new Set(['model']), outs: new Set(['models'])}));
    jgLayout(ns, es, 800, null);
    const tb = ns.map(n => [n.id, n.x, n.y]);
    jgTB(false);
    return {tb, key: jgPosKey()};
    """)
    pos = {i: (x, y) for i, x, y in out["tb"]}
    assert pos[1][0] == pos[2][0] == pos[3][0] == pos[4][0]      # one line: one column
    assert pos[1][1] < pos[2][1] < pos[3][1] < pos[4][1]          # every wire points down
    assert pos[5][1] == pos[3][1] and pos[5][0] > pos[3][0]       # a branch sits beside, in the same row
    assert "tb." not in out["key"]                                # (positions moved by hand are kept per layout)


def test_a_revealed_prerequisite_is_no_longer_counted_and_an_old_final_round_counts():
    out = _run(HELPERS + """
    // 1 -> 2 -> 3 (final), 2 -> 4, 5 -> 4: showing job 2's count shows 4 and what it needs (5): no "others" left
    const ns = [1, 2, 3, 4, 5].map(i => node(i, 'Refine3D'));
    const es = [wire(1, 2), wire(2, 3), wire(2, 4), wire(5, 4, 'map')];
    jgJobs = {'003_Refine3D': {final: true}};
    jgMoreOpen = new Set(['2']);
    const c = jgResultCut(ns, es);
    jgMoreOpen = new Set();
    // a Live node whose round 12 (not among the rounds it lists) is final; job 20 made from it and from job 1
    jgJobs = {}; jgFinalIds = new Set([12]);
    const b = node('b1', 'DensityModify', {branch: true, rounds: [{id: 30, name: '030_densitymodify'}], round_ids: [30, 12]});
    const d = jgResultCut([node(1, 'Refine3D'), b, node(20, 'Sharpen')], [wire(1, 'b1'), wire(1, 20), wire('b1', 20, 'map')]);
    jgFinalIds = new Set();
    return {more: c.more, moreOpen: c.moreOpen, keep: d && [...d.keep].sort(), dmore: d && d.more};
    """)
    assert out["more"] == {} and out["moreOpen"] == {"2": 1}      # (5 shown as what 4 needs, counted nowhere)
    assert out["keep"] == ["1", "b1"] and out["dmore"] == {"b1": 1}     # (job 20 on the Live node: its newest round 30 > 1)
