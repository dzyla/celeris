# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Run the growth handlers with a synthetic editor and recorded requests."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")
WEB = Path(__file__).resolve().parents[1] / "celeris" / "web"


def _run_growth(body, *, timed_out=False, recycled=False, accept=False, navigate=False):
    source = (WEB / "modeledit.js").read_text(encoding="utf-8")
    handlers = source[source.index("  let growStop"):source.index("  // Ligand: op place_ligand")]
    harness = """
    const inputs = {}, calls = [], checks = [], hist = [];
    let running, refreshes = 0, message, appliedTrace, appliedState;
    const Q = id => inputs[id] ||= {value: '', querySelectorAll: () => [],
      querySelector: () => Q('#build-all'), insertAdjacentHTML() {}};
    const c = {retrace: () => {}}, ov = {centreVox: () => [0, 0, 0]};
    const host = {}, document = {contains: () => connected};
    let connected = true, alive = true, suspended = false, attachment = 'tab';
    let trace = {residues: {key: ['A:12B:ALA']}, model_revision: 'start'};
    const info = {model_revision: 'start'};
    const run = (_, f) => (running = f()), one = () => 0;
    const closeOpen = async () => {
      if (accept) {
        info.model_revision = 'accepted';
        trace.residues.key.unshift('B:1:ALA');
      }
    };
    const seqOf = () => 'AAAAAA', esc = s => s, num = n => n;
    const state = s => { appliedState = s; Object.assign(info, s); };
    const drawHist = () => {}, stats = () => {}, versions = () => {};
    const setGhost = () => {}, msg = s => { message = s; };
    const traceOf = out => { appliedTrace = out.trace; if (out.trace) trace = out.trace; };
    const afterEdit = out => checks.push(out.checking);
    const loadProblems = async () => { refreshes++; };
    const call = async (op, data) => {
      calls.push({op, data});
      if (op === 'trace') {
        if (recycled) return {state: {model_revision: 'replacement'},
          trace: {residues: {key: ['B:1:ALA', 'A:12B:ALA']}}};
        return {state: {model_revision: info.model_revision}};
      }
      if (op === 'missing_parts') return {parts: [{kind: 'c_end', chain: 'A', key: 'A:c_end', types: 'A'}], chains: []};
      if (op === 'build_missing') return {checking: 9, done: [{part: {key: 'A:c_end', m: 1}, built: 1}], left: [],
        timed_out, trace: {serial: 2}, state: {edits: 1}};
      if (calls.filter(x => x.op === 'grow_step').length === 1) {
        if (navigate) connected = false;
        return {built: 1, end: 1, side: 1, end_key: 'A:13',
          end_identity: 'A:13:ALA', model_revision: 'next', checking: 7};
      }
      return {built: 0, stopped: 'the map ends'};
    };
    """
    flags = dict(timed_out=timed_out, recycled=recycled, accept=accept, navigate=navigate)
    js = f"const {{{', '.join(flags)}}} = {json.dumps(flags)};\n" + harness + handlers + f"""
    (async () => {{ {body}; await running;
      console.log(JSON.stringify({{calls, checks, refreshes, message, appliedTrace, appliedState, hist}})); }})()
    """
    result = subprocess.run([NODE, "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=10)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_continue_names_the_selected_residue_on_the_first_request():
    out = _run_growth("await Q('#mzgr-go').onclick()")
    first, second = [request["data"] for request in out["calls"] if request["op"] == "grow_step"]
    assert first["residue_key"] == "A:12B:ALA" and first["model_revision"] == "start"
    assert second["residue_key"] == "A:13:ALA" and second["model_revision"] == "next"


def test_continue_refreshes_revision_and_residue_after_worker_recycle():
    out = _run_growth("await Q('#mzgr-go').onclick()", recycled=True)
    first = next(request["data"] for request in out["calls"] if request["op"] == "grow_step")
    assert (first["residue"], first["residue_key"], first["model_revision"]) == (1, "A:12B:ALA", "replacement")


def test_continue_uses_the_residue_and_revision_after_accepting():
    out = _run_growth("await Q('#mzgr-go').onclick()", accept=True)
    first = next(request["data"] for request in out["calls"] if request["op"] == "grow_step")
    assert (first["residue"], first["residue_key"], first["model_revision"]) == (1, "A:12B:ALA", "accepted")


def test_build_here_stops_after_the_in_flight_step_on_navigation():
    out = _run_growth("await Q('#mzgr-here').onclick()", navigate=True)
    assert [request["op"] for request in out["calls"]] == ["grow_step"]


def test_pagehide_detaches_the_browser_attachment():
    source = (WEB / "modeledit.js").read_text(encoding="utf-8")
    lifecycle = source[source.index("  const job = j.name;"):source.index("  const autosaved =")]
    js = """
    const handlers = {}, requests = [], j = {name: '002_model'};
    let opening = null;
    const window = {addEventListener: (name, fn) => { handlers[name] = fn; }};
    const withProject = path => path + '?project=demo';
    const fetch = (url, opts) => { requests.push({url, ...opts}); return Promise.resolve(); };
    """ + lifecycle + """
    attachment = 'tab-1';
    handlers.pagehide();
    handlers.pagehide();
    console.log(JSON.stringify(requests));
    """
    result = subprocess.run([NODE, "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=10)
    assert result.returncode == 0, result.stderr
    (request,) = json.loads(result.stdout)
    assert request["url"] == "/api/project/modelzone/close?project=demo"
    assert request["method"] == "POST" and request["keepalive"]
    assert json.loads(request["body"]) == {"job": "002_model", "attachment": "tab-1"}


def test_growth_follows_recheck_after_a_zero_build_stop():
    out = _run_growth("await Q('#mzgr-go').onclick()")
    assert out["checks"] == [7] and out["refreshes"] == 1


def test_build_missing_refreshes_problems():
    out = _run_growth("await Q('#mzgr-miss').onclick(); await Q('#build-all').onclick()")
    assert out["checks"] == [9] and out["refreshes"] == 1


def test_build_all_shows_kept_edits_and_retry_after_deadline():
    out = _run_growth("await Q('#mzgr-miss').onclick(); await Q('#build-all').onclick()", timed_out=True)
    assert out["appliedTrace"] == {"serial": 2} and out["appliedState"] == {"edits": 1}
    assert out["hist"] == [{"what": "build missing A:c_end: 1 of 1", "res": []}]
    assert "build the remaining parts" in out["message"].lower()
