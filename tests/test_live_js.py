# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Live page's Start / Pause / Stop all (web/live.js liveSetAll) run in node: every stage and the Live nodes are
asked whatever the ones before answered, and the refused ones are named."""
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


def test_stop_all_asks_every_stage_and_names_the_refused():
    script = STUBS + (WEB / "live.js").read_text(encoding="utf-8") + """
    (async () => {
      const sent = [];
      const call = async (url, body) => {
        if (!body) return {stages: [{stage: 'motion', name: 'Motion & CTF', state: 'running'}, {stage: 'pick', name: 'Pick', state: 'running'},
                                    {stage: 'extract', name: 'Extract', state: 'stopped'}, {stage: 'class2d', name: '2D classes', state: 'running'},
                                    {stage: 'refine', name: 'Refine', state: 'stopped', stop_failed: true}]};
        sent.push(body.stage || body.action);
        if (body.stage === 'motion') throw new Error('the lane runs other code');
        return {};
      };
      const bad = await liveSetAll('stopped', call);
      console.log(JSON.stringify({sent, bad}));
    })();
    """
    r = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    # (not ended by the first refusal; a stage whose stop failed is asked again though it reads stopped; nodes too)
    assert out["sent"] == ["motion", "pick", "class2d", "refine", "all"]
    assert out["bad"] == ["Motion & CTF: the lane runs other code"]


def test_a_given_up_stage_and_a_refused_stop_take_the_press_their_cards_ask_for():
    """A running stage that gave up its job says "fix it, then ▶" and a stopped one whose stop was refused "■ again":
    those buttons were disabled (the state already read running / stopped), and Start all / Stop all were greyed out
    when every stage read so - also with Live nodes still in another state."""
    script = STUBS + (WEB / "live.js").read_text(encoding="utf-8") + """
    (async () => {
      const gave = {stage: 'pick', name: 'Pick', state: 'running', retry: true, stall: 'failed: fix it, then ▶'};
      const run = {stage: 'motion', name: 'Motion & CTF', state: 'running'};
      const refused = {stage: 'refine', name: 'Refine', state: 'stopped', stop_failed: true};
      const off = {stage: 'extract', name: 'Extract', state: 'stopped'};
      const sent = [];
      const call = async (url, body) => { if (!body) return {stages: [run, gave]}; sent.push(body.stage || body.action); return {}; };
      await liveSetAll('running', call);
      console.log(JSON.stringify({
        start: [liveCanStart(gave), liveCanStart(run), liveCanStart(off)],
        stop: [liveCanStop(refused), liveCanStop(off), liveCanStop(run)],
        all: [liveAllIn({stages: [run, gave]}, 'running'), liveAllIn({stages: [run]}, 'running'),
              liveAllIn({stages: [off, refused]}, 'stopped'), liveAllIn({stages: [off]}, 'stopped'),
              liveAllIn({stages: [off], nodes: [{state: 'running'}]}, 'stopped'),
              liveAllIn({stages: [off], nodes: [{state: 'stopped'}]}, 'stopped')],
        sent}));
    })();
    """
    r = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["start"] == [True, False, True] and out["stop"] == [True, False, True]
    assert out["all"] == [False, True, False, True, False, True]
    assert out["sent"] == ["pick", "all"]          # (Start all: the given-up stage is asked, the running one is not)


def test_status_marks_a_given_up_stage_for_retry(tmp_path):
    from celeris import livesession as L
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    L.set_stage(p, "class2d", state="running")
    with L.state._locked(p):
        d = L.load(p)
        d["stages"]["class2d"]["gave_up"] = "005 failed 4 times in a row, not started again (fix it, then ▶ to retry)"
        L.save(p, d)
    row = next(r for r in L.status(p)["stages"] if r["stage"] == "class2d")
    assert row["retry"] is True and row["state"] == "running" and "▶" in row["stall"]
    L.set_stage(p, "class2d", state="running")      # (the press the card asks for)
    row = next(r for r in L.status(p)["stages"] if r["stage"] == "class2d")
    assert not row.get("retry") and not row.get("stall")


CARD_STUBS = "const jobs = [], types = {}, laneOptions = () => '', tidyKey = String;\n"


def _card(stage: dict) -> str:
    script = STUBS + CARD_STUBS + (WEB / "live.js").read_text(encoding="utf-8") + \
        f"\nconsole.log(JSON.stringify(card({json.dumps(stage)})));\n"
    r = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_a_refused_stop_is_said_once_on_its_card():
    """A stage whose stop was refused showed its sentence twice: as the stall (⚠) and again as the why line."""
    why = "002_motionctf could not be stopped: the lane does not answer - it still runs; ■ again, or stop it on its page"
    html = _card(dict(stage="motion", name="Motion & CTF", types=["MotionCtf"], state="stopped", stop_failed=True,
                      job="002_motionctf", job_status="running", options={}, help={}, why=why, stall=why))
    assert html.count(why) == 1, html
    other = _card(dict(stage="motion", name="Motion & CTF", types=["MotionCtf"], state="running", job="002_motionctf",
                       job_status="running", options={}, help={}, why="takes new movies", stall="slow"))
    assert "takes new movies" in other and "slow" in other


def test_the_tomogram_refinements_growth_is_labelled_as_a_share():
    """STA tomo_refine's option grow is a share (0.5: x 1.5) but its card said "Again when ×" beside 0.5."""
    html = _card(dict(stage="tomo_refine", name="Refine", types=["TomoRefine3D"], state="running", job=None,
                      options=dict(min_particles=1000, grow=0.5), help=dict(min_particles="", grow="")))
    assert "Again when ×" not in html and "grown by (share)" in html, html
    spa = _card(dict(stage="class2d", name="2D classes", types=["Class2D"], state="running", job=None,
                     options=dict(grow=1.5), help=dict(grow="")))
    assert "Again when ×" in spa


def test_a_failing_tick_is_said_with_its_error_not_a_guess():
    """status tick_error (every tick of the session fails): the header says the error, not "dashboard restarted?"."""
    script = STUBS + (WEB / "live.js").read_text(encoding="utf-8") + """
    const base = {running: true, ticked_s: 400, movies: {total: 3}};
    console.log(JSON.stringify([liveStats(base), liveStats(Object.assign({}, base, {tick_error: {text: 'OSError: [Errno 122] Disk quota exceeded', since_s: 300}})),
                                liveStatsSta(Object.assign({}, base, {series: {}, tick_error: {text: 'PermissionError: x', since_s: 5}}))]));
    """
    r = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert r.returncode == 0, r.stderr
    plain, failing, sta = json.loads(r.stdout)
    assert "dashboard restarted?" in plain
    assert "Disk quota exceeded" in failing and "5 min" in failing and "dashboard restarted?" not in failing
    assert "PermissionError: x" in sta
