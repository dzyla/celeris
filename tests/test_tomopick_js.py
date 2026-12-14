# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The hand-picking tools of the Tomogram view (web/tomopick.js): the tool state machine (CelerisTomoPick.reduce, run
with node) and the requests it builds for the TomoHandPick routes (tomohandpick_api.py); the page's hooks (the scripts
loaded, a waiting TomoHandPick opening the Tomogram view of its tomograms input)."""
import json
import os
import re
import shutil
import subprocess

import pytest

from celeris import tomohandpick as th
from celeris import tomoview as tv

from test_tomohandpick import project, rim_points      # noqa: F401  (the module's simulated tomogram project)

WEB = os.path.join(os.path.dirname(tv.__file__), "web")
JS = os.path.join(WEB, "tomopick.js")
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="needs node")
JOB, TS = "005_tomohandpick_hand", "TS_01"
MODEL = "/api/project/tomo/handpick/model"


def play(events, start=None):
    """The events applied in turn from CelerisTomoPick.init(start): [{state, request, handled}, ...] (one per event)."""
    src = ("const T = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "let s = T.init(D.start); const out = [];"
           "for (const e of D.events) { const r = T.reduce(s, e); s = r.state; out.push(r); }"
           "process.stdout.write(JSON.stringify(out));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(dict(start=start or dict(job=JOB, ts=TS, status="waiting"),
                                                                     events=events)),
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def key(k, **o):
    return dict(type="key", key=k, **o)


def click(A, axis="z", half=5.0, **o):
    """A click at A (Å) in the view across `axis` (the slice at A[axis], half the slab `half` Å)."""
    return dict(type="click", A=A, view=dict(axis=axis, at=A["xyz".index(axis)], half=half), **o)


def requests(out):
    return [r["request"] for r in out if r.get("request")]


@needs_node
def test_reduce_sphere_tool():
    rim = rim_points([10, -20, 30], 120, 4)
    out = play([key("s")] + [click(p, axis="zyx"[i % 3]) for i, p in enumerate(rim[:3])] + [key("Enter")]
               + [click(rim[3]), key("Enter")])
    assert out[0]["state"]["tool"] == "sphere" and out[0]["handled"]
    assert all(r["handled"] for r in out[1:4])                  # (clicks taken: the view's crosshair stays)
    assert out[4]["request"] is None and "at least 4" in out[4]["state"]["error"]     # 3 clicks: refused, kept
    assert len(out[4]["state"]["clicks"]) == 3
    req = requests(out)
    assert len(req) == 1 and req[0]["url"] == MODEL
    m = req[0]["body"]["model"]
    assert req[0]["body"]["job"] == JOB and m["kind"] == "sphere" and m["ts"] == TS and "id" not in m
    assert m["clicks"] == rim                                    # the 4 points in Å as clicked
    s = out[-1]["state"]
    assert s["busy"] and s["error"] is None
    # the server's answer: the model kept, the drawing cleared; an edit of it carries its id and settings
    saved = dict(m, id=4, params=dict(centre=[10, -20, 30], radius=120.0), spacing_a=45.0, inplane="fixed")
    out2 = play([key("s")] + [click(p) for p in rim] + [key("Enter"), dict(type="saved", model=saved),
                                                       key("Escape"), dict(type="select", id=4), key("s"),
                                                       click([10, -20, 160]), key("Enter")])
    s = out2[len(rim) + 2]["state"]
    assert s["clicks"] == [] and not s["busy"] and [x["id"] for x in s["models"]] == [4] and s["sel"] == 4
    r = requests(out2)[-1]["body"]["model"]
    assert r["id"] == 4 and len(r["clicks"]) == 5 and r["spacing_a"] == 45.0 and r["inplane"] == "fixed"
    assert "samples" not in r and "params" not in r


@needs_node
def test_reduce_surface_tool():
    c0 = [[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0]]
    c1 = [[0, 0, 40], [110, 0, 40], [110, 110, 40], [0, 110, 40]]
    ev = [key("m")] + [click(p) for p in c0] + [key("c")] + [click(p) for p in c1] \
        + [click([50, 50, 300], alt=True), key("Enter")]
    out = play(ev)
    assert out[0]["state"]["tool"] == "surface"
    assert out[5]["state"]["contours"][0]["closed"] and out[5]["state"]["cur"] is None
    assert out[-2]["state"]["side"] == [50, 50, 300] and out[-2]["request"] is None      # Alt-click: the side
    req = requests(out)
    assert len(req) == 1 and req[0]["url"] == MODEL
    m = req[0]["body"]["model"]
    assert m["kind"] == "surface" and m["side"] == [50, 50, 300] and m["ts"] == TS
    assert m["contours"] == [dict(axis="z", at=0, closed=True, pts=c0), dict(axis="z", at=40, closed=True, pts=c1)]
    # an open first contour: the next slice ends it open, and so is the last one
    out = play([key("m")] + [click(p) for p in c0[:3]] + [click(p) for p in c1[:3]] + [click([0, 0, 90], alt=True),
                                                                                       key("Enter")])
    m = requests(out)[0]["body"]["model"]
    assert [c["closed"] for c in m["contours"]] == [False, False] and [c["at"] for c in m["contours"]] == [0, 40]
    # no side: refused before the server
    out = play([key("m")] + [click(p) for p in c0] + [key("c")] + [click(p) for p in c1] + [key("Enter")])
    assert not requests(out) and "side" in out[-1]["state"]["error"]


@needs_node
def test_reduce_refuses_mixed_slices():
    c0 = [[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0]]
    out = play([key("m")] + [click(p) for p in c0] + [key("c"), click([0, 200, 0], axis="y"),
                                                     click([0, 0, 50], alt=True), key("Enter")])
    bad = out[6]
    assert bad["request"] is None and bad["handled"] and "orientation" in bad["state"]["error"]
    assert len(bad["state"]["contours"]) == 1 and bad["state"]["cur"] is None
    assert not requests(out) and "2 slices" in out[-1]["state"]["error"]


@needs_node
def test_reduce_points_select_and_delete():
    out = play([key("p"), click([0, 0, 0]), dict(type="saved", model=dict(id=2, kind="point", ts=TS, clicks=[[0, 0, 0]],
                                                                          dir=[None])),
                click([50, 0, 0]), click([5, 5, 5], shift=True)])
    r = requests(out)
    assert r[0]["body"]["model"] == dict(kind="point", ts=TS, clicks=[[0, 0, 0]], dir=[None]) and r[0]["tmp"] == -1
    assert r[1]["body"]["model"]["id"] == 2 and r[1]["body"]["model"]["clicks"] == [[0, 0, 0], [50, 0, 0]]
    # a point does not wait for the save before it: drawn at once, its save queued (the third: the second's direction)
    assert len(r) == 3 and r[2]["body"]["model"]["dir"] == [None, [5, 5, 5]] and out[-1]["state"]["error"] is None
    assert out[-1]["state"]["pend"] == 2 and out[-1]["state"]["models"][0]["clicks"] == [[0, 0, 0], [50, 0, 0]]
    # quick clicks before the first save answers: a temporary model, its answer renames it and keeps the newer clicks
    saved = dict(type="saved", tmp=-1, point=True, model=dict(id=7, kind="point", ts=TS, clicks=[[0, 0, 0]], dir=[None]))
    out = play([key("p"), click([0, 0, 0]), click([10, 0, 0]), click([20, 0, 0]), saved, dict(saved, model=dict(
        saved["model"], clicks=[[0, 0, 0]] * 3, dir=[None] * 3)), dict(type="superseded"), click([30, 0, 0]),
        dict(type="delete", id=7)])
    r = requests(out)
    assert [x.get("tmp") for x in r[:3]] == [-1, -1, -1] and all("id" not in x["body"]["model"] for x in r[:3])
    assert [len(x["body"]["model"]["clicks"]) for x in r[:3]] == [1, 2, 3]
    s = out[4]["state"]
    assert s["pend"] == 2 and [m["id"] for m in s["models"]] == [7] and len(s["models"][0]["clicks"]) == 3
    assert s["pointId"] == 7
    assert out[6]["state"]["pend"] == 0 and r[3]["body"]["model"]["id"] == 7          # (the server's id now)
    assert len(r) == 4 and "saving" in out[-1]["state"]["error"]                       # (other edits wait for the points)
    pt = dict(id=2, kind="point", ts=TS, clicks=[[0, 0, 0], [50, 0, 0]], dir=[None, None])
    start = dict(job=JOB, ts=TS, status="waiting", models=[pt])
    out = play([key("p"), click([50, 0, 0], shift=True, hit=dict(model=2, point=1)), click([5, 5, 5], shift=True)],
               start)
    assert out[1]["request"] is None and out[1]["state"]["armed"] == dict(model=2, point=1)
    m = requests(out)[0]["body"]["model"]
    assert m["id"] == 2 and m["dir"] == [None, [5, 5, 5]]                  # the dipole of the chosen point
    out = play([key("p"), click([50, 0, 0], hit=dict(model=2, point=1))], start)
    assert requests(out)[0]["body"]["model"]["clicks"] == [[0, 0, 0]]      # a click on a point removes it
    one = dict(pt, clicks=[[0, 0, 0]], dir=[None])
    out = play([key("p"), click([0, 0, 0], hit=dict(model=2, point=0))], dict(start, models=[one]))
    assert requests(out) == [dict(url=MODEL + "/delete", body=dict(job=JOB, id=2))]
    # Select: a click on a model selects it (taken), elsewhere it is the view's; Delete removes it
    out = play([key("Escape"), click([0, 0, 0], hit=dict(model=2)), click([300, 0, 0]), dict(type="select", id=2),
                key("Delete")], start)
    assert out[1]["handled"] and out[1]["state"]["sel"] == 2 and not out[2]["handled"] and out[2]["state"]["sel"] is None
    assert requests(out) == [dict(url=MODEL + "/delete", body=dict(job=JOB, id=2))]
    # the panel's settings of the selected model
    out = play([dict(type="set", id=2, values=dict(spacing_a=30, inplane="fixed", angle_deg=15))], start)
    m = requests(out)[0]["body"]["model"]
    assert m["id"] == 2 and m["spacing_a"] == 30 and m["inplane"] == "fixed" and m["angle_deg"] == 15
    # a finished job: tools refused, nothing sent, clicks left to the view
    out = play([key("s"), click([0, 0, 0])], dict(start, status="finished"))
    assert out[0]["state"]["tool"] == "select" and "open it again" in out[0]["state"]["error"]
    assert not out[1]["handled"] and not requests(out)


@needs_node
def test_create_shows_a_failed_state_request():
    """A waiting job whose /handpick/state request fails keeps a panel that says why and offers Retry (it vanished);
    another job type (or none given) makes no panel and no request."""
    src = ("const T = require(process.argv[1]); (async () => {"
           "const calls = []; const api = u => { calls.push(u); return Promise.reject(new Error('dashboard restarting')); };"
           "const o = {job: 'J', ts: 0, info: {series: 'TS_01'}, api, q: (p, x) => '/api/project/tomo/' + p, redraw: () => {}};"
           "const hp = await T.create(Object.assign({type: 'TomoHandPick'}, o));"
           "const other = await T.create(Object.assign({type: 'TomoPick'}, o)), none = await T.create(o);"
           "process.stdout.write(JSON.stringify({html: hp && hp.html, click: hp && hp.click('xy', [0, 0, 0], {}),"
           " key: hp && hp.key({key: 's'}), draw: hp && typeof hp.draw, bind: hp && typeof hp.bind, other, none, calls}));"
           "})();")
    r = subprocess.run([NODE, "-e", src, JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert "dashboard restarting" in out["html"] and 'id="hpretry"' in out["html"]
    assert out["click"] is False and out["key"] is False and out["draw"] == "function" and out["bind"] == "function"
    # (the series asked for beside the state: one round trip; only the hand-pick job asks at all)
    assert out["other"] is None and out["none"] is None
    assert sorted(out["calls"]) == ["/api/project/tomo/handpick/series", "/api/project/tomo/handpick/state"]


def test_page_loads_the_plugin():
    html = open(os.path.join(WEB, "project.html"), encoding="utf-8").read()
    i = [html.index(f'src="/web/{n}"') for n in ("tomoview.js", "tomogeom.js", "tomopick.js")]
    assert i[0] < i[2] and i[1] < i[2]
    src = open(os.path.join(WEB, "tomoview.js"), encoding="utf-8").read()
    for hook in ("CelerisTomoPick.create(", "hp.html", "hp.bind(host)", "hp.draw(", "hp.click(", "hp.key(e)"):
        assert hook in src, hook
    assert re.search(r"if \(hp && hp\.click\(", src)


def test_waiting_handpick_opens_its_tomograms(project):    # noqa: F811
    P, _, j2 = project
    hp = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
    assert P.job(hp.id).status == "waiting"
    ov = tv.overview(P, hp.id)
    assert ov["tilts_job"] == j2.name and ov["series"][0]["tomogram"]["job"] == j2.name and not ov["picks"]
    assert tv.tomo_info(P, hp.id, 0)["series"] == "TS_v"
    th.put_model(P, hp, dict(kind="sphere", ts="TS_v", clicks=rim_points([0, 0, 0], 100, 6)))
    th.confirm(P, hp)
    assert tv.overview(P, hp.id)["picks"]                              # finished: its picks table
    th.reopen(P, hp)
    assert not tv.overview(P, hp.id)["picks"]                          # waiting again: the models, not the old table


CAND = dict(source="012_tomopick_blob", kind="points", uid=["9007199254740993", "9223372036854775001", "17"],
            X=[[0, 0, 0], [200, 0, 0], [0, 200, 0]], score=[3.0, 2.0, 1.0], keep0=[True, True, False],
            state=[1, 1, 0], axis=[[0, 0, 1]] * 3, spheres=[], threshold=None, th=None, threshold_all=None,
            edits=dict(th=None, off=[], on=[], seen=False), missing=0, counts=dict(accepted=2, rejected=0, candidate=1))
EDIT = "/api/project/tomo/handpick/edit"
THRESH = "/api/project/tomo/handpick/threshold"


@needs_node
def test_reduce_review_candidates():
    """Candidates: a click on one toggles it (accepted <-> rejected) by its uid string, sent at once and drawn at once;
    the threshold of this tomogram or of all moves the undecided ones; an answer older than the last request is
    ignored; a finished job takes no decision."""
    out = play([dict(type="candidates", candidates=CAND, seq=0),
                click([200, 0, 0], hit=dict(cand=1)),                       # kept -> rejected
                click([0, 200, 0], hit=dict(cand=2)),                       # below the threshold -> accepted
                click([200, 0, 0], hit=dict(cand=1)),                       # rejected -> accepted
                dict(type="threshold", value=2.5),
                dict(type="threshold", value=1.5, all=True)])
    r = requests(out)
    assert r[0] == dict(url=EDIT, body=dict(job=JOB, ts=TS, edit=dict(off=["9223372036854775001"])), seq=1)
    assert r[1]["body"]["edit"] == dict(on=["17"]) and r[2]["body"]["edit"] == dict(on=["9223372036854775001"])
    assert [o["handled"] for o in out[1:4]] == [True] * 3
    c = out[1]["state"]["cand"]
    assert c["state"] == [1, -1, 0] and c["edits"]["off"] == ["9223372036854775001"] and c["counts"]["rejected"] == 1
    c = out[3]["state"]["cand"]
    assert c["state"] == [1, 1, 1] and c["edits"] == dict(th=None, off=[], on=["17", "9223372036854775001"], seen=False)
    assert r[3] == dict(url=THRESH, body=dict(job=JOB, ts=TS, threshold=2.5, clear=False), seq=4)
    assert out[4]["state"]["cand"]["state"] == [1, 1, 1]                   # (both below 2.5 are accepted by hand)
    assert r[4] == dict(url=THRESH, body=dict(job=JOB, threshold=1.5, clear=True), seq=5)
    # the threshold moves only the undecided: a fresh set, threshold 2.5 -> the third (1.0) stays out, the second (2.0)
    # goes out
    out = play([dict(type="candidates", candidates=CAND, seq=0), dict(type="threshold", value=2.5),
                dict(type="candidates", candidates=dict(CAND, state=[0, 0, 0]), seq=0),       # (an older answer)
                dict(type="candidates", candidates=dict(CAND, th=2.5, threshold=2.5, state=[1, 0, 0]), seq=1)])
    assert out[1]["state"]["cand"]["state"] == [1, 0, 0] and out[1]["state"]["cand"]["th"] == 2.5
    assert out[2]["state"]["cand"]["state"] == [1, 0, 0] and out[3]["state"]["cand"]["threshold"] == 2.5
    # the Point tool: a click on a candidate toggles it, on empty space adds a point
    out = play([dict(type="candidates", candidates=CAND, seq=0), key("p"), click([0, 0, 0], hit=dict(cand=0)),
                click([400, 400, 0])])
    r = requests(out)
    assert r[0]["url"] == EDIT and r[0]["body"]["edit"] == dict(off=["9007199254740993"])
    assert r[1]["url"] == MODEL and r[1]["body"]["model"]["clicks"] == [[400, 400, 0]]
    # finished: nothing decided, nothing sent
    out = play([dict(type="candidates", candidates=CAND, seq=0), click([0, 0, 0], hit=dict(cand=0)),
                dict(type="threshold", value=2.0)], dict(job=JOB, ts=TS, status="finished"))
    assert not requests(out) and not out[1]["handled"] and "open it again" in out[2]["state"]["error"]


@needs_node
def test_create_reviews_candidates():
    """The page part: a waiting job with candidates marks the tomogram seen once, draws the candidates on the slice
    (circles hit by a click) and a click on one sends its uid; a finished job sends nothing."""
    src = ("global.window = {CelerisTomoGeom: require(process.argv[2])}; const T = require(process.argv[1]);"
           "const D = JSON.parse(require('fs').readFileSync(0, 'utf8')); (async () => {"
           "const calls = []; const api = (u, b) => { calls.push([u, b || null]);"
           " if (/handpick\\/state/.test(u)) return Promise.resolve({status: D.status, settings: {diameter_a: 60}, series: [{name: 'TS_01', index: 0, seen: false}, {name: 'TS_02', index: 1, seen: false}]});"
           " if (/handpick\\/series/.test(u)) return Promise.resolve({models: [], candidates: D.cand});"
           " return Promise.resolve({candidates: D.cand}); };"
           "const g = new Proxy({}, {get: (t, k) => k in t ? t[k] : () => {}, set: (t, k, v) => { t[k] = v; return true; }});"
           "const o = {job: 'J', type: 'TomoHandPick', ts: 0, info: {series: 'TS_01'}, api, q: (p, x) => '/api/project/tomo/' + p, redraw: () => {}};"
           "const hp = await T.create(o);"
           "const els = {}; const el = q => els[q] || (els[q] = {value: '500', dataset: {}, textContent: ''});"
           "const body = {innerHTML: '', querySelector: el, querySelectorAll: () => []};"
           "hp.bind({querySelector: q => q === '#thpbody' ? body : null, closest: () => null}); const panel = body.innerHTML;"
           "hp.draw(g, 'xy', A => [A[0] / 10 + 100, A[1] / 10 + 100], {axis: 'z', at: 0, half: 5, pxA: 0.1});"
           "const took = hp.click('xy', [200, 0, 0], {}); await new Promise(r => setTimeout(r, 10));"
           "process.stdout.write(JSON.stringify({took, calls, panel, state: hp.state.cand && hp.state.cand.state}));"
           "})();")
    geom = os.path.join(WEB, "tomogeom.js")
    for status, n_edit in (("waiting", 2), ("finished", 0)):
        r = subprocess.run([NODE, "-e", src, JS, geom], input=json.dumps(dict(cand=CAND, status=status)),
                           capture_output=True, text=True, timeout=60, encoding="utf-8")
        assert r.returncode == 0, r.stderr
        out = json.loads(r.stdout)
        edits = [b for u, b in out["calls"] if u.endswith("/handpick/edit")]
        for text in ("Review", "2 accepted", "0 rejected", "1 candidates left out", 'id="hpth"', "Apply to all",
                     "Next unseen tomogram", "012_tomopick_blob"):
            assert text in out["panel"], text
        assert ("disabled" in out["panel"].split('id="hpthall"')[1][:20]) == (status == "finished")
        assert len(edits) == n_edit, out
        if n_edit:
            assert edits[0] == dict(job="J", ts="TS_01", edit=dict(seen=True))
            assert edits[1] == dict(job="J", ts="TS_01", edit=dict(off=["9223372036854775001"]))
            assert out["took"] is True
        else:
            assert out["took"] is False


def run_page(script, data):
    """script run after `hp = await T.create(o)` with a stub api (D.answers: per url part, how it answers) and a stub
    page; prints what it returns. calls: [url, body] as sent; log: 'send <what>' / 'done <what>' in time order."""
    src = ("global.window = {CelerisTomoGeom: require(process.argv[2])}; const T = require(process.argv[1]);"
           "const D = JSON.parse(require('fs').readFileSync(0, 'utf8')); (async () => {"
           "const calls = [], log = [], wait = ms => new Promise(r => setTimeout(r, ms));"
           "const what = b => JSON.stringify(b && (b.edit || b.model || b));"
           "const api = async (u, b) => { calls.push([u, b || null]);"
           " if (/handpick\\/state/.test(u)) return {status: 'waiting', settings: {diameter_a: 60}, series: [{name: 'TS_01', index: 0, seen: true}]};"
           " if (/handpick\\/series/.test(u)) return {models: D.models || [], candidates: D.cand};"
           " log.push('send ' + what(b)); const first = log.filter(x => x.startsWith('send')).length === 1;"
           " await wait(first ? 60 : 1); log.push('done ' + what(b));"
           " if (D.fail && u.endsWith(D.fail)) throw new Error('refused by the server');"
           " return /\\/model$/.test(u) ? Object.assign({}, b.model, {samples: {X: []}}) : {candidates: D.cand}; };"
           "const g = new Proxy({}, {get: (t, k) => k in t ? t[k] : () => {}, set: (t, k, v) => { t[k] = v; return true; }});"
           "const o = {job: 'J', type: 'TomoHandPick', ts: 0, info: {series: 'TS_01'}, api, q: (p, x) => '/api/project/tomo/' + p, redraw: () => {}};"
           "const hp = await T.create(o);"
           "const els = {}, rows = []; const el = q => els[q] || (els[q] = {value: '500', dataset: {}, textContent: ''});"
           "const body = {innerHTML: '', querySelector: el, querySelectorAll: q => { const r = q === '[data-hpm]' ?"
           " (D.models || []).map(m => ({dataset: {hpm: String(m.id)}})) : []; rows.unshift(...r); return r; }};"
           "hp.bind({querySelector: q => q === '#thpbody' ? body : null, closest: () => null});"
           "const ev = {currentTarget: {blur() {}}};"
           + script + "})();")
    r = subprocess.run([NODE, "-e", src, JS, os.path.join(WEB, "tomogeom.js")], input=json.dumps(data),
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_page_sends_decisions_in_order():
    """Two quick toggles of one candidate: the second POST leaves only after the first is answered, so the server sees
    them in the order clicked (rejected, then accepted) whatever order a thread pool would take them in."""
    out = run_page("hp.draw(g, 'xy', A => [A[0] / 10 + 100, A[1] / 10 + 100], {axis: 'z', at: 0, half: 5, pxA: 0.1});"
                   "hp.click('xy', [200, 0, 0], {}); hp.click('xy', [200, 0, 0], {});"
                   "await wait(20); const sentEarly = log.slice(); await wait(200);"
                   "process.stdout.write(JSON.stringify({sentEarly, log, state: hp.state.cand.state}));",
                   dict(cand=dict(CAND, edits=dict(CAND["edits"], seen=True))))
    off, on = '{"off":["9223372036854775001"]}', '{"on":["9223372036854775001"]}'
    assert out["sentEarly"] == ["send " + off]       # 20 ms on, the first still unanswered: the second not sent
    assert out["log"] == ["send " + off, "done " + off, "send " + on, "done " + on]


@needs_node
def test_page_sphere_left_by_threshold_offers_accept():
    """A sphere of a spheres job that the threshold leaves out (state 0, not rejected) offers Accept, which sends
    accepted true / rejected false; a kept one offers Reject."""
    sph = dict(id=3, kind="sphere", ts="TS_01", clicks=[], params=dict(centre=[0, 0, 0], radius=150.0), spacing_a=60.0,
               inplane="random", source=dict(job="012_tomopick_sph", sphere=0, score=1.0, keep0=False),
               rejected=False, accepted=False)
    cand = dict(CAND, kind="spheres", uid=[], X=[], score=[], keep0=[], state=[], axis=[],
                spheres=[dict(id=3, keep=False, state=0, score=1.0, sphere=0)],
                counts=dict(accepted=0, rejected=0, candidate=1))
    script = ("rows[0].onclick(); const panel = body.innerHTML; els['#hpkeep'].onclick(ev); await wait(200);"
              "process.stdout.write(JSON.stringify({panel, sent: calls.filter(c => /\\/model$/.test(c[0])).map(c => c[1].model)}));")
    out = run_page(script, dict(cand=cand, models=[sph]))
    btn = out["panel"].split('id="hpkeep"')[1].split("</button>")[0]
    assert btn.endswith(">Accept") and "keep its particles" in btn
    assert len(out["sent"]) == 1 and out["sent"][0]["accepted"] is True and out["sent"][0]["rejected"] is False
    kept = dict(cand, spheres=[dict(id=3, keep=True, state=1, score=1.0, sphere=0)])
    out = run_page(script, dict(cand=kept, models=[sph]))
    assert out["panel"].split('id="hpkeep"')[1].split("</button>")[0].endswith(">Reject")
    assert out["sent"][0]["rejected"] is True and out["sent"][0]["accepted"] is False


@needs_node
def test_page_confirm_waits_for_pending_saves():
    """Confirm goes after every change sent before it - a shape save still out when Confirm is pressed is
    answered first, so it is in the picks (the job's finished state would refuse it) - and the button is disabled while
    a shape is being saved; a change that failed stops the Confirm with a message."""
    sph = dict(id=3, kind="sphere", ts="TS_01", clicks=[], params=dict(centre=[0, 0, 0], radius=150.0), spacing_a=60.0,
               inplane="random", rejected=False, accepted=False)
    script = ("rows[0].onclick(); els['#hpkeep'].onclick(ev); const panel = body.innerHTML;"
              "els['#hpconfirm'].onclick(ev); await wait(20); const early = log.slice(); await wait(200);"
              "process.stdout.write(JSON.stringify({panel, early, log, msg: body.innerHTML,"
              " sent: calls.filter(c => !/handpick\\/(state|series)/.test(c[0])).map(c => c[0])}));")
    out = run_page(script, dict(models=[sph]))
    assert 'id="hpconfirm" disabled' in out["panel"]                       # (a shape being saved: no Confirm)
    assert len(out["early"]) == 1 and out["early"][0].startswith("send ")   # the save out, Confirm not sent yet
    assert out["sent"] == ["/api/project/tomo/handpick/model", "/api/project/tomo/handpick/confirm"]
    assert out["log"][1].startswith("done ") and out["log"][2] == 'send {"job":"J"}'
    out = run_page(script, dict(models=[sph], fail="/model"))
    assert out["sent"] == ["/api/project/tomo/handpick/model"]              # the save failed: no Confirm
    assert "not confirmed: a change made before it was not saved" in out["msg"]


QUEUE_PAGE = r"""
const L = {}; global.window = {CelerisTomoGeom: require(process.argv[2]), addEventListener: (k, f) => { (L[k] = L[k] || []).push(f); },
  removeEventListener: (k, f) => { L[k] = (L[k] || []).filter(x => x !== f); }};
const beacons = []; Object.defineProperty(globalThis, 'navigator', {value: {sendBeacon: (u, b) => { beacons.push([u, b]); return true; }}, configurable: true});
const T = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));
(async () => {
  const wait = ms => new Promise(r => setTimeout(r, ms)), log = [], models = [];
  let next = 1;
  const api = async (u, b) => {          // the server: a new model's key made once (tomohandpick.put_model)
    if (/handpick\/state/.test(u)) return {status: 'waiting', settings: {diameter_a: 60}, series: [{name: 'TS_01', index: 0, seen: true}]};
    if (/handpick\/series/.test(u)) { log.push('series'); return {models: JSON.parse(JSON.stringify(models))}; }
    log.push('send ' + b.model.clicks.length);
    if (D.hang) await new Promise(() => {});           // (a save stalled by a dropped link: never answered)
    if (D.hangMs && log.filter(x => x.startsWith('send')).length === 1) await wait(D.hangMs);   // (the first: late)
    await wait(D.slow || 40);
    let m = Object.assign({}, b.model);
    if (m.id == null) { const same = models.find(x => m.key && x.key === m.key); m.id = same ? same.id : next++; }
    const i = models.findIndex(x => x.id === m.id); if (i >= 0) models[i] = m; else models.push(m);
    log.push('done ' + m.clicks.length);
    return Object.assign({}, m, {samples: {X: []}});
  };
  const o = {job: 'J', type: 'TomoHandPick', ts: 0, info: {series: 'TS_01'}, api, q: (p, x) => '/api/project/tomo/' + p, redraw: () => {}};
  const page = () => { const body = {innerHTML: '', querySelector: () => ({dataset: {}, textContent: ''}), querySelectorAll: () => []};
    return {querySelector: q => q === '#thpbody' ? body : null, closest: () => null, isConnected: true, body}; };
  const hp = await T.create(o), h1 = page(); hp.bind(h1);
  hp.key({key: 'p'});
  const view = {axis: 'z', at: 0, half: 5, pxA: 0.1};
  hp.draw(new Proxy({}, {get: (t, k) => k in t ? t[k] : () => {}, set: (t, k, v) => { t[k] = v; return true; }}), 'xy', A => [A[0] / 10 + 100, A[1] / 10 + 100], view);
  const click = x => hp.click('xy', [x, 0, 0], {});
  if (!D.manual) for (const x of [0, 300, 600]) click(x);
  const panel = h1.body.innerHTML;
  """ + "%s" + r"""
})();
"""


def run_queue(script, data=None):
    r = subprocess.run([NODE, "-e", QUEUE_PAGE % script, JS, os.path.join(WEB, "tomogeom.js")], input=json.dumps(data or {}),
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_page_points_queue_drains_before_a_new_page():
    """Three quick points make one model (one key, the server's id after its first answer); a page
    of the same job and series opened while they are saved (Denoised, browser cutting, a remade tomogram) reads the
    shapes only after the queue drained, so it holds all three; a not-yet-saved model shows as "…" in the panel."""
    out = run_queue("const hp2 = await T.create(o); process.stdout.write(JSON.stringify({log, models, panel,"
                    " two: hp2.state.models.map(m => m.clicks.length)}));")
    # the three clicks before the first save left: one save of all three; the second page's read after its answer
    assert out["log"] == ["series", "send 3", "done 3", "series"]
    assert len(out["models"]) == 1 and len(out["models"][0]["clicks"]) == 3 and out["models"][0]["key"]
    assert out["two"] == [3]
    assert "</span> …</td>" in out["panel"] and "> -1<" not in out["panel"] and "undefined" not in out["panel"]
    assert 'color:#3CCFE0' in out["panel"]                    # (the colour of id 1, the id it gets)


@needs_node
def test_page_points_flushed_when_the_page_closes():
    """The page closed while point saves are out - the latest of each model goes as a beacon (with its
    key: the server makes it once even if the first save also arrives); nothing left: no beacon."""
    out = run_queue("let prevented = 0; const ev = {type: 'beforeunload', preventDefault: () => { prevented++; }};"
                    "(L.beforeunload || []).forEach(f => f(ev));"
                    "const sent = beacons.map(b => b[0]); const n = beacons.length;"
                    "const body = beacons.length ? JSON.parse(await beacons[0][1].text()) : null;"
                    "await wait(400); (L.pagehide || []).forEach(f => f({type: 'pagehide'}));"
                    "process.stdout.write(JSON.stringify({sent, n, body, after: beacons.length, prevented}));", dict(slow=150))
    assert out["n"] == 1 and out["sent"] == ["/api/project/tomo/handpick/model"] and out["prevented"] == 0
    assert len(out["body"]["model"]["clicks"]) == 3 and out["body"]["model"]["key"] and out["body"]["job"] == "J"
    assert out["after"] == 1                                    # (answered meanwhile: nothing more to send)


@needs_node
def test_page_opens_when_an_earlier_save_stalls():
    """Re-review: an earlier page's save that never comes back (a dropped VPN) holds a new page of the same job and
    series for at most drainMs; then it opens, with a note that an earlier change is still being saved."""
    out = run_queue("const t0 = Date.now(); const hp2 = await T.create(Object.assign({}, o, {drainMs: 300})); const h2 = page(); hp2.bind(h2);"
                    "process.stdout.write(JSON.stringify({ms: Date.now() - t0, panel: h2.body.innerHTML, log}));"
                    "process.exit(0);", dict(hang=True))
    assert 250 <= out["ms"] < 3000
    assert "still being saved" in out["panel"]
    assert out["log"] == ["series", "send 3", "series"]


@needs_node
def test_page_held_until_the_stalled_save_settles():
    """The page opened after DRAIN_MS takes no change while the earlier page's save is out (a save made
    from the shapes it read would overwrite that page's last clicks); when that save is answered the shapes are read
    again and a click adds to all of them."""
    out = run_queue("const hp2 = await T.create(Object.assign({}, o, {drainMs: 150})); const h2 = page(); hp2.bind(h2);"
                    "const before = hp2.state.models.map(m => m.clicks.length);"
                    "hp2.key({key: 'p'}); const heldErr = hp2.state.error; const v = {axis: 'z', at: 0, half: 5, pxA: 0.1};"
                    "hp2.draw(new Proxy({}, {get: (t, k) => k in t ? t[k] : () => {}, set: (t, k, x) => { t[k] = x; return true; }}), 'xy', A => [A[0] / 10 + 100, A[1] / 10 + 100], v);"
                    "hp2.click('xy', [900, 0, 0], {}); await wait(50); const n0 = log.filter(x => x.startsWith('send')).length;"
                    "await wait(900); const after = hp2.state.models.map(m => m.clicks.length), freed = !hp2.state.readonly;"
                    "hp2.key({key: 'p'}); hp2.click('xy', [900, 0, 0], {}); await wait(200);"
                    "process.stdout.write(JSON.stringify({before, heldErr, n0, after, freed, log, models}));", dict(hangMs=700))
    assert out["before"] == [] and "still being saved" in (out["heldErr"] or "") and out["n0"] == 1   # (nothing sent)
    assert out["after"] == [3] and out["freed"]
    assert len(out["models"]) == 1 and len(out["models"][0]["clicks"]) == 4      # (the old page's 3 kept, 1 added)
    assert out["log"][:4] == ["series", "send 3", "series", "done 3"] and "series" in out["log"][4:]


@needs_node
def test_page_sends_one_beacon_per_model():
    """Re-review: a new model's save still out under its temporary id and a later one under its server id are one
    model: the page closing sends one beacon, the latest (all clicks, the server's id)."""
    out = run_queue("click(0); await wait(20); click(300); await wait(200); click(600); await wait(5);"
                    "(L.beforeunload || []).forEach(f => f({type: 'beforeunload', preventDefault() {}}));"
                    "const bodies = await Promise.all(beacons.map(b => b[1].text().then(JSON.parse)));"
                    "process.stdout.write(JSON.stringify({bodies, log})); process.exit(0);", dict(manual=True, slow=150))
    assert len(out["bodies"]) == 1, out
    m = out["bodies"][0]["model"]
    assert len(m["clicks"]) == 3 and m["id"] == 1 and m["key"]


@needs_node
def test_held_page_freed_after_hold_ms():
    """Re-review: a held page whose earlier save never comes back is freed after holdMs (a minute on the page) with
    the shapes read again; its note says a reload edits at once."""
    out = run_queue("const hp2 = await T.create(Object.assign({}, o, {drainMs: 100, holdMs: 300})); const h2 = page(); hp2.bind(h2);"
                    "const note = h2.body.innerHTML, held = hp2.state.readonly; await wait(500);"
                    "process.stdout.write(JSON.stringify({note, held, freed: !hp2.state.readonly, log})); process.exit(0);",
                    dict(hang=True))
    assert out["held"] and out["freed"] and "reload the page to edit now" in out["note"]
    assert out["log"] == ["series", "send 3", "series", "series"]          # (read again when freed)
