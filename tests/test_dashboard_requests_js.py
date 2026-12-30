# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Run dashboard request and chooser handlers with synthetic replies and controls."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "celeris" / "web"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")
HANG_S = 300.0     # a hang guard: node returns once the script ends (10 s ran out on a 4-core runner)
DASH = (WEB / "dash.js").read_text(encoding="utf-8")
SELECTOR = DASH[:DASH.index("const file =")]
API = DASH[DASH.index("async function api("):DASH.index("function taskNote(")]


def _between(name, start, end):
    source = (WEB / name).read_text(encoding="utf-8")
    return source[source.index(start):source.index(end, source.index(start))]


def _run(source, body):
    script = "(async () => {\n" + source + "\n" + body + """
    })().then(x => console.log(JSON.stringify(x)), e => { console.error(e); process.exitCode = 1; });
    """
    # through stdin, not `node -e`: a whole page script is past Windows' 32,767-character command line (WinError 206)
    result = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=HANG_S)
    assert result.returncode == 0, result.stderr
    assert result.stdout, "handler never completed"
    return json.loads(result.stdout)


def test_container_update_card_offers_release_checks_and_image_instructions():
    source = (_between("update.js", "  function resultWords(u)", "  function drawDialog()")
              + _between("update.js", "  function drawCard()", "  async function card("))
    out = _run(source, """
    const q = () => ({}), E = String, openDialog = () => {}, confirmRestart = () => {};
    const cardEl = {}, plural = (n, w) => n + ' ' + w, hm = String;
    const U = {
      install: {kind: 'wheel', container: 'ghcr.io/dzyla/celeris:<version>-cu126', releases: true},
      version: {label: '0.4.0'}, result: {state: 'release_available', version: '0.5.0'},
      check: {on: true}, auto: {on: true, settable: true, state: 'idle', every_s: 3600},
      by_hand: 'Pull ghcr.io/dzyla/celeris:0.5.0-cu126 and start it with the same mounts.',
    };
    drawCard();
    return cardEl.innerHTML;
    """)
    assert "Celeris 0.5.0 is available" in out
    assert 'id="updauto" checked' in out
    assert "Pull ghcr.io/dzyla/celeris:0.5.0-cu126" in out
    assert "Automatic updates are on" not in out and "Nothing to update" not in out
    assert 'id="updself"' not in out or re.search(r'id="updself"\s+disabled', out)


@pytest.mark.parametrize("sample, expected", [({"symmetry": "C2"}, "C2"),
                                               ({"symmetry": "C2", "helical_rise_a": 5}, "C1"),
                                               ({}, "C1")])
def test_structor_shows_the_effective_sample_group_and_click_pins_it(sample, expected):
    source = (WEB / "samplepick.js").read_text(encoding="utf-8")
    out = _run("""
    const window = {}, PROJECT = '/p';
    const nodes = [], events = [], listeners = {};
    const field = {
      value: 'sample', type: 'text', dataset: {},
      closest: () => null, after: node => nodes.push(node),
      dispatchEvent: e => { events.push(e.type); listeners[e.type]?.(); },
      addEventListener: (type, cb) => { listeners[type] = cb; },
    };
    const form = {querySelectorAll: () => []};
    const document = {
      readyState: 'loading', addEventListener() {}, contains: () => true,
      getElementById: id => id === 'smp-style' ? {} : null,
      querySelector: sel => sel === '.form2' ? form : null,
      createElement: () => ({remove() {}}),
    };
    const $ = sel => sel === '#f_symmetry' ? field : null;
    const sample = """ + json.dumps(sample) + """;
    const api = async () => ({sample, choices: {symmetry: sample.symmetry ?
      [{value: sample.symmetry, label: 'Use ' + sample.symmetry}] : []}});
    """ + source, """
    window.CelerisSample.attach({settings: [{name: 'symmetry'}]}, 'Structor');
    await new Promise(resolve => setImmediate(resolve));
    const before = field.value;
    const shown = nodes.map(n => n.textContent).join(' ');
    const chip = nodes.find(n => n.type === 'button');
    chip?.onclick();
    return {before, shown, title: chip?.title, after: field.value, events};
    """)
    assert "Sample uses " + expected in out["shown"]
    assert out["before"] == "sample"
    if sample.get("symmetry"):
        assert "pin" in out["title"].lower()
        assert out["after"] == "C2" and out["events"] == ["input", "change"]


def test_job_list_renders_while_a_stalled_queue_times_out_and_retries():
    loader = _between("dash.js", "const HIDDEN_POLL_MS", "// what a job page is drawn")
    out = _run("""
    const document = {addEventListener() {}};
    """ + SELECTOR + API + loader, """
    const el = {}, timers = new Map(), shown = [];
    document.querySelector = key => ['#pname', '#ppath'].includes(key) ? (el[key] ||= {}) : null;
    const q = {running: [], queued: [], waiting: []};
    let attempts = 0, aborted = false, timer = 0;
    Object.assign(globalThis, {
      window: {}, setTimeout: (fn, ms) => { timers.set(++timer, {fn, ms}); return timer; },
      clearTimeout: id => timers.delete(id),
      jobs: [], queue: q, pollTimer: 0, current: null,
      taskNote() {}, catalogBanner() {}, loginBanner() {}, liveButton() {}, servedMenu() {}, renderPulse() {}, renderAsks() {}, renderQueue() {},
      renderList() { shown.push(jobs[0].name); }, tidyKey: x => x,
      fetch: async (url, opts) => {
        if (url === '/api/project') return new Response(JSON.stringify({root: '/A', jobs: [{name: '001_Map'}]}));
        if (++attempts !== 1) return new Response(JSON.stringify({...q, queued: ['001_Map']}));
        return new Promise((_, reject) => opts.signal?.addEventListener('abort', () => {
          aborted = true; reject(new Error('deadline'));
        }));
      },
    });
    setProject('/A');
    void load();
    const flush = () => new Promise(resolve => setImmediate(resolve));
    await flush();
    const first = shown.slice();
    if (!first.length) return {first, aborted, attempts};
    for (let k = 0; k < 4 && queue.queued.length === 0; ++k) {
      const next = [...timers].sort((a, b) => a[1].ms - b[1].ms)[0];
      if (!next) break;
      timers.delete(next[0]);
      next[1].fn();
      await flush();
    }
    return {first, aborted, attempts, queued: queue.queued};
    """)
    assert out == {"first": ["001_Map"], "aborted": True, "attempts": 2, "queued": ["001_Map"]}


def test_task_polls_and_results_use_the_projects_where_requests_started():
    out = _run(SELECTOR + API, """
    const seen = [];
    let release, releasePoll;
    const first = new Promise(resolve => { release = resolve; });
    const firstPoll = new Promise(resolve => { releasePoll = resolve; });
    Object.assign(globalThis, {
      document: {}, window: {}, taskNote() {},
      fetch: async (url, {headers}) => {
        const project = decodeURIComponent(headers['X-Celeris-Project'] || '');
        const response = (d, status = 200) => new Response(JSON.stringify(d), {status});
        if (url === '/slow-a') { await first; return response({task: 'a'}, 202); }
        if (url === '/slow-b') return response({task: 'b'}, 202);
        const ids = url.split('=')[1].split(',');
        seen.push([url.split('?')[0], project, ids]);
        if (url.startsWith('/api/tasks')) {
          if (ids.includes('a')) await firstPoll;
          return response({done: ids});
        }
        return response({project});
      },
    });
    setProject('/A');
    const a = api('/slow-a');
    setProject('/B');
    release();
    await new Promise(resolve => setImmediate(resolve));
    const b = api('/slow-b');
    await new Promise(resolve => setImmediate(resolve));
    releasePoll();
    return {seen, answers: await Promise.all([a, b])};
    """)
    assert out["answers"] == [{"project": "/A"}, {"project": "/B"}]
    assert sorted(out["seen"]) == [
        ["/api/task", "/A", ["a"]], ["/api/task", "/B", ["b"]],
        ["/api/tasks", "/A", ["a"]], ["/api/tasks", "/B", ["b"]],
    ]


def test_new_job_lanes_follow_the_project_despite_a_late_reply():
    compute = _between("compute.js", "let LANES", "// a job type that uses one GPU")
    out = _run(SELECTOR + compute, """
    let release;
    const response = name => ({lanes: [{name, kind: 'slurm'}], default_lane: name});
    const api = async () => PROJECT === '/B' ? response('lab-b')
      : release ? new Promise(resolve => { release = () => resolve(response('late-a')); }) : response('lab-a');
    globalThis.window = {};
    setProject('/A');
    await loadLanes();
    const a = runOnHtml('Refine3D', {}, false);
    release = () => {};
    const late = loadLanes();
    setProject('/B');
    const beforeB = runOnHtml('Refine3D', {}, false);
    await loadLanes();
    release();
    await late;
    const b = runOnHtml('Refine3D', {}, false);
    setProject('/A');
    return {a, beforeB, b, returned: runOnHtml('Refine3D', {}, false)};
    """)
    assert 'value="lab-a" selected' in out["a"]
    assert "lab-a" not in out["beforeB"]
    assert 'value="lab-b" selected' in out["b"]
    assert "late-a" not in out["b"]
    assert 'value="lab-a" selected' in out["returned"]


def test_job_form_opened_before_lanes_arrive_gets_where_it_runs_when_they_do():
    compute = _between("compute.js", "let LANES", "// a job type that uses one GPU")
    out = _run(SELECTOR + compute, """
    let reply, wired = 0, shown = null;
    const api = () => new Promise(resolve => { reply = resolve; });
    function wireRunOn() { wired += 1; }
    globalThis.window = {};
    setProject('/B');
    const html = runOnHtml('Refine3D', {}, false);
    const data = {};
    html.replace(/data-([a-z]+)="([^"]*)"/g, (m, k, v) => { data[k] = v.replace(/&quot;/g, '"'); });
    const box = {dataset: data, remove() { shown = ''; }, set outerHTML(v) { shown = v; }};
    globalThis.document = {getElementById: id => id === 'runon_wait' && shown === null ? box : null};
    const load = loadLanes();
    const early = shown;
    reply({lanes: [{name: 'lab-b', kind: 'slurm'}], default_lane: 'lab-b'});
    await load;
    return {placeholder: html.includes('id="runon_wait"'), early, shown, wired};
    """)
    assert out["placeholder"] and out["early"] is None
    assert "Where it runs" in out["shown"] and 'value="lab-b" selected' in out["shown"]
    assert out["wired"] == 1


def test_a_lane_deleted_in_one_project_is_not_offered_by_another_projects_copy():
    compute = _between("compute.js", "let LANES", "// a job type that uses one GPU")
    out = _run(SELECTOR + compute, """
    let shared = [{name: 'lab-user', kind: 'slurm', scope: 'user'}];
    const api = async () => ({lanes: shared.slice()});
    globalThis.window = {};
    setProject('/B');
    await loadLanes();
    const before = runOnHtml('Refine3D', {}, false);
    setProject('/A');
    await loadLanes();
    shared = [];                                   // deleted here (user scope: every project's list)
    await loadLanes({refresh: true});
    setProject('/B');
    const cached = runOnHtml('Refine3D', {}, false);
    await loadLanes();
    return {before, cached, after: runOnHtml('Refine3D', {}, false)};
    """)
    assert "lab-user" in out["before"]
    assert "lab-user" not in out["cached"] and "lab-user" not in out["after"]


def test_structor_model_chooser_selects_a_job_or_supported_file():
    chooser = _between("inputs.js", "const MODEL_QUICK", "function wireInputs")
    path_defs = _between("dash.js", "const PATHFIELDS", "document.addEventListener('click', e => {\n  const b = e.target.clo")
    out = _run(path_defs + chooser, r"""
    const tick = () => new Promise(resolve => setImmediate(resolve));
    const buttons = [], nodes = {}, model = {value: '', dataset: {}, isConnected: true};
    const start = {value: '', options: [{value: ''}, {value: '7'}]};
    const $ = key => ({'#f_start_file': model, '#in_start': start}[key] || (nodes[key] ||= {
      value: '', options: [{value: ''}], focus() {},
      querySelectorAll(sel) {
        this.rows = sel === 'tr[data-n]' ? [...this.innerHTML.matchAll(/data-n="(\d+)"/g)]
          .map(m => ({dataset: {n: m[1]}})) : [];
        return this.rows;
      },
    }));
    for (const el of [model, start]) { el.dispatchEvent = () => {}; el.addEventListener = () => {}; }
    model.closest = () => model;
    model.insertAdjacentElement = (_, el) => buttons.push(el);
    const esc = String, tname = String, icon = String, ago = String, jobOf = () => null;
    const chooserDialog = () => ({showModal() {}, close() {}, addEventListener() {}});
    const document = {createElement: () => ({
      style: {}, dataset: {}, isConnected: true,
      querySelectorAll(sel) {
        return sel === '[data-mdq]' ? [...this.innerHTML.matchAll(/data-mdq="(\d+)"/g)]
          .map(m => (this.quick ||= [])[+m[1]] ||= {dataset: {mdq: m[1]}}) : [];
      },
      addEventListener() {},
    })};
    const api = async () => [
      {job_id: 7, type: 'FitModel', source: 'job', value: 'job.cif', file: 'job.cif'},
      {value: 'models/local.cif.gz', file: 'local.cif.gz', source: 'models'},
      {value: '6CVM', pdb_id: '6CVM', file: '6CVM', source: 'file'},
    ];
    modelChoosers({type: 'Structor', settings: [{name: 'start_file'}], inputs: [{name: 'start'}]});
    await tick();
    const [choose, shown] = buttons;
    const options = shown.innerHTML;
    shown.quick[0].onclick();
    await tick();
    const pickedJob = [start.value, model.value];
    await choose.onclick();
    const footer = nodes['#indf'].innerHTML;
    nodes['#indb'].rows[1].onclick();
    await tick();
    return {options, footer, pickedJob, pickedFile: [start.value, model.value]};
    """)
    assert out["pickedJob"] == ["7", ""]
    assert out["pickedFile"] == ["", "models/local.cif.gz"]
    assert "local.cif.gz" in out["options"]
    assert "6CVM" not in out["options"]
    assert "Use id" not in out["footer"]


def test_exemplar_hover_warms_the_map_without_opening_an_editor():
    dash = _between("dash.js", "function prefetchMapView(", "async function showJob(")
    report = _between("modelreport.js", "    const b = st.querySelector('#mrlex')", "    st.querySelectorAll('tr[data-r]')")
    warm = re.search(r"warm: (\{[^}]+\})", DASH).group(1)
    out = _run(dash, f"""
    const calls = [], j = {{name: '001_Model', type: 'RefineModel', status: 'finished', summary: {{map: 'm.mrc'}}}};
    const jobs = [j], api = async url => {{ calls.push(url); }};
    const volumeBlob = async () => {{ calls.push('map'); }};
    const volumeSrc = () => '', v3detail = () => 0, localresOf = () => null, v3frame = () => 0;
    const o = {{warm: {warm}}};
    const control = () => ({{addEventListener(key, fn) {{ this[key] = fn; }}}});
    const ex = control(), view = control(), st = {{querySelector: id => id === '#mrlex' ? ex : view}};
    const openEx = () => calls.push('activation'), openView = () => {{}};
    {report}
    ex.pointerenter();
    const hovered = calls.slice();
    ex.onclick();
    return {{hovered, calls}};
    """)
    assert out == {"hovered": ["map"], "calls": ["map", "activation"]}


@pytest.mark.parametrize("verdict", ["started", "put_back"])
def test_update_dialog_uses_the_restart_verdict(verdict):
    handlers = _between("update.js", "  const PHASES =", "  function justUpdated")
    out = _run(handlers, """
    const nodes = {}, saved = [], timers = [];
    const q = key => nodes[key] ||= {};
    const E = String, JUST = 'celeris-updated', dlg = {addEventListener() {}, removeEventListener() {}};
    const original = {boot: 1, version: {label: 'v1'}};
    const reply = {boot: 2, version: {label: 'v1'}, restart_entry: {result: 'restarting', words: ''}};
    let U = original, following;
    const fetch = async (url, opts) => opts?.method ? new Response('{}') : new Response(JSON.stringify(reply));
    const get = async () => reply, draw = () => {};
    const sessionStorage = {setItem: (key, value) => saved.push(JSON.parse(value))};
    const setTimeout = fn => timers.push(fn);
    await start('update');
    const flush = () => new Promise(resolve => setImmediate(resolve));
    await flush();
    const waiting = nodes['#upddlgb'].innerHTML;
    reply.restart_entry = {result: VERDICT, words: 'The previous build was restored.'};
    if (!saved.length && timers.length) { await timers.shift()(); await flush(); }
    return {waiting, final: nodes['#upddlgb'].innerHTML, saved};
    """.replace("VERDICT", json.dumps(verdict)))
    assert "Updated" not in out["waiting"]
    if verdict == "put_back":
        assert "previous build was restored" in out["final"]
        assert not out["saved"]
    else:
        assert "Updated" in out["final"] and len(out["saved"]) == 1


def test_compute_page_shares_lanes_request_with_dashboard_poll():
    source = (_between("compute.js", "let LANES", "const laneField")
              + _between("compute.js", "async function computePage", "// --- GPUs:"))
    out = _run(source, """
    let PROJECT = '/A', current;
    const nodes = {}, replies = [];
    const $ = key => nodes[key] ||= {};
    const esc = String, window = {};
    const api = () => new Promise(resolve => replies.push(resolve));
    const renderList = () => {}, drawLanes = () => {};
    const csMachine = () => {}, csScratch = () => {}, csParticleFormat = () => {}, csSite = () => {};
    const page = computePage();
    const poll = loadLanes();
    replies[0]({lanes: []});
    await page;
    if (replies[1]) replies[1]({lanes: []});
    await poll;
    return {html: $('#main').innerHTML, requests: replies.length};
    """)
    assert "Compute &amp; storage" in out["html"]
    assert out["requests"] == 1


def test_lanes_refresh_reads_settings_again_after_a_write():
    source = _between("compute.js", "let LANES", "const laneField")
    out = _run(source, """
    const PROJECT = '/A', replies = [];
    const api = () => new Promise(resolve => replies.push(resolve));
    const poll = loadLanes();
    const refresh = loadLanes({refresh: true});
    const concurrent = replies.length;
    replies[0]({lanes: []});
    await poll;
    await new Promise(resolve => setImmediate(resolve));
    if (replies[1]) replies[1]({lanes: ['saved']});
    return {concurrent, lanes: (await refresh).lanes};
    """)
    assert out == {"concurrent": 1, "lanes": ["saved"]}


def test_map_frame_preference_and_extent():
    result = _run((WEB / "viewframe.js").read_text(encoding="utf-8"), """
    const f = module.exports;
    const values = new Map([['celeris-v3-frame', 'invalid']]);
    const storage = {getItem: k => values.get(k), setItem: (k, v) => values.set(k, v)};
    const initial = f.read(storage);
    f.save('box', storage);
    const saved = f.read(storage);
    f.save('tight', storage);
    const denied = {getItem() { throw Error(); }, setItem() { throw Error(); }};
    const fallback = f.read(denied);
    f.save('box', denied);
    return [initial, saved, values.get('celeris-v3-frame'), fallback, f.read(denied),
      f.extent({shown_a: 159.4, box_a: 294.3}), f.extent({shown_a: 294.3, box_a: 294.3}), f.extent({})];
    """)
    assert result == ["particle", "box", "tight", "particle", "box", "showing 159 of 294 Å box",
                      "showing 294 of 294 Å box", ""]


def test_frame_change_refits_the_camera_but_a_same_frame_reload_keeps_zoom():
    source = _between("volviewdraw.js", "    function frameHome(", "    const homeDist =")
    out = _run(source, """
    const st = {}, set = (rule, extent) => {
      const head = {frame: {rule}, extent};
      frameHome(head);
      st.head = head;
      return [st.home, !!st.zoomed];
    };
    const first = set('tight', 0.4);
    st.zoomed = true;
    return [first, set('tight', 0.5), set('box', 0.4), set('particle', 0.9)];
    """)
    assert out == [[0.6, False], [0.6, True], [1.9, False], [1.125, False]]


def test_live_frame_switch_redraws_the_same_step():
    source = ((WEB / "viewframe.js").read_text(encoding="utf-8")
              + _between("dash.js", "const v3frame =", "// the viewer's corner:")
              + _between("dash.js", "  const STAGES3D =", "    const P = await CelerisPlots.plotly(), T = THEME(), h = d.history")
              + "  };")
    out = _run(source, """
    const values = new Map(), localStorage = {getItem: k => values.get(k), setItem: (k,v) => values.set(k,v)};
    const nodes = {}, $ = key => nodes[key] ||= {}, name = '022', current = name, j = {type:'Refine3D'};
    const strip = () => {}, esc = String, recolor = () => {}, cmapPicker = () => '';
    let at3d = 0;
    const urls = [], api = async url => {
      if (url.includes('/live3d')) return {maps:['map.mrc'], updated:1, it:2, n_iter:3, stage:'refine', apix:3.066};
      urls.push(url);
      return {views:[], shown_a:url.includes('frame=box') ? 294.3 : 159.4, box_a:294.3};
    };
    await live3d();
    const first = $('#l3d').innerHTML;
    $('#l3frame').onchange({target:{value:'box'}});
    await new Promise(resolve => setImmediate(resolve));
    await live3d();
    return [first, $('#l3d').innerHTML, urls];
    """)
    assert "showing 159 of 294 Å box" in out[0] and "showing 294 of 294 Å box" in out[1]
    assert len(out[2]) == 2 and "frame=particle" in out[2][0] and "frame=box" in out[2][1]


def test_job_frame_switch_reloads_the_picture_and_strip():
    source = ((WEB / "viewframe.js").read_text(encoding="utf-8")
              + _between("dash.js", "const v3frame =", "// the viewer's corner:")
              + _between("inputs.js", "const snapUrl =", "const jobOf =")
              + _between("dash.js", "function stillVolume(", "// a map's local-resolution map"))
    out = _run(source, """
    const values = new Map(), localStorage = {getItem: k => values.get(k), setItem: (k,v) => values.set(k,v)};
    const urls = [], fetch = async url => { urls.push(url); return {ok:false}; };
    const withProject = String, mapRole = String, basename = String, esc = String;
    const volumeSrc = () => '', v3detail = () => 96, localresOf = () => null;
    const j = {name:'022', id:22, type:'Refine3D'}, jobs = [j], menu = {};
    const el = {querySelector: () => ({remove(){}}), addEventListener(){}};
    const host = {querySelector: key => key === '#stillframe' ? menu : el};
    stillVolume(host, j, [{path:'map.mrc'}], () => urls.push(mapViewsUrl('map.mrc', v3frame())));
    menu.onchange({target:{value:'tight'}});
    return urls;
    """)
    assert len(out) == 3 and "frame=particle" in out[0]
    assert "snapshot?" in out[1] and "frame=tight" in out[1]
    assert "mapviews?" in out[2] and "frame=tight" in out[2]


def test_opening_a_job_moves_the_highlight_without_drawing_the_list_again():
    """markCurrent: a click on a job changes only its row and the last one's (class, aria-current, the one tab stop);
    the list is drawn whole only when it is not on the page yet or in compare mode."""
    src = _between("dash.js", "function markCurrent(", "function toggleCmp(")
    out = _run(src, """
    const mk = n => { const cl = new Set(n === 'a' ? ['job', 'sel'] : ['job']), at = n === 'a' ? {'aria-current': 'page'} : {};
      return {dataset: {n}, tabIndex: n === 'a' ? 0 : -1, classList: {add: c => cl.add(c), remove: c => cl.delete(c), has: c => cl.has(c)},
              setAttribute: (k, v) => { at[k] = v; }, removeAttribute: k => { delete at[k]; }, at}; };
    let rows = ['a', 'b', 'c'].map(mk), drawn = 0, current = 'a', cmpMode = false;
    const list = {querySelectorAll: () => rows};
    const $ = s => s === '#list' ? list : null, document = {activeElement: null}, renderList = () => { drawn++; };
    markCurrent('c');
    const after = rows.map(r => [r.dataset.n, r.classList.has('sel'), r.at['aria-current'] || '', r.tabIndex]);
    // current already the job (Live set it) but its row not marked: marked now
    rows = ['a', 'b'].map(mk); current = 'b'; markCurrent('b');
    const sameName = rows.map(r => [r.dataset.n, r.classList.has('sel')]);
    rows = []; markCurrent('b');
    const emptyDrawn = drawn;
    rows = ['a', 'b'].map(mk); cmpMode = true; markCurrent('a');
    return {after, sameName, drawnAfterClick: emptyDrawn - 1, emptyDrawn, cmpDrawn: drawn, current};
    """)
    assert out["after"] == [["a", False, "", -1], ["b", False, "", -1], ["c", True, "page", 0]]
    assert out["sameName"] == [["a", False], ["b", True]]
    assert out["drawnAfterClick"] == 0 and out["emptyDrawn"] == 1 and out["cmpDrawn"] == 2 and out["current"] == "a"
