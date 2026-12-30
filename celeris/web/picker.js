// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The ManualPick job's picker (manualpick.py, manualpick_api.py), a manual and a learned picker in one: pick by hand,
// then either finish with those picks alone (Use my picks only: nothing trained), or train a template picker on them,
// check its suggestions on the next micrographs and Pick all through the queue - which also adds, on the micrographs
// picked by hand, the particles not clicked (green beside your picks). Everything is saved as you go.
//   CelerisPicker.mount(el, {job, api, file, css, theme})   job: /api/project/job?job=NAME; api(url, body?) -> JSON
// Renders into el; timers and the key handler end when el leaves the page.
(function () {
'use strict';
// The Finish card while the job waits or has finished (pure: tests/test_manualpick.py runs it under node). Two
// ways, both always shown: the hand picks alone, or the trained picker on every micrograph. v: {status, summary,
// version (0: not trained), mics, nMine (your picks), nMineMics, ed (editable), repick, mineOnly (the last run's way)}
function finishHtml(v) {
  const sm = v.summary || {}, n = x => (+x || 0).toLocaleString(), pl = (k, w) => `${n(k)} ${w}${+k === 1 ? '' : 's'}`;
  const last = v.status === 'finished' && sm.picks != null
    ? `<div class="pk-note pk-last" style="margin:0 0 8px"><b style="color:var(--ink2)">The job's output now</b> (last run, ${v.mineOnly ? 'your picks only' : 'all micrographs'}): <b style="color:var(--ink)">${n(sm.picks)}</b> picks on ${n(sm.micrographs)} micrographs — ${n(sm.manual_picks)} yours`
      + (v.mineOnly ? '' : `, ${n(sm.template_picks)} from the trained picker${sm.added_to_yours ? ` (${n(sm.added_to_yours)} of them added on micrographs you picked)` : ''}`) + `.${+sm.manual_picks !== +v.nMine ? ` You have ${pl(v.nMine, 'pick')} now: finish again to put them in the output.` : ''}</div>` : '';
  const again = v.status === 'finished';
  return last
    + `<div class="pk-path" id="pk-path-mine"><h5>Manual picking</h5>
        <button id="pk-mine" class="pk-runall pk-mine" ${v.ed && v.nMine ? '' : 'disabled'}>Use my picks only</button>
        <div class="pk-note">${v.nMine ? `Writes the ${pl(v.nMine, 'pick')} you have now on ${pl(v.nMineMics, 'micrograph')} as the job's output, exactly.` : 'Writes exactly the picks you make by hand as the job\'s output.'} Nothing is trained and nothing is picked with templates; it needs no GPU.</div></div>
      <div class="pk-or">or</div>
      <div class="pk-path" id="pk-path-all"><h5>Learned picking</h5>
        <button id="pk-run" class="pk-runall" ${v.ed && (v.version || v.nMine) ? '' : 'disabled'}>${v.version ? (again && !v.mineOnly ? 'Pick all micrographs again' : 'Pick all micrographs') : 'Train a picker on my picks'}</button>
        ${v.version ? `<label class="tog" title="On: the trained picker also picks the micrographs you picked by hand and adds the particles you did not click. Off: those micrographs keep exactly your picks - for micrographs on which you picked every particle"><input type="checkbox" id="pk-rpm" ${v.repick ? 'checked' : ''} ${v.ed ? '' : 'disabled'}> <span>Also add the particles I did not click on the micrographs I picked</span></label>` : ''}
        <div class="pk-note">${v.version ? `All ${n(v.mics)} micrographs are picked with the templates in the score range. Your picks are never moved or dropped, a particle you picked is not added a second time, and what you removed stays out. On a micrograph you picked, only candidates that score like your own picks there are added, and — where you reviewed it or picked at least 5 — at most twice as many as you picked unless they score clearly as well. Runs through the queue; Extract reads the output as a Pick job's.`
          : 'Templates are made from your picks (20–50 of different views), you check the suggestions on a few micrographs, then every micrograph is picked — the ones you picked too, your picks kept.'}</div></div>`;
}
// A pick is its position (A, as the state file holds it: 0.1 A): the edits below find picks by it, never by an index
// into a list that another step may have rebuilt.
const samePick = (a, b) => Math.abs(a[0] - b[0]) < 0.06 && Math.abs(a[1] - b[1]) < 0.06;
// A Pick all result the user starts to edit becomes the user's list (pure: tests run it under node). The picks that
// are the user's already stay as they are - a click stays a click - and the others of the result (rows [x, y,
// source]: 0 the trained picker's, 1 clicked, 2 accepted) join as accepted suggestions, a clicked one as clicked.
function adoptOutput(m) {
  const picks = m.picks.map(p => p.slice());
  (m.output || []).forEach(q => { if (!picks.some(p => samePick(p, q))) picks.push([q[0], q[1], q[2] === 1 ? 0 : 1]); });
  m.picks = picks; m.output = null; m.state = 'reviewed';
}
// One click on the micrograph (pure). m: {picks, rejected, state, output}; hit: null or [kind, position] of what is
// under the pointer ('pick' a pick of the user's, 'out' a pick of the Pick all result, 'sug' a suggestion, 'add' a
// learned pick the run added); at: the click (A). A Pick all result shown (state neither reviewed nor suggested)
// becomes the user's first, on ONE list, and the pick under the pointer is then found there by its position.
function clickEdit(m, hit, at) {
  if (m.output && m.state !== 'reviewed' && m.state !== 'suggested') adoptOutput(m);
  const kind = hit ? hit[0] : null, i = hit && (kind === 'pick' || kind === 'out') ? m.picks.findIndex(p => samePick(p, hit[1])) : -1;
  if (i >= 0) {
    const [p] = m.picks.splice(i, 1);
    if (p[2] !== 0) m.rejected.push([p[0], p[1]]);                // a removed suggestion teaches the next training
  } else if (kind === 'sug' || kind === 'add') {                  // (an added learned pick: removed, out of the next run)
    m.rejected.push([hit[1][0], hit[1][1]]);
  } else if (!hit) {
    m.picks.push([at[0], at[1], 0]);
    if (!m.state) m.state = 'reviewed';                           // picked by hand: kept as you pick it
  }
}
// The picks' saves, one at a time (pure). mark(item): item (a micrograph's state) has edits to save - several
// may wait at once; send(item): posts it as it is now, throws when it fails (the items not sent stay). flush()
// waits for a save in flight, sends what changed since - again while edits are made during a save - and answers
// true only when nothing is left unsaved: what Finish asks before it starts a run (a save still on its way, one
// that failed, or an edit made during the last save left the run with older picks).
function saveQueue(send) {
  const items = new Set();
  let running = null;
  return {
    mark(item) { items.add(item === undefined ? null : item); }, clear() { items.clear(); },
    get dirty() { return items.size > 0; },
    waiting() { return [...items]; },
    async flush() {
      for (;;) {
        while (running) await running;
        if (!items.size) return true;
        const batch = [...items];
        items.clear();
        const p = (async () => {
          for (let k = 0; k < batch.length; k++) {
            try { await send(batch[k]); } catch (e) { batch.slice(k).forEach(x => items.add(x)); return false; }
          }
          return true;
        })();
        running = p;
        const ok = await p;
        if (running === p) running = null;
        if (!ok) return false;
      }
    },
  };
}
// Finish, in its order (pure): every pick saved, the user asked, what the run needs stored (before), every pick
// saved AGAIN - a pick made while the question was open or the range was stored - and only then the run queued.
// io: {save() -> saved?, ask() -> go on?, before(), post()}. Answers 'unsaved' (nothing started), 'declined' or
// 'started'.
async function finishRun(io) {
  if (!(await io.save())) return 'unsaved';
  if (!(await io.ask())) return 'declined';
  await io.before();
  if (!(await io.save())) return 'unsaved';
  await io.post();
  return 'started';
}
const STYLE = `
.pk-stage { background: #000; padding: 12px 14px 14px; }
.pk-top { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 10px; }
.pk-steps { display: flex; flex-wrap: wrap; gap: 4px; }
.pk-step { display: flex; align-items: center; gap: 6px; padding: 4px 10px 4px 5px; border-radius: 999px; background: var(--well);
  color: var(--ink3); font-size: 12px; border: 1px solid var(--line); white-space: nowrap; }
.pk-step b { width: 18px; height: 18px; border-radius: 50%; display: inline-grid; place-items: center; font-size: 11px; background: var(--raise); color: var(--ink2); }
.pk-step.done { color: var(--ink2); } .pk-step.done b { background: var(--good); color: #fff; }
.pk-step.now { color: var(--ink); border-color: var(--you); } .pk-step.now b { background: var(--you); color: #1b1404; }
.pk-next { flex: 1 1 320px; color: var(--ink); font-size: 13.5px; line-height: 1.4; min-width: 0; min-height: 3.9em; display: flex; align-items: center; }
.pk-next > span { display: block; }
.pk-next b { color: var(--you); font-weight: 600; }
.pk-link { background: none; border: 0; padding: 0 2px; color: var(--data); font: inherit; font-size: 12px; cursor: pointer; text-decoration: underline; }
.pk-main { display: grid; grid-template-columns: minmax(0, 1fr) 330px; gap: 14px; align-items: start; }
/* the micrograph stays in view: it and the side panel stick to the top of the page, the side panel scrolls by itself */
.pk-view { position: sticky; top: 6px; }
.pk-side { position: sticky; top: 6px; max-height: calc(100vh - 64px); overflow-y: auto; overscroll-behavior: contain; padding-right: 4px; scrollbar-gutter: stable; }
@media (max-width: 1100px) { .pk-main { grid-template-columns: 1fr; } .pk-view, .pk-side { position: static; max-height: none; overflow: visible; } }
.pk-view { position: relative; min-width: 0; }
.pk-canvas { display: block; width: 100%; background: #111; border-radius: 6px; cursor: crosshair; touch-action: none; }
.pk-canvas.hit { cursor: pointer; } .pk-canvas.drag { cursor: grabbing; }
.pk-busy { position: absolute; inset: 0; display: none; place-items: center; background: rgba(0,0,0,.45); color: var(--ink); font-size: 14px; border-radius: 6px; }
.pk-busy.on { display: grid; }
.pk-bar { display: flex; align-items: center; gap: 8px; margin-top: 8px; flex-wrap: wrap; }
.pk-bar input[type=range] { flex: 1 1 160px; }
.pk-cap { color: var(--ink2); font-size: 12.5px; margin-top: 6px; display: flex; gap: 12px; flex-wrap: wrap; align-items: baseline; }
.pk-cap .s { color: var(--ink); font-weight: 600; }
.pk-legend { display: flex; gap: 12px; color: var(--ink3); font-size: 12px; flex-wrap: wrap; }
.pk-legend i { display: inline-block; width: 11px; height: 11px; border-radius: 50%; border: 2px solid; vertical-align: -1px; margin-right: 4px; box-shadow: 0 0 0 1px #000, inset 0 0 0 1px #000; }
.pk-bar .psm summary { padding: 3px 9px; font-size: 12px; }
.pk-dnz { flex: 1 1 100%; color: var(--ink3); font-size: 12px; line-height: 1.35; }
.pk-dnz .dnz-t.busy { color: var(--ink2); } .pk-dnz .dnz-t.warn { color: var(--warn, #e0a030); } .pk-dnz .dnz-t.bad { color: var(--bad); }
.pk-dnz a, .pk-dnz button { font-size: 12px; margin-left: 6px; }
.pk-side { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.pk-card { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.pk-card h4 { margin: 0 0 8px; font-size: 13.5px; color: var(--ink); font-weight: 600; display: flex; justify-content: space-between; }
.pk-kpi { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
.pk-kpi div { background: var(--well); border-radius: 6px; padding: 6px 8px; }
.pk-kpi .v { font-size: 18px; font-weight: 600; color: var(--ink); } .pk-kpi .c { font-size: 11px; color: var(--ink3); }
.pk-btns { display: flex; gap: 6px; flex-wrap: wrap; }
/* one colour per kind of action: blue go on (accept), amber rebuilds the templates, outlined = more of the same,
   green = run everything (Pick all) */
.pk-train { background: var(--you-dim, #2A2412) !important; border-color: var(--you) !important; color: var(--you) !important; font-weight: 600; }
.pk-sec { background: transparent !important; border-color: var(--line) !important; color: var(--ink2) !important; }
.pk-sec:hover { border-color: var(--data) !important; color: var(--ink) !important; }
.pk-runall { background: var(--good) !important; border-color: var(--good) !important; color: #06150E !important; font-weight: 700;
  font-size: 14px; padding: 9px 12px !important; letter-spacing: .2px; }
.pk-runall:disabled { background: var(--well) !important; border-color: var(--line) !important; color: var(--ink3) !important; }
/* the two ways to finish, side by side in words: my picks only (outlined) or the trained picker on every micrograph */
.pk-path { border: 1px solid var(--line); border-radius: 7px; padding: 8px 9px; }
.pk-path h5 { margin: 0 0 6px; font-size: 12px; font-weight: 600; color: var(--ink2); }
.pk-path .pk-runall { width: 100%; }
.pk-path .pk-note { margin-top: 6px; }
.pk-path .tog { margin: 7px 0 0; font-size: 12.5px; display: flex; gap: 6px; align-items: flex-start; }
.pk-or { text-align: center; color: var(--ink3); font-size: 12px; margin: 5px 0; }
.pk-mine { background: transparent !important; color: var(--good) !important; }
.pk-mine:disabled { background: transparent !important; }
.pk-btns button { flex: 1 1 auto; }
.pk-note { color: var(--ink2); font-size: 12px; margin-top: 6px; line-height: 1.4; }
.pk-err { color: var(--bad); font-size: 12px; margin-top: 6px; }
.pk-tm { display: flex; gap: 4px; margin-top: 8px; flex-wrap: wrap; }
.pk-scat { width: 100%; height: 150px; display: block; margin-top: 4px; }
.pk-sub { margin: 10px 0 4px; font-size: 12px; color: var(--ink); font-weight: 600; }
.pk-stale { border-color: var(--you) !important; color: var(--you) !important; }
.pk-carb { display: flex; gap: 6px; align-items: center; margin: 4px 0 2px; font-size: 12.5px; color: var(--ink2); }
.pk-zone-on { border-color: var(--serious) !important; color: var(--serious) !important; }
.pk-tm figure { margin: 0; text-align: center; font-size: 11px; color: var(--ink3); }
.pk-tm img { width: 64px; height: 64px; display: block; border-radius: 4px; background: #000; image-rendering: auto; }
.pk-hist { width: 100%; height: 56px; display: block; margin-top: 4px; }
.pk-th { display: flex; align-items: center; gap: 8px; } .pk-th input[type=range] { flex: 1; } .pk-th span { min-width: 44px; text-align: right; color: var(--ink); font-weight: 600; }
.pk-th label { min-width: 92px; font-size: 12px; color: var(--ink2); }
.pk-loupe { width: 100%; aspect-ratio: 1; display: block; background: #000; border-radius: 6px; margin-bottom: 8px; }
.pk-tmb { position: relative; padding: 2px; background: #000; border: 2px solid var(--line); border-radius: 6px; cursor: pointer; flex: 0 0 auto; }
.pk-tmb img { width: 60px; height: 60px; display: block; border-radius: 3px; }
.pk-tmb span { display: block; font-size: 11px; color: var(--ink2); text-align: center; }
.pk-brush-on { border-color: var(--bad) !important; color: var(--bad) !important; }
.pk-tmb.off { border-color: var(--bad); } .pk-tmb.off img { opacity: .25; }
.pk-tmb.off::after { content: '✕'; position: absolute; top: 18px; left: 0; right: 0; text-align: center; color: var(--bad); font-size: 22px; font-weight: 700; }
.pk-ntm { display: flex; align-items: center; gap: 8px; margin-top: 8px; font-size: 12px; color: var(--ink2); } .pk-ntm input { width: 60px; }
.pk-list { max-height: 260px; overflow-y: auto; margin: 0 -4px; position: relative; }
.pk-row { display: grid; grid-template-columns: 34px minmax(0, 1fr) 54px 44px; gap: 6px; padding: 3px 4px; border-radius: 4px; cursor: pointer; font-size: 12px; color: var(--ink2); align-items: center; }
.pk-row:hover { background: var(--well); } .pk-row.on { background: var(--raise); color: var(--ink); }
.pk-row .n { color: var(--ink3); text-align: right; } .pk-row .st { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pk-chip { font-size: 10.5px; padding: 1px 6px; border-radius: 999px; text-align: center; background: var(--well); color: var(--ink3); }
.pk-chip.reviewed { background: rgba(12,163,12,.18); color: var(--good); } .pk-chip.suggested { background: var(--data-dim); color: var(--data); }
.pk-chip.stale { background: var(--you-dim); color: var(--you); } .pk-chip.output { background: var(--well); color: var(--ink2); }
.pk-filt { display: flex; gap: 4px; margin-bottom: 6px; } .pk-filt button { padding: 2px 8px; font-size: 11.5px; }
.pk-filt button.on { border-color: var(--data); color: var(--ink); }
.pk-keys { display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; font-size: 11.5px; color: var(--ink2); }
.pk-keys kbd { font: 11px/1.5 var(--font); background: var(--well); border: 1px solid var(--line); border-bottom-width: 2px; border-radius: 4px; padding: 0 5px; color: var(--ink); white-space: nowrap; }
.pk-prog { height: 6px; border-radius: 3px; background: var(--well); overflow: hidden; margin-top: 6px; } .pk-prog div { height: 100%; background: var(--data); }
.pk-saved { color: var(--ink3); font-size: 11.5px; margin-left: auto; }
.pk-banner { background: var(--you-dim); color: var(--ink); border: 1px solid var(--you); border-radius: 8px; padding: 7px 12px; font-size: 12.5px; margin-bottom: 10px; }
`;

// the micrograph's height in a window vh tall, its top at `top` on the page and `below` px of bars under it: at most
// 72 % of the window, else what keeps the bars inside the first screen, never under half the window (or 320 px)
function pkCanvasHeight(vh, top, below) {
  return Math.max(320, vh * 0.5, Math.min(vh * 0.72, vh - top - below - 16));
}

function mount(el, ctx) {
  const {api, css} = ctx;
  const job = ctx.job.name;
  const Q = s => el.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const enc = encodeURIComponent;
  const wp = u => (typeof withProject === 'function' ? withProject(u) : u);      // eslint-disable-line no-undef
  const BASE = '/api/project/manualpick';
  if (!document.getElementById('pk-style')) {
    const s = document.createElement('style'); s.id = 'pk-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  el.className = 'stage pk-stage';
  el.innerHTML = `
    <div class="pk-top">
      <div class="pk-steps" id="pk-steps"></div>
      <div class="pk-next" id="pk-next">Loading…</div>
    </div>
    <div class="pk-main">
      <div class="pk-view">
        <canvas class="pk-canvas" id="pk-c" tabindex="0" aria-label="micrograph: click to pick, click a pick to remove it"></canvas>
        <div class="pk-busy" id="pk-busy"></div>
        <div class="pk-cap"><span class="s" id="pk-stem"></span><span id="pk-info"></span><span class="pk-saved" id="pk-saved"></span></div>
        <div class="pk-bar">
          <button id="pk-prev" title="previous micrograph (←)">‹ Prev</button>
          <input type="range" id="pk-nav" min="1" max="1" value="1" aria-label="micrograph">
          <button id="pk-nextm" title="next micrograph (→)">Next ›</button>
          <button id="pk-accept" class="go" title="keep the suggestions as picks and go to the next micrograph to check (Enter)">Accept &amp; next ⏎</button>
        </div>
        <div class="pk-bar">
          <div class="pk-legend"><span><i style="border-color:var(--pick, #FFE600)"></i>your picks</span><span><i style="border-color:var(--pick2, #22E8FF)"></i>suggested</span>
            <span title="what the trained picker picked in the last Pick all; beside your picks on a micrograph you picked: the particles it added there. Click one to remove it"><i style="border-color:var(--good)"></i>trained picker (last run)</span><span style="color:var(--bad)">✕ removed suggestion</span></div>
          ${window.CelerisPickStyle ? CelerisPickStyle.picks.menu('pk-ps', {label: 'Colour'}) : ''}
          <button id="pk-zone" style="margin-left:auto" title="zone pen: paint regions where nothing is picked (Z); Alt-drag frees a region; Shift + wheel: its size">Zone pen (Z)</button>
          <button id="pk-brush" title="eraser: drag over picks and suggestions to remove them all at once (E); Shift + wheel: its size">Eraser (E)</button>
          <label class="tog" style="margin:0" title="eraser size, in particle diameters">size <input type="range" id="pk-brs" min="0.5" max="8" step="0.25" style="width:70px"></label>
          <span id="pk-mdc" class="mdcrow"></span>
          <label class="tog" style="margin:0"><input type="checkbox" id="pk-show" checked> Show picks (H)</label>
          <label class="tog" style="margin:0" title="Gaussian low-pass of the displayed micrograph">Low-pass <input type="range" id="pk-lp" min="0" max="60" step="1" style="width:90px"> <span id="pk-lpv"></span></label>
          <label class="tog" style="margin:0" id="pk-dnl" hidden title="the micrograph as the Denoise job of these micrographs made it (Noise2Noise): for looking and picking by eye; low-pass off. D switches. Without a Denoise job, ticking it starts denoising: a quick pass with the general network first (about a minute on a GPU), then the full model - a network trained on 48 micrographs, up to 5 minutes, once 50 exist or the motion correction has ended - whose pictures replace the quick ones; this one first"><input type="checkbox" id="pk-dn"> Denoised (D)</label>
          <span class="pk-dnz" id="pk-dnz" hidden role="status"></span>
        </div>
      </div>
      <div class="pk-side">
        <div class="pk-card pk-fincard"><h4>Finish</h4><div id="pk-fin"></div></div>
        <div class="pk-card" id="pk-size" style="display:none"><h4>Particle size <span id="pk-szv"></span></h4>
          <canvas class="pk-loupe" id="pk-loupe" width="440" height="440" aria-label="magnified view of the circle"></canvas>
          <div class="pk-th"><label for="pk-szs">Diameter</label><input type="range" id="pk-szs" min="30" max="600" step="1"><input type="number" id="pk-szn" min="10" max="5000" step="1" style="width:72px" aria-label="diameter in Å"></div>
          <div class="pk-btns" style="margin-top:8px"><button id="pk-szok" class="go">Use this size</button><button id="pk-szx">Cancel</button></div>
          <div class="pk-note" id="pk-szh"></div></div>
        <div class="pk-card"><h4>Picks <span id="pk-diam"></span></h4><div class="pk-kpi" id="pk-kpi"></div></div>
        <div class="pk-card" id="pk-memc" hidden><h4>Membranes</h4><div id="pk-mem"></div></div>
        <div class="pk-card"><h4>Picker</h4>
          <div class="pk-btns">
            <button id="pk-train" class="pk-train" title="make templates from your picks, then pick the next micrographs with them (T)">Train &amp; suggest (T)</button>
            <button id="pk-more" class="pk-sec" title="pick the next micrographs with the current templates (S)">Suggest more (S)</button>
            <button id="pk-this" class="pk-sec" title="pick this micrograph with the templates (P)">This one (P)</button>
          </div>
          <div class="pk-ntm"><label for="pk-ntm">Templates</label><input type="number" id="pk-ntm" min="1" max="50" step="1"><span>2D classes of your picks at the next training (at most one per ~10 picks)</span></div>
          <div id="pk-tm"></div>
          <div id="pk-thr" style="display:none;margin-top:8px">
            <div class="pk-th"><label for="pk-ths">Lowest score</label><input type="range" id="pk-ths" min="0" max="1" step="0.002"><span id="pk-thv"></span></div>
            <canvas class="pk-hist" id="pk-hist" width="600" height="112" aria-label="score distribution"></canvas>
            <label class="tog pk-carb" title="Scores fall with defocus (lower contrast), so each micrograph's scores are scaled by a line fitted to your picks' median score against defocus - one lowest score then holds across micrographs"><input type="checkbox" id="pk-cal"> Scores calibrated to defocus</label>
            <div class="pk-note" id="pk-caln"></div>
            <div class="pk-note" id="pk-thn"></div>
            <div class="pk-sub" title="Power score: the local signal power around a pick (the local standard deviation of the band-passed micrograph over its median). High: carbon edges, ice, contamination, aggregates. Low: empty ice.">Power</div>
            <div class="pk-th"><label for="pk-pl">Lowest power</label><input type="range" id="pk-pl" min="0" max="4" step="0.02"><span id="pk-plv"></span></div>
            <div class="pk-th"><label for="pk-ph">Highest power</label><input type="range" id="pk-ph" min="0" max="4" step="0.02"><span id="pk-phv"></span></div>
            <canvas class="pk-scat" id="pk-scat" width="600" height="300" aria-label="candidates of this micrograph: score against power"></canvas>
            <div class="pk-note" id="pk-scn"></div>
            <div class="pk-sub">Zones left out</div>
            <div class="pk-th"><label for="pk-zp" title="regions half a particle wide denser than the ice around them (about 8 diameters) by this many robust standard deviations: ethane and ice balls, carbon edges">Contamination</label><input type="range" id="pk-zp" min="2" max="12" step="0.1"><span id="pk-zpv"></span></div>
            <label class="tog pk-carb" title="the carbon film past a hole edge: the side of a long sharp edge that is denser right at the edge (a smooth ice gradient is left alone)"><input type="checkbox" id="pk-zc"> Carbon past the hole edge</label>
            <label class="tog pk-carb" title="what the junk network (trained on hand-drawn masks) calls junk: ice crystals, ethane and other contamination, edges; not grown, the object itself"><input type="checkbox" id="pk-zj"> Junk found by the network</label>
            <div class="pk-th"><label for="pk-zm" title="regions (about 4 particle diameters across) denser than the micrograph's median by this many robust standard deviations: thick ice, carbon covering little of the micrograph">Thick ice / dense areas</label><input type="range" id="pk-zm" min="1" max="10" step="0.1"><span id="pk-zmv"></span></div>
            <div class="pk-note">Shaded red on the micrograph: regions much denser than the ice around them (contamination, carbon edges), the carbon past a hole edge, or regions denser than the micrograph (thick ice), each grown by a particle diameter; the junk the network finds, as it is; a slider at its right end is off, and what you paint with the zone pen (<kbd>Z</kbd>; <kbd>Alt</kbd>-drag frees). Nothing is suggested or picked there.</div>
          </div>
          <div class="pk-err" id="pk-err"></div>
        </div>
        <div class="pk-card"><h4>Micrographs <span id="pk-lcount"></span></h4>
          <div class="pk-filt" id="pk-filt">${[['all', 'All'], ['check', 'To check'], ['reviewed', 'Reviewed'], ['new', 'Not seen']].map(([k, t]) => `<button data-f="${k}">${t}</button>`).join('')}</div>
          <div class="pk-list" id="pk-list"></div></div>
        <div class="pk-card"><h4>Keys</h4><div class="pk-keys">
          <span><kbd>click</kbd></span><span>add a pick · on a pick: remove it</span>
          <span><kbd>drag</kbd> <kbd>wheel</kbd></span><span>pan · zoom (<kbd>0</kbd> whole micrograph)</span>
          <span><kbd>←</kbd> <kbd>→</kbd></span><span>previous / next micrograph</span>
          <span><kbd>Enter</kbd></span><span>accept the suggestions, next to check</span>
          <span><kbd>T</kbd> <kbd>S</kbd> <kbd>P</kbd></span><span>train &amp; suggest · suggest more · this one</span>
          <span><kbd>[</kbd> <kbd>]</kbd></span><span>lowest score down / up (sizing: circle smaller / larger)</span>
          <span><kbd>{</kbd> <kbd>}</kbd></span><span>highest power down / up</span>
          <span><kbd>Z</kbd></span><span>zone pen: paint regions to leave out (<kbd>Alt</kbd>-drag frees)</span>
          <span><kbd>E</kbd></span><span>eraser: drag to remove many picks / suggestions (<kbd>Shift</kbd> + wheel: size)</span>
          <span><kbd>U</kbd> <kbd>Ctrl Z</kbd></span><span>undo on this micrograph</span>
          <span><kbd>H</kbd></span><span>hide / show picks</span>
          <span><kbd>D</kbd></span><span>raw / denoised micrograph (when a Denoise job has made it)</span></div></div>
      </div>
    </div>`;

  // ------------------------------------------------------------------ state
  let S = null;                  // /state
  let M = null;                  // /mic of the shown micrograph (+ local edits)
  let idx = 0, filter = 'all', th = null, show = true, saveTimer = null, submitting = false, alive = true, pollTimer = null;
  let undo = [];
  // sizing the particle (no diameter yet, or "change size"): a circle the user places and resizes, d in A
  let sizing = null, resizeReq = false;
  let pLo = null, pHi = 2.0, zPow = 6.0, zMean = 5.0, zCarbon = true, zJunk = true;   // power range, zones: contamination / dense
                                                                          // areas (null: off), carbon past a hole edge
  let zonePen = false, zoneLast = null;
  // the eraser: a brush (diameter in particle diameters) that removes every pick / suggestion it passes over
  let brush = false, brushAt = null, brushing = false, brushN = 0;
  const editable0 = () => S && !submitting && !['queued', 'running'].includes(S.status);
  const sized = () => S && S.settings.diameter_a > 0, measuring = () => editable0() && (!sized() || resizeReq);
  const key = `celeris-mp-${job}`;
  const ls = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } };
  let lp = +(ls('celeris-lowpass') ?? 20); if (!(lp >= 0)) lp = 20;
  let mdc = null;                                          // the grey-level controls (web/micdisplay.js)
  let brushD = +(ls('celeris-mp-brush') ?? 2); if (!(brushD > 0)) brushD = 2;
  const editable = () => S && !submitting && !['queued', 'running'].includes(S.status);

  // ------------------------------------------------------------------ geometry: A <-> binned image pixels
  // raw_png bins by an integer factor f (pixel i holds micrograph pixels i*f .. i*f+f-1); xy_a = micrograph pixel * apix
  const toImg = (xa) => (xa / M.apix + 0.5) / M.bin;
  const toA = (u) => Math.round((u * M.bin - 0.5) * M.apix * 10) / 10;
  const rImg = () => 0.5 * S.settings.diameter_a / (M.apix * M.bin);
  const near = (a, b, d) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 < d * d;

  // zones left out (manualpick.zone_mask / in_zones): the density maps bilinear on cells 4 x finer, over the limits,
  // grown by a disk of one diameter; then the painted strokes in order (+1 excludes, -1 frees)
  const FINE = 4, GROW = 1.0;
  let zcache = null;
  const zoneCells = () => {
    const z = M && M.suggest && M.suggest.zones;
    if (!z) return null;
    const key = `${M.stem}|${zPow}|${zMean}|${zCarbon}|${zJunk}`;
    if (zcache && zcache.key === key) return zcache;
    const [H0, W0] = z.shape, h = H0 * FINE, w = W0 * FINE, raw = new Uint8Array(h * w), bad = new Uint8Array(h * w);
    const ax = (n0, n) => { const i0 = new Int32Array(n), i1 = new Int32Array(n), t = new Float32Array(n);
      for (let k = 0; k < n; k++) { const u = Math.min(n0 - 1, Math.max(0, (k + 0.5) / FINE - 0.5)), a = Math.floor(u); i0[k] = a; i1[k] = Math.min(a + 1, n0 - 1); t[k] = u - a; }
      return [i0, i1, t]; };
    const [y0, y1, wy] = ax(H0, h), [x0, x1, wx] = ax(W0, w);
    const bil = (a, y, x) => { const r0 = y0[y] * W0, r1 = y1[y] * W0, u = wx[x], v = wy[y];
      return (a[r0 + x0[x]] * (1 - u) + a[r0 + x1[x]] * u) * (1 - v) + (a[r1 + x0[x]] * (1 - u) + a[r1 + x1[x]] * u) * v; };
    const tD = zPow === null ? null : Math.max(zPow, z.floor || 0);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
      raw[y * w + x] = (tD !== null && bil(z.dark_z, y, x) > tD) || (zMean !== null && bil(z.mean_z, y, x) > zMean)
        || (zCarbon && z.carbon && z.carbon[Math.floor(y / FINE) * W0 + Math.floor(x / FINE)]) ? 1 : 0;
    const r = Math.round(GROW * 2 * FINE), disk = [];
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) if (dy * dy + dx * dx <= r * r) disk.push([dy, dx]);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (!raw[y * w + x]) continue;
      // inside a zone only its edge cells need stamping
      if (y > 0 && y < h - 1 && x > 0 && x < w - 1 && raw[(y - 1) * w + x] && raw[(y + 1) * w + x] && raw[y * w + x - 1] && raw[y * w + x + 1]) { bad[y * w + x] = 1; continue; }
      for (const [dy, dx] of disk) { const yy = y + dy, xx = x + dx; if (yy >= 0 && yy < h && xx >= 0 && xx < w) bad[yy * w + xx] = 1; }
    }
    if (zJunk && z.junk) for (const i of z.junk) if (i < h * w) bad[i] = 1;      // the network's junk, not grown
    return (zcache = {key, h, w, cell: z.cell_a / FINE, bad});
  };
  const inZone = q => {
    let out = false;
    const zc = zoneCells();
    if (zc) out = !!zc.bad[Math.min(zc.h - 1, Math.max(0, Math.floor(q[1] / zc.cell))) * zc.w + Math.min(zc.w - 1, Math.max(0, Math.floor(q[0] / zc.cell)))];
    for (const z of (M.zones || [])) if ((q[0] - z[0]) ** 2 + (q[1] - z[1]) ** 2 < z[2] * z[2]) out = z[3] > 0;
    return out;
  };
  // the suggestions shown: above the threshold, past the contamination filters, not removed, not on one of your picks
  const visibleSuggestions = () => {
    if (!M || M.state !== 'suggested' || !M.suggest) return [];
    const D = S.settings.diameter_a, rej = M.rejected, pk = M.picks, md = S.settings.min_dist_frac * D, out = [];
    const g = M.suggest, off = new Set(S.off || []);
    for (let i = 0; i < g.xy.length; i++) {
      if (!g.ok[i] || g.score[i] < th || (g.template && off.has(g.template[i]))) continue;
      if (g.power && ((pLo !== null && g.power[i] < pLo) || (pHi !== null && g.power[i] > pHi))) continue;
      if (inZone(g.xy[i])) continue;
      const q = g.xy[i];
      if (rej.some(r => near(r, q, 0.3 * D)) || pk.some(p => near(p, q, md))) continue;
      out.push(q);
    }
    return out;
  };

  // ------------------------------------------------------------------ drawing
  const cv = Q('#pk-c');
  const g = cv.getContext('2d');
  const base = document.createElement('canvas');          // the filtered, stretched micrograph at its binned size
  let img = null, view = null, hover = null;
  // the Denoise job of these micrographs (denoise_api.py, web/denoiseui.js): its picture on the same pixels
  // (denoise.preview_array), switched with D or the Denoised box; not low-passed. The box is offered only when the
  // server says it knows Denoise jobs (an older one sent the raw picture for denoised=1); without a Denoise job,
  // ticking it (or D) starts one, and the micrograph on screen turns denoised by itself once its picture exists.
  let dn = ls('celeris-denoised') === '1', dnHas = false;
  const dnSrc = () => (dz && dz.state() && dz.state().src) || '';      // the job whose picture it is (quick, then full)
  const picUrl = (stem, d) => wp(`/api/project/micraw.png?job=${enc(job)}&stem=${enc(stem)}${d ? '&denoised=1&src=' + enc(dnSrc()) : ''}`);
  // the other picture of the micrograph shown, in place: zoom and pan kept (a micrograph not denoised keeps its picture)
  const swapPic = stem => {
    const want = dn && dnHas, im = new Image();
    if (!!(img && img._dn) === want && img && img._stem === stem && (!want || img._src === dnSrc())) return;
    const src = dnSrc();
    im.onload = () => { if (!S || !S.mics[idx] || S.mics[idx].stem !== stem || want !== (dn && dnHas) || (want && src !== dnSrc())) return; img = im; img._dn = want; img._stem = stem; img._src = src; process(); draw(); };
    CelerisMicImg.show(im, picUrl(stem, want), 'picker-swap');
  };
  const dz = window.CelerisDenoise ? CelerisDenoise.control({job, api, el: Q('#pk-dnz'),
    on: () => dn && !!(dz && dz.state() && dz.state().job),     // (the box's own rule: ticked here only with a Denoise job)
    onState: (st, d) => {
      Q('#pk-dnl').hidden = !d.show; Q('#pk-dn').checked = dn && !!(st && st.job);    // (ticked elsewhere: no job started here)
      const row = S && S.mics[idx];
      dnHas = d.has && !!row;
      if (row && img && img._stem === row.stem && (!!img._dn !== (dn && dnHas) || (img._dn && img._src !== dnSrc()))) swapPic(row.stem);
    }}) : null;
  const process = () => {
    if (!img || !M) return;
    const W = img.naturalWidth, H = img.naturalHeight;
    const px = M.apix * M.bin, sigma = lp && !img._dn ? 0.1874 * lp / px : 0;           // Gaussian: half amplitude at lp
    // grey levels, flattening, invert: the shared display (web/micdisplay.js; the Levels / Flatten / Invert row)
    const r = CelerisMicDisplay.draw(base, img, {width: W, height: H, sigma, flatPx: CelerisMicDisplay.flatSigma(px, (S && S.settings.diameter_a) || 0)});
    if (mdc) mdc.update(r);
  };
  // canvas size: the column width, at most 72 % of the window height and - not below half of it - what leaves the bars
  // under the micrograph (Prev / Next / Accept, the eraser) inside the window on the page's first screen
  const fit = () => {
    if (!img) return;
    const W = img.naturalWidth, H = img.naturalHeight;
    const pv = Q('.pk-view'), main = el.closest('#main');
    const top = cv.getBoundingClientRect().top + (main ? main.scrollTop : 0) + window.scrollY;
    const below = [...pv.children].filter(c => c !== cv && !/absolute|fixed/.test(getComputedStyle(c).position)).reduce((h, c) => h + c.offsetHeight, 0);
    const cw = pv.clientWidth || 800, ch = pkCanvasHeight(window.innerHeight, top, below);
    const s = Math.min(cw / W, ch / H), dpr = window.devicePixelRatio || 1;
    cv.style.width = `${Math.round(W * s)}px`; cv.style.height = `${Math.round(H * s)}px`;
    cv.width = Math.round(W * s * dpr); cv.height = Math.round(H * s * dpr);
    if (!view || view.W !== W || view.H !== H) view = {W, H, z: 1, ox: 0, oy: 0};
    view.k = cv.width / W;                                 // canvas px per image px at zoom 1
  };
  const scale = () => view.k * view.z;
  const clampView = () => {
    const vw = view.W / view.z, vh = view.H / view.z;
    view.ox = Math.min(Math.max(view.ox, 0), view.W - vw); view.oy = Math.min(Math.max(view.oy, 0), view.H - vh);
  };
  // the micrograph tools (web/mictools.js): measure, scale bar, save image; this page's own zoom (wheel, drag, + − 0)
  const MT = window.CelerisMicTools ? CelerisMicTools.attach({el: cv, key: () => (M ? job + ':' + M.stem : ''), name: () => [job, M ? M.stem : ''],
    map: () => (M && view && img ? CelerisMicTools.viewMap(view, M.apix, M.bin) : null),
    zoom: CelerisMicTools.viewZoom(cv, () => view, () => clampView(), () => draw()),
    full: () => (M ? {job, stem: M.stem, lowpass: lp} : null)}) : null;
  let MV = null;
  const draw = () => {
    if (!img || !M || !view) return;
    const s = scale(), dpr = window.devicePixelRatio || 1;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = '#111'; g.fillRect(0, 0, cv.width, cv.height);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    g.setTransform(s, 0, 0, s, -view.ox * s, -view.oy * s);
    g.drawImage(base, 0, 0);
    const lw = Math.max(1.2, 1.6 * dpr) / s;
    if (sizing && sizing.c) {                           // the sizing circle, its centre and its diameter
      const [x0, y0] = sizing.c, rr = szR(), fs = 15 * dpr / s, c = 4 * dpr / s;
      g.strokeStyle = css('--you'); g.lineWidth = lw * 1.4; g.beginPath(); g.arc(x0, y0, rr, 0, 2 * Math.PI);
      g.moveTo(x0 - c, y0); g.lineTo(x0 + c, y0); g.moveTo(x0, y0 - c); g.lineTo(x0, y0 + c); g.stroke();
      const t = Math.round(sizing.d) + ' Å', tx = x0 + rr + fs / 2, ty = y0 + fs / 3;
      g.font = `600 ${fs}px sans-serif`; g.lineWidth = fs / 4; g.strokeStyle = 'rgba(0,0,0,.75)'; g.fillStyle = css('--you');
      g.strokeText(t, tx, ty); g.fillText(t, tx, ty);
    }
    drawLoupe();
    // the traced membranes of a Pick job of these micrographs, read only (web/membraneview.js): each hand pick's
    // signed distance from its membrane
    if (MV && M) MV.draw(g, {toPx: q => [toImg(q[0]), toImg(q[1])], k: 1 / (M.apix * M.bin), u: (window.devicePixelRatio || 1) / s});
    if (!show || !sized()) return;
    const r = rImg();
    drawZones(s);
    // the shared pick look (pickstyle.js): your picks in the chosen colour, suggestions in a second one, both over a
    // dark outline; u = image pixels per CSS pixel
    const PS = CelerisPickStyle.picks, u = dpr / s;
    const ring = (pts, col, mult = 1, dash = null) => {
      if (!pts.length) return;
      g.beginPath();
      pts.forEach(q => { const x = toImg(q[0]), y = toImg(q[1]); g.moveTo(x + r, y); g.arc(x, y, r, 0, 2 * Math.PI); });
      PS.stroke(g, u, {color: col, mult, dash});
    };
    if (M.output && M.state !== 'reviewed' && M.state !== 'suggested') ring(M.output, css('--good'));
    ring(addedShown(), css('--good'));                   // a micrograph you picked: what the trained picker added
    ring(visibleSuggestions(), PS.alt());
    ring(M.picks.filter(p => p[2] === 0), PS.get().color, 1.3);
    ring(M.picks.filter(p => p[2] !== 0), PS.get().color, 1.3, [5, 3]);
    if (M.rejected.length) {                              // removed suggestions: small crosses
      g.beginPath();
      const c = r * 0.3;
      M.rejected.forEach(q => { const x = toImg(q[0]), y = toImg(q[1]); g.moveTo(x - c, y - c); g.lineTo(x + c, y + c); g.moveTo(x + c, y - c); g.lineTo(x - c, y + c); });
      PS.stroke(g, u, {color: css('--bad')});
    }
    if (hover && !brush && !zonePen) { g.strokeStyle = '#fff'; g.lineWidth = lw * 2; g.beginPath(); g.arc(toImg(hover[0]), toImg(hover[1]), r * 1.12, 0, 2 * Math.PI); g.stroke(); }
    if ((brush || zonePen) && brushAt) {
      g.strokeStyle = zonePen ? css('--serious') : css('--bad'); g.lineWidth = lw * 1.5; g.setLineDash([6 / s, 4 / s]); g.beginPath();
      g.arc(brushAt[0], brushAt[1], brushR(), 0, 2 * Math.PI); g.stroke(); g.setLineDash([]);
      g.fillStyle = 'rgba(255,80,80,.10)'; g.fill();
    }
  };

  const zoneCanvas = document.createElement('canvas');
  const drawZones = s => {                                  // zones: red shade over the micrograph
    const zc = zoneCells(), zs = M.zones || [];
    if (!zc && !zs.length) return;
    zoneCanvas.width = view.W; zoneCanvas.height = view.H;
    const z = zoneCanvas.getContext('2d'), k = 1 / (M.apix * M.bin);
    z.clearRect(0, 0, view.W, view.H); z.fillStyle = '#ff3b3b';
    if (zc) for (let y = 0; y < zc.h; y++) for (let x = 0; x < zc.w; x++)
      if (zc.bad[y * zc.w + x]) z.fillRect(x * zc.cell * k, y * zc.cell * k, zc.cell * k + 0.5, zc.cell * k + 0.5);
    zs.forEach(q => {
      z.globalCompositeOperation = q[3] > 0 ? 'source-over' : 'destination-out';
      z.beginPath(); z.arc(toImg(q[0]), toImg(q[1]), q[2] * k, 0, 2 * Math.PI); z.fill();
    });
    z.globalCompositeOperation = 'source-over';
    g.globalAlpha = 0.22; g.drawImage(zoneCanvas, 0, 0); g.globalAlpha = 1;
  };
  // ------------------------------------------------------------------ pointer: click to pick / remove, drag to pan, wheel to zoom
  const imgAt = ev => {
    const b = cv.getBoundingClientRect(), dpr = cv.width / b.width;
    return [view.ox + (ev.clientX - b.left) * dpr / scale(), view.oy + (ev.clientY - b.top) * dpr / scale()];
  };
  if (window.CelerisMembranes && window.CelerisMemGeom) {
    MV = CelerisMembranes.attach({api, job: () => job, stem: () => (M ? M.stem : ''), host: Q('#pk-mem'), readonly: true,
      redraw: () => draw(), canvas: cv, toA: ev => { if (!M || !view) return null; const p = imgAt(ev); return [toA(p[0]), toA(p[1])]; },
      picks: () => (M ? M.picks.map(p => [p[0], p[1], 1]) : []),
      onChange: () => { const c = Q('#pk-memc'); if (c) c.hidden = !MV.has(); }});
  }
  // a reviewed micrograph after Pick all: the learned picks the run added beside yours (M.added), less those you have
  // removed or picked over since (the run's own rules: manualpick.merge_picks)
  const addedShown = () => {
    if (!M || !S || M.state !== 'reviewed' || !M.added || !M.added.length) return [];
    const d = S.settings.diameter_a, rm = (S.settings.match_frac || 0.3) * d, rp = (S.settings.own_frac || Math.max(S.settings.min_dist_frac, 0.5)) * d;
    const near = (q, list, r) => list.some(p => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < r * r);
    return M.added.filter(q => !near(q, M.rejected, rm) && !near(q, M.picks, rp));
  };
  const hitAt = (u, v) => {                                // the nearest pick / suggestion under the pointer
    const r = rImg() * 0.8, cand = [];
    M.picks.forEach((p, i) => cand.push(['pick', i, p]));
    addedShown().forEach(q => cand.push(['add', -1, q]));
    visibleSuggestions().forEach(q => cand.push(['sug', -1, q]));
    if (M.output && M.state !== 'reviewed' && M.state !== 'suggested') M.output.forEach((q, i) => cand.push(['out', i, q]));
    let best = null, bd = r * r;
    cand.forEach(c => { const d = (toImg(c[2][0]) - u) ** 2 + (toImg(c[2][1]) - v) ** 2; if (d < bd) { bd = d; best = c; } });
    return best;
  };
  const snapshot = () => { undo.push(JSON.stringify({picks: M.picks, rejected: M.rejected, state: M.state, zones: M.zones || [], output: M.output || null})); if (undo.length > 200) undo.shift(); };
  const edited = () => { mark(); Q('#pk-saved').textContent = 'saving…'; clearTimeout(saveTimer); saveTimer = setTimeout(save, 350); refreshCounts(); draw(); };
  const onClick = (u, v) => {
    if (!editable()) return err('Pick all is running: the picks can change when it has finished.');
    if (u < 0 || v < 0 || u > view.W || v > view.H) return;
    const h = hitAt(u, v);
    snapshot();
    clickEdit(M, h && [h[0], h[2]], [toA(u), toA(v)]);
    hover = null; edited();
  };
  const brushR = () => rImg() * brushD;
  const eraseAt = (u, v) => {                              // every pick / suggestion under the brush: removed
    const R2 = brushR() ** 2, inB = q => (toImg(q[0]) - u) ** 2 + (toImg(q[1]) - v) ** 2 < R2;
    let n = 0;
    if (M.output && M.state !== 'reviewed' && M.state !== 'suggested') {    // a Pick all result: it becomes yours
      if (!M.output.some(inB)) return 0;
      adoptOutput(M);
    }
    const sug = visibleSuggestions().concat(addedShown()).filter(inB), keep = [];
    M.picks.forEach(p => { if (inB(p)) { n++; if (p[2] !== 0) M.rejected.push([p[0], p[1]]); } else keep.push(p); });
    M.picks = keep;
    sug.forEach(q => { M.rejected.push([q[0], q[1]]); n++; });      // removed suggestions teach what to reject
    return n;
  };
  const paintZone = (p, sign) => {                          // a stroke: circles a third of the brush apart
    const R = brushR() * M.apix * M.bin, q = [toA(p[0]), toA(p[1])];
    if (zoneLast && zoneLast[2] === sign && (q[0] - zoneLast[0]) ** 2 + (q[1] - zoneLast[1]) ** 2 < (R / 3) ** 2) return;
    M.zones = (M.zones || []).concat([[q[0], q[1], Math.round(R * 10) / 10, sign]]);
    zoneLast = [q[0], q[1], sign]; brushN++;
  };
  const setZonePen = on => {
    zonePen = on; brushAt = null; if (on && brush) setBrush(false);
    Q('#pk-zone').classList.toggle('pk-zone-on', zonePen); Q('#pk-zone').textContent = zonePen ? 'Zone pen on (Z)' : 'Zone pen (Z)'; draw();
  };
  const setBrush = on => {
    if (on && zonePen) setZonePen(false);
    brush = on; brushAt = null; Q('#pk-brush').classList.toggle('pk-brush-on', brush);
    Q('#pk-brush').textContent = brush ? 'Eraser on (E)' : 'Eraser (E)'; draw();
  };
  let down = null;
  const szR = () => sizing.d / 2 / (M.apix * M.bin);                     // the circle's radius in image px
  const clampD = d => Math.max(10, Math.min(5000, Math.round(d)));
  const tolImg = () => { const b = cv.getBoundingClientRect(); return 9 * (cv.width / b.width) / scale(); };
  const newSizing = () => { sizing = {c: null, d: S.settings.diameter_a || 150, mode: null}; };
  // the canvas shows the micrograph the state (M) belongs to: not while the next one's picture still loads - a
  // click on the picture of the last one would be a pick on the next
  const shown = () => !!(M && img && img._stem === M.stem);
  cv.addEventListener('pointerdown', ev => {
    if (!view || !shown()) return; cv.setPointerCapture(ev.pointerId);
    if (measuring()) {                                   // sizing: click a centre, drag the edge, drag inside to move
      if (!M) return;
      if (!sizing) newSizing();
      const p = imgAt(ev);
      if (sizing.c) {
        const dd = Math.hypot(p[0] - sizing.c[0], p[1] - sizing.c[1]), r = szR();
        if (Math.abs(dd - r) < tolImg()) { sizing.mode = 'resize'; return; }
        if (dd < r) { sizing.mode = 'move'; sizing.off = [p[0] - sizing.c[0], p[1] - sizing.c[1]]; return; }
      }
      sizing.c = p; sizing.p0 = p; sizing.mode = 'new'; draw(); renderSize();
      return;
    }
    if (zonePen && M && sized() && (ev.button === 0 || ev.button === 2)) {
      if (!editable()) return err('Pick all is running: the zones can change when it has finished.');
      snapshot(); brushing = true; brushN = 0; zoneLast = null;
      const p = imgAt(ev); brushAt = p; paintZone(p, ev.altKey || ev.button === 2 ? -1 : 1); draw();
      return;
    }
    if (brush && ev.button === 0 && M && sized()) {
      if (!editable()) return err('Pick all is running: the picks can change when it has finished.');
      snapshot(); brushing = true; brushAt = imgAt(ev); brushN = eraseAt(...brushAt); draw();
      return;
    }
    down = {x: ev.clientX, y: ev.clientY, ox: view.ox, oy: view.oy, moved: false};
  });
  cv.addEventListener('pointermove', ev => {
    if (!view || !M) return;
    if (sizing && sizing.mode) {
      const p = imgAt(ev);
      if (sizing.mode === 'move') sizing.c = [p[0] - sizing.off[0], p[1] - sizing.off[1]];
      else if (sizing.mode === 'resize' || Math.hypot(p[0] - sizing.p0[0], p[1] - sizing.p0[1]) > tolImg()) {
        sizing.mode = 'resize'; sizing.d = clampD(2 * Math.hypot(p[0] - sizing.c[0], p[1] - sizing.c[1]) * M.apix * M.bin);
      }
      draw(); renderSize(); return;
    }
    if (measuring()) {
      if (sizing && sizing.c) { const p = imgAt(ev), dd = Math.hypot(p[0] - sizing.c[0], p[1] - sizing.c[1]);
        cv.style.cursor = Math.abs(dd - szR()) < tolImg() ? 'nwse-resize' : dd < szR() ? 'move' : ''; }
      return;
    }
    cv.style.cursor = '';
    if (zonePen && !down) {
      brushAt = imgAt(ev);
      if (brushing) paintZone(brushAt, ev.altKey || (ev.buttons & 2) ? -1 : 1);
      draw(); return;
    }
    if (brush && !down) {
      brushAt = imgAt(ev);
      if (brushing) brushN += eraseAt(...brushAt);
      draw(); return;
    }
    if (down) {
      const dx = ev.clientX - down.x, dy = ev.clientY - down.y;
      if (Math.hypot(dx, dy) > 4) down.moved = true;
      if (down.moved && view.z > 1) {
        const b = cv.getBoundingClientRect(), k = cv.width / b.width / scale();
        view.ox = down.ox - dx * k; view.oy = down.oy - dy * k; clampView(); cv.classList.add('drag'); draw();
      }
      return;
    }
    const [u, v] = imgAt(ev), h = hitAt(u, v), q = h ? h[2] : null;
    if (q !== hover) { hover = q; cv.classList.toggle('hit', !!q); draw(); }
  });
  cv.addEventListener('pointerup', async ev => {
    if (sizing && sizing.mode) { sizing.mode = null; renderSize(); return; }
    if (brushing) { brushing = false; if (brushN) edited(); else undo.pop(); brushN = 0; return; }
    if (!down) return;
    const moved = down.moved; down = null; cv.classList.remove('drag');
    if (!moved && ev.button === 0) onClick(...imgAt(ev));
  });
  cv.addEventListener('pointerleave', () => { if (hover || brushAt) { hover = null; if (!brushing) brushAt = null; draw(); } });
  cv.addEventListener('wheel', ev => {
    if (!view) return;
    ev.preventDefault();
    if ((brush || zonePen) && ev.shiftKey) {                // Shift + wheel: the eraser's / zone pen's size
      brushD = Math.min(8, Math.max(0.5, brushD * (ev.deltaY < 0 ? 1.15 : 0.87)));
      Q('#pk-brs').value = brushD; ls('celeris-mp-brush', brushD.toFixed(2)); draw(); return;
    }
    const [u, v] = imgAt(ev), z = Math.min(8, Math.max(1, view.z * (ev.deltaY < 0 ? 1.25 : 0.8)));
    view.ox = u - (u - view.ox) * view.z / z; view.oy = v - (v - view.oy) * view.z / z; view.z = z; clampView(); draw();
  }, {passive: false});
  cv.addEventListener('contextmenu', ev => ev.preventDefault());       // right-drag with the zone pen frees
  const onResize = () => { fit(); draw(); };
  window.addEventListener('resize', onResize);

  // ------------------------------------------------------------------ particle size: circle, magnifier, slider
  const drawLoupe = () => {
    const c = Q('#pk-loupe');
    if (!c || !measuring()) return;
    const x = c.getContext('2d'), W = c.width;
    x.fillStyle = '#000'; x.fillRect(0, 0, W, W);
    if (!sizing || !sizing.c || !base.width || !M) {
      x.fillStyle = css('--ink3'); x.font = '22px sans-serif'; x.textAlign = 'center';
      x.fillText('Click the centre of a particle', W / 2, W / 2); x.textAlign = 'start'; return;
    }
    const r = szR(), span = Math.max(4 * r, 12), k = W / span;
    x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high';
    x.drawImage(base, sizing.c[0] - span / 2, sizing.c[1] - span / 2, span, span, 0, 0, W, W);
    x.strokeStyle = css('--you'); x.lineWidth = 3; x.beginPath(); x.arc(W / 2, W / 2, r * k, 0, 2 * Math.PI); x.stroke();
    x.lineWidth = 1.5; x.setLineDash([6, 6]); x.strokeStyle = 'rgba(255,255,255,.45)';
    x.beginPath(); x.moveTo(W / 2, 0); x.lineTo(W / 2, W); x.moveTo(0, W / 2); x.lineTo(W, W / 2); x.stroke(); x.setLineDash([]);
    const t = Math.round(sizing.d) + ' Å';
    x.font = '600 24px sans-serif'; x.lineWidth = 5; x.strokeStyle = 'rgba(0,0,0,.8)'; x.fillStyle = css('--you');
    x.strokeText(t, 12, W - 14); x.fillText(t, 12, W - 14);
  };
  const renderSize = () => {
    const card = Q('#pk-size'), on = measuring();
    card.style.display = on ? '' : 'none';
    if (!on) return;
    if (!sizing) newSizing();
    const d = Math.round(sizing.d), sl = Q('#pk-szs');
    sl.max = Math.max(600, 2 * d); sl.value = d;
    if (document.activeElement !== Q('#pk-szn')) Q('#pk-szn').value = d;
    Q('#pk-szv').textContent = `${d} Å`;
    Q('#pk-szx').style.display = sized() ? '' : 'none';
    Q('#pk-szok').textContent = sized() && d === S.settings.diameter_a ? 'Keep this size' : `Use ${d} Å`;
    Q('#pk-szh').innerHTML = `<b style="color:var(--you)">Click the centre of a particle</b>, then drag the circle's edge (or use the slider) until it just encloses the particle; drag inside the circle to move it. Zoom with the wheel. <kbd>[</kbd> <kbd>]</kbd> smaller / larger, <kbd>Enter</kbd> uses it.`
      + (S.version ? '<br><span style="color:var(--you)">A new size drops the templates (they are made at the particle\'s size): train again afterwards. Your picks stay.</span>' : '');
    drawLoupe();
  };
  const setSize = d => { if (!sizing) newSizing(); sizing.d = clampD(d); renderSize(); draw(); };
  const applySize = async () => {
    if (!sizing) return;
    const d = clampD(sizing.d);
    if (sized() && d === S.settings.diameter_a) return cancelSize();
    err('');
    try { await api(BASE + '/settings', {job, diameter_a: d}); } catch (e) { return err(e.message); }
    sizing = null; resizeReq = false;
    await loadState(); render();
  };
  const cancelSize = () => { if (!sized()) return; sizing = null; resizeReq = false; renderSize(); renderKpi(); renderNext(); draw(); };
  Q('#pk-szs').oninput = e => setSize(+e.target.value);
  Q('#pk-szn').onchange = e => setSize(+e.target.value);
  Q('#pk-szok').onclick = applySize;
  Q('#pk-szx').onclick = cancelSize;

  // ------------------------------------------------------------------ server
  const busy = (t) => { const b = Q('#pk-busy'); b.textContent = t || ''; b.classList.toggle('on', !!t); };
  const err = (t) => { Q('#pk-err').textContent = t || ''; };
  // What is saved is every micrograph that was EDITED (sq.mark(M)), not the one shown when the save runs: a click
  // made while the next micrograph loads belongs to the one still on the canvas. Each save carries this page's id and a
  // running number, so the server drops one that arrives after a newer one of the same page (the beacon sent when
  // the page goes away, overtaking an autosave still on its way).
  let saveNo = 0;
  const pageId = Math.random().toString(36).slice(2) + Date.now().toString(36);
  const payload = m => ({job, stem: m.stem, picks: m.picks, rejected: m.rejected, state: m.state, zones: m.zones || [], page: pageId, seq: ++saveNo});
  const mark = () => { if (M) sq.mark(M); };
  const sq = saveQueue(async m => {                        // (saveQueue: one save at a time)
    if (!m) return;
    try {
      await api(BASE + '/picks', payload(m));
      if (M === m) Q('#pk-saved').textContent = 'saved';
      if (S) S.edited_after_run = S.status === 'finished';
    } catch (e) { Q('#pk-saved').textContent = 'not saved: ' + e.message; throw e; }
  });
  const save = () => { clearTimeout(saveTimer); return sq.flush(); };     // true: everything is saved
  const flushBeacon = () => {                              // the page goes away: the last edits still reach the server
    try { sq.waiting().forEach(m => { if (m) navigator.sendBeacon(wp(BASE + '/picks'), new Blob([JSON.stringify(payload(m))], {type: 'application/json'})); }); sq.clear(); } catch (e) {}
  };
  const loadState = async () => {
    S = await api(`${BASE}/state?job=${enc(job)}`);
    if (th === null || S.threshold !== null && Math.abs((S.threshold ?? 0) - (th ?? 0)) > 1e-6 && !thDragging) th = S.threshold;
    if (!thDragging) { pLo = S.power_lo ?? null; pHi = S.power_hi ?? null; zPow = S.zone_dark ?? null; zMean = S.zone_mean ?? null; zCarbon = S.zone_carbon ?? true; zJunk = S.zone_junk ?? true; }
    return S;
  };
  let loadSeq = 0;
  // stars (web/stars.js): ★ or * on the micrograph (S is Suggest more here); a ★ before starred names in the list
  const starH = window.CelerisStars ? CelerisStars.attach({host: Q('.pk-view'), stem: () => S && S.mics[idx] ? S.mics[idx].stem : '', job, noS: true, onChange: () => renderList()}) : null;
  const open = async (i, opts = {}) => {
    if (!S || !S.mics.length) return;
    if (!(await save())) return;   // the save failed ("not saved: …" is shown): stay, the edit lives only in this page
    idx = Math.max(0, Math.min(S.mics.length - 1, i));
    const row = S.mics[idx], seq = ++loadSeq;
    if (starH) starH.update();
    ls(key, row.stem);
    Q('#pk-nav').value = idx + 1;
    Q('#pk-stem').textContent = `${idx + 1} of ${S.mics.length} · ${row.stem}`;
    let m;
    try { m = await api(`${BASE}/mic?job=${enc(job)}&stem=${enc(row.stem)}`); } catch (e) { return err(e.message); }
    if (seq !== loadSeq) return;
    M = m; undo = [];
    if (MV) MV.load(row.stem);
    if (M.state === 'suggested' && (!M.suggest || M.suggest.version !== S.version) && S.version && editable() && !opts.noRefresh) {
      busy('Picking this micrograph with the new templates…');      // suggestions of older templates: again, now
      try { await api(BASE + '/suggest', {job, stems: [row.stem]}); } catch (e) { err(e.message); }
      busy('');
      if (seq !== loadSeq) return;
      return open(idx, {noRefresh: true});
    }
    const im = new Image();
    const dst = dz && dz.state();                          // (a Denoise job with pictures: this one's, tried first)
    const rawPath = `/api/project/micraw.png?job=${enc(job)}&stem=${enc(row.stem)}`, rawU = wp(rawPath), dnU = picUrl(row.stem, true), useDn = dn && !!(dst && dst.shown);
    const srcAsked = dnSrc();
    dnHas = false;
    im.onload = () => { if (seq !== loadSeq) return; img = im; img._dn = (im.dataset.url || '').includes('denoised=1'); img._stem = row.stem; img._src = srcAsked; view = null; process(); fit(); draw();
      if (img._dn !== (dn && dnHas) || (img._dn && img._src !== dnSrc())) swapPic(row.stem); };     // (the state came first: the other picture)
    if (useDn) im.onerror = () => { im.onerror = null; CelerisMicImg.show(im, rawU, 'picker'); };    // (not denoised: itself)
    micNote(cv, job, row.stem, im, () => seq === loadSeq);
    CelerisMicImg.show(im, useDn ? dnU : rawU, 'picker');   // (web/micimg.js: the one stepped past cancelled, retried)
    const nxt = S.mics[idx + 1];                            // the next ones' pictures, ahead (here and the dashboard's)
    if (dz) dz.update(row.stem, nxt ? nxt.stem : '');       // (its denoised picture? the running job: this one first)
    const ahead = CelerisMicImg.around(S.mics.map(r => r.stem), idx, 12);
    CelerisMicImg.ahead(ahead.slice(0, 3).map(s => picUrl(s, false)), 'picker');
    if (ahead.length) CelerisMicImg.hint(wp(CelerisMicImg.hintUrl(job, ahead)), 'picker');
    if (img) draw();
    renderInfo(); renderList(); renderSide();
  };
  const refreshCounts = () => {
    if (!S || !M) return;
    const row = S.mics[idx];
    if (row && row.stem === M.stem) { row.picks = M.picks.length; row.rejected = M.rejected.length; row.state = M.state; }
    renderInfo(); renderKpi(); renderList(); renderNext(); renderFinish();
  };

  // ------------------------------------------------------------------ actions
  const train = async () => {
    if (!editable()) return;
    await save(); err('');
    busy('Training templates from your picks…');
    try {
      const info = await api(BASE + '/train', {job});
      th = info.threshold ?? th;
      busy('Picking the next micrographs with the templates…');
      const d = await api(BASE + '/suggest', {job, after: S.mics[idx].stem});
      await loadState();
      if (d.stems.length) { busy(''); return open(S.mics.findIndex(r => r.stem === d.stems[0])); }
    } catch (e) { err(e.message); }
    busy(''); await loadState(); render();
  };
  const suggestMore = async (stems) => {
    if (!editable()) return;
    await save(); err('');
    if (!S.version) return err('Train first: the templates come from your picks.');
    busy(stems ? 'Picking this micrograph with the templates…' : 'Picking the next micrographs with the templates…');
    try {
      if (stems && M && M.state !== 'suggested') {                 // a reviewed micrograph: its picks stay, suggestions added
        M.state = 'suggested'; mark(); await save();
      }
      const d = await api(BASE + '/suggest', stems ? {job, stems} : {job, after: S.mics[idx].stem});
      await loadState();
      busy('');
      if (!d.stems.length) { err('Every micrograph is reviewed or has suggestions already.'); return render(); }
      return open(S.mics.findIndex(r => r.stem === d.stems[0]), {noRefresh: true});
    } catch (e) { err(e.message); }
    busy('');
  };
  const accept = async () => {
    if (!M || !editable() || !shown()) return;
    if (M.state === 'suggested') {
      snapshot();
      M.picks = M.picks.concat(visibleSuggestions().map(q => [q[0], q[1], 1]));
      M.state = 'reviewed'; mark(); await save(); refreshCounts();
    }
    const n = S.mics.length;
    for (let k = 1; k <= n; k++) {                          // the next micrograph with suggestions to check
      const j = (idx + k) % n;
      if (S.mics[j].state === 'suggested') return open(j);
    }
    if (idx + 1 < n) open(idx + 1);
  };
  // the filters of the suggestions: lowest score (th), power range (pLo, pHi), carbon / thick-ice zones (zMean);
  // undefined keeps one, null: no limit
  const setRange = async (v, persist) => {
    if (v.th !== undefined) th = +v.th;
    if (v.pLo !== undefined) pLo = v.pLo;
    if (v.pHi !== undefined) pHi = v.pHi;
    if (v.zMean !== undefined) zMean = v.zMean;
    if (v.zPow !== undefined) zPow = v.zPow;
    if (v.zCarbon !== undefined) zCarbon = v.zCarbon;
    if (v.zJunk !== undefined) zJunk = v.zJunk;
    if (pLo !== null && pHi !== null && pLo >= pHi) { if (v.pHi !== undefined) pLo = Math.max(0, pHi - 0.02); else pHi = pLo + 0.02; }
    rangeText(); renderHist(); draw(); renderInfo();
    if (persist && editable()) {
      try { const d = await api(BASE + '/threshold', {job, threshold: th, power_lo: pLo, power_hi: pHi, zone_dark: zPow, zone_mean: zMean, zone_carbon: zCarbon, zone_junk: zJunk}); Object.assign(S, d); }
      catch (e) { err(e.message); }
    }
  };
  const setThreshold = (v, persist) => setRange({th: +v}, persist);
  const rangeText = () => {
    Q('#pk-thv').textContent = th === null ? '–' : (+th).toFixed(3);
    Q('#pk-plv').textContent = pLo === null ? 'none' : pLo.toFixed(2);
    Q('#pk-phv').textContent = pHi === null ? 'none' : pHi.toFixed(2);
    Q('#pk-zmv').textContent = zMean === null ? 'off' : zMean.toFixed(1);
    Q('#pk-zpv').textContent = zPow === null ? 'off' : zPow.toFixed(1);
    Q('#pk-zc').checked = zCarbon;
    Q('#pk-zj').checked = zJunk;
    if (!thDragging) {
      if (th !== null) Q('#pk-ths').value = th;
      Q('#pk-pl').value = pLo ?? 0; Q('#pk-ph').value = pHi ?? Q('#pk-ph').max; Q('#pk-zm').value = zMean ?? Q('#pk-zm').max; Q('#pk-zp').value = zPow ?? Q('#pk-zp').max;
    }
  };
  let rpm = null;                                           // "also on the micrographs I picked", when changed here
  const runAll = async mode => {
    err('');                                               // (finishRun: every pick saved first, and again before the run)
    let repick = true;
    try {
      const how = await finishRun({
        save,
        ask: async () => {
          await loadState();
          const mine = S.mics.filter(r => r.picks), nMine = mine.reduce((a, r) => a + r.picks, 0), nOff = (S.off || []).length;
          const todo = S.mics.filter(r => r.state === 'suggested').length;
          const repick_ = rpm ?? S.settings.repick_mine !== false;
          const msg = mode === 'manual'
            ? `Use your picks only: the job's output will be exactly your ${nMine.toLocaleString()} picks on ${mine.length} micrograph${mine.length === 1 ? '' : 's'}. Nothing is trained and nothing is picked with templates.${todo ? ` Suggestions you have not accepted (${todo} micrograph${todo === 1 ? '' : 's'} to check) are not included.` : ''}`
            : `Pick all ${S.mics.length} micrographs with the templates${nOff ? ` (${nOff} switched off)` : ''} at score ${(th ?? 0).toFixed(3)} and above, power ${pLo === null ? 'any' : pLo.toFixed(2)} to ${pHi === null ? 'any' : pHi.toFixed(2)}, outside the zones. `
              + (repick_ ? `On the ${mine.length} micrograph${mine.length === 1 ? '' : 's'} you picked, your picks stay as they are and the picker adds the particles you did not click; what you removed stays out.`
                : `The micrographs you picked or reviewed keep exactly your picks.`) + ' It runs through the queue.';
          repick = repick_;
          return confirm(msg);
        },
        before: async () => { if (mode !== 'manual') await setRange({}, true); },
        post: async () => {                                // no edit while the run is being queued: the server
          submitting = true;                               // would refuse its save (the job runs)
          try { await api(BASE + '/run', {job, picks_from: mode, repick_mine: repick}); } finally { submitting = false; }
        },
      });
      if (how === 'unsaved') return err('Your last picks could not be saved, so nothing was started. Check the connection and try again.');
      if (how !== 'started') return;
    } catch (e) { return err(e.message); }
    rpm = null;
    await loadState(); render(); poll();
  };
  const poll = () => {
    clearTimeout(pollTimer);
    if (!alive || !S || !['queued', 'running'].includes(S.status)) return;
    pollTimer = setTimeout(async () => {
      if (!check()) return;
      const was = S.status;
      try { await loadState(); } catch (e) {}
      renderSide(); renderNext();
      if (was !== S.status && !['queued', 'running'].includes(S.status)) open(idx);
      poll();
    }, 3000);
  };

  // ------------------------------------------------------------------ panels
  const mineOnly = () => !!S && S.settings.picks_from === 'manual';   // the last (or queued) run: the hand picks alone
  const step = () => {
    if (!S) return 0;
    if (['queued', 'running', 'finished'].includes(S.status)) return 4;
    const picks = S.mics.reduce((a, r) => a + r.picks, 0);
    return !sized() ? 1 : S.version ? 3 : picks >= 20 ? 2 : 1;
  };
  const renderSteps = () => {
    const k = step();
    Q('#pk-steps').innerHTML = ['Pick by hand', 'Train', 'Check suggestions', 'Finish'].map((t, i) =>
      { const skip = k === 4 && mineOnly() && (i === 1 || i === 2);      // your picks only: nothing trained or checked
        return `<span class="pk-step ${skip ? '' : i + 1 < k ? 'done' : i + 1 === k ? 'now' : ''}"${skip ? ' title="not used: the output is your picks only"' : ''}><b>${skip ? '–' : i + 1 < k ? '✓' : i + 1}</b>${t}</span>`; }).join('');
  };
  const renderNext = () => {
    renderSteps();
    if (!S) return;
    const rev = S.mics.filter(r => r.picks), picks = rev.reduce((a, r) => a + r.picks, 0);
    const todo = S.mics.filter(r => r.state === 'suggested').length;
    const changed = S.train && rev.length && picks !== S.train.picks;
    let t;
    if (measuring()) t = sized() ? `<b>Set the particle size again</b> (now ${S.settings.diameter_a} Å): click the centre of a particle and size the circle to it (panel on the right).`
      : '<b>First, set the particle size</b>: click the centre of a particle, then drag the circle\'s edge until it just encloses the particle — the magnifier on the right shows it close up. Then pick.';
    else if (sized() && S.train === null && S.version === 0 && picks >= 5 && S.mics.some(r => r.suggested)) t = `The particle size changed: <b>Train &amp; suggest (T)</b> again — your ${picks} picks stay.`;
    else if (S.status === 'queued') t = mineOnly() ? '<b>Your picks are queued</b> as the job\'s output: it takes a moment. The picks can change again when it has finished.'
      : '<b>Pick all is queued</b>: it starts when the GPU is free. The picks can change again when it has finished.';
    else if (S.status === 'running') t = mineOnly() ? '<b>Writing your picks…</b>' : '<b>Picking all micrographs…</b> Progress on the right.';
    else if (S.status === 'finished' && !S.edited_after_run) t = mineOnly()
      ? `<b>Done: the output is your ${(+(S.summary || {}).picks || 0).toLocaleString()} picks.</b> Make an <b>Extract</b> job from this job (New job → Extract) to cut the particles — or go on: pick more, or train the picker and <b>Pick all micrographs</b>.`
      : `<b>Done.</b> Green circles: what the trained picker picked — on the micrographs you picked, the particles it added beside your picks (click one to remove it). Make an <b>Extract</b> job from this job (New job → Extract) to cut the particles, or keep correcting and Pick all again.`;
    else if (!picks) t = `<b>Click on particles to pick them</b> — every particle you are sure of on this micrograph. Then either <b>Use my picks only</b>, or pick <b>20–50</b> on 2–3 micrographs and press <b>Train &amp; suggest</b> to have a picker find the rest.`;
    else if (!S.version) t = picks < 20 ? `${picks} picks on ${rev.length} micrograph${rev.length > 1 ? 's' : ''}. Go on picking: <b>Use my picks only</b> finishes with exactly these; with <b>~20–50</b> in all, <b>Train &amp; suggest (T)</b> has a picker find the rest.`
      : `${picks} picks on ${rev.length} micrographs: <b>Train &amp; suggest (T)</b> makes templates from your picks and picks the next ${S.settings.suggest} micrographs with them — or <b>Use my picks only</b> to finish with exactly these.`;
    else if (M && M.state === 'suggested') t = `<b>Check the suggestions</b>: click a wrong one to remove it, click a missed particle to add it, or move the <b>threshold</b> if many are wrong or missing. <b>Enter</b> keeps them and opens the next one${todo > 1 ? ` (${todo} to check)` : ''}.`;
    else if (todo) t = `${todo} micrograph${todo > 1 ? 's have' : ' has'} suggestions to check: press <b>Enter</b> to go there.`;
    else if (changed) t = `Your corrections are not in the templates yet: <b>Train &amp; suggest (T)</b> again — or, when the suggestions needed few corrections, <b>Pick all micrographs</b>.`;
    else t = `All suggestions checked. <b>Suggest more (S)</b> to check a few more, or <b>Pick all micrographs</b> when they need few corrections: your picks stay, and the picker adds what you did not click.`;
    Q('#pk-next').innerHTML = `<span>${t}</span>`;            // fixed height: the micrograph must not move under the pointer
    const bn = Q('#pk-fin .pk-banner'); if (bn) bn.style.display = S.status === 'finished' && S.edited_after_run ? '' : 'none';
  };
  const renderKpi = () => {
    if (!S) return;
    const rev = S.mics.filter(r => r.state === 'reviewed');
    const picks = S.mics.reduce((a, r) => a + r.picks, 0), todo = S.mics.filter(r => r.state === 'suggested').length;
    Q('#pk-kpi').innerHTML = [[picks, 'picks (train)'], [`${rev.length}<small style="font-size:12px;color:var(--ink3)"> / ${S.mics.length}</small>`, 'reviewed'], [todo, 'to check']]
      .map(([v, c]) => `<div><div class="v">${typeof v === 'number' ? v.toLocaleString() : v}</div><div class="c">${c}</div></div>`).join('');
    Q('#pk-diam').innerHTML = sized() ? `⌀ ${S.settings.diameter_a} Å${editable0() ? ` <button class="pk-link" id="pk-meas" title="set the particle size again">${resizeReq ? 'cancel' : 'change size'}</button>` : ''}` : '';
    const mb = Q('#pk-meas'); if (mb) mb.onclick = () => { if (resizeReq) return cancelSize(); resizeReq = true; newSizing(); renderKpi(); renderNext(); renderSize(); draw(); };
  };
  const renderInfo = () => {
    if (!M || !S) return;
    const sug = visibleSuggestions().length;
    const st = M.state === 'reviewed' ? 'picked by you' : M.state === 'suggested' ? 'suggestions to check' : M.output ? 'picked by Pick all' : 'not reviewed';
    Q('#pk-info').innerHTML = `${esc(st)} · <span style="color:var(--you)">${M.picks.length} yours</span>` + (M.state === 'suggested' ? ` · <span style="color:var(--data)">${sug} suggested</span>` : '')
      + (M.output && M.state !== 'reviewed' && M.state !== 'suggested' ? ` · <span style="color:var(--good)">${M.output.length} from Pick all</span>` : '')
      + (addedShown().length ? ` · <span style="color:var(--good)">${addedShown().length} added by the trained picker</span>` : '')
      + (M.rejected.length ? ` · <span style="color:var(--bad)">${M.rejected.length} removed</span>` : '') + (M.defocus_a ? ` · defocus ${(M.defocus_a / 10000).toFixed(2)} µm` : '');
    Q('#pk-accept').disabled = !editable();
    Q('#pk-accept').textContent = M.state === 'suggested' ? 'Accept & next ⏎' : 'Next to check ⏎';
  };
  const chip = r => r.state === 'reviewed' ? '<span class="pk-chip reviewed" title="picked by you: your picks stay as they are">✓ yours</span>' : r.state === 'suggested' ? `<span class="pk-chip ${r.stale ? 'stale' : 'suggested'}">${r.stale ? 'old' : 'check'}</span>`
    : r.output != null ? '<span class="pk-chip output">auto</span>' : '<span class="pk-chip">–</span>';
  const renderList = () => {
    if (!S) return;
    const ok = r => filter === 'all' || (filter === 'check' && r.state === 'suggested') || (filter === 'reviewed' && r.state === 'reviewed') || (filter === 'new' && !r.state);
    const rows = S.mics.map((r, i) => [r, i]).filter(([r]) => ok(r));
    Q('#pk-lcount').textContent = `${rows.length}`;
    Q('#pk-list').innerHTML = rows.map(([r, i]) => `<div class="pk-row ${i === idx ? 'on' : ''}" data-i="${i}" title="${esc(r.stem)}"><span class="n">${i + 1}</span><span class="st">${window.CelerisStars ? CelerisStars.mark(r.stem) : ''}${esc(r.stem)}</span>${chip(r)}<span class="n" ${r.state === 'reviewed' && r.output > r.picks ? `title="${r.picks} yours + ${r.output - r.picks} added by the trained picker"` : ''}>${r.state === 'reviewed' ? r.picks + (r.output > r.picks ? ` +${r.output - r.picks}` : '') : r.output ?? ''}</span></div>`).join('')
      || '<div class="pk-note">None.</div>';
    Q('#pk-list').querySelectorAll('.pk-row').forEach(e => e.onclick = () => open(+e.dataset.i));
    const on = Q('#pk-list .pk-row.on'), L = Q('#pk-list');      // within the list only: the page must not move under the pointer
    if (on && (on.offsetTop < L.scrollTop || on.offsetTop + on.offsetHeight > L.scrollTop + L.clientHeight)) L.scrollTop = on.offsetTop - L.clientHeight / 2;
    Q('#pk-filt').querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.f === filter));
  };
  let thDragging = false;
  const renderSide = () => {
    if (!S) return;
    renderKpi(); renderNext();
    const ed = editable(), tr = S.train;
    Q('#pk-train').disabled = !ed || !!S.busy; Q('#pk-more').disabled = !ed || !S.version; Q('#pk-this').disabled = !ed || !S.version;
    Q('#pk-train').textContent = S.version ? 'Train again & suggest (T)' : 'Train & suggest (T)';
    const off = new Set(S.off || []);
    const ntm = Q('#pk-ntm'); if (document.activeElement !== ntm) ntm.value = S.settings.templates; ntm.disabled = !ed;
    Q('#pk-tm').innerHTML = tr ? `<div class="pk-note">${tr.n} template${tr.n > 1 ? 's' : ''} from ${tr.picks} picks (${tr.accepted ?? 0} accepted suggestions) on ${tr.micrographs} micrograph${tr.micrographs > 1 ? 's' : ''} (${tr.seconds} s)${tr.missing ? `; ${tr.missing} of your picks look unlike any template` : ''}.</div>
      <div class="pk-tm">${tr.counts.map((c, k) => `<button type="button" class="pk-tmb ${off.has(k) ? 'off' : ''}" data-k="${k}" ${ed ? '' : 'disabled'}
          title="${off.has(k) ? 'switched off: its candidates are not picked. Click to use it again.' : 'click to switch this template off (e.g. it looks like ice, carbon or an edge)'}"><img src="${wp(`${BASE}/templates.png?job=${enc(job)}&k=${k}&v=${S.version}`)}" alt="template ${k + 1}"><span>${c} picks</span></button>`).join('')}</div>
      <div class="pk-note" style="margin-top:2px">Click a template to switch it off: what it finds is not picked, and its picks leave the next training.</div>`
      : '<div class="pk-note">Templates appear here after training: averages of your picks (clicked and accepted), centred and rotationally aligned (2D classes).</div>';
    if (S.junk) Q('#pk-tm').innerHTML += `<div class="pk-note" style="color:var(--you)">${S.junk.toLocaleString()} picks of switched-off templates are left out of training (negatives instead) · <button class="pk-link" id="pk-putback">put them back</button></div>`;
    const sOff = M && M.suggest && M.suggest.off, stale = !!(tr && sOff && [...off].sort().join() !== [...sOff].sort().join());
    if (stale) Q('#pk-tm').innerHTML += `<div class="pk-note" style="color:var(--you)">The templates on changed since this micrograph was matched: its switched-off templates' picks are only hidden. <b>This one (P)</b> matches it again with the templates on, so they find the particles there.</div>`;
    Q('#pk-this').classList.toggle('pk-stale', stale);
    const pb = Q('#pk-putback');
    if (pb) pb.onclick = async () => {
      try { const d = await api(BASE + '/putback', {job}); S.junk = d.junk; S.off = d.off; } catch (e) { return err(e.message); }
      renderSide(); renderInfo(); draw();
    };
    Q('#pk-tm').querySelectorAll('.pk-tmb').forEach(b => b.onclick = async () => {
      const k = +b.dataset.k, o = new Set(S.off || []);
      o.has(k) ? o.delete(k) : o.add(k);
      if (o.size >= tr.counts.length) return err('At least one template must stay on.');
      try { const d = await api(BASE + '/off', {job, off: [...o]}); S.off = d.off; S.junk = d.junk; } catch (e) { return err(e.message); }
      renderSide(); renderInfo(); draw();
    });
    Q('#pk-thr').style.display = S.version ? '' : 'none';
    if (S.version) {
      const sg = M && M.suggest ? M.suggest.score.filter((_, i) => M.suggest.ok[i]) : [];
      let top = th ?? 0; [...(tr ? tr.pos : []), ...(tr ? tr.neg : []), ...sg].forEach(v => { if (v > top) top = v; });
      const vals = [...(tr ? tr.pos : []), ...(tr ? tr.neg : [])];
      const lo = Math.max(0, Math.floor((Math.min(...vals, th ?? 1) - 0.08) * 20) / 20), hi = Math.min(1, Math.ceil((top + 0.03) * 20) / 20);
      const s0 = Q('#pk-ths'); s0.min = lo; s0.max = Math.max(hi, lo + 0.1);
      ['#pk-ths', '#pk-pl', '#pk-ph', '#pk-zm', '#pk-zp', '#pk-zc', '#pk-zj', '#pk-cal'].forEach(k => { Q(k).disabled = !ed; });
      const cal = S.calib;
      Q('#pk-cal').checked = S.calibrate !== false; Q('#pk-cal').disabled = !ed || !cal;
      Q('#pk-caln').textContent = cal
        ? `Fitted on ${cal.n} micrographs (${(cal.lo / 1e4).toFixed(2)}–${(cal.hi / 1e4).toFixed(2)} µm, r ${cal.r}): your picks' median score ${cal.b >= 0 ? '+' : '−'}${Math.abs(cal.b * 1e4).toFixed(3)} per µm.`
          + (M && M.suggest && M.suggest.scale && M.suggest.scale !== 1 ? ` Here × ${M.suggest.scale.toFixed(2)}.` : '')
        : 'Calibration to defocus: after a training on at least 8 micrographs with 5+ picks each, spanning 0.2 µm of defocus.';
      rangeText();
      renderHist();
    }
    renderFinish();
  };
  // finish: two ways - the hand picks alone, or the trained picker on every micrograph (also after every pick: the
  // first one makes "Use my picks only" possible)
  const renderFinish = () => {
    if (!S) return;
    const ed = editable();
    const p = S.progress || {}, mineMics = S.mics.filter(r => r.picks), nMine = mineMics.reduce((a, r) => a + r.picks, 0);
    let f;
    if (S.status === 'queued') f = `<div class="pk-note">${mineOnly() ? 'Queued: your picks become the output in a moment.' : 'Queued: it runs when the GPU is free.'}</div>`;
    else if (S.status === 'running') f = `<div class="pk-note">${mineOnly() ? 'Writing your picks' : 'Picking'}: ${p.movies_done ?? 0} of ${p.movies_to_do ?? S.mics.length} micrographs…</div><div class="pk-prog"><div style="width:${100 * (p.movies_done || 0) / (p.movies_to_do || S.mics.length)}%"></div></div>`;
    else f = finishHtml({status: S.status, summary: S.summary || {}, version: S.version, mics: S.mics.length, nMine, nMineMics: mineMics.length,
      ed, repick: rpm ?? S.settings.repick_mine !== false, mineOnly: mineOnly()});
    if (S.error && S.status !== 'finished') f += `<div class="pk-err">${esc(S.error)}</div>`;
    f = `<div class="pk-banner" style="display:${S.status === 'finished' && S.edited_after_run ? '' : 'none'}">You changed picks after the last run: finish again to update the job's output.</div>` + f;
    const fin = Q('#pk-fin');                               // written only when it changed: a render between the press
    if (fin._html !== f) { fin.innerHTML = f; fin._html = f; }   // and the release of a button replaced it, the click lost
    const rb = Q('#pk-run'); if (rb) rb.onclick = () => (S.version ? runAll('both') : train());
    const mb = Q('#pk-mine'); if (mb) mb.onclick = () => runAll('manual');
    const rp = Q('#pk-rpm'); if (rp) rp.onchange = () => { rpm = rp.checked; };
  };
  const renderHist = () => {
    const c = Q('#pk-hist'), tr = S && S.train;
    if (!c || !tr) return;
    const x = c.getContext('2d'), W = c.width, H = c.height, s = Q('#pk-ths'), lo = +s.min, hi = +s.max, nb = 48;
    x.clearRect(0, 0, W, H);
    const hist = vs => { const h = new Array(nb).fill(0); vs.forEach(v => { const i = Math.floor((v - lo) / (hi - lo) * nb); if (i >= 0 && i < nb) h[i]++; }); return h; };
    const sg = M && M.state === 'suggested' && M.suggest ? M.suggest.score.filter((_, i) => M.suggest.ok[i]) : [];
    const sets = [[hist(sg), css('--ink3'), 0.5], [hist(tr.pos), css('--you'), 0.9], [hist(tr.neg), css('--bad'), 0.9]];
    sets.forEach(([h, col, al]) => {
      const mx = Math.max(1, ...h); x.globalAlpha = al; x.fillStyle = col;
      h.forEach((v, i) => { const bh = (H - 14) * v / mx; x.fillRect(i * W / nb + 1, H - 12 - bh, W / nb - 2, bh); });
    });
    x.globalAlpha = 1;
    const X = v => (v - lo) / (hi - lo) * W;
    x.fillStyle = 'rgba(0,0,0,.5)';                        // below the lowest score: shaded
    if (th !== null) x.fillRect(0, 0, Math.max(0, X(th)), H - 10);
    if (th !== null) { x.fillStyle = '#fff'; x.fillRect(X(th) - 1.5, 0, 3, H - 10); }
    x.fillStyle = css('--ink3'); x.font = '20px sans-serif'; x.textBaseline = 'bottom';
    x.fillText(lo.toFixed(2), 2, H); const t = hi.toFixed(2); x.fillText(t, W - x.measureText(t).width - 2, H);
    const inR = v => v >= th;
    const pos = tr.pos.length ? tr.pos.filter(inR).length / (tr.pos.length + tr.missing) : null;
    const neg = tr.neg.filter(inR).length;
    Q('#pk-thn').innerHTML = `<span style="color:var(--you)">■</span> your picks (${tr.boxer?.active ? 'scored on withheld examples' : 'scored by templates from the other half'}) · <span style="color:var(--bad)">■</span> removed · <span style="color:var(--ink3)">■</span> candidates here<br>`
      + (pos !== null ? `This score keeps <b style="color:var(--ink)">${Math.round(100 * pos)}%</b> of your picks` : '') + (tr.neg.length ? ` and ${neg} of the ${tr.neg.length} you removed.` : '.');
    renderScatter();
  };
  // this micrograph's candidates: score (x) against power (y); the box of what is kept
  const renderScatter = () => {
    const c = Q('#pk-scat'), g_ = M && M.suggest;
    if (!c) return;
    const x = c.getContext('2d'), W = c.width, H = c.height, s = Q('#pk-ths'), lo = +s.min, hi = +s.max, P = +Q('#pk-ph').max;
    x.clearRect(0, 0, W, H); x.fillStyle = css('--well'); x.fillRect(0, 0, W, H);
    if (!g_ || !g_.power) { Q('#pk-scn').textContent = g_ ? 'Suggestions of an older version: Suggest this micrograph again (P) for its power and zones.' : 'Suggestions on this micrograph show here: score against power.'; return; }
    const X = v => (v - lo) / (hi - lo) * W, Y = v => H - Math.min(v, P) / P * H, off = new Set(S.off || []);
    let nk = 0, nz = 0, np_ = 0;
    for (let i = 0; i < g_.xy.length; i++) {
      if (!g_.ok[i]) continue;
      const zone = inZone(g_.xy[i]), inP = (pLo === null || g_.power[i] >= pLo) && (pHi === null || g_.power[i] <= pHi);
      const kept = g_.score[i] >= th && inP && !zone && !(g_.template && off.has(g_.template[i]));
      if (kept) nk++; else if (zone && g_.score[i] >= th) nz++; else if (!inP && g_.score[i] >= th) np_++;
      x.fillStyle = kept ? css('--data') : zone ? css('--bad') : css('--ink3');
      x.globalAlpha = kept ? 0.9 : 0.55; x.fillRect(X(g_.score[i]) - 2.5, Y(g_.power[i]) - 2.5, 5, 5);
    }
    x.globalAlpha = 1; x.strokeStyle = '#fff'; x.lineWidth = 2;
    const x0 = X(th ?? lo), y0 = Y(pHi ?? P), y1 = Y(pLo ?? 0);
    x.strokeRect(x0, y0, W - x0 - 1, y1 - y0);
    x.fillStyle = css('--ink3'); x.font = '20px sans-serif'; x.textBaseline = 'top';
    x.fillText('power ↑', 4, 4); x.textBaseline = 'bottom'; const t = 'score →'; x.fillText(t, W - x.measureText(t).width - 4, H - 2);
    Q('#pk-scn').innerHTML = `Here: <b style="color:var(--data)">${nk}</b> kept (white box)` + (np_ ? `, ${np_} out by power` : '') + (nz ? `, <span style="color:var(--bad)">${nz} in zones</span>` : '') + '.';
  };
  const render = () => { renderSide(); renderList(); renderInfo(); renderSize(); draw(); };

  // ------------------------------------------------------------------ controls
  Q('#pk-prev').onclick = () => open(idx - 1);
  Q('#pk-nextm').onclick = () => open(idx + 1);
  Q('#pk-nav').oninput = e => { Q('#pk-stem').textContent = `${e.target.value} of ${S.mics.length} · ${S.mics[e.target.value - 1].stem}`; };
  Q('#pk-nav').onchange = e => open(+e.target.value - 1);
  Q('#pk-accept').onclick = accept;
  Q('#pk-train').onclick = train;
  Q('#pk-more').onclick = () => suggestMore();
  Q('#pk-this').onclick = () => suggestMore([S.mics[idx].stem]);
  Q('#pk-show').onchange = e => { show = e.target.checked; draw(); };
  CelerisPickStyle.picks.bind(el); CelerisPickStyle.picks.on(() => draw(), el);
  Q('#pk-brush').onclick = () => setBrush(!brush);
  mdc = CelerisMicDisplay.controls(Q('#pk-mdc'), () => { process(); draw(); });
  Q('#pk-brs').value = brushD;
  Q('#pk-brs').oninput = e => { brushD = +e.target.value; ls('celeris-mp-brush', brushD); draw(); };
  const lpText = () => { Q('#pk-lp').value = lp; Q('#pk-lpv').textContent = lp ? lp + ' Å' : 'off'; };
  lpText();
  Q('#pk-lp').oninput = e => { lp = +e.target.value; lpText(); ls('celeris-lowpass', lp); process(); draw(); };
  Q('#pk-dn').onchange = () => {
    dn = Q('#pk-dn').checked; ls('celeris-denoised', dn ? '1' : '0');
    const st = dz && dz.state();
    if (dn && st && !st.job) dz.start();                   // no Denoise job yet: this tick is the go-ahead for one
    else if (dn && dz) dz.poll();                           // (a job there: the CPU fallback asked for this one if it applies)
    if (S && S.mics[idx]) swapPic(S.mics[idx].stem);
  };
  const ths = Q('#pk-ths');
  ths.oninput = e => { thDragging = true; setRange({th: +e.target.value}, false); };
  ths.onchange = e => { thDragging = false; setRange({th: +e.target.value}, true); };
  const atEnd = (el, v) => v >= +el.max - 1e-9 ? null : v, atStart = (el, v) => v <= +el.min + 1e-9 ? null : v;
  const slide = (id, f) => { const el = Q(id);                 // ends of the sliders: no limit
    el.oninput = e => { thDragging = true; setRange(f(el, +e.target.value), false); };
    el.onchange = e => { thDragging = false; setRange(f(el, +e.target.value), true); }; };
  slide('#pk-pl', (el, v) => ({pLo: atStart(el, v)}));
  slide('#pk-ph', (el, v) => ({pHi: atEnd(el, v)}));
  slide('#pk-zm', (el, v) => ({zMean: atEnd(el, v)}));
  slide('#pk-zp', (el, v) => ({zPow: atEnd(el, v)}));
  Q('#pk-zc').onchange = e => setRange({zCarbon: e.target.checked}, true);
  Q('#pk-zj').onchange = e => setRange({zJunk: e.target.checked}, true);
  Q('#pk-cal').onchange = async e => {
    try { const d = await api(BASE + '/threshold', {job, calibrate: e.target.checked}); S.calibrate = d.calibrate; S.calib = d.calib; if (d.train) S.train = d.train; }
    catch (er) { return err(er.message); }
    open(idx, {noRefresh: true});                                      // this micrograph's scores, scaled or not
  };
  Q('#pk-zone').onclick = () => setZonePen(!zonePen);
  Q('#pk-ntm').onchange = async e => {
    try { const d = await api(BASE + '/settings', {job, templates: +e.target.value}); S.settings.templates = d.templates; e.target.value = d.templates; err(''); }
    catch (er) { err(er.message); }
  };
  Q('#pk-filt').querySelectorAll('button').forEach(b => b.onclick = () => { filter = b.dataset.f; renderList(); });
  const undoOne = () => {
    if (!undo.length || !editable()) return;
    const u = JSON.parse(undo.pop()); M.picks = u.picks; M.rejected = u.rejected; M.state = u.state; M.zones = u.zones || []; if (u.output) M.output = u.output; edited();
  };
  const onKey = ev => {
    if (!check()) return;
    const t = ev.target;
    if (t && (t.tagName === 'INPUT' && t.type !== 'range' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
    if (ev.altKey || ev.metaKey || (ev.ctrlKey && ev.key.toLowerCase() !== 'z')) return;
    if (!el.offsetParent) return;                           // not shown
    const k = ev.key;
    const step_ = () => +(ths.step) * 5;
    if (measuring()) {                                      // sizing: [ ] size, Enter use it, Escape cancel
      const f = {'[': () => setSize((sizing ? sizing.d : 150) * 0.97), ']': () => setSize((sizing ? sizing.d : 150) * 1.03), Enter: applySize, Escape: cancelSize}[k];
      if (f) { ev.preventDefault(); f(); return; }
    }
    const map = {
      ArrowLeft: () => open(idx - 1), ArrowRight: () => open(idx + 1), Enter: accept,
      t: train, s: () => suggestMore(), p: () => suggestMore([S.mics[idx].stem]),
      h: () => { show = !show; Q('#pk-show').checked = show; draw(); },
      d: () => { if (!Q('#pk-dnl').hidden) { Q('#pk-dn').checked = !dn; Q('#pk-dn').onchange(); } },
      e: () => setBrush(!brush), Escape: () => { if (brush) setBrush(false); if (zonePen) setZonePen(false); },
      '[': () => S.version && setThreshold(Math.max(+ths.min, th - step_()), true), ']': () => S.version && setThreshold(Math.min(+ths.max, th + step_()), true),
      '{': () => S.version && setRange({pHi: Math.max(0, (pHi ?? 4) - 0.1)}, true),
      '}': () => S.version && setRange({pHi: (pHi ?? 4) + 0.1 >= 4 ? null : (pHi ?? 4) + 0.1}, true),
      z: () => (ev.ctrlKey ? undoOne() : setZonePen(!zonePen)),
      u: undoOne, '0': () => { if (view) { view.z = 1; view.ox = view.oy = 0; draw(); } },
      '+': () => { if (view) { view.z = Math.min(8, view.z * 1.25); clampView(); draw(); } }, '-': () => { if (view) { view.z = Math.max(1, view.z / 1.25); clampView(); draw(); } },
    };
    const fn = map[k] || map[k.toLowerCase()];
    if (!fn || (t && t.tagName === 'INPUT' && t.type === 'range' && k.startsWith('Arrow'))) return;
    ev.preventDefault(); fn();
  };
  document.addEventListener('keydown', onKey);
  window.addEventListener('beforeunload', flushBeacon);
  const cleanup = () => {
    if (!alive) return;
    alive = false; flushBeacon();
    clearTimeout(saveTimer); clearTimeout(pollTimer); clearInterval(watch);
    document.removeEventListener('keydown', onKey); window.removeEventListener('resize', onResize); window.removeEventListener('beforeunload', flushBeacon);
  };
  const check = () => { if (alive && !el.isConnected) cleanup(); return alive; };
  const watch = setInterval(check, 1000);

  (async () => {
    try { await loadState(); } catch (e) { el.innerHTML = `<div class="pk-err" style="padding:16px">${esc(e.message)}</div>`; return; }
    if (!S.mics.length) { Q('#pk-next').textContent = 'The MotionCtf job has no micrographs yet.'; return; }
    Q('#pk-nav').max = S.mics.length;
    const last = ls(key), i = S.mics.findIndex(r => r.stem === last);
    const first = S.mics.findIndex(r => r.state === 'suggested');
    render();
    await open(i >= 0 ? i : first >= 0 ? first : 0);
    poll();
  })();
  return {dispose: cleanup};
}
window.CelerisPicker = {mount, finishHtml, adoptOutput, clickEdit, saveQueue, finishRun};
})();
