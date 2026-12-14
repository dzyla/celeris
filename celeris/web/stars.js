// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Starred micrographs (stars.py, stars_api.py, starred.py). Stars belong to the project and the movie, not to a job: a
// star made on a MotionCtf page shows on the Pick page, in ReviewPicks, ManualPick, Curate and on the Live page.
//
//   CelerisStars.attach({host, stem, stems?, job, kind?, bar?, noS?, onChange?}) -> handle
//       host: the element around the micrograph (a ★ button and a tag menu go in its top right corner); stem(): the
//       micrograph shown; job: the page's job (where it was starred); bar: an element that gets "★ N starred · only
//       starred" (stems(): the page's micrographs, to count); S or * stars / unstars (noS: * only - ManualPick's S is
//       taken); onChange(): stars changed (redraw a list). handle.update() after the micrograph changed;
//       handle.next(stems, i, d): the index d steps from i (only starred ones while "only starred" is on);
//       handle.only(): is it on
//       panel: the viewer's Tools panel (CelerisMicTools.panel): the ★ goes into its bar, "★ N starred · only these",
//       the tags and the note into its Star & tags group (no corner overlay; bar not needed)
//   CelerisStars.has(stem) / get(stem) / count(stems) / toggle(stem, {job}) / rev() / on(fn, el) / mark(stem)
//   CelerisStars.liveBadge(el): "★ N starred" on the Live page: opens the newest Starred job, or makes one
//   CelerisStarred.mount(st, ctx): a Starred job's page - gallery, filters, picks, scale bar, Save image / Save all
//   CelerisStars.core: the parts without a page (node tests: tests/test_stars_js.py)
// One poll for every page (GET /api/project/stars?since=rev, every 8 s while a star control is on the page): the server
// answers {unchanged} until the stars change.
(function () {
'use strict';
const TAGS0 = ['publication', 'picking', 'example'];

// ------------------------------------------------------------------------------------------- without a page
const core = {
  // a scale bar about a fifth of the width: 1, 2 or 5 x a power of ten (starred.nice_bar_a)
  niceBar(widthA) {
    if (!(widthA > 0)) return 0;
    const t = widthA / 5, e = Math.pow(10, Math.floor(Math.log10(t)));
    for (const m of [5, 2, 1]) if (m * e <= t) return m * e;
    return e;
  },
  barLabel: a => a >= 10 ? `${+(a / 10).toPrecision(6)} nm` : `${a} Å`,
  cleanTags(t) {
    if (t == null) return [];
    const arr = Array.isArray(t) ? t : String(t).replace(/;/g, ',').split(','), out = [];
    for (const x of arr) {
      const s = String(x).split(/\s+/).filter(Boolean).join(' ').slice(0, 40);
      if (s && !out.some(o => o.toLowerCase() === s.toLowerCase())) out.push(s);
    }
    return out.slice(0, 12);
  },
  // the next index from i by d (+-1) over n items; only: those for which ok(index) holds (none: i stays)
  step(n, i, d, only, ok) {
    if (!n) return 0;
    if (!only) return Math.max(0, Math.min(n - 1, i + d));
    for (let k = i + d; k >= 0 && k < n; k += d) if (ok(k)) return k;
    return i;
  },
  // the state after a GET /api/project/stars answer
  merge(state, d) {
    if (!d || d.unchanged) return state;
    const by = new Map();
    for (const r of d.stars || []) by.set((r.kind || 'micrograph') + '\u0000' + r.name, r);
    return {rev: d.rev, project: d.project, by, tags: d.tags || TAGS0};
  },
  // stars of a kind with one of these tags ([] : all; 'untagged': those without)
  filter(rows, tags) {
    const want = new Set((tags || []).map(t => t.toLowerCase()));
    if (!want.size) return rows;
    return rows.filter(r => (r.tags || []).some(t => want.has(t.toLowerCase())) || (want.has('untagged') && !(r.tags || []).length));
  },
  tagCounts(rows) {
    const c = {};
    for (const r of rows) for (const t of (r.tags && r.tags.length ? r.tags : ['untagged'])) c[t] = (c[t] || 0) + 1;
    return c;
  },
};
if (typeof module !== 'undefined' && module.exports) { module.exports = core; return; }

// ------------------------------------------------------------------------------------------- the project's stars
const STYLE = `
.star-ov { position: absolute; top: 8px; right: 8px; z-index: 6; display: flex; gap: 2px; align-items: stretch; }
.star-ov button { background: rgba(14,16,20,.72); color: #fff; border: 1px solid rgba(255,255,255,.18); min-width: 0; line-height: 1; }
.star-ov .star-b { font-size: 21px; padding: 4px 9px 5px; border-radius: 8px 0 0 8px; }
.star-ov .star-t { font-size: 11px; padding: 4px 7px; border-radius: 0 8px 8px 0; border-left: 0; color: var(--ink2); }
.star-ov .star-b.on { color: var(--you); border-color: var(--you); text-shadow: 0 0 6px rgba(242,179,61,.45); }
.star-ov .star-b:hover, .star-ov .star-t:hover { background: rgba(36,40,51,.92); }
.star-ov .star-tl { position: absolute; right: 0; top: calc(100% + 6px); max-width: min(17rem, 70vw); display: flex; flex-wrap: wrap; gap: 3px; justify-content: flex-end; pointer-events: none; }
.star-tl span, .sg-chip { font-size: 11px; padding: 1px 7px; border-radius: 9px; background: rgba(242,179,61,.18); color: var(--you); border: 1px solid rgba(242,179,61,.4); white-space: nowrap; }
.star-pop { position: absolute; right: 0; top: calc(100% + 6px); z-index: 30; width: min(19rem, calc(100vw - 32px)); background: var(--raise); border: 1px solid var(--line);
  border-radius: 10px; padding: 10px 12px; box-shadow: 0 8px 28px rgba(0,0,0,.45); color: var(--ink2); font-size: 12.5px; }
.star-pop h4 { margin: 0 0 6px; font-size: 12.5px; color: var(--ink); font-weight: 600; }
.star-tags { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
.star-tags button { font-size: 12px; padding: 2px 9px; border-radius: 11px; background: var(--well); border: 1px solid var(--line); color: var(--ink2); min-width: 0; }
.star-tags button.on { background: rgba(242,179,61,.18); border-color: var(--you); color: var(--you); }
.star-pop input[type=text], .star-pop textarea { width: 100%; box-sizing: border-box; background: var(--well); border: 1px solid var(--line); color: var(--ink); border-radius: 6px; padding: 4px 7px; font: inherit; }
.star-pop textarea { min-height: 3.2em; resize: vertical; margin-top: 6px; }
.star-pop .star-hint { margin-top: 6px; color: var(--ink3); font-size: 11.5px; }
.star-bar { display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.star-only { font-size: 12px; padding: 2px 9px; border-radius: 11px; min-width: 0; background: var(--well); border: 1px solid var(--line); color: var(--ink2); white-space: nowrap; }
.star-only b { color: var(--you); font-weight: 600; }
.star-only.on { border-color: var(--you); color: var(--you); background: rgba(242,179,61,.12); }
.star-row-bar { margin-top: 6px; }
.star-in .star-b { font-size: 17px; line-height: 1; padding: 1px 7px 2px; background: transparent; border: 1px solid transparent; color: var(--ink2); min-width: 0; }
.star-in .star-b:hover { border-color: var(--line); color: var(--ink); }
.star-in .star-b.on { color: var(--you); text-shadow: 0 0 6px rgba(242,179,61,.45); }
.star-pg { display: flex; flex-direction: column; gap: 8px; }
.star-ptl { display: none; }
.star-pt h4 { margin: 0 0 6px; font-size: 12.5px; color: var(--ink); font-weight: 600; }
.star-pt input[type=text], .star-pt textarea { width: 100%; box-sizing: border-box; background: var(--surface); border: 1px solid var(--line); color: var(--ink); border-radius: 6px; padding: 4px 7px; font: inherit; }
.star-pt textarea { min-height: 3.2em; resize: vertical; margin-top: 6px; }
.star-pt .star-hint { margin-top: 6px; color: var(--ink3); font-size: 11.5px; }
.smk { color: var(--you); margin-right: 3px; }
.star-live { color: var(--you) !important; cursor: pointer; text-decoration: none; white-space: nowrap; }
.star-live:hover { text-decoration: underline; }
.star-toast { position: fixed; left: 50%; bottom: 22px; transform: translateX(-50%); background: var(--raise); color: var(--ink); border: 1px solid var(--you);
  border-radius: 9px; padding: 7px 14px; font-size: 13px; z-index: 90; box-shadow: 0 6px 22px rgba(0,0,0,.4); pointer-events: none; transition: opacity .25s; }
/* the Starred job's page */
.sg-page { display: flex; flex-direction: column; gap: var(--gap, 12px); }
.sg-tools { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; padding: 10px 12px; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }
.sg-tools label { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; color: var(--ink2); white-space: nowrap; }
.sg-tools input[type=range] { width: 7.5rem; }
.sg-tools select { max-width: 14rem; }
.sg-tools .grow { flex: 1; }
.sg-tools b.v { color: var(--ink); font-weight: 500; min-width: 3.2em; display: inline-block; }
.sg-filt { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.sg-filt button { font-size: 12px; padding: 2px 10px; border-radius: 11px; min-width: 0; background: var(--well); border: 1px solid var(--line); color: var(--ink2); }
.sg-filt button.on { border-color: var(--you); color: var(--you); background: rgba(242,179,61,.12); }
.sg-note { font-size: 12.5px; color: var(--ink2); padding: 8px 12px; border-radius: 9px; background: var(--you-dim, #2A2412); border: 1px solid rgba(242,179,61,.35); display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.sg-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 15rem), 1fr)); gap: 10px; }
.sg-t { margin: 0; background: #000; border-radius: 9px; overflow: hidden; border: 1px solid var(--line); cursor: pointer; position: relative; display: flex; flex-direction: column; }
.sg-t:hover, .sg-t:focus-visible { border-color: var(--data); outline: none; }
.sg-t canvas { display: block; width: 100%; height: auto; aspect-ratio: var(--ar, 1); background: #111; }
.sg-t figcaption { background: var(--surface); padding: 6px 9px; font-size: 12px; color: var(--ink2); display: flex; flex-direction: column; gap: 4px; }
.sg-t figcaption .nm { color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sg-t figcaption .tg { display: flex; flex-wrap: wrap; gap: 3px; min-height: 0; }
.sg-t .off { position: absolute; left: 8px; top: 8px; font-size: 11px; background: rgba(14,16,20,.8); color: var(--ink2); padding: 1px 7px; border-radius: 8px; }
.sg-t .dl { position: absolute; right: 8px; top: 8px; font-size: 12px; padding: 3px 8px; background: rgba(14,16,20,.75); color: #fff; border: 1px solid rgba(255,255,255,.2); border-radius: 7px; min-width: 0; opacity: 0; transition: opacity .15s; }
.sg-t:hover .dl, .sg-t:focus-within .dl { opacity: 1; }
@media (hover: none) { .sg-t .dl { opacity: 1; } }
.sg-empty { padding: 28px 16px; text-align: center; color: var(--ink2); background: var(--surface); border: 1px dashed var(--line); border-radius: 10px; }
.sg-ts { font-size: 12.5px; color: var(--ink2); }
.sg-lb { position: fixed; inset: 0; z-index: 80; background: rgba(6,7,9,.92); display: grid; grid-template-columns: minmax(0, 1fr) min(20rem, 34vw); gap: 12px; padding: 14px; box-sizing: border-box; }
.sg-lb .lbm { position: relative; display: flex; align-items: center; justify-content: center; min-height: 0; min-width: 0; }
.sg-lb .lbm canvas { max-width: 100%; max-height: calc(100vh - 28px); object-fit: contain; border-radius: 6px; background: #000; }
.sg-lb .lbs { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 12px; overflow: auto; display: flex; flex-direction: column; gap: 10px; font-size: 12.5px; color: var(--ink2); }
.sg-lb .lbs h3 { margin: 0; font-size: 14px; color: var(--ink); word-break: break-all; }
.sg-lb .lbnav { display: flex; gap: 6px; align-items: center; }
.sg-lb .lbnav .grow { flex: 1; }
.sg-lb .lbs .row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
.sg-lb dl { display: grid; grid-template-columns: auto 1fr; gap: 3px 10px; margin: 0; }
.sg-lb dt { color: var(--ink3); } .sg-lb dd { margin: 0; color: var(--ink); }
@media (max-width: 760px) { .sg-lb { grid-template-columns: 1fr; grid-template-rows: minmax(0, 1fr) auto; padding: 8px; } .sg-lb .lbs { max-height: 44vh; } .sg-lb .lbm canvas { max-height: 52vh; } }
`;
let styled = false;
const style = () => { if (styled || typeof document === 'undefined') return; styled = true; const s = document.createElement('style'); s.textContent = STYLE; document.head.appendChild(s); };
const E = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const call = (url, body) => (window.api ? window.api(url, body) : fetch(url, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)}).then(r => r.json()));
const proj = () => (typeof PROJECT !== 'undefined' ? PROJECT : '') || '';
const K = (stem, kind) => (kind || 'micrograph') + '\u0000' + stem;

let S = {rev: null, project: null, by: new Map(), tags: TAGS0}, loading = null, timer = null, forProject = null;
const subs = new Set();
const fire = () => { for (const s of [...subs]) { if (s.el && !s.el.isConnected) { subs.delete(s); continue; } try { s.fn(); } catch (e) { /* a page's redraw */ } } };
async function load(force) {
  if (forProject !== proj()) { S = {rev: null, project: null, by: new Map(), tags: TAGS0}; forProject = proj(); force = true; }
  if (loading) return loading;
  loading = (async () => {
    try {
      const d = await call('/api/project/stars' + (!force && S.rev != null ? '?since=' + S.rev : ''));
      const before = S.rev;
      S = core.merge(S, d);
      if (S.rev !== before) fire();
    } catch (e) { /* not a project page, or the dashboard restarting: the next poll */ }
    finally { loading = null; }
    return S;
  })();
  return loading;
}
function poll() {
  if (timer) return;
  timer = setInterval(() => {
    for (const s of [...subs]) if (s.el && !s.el.isConnected) subs.delete(s);
    if (!subs.size) { clearInterval(timer); timer = null; return; }
    if (document.visibilityState !== 'hidden') load();
  }, 8000);
}
function on(fn, el) { const s = {fn, el}; subs.add(s); poll(); if (S.rev == null) load(); return () => subs.delete(s); }
const get = (stem, kind) => S.by.get(K(stem, kind)) || null;
const has = (stem, kind) => S.by.has(K(stem, kind));
const count = (stems, kind) => { let n = 0; for (const s of stems || []) if (S.by.has(K(s, kind))) n++; return n; };
const all = kind => [...S.by.values()].filter(r => (r.kind || 'micrograph') === (kind || 'micrograph'));
const mark = (stem, kind) => has(stem, kind) ? '<span class="smk" title="starred" aria-label="starred">★</span>' : '';

function toast(t) {
  if (typeof document === 'undefined') return;
  let el = document.querySelector('.star-toast');
  if (!el) { el = document.createElement('div'); el.className = 'star-toast'; el.setAttribute('role', 'status'); document.body.appendChild(el); }
  el.textContent = t; el.style.opacity = '1';
  clearTimeout(el._t); el._t = setTimeout(() => { el.style.opacity = '0'; }, 1600);
}
// a change: shown at once, sent, put right from the answer (or taken back)
async function change(stem, kind, body, local) {
  const k = K(stem, kind), old = S.by.get(k);
  const nb = new Map(S.by);
  if (local === null) nb.delete(k); else nb.set(k, Object.assign({kind: kind || 'micrograph', name: stem, stem, tags: [], note: ''}, old || {}, local));
  S = Object.assign({}, S, {by: nb}); fire();
  try {
    const d = await call('/api/project/stars', Object.assign({stem, kind: kind || 'micrograph'}, body));
    const nb2 = new Map(S.by);
    if (d.star) nb2.set(k, d.star); else nb2.delete(k);
    S = Object.assign({}, S, {by: nb2}); fire();
    load();
    return d.star;
  } catch (e) {
    const nb3 = new Map(S.by); if (old) nb3.set(k, old); else nb3.delete(k);
    S = Object.assign({}, S, {by: nb3}); fire();
    toast('Star not saved: ' + e.message);
    throw e;
  }
}
const toggle = (stem, o = {}) => {
  if (!stem) return Promise.resolve(null);
  const kind = o.kind || 'micrograph';
  if (has(stem, kind)) { toast(`☆ ${stem} unstarred`); return change(stem, kind, {on: false}, null); }
  toast(`★ ${stem} starred${o.tags && o.tags.length ? ' · ' + o.tags.join(', ') : ''}`);
  return change(stem, kind, {on: true, job: o.job || '', tags: o.tags}, {tags: o.tags || [], created: Date.now() / 1000});
};
const setTags = (stem, kind, tags, job) => change(stem, kind, {on: true, tags, job: job || ''}, {tags});
const setNote = (stem, kind, note, job) => change(stem, kind, {on: true, note, job: job || ''}, {note});

// the tag chips (+ your own, + a note) of one star
function tagEditor(box, stem, kind, job, onDone) {
  const draw = () => {
    const r = get(stem, kind), mine = r ? r.tags || [] : [];
    const list = [...new Set([...S.tags, ...mine, ...all(kind).flatMap(x => x.tags || [])])].slice(0, 16);
    box.innerHTML = `<h4>${r ? 'Starred' : 'Not starred'}: tags</h4>
      <div class="star-tags">${list.map(t => `<button type="button" data-t="${E(t)}" class="${mine.some(m => m.toLowerCase() === t.toLowerCase()) ? 'on' : ''}" aria-pressed="${mine.includes(t)}">${E(t)}</button>`).join('')}</div>
      <input type="text" placeholder="your own tag, Enter" aria-label="a tag of your own" maxlength="40">
      <textarea placeholder="note (optional)" aria-label="note">${E(r ? r.note : '')}</textarea>
      <div class="star-hint">A tag stars the micrograph too. S or * stars / unstars, on every page that shows it.</div>`;
    box.querySelectorAll('[data-t]').forEach(b => b.onclick = async e => {
      e.stopPropagation();
      const t = b.dataset.t, cur = (get(stem, kind) || {}).tags || [];
      const nt = cur.some(m => m.toLowerCase() === t.toLowerCase()) ? cur.filter(m => m.toLowerCase() !== t.toLowerCase()) : [...cur, t];
      try { await setTags(stem, kind, nt, job); } catch (er) { /* toast said */ }
      draw();
    });
    const inp = box.querySelector('input');
    inp.onkeydown = async e => {
      e.stopPropagation();
      if (e.key === 'Enter' && inp.value.trim()) {
        const cur = (get(stem, kind) || {}).tags || [];
        try { await setTags(stem, kind, core.cleanTags([...cur, inp.value]), job); } catch (er) { /* toast said */ }
        draw(); const i2 = box.querySelector('input'); if (i2) i2.focus();
      } else if (e.key === 'Escape' && onDone) onDone();
    };
    const ta = box.querySelector('textarea');
    ta.onkeydown = e => { e.stopPropagation(); if (e.key === 'Escape' && onDone) onDone(); };
    ta.onchange = async () => { try { await setNote(stem, kind, ta.value, job); } catch (er) { /* toast said */ } };
  };
  draw();
  return draw;
}

// the star of a micrograph viewer: ★ in the corner, its tags, S / *, and the count + "only starred" in `bar`
function attach(o) {
  style();
  const host = o.host, kind = o.kind || 'micrograph';
  if (!host) return null;
  if (getComputedStyle(host).position === 'static') host.style.position = 'relative';
  const PN = o.panel || null;
  const ov = document.createElement(PN ? 'span' : 'div');
  ov.className = PN ? 'star-in' : 'star-ov';
  ov.innerHTML = `<button type="button" class="star-b" aria-pressed="false" title="star this ${kind === 'tilt_series' ? 'tilt series' : 'micrograph'} for the project (${o.noS ? '*' : 'S or *'}): it shows on every page, and a Starred micrographs job collects them">☆</button>${PN ? '' : '<button type="button" class="star-t" aria-expanded="false" title="tags and a note for the star">tags ▾</button><div class="star-tl" aria-hidden="true"></div>'}`;
  let tagBox = null, tagFor = null;
  if (PN) {                                         // the Tools panel: ★ in its bar, the count and the tags in its group
    PN.slot('star').appendChild(ov);
    const g = document.createElement('div'); g.className = 'star-pg';
    g.innerHTML = '<div class="star-pbar"></div><div class="star-tl star-ptl" aria-hidden="true"></div><div class="star-pt"></div>';
    PN.add('star', g);
    tagBox = g.querySelector('.star-pt');
  } else host.appendChild(ov);
  const btn = ov.querySelector('.star-b'), tb = ov.querySelector('.star-t') || document.createElement('button'), tl = PN ? tagBox.parentElement.querySelector('.star-tl') : ov.querySelector('.star-tl');
  let pop = null, onlyOn = false, barEl = null;
  try { onlyOn = localStorage.getItem('celeris-star-only') === '1'; } catch (e) { /* none */ }
  const closePop = () => { if (pop) { pop.remove(); pop = null; tb.setAttribute('aria-expanded', 'false'); document.removeEventListener('mousedown', outside, true); } };
  const outside = e => { if (pop && !ov.contains(e.target)) closePop(); };
  const openPop = () => {
    const s = o.stem(); if (!s) return;
    pop = document.createElement('div'); pop.className = 'star-pop'; pop.onmousedown = e => e.stopPropagation();
    ov.appendChild(pop); tb.setAttribute('aria-expanded', 'true');
    tagEditor(pop, s, kind, o.job, closePop);
    document.addEventListener('mousedown', outside, true);
    const i = pop.querySelector('input'); if (i) i.focus();
  };
  const update = () => {
    const s = o.stem(), r = s ? get(s, kind) : null;
    btn.textContent = r ? '★' : '☆'; btn.classList.toggle('on', !!r); btn.setAttribute('aria-pressed', String(!!r));
    btn.setAttribute('aria-label', r ? 'starred: click to unstar' : 'star this micrograph');
    btn.disabled = tb.disabled = !s;
    tl.innerHTML = r && r.tags && r.tags.length ? r.tags.map(t => `<span>${E(t)}</span>`).join('') : '';
    if (pop && pop._stem !== s) closePop();
    if (barEl) drawBar();
    if (tagBox && (tagFor !== s || !tagBox.contains(document.activeElement))) {     // (not while a tag is being typed)
      tagFor = s;
      if (s) tagEditor(tagBox, s, kind, o.job, null); else tagBox.innerHTML = '<div class="star-hint">No micrograph shown.</div>';
    }
  };
  const drawBar = () => {
    const stems = o.stems ? o.stems() : null, n = stems ? count(stems, kind) : all(kind).length;
    barEl.innerHTML = `<button type="button" class="star-only ${onlyOn ? 'on' : ''}" aria-pressed="${onlyOn}" title="${onlyOn ? 'showing only the starred micrographs: ‹ › step through them' : 'step through the starred micrographs only'} (S or * stars the one shown)"><b>★ ${n.toLocaleString()}</b> starred${onlyOn ? ' · only these' : ''}</button>`;
    barEl.firstChild.onclick = () => { onlyOn = !onlyOn; try { localStorage.setItem('celeris-star-only', onlyOn ? '1' : '0'); } catch (e) { /* none */ } drawBar(); if (o.onChange) o.onChange(); };
  };
  if (PN) { barEl = document.createElement('span'); barEl.className = 'star-bar'; tagBox.parentElement.querySelector('.star-pbar').appendChild(barEl); }
  else if (o.bar) { barEl = document.createElement('span'); barEl.className = 'star-bar'; if (o.barClass) barEl.classList.add(o.barClass); o.bar.appendChild(barEl); }
  btn.onclick = e => { e.stopPropagation(); toggle(o.stem(), {kind, job: o.job}).catch(() => {}); };
  tb.onclick = e => { e.stopPropagation(); if (pop) closePop(); else { openPop(); if (pop) pop._stem = o.stem(); } };
  const key = ev => {
    if (!host.isConnected) { document.removeEventListener('keydown', key); return; }
    const t = ev.target;
    if (t && (t.tagName === 'INPUT' && t.type !== 'range' && t.type !== 'checkbox' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
    if (ev.ctrlKey || ev.metaKey || ev.altKey || document.querySelector('dialog[open], .sg-lb')) return;
    if (!host.offsetParent) return;                    // not shown
    if (ev.key === '*' || (!o.noS && (ev.key === 's' || ev.key === 'S'))) { ev.preventDefault(); btn.click(); }
  };
  document.addEventListener('keydown', key);
  const off = on(() => { update(); if (o.onChange) o.onChange(); }, host);
  update();
  return {
    update, only: () => onlyOn && !!barEl,
    next: (stems, i, d) => core.step(stems.length, i, d, onlyOn && !!barEl && count(stems, kind) > 0, k => has(stems[k], kind)),
    destroy() { off(); closePop(); document.removeEventListener('keydown', key); ov.remove(); if (barEl) barEl.remove(); if (tagBox) tagBox.parentElement.remove(); },
  };
}

// the Live page: "★ N starred" opens the newest Starred job, or makes one
function liveBadge(box) {
  if (!box) return;
  style();
  let a = box.querySelector('.star-live');
  if (!a) {
    a = document.createElement('a'); a.className = 'lv-sb star-live'; a.href = '#'; box.appendChild(a);
    a.onclick = async e => {
      e.preventDefault();
      const js = (typeof jobs !== 'undefined' ? jobs : []).filter(x => x.type === 'Starred' && x.status === 'finished').sort((p, q) => q.id - p.id);
      try {
        let name = js.length ? js[0].name : null;
        if (name) name = (await call('/api/project/starred/update', {job: name})).job;
        else name = (await call('/api/project/starred/make', {})).job;
        if (typeof window.load === 'function' && window.load !== load) await window.load();
        if (typeof showJob === 'function') showJob(name);
      } catch (er) { toast(er.message); }
    };
    on(() => paint(), a);
  }
  const paint = () => { const n = all('micrograph').length; a.textContent = `★ ${n.toLocaleString()} starred`; a.title = n ? 'the micrographs starred on any page: open them as a Starred micrographs job (the gallery; Save image for figures)' : 'star micrographs with ★ or S on the micrograph pages; they collect here'; };
  paint();
  load();
}

window.CelerisStars = {attach, has, get, count, toggle, setTags, setNote, mark, on, load, liveBadge, rev: () => S.rev, all, tagEditor, core, toast};

// ------------------------------------------------------------------------------------------- the Starred job's page
const VIEWKEY = 'celeris-starred-view';
function mount(st, ctx) {
  style();
  const j = ctx.job, api = ctx.api, esc = E;
  st.className = 'stage';
  st.innerHTML = '<div class="launch">loading the starred micrographs…</div>';
  let v = {lp: 20, contrast: 1, bar: true, barStyle: 'light', size: 0, picks: '', tag: ''};
  try { Object.assign(v, JSON.parse(localStorage.getItem(VIEWKEY) || '{}')); } catch (e) { /* none */ }
  const save = () => { try { localStorage.setItem(VIEWKEY, JSON.stringify(Object.assign({}, v, {picks: ''}))); } catch (e) { /* none */ } };
  let d = null, imgs = new Map(), picksOf = new Map(), obs = null, sgMd = null;   // sgMd: the grey-level controls (web/micdisplay.js)
  const alive = () => st.isConnected && document.contains(st);
  const rowsShown = () => (d ? d.rows : []).filter(r => !v.tag || (v.tag === 'untagged' ? !(tagsOf(r)).length : tagsOf(r).some(t => t.toLowerCase() === v.tag.toLowerCase())));
  const tagsOf = r => { const s = get(r.stem); return s ? s.tags || [] : r.tags || []; };
  const q = (o) => Object.entries(o).map(([k, x]) => `${k}=${encodeURIComponent(x)}`).join('&');
  const withP = u => (typeof withProject === 'function' ? withProject(u) : u);
  const imgOpts = () => ({size: v.size, lowpass: v.lp, contrast: v.contrast, picks: v.picks || '', bar: v.barStyle, bar_a: v.bar ? 0 : -1,
    ...CelerisMicDisplay.query(),
    color: window.CelerisPickStyle ? CelerisPickStyle.picks.get().color : '#FFE600', width: window.CelerisPickStyle ? CelerisPickStyle.picks.get().width : 2});
  const imageUrl = r => withP(`/api/project/starred/image.png?${q(Object.assign({job: j.name, stem: r.stem}, imgOpts()))}`);
  const zipUrl = stems => withP(`/api/project/starred/images.zip?${q(Object.assign({job: j.name}, imgOpts(), stems ? {stems: stems.join(',')} : {}))}`);

  // one micrograph onto a canvas: the binned preview (micraw.png) low-passed, stretched, picks, scale bar
  const draw = (cv, r, big) => {
    const im = imgs.get(r.stem); if (!im || !im.naturalWidth) return;
    const W = im.naturalWidth, H = im.naturalHeight, g = cv.getContext('2d', {willReadFrequently: true});
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    cv.style.setProperty('--ar', (W / H).toFixed(4));
    const px = r.apix && r.nx ? r.apix * r.nx / W : 0, sigma = v.lp && px ? 0.1874 * v.lp / px : 0;
    // grey levels, flattening, invert: the shared display (web/micdisplay.js); Save image renders the same from the file
    const st = CelerisMicDisplay.draw(cv, im, {width: W, height: H, sigma, contrast: v.contrast, flatPx: CelerisMicDisplay.flatSigma(px, 0)});
    if (sgMd && (big || !document.querySelector('.sg-lb'))) sgMd.update(st);
    const u = Math.max(1, W / (big ? 900 : 420));
    const pk = v.picks && picksOf.get(v.picks + '|' + r.stem);
    if (pk && pk.xy && pk.xy.length && px && window.CelerisPickStyle) {
      const rad = 0.5 * (pk.diameter_a || 150) / px, PS = CelerisPickStyle.picks;
      g.beginPath();
      pk.xy.forEach((p, i) => { if (pk.keep[i]) { g.moveTo(p[0] / px + rad, p[1] / px); g.arc(p[0] / px, p[1] / px, rad, 0, 2 * Math.PI); } });
      PS.stroke(g, CelerisPickStyle.unit ? CelerisPickStyle.unit(cv, W / 900) : u);
    }
    if (v.bar && px) {
      const L = core.niceBar(W * px), lpx = L / px, th = Math.max(3, 5 * u), mg = Math.round(Math.max(W, H) * 0.03);
      const fg = v.barStyle === 'dark' ? '#000' : '#fff', rim = v.barStyle === 'dark' ? '#fff' : '#000';
      g.fillStyle = rim; g.fillRect(mg - 1.5 * u, H - mg - th - 1.5 * u, lpx + 3 * u, th + 3 * u);
      g.fillStyle = fg; g.fillRect(mg, H - mg - th, lpx, th);
      g.font = `600 ${Math.round(18 * u)}px ${getComputedStyle(document.body).fontFamily || 'sans-serif'}`;
      g.lineWidth = 3 * u; g.strokeStyle = rim; g.lineJoin = 'round';
      g.strokeText(core.barLabel(L), mg, H - mg - th - 7 * u); g.fillText(core.barLabel(L), mg, H - mg - th - 7 * u);
    }
  };
  const loadImg = (r, then) => {
    if (!r.mc_name) return;
    if (imgs.has(r.stem)) { const im = imgs.get(r.stem); if (im.naturalWidth) then(); else (im._then = im._then || []).push(then); return; }
    const im = new Image(); im._then = [then];
    im.onload = () => (im._then || []).forEach(f => f());
    im.src = withP(`/api/project/micraw.png?job=${encodeURIComponent(r.mc_name)}&stem=${encodeURIComponent(r.stem)}`);
    imgs.set(r.stem, im);
  };
  const loadPicks = (r, then) => {
    if (!v.picks) return then();
    const pj = (d.picks || []).find(x => x.name === v.picks);     // (picks made on this row's MotionCtf job only: another
    if (pj && pj.micrographs !== r.mc) return then();               // job's micrograph of the movie may be in another frame)
    const k = v.picks + '|' + r.stem;
    if (picksOf.has(k)) return then();
    api(`/api/project/micpicks?job=${encodeURIComponent(v.picks)}&stem=${encodeURIComponent(r.stem)}`).then(p => { picksOf.set(k, p); then(); }).catch(() => { picksOf.set(k, null); then(); });
  };
  const paintTile = el => { const r = d.rows.find(x => x.stem === el.dataset.s); if (!r) return; const cv = el.querySelector('canvas'); loadImg(r, () => loadPicks(r, () => draw(cv, r, false))); };
  const redrawAll = () => st.querySelectorAll('.sg-t[data-seen]').forEach(paintTile);

  const fill = () => {
    const rows = rowsShown(), counts = core.tagCounts(d.rows.map(r => ({tags: tagsOf(r)})));
    $$('#sgfilt').innerHTML = `<button data-t="" class="${v.tag ? '' : 'on'}">all ${d.rows.length}</button>` +
      Object.entries(counts).sort((p, q2) => q2[1] - p[1]).map(([t, n]) => `<button data-t="${esc(t)}" class="${v.tag.toLowerCase() === t.toLowerCase() ? 'on' : ''}">${esc(t)} ${n}</button>`).join('');
    $$('#sgfilt').querySelectorAll('button').forEach(b => b.onclick = () => { v.tag = b.dataset.t; save(); fill(); });
    const g = $$('#sggrid');
    if (!rows.length) { g.innerHTML = `<div class="sg-empty">${d.rows.length ? 'No starred micrograph with this tag.' : 'No starred micrographs in this snapshot. Star micrographs with ★ or S on a Motion & CTF, picking, review or Curate page (also while they run), then Update.'}</div>`; return; }
    g.innerHTML = rows.map(r => {
      const tg = tagsOf(r), off = !get(r.stem);
      return `<figure class="sg-t" tabindex="0" data-s="${esc(r.stem)}" title="${esc(r.stem)}${r.note ? ' · ' + esc(r.note) : ''}">
        <canvas style="--ar:${r.nx && r.ny ? (r.nx / r.ny).toFixed(4) : 1}" aria-label="${esc(r.stem)}"></canvas>
        ${off ? '<span class="off">unstarred since</span>' : ''}${r.mc ? `<button class="dl" data-dl="${esc(r.stem)}" title="save this micrograph as a PNG (the options above; size ${v.size ? v.size + ' px' : 'full'})">Save</button>` : '<span class="off">no image yet</span>'}
        <figcaption><span class="nm">${esc(r.stem)}</span><span class="tg">${tg.map(t => `<span class="sg-chip">${esc(t)}</span>`).join('')}${!r.in_set && r.mc ? `<span class="muted" title="its micrograph is in ${esc(r.mc_name)}, not in this job's Motion & CTF job: shown, not part of the set">${esc(r.mc_name.slice(0, 3))}</span>` : ''}</span></figcaption></figure>`;
    }).join('');
    if (obs) obs.disconnect();
    obs = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !e.target.dataset.seen) { e.target.dataset.seen = '1'; paintTile(e.target); } }), {rootMargin: '400px'});
    g.querySelectorAll('.sg-t').forEach(el => {
      obs.observe(el);
      el.onclick = e => { if (e.target.closest('[data-dl]')) return; open(el.dataset.s); };
      el.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(el.dataset.s); } };
    });
    g.querySelectorAll('[data-dl]').forEach(b => b.onclick = e => { e.stopPropagation(); const r = d.rows.find(x => x.stem === b.dataset.dl); if (r) download(imageUrl(r)); });
  };
  const download = url => { const a = document.createElement('a'); a.href = url; a.download = ''; document.body.appendChild(a); a.click(); a.remove(); };
  const $$ = s => st.querySelector(s);

  // one micrograph large: ‹ ›, its star and tags, numbers, Save image
  const open = stem => {
    const rows = rowsShown(); let i = rows.findIndex(r => r.stem === stem); if (i < 0) return;
    const lb = document.createElement('div'); lb.className = 'sg-lb'; lb.setAttribute('role', 'dialog'); lb.setAttribute('aria-label', 'starred micrograph');
    lb.innerHTML = `<div class="lbm"><canvas></canvas></div><div class="lbs"></div>`;
    document.body.appendChild(lb);
    const cv = lb.querySelector('canvas'), side = lb.querySelector('.lbs');
    // the micrograph tools (web/mictools.js): measure, zoom, save the view (the page's own scale bar is the picture's)
    if (window.CelerisMicTools) CelerisMicTools.attach({el: cv, key: () => (rows[i] ? (rows[i].mc_name || j.name) + ':' + rows[i].stem : ''), bar: false,
      name: () => [rows[i] ? rows[i].mc_name || j.name : j.name, rows[i] ? rows[i].stem : ''],
      apix: () => { const r = rows[i], im = r && imgs.get(r.stem); return r && r.apix && r.nx && im && im.naturalWidth ? r.apix * r.nx / im.naturalWidth : 0; }});
    const show = () => {
      const r = rows[i];
      side.innerHTML = `<div class="lbnav"><button id="sglp" aria-label="previous">‹</button><span class="muted">${i + 1} of ${rows.length}</span><button id="sgln" aria-label="next">›</button><span class="grow"></span><button id="sglx" aria-label="close" title="close (Esc)">✕</button></div>
        <h3>${esc(r.stem)}</h3>
        <dl><dt>Micrograph of</dt><dd>${esc(r.mc_name || '–')}</dd>${r.defocus_a ? `<dt>Defocus</dt><dd>${(r.defocus_a / 1e4).toFixed(2)} µm</dd>` : ''}${r.ctf_fit_a ? `<dt>CTF fit</dt><dd>${(+r.ctf_fit_a).toFixed(2)} Å</dd>` : ''}${r.apix ? `<dt>Pixel</dt><dd>${(+r.apix).toFixed(3)} Å · ${r.nx} × ${r.ny}</dd>` : ''}<dt>Starred</dt><dd>${r.starred ? new Date(r.starred * 1000).toLocaleString() : '–'}${r.where ? ' on ' + esc(r.where.slice(0, 3)) : ''}</dd></dl>
        <div class="star-pop" style="position:static;width:auto;box-shadow:none" id="sglt"></div>
        <div class="row"><button class="you" id="sgls" title="the full-size micrograph rendered with the options of the page (low-pass, contrast, picks, scale bar)">Save image</button>
          <select id="sglz" aria-label="image size">${[[0, 'full size'], [4096, '4096 px'], [2048, '2048 px'], [1024, '1024 px']].map(([k, l]) => `<option value="${k}" ${+v.size === k ? 'selected' : ''}>${l}</option>`).join('')}</select>
          <button class="quiet" id="sglu">${get(r.stem) ? 'Unstar' : 'Star again'}</button></div>
        <div class="muted">The picture here is the binned preview; Save image renders the micrograph's own file.</div>`;
      tagEditor(side.querySelector('#sglt'), r.stem, 'micrograph', j.name);
      side.querySelector('#sglp').onclick = () => go(-1); side.querySelector('#sgln').onclick = () => go(1); side.querySelector('#sglx').onclick = close;
      side.querySelector('#sgls').onclick = () => download(imageUrl(r));
      side.querySelector('#sglz').onchange = e => { v.size = +e.target.value; save(); syncTools(); };
      side.querySelector('#sglu').onclick = async () => { try { await toggle(r.stem, {job: j.name}); } catch (e) { /* toast said */ } show(); };
      loadImg(r, () => loadPicks(r, () => { if (rows[i] === r) draw(cv, r, true); }));
      const nx = rows[i + 1]; if (nx) loadImg(nx, () => {});
    };
    const go = k => { i = Math.max(0, Math.min(rows.length - 1, i + k)); show(); };
    const key = e => {
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      if (e.key === 'Escape') close(); else if (e.key === 'ArrowLeft') go(-1); else if (e.key === 'ArrowRight') go(1);
      else return;
      e.preventDefault(); e.stopPropagation();
    };
    const close = () => { document.removeEventListener('keydown', key, true); lb.remove(); fill(); };
    lb.onclick = e => { if (e.target === lb || e.target.classList.contains('lbm')) close(); };
    document.addEventListener('keydown', key, true);
    show();
    side.querySelector('#sgln').focus();
  };

  const syncTools = () => {
    const t = $$('.sg-tools'); if (!t) return;
    $$('#sglpv').textContent = v.lp ? v.lp + ' Å' : 'off'; $$('#sgct').value = v.contrast; $$('#sgctv').textContent = (+v.contrast).toFixed(1) + '×';
    $$('#sgsz').value = String(v.size);
  };
  const render = async () => {
    try { d = await api('/api/project/starred?job=' + encodeURIComponent(j.name)); } catch (e) { st.innerHTML = `<div class="warn err">${esc(e.message)}</div>`; return; }
    if (!alive()) return;
    if (v.picks && !d.picks.some(p => p.name === v.picks)) v.picks = '';
    const tsN = (d.new_tilt_series || []).length, tsG = (d.gone_tilt_series || []).length, ed = (d.edited || []).length;
    const ch = d.new.length + d.gone.length + tsN + tsG + ed;     // (tilt series and tag / note edits: Update too)
    const parts = [d.new.length ? `<b>${d.new.length}</b> micrograph${d.new.length === 1 ? '' : 's'} starred since this snapshot` : '',
      d.gone.length ? `<b>${d.gone.length}</b> unstarred since` : '',
      tsN ? `<b>${tsN}</b> tilt series starred since` : '', tsG ? `<b>${tsG}</b> tilt series unstarred since` : '',
      ed ? `<b>${ed}</b> with tags or notes changed` : ''].filter(Boolean);
    st.innerHTML = `<div class="sg-page">
      ${ch ? `<div class="sg-note" role="status"><span>${parts.join(' · ')}.</span>
        <button class="you" id="sgup" title="${d.updatable ? 'take the stars again into this job' : 'a job uses this one: a new Starred micrographs job takes the stars'}">${d.updatable ? 'Update' : 'Update as a new job'}</button></div>` : ''}
      <div class="sg-tools">
        <div class="sg-filt" id="sgfilt" role="group" aria-label="show the micrographs with a tag"></div><span class="grow"></span>
        <label>Low-pass <input type="range" id="sglp" min="0" max="60" step="1" value="${v.lp}"><b class="v" id="sglpv"></b></label>
        <label>Contrast <input type="range" id="sgct" min="0.5" max="3" step="0.1" value="${v.contrast}"><b class="v" id="sgctv"></b></label>
        <span id="sgmdc"></span>
        <label>Picks <select id="sgpk"><option value="">none</option>${d.picks.map(p => `<option value="${esc(p.name)}" ${p.name === v.picks ? 'selected' : ''}>${esc(p.name.slice(0, 3))} ${esc((typeof types !== 'undefined' && types[p.type] && types[p.type].name) || p.type)}</option>`).join('')}</select></label>
        ${window.CelerisPickStyle ? CelerisPickStyle.picks.menu('sgps', {label: 'Colour', title: 'colour and width of the picks (every page)'}) : ''}
        <label><input type="checkbox" id="sgbar" ${v.bar ? 'checked' : ''}> Scale bar</label>
        <label>Bar <select id="sgbs"><option value="light" ${v.barStyle !== 'dark' ? 'selected' : ''}>white</option><option value="dark" ${v.barStyle === 'dark' ? 'selected' : ''}>black</option></select></label>
        <label>Save at <select id="sgsz">${[[0, 'full size'], [4096, '4096 px'], [2048, '2048 px'], [1024, '1024 px']].map(([k, l]) => `<option value="${k}">${l}</option>`).join('')}</select></label>
        <button class="go" id="sgall" title="every micrograph shown (the tag filter), rendered from its own file with these options, in one zip">Save all (zip)</button>
      </div>
      <div class="sg-grid" id="sggrid"></div>
      ${d.tilt_series && d.tilt_series.length ? `<div class="sg-ts"><b>Starred tilt series</b> (${d.tilt_series.length}): ${d.tilt_series.map(t => esc(t.name) + (t.tags.length ? ` <span class="sg-chip">${t.tags.map(esc).join(', ')}</span>` : '')).join(' · ')}</div>` : ''}
      <div class="muted" style="font-size:12.5px">Snapshot of ${new Date((d.made || 0) * 1000).toLocaleString()}${d.micrographs ? ` · the set is the starred micrographs of ${esc(d.micrographs)}: give this job as the micrographs of a picking job (Pick, Pick by hand…) to pick only these` : ''}. Click a micrograph to see it large, change its tags or save it.</div></div>`;
    syncTools();
    $$('#sglp').oninput = e => { v.lp = +e.target.value; save(); syncTools(); redrawAll(); };
    $$('#sgct').oninput = e => { v.contrast = +e.target.value; save(); syncTools(); redrawAll(); };
    sgMd = CelerisMicDisplay.controls($$('#sgmdc'), redrawAll);
    $$('#sgpk').onchange = e => { v.picks = e.target.value; redrawAll(); };
    $$('#sgbar').onchange = e => { v.bar = e.target.checked; save(); redrawAll(); };
    $$('#sgbs').onchange = e => { v.barStyle = e.target.value; save(); redrawAll(); };
    $$('#sgsz').onchange = e => { v.size = +e.target.value; save(); };
    $$('#sgall').onclick = () => { const rs = rowsShown().filter(r => r.mc); if (!rs.length) return toast('nothing to save'); toast(`rendering ${rs.length} micrograph${rs.length === 1 ? '' : 's'}…`); download(zipUrl(v.tag ? rs.map(r => r.stem) : null)); };
    if (window.CelerisPickStyle) { CelerisPickStyle.picks.bind($$('.sg-tools')); CelerisPickStyle.picks.on(redrawAll, st); }
    if ($$('#sgup')) $$('#sgup').onclick = async () => {
      try { const r = await api('/api/project/starred/update', {job: j.name}); if (ctx.open) await ctx.open(r.job); else render(); } catch (e) { toast(e.message); }
    };
    fill();
  };
  on(() => { if (!d || !alive()) return; fill(); const n = new Set(d.rows.map(r => r.stem)); if (!$$('#sgup') && all('micrograph').some(r => !n.has(r.name))) render(); }, st);
  render();
}
window.CelerisStarred = {mount};
})();
