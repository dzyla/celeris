// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The job page's Log panel: the whole run log, virtualised (only the rows in view are in the page; lines come by range
// from /api/project/logview/lines, 500 at a time, so a 100k-line log opens at once), a search with its count and
// next / previous (Enter / Shift+Enter; case-insensitive, /logview/search), the errors, tracebacks, warnings and run
// starts (logview.py's marks) as buttons that step through them and as ticks on a rail beside the text, Follow (on
// while the job runs: the view stays at the end; scrolling up stops it, scrolling back to the end starts it again),
// line numbers to choose lines (click, Shift+click) and Copy, and a link to the file.
//   v = CelerisLog.mount(el, {job, api, status, href})   href: the log file's address (download); status: 'running' follows
//   v.jumpTo(line) / v.jumpTime(epoch s) / v.stop()
// Pure parts (node: tests/test_logview_js.py): rowsInView, nextHit, segments, stampLen, mergeLines.
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisLog = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const CHUNK = 500, ROW = 18, OVER = 30, KEEP = 80;     // lines per request, row height (px), rows drawn beyond the view, chunks kept
  const KINDS = [['error', 'Errors', 'lines with FAILED, an exception or "error:"'], ['traceback', 'Tracebacks', 'Python tracebacks'],
    ['warning', 'Warnings', 'lines with "warning:" or [warn]'], ['run', 'Runs', 'each start of the job (a resumed or restarted job has several)']];

  // rows a..b (b exclusive) to draw for a scroll position: the view and OVER rows either side
  function rowsInView(top, height, row, n, over = OVER) {
    const a = Math.max(0, Math.floor(top / row) - over), b = Math.min(n, Math.ceil((top + height) / row) + over);
    return [a, Math.max(a, b)];
  }
  // the hit to go to from line `at`: dir 1 the first hit after it (wrapping), -1 the last before it; `inclusive`: at itself counts
  function nextHit(hits, at, dir, inclusive = false) {
    if (!hits.length) return -1;
    if (dir > 0) {
      for (let k = 0; k < hits.length; k++) if (hits[k] > at || (inclusive && hits[k] === at)) return k;
      return 0;
    }
    for (let k = hits.length - 1; k >= 0; k--) if (hits[k] < at || (inclusive && hits[k] === at)) return k;
    return hits.length - 1;
  }
  // a line's text cut where it matches q (case-insensitive): [[text, matched], ...]
  function segments(text, q) {
    if (!q) return [[text, false]];
    const out = [], lo = text.toLowerCase(), ql = q.toLowerCase();
    let i = 0;
    for (;;) {
      const k = lo.indexOf(ql, i);
      if (k < 0) break;
      if (k > i) out.push([text.slice(i, k), false]);
      out.push([text.slice(k, k + ql.length), true]);
      i = k + ql.length;
    }
    if (i < text.length || !out.length) out.push([text.slice(i), false]);
    return out;
  }
  // the length of a line's time stamp ("2026-11-01 01:30:05 " and an old " -0700"), 0 without one
  function stampLen(text) {
    const m = /^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?: [+-]\d{4})? ?/.exec(text);
    return m ? m[0].length : 0;
  }
  // lines a..b as text from cached chunks (chunk k holds lines k*size ..); null when one is missing
  function mergeLines(chunks, a, b, size = CHUNK) {
    const out = [];
    for (let i = a; i <= b; i++) {
      const c = chunks.get(Math.floor(i / size));
      if (!c || c[i % size] === undefined) return null;
      out.push(c[i % size]);
    }
    return out.join('\n');
  }
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const fmt = n => Number(n).toLocaleString('en-US');

  function style() {
    if (document.getElementById('lgv-css')) return;
    const s = document.createElement('style'); s.id = 'lgv-css';
    s.textContent = `
  .lgv { display: flex; flex-direction: column; gap: 6px; }
  .lgv .lgbar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
  .lgv .lgq { width: min(280px, 100%); }
  .lgv .lgn { font-size: 12px; min-width: 64px; }
  .lgv .lgp, .lgv .lgx { padding: 4px 8px; }
  .lgv .lgk { display: inline-flex; flex-wrap: wrap; gap: 4px; }
  .lgv .lgkb { padding: 3px 9px; font-size: 12px; }
  .lgv .lgkb.k-error, .lgv .lgkb.k-traceback { border-color: color-mix(in srgb, var(--bad) 55%, var(--line)); }
  .lgv .lgkb.k-warning { border-color: color-mix(in srgb, var(--you) 50%, var(--line)); }
  .lgv .lgkb.k-run { border-color: color-mix(in srgb, var(--data) 45%, var(--line)); }
  .lgv .lgsp { flex: 1; }
  .lgv .lgfol { display: inline-flex; align-items: center; gap: 5px; margin: 0; font-size: 12.5px; color: var(--ink2); }
  .lgv .lgd { font-size: 12.5px; }
  .lgv .lgbody { position: relative; display: grid; grid-template-columns: 1fr 12px; gap: 4px; }
  .lgv .lgscroll { height: min(64vh, 640px); min-height: 220px; overflow: auto; background: var(--surface); border-radius: 8px;
                   font: 12px/18px ui-monospace, Menlo, Consolas, monospace; outline-offset: -2px; }
  .lgv .lgspace { position: relative; min-width: 100%; }
  .lgv .lgrows { position: absolute; left: 0; top: 0; right: 0; }
  .lgv .lgr { position: absolute; left: 0; height: 18px; min-width: 100%; width: max-content; white-space: pre; color: var(--ink2); padding-right: 12px; }
  .lgv .lgno { display: inline-block; width: 7ch; padding-right: 1ch; margin-right: 1ch; text-align: right; color: var(--ink3); cursor: pointer;
               user-select: none; border-right: 1px solid var(--line); }
  .lgv .lgno:hover { color: var(--ink); }
  .lgv .lgts { color: var(--ink3); }
  .lgv .lgr.k-warning { color: var(--you); background: color-mix(in srgb, var(--you) 7%, transparent); }
  .lgv .lgr.k-error, .lgv .lgr.k-traceback { color: var(--bad); background: color-mix(in srgb, var(--bad) 9%, transparent); }
  .lgv .lgr.k-run { color: var(--ink); box-shadow: inset 0 1px 0 color-mix(in srgb, var(--data) 50%, transparent); }
  .lgv .lgr.sel { background: color-mix(in srgb, var(--data) 18%, transparent); }
  .lgv .lgr.sel .lgno { color: var(--data); }
  .lgv .lgr.cur { outline: 1px solid var(--data); outline-offset: -1px; }
  .lgv .lgr.flash { animation: lgflash 1.5s ease-out; }
  @keyframes lgflash { from { background: color-mix(in srgb, var(--data) 35%, transparent); } }
  .lgv mark { background: color-mix(in srgb, var(--you) 45%, transparent); color: var(--ink); border-radius: 2px; }
  .lgv .lgr.cur mark { background: var(--you); color: #1b1404; }
  .lgv .lgrail { width: 12px; height: min(64vh, 640px); min-height: 220px; background: var(--well); border-radius: 6px; cursor: pointer; }
  .lgv .lgfoot { font-size: 12px; }`;
    document.head.appendChild(s);
  }

  function mount(el, o) {
    style();
    const job = o.job, api = o.api, q = s => el.querySelector(s);
    el.innerHTML = `<div class="lgv">
      <div class="lgbar"><input type="search" class="lgq" placeholder="Search the log" aria-label="search the log (Enter: next, Shift+Enter: previous)" title="case-insensitive; Enter: next, Shift+Enter: previous">
        <span class="lgn muted" aria-live="polite"></span>
        <button type="button" class="quiet lgp" title="previous match (Shift+Enter)" aria-label="previous match">↑</button><button type="button" class="quiet lgx" title="next match (Enter)" aria-label="next match">↓</button>
        <span class="lgk">${KINDS.map(([k, l, t]) => `<button type="button" class="lgkb k-${k}" data-k="${k}" title="${esc(t)}: click for the next one, Shift+click for the one before" hidden>${l} <b>0</b></button>`).join('')}</span>
        <span class="lgsp"></span>
        <label class="tog lgfol" title="stay at the end of the log while the job writes it; scrolling up stops it, scrolling to the end starts it again"><input type="checkbox" class="lgf"> Follow</label>
        <button type="button" class="quiet lgc" title="copy the chosen lines (click a line number, Shift+click another)" disabled>Copy</button>
        ${o.href ? `<a class="lgd" href="${esc(o.href)}" download title="the whole log file">Download</a>` : ''}</div>
      <div class="lgbody"><div class="lgscroll" tabindex="0" role="log" aria-label="run log"><div class="lgspace"><div class="lgrows"></div></div></div>
        <canvas class="lgrail" aria-hidden="true" title="errors, warnings and runs in the log: click to go there"></canvas></div>
      <div class="lgfoot muted"></div></div>`;
    const sc = q('.lgscroll'), space = q('.lgspace'), rows = q('.lgrows'), rail = q('.lgrail');
    const S = {n: 0, bytes: 0, status: o.status || '', marks: [], counts: {}, capped: false, chunks: new Map(), pending: new Set(),
               hits: [], total: 0, hcapped: false, hk: -1, query: '', follow: o.status === 'running', sel: null, flash: -1,
               timer: 0, dead: false, progTop: null, gen: 0, drawn: '', loaded: false};
    q('.lgf').checked = S.follow;
    const url = (p, a) => `/api/project/logview/${p}?job=${encodeURIComponent(job)}${a || ''}`;

    // ---- data
    async function fetchChunk(k) {
      if (S.pending.has(k) || S.dead) return;
      S.pending.add(k);
      const gen = S.gen;
      try {
        const d = await api(url('lines', `&start=${k * CHUNK}&count=${CHUNK}`));
        if (S.dead || gen !== S.gen) return;
        S.chunks.set(k, d.lines);
        if (S.chunks.size > KEEP) {             // the chunks farthest from the view out
          const mid = Math.floor(sc.scrollTop / ROW / CHUNK);
          const far = [...S.chunks.keys()].sort((a, b) => Math.abs(b - mid) - Math.abs(a - mid));
          far.slice(0, S.chunks.size - KEEP).forEach(x => S.chunks.delete(x));
        }
      } catch (e) { /* drawn as … ; the next draw asks again */ }
      finally { S.pending.delete(k); }
      draw(true);
    }
    async function index() {
      let d;
      if (S.dead || !el.isConnected) { S.dead = true; return; }   // (the page moved on)
      if (S.loaded && document.hidden) { clearTimeout(S.timer); S.timer = setTimeout(index, 2500); return; }   // (a hidden tab waits)
      try { d = await api(url('index')); } catch (e) { q('.lgfoot').textContent = e.message; clearTimeout(S.timer); S.timer = setTimeout(index, 5000); return; }
      if (S.dead) return;
      const grew = d.lines !== S.n || d.bytes !== S.bytes;
      if (d.lines < S.n || (d.bytes < S.bytes)) { S.chunks.clear(); S.gen++; }   // replaced (a restarted job)
      else if (grew && S.n) {                     // the chunks holding the old last line (it may have been partial) onwards
        const k0 = Math.floor(Math.max(0, S.n - 1) / CHUNK);
        for (const k of [...S.chunks.keys()]) if (k >= k0) S.chunks.delete(k);
      }
      Object.assign(S, {n: d.lines, bytes: d.bytes, status: d.status, marks: d.marks || [], counts: d.counts || {}, capped: !!d.marks_capped});
      space.style.height = Math.max(S.n * ROW, 1) + 'px';
      q('.lgk').querySelectorAll('.lgkb').forEach(b => { const c = S.counts[b.dataset.k] || 0; b.hidden = !c; b.querySelector('b').textContent = fmt(c); });
      if (!S.loaded) { S.loaded = true; if (S.follow || ['failed', 'cancelled'].includes(S.status)) toEnd(); }
      else if (grew && S.follow) toEnd();
      if (grew && S.query) search(true);
      foot(); drawRail(); draw(true);
      clearTimeout(S.timer);
      if (S.status === 'running' || S.status === 'queued') S.timer = setTimeout(index, 2500);
      else if (S.follow) { S.follow = false; q('.lgf').checked = false; }
    }
    const foot = () => {
      const sel = S.sel ? ` · lines ${fmt(S.sel[0] + 1)}${S.sel[1] > S.sel[0] ? '–' + fmt(S.sel[1] + 1) : ''} chosen` : ' · click a line number to choose lines for Copy';
      q('.lgfoot').textContent = S.n ? `${fmt(S.n)} lines · ${(S.bytes / 1e6).toFixed(S.bytes < 1e6 ? 2 : 1)} MB${S.status === 'running' ? ' · the job is running' : ''}${sel}${S.capped ? ' · marks: the first 20,000' : ''}`
        : 'No run log for this job.';
      q('.lgc').disabled = !S.sel;
    };

    // ---- drawing
    function draw(force) {
      if (S.dead || !el.isConnected) return;
      const [a, b] = rowsInView(sc.scrollTop, sc.clientHeight || 400, ROW, S.n);
      const key = `${a}:${b}:${S.query}:${S.hk}:${S.sel}:${S.flash}:${S.n}`;
      if (!force && key === S.drawn) return;
      S.drawn = key;
      const cur = S.hk >= 0 ? S.hits[S.hk] : -1, kindOf = new Map();
      for (const [i, k] of S.marks) if (i >= a && i < b && !kindOf.has(i)) kindOf.set(i, k);
      const need = new Set(), html = [];
      for (let i = a; i < b; i++) {
        const c = S.chunks.get(Math.floor(i / CHUNK)), t = c ? c[i % CHUNK] : undefined;
        if (t === undefined) need.add(Math.floor(i / CHUNK));
        const k = kindOf.get(i), on = S.sel && i >= S.sel[0] && i <= S.sel[1];
        let body = '…';
        if (t !== undefined) {
          const sl = stampLen(t);
          body = (sl ? `<span class="lgts">${esc(t.slice(0, sl))}</span>` : '') + segments(t.slice(sl), S.query).map(([s, m]) => m ? `<mark>${esc(s)}</mark>` : esc(s)).join('');
        }
        html.push(`<div class="lgr${k ? ' k-' + k : ''}${i === cur ? ' cur' : ''}${on ? ' sel' : ''}${i === S.flash ? ' flash' : ''}" style="top:${i * ROW}px" data-i="${i}"><span class="lgno" data-i="${i}">${i + 1}</span><span class="lgt">${body}</span></div>`);
      }
      rows.innerHTML = html.join('');
      need.forEach(fetchChunk);
    }
    function drawRail() {
      const h = rail.clientHeight, w = rail.clientWidth;
      if (!h || !w) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      rail.width = Math.round(w * dpr); rail.height = Math.round(h * dpr);
      const g = rail.getContext('2d'), cs = getComputedStyle(el);
      const col = {error: cs.getPropertyValue('--bad').trim() || '#e5484d', traceback: cs.getPropertyValue('--bad').trim() || '#e5484d',
                   warning: cs.getPropertyValue('--you').trim() || '#f2b33d', run: cs.getPropertyValue('--data').trim() || '#3ccfe0'};
      g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
      const n = Math.max(S.n, 1), y = i => 2 + (h - 4) * (i + 0.5) / n;
      for (const [i, k] of S.marks) if (k === 'warning') { g.fillStyle = col.warning; g.fillRect(2, y(i) - 1, w - 4, 2); }   // warnings under errors
      for (const [i, k] of S.marks) if (k !== 'warning') { g.fillStyle = col[k]; g.fillRect(k === 'run' ? 0 : 1, y(i) - 1.5, k === 'run' ? w : w - 2, 3); }
      if (S.hits.length) { g.fillStyle = cs.getPropertyValue('--ink2').trim() || '#aaa'; for (const i of S.hits) g.fillRect(w - 3, y(i) - 0.5, 3, 1); }
      // the view
      g.strokeStyle = cs.getPropertyValue('--ink3').trim() || '#777'; g.lineWidth = 1;
      const t0 = sc.scrollTop / ROW, t1 = (sc.scrollTop + sc.clientHeight) / ROW;
      g.strokeRect(0.5, y(t0) - 0.5, w - 1, Math.max(3, y(t1) - y(t0)));
    }
    // ---- moving
    const setTop = px => { sc.scrollTop = px; S.progTop = sc.scrollTop; };   // (read back: the browser clamps it)
    const toEnd = () => setTop(S.n * ROW);
    function jumpTo(line, {flash = true} = {}) {
      line = Math.max(0, Math.min(S.n - 1, line | 0));
      if (S.follow) { S.follow = false; q('.lgf').checked = false; }
      const vis = sc.clientHeight || 400;
      if (line * ROW < sc.scrollTop + ROW || line * ROW > sc.scrollTop + vis - 2 * ROW) setTop(Math.max(0, line * ROW - vis / 3));
      if (flash) { S.flash = line; clearTimeout(S.flashT); S.flashT = setTimeout(() => { S.flash = -1; draw(true); }, 1600); }
      draw(true); drawRail();
    }
    const topLine = () => Math.floor((sc.scrollTop + 2 * ROW) / ROW);
    sc.addEventListener('scroll', () => {
      if (S.progTop != null && Math.abs(sc.scrollTop - S.progTop) < 1) { /* moved by this page */ }
      else {                                      // the user: Follow while at the end
        S.progTop = null;
        const atEnd = sc.scrollTop + sc.clientHeight >= sc.scrollHeight - ROW;
        if (atEnd !== S.follow && (S.status === 'running' || !atEnd)) { S.follow = atEnd && S.status === 'running'; q('.lgf').checked = S.follow; }
      }
      draw(); drawRail();
    }, {passive: true});
    q('.lgf').onchange = e => { S.follow = e.target.checked; if (S.follow) toEnd(); };
    // ---- search
    let sTimer = 0;
    async function search(keep) {
      const qs = q('.lgq').value.trim();
      S.query = qs;
      if (!qs) { S.hits = []; S.total = 0; S.hk = -1; q('.lgn').textContent = ''; draw(true); drawRail(); return; }
      let d;
      try { d = await api(url('search', '&q=' + encodeURIComponent(qs))); } catch (e) { q('.lgn').textContent = e.message; return; }
      if (S.dead || q('.lgq').value.trim() !== qs) return;
      const was = S.hk >= 0 ? S.hits[S.hk] : -1;
      S.hits = d.hits; S.total = d.total; S.hcapped = d.capped;
      if (keep && was >= 0) S.hk = Math.max(0, S.hits.indexOf(was));
      else { S.hk = nextHit(S.hits, topLine(), 1, true); if (S.hk >= 0) jumpTo(S.hits[S.hk], {flash: false}); }
      showCount(); draw(true); drawRail();
    }
    const showCount = () => {
      q('.lgn').textContent = !S.query ? '' : !S.total ? 'no match' : `${fmt(S.hk + 1)} of ${fmt(S.total)}${S.hcapped ? ' (first ' + fmt(S.hits.length) + ')' : ''}`;
    };
    const step = dir => {
      if (!S.hits.length) return;
      const at = S.hk >= 0 ? S.hits[S.hk] : topLine();
      S.hk = nextHit(S.hits, at, dir);
      jumpTo(S.hits[S.hk], {flash: false}); showCount(); draw(true);
    };
    q('.lgq').addEventListener('input', () => { clearTimeout(sTimer); sTimer = setTimeout(() => search(false), 250); });
    q('.lgq').addEventListener('keydown', e => {
      if (e.key !== 'Enter') return;
      e.preventDefault();
      if (q('.lgq').value.trim() !== S.query) { clearTimeout(sTimer); search(false); return; }
      step(e.shiftKey ? -1 : 1);
    });
    q('.lgp').onclick = () => step(-1); q('.lgx').onclick = () => step(1);
    // ---- marks: the next (Shift: previous) of a kind after the line at the top of the view
    q('.lgk').addEventListener('click', e => {
      const b = e.target.closest('.lgkb'); if (!b) return;
      const ls = S.marks.filter(m => m[1] === b.dataset.k).map(m => m[0]);
      if (!ls.length) return;
      const ref = S.lastMark && S.lastMark[0] === b.dataset.k ? S.lastMark[1] : topLine() - 1;
      const k = nextHit(ls, ref, e.shiftKey ? -1 : 1);
      S.lastMark = [b.dataset.k, ls[k]];
      jumpTo(ls[k]);
      b.title = `${KINDS.find(x => x[0] === b.dataset.k)[2]}: ${k + 1} of ${ls.length} (line ${fmt(ls[k] + 1)}); Shift+click: the one before`;
    });
    rail.addEventListener('click', e => {
      const r = rail.getBoundingClientRect(), y = e.clientY - r.top, h = r.height, n = Math.max(S.n, 1);
      let best = null, bd = 5;
      for (const [i] of S.marks) { const d = Math.abs(2 + (h - 4) * (i + 0.5) / n - y); if (d < bd) { bd = d; best = i; } }
      if (best != null) jumpTo(best);
      else { if (S.follow) { S.follow = false; q('.lgf').checked = false; } setTop(Math.max(0, (y / h) * S.n * ROW - sc.clientHeight / 2)); }
    });
    // ---- choosing lines and Copy
    rows.addEventListener('click', e => {
      const no = e.target.closest('.lgno'); if (!no) return;
      const i = +no.dataset.i;
      S.sel = e.shiftKey && S.sel ? [Math.min(S.anchor, i), Math.max(S.anchor, i)] : (S.sel && S.sel[0] === i && S.sel[1] === i ? null : [i, i]);
      if (!e.shiftKey) S.anchor = i;
      foot(); draw(true);
    });
    async function copy() {
      if (!S.sel) return;
      const [a, b] = S.sel;
      if (b - a > 200000) { q('.lgfoot').textContent = 'too many lines to copy: choose fewer (or Download the file)'; return; }
      let text = mergeLines(S.chunks, a, b);
      if (text == null) {
        const parts = [];
        for (let s = a; s <= b; s += 2000) parts.push(...(await api(url('lines', `&start=${s}&count=${Math.min(2000, b - s + 1)}`))).lines);
        text = parts.join('\n');
      }
      try { await navigator.clipboard.writeText(text); }
      catch (e) {                                 // (no clipboard API: a plain page without https)
        const ta = document.createElement('textarea'); ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
        document.body.appendChild(ta); ta.select(); try { document.execCommand('copy'); } catch (e2) {} ta.remove();
      }
      q('.lgfoot').textContent = `copied ${fmt(b - a + 1)} line${b > a ? 's' : ''}`;
      setTimeout(foot, 2500);
    }
    q('.lgc').onclick = copy;
    sc.addEventListener('keydown', e => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'c' && S.sel && !String(window.getSelection() || '')) { e.preventDefault(); copy(); }
      if ((e.ctrlKey || e.metaKey) && e.key === 'f') { e.preventDefault(); q('.lgq').focus(); q('.lgq').select(); }
      if (e.key === 'End') { e.preventDefault(); S.follow = S.status === 'running'; q('.lgf').checked = S.follow; toEnd(); }
      if (e.key === 'Home') { e.preventDefault(); jumpTo(0, {flash: false}); }
    });
    const ro = new ResizeObserver(() => { draw(true); drawRail(); });
    ro.observe(sc);
    index();
    return {
      jumpTo(line) { if (S.loaded) jumpTo(line); else setTimeout(() => this.jumpTo(line), 150); },
      async jumpTime(t) {
        try { const d = await api(url('at', '&t=' + encodeURIComponent(t))); if (!S.loaded) await index(); jumpTo(d.line); }
        catch (e) { /* the log stays where it is */ }
      },
      stop() { S.dead = true; clearTimeout(S.timer); clearTimeout(sTimer); ro.disconnect(); },
      get state() { return S; },
    };
  }
  return {mount, rowsInView, nextHit, segments, stampLen, mergeLines, CHUNK, ROW};
});
