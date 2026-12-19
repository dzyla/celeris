// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The "Every micrograph" panel's limits and selections (dash.js stageMicPanel: MotionCtf / Extract pages and the Live
// session's Motion stage). Every plotted statistic has a limit (low and / or high, as the Curate job has: curate.py,
// miclimits.py); micrographs can be left out or kept by hand (overriding the limits); a box / lasso selection on a
// scatter, or a drag on its histogram, selects micrographs: shown on every plot (linked), used as limits, or marked by
// hand. Saved per MotionCtf job (/api/project/miclimits), carried into the Curate job "Review with these limits..." makes.
// The pure part (DEFS, judge, fromValues, ...) has no DOM: tests/test_miclimits.py runs it with node.
(function () {
  'use strict';
  // k: the panel's column; lo / hi: the Curate settings of its low / high limit (no key: that side has none);
  // scale: shown = value / scale; common: an input in the row by default (the others behind "+ limit")
  const DEFS = [
    {k: 'ctf_fit_a', name: 'CTF fit', lab: 'CTF fit worse than', unit: 'Å', hi: 'max_ctf_fit_a', step: 0.5, common: true},
    {k: 'defocus_a', name: 'defocus', lab: 'defocus', unit: 'µm', scale: 1e4, lo: 'min_defocus_a', hi: 'max_defocus_a', step: 0.1, common: true},
    {k: 'astigmatism_a', name: 'astigmatism', lab: 'astigmatism over', unit: 'Å', hi: 'max_astigmatism_a', step: 100, common: true},
    {k: 'ice_a', name: 'ice thickness', lab: 'ice', unit: 'Å', lo: 'min_ice_a', hi: 'max_ice_a', step: 10, common: true},
    {k: 'ctf_rings', name: 'Thon rings', lab: 'Thon rings under', unit: '', lo: 'min_ctf_rings', step: 0.5},
    {k: 'ctf_score', name: 'CTF fit score', lab: 'CTF score under', unit: '', lo: 'min_ctf_score', step: 0.01},
    {k: 'phase_shift_deg', name: 'phase shift', lab: 'phase shift', unit: '°', lo: 'min_phase_shift_deg', hi: 'max_phase_shift_deg', step: 1},
    {k: 'drift_a', name: 'total drift', lab: 'drift over', unit: 'Å', hi: 'max_drift_a', step: 1},
    {k: 'local_rms_a', name: 'local motion', lab: 'local motion over', unit: 'Å', hi: 'max_local_rms_a', step: 0.1},
    {k: 'tilt_deg', name: 'ice tilt', lab: 'ice tilt over', unit: '°', hi: 'max_ctf_tilt_deg', step: 1},
    {k: 'ice_ring', name: 'water ring', lab: 'water ring over', unit: '%', hi: 'max_ice_ring', step: 0.1},
  ];
  const BY = Object.fromEntries(DEFS.map(d => [d.k, d]));
  const sides = d => [!!d.lo, !!d.hi];

  // the limits a row is outside of (a missing value never fails, as curate.judge; a tilted micrograph's CTF-fit limit
  // is at least its ctf_fit_floor_a, the resolution its defocus spread allows: curate.tilt_fit_floor)
  function failed(r, lim) {
    const out = [];
    for (const d of DEFS) {
      if (d.k === 'ctf_rings' && r.ctf_rings_exempt) continue;
      const v = r[d.k], l = lim[d.k];
      if (v == null || !l || !Number.isFinite(+v)) continue;
      let hi = l[1];
      if (hi != null && d.k === 'ctf_fit_a' && r.ctf_fit_floor_a != null && Number.isFinite(+r.ctf_fit_floor_a)) hi = Math.max(hi, +r.ctf_fit_floor_a);
      if ((l[0] != null && v < l[0]) || (hi != null && v > hi)) out.push(d.k);
    }
    // the fixed rule (miclimits.judge_limits, curate drop_failed_ctf): a CTF fit failed with no Thon rings or at a
    // search bound is left out - decided per row by the server with Curate's own rule (micview: ctf_failed_drop =
    // curate.failed_drops), so the page, Curate and the Extract gate agree; not one failed only by the halves' test
    const cf = lim.ctf_failed;
    if (cf && cf[1] != null && r.ctf_failed && r.ctf_failed_drop) out.push('ctf_failed');
    return out;
  }
  // every row's verdict: out[i] = left out (by hand, or outside a limit and not kept by hand); by = rows outside each
  // limit; byHand = left out by hand; rescued = kept by hand though outside a limit
  function judge(rows, lim, hand) {
    hand = hand || {};
    const out = new Array(rows.length), by = {};
    let n = 0, byHand = 0, rescued = 0, limits = 0;
    rows.forEach((r, i) => {
      const f = failed(r, lim), h = hand[r.stem];
      f.forEach(k => { by[k] = (by[k] || 0) + 1; });
      if (f.length) limits++;
      out[i] = h === false || (h !== true && f.length > 0);
      if (h === false) byHand++;
      if (h === true && f.length) rescued++;
      if (out[i]) n++;
    });
    return {out, n, by, byHand, rescued, limits, total: rows.length};
  }
  // the flags that apply under these limits (curate.flag_limits): a flag {k: [lo, hi]} (curate.FLAGS, the server's
  // flag_defs) on each side where the limit is open or looser than the flag (a limit at the flag or inside it replaces
  // it); `under` (flag_under_limit): flagged only between the flag and a looser limit, never without a limit
  function flagLimits(lim, defs, under) {
    const out = {}, u = new Set(under || []);
    Object.entries(defs || {}).forEach(([k, f]) => {
      const l = lim[k] || [null, null], nu = !u.has(k);
      const g = [f[0] != null && ((l[0] == null && nu) || (l[0] != null && l[0] < f[0])) ? f[0] : null,
        f[1] != null && ((l[1] == null && nu) || (l[1] != null && l[1] > f[1])) ? f[1] : null];
      if (g[0] != null || g[1] != null) out[k] = g;
    });
    return out;
  }
  // rows kept although flagged: n, by {k: count} (only rows not left out: out from judge)
  function flagged(rows, lim, defs, out, under) {
    const fl = flagLimits(lim, defs, under), by = {};
    let n = 0;
    if (!Object.keys(fl).length) return {n, by, flags: fl};
    rows.forEach((r, i) => {
      if (out && out[i]) return;
      const f = failed(r, fl);
      f.forEach(k => { by[k] = (by[k] || 0) + 1; });
      if (f.length) n++;
    });
    return {n, by, flags: fl};
  }
  // a number rounded outward to 3 significant digits (a limit from a selection keeps every selected value inside)
  function outward(v, up) {
    if (v == null || !Number.isFinite(v) || v === 0) return v;
    const e = Math.pow(10, Math.floor(Math.log10(Math.abs(v))) - 2);
    return +((up ? Math.ceil(v / e) : Math.floor(v / e)) * e).toPrecision(12);
  }
  // limits [lo, hi] of statistic k that keep exactly this range of values (only the sides Curate has for it)
  function fromRange(k, a, b) {
    const d = BY[k]; if (!d) return null;
    const [hasLo, hasHi] = sides(d);
    return [hasLo ? outward(Math.min(a, b), false) : null, hasHi ? outward(Math.max(a, b), true) : null];
  }
  function fromValues(k, vals) {
    const v = vals.filter(x => x != null && Number.isFinite(+x)).map(Number);
    if (!v.length) return null;
    return fromRange(k, v.reduce((a, b) => a < b ? a : b), v.reduce((a, b) => a > b ? a : b));
  }
  // the stems of the rows whose value of k lies in [a, b]
  function inRange(rows, k, a, b) {
    const lo = Math.min(a, b), hi = Math.max(a, b);
    return rows.filter(r => r[k] != null && r[k] >= lo && r[k] <= hi).map(r => r.stem);
  }
  // the Curate settings of these limits (curate.settings_for: zero is a valid phase bound)
  function settings(lim) {
    const s = {};
    DEFS.forEach(d => {
      const l = lim[d.k] || [], empty = d.k === 'phase_shift_deg' ? null : 0;
      if (d.lo) s[d.lo] = l[0] ?? empty;
      if (d.hi) s[d.hi] = l[1] ?? empty;
    });
    return s;
  }
  const num = (v, d) => { const s = d.scale || 1, x = v / s; return (+x.toPrecision(4)).toLocaleString(undefined, {maximumFractionDigits: 4}); };
  // one limit in words: "defocus under 0.3 µm or over 4 µm"
  function words(k, l) {
    const d = BY[k], u = d.unit ? ' ' + d.unit : '', p = [];
    if (l[0] != null) p.push(`under ${num(l[0], d)}${u}`);
    if (l[1] != null) p.push(`over ${num(l[1], d)}${u}`);
    return `${d.name} ${p.join(' or ')}`;
  }
  // the hover text of "N of M outside": which limits, how many each, and the micrographs decided by hand
  function breakdown(j, lim) {
    const t = DEFS.filter(d => j.by[d.k]).map(d => `${words(d.k, lim[d.k])}: ${j.by[d.k].toLocaleString()}`);
    if (j.by.ctf_failed) t.push(`CTF fit failed (untrusted): ${j.by.ctf_failed.toLocaleString()}`);
    const lines = t.length ? ['Outside the limits (one micrograph can be outside several):', ...t.map(x => '  ' + x)] : ['Every micrograph is within the limits.'];
    if (j.byHand) lines.push(`Left out by hand: ${j.byHand.toLocaleString()}`);
    if (j.rescued) lines.push(`Kept by hand although outside a limit: ${j.rescued.toLocaleString()}`);
    return lines.join('\n');
  }
  // 'former default' (miclimits.FORMER): a default of an older settings version, kept by a panel that saved it or
  // applied by an Extract job made before astigmatism became a flag - today's default has no such limit
  const SRC = {typed: 'typed here', selection: 'set from a selection', default: "a Curate job's default",
    'former default': 'a former default, kept for these micrographs (the default today: no limit, flagged)'};
  const srcText = s => SRC[s] || (s ? 'from ' + s : '');
  const srcClass = s => s === 'typed' || s === 'selection' ? 'own' : s === 'default' || s === 'former default' || !s ? 'def' : 'job';
  const dotClass = s => 'mldot mls-' + srcClass(s);      // (a plain .job class is styled elsewhere)
  // the hover text of "N flagged": which flags, how many each, and how to leave them out
  function flagText(f) {
    const t = DEFS.filter(d => f.by[d.k]).map(d => `  ${words(d.k, f.flags[d.k])}: ${f.by[d.k].toLocaleString()}`);
    return ['Flagged, kept (not left out: leaving them out was not shown to help):', ...t,
      'A limit on the statistic leaves them out.'].join('\n');
  }
  // Match Project.micrograph_stats, including an even number of usable fits.
  function phaseMedian(rows) {
    const a = rows.filter(r => !r.ctf_failed && Number.isFinite(r.phase_shift_deg))
                  .map(r => r.phase_shift_deg).sort((x, y) => x - y);
    const i = Math.floor(a.length / 2);
    return !a.length ? null : a.length % 2 ? a[i] : (a[i - 1] + a[i]) / 2;
  }
  const core = {DEFS, BY, phaseMedian, failed, judge, flagLimits, flagged, flagText, outward, fromRange, fromValues, inRange, settings,
    words, breakdown, srcText, srcClass};

  // ---------------------------------------------------------------- the panel (browser only)
  // attach({bar, sel, job, rows(), redraw(), open(i), review(name)}): the limits row in `bar`, the selection bar in `sel`;
  // redraw() redraws the plots and key numbers, open(i) shows micrograph i (1-based). Returns the controller.
  function attach(o) {
    const st = {lim: {}, src: {}, hand: {}, shown: [], updated: null, mc: null, flagDefs: {}, flagUnder: [], rules: {}, failedRule: null, loaded: false};
    const sel = {stems: new Set(), key: null, range: null, from: ''};   // the selection, linked on every plot
    let saveT = null, saving = null, cur = 0, verdict = null, verdictFor = null;
    const ctl = {st, sel};
    const has = k => o.rows().some(r => r[k] != null);
    const shownKeys = () => DEFS.filter(d => has(d.k) && (d.common || st.shown.includes(d.k) || (st.lim[d.k] || []).some(v => v != null))).map(d => d.k);
    ctl.judge = () => {                                   // cached per rows array + state change
      const rows = o.rows();
      if (verdict && verdictFor === rows && !ctl.dirty) return verdict;
      ctl.dirty = false; verdictFor = rows; verdict = judge(rows, Object.assign({failedRule: st.failedRule}, st.lim, st.rules), st.hand);
      verdict.idx = new Map(rows.map((r, i) => [r.stem, i]));
      return verdict;
    };
    ctl.isOut = r => { const j = ctl.judge(), i = j.idx.get(r.stem); return i == null ? failed(r, Object.assign({failedRule: st.failedRule}, st.lim, st.rules)).length > 0 : j.out[i]; };
    ctl.limit = k => st.lim[k];
    ctl.hand = r => st.hand[r.stem];
    const changed = (save = true) => { ctl.dirty = true; bar(); selBar(); o.redraw(); if (save) queueSave(); };
    const queueSave = () => { clearTimeout(saveT); saveT = setTimeout(flush, 400); };
    const flush = async () => {
      clearTimeout(saveT); saveT = null;
      if (st.unread) {                                   // the saved limits and hand choices were never read: a save
        const n = o.bar && o.bar.querySelector('.mlsave');   // would put the defaults shown here over them
        if (n) { n.textContent = 'not saved: the saved limits could not be read (' + st.unread + '): reload the page'; n.classList.add('warnt'); }
        return Promise.resolve();
      }
      const body = {job: o.job, limits: st.lim, source: st.src, hand: st.hand, shown: st.shown};
      saving = api('/api/project/miclimits', body).then(d => { st.updated = d.updated; st.mc = d.job; st.used_by = d.used_by || st.used_by; legend(); }).catch(e => {
        const n = o.bar && o.bar.querySelector('.mlsave'); if (n) { n.textContent = 'not saved: ' + e.message; n.classList.add('warnt'); }
      });
      return saving;
    };
    ctl.flush = () => (saveT ? flush() : saving || Promise.resolve());
    ctl.changed = changed;
    ctl.load = async () => {
      try {
        const d = await api('/api/project/miclimits?job=' + encodeURIComponent(o.job));
        Object.assign(st, {lim: d.limits || {}, src: d.source || {}, hand: d.hand || {}, shown: d.shown || [], updated: d.updated, mc: d.job, used_by: d.used_by || [], flagDefs: d.flag_defs || {}, flagUnder: d.flag_under_limit || [], rules: d.rules || {}, failedRule: d.failed_rule || null, loaded: true, unread: ''});
      } catch (e) {                                      // (an older server, a job without a MotionCtf job): Curate's defaults
        DEFS.forEach(d => { st.lim[d.k] = st.lim[d.k] || [null, {ctf_fit_a: 10, defocus_a: 40000}[d.k] ?? null]; st.src[d.k] = 'default'; });
        st.flagDefs = {astigmatism_a: [null, 2000], defocus_a: [3000, null], ctf_fit_a: [null, 8]};    // (= curate.FLAGS)
        st.flagUnder = ['ctf_fit_a'];                   // (= curate.FLAG_UNDER_LIMIT)
        st.rules = {ctf_failed: [null, 0.5]};          // (= miclimits.judge_limits: a failed CTF fit is left out)
        st.loaded = true;
        st.unread = String((e && e.message) || e || 'no answer');
      }
      ctl.dirty = true;
    };
    function legend() {
      const n = o.bar && o.bar.querySelector('.mlsrc'); if (!n) return;
      const keys = shownKeys(), by = {};
      keys.forEach(k => { const s = st.src[k] || 'default'; (by[s] = by[s] || []).push(BY[k].name); });
      const when = st.updated ? new Date(st.updated * 1000).toLocaleString(undefined, {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'}) : '';
      n.innerHTML = Object.entries(by).map(([s, ks]) => `<span><i class="${dotClass(s)}"></i>${esc(ks.join(', '))}: ${esc(srcText(s))}</span>`).join('')
        + `<span class="mlsave muted">${when ? `saved for ${esc(st.mc || '')} · ${esc(when)}` : 'not saved yet: a change saves the limits for this job'}</span>`
        // the Live micrograph gate (a Curate job in mode panel) follows this panel: a saved change is what is picked next
        + ((st.used_by || []).length ? `<span class="mlsave" title="the pick stage takes only the micrographs these limits and hand choices pass, judged when it reaches each one">the micrograph gate ${esc(st.used_by.map(x => x.slice(0, 3)).join(', '))} follows these: saved changes apply to every micrograph not picked yet</span>` : '');
    }
    const inp = (d, i) => {
      const l = st.lim[d.k] || [null, null], v = l[i];
      return `<input type="number" step="${d.step}" data-k="${d.k}" data-i="${i}" value="${v == null ? '' : +(v / (d.scale || 1)).toPrecision(6)}" placeholder="${i ? 'max' : 'min'}" aria-label="${esc(d.name)} ${i ? 'highest' : 'lowest'}">`;
    };
    function bar() {
      const b = o.bar; if (!b) return;
      const j = ctl.judge(), keys = shownKeys(), more = DEFS.filter(d => has(d.k) && !keys.includes(d.k));
      const hn = Object.keys(st.hand).length;
      b.innerHTML = `<div class="mlrow"><b>Limits</b>
        ${keys.map(k => { const d = BY[k], [lo, hi] = sides(d), s = st.src[k] || 'default';
          return `<label class="mlk" title="${esc(d.name)}: ${esc(srcText(s))}"><i class="${dotClass(s)}"></i>${esc(lo && hi ? d.name : d.lab)} ${lo ? inp(d, 0) : ''}${lo && hi ? ' – ' : ''}${hi ? inp(d, 1) : ''}${d.unit ? ' ' + d.unit : ''}${d.common ? '' : `<button class="mlx" data-x="${k}" title="no ${esc(d.name)} limit" aria-label="remove the ${esc(d.name)} limit">×</button>`}</label>`; }).join('')}
        ${more.length ? `<select class="mladd" aria-label="add a limit"><option value="">+ limit</option>${more.map(d => `<option value="${d.k}">${esc(d.name)}</option>`).join('')}</select>` : ''}
        <span class="mlout ${j.n ? 'warnt' : 'muted'}" title="${esc(breakdown(j, st.lim))}" tabindex="0">${j.n.toLocaleString()} of ${j.total.toLocaleString()} outside</span>
        ${(fg => fg.n ? `<span class="mlflag muted" title="${esc(flagText(fg))}" tabindex="0">${fg.n.toLocaleString()} flagged, kept</span>` : '')(flagged(o.rows(), st.lim, st.flagDefs, j.out, st.flagUnder))}
        ${hn ? `<span class="muted mlhand" title="micrographs you kept or left out by hand: they override the limits">${hn.toLocaleString()} by hand <button class="quiet mlunhand" title="every micrograph back to the limits' verdict">clear</button></span>` : ''}
        <button class="go" id="mpcur" ${o.canReview() ? '' : 'disabled'} title="a Curate micrographs job with these limits and your choices by hand: you go through the micrographs, change any verdict and confirm; Pick and Extract then take only the kept ones">Review with these limits…</button></div>
        <div class="mlsrc muted"></div>`;
      legend();
      b.querySelectorAll('input[data-k]').forEach(e => e.onchange = () => {
        const d = BY[e.dataset.k], l = (st.lim[d.k] || [null, null]).slice();
        l[+e.dataset.i] = e.value === '' ? null : +e.value * (d.scale || 1);
        if (l[0] != null && l[1] != null && l[0] > l[1]) { e.setCustomValidity('the lowest is above the highest'); e.reportValidity(); return; }
        st.lim[d.k] = l; st.src[d.k] = 'typed'; changed();
      });
      b.querySelectorAll('.mlx').forEach(e => e.onclick = ev => { ev.preventDefault(); const k = e.dataset.x; st.lim[k] = [null, null]; st.src[k] = 'typed'; st.shown = st.shown.filter(x => x !== k); changed(); });
      const add = b.querySelector('.mladd');
      if (add) add.onchange = () => { const k = add.value; if (!k) return; st.shown = [...new Set([...st.shown, k])]; bar(); queueSave(); const f = b.querySelector(`input[data-k="${k}"]`); if (f) f.focus(); };
      const un = b.querySelector('.mlunhand');
      if (un) un.onclick = async () => { if (await ask(`Put the ${hn.toLocaleString()} micrographs you decided by hand back to the limits' verdict?`)) { st.hand = {}; changed(); } };
      b.querySelector('#mpcur').onclick = async () => {
        const btn = b.querySelector('#mpcur'); btn.disabled = true;
        try { await ctl.flush(); await o.review(); } catch (e) { alert(e.message); } finally { btn.disabled = !o.canReview(); }
      };
    }
    // the selection bar: what is selected and what to do with it
    function selBar() {
      const b = o.sel; if (!b) return;
      const n = sel.stems.size;
      if (!n) { b.innerHTML = ''; b.hidden = true; return; }
      b.hidden = false;
      const d = sel.key && BY[sel.key], rows = o.rows();
      const picked = rows.filter(r => sel.stems.has(r.stem)), j = ctl.judge();
      const outN = picked.filter(r => j.out[j.idx.get(r.stem)]).length;
      const rng = d && sel.range ? ` · ${esc(d.name)} ${num(Math.min(...sel.range), d)} – ${num(Math.max(...sel.range), d)}${d.unit ? ' ' + d.unit : ''}` : '';
      const asLim = d ? fromRange(sel.key, sel.range[0], sel.range[1]) : null;
      b.innerHTML = `<b>${n.toLocaleString()} selected</b><span class="muted">${sel.from ? 'on ' + esc(sel.from) : ''}${rng} · ${outN.toLocaleString()} of them outside</span>
        <span class="mlbtns">
        ${asLim ? `<button class="you" data-a="lim" title="${esc(words(sel.key, asLim))} is outside">Use as ${esc(d.name)} limits</button>` : ''}
        <button class="badb" data-a="out" title="leave these micrographs out, whatever the limits say">Leave out</button>
        <button class="go" data-a="in" title="keep these micrographs, whatever the limits say">Keep</button>
        <button class="quiet" data-a="back" title="these micrographs back to the limits' verdict">Back to the limits</button>
        <button class="quiet" data-a="next" title="open the next selected micrograph">Next ›</button>
        <button class="quiet" data-a="clear" title="clear the selection (or double-click a plot)">Clear</button></span>`;
      b.querySelectorAll('button[data-a]').forEach(e => e.onclick = () => act(e.dataset.a, asLim));
    }
    function act(a, asLim) {
      const stems = [...sel.stems];
      if (a === 'lim' && asLim) { st.lim[sel.key] = asLim; st.src[sel.key] = 'selection'; if (!BY[sel.key].common) st.shown = [...new Set([...st.shown, sel.key])]; return changed(); }
      if (a === 'out' || a === 'in') { const v = a === 'in'; stems.forEach(s => { st.hand[s] = v; }); return changed(); }
      if (a === 'back') { stems.forEach(s => { delete st.hand[s]; }); return changed(); }
      if (a === 'next') { const rows = o.rows(), idx = rows.map((r, i) => sel.stems.has(r.stem) ? i + 1 : 0).filter(Boolean); if (idx.length) { cur = (cur + 1) % idx.length; o.open(idx[cur]); } return; }
      if (a === 'clear') ctl.select(null);
    }
    // select micrographs (stems), from a plot of statistic key over a value range; null: clear
    ctl.select = (stems, key, range, from) => {
      sel.stems = new Set(stems || []); sel.key = stems && stems.length ? key || null : null; sel.range = range || null; sel.from = from || ''; cur = 0;
      selBar();
      const rows = o.rows(), first = rows.findIndex(r => sel.stems.has(r.stem));
      if (first >= 0) o.open(first + 1); else o.redraw();
    };
    ctl.selected = r => sel.stems.has(r.stem);
    ctl.bar = bar; ctl.selBar = selBar;
    return ctl;
  }
  core.attach = attach;
  if (typeof module !== 'undefined' && module.exports) module.exports = core;
  else window.CelerisMicLimits = core;
})();
