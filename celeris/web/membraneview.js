// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Traced membranes over a micrograph (membranepick.py, /api/project/membranes): the Pick page's Membranes tools (dash.js
// stageMicPanel) and, read only, the ManualPick page (picker.js). Draws each kept membrane's middle line (teal: its
// outside known from the curvature; amber: not decided), outward normals as ticks, the offset line (along) or the
// distance band (outside / inside), every pick joined to its foot on the membrane, and the hovered pick's signed
// distance. On a Pick job the sliders (threshold, least length, offset, step, band, undecided side, mode) move the
// membranes and picks live (web/memgeom.js, no request per move); Apply changes the SAME job (all micrographs or this
// one), as the score threshold does.
//   const MV = CelerisMembranes.attach({api, job: () => name, stem: () => stem, panel, host, readonly, redraw,
//     picks: () => [[x, y, kept]...] (A), canvas, toA: event -> [x, y] A, onApplied, withProject})
//   MV.load(stem)  MV.draw(g, {toPx: [x, y] A -> canvas px, k: canvas px per A, u: line unit})
//   MV.trying()  MV.along()  MV.okAt(xy)  MV.hidesPicks()  MV.has()
(function () {
  'use strict';
  const G = () => window.CelerisMemGeom;
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const ls = (k, d) => { try { const v = localStorage.getItem(k); return v == null ? d : v; } catch (e) { return d; } };
  const lss = (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} };
  const COL = {dec: '#35e0b4', und: '#ffb020', hid: '#9aa0a6', off: '#ff5fd2', link: 'rgba(255,255,255,.75)', cand: '#22e8ff'};
  const KEYS = ['membrane_threshold', 'membrane_min_length_a', 'membrane_offset_a', 'membrane_step_a', 'membrane_min_a',
    'membrane_max_a', 'membrane_undecided'];
  let STYLE = false;
  const style = () => {
    if (STYLE) return; STYLE = true;
    const s = document.createElement('style');
    s.textContent = `.mvbox{display:flex;flex-direction:column;gap:6px;font-size:12.5px}
.mvbox .mvtg{display:flex;flex-wrap:wrap;gap:4px 12px}.mvbox .mvtg label{margin:0}
.mvbox .mvleg{display:flex;flex-wrap:wrap;gap:4px 12px;color:var(--ink3)}
.mvbox .mvleg i{display:inline-block;width:16px;height:0;border-top:3px solid;vertical-align:3px;margin-right:4px}
.mvbox .mvleg i.dash{border-top-style:dashed}
.mvbox .lp{display:grid;grid-template-columns:minmax(0,8.5em) minmax(0,1fr) 5.2em;gap:6px;align-items:center}
.mvbox .lp input[type=range]{width:100%;min-width:0}.mvbox .lp span{text-align:right;font-variant-numeric:tabular-nums}
.mvbox .mvread{min-height:2.6em;color:var(--ink2);line-height:1.3}.mvbox .mvread b{color:var(--ink)}
.mvbox .mvcnt{color:var(--ink3)}.mvbox .mvbtn{display:flex;flex-wrap:wrap;gap:6px}
.mvbox .mvst{color:var(--ink3);line-height:1.3}.mvbox .mvst.pend{color:var(--you)}.mvbox .mvst.bad{color:var(--bad)}
.mvbox .mvchg{color:var(--you)}.mvbox select{max-width:100%}`;
    document.head.appendChild(s);
  };

  function attach(o) {
    style();
    const ro = !!o.readonly;
    let d = null, st = null, vals = null, kept = [], ix = null, keptKey = '', chainCache = new Map(), hover = null, busy = false;
    const show = {mem: ls('celeris-mv-show', '1') === '1', nrm: ls('celeris-mv-nrm', '1') === '1', off: ls('celeris-mv-off', '1') === '1',
      link: ls('celeris-mv-link', '1') === '1', dist: ls('celeris-mv-dist', ro ? '1' : '0') === '1', hid: ls('celeris-mv-hid', '0') === '1'};
    const box = document.createElement('div');
    box.className = 'mvbox';
    if (o.panel && o.panel.add) o.panel.add('membranes', box); else if (o.host) o.host.appendChild(box);
    const q = s => box.querySelector(s);
    const tog = (k, label, title) => `<label class="tog" title="${esc(title)}"><input type="checkbox" data-t="${k}" ${show[k] ? 'checked' : ''}> ${label}</label>`;
    const mode = () => (vals && vals.membrane) || (d && d.mode) || 'off';
    const along = () => mode() === 'along';
    const changed = () => !!(d && vals && d.values && (KEYS.some(k => String(vals[k]) !== String(d.values[k])) || (vals.membrane || d.mode) !== d.mode));

    function render() {
      if (!d || !d.curves) { box.innerHTML = `<div class="muted">${d && d.note ? esc(d.note) : 'Loading the traced membranes…'}</div>`; return; }
      if (!d.curves.length || !d.values) { box.innerHTML = `<div class="muted">${esc(d.note || 'No membrane traced on this micrograph.')}</div>`; return; }
      const v = vals, f = d.floor ?? 0.5, fl = d.floor_length_a ?? 100;
      const sl = (k, lab, min, max, step, txt, title) => `<div class="lp" title="${esc(title)}"><label for="mv-${k}">${lab}</label><input type="range" id="mv-${k}" data-k="${k}" min="${min}" max="${max}" step="${step}" value="${v[k]}"><span id="mv-${k}-v">${txt(v[k])}</span></div>`;
      const A = x => `${(+x).toFixed(0)} Å`, auto = (x, a) => +x > 0 ? A(x) : `auto ${a.toFixed(0)}`;
      const [lo0, hi0] = G().rangeOf(mode(), d.bilayer_a, d.diameter_a, 0, 0);
      const step0 = (d.min_dist_frac || 0.5) * d.diameter_a;
      box.innerHTML = `<div class="mvtg">${tog('mem', 'Show membranes', 'each traced membrane\'s middle line')}${tog('nrm', 'normals', 'the outward normal: ticks pointing outside')}
          ${['along', 'outside', 'inside'].includes(mode()) ? tog('off', along() ? 'offset line' : 'distance band', along() ? 'where the box centres go: the membrane moved by the offset along its normal' : 'outside / inside: the band picks are kept in') : ''}${tog('link', 'links', 'every pick joined to its nearest membrane point')}${tog('dist', 'distances', 'each pick\'s signed distance (Å, + outside)')}${ro ? '' : tog('hid', 'hidden ones', 'the traced membranes below the threshold or shorter than the least length, dashed grey')}</div>
        <div class="mvleg"><span><i style="border-color:${COL.dec}"></i>outside known</span><span><i style="border-color:${COL.und}"></i>side not decided</span>${along() ? `<span><i class="dash" style="border-color:${COL.off}"></i><span id="mv-offleg">offset ${(+v.membrane_offset_a).toFixed(0)} Å</span></span>` : ['outside', 'inside'].includes(mode()) ? `<span><i class="dash" style="border-color:${COL.off}"></i>band</span>` : ''}${ro ? '' : `<span><i class="dash" style="border-color:${COL.hid}"></i>hidden</span>`}</div>
        <div class="mvread" id="mv-read">${d.source && !d.own ? `Membranes traced by Pick ${esc(String(d.source).slice(0, 3))} (${esc(d.mode)}). ` : ''}Hover a pick: its distance from the membrane.</div>
        ${ro ? '' : `
        ${sl('membrane_threshold', 'Threshold', f, 3, 0.01, x => `× ${(+x).toFixed(2)}`, `membranes kept: highest bilayer score at least this × the micrograph's automatic membrane threshold (${f}: every membrane traced)`)}
        ${sl('membrane_min_length_a', 'Least length', fl, 3000, 10, A, `membranes kept: at least this long (down to ${fl} Å without tracing again)`)}
        ${['trace', 'avoid', 'outside', 'inside'].includes(d.mode) ? `<div class="lp"><label for="mv-mode">Mode</label><select id="mv-mode" aria-label="membrane mode">${['trace', 'avoid', 'outside', 'inside'].map(m => `<option ${m === mode() ? 'selected' : ''}>${m}</option>`).join('')}</select><span></span></div>` : ''}
        ${along() ? sl('membrane_offset_a', 'Offset', -300, 300, 1, x => `${+x > 0 ? '+' : ''}${(+x).toFixed(0)} Å`, 'each box centre this far from the membrane\'s middle along its normal: + outside, − inside') +
          sl('membrane_step_a', 'Step', 0, 500, 5, x => auto(x, step0), 'distance between boxes along a membrane (0: half the particle diameter)') +
          `<div class="lp" title="membranes whose outward side the curvature does not decide (straight pieces)"><label for="mv-und">No clear side</label><select id="mv-und">${['drop', 'both', 'keep'].map(m => `<option value="${m}" ${m === v.membrane_undecided ? 'selected' : ''}>${{drop: 'left out', both: 'both sides', keep: 'less dense side out'}[m]}</option>`).join('')}</select><span></span></div>` : ''}
        ${['outside', 'inside'].includes(mode()) ? sl('membrane_min_a', 'Nearest', 0, 600, 1, x => auto(x, lo0), 'nearest pick centre to the membrane\'s middle (0: touching)') +
          sl('membrane_max_a', 'Farthest', 0, 900, 1, x => auto(x, hi0), 'farthest pick centre from the membrane\'s middle') : ''}
        <div class="mvcnt" id="mv-cnt"></div>
        <div class="mvbtn"><button class="you" id="mv-all" title="this job's picks made again from the stored membranes with these values, every micrograph (no tracing again; a running job applies it before its next micrograph)">Apply to all micrographs</button>
          <button id="mv-one" title="only this micrograph gets these values (its own; the others keep the job's)">This micrograph only</button>
          ${d.own_values && Object.keys(d.own_values).length ? '<button id="mv-clr" title="this micrograph back to the job\'s values">Back to the job\'s values</button>' : ''}
          ${st && st.history ? '<button id="mv-undo" title="the membrane values before the last change, on this job again">Undo</button>' : ''}</div>
        <div class="mvst" id="mv-st"></div><div id="mv-choice"></div>`}`;
      box.querySelectorAll('input[data-t]').forEach(b => { b.onchange = () => { show[b.dataset.t] = b.checked; lss('celeris-mv-' + b.dataset.t, b.checked ? '1' : '0'); o.redraw(); }; });
      box.querySelectorAll('input[data-k]').forEach(r => {
        r.oninput = () => { vals[r.dataset.k] = +r.value; const t = q(`#mv-${r.dataset.k}-v`); if (t) t.textContent = fmt(r.dataset.k, +r.value);
          if (r.dataset.k === 'membrane_offset_a' && q('#mv-offleg')) q('#mv-offleg').textContent = `offset ${(+r.value).toFixed(0)} Å`;
          update(); };
      });
      if (q('#mv-mode')) q('#mv-mode').onchange = e => { vals.membrane = e.target.value; render(); update(); };
      if (q('#mv-und')) q('#mv-und').onchange = e => { vals.membrane_undecided = e.target.value; update(); };
      if (q('#mv-all')) q('#mv-all').onclick = () => apply({});
      if (q('#mv-one')) q('#mv-one').onclick = () => apply({stem: o.stem()});
      if (q('#mv-clr')) q('#mv-clr').onclick = () => apply({stem: o.stem(), clear_stem: true, force: true});
      if (q('#mv-undo')) q('#mv-undo').onclick = () => apply({undo: true, force: true});
      status(); counts();
    }
    function fmt(k, x) {
      const A = y => `${(+y).toFixed(0)} Å`;
      if (k === 'membrane_threshold') return `× ${x.toFixed(2)}`;
      if (k === 'membrane_offset_a') return `${x > 0 ? '+' : ''}${x.toFixed(0)} Å`;
      if (k === 'membrane_step_a') return x > 0 ? A(x) : `auto ${((d.min_dist_frac || 0.5) * d.diameter_a).toFixed(0)}`;
      if (k === 'membrane_min_a' || k === 'membrane_max_a') { const r = G().rangeOf(mode(), d.bilayer_a, d.diameter_a, 0, 0); return x > 0 ? A(x) : `auto ${(k === 'membrane_min_a' ? r[0] : r[1]).toFixed(0)}`; }
      return A(x);
    }
    function reselect() {
      if (!d || !d.curves) { kept = []; ix = null; return; }
      kept = G().select(d, vals.membrane_threshold, vals.membrane_min_length_a);
      const key = kept.join(',');
      if (key !== keptKey) { keptKey = key; ix = G().index(d, kept); }
    }
    function update() { reselect(); counts(); status(); o.redraw(); if (o.onChange) o.onChange(); }
    let alongCache = null;
    function candidates() {                          // along: the boxes at the values tried (memgeom.along)
      if (!d || !along()) return [];
      const step = +vals.membrane_step_a > 0 ? +vals.membrane_step_a : (d.min_dist_frac || 0.5) * d.diameter_a;
      const key = [keptKey, vals.membrane_offset_a, step, vals.membrane_undecided].join('|');
      if (!alongCache || alongCache.key !== key) alongCache = {key, list: G().along(d, kept, vals.membrane_offset_a, step, vals.membrane_undecided)};
      return alongCache.list;
    }
    function counts() {
      const c = q('#mv-cnt'); if (!c || !d) return;
      const n = d.curves.length, L = kept.reduce((a, i) => a + d.curves[i].length_a, 0);
      let t = `This micrograph: ${kept.length} of ${n} traced membrane${n === 1 ? '' : 's'} kept (${(L / 1e4).toFixed(2)} µm)`;
      if (along()) t += ` · ${candidates().length} boxes`;
      if (d.own_values && Object.keys(d.own_values).length) t += ' · this micrograph has its own values';
      c.innerHTML = esc(t) + (changed() ? ' · <span class="mvchg">changed, not applied</span>' : '');
      ['#mv-all', '#mv-one'].forEach(id => { const b = q(id); if (b) b.disabled = busy || !changed(); });
    }
    function status() {
      const e = q('#mv-st'); if (!e || !st) return;
      const pr = st.process || {};
      e.className = 'mvst';
      if (pr.error) { e.classList.add('bad'); e.textContent = `The last change failed: ${pr.error}`; return; }
      if (st.pending) {
        e.classList.add('pend');
        e.textContent = st.running ? 'Saved: the running job makes its picks again before its next micrograph (the micrographs so far too).'
          : pr.alive && pr.total ? `Making the picks again from the stored membranes: ${pr.done} of ${pr.total} micrographs…` : 'Making the picks again from the stored membranes…';
        return;
      }
      e.textContent = st.rev > 0 ? `Membrane values set ${st.changed_t ? new Date(st.changed_t * 1000).toLocaleTimeString() : ''} (change ${st.rev}).` : '';
    }

    async function apply(extra) {
      if (!d || busy) return;
      const body = {job: d.source || o.job(), values: {}};
      if (!extra.undo && !extra.clear_stem) {
        KEYS.forEach(k => { if (String(vals[k]) !== String(d.values[k])) body.values[k] = vals[k]; });
        if ((vals.membrane || d.mode) !== d.mode) body.values.membrane = vals.membrane;
      }
      Object.assign(body, extra); delete body.force;
      busy = true; counts();
      let r;
      try {
        r = await o.api('/api/project/membranes', body);
        if (r.needs_choice) {
          const us = (r.users || []).filter(u => u.started && !u.running && !u.live).map(u => `${u.type} ${String(u.name).slice(0, 3)}`).join(', ');
          q('#mv-choice').innerHTML = `<div class="ptchoice" role="alert"><p><b>${esc(us)}</b> already used these picks.</p><div class="ptbtns"><button class="you" data-c="here">Apply here · ${esc(us)} keeps its particles</button><button data-c="cancel">Cancel</button></div></div>`;
          const c = await new Promise(res => q('#mv-choice').querySelectorAll('button[data-c]').forEach(b => { b.onclick = () => res(b.dataset.c); }));
          q('#mv-choice').innerHTML = '';
          if (c !== 'here') { busy = false; counts(); return; }
          r = await o.api('/api/project/membranes', Object.assign({}, body, {choice: 'here'}));
        }
      } catch (e) { busy = false; const s = q('#mv-st'); if (s) { s.className = 'mvst bad'; s.textContent = e.message; } counts(); return; }
      st = r.state || st; status();
      await waitApplied();
      busy = false;
      await load(o.stem(), true);
      if (o.onApplied) o.onApplied();
    }
    async function waitApplied() {
      for (let k = 0; k < 600; k++) {
        try { st = await o.api(`/api/project/membranestate?job=${encodeURIComponent(d.source || o.job())}`); } catch (e) { return; }
        status();
        if (!st.pending || st.running || (st.process && st.process.error)) return;
        await new Promise(res => setTimeout(res, 1000));
      }
    }
    async function load(stem, keepVals) {
      if (!stem) return;
      let r;
      try { r = await o.api(`/api/project/membranes?job=${encodeURIComponent(o.job())}&stem=${encodeURIComponent(stem)}`); } catch (e) { d = {note: e.message, curves: []}; render(); return; }
      if (o.stem() !== stem) return;
      const old = vals, wasTrying = !keepVals && !!old && changed();
      d = r; chainCache = new Map(); alongCache = null; keptKey = '';
      // the values tried stay from micrograph to micrograph until applied (the user compares); else this one's
      vals = wasTrying ? old : Object.assign({membrane: r.mode}, r.values || {});
      if (!ro && (!st || keepVals) && r.own && r.source) { try { st = await o.api(`/api/project/membranestate?job=${encodeURIComponent(r.source)}`); } catch (e) {} }
      reselect(); render(); o.redraw(); if (o.onChange) o.onChange();
    }

    // ---------------------------------------------------------------- drawing
    function chainsOf(i, pts) {
      if (!chainCache.has(i)) chainCache.set(i, G().chains(pts, 2.5 * Math.max(...(d.wa || [5, 5]))));
      return chainCache.get(i);
    }
    function poly(g, pts, lines, toPx, shift) {
      lines.forEach(L => L.forEach((k, j) => {
        const p = shift ? shift(k) : pts[k], [x, y] = toPx(p);
        if (j) g.lineTo(x, y); else g.moveTo(x, y);
      }));
    }
    function stroke(g, u, col, w, dash) {
      g.setLineDash(dash ? dash.map(x => x * u) : []);
      g.lineJoin = g.lineCap = 'round';
      g.strokeStyle = 'rgba(0,0,0,.65)'; g.lineWidth = (w + 1.6) * u; g.stroke();
      g.strokeStyle = col; g.lineWidth = w * u; g.stroke();
      g.setLineDash([]);
    }
    function pickList() {                            // [[x, y, kept, foot, dist, decided]] of the kept picks shown
      const P = along() && trying() ? candidates().map(c => [c.xy[0], c.xy[1], 1, c]) : (o.picks ? o.picks() : []).filter(p => p[2]);
      return P.map(p => {
        const c = p[3];
        if (c && c.foot) {
          const t = c.normal * Math.PI / 180, dx = p[0] - c.foot[0], dy = p[1] - c.foot[1];
          return [p[0], p[1], p[2], c.foot, dx * Math.cos(t) + dy * Math.sin(t), c.decided];
        }
        const n = G().nearest(ix, [p[0], p[1]], d.wa);
        return [p[0], p[1], p[2], n.foot, n.dist, n.decided];
      });
    }
    function label(g, u, x, y, t, col) {
      g.font = `600 ${Math.round(11.5 * u)}px sans-serif`;
      g.lineWidth = 3 * u; g.strokeStyle = 'rgba(0,0,0,.8)'; g.strokeText(t, x, y); g.fillStyle = col || '#fff'; g.fillText(t, x, y);
    }
    function draw(g, v) {
      if (!d || !d.curves || !d.curves.length || !vals) return;
      const {toPx, k, u} = v;
      g.save();
      if (show.hid && !ro) {
        const on = new Set(kept);
        g.beginPath();
        d.curves.forEach((c, i) => { if (!on.has(i)) poly(g, c.xy, chainsOf(i, c.xy), toPx); });
        stroke(g, u, COL.hid, 1.2, [4, 4]);
      }
      if (show.mem) {
        [true, false].forEach(dec => {
          g.beginPath();
          kept.forEach(i => { const c = d.curves[i]; if (!!c.decided === dec) poly(g, c.xy, chainsOf(i, c.xy), toPx); });
          stroke(g, u, dec ? COL.dec : COL.und, 2);
        });
      }
      if (show.nrm) {                                 // ticks every ~80 A, 40 A long, outwards
        g.beginPath();
        kept.forEach(i => {
          const c = d.curves[i], every = Math.max(1, Math.round(80 / Math.max(...(d.wa || [5, 5]))));
          chainsOf(i, c.xy).forEach(L => L.forEach((kk, j) => {
            if (j % every) return;
            const p = c.xy[kk], t = c.n[kk] * Math.PI / 180, [x0, y0] = toPx(p), [x1, y1] = toPx([p[0] + 40 * Math.cos(t), p[1] + 40 * Math.sin(t)]);
            g.moveTo(x0, y0); g.lineTo(x1, y1);
          }));
        });
        stroke(g, u, 'rgba(255,255,255,.9)', 1.1);
      }
      if (show.off) {
        const m = mode(), lines = [];
        if (m === 'along' && +vals.membrane_offset_a !== 0) lines.push([+vals.membrane_offset_a, true]);
        if (m === 'outside' || m === 'inside') {
          const [a, b] = G().rangeOf(m, d.bilayer_a, d.diameter_a, vals.membrane_min_a, vals.membrane_max_a), sg = m === 'outside' ? 1 : -1;
          lines.push([sg * a, false], [sg * b, false]);
        }
        lines.forEach(([off, alongLine]) => {
          g.beginPath();
          kept.forEach(i => {
            const c = d.curves[i];
            if (alongLine && !c.decided && vals.membrane_undecided === 'drop') return;
            const sides = alongLine && !c.decided && vals.membrane_undecided === 'both' ? [1, -1] : [1];
            sides.forEach(sg => poly(g, c.xy, chainsOf(i, c.xy), toPx, kk => { const p = c.xy[kk], t = c.n[kk] * Math.PI / 180; return [p[0] + sg * off * Math.cos(t), p[1] + sg * off * Math.sin(t)]; }));
          });
          stroke(g, u, COL.off, 1.4, [6, 4]);
        });
      }
      const P = pickList();
      // links only to a membrane near enough to matter (a pick far from every membrane: no line across the micrograph)
      const reach = Math.max(4 * d.diameter_a, ['outside', 'inside'].includes(mode()) ? G().rangeOf(mode(), d.bilayer_a, d.diameter_a, vals.membrane_min_a, vals.membrane_max_a)[1] + d.diameter_a : 0);
      if (show.link && P.length) {
        g.beginPath();
        P.forEach(p => { if (p[3] && Math.abs(p[4]) <= reach) { const [x0, y0] = toPx(p), [x1, y1] = toPx(p[3]); g.moveTo(x0, y0); g.lineTo(x1, y1); } });
        g.strokeStyle = COL.link; g.lineWidth = 1 * u; g.stroke();
      }
      if (along() && trying()) {                     // the boxes at the values tried (the page's picks hidden)
        const r = 0.5 * d.diameter_a * k;
        g.beginPath();
        P.forEach(p => { const [x, y] = toPx(p); g.moveTo(x + r, y); g.arc(x, y, r, 0, 2 * Math.PI); });
        stroke(g, u, COL.cand, 1.6);
      }
      if (show.dist && P.length && P.length <= 400) {
        P.forEach(p => { if (Number.isFinite(p[4])) { const [x, y] = toPx(p); label(g, u, x + 0.36 * d.diameter_a * k, y - 0.36 * d.diameter_a * k, `${p[4] > 0 ? '+' : ''}${p[4].toFixed(0)}`, p[5] ? COL.dec : COL.und); } });
      }
      if (hover) {
        const [x, y] = toPx(hover), r = 0.5 * d.diameter_a * k * 1.15;
        g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI);
        if (hover[3]) { const [x1, y1] = toPx(hover[3]); g.moveTo(x, y); g.lineTo(x1, y1); }
        stroke(g, u, '#fff', 2);
        if (Number.isFinite(hover[4])) label(g, u, x + r + 4 * u, y + 4 * u, `${hover[4] > 0 ? '+' : ''}${hover[4].toFixed(0)} Å ${G().side(hover[4])}`);
      }
      g.restore();
    }

    // ---------------------------------------------------------------- hover
    if (o.canvas && o.toA) {
      let raf = 0;
      o.canvas.addEventListener('mousemove', e => {
        if (!d || !d.curves || !d.curves.length) return;
        const a = o.toA(e); if (!a) return;
        const P = pickList(), r = Math.max(0.6 * d.diameter_a, 30);
        let best = null, bd = r * r;
        P.forEach(p => { const dd = (p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2; if (dd < bd) { bd = dd; best = p; } });
        if (best === hover || (best && hover && best[0] === hover[0] && best[1] === hover[1])) return;
        hover = best; readout();
        if (!raf) raf = requestAnimationFrame(() => { raf = 0; o.redraw(); });
      });
      o.canvas.addEventListener('mouseleave', () => { if (hover) { hover = null; readout(); o.redraw(); } });
    }
    function readout() {
      const e = q('#mv-read'); if (!e) return;
      if (!hover) { e.innerHTML = 'Hover a pick: its distance from the membrane.'; return; }
      const dd = hover[4], s = G().side(dd);
      e.innerHTML = !Number.isFinite(dd) ? 'This pick: no membrane within 2000 Å.'
        : `This pick: <b>${dd > 0 ? '+' : ''}${dd.toFixed(1)} Å</b> ${s === 'on' ? 'on the membrane' : s + ' the membrane'} (from the bilayer's middle) · ${hover[5] ? 'its outside known from the curvature' : 'side not decided (from the density)'}${hover[2] ? '' : ' · not kept'}`;
    }
    function trying() { return !ro && changed(); }
    function okAt(xy) {
      if (!d || !ix) return true;
      const n = G().nearest(ix, xy, d.wa);
      return G().ok(mode(), n.dist, d.bilayer_a, d.diameter_a, vals.membrane_min_a, vals.membrane_max_a);
    }
    render();
    return {load, draw, trying, along, okAt, has: () => !!(d && d.curves && d.curves.length), hidesPicks: () => along() && trying(),
      state: () => st, toggle: () => { show.mem = !show.mem; lss('celeris-mv-show', show.mem ? '1' : '0'); render(); o.redraw(); }};
  }
  window.CelerisMembranes = {attach};
})();
