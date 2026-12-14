// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio's sequence viewer (spec `sequence_view`; celeris/studio_seq.py aligns): the open models' chains aligned
// (by sequence, or by the scene's superposition), or an alignment file (FASTA, A3M, Stockholm, Clustal; a Pfam seed
// fetched) with the models' chains placed on their rows, drawn under the view in place of the plain sequence strip.
// Each block (one entity) has a ruler, its rows, and conservation and identity bars. Linked both ways: the pointer on a
// column marks its residues in the view; a click or drag selects residues (on a model's row: its own; on the ruler or
// the bars: every row's), Shift adds, Ctrl / Cmd toggles; the selection made anywhere marks its cells and columns.
//   Q = CelerisStudioSeq
//   Q.commands(lib) / Q.register(CelerisStudioCmd): sequence align [spec ...] [by sequence | structure], sequence open
//   NAME | path, sequence fetch PFxxxxx, sequence close (claimed from studiocmd's sequence on | off)
//   Q.viewer(box, host) -> {render(), mark(), dispose()}; host: {api, spec(), trace(), selected() -> Set of residues,
//   setSel(list, mode), selMode(event), hover(list | null), status(text, bad), run(line)}
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M;
  else {
    root.CelerisStudioSeq = M;
    M.register(root.CelerisStudioCmd);
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

  // ------------------------------------------------------------------ commands
  function commands(lib) {
    const {parseSpec, isSpec, options, unknown} = lib;
    const USAGE = 'sequence align [#N[/A,B] ...] [by sequence | structure] | sequence open <alignment name | project file> | sequence fetch <Pfam PFxxxxx> | sequence close';
    const HELP = 'The sequence viewer under the view: the models\' chains aligned (by sequence, or by structure: the residues the scene\'s superposition pairs), or an alignment (FASTA, A3M, Stockholm, Clustal; saved in the project or a file of it; fetch: a Pfam family\'s seed alignment) with the models\' chains placed on their rows; conservation and identity per column; columns and residues linked both ways.';
    const show = (ctx, m) => { if (ctx.sequence) { try { ctx.sequence(true); } catch (e) { /* (the strip: the page's) */ } } return m; };
    async function run(args, ctx) {
      const sub0 = String(args[0] || '').toLowerCase(), rest = args.slice(1);
      if (sub0 === 'close') {
        unknown('sequence close', rest);
        return ctx.change(sp => { const had = !!sp.sequence_view; delete sp.sequence_view; return had ? 'sequence viewer: the plain strip again' : 'no alignment was shown'; }, 'sequence');
      }
      if (sub0 === 'align') {
        const [opt, words] = options(rest, ['by', 'chains'], 'sequence align');
        const nobj = ctx.objects().length, objs = new Set(), chains = new Set();
        for (const w of words) {
          if (!isSpec(w)) unknown('sequence align', [w], 'models (#1 #2/A), by');
          const p = parseSpec(w);
          if (p.not || p.residues || p.atoms || (p.keyword && p.keyword !== 'all')) throw new Error(`sequence align: '${w}' - models and chains (#1, #2/A,B)`);
          for (const k of p.objects || []) {
            if (k >= nobj || ctx.objects()[k].type !== 'model') throw new Error(`#${k + 1} is not a model of the scene`);
            objs.add(k);
          }
          // (#1/A #2/B: A of #1 and B of #2 - each model's chains its own, as '#1/A'; /A alone: chain A of every model)
          if (p.objects && p.objects.length) { for (const k of p.objects) for (const c of p.chains || []) chains.add(`#${k + 1}/${c}`); }
          else for (const c of p.chains || []) chains.add(c);
        }
        if (opt.chains != null) for (const c of String(opt.chains).split(',').filter(Boolean)) chains.add(c.replace(/^\//, ''));
        const by = opt.by != null ? String(opt.by).toLowerCase() : 'sequence';
        if (!['sequence', 'structure'].includes(by)) throw new Error('sequence align by: sequence or structure');
        if (!ctx.objects().some(o => o.type === 'model')) throw new Error('sequence align: the scene has no model');
        const v = {};
        if (objs.size) v.objects = [...objs].sort((a, b) => a - b);
        if (chains.size) v.chains = [...chains];
        if (by !== 'sequence') v.by = by;
        const m = await ctx.change(sp => { sp.sequence_view = v; return `sequence viewer: ${v.objects ? v.objects.map(k => '#' + (k + 1)).join(' ') : 'every model'}${v.chains ? ' chains ' + v.chains.join(',') : ''} aligned by ${by}`; }, 'sequence');
        return show(ctx, await withResult(ctx, m));
      }
      if (sub0 === 'open') {
        if (rest.length !== 1) throw new Error('sequence open: one alignment - a saved one\'s name or a file of the project (sequence open kinases, sequence open uploads/family.sto)');
        const f = String(rest[0]);
        const m = await ctx.change(sp => { sp.sequence_view = {file: f}; return `sequence viewer: ${f}`; }, 'sequence');
        return show(ctx, await withResult(ctx, m));
      }
      if (sub0 === 'fetch') {
        if (rest.length !== 1 || !/^PF\d{5}$/i.test(rest[0])) throw new Error('sequence fetch: a Pfam accession (sequence fetch PF00406)');
        const acc = String(rest[0]).toUpperCase();
        let note = '';
        if (ctx.fetchAlignment) note = await ctx.fetchAlignment(acc);
        const m = await ctx.change(sp => { sp.sequence_view = {file: acc}; return `sequence viewer: ${acc}${note ? ' (' + note + ')' : ''}`; }, 'sequence');
        return show(ctx, await withResult(ctx, m));
      }
      throw new Error(`sequence: on, off, align, open, fetch or close - ${USAGE}`);
    }
    async function withResult(ctx, m) {
      if (!ctx.sequenceResult) return m;
      const r = await ctx.sequenceResult();
      if (!r) return m;
      if (r.error) throw new Error(r.error);
      const b = r.result.blocks || [];
      return `${m}: ${b.length} block${b.length === 1 ? '' : 's'}, ${b.reduce((n, x) => n + x.rows.length, 0)} rows` + ((r.result.notes || []).length ? ' · ' + r.result.notes.slice(0, 4).join(' · ') : '');
    }
    return {USAGE, HELP, run, words: ['on', 'off', 'align', 'open', 'fetch', 'close', 'by', 'sequence', 'structure']};
  }
  function register(C) {
    if (!C || !C.extend || C.lib.__seq) return;
    C.lib.__seq = true;
    const m = commands(C.lib);
    C.extend('sequence forms', {usage: m.USAGE.replace(/^/, ''), of: 'sequence', claims: args => /^(align|open|fetch|close)$/i.test(String(args[0] || '')),
      run: (args, ctx) => m.run(args, ctx), words: m.words});
    if (C.COMMANDS.sequence) C.COMMANDS.sequence[1] += ' ' + m.HELP;
  }

  // ------------------------------------------------------------------ the viewer
  const CW = 10, RH = 15, RULER = 16, BAR = 18, HEAD = 18, GAP = 8, LABW = 104;
  const CLX = {A: '#80a0f0', I: '#80a0f0', L: '#80a0f0', M: '#80a0f0', F: '#80a0f0', W: '#80a0f0', V: '#80a0f0', K: '#f01505', R: '#f01505',
    D: '#c048c0', E: '#c048c0', N: '#15c015', Q: '#15c015', S: '#15c015', T: '#15c015', C: '#f08080', G: '#f09048', P: '#c0c000', H: '#15a4a4', Y: '#15a4a4'};
  const NUC = {A: '#64c85a', C: '#5a8cdc', G: '#f0b43c', T: '#e65a5a', U: '#e65a5a'};
  function viewer(box, host) {
    let data = null, key = '', pending = null, err = '', layout = null, hoverCol = null, drag = null;
    const css = n => getComputedStyle(document.body).getPropertyValue(n).trim();
    function reqOf() {
      const sp = host.spec(), v = sp.sequence_view; if (!v) return null;
      const objs = sp.objects.map(o => Object.assign({type: o.type, source: o.source}, o.transform && v.by === 'structure' ? {transform: o.transform} : {}));
      return {spec: {objects: objs}, view: v};
    }
    function res0() {                              // each object's first residue in the joined trace
      const T = host.trace(); if (!T) return null;
      const out = new Map(), R = T.residues;
      for (let r = 0; r < R.key.length; r++) if (!out.has(R.obj[r])) out.set(R.obj[r], r);
      return out;
    }
    // residues of a block's column c (rows: all structure rows, or one)
    function colRes(b, c, only = null) {
      const z = res0(), out = []; if (!z) return out;
      b.rows.forEach((row, i) => { if (row.kind !== 'structure' || (only != null && i !== only)) return; const r = row.res[c]; if (r >= 0 && z.has(row.object)) out.push(z.get(row.object) + r); });
      return out;
    }
    async function load() {
      const q = reqOf(); if (!q) { data = null; key = ''; return; }
      const k = JSON.stringify(q); if (k === key && (data || pending || err)) return pending;
      key = k; data = null; err = '';
      const p = pending = host.api('/api/project/studio/sequence', q).then(d => { if (key === k) data = d; }, e => { if (key === k) err = e.message || String(e); })
        .then(() => { if (pending === p) pending = null; draw(); });
      draw();
      return p;
    }
    function build() {
      const B = data.blocks || []; let y = 0, w = 0;
      const blocks = B.map((b, bi) => {
        const o = {b, bi, y0: y, head: y, ruler: y + HEAD, rows: y + HEAD + RULER};
        o.cons = o.rows + b.rows.length * RH + 2; o.ident = o.cons + BAR; o.y1 = o.ident + BAR;
        y = o.y1 + GAP; w = Math.max(w, b.columns);
        return o;
      });
      layout = {blocks, H: Math.max(y, 24), W: w * CW};
    }
    function render() {
      const v = host.spec().sequence_view;
      if (!v) { box.innerHTML = ''; layout = null; return false; }
      if (!box.querySelector('.sqv')) {
        box.innerHTML = `<div class="sqv"><div class="sqbar"><span class="sqt"></span><span class="sqnote muted"></span><span class="sqhover muted"></span><button class="quiet sqx" title="back to the plain strip (sequence close)">×</button></div>` +
          `<div class="sqbody"><canvas class="sqlab"></canvas><div class="sqscroll"><div class="sqspacer"></div><canvas class="sqcan"></canvas></div></div></div>`;
        box.querySelector('.sqx').onclick = () => host.run('sequence close');
        const sc = box.querySelector('.sqscroll'), cv = box.querySelector('.sqcan');
        sc.addEventListener('scroll', () => paint());
        cv.addEventListener('pointermove', move); cv.addEventListener('pointerleave', () => { hoverCol = null; host.hover(null); box.querySelector('.sqhover').textContent = ''; paint(); });
        cv.addEventListener('pointerdown', down); cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', () => { drag = null; paint(); });
      }
      load();
      draw();
      return true;
    }
    function draw() {
      if (!box.querySelector('.sqv')) return;
      const t = box.querySelector('.sqt'), nt = box.querySelector('.sqnote');
      if (err) { t.textContent = 'Alignment'; nt.textContent = err; nt.className = 'sqnote err'; layout = null; paint(); return; }
      if (!data) { t.textContent = 'Aligning…'; nt.textContent = ''; layout = null; paint(); return; }
      nt.className = 'sqnote muted';
      const B = data.blocks || [];
      t.textContent = data.file ? B[0].title : `${B.length} block${B.length === 1 ? '' : 's'} · ${data.by === 'structure' ? 'by structure' : 'by sequence'}`;
      nt.textContent = (data.notes || []).join(' · ');
      nt.title = nt.textContent;
      build();
      box.querySelector('.sqspacer').style.width = layout.W + 'px';
      box.querySelector('.sqspacer').style.height = layout.H + 'px';
      paint();
    }
    function at(e) {
      const cv = box.querySelector('.sqcan'), sc = box.querySelector('.sqscroll'), rc = cv.getBoundingClientRect();
      const x = e.clientX - rc.left + sc.scrollLeft, y = e.clientY - rc.top;
      if (!layout) return null;
      const L = layout.blocks.find(o => y >= o.y0 && y < o.y1); if (!L) return null;
      const c = Math.floor(x / CW); if (c < 0 || c >= L.b.columns) return null;
      const row = y >= L.rows && y < L.rows + L.b.rows.length * RH ? Math.floor((y - L.rows) / RH) : -1;
      return {L, c, row};
    }
    function hoverText(p) {
      const b = p.L.b, T = host.trace(), z = res0(), bits = [`column ${p.c + 1}`];
      if (p.row >= 0) {
        const r = b.rows[p.row];
        if (r.kind === 'structure' && r.res[p.c] >= 0 && T && z) { const k = z.get(r.object) + r.res[p.c], R = T.residues; bits.unshift(`${r.label}:${R.num[k]} ${R.name[k]}`); }
        else bits.unshift(`${r.label}${r.seq[p.c] !== '-' ? ' ' + r.seq[p.c] : ' (gap)'}`);
      }
      const cv = b.conservation[p.c], id = b.identity[p.c];
      if (cv != null) bits.push(`conservation ${cv.toFixed(2)}`);
      if (id != null) bits.push(`identity ${Math.round(100 * id)} %`);
      return bits.join(' · ');
    }
    function move(e) {
      const p = at(e);
      if (drag) { if (p && p.L === drag.L) { drag.c1 = p.c; paint(); } return; }
      if (!p) { if (hoverCol) { hoverCol = null; host.hover(null); paint(); } return; }
      if (!hoverCol || hoverCol.L !== p.L || hoverCol.c !== p.c || hoverCol.row !== p.row) {
        hoverCol = p;
        host.hover(colRes(p.L.b, p.c, p.row >= 0 && p.L.b.rows[p.row].kind === 'structure' ? p.row : null));
        box.querySelector('.sqhover').textContent = hoverText(p);
        paint();
      }
    }
    function down(e) {
      const p = at(e); if (!p) return;
      e.preventDefault();
      drag = {L: p.L, c0: p.c, c1: p.c, row: p.row >= 0 && p.L.b.rows[p.row].kind === 'structure' ? p.row : null, mode: host.selMode(e)};
      try { e.target.setPointerCapture(e.pointerId); } catch (x) { /* synthetic */ }
      paint();
    }
    function up() {
      if (!drag) return;
      const d = drag; drag = null;
      const list = [];
      for (let c = Math.min(d.c0, d.c1); c <= Math.max(d.c0, d.c1); c++) list.push(...colRes(d.L.b, c, d.row));
      if (list.length) host.setSel([...new Set(list)], d.mode); else paint();
    }
    // the selection made elsewhere: its first column brought into view when none of it shows
    function mark() {
      if (!layout || !data) return;
      const sel = host.selected(), sc = box.querySelector('.sqscroll'); if (!sel || !sel.size || !sc) { paint(); return; }
      const z = res0(); let first = null, seen = false;
      const c0 = Math.floor(sc.scrollLeft / CW), c1 = c0 + Math.ceil(sc.clientWidth / CW);
      for (const o of layout.blocks) o.b.rows.forEach(r => {
        if (r.kind !== 'structure' || !z) return;
        const base = z.get(r.object); if (base == null) return;
        for (let c = 0; c < r.res.length; c++) if (r.res[c] >= 0 && sel.has(base + r.res[c])) { if (c >= c0 && c < c1) seen = true; if (first == null || c < first) first = c; break; }
      });
      if (!seen && first != null) sc.scrollLeft = Math.max(0, first * CW - 40);
      paint();
    }
    function paint() {
      const lab = box.querySelector('.sqlab'), cv = box.querySelector('.sqcan'), sc = box.querySelector('.sqscroll'); if (!cv) return;
      const dpr = window.devicePixelRatio || 1, W = Math.max(40, sc.clientWidth), H = layout ? layout.H : 24;
      for (const [c, w] of [[lab, LABW], [cv, W]]) { c.width = Math.round(w * dpr); c.height = Math.round(H * dpr); c.style.width = w + 'px'; c.style.height = H + 'px'; }
      const g = cv.getContext('2d'), gl = lab.getContext('2d');
      g.setTransform(dpr, 0, 0, dpr, 0, 0); gl.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, W, H); gl.clearRect(0, 0, LABW, H);
      const ink = css('--ink') || '#222', ink3 = css('--ink3') || '#888', line = css('--line') || '#ddd', dat = css('--data') || '#2f6fd6', plane = css('--plane') || '#fff';
      if (!layout || !data) return;
      const x0 = sc.scrollLeft, c0 = Math.max(0, Math.floor(x0 / CW)), cN = Math.ceil((x0 + W) / CW) + 1;
      cv.style.transform = `translateX(${x0}px)`;          // (the canvas stays over the visible part of the spacer)
      const sel = host.selected() || new Set(), z = res0();
      g.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace'; g.textAlign = 'center'; g.textBaseline = 'middle';
      gl.font = '600 11px system-ui, sans-serif'; gl.textBaseline = 'middle';
      for (const o of layout.blocks) {
        const b = o.b, c1 = Math.min(b.columns, cN);
        g.fillStyle = ink3; g.textAlign = 'left'; g.font = '600 11px system-ui, sans-serif'; g.fillText(b.title || '', 4, o.head + HEAD / 2); g.textAlign = 'center';
        // the ruler: every tenth column numbered; columns with a selected residue marked
        g.fillStyle = ink3; g.font = '10px system-ui, sans-serif';
        for (let c = c0; c < c1; c++) {
          const x = c * CW - x0;
          if ((c + 1) % 10 === 0) { g.fillText(String(c + 1), x + CW / 2, o.ruler + 6); g.fillRect(x + CW / 2, o.ruler + 12, 1, 4); }
        }
        g.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
        b.rows.forEach((r, i) => {
          const y = o.rows + i * RH, base = r.kind === 'structure' && z ? z.get(r.object) : null;
          gl.fillStyle = r.kind === 'structure' ? ink : ink3;
          const t = r.label.length > 15 ? r.label.slice(0, 14) + '…' : r.label; gl.fillText(t, 2, y + RH / 2);
          for (let c = c0; c < c1; c++) {
            const ch = r.seq[c], x = c * CW - x0;
            if (ch === '-') { g.fillStyle = line; g.fillRect(x + 2, y + RH / 2, CW - 4, 1); continue; }
            const on = base != null && r.res[c] >= 0 && sel.has(base + r.res[c]);
            const bg = on ? dat : (b.nucleic ? NUC[ch] : CLX[ch]);
            if (bg) { g.globalAlpha = on ? 1 : 0.3; g.fillStyle = bg; g.fillRect(x, y + 1, CW, RH - 2); g.globalAlpha = 1; }
            g.fillStyle = on ? plane : ink; g.fillText(ch, x + CW / 2, y + RH / 2 + 0.5);
          }
        });
        // the bars
        gl.fillStyle = ink3; gl.font = '10.5px system-ui, sans-serif'; gl.fillText('conservation', 2, o.cons + BAR / 2); gl.fillText('identity', 2, o.ident + BAR / 2); gl.font = '600 11px system-ui, sans-serif';
        for (let c = c0; c < c1; c++) {
          const x = c * CW - x0, cv0 = b.conservation[c], id = b.identity[c];
          if (cv0 == null) { g.fillStyle = line; g.fillRect(x + 1, o.cons + BAR - 3, CW - 2, 2); }
          else { const h = Math.max(1, cv0 * (BAR - 3)); g.fillStyle = '#7b5ea7'; g.fillRect(x + 1, o.cons + BAR - 1 - h, CW - 2, h); }
          if (id != null) { const h = Math.max(1, id * (BAR - 3)); g.fillStyle = '#2a9d8f'; g.fillRect(x + 1, o.ident + BAR - 1 - h, CW - 2, h); }
        }
        // the column under the pointer, the drag's columns
        const band = (ca, cb, col, a) => { g.globalAlpha = a; g.fillStyle = col; g.fillRect(ca * CW - x0, o.ruler, (cb - ca + 1) * CW, o.y1 - o.ruler); g.globalAlpha = 1; };
        if (hoverCol && hoverCol.L === o) band(hoverCol.c, hoverCol.c, dat, 0.18);
        if (drag && drag.L === o) band(Math.min(drag.c0, drag.c1), Math.max(drag.c0, drag.c1), dat, 0.22);
      }
    }
    return {render, mark, load, dispose: () => { box.innerHTML = ''; }, get data() { return data; }, get error() { return err; }, get pending() { return pending; }};
  }
  return {commands, register, viewer};
});
