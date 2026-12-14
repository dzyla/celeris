// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Assemblies and symmetry in the Studio (celeris/studio_symmetry.py makes the copies; docs/studio.md "Assemblies and
// symmetry"): a model drawn as its biological assembly (object key assembly), its crystal symmetry mates (an object of
// its own with mates {within, select}), a point-group or helical expansion (symmetry {group, center,
// rise, twist, copies} - RELION's axes: Cn about z, the Dn 2-fold about x, T / O / I as its symmetry library) and the
// unit cell's edges (cell). Each control runs its command (assembly, symexp, cell, symmetry: registered into
// web/studiocmd.js); studioscene.js draws the cell's edges (cellMesh) and colours by copy (copyColour, legend).
//   CelerisStudioSym.register(CelerisStudioCmd, CelerisStudioSuggest?); .cellMesh(corners, T, colour); .rows(o, k, info,
//   esc); .wire(k, $, run); .copyLegend(info, palette); .RECIPES; .parseCentre(text)
(function (root) {
  'use strict';
  const GROUP = /^(C\d{1,3}|D\d{1,3}|T|O|I|I1|I2)$/i;
  const THIN = 0.3, CELL_COLOUR = '#8a919e';
  const fmt = (x, d = 2) => (isFinite(x) ? (+x).toFixed(d).replace(/\.?0+$/, '') : '–');

  // 'map' | 'x,y,z' -> 'map' | [x, y, z] (A)
  function parseCentre(v) {
    const s = String(v ?? 'map').trim().toLowerCase();
    if (s === 'map' || s === '') return 'map';
    const p = s.split(',').map(Number);
    if (p.length !== 3 || !p.every(isFinite)) throw new Error(`center: map or x,y,z in Å (center 107.6,107.6,107.6), not '${v}'`);
    return p;
  }
  // the copies' check as words: the closest approach between copies, clashes, copies on top of others
  function checkText(c) {
    const k = c && c.check; if (!k) return '';
    if (k.overlapping && k.overlapping.length) return `copies ${k.overlapping.slice(0, 8).join(', ')} lie on copy 1 (the model has this symmetry already, or the centre is off)`;
    if (k.closest == null) return 'no copy within 8 Å of copy 1';
    return `closest approach between copies ${fmt(k.closest)} Å (${k.pair.join(' – ')})${k.clashes ? `; ${k.clashes} atoms of copy 1 within 2.2 Å of another copy - a clash` : ', no clash'}`;
  }
  const asmText = a => `${a.id}${a.details ? ' – ' + a.details.replace(/_/g, ' ') : ''}${a.oligomeric ? ` (${a.oligomeric.toLowerCase()}` + (a.chains ? `, ${a.chains} chains` : '') + ')' : a.chains ? ` (${a.chains} chains)` : ''}`;

  // ------------------------------------------------------------------ the unit cell's edges (studioscene pushShapes)
  // corners: 8 points (A; fractional 000, 100, 010, 110, 001, 101, 011, 111) -> triangles in the trace's voxels
  function cellMesh(corners, T, colour = CELL_COLOUR) {
    const Gm = (typeof module !== 'undefined' && module.exports) ? require('./studiogeom.js') : root.CelerisStudioGeom;
    if (!Gm || !corners || corners.length !== 8 || !T) return null;
    const E = [[0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3], [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7]];
    const span = Math.max(...E.map(([a, b]) => Math.hypot(...[0, 1, 2].map(i => corners[a][i] - corners[b][i]))));
    const r = Math.max(0.15, Math.min(1.2, 0.0025 * span)), c = [1, 3, 5].map(i => parseInt(colour.slice(i, i + 2), 16));
    const mk = Gm.Mesh();
    for (const [a, b] of E) mk.cylinder(corners[a], corners[b], r, c, false, 12);
    for (const p of corners) mk.sphere(p, r, c, 1);
    const m = mk.arrays(T.origin || [0, 0, 0], T.apix || 1);
    m.res = new Float32Array(m.n).fill(-1);
    return m;
  }

  // the colour key of a model coloured by copy: a swatch per copy, 6 at most (then '… n more')
  function copyLegend(info, L, hex = x => x) {
    if (!info || !info.copies || !info.copies.copies) return null;
    const cs = info.copies.copies, MAXK = 6;
    const lab = c => (info.copies.kind === 'mates' ? `${c.op} + (${(c.cell || []).join(', ')})` : info.copies.kind === 'assembly' ? `operator ${c.name}` : `copy ${c.n}`);
    const entries = cs.slice(0, cs.length > MAXK ? MAXK - 1 : MAXK).map(c => ({color: hex(L[(c.n - 1) % L.length]), label: lab(c)}));
    if (cs.length > MAXK) entries.push({color: '#888888', label: `… ${cs.length - MAXK + 1} more, the palette in turn`});
    return {kind: 'swatches', title: `${info.name}: ${cs.length} cop${cs.length === 1 ? 'y' : 'ies'}`, unit: '', entries, by: 'copy'};
  }

  // ------------------------------------------------------------------ the model panel's Copies section (studio.js)
  // info: the resolved object (assemblies, crystal, copies); every control runs its command
  function rows(o, k, info, esc) {
    info = info || {};
    const A = info.assemblies || [], cr = info.crystal, cp = info.copies, kind = o.assembly ? 'assembly' : o.symmetry ? 'symmetry' : o.mates ? 'mates' : '';
    if (!A.length && !(cr && cr.crystal) && !kind && o.type !== 'model') return '';
    const opt = (v, t, cur) => `<option value="${esc(v)}" ${v === cur ? 'selected' : ''}>${esc(t)}</option>`;
    const s = o.symmetry || {}, cen = Array.isArray(s.center) ? s.center.join(',') : 'map';
    const note = cp ? `${cp.copies.length} cop${cp.copies.length === 1 ? 'y' : 'ies'}, ${Number(cp.atoms).toLocaleString()} atoms; ${esc(checkText(cp))}.` : '';
    return `<details class="copies" ${kind || o.cell ? 'open' : ''}><summary>Assembly and symmetry${kind || o.cell ? ' ●' : ''}</summary>
      ${o.mates ? `<div class="note">The symmetry mates within ${fmt(o.mates.within)} Å${o.mates.select ? ' of ' + esc(o.mates.select) : ''}: each copy tagged with its operator and cell shift.</div>` : `
      <div class="row"><label for="yasm" title="the file's biological assemblies (pdbx_struct_assembly; REMARK 350): the copies made from its operators">Assembly</label><select id="yasm">${opt('', 'as deposited', o.assembly || '')}${A.map(a => opt(a.id, asmText(a), o.assembly || '')).join('')}</select></div>
      <div class="row"><label for="ygrp" title="a point group about a centre (RELION's axes: Cn about z, the D 2-fold about x, T, O, I as its library); the map's centre: its origin + n/2 voxels">Symmetry</label><input id="ygrp" placeholder="C3, D2, I…" value="${esc(s.group || '')}" style="max-width:64px">
        <input id="ycen" title="the centre: map (the scene's map) or x,y,z in Å" value="${esc(s.group ? cen : 'map')}" style="max-width:120px" aria-label="symmetry centre"><button id="ysym" class="quiet">Apply</button><button id="ysymoff" class="quiet" ${o.symmetry ? '' : 'disabled'}>Off</button></div>
      ${cr && cr.crystal ? `<div class="row"><label title="${esc(cr.group)}; a ${cr.cell.slice(0, 3).map(x => fmt(x, 1)).join(' × ')} Å cell">Crystal</label><label class="muted" style="min-width:0"><input type="checkbox" id="ycell" ${o.cell ? 'checked' : ''}> unit cell</label>
        <button id="ysymexp" class="quiet" title="the symmetry mates with an atom within this distance of the model (symexp)">Mates within</button><input id="ywithin" type="number" min="1" max="30" step="1" value="6" style="max-width:52px" aria-label="mates within, Å"><span class="muted">Å</span></div>`
        : cr ? `<div class="note">No crystal cell (${cr.cell.slice(0, 3).map(x => fmt(x, 1)).join(' × ')} Å: a cryo-EM entry's placeholder) - expand by the map's point group instead.</div>` : ''}`}
      ${note ? `<div class="note">${note}</div>` : ''}
    </details>`;
  }
  function wire(k, $, run) {
    const N = `#${k + 1}`;
    if ($('#yasm')) $('#yasm').onchange = e => run(`assembly ${N} ${e.target.value || 'asymmetric'}`);
    if ($('#ysym')) $('#ysym').onclick = () => { const g = $('#ygrp').value.trim(), c = $('#ycen').value.trim(); if (g) run(`symmetry ${N} ${g}${c && c !== 'map' ? ' center ' + c : ''}`); };
    if ($('#ysymoff')) $('#ysymoff').onclick = () => run(`symmetry ${N} off`);
    if ($('#ycell')) $('#ycell').onchange = e => run(`cell ${N} ${e.target.checked ? 'show' : 'hide'}`);
    if ($('#ysymexp')) $('#ysymexp').onclick = () => { const d = parseFloat($('#ywithin').value); run(`symexp ${N} within ${isFinite(d) ? d : 6}`); };
  }

  // ------------------------------------------------------------------ commands (web/studiocmd.js extend)
  const RECIPES = [
    {line: 'assembly #1 1', when: ['model'], words: 'biological assembly bioassembly oligomer complete capsid whole complex unit copies'},
    {line: 'assembly #1 list', when: ['model'], words: 'assembly assemblies list biological oligomer'},
    {line: 'symexp #1 within 6', when: ['model'], words: 'symmetry mates crystal packing symexp neighbours lattice contacts'},
    {line: 'cell #1 show', when: ['model'], words: 'unit cell box crystal lattice'},
    {line: 'symmetry #1 D2 center map', when: ['model'], words: 'symmetry expand point group copies asymmetric unit whole complex d2 c3'},
    {line: 'color #1 bycopy', when: ['model'], words: 'colour copy copies operator each copy assembly symmetry'},
    {line: 'style #1 tube', when: ['model'], words: 'tube trace ribbon backbone smooth uniform thin thick worm ca spline'},
    {line: 'style #1 trace', when: ['model'], words: 'thin trace tube backbone ca line'},
  ];
  // whole models a command names (#N, or the scene's only model)
  function modelsOf(spec, ctx, H, cmd) {
    const all = ctx.objects(), ms = all.map((o, k) => (o.type === 'model' ? k : -1)).filter(k => k >= 0);
    if (!spec) { if (ms.length === 1) return ms; throw new Error(ms.length ? `${cmd}: name the model (${cmd} #1 ...)` : `${cmd}: no model in the scene`); }
    const w = H.objsOf(spec, ctx, 'model');
    if (!w || !w.length) throw new Error(`${cmd}: whole models (#1), not parts of them`);
    return w;
  }
  const infoOf = (ctx, k) => (ctx.copiesOf ? ctx.copiesOf(k) : null);
  const done = (ctx, k, said) => { const i = infoOf(ctx, k); return i && i.copies ? `${said}: ${i.copies.copies.length} cop${i.copies.copies.length === 1 ? 'y' : 'ies'}, ${Number(i.copies.atoms).toLocaleString()} atoms; ${checkText(i.copies)}` : said; };
  // (the scene's warnings about copies: the server refused an expansion)
  const refusedFor = (ctx, k) => (ctx.warningsOf ? ctx.warningsOf(k) : []);

  function register(C, SUG) {
    if (!C || !C.extend || Object.hasOwn(C.COMMANDS, 'symexp')) return;      // (once)
    C.extend('assembly', {
      usage: 'assembly [#N] <id> | asymmetric | list',
      help: 'Draw a model as one of its biological assemblies (the deposited file\'s pdbx_struct_assembly or REMARK 350: the copies generated from its operators, chains named as RCSB names them - A, A-2 ...), as deposited again (asymmetric), or list the assemblies.',
      words: ['list', 'asymmetric', '1', '2'],
      run: async (args, ctx, H) => {
        const [spec, rest] = H.split(args);
        if (rest.length !== 1) throw new Error('assembly: assembly #1 1, assembly #1 asymmetric or assembly #1 list');
        const ks = modelsOf(spec, ctx, H, 'assembly'), w = String(rest[0]);
        if (w.toLowerCase() === 'list') {
          return ks.map(k => { const i = infoOf(ctx, k) || {}; const A = i.assemblies || [];
            return `#${k + 1}: ` + (A.length ? A.map(a => asmText(a) + (a.atoms ? `, ${Number(a.atoms).toLocaleString()} atoms` : '')).join(' · ') : 'no biological assembly in the file'); }).join(' · ');
        }
        const off = ['asymmetric', 'deposited', 'asu', 'off', 'none', '0'].includes(w.toLowerCase());
        if (!off && !/^[A-Za-z0-9_.-]{1,16}$/.test(w)) throw new Error(`assembly: '${w}' is not an assembly's id (assembly #1 list names them)`);
        for (const k of ks) {
          const i = infoOf(ctx, k);
          if (!off && i && i.assemblies && !i.assemblies.some(a => a.id === w))
            throw new Error(`#${k + 1}: no assembly ${w} (${i.assemblies.length ? 'its assemblies: ' + i.assemblies.map(a => a.id).join(', ') : 'the file names none'})`);
        }
        await ctx.change(sp => { for (const k of ks) { const o = sp.objects[k]; delete o.symmetry; delete o.mates; if (off) delete o.assembly; else o.assembly = w; } return ''; }, 'assembly');
        refit(ctx);
        if (off) return `${ks.map(k => '#' + (k + 1)).join(', ')}: as deposited`;
        const bad = ks.flatMap(k => refusedFor(ctx, k));
        if (bad.length) throw new Error(bad.join('; '));
        return ks.map(k => done(ctx, k, `#${k + 1} assembly ${w}`)).join(' · ');
      }});
    C.extend('symexp', {
      usage: 'symexp [#N] within <d> [select spec]',
      help: 'The crystal symmetry mates of a model: every copy by the space group\'s operators and cell shifts with an atom within d Å (default 6, at most 30) of the model or of the selection, as one new object (symmetry mates of #N) whose copies are tagged with their operator and cell shift. Needs the model\'s cell and space group (CRYST1 / _cell): a cryo-EM entry\'s 1 Å cell is refused.',
      words: ['within', 'select'],
      run: async (args, ctx, H) => {
        const [opt, words] = H.options(args, ['within', 'select', 'cutoff'], 'symexp');
        const [spec, rest] = H.split(words);
        H.unknown('symexp', rest, 'within, select');
        const ks = modelsOf(spec, ctx, H, 'symexp');
        if (ks.length !== 1) throw new Error('symexp: one model at a time (symexp #1 within 6)');
        const k = ks[0], d = H.num(opt.within ?? opt.cutoff ?? 6, 'within', 0.5, 30), i = infoOf(ctx, k);
        if (i && !(i.crystal && i.crystal.crystal))
          throw new Error(i.crystal ? `#${k + 1}: its cell is ${i.crystal.cell.slice(0, 3).map(x => fmt(x, 1)).join(' × ')} Å - a cryo-EM entry's placeholder, not a crystal: expand by the map's point group (symmetry #${k + 1} D2 center map)` : `#${k + 1}: no unit cell (CRYST1 / _cell) - no crystal symmetry`);
        let sel = '';
        if (opt.select != null) { const ps = H.parseSpec(opt.select); sel = H.toSelect(ps).replace(/#\d+\//g, ''); if (!sel || /[~]|protein|ligand|water|nucleic|ions|glycan/.test(sel)) throw new Error('symexp: select chains or residue ranges (select /A, select /A:10-50)'); }
        let n = -1;
        await ctx.change(sp => {
          const cl = v => (v == null ? v : JSON.parse(JSON.stringify(v)));
          const o = sp.objects[k], x = {type: 'model', source: cl(o.source), name: `symmetry mates of #${k + 1}`, visible: true,
            style: o.style || 'cartoon', color_by: 'copy', mates: Object.assign({within: d}, sel ? {select: sel} : {})};
          for (const key of ['transform', 'cartoon']) if (o[key]) x[key] = cl(o[key]);
          sp.objects.push(x); n = sp.objects.length - 1; return '';
        }, 'symexp');
        refit(ctx);
        const bad = refusedFor(ctx, n);
        if (bad.length) throw new Error(bad.join('; '));
        const j = infoOf(ctx, n);
        return j && j.copies ? `#${n + 1} symmetry mates of #${k + 1}: ${j.copies.copies.length} within ${fmt(d)} Å${sel ? ' of ' + sel : ''} (${j.copies.copies.map(c => `${c.op} ${(c.cell || []).join(',')}`).slice(0, 6).join('; ')}${j.copies.copies.length > 6 ? ' …' : ''})`
          : `#${n + 1} symmetry mates of #${k + 1} within ${fmt(d)} Å`;
      }});
    C.extend('cell', {
      usage: 'cell [#N] show | hide',
      help: 'Draw or hide the unit cell\'s edges of a crystal structure (its cell from CRYST1 / _cell, in the model\'s frame).',
      words: ['show', 'hide'],
      run: async (args, ctx, H) => {
        const [spec, rest] = H.split(args), w = (rest[0] || 'show').toLowerCase();
        if (rest.length > 1 || !['show', 'hide', 'on', 'off'].includes(w)) throw new Error('cell: cell #1 show or cell #1 hide');
        const ks = modelsOf(spec, ctx, H, 'cell'), on = w === 'show' || w === 'on';
        if (on) for (const k of ks) { const i = infoOf(ctx, k); if (i && !(i.crystal && i.crystal.crystal)) throw new Error(i.crystal ? `#${k + 1}: a ${i.crystal.cell.slice(0, 3).map(x => fmt(x, 1)).join(' × ')} Å cell is a cryo-EM entry's placeholder, no crystal` : `#${k + 1}: no unit cell (CRYST1 / _cell)`); }
        return ctx.change(sp => { for (const k of ks) { if (on) sp.objects[k].cell = true; else delete sp.objects[k].cell; } return `${ks.map(k => '#' + (k + 1)).join(', ')}: unit cell ${on ? 'shown' : 'hidden'}`; }, 'cell');
      }});
    C.extend('symmetry', {
      usage: 'symmetry [#N] <C3 | D2 | T | O | I ...> [center map | x,y,z] [rise r twist t copies n] | symmetry [#N] helical rise r twist t copies n [center ...] | symmetry [#N] off | check',
      help: 'Expand a model of an asymmetric unit by a point group about a centre (the map\'s centre - its origin + n/2 voxels, as RELION reconstructs - or x,y,z in Å): RELION\'s axes, Cn about z, the Dn 2-fold about x, T, O and I as its symmetry library; with rise (Å along z), twist (degrees) and copies n the helical copies -n .. n too. check: the closest approach between the copies (a clash or copies on top of each other: a wrong centre or group).',
      words: ['center', 'rise', 'twist', 'copies', 'off', 'check', 'helical', 'map', 'C2', 'C3', 'D2', 'I'],
      run: async (args, ctx, H) => {
        const [opt, words] = H.options(args, ['center', 'centre', 'rise', 'twist', 'copies'], 'symmetry');
        const [spec, rest] = H.split(words);
        const ks = modelsOf(spec, ctx, H, 'symmetry'), w = (rest[0] || '').toLowerCase();
        if (rest.length !== 1) throw new Error('symmetry: symmetry #1 D2 [center map | x,y,z], symmetry #1 helical rise 4.75 twist -1.2 copies 10, symmetry #1 off or symmetry #1 check');
        if (w === 'off' || w === 'none') return ctx.change(sp => { for (const k of ks) delete sp.objects[k].symmetry; return `${ks.map(k => '#' + (k + 1)).join(', ')}: no symmetry copies`; }, 'symmetry');
        if (w === 'check') return ks.map(k => { const i = infoOf(ctx, k); return `#${k + 1}: ` + (i && i.copies ? checkText(i.copies) : 'no copies'); }).join(' · ');
        const helical = w === 'helical' || w === 'helix';
        if (!helical && !GROUP.test(w)) throw new Error(`symmetry: '${rest[0]}' is not a point group (C1 - Cn, D2 - Dn, T, O, I) or helical`);
        const s = {group: helical ? 'C1' : w.toUpperCase(), center: parseCentre(opt.center ?? opt.centre)};
        if (opt.rise != null || opt.twist != null || opt.copies != null || helical) {
          if (opt.rise == null || opt.copies == null) throw new Error('symmetry: helical copies need rise (Å), twist (degrees) and copies (on each side)');
          s.rise = H.num(opt.rise, 'rise', -1000, 1000); s.twist = H.num(opt.twist ?? 0, 'twist', -360, 360);
          s.copies = Math.round(H.num(opt.copies, 'copies', 1, 500));
        }
        if (s.group === 'C1' && !s.copies) throw new Error('symmetry: C1 makes no copy (a group such as C3 or D2, or helical rise / twist / copies)');
        await ctx.change(sp => { for (const k of ks) { const o = sp.objects[k]; delete o.assembly; delete o.mates; o.symmetry = Object.assign({}, s); } return ''; }, 'symmetry');
        refit(ctx);
        const bad = ks.flatMap(k => refusedFor(ctx, k));
        if (bad.length) throw new Error(bad.join('; '));
        const about = s.center === 'map' ? "the map's centre" : s.center.map(x => fmt(x, 2)).join(', ') + ' Å';
        return ks.map(k => { const i = infoOf(ctx, k), c = i && i.copies && i.copies.centre;
          return done(ctx, k, `#${k + 1} ${helical ? 'helical' : s.group}${s.copies ? ` ± ${s.copies} (rise ${fmt(s.rise)} Å, twist ${fmt(s.twist)}°)` : ''} about ${about}${s.center === 'map' && c ? ` (${c.map(x => fmt(x, 2)).join(', ')} Å)` : ''}`); }).join(' · ');
      }});
    if (SUG && SUG.extend) SUG.extend({verbs: ['assembly', 'symexp', 'cell', 'symmetry'], recipes: RECIPES,
      examples: {assembly: ['assembly #1 1', 'assembly #1 list', 'assembly #1 asymmetric'],
        symexp: ['symexp #1 within 6', 'symexp #1 within 4 select /A'],
        cell: ['cell #1 show', 'cell #1 hide'],
        symmetry: ['symmetry #1 D2 center map', 'symmetry #1 C3 center 120,120,120', 'symmetry #1 helical rise 4.75 twist -1.2 copies 5', 'symmetry #1 check', 'symmetry #1 off'],
        style: ['style #1 tube', 'style #1 tube radius 0.5', 'style #1 trace'],
        cartoon: ['cartoon style #1 tube radius 1.2'],
        color: ['color #1 bycopy'],
        open: ['open 1STM assembly 1']}});
  }
  // the view framed again on what the model now is (a full assembly looked 'not rendered' - it was, but
  // the view stayed on the asymmetric unit, filled by the nearest copies): after an assembly, symmetry copies or mates
  function refit(ctx) { try { if (ctx.fit) ctx.fit(); } catch (e) { /* nothing open */ } }
  const api = {RECIPES, THIN, CELL_COLOUR, parseCentre, checkText, cellMesh, copyLegend, rows, wire, register};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else { root.CelerisStudioSym = api; register(root.CelerisStudioCmd, root.CelerisStudioSuggest); }
})(typeof window !== 'undefined' ? window : globalThis);
