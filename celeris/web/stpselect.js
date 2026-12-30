// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 6 of studio.js: selections (pageSelect(page), run by studio.js) - a selection as text, clicks,
// box and lasso, operations, named selections, the sequence, the roving display, the ligand site, the style rules.
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageSelect = function (page) {
  'use strict';
  const {$, esc, CMD, api, status, S, change, viewFollow, SCol, qw, specFor, noCommand, ssSelection} = page;
  // ---------------------------------------------------------------- selection: click in the view, or text
  // The selection is a set of atoms (page.selAtoms, web/studiosel.js AtomSet over the drawn atoms) with its residues
  // (page.selRes: a residue with any atom selected - what residue-level tools take); the spec holds it as text (spec
  // selection: saved with the scene, each change an undo step - stpstate selChange). Clicks, boxes and the sequence take
  // whole residues; a text takes what it names (/A:161@NZ: one atom).
  const SEL = window.CelerisStudioSel;
  const nModels = () => page.spec.objects.filter(o => o.type === 'model').length;
  const modelOf = () => (S.selModel ? S.selModel() : null);
  // (the level of a set - atom, residue, chain, model -, worked out once per set)
  let lvlMemo = {a: null, l: null};
  const levelOf = (A, M) => { if (lvlMemo.a !== A || lvlMemo.m !== M) lvlMemo = {a: A, m: M, l: SEL.levelOf(A, M)}; return lvlMemo.l; };
  // the selection as text: whole residues as runs in each chain's own order, their ends as numbered - insertion codes kept
  // (A:100A), a run stopping at a residue left out and at a gap in the numbering; residues taken in part by their atoms
  // (/A:161@NZ) - the text selects these atoms and no others
  // (set: residues - a Set of indices - as text instead of the selection: ss sel helix writes each model's own)
  function selText(set = null) {
    const M = modelOf();
    let A = page.selAtoms;
    if (set) { if (!M || !set.size) return ''; const m = new Uint8Array(M.nRes); for (const r of set) if (r >= 0 && r < M.nRes) m[r] = 1; A = SEL.fromResidues(M, m); }
    if (!M || !A || A.empty()) return '';
    return SEL.textOf(A, M, {models: nModels()});
  }
  // the residues of the atoms (page.selRes) and the residue highlight, the bar, the inspector, the sequence
  function setAtoms(A) {
    const M = modelOf();
    page.selAtoms = A && M && !A.empty() ? A : null;
    const set = new Set();
    if (page.selAtoms) { const m = page.selAtoms.residues(M); for (let r = 0; r < m.length; r++) if (m[r]) set.add(r); }
    page.selRes = set;
  }
  // the selection made (atoms; text: what the spec keeps - by default the atoms as text): the page's state, the spec's
  // selection (an undo step) and what shows it
  function commitSel(A, text = null) {
    setAtoms(A);
    let t = page.selAtoms ? (text != null ? text : selText()) : '';
    if (t.length > 200000) t = '';                   // (viewspec.SELECTION_MAX: longer, the page keeps it, the scene does not)
    page.selShown = t;
    if (S.trace) page.selChange(t);
    showSelection();
  }
  // the spec's selection on the atoms drawn now (a scene opened or drawn again, an undo step): no undo step of its own
  function restoreSelection() {
    const t = page.spec.selection || '';
    narrowStack.length = 0;                          // (Down goes back only through the steps Up made since)
    page.selShown = t; S.selection = t;
    setAtoms(t && S.trace ? S.selectAtoms(t) : null);
    showSelection();
  }
  // the selection's read-out: a summary ("391 residues in chain A", "26 residues in chains A and B", "1,204 residues in 12
  // chains"; one residue by name) in the view's bar and the Selection tab; the tab's line opens to the counts per chain
  // and the residues as text (written only while it is open: the text of a large selection is long)
  const nf = new Intl.NumberFormat('en-US');
  function selChains() {
    const T = S.trace, by = new Map(); if (!T) return by;
    const R0 = T.residues, many = page.spec.objects.length > 1;
    for (const r of page.selRes) { const c = (R0.obj[r] && many ? '#' + (R0.obj[r] + 1) + '/' : '') + R0.chain0[r]; by.set(c, (by.get(c) || 0) + 1); }
    return by;
  }
  function selSummary(by) {
    const T = S.trace, n = page.selRes.size; if (!n || !T) return '';
    const A = page.selAtoms, M = modelOf();
    if (A && M && levelOf(A, M) === 'atom') { const k = A.count(), t = `${nf.format(k)} atom${k === 1 ? '' : 's'}: ${selText()}`; return t.length > 90 ? t.slice(0, 88) + '…' : t; }
    if (n === 1) { const r = [...page.selRes][0], Rr = T.residues; return `${Rr.obj[r] && page.spec.objects.length > 1 ? '#' + (Rr.obj[r] + 1) + '/' : ''}${Rr.chain0[r]}:${String(Rr.num[r]).trim()} ${Rr.name[r]}`; }
    const ch = [...by.keys()], where = ch.length === 1 ? `chain ${ch[0]}` : ch.length <= 3 ? `chains ${ch.slice(0, -1).join(', ')} and ${ch[ch.length - 1]}` : `${nf.format(ch.length)} chains`;
    return `${nf.format(n)} residues in ${where}`;
  }
  function selDetail() {
    const det = $('#seldet'); if (!det) return;
    const n = page.selRes.size, T = S.trace;
    if (!det.open || !n || !T) { $('#sellist').textContent = ''; if ($('#selins')) $('#selins').hidden = true; return; }
    const na = page.selAtoms ? page.selAtoms.count() : 0;
    const by = selChains();
    $('#selins').textContent = `${nf.format(n)} residue${n === 1 ? '' : 's'}, ${nf.format(na)} atom${na === 1 ? '' : 's'}` + (by.size > 1 ? `; per chain: ${[...by].map(([c, k]) => `${c} ${nf.format(k)}`).join(', ')}` : '');
    $('#selins').hidden = false;
    $('#sellist').textContent = selText();
  }
  function showSelection() {
    const T = S.trace, n = page.selRes.size;
    if (S.model) S.model.selection([...page.selRes]);
    $('#selbar').hidden = !n;
    const sum = n && T ? selSummary(selChains()) : '';
    $('#seltext').textContent = sum;
    const det = $('#seldet'), head = $('#selsum');
    if (n) head.innerHTML = `<span>${esc(sum)}</span><span class="sub">${det && det.open ? 'hide the list' : 'show the list'}</span>`;
    else { head.textContent = 'Nothing selected. Click a residue in the view, or select by text below.'; if (det) det.open = false; }
    head.className = n ? '' : 'muted';
    selDetail();
    markSequence();
    document.querySelectorAll('#selstyles button, #selcolgo, #selfocus, #sellabel, #selzone').forEach(b => { b.disabled = !n; });
    ligOfSelection();
  }
  if ($('#seldet')) {
    // (nothing selected: the line does not open; opened: the counts and the residues written, the line's hint follows)
    $('#selsum').addEventListener('click', ev => { if (!page.selRes.size) ev.preventDefault(); });
    $('#seldet').addEventListener('toggle', () => { const h = $('#selsum .sub'); if (h) h.textContent = $('#seldet').open ? 'hide the list' : 'show the list'; selDetail(); });
  }
  // the view bar's read-out: the Selection tab, its list open
  $('#seltext').onclick = () => { const t = document.querySelector('.tabs button[data-t="sel"]'); if (t) t.click(); const d = $('#seldet'); if (d && page.selRes.size) { d.open = true; d.scrollIntoView({block: 'nearest'}); } };
  // a selection by text (the field, select commands, a saved selection): what it names, atom by atom; a text that does
  // not read is refused with the reason
  function selectText(q) {
    q = String(q || '').trim();
    if (!q) { narrowStack.length = 0; commitSel(null); return 'selection cleared'; }
    if (!S.trace) throw new Error('nothing to select: open a model first');
    const M0 = modelOf(); if (!M0) throw new Error('nothing to select: open a model first');
    let A;
    try { A = SEL.evaluate(q, M0, {mode: 'text'}); } catch (e) { throw new Error(e.message); }
    if (!A || A.empty()) throw new Error(`nothing matches '${q}'`);
    narrowStack.length = 0;
    // (the spec keeps the text as typed - helix stays helix - unless it reads the selection itself: then its atoms)
    let keep = null;
    try { const node = SEL.parse(q); keep = SEL.readsSel(node) ? null : SEL.format(node); } catch (e) { keep = null; }
    commitSel(A, keep);
    return describe(A);
  }
  const describe = A => {
    const M = modelOf(), k = page.selRes.size;
    if (M && levelOf(A, M) === 'atom') { const a = A.count(); return `${a} atom${a === 1 ? '' : 's'} selected`; }
    return `${k} residue${k === 1 ? '' : 's'} selected`;
  };
  // level up / down (the arrow keys on the view, the Selection tab): atoms -> their residues -> chains -> models ->
  // everything; down: the selection before the last step up
  const narrowStack = [];
  function broadenSel() {
    const M = modelOf(), A = page.selAtoms;
    if (!M || !A || A.empty()) throw new Error('nothing is selected');
    const b = SEL.broaden(A, M);
    if (b.level === levelOf(A, M) && b.set.equals(A)) return `the selection is already ${b.level === 'all' ? 'everything' : 'at its widest'}`;
    narrowStack.push(page.spec.selection || selText());
    commitSel(b.set);
    return `selection: ${b.level === 'all' ? 'everything' : b.level + 's'} (${describe(b.set)})`;
  }
  function narrowSel() {
    if (!narrowStack.length) throw new Error('no narrower selection to go back to');
    const t = narrowStack.pop(), A = t && S.trace ? S.selectAtoms(t) : null;
    commitSel(A, t);
    return A ? describe(A) : 'selection cleared';
  }
  document.addEventListener('keydown', e => {
    if ((e.key !== 'ArrowUp' && e.key !== 'ArrowDown') || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
    const t = e.target, typing = t && (/^(INPUT|TEXTAREA|SELECT|BUTTON|LI)$/.test(t.tagName) || t.isContentEditable || (t.closest && t.closest('[role=listbox], .side')));
    if (typing || !S.trace || (!page.selRes.size && e.key === 'ArrowUp')) return;
    e.preventDefault();
    try { status(e.key === 'ArrowUp' ? broadenSel() : narrowSel()); } catch (er) { status(er.message, true); }
  });
  $('#selgo').onclick = () => { try { status(selectText($('#selq').value)); } catch (e) { status(e.message, true); } };
  $('#selq').onkeydown = e => { if (e.key === 'Enter') $('#selgo').click(); };
  $('#selclr').onclick = () => selectText('');
  const needSel = () => { const t = selText(); if (!t) throw new Error('nothing is selected'); return t; };
  // the selection as a command's specification: one chain's residues as ChimeraX writes them (#1/A:30-40,52), else sel
  function cmdSpec(t = selText()) {
    const items = String(t || '').split(',').map(x => x.trim()).filter(Boolean), by = new Map();
    for (const it of items) {
      const m = /^(#\d+\/)?([A-Za-z0-9]{1,4}):(-?\d+(?:--?\d+)?)$/.exec(it);
      if (!m) return 'sel';
      const k = (m[1] ? m[1].slice(0, -1) : '') + '/' + m[2]; if (!by.has(k)) by.set(k, []); by.get(k).push(m[3]);
    }
    if (by.size !== 1) return 'sel';
    const [[k, r]] = [...by]; return `${k}:${r.join(',')}`;
  }
  // the selection's buttons run commands (the log shows them): ChimeraX's displays, each apart - Cartoon draws the
  // cartoon, Sticks / Ball and stick / Spheres show the atoms in that style (on the cartoon: the side chains), Surface a
  // surface layer, the Hide buttons each display or the whole part
  const SEL_CMD = {cartoon: 'show {s} cartoons', sticks: 'style {s} stick', ball: 'style {s} ball', spheres: 'style {s} sphere', surface: 'surface {s}',
    snfg: 'style {s} snfg', snfg_sticks: 'style {s} snfgSticks', hide_atoms: 'hide {s} atoms', hide_cartoon: 'hide {s} cartoons', hidden: 'hide {s}'};
  document.querySelectorAll('#selstyles button').forEach(b => b.onclick = () => {
    try { needSel(); } catch (e) { status(e.message, true); return; }
    page.command(SEL_CMD[b.dataset.st].replace('{s}', cmdSpec())).catch(() => {});
  });
  // (each runs its command, on the selection's specification - or sel: color sel #hex, label sel, view sel, volume #N zone ...)
  const selWord = () => { const t = needSel(); return specFor(t) || 'sel'; };
  $('#selcolgo').onclick = () => { try { page.command(`color ${selWord()} ${$('#selcol').value}`).catch(() => {}); } catch (e) { status(e.message, true); } };
  $('#selfocus').onclick = () => { try { const w = selWord(); viewFollow(w, {spec: w}); } catch (e) { status(e.message, true); } };
  $('#sellabel').onclick = () => { try { page.command(`label ${selWord()}`).catch(() => {}); } catch (e) { status(e.message, true); } };
  $('#selzone').onclick = () => {
    const k = page.spec.objects.findIndex(o => o.type === 'map' && o.visible !== false);
    if (k < 0) { status('There is no visible map to show around the selection.', true); return; }
    let t; try { t = needSel(); } catch (e) { status(e.message, true); return; }
    const zoneOf = z => { try { return CMD.toSelect(CMD.parseSpec(z)) || z; } catch (er) { return z; } };
    const w = [specFor(t), t].find(c => c && zoneOf(c) === t);
    if (w) page.command(`volume #${k + 1} zone ${qw(w)} radius 3`).catch(() => {}); else noCommand('the zone', sp => { sp.objects[k].zone = {select: t, radius: 3}; }, 'zone');
  };
  function focusSel(q) {
    const T = S.trace; if (!T) return 'nothing open';
    const A = S.selectAtoms(q), at = A ? Array.from(A.atoms()) : [];
    if (!at.length) throw new Error(`nothing matches '${q}'`);
    S.focusAtoms(at, Math.max(14, Math.min(60, 6 * Math.cbrt(at.length))));
    return `centred on ${q}`;
  }
  function chipList(box, list, text, onDel) {
    box.innerHTML = list.map((e, i) => `<div class="chip"><span title="${esc(text(e))}">${esc(text(e))}</span><button class="quiet" data-d="${i}" aria-label="remove">×</button></div>`).join('') || '<span class="muted">None yet.</span>';
    box.querySelectorAll('[data-d]').forEach(b => b.onclick = () => onDel(+b.dataset.d));
  }

  // ---------------------------------------------------------------- selection: clicks, box / lasso, sequence, extend
  // A click selects a residue (replaces), Shift-click adds, Ctrl / Cmd-click toggles, a click on empty space clears,
  // a double-click selects the residue's chain (Shift: adds it). Ctrl / Cmd-drag selects in a box, Alt-drag in a lasso
  // (Shift with either: adds). Only residues drawn count. The sequence strip under the view (Sequence) takes clicks and
  // drags along a chain the same way. Every style, colour and surface button acts on the selection; each is a command.
  const selMode = e => (e.shiftKey ? 'add' : (e.ctrlKey || e.metaKey) ? 'toggle' : 'replace');
  // whole residues selected (a click, a box, the sequence, an operation): replace, add, subtract or toggle - on the atoms
  function setSel(list, mode = 'replace') {
    const M = modelOf();
    if (!M) { page.selRes = new Set(mode === 'replace' ? list : []); showSelection(); return `${page.selRes.size} residues selected`; }
    const mask = new Uint8Array(M.nRes); for (const r of list) if (r >= 0 && r < M.nRes) mask[r] = 1;
    const B = SEL.fromResidues(M, mask), A = page.selAtoms ? page.selAtoms.copy() : SEL.AtomSet.none(M.nAtoms);
    let out;
    if (mode === 'replace') out = B;
    else if (mode === 'add') out = A.or(B);
    else if (mode === 'subtract') out = A.andNot(B);
    else {                                         // (toggle: a residue wholly selected goes, else it is taken whole)
      const full = A.residues(M, true), off = new Uint8Array(M.nRes), on = new Uint8Array(M.nRes);
      for (const r of list) { if (full[r]) off[r] = 1; else on[r] = 1; }
      out = A.andNot(SEL.fromResidues(M, off)).or(SEL.fromResidues(M, on));
    }
    narrowStack.length = 0;
    commitSel(out);
    return `${page.selRes.size} residue${page.selRes.size === 1 ? '' : 's'} selected`;
  }
  const chainOf = r => { const R = S.trace.residues, out = []; for (let i = 0; i < R.key.length; i++) if (R.obj[i] === R.obj[r] && R.chain0[i] === R.chain0[r]) out.push(i); return out; };
  function onDouble(r, e) { if (!S.trace || page.tool) return; setSel(chainOf(r), e && e.shiftKey ? 'add' : 'replace'); }
  // the residues inside a box or a lasso (CSS px in the view): the drawn ones whose C-alpha (or first atom) is inside
  function residuesInside(poly) {
    const P = S.residueScreens(), shown = S.shownResidues(); if (!P) return [];
    const xs = poly.map(p => p[0]), ys = poly.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const inPoly = (x, y) => { let c = false; for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j]; if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) c = !c; } return c; };
    const out = [];
    for (let r = 0; r < P.length / 2; r++) {
      const x = P[2 * r], y = P[2 * r + 1];
      if (!(x >= x0 && x <= x1 && y >= y0 && y <= y1) || (shown && !shown[r])) continue;
      if (inPoly(x, y)) out.push(r);
    }
    return out;
  }
  let lasso = null;
  function selectionPointer() {
    const vp = $('#vp');
    let svg = null;
    const drawLasso = () => {
      if (!svg) { svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.id = 'lassosvg'; vp.appendChild(svg); }
      const pts = lasso.box ? (() => { const [a, b] = [lasso.pts[0], lasso.pts[lasso.pts.length - 1]]; return [a, [b[0], a[1]], b, [a[0], b[1]]]; })() : lasso.pts;
      svg.innerHTML = `<polygon points="${pts.map(p => p.join(',')).join(' ')}"/>`;
    };
    const local = e => { const b = vp.querySelector('canvas').getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
    let click = null;
    vp.addEventListener('pointerdown', e => {
      if (e.button !== 0 || page.armed || page.tool || !S.trace) return;
      if (e.ctrlKey || e.metaKey || e.altKey) {          // a box (Ctrl / Cmd) or a lasso (Alt): not a turn of the view
        e.stopPropagation(); e.preventDefault();
        lasso = {box: !e.altKey, add: e.shiftKey, pts: [local(e)], id: e.pointerId, x: e.clientX, y: e.clientY};
        try { vp.setPointerCapture(e.pointerId); } catch (x) { /* synthetic */ }
        return;
      }
      click = {x: e.clientX, y: e.clientY, t: performance.now(), mods: e.shiftKey};
    }, true);
    vp.addEventListener('pointermove', e => {
      if (!lasso || e.pointerId !== lasso.id) return;
      e.stopPropagation();
      const p = local(e), q = lasso.pts[lasso.pts.length - 1];
      if (lasso.box) lasso.pts[1] = p; else if (Math.hypot(p[0] - q[0], p[1] - q[1]) > 3) lasso.pts.push(p);
      drawLasso();
    }, true);
    vp.addEventListener('pointerup', e => {
      if (lasso && e.pointerId === lasso.id) {
        e.stopPropagation();
        const L = lasso; lasso = null; if (svg) { svg.remove(); svg = null; }
        if (Math.hypot(e.clientX - L.x, e.clientY - L.y) < 4) {           // Ctrl / Cmd-click: toggles the residue
          const r = S.model ? S.model.pickAt(e.clientX, e.clientY) : -1;
          if (r >= 0) status(setSel([r], L.add ? 'add' : 'toggle'));
          return;
        }
        let poly = L.pts;
        if (L.box) { const [a, b] = [L.pts[0], L.pts[L.pts.length - 1]]; poly = [a, [b[0], a[1]], b, [a[0], b[1]]]; }
        if (poly.length < 3) return;
        const list = residuesInside(poly);
        status(list.length ? setSel(list, L.add ? 'add' : 'replace') : 'nothing drawn inside');
        return;
      }
      // a click on empty space (no residue under it, no modifier): the selection cleared
      const c = click; click = null;
      if (!c || page.armed || page.tool || c.mods || Math.hypot(e.clientX - c.x, e.clientY - c.y) > 4 || performance.now() - c.t > 600) return;
      if (S.model && S.model.pickAt(e.clientX, e.clientY) < 0 && page.selRes.size) setSel([], 'replace');
    }, true);
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && lasso) { lasso = null; if (svg) { svg.remove(); svg = null; } } });
  }
  // extend / shrink / invert / by value: the selection changed by an operation (the Selection tab and select commands)
  const ONE = {ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C', GLN: 'Q', GLU: 'E', GLY: 'G', HIS: 'H', ILE: 'I', LEU: 'L', LYS: 'K', MET: 'M',
    PHE: 'F', PRO: 'P', SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V', MSE: 'M', SEC: 'U', PYL: 'O', A: 'A', C: 'C', G: 'G', U: 'U', T: 'T', I: 'I',
    DA: 'A', DC: 'C', DG: 'G', DT: 'T', DU: 'U', DI: 'I'};
  const FIELDS = {b: 'b', bfactor: 'b', q: 'q', qscore: 'q', cc: 'cc', hydrophobicity: 'hydro', hydro: 'hydro', charge: 'charge'};
  function selectOp(op, arg) {
    const T = S.trace; if (!T) throw new Error('nothing to select: open a model first');
    const R = T.residues, n = R.key.length, sel = [...page.selRes], same = (a, b) => R.obj[a] === R.obj[b] && R.chain0[a] === R.chain0[b];
    const visible = r => (page.spec.objects[R.obj[r]] || {}).visible !== false;
    if (op === 'invert') {
      // (on the atoms: a residue taken in part keeps its other atoms in the inverse)
      const M = modelOf();
      if (M && page.selAtoms) {
        const vis = new Uint8Array(M.nRes); for (let r = 0; r < n && r < M.nRes; r++) vis[r] = visible(r) ? 1 : 0;
        const A = SEL.fromResidues(M, vis).andNot(page.selAtoms);
        narrowStack.length = 0; commitSel(A); return describe(A);
      }
      const out = []; for (let r = 0; r < n; r++) if (!page.selRes.has(r) && visible(r)) out.push(r); return setSel(out);
    }
    if (!sel.length && op !== 'value') throw new Error('nothing is selected');
    if (op === 'grow' || op === 'more') {
      const k = Math.max(1, Math.round(+arg || 1)), out = new Set(page.selRes);
      for (let s = 0; s < k; s++) for (const r of [...out]) for (const q of [r - 1, r + 1]) if (q >= 0 && q < n && same(q, r)) out.add(q);
      return setSel(out);
    }
    if (op === 'shrink' || op === 'less') {
      const k = Math.max(1, Math.round(+arg || 1)); let out = new Set(page.selRes);
      for (let s = 0; s < k; s++) out = new Set([...out].filter(r => [r - 1, r + 1].every(q => q < 0 || q >= n || !same(q, r) || out.has(q))));
      return setSel(out);
    }
    if (op === 'chains' || op === 'chain') {           // (one pass over the trace: the chains the selection touches)
      const R = S.trace.residues, want = new Set([...sel].map(r => R.obj[r] + '|' + R.chain0[r])), out = new Set();
      for (let i = 0; i < R.key.length; i++) if (want.has(R.obj[i] + '|' + R.chain0[i])) out.add(i);
      return setSel(out);
    }
    if (op === 'entity') {
      if (!R.entity) throw new Error('this model names no entities');
      const want = new Set(sel.map(r => R.obj[r] + '|' + R.entity[r])), out = [];
      for (let r = 0; r < n; r++) if (want.has(R.obj[r] + '|' + R.entity[r])) out.push(r);
      return setSel(out);
    }
    if (op === 'within') { const d = +arg || 5; return selectText(nearText(selText(), d)); }
    if (op === 'value') {
      const f = FIELDS[String(arg.field).toLowerCase()], v = R[f];
      if (!f) throw new Error(`select by: b, q, cc, hydrophobicity or charge, not '${arg.field}'`);
      if (!v || !v.some(x => x != null)) throw new Error(`this model has no ${arg.field} values`);
      const cmp = {'>': (a, b) => a > b, '<': (a, b) => a < b, '>=': (a, b) => a >= b, '<=': (a, b) => a <= b, '=': (a, b) => a === b}[arg.op];
      if (!cmp) throw new Error(`select by: > < >= <= or =, not '${arg.op}'`);
      const out = []; for (let r = 0; r < n; r++) if (v[r] != null && visible(r) && cmp(v[r], arg.value)) out.push(r);
      return setSel(out, arg.mode || 'replace');
    }
    throw new Error(`select ${op}: not an operation`);
  }
  // named selections (spec selections): saved from the current one, chosen again by name
  // the selection combined with a selection's text (select add / subtract / intersect)
  function combine(op, text) {
    if (!S.trace) throw new Error('nothing to select: open a model first');
    const why = S.selectError(text || 'all'); if (why) throw new Error(why);
    const M = modelOf(), B = S.selectAtoms(text || 'all'), A = page.selAtoms ? page.selAtoms.copy() : SEL.AtomSet.none(M.nAtoms);
    narrowStack.length = 0;
    commitSel(op === 'intersect' ? A.and(B) : op === 'add' ? A.or(B) : A.andNot(B));
    return describe(page.selAtoms || SEL.AtomSet.none(M.nAtoms));
  }
  function saveSelection(name) {
    name = String(name || '').trim();
    const t = page.spec.selection || selText(); checkNamed(name, t);
    change(sp => { sp.selections = Object.assign({}, sp.selections, {[name]: t}); }, 'selection ' + name);
    return `selection ${name} saved (${page.selRes.size} residues)`;
  }
  const savedSelection = name => (page.spec.selections || {})[String(name || '').trim()] || null;
  // a named selection's name and text: the scene's rule (viewspec selections, SELECT_LONG), for the panel and the commands
  const SELECT_NAME = /^[\w][\w .-]{0,39}$/, SELECT_LONG = new RegExp("^(?![\\s\\S]*<[A-Za-z/!?])[\\w\\s,:#/'*.+~@()&|<>=!$\"?-]{1,4000}$");
  function checkNamed(name, text) {
    if (!SELECT_NAME.test(name)) throw new Error('a selection\'s name: letters, digits, space, ".", "-", "_" (40 characters)');
    if (!text) throw new Error('nothing is selected');
    if (text.length > 4000) throw new Error('this selection is too long to save by name (over 4000 characters as text)');
    if (!SELECT_LONG.test(text)) throw new Error(`'${text.slice(0, 60)}' is not a selection to save by name`);
    // (a saved selection that names itself, directly or through others: refused - it would select nothing)
    const refs = t => { const out = []; const walk = n => { if (!n || typeof n !== 'object') return; if (n.k === 'named') out.push(n.name);
      if (Array.isArray(n.a)) n.a.forEach(walk); else walk(n.a); walk(n.of); };
      try { walk(SEL.parse(t)); } catch (e) { /* (a text that does not read names nothing) */ } return out; };
    const seen = new Set(), todo = refs(text), saved = page.spec.selections || {};
    while (todo.length) {
      const k = todo.pop(); if (k === name) throw new Error(`${name}: a saved selection cannot name itself ($${name})`);
      if (seen.has(k)) continue; seen.add(k); if (saved[k]) todo.push(...refs(saved[k]));
    }
  }
  function renderSaved() {
    const box = $('#selsaved'); if (!box) return;
    const L = Object.entries(page.spec.selections || {});
    box.innerHTML = L.map(([k, t]) => `<div class="chip"><span title="${esc(t)}">${esc(k)}</span><button data-sn="${esc(k)}" title="select it">Select</button><button class="quiet" data-sx="${esc(k)}" aria-label="remove">×</button></div>`).join('')
      || '<span class="muted">None saved.</span>';
    box.querySelectorAll('[data-sn]').forEach(b => b.onclick = () => { try { status(selectText(page.spec.selections[b.dataset.sn])); } catch (e) { status(e.message, true); } });
    box.querySelectorAll('[data-sx]').forEach(b => b.onclick = () => page.command(`name delete ${qw(b.dataset.sx)}`).catch(() => {}));
  }
  // the sequence strip: one row per polymer chain, a letter per residue (helix and strand marked), click or drag along a
  // row to select (Shift adds, Ctrl / Cmd toggles), a chain's name selects the chain
  let seqSpans = null, seqFor = null, hoverSet = null;
  // the alignment viewer (spec sequence_view: web/studioseq.js) in place of the strip's rows while an alignment is shown
  const SQ = window.CelerisStudioSeq;
  const SQV = SQ && $('#seqaln') ? SQ.viewer($('#seqaln'), {api, spec: () => page.spec, trace: () => S.trace, selected: () => page.selRes,
    setSel: (list, mode) => status(setSel(list, mode)), selMode: e => selMode(e), status: (t, bad) => status(t, bad), run: line => page.command(line).catch(() => {}),
    hover: list => { hoverSet = list && list.length ? list : null; if (S.model) S.model.selection(hoverSet ? [...new Set([...page.selRes, ...hoverSet])] : [...page.selRes]); }}) : null;
  function renderSequence() {
    const box = $('#seqrows'); if (!box || $('#seqstrip').hidden) return;
    const aligned = !!(SQV && page.spec.sequence_view);
    $('#seqstrip').classList.toggle('aligned', aligned); box.hidden = aligned; $('#seqaln').hidden = !aligned;
    if (aligned) { SQV.render(); seqFor = null; seqSpans = null; return; }
    if (SQV) SQV.dispose();
    const T = S.trace; if (!T) { box.innerHTML = '<span class="muted">No model.</span>'; seqSpans = null; seqFor = null; return; }
    if (seqFor === T) { markSequence(); return; }
    const R = T.residues, K = S.kinds(), ss = S.secondary(), rows = new Map();
    for (let r = 0; r < R.key.length; r++) {
      if (!K || (K.k[r] !== window.CelerisModelGeom.PROTEIN && K.k[r] !== window.CelerisModelGeom.NUCLEIC)) continue;
      const c = R.obj[r] + '/' + R.chain0[r]; if (!rows.has(c)) rows.set(c, []); rows.get(c).push(r);
    }
    const multi = page.spec.objects.filter(o => o.type === 'model').length > 1;
    box.innerHTML = [...rows].map(([c, list]) => {
      const [o, ch] = c.split('/');
      return `<div class="seqrow"><span class="seqlab" data-ch="${list[0]}" title="select chain ${esc(ch)}">${multi ? '#' + (+o + 1) + '/' : ''}${esc(ch)}</span><span class="seqres">${list.map((r, i) => {
        const nm = String(R.name[r] || '').toUpperCase(), one = ONE[nm] || 'X', s2 = ss ? ss[r] : 0;
        return `${i % 10 === 0 ? `<b>${esc(String(R.num[r]))}</b>` : ''}<i data-r="${r}" class="${s2 === 1 ? 'h' : s2 === 2 ? 's' : ''}" title="${esc(ch + ':' + R.num[r] + ' ' + nm)}">${one}</i>`;
      }).join('')}</span></div>`;
    }).join('') || '<span class="muted">No protein or nucleic acid chains.</span>';
    seqSpans = new Map([...box.querySelectorAll('i[data-r]')].map(x => [+x.dataset.r, x]));
    seqFor = T;
    markSequence();
  }
  function markSequence() { if (seqSpans) for (const [r, x] of seqSpans) x.classList.toggle('on', page.selRes.has(r)); if (SQV && page.spec.sequence_view && !$('#seqstrip').hidden) SQV.mark(); }
  function sequencePointer() {
    const box = $('#seqrows');
    let drag = null;
    const rOf = el => (el && el.dataset && el.dataset.r != null ? +el.dataset.r : null);
    const range = (a, b) => { const R = S.trace.residues, out = []; for (let r = Math.min(a, b); r <= Math.max(a, b); r++) if (R.obj[r] === R.obj[a] && R.chain0[r] === R.chain0[a]) out.push(r); return out; };
    box.addEventListener('pointerdown', e => {
      const lab = e.target.closest('.seqlab');
      if (lab) { status(setSel(chainOf(+lab.dataset.ch), selMode(e))); return; }
      const r = rOf(e.target.closest('i[data-r]')); if (r == null) return;
      e.preventDefault(); drag = {a: r, b: r, mode: selMode(e)};
      try { box.setPointerCapture(e.pointerId); } catch (x) { /* synthetic */ }
      if (seqSpans) for (const [q, x] of seqSpans) x.classList.toggle('pre', q === r);
    });
    box.addEventListener('pointermove', e => {
      if (!drag) return;
      const el = document.elementFromPoint(e.clientX, e.clientY), r = rOf(el && el.closest ? el.closest('i[data-r]') : null);
      if (r == null || r === drag.b) return;
      drag.b = r; const on = new Set(range(drag.a, r));
      if (seqSpans) for (const [q, x] of seqSpans) x.classList.toggle('pre', on.has(q));
    });
    const end = () => {
      if (!drag) return;
      const d = drag; drag = null;
      if (seqSpans) for (const x of seqSpans.values()) x.classList.remove('pre');
      status(setSel(range(d.a, d.b), d.mode));
    };
    box.addEventListener('pointerup', end); box.addEventListener('pointercancel', end);
    $('#vseq').onclick = () => page.command(`sequence ${$('#seqstrip').hidden ? 'on' : 'off'}`).catch(() => {});
    try { if (localStorage.getItem('celeris-studio-seq') === '1') { $('#seqstrip').hidden = false; $('#vseq').setAttribute('aria-pressed', 'true'); } } catch (x) { /* none */ }
  }
  // roving detail (spec roving): the panel's rows from the scene, and back
  function renderRoving() {
    const rv = page.spec.roving, on = !!rv, model = page.spec.objects.some(o => o.type === 'model');
    if (!$('#rovon')) return;
    ['#rovon', '#rovr', '#rovst', '#rovmap'].forEach(id => { $(id).disabled = !model && !on; });   // (a model to rove over)
    $('#rovon').checked = on; $('#rovmap').checked = !!(rv && rv.map);
    if (rv) { $('#rovr').value = rv.radius; $('#rovst').value = rv.style; }
  }
  function rovingFromPanel() {
    const on = $('#rovon').checked, r = Math.max(3, Math.min(20, parseFloat($('#rovr').value) || 8));
    page.command(on ? `roving on radius ${r} style ${$('#rovst').value} map ${$('#rovmap').checked}` : 'roving off').catch(() => {});
  }
  // the Selection tab's extend / by value / saved rows
  function selectionPanel() {
    // (the radius or style changed, or the map box ticked, with roving off: roving on with them; the map box cleared
    // with roving off: nothing to change)
    ['#rovon', '#rovr', '#rovst', '#rovmap'].forEach(id => { $(id).onchange = () => {
      if (id === '#rovmap' && !$('#rovmap').checked && !$('#rovon').checked) return;
      if (id !== '#rovon' && !$('#rovon').checked) $('#rovon').checked = true;
      rovingFromPanel();
    }; });
    document.querySelectorAll('#selext [data-op]').forEach(b => b.onclick = () => { try { status(selectOp(b.dataset.op, b.dataset.arg)); } catch (e) { status(e.message, true); } });
    document.querySelectorAll('#selss [data-ss]').forEach(b => b.onclick = () => { try { status(ssSelection(b.dataset.ss)); } catch (e) { status(e.message, true); } });
    $('#selbygo').onclick = () => { try { status(selectOp('value', {field: $('#selbyf').value, op: $('#selbyop').value, value: parseFloat($('#selbyv').value)})); } catch (e) { status(e.message, true); } };
    $('#selsave').onclick = () => { const n = $('#selname').value.trim(); if (!n) { status('give the selection a name', true); return; } page.command(`select save ${qw(n)}`).then(() => { $('#selname').value = ''; }).catch(() => {}); };
  }

  const REP_NAMES = {cartoon: 'cartoon', sticks: 'sticks', ball: 'ball and stick', spheres: 'spheres', hidden: 'hidden', keep: 'colour', surface: 'surface', snfg: 'SNFG symbols', snfg_sticks: 'SNFG symbols + sticks'};
  // what a layer does: its style and its displays (viewspec version 10: cartoon / atoms / surface on or off apart)
  const layerWhat = e => [e.style ? REP_NAMES[e.style] || e.style : '', ...['cartoon', 'atoms', 'surface'].filter(k => e[k] != null).map(k => `${k} ${e[k] ? 'on' : 'off'}`)].filter(Boolean).join(', ');
  // quick selections, near, the one-click looks, colour copy / paste
  document.querySelectorAll('#selquick [data-q]').forEach(b => b.onclick = () => { try { status(selectText(b.dataset.q)); } catch (e) { status(e.message, true); } });
  // the ligand site (studioligsite.js): the shown ligands listed; the buttons run ligand site ... / ligand site off
  let lsTrace = null, lsVis = "";
  function renderLigSite() {
    const box = $('#lslig'); if (!box || !window.CelerisStudioLigSite) return;
    // (the shown models' ligands: a model hidden or shown changes the list)
    const T = S.trace, vis = page.spec.objects.map(o => o.visible !== false).join(); if (T === lsTrace && vis === lsVis && box.options.length) return;
    lsTrace = T; lsVis = vis;
    let ls = []; try { ls = page.ctx.ligands(); } catch (e) { ls = []; }
    const was = box.value;
    box.innerHTML = ls.length ? ls.map(x => `<option value="${esc(x.spec)}">${esc(x.name)} ${esc(x.text)} · ${x.atoms} atoms</option>`).join('') : '<option value="">no ligand</option>';
    if (ls.some(x => x.spec === was)) box.value = was;
    else if (ls.length) box.value = ls.slice().sort((a, b) => b.atoms - a.atoms || a.order - b.order)[0].spec;
    $('#lsgo').disabled = !ls.length;
    ligOfSelection();
  }
  // a ligand clicked (selected) is the one the ligand site's list shows: Show the ligand site draws that one, not the
  // largest (the list's own choice when nothing in it is selected)
  function ligOfSelection() {
    const box = $('#lslig'), T = S.trace; if (!box || !T || !page.selRes.size || !box.options.length) return;
    const R = T.residues, want = new Set([...page.selRes].map(r => `${R.obj[r]}|${R.chain0[r]}|${R.num[r]}`));
    let ls = []; try { ls = page.ctx.ligands(); } catch (e) { return; }
    const hit = ls.find(x => want.has(`${x.object}|${x.chain}|${x.num}`));
    if (hit && [...box.options].some(o => o.value === hit.spec)) box.value = hit.spec;
  }
  $('#lsgo').onclick = () => {
    const v = $('#lslig').value, d = +$('#lsd').value || 5, sf = $('#lssurf').value;
    if (!v) { status('There is no ligand in the shown models.', true); return; }
    page.command(`ligand site ${v} within ${d}${sf !== 'off' ? ' surface ' + sf : ''}`).catch(() => {});
  };
  $('#lsoff').onclick = () => page.command('ligand site off').catch(() => {});
  const nearText = (t, d) => `within ${d} of (${t})`;      // (the residues near any atom of the selection)
  $('#selnear').onclick = () => { try { const t = needSel(), d = +$('#selnearr').value || 5; status(selectText(nearText(t, d))); } catch (e) { status(e.message, true); } };
  const EXAMPLES = {
    snfg: () => [{select: 'glycans', style: 'snfg', name: 'glycans as symbols'}],
    gsurf: () => [{select: 'glycans', style: 'surface', color: '#8fb3d9', name: 'glycan surface'}],
    gsym: () => [{select: 'glycans', style: 'surface', transparency: 0.55, color: '#c8d6e6', name: 'glycan surface'}, {select: 'glycans', style: 'snfg', name: 'glycans as symbols'}],
    pepred: () => [{select: 'peptides', style: 'keep', color: '#e0302a', name: 'peptides red'}],
    ligsticks: () => [{select: 'ligands', style: 'sticks', name: 'ligands as sticks'}],
  };
  document.querySelectorAll('#selex [data-ex]').forEach(b => b.onclick = () => {
    const k = b.dataset.ex;
    if (k === 'ifsticks') { if (!page.spec.interface) { status('Choose an interface first (Interfaces tab).', true); return; } page.command('interface residues true').catch(() => {}); return; }
    const S0 = S.trace, need = {snfg: 'glycans', gsurf: 'glycans', gsym: 'glycans', pepred: 'peptides', ligsticks: 'ligands'}[k];
    if (S0 && !S.select(need).some(x => x)) { status(`This scene has no ${need}.`, true); return; }
    // (each layer by its command: layer add ... name "..." replaces the layer of that name)
    (async () => { for (const e of EXAMPLES[k]()) await page.command(`layer add ${e.select} style ${e.style}${e.color ? ' color ' + e.color : ''}${e.transparency ? ' transparency ' + e.transparency : ''} name ${qw(e.name)}`); })().catch(() => {});
  });
  $('#colcopy').onclick = async () => {
    // (version 2: the colour model's theme - web/studiocolour.js themeOf: palette and order, elements, waters, ions, each
    // model's scheme, the colour layers; version 1, copied before: its own fields, still pasted)
    if (SCol) { try { await navigator.clipboard.writeText(JSON.stringify({celeris_colours: 2, theme: SCol.themeOf(page.spec)})); status('Colours copied: paste them into another scene.'); } catch (e) { status('The clipboard is not available here.', true); } return; }
    const c = {celeris_colours: 1, chain_colors: page.spec.chain_colors || null, layers: (page.spec.reps || []).filter(e => e.style === 'keep' && e.color),
      objects: page.spec.objects.map(o => o.type === 'model' ? {type: 'model', color_by: o.color_by, color: o.color || null, color_range: o.color_range || null} : {type: 'map', color: o.color || null, color_by: o.color_by || null})};
    try { await navigator.clipboard.writeText(JSON.stringify(c)); status('Colours copied: paste them into another scene.'); } catch (e) { status('The clipboard is not available here.', true); }
  };
  $('#colpaste').onclick = async () => {
    let c;
    try { c = JSON.parse(await navigator.clipboard.readText()); } catch (e) { status('The clipboard holds no colours (copy them from a scene first).', true); return; }
    if (c && c.celeris_colours === 2 && SCol && c.theme) { change(sp => { SCol.applyTheme(sp, c.theme); return 'colours pasted'; }, 'colours').then(m => status(m)); return; }
    if (!c || c.celeris_colours !== 1) { status('The clipboard holds no colours (copy them from a scene first).', true); return; }
    change(sp => {
      if (c.chain_colors) sp.chain_colors = c.chain_colors; else delete sp.chain_colors;
      sp.reps = (sp.reps || []).filter(e => !(e.style === 'keep' && e.color)).concat(c.layers || []);
      (c.objects || []).forEach((x, i) => { const o = sp.objects[i]; if (!o || o.type !== x.type) return;
        if (x.type === 'model') { o.color_by = x.color_by || 'chain'; if (x.color) o.color = x.color; if (x.color_range) o.color_range = x.color_range; else delete o.color_range; }
        else if (x.color) o.color = x.color; });
      return 'colours pasted';
    }, 'colours').then(m => status(m));
  };
  // the layers (spec reps): named, in order (a later one wins where they overlap), each moved, renamed, its surface's
  // transparency set or removed
  function renderReps() {
    const L = page.spec.reps || [], box = $('#reps');
    box.innerHTML = L.map((e, i) => `<div class="stlayer" data-i="${i}">
        <button class="quiet" data-up="${i}" title="earlier (under the others)" aria-label="move up" ${i ? '' : 'disabled'}>▲</button><button class="quiet" data-dn="${i}" title="later (over the others)" aria-label="move down" ${i < L.length - 1 ? '' : 'disabled'}>▼</button>
        <input data-nm="${i}" value="${esc(e.name || '')}" placeholder="${esc(e.select)}" aria-label="layer name" title="the layer's name">
        <span class="sw" style="background:${esc(e.color || 'transparent')}" title="${esc(e.color || 'its own colours')}"></span><button class="quiet" data-d="${i}" aria-label="remove" title="remove the layer">×</button>
        <span class="sub">${esc(e.select)} · ${esc(layerWhat(e))}${e.style === 'surface' ? ` · <label>transparency <input type="range" data-tr="${i}" min="0" max="0.9" step="0.05" value="${e.transparency ?? 0}" style="width:80px;vertical-align:middle"></label>` : ''}</span></div>`).join('')
      || '<span class="muted">None yet: draw or colour a selection.</span>';
    // (each runs its command: layer N up | down | delete | name | transparency - the log shows it)
    const run = line => page.command(line).catch(() => {});
    box.querySelectorAll('[data-up]').forEach(b => b.onclick = () => run(`layer ${+b.dataset.up + 1} up`));
    box.querySelectorAll('[data-dn]').forEach(b => b.onclick = () => run(`layer ${+b.dataset.dn + 1} down`));
    box.querySelectorAll('[data-d]').forEach(b => b.onclick = () => run(`layer ${+b.dataset.d + 1} delete`));
    box.querySelectorAll('[data-nm]').forEach(x => x.onchange = () => run(`layer ${+x.dataset.nm + 1} name ${qw(x.value.trim().slice(0, 60))}`));
    box.querySelectorAll('[data-tr]').forEach(x => x.onchange = () => run(`layer ${+x.dataset.tr + 1} transparency ${+x.value}`));
  }

  Object.assign(page, {selShown: '', selText, showSelection, restoreSelection, broadenSel, narrowSel, selectText, cmdSpec, selWord, focusSel, chipList, selMode, setSel,
    onDouble, selectionPointer, selectOp, combine, saveSelection, savedSelection, checkNamed, renderSaved, SQV,
    renderSequence, sequencePointer, renderRoving, selectionPanel, renderLigSite, renderReps});
};
