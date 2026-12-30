// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Align and compare models in the Studio (studio_align.py on the server; docs/studio.md "Align and compare"): the
// Compare tab and the align / matchmaker command. An alignment moves the mobile model in the scene (its object's
// transform: undoable, saved with the scene) and keeps the recipe in spec.comparisons, so the metrics (with what each
// is normalised by), the chain mapping, rigid domains, DockQ and CDR RMSD come back with every resolve (cached on the
// server) and the per-residue deviation and lDDT become attributes to colour by (web/studioattr.js).
//   CelerisStudioAlign.mount(page) - page: {api, change, spec(), resolved(), nameOf(k), toast, status, esc, $, loadAttr}
//   .render(); .run({ref, mob, ref_chains, mob_chains, mode, receptor, ligand, antibody, antigen, move, colour}) ->
//   Promise of a message; .register(CelerisStudioCmd, CelerisStudioSuggest)
(function (root) {
  'use strict';
  const MODES = [['auto', 'Automatic (the better of sequence and structure)'], ['sequence', 'Sequence-guided'],
    ['structure', 'Sequence-free (structure only)'], ['flexible', 'Flexible (rigid domains about hinges)']];
  const LISTS = ['ref_chains', 'mob_chains', 'receptor', 'ligand', 'antibody', 'antigen'];
  // picked: the two models chosen in the tab by hand, by identity (object numbers change when a model is closed), or
  // null; shown: the object numbers the lists show; running: an alignment of the tab is on the server
  let P = null, engine = null, last = null, picked = null, shown = {}, running = false;
  const idOf = x => x ? JSON.stringify([x.type, x.source]) : '';
  const list = v => String(v || '').split(/[,\s]+/).map(s => s.trim()).filter(Boolean);
  const fmt = (v, d = 3) => v == null ? '–' : typeof v === 'number' ? (Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(2) : +v.toFixed(d) + '') : String(v);

  // ------------------------------------------------------------------ run one alignment
  async function run(o) {
    if (!P) throw new Error('align: the page is not ready');
    const sp = P.spec(), objs = sp.objects, ref = o.ref, mob = o.mob;
    for (const [k, w] of [[ref, 'reference'], [mob, 'mobile']])
      if (!objs[k] || objs[k].type !== 'model') throw new Error(`align: the ${w} #${k + 1} is not a model of the scene`);
    if (ref === mob) throw new Error('align: a model to another one, not to itself');
    const opts = {mode: o.mode || 'auto'};
    for (const f of LISTS) if (o[f] && o[f].length) opts[f] = o[f];
    const r = await P.api('/api/project/studio/align', {spec: sp, ref, mob, opts});
    last = r;
    const m = Object.fromEntries((r.metrics || []).map(x => [x.name, x]));
    const msg = `#${mob + 1} on #${ref + 1}: RMSD ${fmt(m.RMSD && m.RMSD.value)} Å` + (m['TM-score'] ? `, TM-score ${fmt(m['TM-score'].value, 3)}` : '')
      + (r.interface ? `, DockQ ${fmt(r.interface.dockq, 3)} (${r.interface.capri})` : '') + ` (${r.engine.name}${r.engine.full ? '' : ': RMSD only'})`;
    // (the scene may have changed while the server worked: the result goes to the same model, wherever it now is)
    const idOf = x => x ? JSON.stringify([x.type, x.source]) : '', want = [idOf(objs[ref]), idOf(objs[mob])];
    const now = s => { const at = (id, k) => idOf(s.objects[k]) === id ? k : s.objects.findIndex(x => idOf(x) === id); return [at(want[0], ref), at(want[1], mob)]; };
    return P.change(s => {
      const [r0, m0] = now(s);
      if (r0 < 0 || m0 < 0) throw new Error('align: a model of this alignment was closed while it ran: nothing moved');
      if (r0 !== ref || m0 !== mob) { r.comparison = Object.assign({}, r.comparison, {ref: r0, mob: m0}); }
      const x = s.objects[m0];
      if (o.move !== false) x.transform = r.scene_transform;
      s.comparisons = (s.comparisons || []).filter(c => !(c.ref === r0 && c.mob === m0)).concat([r.comparison]);
      if (o.colour) { x.color_by = 'attribute'; x.attribute = 'deviation'; delete x.palette; delete x.color_range; }
      return msg;
    }, 'align');
  }
  function reset(mob) {
    return P.change(s => {
      if (!s.objects[mob] || s.objects[mob].type !== 'model') throw new Error(`#${mob + 1} is not a model`);
      delete s.objects[mob].transform;
      s.comparisons = (s.comparisons || []).filter(c => c.mob !== mob);
      if (s.objects[mob].color_by === 'attribute' && ['deviation', 'lddt', 'domain'].includes(s.objects[mob].attribute)) { s.objects[mob].color_by = 'chain'; delete s.objects[mob].attribute; }
      return `#${mob + 1} back where its file puts it`;
    }, 'align');
  }

  // ------------------------------------------------------------------ the Compare tab
  function models() { const sp = P.spec(); return sp.objects.map((o, k) => (o.type === 'model' ? k : -1)).filter(k => k >= 0); }
  function mount(page) {
    P = page;
    const $ = P.$;
    if (!$('#alrun')) return;
    $('#alrun').onclick = async () => {
      running = true; render(); $('#alnote').textContent = 'Aligning…';
      let err = '';
      try {
        const msg = await run({ref: +$('#alref').value, mob: +$('#almob').value, ref_chains: list($('#alrch').value), mob_chains: list($('#almch').value),
          mode: $('#almode').value, receptor: list($('#alrec').value), ligand: list($('#allig').value), antibody: list($('#alab').value), antigen: list($('#alag').value),
          move: $('#almove').checked, colour: $('#alcol').checked});
        P.status(msg);
      } catch (e) { err = e.message; P.toast(e.message); }
      running = false; render(); $('#alnote').textContent = err;
    };
    // a model picked in one list that the other list shows: the other takes this list's previous model (swapped)
    const pick = (me, other) => () => {
      if ($('#' + me).value === $('#' + other).value && shown[me] != null) $('#' + other).value = String(shown[me]);
      const objs = P.spec().objects; picked = {ref: idOf(objs[+$('#alref').value]), mob: idOf(objs[+$('#almob').value])}; render(); };
    $('#alref').onchange = pick('alref', 'almob'); $('#almob').onchange = pick('almob', 'alref');
    $('#alreset').onclick = () => reset(+$('#almob').value).then(render).catch(e => P.toast(e.message));
    $('#alattrfile').onclick = () => $('#alattrin').click();
    $('#alattrin').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) P.loadAttr(f, null); };
    P.api('/api/project/studio/align/engine').then(e => { engine = e; render(); }).catch(() => {});
  }
  function render() {
    if (!P) return;
    const $ = P.$, esc = P.esc, box = $('#alref'); if (!box) return;
    const ms = models(), opt = (k, cur) => `<option value="${k}" ${k === cur ? 'selected' : ''}>#${k + 1} ${esc(P.nameOf(k))}</option>`;
    const rs = P.resolved(), comps = (rs && rs.comparisons) || [], lastc = comps[comps.length - 1];
    // two different models: those picked here (while both are open), else the last alignment's, else the first two;
    // never one onto itself
    const objs = P.spec().objects, at = id => ms.find(k => idOf(objs[k]) === id);
    let cr, cm;
    if (picked) { cr = at(picked.ref); cm = at(picked.mob); if (cr == null || cm == null) picked = null; }
    if (!picked && lastc && ms.includes(lastc.ref) && ms.includes(lastc.mob)) { cr = lastc.ref; cm = lastc.mob; }
    if (!ms.includes(cr)) cr = ms.find(k => k !== cm) ?? ms[0];
    if (!ms.includes(cm) || cm === cr) cm = ms.find(k => k !== cr) ?? cr;
    shown = {alref: cr, almob: cm};
    box.innerHTML = ms.map(k => opt(k, cr)).join('') || '<option value="">no model</option>';
    $('#almob').innerHTML = ms.map(k => opt(k, cm)).join('') || '<option value="">no model</option>';
    $('#alrun').disabled = running || ms.length < 2;
    $('#alengine').textContent = engine ? (engine.full ? `pdb_align ${engine.version}: RMSD, TM-score, GDT_TS, lDDT-Cα, coverage; DockQ for complexes${engine.cdr ? '; CDR RMSD' : ''}.${engine.note ? ' ' + engine.note + '.' : ''}` : engine.note + '.') : '';
    const ref = +$('#alref').value, mob = +$('#almob').value;
    const c = comps.find(x => x.ref === ref && x.mob === mob) || comps[comps.length - 1];
    $('#alout').innerHTML = c ? result(c, esc) : `<div class="note">${ms.length < 2 ? 'Open two models to align one on the other.' : 'No alignment yet.'}</div>`;
    if (!running) $('#alnote').textContent = '';
    const A = rs && rs.attributes;
    $('#alattrs').innerHTML = A ? ms.map(k => `<div class="row"><b>#${k + 1}</b><span class="muted" style="white-space:normal">${(A.of[k] || []).map(n => {
      const d = A.defs[n]; return `<a href="#" data-k="${k}" data-n="${esc(n)}" title="colour #${k + 1} by ${esc(d.title)}">${esc(n)}</a>`; }).join(', ') || 'none'}</span></div>`).join('') : '';
    $('#alattrs').querySelectorAll('a[data-n]').forEach(a => a.onclick = e => {
      e.preventDefault(); const k = +a.dataset.k, n = a.dataset.n;
      P.change(s => { const x = s.objects[k]; x.color_by = 'attribute'; x.attribute = n; delete x.palette; delete x.color_range; return `#${k + 1} coloured by ${n}`; }, 'colour');
    });
  }
  function result(c, esc) {
    if (c.error) return `<div class="note err">#${c.mob + 1} on #${c.ref + 1}: ${esc(c.error)}</div>`;
    const r = c.result, rows = (r.metrics || []).map(m => `<span>${esc(m.name)}</span><span><b>${fmt(m.value, m.name === 'GDT_TS' || m.name === 'Coverage' ? 1 : 3)}</b>${m.unit ? ' ' + esc(m.unit) : ''}<br><small class="muted">${esc(m.normalised_by)}</small></span>`).join('');
    const map = (r.chain_mapping || []).map(p => `<tr><td>${esc(p.ref)}</td><td>${esc(p.mob)}</td><td>${p.identity == null ? '–' : fmt(p.identity, 1) + ' %'}</td><td>${p.n ?? '–'}</td><td>${fmt(p.rmsd)}</td><td>${fmt(p.tm, 3)}</td></tr>`).join('');
    const dom = (r.domains || []).map(d => `<tr><td>${d.id}</td><td>${esc(d.chain)} ${d.start}–${d.end}</td><td>${d.n}</td><td>${fmt(d.rmsd)}</td></tr>`).join('');
    const f = r.interface, cd = r.cdr;
    const moved = c.moved ? '' : `<div class="note">#${c.mob + 1} is not where this alignment puts it (moved since, or not moved): <a href="#" id="almoveit">move it</a>.</div>`;
    setTimeout(() => { const a = document.getElementById('almoveit'); if (a) a.onclick = e => { e.preventDefault(); P.change(s => { s.objects[c.mob].transform = c.scene_transform; return `#${c.mob + 1} moved onto #${c.ref + 1}`; }, 'align'); }; });
    return `<h2>#${c.mob + 1} ${esc(P.nameOf(c.mob))} on #${c.ref + 1} ${esc(P.nameOf(c.ref))}</h2>
      ${r.verdict ? `<div class="note">${esc(r.verdict)}</div>` : ''}${moved}
      <div class="note">${esc(r.method)}${r.strategy && r.strategy !== 'single' ? ' · ' + esc(r.strategy) + ' fit' : ''} · ${esc(c.mode)} · ${esc(r.engine ? r.engine.name : '')}</div>
      <div class="kv almetrics">${rows}</div>
      <h2>Chain mapping</h2><div class="tbl"><table><thead><tr><th>Ref</th><th>Mobile</th><th title="sequence identity">Id.</th><th title="matched residues">n</th><th title="Å">RMSD</th><th title="TM-score of the chain, by its length">TM</th></tr></thead><tbody>${map || '<tr><td colspan="6" class="muted">–</td></tr>'}</tbody></table></div>
      ${dom ? `<h2>Rigid domains</h2><div class="tbl"><table><thead><tr><th>Domain</th><th>Residues (ref)</th><th>n</th><th>RMSD Å</th></tr></thead><tbody>${dom}</tbody></table></div><div class="note">Colour by the attribute domain to see them.</div>` : ''}
      ${f ? `<h2>Interface ${esc(f.receptor.join(','))} – ${esc(f.ligand.join(','))}</h2><div class="kv"><span>DockQ</span><b>${fmt(f.dockq, 3)} (${esc(f.capri)})</b><span>fnat</span><b>${fmt(f.fnat, 3)}</b>
        <span>fnonnat</span><b>${fmt(f.fnonnat, 3)}</b><span>iRMSD</span><b>${fmt(f.irmsd)} Å</b><span>LRMSD</span><b>${fmt(f.lrmsd)} Å</b><span>Native contacts</span><b>${f.n_native_contacts ?? '–'}</b>
        ${f.epitope ? `<span>Epitope F1</span><b>${fmt(f.epitope.f1, 3)} (P ${fmt(f.epitope.precision, 2)}, R ${fmt(f.epitope.recall, 2)})</b><span>Paratope F1</span><b>${fmt(f.paratope.f1, 3)}</b>` : ''}</div>
        <div class="note">${esc(f.definitions)}${f.auto ? ' (the reference\'s two chains, taken as the two sides)' : ''}</div>` : ''}
      ${cd ? `<h2>Antibody CDRs</h2><div class="kv"><span>Framework</span><b>${fmt(cd.framework_rmsd)} Å</b>${Object.keys(cd.cdr_rmsd).sort().map(k => `<span>${esc(k)}</span><b>${fmt(cd.cdr_rmsd[k])} Å (${cd.n[k]} res)</b>`).join('')}</div><div class="note">${esc(cd.definitions)}</div>` : ''}
      ${(r.notes || []).concat(r.warnings || []).map(n => `<div class="note">${esc(n)}</div>`).join('')}`;
  }

  // ------------------------------------------------------------------ the command
  // the command line's suggestions (web/studiosuggest.js extend; each runs in tests/test_studio_align.py)
  const RECIPES = [
    {line: 'align #2 to #1', when: ['models'], words: 'align superpose superimpose overlay compare matchmaker fit rmsd tm score two models'},
    {line: 'align #2 to #1 color true', when: ['models'], words: 'align compare deviation difference per residue colour color rmsd'},
    {line: 'align #2 to #1 mode flexible', when: ['models'], words: 'align flexible hinge domains domain motion conformational change'}];
  function register(C, SUG) {
    if (!C || !C.extend || Object.hasOwn(C.COMMANDS, 'align')) return;
    C.extend('align', {
      aliases: ['matchmaker', 'mm'],
      usage: 'align #M[/chains] to #R[/chains] [mode auto | sequence | structure | flexible] [receptor A,B ligand C] [antibody H,L [antigen G]] [move true|false] [color true|false] | align #M reset',
      help: 'Superpose model #M on #R (matchmaker): chains matched automatically or as named (/A,B; /A:10-150), by sequence, by structure alone or in rigid domains (flexible); #M moves (undo puts it back) and the Compare tab lists RMSD, TM-score, GDT_TS, lDDT-Cα, coverage, the chain mapping, DockQ for complexes and CDR RMSD for antibodies. color true: #M coloured by its per-residue deviation.',
      words: ['to', 'mode', 'auto', 'sequence', 'structure', 'flexible', 'receptor', 'ligand', 'antibody', 'antigen', 'move', 'color', 'reset'],
      run: (args, ctx, H) => {
        if (!ctx.align) throw new Error('align: not available here');
        const [opt, words] = H.options(args, ['mode', 'receptor', 'ligand', 'antibody', 'antigen', 'move', 'color', 'colour'], 'align');
        const one = (w, what) => {
          const s = H.parseSpec(w);
          if (!s || !s.objects || s.objects.length !== 1 || s.keyword || s.atoms) throw new Error(`align: ${what} is one model (#2, #2/A, #2/A:10-150), not '${w}'`);
          const ch = (s.chains || []).flatMap(c => (s.residues || ['']).map(r => (r ? `${c}:${r}` : c)));
          if (s.residues && !s.chains) throw new Error(`align: residue ranges go with a chain (#${s.objects[0] + 1}/A:10-150)`);
          return [s.objects[0], ch];
        };
        if (words.length === 2 && words[1].toLowerCase() === 'reset') { const [m] = one(words[0], 'the model'); if (!ctx.alignReset) throw new Error('align reset: not available here'); return ctx.alignReset(m); }
        const ti = words.findIndex(w => w.toLowerCase() === 'to');
        if (ti !== 1 || words.length !== 3) throw new Error('align #2 to #1 (the model that moves first), e.g. align #2/A to #1/B');
        const [mob, mch] = one(words[0], 'the mobile'), [ref, rch] = one(words[2], 'the reference');
        const n = ctx.objects();
        for (const k of [mob, ref]) { if (k >= n.length) throw new Error(`#${k + 1}: the scene has ${n.length} models and maps`); if (n[k].type !== 'model') throw new Error(`#${k + 1} is a map: align models`); }
        const mode = String(opt.mode || 'auto').toLowerCase();
        if (!MODES.some(m => m[0] === mode)) throw new Error(`align: mode auto, sequence, structure or flexible, not '${opt.mode}'`);
        const o = {ref, mob, ref_chains: rch, mob_chains: mch, mode, move: opt.move != null ? H.truthy(opt.move, 'move') : true,
          colour: (opt.color ?? opt.colour) != null ? H.truthy(opt.color ?? opt.colour, 'color') : false};
        for (const f of ['receptor', 'ligand', 'antibody', 'antigen']) if (opt[f] != null) o[f] = list(opt[f]);
        if (!!o.receptor !== !!o.ligand) throw new Error('align: receptor and ligand go together (receptor A,B ligand C)');
        if (o.antigen && !o.antibody) throw new Error('align: antigen goes with antibody (antibody H,L antigen G)');
        return ctx.align(o);
      }});
    if (SUG && SUG.extend) SUG.extend({verbs: ['align', 'matchmaker', 'mm'], recipes: RECIPES,
      examples: {align: ['align #2 to #1', 'align #2/A to #1/B color true', 'align #2 to #1 mode flexible', 'align #2 to #1 receptor A ligand B', 'align #2 reset']}});
  }
  const api = {RECIPES, mount, render, run, reset, register, MODES};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else { root.CelerisStudioAlign = api; register(root.CelerisStudioCmd, root.CelerisStudioSuggest); }
})(typeof window !== 'undefined' ? window : globalThis);
