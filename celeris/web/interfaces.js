// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Model interfaces job's page (interfacejob.py): the model with its molecular surface as one 3D scene (modelview.js on
// the viewer of dash.js openViewer: the surface is the job's surface.mrc, a Gaussian surface of the atoms, drawn at level 1),
// the table of interfaces beside it. Clicking an interface turns the view to it, colours its two sides, shows its residues
// as sticks and its bonds as dashed lines (modelview overlay dashes); its residues (buried area per residue) and bonds are
// listed below, a click on one centres it. Display: model mode, colouring (chains, the interface, buried area of every
// residue), the surface off / transparent / solid (coloured like the model: mapByModel), which bonds are drawn.
//   CelerisInterfaces.mount(el, {job, file, api, openViewer, getViewer, drawFigure, open})
(function () {
'use strict';
const STYLE = `
.if-hero { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); align-items: start; }
.if-hero > .if-side { display: grid; gap: var(--gap); align-items: start; min-width: 0; }
@container jp (min-width: 70rem) { .if-hero { grid-template-columns: minmax(0, 1fr) clamp(27rem, 38cqi, 40rem); } }
/* the hero (bars, the view, legend, the viewer's settings) is the window below the page head and the interfaces column
   beside it scrolls on its own (the reading order): the view was --hero-h tall by itself, so
   its legend and "Viewer: ..." were below the window, and the inspector's 400 px column stood empty (its .ctl lives
   in "Viewer: ..."). Opening "Viewer: ..." scrolls the hero panel, the view keeps >= 20rem. */
.if-main { display: flex; flex-direction: column; height: var(--hero-h, 46rem); overflow-y: auto; min-height: 0; }
.if-view { position: relative; flex: 1 1 auto; min-height: 20rem; }
.if-view .v3 { grid-template-columns: minmax(0, 1fr) !important; height: 100% !important; }
.if-view .v3 > .ctl, .if-view .v3 > .v3resizer, .if-view .v3visual-toggle { display: none !important; }
@container jp (min-width: 70rem) { .if-hero > .if-side { max-height: var(--hero-h, 46rem); overflow-y: auto; } }
.if-bar { display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: center; margin-bottom: 6px; font-size: 12.5px; }
.if-bar .l { color: var(--ink3); font-size: 12px; margin-right: 4px; }
.if-chips { display: inline-flex; flex-wrap: wrap; gap: 4px; }
.if-chips label { display: inline-flex; align-items: center; gap: 4px; border: 1px solid var(--line); border-radius: 999px; padding: 1px 8px 1px 6px; cursor: pointer; font-size: 12px; }
.if-chips i { width: 14px; height: 0; border-top: 2px dashed currentColor; display: inline-block; }
.if-legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--ink2); margin-top: 6px; min-height: 18px; }
.if-legend b { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
.if-ramp { display: inline-block; width: 90px; height: 9px; border-radius: 4px; vertical-align: -1px; margin: 0 5px; }
.if-t { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.if-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 4px; border-bottom: 1px solid var(--line); white-space: nowrap; cursor: pointer; user-select: none; }
.if-t th.s::after { content: ' ▾'; } .if-t th.s.up::after { content: ' ▴'; }
.if-t td { text-align: right; padding: 3px 4px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.if-t th:first-child, .if-t td:first-child, .if-t th.l, .if-t td.l { text-align: left; }
.if-t tbody tr { cursor: pointer; }
.if-t tbody tr:hover td { background: var(--data-dim); }
.if-t tr.on td { background: var(--data-dim); font-weight: 600; }
.if-tw { overflow: auto; max-height: min(26rem, 45vh); }
.if-tw.long { max-height: 22rem; }
.if-note { color: var(--ink2); font-size: 12.5px; line-height: 1.45; margin: 6px 0 0; }
.if-warn { color: var(--serious); font-size: 12.5px; margin: 4px 0 0; }
.if-kg { display: grid; grid-template-columns: repeat(auto-fill, minmax(7.5rem, 1fr)); gap: 6px 10px; margin: 6px 0 8px; }
.if-kg div { display: flex; flex-direction: column; }
.if-kg .k { color: var(--ink3); font-size: 11.5px; }
.if-kg .v { font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
.if-sides { display: grid; gap: 10px; grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr)); }
.if-res { font-size: 12px; font-variant-numeric: tabular-nums; }
.if-res button { all: unset; display: grid; grid-template-columns: 7.5rem 1fr 3.2rem; gap: 6px; align-items: center; width: 100%; padding: 1px 2px; cursor: pointer; border-radius: 3px; }
.if-res button:hover, .if-res button.on { background: var(--data-dim); }
.if-res .bar { height: 7px; border-radius: 3px; background: currentColor; opacity: .8; }
.if-res .n { text-align: right; color: var(--ink2); }
.if-res h5 { margin: 4px 0; font-size: 12.5px; display: flex; align-items: center; gap: 6px; }
.if-res h5 b { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.if-pop { display: flex; flex-wrap: wrap; gap: 4px; margin: 4px 0 2px; }
.if-pop span { border: 1px solid var(--line); border-radius: 4px; padding: 0 6px; font-size: 11.5px; color: var(--ink2); }
.if-below { display: grid; gap: var(--gap); margin-top: var(--gap); grid-template-columns: repeat(auto-fit, minmax(min(100%, 30rem), 1fr)); align-items: start; }
.if-dl { display: flex; flex-wrap: wrap; gap: 6px; }
.if-look { margin-top: 8px; }
.if-look > summary { cursor: pointer; color: var(--ink2); font-size: 12.5px; }
.if-look .v3 { grid-template-columns: 1fr; }
.if-look .v3 > .ctl { border-left: 0; padding: 8px 0; max-height: none; }
.if-filt { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; font-size: 12px; color: var(--ink2); margin: 2px 0 6px; }
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const n0 = v => typeof v === 'number' ? Math.round(v).toLocaleString() : '–';
const f1 = v => typeof v === 'number' ? v.toFixed(1) : '–';
const f2 = v => typeof v === 'number' ? v.toFixed(2) : '–';
const seg = (attr, items) => `<span class="seg" role="radiogroup">${items.map(([k, l, t]) =>
  `<button type="button" role="radio" data-${attr}="${k}"${t ? ` title="${esc(t)}"` : ''}>${l}</button>`).join('')}</span>`;
// bond kinds as drawn: colour, label, shown by default
const KINDS = [['hbond', '#4fb3ff', 'H-bonds', true, 'hydrogen bonds (PISA geometry: donor-acceptor <= 3.89 Å, antecedent angles >= 90°)'],
  ['salt_bridge', '#ff4fd8', 'Salt bridges', true, 'Arg / Lys / His to Asp / Glu <= 4 Å'],
  ['disulfide', '#ffd53f', 'Disulfides', true, 'Cys SG-SG < 3 Å'],
  ['pi', '#ff9f40', 'π contacts', true, 'π-π, cation-π and CH-π contacts (ring geometry, COCOMAPS 2.0)'],
  ['halogen_bond', '#7ee081', 'Halogen / metal', true, 'halogen bonds and metal-mediated contacts'],
  ['apolar_vdw', '#b9bec8', 'Hydrophobic', false, 'apolar van der Waals contacts (C / S within the radii sum + 0.5 Å): many']];
const kindOf = k => (k === 'pi_pi' || k === 'cation_pi' || k === 'ch_pi') ? 'pi' : k === 'metal_mediated' ? 'halogen_bond' : k;
const SIDE = ['#ffb000', '#3fa7ff'];
const hex = h => { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
const mix = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
const GREY = [128, 132, 140];
const HEAT = t => { const x = Math.max(0, Math.min(1, t)); return x < 0.5 ? mix([150, 155, 165], [250, 178, 25], 2 * x) : mix([250, 178, 25], [208, 59, 59], 2 * x - 1); };
const ls = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { /* private window */ } return null; };

async function mount(st, o) {
  if (!document.getElementById('if-style')) {
    const s = document.createElement('style'); s.id = 'if-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, S = j.summary || {};
  const has = n => (j.files || []).find(f => f.path.split('/').pop().replace(/^j\d+_/, '') === n);
  const fig = has('interfaces.png');
  j._heroFigs = fig ? [fig.path] : [];
  st.className = 'stage';
  const fj = has('interfaces.json');
  if (!fj) { st.innerHTML = '<div class="launch">no interfaces.json in this job</div>'; return; }
  st.innerHTML = '<div class="launch">loading the interfaces…</div>';
  let D, trace;
  try {
    [D, trace] = await Promise.all([(await fetch(o.file(fj.path))).json(),
      has('model_trace.json') ? fetch(o.file(has('model_trace.json').path)).then(r => r.json()).catch(() => null) : null]);
  } catch (e) { st.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return; }
  if (!document.contains(st)) return;
  const IF = D.interfaces || [];
  const chains = [...new Set((D.molecules || []).filter(m => m.kind !== 'Ligand').map(m => m.chain))];
  let polyOnly = ls('celeris-if-poly') === '1';
  let sortKey = 'area', sortUp = false, cur = null;
  const show = new Set(KINDS.filter(k => k[3]).map(k => k[0]));
  try { const v = JSON.parse(ls('celeris-if-kinds') || 'null'); if (Array.isArray(v)) { show.clear(); v.forEach(x => show.add(x)); } } catch (e) { /* defaults */ }
  const COLS = [['id', '#', 'the interface number (largest first)'], ['label', 'Molecules', 'the two molecules (ligands: [name]chain:number)'],
    ['area', 'Area Å²', 'interface area: half the surface the two bury in each other'], ['dg', 'ΔG', 'solvation free energy gain, kcal/mol (negative: favourable)'],
    ['p_value', 'P', 'P-value of ΔG: below 0.5 more hydrophobic than a random patch of the same surface'], ['css', 'CSS', 'complexation significance score (0-1; fastPISA\'s surrogate of PISA\'s)'],
    ['nres', 'Res.', 'interface residues on both sides'], ['n_hbonds', 'HB', 'hydrogen bonds'], ['n_salt_bridges', 'SB', 'salt bridges'],
    ['n_disulfides', 'SS', 'disulfides'], ['n_hydrophobic', 'Hyd.', 'apolar (hydrophobic) atom contacts'], ['n_pi', 'π', 'π-π, cation-π and CH-π atom contacts']];
  const val = (f, k) => k === 'nres' ? f.n_res1 + f.n_res2 : f[k];
  const rows = () => IF.filter(f => !polyOnly || !f.kinds.includes('Ligand')).sort((a, b) => {
    const x = val(a, sortKey), y = val(b, sortKey);
    const c = typeof x === 'string' ? String(x).localeCompare(String(y)) : (x ?? 0) - (y ?? 0);
    return sortUp ? c : -c;
  });
  const nLig = IF.filter(f => f.kinds.includes('Ligand')).length;
  st.innerHTML = `<div class="if-hero">
      <div class="panel if-main">
        <div class="if-bar"><span><span class="l">Model</span>${seg('ifm', [['ribbon', 'Ribbon'], ['sticks', 'Sticks'], ['trace', 'Trace']])}</span>
          <span><span class="l">Colour</span>${seg('ifc', [['chain', 'Chains', 'by chain'], ['iface', 'Interface', 'the chosen interface: its two sides'], ['bsa', 'Buried area', 'every residue by the area it buries in all interfaces']])}</span>
          <span><span class="l">Surface</span>${seg('ifs', [['off', 'Off'], ['transparent', 'Transparent', 'the molecular surface, see-through, coloured like the model'], ['solid', 'Solid', 'the molecular surface, coloured like the model']])}</span></div>
        <div class="if-bar"><span class="l">Bonds</span><span class="if-chips">${KINDS.map(([k, c, l, , t]) => `<label title="${esc(t)}" style="color:${c}"><input type="checkbox" data-ifk="${k}" ${show.has(k) ? 'checked' : ''}><i></i><span style="color:var(--ink)">${l}</span></label>`).join('')}</span></div>
        <div class="if-view" id="ifhost"><p class="muted">loading the model and its surface…</p></div>
        <div class="if-legend" id="iflegend"></div>
        <details class="if-look"><summary>Viewer: surface level, style, lighting, colours</summary><div class="v3" id="iflook"></div></details>
      </div>
      <aside class="if-side" aria-label="interfaces">
        <div class="panel"><h3>Interfaces <span class="muted">${IF.length} · click one</span></h3>
          ${nLig ? `<div class="if-filt"><label><input type="checkbox" id="ifpoly" ${polyOnly ? 'checked' : ''}> chain pairs only <span class="muted">(${nLig} with ligands or ions hidden)</span></label></div>` : ''}
          ${(S.warnings || []).map(w => `<p class="if-warn">⚠ ${esc(w)}</p>`).join('')}
          ${IF.length ? `<div class="if-tw"><table class="if-t" id="iftab"><thead><tr>${COLS.map(([k, l, t]) => `<th data-k="${k}" title="${esc(t)}"${k === 'label' ? ' class="l"' : ''}>${esc(l)}</th>`).join('')}</tr></thead><tbody></tbody></table></div>`
            : `<p class="if-note">${D.interfaces_measured ? `${n0(D.interfaces_measured)} interface${D.interfaces_measured === 1 ? '' : 's'} measured, none burying at least ${D.min_area_a2} Å² (min_area_a2).` : 'No two molecules of this model bury surface in each other.'}</p>`}
          <p class="if-note">${n0(D.atoms)} atoms, ${(D.molecules || []).length} molecules (${chains.length} chains); ${n0(D.bsa_total)} Å² buried in all. ${esc(D.definitions || '')}.</p></div>
        <div class="panel" id="ifdet"><h3>The interface</h3><p class="if-note">Click an interface in the table (or in the view: a residue of it).</p></div>
      </aside></div>
    <div class="if-below">
      <div class="panel"><h3>Residues burying the most area <span class="muted">over every interface</span></h3><div class="if-tw long"><table class="if-t" id="ifhot"><thead><tr><th>residue</th><th title="isolated accessible area of the residue">ASA Å²</th><th title="area it buries in all its interfaces">buried Å²</th><th title="buried share of its accessible area">buried %</th><th class="l">interfaces</th></tr></thead><tbody>
        ${(D.residues || []).slice(0, 60).map(r => `<tr data-key="${esc(r.key)}"><td>${esc(r.chain)} ${esc(r.name)} ${esc(r.seq)}</td><td>${f1(r.asa)}</td><td>${f1(r.bsa)}</td><td>${r.asa ? Math.round(100 * r.bsa / r.asa) : '–'}</td><td class="l">${r.interfaces.map(k => `#${k}`).join(' ')}</td></tr>`).join('')}</tbody></table></div></div>
      <div class="panel"><h3>Area and ΔG per interface</h3><div id="iffig">${fig ? '' : '<p class="muted">no interfaces</p>'}</div></div>
      <div class="panel"><h3>Files</h3><div class="if-dl">
        ${[['interfaces.csv', 'one row per interface'], ['interface_residues.csv', 'every interface residue: accessible and buried area, ΔG'], ['interface_bonds.csv', 'H-bonds, salt bridges, disulfides, π and hydrophobic contacts (atom pairs)'],
           ['contact_map.csv', 'residue pairs in contact with their interaction classes'], ['interfaces.json', 'everything on this page'], ['model.cif', 'the model as analysed (one conformer per residue)']].map(([n, t]) => has(n) ? `<a class="btn quiet" href="${o.file(has(n).path)}" download title="${esc(t)}">${n}</a>` : '').join('')}</div>
        <p class="if-note">Areas: Shrake-Rupley accessible surface (probe ${f1((D.settings || {}).probe_a)} Å, ${(D.settings || {}).points} points per atom); ΔG, P-value, CSS and bonds as fastPISA defines them (PISA-calibrated); interaction classes as COCOMAPS 2.0. Model: ${esc(D.model || '')}.</p></div>
    </div>`;
  if (fig && o.drawFigure) o.drawFigure(st.querySelector('#iffig'), fig, j);
  const Q = s => st.querySelector(s);
  // ------------------------------------------------------------------ table
  const tbody = Q('#iftab tbody');
  const drawTable = () => {
    if (!tbody) return;
    tbody.innerHTML = rows().map(f => `<tr data-i="${f.id}" class="${cur && cur.id === f.id ? 'on' : ''}">${COLS.map(([k]) => {
      const v = val(f, k);
      return k === 'label' ? `<td class="l">${esc(v)}</td>` : `<td>${k === 'area' ? n0(v) : k === 'dg' ? f1(v) : k === 'p_value' || k === 'css' ? f2(v) : esc(v)}</td>`;
    }).join('')}</tr>`).join('');
    st.querySelectorAll('#iftab th').forEach(th => { th.classList.toggle('s', th.dataset.k === sortKey); th.classList.toggle('up', th.dataset.k === sortKey && sortUp); });
    tbody.querySelectorAll('tr').forEach(tr => tr.onclick = () => choose(IF.find(f => f.id === +tr.dataset.i)));
  };
  st.querySelectorAll('#iftab th').forEach(th => th.onclick = () => {
    const k = th.dataset.k; if (sortKey === k) sortUp = !sortUp; else { sortKey = k; sortUp = k === 'label' || k === 'id' || k === 'p_value'; }
    drawTable();
  });
  if (Q('#ifpoly')) Q('#ifpoly').onchange = e => { polyOnly = e.target.checked; ls('celeris-if-poly', polyOnly ? '1' : '0'); drawTable(); };
  drawTable();
  // ------------------------------------------------------------------ the 3D scene
  let ov = null, vw = null, resIdx = new Map(), detail = null;
  const host = Q('#ifhost');
  const surf = D.surface || {};
  if (trace && has('surface.mrc') && o.openViewer) {
    await o.openViewer(host, j, [{path: has('surface.mrc').path}]);
    for (let k = 0; k < 200 && !(o.getViewer() && o.getViewer().head); k++) await new Promise(r => setTimeout(r, 100));
    vw = o.getViewer();
    const canvas = host.querySelector('canvas');
    const ctl = host.querySelector('.ctl'), hint = host.querySelector('.hint');
    if (hint) hint.remove();
    if (ctl) Q('#iflook').appendChild(ctl);
    if (vw && vw.head && canvas && window.CelerisModelView && document.contains(host)) {
      try { ov = window.CelerisModelView.attach(vw, canvas, trace, {onPick: r => pickResidue(r)}); } catch (e) { console.warn('interfaces view', e); ov = null; }
    }
  } else host.innerHTML = '<p class="muted">no model trace or surface in this job</p>';
  if (!ov) { if (host.querySelector('canvas') === null) host.innerHTML = '<p class="muted">the 3D view could not start here (WebGL2)</p>'; }
  (trace && trace.residues && trace.residues.key || []).forEach((k, i) => resIdx.set(k, i));
  const nres = (trace && trace.residues && trace.residues.key || []).length;
  const tIdx = k => resIdx.get(k) ?? -1;
  const slider = host.querySelector('#v3l') || Q('#iflook #v3l');
  const setLevel = v => {
    const H = vw && vw.head; if (!slider || !H || !(H.max > H.min)) return;
    slider.value = Math.max(0, Math.min(1000, Math.round(1000 * (v - H.min) / (H.max - H.min)))); slider.dispatchEvent(new Event('input', {bubbles: true}));
  };
  // ------------------------------------------------------------------ colours, sticks, dashes
  const chainIdx = new Map(); ((trace && trace.residues && trace.residues.chain) || []).forEach(c => { if (!chainIdx.has(c)) chainIdx.set(c, chainIdx.size); });
  const G = window.CelerisModelGeom;
  const chainRGB = c => hex((G ? G.CHAIN : ['#46c2a8'])[(chainIdx.get(c) || 0) % (G ? G.CHAIN.length : 1)]);
  const bsaByKey = new Map((D.residues || []).map(r => [r.key, r.bsa]));
  let colour = ls('celeris-if-colour') || 'chain', surface = ls('celeris-if-surface') || 'transparent', mode = 'ribbon';
  const legend = () => {
    const L = Q('#iflegend');
    if (colour === 'iface' && cur) L.innerHTML = cur.labels.map((l, k) => `<span><b style="background:${SIDE[k]}"></b>${esc(l)} side (${k ? cur.n_res2 : cur.n_res1} residues)</span>`).join('') + '<span class="muted">the rest of the two molecules lighter, others grey</span>';
    else if (colour === 'bsa') { const mx = Math.max(1, ...(D.residues || []).map(r => r.bsa)); L.innerHTML = `<span>buried area per residue: 0<i class="if-ramp" style="background:linear-gradient(90deg,rgb(150,155,165),rgb(250,178,25),rgb(208,59,59))"></i>${n0(mx)} Å²</span>`; }
    else L.innerHTML = [...chainIdx.keys()].slice(0, 12).map(c => `<span><b style="background:rgb(${chainRGB(c).join(',')})"></b>${esc(c)}</span>`).join('') + (chainIdx.size > 12 ? ' …' : '');
  };
  const paint = () => {
    legend();
    if (!ov) return;
    if (colour === 'chain' || (colour === 'iface' && !cur)) { ov.set({colorBy: 'chain'}); return; }
    const out = new Uint8Array(3 * nres), R = trace.residues;
    if (colour === 'bsa') {
      const mx = Math.max(1, ...(D.residues || []).map(r => r.bsa));
      for (let r = 0; r < nres; r++) { const b = bsaByKey.get(R.key[r]) || 0; const c = b > 0 ? HEAT(b / mx) : mix(chainRGB(R.chain[r]), GREY, 0.75); out.set(c, 3 * r); }
    } else {
      const side = new Map(); cur.residues.forEach(x => side.set(x.key, x.side));
      const mine = new Set(cur.labels.filter((l, k) => cur.kinds[k] !== 'Ligand'));
      for (let r = 0; r < nres; r++) {
        const s_ = side.get(R.key[r]);
        const c = s_ ? hex(SIDE[s_ - 1]) : mine.has(R.chain[r]) ? mix(chainRGB(R.chain[r]), [235, 235, 235], 0.45) : GREY;
        out.set(c, 3 * r);
      }
    }
    if (ov.customColors) ov.customColors(out); else ov.set({colorBy: 'chain'});
  };
  const dashes = () => {
    if (!ov || !ov.overlay) return;
    if (!cur) { ov.overlay({dashes: []}); return; }
    const list = [], seen = new Map();
    for (const b of cur.bonds) {                 // π and hydrophobic contacts: the closest atom pair of each residue pair
      const k = kindOf(b.kind); if (!show.has(k)) continue;
      if (k === 'pi' || k === 'apolar_vdw') { const q = `${k}|${b.r1}|${b.r2}`, o_ = seen.get(q); if (o_ && o_.d <= b.d) continue; seen.set(q, b); }
    }
    for (const b of cur.bonds) {
      const k = kindOf(b.kind); if (!show.has(k)) continue;
      if ((k === 'pi' || k === 'apolar_vdw') && seen.get(`${k}|${b.r1}|${b.r2}`) !== b) continue;
      const K = KINDS.find(x => x[0] === k);
      list.push({a: b.t1, b: b.t2, color: K ? K[1] : '#ffffff', label: k === 'apolar_vdw' ? false : `${b.d.toFixed(1)}`, dash: k === 'apolar_vdw' ? [2, 3] : [5, 3], width: k === 'apolar_vdw' ? 1.1 : 1.8});
    }
    ov.overlay({dashes: list});
  };
  const setSurface = v => {
    surface = v; ls('celeris-if-surface', v);
    st.querySelectorAll('[data-ifs]').forEach(b => { const x = b.dataset.ifs === v; b.classList.toggle('on', x); b.setAttribute('aria-checked', x); });
    if (!ov || !vw) return;
    if (v === 'off') setLevel(vw.head.max + 1);
    else { setLevel(surf.level || 1); ov.set({surface: v, transparency: v === 'transparent' ? 0.6 : 0}); if (ov.mapByModel) ov.mapByModel({on: true, radius: 3}); }
  };
  const setMode = v => { mode = v; st.querySelectorAll('[data-ifm]').forEach(b => { const x = b.dataset.ifm === v; b.classList.toggle('on', x); b.setAttribute('aria-checked', x); }); if (ov) ov.set({mode: v}); };
  const setColour = v => { colour = v; ls('celeris-if-colour', v); st.querySelectorAll('[data-ifc]').forEach(b => { const x = b.dataset.ifc === v; b.classList.toggle('on', x); b.setAttribute('aria-checked', x); }); paint(); };
  st.querySelectorAll('[data-ifm]').forEach(b => b.onclick = () => setMode(b.dataset.ifm));
  st.querySelectorAll('[data-ifc]').forEach(b => b.onclick = () => setColour(b.dataset.ifc));
  st.querySelectorAll('[data-ifs]').forEach(b => b.onclick = () => setSurface(b.dataset.ifs));
  st.querySelectorAll('[data-ifk]').forEach(c => c.onchange = () => {
    if (c.checked) show.add(c.dataset.ifk); else show.delete(c.dataset.ifk);
    ls('celeris-if-kinds', JSON.stringify([...show])); dashes(); if (detail) detail();
  });
  // ------------------------------------------------------------------ an interface chosen
  const centreOn = f => {
    if (!ov || !f) return;
    const X = trace.xyz, ap = trace.apix || 1, idx = [];
    const keys = new Set(f.residues.map(x => x.key));
    for (let a = 0; a < trace.n_atoms; a++) if (keys.has(trace.residues.key[trace.res[a]])) idx.push(a);
    if (!idx.length) return;
    const c = [0, 0, 0]; idx.forEach(a => { c[0] += X[3 * a]; c[1] += X[3 * a + 1]; c[2] += X[3 * a + 2]; }); c.forEach((_, k) => { c[k] /= idx.length; });
    let best = idx[0], bd = Infinity, ext = 0;
    idx.forEach(a => { const d = Math.hypot(X[3 * a] - c[0], X[3 * a + 1] - c[1], X[3 * a + 2] - c[2]); if (d < bd) { bd = d; best = a; } ext = Math.max(ext, d); });
    ov.focus(trace.res[best], {span_a: Math.max(16, Math.min(90, 2 * ext * ap + 6))});
    setTimeout(() => ov && ov.highlight && ov.highlight(-1), 30);
  };
  function choose(f, {centre = true} = {}) {
    cur = f || null;
    drawTable();
    const tr = Q(`#iftab tr[data-i="${f ? f.id : -1}"]`); if (tr) tr.scrollIntoView({block: 'nearest'});
    if (ov) {
      ov.editResidues(cur ? cur.residues.map(x => tIdx(x.key)).filter(r => r >= 0) : []);
      if (cur && colour === 'chain') setColour('iface'); else paint();
      dashes();
      if (centre) centreOn(cur);
    }
    detail = cur ? drawDetail : null;
    if (detail) detail(); else Q('#ifdet').innerHTML = '<h3>The interface</h3><p class="if-note">Click an interface in the table.</p>';
  }
  function drawDetail() {
    const f = cur, el = Q('#ifdet');
    const side = k => f.residues.filter(x => x.side === k).sort((a, b) => b.bsa - a.bsa);
    const mx = Math.max(1, ...f.residues.map(x => x.bsa));
    const resList = k => `<div class="if-res"><h5><b style="background:${SIDE[k - 1]}"></b>${esc(f.labels[k - 1])} <span class="muted">${k === 1 ? f.n_res1 : f.n_res2} residues · ${k === 1 ? f.n_atoms1 : f.n_atoms2} atoms</span></h5>
      ${side(k).map(x => `<button type="button" data-rk="${esc(x.key)}" title="${esc(x.chain)} ${esc(x.name)} ${esc(x.seq)}: buried ${f1(x.bsa)} of ${f1(x.asa)} Å² accessible, ΔG ${f2(x.dg)} kcal/mol"><span>${esc(x.chain)} ${esc(x.name)} ${esc(x.seq)}</span><span class="bar" style="width:${Math.max(2, 100 * x.bsa / mx)}%;color:${SIDE[k - 1]}"></span><span class="n">${f1(x.bsa)}</span></button>`).join('')}</div>`;
    const bonds = f.bonds.filter(b => b.kind !== 'apolar_vdw' || show.has('apolar_vdw'));
    const KL = {hbond: 'H-bond', salt_bridge: 'salt bridge', disulfide: 'disulfide', pi_pi: 'π-π', cation_pi: 'cation-π', ch_pi: 'CH-π', halogen_bond: 'halogen', metal_mediated: 'metal', apolar_vdw: 'hydrophobic'};
    const pop = Object.entries(f.population || {}).sort((a, b) => b[1] - a[1]);
    el.innerHTML = `<h3>${esc(f.label)} <span class="muted">#${f.id}</span></h3>
      <div class="if-kg">${[['Area', `${n0(f.area)} Å²`], ['ΔG', `${f1(f.dg)}`, 'kcal/mol'], ['hydrophobic part', f1(f.dg_apolar)], ['P-value', f2(f.p_value)], ['CSS', f2(f.css)], ['Stabilisation', f1(f.stab)],
        ['H-bonds', f.n_hbonds], ['Salt bridges', f.n_salt_bridges], ['Disulfides', f.n_disulfides], ['Hydrophobic', f.n_hydrophobic, 'atom pairs'], ['π contacts', f.n_pi]].map(([k, v]) => `<div><span class="k">${k}</span><span class="v">${v ?? '–'}</span></div>`).join('')}</div>
      <p class="if-note">${f.p_value < 0.5 ? 'More hydrophobic than a random surface patch of these molecules.' : 'Not more hydrophobic than a random surface patch: held by polar contacts if by anything.'} ΔG is the solvation free energy gain (negative: favourable); stabilisation adds the bonds (PISA's constants).</p>
      <div class="if-pop" title="atom pairs within 5 Å by class (COCOMAPS 2.0)">${pop.map(([k, n]) => `<span>${esc(k.replace(/_/g, ' '))} ${n}</span>`).join('')}</div>
      <div class="if-sides">${resList(1)}${resList(2)}</div>
      <h4 style="margin:10px 0 4px;font-size:13px">Bonds and contacts <span class="muted">${bonds.length}${show.has('apolar_vdw') ? '' : ' (hydrophobic contacts: tick Hydrophobic)'}</span></h4>
      <div class="if-tw"><table class="if-t" id="ifbonds"><thead><tr><th class="l">kind</th><th class="l">${esc(f.labels[0])}</th><th class="l">${esc(f.labels[1])}</th><th>Å</th></tr></thead><tbody>
        ${bonds.map((b, n) => { const K = KINDS.find(x => x[0] === kindOf(b.kind)); const r1 = b.r1.split(':'), r2 = b.r2.split(':');
          return `<tr data-b="${n}"><td class="l"><span style="color:${K ? K[1] : 'inherit'}">■</span> ${KL[b.kind] || esc(b.kind)}</td><td class="l">${esc(r1[2])} ${esc(r1[1])} ${esc(b.n1)}</td><td class="l">${esc(r2[2])} ${esc(r2[1])} ${esc(b.n2)}</td><td>${f2(b.d)}</td></tr>`; }).join('')}</tbody></table></div>`;
    el.querySelectorAll('[data-rk]').forEach(b => b.onclick = () => {
      el.querySelectorAll('[data-rk].on').forEach(x => x.classList.remove('on')); b.classList.add('on');
      const r = tIdx(b.dataset.rk); if (ov && r >= 0) ov.focus(r, {span_a: 16});
    });
    el.querySelectorAll('#ifbonds tr[data-b]').forEach(tr => tr.onclick = () => {
      const b = bonds[+tr.dataset.b]; if (!ov || !b) return;
      el.querySelectorAll('#ifbonds tr.on').forEach(x => x.classList.remove('on')); tr.classList.add('on');
      const r = tIdx(b.r1); if (r >= 0) ov.focus(r, {span_a: 14});
    });
  }
  function pickResidue(r) {                    // a residue clicked in the view: its interface (the largest it is in)
    if (r < 0 || !trace) return;
    const key = trace.residues.key[r];
    if (cur && cur.residues.some(x => x.key === key)) { ov.focus(r, {span_a: 16}); return; }
    const f = IF.filter(x => x.residues.some(y => y.key === key)).sort((a, b) => b.area - a.area)[0];
    if (f) choose(f, {centre: false}); else if (ov) ov.highlight(r);
  }
  st.querySelectorAll('#ifhot tr[data-key]').forEach(tr => tr.onclick = () => {
    const key = tr.dataset.key, f = IF.filter(x => x.residues.some(y => y.key === key)).sort((a, b) => b.area - a.area)[0];
    if (f && (!cur || cur.id !== f.id)) choose(f, {centre: false});
    const r = tIdx(key); if (ov && r >= 0) ov.focus(r, {span_a: 16});
  });
  // the whole interface stays in view when one is chosen: no residue-focus depth cut (front_a 40 = none), a long fade
  if (ov) ov.set({depth_from_a: 40, depth_len_a: 40, front_a: 40});
  setMode('ribbon');
  setColour(colour === 'iface' ? 'chain' : colour);
  setSurface(surface);
  if (ov && ov.home) ov.home();
  st._interfaces = {get view() { return ov; }, get viewer() { return vw; }, choose: id => choose(IF.find(f => f.id === id)), get current() { return cur; }};   // (tests)
  const first = rows()[0];
  if (first && ov) setTimeout(() => { if (!cur && document.contains(st)) choose(first); }, 400);
}

window.CelerisInterfaces = {mount};
})();
