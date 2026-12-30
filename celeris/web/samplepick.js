// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The project's sample (celeris/sample.py, sample_api.py; docs/guide-shared.md "Sample information"): what the particles
// are, written once, reachable from every page and picked from in the job forms.
//   CelerisSample.chip()          the header chip (name · mass · symmetry); a click opens the drawer over the current page
//   CelerisSample.drawer()        the editor in a drawer (a form being filled stays as it is underneath)
//   CelerisSample.page()          Project > Sample: the same editor in the main pane
//   CelerisSample.attach(t, type) a job form's "from sample" pickers: one small menu per field kind (FIELDS below) -
//                                 particle sizes (whole sample or a component), model / map ids, a component's chains or
//                                 sequence, the volume a mask threshold should enclose; symmetry and helical parameters as
//                                 a chip the user clicks (never filled by themselves: the user's rule)
//   CelerisSample.line(el)        the one-line summary (Results header)
// Uses dash.js's globals ($, api, esc, jobs, types, PROJECT, current, renderList). Self-contained CSS (smp-*).
'use strict';
window.CelerisSample = (() => {
  let S = null, loading = null, proj = null, W = null, dirty = false, collection = null;
  const listeners = new Set();
  const num = (v, d = 1) => typeof v === 'number' && isFinite(v) ? (+v.toFixed(d)).toLocaleString('en-US') : '';
  const kda = m => !m ? '' : m >= 1e6 ? (m / 1e6).toFixed(2) + ' MDa' : m >= 1e3 ? (m / 1e3).toFixed(1) + ' kDa' : Math.round(m) + ' Da';
  const clone = o => JSON.parse(JSON.stringify(o));
  const projNow = () => (typeof PROJECT !== 'undefined' ? PROJECT : '') || '';
  // ------------------------------------------------------------------ which form fields take what
  const FIELDS = {diameter_a: 'size', particle_a: 'size', filament_width_a: 'size', helical_outer_a: 'size',
    model: 'model', emdb_id: 'emdb', chains: 'chains', sequence_components: 'components', threshold: 'volume'};
  const CHIPS = {sym: 'symmetry', symmetry: 'symmetry', helical_rise_a: 'helix'};
  const VOLUME_TYPES = ['MaskCreate'];             // 'threshold' means a map level only there

  const STYLE = `
  .smpchip { display: inline-flex; align-items: center; gap: 6px; max-width: 320px; flex: none; padding: 2px 10px; border: 1px solid var(--line);
    border-radius: 12px; background: var(--well); color: var(--ink2); font-size: 12.5px; cursor: pointer; white-space: nowrap; align-self: center; }
  .smpchip:hover, .smpchip:focus-visible { border-color: var(--data); color: var(--ink); }
  .smpchip b { color: var(--ink); font-weight: 600; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
  .smpchip .s { overflow: hidden; text-overflow: ellipsis; min-width: 0; }
  .smpchip.none { color: var(--ink3); border-style: dashed; }
  @media (max-width: 1100px) { .smpchip .s { display: none; } }
  @media (max-width: 700px) { .smpchip { max-width: 90px; } }
  dialog.smpdlg { margin: 0 0 0 auto; height: 100vh; max-height: 100vh; width: min(640px, 100vw); padding: 0; border: 0; border-left: 1px solid var(--line);
    background: var(--surface); color: var(--ink); }
  dialog.smpdlg[open] { display: flex; flex-direction: column; }
  dialog.smpdlg::backdrop { background: rgba(0, 0, 0, .45); }
  .smpdh { display: flex; align-items: center; gap: 10px; padding: 12px 16px; border-bottom: 1px solid var(--line); }
  .smpdh h2 { margin: 0; font-size: 16px; flex: 1; } .smpdb { flex: 1 1 auto; overflow: auto; padding: 4px 16px 16px; min-height: 0; }
  .smped { --smp-gap: 10px; font-size: 13px; }
  .smped .smpbar { position: sticky; top: 0; z-index: 2; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 8px 0; background: var(--surface); }
  .smped .smpbar .st { color: var(--ink3); font-size: 12.5px; } .smped .smpbar .st.dirty { color: var(--you); }
  .smped .smpbar .sum { font-weight: 600; margin-right: auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .smped .smpcols { display: grid; gap: 12px; grid-template-columns: minmax(0, 1fr); align-items: start; } .smped .smpcol { min-width: 0; display: flex; flex-direction: column; gap: 12px; }
  .smped.wide .smpcols { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  @media (max-width: 1000px) { .smped.wide .smpcols { grid-template-columns: minmax(0, 1fr); } }
  .smped details.sec { border: 1px solid var(--line); border-radius: 10px; background: var(--surface); padding: 0 12px; min-width: 0; }
  .smped details.sec > summary { cursor: pointer; list-style: none; display: flex; gap: 8px; align-items: baseline; padding: 7px 0; font-weight: 600; font-size: 13.5px; }
  .smped details.sec > summary::-webkit-details-marker { display: none; }
  .smped details.sec > summary::before { content: "▸"; color: var(--ink3); } .smped details.sec[open] > summary::before { content: "▾"; }
  .smped details.sec > summary .muted { font-weight: 400; font-size: 12px; color: var(--ink3); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
  .smped .g2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px 12px; padding-bottom: 10px; }
  .smped .g3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px 12px; padding-bottom: 8px; }
  .smped .full { grid-column: 1 / -1; }
  .smped label.f { display: flex; flex-direction: column; gap: 2px; font-size: 12px; color: var(--ink2); min-width: 0; }
  .smped label.f input, .smped label.f select, .smped label.f textarea { width: 100%; min-width: 0; box-sizing: border-box; font-size: 13px; }
  .smped textarea { background: var(--well); color: var(--ink); border: 1px solid var(--line); border-radius: 7px; padding: 5px 7px; font: 12px/1.4 ui-monospace, Menlo, monospace; resize: vertical; }
  .smped textarea[data-k=notes] { font: inherit; font-size: 13px; } .smped table.ct [data-act] { white-space: nowrap; }
  .smped .smph { color: var(--ink3); font-size: 11.5px; line-height: 1.35; }
  .smped .ctw { overflow-x: auto; }
  .smped label.f input, .smped label.f select, .smped .smprow select, .smped .smprow input, .smped table.ct td input, .smped table.ct td select { padding-top: 4px; padding-bottom: 4px; }
  .smped table.ct { min-width: 440px; width: 100%; border-collapse: collapse; table-layout: fixed; margin-bottom: 4px; }
  .smped table.ct th { text-align: left; font-weight: 400; color: var(--ink3); font-size: 11.5px; padding: 2px 3px; }
  .smped table.ct td { padding: 2px 3px; vertical-align: top; } .smped table.ct td input, .smped table.ct td select { width: 100%; box-sizing: border-box; padding: 4px 5px; font-size: 12.5px; }
  .smped table.ct td.m { color: var(--ink2); font-size: 12px; white-space: nowrap; padding-top: 7px; }
  .smped table.ct tr.seq td { padding-bottom: 8px; } .smped table.ct .x { padding: 2px 7px; }
  .smped .smprow { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; padding: 2px 0 8px; } .smped .smprow select { max-width: 100%; min-width: 0; }
  .smped .tot { display: flex; flex-wrap: wrap; gap: 4px 16px; padding: 2px 0 10px; color: var(--ink2); font-size: 12.5px; } .smped .tot b { color: var(--ink); }
  .smped .refs { list-style: none; padding: 0; margin: 2px 0 10px; display: flex; flex-direction: column; gap: 4px; font-size: 12.5px; }
  .smped .refs li { display: flex; gap: 6px; align-items: baseline; padding: 3px 8px; border-radius: 7px; background: var(--well); min-width: 0; }
  .smped .refs li .t { flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--ink2); } .smped .refs li b, .smped .refs li button { flex: none; } .smped .refs b { color: var(--ink); }
  .smped .chipb { font-size: 11.5px; padding: 1px 8px; border-radius: 10px; border: 1px solid var(--data); color: var(--data); background: transparent; cursor: pointer; }
  .smped .kv { display: grid; grid-template-columns: max-content 1fr; gap: 2px 12px; font-size: 12.5px; padding-bottom: 8px; } .smped .kv dt { color: var(--ink3); } .smped .kv dd { margin: 0; }
  .smped .err { color: var(--serious, #e5484d); } .smped .ok { color: var(--good); }
  .smped .smpst { margin-top: 6px; padding: 6px 8px; border-radius: 7px; background: var(--well); }
  .smped .smphits { display: flex; flex-direction: column; gap: 3px; padding: 2px 0 4px; font-size: 12px; }
  .smped .smphit { display: flex; gap: 6px; align-items: baseline; flex-wrap: wrap; cursor: pointer; } .smped .smphit input { width: auto; }
  .smped .smpfa { padding: 0 0 8px; } .smped .smpfa textarea { width: 100%; box-sizing: border-box; font-family: var(--mono, monospace); font-size: 12px; }
  @media (max-width: 560px) { .smped .g2, .smped .g3 { grid-template-columns: 1fr; } .smped table.ct .opt { display: none; } }
  .smpk { margin-left: 6px; font-size: 11.5px; padding: 1px 8px; border-radius: 10px; border: 1px solid var(--line); background: var(--well); color: var(--ink2); cursor: pointer; white-space: nowrap; }
  .smpk:hover, .smpk:focus-visible { border-color: var(--data); color: var(--data); }
  .smpk.use { border-color: var(--data); color: var(--data); background: transparent; }
  .smpwrap { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; } .smpwrap > input, .smpwrap > select, .smpwrap > .pathin { flex: 1 1 160px; min-width: 0; }
  .smpmenu { position: absolute; z-index: 60; min-width: 260px; max-width: min(460px, calc(100vw - 24px)); max-height: 60vh; overflow: auto; background: var(--surface); border: 1px solid var(--line);
    border-radius: 9px; box-shadow: 0 8px 24px rgba(0, 0, 0, .35); padding: 4px; font-size: 12.5px; }
  .smpmenu .h { padding: 5px 8px 2px; color: var(--ink3); font-size: 11px; text-transform: uppercase; letter-spacing: .05em; }
  .smpmenu button { display: block; width: 100%; text-align: left; border: 0; background: transparent; color: var(--ink); padding: 6px 8px; border-radius: 6px; cursor: pointer; font: inherit; white-space: normal; }
  .smpmenu button:hover, .smpmenu button:focus-visible { background: var(--data-dim); }
  .smpmenu .none { padding: 8px; color: var(--ink3); } .smpmenu .ft { border-top: 1px solid var(--line); margin-top: 4px; padding-top: 4px; }
  .smpline { font-size: 12.5px; color: var(--ink2); margin-top: 2px; } .smpline a { cursor: pointer; }
  .fr.smpchg > label { color: var(--data); }`;
  function style() { if (!document.getElementById('smp-style')) document.head.insertAdjacentHTML('beforeend', `<style id="smp-style">${STYLE}</style>`); }

  // ------------------------------------------------------------------ data
  function projectChanged() {
    const root = projNow();
    if (proj && proj.root === root) return proj;
    // An acquisition request can still be in flight when a tab switches projects.
    proj = {root};
    S = loading = collection = null;
    drawChip();
    return proj;
  }
  const isCurrentProject = p => p === proj && p.root === projNow();
  async function load(force = false) {
    const project = projectChanged();
    if (!project.root) return null;                 // (no project open: nothing to ask)
    if (loading && !force) return loading;
    const request = (async () => {
      try {
        const d = await api('/api/project/sample' + (S && !force ? '?since=' + encodeURIComponent(S.rev) : ''));
        if (isCurrentProject(project) && !d.unchanged) { S = d; listeners.forEach(f => { try { f(S); } catch (e) {} }); drawChip(); }
      } catch (e) { /* no project open */ }
      return isCurrentProject(project) ? S : null;
    })();
    loading = request;
    request.then(() => { if (loading === request) loading = null; });
    return request;
  }
  const onChange = f => { listeners.add(f); return () => listeners.delete(f); };
  function set(d) { S = d; listeners.forEach(f => { try { f(S); } catch (e) {} }); drawChip(); document.dispatchEvent(new CustomEvent('celeris-sample', {detail: S})); }

  // ------------------------------------------------------------------ the header chip, the Project menu, the summary line
  function chip() {
    style();
    const host = document.querySelector('header.top .proj');
    if (!host) return;
    let b = document.getElementById('smpchip');
    if (!b) {
      b = document.createElement('button'); b.id = 'smpchip'; b.type = 'button'; b.className = 'smpchip none';
      b.onclick = () => drawer();
      host.appendChild(b);
    }
    const ml = document.querySelector('header.top .menu-list');
    if (ml && !document.getElementById('samplebtn')) {
      const m = document.createElement('button'); m.id = 'samplebtn';
      m.title = 'what the particles are: name, components and sequences, mass, symmetry, size, PDB / EMDB / UniProt ids; the job forms take sizes and ids from it';
      m.textContent = 'Sample…'; m.onclick = () => { const d = m.closest('details'); if (d) d.open = false; page(); };
      const c = document.getElementById('compute'); if (c) c.after(m); else ml.appendChild(m);
    }
    drawChip(); load();
  }
  function drawChip() {
    const b = document.getElementById('smpchip');
    if (!b) return;
    const s = S && S.sample, d = S && S.derived;
    if (!s || S.empty) {
      b.className = 'smpchip none'; b.innerHTML = 'Sample: <span class="s">not described</span>';
      b.title = 'Describe the sample once (name, components, mass, symmetry, size, PDB / EMDB ids): job forms then offer its sizes and ids';
      return;
    }
    const bits = [d.mass_da ? kda(d.mass_da) : '', s.symmetry || '', s.helical_rise_a ? `helix ${num(s.helical_rise_a, 3)} Å / ${num(s.helical_twist_deg, 2)}°` : '',
      s.diameter_a ? `⌀ ${num(s.diameter_a, 0)} Å` : s.longest_a ? `${num(s.longest_a, 0)} Å long` : ''].filter(Boolean);
    b.className = 'smpchip';
    b.innerHTML = `<b>${esc(s.name || 'Sample')}</b><span class="s">${bits.length ? ' · ' + esc(bits.join(' · ')) : ''}</span>`;
    b.title = `The project's sample: ${d.summary || s.name}. Click to see or change it (a drawer over this page).`;
  }
  async function line(el) {
    if (!el) return;
    style();
    const project = projectChanged();
    await load();
    if (!isCurrentProject(project)) return;
    const s = S && S.sample;
    el.className = 'smpline';
    el.innerHTML = !s || S.empty ? `Sample: not described · <a id="smplink">describe it…</a>`
      : `Sample: <b>${esc(s.name || 'unnamed')}</b>${S.derived.mass_da ? ' · ' + kda(S.derived.mass_da) : ''}${s.symmetry ? ' · ' + esc(s.symmetry) : ''}`
        + `${s.components.length ? ' · ' + esc(s.components.map(c => `${c.name || '?'}${c.copies > 1 ? ' ×' + c.copies : ''}`).join(', ')) : ''}`
        + `${s.pdb.length ? ' · PDB ' + esc(s.pdb.join(', ')) : ''}${s.emdb.length ? ' · ' + esc(s.emdb.join(', ')) : ''} · <a id="smplink">open…</a>`;
    const a = el.querySelector('#smplink'); if (a) a.onclick = e => { e.preventDefault(); drawer(); };
  }

  // ------------------------------------------------------------------ the editor
  const F = (k, label, hint, inp) => `<label class="f">${esc(label)}${inp}${hint ? `<span class="smph">${esc(hint)}</span>` : ''}</label>`;
  const txt = (k, v, ph = '', extra = '') => `<input type="text" data-k="${k}" value="${esc(v ?? '')}" placeholder="${esc(ph)}" ${extra}>`;
  const nbr = (k, v, ph = '') => `<input type="number" step="any" min="0" data-k="${k}" value="${v ? esc(v) : ''}" placeholder="${esc(ph)}">`;
  function compRows(w) {
    return w.components.map((c, i) => `<tr data-ci="${i}">
      <td>${txt('c.name', c.name, 'name, e.g. Fab heavy chain')}</td><td>${txt('c.chains', c.chains, 'A, B')}</td>
      <td><input type="number" min="1" step="1" data-k="c.copies" value="${c.copies_set === false ? '' : c.copies || 1}" placeholder="1"></td>
      <td class="opt"><select data-k="c.kind">${(S.options.kinds || []).map(k => `<option ${k === c.kind ? 'selected' : ''}>${k}</option>`).join('')}</select></td>
      <td class="opt">${txt('c.uniprot', c.uniprot, 'P00722')}</td>
      <td class="m" title="${c.sequence ? `from the sequence (${c.sequence.length} residues, average residue masses)` : 'typed (no sequence)'}">${c.mass_da ? kda(c.mass_da) : ''}</td>
      <td><button type="button" class="quiet x" data-act="seq" title="the sequence (one-letter codes or FASTA)" aria-expanded="false">${c.sequence ? 'seq ✓' : 'seq'}</button></td>
      <td><button type="button" class="quiet x" data-act="del" title="remove this component" aria-label="remove ${esc(c.name || 'component')}">✕</button></td></tr>
      <tr class="seq" data-ci="${i}" hidden><td colspan="8"><textarea rows="3" data-k="c.sequence" placeholder="sequence: one-letter codes or FASTA (protein, DNA or RNA)" spellcheck="false">${esc(c.sequence)}</textarea>
        ${c.sequence ? '' : `<label class="f">mass (kDa) without a sequence<input type="number" step="any" min="0" data-k="c.mass_kda" value="${c.mass_da ? +(c.mass_da / 1e3).toFixed(2) : ''}"></label>`}
        <label class="f">longest dimension of this component (Å, optional)<input type="number" step="any" min="0" data-k="c.longest_a" value="${c.longest_a || ''}"></label>
        ${structHtml(c, i)}</td></tr>`).join('');
  }
  // a component's structures (Model from sequence): the chosen one, the hits a Find found (identity, coverage), Find
  function structHtml(c, i) {
    if (!c.sequence || (c.kind && c.kind !== 'protein')) return '';
    const hits = c.hits || [];
    const pc = x => x == null ? '–' : `${(100 * x).toFixed(x >= 0.995 ? 0 : 1)} %`;
    return `<div class="smpst"><div class="smprow"><b>Structure</b><span class="smph">${c.structure ? esc(c.structure) : 'none chosen'}</span>
      <button type="button" data-act="find" title="look for predicted (AlphaFold DB) and deposited structures of this sequence: identical sequence, its UniProt id, the RCSB sequence search; a network call">Find structures</button>
      <input type="email" data-email placeholder="e-mail for EBI BLAST (optional)" value="${esc(emailOf())}" style="width:190px" title="with your address the whole AlphaFold DB is also searched by BLAST at the EMBL-EBI (its terms ask for one); kept in this browser only">
      <span class="smph" data-st></span></div>
      ${hits.length ? `<div class="smphits">${hits.map(h => `<label class="smphit"><input type="radio" name="smpst${i}" data-k="c.structure" value="${esc(h.id)}" ${h.id === c.structure ? 'checked' : ''}>
        <b>${esc(h.id)}</b> <span>identity ${pc(h.identity)} · covers ${pc(h.coverage)}${h.plddt ? ` · pLDDT ${(+h.plddt).toFixed(0)}` : ''}</span> <span class="smph">${esc([h.title, h.organism].filter(Boolean).join(', '))} · ${esc(h.source || '')}</span></label>`).join('')}</div>` : ''}
      <p class="smph">Model from sequence builds this component from the chosen structure. AlphaFold DB models: CC-BY 4.0.</p></div>`;
  }
  function ligRows(w) {
    return w.ligands.map((g, i) => `<tr data-li="${i}"><td>${txt('l.name', g.name, 'e.g. ATP, Mg²⁺, NAG')}</td>
      <td><select data-k="l.kind">${(S.options.ligand_kinds || []).map(k => `<option ${k === g.kind ? 'selected' : ''}>${k}</option>`).join('')}</select></td>
      <td class="opt">${txt('l.ccd', g.ccd, 'CCD id')}</td><td><input type="number" min="1" step="1" data-k="l.copies" value="${g.copies || 1}"></td>
      <td><input type="number" min="0" step="any" data-k="l.mass_da" value="${g.mass_da || ''}" placeholder="Da"></td>
      <td><button type="button" class="quiet x" data-act="ldel" aria-label="remove ${esc(g.name || 'ligand')}">✕</button></td></tr>`).join('');
  }
  function refList(w) {
    const info = w.ref_info || {};
    const items = Object.entries(info).map(([k, v]) => {
      const bits = [v.resolution_a ? `${num(v.resolution_a, 2)} Å` : '', v.method || '', v.mass_kda ? `${num(v.mass_kda, 1)} kDa` : v.mass_da ? kda(v.mass_da) : '',
        v.contour != null ? `contour ${v.contour}` : '', v.plddt ? `pLDDT ${num(v.plddt, 1)}` : '', v.subunit ? v.subunit : ''].filter(Boolean);
      const sym = v.symmetry ? `<button type="button" class="chipb" data-use-sym="${esc(v.symmetry)}" title="deposited symmetry ${esc(v.symmetry)} - your choice: sets the sample's symmetry to it">Use ${esc(v.symmetry)}</button>` : '';
      const h = v.helix && v.helix.rise_a ? `<button type="button" class="chipb" data-use-helix="${esc(JSON.stringify(v.helix))}" title="deposited helix - your choice">Use helix ${esc(v.helix.rise_a)} Å / ${esc(v.helix.twist_deg)}°</button>` : '';
      const t = [v.title || '', ...bits, v.symmetry ? 'deposited ' + v.symmetry : ''].filter(Boolean).join(' · ');
      return `<li><b>${esc(k)}</b><span class="t" title="${esc(t)}">${esc(t)}</span>${sym}${h}</li>`;
    });
    return items.length ? `<ul class="refs">${items.join('')}</ul>` : '';
  }
  function collectionHtml(c) {
    if (!c) return '<p class="smph">reading the Import and Motion & CTF jobs…</p>';
    const rows = [['From', c.source ? `${c.source}${c.import_job ? ', ' + c.import_job : ''}` : 'no Motion & CTF job yet'],
      ['Voltage', c.voltage_kv ? `${c.voltage_kv} kV` : ''], ['Cs', c.cs_mm != null ? `${c.cs_mm} mm` : ''],
      ['Pixel size', c.apix ? `${c.apix} Å${c.bin && c.bin !== 1 ? ` (binned ${c.bin}: ${c.micrograph_apix} Å)` : ''}` : ''],
      ['Dose', c.dose_total ? `${c.dose_total} e⁻/Å²${c.dose_per_frame ? ` (${c.dose_per_frame} per frame)` : ''}` : ''],
      ['Frames', c.frames || ''], ['Movies', c.movies != null ? Number(c.movies).toLocaleString() : ''],
      ['Detector', c.detector ? `${c.detector} (from the frame size)` : ''], ['CTF', c.ctf ? c.ctf + (c.stain ? ', negative stain' : '') : '']].filter(r => r[1] !== '');
    return `<dl class="kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}</dl>`;
  }
  const mapJobs = () => (typeof jobs !== 'undefined' ? jobs : []).filter(x => x.status === 'finished' && ((types[x.type] || {}).holds || []).includes('map')).sort((a, b) => b.id - a.id).slice(0, 40);

  function sizeNote(w) {
    const d = S && S._wd || {};
    return [d.volume_a3 ? `expected volume <b>${(d.volume_a3 / 1e6).toPrecision(3)} M Å³</b> (protein 1.21 Å³/Da)` : '',
      d.sphere_a ? `a sphere of it: ⌀ ${num(d.sphere_a, 0)} Å` : ''].filter(Boolean).join(' · ');
  }
  function editor(host, wide) {
    style();
    const project = proj;
    W = clone(S.sample); dirty = false;
    const w = W, o = S.options, sum = S.derived;
    host.innerHTML = `<div class="smped${wide ? ' wide' : ''}">
      <div class="smpbar"><span class="sum" id="smpsum">${esc(sum.summary || 'Not described yet')}</span><span class="st" id="smpst"></span>
        <button type="button" id="smprev" class="quiet" disabled>Revert</button><button type="button" class="go" id="smpsave" disabled>Save</button></div>
      <div class="smpcols"><div class="smpcol">
      <details class="sec" open data-sec="identity"><summary>Identity <span class="muted">what it is</span></summary><div class="g2">
        <div class="full">${F('name', 'Name', '', txt('name', w.name, 'e.g. E. coli β-galactosidase'))}</div>
        <div class="full">${F('description', 'Short description', '', txt('description', w.description, 'one line: the complex, its state, ligands bound'))}</div>
        ${F('organism', 'Organism', '', txt('organism', w.organism, 'source organism'))}
        ${F('expression_system', 'Expression system', '', txt('expression_system', w.expression_system, 'e.g. E. coli BL21, HEK293'))}
        ${F('particle_type', 'Particle type', '', `<select data-k="particle_type">${o.particle_types.map(([k, l]) => `<option value="${k}" ${k === w.particle_type ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select>`)}
        ${F('membrane_mimetic', 'Membrane mimetic', 'detergent, nanodisc, amphipol, liposome', txt('membrane_mimetic', w.membrane_mimetic, 'e.g. LMNG, MSP1D1 nanodisc'))}
        <div class="full">${F('notes', 'Notes', '', `<textarea rows="1" data-k="notes" placeholder="buffer, concentration, anything the processing should know">${esc(w.notes)}</textarea>`)}</div></div></details>
      <details class="sec" open data-sec="shape"><summary>Shape <span class="muted">symmetry and size: your statement, never detected</span></summary><div class="g3">
        ${F('symmetry', 'Symmetry', 'point group: C1, C3, D2, T, O, I', `<input type="text" data-k="symmetry" list="smpsyms" value="${esc(w.symmetry)}" placeholder="not stated">`)}
        ${F('diameter_a', 'Diameter (Å)', 'what most views show (Pick)', nbr('diameter_a', w.diameter_a))}
        ${F('longest_a', 'Longest dimension (Å)', 'Extract box, masks', nbr('longest_a', w.longest_a))}
        ${F('helical_rise_a', 'Helical rise (Å)', 'filaments only', nbr('helical_rise_a', w.helical_rise_a))}
        ${F('helical_twist_deg', 'Helical twist (°)', '> 0 right-handed', `<input type="number" step="any" data-k="helical_twist_deg" value="${w.helical_twist_deg || ''}">`)}
        ${F('helical_sym', 'Point group about the axis', 'C1, Cn, Dn', `<input type="text" data-k="helical_sym" list="smpsyms" value="${esc(w.helical_sym)}" placeholder="C1">`)}</div>
        <datalist id="smpsyms">${['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'T', 'O', 'I'].map(x => `<option>${x}</option>`).join('')}</datalist>
        <div class="smprow"><span class="smph">Measure the size from</span><select id="smpmeas" aria-label="a map job or a model to measure the size from">
          <option value="">a map or model…</option>${mapJobs().map(x => `<option value="job:${x.id}">${String(x.id).padStart(3, '0')} · ${esc((types[x.type] || {}).name || x.type)}${x.label ? ' · ' + esc(x.label) : ''}</option>`).join('')}
          ${[...w.pdb.map(p => ['PDB ' + p, p]), ...w.alphafold.map(a => [a, a])].map(([l, v]) => `<option value="model:${esc(v)}">model ${esc(l)}</option>`).join('')}</select>
          <button type="button" id="smpmeasb">Measure</button><span class="smph" id="smpmeasn">${esc(w.size_source ? 'from ' + w.size_source : '')}</span></div>
        <div class="tot" id="smpvol"></div>
        <div class="smprow"><span class="smph">Solvent in a box of</span><input type="number" min="1" step="1" id="smpbox" style="width:80px" aria-label="box (Å)"><span class="smph">Å:</span><span id="smpsolv" class="smph"></span></div></details>
      <details class="sec" data-sec="collection"><summary>Data collection <span class="muted">from the Import and Motion &amp; CTF jobs, plus yours</span></summary>
        <div id="smpcol">${collectionHtml(collection)}</div><div class="g2">
        ${F('c_microscope', 'Microscope', '', txt('collection.microscope', w.collection.microscope, 'e.g. Titan Krios G4'))}
        ${F('c_detector', 'Detector', 'if not read from the movies', txt('collection.detector', w.collection.detector, 'e.g. Falcon 4i, K3'))}
        ${F('c_grid', 'Grid', '', txt('collection.grid', w.collection.grid, 'e.g. Quantifoil R1.2/1.3 Au 300'))}
        ${F('c_vit', 'Vitrification', '', txt('collection.vitrification', w.collection.vitrification, 'e.g. Vitrobot, 4 °C, 100 %, 3 s'))}
        <div class="full">${F('c_notes', 'Notes', '', txt('collection.notes', w.collection.notes, 'energy filter slit, tilt, session'))}</div></div></details>
      </div><div class="smpcol">
      <details class="sec" open data-sec="composition"><summary>Composition <span class="muted" id="smpcompn"></span></summary>
        <div class="ctw"><table class="ct"><colgroup><col style="width:24%"><col style="width:13%"><col style="width:8%"><col class="opt" style="width:14%"><col class="opt" style="width:13%"><col style="width:11%"><col style="width:11%"><col style="width:6%"></colgroup>
          <thead><tr><th>component</th><th>chains</th><th>copies</th><th class="opt">kind</th><th class="opt">UniProt</th><th>mass</th><th></th><th></th></tr></thead><tbody id="smpcomps">${compRows(w)}</tbody></table></div>
        <div class="smprow"><button type="button" id="smpcadd">+ Component</button><button type="button" id="smpfasta" aria-expanded="false" title="components from a FASTA file: one per entry (its sequence), copies and chains from the headers ('copies=N', RCSB and UniProt headers)">Add FASTA…</button><span class="smph">Each entity once, with its copies; its mass comes from the sequence.</span></div>
        <div class="smpfa" id="smpfa" hidden><textarea rows="5" id="smpfat" spellcheck="false" placeholder=">Fab heavy chain copies=2&#10;EVQLVESGGG…&#10;>sp|P00722|BGAL_ECOLI Beta-galactosidase&#10;MTMITDSLAV…"></textarea>
          <div class="smprow"><input type="file" id="smpfaf" accept=".fasta,.fa,.faa,.fas,.seq,.txt" aria-label="a FASTA file">
          <button type="button" id="smpfaadd" title="add the entries as components (a component with the same sequence is updated)">Add</button>
          <button type="button" id="smpfarep" title="the FASTA's entries replace the components">Replace components</button><span class="smph" id="smpfan"></span></div></div>
        <div class="ctw"><table class="ct"><colgroup><col style="width:34%"><col style="width:18%"><col class="opt" style="width:14%"><col style="width:12%"><col style="width:16%"><col style="width:6%"></colgroup>
          <thead><tr><th>ligand, cofactor, glycan, ion</th><th>kind</th><th class="opt">CCD</th><th>copies</th><th>mass (Da)</th><th></th></tr></thead><tbody id="smpligs">${ligRows(w)}</tbody></table></div>
        <div class="smprow"><button type="button" id="smpladd">+ Ligand</button></div>
        <div class="tot" id="smptot"></div></details>
      <details class="sec" open data-sec="references"><summary>References <span class="muted">Fetch reads the public records: only when you click</span></summary><div class="g2">
        ${[['pdb', 'PDB ids', '6CVM'], ['emdb', 'EMDB ids', 'EMD-7770'], ['uniprot', 'UniProt ids', 'P00722'], ['alphafold', 'AlphaFold DB', 'AF-P00722-F1']].map(([k, l, ph]) =>
          F(k, l, '', `<span class="smpwrap">${txt(k, (w[k] || []).join(', '), ph)}<button type="button" class="smpk" data-fetch="${k}" title="read ${esc(l)} from the public database (RCSB, EMDB, UniProt, AlphaFold DB) and fill what is empty">Fetch</button></span>`)).join('')}
        <div class="full">${F('doi', 'Papers (DOI)', '', txt('doi', (w.doi || []).join(', '), '10.1016/j.str.2018.04.004'))}</div></div>
        <div id="smprefs">${refList(w)}</div><p class="smph" id="smpfetchn"></p></details>
      </div></div></div>`;
    const ed = host.querySelector('.smped'), Q = s => ed.querySelector(s);
    // folded sections remembered per section
    ed.querySelectorAll('details.sec').forEach(d => {
      try { const v = localStorage.getItem('celeris-sample-sec-' + d.dataset.sec); if (v !== null) d.open = v === '1'; } catch (e) {}
      d.addEventListener('toggle', () => { try { localStorage.setItem('celeris-sample-sec-' + d.dataset.sec, d.open ? '1' : '0'); } catch (e) {} });
    });
    const totals = () => {
      // live numbers from the working copy (the server's derived() is the reference: same constants)
      const A3 = {protein: 1.21, dna: 0.91, rna: 0.91, other: 1.21};
      let m = 0, v = 0;
      w.components.forEach(c => { const cm = (c.sequence ? massOf(c.sequence, c.kind) : c.mass_da) || 0; m += cm * (c.copies || 1); v += cm * (c.copies || 1) * (A3[c.kind] || 1.21); });
      w.ligands.forEach(g => { m += (g.mass_da || 0) * (g.copies || 1); v += (g.mass_da || 0) * (g.copies || 1) * 1.21; });
      S._wd = {mass_da: m, volume_a3: v, sphere_a: v ? Math.cbrt(6 * v / Math.PI) : 0};
      Q('#smptot').innerHTML = m ? `total <b>${kda(m)}</b>${w.components.some(c => !c.sequence && !c.mass_da) ? ' <span class="smph">(components without a sequence or mass left out)</span>' : ''}` : '<span class="smph">Add components with sequences (or Fetch a PDB / UniProt id) for the mass.</span>';
      Q('#smpvol').innerHTML = sizeNote(w);
      Q('#smpcompn').textContent = w.components.length ? `${w.components.length} component${w.components.length > 1 ? 's' : ''}${m ? ' · ' + kda(m) : ''}` : 'components, sequences, ligands';
      const bx = +Q('#smpbox').value;
      Q('#smpsolv').textContent = bx && v ? `${(100 * Math.max(0, 1 - v / bx ** 3)).toFixed(0)} % solvent (the particle ${(100 * Math.min(1, v / bx ** 3)).toFixed(1)} %)` : '';
      Q('#smpsum').textContent = [w.name, m ? kda(m) : '', w.symmetry].filter(Boolean).join(' · ') || 'Not described yet';
    };
    const mark = () => { dirty = true; Q('#smpst').textContent = 'unsaved changes'; Q('#smpst').className = 'st dirty'; Q('#smpsave').disabled = false; Q('#smprev').disabled = false; };
    const redrawComps = () => { Q('#smpcomps').innerHTML = compRows(w); Q('#smpligs').innerHTML = ligRows(w); totals(); };
    ed.addEventListener('input', e => {
      if (!isCurrentProject(project)) return;
      const k = e.target.dataset.k;
      if (!k) { if (e.target.id === 'smpbox') totals(); return; }
      const v = e.target.value;
      const tr = e.target.closest('tr');
      if (k.startsWith('c.')) {
        const c = w.components[+tr.dataset.ci], f = k.slice(2);
        if (f === 'copies') { c.copies = Math.max(1, Math.round(+v || 1)); c.copies_set = v !== ''; }
        else if (f === 'mass_kda') c.mass_da = (+v || 0) * 1e3;
        else if (f === 'longest_a') c.longest_a = +v || 0;
        else if (f === 'sequence') { c.sequence = cleanSeq(v); if (c.sequence && !c._kindSet) c.kind = guessKind(c.sequence); c.mass_da = c.sequence ? massOf(c.sequence, c.kind) : c.mass_da;
          const r = Q(`tr[data-ci="${tr.dataset.ci}"]:not(.seq)`); if (r) { r.querySelector('td.m').textContent = c.mass_da ? kda(c.mass_da) : ''; r.querySelector('[data-act=seq]').textContent = c.sequence ? 'seq ✓' : 'seq'; } }
        else { c[f] = v; if (f === 'kind') { c._kindSet = true; if (c.sequence) { c.mass_da = massOf(c.sequence, c.kind); tr.querySelector('td.m').textContent = kda(c.mass_da); } } }
      } else if (k.startsWith('l.')) {
        const g = w.ligands[+tr.dataset.li], f = k.slice(2);
        g[f] = ['copies', 'mass_da'].includes(f) ? (+v || (f === 'copies' ? 1 : 0)) : v;
      } else if (k.startsWith('collection.')) w.collection[k.slice(11)] = v;
      else if (['pdb', 'emdb', 'uniprot', 'alphafold', 'doi'].includes(k)) w[k] = v.split(/[\s,;]+/).filter(Boolean);
      else if (['diameter_a', 'longest_a', 'helical_rise_a', 'helical_twist_deg'].includes(k)) { w[k] = +v || 0; if (k !== 'helical_rise_a' && k !== 'helical_twist_deg') w.size_source = 'typed'; }
      else w[k] = v;
      mark(); totals();
    });
    ed.addEventListener('change', e => { if (e.target.tagName === 'SELECT' && e.target.dataset.k) e.target.dispatchEvent(new Event('input', {bubbles: true})); });
    ed.addEventListener('click', async e => {
      if (!isCurrentProject(project)) return;
      const b = e.target.closest('button'); if (!b) return;
      if (b.dataset.act === 'seq') { const tr = b.closest('tr'), s = Q(`tr.seq[data-ci="${tr.dataset.ci}"]`); s.hidden = !s.hidden; b.setAttribute('aria-expanded', !s.hidden); if (!s.hidden) s.querySelector('textarea').focus(); }
      else if (b.dataset.act === 'del') { w.components.splice(+b.closest('tr').dataset.ci, 1); redrawComps(); mark(); }
      else if (b.dataset.act === 'ldel') { w.ligands.splice(+b.closest('tr').dataset.li, 1); redrawComps(); mark(); }
      else if (b.id === 'smpcadd') { w.components.push({name: '', chains: '', copies: 1, copies_set: false, kind: 'protein', sequence: '', uniprot: '', mass_da: 0, longest_a: 0}); redrawComps(); mark();
        const last = Q('#smpcomps tr:nth-last-child(2) input'); if (last) last.focus(); }
      else if (b.id === 'smpladd') { w.ligands.push({name: '', kind: 'ligand', ccd: '', copies: 1, mass_da: 0}); redrawComps(); mark(); }
      else if (b.dataset.useSym) { w.symmetry = b.dataset.useSym; Q('[data-k=symmetry]').value = w.symmetry; mark(); totals(); }
      else if (b.dataset.useHelix) { const h = JSON.parse(b.dataset.useHelix); w.helical_rise_a = +h.rise_a || 0; w.helical_twist_deg = +h.twist_deg || 0; w.helical_sym = h.sym || '';
        ['helical_rise_a', 'helical_twist_deg', 'helical_sym'].forEach(k => { const el = Q(`[data-k=${k}]`); if (el) el.value = w[k] || ''; }); mark(); }
      else if (b.dataset.fetch) await doFetch(b.dataset.fetch);
      else if (b.dataset.act === 'find') await findStructures(+b.closest('tr').dataset.ci, b.closest('tr'));
      else if (b.id === 'smpfasta') { const a = Q('#smpfa'); a.hidden = !a.hidden; b.setAttribute('aria-expanded', !a.hidden); if (!a.hidden) Q('#smpfat').focus(); }
      else if (b.id === 'smpfaadd' || b.id === 'smpfarep') await addFasta(b.id === 'smpfarep');
      else if (b.id === 'smpmeasb') await measure();
      else if (b.id === 'smpsave') await saveIt();
      else if (b.id === 'smprev') { editor(host, wide); }
    });
    // a FASTA file read into the text box; Add / Replace: the server's parse (sample.add_fasta) merged, not saved yet
    ed.addEventListener('change', e => { if (e.target.id === 'smpfaf' && e.target.files && e.target.files[0]) e.target.files[0].text().then(t => { Q('#smpfat').value = t; }); });
    function redrawFrom(r, note) {
      const box = Q('#smpbox').value;
      const saved = S.sample; S.sample = r.sample; editor(host, wide); S.sample = saved;
      const H = s_ => host.querySelector(s_);
      H('#smpbox').value = box;
      dirty = true; H('#smpst').textContent = 'unsaved changes'; H('#smpst').className = 'st dirty'; H('#smpsave').disabled = false; H('#smprev').disabled = false;
      return H;
    }
    async function addFasta(replace) {
      const n = Q('#smpfan'), text = Q('#smpfat').value;
      if (!text.trim()) { n.innerHTML = '<span class="err">Paste a FASTA text or choose a file.</span>'; return; }
      n.textContent = 'reading…';
      try {
        const r = await api('/api/project/sample/fasta', {text, sample: w, replace});
        if (!isCurrentProject(project)) return;
        const H = redrawFrom(r);
        H('#smpfetchn').innerHTML = `<span class="ok">FASTA: ${r.added.length} added${r.updated.length ? `, ${r.updated.length} updated` : ''}.</span> Check them, then Save; Find structures in each component's sequence row.`;
      } catch (err) { n.innerHTML = `<span class="err">${esc(err.message)}</span>`; }
    }
    async function findStructures(ci, tr) {
      const row = Q(`tr.seq[data-ci="${ci}"]`) || tr, n = row.querySelector('[data-st]'), em = row.querySelector('[data-email]');
      const email = em ? em.value.trim() : '';
      try { localStorage.setItem('celeris-ebi-email', email); } catch (e) {}
      n.textContent = email ? 'asking the AlphaFold DB, the RCSB and the EBI (BLAST takes a few minutes)…' : 'asking the AlphaFold DB and the RCSB…';
      try {
        const r = await api('/api/project/sample/structures', {component: String(ci + 1), sample: w, email});
        if (!isCurrentProject(project)) return;
        const c = w.components[ci];
        c.hits = (r.component || {}).hits || r.hits || [];
        if (!c.structure && r.hits.length) c.structure = r.hits[0].id;
        redrawComps(); mark();
        const s2 = Q(`tr.seq[data-ci="${ci}"]`); if (s2) s2.hidden = false;
        const n2 = s2 && s2.querySelector('[data-st]');
        if (n2) n2.innerHTML = (r.hits.length ? `<span class="ok">${r.hits.length} found.</span>` : '<span class="err">nothing found.</span>') + (r.errors.length ? ` <span class="err">${esc(r.errors.join('; '))}</span>` : '');
      } catch (err) { n.innerHTML = `<span class="err">${esc(err.message)}</span>`; }
    }
    async function doFetch(kind) {
      const ids = (w[kind] || []).join(','), n = Q('#smpfetchn');
      if (!ids) { n.innerHTML = `<span class="err">Type ${kind === 'alphafold' ? 'a UniProt or AlphaFold' : 'a ' + kind.toUpperCase()} id first.</span>`; return; }
      n.textContent = `asking ${({pdb: 'the RCSB', emdb: 'the EMDB', uniprot: 'UniProt', alphafold: 'the AlphaFold DB'})[kind]}…`;
      try {
        const r = await api('/api/project/sample/fetch', {[kind]: ids, sample: w});
        if (!isCurrentProject(project)) return;
        const box = Q('#smpbox').value, was = dirty;
        // the editor drawn again from the merged record (not saved: the user checks it, then saves)
        const saved = S.sample; S.sample = r.sample; editor(host, wide); S.sample = saved;
        const H = s => host.querySelector(s);
        H('#smpbox').value = box;
        if (r.filled.length || was) { dirty = true; H('#smpst').textContent = 'unsaved changes'; H('#smpst').className = 'st dirty'; H('#smpsave').disabled = false; H('#smprev').disabled = false; }
        H('#smpfetchn').innerHTML = (r.filled.length ? `<span class="ok">Filled: ${esc(r.filled.slice(0, 12).join(', '))}${r.filled.length > 12 ? ` and ${r.filled.length - 12} more` : ''}.</span> Check them, then Save.` : 'Nothing new to fill.')
          + (r.errors.length ? ` <span class="err">${esc(r.errors.join('; '))}</span>` : '');
      } catch (err) { n.innerHTML = `<span class="err">${esc(err.message)}</span>`; }
    }
    async function measure() {
      const v = Q('#smpmeas').value, n = Q('#smpmeasn');
      if (!v) { n.innerHTML = '<span class="err">Choose a map job or a model.</span>'; return; }
      n.textContent = 'measuring…';
      try {
        const r = await api('/api/project/sample/measure', v.startsWith('job:') ? {job: v.slice(4)} : {model: v.slice(6)});
        if (!isCurrentProject(project)) return;
        w.longest_a = r.longest_a; w.diameter_a = r.diameter_a; w.size_source = r.source;
        Q('[data-k=longest_a]').value = r.longest_a; Q('[data-k=diameter_a]').value = r.diameter_a;
        n.innerHTML = `${esc(r.source)}: longest ${num(r.longest_a, 0)} Å, extents ${esc((r.extents_a || []).map(x => num(x, 0)).join(' × '))} Å${r.how ? ` <span title="${esc(r.how)}">ⓘ</span>` : ''}`;
        mark(); totals();
      } catch (err) { n.innerHTML = `<span class="err">${esc(err.message)}</span>`; }
    }
    async function saveIt() {
      const st = Q('#smpst');
      try {
        w.components.forEach(c => delete c._kindSet);
        const r = await api('/api/project/sample', {sample: w});
        if (!isCurrentProject(project)) return;
        set(r); dirty = false;
        editor(host, wide);
        const st2 = host.querySelector('#smpst'); st2.textContent = 'saved'; st2.className = 'st';
      } catch (err) { st.innerHTML = `<span class="err">${esc(err.message)}</span>`; }
    }
    totals();
    if (!collection) api('/api/project/sample?collection=1').then(d => {
      if (!isCurrentProject(project)) return;
      collection = d.collection || {};
      Q('#smpcol').innerHTML = collectionHtml(collection);
    }).catch(() => {});
    return ed;
  }
  function emailOf() { try { return localStorage.getItem('celeris-ebi-email') || ''; } catch (e) { return ''; } }
  // sequences on the page as the server counts them (sample.mass_of): the live mass while typing
  const AA = {A: 71.0788, R: 156.1875, N: 114.1038, D: 115.0886, C: 103.1388, E: 129.1155, Q: 128.1307, G: 57.0519, H: 137.1411, I: 113.1594, L: 113.1594,
    K: 128.1741, M: 131.1926, F: 147.1766, P: 97.1167, S: 87.0782, T: 101.1051, W: 186.2132, Y: 163.1760, V: 99.1326, U: 150.0388, O: 237.3018, B: 114.5962, Z: 128.6231, J: 113.1594, X: 110.0};
  const DNA = {A: 313.21, C: 289.18, G: 329.21, T: 304.20, U: 290.17, N: 308.95}, RNA = {A: 329.21, C: 305.18, G: 345.21, U: 306.17, T: 320.20, N: 321.44};
  const cleanSeq = t => String(t || '').split('\n').filter(l => !/^\s*[>;]/.test(l)).join('').replace(/[^A-Za-z]/g, '').toUpperCase();
  const guessKind = s => s.length >= 6 && /^[ACGTN]+$/.test(s) ? 'dna' : s.length >= 6 && /^[ACGUN]+$/.test(s) ? 'rna' : 'protein';
  function massOf(seq, kind) {
    const s = cleanSeq(seq); if (!s) return 0;
    if (kind === 'dna' || kind === 'rna') { const t = kind === 'dna' ? DNA : RNA; return [...s].reduce((a, c) => a + (t[c] ?? t.N), 0) - 61.96; }
    return [...s].reduce((a, c) => a + (AA[c] ?? AA.X), 0) + 18.01524;
  }

  // ------------------------------------------------------------------ the drawer and the page
  async function drawer() {
    style();
    const project = projectChanged();
    await load(true);
    if (!isCurrentProject(project) || !S) return;
    let dlg = document.getElementById('smpdlg');
    if (!dlg) {
      dlg = document.createElement('dialog'); dlg.id = 'smpdlg'; dlg.className = 'smpdlg'; dlg.setAttribute('aria-labelledby', 'smpdlgt');
      dlg.innerHTML = `<div class="smpdh"><h2 id="smpdlgt">Sample</h2><a class="guidelink" href="/docs/guide-shared#sample-information" target="_blank" rel="noopener">Guide</a>
        <button type="button" class="quiet" id="smpfull" title="the sample on a page of its own (Project > Sample)">Open as page</button><button type="button" class="quiet" id="smpx" aria-label="close">✕</button></div><div class="smpdb" id="smpdb"></div>`;
      document.body.appendChild(dlg);
      const close = () => { if (dirty && !confirm('Close without saving the changes to the sample?')) return; dirty = false; dlg.close(); };
      dlg.querySelector('#smpx').onclick = close;
      dlg.querySelector('#smpfull').onclick = () => { if (dirty && !confirm('Leave the unsaved changes?')) return; dirty = false; dlg.close(); page(); };
      dlg.addEventListener('cancel', e => { if (dirty && !confirm('Close without saving the changes to the sample?')) e.preventDefault(); else dirty = false; });
      dlg.addEventListener('click', e => { if (e.target === dlg) close(); });       // the backdrop
    }
    editor(dlg.querySelector('#smpdb'), false);
    if (!dlg.open) dlg.showModal();
  }
  async function page() {
    style();
    const project = projectChanged();
    if (typeof current !== 'undefined') { current = null; if (typeof renderList === 'function') renderList(); }
    try { history.replaceState(null, '', '#sample'); } catch (e) {}
    $('#main').innerHTML = '<div class="empty">Reading the sample…</div>';
    await load(true);
    if (!isCurrentProject(project)) return;
    if (!S) { $('#main').innerHTML = '<div class="empty err">No project is open.</div>'; return; }
    $('#main').innerHTML = `<div class="jpage smppage"><div class="head"><div class="title"><h1>Sample</h1>
        <div class="sub">Describe what the particles are once per project. Forms offer sizes, IDs and sequences under <b>from sample ▾</b>. Structor follows the sample symmetry by default. Click the symmetry chip to pin the stated group for a job. <a class="guidelink" href="/docs/guide-shared#sample-information" target="_blank" rel="noopener">Guide</a></div></div><div></div><div class="acts"></div></div>
      <div class="pane" id="smphost" style="padding:0 20px 30px"></div></div>`;
    editor($('#smphost'), true);
  }

  // ------------------------------------------------------------------ the forms' pickers
  let menu = null;
  function closeMenu() { if (menu) { menu.remove(); menu = null; document.removeEventListener('mousedown', outside, true); document.removeEventListener('keydown', escKey, true); } }
  const outside = e => { if (menu && !menu.contains(e.target) && !e.target.closest('.smpk')) closeMenu(); };
  const escKey = e => { if (e.key === 'Escape') { closeMenu(); e.stopPropagation(); } };
  function setField(name, v) {
    const el = $('#f_' + name); if (!el) return;
    el.value = v;
    if (name === 'sym') el.dataset.given = '1';      // (your choice: kept, and sent with one job per class)
    el.dispatchEvent(new Event('input', {bubbles: true})); el.dispatchEvent(new Event('change', {bubbles: true}));
    const row = el.closest('.fr'); if (row) { row.classList.remove('ctxchg'); row.classList.add('smpchg'); }
    delete el.dataset.ctx;
  }
  function choicesFor(kind) {
    const c = (S && S.choices) || {};
    if (kind === 'model') return [...(c.pdb || []), ...(c.alphafold || [])];
    return c[kind] || [];
  }
  function openMenu(btn, kind, name, type) {
    closeMenu();
    const list = choicesFor(kind);
    const groups = new Map();
    list.forEach((x, i) => { const g = x.of ? x.of : (S.sample.name || 'Whole sample'); if (!groups.has(g)) groups.set(g, []); groups.get(g).push([x, i]); });
    const what = {size: 'sizes', model: 'models (PDB, AlphaFold)', emdb: 'EMDB maps', chains: 'chains', components: 'components with a sequence', volume: 'volumes (from the mass)'}[kind];
    menu = document.createElement('div'); menu.className = 'smpmenu'; menu.setAttribute('role', 'menu');
    menu.innerHTML = (list.length ? [...groups].map(([g, xs]) => `<div class="h">${esc(g === (S.sample.name || 'Whole sample') && xs.every(([x]) => !x.of) ? (S.sample.name ? 'Whole sample' : 'Sample') : g)}</div>`
        + xs.map(([x, i]) => `<button type="button" role="menuitem" data-i="${i}">${esc(x.label)}</button>`).join('')).join('')
      : `<div class="none">The sample has no ${esc(what)} yet.</div>`)
      + `<div class="ft"><button type="button" role="menuitem" data-edit="1">${S.empty ? 'Describe the sample…' : 'See or change the sample…'}</button></div>`;
    document.body.appendChild(menu);
    const r = btn.getBoundingClientRect();
    menu.style.top = `${window.scrollY + r.bottom + 4}px`;
    menu.style.left = `${Math.max(8, Math.min(window.scrollX + r.left, window.scrollX + innerWidth - menu.offsetWidth - 12))}px`;
    menu.addEventListener('click', async e => {
      const b = e.target.closest('button'); if (!b) return;
      if (b.dataset.edit) { closeMenu(); drawer(); return; }
      const x = list[+b.dataset.i]; closeMenu();
      if (kind === 'volume') return volumeLevel(x, name);
      if (kind === 'components') {               // several may be wanted: added to what is there
        const el = $('#f_' + name), have = String(el.value || '').split(/\s*,\s*/).filter(Boolean);
        if (!have.includes(x.value)) setField(name, [...have, x.value].join(', '));
        return;
      }
      setField(name, kind === 'emdb' ? String(x.value).replace(/^EMD-/, '') : x.value);
    });
    document.addEventListener('mousedown', outside, true); document.addEventListener('keydown', escKey, true);
    const first = menu.querySelector('button'); if (first) first.focus();
  }
  // MaskCreate: the threshold whose low-passed map encloses the chosen volume (sample_api /level, on the map input)
  async function volumeLevel(x, name) {
    const mp = $('#in_map'), help = $('#f_' + name) && $('#f_' + name).closest('.fr').querySelector('.help');
    if (!mp || !mp.value) { if (help) help.textContent = 'Choose the map first.'; return; }
    const note = help ? (help.querySelector('.smpnote') || help.appendChild(Object.assign(document.createElement('span'), {className: 'smpnote'}))) : null;
    if (note) note.textContent = ' · computing the level…';
    try {
      const cls = $('#f_cls') ? +$('#f_cls').value || 0 : 0, lp = $('#f_lowpass_a') ? +$('#f_lowpass_a').value || 0 : 0;
      const r = await api('/api/project/sample/level', {job: mp.value, cls, volume_a3: x.value, lowpass_a: lp});
      setField(name, r.threshold);
      if (note) note.textContent = ` · ${r.threshold} encloses ${(r.volume_a3 / 1e6).toPrecision(3)} M Å³ (${x.of || 'the whole sample'}) in ${r.map} low-passed to ${r.lowpass_a} Å; the mask then grows by its edge settings.`;
    } catch (e) { if (note) note.textContent = ' · ' + e.message; }
  }
  function attach(t, type) {
    style();
    if (!t || !t.settings) return;
    const form = document.querySelector('.form2'); if (!form) return;
    const symmetry = type === 'Structor' ? $('#f_symmetry') : null;
    const hint = symmetry && document.createElement('div');
    const showSymmetry = () => {
      if (!hint) return;
      const value = symmetry.value.replace(/\s/g, '').toLowerCase();
      hint.hidden = !S || (value !== '' && value !== 'sample');
      if (!hint.hidden) {
        const sample = S.sample || {};
        const helical = Number(sample.helical_rise_a) > 0;
        hint.textContent = `Sample uses ${helical ? 'C1 (helical sample)' : sample.symmetry || 'C1'}`;
      }
    };
    if (hint) {
      hint.className = 'smpline';
      hint.hidden = true;
      symmetry.after(hint);
      symmetry.addEventListener('input', showSymmetry);
    }
    const draw = () => {
      if (!document.contains(form)) return false;
      showSymmetry();
      form.querySelectorAll('.smpk[data-smp], .smpk.use').forEach(b => b.remove());
      t.settings.forEach(f => {
        const el = $('#f_' + f.name); if (!el || el.type === 'hidden') return;
        let kind = FIELDS[f.name];
        if (kind === 'volume' && !VOLUME_TYPES.includes(type)) kind = null;
        if (kind === 'chains' && !['FitModel', 'RefineModel', 'ModelMap'].includes(type)) kind = null;
        const chipKind = CHIPS[f.name];
        const anchor = el.closest('.pathin') || el;
        if (kind) {
          const b = document.createElement('button'); b.type = 'button'; b.className = 'smpk'; b.dataset.smp = kind;
          const n = choicesFor(kind).length;
          b.textContent = 'from sample ▾';
          b.title = n ? `choose from the project's sample (${n} choice${n > 1 ? 's' : ''})` : 'the sample has none yet: describe it';
          b.setAttribute('aria-haspopup', 'menu');
          b.onclick = () => openMenu(b, kind, f.name, type);
          anchor.after(b);
        } else if (chipKind) {
          const c = choicesFor(chipKind)[0];
          if (!c) return;
          const cur = chipKind === 'helix' ? +el.value : String(el.value || '').toUpperCase();
          if (chipKind === 'symmetry' ? cur === String(c.value).toUpperCase() : cur === c.value.helical_rise_a) return;
          const b = document.createElement('button'); b.type = 'button'; b.className = 'smpk use';
          b.textContent = c.label;
          b.title = el === symmetry ? "Pin the sample's current point group." : 'your choice: the sample\'s stated symmetry, put in this field only when you click';
          b.onclick = () => {
            if (chipKind === 'symmetry') setField(f.name, c.value);
            else Object.entries(c.value).forEach(([k, v]) => { if ($('#f_' + k)) setField(k, v); });
            b.remove();
          };
          anchor.after(b);
        }
      });
      if (type === 'MaskCreate' && S && S.derived && S.derived.volume_a3) {
        const h = $('#f_threshold') && $('#f_threshold').closest('.fr').querySelector('.help');
        if (h && !h.querySelector('.smphint')) h.insertAdjacentHTML('beforeend', ` <span class="smphint">Sample: ${esc(kda(S.derived.mass_da))} → expected volume ${(S.derived.volume_a3 / 1e6).toPrecision(3)} M Å³; <b>from sample</b> sets the level that encloses it (or one component's).</span>`);
      }
      return true;
    };
    load().then(() => { if (!draw()) return; const off = onChange(() => { if (!draw()) off(); }); });
  }

  // the chip and the menu item once the page is there (dash.js's poll calls load(): one stat on the server when unchanged)
  const start = () => { chip(); if (location.hash === '#sample') setTimeout(page, 0); };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
  return {load, chip, drawer, page, attach, line, onChange, massOf, projectChanged, setField, get: () => S};
})();
