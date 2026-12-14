// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Ligand report job's page (ligandreport.py): one row per ligand with its verdict and the numbers behind it, sortable;
// a ligand chosen shows the rules that decided its verdict and its other concerns first (negative evidence before the
// rest), its density figure (map and omit residual along its three axes, at the inclusion contour - never zoned to its
// atoms), every number with its definition and source, its atoms, contacts and geometry, and on request its pocket box in
// 3D with the model (the pocket map at the same contour). "Compare" makes one table over this and other Ligand report
// jobs of the project (/api/project/ligands/batch), sortable, as CSV.
//   CelerisLigands.mount(el, {job, file, api, withProject, openViewer, getViewer, jobs, open})
(function () {
'use strict';
const STYLE = `
.lg-bar { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; margin-bottom: 8px; font-size: 12.5px; }
.lg-chip { display: inline-flex; align-items: center; gap: 5px; border: 1px solid var(--line); border-radius: 999px; padding: 1px 9px; font-size: 12px; cursor: pointer; }
.lg-chip.on { border-color: var(--ink2); }
.lg-v { display: inline-block; border-radius: 999px; padding: 0 8px; font-size: 11.5px; font-weight: 600; white-space: nowrap; }
.lg-v.supported { background: color-mix(in srgb, #0ca30c 22%, transparent); color: var(--ink); }
.lg-v.ambiguous { background: color-mix(in srgb, #fab219 30%, transparent); color: var(--ink); }
.lg-v.not { background: color-mix(in srgb, #d03b3b 28%, transparent); color: var(--ink); }
.lg-tw { overflow: auto; max-height: 60vh; }
.lg-t { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.lg-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 5px; border-bottom: 1px solid var(--line); white-space: nowrap; cursor: pointer; user-select: none; position: sticky; top: 0; background: var(--panel, var(--bg)); }
.lg-t th.s::after { content: ' ▾'; } .lg-t th.s.up::after { content: ' ▴'; }
.lg-t td { text-align: right; padding: 3px 5px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.lg-t th.l, .lg-t td.l { text-align: left; }
.lg-t tbody tr { cursor: pointer; } .lg-t tbody tr.lg-cur { outline: 2px solid var(--ink2); outline-offset: -2px; }
.lg-t img { height: 34px; display: block; }
.lg-bad { color: #d03b3b; } .lg-warn { color: #b86e00; }
.lg-det { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); }
@container jp (min-width: 70rem) { .lg-det { grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); } }
.lg-det img.fig { width: 100%; height: auto; border-radius: 6px; }
.lg-why li { margin: 2px 0; }
.lg-kv { width: 100%; border-collapse: collapse; font-size: 12px; }
.lg-kv td { padding: 2px 4px; border-bottom: 1px solid var(--line); vertical-align: top; }
.lg-kv td:nth-child(2) { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.lg-kv td.d { color: var(--ink3); font-size: 11.5px; }
.lg-note { color: var(--ink3); font-size: 12px; }
.lg-view { min-height: 26rem; position: relative; }
.lg-view .v3 { grid-template-columns: 1fr; } .lg-view .v3 > .ctl { display: none; }
`;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const num = (v, d = 2) => typeof v === 'number' && isFinite(v) ? v.toFixed(d) : '–';
const vcls = v => v === 'supported' ? 'supported' : v === 'ambiguous' ? 'ambiguous' : 'not';
const chip = v => `<span class="lg-v ${vcls(v)}">${esc(v)}</span>`;
const base = p => String(p || '').split('/').pop().replace(/^j\d+_/, '');
// table columns: key, header, digits, tooltip, value getter
const COLS = [
  ['model', 'Model', null, 'the model (and its map) of this row', r => r.model],
  ['ligand', 'Ligand', null, 'chain:name:number', r => r.ligand],
  ['verdict', 'Verdict', null, 'supported / ambiguous / not supported, from the thresholds below the table', r => ({supported: 2, ambiguous: 1})[r.verdict] ?? 0],
  ['local_res_ligand_a', 'Local res. Å', 2, 'windowed half-map FSC 0.143 at the ligand\'s atoms (median)', r => r.local_res_ligand_a],
  ['pocket_fsc_a', 'Pocket FSC Å', 2, 'half-map FSC in the pocket mask, mask-corrected, 0.143', r => r.pocket_fsc_a],
  ['q', 'Q', 2, 'mean Q-score of the ligand\'s heavy atoms (MapQ\'s definition)', r => r.q],
  ['q_expected', 'Q exp.', 2, 'Q expected of a well-fitted model at the ligand\'s local resolution', r => r.q_expected],
  ['cc', 'CC', 2, 'CC_mask of the ligand residue', r => r.cc],
  ['omit_z', 'Omit z', 1, 'half maps minus the model of every other atom, at the ligand\'s atoms, in noise sd (median)', r => r.omit_z],
  ['omit_ratio', 'Omit ratio', 2, 'omit density over the pocket protein\'s own density (same units)', r => r.omit_ratio],
  ['omit_cc', 'Omit CC', 2, 'the omit density\'s shape: its correlation with the ligand\'s model map', r => r.omit_cc],
  ['half_r', 'Half r', 2, 'the two half maps\' omit residuals correlated in the ligand\'s region', r => r.half_r],
  ['density_ratio', 'Map ratio', 2, 'map at the ligand\'s atoms over the pocket residues\', above the solvent', r => r.density_ratio],
  ['inclusion', 'Incl.', 2, 'share of the ligand\'s atoms inside the contour', r => r.inclusion],
  ['pose_share', 'Pose', 2, 'share of random turns about its centre that fit as well (high: the pose is not defined)', r => r.pose_share],
  ['b_ratio', 'B ratio', 2, 'ligand B over its pocket\'s', r => r.b_ratio],
  ['clashes', 'Close contacts', 0, 'heavy-atom contacts of the ligand closer than the radii sum - 0.4 Å (no hydrogens placed on the ligand: not MolProbity\'s clashes)', r => r.clashes],
];

async function mount(st, o) {
  if (!document.getElementById('lg-style')) {
    const s = document.createElement('style'); s.id = 'lg-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job;
  const files = new Map((j.files || []).map(f => [base(f.path), f]));
  const fj = files.get('ligands.json');
  st.className = 'stage';
  if (!fj) { st.innerHTML = '<div class="launch">no ligands.json in this job</div>'; return; }
  st.innerHTML = '<div class="launch">loading the ligands…</div>';
  let D;
  try { D = await (await fetch(o.file(fj.path))).json(); } catch (e) { st.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return; }
  if (!document.contains(st)) return;
  let rows = D.ligands || [], batchRows = null, show = new Set(['supported', 'ambiguous', 'not supported']);
  let sortKey = 'verdict', up = true, cur = null;
  const multi = (D.models || []).length > 1;
  const figOf = r => files.get(base(r.figure));
  const count = v => (batchRows || rows).filter(r => r.verdict === v).length;
  const T = D.thresholds || {};
  st.innerHTML = `
    <div class="panel"><div class="lg-bar">
        ${['supported', 'ambiguous', 'not supported'].map(v => `<span class="lg-chip on" data-v="${v}">${chip(v)} <b id="lgn-${vcls(v)}"></b></span>`).join('')}
        <span class="lg-note" id="lgwhat"></span>
        <span style="flex:1"></span>
        <button type="button" class="btn quiet" id="lgcmp" title="one table over this and every other finished Ligand report of the project">Compare with other ligand reports</button>
        <a class="btn quiet" id="lgcsv" download>CSV</a>
        ${files.get('ligand_atoms.csv') ? `<a class="btn quiet" href="${o.file(files.get('ligand_atoms.csv').path)}" download title="per atom: Q, omit z, map value, inside the contour, B, local resolution">Atoms CSV</a>` : ''}
      </div>
      ${(j.summary && j.summary.warnings || []).map(w => `<p class="lg-warn">⚠ ${esc(w)}</p>`).join('')}
      <div class="lg-tw"><table class="lg-t" id="lgtab"><thead></thead><tbody></tbody></table></div>
      <p class="lg-note">Verdict: <b>supported</b> when Q is no more than ${-T.dq_supported} below the expected Q, the omit CC ≥ ${T.omit_cc_supported}, omit ratio ≥ ${T.omit_ratio_supported}, omit z ≥ ${T.omit_z_supported} and half r ≥ ${T.half_r_supported}; <b>not supported</b> when the omit z &lt; ${T.omit_z_absent}, the omit CC &lt; ${T.omit_cc_absent} or Q is more than ${-T.dq_absent} below the expected Q; otherwise <b>ambiguous</b>. Models: ${(D.models || []).map(m => `${esc(m.label)} in ${esc(m.map_name || m.map)} (${num(m.resolution_a)} Å, contour ${esc(m.contour)} ${esc(m.contour_source)})`).join('; ')}.</p>
    </div>
    <div id="lgdet"></div>`;
  const Q = s => st.querySelector(s);
  const head = () => {
    const cols = COLS.filter(c => c[0] !== 'model' || multi || batchRows);
    Q('#lgtab thead').innerHTML = '<tr>' + cols.map(([k, l, , t]) => `<th data-k="${k}" title="${esc(t)}" class="${['model', 'ligand', 'verdict'].includes(k) ? 'l' : ''}${k === sortKey ? ' s' + (up ? ' up' : '') : ''}">${esc(l)}</th>`).join('') + (batchRows ? '<th class="l">Job</th>' : '<th class="l">Picture</th>') + '</tr>';
    Q('#lgtab thead').querySelectorAll('th[data-k]').forEach(th => th.onclick = () => { if (sortKey === th.dataset.k) up = !up; else { sortKey = th.dataset.k; up = false; } draw(); });
    return cols;
  };
  const cell = (c, r) => {
    const [k, , d, , g] = c, v = g(r);
    if (k === 'verdict') return `<td class="l">${chip(r.verdict)}</td>`;
    if (d === null) return `<td class="l">${esc(v)}</td>`;
    let cls = '';
    if (k === 'omit_z' && typeof v === 'number') cls = v < T.omit_z_absent ? 'lg-bad' : v < T.omit_z_supported ? 'lg-warn' : '';
    if (k === 'omit_cc' && typeof v === 'number') cls = v < T.omit_cc_absent ? 'lg-bad' : v < T.omit_cc_supported ? 'lg-warn' : '';
    if (k === 'q' && typeof r.dq === 'number') cls = r.dq < T.dq_absent ? 'lg-bad' : r.dq < T.dq_supported ? 'lg-warn' : '';
    if (k === 'pose_share' && typeof v === 'number' && v >= T.pose_share_high) cls = 'lg-warn';
    if (k === 'clashes' && v) cls = 'lg-warn';
    return `<td class="${cls}">${d === 0 ? (v ?? '–') : num(v, d)}</td>`;
  };
  function draw() {
    const cols = head();
    const list = (batchRows || rows).filter(r => show.has(r.verdict));
    const g = (COLS.find(c => c[0] === sortKey) || COLS[2])[4];
    list.sort((a, b) => { const x = g(a), y = g(b); const c = typeof x === 'string' || typeof y === 'string' ? String(x ?? '').localeCompare(String(y ?? '')) : (x ?? -1e9) - (y ?? -1e9); return up ? c : -c; });
    Q('#lgtab tbody').innerHTML = list.map((r, i) => {
      const f = figOf(r);
      const extra = batchRows ? `<td class="l">${esc(r.job)}</td>` : `<td class="l">${f ? `<img src="${o.file(f.path)}" alt="" loading="lazy">` : ''}</td>`;
      return `<tr data-i="${(batchRows || rows).indexOf(r)}" class="${cur === r ? 'lg-cur' : ''}">${cols.map(c => cell(c, r)).join('')}${extra}</tr>`;
    }).join('') || `<tr><td class="l" colspan="${cols.length + 1}">no ligand ${batchRows ? 'in these reports' : 'with these verdicts'}</td></tr>`;
    Q('#lgtab tbody').querySelectorAll('tr[data-i]').forEach(tr => tr.onclick = () => choose((batchRows || rows)[+tr.dataset.i]));
    ['supported', 'ambiguous', 'not supported'].forEach(v => { Q(`#lgn-${vcls(v)}`).textContent = count(v); });
    Q('#lgwhat').textContent = batchRows ? `${batchRows.length} ligands of ${new Set(batchRows.map(r => r.job)).size} Ligand report jobs` : `${rows.length} ligand${rows.length === 1 ? '' : 's'}`;
    const csv = batchRows ? o.withProject(`/api/project/ligands/batch?format=csv`) : (files.get('ligands.csv') ? o.file(files.get('ligands.csv').path) : '');
    Q('#lgcsv').href = csv; Q('#lgcsv').hidden = !csv;
  }
  st.querySelectorAll('.lg-chip').forEach(c => c.onclick = () => {
    const v = c.dataset.v; if (show.has(v)) show.delete(v); else show.add(v); c.classList.toggle('on', show.has(v)); draw();
  });
  Q('#lgcmp').onclick = async () => {
    if (batchRows) { batchRows = null; Q('#lgcmp').textContent = 'Compare with other ligand reports'; draw(); return; }
    try {
      const r = await o.api('/api/project/ligands/batch');
      batchRows = r.rows || [];
      Q('#lgcmp').textContent = 'This report only';
      sortKey = 'model'; up = true; draw();
    } catch (e) { Q('#lgwhat').textContent = `compare failed: ${e.message}`; }
  };
  // ------------------------------------------------------------------ one ligand
  const DEF = D.definitions || {};
  const kvRow = (label, v, d, def) => `<tr><td>${esc(label)}${def ? `<div class="d">${esc(def)}</div>` : ''}</td><td>${typeof v === 'number' ? num(v, d) : esc(v ?? 'not available')}</td></tr>`;
  function choose(r) {
    cur = r; draw();
    if (batchRows && r.job && r.job !== j.name) { Q('#lgdet').innerHTML = `<div class="panel"><p>${chip(r.verdict)} <b>${esc(r.ligand)}</b> of ${esc(r.job)}: <button type="button" class="btn quiet" id="lgopen">open that report</button></p><ul class="lg-why">${(r.reasons || []).map(w => `<li>${esc(w)}</li>`).join('')}${(r.concerns || []).map(w => `<li class="lg-warn">${esc(w)}</li>`).join('')}</ul></div>`; Q('#lgopen').onclick = () => o.open(r.job); return; }
    const f = figOf(r), g = r.geometry || {};
    const neg = (r.verdict !== 'supported' ? r.reasons || [] : []).concat(r.concerns || []);
    Q('#lgdet').innerHTML = `<div class="lg-det">
      <div class="panel"><h3>${esc(r.ligand)} ${chip(r.verdict)} <span class="muted">${esc(r.model)}</span></h3>
        ${neg.length ? `<p><b>Against it</b></p><ul class="lg-why">${neg.map(w => `<li class="lg-bad">${esc(w)}</li>`).join('')}</ul>` : '<p class="lg-note">No rule failed and no concern listed.</p>'}
        ${r.verdict === 'supported' ? `<p><b>For it</b></p><ul class="lg-why">${(r.reasons || []).map(w => `<li>${esc(w)}</li>`).join('')}</ul>` : ''}
        ${f ? `<img class="fig" src="${o.file(f.path)}" alt="the map and the omit residual about ${esc(r.ligand)}">
        <p class="lg-note">Top: the map within ${esc(r.picture_zone_a ?? 2.5)} Å of the ligand's atoms at the contour ${esc(r.contour)} (${esc(r.contour_source)}; dotted: twice it), along its three axes; atoms outside the density show as such. Bottom: the density no other atom explains (the half maps' mean minus the model of every other atom), in the whole slab, not cut to the ligand: green above +${num(r.picture_level_sd, 1)} noise sd, red below −${num(r.picture_level_sd, 1)} (3 sd, or a quarter of the protein's own density when that is higher).</p>` : '<p class="lg-note">no picture</p>'}
        <p><button type="button" class="btn quiet" id="lg3d">Open the pocket in 3D</button></p><div class="lg-view" id="lghost" hidden></div></div>
      <div class="panel"><h3>The numbers</h3><table class="lg-kv">
        ${kvRow('Local resolution at the ligand (Å)', r.local_res_ligand_a, 2, DEF.local_res + (r.local_res_source ? ` · ${r.local_res_source}` : ''))}
        ${kvRow('Local resolution, pocket (Å)', r.local_res_pocket_a, 2)}
        ${kvRow('Pocket FSC 0.143 (Å)', r.pocket_fsc_a, 2, DEF.pocket_fsc)}
        ${kvRow('Q-score', r.q, 3, DEF.q)}${kvRow('Q expected', r.q_expected, 3, DEF.q_expected)}${kvRow('Q of the pocket residues (median)', r.q_pocket, 3)}
        ${kvRow('CC_mask', r.cc, 3, DEF.cc)}${kvRow('CC_mask of the pocket residues (median)', r.cc_pocket, 3)}
        ${kvRow('B / pocket B (Å²)', r.b != null ? `${num(r.b, 0)} / ${num(r.b_pocket, 0)}` : null)}
        ${kvRow('Atoms inside the contour', r.inclusion, 2, DEF.inclusion)}${kvRow('Pocket atoms inside the contour', r.inclusion_pocket, 2)}
        ${kvRow('Map density ratio', r.density_ratio, 2, DEF.density_ratio)}
        ${kvRow('Omit z', r.omit_z, 1, DEF.omit_z)}${kvRow('Protein z (same units)', r.protein_z, 1)}${kvRow('Omit ratio', r.omit_ratio, 2, DEF.omit_ratio)}
        ${kvRow('Half r', r.half_r, 2, DEF.half_r)}${kvRow('Omit CC', r.omit_cc, 2, DEF.omit_cc)}${kvRow('Residual with the ligand (sd)', r.residual_z, 1, DEF.residual_z)}
        ${kvRow('Pose test: turned poses as good', r.pose_share, 2, DEF.pose_share + (r.pose_n ? ` (${r.pose_n} turns; their Q ${num(r.pose_q_mean)} ± ${num(r.pose_q_sd)})` : ''))}
        ${kvRow('Geometry', g.dictionary ? `bonds ${num(g.bond_rmsd, 3)} Å, angles ${num(g.angle_rmsd, 1)}°` : 'no dictionary', null, r.dictionary_source)}
        ${g.chirality_inverted && g.chirality_inverted.length ? kvRow('Chirality inverted at', g.chirality_inverted.join(', ')) : ''}
        ${kvRow('Close contacts', r.clashes, 0)}${(r.clash_list || []).slice(0, 6).map(c => kvRow(`  ${c.ligand_atom} – ${c.other}`, `${num(c.distance)} Å`)).join('')}
        ${(r.covalent_links || []).length ? kvRow('Covalent links', r.covalent_links.join('; ')) : ''}
        ${kvRow('Pocket residues', (r.pocket_residues || []).length)}
      </table><p class="lg-note">Source: ${esc(fj.path)} (this job's ligands.json); map ${esc(r.map)}.</p>
      <details><summary>Atoms (${(r.atoms || []).length})</summary><table class="lg-t"><thead><tr><th class="l">atom</th><th>Q</th><th>omit z</th><th>map</th><th>inside</th><th>B</th><th>local res.</th></tr></thead><tbody>
        ${(r.atoms || []).map(a => `<tr><td class="l">${esc(a.atom)}</td><td>${num(a.q)}</td><td class="${a.omit_z < 1.5 ? 'lg-bad' : ''}">${num(a.omit_z, 1)}</td><td>${num(a.value, 3)}</td><td>${a.inside ? 'yes' : '<span class="lg-bad">no</span>'}</td><td>${num(a.b, 0)}</td><td>${num(a.local_res, 2)}</td></tr>`).join('')}
      </tbody></table></details></div></div>`;
    Q('#lg3d').onclick = () => open3d(r);
  }
  async function open3d(r) {
    const host = Q('#lghost'); host.hidden = false;
    const mp = files.get(base(r.pocket_map)), tp = mp && files.get(base(r.pocket_map).replace(/\.mrc$/, '_trace.json'));
    if (!mp || !o.openViewer) { host.innerHTML = '<p class="muted">no pocket map in this job</p>'; return; }
    await o.openViewer(host, j, [{path: mp.path}]);
    for (let k = 0; k < 200 && !(o.getViewer() && o.getViewer().head); k++) await new Promise(res => setTimeout(res, 100));
    const vw = o.getViewer(), canvas = host.querySelector('canvas');
    if (!vw || !vw.head || !canvas) return;
    const slider = host.querySelector('#v3l');
    const H = vw.head;
    if (slider && H.max > H.min && typeof r.contour === 'number') {
      slider.value = Math.max(0, Math.min(1000, Math.round(1000 * (r.contour - H.min) / (H.max - H.min)))); slider.dispatchEvent(new Event('input', {bubbles: true}));
    }
    if (tp && window.CelerisModelView) {
      try {
        const trace = await (await fetch(o.file(tp.path))).json();
        const ov = window.CelerisModelView.attach(vw, canvas, trace, {});
        const keys = trace.residues.key, ri = keys.findIndex(k => { const [c, n, nm] = k.split(':'); return `${c}:${nm}:${n}` === r.ligand; });
        if (ri >= 0) {
          const near = new Set(r.pocket_residues || []);
          ov.editResidues([ri].concat(keys.map((k, i) => { const [c, n, nm] = k.split(':'); return near.has(`${c}:${n}:${nm}`) ? i : -1; }).filter(i => i >= 0)));
          ov.focus(ri, {span_a: 26});
        }
      } catch (e) { console.warn('ligand 3D', e); }
    }
  }
  draw();
  const first = rows.find(r => r.verdict !== 'supported') || rows[0];
  if (first) choose(first);
}
window.CelerisLigands = {mount};
})();
