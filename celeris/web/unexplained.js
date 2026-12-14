// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Find unexplained density job's page (unexplained.py): the blobs of the map minus the scaled model map, one row each
// (rank, class, volume, mass, z, the two half maps' confirmation, nearest residues), sortable and filtered by class and by
// "reproducible only"; above them the z map with the model (modelview.js over the 3D viewer), and a click on a blob centres
// the view on it. Files: the difference maps, the label map, the CSV and the ChimeraX script.
//   CelerisUnexplained.mount(el, {job, file, openViewer, getViewer, open})
(function () {
'use strict';
const STYLE = `
.ux-bar { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; margin-bottom: 8px; font-size: 12.5px; }
.ux-chip { display: inline-flex; align-items: center; gap: 5px; border: 1px solid var(--line); border-radius: 999px; padding: 1px 9px; font-size: 12px; cursor: pointer; }
.ux-chip.on { border-color: var(--ink2); }
.ux-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
.ux-tw { overflow: auto; max-height: 52vh; }
.ux-t { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.ux-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 5px; border-bottom: 1px solid var(--line); white-space: nowrap; cursor: pointer; user-select: none; position: sticky; top: 0; background: var(--panel, var(--bg)); }
.ux-t th.s::after { content: ' ▾'; } .ux-t th.s.up::after { content: ' ▴'; }
.ux-t td { text-align: right; padding: 3px 5px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.ux-t th.l, .ux-t td.l { text-align: left; }
.ux-t tbody tr { cursor: pointer; } .ux-t tbody tr.ux-cur { outline: 2px solid var(--ink2); outline-offset: -2px; }
.ux-t tr.ux-off td { color: var(--ink3); }
.ux-note { color: var(--ink3); font-size: 12px; }
.ux-warn { color: #b86e00; }
.ux-view { position: relative; }
/* the reading order: the z map with the model (the hero, the window's height) beside the
   blob table, which scrolls on its own; one column on a narrow page. The viewer opens with its inspector folded
   (v3-panel-closed: Rendering opens it) - hiding .ctl left its 400 px column empty and the threshold unreachable. */
.ux-grid { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--gap, 12px); align-items: start; }
.ux-grid > .panel { min-width: 0; margin: 0; }
.ux-side { display: flex; flex-direction: column; min-height: 0; }
.ux-side .ux-tw { flex: 1 1 auto; min-height: 8rem; max-height: none; }
.ux-src { font-size: 12px; color: var(--ink3); margin-top: 6px; } .ux-src > summary { cursor: pointer; width: max-content; }
.ux-view .v3.v3-panel-closed, .ux-view .v3.v3-inspector-workspace:not(.mr-disp) { height: max(24rem, calc(var(--hero-h, 82dvh) - 64px)) !important; }
@container jp (min-width: 56rem) {
  .ux-grid { grid-template-columns: minmax(0, 1fr) clamp(24rem, 36cqi, 46rem); }
  .ux-side { height: var(--hero-h, 82dvh); }
  .ux-side .ux-tw { max-height: none; }
}
`;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const num = (v, d = 1) => typeof v === 'number' && isFinite(v) ? v.toFixed(d) : '–';
const base = p => String(p || '').split('/').pop().replace(/^j\d+_/, '');
const COLS = [
  ['rank', 'Rank', 0, 'rank among the counted blobs, by integrated z (reproducible ones where the half maps tested them; without half maps none is tested)', b => b.rank ?? 1e9],
  ['class', 'Class', null, 'side chain / misfit, ligand, elongated, large; edge and solvent are flagged, not counted', b => b.class],
  ['volume_a3', 'Volume Å³', 0, 'voxels above the blob threshold', b => b.volume_a3],
  ['mass_kda', 'Mass kDa', 1, 'integrated difference over the scaled model map\'s density per Da', b => b.mass_kda],
  ['median_distance_a', 'Away Å', 1, 'median distance of the blob from the nearest model atom (large blobs: >= {away} Å a missing piece)', b => b.median_distance_a],
  ['far_share', 'Far', 2, 'share of the blob more than 6 Å from any model atom', b => b.far_share],
  ['peak_z', 'Peak z', 1, 'highest z in the blob (difference over the local noise)', b => b.peak_z],
  ['integrated_z', 'Integrated z', 0, 'sum of z × voxel volume: the ranking score', b => b.integrated_z],
  ['cv_z1', 'cv z 1', 1, 'half 1 finds the blob, half 2 confirms it: half 2\'s mean over it in sd of such means at random places', b => b.cv_z1],
  ['cv_z2', 'cv z 2', 1, 'half 2 finds it, half 1 confirms it', b => b.cv_z2],
  ['shape', 'Shape', null, 'principal axes: elongated / planar / globular', b => b.shape],
  ['gap_a', 'Gap Å', 1, 'nearest blob voxel to a model atom', b => b.gap_a],
  ['residues', 'Nearest residues', null, 'residues with atoms within 4.5 Å of the blob', b => (b.residues || []).join(', ')],
];

async function mount(st, o) {
  if (!document.getElementById('ux-style')) {
    const s = document.createElement('style'); s.id = 'ux-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job;
  const files = new Map((j.files || []).map(f => [base(f.path), f]));
  const fj = files.get('blobs.json');
  st.className = 'stage';
  if (!fj) { st.innerHTML = '<div class="launch">no blobs.json in this job</div>'; return; }
  st.innerHTML = '<div class="launch">loading the blobs…</div>';
  let D;
  try { D = await (await fetch(o.file(fj.path))).json(); } catch (e) { st.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return; }
  if (!document.contains(st)) return;
  const B = D.blobs || [], C = D.classes || {}, S = D.stats || {};
  let onlyRep = true, sortKey = 'rank', up = true, cur = null, ov = null;
  const show = new Set(Object.keys(C));
  const link = n => files.get(n) ? `<a class="btn quiet" href="${o.file(files.get(n).path)}" download>${esc(n)}</a>` : '';
  st.innerHTML = `<div class="ux-grid">
    <div class="panel"><div class="ux-view" id="uxhost"></div>
      <p class="ux-note">The difference map in units of the noise (difference_z.mrc) with the model. Click a blob in the table to centre the view on it.</p></div>
    <div class="panel ux-side"><div class="ux-bar">
        <label><input type="checkbox" id="uxrep" checked> ${B.some(b => b.rank != null && b.reproducible == null) ? 'counted only (not tested: no half maps)' : 'reproducible and counted only'}</label>
        ${Object.keys(C).map(k => `<span class="ux-chip on" data-c="${esc(k)}"><span class="ux-dot" style="background:${esc(C[k])}"></span>${esc(k)} <b>${B.filter(b => b.class === k).length}</b></span>`).join('')}
        <span style="flex:1"></span>${link('blobs.csv')}${link('unexplained.cxc')}${link('difference.mrc')}${link('difference_z.mrc')}${link('blob_labels.mrc')}
      </div>
      ${(D.warnings || []).filter(w => !((j.summary || {}).warnings || []).includes(w)).map(w => `<p class="ux-warn">⚠ ${esc(w)}</p>`).join('')}
      <div class="ux-tw"><table class="ux-t" id="uxtab"><thead></thead><tbody></tbody></table></div>
      <div id="uxdet" class="ux-note"></div>
      <details class="ux-src"><summary>How the blobs were found</summary>${esc(S.difference_of || '')} minus the model map scaled per band (${esc((S.scale_bands || []).join(', '))}) at ${num(S.resolution_a, 2)} Å${S.local_filter ? ', low-passed to the local resolution' : ''}; noise: ${esc(S.noise || '')}. Blobs: z ≥ ${esc(D.settings?.z_threshold)} and ≥ ${esc(D.settings?.level)} × the reference level ${esc(S.reference_level)} (half the scaled model map's median at its atoms); reproducible when each half map finds the blob and the other half confirms it (cv z ≥ ${esc(D.settings?.cv_z)}). Source: ${esc(fj.path)}.</details></div></div>`;
  const Q = s => st.querySelector(s);
  function draw() {
    Q('#uxtab thead').innerHTML = '<tr>' + COLS.map(([k, l, , t]) => `<th data-k="${k}" title="${esc(t.replace('{away}', D.settings?.away_a ?? 3.5))}" class="${['class', 'shape', 'residues'].includes(k) ? 'l' : ''}${k === sortKey ? ' s' + (up ? ' up' : '') : ''}">${esc(l)}</th>`).join('') + '</tr>';
    Q('#uxtab thead').querySelectorAll('th').forEach(th => th.onclick = () => { if (sortKey === th.dataset.k) up = !up; else { sortKey = th.dataset.k; up = ['rank', 'class', 'gap_a'].includes(sortKey); } draw(); });
    const g = COLS.find(c => c[0] === sortKey)[4];
    const list = B.filter(b => show.has(b.class) && (!onlyRep || b.rank != null));
    list.sort((a, b) => { const x = g(a), y = g(b); const c = typeof x === 'string' ? String(x).localeCompare(String(y)) : (x ?? -1e9) - (y ?? -1e9); return up ? c : -c; });
    Q('#uxtab tbody').innerHTML = list.map(b => `<tr data-id="${b.id}" class="${b === cur ? 'ux-cur' : ''}${b.rank == null ? ' ux-off' : ''}">${COLS.map(([k, , d, , gg]) => {
      if (k === 'class') return `<td class="l"><span class="ux-dot" style="background:${esc(C[b.class] || '#999')}"></span> ${esc(b.class)}${b.like ? ` (${esc(b.like)})` : ''}</td>`;
      const v = gg(b);
      if (d === null) return `<td class="l">${esc(v)}</td>`;
      if (k === 'rank') return `<td>${b.rank ?? '–'}</td>`;
      return `<td>${num(v, d)}</td>`;
    }).join('')}</tr>`).join('') || `<tr><td class="l" colspan="${COLS.length}">no blob ${onlyRep ? 'reproduced by both half maps' : ''} in these classes</td></tr>`;
    Q('#uxtab tbody').querySelectorAll('tr[data-id]').forEach(tr => tr.onclick = () => choose(B.find(b => b.id === +tr.dataset.id)));
  }
  function choose(b) {
    cur = b; draw();
    Q('#uxdet').innerHTML = `<b>Blob ${b.id}</b> ${esc(b.class)}: ${esc(b.why || '')}. Centroid ${esc((b.centroid || []).join(', '))} Å; axes ${esc((b.axes_a || []).join(' × '))} Å; mass ${num(b.mass_kda, 1)} kDa integrated (${num(b.mass_volume_kda, 1)} kDa from its volume at the reference level), ${num(100 * (b.far_share ?? 0), 0)} % more than 6 Å from the model; halves' mean z ${num(b.half1_z)} / ${num(b.half2_z)}, r ${num(b.half_r, 2)}; burial ${num(b.burial, 2)}; nearest atom ${esc(b.nearest_atom)} (${num(b.gap_a)} Å).`;
    if (ov && (b.site_vox || b.centroid_vox)) ov.centreAt(b.site_vox || b.centroid_vox, {span_a: Math.max(20, Math.min(120, 1.6 * (b.axes_a || [20])[0]))});
  }
  Q('#uxrep').onchange = e => { onlyRep = e.target.checked; draw(); };
  st.querySelectorAll('.ux-chip').forEach(c => c.onclick = () => { const k = c.dataset.c; if (show.has(k)) show.delete(k); else show.add(k); c.classList.toggle('on', show.has(k)); draw(); });
  draw();
  // the z map with the model
  const zf = files.get('difference_z.mrc'), tf = files.get('model_trace.json'), host = Q('#uxhost');
  if (zf && o.openViewer) {
    try {
      await o.openViewer(host, j, [{path: zf.path}]);
      const v3 = host.querySelector('.v3');          // folded inspector: the map at the hero's width, Rendering opens it
      if (v3) { v3.classList.add('v3-panel-closed'); const t = v3.querySelector('.v3visual-toggle'); if (t) t.setAttribute('aria-expanded', 'false'); }
      for (let k = 0; k < 200 && !(o.getViewer() && o.getViewer().head); k++) await new Promise(res => setTimeout(res, 100));
      const vw = o.getViewer(), canvas = host.querySelector('canvas');
      const H = vw && vw.head, slider = host.querySelector('#v3l'), lev = D.settings?.z_threshold ?? 3;
      if (slider && H && H.max > H.min) { slider.value = Math.max(0, Math.min(1000, Math.round(1000 * (lev - H.min) / (H.max - H.min)))); slider.dispatchEvent(new Event('input', {bubbles: true})); }
      if (vw && canvas && tf && window.CelerisModelView) {
        const trace = await (await fetch(o.file(tf.path))).json();
        ov = window.CelerisModelView.attach(vw, canvas, trace, {});
      }
    } catch (e) { host.innerHTML = `<p class="ux-note">3D view not available (${esc(e.message)})</p>`; }
  } else host.innerHTML = '<p class="ux-note">no difference map in this job</p>';
  const first = B.find(b => b.rank === 1);
  if (first) choose(first);
}
window.CelerisUnexplained = {mount};
})();
