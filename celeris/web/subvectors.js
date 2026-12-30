// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Sub-particles form: the centres of the part to cut out (localized reconstruction). "Pick on the map…" opens the map
// of the refinement (or of the Map input) in the 3D viewer; every click (without dragging) on the surface - or on the
// section plane - adds a point, listed with its distance from the box centre. "Use these points" writes them into the
// field as "x, y, z; ..." in Å from the map's corner (voxel i at i x pixel size, as ChimeraX shows a map at the
// origin), which subparticles.parse_vectors reads (origin "corner"); the job moves a point near a symmetry axis onto it.
function subVectorsForm() {
  const el = $('#f_vectors');
  if (!el || el.dataset.subv) return;
  el.dataset.subv = '1';
  const bar = document.createElement('div');
  bar.className = 'row';
  bar.style.cssText = 'gap:6px;margin-top:6px;flex-wrap:wrap';
  bar.innerHTML = `<button type="button" id="svpick">Pick on the map…</button>
    <button type="button" class="quiet" id="svmask">Centre of the mask</button>`;
  el.closest('div').insertBefore(bar, el.closest('div').querySelector('.help'));
  $('#svmask').onclick = () => { el.value = 'mask'; };
  $('#svpick').onclick = () => subVectorsDialog(el);
}

async function subVectorsDialog(el) {
  const first = id => $(id) && String($(id).value).split(/[\s,;]+/)[0];
  const ref = first('#in_map') || first('#in_poses');
  if (!ref) { alert('Choose the refinement (or the map) first.'); return; }
  let d = $('#svdlg');
  if (!d) {
    d = document.createElement('dialog'); d.className = 'pdlg'; d.id = 'svdlg'; d.setAttribute('aria-labelledby', 'svdlgt');
    d.innerHTML = `<div class="pdh"><h2 id="svdlgt">Sub-particle centres: click the map</h2><button class="quiet" id="svdlgx" aria-label="close">✕</button></div>
      <div class="pdb" style="display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:12px">
        <canvas id="svcv" style="width:100%;height:min(62vh,560px);background:#000;border-radius:6px;touch-action:none"></canvas>
        <div style="display:flex;flex-direction:column;gap:10px">
          <div class="muted" style="font-size:12.5px">Drag to turn the map, shift-drag to move it, wheel to zoom. Each click
            on the surface (or the section) adds a centre: one per part (a vertex, a capsomer). A centre within a few
            degrees of a symmetry axis is moved onto it by the job; the symmetry copies are made by the job.</div>
          <div><label for="svl">Level</label><input type="range" id="svl" min="0" max="1000" value="500"></div>
          <div><label for="svc">Cut</label><select id="svc"><option value="surface">whole map</option><option value="cut">cut open</option><option value="section">section</option></select>
            <input type="range" id="svk" min="-1000" max="1000" value="0" aria-label="depth of the cut" style="margin-top:6px"></div>
          <div id="svi" class="muted" style="font-size:12.5px">${window.skeleton ? skeleton('Loading', 'lines') : 'loading…'}</div>
          <ol id="svlist" style="margin:0;padding-left:18px;font-size:12.5px"></ol>
          <div class="row" style="gap:6px"><button class="go" id="svok" disabled>Use these points</button><button class="quiet" id="svclr">Clear</button></div>
        </div></div>`;
    document.body.appendChild(d);
    $('#svdlgx').onclick = () => d.close();
  }
  d.showModal();
  let viewer;
  try { viewer = CelerisVolume.create($('#svcv'), {bg: '#000000'}); }
  catch (e) { $('#svi').textContent = e.message; return; }
  const pts = [];
  let head = null, centre = null;
  d.addEventListener('close', () => viewer.dispose(), {once: true});
  const draw = () => {
    $('#svlist').innerHTML = pts.map(p => {
      const r = centre ? Math.hypot(p[0] - centre, p[1] - centre, p[2] - centre) : null;
      return `<li>${p.join(', ')} Å${r != null ? ` <span class="muted">(${r.toFixed(0)} Å out)</span>` : ''}</li>`;
    }).join('');
    $('#svok').disabled = !pts.length;
  };
  try {
    const mj = await api('/api/project/job?job=' + encodeURIComponent(ref));
    const pick = re => (mj.files || []).find(f => re.test(f.path.split('/').pop()));
    const map = pick(/^(j\d+_)?map_nomask\.mrc$/) || pick(/^(j\d+_)?map\.mrc$/) || pick(/(^|_)map_nomask\.mrc$/) || pick(/(^|_)map\.mrc$/) || pick(/\.mrc$/);
    if (!map) throw new Error('no map found for ' + ref + ' (give the Map input)');
    head = await viewer.load(withProject(`/api/project/volume?path=${encodeURIComponent(map.path)}&size=192`));
    if (!head) return;                 // (the view was disposed or lost its context while the map came)
    const setLv = () => viewer.setLevel(head.min + (head.max - head.min) * $('#svl').value / 1000);
    $('#svl').value = Math.round(1000 * (head.level - head.min) / (head.max - head.min)); setLv();
    $('#svl').oninput = setLv;
    const cut = () => viewer.setCut($('#svc').value, $('#svk').value / 1000);
    $('#svc').onchange = cut; $('#svk').oninput = cut;
    const n = +(head.box_file || head.box), ap = +head.apix_file;
    centre = Math.floor(n / 2) * ap;
    $('#svi').textContent = `${map.path.split('/').pop()} · ${head.box} px at ${ap.toFixed(3)} Å`;
  } catch (e) { $('#svi').textContent = e.message; return; }
  const cv = $('#svcv');
  let down = null;
  cv.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  cv.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4 || e.shiftKey) return;
    const p = viewer.pick(e.clientX, e.clientY);
    if (!p) { $('#svi').textContent = 'no density under the pointer: click the surface'; return; }
    pts.push(p.vox.map(v => Math.round(v * p.apix * 10) / 10));
    draw();
  });
  const prev = String(el.value || '').split(';').map(s => s.trim().split(/[\s,]+/).map(Number)).filter(a => a.length === 3 && a.every(isFinite));
  prev.forEach(p => pts.push(p)); draw();
  $('#svclr').onclick = () => { pts.length = 0; draw(); };
  $('#svok').onclick = () => { if (pts.length) { el.value = pts.map(p => p.join(', ')).join('; '); d.close(); } };
}
