// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// LocalRefine form: the fulcrum (rotation centre) of the focused region. Buttons next to the field set it to the
// focus mask's centre or the box centre; "Pick on the map…" opens the focus mask's map (the mask as a shell) in the 3D
// viewer, where a click (without dragging) on the surface - or on the section plane - takes that point. The field then
// holds "x, y, z" in Å from the map's corner (voxel i at i x pixel size, as ChimeraX shows a map at the origin), which
// subtract.parse_fulcrum reads.
function fulcrumForm() {
  const el = $('#f_fulcrum');
  if (!el || el.dataset.fulcrum) return;
  el.dataset.fulcrum = '1';
  const bar = document.createElement('div');
  bar.className = 'row';
  bar.style.cssText = 'gap:6px;margin-top:6px;flex-wrap:wrap';
  bar.innerHTML = `<button type="button" class="quiet" data-fv="mask">Mask centre</button>
    <button type="button" class="quiet" data-fv="box">Box centre</button>
    <button type="button" id="fpick">Pick on the map…</button>`;
  el.closest('div').insertBefore(bar, el.closest('div').querySelector('.help'));
  bar.querySelectorAll('[data-fv]').forEach(b => b.onclick = () => { el.value = b.dataset.fv; });
  $('#fpick').onclick = () => fulcrumDialog(el);
}

// opts (other forms: VolumeTools' centre point, mapshift.js): {path, maskPath} = the map (and mask) files to show instead
// of the focus mask's map, title, onPick(xyz) instead of writing el
async function fulcrumDialog(el, opts = {}) {
  const mk = opts.path ? null : $('#in_mask') && String($('#in_mask').value).split(/[\s,;]+/)[0];
  if (!mk && !opts.path) { alert('Choose the focus mask first.'); return; }
  let d = $('#fdlg');
  if (!d) {
    d = document.createElement('dialog'); d.className = 'pdlg'; d.id = 'fdlg'; d.setAttribute('aria-labelledby', 'fdlgt');
    d.innerHTML = `<div class="pdh"><h2 id="fdlgt">Fulcrum: click the map</h2><button class="quiet" id="fdlgx" aria-label="close">✕</button></div>
      <div class="pdb" style="display:grid;grid-template-columns:minmax(0,1fr) 240px;gap:12px">
        <canvas id="fcv" style="width:100%;height:min(62vh,560px);background:#000;border-radius:6px;touch-action:none"></canvas>
        <div style="display:flex;flex-direction:column;gap:10px">
          <div class="muted" style="font-size:12.5px">Drag to turn the map, shift-drag to move it, wheel to zoom. Click the
            surface (or the section) to put the fulcrum there. The focus mask is the yellow shell.</div>
          <div><label for="fcl">Level</label><input type="range" id="fcl" min="0" max="1000" value="500"></div>
          <div><label for="fcc">Cut</label><select id="fcc"><option value="surface">whole map</option><option value="cut">cut open</option><option value="section">section</option></select>
            <input type="range" id="fck" min="-1000" max="1000" value="0" aria-label="depth of the cut" style="margin-top:6px"></div>
          <div id="fci" class="muted" style="font-size:12.5px">${window.skeleton ? skeleton('Loading', 'lines') : 'loading…'}</div>
          <div class="row" style="gap:6px"><button class="go" id="fcok" disabled>Use this point</button><button class="quiet" id="fcm">Mask centre</button></div>
        </div></div>`;
    document.body.appendChild(d);
    $('#fdlgx').onclick = () => d.close();
  }
  $('#fdlgt').textContent = opts.title || 'Fulcrum: click the map';
  $('#fcm').hidden = !!opts.path;
  d.showModal();
  let viewer;
  try { viewer = CelerisVolume.create($('#fcv'), {bg: '#000000'}); }
  catch (e) { $('#fci').textContent = e.message; return; }
  let picked = null, head = null;
  d.addEventListener('close', () => viewer.dispose(), {once: true});
  try {
    let maskFile, map;
    if (opts.path) { map = {path: opts.path}; maskFile = opts.maskPath ? {path: opts.maskPath} : null; }
    else {
      const mj = await api('/api/project/job?job=' + encodeURIComponent(mk));
      maskFile = (mj.files || []).find(f => /(^|_)mask\.mrc$/.test(f.path.split('/').pop()));
      const src = mj.params && mj.params.map != null ? await api('/api/project/job?job=' + encodeURIComponent(mj.params.map)) : null;
      const pick = re => src && (src.files || []).find(f => re.test(f.path.split('/').pop()));
      map = pick(/(^|_)map_nomask\.mrc$/) || pick(/(^|_)map\.mrc$/) || pick(/\.mrc$/) || maskFile;
    }
    if (!map) throw new Error('no map found for the mask job');
    head = await viewer.load(withProject(`/api/project/volume?path=${encodeURIComponent(map.path)}&size=192${maskFile && map !== maskFile ? '&mask=' + encodeURIComponent(maskFile.path) : ''}`));
    if (!head) return;                 // (the view was disposed or lost its context while the map came)
    viewer.setMask(true);
    const setLv = () => viewer.setLevel(head.min + (head.max - head.min) * $('#fcl').value / 1000);
    $('#fcl').value = Math.round(1000 * (head.level - head.min) / (head.max - head.min)); setLv();
    $('#fcl').oninput = setLv;
    const cut = () => viewer.setCut($('#fcc').value, $('#fck').value / 1000);
    $('#fcc').onchange = cut; $('#fck').oninput = cut;
    $('#fci').textContent = `${map.path.split('/').pop()} · ${head.box} px at ${(+head.apix_file).toFixed(3)} Å`;
  } catch (e) { $('#fci').textContent = e.message; return; }
  let down = null;
  const cv = $('#fcv');
  cv.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  cv.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4 || e.shiftKey) return;
    const p = viewer.pick(e.clientX, e.clientY);
    if (!p) { $('#fci').textContent = 'no density under the pointer: click the surface'; return; }
    picked = p.vox.map(v => Math.round(v * p.apix * 10) / 10);
    $('#fci').textContent = `x, y, z = ${picked.join(', ')} Å from the map's corner (voxel ${p.vox.map(v => v.toFixed(1)).join(', ')})`;
    $('#fcok').disabled = false;
  });
  $('#fcok').onclick = () => { if (picked) { if (opts.onPick) opts.onPick(picked); else el.value = picked.join(', '); d.close(); } };
  $('#fcm').onclick = () => { el.value = 'mask'; d.close(); };
}
