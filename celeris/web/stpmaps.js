// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 4 of studio.js: the maps and chains (pageMaps(page), run by studio.js) - a map's panel, a model's
// chain rows and surfaces, per-object finishes and the tool tabs.
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageMaps = function (page) {
  'use strict';
  const {withProject, $, esc, hex6, clone, CMD, status, S, resolved, nameOf, qw, specFor, noCommand, renderColours,
    renderSettings} = page;
  // ---------------------------------------------------------------- a map's panel
  // Every map setting of the dashboard's 3D view, per map (viewspec MAP_OWN): the threshold (slider and boxes in
  // map units and in sigma, live while dragged, over the map's histogram with its suggested levels), style and
  // transparency, colour or colouring (local resolution, the model, a second map) with its range and colours, the zone
  // about residues, dust, smoothing, load size, cut and section, the solvent mask, the box's outline and a display-only
  // sharpening / low-pass. The first visible map is drawn as set; the others are meshes over it (with a model).
  const MAP_BY = [['single', 'One colour'], ['localres', 'Local resolution'], ['model', 'The model (nearest atom; a zone)'], ['map', 'Another map\'s values'],
    ['radial', 'Distance from a centre (radial)'], ['cylindrical', 'Distance from an axis (cylindrical)'], ['height', 'Height along an axis'], ['electrostatic', 'The models\' electrostatic potential']];
  const MP = window.CelerisStudioMaps || null, FT = window.CelerisStudioFit || null;      // (studiomaps.js, studiofit.js)
  function mapPanel(box, o, sel) {
    const k = page.selObj, r = resolved(), f = r && r.frame, drawn = !!(f && f.kind === 'map' && f.object === k);
    // (σ: the map file's standard deviation, a level in σ counted from the file's mean - ChimeraX's sdLevel)
    const st = S.mapStats ? S.mapStats(k) : null, rms = st ? st.rms : 0, mu = st && Number.isFinite(+st.mean) ? +st.mean : 0;
    const sigOf = v => rms ? (v - mu) / rms : null;
    const L = o.level, mode = L === 'default' || L == null ? 'default' : typeof L === 'number' ? 'abs' : 'sigma';
    const lv = st ? (mode === 'abs' ? L : mode === 'sigma' ? (window.CelerisStudioScene.levelValue(L, rms, mu) ?? st.level) : st.level) : null;
    const fmt = x => x == null || !isFinite(x) ? '' : Math.abs(x) >= 100 ? x.toFixed(1) : Math.abs(x) >= 1 ? x.toFixed(3) : x.toPrecision(3);
    const others = page.spec.objects.map((e, i) => [e, i]).filter(([e, i]) => e.type === 'map' && i !== k);
    const by = o.color_by || 'single', cut = o.cut || null;
    const role = !o.visible ? 'hidden' : drawn ? 'drawn as set' : (r && (r.frame.overlays || []).some(x => x.object === k) ? 'a mesh over the first map' : 'not drawn');
    const filtered = !!(o.sharpen || o.lowpass || o.blur);
    box.innerHTML = `<div class="card"><h2>#${k + 1} ${esc(nameOf(k))}</h2>
      <div class="note">Map · ${esc(role)}${st && st.filter ? ' · display filter on' : ''}</div>
      <h3 class="sub">Threshold</h3>
      <canvas id="mhist" class="mhist" height="70" aria-label="histogram of the map's values; drag to set the threshold" title="the map's values (log counts); drag to set the threshold. Marks: the recommended level and 1, 3, 5 σ above the mean (σ: the map file's standard deviation)"></canvas>
      <input type="range" id="mlr" min="0" max="1000" step="1" value="${st && lv != null ? Math.round(1000 * (lv - st.min) / Math.max(st.max - st.min, 1e-12)) : 500}" style="width:100%" aria-label="threshold" ${st ? '' : 'disabled'}>
      <div class="row"><label for="mabs" style="min-width:0">Level</label><input id="mabs" type="number" step="any" value="${fmt(lv)}" style="width:78px;flex:none" aria-label="level in map units">
        <input id="msig" type="number" step="0.1" value="${st && rms && lv != null ? sigOf(lv).toFixed(2) : ''}" style="width:58px;flex:none" aria-label="level in sigma"><span class="muted">σ</span>
        <button class="quiet" id="mdef" title="the map's recommended level (its clean level, or its job's contour)" ${mode === 'default' ? 'disabled' : ''}>auto</button></div>
      <div class="note" id="mlvnote">${st ? `mean ${fmt(mu)}, sd ${fmt(rms)} (the map file's); range ${fmt(st.min)} .. ${fmt(st.max)}${mode === 'default' ? ' · recommended level' : ''}` : 'The map\'s values appear when it is drawn.'}</div>
      <h3 class="sub">Look</h3>
      <div class="row"><label for="osurf">Style</label>${sel('osurf', [['solid', 'solid surface'], ['transparent', 'transparent surface'], ['mesh', 'mesh']], o.surface || 'solid')}</div>
      <div class="row" ${o.surface === 'transparent' ? '' : 'hidden'}><label for="otr">Transparency</label><input type="range" id="otr" min="0" max="0.9" step="0.05" value="${o.transparency ?? 0.7}" style="flex:1"></div>
      <div class="row" ${o.surface === 'mesh' ? '' : 'hidden'} title="every layer of the mesh's lines, front and back, or only those on the surface you see (the scene's: Graphics, Mesh)"><label for="olayers">Mesh layers</label>${sel('olayers', [['all', 'all layers'], ['front', 'front layer only']], window.CelerisStudioScene.effective(page.spec).graphics.meshLayers || 'all')}</div>
      <div class="row stack"><label for="mby">Colour by</label>${sel('mby', MAP_BY, by)}</div>
      <div class="row" ${by === 'single' ? '' : 'hidden'}><label for="ocol">Colour</label><input type="color" id="ocol" value="${esc(hex6(o.color, '#3ccfe0'))}"></div>
      <div class="row" ${by === 'map' ? '' : 'hidden'}><label for="mcmap">Values of</label>${sel('mcmap', [['', others.length ? 'choose a map…' : 'add another map first'], ...others.map(([e, i]) => [String(i), `#${i + 1} ${nameOf(i)}`])],
        o.color_map ? String(others.findIndex(([e]) => JSON.stringify(e.source) === JSON.stringify(o.color_map)) >= 0 ? others.find(([e]) => JSON.stringify(e.source) === JSON.stringify(o.color_map))[1] : '') : '')}</div>
      <div class="row" ${by === 'model' ? '' : 'hidden'}><label for="mmr">Reach</label><input id="mmr" type="number" min="1" max="20" step="0.5" value="${o.model_radius || 5}" style="max-width:66px"><span class="muted">Å from an atom</span></div>
      ${MP ? MP.colourRows(o) : ''}
      <div ${by === 'localres' || by === 'map' || (MP && MP.owns(by)) ? '' : 'hidden'}>
        <div class="row"><label title="the colours' ends" style="min-width:0">Range${by === 'localres' || ['radial', 'cylindrical', 'height'].includes(by) ? ' (Å)' : by === 'electrostatic' ? ' (kT/e)' : ''}</label><input id="mlo" type="number" step="any" value="${o.color_range ? o.color_range[0] : ''}" placeholder="auto" style="width:62px;flex:none" aria-label="low end"><span class="muted">to</span>
          <input id="mhi" type="number" step="any" value="${o.color_range ? o.color_range[1] : ''}" placeholder="auto" style="width:62px;flex:none" aria-label="high end"><button class="quiet" id="mrng" ${o.color_range ? '' : 'disabled'}>auto</button></div>
        ${MP ? '' : `<div class="row"><label for="mcm">Colours</label>${sel('mcm', [['rdylbu', 'red-yellow-blue'], ['turbo', 'turbo']], o.colormap || 'rdylbu')}</div>`}
        <div class="note">${drawn ? 'Drawn on the surface of the shown map.' : 'Colours are drawn on the first visible map.'}${by === 'electrostatic' ? ' The models\' Coulombic potential 1.4 Å outside the surface at the drawn level (formal charges, dielectric 4r); made again when the level changes.' : ''}</div></div>
      <h3 class="sub">Where</h3>
      <div class="row"><label for="oz" title="Show the map only within a distance of some residues">Only near</label><input id="oz" placeholder="A:30-40" value="${esc(o.zone ? o.zone.select : '')}"><input id="ozr" type="number" min="0.5" max="30" step="0.5" value="${o.zone ? o.zone.radius : 3}" style="max-width:56px" aria-label="distance (Å)" title="distance (Å)"></div>
      <div class="row"><button id="ozset">Apply</button><button id="ozclr" ${o.zone ? '' : 'disabled'}>Whole map</button></div>
      <div class="row"><label for="mcut">Cut</label>${sel('mcut', [['surface', 'whole map'], ['cut', 'cut open'], ['section', 'section']], cut ? cut.mode : 'surface')}</div>
      <div class="row" ${cut ? '' : 'hidden'}><input type="range" id="mdepth" min="-1" max="1" step="0.01" value="${cut ? cut.depth : 0}" style="flex:1" aria-label="depth of the cut (back to front)" title="depth of the plane: left = back, right = front"></div>
      <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="mdust" ${o.dust ?? page.spec.dust ?? true ? 'checked' : ''}> Hide dust</label>
        <label class="muted" style="min-width:0"><input type="checkbox" id="mbox" ${o.box ? 'checked' : ''}> Box outline</label>
        <label class="muted" style="min-width:0" title="the refinement's solvent mask as a see-through shell (when its job has one)"><input type="checkbox" id="mmask" ${o.mask ? 'checked' : ''} ${f && drawn && !f.mask ? 'disabled' : ''}> Mask</label></div>
      <div class="row"><label for="msm">Smooth</label>${sel('msm', [['auto', 'automatic'], ['true', 'on (one voxel)'], ['false', 'off']], String(o.smooth ?? page.spec.smooth ?? 'auto'))}</div>
      <div class="row"><label for="msz" title="voxels across the particle's cube: finer is slower">Detail</label>${sel('msz', [['96', 'quick (96)'], ['160', 'fast (160)'], ['256', 'standard (256)'], ['384', 'full (384)']], String(o.size || page.spec.size || 256))}</div>
      <h3 class="sub">Display filter <span class="badge" title="These change only what is drawn: the map file stays as it is, and exports record the filter">display only</span></h3>
      ${MP ? MP.filterRows(o) : `<div class="row"><label for="mshp" title="B-factor applied to the shown map (Å²): negative sharpens, positive blurs">Sharpen B</label><input id="mshp" type="number" step="10" min="-1000" max="1000" value="${o.sharpen || ''}" placeholder="none" style="max-width:76px"><span class="muted">Å²</span></div>
      <div class="row"><label for="mlp" title="low-pass filter of the shown map at this resolution">Low-pass</label><input id="mlp" type="number" step="0.5" min="1" max="100" value="${o.lowpass || ''}" placeholder="none" style="max-width:76px"><span class="muted">Å</span></div>`}
      <div class="note" ${filtered ? '' : 'hidden'}>Shown ${[o.sharpen ? `with B ${o.sharpen} Å²` : '', o.blur ? `blurred by a ${o.blur} Å Gaussian` : '', o.lowpass ? `low-passed at ${o.lowpass} Å` : ''].filter(Boolean).join(' and ')}, for the view only; exported images and their records say so.</div>
      ${MP && drawn ? MP.toolRows(o, k, page.spec.objects.map((e, i) => (e.type === 'map' ? i : -1)).filter(i => i >= 0), nameOf, MP.segInfo(S.viewer)) : ''}
      ${finishRows(o)}</div>`;
    // the threshold: live while dragged (S.liveLevel: the viewer's level or the mesh again), one undo step when let go
    const setLevelUi = v => {
      if (!st) return;
      $('#mabs').value = fmt(v); $('#msig').value = rms ? sigOf(v).toFixed(2) : '';
      $('#mlr').value = Math.round(1000 * (v - st.min) / Math.max(st.max - st.min, 1e-12));
      drawHist(v);
    };
    const asLevel = v => mode === 'sigma' && rms ? {sigma: +sigOf(v).toFixed(3)} : +v.toPrecision(5);
    let dragFrom = null;
    const live = v => { if (dragFrom === null) dragFrom = clone(page.spec.objects[k].level); S.liveLevel(k, asLevel(v)); setLevelUi(v); };
    // (each runs its command: volume #N level ..., style, colorBy ... - the log shows it; the threshold's drag: one at its end)
    const V_ = `volume #${k + 1}`, run = (line, o) => page.command(line, o).catch(() => {});
    // (quiet: the look only - unless the map's colouring is made on its surface: the potential there, a distance's range
    // from the surface - then the full update, as a level typed in)
    const onSurface = () => ['electrostatic', 'radial', 'cylindrical', 'height'].includes(page.spec.objects[k] && page.spec.objects[k].color_by);
    const commit = v => { const lvl = asLevel(v), same = JSON.stringify(lvl) === JSON.stringify(dragFrom); dragFrom = null; if (same) return; run(typeof lvl === 'number' ? `${V_} level ${lvl}` : `${V_} sdLevel ${lvl.sigma}`, {quiet: !onSurface()}); };
    const fromSlider = () => st.min + (+$('#mlr').value / 1000) * (st.max - st.min);
    $('#mlr').oninput = () => live(fromSlider());
    $('#mlr').onchange = () => commit(fromSlider());
    $('#mabs').onchange = e => { const v = parseFloat(e.target.value); if (isFinite(v)) run(`${V_} level ${v}`); };
    $('#msig').onchange = e => { const v = parseFloat(e.target.value); if (isFinite(v)) run(`${V_} sdLevel ${v}`); };
    $('#mdef').onclick = () => run(`${V_} level default`);
    function drawHist(level) {
      const cv = $('#mhist'); if (!cv) return;
      const W = cv.clientWidth || 260, H = 70, dpr = window.devicePixelRatio || 1; cv.width = W * dpr; cv.height = H * dpr;
      const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
      const css = n => getComputedStyle(document.body).getPropertyValue(n).trim();
      if (!st) { g.fillStyle = css('--ink3'); g.font = '12px sans-serif'; g.fillText('drawn maps show their values here', 8, 38); return; }
      const h = st.hist, lg = Array.from(h, x => Math.log1p(x)), top = Math.max(...lg.slice(1), 1), bot = Math.min(...lg.slice(1).filter(x => x > 0), top) * 0.8;
      g.fillStyle = css('--ink3') || '#888'; g.globalAlpha = 0.55;
      for (let b = 1; b < 256; b++) { if (!h[b]) continue; const x = b / 255 * W, y = H - 4 - (H - 14) * (lg[b] - bot) / Math.max(top - bot, 1e-9); g.fillRect(x, y, Math.max(1, W / 255), H - 4 - y); }
      g.globalAlpha = 1;
      const X = v => (v - st.min) / Math.max(st.max - st.min, 1e-12) * W;
      g.strokeStyle = css('--ink3'); g.setLineDash([2, 3]); g.lineWidth = 1;
      for (const s of [1, 3, 5]) if (rms) { const x = X(mu + s * rms); if (x > 0 && x < W) { g.beginPath(); g.moveTo(x, 10); g.lineTo(x, H); g.stroke(); g.fillStyle = css('--ink3'); g.font = '10px sans-serif'; g.fillText(s + 'σ', x + 2, 9); } }
      g.setLineDash([]);
      const rec = st.contour != null ? st.contour : (st.levels && st.levels.clean);
      if (rec != null) { const x = X(rec); g.strokeStyle = css('--ink2'); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); }
      if (level != null) { const x = X(level); g.strokeStyle = css('--data'); g.lineWidth = 2; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); }
    }
    drawHist(lv);
    const hv = $('#mhist');
    const atX = e => { const b = hv.getBoundingClientRect(); return st.min + Math.min(1, Math.max(0, (e.clientX - b.left) / b.width)) * (st.max - st.min); };
    hv.onpointerdown = e => { if (!st) return; hv.setPointerCapture(e.pointerId); live(atX(e)); };
    hv.onpointermove = e => { if (st && dragFrom !== null && hv.hasPointerCapture(e.pointerId)) live(atX(e)); };
    hv.onpointerup = e => { if (st && dragFrom !== null) commit(atX(e)); };
    // the look
    // (the user's pick: ends a lost context's fallback to the mesh - volume.js surfacePicked)
    $('#osurf').onchange = e => { if (window.CelerisVolume && CelerisVolume.surfacePicked) CelerisVolume.surfacePicked(); run(`${V_} style ${e.target.value}`); };
    $('#otr').onchange = e => run(`${V_} transparency ${+e.target.value}`);
    $('#olayers').onchange = e => page.panelRun(`graphics meshLayers ${e.target.value}`, {quiet: true});
    $('#mby').onchange = e => {
      const v = e.target.value;
      if (v === 'map' && !o.color_map) { if (others.length === 1) run(`${V_} colorBy map colorMap #${others[0][1] + 1}`); else { renderSettingsWith(k, {by: 'map'}); } return; }
      if (MP && MP.owns(v)) { run(`${V_} color ${v}`); return; }
      run(`${V_} colorBy ${v}`);
    };
    $('#ocol').onchange = e => run(`${V_} color ${e.target.value}`);
    $('#mcmap').onchange = e => { const i = e.target.value; if (i !== '') run(`${V_} colorBy map colorMap #${+i + 1}`); };
    $('#mmr').onchange = e => { const v = parseFloat(e.target.value); if (v >= 1 && v <= 20) run(`${V_} modelRadius ${v}`); };
    const setRange = () => { const a = parseFloat($('#mlo').value), b = parseFloat($('#mhi').value); if (isFinite(a) && isFinite(b) && a !== b) run(`${V_} range ${a},${b}`); };
    $('#mlo').onchange = setRange; $('#mhi').onchange = setRange;
    $('#mrng').onclick = () => run(`${V_} range auto`);
    if ($('#mcm')) $('#mcm').onchange = e => run(`${V_} colormap ${e.target.value}`);
    // where (the zone: a specification that stores the text as typed, else the text itself - quoted)
    const zoneOf = z => { try { return CMD.toSelect(CMD.parseSpec(z)) || z; } catch (er) { return z; } };
    $('#ozset').onclick = () => {
      const q = $('#oz').value.trim(), r = +$('#ozr').value || 3; if (!q) return;
      const w = [specFor(q), q].find(c => c && zoneOf(c) === q);
      if (w) run(`${V_} zone ${qw(w)} radius ${r}`); else noCommand('the zone', sp => { sp.objects[k].zone = {select: q, radius: r}; }, 'zone');
    };
    $('#ozclr').onclick = () => run(`${V_} zone off`);
    $('#mcut').onchange = e => run(`${V_} cut ${e.target.value}`);
    $('#mdepth').oninput = e => { if (!S.liveCut || !S.liveCut(k, +e.target.value)) return; };
    $('#mdepth').onchange = e => { if (page.spec.objects[k].cut) run(`${V_} depth ${+e.target.value}`); };
    $('#mdust').onchange = e => run(`${V_} dust ${e.target.checked}`);
    $('#mbox').onchange = e => run(`${V_} box ${e.target.checked}`);
    $('#mmask').onchange = e => run(`${V_} mask ${e.target.checked}`);
    $('#msm').onchange = e => run(`${V_} smooth ${e.target.value}`);
    $('#msz').onchange = e => run(`${V_} size ${+e.target.value}`);
    if (MP) { MP.wireColour(k, o, run, $); MP.wireFilter(k, o, run, $, mapScene); MP.wireTools(k, o, run, $); return; }
    $('#mshp').onchange = e => { const v = parseFloat(e.target.value); run(`${V_} sharpen ${isFinite(v) && v && Math.abs(v) <= 1000 ? v : 0}`); };
    $('#mlp').onchange = e => { const v = parseFloat(e.target.value); run(`${V_} lowpass ${isFinite(v) && v >= 1 && v <= 100 ? v : 0}`); };
  }
  // what studiomaps.js's live filter reads of the scene (the drawn map's viewer, the resolved frame, the project's urls)
  const mapScene = {get viewer() { return S.viewer; }, get resolved() { return S.resolved; }, url: u => withProject(u), status: (t, e) => status(t, e), onLive: null};
  // the panel shown with a choice not yet in the spec (colour by another map: the map to take is chosen next)
  function renderSettingsWith(k, o) { renderSettings(); if (o.by === 'map') { const r = $('#mcmap'); if (r) { r.closest('.row').hidden = false; r.focus(); } } }
  // a model's chains: id, entity, kind and residues; each a colour, shown or hidden and a style of its own - a layer named
  // 'chain #k/X' (select '#k/X'), so the chain's settings go over the model's and under later layers
  const CHAIN_STYLES = [['keep', 'as the model'], ['cartoon', 'cartoon'], ['sticks', 'sticks'], ['ball', 'ball and stick'], ['spheres', 'spheres'], ['surface', 'surface']];
  function chainsOf(k) {
    const T = S.trace; if (!T) return [];
    const R = T.residues, out = new Map(), kinds = window.CelerisModelGeom.kinds(T), KN = ['protein', 'nucleic', 'water', 'ion', 'sugar', 'ligand'];
    for (let r = 0; r < R.key.length; r++) {
      if (R.obj[r] !== k) continue;
      const c = R.chain0[r]; if (!out.has(c)) out.set(c, {id: c, r0: r, n: 0, entity: R.entity ? R.entity[r] : null, kinds: new Map()});
      const x = out.get(c); x.n++; const kk = KN[kinds[r]] || 'other'; x.kinds.set(kk, (x.kinds.get(kk) || 0) + 1);
    }
    // its kind: its polymer when it has one (a chain's waters and ligands are counted apart), else the most common
    return [...out.values()].map(x => {
      const poly = ['protein', 'nucleic'].find(kk => x.kinds.has(kk)), kind = poly || [...x.kinds.entries()].sort((a, b) => b[1] - a[1])[0][0];
      return Object.assign(x, {kind, nKind: x.kinds.get(kind), nOther: x.n - x.kinds.get(kind)});
    });
  }
  const chainLayer = (k, c) => `chain #${k + 1}/${c}`;
  function chainRows(k) {
    const C = chainsOf(k); if (!C.length) return '';
    const L = page.spec.reps || [], lay = c => L.find(e => e.name === chainLayer(k, c));
    return `<h3 class="sub">Chains</h3><table class="stchains"><tbody>${C.map(x => { const e = lay(x.id), col = (e && e.color) || S.residueColour(x.r0) || '#888888';
      return `<tr data-ch="${esc(x.id)}"><td><input type="checkbox" data-chv ${e && e.style === 'hidden' ? '' : 'checked'} aria-label="chain ${esc(x.id)} shown" title="shown"></td>
        <td><b>${esc(x.id)}</b></td><td class="muted" title="${esc(x.kind)}${x.nOther ? ` and ${x.nOther} other residues (waters, ligands)` : ''}${x.entity ? ', entity ' + x.entity : ''}">${x.nKind} ${esc(x.kind === 'protein' ? 'aa' : x.kind === 'nucleic' ? 'nt' : x.kind)}${x.nOther ? ' +' + x.nOther : ''}${x.entity ? ' · e' + x.entity : ''}</td>
        <td><input type="color" data-chc value="${esc(hex6(col, '#888888'))}" aria-label="chain ${esc(x.id)} colour"></td>
        <td><select data-chs aria-label="chain ${esc(x.id)} style">${CHAIN_STYLES.map(([v, t]) => `<option value="${v}" ${(e && e.style === v) || (!e && v === 'keep') ? 'selected' : ''}>${t}</option>`).join('')}</select></td></tr>
        ${surfRow(k, x, e, col)}`; }).join('')}</tbody></table>`;
  }
  // a chain's surface apart: shown, its colour (the surface alone; ↺ the chain's again) and
  // its transparency - the chain's layer keys surface / surface_color / transparency (layer chain #k/X surface ...)
  function surfRow(k, x, e, col) {
    const o = page.spec.objects[k] || {}, on = e && e.surface != null ? e.surface : o.style === 'surface' || !!(e && e.style === 'surface');
    const t = (e && e.transparency) || 0, sc = e && e.surface_color;
    return `<tr class="chsurf" data-chsurf="${esc(x.id)}"><td></td><td colspan="4"><div class="chsrow">
        <label class="muted" title="chain ${esc(x.id)}'s molecular surface"><input type="checkbox" data-chsv ${on ? 'checked' : ''} aria-label="chain ${esc(x.id)} surface shown"> surface</label>
        <input type="color" data-chsc value="${esc(hex6(sc || col, '#888888'))}" aria-label="chain ${esc(x.id)} surface colour" title="${sc ? 'the surface\'s own colour' : 'the surface takes the chain\'s colour; pick one for the surface alone'}">
        <button type="button" class="quiet" data-chsx ${sc ? '' : 'hidden'} title="the surface in the chain's colour again" aria-label="chain ${esc(x.id)} surface colour as the chain">↺</button>
        <input type="range" data-chst min="0" max="0.9" step="0.05" value="${t}" aria-label="chain ${esc(x.id)} surface transparency" title="transparency of chain ${esc(x.id)}'s surface">
        <span class="muted" data-chstv>${Math.round(t * 100)} %</span></div></td></tr>`;
  }
  function chainWire(k) {
    document.querySelectorAll('.stchains tr[data-ch]').forEach(tr => {
      const c = tr.dataset.ch, name = chainLayer(k, c);
      // (the chain's own layer, first: later layers go over it - layer chain #k/X color | style | shown, studiocmd layerCmd)
      const put = opt => (/^[A-Za-z0-9]{1,4}$/.test(c) ? page.command(`layer ${name} ${opt}`) : Promise.reject(new Error(`chain ${c}: no command names it`))).catch(() => {});
      tr.querySelector('[data-chc]').onchange = ev => put(`color ${ev.target.value}`);
      tr.querySelector('[data-chs]').onchange = ev => put(`style ${ev.target.value}`);
      tr.querySelector('[data-chv]').onchange = ev => put(`shown ${ev.target.checked}`);
      const sr = document.querySelector(`.stchains tr[data-chsurf="${CSS.escape(c)}"]`);
      if (!sr) return;
      sr.querySelector('[data-chsv]').onchange = ev => put(`surface ${ev.target.checked}`);
      sr.querySelector('[data-chsc]').onchange = ev => put(`surfaceColor ${ev.target.value}`);
      sr.querySelector('[data-chsx]').onclick = () => put('surfaceColor none');
      const rg = sr.querySelector('[data-chst]'); let was = +rg.value;
      rg.oninput = () => { sr.querySelector('[data-chstv]').textContent = Math.round(+rg.value * 100) + ' %'; };
      rg.onchange = () => { const v = +rg.value; if (v !== was) { was = v; put(`transparency ${v}`); } };     // (a drag ending where it began: nothing)
    });
  }
  // an object's own finish when path traced (roughness / reflectivity over the scene's: the Graphics panel's)
  const OFIN = {matte: [1, 0], satin: [0.5, 0.04], glossy: [0.25, 0.08], metal: [0.3, 0.6]};
  function finishRows(o) {
    const own = o.roughness != null || o.reflectivity != null;
    const name = own ? (Object.keys(OFIN).find(k => OFIN[k][0] === o.roughness && OFIN[k][1] === o.reflectivity) || 'custom') : '';
    return `<div class="row" title="Its surface when path traced (the scene's: the Graphics panel's finish)"><label for="ofin">Finish</label><select id="ofin">
        <option value="" ${own ? '' : 'selected'}>the scene's</option>${Object.keys(OFIN).map(k => `<option value="${k}" ${name === k ? 'selected' : ''}>${k}</option>`).join('')}<option value="custom" ${name === 'custom' ? 'selected' : ''} disabled>custom</option></select></div>
      <div class="row" ${own ? '' : 'hidden'}><label for="orough">Roughness</label><input type="range" id="orough" min="0.04" max="1" step="0.01" value="${o.roughness ?? 0.8}" style="flex:1" aria-label="roughness"></div>`;
  }
  function finishWire() {
    $('#ofin').onchange = e => { const v = e.target.value; if (!v || OFIN[v]) page.command(`set #${page.selObj + 1} finish ${v || 'scene'}`).catch(() => {}); };
    $('#orough').onchange = e => page.command(`set #${page.selObj + 1} roughness ${+e.target.value}`).catch(() => {});
  }

  // ---------------------------------------------------------------- tabs
  const tabs = [...document.querySelectorAll('.tabs button')];
  function showTab(b) {
    tabs.forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-selected', String(x === b)); x.tabIndex = x === b ? 0 : -1; });
    document.querySelectorAll('.pane').forEach(p => { p.hidden = p.dataset.p !== b.dataset.t; });
    if (b.dataset.t === 'col') renderColours();
    // (the Interfaces tab opened on a model whose interfaces were not found yet: found at once - the tab's first step,
    // a click less; the server keeps them per file, so the tab opened again asks nothing)
    if (b.dataset.t === 'ifc' && !page.ifList && !$('#iffind').disabled && !$('#ifjoin').value.trim()) $('#iffind').click();
    setTimeout(() => page.syncHandles());              // (the lights' handles show with the Graphics tab)
  }
  tabs.forEach((b, k) => {
    b.onclick = () => showTab(b);
    b.onkeydown = e => {
      const j = {ArrowRight: k + 1, ArrowLeft: k - 1, Home: 0, End: tabs.length - 1}[e.key];
      if (j == null) return;
      e.preventDefault(); const t = tabs[(j + tabs.length) % tabs.length]; showTab(t); t.focus();
    };
  });
  showTab(tabs.find(b => b.classList.contains('on')) || tabs[0]);
  const tabOf = t => tabs.find(b => b.dataset.t === t);
  document.addEventListener('keydown', e => {
    const tr = e.target && e.target.closest && e.target.closest('tr.click');
    if (tr && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); tr.click(); }
  });

  Object.assign(page, {MP, FT, mapPanel, chainsOf, chainRows, chainWire, finishRows, finishWire});
};
