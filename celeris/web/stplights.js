// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 8 of studio.js: lights, fog and clipping (pageLights(page), run by studio.js) - the lights'
// list, editor and handles, the light rig, the fog and clip editors and gauge, the interface's view.
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageLights = function (page) {
  'use strict';
  const {$, esc, hex6, clone, SC, status, S, resolved, specFor, eff, ctlSet, ctlLine, editStart, editEnd, panelRun,
    applyEdit, selText} = page;
  // ---------------------------------------------------------------- lights (path traced) and fog
  // The scene's own lights over the key light (the dome above) and the rig's fill and rim: sun, point, spot and area, each
  // with its colour or temperature, intensity (1 = the default key light where it points) and softness. Path tracing draws
  // them; the interactive view shows their handles (drag one to move it) and lights the scene with the key light alone.
  // "Add at click" puts a light just off the surface clicked, facing it. Fog (both renderers): by depth, and about a focus
  // (a site stays sharp, its surroundings fade). Each change can be undone; all of it is in the spec.
  const LIGHT_KINDS = [['point', 'Point'], ['spot', 'Spot'], ['area', 'Area'], ['sun', 'Sun']];
  let lightSel = -1, armed = null;            // armed: 'light:<kind>' | 'focus' | 'fogcentre' - the next click in the view places it
  const LIGHT_DIST = 30;                      // A off the surface clicked (less when its handle would leave the view)
  function newLight(kind, at) {
    const L = {kind, on: true, intensity: kind === 'sun' ? 0.6 : 1, color: '#ffffff'};
    if (kind === 'sun') return Object.assign(L, {azimuth: -60, elevation: 35, angle: 3});
    const T = at ? at.position : (S.viewer && S.viewer.head ? S.aOfBox(S.viewer.state.ctr) : [0, 0, 0]);
    let n = at ? at.normal : null;
    if (!n) { const R = S.viewer.camera().rot; n = [R[6] + 0.5 * R[3], R[7] + 0.5 * R[4], R[8] + 0.5 * R[5]]; const l = Math.hypot(...n); n = n.map(x => x / l); }
    // its handle on the screen: the distance shortened until it is (a close view put 30 A beside the camera)
    let dd = LIGHT_DIST;
    const cam = S.viewer.camera(), b = S.viewer.gl.canvas.getBoundingClientRect(), rect = {x: 0, y: 0, w: b.width, h: b.height};
    for (let k = 0; k < 12; k++) {
      const q = window.CelerisV3Geom.project(cam, S.boxOfA(T.map((x, i) => x + n[i] * dd)), rect);
      if (q.front && q.x > 20 && q.y > 20 && q.x < rect.w - 20 && q.y < rect.h - 20) break;
      dd *= 0.8;
    }
    const P = T.map((x, i) => +(x + n[i] * Math.max(4, dd)).toFixed(2));
    Object.assign(L, {position: P, target: T.map(x => +x.toFixed(2))});
    if (kind === 'point') L.radius = 3;
    if (kind === 'spot') Object.assign(L, {radius: 2, cone: 40, blend: 0.3});
    if (kind === 'area') Object.assign(L, {shape: 'rect', size: [24, 24]});
    return L;
  }
  function lightsBox() {
    const box = $('#lightsbox'); if (!box) return;
    const L = page.spec.lights || [];
    if (lightSel >= L.length) lightSel = L.length - 1;
    const x = L[lightSel];
    const traced = eff().graphics.raytrace === 'progressive';
    box.innerHTML = `<details class="rg" data-g="Lights" open><summary>Scene lights <span class="rt" title="path tracing">RT</span></summary>
      <div class="note">${traced ? 'Path tracing draws these lights.' : 'Path tracing draws these lights; the interactive view shows their handles and lights the scene with the key light alone (turn path tracing on to see them).'}</div>
      ${rigRows()}
      <div class="stlights" role="listbox" aria-label="scene lights">${L.map((l, i) => `<div class="stlrow ${i === lightSel ? 'sel' : ''}" data-l="${i}" role="option" aria-selected="${i === lightSel}" tabindex="0">
        <input type="checkbox" data-lon="${i}" ${l.on !== false ? 'checked' : ''} aria-label="on" title="on / off">
        <span class="stlsw" style="background:${esc(l.temperature ? '#ffd9a8' : l.color || '#ffffff')}"></span><span class="stlname">${esc(l.name || l.kind + ' ' + (i + 1))}</span><span class="muted">${esc(l.kind)}</span>
        <button class="quiet" data-ldup="${i}" title="duplicate" aria-label="duplicate">⧉</button><button class="quiet" data-ldel="${i}" title="remove" aria-label="remove">×</button></div>`).join('') || '<div class="muted">None: the key light (above) and the rig light the scene.</div>'}</div>
      <div class="row"><select id="lkind" aria-label="kind of light">${LIGHT_KINDS.map(([k, t]) => `<option value="${k}">${t}</option>`).join('')}</select>
        <button id="ladd" title="add a light of this kind (a point, spot or area light in front of the view's centre)">Add</button>
        <button id="laddc" class="${armed && armed.startsWith('light:') ? 'on' : ''}" title="click a surface in the view: the light is put ${LIGHT_DIST} Å off it, facing it">Add at click</button></div>
      ${x ? lightEditor(x) : ''}
      </details>
      <details class="rg" data-g="Fog" open><summary>Fog and clipping</summary>${fogEditor()}${clipEditor()}</details>`;
    box.querySelectorAll('[data-l]').forEach(r => { r.onclick = e => { if (e.target.closest('button, input')) return; lightSel = +r.dataset.l; lightsBox(); syncHandles(); }; });
    // (each runs its command: light N on, light duplicate N, light delete N, light add ... - the log shows it)
    box.querySelectorAll('[data-lon]').forEach(c => { c.onchange = () => lightRun(`light ${+c.dataset.lon + 1} ${c.checked ? 'on' : 'off'}`); });
    // (the light chosen before the command: the panel is drawn during its change)
    box.querySelectorAll('[data-ldup]').forEach(b => { b.onclick = () => { const k = +b.dataset.ldup; lightSel = k + 1; lightRun(`light duplicate ${k + 1}`); }; });
    box.querySelectorAll('[data-ldel]').forEach(b => { b.onclick = () => { lightSel = Math.min(lightSel, (page.spec.lights || []).length - 2); lightRun(`light delete ${+b.dataset.ldel + 1}`); }; });
    wireRig();
    $('#ladd').onclick = () => addLight(newLight($('#lkind').value, null));
    $('#laddc').onclick = () => { const k = $('#lkind').value; if (k === 'sun') { $('#ladd').click(); return; } arm(armed === 'light:' + k ? null : 'light:' + k); };
    if (x) wireLightEditor(x);
    wireFog();
  }
  // the rig the lighting presets set (key: the dome above; fill and rim: path tracing), as the list's first rows - a
  // preset fills them, so the list shows every light of a scene and a scene of before draws as it did
  const RIG = [['key', 'Key light', 'the key light (its direction: the dome above; both renderers)', 1],
               ['rtFill', 'Fill light', 'the rig\'s fill: low on the other side (path tracing)', 1], ['rtRim', 'Rim light', 'the rig\'s rim: behind, above (path tracing)', 1]];
  function rigRows() {
    const g = eff().graphics;
    return `<div class="stlights">${RIG.map(([k, l, tip]) => { const v = g[k] ?? 1;
      return `<div class="stlrow" title="${esc(tip)}"><input type="checkbox" data-rigon="${k}" ${v > 0 ? 'checked' : ''} aria-label="${esc(l)} on"><span class="stlsw" style="background:#fff"></span>
        <span class="stlname">${esc(l)}</span><input type="range" data-rig="${k}" min="0" max="${k === 'key' ? 2 : 4}" step="0.05" value="${v}" style="width:80px" aria-label="${esc(l)} strength"><span class="muted" style="grid-column:span 2">${(+v).toFixed(2)}</span></div>`; }).join('')}</div>`;
  }
  function wireRig() {
    document.querySelectorAll('[data-rig]').forEach(x => {
      x.oninput = () => { editStart(); ctlSet({k: x.dataset.rig}, +x.value); applyEdit(true, false); x.nextElementSibling.textContent = (+x.value).toFixed(2); };
      x.onchange = () => panelRun(ctlLine({k: x.dataset.rig}, +x.value), {quiet: true, from: page.editFrom});
    });
    document.querySelectorAll('[data-rigon]').forEach(x => x.onchange = () => panelRun(ctlLine({k: x.dataset.rigon}, x.checked ? 1 : 0), {quiet: true}));
  }
  function lightEditor(l) {
    const num = (id, v, lo, hi, st, unit, tip) => `<div class="g"><label for="${id}" title="${esc(tip || '')}">${esc(unit[0])}</label><input type="range" id="${id}" min="${lo}" max="${hi}" step="${st}" value="${v}"><output id="${id}v">${(+v).toFixed(st < 1 ? 2 : 0)}${unit[1] || ''}</output></div>`;
    const temp = l.temperature != null;
    let own = '';
    if (l.kind === 'sun') own = num('laz', l.azimuth ?? -60, -180, 180, 1, ['direction', '°'], 'around the view (0 = from the viewer)') + num('lel', l.elevation ?? 35, -90, 90, 1, ['height', '°'])
      + num('lang', l.angle ?? 3, 0, 20, 0.5, ['size', '°'], 'the sun\'s disc: larger, softer shadows');
    else {
      const d = Math.hypot(...l.position.map((v, i) => v - l.target[i]));
      own = num('ldist', d.toFixed(1), 0, 300, 0.5, ['distance', ' Å'], 'from what it lights (its target), along the same line; 0: at it (its brightness then holds 4 Å from it)');
      if (l.kind !== 'area') own += num('lrad', l.radius ?? 2, 0, 50, 0.5, ['size', ' Å'], 'the light\'s ball: larger, softer shadows');
      if (l.kind === 'spot') own += num('lcone', l.cone ?? 40, 1, 90, 1, ['cone', '°'], 'the beam\'s opening angle') + num('lblend', l.blend ?? 0.3, 0, 1, 0.05, ['edge', ''], 'the beam edge\'s softness');
      if (l.kind === 'area') own += `<div class="g"><label for="lshape">shape</label><select id="lshape"><option value="rect" ${l.shape !== 'disk' ? 'selected' : ''}>rectangle</option><option value="disk" ${l.shape === 'disk' ? 'selected' : ''}>disc</option></select></div>`
        + num('lw', (l.size || [24, 24])[0], 1, 300, 1, ['width', ' Å']) + num('lh', (l.size || [24, 24])[1], 1, 300, 1, ['height', ' Å']);
      own += `<div class="row"><button id="laim" title="point it at the centre of the view">Aim at the centre</button><button id="lplace" class="${armed === 'move' ? 'on' : ''}" title="click a surface: the light moves there (off it, facing it)">Place at click</button></div>
        <div class="note">At ${l.position.map(v => v.toFixed(1)).join(', ')} Å, lighting ${l.target.map(v => v.toFixed(1)).join(', ')} Å. Drag its handle in the view to move it.</div>`;
    }
    return `<div class="card stlight"><div class="row"><label for="lname">Name</label><input id="lname" value="${esc(l.name || '')}" placeholder="${esc(l.kind + ' ' + (lightSel + 1))}"></div>
      <div class="row"><label for="lcol">Colour</label><input type="color" id="lcol" value="${esc(hex6(l.color, '#ffffff'))}" ${temp ? 'class="unset" title="by temperature now: a colour picked replaces it"' : ''}>
        <label class="muted" style="min-width:0"><input type="checkbox" id="ltemp" ${temp ? 'checked' : ''}> by temperature</label>
        <input type="number" id="lk" min="1000" max="12000" step="100" value="${l.temperature ?? 5500}" style="width:72px;flex:none" ${temp ? '' : 'hidden'} aria-label="temperature (K)"><span class="muted" ${temp ? '' : 'hidden'}>K</span></div>
      ${num('lint', l.intensity ?? 1, 0, 10, 0.05, ['intensity', '×'], '1 = as bright where it points as the default key light')}
      ${own}</div>`;
  }
  // a change to a light: the viewer's lights at once (S.regraph: no server, the samples start again), one undo step
  function lightChange(fn, what, live = false) {
    editStart();                                    // (a drag's first input: the scene before it; its change pushes the step)
    page.spec.lights = clone(page.spec.lights || []);
    fn(page.spec);
    if (!page.spec.lights.length) delete page.spec.lights;
    S.regraph(clone(page.spec));
    if (!live) { editEnd(); lightsBox(); }
    syncHandles();
    return what;
  }
  // a light's change through the command line (light N ...: the log shows it), quiet (the lights only: no restyle);
  // from: a slider's or a handle's drag - its live preview set back first, one undo step
  const lightRun = (line, from = null) => panelRun(line, {quiet: true, from});
  const q3 = v => v.map(x => +(+x).toFixed(2)).join(',');
  const quoted = t => `"${String(t).replace(/"/g, "'")}"`;
  // a new light (newLight: in front of the view, or off a surface clicked) as the command that adds it where it is
  function addLight(L) {
    const line = L.kind === 'sun' ? 'light add sun' : `light add ${L.kind} position ${L.position.join(',')} target ${L.target.join(',')}`;
    lightSel = (page.spec.lights || []).length;          // (the new one, chosen before the change draws the panel)
    return lightRun(line).then(() => { lightSel = Math.min(lightSel, (page.spec.lights || []).length - 1); lightsBox(); syncHandles(); });
  }
  function wireLightEditor(l) {
    const k = lightSel, N = k + 1, set = (fn, live) => lightChange(sp => fn(sp.lights[k]), 'light', live);
    // a slider previews live (set), its end runs light N <field> <value> (line(v))
    const rng = (id, fn, line) => { const el = $('#' + id); if (!el) return; el.oninput = () => { $('#' + id + 'v').textContent = (+el.value).toFixed(+el.step < 1 ? 2 : 0) + ($('#' + id + 'v').textContent.replace(/^[-\d.]+/, '')); set(x => fn(x, +el.value), true); };
      el.onchange = () => lightRun(`light ${N} ${line(+el.value)}`, page.editFrom); };
    $('#lname').onchange = e => lightRun(`light ${N} name ${quoted(e.target.value.trim().slice(0, 40))}`);
    $('#lcol').onchange = e => lightRun(`light ${N} color ${e.target.value}`);
    $('#ltemp').onchange = e => lightRun(`light ${N} temperature ${e.target.checked ? +$('#lk').value || 5500 : 'off'}`);
    $('#lk').onchange = e => { const v = +e.target.value; if (v >= 1000 && v <= 12000) lightRun(`light ${N} temperature ${v}`); };
    rng('lint', (x, v) => { x.intensity = v; }, v => `intensity ${v}`);
    rng('laz', (x, v) => { x.azimuth = v; }, v => `azimuth ${v}`); rng('lel', (x, v) => { x.elevation = v; }, v => `elevation ${v}`); rng('lang', (x, v) => { x.angle = v; }, v => `angle ${v}`);
    rng('lrad', (x, v) => { x.radius = v; }, v => `radius ${v}`); rng('lcone', (x, v) => { x.cone = v; }, v => `cone ${v}`); rng('lblend', (x, v) => { x.blend = v; }, v => `blend ${v}`);
    rng('lw', (x, v) => { x.size = [v, (x.size || [24, 24])[1]]; }, v => `size ${v},${(l.size || [24, 24])[1]}`);
    rng('lh', (x, v) => { x.size = [(x.size || [24, 24])[0], v]; }, v => `size ${(l.size || [24, 24])[0]},${v}`);
    rng('ldist', (x, v) => {                       // (a light at its target - distance 0 - keeps a direction to move out along: the view's)
      let d = x.position.map((p, i) => p - x.target[i]), n = Math.hypot(...d);
      if (n < 1e-6) { const R = S.viewer.camera().rot; d = [R[6], R[7], R[8]]; n = Math.hypot(...d) || 1; }
      x.position = x.target.map((t, i) => +(t + d[i] / n * Math.max(0, v)).toFixed(2)); }, v => `distance ${v}`);
    if ($('#lshape')) $('#lshape').onchange = e => lightRun(`light ${N} shape ${e.target.value}`);
    if ($('#laim')) $('#laim').onclick = () => lightRun(`light ${N} target ${q3(S.aOfBox(S.viewer.state.ctr))}`);
    if ($('#lplace')) $('#lplace').onclick = () => arm(armed === 'move' ? null : 'move');
  }
  // fog
  function fogEditor() {
    const df = page.spec.depth_fog, ff = page.spec.focus_fog;
    const num = (id, v, lo, hi, st, lab, u = '', tip = '') => `<div class="g"><label for="${id}" title="${esc(tip)}">${esc(lab)}</label><input type="range" id="${id}" min="${lo}" max="${hi}" step="${st}" value="${v}"><output id="${id}v">${(+v).toFixed(st < 1 ? 2 : 0)}${u}</output></div>`;
    const sel = (id, opts, v) => `<select id="${id}">${opts.map(([a, b]) => `<option value="${a}" ${a === v ? 'selected' : ''}>${esc(b)}</option>`).join('')}</select>`;
    return `<div class="note">Both renderers draw the fog the same way, from the picture's depth (no extra noise when path traced).</div>
      <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="dfon" ${df ? 'checked' : ''}> Depth fog</label></div>
      ${df ? num('dfs', df.unit === 'a' ? df.start : df.start, df.unit === 'a' ? -300 : -1, df.unit === 'a' ? 300 : 1, df.unit === 'a' ? 1 : 0.02, 'starts', df.unit === 'a' ? ' Å' : '', 'where it begins: behind (+) or in front of (-) the centre of rotation, as a share of the scene\'s radius')
        + num('dfe', df.end, df.unit === 'a' ? -300 : -1, df.unit === 'a' ? 300 : 1, df.unit === 'a' ? 1 : 0.02, 'complete', df.unit === 'a' ? ' Å' : '', 'where it reaches its density')
        + num('dfd', df.density, 0, 1, 0.02, 'density', '', 'how much it hides at its end')
        + `<div class="g"><label for="dff">falloff</label>${sel('dff', [['linear', 'linear'], ['smooth', 'smooth'], ['exp', 'exponential']], df.falloff)}</div>
        <div class="g"><label for="dfu">units</label>${sel('dfu', [['fraction', 'share of the scene'], ['a', 'Å']], df.unit)}</div>
        <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="dfcon" ${df.color ? 'checked' : ''}> own colour</label><input type="color" id="dfc" value="${esc(hex6(df.color, '#ffffff'))}" ${df.color ? '' : 'class="unset"'} aria-label="depth fog colour"></div>` : ''}
      <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="ffon" ${ff ? 'checked' : ''}> Focus fog</label>
        <button id="ffsel" title="the residues selected (Selection tab) are the focus">on the selection</button>${page.spec.interface ? '<button id="ffif" title="the chosen interface\'s residues are the focus (fog focus interface)">on the interface</button>' : ''}<button id="ffclk" class="${armed === 'fogcentre' ? 'on' : ''}" title="click a point in the view: the focus">at a click</button></div>
      ${ff ? `<div class="note">Focus: ${ff.select ? esc(ff.select) : ff.center ? ff.center.map(v => v.toFixed(1)).join(', ') + ' Å' : '–'}</div>`
        + num('ffr', ff.radius, 0, 100, 0.5, 'radius', ' Å', 'sharp within this distance of the focus')
        + num('ffs', ff.softness, 0.5, 100, 0.5, 'softness', ' Å', 'the width of the fade')
        + num('ffk', ff.strength, 0, 1, 0.02, 'strength', '', 'how far the fade goes')
        + `<div class="g"><label for="fff">fade to</label>${sel('fff', [['background', 'the background'], ['desaturate', 'grey (desaturated)'], ['transparent', 'transparency']], ff.fade)}</div>
        <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="ffcon" ${ff.color ? 'checked' : ''}> own colour</label><input type="color" id="ffc" value="${esc(hex6(ff.color, '#ffffff'))}" ${ff.color ? '' : 'class="unset"'} aria-label="focus fog colour"></div>` : ''}`;
  }
  // the clip of the view (spec clip): front and back planes (`clip front d | off`, `clip back d | off`; a slab is both:
  // `clip slab thickness t depth d`; `clip around <spec> [pad p]`) or a section (`clip section thickness t depth d`), `clip
  // off` - the one clipping: the Interfaces tab's slab / focus, the wheel (Shift: front, Ctrl / Alt + Shift: back) run the
  // same commands. Sliders preview at once (S.liveClip: no undo step) and run their command when let go
  const CLIP_GAP = 1;
  const clipExt = () => (page.applied && S && S.clipExtent ? S.clipExtent(null) : null);   // (the drawn atoms' depth extent along the view)
  // (the value of one plane kept clear of the other's: the front at least CLIP_GAP in front of the back)
  const clipFit = (k, v, P) => k === 'front' ? (P.back !== null ? Math.min(v, P.back - CLIP_GAP) : v) : (P.front !== null ? Math.max(v, P.front + CLIP_GAP) : v);
  // (rounded to 1 / q A, still clear of the other plane: a rounding up past the gap would be refused by the command)
  const clipRound = (k, v, P, q = 10) => {
    const r = Math.round(clipFit(k, v, P) * q) / q;
    if (k === 'front' && P.back !== null && r > P.back - CLIP_GAP) return Math.floor((P.back - CLIP_GAP) * q + 1e-9) / q;
    if (k === 'back' && P.front !== null && r < P.front + CLIP_GAP) return Math.ceil((P.front + CLIP_GAP) * q - 1e-9) / q;
    return r;
  };
  // Shift + wheel in the view: the front plane; Ctrl / Cmd / Alt + Shift + wheel: the back one (the wheel alone zooms,
  // as before; a plane off starts at the drawn atoms' near / far side). 1 Å a notch (100 px), the wheel turned down (toward
  // you) moves the plane away from you, into the screen; previewed at once and ONE `clip front d` / `clip back d` when the wheel
  // rests (350 ms): logged, one undo step. A section takes no wheel (the view zooms)
  const clipWheelKey = e => e.shiftKey ? ((e.ctrlKey || e.metaKey || e.altKey) ? 'back' : 'front') : null;
  let cwheel = null;
  function clipWheel() {
    const host = $('#vp'); if (!host) return;
    host.addEventListener('wheel', e => {
      const k = clipWheelKey(e);
      if (!k || !(e.target && e.target.tagName === 'CANVAS') || !page.applied || !S.liveClip || !S.model || (page.spec.clip && page.spec.clip.mode === 'section')) return;
      e.preventDefault(); e.stopPropagation();
      // (the other plane's burst ended by a change of keys: its value stands for that plane until its command lands)
      const prev = cwheel && cwheel.k !== k ? Object.assign({}, cwheel.P, {[cwheel.k]: clipRound(cwheel.k, cwheel.v, cwheel.P)}) : null;
      if (prev) clipWheelEnd();
      if (!cwheel) {
        const P = prev || SC.planesOf(page.spec.clip) || {front: null, back: null}, E = clipExt();
        cwheel = {k, P, v: P[k] !== null ? P[k] : E ? (k === 'front' ? E.front : E.back) : 0, t: 0};
      }
      const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1;
      cwheel.v = clipFit(k, cwheel.v + (e.deltaY || e.deltaX) * unit / 100, cwheel.P);
      const Q = Object.assign({}, cwheel.P, {[k]: cwheel.v});
      S.liveClip({mode: 'planes', front_a: Q.front, back_a: Q.back}); clipGauge(Q);
      clearTimeout(cwheel.t); cwheel.t = setTimeout(clipWheelEnd, 350);
    }, {capture: true, passive: false});
  }
  function clipWheelEnd() {
    const c = cwheel; cwheel = null; if (!c) return;
    clearTimeout(c.t); clipGauge(null);
    const v = clipRound(c.k, c.v, c.P);
    if (v === c.P[c.k]) { S.liveClip(page.spec.clip || null); return; }
    page.command(`clip ${c.k} ${v}`).catch(() => S.liveClip(page.spec.clip || null));
  }
  function clipRange() {                           // (the sliders' range: the drawn atoms' extent along the view now, 10 A past it)
    const E = clipExt(), P = SC.planesOf(page.spec.clip) || {};
    let lo = E ? E.front - 10 : -60, hi = E ? E.back + 10 : 60;
    for (const v of [P.front, P.back]) if (v !== null && v !== undefined) { lo = Math.min(lo, v - 5); hi = Math.max(hi, v + 5); }
    return {lo: Math.floor(lo), hi: Math.ceil(hi), E};
  }
  function clipEditor() {
    const c = page.spec.clip, sec = !!(c && c.mode === 'section'), P = SC.planesOf(c) || {front: null, back: null}, R = clipRange();
    const sel = (id, opts, v) => `<select id="${id}">${opts.map(([a, b]) => `<option value="${a}" ${a === v ? 'selected' : ''}>${esc(b)}</option>`).join('')}</select>`;
    const plane = (k, lab, tip) => { const v = P[k], on = v !== null; return `<div class="row clrow"><label class="muted" style="min-width:0" title="${esc(tip)}"><input type="checkbox" id="cl${k[0]}on" ${on ? 'checked' : ''}> ${lab}</label>`
      + `<input type="range" id="cl${k[0]}" min="${R.lo}" max="${R.hi}" step="0.5" value="${on ? v : (k === 'front' ? R.lo : R.hi)}" ${on ? '' : 'disabled'} aria-label="${lab} plane, Å from the centre of rotation" title="${esc(tip)}">`
      + `<input type="number" id="cl${k[0]}n" min="-10000" max="10000" step="0.5" value="${on ? v : ''}" placeholder="off" style="max-width:64px;min-width:52px" aria-label="${lab} plane, Å"><span class="muted">Å</span></div>`; };
    return `<div class="g"><label for="clm" title="front and back planes of the view (only what lies between them is drawn, picked and traced), or the map's plane in greys with the model cut on it (section)">clip</label>${sel('clm', [['off', 'off'], ['planes', 'front / back planes'], ['section', 'section']], sec ? 'section' : (P.front !== null || P.back !== null) ? 'planes' : 'off')}</div>`
      + (sec ? `<div class="g"><label for="clt" title="the section's thickness, Å">thickness Å</label><input type="number" id="clt" min="1" max="5000" step="1" value="${c.thick_a}"></div>
        <div class="g"><label for="cld" title="the section's plane: Å from the centre of rotation, positive toward the viewer">depth Å</label><input type="number" id="cld" min="-5000" max="5000" step="0.5" value="${c.depth_a}"></div>`
      : plane('front', 'Front', 'removes what lies in front of this plane; Å from the centre of rotation along the view, negative toward you (Shift + wheel in the view)')
        + plane('back', 'Back', 'removes what lies behind this plane; Å from the centre of rotation along the view (Ctrl + Shift + wheel in the view)')
        + `<div class="row"><button id="clsel" title="front and back at the selected residues' extent along the view, 2 Å outside it (clip around sel pad 2)">around the selection</button>${page.spec.interface ? '<button id="clif" title="front and back at the interface residues\' extent along the view, 3 Å outside it (clip around interface pad 3)">around the interface</button>' : ''}</div>
        <div class="row"><label for="clt" class="muted" style="min-width:0" title="both planes: a slab this thick about its middle (clip slab thickness t depth d)">slab Å</label><input type="number" id="clt" min="1" max="5000" step="1" value="${P.front !== null && P.back !== null ? +(P.back - P.front).toFixed(2) : 20}" style="max-width:56px;min-width:48px" aria-label="slab thickness, Å">
          <label for="cld" class="muted" style="min-width:0" title="the slab's middle: Å from the centre of rotation, positive toward you">at</label><input type="number" id="cld" min="-5000" max="5000" step="0.5" value="${P.front !== null && P.back !== null ? +(-(P.front + P.back) / 2).toFixed(2) : 0}" style="max-width:56px;min-width:48px" aria-label="slab middle, Å toward you"><button id="clslab">Slab</button></div>`);
  }
  function wireClip() {
    const run = line => page.command(line).catch(() => {});
    $('#clm').onchange = e => { const m = e.target.value;
      run(m === 'off' ? 'clip off' : m === 'section' ? 'clip section thickness 4 depth 0' : 'clip front -10 back 10'); };
    if (page.spec.clip && page.spec.clip.mode === 'section') {
      for (const id of ['#clt', '#cld']) $(id).onchange = () => run(`clip section thickness ${Math.max(1, +$('#clt').value || 4)} depth ${+$('#cld').value || 0}`);
      return;
    }
    const P0 = () => SC.planesOf(page.spec.clip) || {front: null, back: null}, fit = clipFit;
    for (const k of ['front', 'back']) {
      const c = k[0], sl = $(`#cl${c}`), nb = $(`#cl${c}n`), on = $(`#cl${c}on`);
      const line = v => `clip ${k} ${v === null ? 'off' : +(+v).toFixed(2)}`;
      on.onchange = () => {
        const P = P0(), R = clipRange();
        if (!on.checked) { run(line(null)); return; }
        // (turned on: at the drawn atoms' near (front) / far (back) side - nothing cut yet - or 20 A from the other plane)
        const other = k === 'front' ? P.back : P.front;
        let v = other !== null ? other + (k === 'front' ? -20 : 20) : R.E ? (k === 'front' ? R.E.front : R.E.back) : 0;
        run(line(clipRound(k, v, P)));
      };
      sl.onpointerdown = () => { const R = clipRange(); sl.min = R.lo; sl.max = R.hi; };
      sl.oninput = () => { const P = P0(), v = fit(k, +sl.value, P); nb.value = v; const Q = Object.assign({}, P, {[k]: v});
        S.liveClip({mode: 'planes', front_a: Q.front, back_a: Q.back}); clipGauge(Q); };
      sl.onchange = () => { const P = P0(), v = clipRound(k, +sl.value, P, 100); clipGauge(null); if (v === P[k]) { S.liveClip(page.spec.clip || null); return; } run(line(v)); };
      nb.onchange = () => { const t = nb.value.trim(); run(line(t === '' || /^off$/i.test(t) ? null : +t)); };
    }
    $('#clsel').onclick = () => { const t = selText(); if (!t) { status('Select residues first (click them in the view).', true); return; } run(`clip around ${specFor(t) || 'sel'} pad 2`); };
    if ($('#clif')) $('#clif').onclick = () => run('clip around interface pad 3');
    $('#clslab').onclick = () => run(`clip slab thickness ${Math.max(1, +$('#clt').value || 20)} depth ${+$('#cld').value || 0}`);
  }
  // the depth gauge (while a plane moves): the view's axis from the eye (left) to behind (right), the drawn atoms' extent
  // along it, the centre of rotation, the planes and what they keep. P: {front, back} (null: hidden soon)
  let gaugeT = 0;
  function clipGauge(P) {
    const host = $('#vp'); if (!host) return;
    let cv = $('#clgauge');
    if (!P) { clearTimeout(gaugeT); gaugeT = setTimeout(() => { if (cv) cv.hidden = true; }, 900); return; }
    clearTimeout(gaugeT);
    if (!cv) { cv = document.createElement('canvas'); cv.id = 'clgauge'; cv.setAttribute('aria-hidden', 'true'); host.appendChild(cv); }
    const E = clipExt(), dpr = window.devicePixelRatio || 1, W = 240, H = 46;
    cv.hidden = false; cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px';
    const g = cv.getContext('2d'); g.scale(dpr, dpr);
    const css = getComputedStyle(document.documentElement), col = (n, f) => (css.getPropertyValue(n) || '').trim() || f;
    const fg = col('--ink', '#e8eef5'), mute = col('--ink3', '#8a919e'), acc = col('--data', '#4d8ff0'), bg = col('--glass', 'rgba(20,22,27,.85)');
    const vals = [0, ...(E ? [E.front, E.back] : []), ...[P.front, P.back].filter(v => v !== null)];
    const lo = Math.min(...vals) - 4, hi = Math.max(...vals) + 4, x = v => 10 + (v - lo) / (hi - lo) * (W - 20), y0 = 16, y1 = 30;
    g.fillStyle = bg; g.fillRect(0, 0, W, H);
    if (E) { g.fillStyle = mute; g.globalAlpha = 0.45; g.fillRect(x(E.front), y0, Math.max(1, x(E.back) - x(E.front)), y1 - y0); g.globalAlpha = 1; }
    const kf = P.front !== null ? x(P.front) : 4, kb = P.back !== null ? x(P.back) : W - 4;
    g.fillStyle = acc; g.globalAlpha = 0.35; g.fillRect(kf, y0, Math.max(1, kb - kf), y1 - y0); g.globalAlpha = 1;
    g.strokeStyle = fg; g.lineWidth = 1; g.beginPath(); g.moveTo(x(0), y0 - 3); g.lineTo(x(0), y1 + 3); g.stroke();
    g.font = '10px system-ui, sans-serif'; g.textBaseline = 'top'; g.fillStyle = fg;
    g.textAlign = 'left'; g.fillText('eye', 2, 2); g.textAlign = 'right'; g.fillText('behind', W - 2, 2); g.textAlign = 'center'; g.fillText('centre', x(0), 2);
    g.strokeStyle = acc; g.lineWidth = 2; g.fillStyle = fg;
    for (const [v, t] of [[P.front, 'front'], [P.back, 'back']]) if (v !== null) {
      g.beginPath(); g.moveTo(x(v), y0 - 2); g.lineTo(x(v), y1 + 2); g.stroke();
      g.textAlign = t === 'front' ? 'right' : 'left'; g.fillText(`${t} ${(+v).toFixed(1)} Å`, Math.min(W - 2, Math.max(2, x(v) + (t === 'front' ? -3 : 3))), y1 + 3);
    }
  }
  function fogChange(fn, live = false) {
    editStart();
    fn(page.spec);
    S.regraph(clone(page.spec));
    if (!live) { editEnd(); lightsBox(); }
  }
  function wireFog() {
    // each change runs its command (fog depth ..., fog focus ..., fog off ...: the log shows it); sliders preview live
    const fogRun = (line, from = null) => panelRun(line, {quiet: true, from});
    const rng = (id, key, fogKey) => { const el = $('#' + id); if (!el) return;
      el.oninput = () => { $('#' + id + 'v').textContent = (+el.value).toFixed(+el.step < 1 ? 2 : 0); fogChange(sp => { sp[fogKey] = Object.assign({}, sp[fogKey], {[key]: +el.value}); }, true); };
      el.onchange = () => {
        const v = +el.value;
        if (fogKey === 'focus_fog') { fogRun(`fog focus ${key} ${v}`, page.editFrom); return; }
        // (the depth fog's end kept past its start: start and end as they come out)
        const f = Object.assign({}, page.spec.depth_fog, {[key]: v}); if (f.end <= f.start) f.end = f.start + (f.unit === 'a' ? 1 : 0.02);
        const fixEnd = (page.spec.depth_fog || {}).end !== f.end;   // (the panel kept the end past the start for any slider)
        fogRun(key === 'density' ? `fog depth density ${v}${fixEnd ? ` end ${f.end}` : ''}` : `fog depth start ${f.start} end ${f.end}`, page.editFrom);
      }; };
    $('#dfon').onchange = e => fogRun(e.target.checked ? 'fog depth' : 'fog off depth');
    rng('dfs', 'start', 'depth_fog'); rng('dfe', 'end', 'depth_fog'); rng('dfd', 'density', 'depth_fog');
    if ($('#dff')) $('#dff').onchange = e => fogRun(`fog depth falloff ${e.target.value}`);
    if ($('#dfu')) $('#dfu').onchange = e => fogRun(`fog depth unit ${e.target.value === 'a' ? 'A' : 'fraction'}`);
    if ($('#dfcon')) $('#dfcon').onchange = e => fogRun(`fog depth color ${e.target.checked ? $('#dfc').value : 'none'}`);
    if ($('#dfc')) $('#dfc').onchange = e => fogRun(`fog depth color ${e.target.value}`);
    $('#ffon').onchange = e => { if (!e.target.checked) fogRun('fog off focus'); else if (selText()) $('#ffsel').click(); else arm('fogcentre'); };
    $('#ffsel').onclick = () => { const t = selText(); if (!t) { status('Select residues first (click them in the view), or put the focus at a click.', true); return; }
      fogRun(`fog focus ${specFor(t) || 'sel'}`); };
    $('#ffclk').onclick = () => arm(armed === 'fogcentre' ? null : 'fogcentre');
    if ($('#ffif')) $('#ffif').onclick = () => fogRun('fog focus interface');
    wireClip();
    rng('ffr', 'radius', 'focus_fog'); rng('ffs', 'softness', 'focus_fog'); rng('ffk', 'strength', 'focus_fog');
    if ($('#fff')) $('#fff').onchange = e => fogRun(`fog focus fade ${e.target.value}`);
    if ($('#ffcon')) $('#ffcon').onchange = e => fogRun(`fog focus color ${e.target.checked ? $('#ffc').value : 'none'}`);
    if ($('#ffc')) $('#ffc').onchange = e => fogRun(`fog focus color ${e.target.value}`);
  }
  // the next click in the view places something (a light, the focus of the fog or of the lens); Escape stops
  function arm(what) {
    armed = what;
    $('#vp').classList.toggle('arming', !!armed);
    if (armed) status(armed === 'focus' ? 'Click the point to focus on.' : armed === 'fogcentre' ? 'Click the point the fog keeps sharp.' : armed === 'move' ? 'Click a surface: the light moves off it, facing it.' : 'Click a surface: the light goes there, facing it.');
    lightsBox(); syncHandles();
  }
  function syncHandles() {
    const show = !!(page.spec.lights && page.spec.lights.length) && !$('#gfx').hidden;
    S.handles = {on: show, sel: lightSel};
  }
  // clicks and drags in the view for the lights (capture phase: before the viewer turns the view)
  let drag = null;
  function lightPointer() {
    const vp = $('#vp');
    vp.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      if (armed) {
        e.stopPropagation(); e.preventDefault();
        const what = armed, at = S.surfaceAt(e.clientX, e.clientY);
        if (!at) { status('Nothing there: click on a surface.', true); return; }
        armed = null; vp.classList.remove('arming');
        // (each runs its command: light add ... position ... target ..., light N target ... position ..., fog focus center ...)
        if (what.startsWith('light:')) addLight(newLight(what.slice(6), at));
        else if (what === 'move') { const l = page.spec.lights[lightSel], d = Math.hypot(...l.position.map((v, i) => v - l.target[i])) || LIGHT_DIST;
          lightRun(`light ${lightSel + 1} target ${at.position.join(',')} position ${at.position.map((v, i) => +(v + at.normal[i] * d).toFixed(2)).join(',')}`); }
        else if (what === 'fogcentre') panelRun(`fog focus center ${at.position.join(',')}`, {quiet: true});
        else if (what === 'focus') {
          const cam = S.viewer.camera(), R = cam.rot, eye = [0, 1, 2].map(i => cam.ctr[i] - R[i] * cam.pan[0] - R[3 + i] * cam.pan[1] + R[6 + i] * cam.dist);
          // (its depth along the view: both renderers focus on a plane across the view - the distance to the point was
          // deeper than the plane for a point off the picture's centre)
          const t = -[0, 1, 2].reduce((s, i) => s + (at.box[i] - eye[i]) * R[6 + i], 0);
          // the clicked point's distance from the focus point as focusA (Å) - the value the Camera group's 'focus offset Å'
          // shows and sets - and an older look's box-unit focus cleared: the renderer adds the two, so a click left the
          // slider's offset on top of it and the slider moved a clicked focus (the click and the camera's
          // depth of field would not work together)
          const a = S.viewer.legacyFocusA ? S.viewer.legacyFocusA(t - cam.dist, 0) : null;
          if (a != null) panelRun(`graphics focusA ${+a.toFixed(1)}${eff().graphics.focus ? ' focus 0' : ''}${eff().graphics.dof > 0 ? '' : ' dof 0.3'}`, {quiet: true});
        }
        status(''); return;
      }
      const k = S.handles.on ? S.lightAt(e.clientX, e.clientY) : -1;
      if (k < 0) return;
      e.stopPropagation(); e.preventDefault();
      lightSel = k; editStart(); drag = {k, id: e.pointerId}; vp.setPointerCapture(e.pointerId); lightsBox();
    }, true);
    vp.addEventListener('pointermove', e => {
      if (!drag || e.pointerId !== drag.id) return;
      e.stopPropagation();
      const l = page.spec.lights[drag.k], b = vp.querySelector('canvas').getBoundingClientRect();
      const cam = S.viewer.camera(), R = cam.rot, W = b.width, H = b.height, u = (e.clientX - b.left) / W * 2 - 1, v = 1 - (e.clientY - b.top) / H * 2;
      if (l.kind === 'sun') {
        const x = Math.max(-0.99, Math.min(0.99, u * W / Math.min(W, H) / 0.84)), y = Math.max(-0.99, Math.min(0.99, v * H / Math.min(W, H) / 0.84));
        const el = Math.asin(y), az = Math.asin(Math.max(-1, Math.min(1, x / Math.max(Math.cos(el), 1e-3))));
        lightChange(sp => { Object.assign(sp.lights[drag.k], {azimuth: +(az * 180 / Math.PI).toFixed(1), elevation: +(el * 180 / Math.PI).toFixed(1)}); }, 'light', true);
        return;
      }
      // the handle moves in the screen's plane at its own depth
      const P = S.boxOfA(l.position), eye = [0, 1, 2].map(i => cam.ctr[i] - R[i] * cam.pan[0] - R[3 + i] * cam.pan[1] + R[6 + i] * cam.dist);
      const d = P.map((x, i) => x - eye[i]), z = -(R[6] * d[0] + R[7] * d[1] + R[8] * d[2]);
      if (!(z > 1e-4)) return;
      const F = cam.focal || 1.8, a = W / Math.max(H, 1), cx = u * a * z / F, cy = v * z / F;
      const Pn = [0, 1, 2].map(i => eye[i] + R[i] * cx + R[3 + i] * cy - R[6 + i] * z);
      lightChange(sp => { sp.lights[drag.k].position = S.aOfBox(Pn).map(x => +x.toFixed(2)); }, 'light', true);
    }, true);
    // a handle's drag ends in the command that puts the light there (light N position x,y,z; a sun: azimuth, elevation)
    const end = e => {
      if (!drag || e.pointerId !== drag.id) return; e.stopPropagation();
      const k = drag.k, l = page.spec.lights[k]; drag = null;
      lightRun(l.kind === 'sun' ? `light ${k + 1} azimuth ${l.azimuth} elevation ${l.elevation}` : `light ${k + 1} position ${l.position.join(',')}`, page.editFrom).then(() => lightsBox());
    };
    vp.addEventListener('pointerup', end, true); vp.addEventListener('pointercancel', end, true);
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && armed) { arm(null); status(''); } });
  }
  // the chosen interface's geometry: its residues' atoms (box units), their centre, each side's centre, the reach (A: 95 %
  // of its atoms within it of the centre) and the centre in A - for the view, the slab and the fog
  function ifGeom() {
    const f = resolved() && resolved().interface, T = S.trace;
    if (!f || !T || !S.viewer || !S.viewer.head) return null;
    const want = new Set((f.residues || []).map(x => S.residueIndex(f.object, x.key)).filter(r => r != null));
    const at = []; for (let i = 0; i < T.n_atoms; i++) if (want.has(T.res[i])) at.push(i);
    if (!at.length) return null;
    const hd = S.viewer.head, vb = window.CelerisModelGeom.voxToBox(hd), box = i => [0, 1, 2].map(a => T.xyz[3 * i + a] * vb.s[a] + vb.o[a]);
    const pts = at.map(box), c = [0, 1, 2].map(a => pts.reduce((s0, p) => s0 + p[a], 0) / pts.length);
    const perA = vb.s[0] / (hd.apix_file || 1);
    const sideOf = new Map((f.residues || []).map(x => [S.residueIndex(f.object, x.key), x.side]));
    const cs = [1, 2].map(sd => { const q = at.filter(i => sideOf.get(T.res[i]) === sd).map(box); return q.length ? [0, 1, 2].map(a2 => q.reduce((s0, p) => s0 + p[a2], 0) / q.length) : null; });
    const dA = pts.map(p => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]) / perA).sort((x, y) => x - y), reach = dA[Math.floor(0.95 * (dA.length - 1))];
    return {f, at, pts, c, cs, perA, reach, center: S.aOfBox(c)};
  }
  // the view turned so the interface is seen edge-on (the line between the two sides' centres across the screen, side 1
  // left) or face-on (looking along that line), keeping the view's direction as far as that allows
  function ifOrient(G, mode) {
    if (!G.cs[0] || !G.cs[1]) return false;
    const unit = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); }, dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const ax = unit(G.cs[1].map((x, i) => x - G.cs[0][i])), R0 = S.viewer.camera().rot, t0 = [R0[6], R0[7], R0[8]], r0 = [R0[0], R0[1], R0[2]];
    let right, tw;
    if (mode === 'face') {
      tw = dot(t0, ax) >= 0 ? ax : ax.map(x => -x);            // (toward the viewer: the side already nearer stays so)
      right = r0.map((x, i) => x - tw[i] * dot(r0, tw));
      if (Math.hypot(...right) < 1e-3) right = cross([0, 1, 0], tw);
      right = unit(right);
    } else {
      // the interface's long direction within its plane (the atoms' main spread across the line between the sides): along
      // the picture's long side - a landscape picture has the sides above and below (side 1 on top), a portrait one left
      // and right (side 1 left); seen from the side nearer the view's direction
      const P = G.pts.map(p => { const d = p.map((x, i) => x - G.c[i]), k = dot(d, ax); return d.map((x, i) => x - ax[i] * k); });
      let e = r0.map((x, i) => x - ax[i] * dot(r0, ax)); if (Math.hypot(...e) < 1e-3) e = cross(ax, [0, 0, 1]); e = unit(e);
      for (let it = 0; it < 30; it++) {                      // (power iteration on the in-plane spread)
        const n = [0, 0, 0]; for (const q of P) { const k = dot(q, e); for (let i = 0; i < 3; i++) n[i] += q[i] * k; }
        const nn = n.map((x, i) => x - ax[i] * dot(n, ax)); if (Math.hypot(...nn) < 1e-9) break; e = unit(nn);
      }
      const aExp = (+$('#rw').value || 2400) / (+$('#rh').value || 1600);
      let up;
      if (aExp >= 1) { right = e; up = ax.map(x => -x); } else { right = ax; up = e; }
      tw = cross(right, up);
      if (dot(tw, t0) < 0) { if (aExp >= 1) right = right.map(x => -x); else up = up.map(x => -x); tw = cross(right, up); }
      tw = unit(tw);
    }
    const up = cross(tw, right), M = [[right[0], up[0], tw[0]], [right[1], up[1], tw[1]], [right[2], up[2], tw[2]]];
    const tr = M[0][0] + M[1][1] + M[2][2];
    let q;
    if (tr > 0) { const k = 0.5 / Math.sqrt(tr + 1); q = [(M[2][1] - M[1][2]) * k, (M[0][2] - M[2][0]) * k, (M[1][0] - M[0][1]) * k, 0.25 / k]; }
    else if (M[0][0] > M[1][1] && M[0][0] > M[2][2]) { const k = 2 * Math.sqrt(1 + M[0][0] - M[1][1] - M[2][2]); q = [0.25 * k, (M[0][1] + M[1][0]) / k, (M[0][2] + M[2][0]) / k, (M[2][1] - M[1][2]) / k]; }
    else if (M[1][1] > M[2][2]) { const k = 2 * Math.sqrt(1 + M[1][1] - M[0][0] - M[2][2]); q = [(M[0][1] + M[1][0]) / k, 0.25 * k, (M[1][2] + M[2][1]) / k, (M[0][2] - M[2][0]) / k]; }
    else { const k = 2 * Math.sqrt(1 + M[2][2] - M[0][0] - M[1][1]); q = [(M[0][2] + M[2][0]) / k, (M[1][2] + M[2][1]) / k, 0.25 * k, (M[1][0] - M[0][1]) / k]; }
    S.viewer.orientation = q.map(x => x / Math.hypot(...q));
    return true;
  }
  // centred on the interface: the middle of its atoms' extent across the screen (not their mean: a side with more atoms
  // pulled the picture over), the pan dropped; at the distance where they fill 72 % of the exported picture - its height,
  // or its width where that is tighter (the export keeps the view's height and has its own shape; the rest is the labels'
  // margin) - and no more than 88 % of the page's view: solved on their projection (perspective included), then given to
  // centreAt as its span (dist = 1.1 span / A per box unit)
  function ifFrame(G, fit = true) {
    const hd = S.viewer.head, VG = window.CelerisV3Geom, cam0 = S.viewer.camera(), R = cam0.rot, kLens = cam0.dist / Math.max(S.viewer.state.dist, 1e-9);
    const right = [R[0], R[1], R[2]], up = [R[3], R[4], R[5]], dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const ext = v => v.reduce((m, x) => [Math.min(m[0], x), Math.max(m[1], x)], [Infinity, -Infinity]);      // (no spread: many points)
    const span = (ax) => { const e = ext(G.pts.map(p => dot(p, ax))); return (e[0] + e[1]) / 2; };
    const mr = span(right) - dot(G.c, right), mu = span(up) - dot(G.c, up);
    const ctr = G.c.map((x, i) => x + right[i] * mr + up[i] * mu);
    const cv = S.viewer.gl.canvas, aPage = (cv.clientWidth || 1) / Math.max(cv.clientHeight || 1, 1);
    const aExp = (+$('#rw').value || 2400) / (+$('#rh').value || 1600);          // (the export panel's pixels: the picture's shape)
    const fill = (d, a) => {
      const cam = {rot: R, ctr, pan: [0, 0], dist: d * kLens, focal: cam0.focal}, q = G.pts.map(p => VG.project(cam, p, {x: 0, y: 0, w: a, h: 1}));
      if (q.some(p => !p.front)) return 9;
      const xs = q.map(p => p.x), ys = q.map(p => p.y);
      const ex = ext(xs), ey = ext(ys);
      return Math.max((ex[1] - ex[0]) / a, ey[1] - ey[0]);
    };
    let d = S.viewer.state.dist;
    if (fit) for (let it = 0; it < 30; it++) { const s0 = Math.max(fill(d, aExp) / 0.72, fill(d, aPage) / 0.88); if (Math.abs(s0 - 1) < 0.004) break; d *= Math.min(4, Math.max(0.25, s0)); }
    // (centreAt's distance is 1.1 span x box units per A - modelview's boxA from the grid, its extent not always 1)
    const MG = window.CelerisModelGeom, gr = MG.gridOf(hd), boxA = (hd.apix_file || 1) * Math.max(...gr.cz), ka = Math.max(...gr.ext) / boxA, vb = MG.voxToBox(hd);
    S.model.centreAt([0, 1, 2].map(k => (ctr[k] - vb.o[k]) / vb.s[k]), {span_a: d / (1.1 * ka), animate: false});
  }
  // centred on the interface at the view's own distance (a slab or depth fog through its centre)
  function ifCentre(G) { ifFrame(G, false); }
  Object.assign(page, {newLight, lightsBox, clipWheel, arm, syncHandles, lightPointer, ifGeom, ifOrient, ifFrame,
    ifCentre});
  Object.defineProperties(page, {
    armed: {get: () => armed, set: v_ => { armed = v_; }},
  });
};
