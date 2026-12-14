// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The micrograph tools: a small icon strip in a corner of every micrograph viewer (dash.js micrograph panel and Curate,
// pages.js particle size, picker.js, review.js, filamentpick.js, tm.js, stars.js gallery, bestmics.js, tomoview.js tilt
// browser), arithmetic in web/micgeom.js (node-tested: tests/test_micgeom.py).
//   Measure  (M; M again: Diameter, again: off)  drag a line (or click its two ends): length in Å and nm, its angle;
//            Diameter: drag across a particle, the circle with that diameter. Kept per micrograph in micrograph Å, so
//            they stay put through zoom, low-pass and a finer preview; Esc cancels / turns the tool off, Backspace
//            removes the last, the read-out's Copy / Clear. While a tool is on the viewer's own clicks and drags pause
//            (the strip's overlay takes the pointer); the wheel still zooms.
//   Zoom     viewers without a zoom of their own get one here (CSS transform + clip-path on the canvas: its
//            getBoundingClientRect follows, so the viewer's own clicks still land where they are made): the zoom tool
//            (drag pans), the wheel when zoomed / with a tool on / with Ctrl (trackpad pinch), middle-drag pans, + − 0.
//            Viewers that zoom themselves (picker, review, filament picking) keep theirs (their wheel, drag, + − 0); the
//            tools follow their view. Zoomed past the 1024 px preview, a viewer with `hires` loads a finer one
//            (micraw.png?size=2048 / 4096).
//   FFT      (F) the power spectrum of the part of the micrograph in view, as EPU's: a small square in the corner away
//            from the strip and the scale bar (bottom right; top right when the strip sits bottom right), from the
//            full-size micrograph file (/api/project/viewps.png: Thon rings to Nyquist at any zoom), made again when the
//            view rests; the pointer over it reads the resolution at that radius, a click makes it larger, the wheel
//            over it zooms the spectrum (its edge from Nyquist to 8 Å). Remembered (celeris-mt-fft, -fft-edge).
//            Only viewers that give `full()` (the micrograph's job and stem) show it.
//   Scale bar  on the view (remembered); Save image: the view as shown with its picks, measurements and a scale
//            bar; the whole picture as shown; the whole micrograph at full size from its file (micimage.png).
//   t = CelerisMicTools.attach({el, map() | apix(), key(), name(), full(), zoom, hires(size), fullWidth(), corner,
//       host, layers, noKeys, beforeSave(kind)}) -> {redraw(), previewSize(), detach(), view, measurements()}
//   beforeSave: a promise Save image waits for (a page showing a lossy picture draws the exact one first)
//   el: the canvas or img; map(): {k, x0, y0} with element pixel = (Å - x0) k (or apix(): Å per element pixel);
//   zoom: 'css' (default) | false | {by(f, clientX, clientY), pan(dx, dy), reset(), level()} for a viewer's own zoom.
(function () {
  'use strict';
  const G = window.CelerisMicGeom;
  const pref = (k, d) => { try { return localStorage.getItem('celeris-mt-' + k) ?? d; } catch (e) { return d; } };
  const keep = (k, v) => { try { localStorage.setItem('celeris-mt-' + k, String(v)); } catch (e) {} };
  const css = (el, n, d) => (getComputedStyle(el).getPropertyValue(n) || '').trim() || d;
  const STORE = new Map();                       // key -> measurements, for the page's life (any viewer, any re-render)
  const ALL = new Set();
  let current = null;                            // the instance the keys go to: the last one under the pointer
  const I = {
    line: '<path d="M3.5 16.5 16.5 3.5M2.5 13.5l4 4M13.5 2.5l4 4"/>',
    circle: '<circle cx="10" cy="10" r="6.5"/><path d="M5.4 14.6 14.6 5.4"/>',
    zoom: '<circle cx="8.5" cy="8.5" r="5"/><path d="M12.2 12.2 17 17M6.2 8.5h4.6M8.5 6.2v4.6"/>',
    bar: '<path d="M3 13h14M3 10v6M17 10v6"/>',
    save: '<path d="M10 3v9M6 8.5 10 12.5 14 8.5M4 15.5h12"/>',
    fft: '<rect x="3" y="3" width="14" height="14" rx="2"/><circle cx="10" cy="10" r="2.2"/><circle cx="10" cy="10" r="5.2" stroke-dasharray="2 1.6"/>',
    tools: '<path d="M3.5 16.5 16.5 3.5M2.5 13.5l4 4M13.5 2.5l4 4"/><circle cx="15.5" cy="15.5" r="2"/>',
    copy: '<rect x="7" y="7" width="9" height="9" rx="1.5"/><path d="M4 13V4h9"/>',
    clear: '<path d="M5 5l10 10M15 5 5 15"/>',
  };
  const svg = k => `<svg viewBox="0 0 20 20" aria-hidden="true">${I[k]}</svg>`;

  function style() {
    if (document.getElementById('mictools-css')) return;
    const s = document.createElement('style'); s.id = 'mictools-css';
    s.textContent = `
  .mt-ov { position: absolute; pointer-events: none; z-index: 5; touch-action: none;
    background: none !important; border: 0 !important; box-shadow: none !important; }   /* a page rule for its canvases (.szmic canvas: an opaque well) must not cover the micrograph */
  .mt-ov.on { pointer-events: auto; cursor: crosshair; }
  .mt-ov.pan { cursor: grab; } .mt-ov.panning { cursor: grabbing; }
  .mt-ui { position: absolute; z-index: 8; display: flex; flex-direction: column; gap: 4px; pointer-events: none; max-width: calc(100% - 12px); }
  .mt-ui.r { align-items: flex-end; }
  .mt-bar { pointer-events: auto; display: flex; gap: 1px; padding: 2px; border-radius: 8px; background: color-mix(in srgb, var(--raise, #242833) 86%, transparent);
    border: 1px solid var(--line, #333); box-shadow: 0 1px 6px rgba(0,0,0,.35); }
  .mt-bar button { width: 26px; height: 26px; min-width: 0; padding: 0; margin: 0; display: grid; place-items: center; background: transparent; border: 1px solid transparent;
    border-radius: 6px; color: var(--ink2, #aab); line-height: 1; font-size: 11px; font-weight: 600; }
  .mt-bar button:hover { background: var(--well, #1d212a); color: var(--ink, #eee); }
  .mt-bar button.on { background: var(--well, #1d212a); border-color: var(--data, #3ccfe0); color: var(--ink, #eee); }
  .mt-bar button.mt-z { width: auto; padding: 0 5px; color: var(--data, #3ccfe0); }
  .mt-bar svg { width: 16px; height: 16px; stroke: currentColor; fill: none; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; }
  .mt-ui.fold .mt-bar button:not(.mt-t) { display: none; }
  .mt-ui:not(.fold) .mt-bar button.mt-t { display: none; }
  .mt-read { pointer-events: auto; display: flex; align-items: center; gap: 4px; font-size: 12px; color: var(--ink, #eee); padding: 2px 3px 2px 8px; border-radius: 7px;
    background: color-mix(in srgb, var(--raise, #242833) 90%, transparent); border: 1px solid var(--line, #333); white-space: nowrap; max-width: 100%; overflow: hidden; }
  .mt-read b { font-weight: 600; font-variant-numeric: tabular-nums; } .mt-read .mt-n { color: var(--ink3, #889); }
  .mt-read button { width: 22px; height: 22px; min-width: 0; padding: 0; display: grid; place-items: center; background: transparent; border: 0; color: var(--ink2, #aab); }
  .mt-read button:hover { color: var(--ink, #eee); background: var(--well, #1d212a); }
  .mt-read svg { width: 14px; height: 14px; stroke: currentColor; fill: none; stroke-width: 1.6; stroke-linecap: round; }
  .mt-read[hidden], .mt-ui[hidden], .mt-menu[hidden] { display: none; }
  .mt-menu { pointer-events: auto; display: flex; flex-direction: column; min-width: 12rem; padding: 3px; border-radius: 8px; background: var(--raise, #242833);
    border: 1px solid var(--line, #333); box-shadow: 0 4px 16px rgba(0,0,0,.4); }
  .mt-menu button { text-align: left; background: transparent; border: 0; padding: 5px 8px; border-radius: 5px; font-size: 12.5px; color: var(--ink, #eee); min-width: 0; }
  .mt-menu button:hover { background: var(--well, #1d212a); }
  .mt-menu .muted { font-size: 11px; color: var(--ink3, #889); padding: 2px 8px 4px; white-space: normal; }
  .mt-fft { position: absolute; z-index: 7; box-sizing: border-box; border: 1px solid var(--line, #333); border-radius: 6px; overflow: hidden; background: #000;
    box-shadow: 0 1px 8px rgba(0,0,0,.45); cursor: zoom-in; touch-action: none; }
  .mt-fft.big { cursor: zoom-out; }
  .mt-fft[hidden] { display: none; }
  .mt-fft img { display: block; width: 100%; height: 100%; image-rendering: auto; opacity: 1; transition: opacity .15s; }
  .mt-fft.busy img { opacity: .55; }
  .mt-fft .mt-fl { position: absolute; left: 3px; bottom: 3px; padding: 0 4px; border-radius: 4px; font-size: 10.5px; line-height: 15px; color: #ddd;
    background: rgba(0,0,0,.7); pointer-events: none; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .mt-fft .mt-fh { position: absolute; right: 3px; top: 3px; padding: 0 4px; border-radius: 4px; font-size: 11px; line-height: 15px; color: var(--you, #F2B33D);
    background: rgba(0,0,0,.75); pointer-events: none; font-weight: 600; font-variant-numeric: tabular-nums; }
  .mt-fft .mt-fh:empty { display: none; }`;
    document.head.appendChild(s);
  }

  // the keys: the current instance only, before the page's own handlers (window, capture), and only for what it uses
  const typing = t => t && (t.tagName === 'INPUT' && !['range', 'checkbox', 'radio', 'button'].includes(t.type) || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);
  window.addEventListener('keydown', e => {
    ALL.forEach(t => { if (!t.alive()) t.detach(); });
    let t = current && current.alive() && current.shown() ? current : null;
    if (!t) { const vis = [...ALL].filter(x => x.shown()); t = vis.length === 1 ? vis[0] : null; }
    if (!t || typing(e.target) || e.altKey || e.metaKey || e.ctrlKey || document.querySelector('dialog[open]')) return;
    if (t.key(e)) { e.preventDefault(); e.stopImmediatePropagation(); }
  }, true);

  function attach(o) {
    style();
    const el = o.el, host = o.host || el.parentElement;
    if (!el || !host) return null;
    if (getComputedStyle(host).position === 'static') host.style.position = 'relative';
    const native = o.zoom && typeof o.zoom === 'object', cssZoom = !native && o.zoom !== false;
    const ov = document.createElement('canvas'); ov.className = 'mt-ov'; ov.setAttribute('aria-hidden', 'true');
    const ui = document.createElement('div'); ui.className = 'mt-ui';
    const corner = o.corner || 'tl';
    if (corner[1] === 'r') ui.classList.add('r');
    const tip = {
      line: 'Measure a distance (M): drag a line, or click its two ends · Esc stops · Backspace removes the last',
      circle: 'Measure a diameter (M twice): drag across a particle · Esc stops',
      zoom: 'Zoom and pan: drag pans, the wheel zooms (also middle-drag; + − 0)',
      bar: 'Scale bar on the view', fft: 'Power spectrum of the view (F): from the full-size micrograph, made again when the view rests; the pointer over it reads the resolution, a click enlarges it', save: 'Save image (PNG; the scale bar when it is on)', tools: 'Measure, zoom, scale bar, save image (M)'};
    const PN = o.panel || null;                  // the viewer's Tools panel: the strip's controls go into its groups
    if (PN) ui.innerHTML = `<div class="mt-read" hidden><span class="mt-v"></span><button data-a="copy" title="copy every measurement of this micrograph (tab-separated)" aria-label="copy the measurements">${svg('copy')}</button><button data-a="clear" title="clear the measurements of this micrograph" aria-label="clear the measurements">${svg('clear')}</button></div>`;
    else ui.innerHTML = `<div class="mt-bar" role="toolbar" aria-label="micrograph tools">
      <button class="mt-t" data-a="fold" title="${tip.tools}" aria-label="micrograph tools">${svg('tools')}</button>
      <button data-a="line" title="${tip.line}" aria-label="measure a distance" aria-pressed="false">${svg('line')}</button>
      <button data-a="circle" title="${tip.circle}" aria-label="measure a diameter" aria-pressed="false">${svg('circle')}</button>
      ${cssZoom ? `<button data-a="zoom" title="${tip.zoom}" aria-label="zoom and pan" aria-pressed="false">${svg('zoom')}</button>` : ''}
      ${o.bar === false ? '' : `<button data-a="bar" title="${tip.bar}" aria-label="scale bar" aria-pressed="false">${svg('bar')}</button>`}
      ${o.full ? `<button data-a="fft" title="${tip.fft}" aria-label="power spectrum of the view" aria-pressed="false">${svg('fft')}</button>` : ''}
      <button data-a="save" title="${tip.save}" aria-label="save image" aria-haspopup="menu">${svg('save')}</button>
      ${cssZoom ? '<button class="mt-z" data-a="reset" title="the whole micrograph (0)" hidden></button>' : ''}</div>
      <div class="mt-read" hidden><span class="mt-v"></span><button data-a="copy" title="copy every measurement of this micrograph (tab-separated)" aria-label="copy the measurements">${svg('copy')}</button><button data-a="clear" title="clear the measurements of this micrograph" aria-label="clear the measurements">${svg('clear')}</button></div>
      <div class="mt-menu" role="menu" hidden></div>`;
    host.appendChild(ov); host.appendChild(ui);
    const roots = [ui];
    if (PN) {                                    // Measure / Display (scale bar) / Save in the panel, the zoom in its bar
      const mk = (cls, html) => { const d = document.createElement('div'); d.className = cls; d.innerHTML = html; roots.push(d); return d; };
      PN.add('measure', mk('mtp-g mt-pm', `<div class="mtp-row" role="toolbar" aria-label="measure">
          <button type="button" data-a="line" aria-pressed="false" title="${tip.line}">${svg('line')}Distance</button>
          <button type="button" data-a="circle" aria-pressed="false" title="${tip.circle}">${svg('circle')}Diameter</button>
          ${cssZoom ? `<button type="button" data-a="zoom" aria-pressed="false" title="${tip.zoom}">${svg('zoom')}Zoom and pan</button>` : ''}</div>
        <div class="mtp-row"><button type="button" data-a="copy" title="copy every measurement of this micrograph (tab-separated)">${svg('copy')}Copy</button><button type="button" data-a="clear" title="clear the measurements of this micrograph">${svg('clear')}Clear</button></div>
        <div class="mtp-hint">Choose a tool, then drag on the micrograph (the panel closes). M: distance, again diameter, again off · Esc stops · Backspace removes the last · the wheel zooms while a tool is on, + − 0.</div>`));
      if (o.bar !== false) PN.add('display', mk('mt-pd', `<label class="tog"><input type="checkbox" data-a="bar"> Scale bar</label>`));
      if (o.full) PN.add('display', mk('mt-pd', `<label class="tog" title="${tip.fft}"><input type="checkbox" data-a="fft"> Power spectrum of the view (F)</label>`));
      PN.add('save', mk('mtp-save', `<button type="button" data-s="view" title="the view as shown, with the picks, the measurements and the scale bar when it is on">${svg('save')}This view</button>
        ${cssZoom ? '<button type="button" data-s="whole" title="the whole picture as shown at this zoom, with the picks, the measurements and the scale bar when it is on">The whole picture as shown</button>' : ''}
        ${o.full ? '<button type="button" data-s="full" title="from the micrograph file, low-passed as shown, with the scale bar when it is on, no picks">Whole micrograph, full size</button>' : ''}
        <div class="mtp-hint">PNG files named after the job and the micrograph. The full-size picture is made from the micrograph file: no picks.</div>`));
      if (cssZoom) { const z = mk('mt-pz', '<button type="button" class="mt-z" data-a="reset" title="the whole micrograph (0)" hidden></button>'); PN.slot('end').appendChild(z); }
    }
    const $ = s => { for (const r of roots) { const e = r.querySelector(s); if (e) return e; } return null; };
    const $$ = s => roots.flatMap(r => [...r.querySelectorAll(s)]);
    const S = {tool: '', pend: null, bar: o.bar !== false && pref('bar', '1') === '1', v: {z: 1, tx: 0, ty: 0}, pan: null, fold: false, ptrs: new Map(), pinch: null, asked: 1024, keyNow: '', fft: !!o.full && pref('fft', '0') === '1', fftBig: false, fftEdge: +pref('fft-edge', '0') || 0};
    const keyOf = () => String((o.key && o.key()) || '');
    const list = () => { const k = keyOf(); if (!STORE.has(k)) STORE.set(k, []); return STORE.get(k); };
    const natural = () => el.tagName === 'IMG' ? [el.naturalWidth, el.naturalHeight] : [el.width, el.height];
    const mapNow = () => {
      if (o.map) { const m = o.map(); return m && m.k > 0 ? m : null; }
      const a = o.apix && o.apix(); return a > 0 ? {k: 1 / a, x0: 0, y0: 0} : null;
    };
    const ready = () => { const [w, h] = natural(); return w > 0 && h > 0 && el.offsetWidth > 0; };
    // the element's layout box in the host (CSS px; a transform does not move it), and on the page
    const layoutBox = () => {
      let x = 0, y = 0, n = el;
      while (n && n !== host) { x += n.offsetLeft; y += n.offsetTop; n = n.offsetParent; if (n && n !== host && host.contains(n)) { x += n.clientLeft; y += n.clientTop; } }
      if (n !== host) {                        // (an offsetParent outside the host: from the page, minus our own zoom)
        const r = el.getBoundingClientRect(), h = host.getBoundingClientRect();
        return {x: r.left - h.left - S.v.tx, y: r.top - h.top - S.v.ty, w: el.offsetWidth, h: el.offsetHeight};
      }
      return {x, y, w: el.offsetWidth, h: el.offsetHeight};
    };
    const fit = () => getComputedStyle(el).objectFit;
    const content = () => {                    // the picture on the page (zoomed: the whole zoomed picture)
      const r = el.getBoundingClientRect(), [w, h] = natural();
      return G.contentRect({x: r.left, y: r.top, w: r.width, h: r.height}, w, h, fit());
    };
    const ovRect = () => ov.getBoundingClientRect();
    const visible = () => {                    // the part of the picture inside the element's box, page px
      const c = content(), b = ovRect();
      const x0 = Math.max(c.x, b.left), y0 = Math.max(c.y, b.top), x1 = Math.min(c.x + c.w, b.right), y1 = Math.min(c.y + c.h, b.bottom);
      return {x: x0, y: y0, w: Math.max(0, x1 - x0), h: Math.max(0, y1 - y0)};
    };
    const toClient = pA => { const m = mapNow(), [w, h] = natural(); return m ? G.toClient(pA, m, content(), w, h) : [NaN, NaN]; };
    const toA = (cx, cy) => { const m = mapNow(), [w, h] = natural(); return m ? G.toA(cx, cy, m, content(), w, h) : null; };
    const aPerClient = () => { const a = toA(0, 0), b = toA(100, 0); return a && b ? (b[0] - a[0]) / 100 : 0; };

    // ---------------------------------------------------------------- the CSS zoom of viewers without their own
    const layers = [el, ...(o.layers || [])];
    const applyZoom = () => {
      if (!cssZoom) return;
      const b = layoutBox(), v = S.v = G.clampView(S.v, b.w, b.h), on = v.z > 1.0001;
      layers.forEach(x => {
        x.style.transformOrigin = on ? '0 0' : '';
        x.style.transform = on ? `translate(${v.tx}px, ${v.ty}px) scale(${v.z})` : '';
        x.style.clipPath = on ? `inset(${G.clipInset(v, b.w, b.h).map(q => q.toFixed(2) + 'px').join(' ')})` : '';
      });
      const z = $('[data-a=reset]');
      if (z) { z.hidden = !on; z.textContent = '×' + (v.z < 10 ? v.z.toFixed(1) : Math.round(v.z)); }
      if (o.hires && on) { clearTimeout(S.hrT); S.hrT = setTimeout(hires, 250); }
      if (o.onZoom) o.onZoom(v.z);
      draw();
    };
    const zoomBy = (f, cx, cy) => {
      if (native) { o.zoom.by(f, cx, cy); draw(); return; }
      if (!cssZoom) return;
      const b = layoutBox(), r = ovRect();
      S.v = G.zoomAt(S.v, f, (cx ?? r.left + r.width / 2) - r.left, (cy ?? r.top + r.height / 2) - r.top, b.w, b.h, 16);
      applyZoom();
    };
    const panBy = (dx, dy) => {
      if (native) { if (o.zoom.pan) o.zoom.pan(dx, dy); draw(); return; }
      S.v = {z: S.v.z, tx: S.v.tx + dx, ty: S.v.ty + dy}; applyZoom();
    };
    const reset = () => { if (native) { if (o.zoom.reset) o.zoom.reset(); draw(); return; } S.v = {z: 1, tx: 0, ty: 0}; applyZoom(); };
    const level = () => native ? (o.zoom.level ? o.zoom.level() : 1) : S.v.z;
    const previewSize = () => o.hires ? G.hiresSize(layoutBox().w * (window.devicePixelRatio || 1), level(), o.fullWidth ? o.fullWidth() : 0) : 1024;
    function hires() {                         // a finer preview for this zoom (only ever finer: no reload going back)
      const s = previewSize();
      if (s > S.asked && s > natural()[0] * 1.2) { S.asked = s; o.hires(s); }
    }
    const wheelF = e => Math.exp(-Math.max(-120, Math.min(120, e.deltaY * (e.deltaMode === 1 ? 16 : 1))) * 0.0022);
    const onWheel = e => {
      if (!ready()) return;
      if (e.currentTarget === ov) { e.preventDefault(); zoomBy(wheelF(e), e.clientX, e.clientY); return; }
      if (!cssZoom || !(S.v.z > 1.0001 || e.ctrlKey)) return;     // (an unzoomed page scrolls as before)
      e.preventDefault(); zoomBy(wheelF(e), e.clientX, e.clientY);
    };
    el.addEventListener('wheel', onWheel, {passive: false});
    ov.addEventListener('wheel', onWheel, {passive: false});
    // middle-drag pans a CSS-zoomed picture before the viewer sees the press (capture on the element itself)
    const midDown = e => {
      if (!cssZoom || e.button !== 1 || !(S.v.z > 1.0001)) return;
      e.preventDefault(); e.stopImmediatePropagation();
      S.pan = {x: e.clientX, y: e.clientY, mid: true}; try { el.setPointerCapture(e.pointerId); } catch (er) {}
    };
    const midMove = e => { if (S.pan && S.pan.mid) { e.stopImmediatePropagation(); panBy(e.clientX - S.pan.x, e.clientY - S.pan.y); S.pan.x = e.clientX; S.pan.y = e.clientY; } };
    const midUp = e => { if (S.pan && S.pan.mid) { e.stopImmediatePropagation(); S.pan = null; } };
    el.addEventListener('pointerdown', midDown, true); el.addEventListener('pointermove', midMove, true); el.addEventListener('pointerup', midUp, true);
    el.addEventListener('auxclick', e => { if (e.button === 1 && cssZoom && S.v.z > 1.0001) e.preventDefault(); });

    // ---------------------------------------------------------------- the tools on the overlay
    const setTool = t => {
      S.tool = S.tool === t ? '' : t; S.pend = null;
      ov.classList.toggle('on', !!S.tool); ov.classList.toggle('pan', S.tool === 'zoom');
      $$('[data-a]').forEach(b => { if (['line', 'circle', 'zoom'].includes(b.dataset.a)) { b.classList.toggle('on', b.dataset.a === S.tool); b.setAttribute('aria-pressed', b.dataset.a === S.tool); } });
      if (S.tool) current = api;
      readout(); draw();
    };
    const pt = e => toA(e.clientX, e.clientY);
    const commit = () => {
      const p = S.pend; S.pend = null;
      if (p && G.distance(p.a, p.b) > 0) list().push({kind: p.kind, a: p.a, b: p.b});
      readout(); draw();
    };
    ov.addEventListener('pointerdown', e => {
      current = api;
      S.ptrs.set(e.pointerId, [e.clientX, e.clientY]);
      try { ov.setPointerCapture(e.pointerId); } catch (er) {}
      if (S.ptrs.size === 2) {                 // two fingers: pinch zoom (and pan)
        const [a, b] = [...S.ptrs.values()];
        S.pinch = {d: Math.hypot(a[0] - b[0], a[1] - b[1]), c: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]}; S.pend = null; S.pan = null; return;
      }
      if (e.button === 1 || S.tool === 'zoom' && e.button === 0) {
        e.preventDefault(); S.pan = {x: e.clientX, y: e.clientY}; ov.classList.add('panning'); return;
      }
      if (e.button !== 0 || !mapNow()) return;
      const p = pt(e);
      if (S.pend && S.pend.click) { S.pend.b = p; commit(); return; }
      S.pend = {kind: S.tool === 'circle' ? 'circle' : 'line', a: p, b: p, x: e.clientX, y: e.clientY, click: false};
      draw();
    });
    ov.addEventListener('pointermove', e => {
      if (S.ptrs.has(e.pointerId)) S.ptrs.set(e.pointerId, [e.clientX, e.clientY]);
      if (S.pinch && S.ptrs.size === 2) {
        const [a, b] = [...S.ptrs.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]), c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        if (S.pinch.d > 0) zoomBy(d / S.pinch.d, c[0], c[1]);
        panBy(c[0] - S.pinch.c[0], c[1] - S.pinch.c[1]); S.pinch = {d, c}; return;
      }
      if (S.pan) { panBy(e.clientX - S.pan.x, e.clientY - S.pan.y); S.pan.x = e.clientX; S.pan.y = e.clientY; return; }
      if (S.pend && (e.buttons & 1 || S.pend.click)) { S.pend.b = pt(e) || S.pend.b; draw(); }
    });
    const up = e => {
      S.ptrs.delete(e.pointerId);
      if (S.pinch) { if (S.ptrs.size < 2) S.pinch = null; return; }
      if (S.pan) { S.pan = null; ov.classList.remove('panning'); return; }
      if (!S.pend || S.pend.click) return;
      if (Math.hypot(e.clientX - S.pend.x, e.clientY - S.pend.y) > 3) { S.pend.b = pt(e) || S.pend.b; commit(); }
      else { S.pend.click = true; readout(); }               // a click: the next click is the other end
    };
    ov.addEventListener('pointerup', up); ov.addEventListener('pointercancel', up);
    ov.addEventListener('contextmenu', e => { if (S.tool) e.preventDefault(); });
    // the overlay's events are the tools' own: never the host's (a tomogram slice's crosshair, a lightbox's close ...)
    ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'click', 'dblclick', 'wheel', 'contextmenu', 'mousedown', 'mouseup'].forEach(t => ov.addEventListener(t, e => e.stopPropagation()));
    const hoverOn = () => { current = api; };
    el.addEventListener('pointerenter', hoverOn); ov.addEventListener('pointerenter', hoverOn); ui.addEventListener('pointerenter', hoverOn);

    // ---------------------------------------------------------------- drawing: the measurements and the scale bar
    function paint(g, toPx, u, vis, withBar) {
      const ms = list().concat(S.pend ? [S.pend] : []);
      const col = css(host, '--you', '#F2B33D'), font = css(document.body, '--font', '') || getComputedStyle(document.body).fontFamily || 'sans-serif';
      g.lineCap = 'round'; g.lineJoin = 'round';
      const label = (x, y, t) => {
        g.font = `600 ${Math.round(12.5 * u)}px ${font}`;
        const w = g.measureText(t).width + 10 * u, h = 18 * u;
        if (x < vis.x - 40 * u || x > vis.x + vis.w || y < vis.y || y > vis.y + vis.h + 20 * u) return;     // (its measurement is out of view)
        x = Math.min(Math.max(x, vis.x + 2 * u), vis.x + vis.w - w - 2 * u); y = Math.min(Math.max(y, vis.y + h + 2 * u), vis.y + vis.h - 2 * u);
        g.fillStyle = 'rgba(10,12,16,.78)'; g.beginPath(); g.roundRect ? g.roundRect(x, y - h, w, h, 4 * u) : g.rect(x, y - h, w, h); g.fill();
        g.fillStyle = col; g.fillText(t, x + 5 * u, y - 5 * u);
      };
      ms.forEach(m => {
        const a = toPx(m.a), b = toPx(m.b);
        if (!isFinite(a[0]) || !isFinite(b[0])) return;
        g.beginPath();
        if (m.kind === 'circle') {
          const c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], r = Math.hypot(b[0] - a[0], b[1] - a[1]) / 2;
          g.arc(c[0], c[1], r, 0, 2 * Math.PI); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]);
        } else {
          const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = -(b[1] - a[1]) / L * 5 * u, ny = (b[0] - a[0]) / L * 5 * u;
          g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]);
          g.moveTo(a[0] - nx, a[1] - ny); g.lineTo(a[0] + nx, a[1] + ny); g.moveTo(b[0] - nx, b[1] - ny); g.lineTo(b[0] + nx, b[1] + ny);
        }
        g.strokeStyle = 'rgba(0,0,0,.7)'; g.lineWidth = 3.6 * u; g.setLineDash([]); g.stroke();
        g.strokeStyle = col; g.lineWidth = 1.6 * u; g.setLineDash(m === S.pend ? [5 * u, 3 * u] : []); g.stroke(); g.setLineDash([]);
        const t = G.measureText(m);
        if (m.kind === 'circle') { const c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], r = Math.hypot(b[0] - a[0], b[1] - a[1]) / 2; label(c[0] + r * 0.72 + 4 * u, c[1] - r * 0.72, t); }
        else label((a[0] + b[0]) / 2 + 6 * u, (a[1] + b[1]) / 2 - 7 * u, t);
      });
      const apc = aPerClient() / u;                 // Å per pixel of g (u: g's pixels per page px)
      if (withBar && vis.w > 40 && apc > 0) {
        const pxPerA = 1 / apc, L = G.niceBar(vis.w * apc), lpx = L * pxPerA, th = Math.max(3, 4 * u), mg = 12 * u;
        const x = vis.x + mg, y = vis.y + vis.h - mg;
        g.fillStyle = 'rgba(0,0,0,.75)'; g.fillRect(x - 1.5 * u, y - th - 1.5 * u, lpx + 3 * u, th + 3 * u);
        g.fillStyle = '#fff'; g.fillRect(x, y - th, lpx, th);
        g.font = `600 ${Math.round(13 * u)}px ${font}`; g.lineWidth = 3 * u; g.strokeStyle = 'rgba(0,0,0,.8)';
        g.strokeText(G.barLabel(L), x, y - th - 6 * u); g.fillText(G.barLabel(L), x, y - th - 6 * u);
      }
    }
    let sig = '';
    function draw() {
      if (!el.isConnected) return;
      const show = shown();
      ui.hidden = !show; ov.style.display = show ? '' : 'none';
      if (!show) { if (fe) fe.hidden = true; return; }
      const b = layoutBox(), dpr = Math.min(2, window.devicePixelRatio || 1);
      ov.style.left = b.x + 'px'; ov.style.top = b.y + 'px'; ov.style.width = b.w + 'px'; ov.style.height = b.h + 'px';
      const W = Math.round(b.w * dpr), H = Math.round(b.h * dpr);
      if (ov.width !== W || ov.height !== H) { ov.width = W; ov.height = H; }
      placeUI(b); placeFFT();
      const g = ov.getContext('2d'); g.clearRect(0, 0, W, H);
      const r = ovRect(); if (!r.width) return;
      const vis0 = visible(), vis = {x: (vis0.x - r.left) * dpr, y: (vis0.y - r.top) * dpr, w: vis0.w * dpr, h: vis0.h * dpr};
      g.save(); g.beginPath(); g.rect(vis.x, vis.y, vis.w, vis.h); g.clip();
      paint(g, p => { const c = toClient(p); return [(c[0] - r.left) * dpr, (c[1] - r.top) * dpr]; }, dpr, vis, S.bar);
      g.restore();
      sig = signature();
    }
    function placeUI(b) {
      const narrow = b.w < 300, x = corner[1] === 'r' ? null : b.x + 6, y = corner[0] === 'b' ? null : b.y + 6;
      ui.classList.toggle('fold', !PN && narrow && !S.fold);
      ui.style.left = x == null ? '' : x + 'px'; ui.style.top = y == null ? '' : y + 'px';
      const hb = host.clientWidth, hh = host.clientHeight;
      ui.style.right = x == null ? (hb - b.x - b.w + 6) + 'px' : ''; ui.style.bottom = y == null ? (hh - b.y - b.h + 6) + 'px' : '';
      ui.style.maxWidth = Math.max(60, b.w - 12) + 'px';
    }
    function signature() {
      const r = el.getBoundingClientRect(), m = mapNow() || {}, [w, h] = natural(), b = ovRect();
      return [r.left, r.top, r.width, r.height, b.left, b.top, b.width, b.height, m.k, m.x0, m.y0, w, h, keyOf(), el.offsetWidth].join(',');
    }
    // the viewers redraw on their own (stepping micrographs, their zoom, a resize): follow them once per frame, cheaply
    let raf = 0;
    const tick = () => {
      raf = 0;
      if (!alive()) { detach(); return; }
      if (keyOf() !== S.keyNow) { S.keyNow = keyOf(); S.pend = null; S.asked = Math.max(1024, natural()[0]); readout(); }
      if (signature() !== sig) draw();
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => { if (cssZoom) applyZoom(); else draw(); }) : null;
    if (ro) ro.observe(el);

    // ---------------------------------------------------------------- the read-out, the menu, the strip
    function readout() {
      const r = $('.mt-read'), ms = list();
      const txt = S.pend && S.pend.click ? `click the other end${S.pend.kind === 'circle' ? ' of the diameter' : ''}` : ms.length ? `<b>${G.measureText(ms[ms.length - 1])}</b>${ms.length > 1 ? ` <span class="mt-n">· ${ms.length}</span>` : ''}`
        : S.tool === 'line' ? 'drag a line' : S.tool === 'circle' ? 'drag across a particle' : '';
      r.hidden = !txt; $('.mt-v').innerHTML = txt;
      r.querySelectorAll('button').forEach(b => { b.hidden = !ms.length; });
    }
    async function copy() {
      const t = G.copyText(list()); if (!t) return;
      try { await navigator.clipboard.writeText(t); }
      catch (e) { const a = document.createElement('textarea'); a.value = t; a.style.position = 'fixed'; a.style.opacity = '0'; document.body.appendChild(a); a.select(); try { document.execCommand('copy'); } catch (er) {} a.remove(); }
      const v = $('.mt-v'), was = v.innerHTML; v.textContent = 'copied'; setTimeout(() => { if (v.textContent === 'copied') v.innerHTML = was; }, 900);
    }
    const baseName = () => { const n = o.name ? o.name() : keyOf(); return Array.isArray(n) ? n : [n]; };
    const fileName = suffix => G.fileName(...baseName(), suffix);
    const download = (blobOrUrl, name) => {
      const a = document.createElement('a'); a.download = name;
      a.href = typeof blobOrUrl === 'string' ? blobOrUrl : URL.createObjectURL(blobOrUrl);
      document.body.appendChild(a); a.click(); a.remove();
      if (typeof blobOrUrl !== 'string') setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    };
    // the view as shown (whole = the whole picture at the element's own pixels): the element's pixels, the measurements
    // and a scale bar on top
    function snapshot(whole) {
      const [w, h] = natural(), c = content(), V = whole ? c : visible(); if (!V.w || !V.h || !w) return null;
      const sx = (V.x - c.x) * w / c.w, sy = (V.y - c.y) * h / c.h, sw = V.w * w / c.w, sh = V.h * h / c.h;
      const dpr = window.devicePixelRatio || 1, s = Math.min(4096 / Math.max(V.w, V.h), Math.max(dpr, sw / V.w));
      const out = document.createElement('canvas'); out.width = Math.round(V.w * s); out.height = Math.round(V.h * s);
      const g = out.getContext('2d'); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
      (o.stack || [el]).forEach(x => g.drawImage(x, sx, sy, sw, sh, 0, 0, out.width, out.height));    // (layers of one size)
      paint(g, p => { const q = toClient(p); return [(q[0] - V.x) * s, (q[1] - V.y) * s]; }, s, {x: 0, y: 0, w: out.width, h: out.height}, S.bar);   // (the scale bar as shown: its switch)
      return out;
    }
    function menu() {
      const m = $('.mt-menu');
      if (!m.hidden) { m.hidden = true; return; }
      const full = o.full && o.full(), zoomed = level() > 1.0001;
      m.innerHTML = `<button data-s="view" role="menuitem">This view${zoomed ? ' (zoomed)' : ''}</button>
        ${cssZoom && zoomed ? '<button data-s="whole" role="menuitem">The whole picture as shown</button>' : ''}
        ${full ? '<button data-s="full" role="menuitem">Whole micrograph, full size</button><div class="muted">full size: from the micrograph file, low-passed and with the grey levels as shown, the scale bar when it is on, no picks</div>' : '<div class="muted">as shown, with the picks, the measurements and the scale bar when it is on</div>'}`;
      m.hidden = false;
      m.querySelectorAll('[data-s]').forEach(b => b.onclick = ev => { ev.stopPropagation(); m.hidden = true; save(b.dataset.s); });
    }
    function save(kind) {
      const zoomed = level() > 1.0001;
      {
        if (kind === 'full') {
          const f = o.full && o.full(); if (!f) return;            // (no micrograph shown yet)
          // (grey levels as the page shows them: web/micdisplay.js's choice, the page's contrast)
          const md = window.CelerisMicDisplay ? CelerisMicDisplay.query() : {};
          const q = Object.entries(Object.assign({job: f.job, stem: f.stem, size: f.size || 0, lowpass: f.lowpass ?? 20, contrast: f.contrast ?? 1, bar_a: S.bar ? 0 : -1, name: G.fileName(...baseName(), 'full').replace(/\.png$/, '')}, md))
            .map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join('&');
          const u = '/api/project/micimage.png?' + q;
          download(typeof withProject === 'function' ? withProject(u) : u, fileName('full')); return;
        }
        // (o.beforeSave: a promise to wait for first - a page drawing a lossy display picture puts the exact one in)
        Promise.resolve(o.beforeSave ? o.beforeSave(kind) : null).catch(() => {}).then(() => {
          const cv = snapshot(kind === 'whole'); if (!cv) return;
          cv.toBlob(bl => { if (bl) download(bl, fileName(kind === 'whole' ? 'whole' : zoomed ? 'view' : '')); }, 'image/png');
        });
      }
    }
    const docDown = e => { const m = $('.mt-menu'); if (m && !m.hidden && !ui.contains(e.target)) m.hidden = true; };
    document.addEventListener('pointerdown', docDown, true);
    $$('[data-s]').forEach(b => b.addEventListener('click', e => { e.stopPropagation(); save(b.dataset.s); }));
    $$('[data-a]').forEach(b => b.addEventListener('click', e => {
      e.stopPropagation();
      const a = b.dataset.a;
      if (a === 'fold') { S.fold = true; draw(); return; }
      if (a === 'line' || a === 'circle' || a === 'zoom') { if (PN && !ui.contains(b) && S.tool !== a) PN.close(); return setTool(a); }
      if (a === 'bar') { S.bar = !S.bar; keep('bar', S.bar ? '1' : '0'); bar(); draw(); return; }
      if (a === 'fft') { toggleFFT(); return; }
      if (a === 'save') return menu();
      if (a === 'reset') return reset();
      if (a === 'copy') return copy();
      if (a === 'clear') { list().length = 0; S.pend = null; readout(); draw(); }
    }));
    ui.addEventListener('pointerdown', e => e.stopPropagation());
    const bar = () => { const b = $('[data-a=bar]'); if (b) { if (b.type === 'checkbox') b.checked = S.bar; else { b.classList.toggle('on', S.bar); b.setAttribute('aria-pressed', S.bar); } } };
    bar();

    // ---------------------------------------------------------------- the power spectrum of the view (F), as EPU's
    // A small square in the picture's corner away from the strip and the scale bar: bottom right, top right when the
    // strip sits bottom right. Made from the full-size micrograph by the dashboard for the part in view, once the view
    // has rested (FFT_REST_MS); the last picture stays (dimmed) while the next is made.
    const FFT_REST_MS = 350;
    const fe = o.full ? document.createElement('div') : null;
    if (fe) {
      fe.className = 'mt-fft'; fe.hidden = true; fe.setAttribute('role', 'img');
      fe.innerHTML = '<img alt="" draggable="false"><span class="mt-fl"></span><span class="mt-fh"></span>';
      fe.title = 'Power spectrum of the view (from the full-size micrograph). Wheel: zoom the spectrum; click: larger / smaller; F hides it';
      host.appendChild(fe);
      ['pointerdown', 'pointerup', 'click', 'dblclick', 'wheel', 'contextmenu', 'mousedown', 'mouseup'].forEach(t => fe.addEventListener(t, e => e.stopPropagation()));
      fe.addEventListener('click', () => { S.fftBig = !S.fftBig; fe.classList.toggle('big', S.fftBig); placeFFT(); });
      fe.addEventListener('pointermove', e => {          // the resolution at the pointer's radius
        const r = fe.getBoundingClientRect(), h = r.width / 2, d = Math.hypot(e.clientX - r.left - h, e.clientY - r.top - h);
        const ny = S.fftNy || 0;
        fe.querySelector('.mt-fh').textContent = ny > 0 && d > 2 && d <= h * 1.0001 ? `${(ny * h / d).toFixed(d > h * 0.5 ? 2 : 1)} Å` : '';
      });
      fe.addEventListener('pointerleave', () => { fe.querySelector('.mt-fh').textContent = ''; });
      fe.addEventListener('wheel', e => {                // zoom the spectrum: the edge's resolution, Nyquist .. 8 Å
        e.preventDefault();
        const ny = S.fftNyq || 0; if (!(ny > 0)) return;
        const cur = Math.max(ny, S.fftEdge || ny), next = Math.min(8, Math.max(ny, cur * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
        S.fftEdge = next <= ny * 1.01 ? 0 : +next.toFixed(2); keep('fft-edge', S.fftEdge);
        fftReq.key = ''; placeFFT();
      }, {passive: false});
    }
    const fftReq = {key: '', t: 0, url: ''};
    function placeFFT() {
      if (!fe) return;
      const on = S.fft && shown();
      fe.hidden = !on; if (!on) return;
      const v = visible(), hr = host.getBoundingClientRect();
      if (!(v.w > 80 && v.h > 80)) { fe.hidden = true; return; }
      const side = Math.round(Math.min(S.fftBig ? 360 : 168, (S.fftBig ? 0.6 : 0.32) * Math.min(v.w, v.h)));
      const top = corner === 'br';                  // (the strip's corner: then the top right)
      fe.style.width = fe.style.height = side + 'px';
      fe.style.left = (v.x + v.w - hr.left - host.clientLeft + host.scrollLeft - side - 8) + 'px';
      fe.style.top = (top ? v.y - hr.top - host.clientTop + host.scrollTop + 8 : v.y + v.h - hr.top - host.clientTop + host.scrollTop - side - 8) + 'px';
      // the part in view, in micrograph Å, rounded so a still view asks once
      const f = o.full(); if (!f || !f.stem) return;
      const a = toA(v.x, v.y), b = toA(v.x + v.w, v.y + v.h); if (!a || !b) return;
      const q = [a[0], a[1], b[0], b[1]].map(x => Math.max(0, Math.round(x / 20) * 20));
      const key = [f.job, f.stem, ...q, S.fftEdge].join('|');
      if (key === fftReq.key) return;
      fftReq.key = key; clearTimeout(fftReq.t);
      fe.classList.add('busy');
      fftReq.t = setTimeout(() => fetchFFT(f, q, key), FFT_REST_MS);
    }
    async function fetchFFT(f, q, key) {
      const u0 = `/api/project/viewps.png?job=${encodeURIComponent(f.job)}&stem=${encodeURIComponent(f.stem)}&x0=${q[0]}&y0=${q[1]}&x1=${q[2]}&y1=${q[3]}&size=360&edge=${S.fftEdge || 0}`;
      const u = typeof withProject === 'function' ? withProject(u0) : u0;
      try {
        const r = await fetch(u);
        if (key !== fftReq.key) return;              // (the view moved on meanwhile)
        if (!r.ok) throw new Error(r.status);
        const nyq = parseFloat(r.headers.get('X-Celeris-Nyquist') || '0'), ny = parseFloat(r.headers.get('X-Celeris-Edge') || '0') || nyq, bl = await r.blob();
        if (key !== fftReq.key) return;
        if (fftReq.url) URL.revokeObjectURL(fftReq.url);
        fftReq.url = URL.createObjectURL(bl); S.fftNy = ny; S.fftNyq = nyq;
        fe.querySelector('img').src = fftReq.url;
        fe.querySelector('.mt-fl').textContent = ny > 0 ? `edge ${ny.toFixed(2)} Å` : '';
        fe.setAttribute('aria-label', `power spectrum of the view, edge ${ny.toFixed(2)} Å`);
      } catch (e) {
        if (key === fftReq.key) fe.querySelector('.mt-fl').textContent = 'no spectrum';
      } finally { if (key === fftReq.key) fe.classList.remove('busy'); }
    }
    const fftBtn = () => { const b = $('[data-a=fft]'); if (b) { if (b.type === 'checkbox') b.checked = S.fft; else { b.classList.toggle('on', S.fft); b.setAttribute('aria-pressed', S.fft); } } };
    const toggleFFT = () => { if (!fe) return false; S.fft = !S.fft; keep('fft', S.fft ? '1' : '0'); fftBtn(); placeFFT(); return true; };
    fftBtn();

    // keys: M measure (again: diameter, again: off), Esc, Backspace, and + − 0 for the CSS zoom
    function key(e) {
      const k = e.key, no = o.noKeys || [];
      if (no.includes(k.toLowerCase())) return false;
      const mn = $('.mt-menu'), menuOn = !!mn && !mn.hidden;
      if (k === 'Escape' && (S.pend || S.tool || menuOn)) { if (menuOn) mn.hidden = true; else if (S.pend) { S.pend = null; readout(); draw(); } else setTool(S.tool); return true; }
      if ((k === 'f' || k === 'F') && fe) return toggleFFT();
      if ((k === 'Backspace' || k === 'Delete') && S.tool && list().length) { list().pop(); readout(); draw(); return true; }
      if (!cssZoom) return false;
      if (k === '+' || k === '=') { zoomBy(1.25); return true; }
      if (k === '-' || k === '_') { if (S.v.z <= 1.0001) return false; zoomBy(0.8); return true; }
      if (k === '0' && S.v.z > 1.0001) { reset(); return true; }
      return false;
    }
    function shown() { return el.isConnected && el.offsetWidth > 0 && el.offsetHeight > 0 && el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden'; }
    function alive() { return el.isConnected && host.isConnected; }
    function detach() {
      ALL.delete(api); if (current === api) current = null;
      if (raf) cancelAnimationFrame(raf); raf = 0;
      if (ro) ro.disconnect();
      document.removeEventListener('pointerdown', docDown, true);
      el.removeEventListener('wheel', onWheel); el.removeEventListener('pointerdown', midDown, true); el.removeEventListener('pointerenter', hoverOn);
      el.removeEventListener('pointermove', midMove, true); el.removeEventListener('pointerup', midUp, true);
      if (el.isConnected) { S.v = {z: 1, tx: 0, ty: 0}; layers.forEach(x => { x.style.transform = x.style.clipPath = x.style.transformOrigin = ''; }); }
      ov.remove(); ui.remove(); roots.slice(1).forEach(r => r.remove());
      if (fe) { clearTimeout(fftReq.t); fe.remove(); if (fftReq.url) URL.revokeObjectURL(fftReq.url); }
    }
    // M: the distance tool, M again the diameter, a third time off
    const cycle = () => setTool(S.tool === 'line' ? 'circle' : S.tool === 'circle' ? 'circle' : 'line');
    const api = {redraw: draw, previewSize, detach, shown, alive, id: keyOf, view: () => Object.assign({}, S.v), level, zoomBy, reset, setTool,
      key: e => ((e.key === 'm' || e.key === 'M') && !(o.noKeys || []).includes('m') ? (cycle(), true) : key(e)),
      measurements: () => list().map(m => ({kind: m.kind, a: m.a.slice(), b: m.b.slice(), value: m.kind === 'circle' ? G.circle(m.a, m.b).d : G.distance(m.a, m.b)})),
      toClient, toA, snapshot, el, ov, ui, panel: PN,
      button: a => $(`[data-a="${a}"]`),
      reveal(a) { const b = $(`[data-a="${a}"]`); if (PN && b && !ui.contains(b)) { const g = b.closest('.mtp-g[data-g]'); if (g) PN.show(g.dataset.g); } return b; }};
    ALL.add(api);
    S.keyNow = keyOf();
    readout();
    if (cssZoom) applyZoom(); else draw();
    return api;
  }
  // the viewers that zoom themselves (picker.js, review.js, filamentpick.js): view {W, H, k, z, ox, oy}, canvas pixel =
  // (u - ox) k z with u = (Å / apix + 0.5) / bin; their zoom as the tools' `zoom`, their view as the tools' `map`
  function viewZoom(cv, vw, clamp, redraw, zmax = 8) {
    const at = (v, cx, cy) => { const b = cv.getBoundingClientRect(), d = cv.width / b.width, s = v.k * v.z; return [v.ox + (cx - b.left) * d / s, v.oy + (cy - b.top) * d / s]; };
    return {
      by(f, cx, cy) {
        const v = vw(); if (!v) return;
        const b = cv.getBoundingClientRect(), [u, w] = at(v, cx ?? b.left + b.width / 2, cy ?? b.top + b.height / 2), z = Math.min(zmax, Math.max(1, v.z * f));
        v.ox = u - (u - v.ox) * v.z / z; v.oy = w - (w - v.oy) * v.z / z; v.z = z; clamp(); redraw();
      },
      pan(dx, dy) { const v = vw(); if (!v) return; const b = cv.getBoundingClientRect(), k = cv.width / b.width / (v.k * v.z); v.ox -= dx * k; v.oy -= dy * k; clamp(); redraw(); },
      reset() { const v = vw(); if (v) { v.z = 1; v.ox = v.oy = 0; redraw(); } },
      level: () => { const v = vw(); return v ? v.z : 1; },
    };
  }
  const viewMap = (v, apix, bin) => { if (!v || !(apix > 0 && bin > 0) || !v.k) return null; const s = v.k * v.z, a = apix * bin; return {k: s / a, x0: (v.ox - 0.5 / bin) * a, y0: (v.oy - 0.5 / bin) * a}; };
  // ------------------------------------------------------------------------------------------------ the Tools panel
  // A micrograph viewer's controls in one place (star, measurements and the other features under one element that
  // expands): a bar above the micrograph (‹ › and the number, the name, the star, the
  // zoom, Tools ▾) and one panel over the micrograph's corner with the controls in groups - Display, Picks, Measure,
  // Star & tags, Save. Whether it is open and the group last open are remembered (localStorage celeris-mtp-open /
  // celeris-mtp-group). The modules that add a control add it here:
  //   P = CelerisMicTools.panel({host, before?, label?}) -> {bar, slot(name), add(group, content, {first}), group(g),
  //       show(g), open(), close(), toggle(), isOpen(), label(g, text), root}
  //   CelerisMicTools.add(group, content, where): the same, for the panel of the viewer around `where`
  //   host: the element around the micrograph (the bar goes first in it, or before `before`); slots of the bar: 'nav'
  //   (‹ ›), 'name', 'star', 'end' (before Tools ▾). content: an element or HTML.
  const GROUPS = [['display', 'Display'], ['picks', 'Picks'], ['membranes', 'Membranes'], ['measure', 'Measure'], ['star', 'Star & tags'], ['save', 'Save']];
  const PANELS = new WeakMap();
  function pstyle() {
    if (document.getElementById('mictools-panel-css')) return;
    const s = document.createElement('style'); s.id = 'mictools-panel-css';
    s.textContent = `
  .mtp-host { position: relative; }
  .mtp-bar { display: flex; align-items: center; gap: 6px; min-height: 34px; padding: 3px 6px; box-sizing: border-box; background: var(--surface, #1b1e26);
    border-bottom: 1px solid var(--line, #333); font-size: 12.5px; color: var(--ink2, #aab); container-type: inline-size; min-width: 0; }
  .mtp-bar > span { display: inline-flex; align-items: center; gap: 4px; flex: none; }
  .mtp-bar > span:empty { display: none; }
  .mtp-bar > .mtp-name { flex: 1 1 auto; min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; display: block; }
  .mtp-bar > .mtp-name > * { white-space: nowrap; }
  .mtp-bar .mtp-nav input[type=range] { width: clamp(60px, 18cqi, 180px); }
  @container (max-width: 30rem) { .mtp-bar .mtp-nav input[type=range] { display: none; } }
  .mtp-bar button { min-width: 0; padding: 2px 8px; line-height: 1.3; font-size: 12.5px; }
  .mtp-bar .mtp-t { flex: none; display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
  .mtp-bar .mtp-t[aria-expanded=true] { border-color: var(--data, #3ccfe0); color: var(--ink, #eee); }
  .mtp-bar .mtp-t svg { width: 15px; height: 15px; stroke: currentColor; fill: none; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; }
  .mtp { position: absolute; z-index: 9; right: 6px; width: min(24rem, calc(100% - 12px)); display: flex; flex-direction: column; box-sizing: border-box;
    background: color-mix(in srgb, var(--raise, #242833) 97%, transparent); border: 1px solid var(--line, #333); border-radius: 10px; box-shadow: 0 8px 28px rgba(0,0,0,.45);
    color: var(--ink2, #aab); font-size: 12.5px; }
  .mtp[hidden] { display: none; }
  .mtp-tabs { display: flex; flex-wrap: wrap; gap: 2px; padding: 5px 5px 0; border-bottom: 1px solid var(--line, #333); align-items: flex-end; }
  .mtp-tabs button { min-width: 0; padding: 4px 9px 5px; font-size: 12px; border: 1px solid transparent; border-bottom: 0; border-radius: 7px 7px 0 0; background: transparent; color: var(--ink2, #aab); }
  .mtp-tabs button:hover { color: var(--ink, #eee); }
  .mtp-tabs button.on { background: var(--well, #1d212a); border-color: var(--line, #333); color: var(--ink, #eee); margin-bottom: -1px; padding-bottom: 6px; }
  .mtp-tabs button[hidden] { display: none; }
  .mtp-tabs .mtp-x { margin-left: auto; align-self: center; padding: 2px 7px; border: 0; font-size: 14px; }
  .mtp-body { overflow: auto; padding: 10px 12px 12px; min-height: 0; background: var(--well, #1d212a); border-radius: 0 0 10px 10px; }
  .mtp-g, .mtp-part { display: flex; flex-direction: column; gap: 10px; } .mtp-g[hidden] { display: none; }
  .mtp-g .tog { margin: 0; }
  .mtp-g .psm > .menu-list { position: static; margin-top: 6px; box-shadow: none; }
  .mtp-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .mtp-row button { display: inline-flex; align-items: center; gap: 5px; }
  .mtp-row button.on { border-color: var(--data, #3ccfe0); color: var(--ink, #eee); }
  .mtp-row svg { width: 15px; height: 15px; stroke: currentColor; fill: none; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; }
  .mtp-hint { font-size: 11.5px; color: var(--ink3, #889); line-height: 1.35; }
  .mtp-save { display: flex; flex-direction: column; gap: 6px; align-items: flex-start; }`;
    document.head.appendChild(s);
  }
  const pget = (k, d) => { try { return localStorage.getItem('celeris-mtp-' + k) ?? d; } catch (e) { return d; } };
  const pset = (k, v) => { try { localStorage.setItem('celeris-mtp-' + k, String(v)); } catch (e) {} };
  function panel(o) {
    pstyle();
    const host = o.host;
    host.classList.add('mtp-host');
    const bar = document.createElement('div'); bar.className = 'mtp-bar';
    bar.innerHTML = `<span class="mtp-nav"></span><span class="mtp-name"></span><span class="mtp-star"></span><span class="mtp-end"></span>
      <button type="button" class="mtp-t quiet" aria-expanded="false" aria-haspopup="true" title="${o.title || 'display, picks, measure, star and tags, save image: every control of this micrograph'}">${svg('tools')}${o.label || 'Tools'} ▾</button>`;
    const box = document.createElement('div'); box.className = 'mtp'; box.hidden = true; box.setAttribute('role', 'dialog'); box.setAttribute('aria-label', 'micrograph tools');
    box.innerHTML = `<div class="mtp-tabs" role="tablist">${GROUPS.map(([g, l]) => `<button type="button" role="tab" data-g="${g}" hidden>${l}</button>`).join('')}<button type="button" class="mtp-x" title="close (the bar's Tools ▾ opens it again)" aria-label="close the tools">×</button></div>
      <div class="mtp-body">${GROUPS.map(([g]) => `<div class="mtp-g" role="tabpanel" data-g="${g}" hidden></div>`).join('')}</div>`;
    if (o.before && o.before.parentElement === host) host.insertBefore(bar, o.before); else host.insertBefore(bar, host.firstChild);
    host.appendChild(box);
    const tbtn = bar.querySelector('.mtp-t'), body = box.querySelector('.mtp-body');
    const tab = g => box.querySelector(`.mtp-tabs [data-g="${g}"]`), sect = g => box.querySelector(`.mtp-g[data-g="${g}"]`);
    let cur = '';
    const shown = e => !e.hidden && e.style.display !== 'none' && (!e.classList.contains('mtp-part') || [...e.children].some(shown));
    const have = g => { const s = sect(g); return !!s && [...s.children].some(shown); };
    const tabs = () => GROUPS.forEach(([g]) => { tab(g).hidden = !have(g); });
    const place = () => {                            // under the bar, as tall as the host allows (scrolls inside)
      const top = bar.offsetTop + bar.offsetHeight + 6;
      box.style.top = top + 'px';
      box.style.maxHeight = Math.max(220, host.clientHeight - top - 6) + 'px';
    };
    const show = g => {
      tabs();
      if (!g || !have(g)) g = have(cur) ? cur : (GROUPS.find(([x]) => x === pget('group', '') && have(x)) || GROUPS.find(([x]) => have(x)) || [''])[0];
      cur = g;
      GROUPS.forEach(([x]) => { const on = x === g; tab(x).classList.toggle('on', on); tab(x).setAttribute('aria-selected', on); sect(x).hidden = !on; });
    };
    const open = g => { box.hidden = false; tbtn.setAttribute('aria-expanded', 'true'); place(); show(g); pset('open', 1); };
    const close = () => { box.hidden = true; tbtn.setAttribute('aria-expanded', 'false'); pset('open', 0); };
    tbtn.onclick = e => { e.stopPropagation(); if (box.hidden) open(); else close(); };
    box.querySelector('.mtp-x').onclick = e => { e.stopPropagation(); close(); };
    box.querySelector('.mtp-tabs').addEventListener('click', e => { const b = e.target.closest('[data-g]'); if (b) { show(b.dataset.g); pset('group', b.dataset.g); } });
    // the panel's own clicks and drags stay in it (the viewer under it must not take them)
    ['pointerdown', 'mousedown', 'click', 'dblclick', 'wheel'].forEach(t => box.addEventListener(t, e => e.stopPropagation()));
    box.addEventListener('keydown', e => { if (e.key === 'Escape') { close(); tbtn.focus(); e.stopPropagation(); } });
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => { if (!box.hidden) place(); }) : null;
    if (ro) ro.observe(host);
    const P = {
      bar, root: box, host,
      slot: n => bar.querySelector('.mtp-' + n),
      group: sect,
      add(g, content, opt = {}) {
        const s = sect(g); if (!s) throw new Error('no tools group ' + g);
        let el = content;
        if (typeof content === 'string') { el = document.createElement('div'); el.className = 'mtp-part'; el.innerHTML = content; }
        if (opt.first) s.insertBefore(el, s.firstChild); else s.appendChild(el);
        if (!box.hidden) show(cur); else tabs();
        return el;
      },
      label(g, t) { const b = tab(g); if (b) b.textContent = t; },
      show: g => open(g), open, close, isOpen: () => !box.hidden, refresh: () => { if (!box.hidden) show(cur); else tabs(); },
      toggle: () => (box.hidden ? open() : close()),
      destroy() { if (ro) ro.disconnect(); bar.remove(); box.remove(); host.classList.remove('mtp-host'); PANELS.delete(host); },
    };
    PANELS.set(host, P);
    if (pget('open', '0') === '1') setTimeout(() => { if (host.isConnected && box.hidden) open(); }, 0);
    return P;
  }
  const panelOf = where => {
    for (let n = where; n; n = n.parentElement) { const p = PANELS.get(n); if (p) return p; }
    return null;
  };
  const add = (group, content, where, opt) => { const p = where && where.add ? where : panelOf(where); return p ? p.add(group, content, opt) : null; };
  window.CelerisMicTools = {attach, viewZoom, viewMap, panel, add, panelOf, all: () => [...ALL]};
})();
