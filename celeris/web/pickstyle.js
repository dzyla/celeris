// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// One look for picks on every micrograph and tomogram (dash.js movie panel, picker.js, review.js, filamentpick.js, tm.js,
// tomoview.js) and one for the tomogram's slice lines: a colour (bright presets or your own), line width, opacity and a
// dark outline under the coloured line, so marks read on dark and light areas of a grey micrograph alike. Remembered in
// localStorage (celeris-pick-style, celeris-guide-style): one setting for every page, and other tabs follow it.
//   const P = CelerisPickStyle.picks;          (CelerisPickStyle.guides: the slice lines)
//   P.get() -> {color, width, opacity, outline}; P.alt() -> a second colour that stands apart from it (suggestions,
//     hand edits); P.on(fn, el) -> off(): fn(style) on every change, dropped once el has left the page
//   P.stroke(g, u, {color, mult, dash, alpha})  strokes g's current path two-tone; u = canvas units per CSS pixel
//   P.dim(g, u, {mult})                          the same path as a removed / below-threshold mark (grey dashes)
//   P.fill(g, u, {color})                        fills g's current path (dots) with a dark rim
//   P.menu(id, {label, title, ids}) -> HTML of a compact <details> control; P.rows({ids}) only its rows;
//   P.bind(root) wires every control of this store inside root (returns unbind)
// CSS custom properties --pick / --pick2 / --guide on <html> carry the colours for legends.
(function () {
'use strict';
const PRESETS = [['#FFE600', 'yellow'], ['#22E8FF', 'cyan'], ['#FF4AF0', 'magenta'], ['#8BFF3C', 'lime'], ['#FF4040', 'red'], ['#FFFFFF', 'white']];
const HALO = 'rgba(0,0,0,.8)', DIM = '#DCDCDC', DIM_DASH = [3, 3];
const STYLE = `
.psm { position: relative; display: inline-block; }
.psm > summary { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.psm .psw { display: inline-block; width: 13px; height: 13px; border-radius: 50%; border: 3px solid var(--psc, #FFE600); box-shadow: 0 0 0 1.5px #000, inset 0 0 0 1.5px #000; flex: none; }
.psm > .menu-list { left: 0; right: auto; min-width: 15rem; max-width: calc(100vw - 32px); gap: 8px; padding: 10px 12px; font-size: 12px; color: var(--ink2); z-index: 40; }
.psm:not([open]) > .menu-list { display: none; }
.psm.psr-right > .menu-list { left: auto; right: 0; }
.psrows { display: flex; flex-direction: column; gap: 8px; }
.psc { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.psc button { width: 22px; height: 22px; min-width: 0; border-radius: 50%; padding: 0; border: 2px solid #000; background: var(--c); box-shadow: 0 0 0 1px var(--line); cursor: pointer; }
.psc button.on { box-shadow: 0 0 0 2px var(--ink); }
.psc input[type=color] { width: 28px; height: 24px; padding: 0 1px; border: 1px solid var(--line); border-radius: 5px; background: none; cursor: pointer; }
.psc .psown { font-size: 11.5px; color: var(--ink3); display: inline-flex; align-items: center; gap: 4px; margin: 0; }
.psrows .psrow { display: grid; grid-template-columns: 4.6rem minmax(0, 1fr) 2.8rem; align-items: center; gap: 6px; }
.psrows .psrow input[type=range] { width: 100%; min-width: 0; }
.psrows .psrow span { text-align: right; color: var(--ink); }
.psrows .tog { margin: 0; }
.psrows .psdef { align-self: flex-start; font-size: 11.5px; padding: 2px 8px; }
`;
const ls = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } return null; };
const hexOk = c => typeof c === 'string' && /^#[0-9a-fA-F]{6}$/.test(c);
const clamp = (x, a, b, d) => { x = +x; return isFinite(x) ? Math.min(b, Math.max(a, x)) : d; };
const hue = hex => {                                   // [hue in degrees, saturation 0-1]
  const n = parseInt(hex.slice(1), 16), r = (n >> 16 & 255) / 255, g = (n >> 8 & 255) / 255, b = (n & 255) / 255;
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  if (d < 1e-6) return [0, 0];
  let h = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return [(h * 60 + 360) % 360, mx ? d / mx : 0];
};

function make(key, defaults, cssVar, cssVar2) {
  const fix = s => ({color: hexOk(s.color) ? s.color.toUpperCase() : defaults.color, width: clamp(s.width, 0.5, 6, defaults.width),
    opacity: clamp(s.opacity, 0.2, 1, defaults.opacity), outline: s.outline === undefined ? defaults.outline : !!s.outline});
  const load = () => { let v = {}; try { v = JSON.parse(ls(key) || '{}') || {}; } catch (e) { v = {}; } return fix(Object.assign({}, defaults, v)); };
  let cur = load();
  const subs = new Set();
  const alt = () => {                                  // a second colour well apart in hue (white / grey: cyan)
    const [h, s] = hue(cur.color);
    if (s < 0.25) return '#22E8FF';
    for (const c of ['#22E8FF', '#FFE600', '#FF4AF0']) { const d = Math.abs(hue(c)[0] - h); if (Math.min(d, 360 - d) >= 70) return c; }
    return '#FFFFFF';
  };
  const vars = () => {
    try {
      const r = document.documentElement.style;
      r.setProperty(cssVar, cur.color); if (cssVar2) r.setProperty(cssVar2, alt());
    } catch (e) { /* no document (node) */ }
  };
  const notify = () => { vars(); subs.forEach(f => { try { f(cur); } catch (e) { console.error(e); } }); };
  const set = patch => { cur = fix(Object.assign({}, cur, patch)); ls(key, JSON.stringify(cur)); notify(); };
  if (typeof window !== 'undefined' && window.addEventListener)
    window.addEventListener('storage', e => { if (e.key === key) { cur = load(); notify(); } });
  vars();
  const on = (fn, el) => {
    const w = s => { if (el && !el.isConnected) { subs.delete(w); return; } fn(s); };
    subs.add(w); return () => subs.delete(w);
  };
  // the current path, two-tone: a dark line a little wider under the coloured one
  const stroke = (g, u, o = {}) => {
    const w = cur.width * (o.mult || 1) * u, dash = o.dash ? o.dash.map(x => x * u) : [], a0 = g.globalAlpha;
    g.globalAlpha = a0 * cur.opacity * (o.alpha == null ? 1 : o.alpha);
    g.setLineDash(dash);
    if (cur.outline && o.outline !== false) { g.strokeStyle = HALO; g.lineWidth = w + 2.4 * u; g.stroke(); }
    g.strokeStyle = o.color || cur.color; g.lineWidth = w; g.stroke();
    g.setLineDash([]); g.globalAlpha = a0;
  };
  const dim = (g, u, o = {}) => stroke(g, u, Object.assign({color: DIM, dash: DIM_DASH, alpha: 0.75, mult: 0.75}, o));
  const fill = (g, u, o = {}) => {
    const a0 = g.globalAlpha; g.globalAlpha = a0 * cur.opacity * (o.alpha == null ? 1 : o.alpha);
    if (cur.outline) { g.strokeStyle = HALO; g.lineWidth = 1.6 * u; g.setLineDash([]); g.stroke(); }
    g.fillStyle = o.color || cur.color; g.fill(); g.globalAlpha = a0;
  };
  // the controls: colour swatches + your own, width, opacity, outline (ids: fixed ids for width / opacity / outline)
  const colours = () => `<div class="psc" role="group" aria-label="colour">${PRESETS.map(([c, n]) => `<button type="button" data-psc="${c}" style="--c:${c}" title="${n}" aria-label="${n}"></button>`).join('')}
        <label class="psown" title="your own colour"><input type="color" data-ps="color" aria-label="your own colour"></label></div>`;
  const rows = (o = {}) => {
    const ids = o.ids || {}, id = k => ids[k] ? ` id="${ids[k]}"` : '';
    return `<div class="psrows" data-pskey="${key}">
      ${colours()}
      <div class="psrow"><label>Line width</label><input type="range"${id('width')} data-ps="width" min="0.75" max="5" step="0.25" aria-label="line width"><span data-psv="width"></span></div>
      <div class="psrow"><label>Opacity</label><input type="range"${id('opacity')} data-ps="opacity" min="0.2" max="1" step="0.05" aria-label="opacity"><span data-psv="opacity"></span></div>
      <label class="tog" title="a dark line under the bright one: readable on dark and light areas"><input type="checkbox"${id('outline')} data-ps="outline"> Dark outline</label>
      ${o.reset === false ? '' : '<button type="button" class="psdef" data-psdef>Default look</button>'}</div>`;
  };
  const menu = (id, o = {}) => `<details class="menu psm${o.right ? ' psr-right' : ''}" id="${id}" data-pskey="${key}"><summary title="${o.title || 'colour, width and outline of the marks (every page)'}"><i class="psw"></i>${o.label || 'Pick colour'}</summary>
    <div class="menu-list">${rows(o)}</div></details>`;
  const bind = root => {
    if (!root) return () => {};
    const boxes = () => Array.from(root.querySelectorAll(`[data-pskey="${key}"]`));
    const sync = () => boxes().forEach(b => {
      if (b.matches('details')) b.querySelector('.psw').style.setProperty('--psc', cur.color);
      b.querySelectorAll('[data-psc]').forEach(x => x.classList.toggle('on', x.dataset.psc.toUpperCase() === cur.color));
      b.querySelectorAll('[data-ps]').forEach(x => {
        const k = x.dataset.ps;
        if (k === 'outline') x.checked = cur.outline; else if (document.activeElement !== x || k !== 'color') x.value = k === 'color' ? cur.color.toLowerCase() : cur[k];
      });
      b.querySelectorAll('[data-psv]').forEach(x => { const k = x.dataset.psv; x.textContent = k === 'width' ? `${cur.width}px` : `${Math.round(cur.opacity * 100)}%`; });
    });
    const onInput = e => {
      const t = e.target; if (!t.closest(`[data-pskey="${key}"]`)) return;
      const k = t.dataset.ps; if (!k) return;
      set({[k]: k === 'outline' ? t.checked : k === 'color' ? t.value : +t.value});
    };
    const onClick = e => {
      if (!root.isConnected) { unbind(); return; }      // the page has gone
      const box = e.target.closest(`[data-pskey="${key}"]`);
      boxes().forEach(d => { if (d.matches('details[open]') && !d.contains(e.target)) d.open = false; });   // a click elsewhere closes it
      if (!box) return;
      const c = e.target.closest('[data-psc]'); if (c) { set({color: c.dataset.psc}); return; }
      if (e.target.closest('[data-psdef]')) set(defaults);
    };
    const onToggle = e => {                             // opened: on the side of its button that has room
      const d = e.target; if (!d.matches || !d.matches(`details[data-pskey="${key}"][open]`)) return;
      const l = d.querySelector('.menu-list'), b = d.getBoundingClientRect();
      if (!l) return;
      const right = d.classList.contains('psr-right'), w = l.offsetWidth, W = document.documentElement.clientWidth;
      if (!right && b.left + w > W - 8 && b.right - w >= 8) d.classList.add('psr-right');
      else if (right && b.right - w < 8 && b.left + w <= W - 8) d.classList.remove('psr-right');
    };
    root.addEventListener('toggle', onToggle, true);
    root.addEventListener('input', onInput); root.addEventListener('change', onInput);
    document.addEventListener('click', onClick, true);
    const off = on(sync, root); sync();
    function unbind() { root.removeEventListener('toggle', onToggle, true); root.removeEventListener('input', onInput); root.removeEventListener('change', onInput); document.removeEventListener('click', onClick, true); off(); }
    return unbind;
  };
  if (typeof document !== 'undefined' && document.head && !document.getElementById('ps-style')) {
    const s = document.createElement('style'); s.id = 'ps-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  return {key, defaults, get: () => cur, set, alt, on, stroke, dim, fill, colours, rows, menu, bind, DIM, HALO};
}

window.CelerisPickStyle = {
  PRESETS,
  // picks: bright yellow over a dark outline stands out on low-passed grey micrographs (the old thin cyan did not)
  picks: make('celeris-pick-style', {color: '#FFE600', width: 2, opacity: 1, outline: true}, '--pick', '--pick2'),
  // the tomogram's slice lines: magenta, apart from the picks' colours and the grey data, a little see-through
  guides: make('celeris-guide-style', {color: '#FF4AF0', width: 1.5, opacity: 0.85, outline: true}, '--guide'),
  // canvas units per CSS pixel of a canvas drawn at its own resolution and scaled by CSS (fallback: f)
  unit: (c, f = 1) => (c && c.clientWidth ? c.width / c.clientWidth : f),
};
})();
