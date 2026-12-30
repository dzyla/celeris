// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Ligand restraints job's compound panel: per compound the 2D drawing and the restraint conformer in 3D (ligview.js)
// side by side at one size, a selector when the job made several. Both read the job's conformers.json (written when the
// job ran; nothing is computed on a poll). A job without that file, or a browser without WebGL2, shows the job's figure.
//   CelerisLigRestr.mount(box, {job, file, fallback}) -> Promise<boolean> (false: the fallback was used)
(function () {
'use strict';
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
// The drawing is a file of the project: only what a drawing needs is shown. An element that is not one of the SVG shapes
// below goes with all it holds (an element of another namespace - an HTML iframe, style, meta or form - is live once it is
// in the page), and so does every attribute that is not a shape's geometry or paint, and a paint that names a URL.
const SVG_NS = 'http://www.w3.org/2000/svg';
const SVG_SHAPES = new Set(['svg', 'g', 'path', 'rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon', 'text', 'tspan']);
const SVG_ATTRS = new Set(['version', 'baseProfile', 'width', 'height', 'viewBox', 'preserveAspectRatio', 'd', 'points', 'x', 'y', 'x1', 'y1', 'x2', 'y2',
  'cx', 'cy', 'r', 'rx', 'ry', 'dx', 'dy', 'transform', 'style', 'fill', 'fill-opacity', 'fill-rule', 'stroke', 'stroke-width', 'stroke-opacity',
  'stroke-linecap', 'stroke-linejoin', 'stroke-dasharray', 'opacity', 'font-family', 'font-size', 'font-weight', 'font-style', 'text-anchor',
  'dominant-baseline']);
// A style keeps only paint declarations with plain values (colours, numbers, keywords, rgb()): any other property lays the
// drawing out over the page (position, z-index, width) and any other function fetches an address (image-set() with a
// quoted address needs no url()).
const SVG_PAINT = new Set(['fill', 'fill-opacity', 'fill-rule', 'stroke', 'stroke-width', 'stroke-opacity', 'stroke-linecap', 'stroke-linejoin',
  'stroke-miterlimit', 'stroke-dasharray', 'opacity', 'font-size', 'font-weight', 'font-style', 'text-anchor', 'dominant-baseline']);
const PLAIN = /^(?:[\w#.,%\s-]|rgba?\([\d\s.,%]*\))*$/;
const paintOnly = text => String(text).split(';').map(d => { const k = d.indexOf(':'); return k < 0 ? null : [d.slice(0, k).trim().toLowerCase(), d.slice(k + 1).trim()]; })
  .filter(d => d && SVG_PAINT.has(d[0]) && d[1] && PLAIN.test(d[1])).map(d => d[0] + ':' + d[1]).join(';');
function inert(el) {
  [...el.attributes].forEach(a => {
    if (a.namespaceURI || !SVG_ATTRS.has(a.name) || /url|@|\\|expression|script/i.test(a.value)) { el.removeAttributeNode(a); return; }
    if (a.name === 'style') { const kept = paintOnly(a.value); if (kept) a.value = kept; else el.removeAttributeNode(a); }
    else if ((SVG_PAINT.has(a.name) || a.name === 'font-family') && !PLAIN.test(a.value)) el.removeAttributeNode(a); });
  [...el.childNodes].forEach(c => {
    if (c.nodeType === 3) return;                                  // text (a label's letters)
    if (c.nodeType !== 1 || c.namespaceURI !== SVG_NS || !SVG_SHAPES.has(c.localName)) c.remove(); else inert(c); });
}
const CSS = `
.lr-sel{display:flex;gap:.4rem;flex-wrap:wrap;margin:0 0 .5rem}
.lr-sel button{border:1px solid var(--line,#444);background:transparent;color:inherit;border-radius:999px;padding:.15rem .7rem;cursor:pointer}
.lr-sel button.on{background:var(--accent,#3b82f6);border-color:var(--accent,#3b82f6);color:#fff}
.lr-pair{display:grid;grid-template-columns:1fr 1fr;gap:.8rem}
.lr-cell{position:relative;aspect-ratio:1/1;min-height:300px;max-height:calc(var(--hero-h,700px) - 140px);border:1px solid var(--line,#444);border-radius:8px;overflow:hidden}
.lr-cell h4{position:absolute;left:.6rem;top:.4rem;margin:0;font-size:.78rem;font-weight:600;opacity:.75;z-index:2;pointer-events:none}
.lr-2d{display:flex;align-items:center;justify-content:center;color:inherit}
.lr-2d svg{width:100%;height:100%;padding:1.4rem .4rem .4rem}
.lr-3d .lv-gl,.lr-3d .lv-over{position:absolute;inset:0;width:100%;height:100%}
.lr-3d .lv-gl{cursor:grab;touch-action:none}.lr-3d .lv-over{pointer-events:none}
.ligv-bar{position:absolute;left:.5rem;bottom:.5rem;display:flex;gap:.3rem;flex-wrap:wrap;z-index:2}
.ligv-b{white-space:nowrap;font-size:.72rem;border:1px solid var(--line,#555);background:rgba(20,20,24,.55);color:#ddd;border-radius:6px;padding:.1rem .5rem;cursor:pointer}
.ligv-b.on{background:var(--accent,#3b82f6);border-color:var(--accent,#3b82f6);color:#fff}
.lr-note{margin:.5rem 0 0;font-size:.8rem;opacity:.8}
@media (max-width:760px){.lr-pair{grid-template-columns:1fr}}`;
async function mount(box, o) {
  const j = o.job, f = (j.files || []).find(x => x.path.split('/').pop().replace(/^j\d+_/, '') === 'conformers.json');
  if (!f || !window.CelerisLigView) return false;
  let D;
  try { D = await (await fetch(o.file(f.path))).json(); } catch (e) { return false; }
  const comps = (D.compounds || []).filter(c => (c.atoms || []).length);
  if (!comps.length || !box.isConnected) return false;
  // WebGL2 or the figure: probed once on a throw-away canvas, so a failing browser never half-builds the panel
  const probe = document.createElement('canvas').getContext('webgl2');
  if (!probe) return false;
  const lose = probe.getExtension('WEBGL_lose_context'); if (lose) lose.loseContext();
  if (!document.getElementById('lr-css')) { const s = document.createElement('style'); s.id = 'lr-css'; s.textContent = CSS; document.head.append(s); }
  box.innerHTML = `${comps.length > 1 ? `<div class="lr-sel" role="tablist" aria-label="compound">${comps.map((c, i) =>
    `<button type="button" role="tab" data-i="${i}" class="${i ? '' : 'on'}">${esc(c.code)}</button>`).join('')}</div>` : ''}
    <div class="lr-pair"><div class="lr-cell lr-2d" id="lr2d"><h4>structure (2D)</h4><div class="lr-svg" style="width:100%;height:100%"></div></div>
    <div class="lr-cell lr-3d" id="lr3d"><h4>restraint conformer (3D)</h4></div></div>
    <p class="lr-note" id="lrnote"></p>`;
  if (box._lrView) { box._lrView.dispose(); box._lrView = null; }
  let view = null;
  function show(i) {
    const c = comps[i];
    if (view) { view.dispose(); view = null; }
    const host = box.querySelector('#lr3d');
    host.querySelectorAll('canvas,.ligv-bar').forEach(x => x.remove());
    const sv = box.querySelector('.lr-svg'); sv.textContent = '';
    const doc = c.svg ? new DOMParser().parseFromString(c.svg, 'image/svg+xml').documentElement : null;      // (a project file: only a plain svg is shown)
    if (doc && doc.nodeName === 'svg' && doc.namespaceURI === SVG_NS) {
      inert(doc);
      sv.append(document.importNode(doc, true));
    } else sv.innerHTML = '<span class="muted">no 2D drawing</span>';
    try { view = box._lrView = window.CelerisLigView.mount(host, c); }
    catch (e) { console.warn('ligand 3D', e); host.insertAdjacentHTML('beforeend', '<p class="muted" style="padding:2rem">3D is not available in this browser.</p>'); }
    const nt = (c.torsions || []).length, nc = (c.chiral || []).length;
    box.querySelector('#lrnote').textContent = `${c.code}: ${c.atoms.length} atoms, ${(c.bonds || []).length} bonds; the conformer the dictionary's distances, angles and torsion targets come from. ` +
      `Orange bonds: ${nt} restrained torsion${nt === 1 ? '' : 's'}; magenta: ${nc} restrained chiral centre${nc === 1 ? '' : 's'}. Drag to rotate, right-drag or Shift-drag to pan, wheel to zoom.`;
  }
  box.querySelectorAll('.lr-sel button').forEach(b => b.onclick = () => {
    box.querySelectorAll('.lr-sel button').forEach(x => x.classList.toggle('on', x === b)); show(+b.dataset.i); });
  show(0);
  return true;
}
window.CelerisLigRestr = {mount};
})();
