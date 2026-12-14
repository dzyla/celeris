// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The key light's direction as a dome seen from above (Studio's Graphics panel, the viewer's Rendering panel): the
// centre is straight above the scene, the rim the horizon, the bottom edge toward the viewer, the top edge behind the
// scene. Dragging the dot sets the key light's azimuth and height (volume.js graphics azimuth / elevation, which the
// regular renderer and the path tracer share); the ball beside it is shaded by that light. The lights stay fixed to
// the camera, as in the viewer.
//   pad = CelerisLightPad.create(host, {onInput(azimuth, elevation), onChange(azimuth, elevation)}); pad.set(az, el)
//   CelerisLightPad.toDisc(az, el) -> [x, y] in -1..1; fromDisc(x, y) -> [az, el]
(function (root) {
  'use strict';
  const D = Math.PI / 180, EL = [5, 85];
  function toDisc(az, el) {
    const r = Math.cos(el * D);
    return [r * Math.sin(az * D), r * Math.cos(az * D)];   // (x right, y down = toward the viewer)
  }
  function fromDisc(x, y) {
    const r = Math.min(1, Math.hypot(x, y));
    const el = Math.max(EL[0], Math.min(EL[1], Math.acos(Math.min(1, Math.max(0, r))) / D));
    const az = r < 1e-6 ? 0 : Math.atan2(x, y) / D;
    return [Math.round(az), Math.round(el)];
  }
  function create(host, opt = {}) {
    const wrap = document.createElement('div');
    wrap.className = 'lightpad';
    wrap.style.cssText = 'display:flex;gap:10px;align-items:center';
    const cv = document.createElement('canvas'), ball = document.createElement('canvas');
    const S = 112, B = 56;
    for (const [c, s] of [[cv, S], [ball, B]]) { c.width = s * 2; c.height = s * 2; c.style.width = c.style.height = s + 'px'; }
    cv.style.cursor = 'grab'; cv.style.touchAction = 'none';
    cv.tabIndex = 0; cv.setAttribute('role', 'slider');
    cv.setAttribute('aria-label', 'key light direction: drag, or use the arrow keys (left / right: around, up / down: height)');
    const note = document.createElement('div');
    note.style.cssText = 'display:flex;flex-direction:column;gap:4px;align-items:center;font-size:11px;color:var(--ink3, #8a919e)';
    note.appendChild(ball);
    const txt = document.createElement('span'); note.appendChild(txt);
    wrap.append(cv, note);
    host.appendChild(wrap);
    let az = 35, el = 38;
    const css = n => getComputedStyle(wrap).getPropertyValue(n).trim();
    function draw() {
      const g = cv.getContext('2d'), w = cv.width, c = w / 2, R = c - 8;
      g.clearRect(0, 0, w, w);
      g.fillStyle = css('--well') || '#1d212a'; g.strokeStyle = css('--line') || '#272c36'; g.lineWidth = 2;
      g.beginPath(); g.arc(c, c, R, 0, 2 * Math.PI); g.fill(); g.stroke();
      g.strokeStyle = css('--axis') || '#3a404c'; g.lineWidth = 1;
      for (const e of [30, 60]) { g.beginPath(); g.arc(c, c, R * Math.cos(e * D), 0, 2 * Math.PI); g.stroke(); }
      g.beginPath(); g.moveTo(c - R, c); g.lineTo(c + R, c); g.moveTo(c, c - R); g.lineTo(c, c + R); g.stroke();
      g.fillStyle = css('--ink3') || '#8a919e'; g.font = `${20}px system-ui, sans-serif`; g.textAlign = 'center';
      g.fillText('behind', c, 30); g.fillText('viewer', c, w - 14);
      const [x, y] = toDisc(az, el);
      g.fillStyle = '#F2B33D'; g.strokeStyle = '#000'; g.lineWidth = 2;
      g.beginPath(); g.arc(c + x * R, c + y * R, 11, 0, 2 * Math.PI); g.fill(); g.stroke();
      // the ball, seen from the viewer: lit by the key light (camera space: x right, y up, z toward the viewer)
      const L = [Math.sin(az * D) * Math.cos(el * D), Math.sin(el * D), Math.cos(az * D) * Math.cos(el * D)];
      const bg = ball.getContext('2d'), n = ball.width, img = bg.createImageData(n, n), r0 = n / 2 - 2;
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const u = (i - n / 2) / r0, v = -(j - n / 2) / r0, q = u * u + v * v, o = 4 * (j * n + i);
        if (q > 1) { img.data[o + 3] = 0; continue; }
        const z = Math.sqrt(1 - q), d = Math.max(0, u * L[0] + v * L[1] + z * L[2]);
        const k = Math.min(1, 0.18 + 0.85 * d);
        img.data[o] = 60 + 190 * k; img.data[o + 1] = 70 + 180 * k; img.data[o + 2] = 85 + 165 * k;
        img.data[o + 3] = Math.min(255, Math.round(255 * Math.min(1, (1 - Math.sqrt(q)) * r0)));
      }
      bg.putImageData(img, 0, 0);
      txt.textContent = `${Math.round(az)}°, height ${Math.round(el)}°`;
      cv.setAttribute('aria-valuetext', txt.textContent);
    }
    const at = e => {
      const b = cv.getBoundingClientRect(), R = b.width / 2 - 4;
      return fromDisc((e.clientX - b.left - b.width / 2) / R, (e.clientY - b.top - b.height / 2) / R);
    };
    let drag = false;
    cv.addEventListener('pointerdown', e => { drag = true; cv.setPointerCapture(e.pointerId); cv.style.cursor = 'grabbing'; [az, el] = at(e); draw(); if (opt.onInput) opt.onInput(az, el); });
    cv.addEventListener('pointermove', e => { if (!drag) return; [az, el] = at(e); draw(); if (opt.onInput) opt.onInput(az, el); });
    const end = () => { if (!drag) return; drag = false; cv.style.cursor = 'grab'; if (opt.onChange) opt.onChange(az, el); };
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    cv.addEventListener('keydown', e => {
      const d = {ArrowLeft: [-5, 0], ArrowRight: [5, 0], ArrowUp: [0, 3], ArrowDown: [0, -3]}[e.key];
      if (!d) return;
      e.preventDefault();
      az = ((az + d[0] + 540) % 360) - 180; el = Math.max(EL[0], Math.min(EL[1], el + d[1]));
      draw(); if (opt.onInput) opt.onInput(az, el); if (opt.onChange) opt.onChange(az, el);
    });
    draw();
    return {el: wrap, set(a, e) { if (drag) return; az = +a; el = +e; draw(); }, redraw: draw};
  }
  const api = {create, toDisc, fromDisc};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CelerisLightPad = api;
})(typeof window !== 'undefined' ? window : globalThis);
