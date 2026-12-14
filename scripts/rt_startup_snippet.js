// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The path tracer's start-up, measured in the browser the dashboard runs in (paste into the DevTools console of a page
// with a map open in the 3D view, ray tracing off; Edge / Chrome: F12 > Console). It turns ray tracing on in the
// largest open view, waits for 66 samples (or 3 minutes), turns it off and on again (the second start: the programs
// cached), and prints volume.js's timeline (each program's compile, the warming draw, the first samples' GPU time),
// the longest main-thread task (long-task observer, Chromium), the longest gap between animation frames (the browser
// not drawing: a GPU process busy compiling) and whether the driver compiles in parallel. The JSON line is also copied
// to the clipboard (DevTools' copy()). Nothing is changed but the view's ray tracing setting (restored at the end).
(async () => {
  const V = window.CelerisVolume, vs = V && V.viewers ? V.viewers() : [];
  const v = vs.filter(x => x.gl && x.gl.canvas && x.gl.canvas.isConnected)
    .sort((a, b) => b.gl.canvas.clientWidth * b.gl.canvas.clientHeight - a.gl.canvas.clientWidth * a.gl.canvas.clientHeight)[0];
  if (!v) { console.warn('No 3D view is open (or this page has a volume.js from before rt-startup).'); return; }
  const was = v.graphics.raytrace, wait = ms => new Promise(r => setTimeout(r, ms));
  window.celerisDebugRT = true;
  const run = async () => {
    const long = [], gaps = [];
    let last = performance.now(), live = true, po = null;
    try { po = new PerformanceObserver(l => l.getEntries().forEach(e => long.push(Math.round(e.duration)))); po.observe({type: 'longtask'}); } catch (e) { /* Firefox: none */ }
    const tick = () => { const n = performance.now(); gaps.push(n - last); last = n; if (live) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
    const t0 = performance.now();
    v.setGraphics({raytrace: 'progressive'});
    let shown = null;
    while (performance.now() - t0 < 180000) {
      const r = v.raytrace;
      if (shown === null && r.active && r.samples >= 5) shown = Math.round(performance.now() - t0);
      if (r.samples >= Math.min(66, r.target) || (r.reason && !r.preparing && !r.active && !/Paused/.test(r.reason))) break;
      await wait(50);
    }
    await wait(600);
    live = false; if (po) po.disconnect();
    return {firstPictureMs: shown, samples: v.raytrace.samples, reason: v.raytrace.reason, longestTaskMs: long.length ? Math.max(...long) : 0,
            longestFrameGapMs: Math.round(Math.max(0, ...gaps)), timeline: v.raytrace.timeline};
  };
  v.setGraphics({raytrace: 'off'}); await wait(500);
  const first = await run();
  v.setGraphics({raytrace: 'off'}); await wait(500);
  const second = await run();
  v.setGraphics({raytrace: was});
  window.celerisDebugRT = false;
  const gl = v.gl, out = {renderer: v.renderer, userAgent: navigator.userAgent, parallelCompile: !!gl.getExtension('KHR_parallel_shader_compile'),
    canvas: [gl.canvas.width, gl.canvas.height], first, second};
  console.table(first.timeline);
  console.log('[rt] first start: picture after ' + first.firstPictureMs + ' ms, longest task ' + first.longestTaskMs + ' ms, longest frame gap '
    + first.longestFrameGapMs + ' ms; second start: picture after ' + second.firstPictureMs + ' ms');
  const json = JSON.stringify(out);
  console.log(json);
  try { if (typeof copy === 'function') { copy(json); console.log('(copied to the clipboard)'); } } catch (e) { /* no copy() */ }
  return out;
})();
