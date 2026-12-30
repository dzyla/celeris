// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Extract form and page: the box, in pixels. raw box = the box cut from the micrograph (micrograph pixels), saved box
// = the box the stack holds after Fourier cropping; the pixel size follows (micrograph's x raw / saved) and the box
// edge in A is shown, never typed. XBox.numbers mirrors pipeline.box_numbers (tests/test_extract_box.py runs both on
// the same settings), so the form follows its fields as they are typed; the server is asked for what the box
// depends on (pipeline.box_inputs) and for the pictures (jobview.extract_preview: picked particles, their average,
// the particles as saved, the image of a point through the CTF).
const XBox = (() => {
  const NICE = (() => {                       // picking.NICE: 2^a 3^b 5^c in [32, 1024], a >= 1
    const s = new Set();
    for (let a = 1; a <= 10; a++) for (let b = 0; b < 3; b++) for (let c = 0; c < 3; c++) {
      const n = 2 ** a * 3 ** b * 5 ** c;
      if (n >= 32 && n <= 1024) s.add(n);
    }
    return [...s].sort((x, y) => x - y);
  })();
  const EVEN = NICE.filter(b => b % 2 === 0);
  const LONG = (() => {                       // pipeline.LONG_BOXES: a typed raw box may be up to 2048 px
    const s = new Set();
    for (let a = 1; a <= 11; a++) for (let b = 0; b < 3; b++) for (let c = 0; c < 3; c++) { const n = 2 ** a * 3 ** b * 5 ** c; if (n > 1024 && n <= 2048) s.add(n); }
    return [...s].sort((x, y) => x - y);
  })();
  const DEFOCUS_A = 20000;                    // pipeline.BOX_DEFOCUS_A
  const boxFor = (p, defocus, res, wl) => Math.max(1.5 * p, p + 2 * wl * defocus / res);    // picking.box_for
  const niceBox = (n, long) => (long && n > 1024 ? EVEN.concat(LONG) : EVEN).reduce((best, b) => (Math.abs(b - n) < Math.abs(best - n) || (Math.abs(b - n) === Math.abs(best - n) && b > best)) ? b : best, EVEN[0]);
  const round1 = x => {                       // Python's round(x, 1): the exact value, ties (x.25, x.75) to even
    const q = x * 4;
    if (Number.isInteger(q) && q % 2 !== 0) { const lo = Math.floor(x * 10); return (lo % 2 === 0 ? lo : lo + 1) / 10; }
    return +x.toFixed(1);
  };
  // the automatic raw box edge (A): the particle and its CTF-spread signal at the measured defocus (box_defocus_a:
  // pipeline.measured_box_defocus, at most 2 um; 2 um while none is measured), to box_res_a
  const autoA = (p, s, m) => boxFor(p, m.box_defocus_a > 0 ? m.box_defocus_a : DEFOCUS_A, Math.max(s.box_res_a, 2 * m.mic_apix), m.wavelength);
  const autoRaw = (p, s, m) => { const n = Math.ceil(autoA(p, s, m) / m.mic_apix); const b = EVEN.find(x => x >= n); return b === undefined ? null : b; };
  // s: {particle_a, raw_box, box_px, box_res_a} (0 = empty); m: {mic_apix, wavelength, pick_diameter, box_defocus_a}
  function numbers(s, m) {
    const particle_a = s.particle_a || 1.3 * m.pick_diameter;
    if (!(particle_a > 0) && !s.raw_box) return {};
    let raw;
    if (s.raw_box) raw = niceBox(s.raw_box, true);
    else {
      raw = autoRaw(particle_a, s, m);
      if (raw === null) throw new Error(`the automatic box (${autoA(particle_a, s, m).toFixed(0)} A) is over ${EVEN[EVEN.length - 1]} px at the micrograph's ${m.mic_apix} A/px: set the raw box (px)`);
    }
    const box = s.box_px ? Math.min(niceBox(s.box_px), raw) : raw;
    return {particle_a, src_box: raw, box, out_apix: raw * m.mic_apix / box, box_a_used: round1(raw * m.mic_apix)};
  }
  // The CTF spread: a point's signal at resolution d (A) lands wavelength x defocus / d away from it (the ray picture
  // of the CTF; picking.box_for adds twice this to the particle). The resolutions shown: 8, 5, 4, 3 A and the Nyquist
  // of the saved pixel size, coarse to fine (5 A: the automatic box's default).
  const spread = (wl, defocus, d) => wl * defocus / d;
  const levels = nyq => [...[8, 5, 4, 3].filter(d => d > nyq * 1.04), +nyq.toFixed(2)];
  // how far each resolution spreads at the median and highest defocus, and what the box keeps of it: the signal of a
  // point at the particle's edge stays in the box while particle / 2 + spread <= box / 2 (box, particle in A)
  function spreadTable(o) {
    const {wl, dfMed, dfMax, particle, box, nyq} = o;
    return levels(nyq).map(d => {
      const rMed = spread(wl, dfMed, d), rMax = spread(wl, dfMax, d), room = box / 2 - particle / 2;
      return {d, rMed, rMax, keep: rMax <= room ? 'all' : rMed <= room ? 'most' : 'cut'};
    });
  }
  return {NICE, EVEN, DEFOCUS_A, boxFor, niceBox, round1, autoA, autoRaw, numbers, spread, levels, spreadTable};
})();
if (typeof module !== 'undefined') module.exports = XBox;

// The box drawn on real particles (one drawing for the Extract form and the finished Extract page):
//   left: the average of a few hundred picked particles (form: cut from the micrographs over the view, centred on the
//         picks or, re-centring, on the aligned centres - both, to compare; page: the job's own particles), with the
//         raw box, the particle and how far the CTF spreads a point's signal (rings at particle / 2 + wavelength x
//         defocus / d around the particle's centre, solid at the median, dotted at the highest defocus)
//   right: the image of a point at the particle's edge through the CTF (jobview.psf_image, at the micrograph pixel size,
//         band-limited to the saved Nyquist and to what the drawing resolves), with the ring wavelength x defocus / d
//         around the point where its finest signal lands
//   below: the average and a strip of particles as the stack holds them (raw box, Fourier-cropped to the saved box)
// host: an element; o: {bv (the server's pictures), num: {src_box, box, out_apix, box_a_used, mic_apix}, particle_a}
const BoxView = (() => {
  const pic = new Map();
  const img = src => { if (!pic.has(src)) { const im = new Image(); im.src = src; pic.set(src, im); } return pic.get(src); };
  const state = new WeakMap();                 // host -> {view: 'rc' | 'picks', df: 'highest' | 'median'}
  function draw(host, o) {
    const bv = o.bv, num = o.num; if (!bv || !host) return;
    const f = (x, k = 0) => (+x).toFixed(k), C = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
    const st = state.get(host) || {view: 'rc', df: 'highest'}; state.set(host, st);
    const wl = bv.optics.wavelength_a, dfMed = bv.defocus.median_a, dfMax = bv.defocus.max_a, P = o.particle_a || bv.particle_a || 0;
    if (!num || !num.src_box || !(P > 0)) { host.innerHTML = '<div class="muted">The box is drawn here once there is a particle size.</div>'; return; }
    const boxA = num.src_box * num.mic_apix, nyq = 2 * num.out_apix, fov = bv.fov_a;
    const rows = XBox.spreadTable({wl, dfMed, dfMax, particle: P, box: boxA, nyq});
    if (!host.querySelector('.bxv')) host.innerHTML = `<div class="bxv"><figure><canvas class="bxa" width="560" height="560" role="img"></canvas><div class="bxtg bxtv"></div><figcaption class="bxac"></figcaption></figure>
        <figure><canvas class="bxp" width="560" height="560" role="img"></canvas><div class="bxtg bxtd"></div><figcaption class="bxpc"></figcaption></figure></div>
      <div class="bxs"><figure class="bxsa"></figure><div class="bxss"></div><div class="muted bxsc"></div></div>
      <table class="bxt"><thead><tr><th>Resolution</th><th>Spreads, median defocus</th><th>highest defocus</th><th>This raw box</th></tr></thead><tbody></tbody></table>
      <div class="muted bxn"></div>`;
    const ca = host.querySelector('.bxa'), cp = host.querySelector('.bxp'), W = ca.width, k = W / fov, c = W / 2;
    const ring = (g, x, y, r, col, dash, lw = 1.5) => { g.strokeStyle = col; g.lineWidth = lw; g.setLineDash(dash); g.beginPath(); g.arc(x, y, r * k, 0, 2 * Math.PI); g.stroke(); g.setLineDash([]); };
    const square = (g, a) => { g.fillStyle = 'rgba(0,0,0,.42)'; g.beginPath(); g.rect(0, 0, W, W); g.rect(c - a * k / 2, c - a * k / 2, a * k, a * k); g.fill('evenodd');
      g.strokeStyle = '#fff'; g.lineWidth = 2; g.strokeRect(c - a * k / 2, c - a * k / 2, a * k, a * k); };
    const picture = (g, p) => {                // a picture of p.size px at p.apix, centred, at the view's scale
      const im = p ? img(p.src) : null;
      if (!im) return true;
      if (!im.complete) { im.onload = () => draw(host, o); return false; }
      const w = p.size * p.apix * k; g.imageSmoothingQuality = 'high'; g.drawImage(im, c - w / 2, c - w / 2, w, w); return true;
    };
    // the toggles: which average, which defocus
    const tv = host.querySelector('.bxtv'), rc = bv.average_picks && bv.average;
    tv.innerHTML = rc ? `<button type="button" class="quiet ${st.view === 'picks' ? 'on' : ''}" data-v="picks">At the picks</button><button type="button" class="quiet ${st.view === 'rc' ? 'on' : ''}" data-v="rc">Re-centred</button>` : '';
    tv.onclick = e => { const b = e.target.closest('button'); if (b) { st.view = b.dataset.v; draw(host, o); } };
    const td = host.querySelector('.bxtd');
    td.innerHTML = (bv.psf || []).map(p => `<button type="button" class="quiet ${st.df === p.defocus ? 'on' : ''}" data-d="${p.defocus}">${p.defocus === 'median' ? 'Median' : 'Highest'} defocus ${f(p.defocus_a / 1e4, 2)} µm</button>`).join('');
    td.onclick = e => { const b = e.target.closest('button'); if (b) { st.df = b.dataset.d; draw(host, o); } };
    // left: the particles' average, the raw box, the particle, the CTF spread around the particle
    const av = rc && st.view === 'picks' ? bv.average_picks : bv.average;
    const ga = ca.getContext('2d');
    ga.fillStyle = '#000'; ga.fillRect(0, 0, W, W);
    if (picture(ga, av)) {
      square(ga, boxA);
      ga.font = `600 ${Math.round(W / 34)}px ${C('--font') || 'sans-serif'}`;
      rows.forEach((r, i) => {
        const col = r.keep === 'cut' ? C('--serious') : r.keep === 'most' ? C('--you') : 'rgba(236,238,241,.6)';
        ring(ga, c, c, P / 2 + r.rMed, col, [], 1.4); ring(ga, c, c, P / 2 + r.rMax, col, [2, 4], 1.1);
        const a = -Math.PI / 4 - 0.16 * i, rr = (P / 2 + r.rMed) * k;
        if (rr < W * 0.7) { const tx = c + rr * Math.cos(a) + 4, ty = c + rr * Math.sin(a) - 4, t = f(r.d, r.d < 3 ? 1 : 0) + ' Å';
          ga.lineWidth = 3; ga.strokeStyle = 'rgba(0,0,0,.8)'; ga.strokeText(t, tx, ty); ga.fillStyle = col; ga.fillText(t, tx, ty); }
      });
      ring(ga, c, c, P / 2, C('--data'), [], 2);
    }
    ca.setAttribute('aria-label', `raw box ${num.src_box} px around the average of ${av ? av.n : 0} particles, with rings where the CTF spreads their signal`);
    const what = !av ? 'No particles to show yet' : bv.average_picks || av.centred === 'recentred'
      ? (av.centred === 'recentred' ? `Average of ${av.n} particles, re-centred on their aligned centres` : `The same ${av.n} particles centred on their picks`)
      : `Average of ${av.n} picked particles, centred on the picks (not aligned)`;
    host.querySelector('.bxac').innerHTML = `${what} · view ${f(fov)} Å = ${f(fov / num.mic_apix)} micrograph px
      <span class="bxk"><span><i style="border-color:#fff"></i>raw box ${num.src_box} px (${f(boxA, 1)} Å)</span><span><i style="border-color:${C('--data')}"></i>particle ${f(P)} Å</span><span><i style="border-color:${C('--ink2')}"></i>CTF spread from the particle's edge: solid median, dotted highest defocus</span></span>`;
    // right: a point at the particle's edge through the CTF
    const ps = (bv.psf || []).find(p => p.defocus === st.df) || (bv.psf || [])[0];
    const gp = cp.getContext('2d');
    gp.fillStyle = '#000'; gp.fillRect(0, 0, W, W);
    if (ps && picture(gp, ps)) {
      square(gp, boxA);
      ring(gp, c, c, P / 2, C('--data'), [5, 4], 1.5);
      for (const x0 of [c + (P / 2) * k, c - (P / 2) * k]) {      // a point at each edge of the particle
        gp.strokeStyle = C('--you'); gp.lineWidth = 1.6; gp.setLineDash([6, 4]); gp.beginPath(); gp.arc(x0, c, ps.reach_a * k, 0, 2 * Math.PI); gp.stroke(); gp.setLineDash([]);
        gp.fillStyle = C('--you'); gp.beginPath(); gp.arc(x0, c, 3, 0, 2 * Math.PI); gp.fill();
      }
    }
    cp.setAttribute('aria-label', ps ? `simulated image of a point at the particle's edge at ${f(ps.defocus_a / 1e4, 2)} µm defocus, to ${f(ps.res_a, 1)} Å` : 'no point-spread image');
    host.querySelector('.bxpc').innerHTML = ps ? `Points at the particle's two edges imaged at ${f(ps.defocus_a / 1e4, 2)} µm defocus to ${f(ps.res_a, 2)} Å, sampled at the micrograph's ${f(ps.apix, 3)} Å/px: their ${f(ps.res_a, 1)} Å signal lands λ·Δf/d = ${f(ps.reach_a)} Å from each point (orange rings); what falls outside the raw box (white) is lost.` : '';
    // below: as saved
    const sv = bv.saved;
    host.querySelector('.bxsa').innerHTML = sv ? `<img src="${sv.src}" alt="average as saved"><figcaption>average as saved</figcaption>` : '';
    host.querySelector('.bxss').innerHTML = (bv.strip || []).map(s => `<img src="${s}" alt="">`).join('');
    host.querySelector('.bxsc').textContent = sv ? `As the stack holds them: raw box ${sv.raw_box} px cut at ${f(num.mic_apix, 3)} Å/px, ${sv.raw_box === sv.box ? 'not binned' : `Fourier-cropped to ${sv.box} px`} → ${f(sv.apix, 3)} Å/px (Nyquist ${f(2 * sv.apix, 2)} Å); single particles low-passed to 10 Å to be seen.`
      + (o.stale ? ' Updating for the boxes above…' : '') : '';
    const word = {all: 'kept', most: 'kept at the median defocus, cut on the most defocused micrographs', cut: 'cut'};
    host.querySelector('.bxt tbody').innerHTML = rows.map(r => `<tr class="bk-${r.keep}"><td>${f(r.d, r.d < 3 ? 2 : 0)} Å${Math.abs(r.d - nyq) < 0.01 ? ' <span class="muted">Nyquist</span>' : ''}</td>
      <td>${f(r.rMed)} Å</td><td>${f(r.rMax)} Å</td><td><span class="bkd"></span>${word[r.keep]}</td></tr>`).join('');
    host.querySelector('.bxn').textContent = `Spread = wavelength × defocus / resolution (${f(bv.optics.kv)} kV, λ ${f(wl, 4)} Å); defocus of the ${bv.defocus.n} micrographs: median ${f(dfMed / 1e4, 2)} µm, highest ${f(dfMax / 1e4, 2)} µm. A resolution is kept when particle / 2 + spread fits in half the raw box (${f(boxA / 2, 1)} Å).`;
  }
  return {draw};
})();

// The box section of the Extract form. Boxes in pixels only:
//   raw box (px)    the box cut from the micrograph, in micrograph pixels (empty: automatic)
//   saved box (px)  the box after Fourier cropping (empty: the raw box, no binning); the pixel size follows
// chips: raw boxes (A shown, and the saved box at the same binning) and saved boxes (pixel size and Nyquist shown).
// Re-centring: only 2D / 3D alignments of these picks' particles are offered (pipeline.recenter_sources).
// params: the job's stored parameters (a copy or an edit; version-1 jobs had box_a / particle_apix in A: converted)
function extractBoxForm(params = {}) {
  const F = id => $('#f_' + id);
  if (!F('raw_box') || !F('box_px')) return;
  const host = document.createElement('section');
  host.className = 'xbox';
  host.innerHTML = `<h3>Box on picked particles</h3><div class="xprev">
    <div class="xinfo" id="xinfo">reading the picks…</div>
    <div class="xchips" id="xchips"></div>
    <div class="xchips" id="xchips2"></div>
    <div id="xwarn"></div>
    <div class="xtiles" id="xtiles"></div>
    <div class="muted xleg" id="xleg"></div>
    <div class="xbv" id="xbv"></div></div>`;
  F('box_px').closest('section').after(host);
  const val = id => { const e = F(id); const v = e ? e.value.trim() : ''; return v !== '' && isFinite(+v) ? +v : 0; };
  const read = () => {
    const r = F('box_res_a'), rv = r ? r.value.trim() : '';
    return {particle_a: val('particle_a'), raw_box: Math.trunc(val('raw_box')), box_px: Math.trunc(val('box_px')),
            box_res_a: rv !== '' && isFinite(+rv) ? +rv : 5};
  };
  const setv = (id, v) => { const e = F(id); if (e) e.value = v === '' || v == null || v === 0 ? '' : String(v); };
  const f = (x, d = 0) => (+x).toFixed(d);
  ['particle_a', 'raw_box', 'box_px'].forEach(id => { if (F(id) && !(+F(id).value > 0)) setv(id, ''); });
  const legacy = params && params.raw_box === undefined && (params.box_a > 0 || params.particle_apix > 0 || (params.box && params.out_apix));
  let m = null, pv = null, last = null, fetchSeq = 0, fetchTimer = null, sources = null, srcFor = '';
  const picksId = () => ($('#in_picks') || {}).value;      // (none: the form was left before the timer fired)
  const rcSel = F('recenter');

  // re-centring: only the alignments of these picks' particles; the metric "aligned shifts: yes / no"
  const rcBox = document.createElement('div');
  rcBox.className = 'xrc';
  if (rcSel) rcSel.closest('.fr').querySelector('.help').after(rcBox);
  const loadSources = async () => {
    const picks = picksId(); if (!picks || !rcSel || srcFor === picks) return;
    srcFor = picks; sources = null;
    rcBox.innerHTML = '<span class="muted">looking for 2D / 3D alignments of these picks…</span>';
    try { sources = await api('/api/project/recenter_sources?picks=' + encodeURIComponent(picks)); } catch (e) { rcBox.innerHTML = `<span class="err">${esc(e.message)}</span>`; return; }
    if (srcFor !== picks || !host.isConnected) return;
    const want = +(params.recenter || 0), cur = +rcSel.value || want;
    const tn = x => `${String(x.id).padStart(3, '0')} · ${esc((types[x.type] || {}).name || x.type)}`;
    if (!sources.length) {
      rcSel.innerHTML = '<option value="0">none: no 2D / 3D alignment of these picks yet</option>';
      rcSel.disabled = true;
      rcBox.innerHTML = `<div class="xmet"><b>Aligned shifts: no</b> <span class="muted">· no 2D / 3D alignment of these picks yet. Extract, classify (2D) or refine, then extract again re-centred.</span></div>`;
    } else {
      rcSel.disabled = false;
      rcSel.innerHTML = '<option value="0">none: at the picked positions</option>' + sources.map(x =>
        `<option value="${x.id}" ${x.id === cur ? 'selected' : ''}>${tn(x)}${x.label ? ' · ' + esc(x.label) : ''} · ${x.particles.toLocaleString()} particles</option>`).join('');
      rcBox.innerHTML = `<div class="xmet"><b>Aligned shifts: yes</b> <span class="muted">· ${sources.length} job${sources.length > 1 ? 's' : ''} hold shifts of these picks' particles</span></div>
        <table class="xrct"><thead><tr><th>Job</th><th>Picks covered</th><th>Shift from the pick: median</th><th>95 %</th></tr></thead><tbody>${sources.map(x =>
          `<tr><td>${tn(x)}${x.label ? ' <span class="muted">' + esc(x.label) + '</span>' : ''}</td><td>${x.particles.toLocaleString()} of ${x.picks.toLocaleString()} (${f(100 * x.particles / Math.max(x.picks, 1))} %)</td><td>${f(x.shift_median_a, 1)} Å</td><td>${f(x.shift_p95_a, 1)} Å</td></tr>`).join('')}</tbody></table>`;
    }
    if (want && !sources.some(x => x.id === want)) rcBox.insertAdjacentHTML('beforeend', `<div class="xn muted">Job ${String(want).padStart(3, '0')} holds no shifts of these picks: not offered.</div>`);
    if (+rcSel.value !== cur) refetch();
  };
  if (rcSel) rcSel.addEventListener('change', () => refetch(0, true));
  if (F('select')) F('select').addEventListener('change', () => refetch());

  // the numbers the fields give (XBox.numbers) and what the form shows around them
  const state = () => {
    const s = read();
    let n = {}, err = '';
    try { n = XBox.numbers(s, m); } catch (e) { err = e.message; }
    const P = s.particle_a || 1.3 * m.pick_diameter;
    const autoRaw = P > 0 ? XBox.autoRaw(P, s, m) : null;
    const ratio = n.box ? n.src_box / n.box : 1;
    return {s, n, err, P, autoRaw, ratio};
  };
  const rawChips = st => {
    const {P, autoRaw, n} = st;
    if (!(P > 0)) return [];
    const mic = m.mic_apix, marks = {};
    const mark = (b, t) => { if (b) (marks[b] = marks[b] || []).push(t); };
    const fit = a => XBox.EVEN.find(b => b * mic >= a);
    mark(autoRaw, 'suggested'); mark(fit(1.5 * P), '1.5 ×'); mark(fit(2 * P), '2 ×');
    const hi = Math.max(2.6 * P, 1.15 * (autoRaw || 0) * mic);
    const all = XBox.EVEN.filter(b => (b * mic >= 1.1 * P && b * mic <= hi) || marks[b] || b === n.src_box);
    const out = [];
    all.forEach(b => { if (marks[b] || b === n.src_box || !out.length || b >= 1.06 * out[out.length - 1].b) out.push({b, marks: marks[b] || []}); });
    return out;
  };
  const savedChips = st => {
    const raw = st.n.src_box; if (!raw) return [];
    const set = new Set([raw]);
    [1.25, 1.5, 2, 2.5, 3, 4, 5, 6].forEach(r => { const b = XBox.niceBox(raw / r); if (b <= raw && b >= 32) set.add(b); });
    if (st.n.box) set.add(st.n.box);
    return [...set].sort((a, b) => b - a);
  };
  const warnings = st => {
    const {s, n, err, P} = st, w = [], note = [];
    if (err) w.push(esc(err));
    if (legacy && !last) note.push('This job was set up with a box in Å: converted to the raw box and saved box in pixels.');
    if (n.src_box && P > 0 && n.box_a_used < 1.5 * P)
      w.push(`Raw box ${n.src_box} px (${f(n.box_a_used)} Å) is under 1.5 × the particle (${f(1.5 * P)} Å): it cuts the particle's CTF-spread signal and leaves no room for re-centring (beta-galactosidase boxed at 212 Å for a 173 Å particle lost 3D resolution).`);
    else if (n.src_box && st.autoRaw && n.src_box < st.autoRaw)
      note.push(`Smaller than the suggested ${st.autoRaw} px (${f(st.autoRaw * m.mic_apix)} Å), which holds the signal the CTF spreads out to ${f(Math.max(s.box_res_a, 2 * m.mic_apix), 1)} Å at ${f((m.box_defocus_a > 0 ? m.box_defocus_a : XBox.DEFOCUS_A) / 1e4, 2)} µm defocus.`);
    if (n.box && 2 * n.out_apix > s.box_res_a)
      w.push(`Saved at ${f(n.out_apix, 3)} Å/px, the resolution is limited to ${f(2 * n.out_apix, 2)} Å (Nyquist): fine for 2D classification and sorting; extract again with a larger saved box for high resolution.`);
    if (s.raw_box && XBox.niceBox(s.raw_box) !== s.raw_box) note.push(`${s.raw_box} px is moved to the nearest FFT-friendly size, ${XBox.niceBox(s.raw_box)} px.`);
    if (s.box_px && n.src_box && XBox.niceBox(s.box_px) > n.src_box) note.push(`The saved box cannot be larger than the raw box (no upsampling): ${n.src_box} px.`);
    else if (s.box_px && XBox.niceBox(s.box_px) !== s.box_px) note.push(`${s.box_px} px is moved to the nearest FFT-friendly size, ${XBox.niceBox(s.box_px)} px.`);
    return w.map(t => `<div class="xw">${t}</div>`).join('') + note.map(t => `<div class="xn muted">${t}</div>`).join('');
  };
  const wantFov = st => {                      // jobview._default_fov
    const autoA = st.P > 0 ? XBox.autoA(st.P, st.s, m) : 0;
    const fov = Math.max(1.04 * Math.max(2.6 * st.P, 1.15 * autoA), 1.25 * (st.n.box_a_used || 0)) || 400;
    return 10 * Math.ceil(fov / 10);
  };
  const render = (stale = false) => {
    if (!m) return;
    const st = last = state(), {s, n, P} = st;
    F('particle_a').placeholder = m.pick_diameter ? `empty: 1.3 × pick diameter = ${f(1.3 * m.pick_diameter)}` : 'empty: 1.3 × the pick diameter (not set yet)';
    F('raw_box').placeholder = st.autoRaw ? `empty: automatic, ${st.autoRaw} px (${f(st.autoRaw * m.mic_apix)} Å)` : 'empty: automatic';
    F('box_px').placeholder = n.src_box ? `empty: ${n.src_box} px, the raw box (${f(m.mic_apix, 4)} Å/px)` : 'empty: the raw box';
    $('#xinfo').innerHTML = !n.src_box ? (st.err ? '' : 'No particle size yet: the box is set when the Pick job has one (or type a particle size).')
      : `Raw box <b>${n.src_box} px</b> <span class="muted">(micrograph, ${f(m.mic_apix, 3)} Å/px = ${f(n.box_a_used, 1)} Å)</span>
         → saved <b>${n.box} px</b> at <b>${f(n.out_apix, 3)} Å/px</b> <span class="muted">· Nyquist ${f(2 * n.out_apix, 2)} Å${n.box !== n.src_box ? ` · binned ${f(n.src_box / n.box, 2)} ×` : ''}</span>
         ${P > 0 ? `<span class="muted">· particle ${f(P)} Å (box ${f(n.box_a_used / P, 2)} ×)</span>` : ''}`;
    const cs = rawChips(st);
    $('#xchips').innerHTML = cs.length ? `<span class="muted xcl">Raw box (micrograph px):</span>` + cs.map(c => {
      const sb = st.ratio > 1 ? Math.min(XBox.niceBox(c.b / st.ratio), c.b) : c.b;
      return `<button type="button" class="xchip ${c.b === n.src_box ? 'on' : ''}" data-b="${c.b}" title="${c.b} px × ${f(m.mic_apix, 3)} Å/px = ${f(c.b * m.mic_apix, 1)} Å (${f(c.b * m.mic_apix / P, 2)} × the particle)${sb !== c.b ? `, saved ${sb} px` : ''}${c.marks.includes('suggested') ? `: the particle plus its CTF-spread signal at ${f((m.box_defocus_a > 0 ? m.box_defocus_a : XBox.DEFOCUS_A) / 1e4, 2)} µm defocus` : ''}">
        <b>${c.b} px</b><span>${f(c.b * m.mic_apix)} Å${sb !== c.b ? ` → ${sb} px` : ''}</span>${c.marks.length ? `<i>${c.marks.join(' · ')}</i>` : ''}</button>`;
    }).join('') : '';
    const ss = savedChips(st);
    $('#xchips2').innerHTML = ss.length ? `<span class="muted xcl">Saved box (px):</span>` + ss.map(b => {
      const a = n.src_box * m.mic_apix / b;
      return `<button type="button" class="xchip ${b === n.box ? 'on' : ''}" data-s="${b}" title="${n.src_box} px Fourier-cropped to ${b} px: ${f(a, 3)} Å/px, Nyquist ${f(2 * a, 2)} Å"><b>${b} px</b><span>${f(a, 2)} Å/px</span><i>${b === n.src_box ? 'not binned' : `Nyquist ${f(2 * a, 1)} Å`}</i></button>`;
    }).join('') : '';
    $('#xwarn').innerHTML = warnings(st);
    drawTiles();
    if (pv) BoxView.draw($('#xbv'), {bv: pv, num: n.src_box ? Object.assign({mic_apix: m.mic_apix}, n) : null, particle_a: P > 0 ? P : 0, stale});
    if (!stale && pv && pv.picks === picksId() && wantFov(st) > pv.fov_a + 1) refetch(wantFov(st));
  };
  // a dozen picked particles over the view, with the raw box and the particle drawn on
  const drawTiles = () => {
    if (!pv || !last) return;
    const n = last.n, P = last.P > 0 ? last.P : 0;
    document.querySelectorAll('#xtiles canvas').forEach((cv, i) => {
      const im = pv.imgs[i], g = cv.getContext('2d'), W = cv.width, k = W / pv.fov_a, c = W / 2;
      if (!im) return;
      g.drawImage(im, 0, 0, W, W);
      const w = (n.box_a_used || 0) * k;
      if (w > 0) {
        g.fillStyle = 'rgba(0,0,0,.45)'; g.beginPath(); g.rect(0, 0, W, W); g.rect(c - w / 2, c - w / 2, w, w); g.fill('evenodd');
        g.strokeStyle = 'rgba(255,255,255,.95)'; g.lineWidth = 2; g.strokeRect(c - w / 2, c - w / 2, w, w);
      }
      if (P > 0) { g.strokeStyle = css('--data'); g.lineWidth = 2; g.beginPath(); g.arc(c, c, P * k / 2, 0, 2 * Math.PI); g.stroke(); }
    });
    $('#xleg').textContent = `view ${f(pv.fov_a)} Å = ${pv.fov_px} micrograph px, centred on ${pv.recenter && pv.recenter.pending ? `the picks (${(types[pv.recenter.type] || {}).name || pv.recenter.type} ${String(pv.recenter.id).padStart(3, '0')} is ${pv.recenter.status}: the job cuts at its aligned centres once it has finished)` : pv.recenter ? `the aligned centres (${(types[pv.recenter.type] || {}).name || pv.recenter.type} ${String(pv.recenter.id).padStart(3, '0')})` : 'the picks'} · white square: the raw box · blue circle: the particle · shaded: outside the box`;
  };
  const refetch = (fov, now = false) => {
    clearTimeout(fetchTimer);
    if (pv && $('#xbv .bxsc')) render(true);
    fetchTimer = setTimeout(async () => {
      if (!host.isConnected) return;            // the form was left meanwhile (another form's #xtiles is not ours)
      const picks = picksId();
      if (!picks) { m = null; $('#xinfo').textContent = 'Choose a Pick job with picks.'; return; }
      loadSources();
      const my = ++fetchSeq, s = read(), keepFov = pv && pv.picks === picks ? pv.fov_a : 0;
      const recenter = rcSel && !rcSel.disabled ? +rcSel.value || 0 : 0, select = F('select') ? +F('select').value || 0 : 0;
      const dark = F('dark') ? (F('dark').type === 'checkbox' ? F('dark').checked : F('dark').value) : 'pick', fovA = fov || keepFov || 0;
      // the particles and their averages depend on these only: a box field changed asks for the box's pictures alone
      const imgKey = f => [picks, recenter, select, dark, f].join('|');
      const boxOnly = !!(pv && pv.imgKey === imgKey(fovA));
      if (!boxOnly) $('#xleg').textContent = 'cutting particles…';
      let d;
      try {
        d = await api('/api/project/extract_preview?' + new URLSearchParams({picks, particle_a: s.particle_a, raw_box: s.raw_box,
          box_px: s.box_px, box_res_a: s.box_res_a, recenter, select, dark, fov_a: fovA, part: boxOnly ? 'box' : 'all'}));
      } catch (e) { if (my === fetchSeq && host.isConnected) $('#xinfo').innerHTML = `<span class="err">${esc(e.message)}</span>`; return; }
      if (my !== fetchSeq || !host.isConnected) return;
      if (boxOnly) {                            // the same particles: the tiles and averages stay as drawn
        if (!pv || pv.imgKey !== imgKey(fovA)) return;
        const pend = x => !!(x && x.pending);
        if (pend(d.recenter) !== pend(pv.recenter)) { pv.imgKey = null; refetch(0, true); return; }   // (the alignment finished meanwhile: other particles)
        m = Object.assign({}, d.inputs);
        // the box's answer whole (its saved / strip / psf, or none of them), the particles' pictures kept
        pv = Object.assign({}, d, {crops: pv.crops, average: pv.average, average_picks: pv.average_picks, imgs: pv.imgs, picks, imgKey: pv.imgKey});
        render();
        return;
      }
      m = Object.assign({}, d.inputs);
      if (legacy && !last) {                    // version 1: the box in A, converted to pixels (pipeline.extract_settings)
        let raw = 0, out = 0;
        if (params.box && params.out_apix) { raw = Math.round(params.box * params.out_apix / m.mic_apix); out = params.box; }
        else if (params.box_a > 0) { raw = XBox.niceBox(Math.ceil(params.box_a / m.mic_apix)); out = params.particle_apix > m.mic_apix ? XBox.niceBox(raw * m.mic_apix / params.particle_apix) : 0; }
        setv('raw_box', raw); setv('box_px', out && out !== raw ? out : '');
      }
      try {                                    // the form and the server must give the job the same box
        const c = XBox.numbers(s, m);
        if (d.box && (c.box !== d.box || c.src_box !== d.src_box || Math.abs(c.out_apix - d.out_apix) > 1e-9)) console.warn('extract box: form', c, 'server', d);
      } catch (e) { /* the server says so in box_error */ }
      const imgs = await Promise.all((d.crops || []).map(c => new Promise(ok => { const im = new Image(); im.onload = () => ok(im); im.onerror = () => ok(null); im.src = c.src; })));
      const tiles = $('#xtiles');
      if (my !== fetchSeq || !tiles || !host.isConnected) return;
      if (!pv || pv.imgs.length !== imgs.length) tiles.innerHTML = imgs.map((im, i) => `<canvas width="288" height="288" title="${esc(d.crops[i].micrograph)}"></canvas>`).join('');
      else tiles.querySelectorAll('canvas').forEach((cv, i) => cv.title = d.crops[i].micrograph);
      pv = Object.assign(d, {picks, imgs, imgKey: imgKey(d.fov_a)});
      // (jobview: the picks' files not on disk - the boxes still come from the catalog - say why there are no pictures)
      if (!imgs.length) tiles.innerHTML = `<div class="muted">${d.images_error ? `No particle pictures: ${esc(d.images_error)}.` : 'No picks to show yet.'}</div>`;
      render();
    }, now ? 0 : 450);
  };

  // arrows / wheel on a box field: the next FFT-friendly box; a step of exactly 1 (the spin buttons) too
  const nudge = (id, dir) => {
    if (!m || !last || !last.n.src_box) return;
    const cur = id === 'raw_box' ? last.n.src_box : last.n.box, E = XBox.EVEN;
    let nb = dir > 0 ? E.find(b => b > cur) : [...E].reverse().find(b => b < cur);
    if (!nb) return;
    if (id === 'box_px' && nb >= last.n.src_box) nb = last.n.src_box;
    setv(id, id === 'box_px' && nb === last.n.src_box ? '' : nb);
    render(); refetch();
  };
  ['raw_box', 'box_px'].forEach(id => {
    const el = F(id);
    el.addEventListener('input', () => {
      const was = last && last.s[id], now = val(id);
      if (was && now && Math.abs(now - was) === 1) { setv(id, was); nudge(id, now > was ? 1 : -1); }
      else { render(); refetch(); }
    });
    el.addEventListener('change', () => { const v = val(id); if (v > 0 && XBox.niceBox(v) !== v) { setv(id, XBox.niceBox(v)); render(); refetch(); } });
    el.addEventListener('keydown', e => { if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); nudge(id, e.key === 'ArrowUp' ? 1 : -1); } });
    let t0 = 0;
    el.addEventListener('wheel', e => {
      if (document.activeElement !== el) return;
      e.preventDefault();
      if (performance.now() - t0 < 70) return;
      t0 = performance.now(); nudge(id, e.deltaY < 0 ? 1 : -1);
    }, {passive: false});
    el.title = 'Arrow keys / mouse wheel: the next FFT-friendly box';
  });
  ['particle_a', 'box_res_a'].forEach(id => { if (F(id)) F(id).addEventListener('input', () => { render(); refetch(); }); });
  if (F('dark')) F('dark').addEventListener('change', () => refetch());
  $('#xchips').addEventListener('click', e => {
    const c = e.target.closest('.xchip'); if (!c || !last) return;
    const b = +c.dataset.b, sb = last.ratio > 1 ? Math.min(XBox.niceBox(b / last.ratio), b) : b;
    setv('raw_box', b); setv('box_px', sb !== b ? sb : '');
    render(); refetch();
  });
  $('#xchips2').addEventListener('click', e => {
    const c = e.target.closest('.xchip'); if (!c || !last) return;
    const b = +c.dataset.s;
    if (!val('raw_box')) setv('raw_box', last.n.src_box);      // the raw box stays where it is
    setv('box_px', b === last.n.src_box ? '' : b);
    render(); refetch();
  });
  // an alignment as the input already says which particles and where: its two rows would only compete with it
  const syncAligned = () => {
    const el = $('#in_picks'), o = el && el.selectedOptions ? el.selectedOptions[0] : null, on = !!(o && o.parentElement.dataset.aligned);
    [rcSel, F('select')].forEach(e => { if (!e) return; e.closest('.fr').hidden = on; if (on) e.value = '0'; });
  };
  $('#in_picks').addEventListener('change', () => { syncAligned(); pv = null; m = null; srcFor = ''; $('#xtiles').innerHTML = ''; $('#xbv').innerHTML = ''; refetch(0, true); });
  syncAligned();
  refetch(0, true);
}
