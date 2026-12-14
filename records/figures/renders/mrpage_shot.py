# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fig. 4 (viewer_light.png, third version, 2026-11-17): the Fit model page of a job (modelreport.js + modelview.js) in the
light theme of bgal2_page.py, with a stretch of residues (--res) in sticks (element colours, amber carbons) and the map
as a transparent surface zoned around exactly that stretch (modelview zone scope 'list'), the figures' dust rule
(pieces of the zone under --dust-a3 A^3, and density not beside a kept piece, set to the map's zero in the page's copy),
the view turned so the stretch's strands lie horizontal in the image plane, face-on, and the 3D view path traced in the
page. The per-residue Q / CC strip and the Numbers panel stay as the page draws them. Read-only on the project.
    python mrpage_shot.py URL OUT.png --job 017 --res A:833-842,A:850-859 --sigma 3 [--zone 2.5] [--dust-a3 50]
        [--rt 512] [--span 30] [--crop x,y,w,h] [--width 1400 --height 1100 --scale 2] [--angle gl-egl]
Prints the page's raytrace state; exits 3 unless the view reached every sample with no fallback reason."""
import argparse, json, os, re, sys, time
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
_pg = open(os.path.join(HERE, "bgal2_page.py")).read()
LIGHT_CSS = re.search(r'LIGHT_CSS = """(.*?)"""', _pg, re.S).group(1)
SER_MAP = json.loads(re.search(r"SER_MAP = (\{.*?\})", _pg).group(1).replace("'", '"'))
INIT_JS = re.search(r'INIT_JS = r"""(.*?)"""', _pg, re.S).group(1)
HOOK = r"""(elem) => {
  let M; Object.defineProperty(window, 'CelerisModelView', {configurable: true, get() { return M; }, set(v) {
    if (v && v.attach && !v.__kept) { const at = v.attach; v.attach = (vw, cv, trace, o) => { const r = at(vw, cv, trace, o); window.__ov = r; window.__trace = trace; return r; }; v.__kept = true; }
    M = v; }});
  let g; Object.defineProperty(window, 'CelerisModelGeom', {configurable: true, get() { return g; }, set(v) { if (v && v.ELEM) Object.assign(v.ELEM, elem); g = v; }});
}"""
SETUP = r"""async ([ranges, zone, span, tilt, shift]) => {
  const ov = window.__ov, T = window.__trace, keys = T.residues.key || [], n = keys.length;
  const list = new Uint8Array(n), L = [];
  for (const [ch, a, b] of ranges) for (let r = 0; r < n; r++) { const p = keys[r].split(':'); if (p[0] === ch && +p[1] >= a && +p[1] <= b) { list[r] = 1; L.push(r); } }
  const reps = new Uint8Array(n).fill(4); L.forEach(r => reps[r] = 1); ov.reps(reps);   // the stretch in sticks, the rest hidden
  ov.set({nbr_a: 0, front_a: 60, depth_from_a: 60, depth_len_a: 40});
  ov.zone({on: true, scope: 'list', list, radius_a: zone, rev: 9001});
  const caOf = r => { for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === r) return i + 1; return -1; };
  const X = T.xyz, P = L.map(r => { const i = caOf(r); return [X[3 * i], X[3 * i + 1], X[3 * i + 2]]; });
  const c = [0, 1, 2].map(k => P.reduce((s, p) => s + p[k], 0) / P.length);
  let mid = L[0], bd = 1e9; P.forEach((p, k) => { const d = Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]); if (d < bd) { bd = d; mid = L[k]; } });
  ov.focus(mid, {span_a: span, animate: false});
  await new Promise(res => setTimeout(res, 800));
  // face-on, strands horizontal: turn about x then y in 10 deg steps for the largest strand length x strand separation on
  // screen, then roll so the first strand runs left to right
  const v = viewer, q0 = v.orientation, set = (ax, ay) => { v.orientation = q0; v.turn(ax * Math.PI / 180, [1, 0, 0]); v.turn(ay * Math.PI / 180, [0, 1, 0]); };
  const h = ranges.length > 1 ? L.filter(r => keys[r].split(':')[0] === ranges[0][0] && +keys[r].split(':')[1] <= ranges[0][2]) : L;
  const s2 = L.filter(r => !h.includes(r)), scr = rs => rs.map(r => ov.screenOf(caOf(r))), cen = A => ({x: A.reduce((s, p) => s + p.x, 0) / A.length, y: A.reduce((s, p) => s + p.y, 0) / A.length});
  let best = null;
  for (let ax = 0; ax < 360; ax += 10) for (let ay = 0; ay < 360; ay += 10) {
    set(ax, ay); const A = scr(h), B = s2.length ? scr(s2) : A, len = Math.hypot(A[A.length - 1].x - A[0].x, A[A.length - 1].y - A[0].y);
    const sep = s2.length ? Math.hypot(cen(A).x - cen(B).x, cen(A).y - cen(B).y) : 1, sc = len * sep;
    if (!best || sc > best.sc) best = {ax, ay, sc};
  }
  set(best.ax, best.ay);
  const A = scr(h); best.roll = -Math.atan2(A[A.length - 1].y - A[0].y, A[A.length - 1].x - A[0].x);
  v.turn(best.roll, [0, 0, 1]);
  if (tilt) v.turn(tilt * Math.PI / 180, [1, 0, 0]);    // about the strands' (horizontal) axis: side chains up / down
  v.redraw();
  // the stretch's CA centroid to the view's centre: pan, solved from two probes (pan is linear in screen position)
  const cvs = v.gl.canvas.getBoundingClientRect ? v.gl.canvas : null;
  const off = () => { const S = scr(L), c_ = cen(S), cvEl = [...document.querySelectorAll('#stage canvas')].sort((a, b) => b.clientWidth * b.clientHeight - a.clientWidth * a.clientHeight)[0], w = cvEl.clientWidth, hh = cvEl.clientHeight; return [c_.x - w / 2 - shift[0], c_.y - hh / 2 - shift[1]]; };
  const st = v.state, p0 = st.pan.slice(), o0 = off();
  st.pan = [p0[0] + 0.01, p0[1]]; v.redraw(); const ox = off();
  st.pan = [p0[0], p0[1] + 0.01]; v.redraw(); const oy = off();
  const J = [[(ox[0] - o0[0]) / 0.01, (oy[0] - o0[0]) / 0.01], [(ox[1] - o0[1]) / 0.01, (oy[1] - o0[1]) / 0.01]];
  const det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
  if (Math.abs(det) > 1e-9) { st.pan = [p0[0] - (J[1][1] * o0[0] - J[0][1] * o0[1]) / det, p0[1] - (-J[1][0] * o0[0] + J[0][0] * o0[1]) / det]; }
  else st.pan = p0;
  v.redraw();
  document.querySelectorAll('.mv-labels').forEach(e => e.style.display = 'none');   // the chosen residue's name tag
  return {residues: L.map(r => keys[r]), mid: keys[mid], turn: best, pan: st.pan, offset_after: off()};
}"""
_ss = open(os.path.join(HERE, "studioshot.py")).read()
DUST = re.search(r'DUST = r"""(.*?)"""', _ss, re.S).group(1)
# studioshot's rule reads the scene's viewer / trace / selection: here the page's
DUST = DUST.replace("const sc = window.celerisStudio.scene, v = sc.viewer, T = sc.trace, G = window.CelerisModelGeom;",
                    "const v = viewer, T = window.__trace, G = window.CelerisModelGeom;") \
           .replace("rsel = sc.select(sel);", "rsel = (() => { const k = T.residues.key, o = new Uint8Array(k.length); for (let r = 0; r < k.length; r++) { const p = k[r].split(':'); if (sel.some(([c, a, b]) => p[0] === c && +p[1] >= a && +p[1] <= b)) o[r] = 1; } return o; })();")

RMS = r"""() => { const d = viewer.state.data0 || viewer.state.data, hd = viewer.head; const h = new Float64Array(256); for (let i = 0; i < d.length; i++) h[d[i]]++;
  let m = 0, v = 0; for (let k = 0; k < 256; k++) m += h[k] * k; m /= d.length; for (let k = 0; k < 256; k++) v += h[k] * (k - m) * (k - m);
  const r = Math.sqrt(v / d.length) / 255 * (hd.max - hd.min); return {rmsd: +r.toPrecision(4), shape: hd.shape, data0: !!viewer.state.data0, level: +(hd.min + viewer.state.iso * (hd.max - hd.min)).toPrecision(4)}; }"""
ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("out")
ap.add_argument("--job", default="017"); ap.add_argument("--res", required=True)
ap.add_argument("--sigma", default="3"); ap.add_argument("--zone", type=float, default=2.5)
ap.add_argument("--dust-a3", type=float, default=50); ap.add_argument("--rt", type=int, default=512)
ap.add_argument("--span", type=float, default=30)
ap.add_argument("--shift", default="0,0", help="the stretch's CA centroid this many CSS px right, down of the view's centre")
ap.add_argument("--tilt", type=float, default=0, help="after the face-on search: turn about the screen's x (the strands' axis), deg")
ap.add_argument("--width", type=int, default=1400); ap.add_argument("--height", type=int, default=1100)
ap.add_argument("--scale", type=float, default=2); ap.add_argument("--crop", default="")
ap.add_argument("--angle", default="gl-egl"); ap.add_argument("--numbers", default="Fit to the map")
ap.add_argument("--graphics", default='{"key": 1, "ambient": 1, "exposure": 0.6}', help="viewer graphics with the trace (the page's own look, the Coot look: no key light)")
ap.add_argument("--css", default="", help="extra CSS for this page (e.g. a narrower side column: .wrap { --mr-side: 300px })")
ap.add_argument("--stick-r", type=float, default=0, help="the sticks' radius (A) in this page: modelview.js stickR / soloR 0.35 replaced in the served script")
ap.add_argument("--js", action="append", default=[], help="JS run on the page before the trace (e.g. rows hidden)")
ap.add_argument("--base", default="#3ccfe0"); ap.add_argument("--transparency", type=float, default=0.8)
a = ap.parse_args()
ranges = []
for item in a.res.split(","):
    ch, rng = item.split(":"); lo, hi = (rng.split("-") + [rng])[:2]; ranges.append([ch, int(lo), int(hi)])
FLAGS = ["--use-gl=angle", f"--use-angle={a.angle}", "--ignore-gpu-blocklist", "--enable-gpu"]
with sync_playwright() as p:
    b = p.chromium.launch(args=FLAGS)
    ctx = b.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=a.scale, color_scheme="light")
    ctx.add_init_script(f"({INIT_JS})({json.dumps([LIGHT_CSS + a.css, SER_MAP, {'c': 'cyan', 'w': 1.5}])})")
    if a.stick_r:
        def thicker(route):
            r = route.fetch(); body = r.text()
            route.fulfill(response=r, body=body.replace("stickR: 0.35, soloR: 0.35", f"stickR: {a.stick_r}, soloR: {a.stick_r}"))
        ctx.route("**/modelview.js*", thicker)
    ctx.add_init_script(f"({HOOK})({json.dumps({'C': '#f2b33d', 'N': '#4d8ff0', 'O': '#ee6267', 'S': '#e8d44d'})})")
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(a.url.rstrip("/") + "/project#" + a.job); time.sleep(6)
    ack = pg.get_by_text("I acknowledge these terms")
    if ack.count() and ack.first.is_visible():
        ack.first.click(); time.sleep(1)
    pg.wait_for_selector("#mgoto", timeout=90000); time.sleep(4)
    pg.locator('[data-mo="ribbon"]').first.click(); time.sleep(0.5)
    pg.locator('[data-ms="transparent"]').first.click(); time.sleep(0.5)
    pg.evaluate("() => { const s = document.querySelector('#mocol'); s.value = 'element'; s.dispatchEvent(new Event('change', {bubbles: true})); }")
    pg.locator(f'[data-sg="{a.sigma}"]').last.click(); time.sleep(1)
    print("marks off", pg.evaluate("() => [...document.querySelectorAll('[data-mk]')].filter(b => b.getAttribute('aria-pressed') === 'true').map(b => { b.click(); return b.dataset.mk; })"))
    time.sleep(0.5)
    print("rmsd at the sigma button", json.dumps(pg.evaluate(RMS)))
    mid = f"{ranges[0][0]} {(ranges[0][1] + ranges[0][2]) // 2}"
    pg.fill("#mgoto", mid); pg.press("#mgoto", "Enter"); time.sleep(3)
    print("bg", pg.evaluate("() => { viewer.setColors({bg: '#ffffff', base: arguments[0]}); viewer.redraw(); return viewer.colors; }".replace("arguments[0]", json.dumps(a.base))))
    print("numbers", pg.evaluate("""h => { const s = document.querySelector('#mrnum'); s.style.flex = '1 1 auto'; s.style.maxHeight = 'none';
        for (let n = s.nextElementSibling; n; n = n.nextElementSibling) n.style.display = 'none';
        const nb = document.querySelector('.mr-numb'); nb.style.maxHeight = 'none'; nb.style.flex = '1 1 auto';
        const e = [...document.querySelectorAll('.mr-side h5')].find(x => x.textContent.trim() === h);
        if (e) nb.scrollTop += e.getBoundingClientRect().top - nb.getBoundingClientRect().top - 6;
        return Math.round(nb.getBoundingClientRect().height); }""", a.numbers))
    g0 = json.loads(a.graphics)
    if g0.get("projection"):       # the lens before the view search (the search measures the screen with it)
        pg.evaluate("p => { viewer.setGraphics({projection: p}); viewer.redraw(); }", g0["projection"]); time.sleep(0.5)
    print("setup", json.dumps(pg.evaluate(SETUP, [ranges, a.zone, a.span, a.tilt, [float(x) for x in a.shift.split(',')]])))
    time.sleep(2)
    pg.evaluate("t => { if (window.__ov.set) window.__ov.set({transparency: t}); }", a.transparency)
    print("dust", json.dumps(pg.evaluate(DUST, [ranges, a.zone, a.dust_a3])))
    for js in a.js:
        r = pg.evaluate(js); time.sleep(1)
        if r is not None:
            print("js", json.dumps(r)[:1500])
    print("rmsd at the capture", json.dumps(pg.evaluate(RMS)), "label", pg.evaluate("() => (document.querySelector('#mvsig') || {}).textContent"))
    print("level", pg.evaluate("() => document.querySelector('#v3lv') ? document.querySelector('#v3lv').textContent : (document.querySelector('.mr-thr, [id*=thr]') || {}).textContent"))
    time.sleep(1.5)
    pg.mouse.move(5, a.height - 5)
    st, ok = {}, True
    if a.rt:
        pg.evaluate("([n, g]) => viewer.setGraphics(Object.assign({raytrace: 'progressive', rtQuality: 'poster', rtSamples: n, rtRoughness: 1, rtReflectivity: 0, specular: 0}, g))", [a.rt, json.loads(a.graphics)])
        t0 = time.time()
        while time.time() - t0 < 900:
            st = pg.evaluate("() => viewer.raytrace")
            if st.get("samples", 0) >= a.rt and not st.get("preparing"):
                break
            time.sleep(1)
        st.pop("lastExport", None)
        ok = st.get("samples", 0) >= a.rt and st.get("active") and not st.get("reason")
        print("rt", json.dumps(st), round(time.time() - t0, 1), "s")
        print("TRACED" if ok else "NOT TRACED", st.get("samples"), "samples", file=sys.stderr)
    clip = None
    if a.crop:
        x, y, w, h = map(float, a.crop.split(",")); clip = dict(x=x, y=y, width=w, height=h)
    pg.screenshot(path=a.out, clip=clip)
    print("boxes", json.dumps(pg.evaluate("sels => Object.fromEntries(sels.map(s => { const e = document.querySelector(s); if (!e) return [s, null]; const r = e.getBoundingClientRect(); return [s, [r.x, r.y, r.width, r.height].map(Math.round)]; }))", ["#stage", ".mr-strip", ".mr-side", ".jhead", "#mrws"])))
    print("errors", errs[:10])
    b.close()
if not ok:
    sys.exit(3)
