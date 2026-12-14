# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A close-up of a model in its map for bgal_detail.png (NOTES_bgal2.md): the dashboard's Fit model page (modelreport.js,
modelview.js, Coot's mesh as lines from modelmap.js / mapmesh.js at the map's own voxel size) in one render of the
viewer's regular renderer (the path tracer draws maps only as opaque surfaces), light, exported by the viewer's own
snapshot (no page overlays). Set for this page only, nothing written to the project:
  - the model view (CelerisModelView.attach) and its trace are kept as the page makes them (an init-script hook), so the
    script can show only the chosen residues in sticks (context off, editResidues) and centre on them;
  - the mesh lines the page hands to the view (setMeshLines) are kept within ZONE A of the shown atoms (a zone, as
    Coot's or ChimeraX's), the rest of the mesh dropped;
  - element colours (modelgeom.js ELEM, carbons amber), the page's light tokens and a white 3D background.

    python bgal2_closeup.py URL OUT.png --res "A 695" [--n 1] [--turn '[x, y, z]'] [--sigma 1] [--radius 9] [--zone 2.0]
        [--span 16] [--scale 3] [--width 1400 --height 1100] [--mesh-color cyan] [--mesh-width 1.5] [--job 017]
        [--level ABS] [--orient ring|helix|none] [--tilt 35] [--mesh-rgb #10919e]

URL: a view-only dashboard of the project (celeris.render.serve(root)). --n: residues each side of RES in sticks and in
the zone. --sigma: the page's sigma button (k x the map's rmsd over the shown cube). --turn: degrees about the screen's
x, y, z axes after centring. Prints the level, the residues and the numbers of mesh segments kept / dropped."""
import argparse, base64, json, os, sys, time
from playwright.sync_api import sync_playwright
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("out")
ap.add_argument("--job", default="017"); ap.add_argument("--res", required=True)
ap.add_argument("--n", type=int, default=1); ap.add_argument("--turn", default="[0, 0, 0]")
ap.add_argument("--sigma", default="1"); ap.add_argument("--radius", default="9")
ap.add_argument("--zone", type=float, default=2.0); ap.add_argument("--span", type=float, default=16)
ap.add_argument("--scale", type=float, default=3)
ap.add_argument("--width", type=int, default=1400); ap.add_argument("--height", type=int, default=1100)
ap.add_argument("--mesh-color", default="cyan"); ap.add_argument("--mesh-width", type=float, default=1.5)
ap.add_argument("--elem", default="C=#f2b33d,N=#4d8ff0,O=#ee6267,S=#e8d44d")
ap.add_argument("--level", type=float, default=0, help="an absolute map level instead of --sigma (map units)")
ap.add_argument("--orient", default="none", help="ring: the focal residue's aromatic ring tilted --tilt deg from face-on, "
                                                 "the shown atoms spread widest; helix: the CA line of the shown residues "
                                                 "side-on and vertical, side chains spread widest; none")
ap.add_argument("--tilt", type=float, default=35)
ap.add_argument("--min-piece", type=int, default=40, help="mesh pieces of fewer segments (after the zone) dropped")
ap.add_argument("--fine", type=int, default=1, help="the page's Fine mesh (the map resampled at half a voxel)")
ap.add_argument("--mesh-rgb", default="#10919e", help="the mesh lines' colour (the model view's meshStyle)")
ap.add_argument("--angle", default="gl-egl")
a = ap.parse_args()
FLAGS = ["--use-gl=angle", f"--use-angle={a.angle}", "--ignore-gpu-blocklist", "--enable-gpu"]

import ast      # noqa: E402  the light tokens of viewer_light.png: bgal2_page.LIGHT_CSS (read, not imported: it is a script)
LIGHT_CSS = next(ast.literal_eval(n.value) for n in ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "bgal2_page.py")).read()).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "LIGHT_CSS")

HOOK = r"""([css, elem, mesh]) => {
  try { const k = 'celeris-mr-mesh'; const o = JSON.parse(localStorage.getItem(k) || '{}'); localStorage.setItem(k, JSON.stringify(Object.assign(o, mesh))); } catch (e) {}
  document.addEventListener('DOMContentLoaded', () => { const s = document.createElement('style'); s.textContent = css; document.head.appendChild(s); });
  let g; Object.defineProperty(window, 'CelerisModelGeom', {configurable: true, get() { return g; },
    set(v) { if (v && v.ELEM) Object.assign(v.ELEM, elem); g = v; }});
  let M; Object.defineProperty(window, 'CelerisModelView', {configurable: true, get() { return M; }, set(v) {
    if (v && v.attach && !v.__kept) { const at = v.attach; v.attach = (vw, cv, trace, o) => {
      const api = at(vw, cv, trace, o); window.__mv = api; window.__trace = trace;
      const put = api.setMeshLines.bind(api);
      api.setMeshLines = (seg, n) => { window.__seg = [seg, n]; const Z = window.__zone;
        if (!seg || !Z) return put(seg, n);
        const out = new Float32Array(6 * n); let k = 0, drop = 0; const r2 = Z.r * Z.r, P = Z.xyz, m = P.length / 3;
        for (let i = 0; i < n; i++) {
          const x = 0.5 * (seg[6 * i] + seg[6 * i + 3]), y = 0.5 * (seg[6 * i + 1] + seg[6 * i + 4]), z = 0.5 * (seg[6 * i + 2] + seg[6 * i + 5]);
          let near = false;
          for (let j = 0; j < m && !near; j++) { const dx = x - P[3 * j], dy = y - P[3 * j + 1], dz = z - P[3 * j + 2]; near = dx * dx + dy * dy + dz * dz < r2; }
          if (near) { out.set(seg.subarray(6 * i, 6 * i + 6), 6 * k); k++; } else drop++;
        }
        // pieces of mesh cut loose by the zone (fewer than Z.min segments joined by shared ends) dropped too
        const key = (a, b, c) => Math.round(a * 64) + ',' + Math.round(b * 64) + ',' + Math.round(c * 64), par = new Int32Array(k).map((_, i) => i);
        const find = x => { while (par[x] !== x) x = par[x] = par[par[x]]; return x; }, seen = new Map();
        for (let i = 0; i < k; i++) for (const o of [0, 3]) { const h = key(out[6 * i + o], out[6 * i + o + 1], out[6 * i + o + 2]);
          if (seen.has(h)) { const a = find(i), b = find(seen.get(h)); if (a !== b) par[a] = b; } else seen.set(h, i); }
        const size = new Map(); for (let i = 0; i < k; i++) { const r = find(i); size.set(r, (size.get(r) || 0) + 1); }
        const fin = new Float32Array(6 * k); let m2 = 0;
        for (let i = 0; i < k; i++) if (size.get(find(i)) >= (Z.min || 1)) { fin.set(out.subarray(6 * i, 6 * i + 6), 6 * m2); m2++; }
        window.__zoneStats = {kept: m2, dropped: drop, small_pieces_dropped: k - m2}; return put(fin, m2); };
      return api; }; v.__kept = true; }
    M = v; }});
}"""

with sync_playwright() as p:
    b = p.chromium.launch(args=FLAGS)
    ctx = b.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=1, color_scheme="light")
    elem = dict(kv.split("=") for kv in a.elem.split(","))
    ctx.add_init_script(f"({HOOK})({json.dumps([LIGHT_CSS, elem, {'c': a.mesh_color, 'w': a.mesh_width, 'f': bool(a.fine)}])})")
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(a.url.rstrip("/") + "/project#" + a.job)
    time.sleep(6)
    ack = pg.get_by_text("I acknowledge these terms")
    if ack.count() and ack.first.is_visible():
        ack.first.click(); time.sleep(1)
    pg.wait_for_selector("#mgoto", timeout=90000); time.sleep(4)
    pg.locator('[data-mo="sticks"]').first.click(); time.sleep(0.5)
    pg.locator('[data-ms="mesh"]').first.click(); time.sleep(0.5)
    pg.evaluate("v => { const s = document.querySelector('#mocol'); if (s) { s.value = v; s.dispatchEvent(new Event('change', {bubbles: true})); } }", "element")
    pg.fill("#mmrad", a.radius); pg.press("#mmrad", "Enter"); time.sleep(0.5)
    pg.fill("#mgoto", a.res); pg.press("#mgoto", "Enter"); time.sleep(3)
    if a.level:
        pg.evaluate("v => { const H = viewer.head, x = document.querySelector('#v3l'); x.value = Math.round(1000 * (v - H.min) / (H.max - H.min)); x.dispatchEvent(new Event('input', {bubbles: true})); }", a.level)
    else:
        pg.locator(f'[data-sg="{a.sigma}"]').last.click()
    time.sleep(1)
    info = pg.evaluate("""async ([n, zone, span, turn, orient, tilt, rgb, minseg]) => {
        const mv = window.__mv, T = window.__trace, v = viewer, r = mv.state.hi;
        mv.set({mode: 'sticks', context: 'off', nbr_a: 0});
        const L = []; for (let k = r - n; k <= r + n; k++) L.push(k);
        mv.editResidues(L);
        mv.focus(r, {span_a: span, animate: false});
        mv.set({front_a: 60, depth_from_a: 60, depth_len_a: 30});
        const res = T.res, X = T.xyz, keep = [];
        for (let i = 0; i < T.n_atoms; i++) if (L.includes(res[i])) keep.push(X[3 * i], X[3 * i + 1], X[3 * i + 2]);
        window.__zone = {xyz: Float32Array.from(keep), r: zone / (T.apix || 1), min: minseg};
        if (window.__seg) mv.setMeshLines(window.__seg[0], window.__seg[1]);
        mv.meshStyle({coot: [1, 3, 5].map(k => parseInt(rgb.slice(k, k + 2), 16) / 255)});
        // orientation search: every turn about x then y in 10 deg steps from the page's view, scored on the projection
        const atoms = []; for (let i = 0; i < T.n_atoms; i++) if (L.includes(res[i])) atoms.push(i);
        // the trace has no atom names: atoms come in the model file's order (N, CA, C, O, CB, CG, ...), so the ring and the
        // CA are found by their place in the residue
        const own = q => atoms.filter(i => res[i] === q);
        const rname = q => ((T.residues.key || [])[q] || '').split(':').pop();
        const RINGPOS = {TRP: [7, 9, 10, 11, 12, 13], TYR: [5, 6, 7, 8, 9, 10], PHE: [5, 6, 7, 8, 9, 10], HIS: [5, 6, 7, 8, 9]};
        const ring6 = (RINGPOS[rname(r)] || []).map(k => own(r)[k]).filter(i => i !== undefined);
        const caOf = q => own(q)[1];
        const cas = L.map(caOf).filter(i => i !== undefined);
        const scr = ids => ids.map(i => mv.screenOf(i));
        const polyArea = P => { let s = 0; for (let k = 0; k < P.length; k++) { const p = P[k], q = P[(k + 1) % P.length]; s += p.x * q.y - q.x * p.y; } return Math.abs(s) / 2; };
        const hull = P => { const Q = P.slice().sort((p, q) => p.x - q.x || p.y - q.y); const cr = (o, p, q) => (p.x - o.x) * (q.y - o.y) - (p.y - o.y) * (q.x - o.x);
          const lo = [], up = []; for (const p of Q) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
          for (const p of Q.slice().reverse()) { while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); } return lo.slice(0, -1).concat(up.slice(0, -1)); };
        // the helix axis: the centroids of the first and the last four CAs (a turn and a bit each), on the screen
        const cen = P => P.reduce((o, p) => ({x: o.x + p.x / P.length, y: o.y + p.y / P.length}), {x: 0, y: 0});
        const axisEnds = () => { const w = Math.min(4, cas.length); return [cen(scr(cas.slice(0, w))), cen(scr(cas.slice(-w)))]; };
        const q0 = v.orientation; let best = null, rmax = 0, cmax = 0;
        const cands = [];
        if (orient !== 'none') for (let ax = 0; ax < 360; ax += 10) for (let ay = 0; ay < 360; ay += 10) {
          v.orientation = q0; v.turn(ax * Math.PI / 180, [1, 0, 0]); v.turn(ay * Math.PI / 180, [0, 1, 0]);
          const S = scr(atoms), spread = polyArea(hull(S));
          let d2 = Infinity; for (let p = 0; p < S.length; p++) for (let q = p + 1; q < S.length; q++) { const dx = S[p].x - S[q].x, dy = S[p].y - S[q].y; d2 = Math.min(d2, dx * dx + dy * dy); }
          let key = 0;
          if (orient === 'ring' && ring6.length >= 3) { const R = scr(ring6); const c = R.reduce((o, p) => ({x: o.x + p.x / R.length, y: o.y + p.y / R.length}), {x: 0, y: 0});
            key = polyArea(R.slice().sort((p, q) => Math.atan2(p.y - c.y, p.x - c.x) - Math.atan2(q.y - c.y, q.x - c.x))); }
          if (orient === 'helix' && cas.length >= 2) { const A = axisEnds(); key = Math.hypot(A[0].x - A[1].x, A[0].y - A[1].y); }
          rmax = Math.max(rmax, key); cands.push({ax, ay, spread, key, sep: Math.sqrt(d2)});
        }
        for (const c of cands) {
          const ratio = c.key / (rmax || 1);
          const want = orient === 'ring' ? Math.cos(tilt * Math.PI / 180) : 1;
          c.score = -4 * Math.abs(ratio - want) + c.spread / Math.max(...cands.map(x => x.spread)) + 0.02 * Math.min(c.sep, 8);
          c.ratio = ratio;
          if (!best || c.score > best.score) best = c;
        }
        let roll = 0;
        if (best) { v.orientation = q0; v.turn(best.ax * Math.PI / 180, [1, 0, 0]); v.turn(best.ay * Math.PI / 180, [0, 1, 0]);
          if (orient === 'helix') { const A = axisEnds(); roll = Math.atan2(A[1].x - A[0].x, A[1].y - A[0].y); v.turn(-roll, [0, 0, 1]); }
          if (orient === 'ring') { const R = scr(ring6), c = scr([caOf(r)])[0];      // the ring above its CA
            const m = R.reduce((o, p) => ({x: o.x + p.x / R.length, y: o.y + p.y / R.length}), {x: 0, y: 0});
            roll = Math.atan2(m.x - c.x, -(m.y - c.y)); v.turn(roll, [0, 0, 1]); } }
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((ax, k) => { if (turn[k]) v.turn(turn[k] * Math.PI / 180, ax); });
        window.__orient = best ? {ax: best.ax, ay: best.ay, ratio: +best.ratio.toFixed(3), roll_deg: +(roll * 180 / Math.PI).toFixed(1), min_sep_px: +best.sep.toFixed(1)} : null;
        v.setColors({bg: '#ffffff'}); v.redraw();
        await new Promise(res => setTimeout(res, 1500));
        return {ring: ring6.length, residue: r, shown: L, atoms: keep.length / 3, apix: T.apix, keys: (T.residues.key || []).slice(L[0], L[L.length - 1] + 1)};
    }""", [a.n, a.zone, a.span, json.loads(a.turn), a.orient, a.tilt, a.mesh_rgb, a.min_piece])
    time.sleep(2)
    if pg.evaluate("() => !!window.__seg"):       # the latest mesh again through the zone (the page may have re-sent it)
        pg.evaluate("() => window.__mv.setMeshLines(window.__seg[0], window.__seg[1])"); time.sleep(0.5)
    info["zone"] = pg.evaluate("() => window.__zoneStats || null")
    info["orient"] = pg.evaluate("() => window.__orient || null")
    info["level"] = pg.evaluate("() => document.querySelector('#v3lv') ? document.querySelector('#v3lv').textContent : null")
    info["threshold"] = pg.evaluate("() => { const e = [...document.querySelectorAll('.mr-qbar *')].find(x => x.children.length === 0 && /Threshold/.test(x.textContent)); return e ? e.parentElement.textContent.replace(/\\s+/g, ' ').slice(0, 80) : null; }")
    # the mesh lines take the map's colour (the page's meshApply: viewer setColors base)
    pg.evaluate("rgb => { window.__mv.meshStyle({coot: [1, 3, 5].map(k => parseInt(rgb.slice(k, k + 2), 16) / 255)}); viewer.setColors({base: rgb, bg: '#ffffff'}); viewer.redraw(); }", a.mesh_rgb)
    time.sleep(0.5)
    data = pg.evaluate("sc => viewer.snapshot({scale: sc, background: 'shown'})", a.scale)
    info["errors"] = errs[:10]
    b.close()
with open(a.out, "wb") as fh:
    fh.write(base64.b64decode(data.split(",", 1)[1]))
print(json.dumps(info, default=str)[:3000])
