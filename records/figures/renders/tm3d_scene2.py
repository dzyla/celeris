# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Preprint figure tm_ribosomes3d, panels (a) and (c), second version (2026-11-17, the rt-quality tracer): as tm3d_scene.py,
with the export taken by volume.js snapshotAsync and checked (samples completed, no fallback), the lens set through the
viewer's graphics (fov / projection) instead of a patched constant, --scalebar (the screen position of a segment on the
micrograph plane, for a scale bar drawn in the layout) and --region (only the copies whose picks lie in a region).

A PlaceMolecules scene, path traced by the dashboard's own
renderer (web/placemol.html -> placescene.js FS_TRACE through volume.js's progressive tracer), in headless Chromium on
the GPU. Read-only on the project: the page is served by celeris.render's view-only server.

    python tm3d_scene.py PROJECT JOB UNIT OUT.png [--camera JSON] [--look JSON] [--graphics JSON] [--rt 256]
        [--width 2560 --height 1560] [--focal 6] [--level-ice] [--lift A] [--single X,Y] [--height-colours] [--plane-lowpass 15]
        [--json OUT.json]

- Colours: the job's own per-type colours (its `colors` setting); --height-colours instead colours every copy by its
  height above the fitted ice plane (ramp --ramp over +-span / 2).
- --level-ice: each copy moved along z only, to its height above the plane fitted to its micrograph's copies'
  depths (tm2d.depth_stats on z = -(defocus - median), the ice tilt removed); the micrograph's plane (z = 0) is then
  that fitted plane. --lift A raises every copy by A on top (default 0).
- --focal F: the renderer's focal length (screen half-height at distance 1 = 1 / F; the page's own value 1.8, a 58 deg
  field of view): the camera constant is replaced in the two scripts as the browser loads them (page.route), so a
  longer focal length gives a near-orthographic view from a distant camera. Nothing in the code changes.
- --single X,Y: every type reduced to its one copy nearest to (X, Y) A, given the identity rotation (the map in its
  own frame) at that copy's position: a single reconstruction drawn by the same renderer (panel c).
- --hide KEY,...: types not drawn.
- --plane-lowpass A / --plane-size N: the micrograph plane as the page's volume request returns it with these
  parameters (lowpass, size) added.
Graphics are setGraphics keys (volume.js GRAPHICS_DEFAULTS: matte = specular 0, rtRoughness 1, rtReflectivity 0).
Prints (and with --json writes) the report: renderer, copies, heights, camera, ray-trace state, levels of detail.
"""
import argparse
import base64
import json
import re
import sys
import time
from urllib.parse import quote

import numpy as np

from celeris import placemol as pm
from celeris import placerender as pr
from celeris import render as rd
from celeris.project import Project
from celeris.tm2d import depth_stats

ap = argparse.ArgumentParser()
ap.add_argument("project"); ap.add_argument("job"); ap.add_argument("unit"); ap.add_argument("out")
ap.add_argument("--camera", default='{"axis": "tilted", "zoom": 1.5}')
ap.add_argument("--look", default='{}')
ap.add_argument("--graphics", default='{}')
ap.add_argument("--rt", type=int, default=256, help="path-traced samples (0: the interactive renderer)")
ap.add_argument("--width", type=int, default=2560); ap.add_argument("--height", type=int, default=1560)
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--capture", default="export", choices=["screen", "export"], help="screen: the page's interactive "
                "progressive trace left to reach --rt samples (32 / 128 / 512), then the canvas as shown; export: "
                "volume.js snapshotAsync (empty pictures or hangs now and then here)")
ap.add_argument("--focal", type=float, default=1.8)
ap.add_argument("--rt-quality", default="poster", help="the tracer's preset with --rt (volume.js RT_QUALITY)")
ap.add_argument("--plane-lowpass", type=float, default=0.0, help="the micrograph plane low-passed to this (A): the "
                "page's own volume request with its lowpass parameter")
ap.add_argument("--plane-size", type=int, default=0, help="the plane's texture size (px; the page asks for 1536)")
ap.add_argument("--level-ice", action="store_true")
ap.add_argument("--lift", type=float, default=0.0)
ap.add_argument("--single", default="")
ap.add_argument("--hide", default="")
ap.add_argument("--height-colours", action="store_true")
ap.add_argument("--ramp", default="0F2E35,3CCFE0,A6EBF2")
ap.add_argument("--span", type=float, default=1200.0)
ap.add_argument("--background", default="white")
ap.add_argument("--level", default="", help="surface level per type, key=value (map units)")
ap.add_argument("--json", default="")
ap.add_argument("--scalebar", default="", help="X,Y,L[,y]: the segment from (X, Y) to (X + L, Y) A (,y: to (X, Y + L)) on the micrograph plane "
                "(box z of the plane): its two ends' positions in the image (device px) go to the report")
ap.add_argument("--droplines", default="", help="KEY[:F]: the type KEY (a rod map along z, --rod-a long, centred) "
                "re-placed as one vertical line per copy of the first type, from the micrograph plane (box z 0) to the "
                "copy's centre; F thins the rod (x, y scale; default 0.5)")
ap.add_argument("--rod-a", type=float, default=500.0, help="the rod map's length (A)")
ap.add_argument("--region", default="", help="X0,Y0,W,H (A): only the copies whose picks lie in it are drawn")
ap.add_argument("--timeout", type=float, default=900)
a = ap.parse_args()

prj = Project(rd._root(a.project))
job = prj.job(a.job)
ins = pm.instances_of(prj, job.name, a.unit)
report = dict(unit=a.unit, focal=a.focal, types={})
stops = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in a.ramp.split(",")], np.float64)
rels, colours = {}, {}
for key, d in ins["types"].items():
    xyz = np.asarray(d["xyz"], np.float64).reshape(-1, 3)
    st = depth_stats(xyz[:, :2], -xyz[:, 2])                # depth_stats takes defocus offsets (dz > 0 = lower)
    p = st["plane"]
    rel = xyz[:, 2] + (p[0] * xyz[:, 0] + p[1] * xyz[:, 1] + p[2])                # height above the plane (A)
    rels[key] = rel
    if a.height_colours:
        t = np.clip(0.5 + rel / a.span, 0, 1) * (len(stops) - 1)
        k = np.minimum(t.astype(int), len(stops) - 2)
        rgb = stops[k] * (1 - (t - k))[:, None] + stops[k + 1] * (t - k)[:, None]
        colours[key] = np.c_[np.round(rgb), np.full(len(rgb), 255)].astype(np.uint8).ravel().tolist()
    report["types"][key] = dict(n=int(d["n"]), height_5_95=[round(float(np.percentile(rel, 5))),
                                                             round(float(np.percentile(rel, 95)))],
                                height_min_max=[round(float(rel.min())), round(float(rel.max()))],
                                ice_tilt_deg=st.get("ice_tilt_deg"))

FOCAL = re.compile(r"(?<![\d.])1\.8(?![\d])")


def patch(route):
    """volume.js (every file of it: vol*.js) / placescene.js as served, with the camera's focal constant 1.8 replaced (--focal)."""
    r = route.fetch()
    body = r.text()
    n = len(FOCAL.findall(body))
    report.setdefault("focal_patch", {})[route.request.url.rsplit("/", 1)[-1].split("?")[0]] = n
    route.fulfill(response=r, body=FOCAL.sub(repr(float(a.focal)), body))


base = rd.serve(prj.root)
url = f"{base.rstrip('/')}/placemol?project={quote(prj.root)}&job={quote(job.name)}&bare=1&unit={quote(a.unit)}"
look, cam, gfx = json.loads(a.look), json.loads(a.camera), json.loads(a.graphics)
with rd._playwright()() as pw:
    b, kind, ren = pr.launch(pw, "gpu", print)
    pg = b.new_page(viewport={"width": a.width, "height": a.height}, device_scale_factor=1)
    pg.set_default_timeout(a.timeout * 1000)
    if abs(a.focal - 1.8) > 1e-9:
        pg.route(re.compile(r".*/(vol[a-z]*|placescene)\.js(\?.*)?$"), patch)
    if a.plane_lowpass or a.plane_size:
        def plane(route):
            u = route.request.url
            if a.plane_size:
                u = re.sub(r"size=\d+", f"size={a.plane_size}", u)
            route.continue_(url=u + (f"&lowpass={a.plane_lowpass:g}" if a.plane_lowpass else ""))
        pg.route(re.compile(r".*/api/project/placemol/volume\?.*"), plane)
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(url)
    pg.wait_for_function("() => window.celerisScene", timeout=a.timeout * 1000)
    pg.evaluate("async () => { await window.celerisScene.ready; }")
    for kv in filter(None, a.level.split(",")):
        k, v = kv.split("=")
        pg.evaluate("async ([k, v]) => await window.celerisScene.setLevel(k, v)", [k, float(v)])
    for k in filter(None, a.hide.split(",")):
        pg.evaluate("k => window.celerisScene.setVisible(k, false)", k)
    if look:
        pg.evaluate("async o => await window.celerisScene.setLook(o)", look)
    for key, c in colours.items():
        pg.evaluate("([k, c]) => window.celerisScene.placeScene.setColours(k, new Uint8Array(c))", [key, c])
    # z (and, with --single, the copies) through the page's own instance buffers: 12 floats a copy, its position in the
    # tomogram box's units then the rotation's columns in box units per A (placegeom.instanceBuffer)
    for key, d in ins["types"].items():
        z = np.asarray(d["xyz"], np.float64).reshape(-1, 3)
        dz = (rels[key] - z[:, 2] if a.level_ice else np.zeros(len(z))) + a.lift
        i, j = int(np.argmin(z[:, 2])), int(np.argmax(z[:, 2]))
        one = -1
        keep = None
        if a.region:
            rx0, ry0, rw_, rh_ = map(float, a.region.split(","))
            keep = np.flatnonzero((z[:, 0] >= rx0) & (z[:, 0] < rx0 + rw_) & (z[:, 1] >= ry0) & (z[:, 1] < ry0 + rh_)).tolist()
            report["types"][key]["region_copies"] = len(keep)
            report["types"][key]["region_height_min_max"] = [round(float(rels[key][keep].min())), round(float(rels[key][keep].max()))]
        if a.single:
            sx, sy = map(float, a.single.split(","))
            one = int(np.argmin((z[:, 0] - sx) ** 2 + (z[:, 1] - sy) ** 2))
            report["types"][key]["single"] = dict(index=one, xyz_a=[round(float(v)) for v in z[one]])
            cam.setdefault("at_a", [float(z[one, 0]), float(z[one, 1]), float(z[one, 2] + dz[one])])
        pg.evaluate("""([k, i, j, zi, zj, dz, one, keep]) => { const S = window.celerisScene, T = S.placeScene.state.types.get(k);
            const kz = (T.inst[12 * j + 2] - T.inst[12 * i + 2]) / (zj - zi), b = Float32Array.from(T.inst);
            for (let c = 0; c < T.n; c++) b[12 * c + 2] += kz * dz[c];
            if (keep) { const bb = new Float32Array(12 * keep.length), cc = T.rgba.length >= 4 * T.n ? new Uint8Array(4 * keep.length) : T.rgba;
              keep.forEach((c, m) => { bb.set(b.subarray(12 * c, 12 * c + 12), 12 * m); if (cc !== T.rgba) cc.set(T.rgba.subarray(4 * c, 4 * c + 4), 4 * m); });
              S.placeScene.setInstances(k, bb, cc, keep.map(c => T.index ? T.index[c] : c)); return; }
            if (one < 0) { S.placeScene.setInstances(k, b, T.rgba, T.index); return; }
            const s = Math.hypot(b[12 * one + 3], b[12 * one + 4], b[12 * one + 5]);
            const c = new Float32Array([b[12 * one], b[12 * one + 1], b[12 * one + 2], s, 0, 0, 0, s, 0, 0, 0, s]);
            const col = T.rgba.length >= 4 * T.n ? T.rgba.slice(4 * one, 4 * one + 4) : T.rgba;
            S.placeScene.setInstances(k, c, col, [T.index ? T.index[one] : one]); }""",
                    [key, i, j, float(z[i, 2]), float(z[j, 2]), dz.tolist(), one, keep])
    if a.droplines:
        rk, f = (a.droplines.split(":") + ["0.5"])[:2]
        first = next(k for k in ins["types"] if k != rk)
        report["droplines"] = pg.evaluate("""([rk, first, f, L]) => { const S = window.celerisScene, P = S.placeScene.state.types.get(first),
            R = S.placeScene.state.types.get(rk), n = P.n, b = new Float32Array(12 * n); let zmin = 1e9, zmax = -1e9;
            for (let c = 0; c < n; c++) { const x = P.inst[12 * c], y = P.inst[12 * c + 1], zc = P.inst[12 * c + 2];
              const s = Math.hypot(P.inst[12 * c + 3], P.inst[12 * c + 4], P.inst[12 * c + 5]);
              b.set([x, y, zc / 2, f * s, 0, 0, 0, f * s, 0, 0, 0, zc / L], 12 * c); zmin = Math.min(zmin, zc); zmax = Math.max(zmax, zc); }
            S.placeScene.setInstances(rk, b, R.rgba.length >= 4 * R.n ? R.rgba.slice(0, 4 * n) : R.rgba, P.index ? Array.from(P.index) : null);
            return {lines: n, copy_z_box: [zmin, zmax]}; }""", [rk, first, float(f), a.rod_a])
    pg.evaluate("async o => await window.celerisScene.setCamera(o)", cam)
    if gfx:
        pg.evaluate("g => window.celerisScene.viewer.setGraphics(g)", gfx)
    t0 = time.perf_counter()
    def blank(url):                                  # an empty export (all zeros) happens now and then: try again
        import io
        from PIL import Image
        return not np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))).any()
    tries = 0
    if a.rt and a.capture == "screen":
        # the interactive progressive trace (rtSamples: 32 / 128 / 512) left to finish on the page, then the canvas as
        # shown: volume.js's export (snapshotAsync) here returned empty pictures or hung now and then
        pg.evaluate("""async ([n, bg]) => { const S = window.celerisScene, V = S.viewer; V.setColors({bg});
            V.setGraphics({raytrace: 'progressive', rtSamples: n, quality: 'high'}); await S.settle(60000); }""",
                    [a.rt, "#ffffff" if a.background == "white" else a.background])
        t1, last = time.perf_counter(), -1
        while time.perf_counter() - t1 < a.timeout:
            r = pg.evaluate("() => { const r = window.celerisScene.viewer.raytrace; return {s: r.samples, t: r.target, p: !!r.preparing, a: r.active, why: r.reason}; }")
            if r["s"] != last:
                print(f"trace {r}", file=sys.stderr, flush=True)
                last = r["s"]
            if r["s"] >= a.rt and not r["p"]:
                break
            time.sleep(1.0)
        time.sleep(1.0)
        r2 = pg.evaluate("() => window.celerisScene.viewer.raytrace.samples")
        box = pg.evaluate("() => { const c = window.celerisScene.viewer.canvas || document.querySelector('canvas'); const b = c.getBoundingClientRect(); return {x: b.left, y: b.top, width: b.width, height: b.height, w: c.width, h: c.height}; }")
        png = pg.screenshot(clip={k: box[k] for k in ("x", "y", "width", "height")})
        data = "data:image/png;base64," + base64.b64encode(png).decode()
        report["raytrace"] = dict(samples=r2, canvas=[box["w"], box["h"]], css=[box["width"], box["height"]], capture="screen")
    if a.rt and a.capture == "export":
        # the rt-quality tracer's export: the samples asked for, or the reason it could not trace (then exit 3)
        data = pg.evaluate("""async ([n, bg, sc, q]) => { const S = window.celerisScene, V = S.viewer;
            V.setGraphics(Object.assign({raytrace: 'progressive'}, q ? {rtQuality: q} : {}, {rtSamples: n}));
            for (let k = 0; ; k++) {             // a finer mesh arriving mid-export restarts the tracer: settle, try again
              await S.settle(60000); await new Promise(r => setTimeout(r, 1500)); await S.settle(60000);
              try { return await V.snapshotAsync({samples: n, background: bg, scale: sc}); }
              catch (e) { if (k >= 4 || !String(e).includes('cancelled')) throw e; } } }""", [a.rt, a.background, a.scale, a.rt_quality])
        report["raytrace"] = pg.evaluate("() => { const r = window.celerisScene.viewer.raytrace; return r ? {active: r.active, reason: r.reason, target: r.target, lastExport: r.lastExport} : null; }")
        print(f"export: {time.perf_counter() - t0:.1f} s, blank {blank(data)}", file=sys.stderr, flush=True)
    if not a.rt:
        data = pg.evaluate("async ([sc, bg]) => await window.celerisScene.snapshot({scale: sc, background: bg})",
                           [a.scale, a.background])
    if a.scalebar:
        sbv = a.scalebar.split(",")
        X, Yb, Lb = map(float, sbv[:3])
        along_y = len(sbv) > 3 and sbv[3] == "y"
        report["scalebar"] = pg.evaluate("""([pts, unit, sc]) => { const S = window.celerisScene, V = S.viewer, G = window.CelerisPlaceGeom;
            const u = S.scene.units.find(x => x.name === unit), cam = V.camera(), r = cam.rot, c = cam.ctr, cv = V.canvas || document.querySelector('canvas');
            const W = cv.clientWidth, H = cv.clientHeight, asp = W / Math.max(H, 1), F = cam.focal || 1.8;
            return pts.map(p => { const b = G.aToBox(p, V.head, u); b[2] = 0;          // on the plane (the slice at the box's middle)
              const px = b[0] - c[0], py = b[1] - c[1], pz = b[2] - c[2];
              const c0 = r[0] * px + r[1] * py + r[2] * pz, c1 = r[3] * px + r[4] * py + r[5] * pz, c2 = r[6] * px + r[7] * py + r[8] * pz;
              const dz = cam.dist - c2, ux = (c0 + cam.pan[0]) * F / (dz * asp), uy = (c1 + cam.pan[1]) * F / dz;
              return [(ux + 1) / 2 * W * sc, (1 - uy) / 2 * H * sc]; }); }""", [[[X, Yb, 0], [X, Yb + Lb, 0] if along_y else [X + Lb, Yb, 0]], a.unit, a.scale])
    report["draw_s"] = round(time.perf_counter() - t0, 1)
    report["renderer"], report["launch"] = ren, kind
    report["state"] = pg.evaluate("() => window.celerisScene.state()")
    report["stats"] = pg.evaluate("() => window.celerisScene.stats()")
    report["trace_lods"] = pg.evaluate("() => { const o = {}; for (const [k, T] of window.celerisScene.placeScene.state.types) o[k] = T.traceWant; return o; }")
    report["page_errors"] = errs[:10]
    b.close()
with open(a.out, "wb") as fh:
    fh.write(base64.b64decode(data.split(",", 1)[1]))
txt = json.dumps(report, indent=1)
print(txt[:2500])
if a.json:
    with open(a.json, "w") as fh:
        fh.write(txt)
rd.close()
if a.rt and a.capture == "export":
    e = (report.get("raytrace") or {}).get("lastExport") or {}
    ok = (e.get("samples") or 0) >= a.rt and not (report.get("raytrace") or {}).get("reason")
    print(f"{'TRACED' if ok else 'NOT TRACED'}: {e.get('samples')} of {a.rt} samples, denoised {e.get('denoised')}", file=sys.stderr)
    sys.exit(0 if ok else 3)
sys.exit(0)
