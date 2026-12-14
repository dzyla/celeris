#!/usr/bin/env python
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Place molecules page ray traced (web/placescene.js FS_TRACE through volume.js's progressive tracer), in a real
browser on a running dashboard and a finished PlaceMolecules job.

    python scripts/placemol_raytrace_check.py --url http://127.0.0.1:PORT --project ROOT --job 154 [--unit TS_01]
        [--password-file FILE] [--soft | --angle vulkan] [--shots DIR] [--json OUT] [--copies 5]

1. Interactive and traced pictures of the default view (the slice on), saved for a look.
2. Depth and positions: per type and segmentation (the tomogram off, that one alone, transparent background) the traced
   coverage mask against the interactive one: intersection over union.
3. Shadows: the traced membranes / the slice where no copy covers them, with the copies shown vs hidden (the copies'
   shadows and occlusion darken them); the same for the interactive renderer.
4. Finite frames: no black pixels where the interactive picture has a surface; the average not 0.
5. The slab view: traced by the scene's voxel proxy (placescene.js vst.traceScene); --proxy: that tracer's ms per sample
   and picture on the default view too.
6. Timing: BVH (BLAS, TLAS) build and upload, ms per sample at the viewport (default 1259 x 680), RMSE to a reference
   (512 samples on a GPU) after 4 / 16 / 64 / 128 / 256 samples - the first under 1 % of the range is "clean".
7. --copies k: every type's copies repeated k times (each copy moved by up to 400 Å): the same timings for a scene of
   k x the job's copies.
8. Image export: celerisScene.snapshot takes the traced frame (differs from the interactive picture); its time at scale 1
   and 2 (the Image button's), the size, no lost WebGL context.

Exit 1 on a failed check. Needs playwright (pip install playwright; python -m playwright install chromium).
"""
import argparse
import base64
import io
import json
import os
import sys
import time
from urllib.parse import quote

import numpy as np
from PIL import Image
from celeris.terms import browser_seen  # noqa: E402 - the licence dialog's acknowledgement in a checking browser


def img(url):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGBA")).astype(np.float32)


def save(url, path):
    if path:
        with open(path, "wb") as f:
            f.write(base64.b64decode(url.split(",", 1)[1]))


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def lum(x):
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


class Result:
    def __init__(self):
        self.fails = []

    def check(self, ok, what):
        print(("ok    " if ok else "FAIL  ") + what, flush=True)
        if not ok:
            self.fails.append(what)


# the traced picture of the present view with n samples (snapshotAsync), its wall time
TRACED = """async ([n, bg]) => { const S = window.celerisScene, V = S.viewer;
  V.setGraphics({raytrace: 'progressive', rtSamples: n >= 512 ? 512 : n >= 128 ? 128 : 32}); await S.settle(60000);
  const t0 = performance.now(); const url = await V.snapshotAsync({samples: n, background: bg}); const t1 = performance.now();
  return {url, ms: t1 - t0, raytrace: V.raytrace, stats: S.traceStats()}; }"""
PLAIN = """async ([bg]) => { const S = window.celerisScene, V = S.viewer; V.setGraphics({raytrace: 'off'}); await S.settle();
  return V.snapshot({background: bg}); }"""
# the page's Image export (celerisScene.snapshot = the Image button's still(): the samples set, then the PNG) at a scale
EXPORT = """async ([scale, n]) => { const S = window.celerisScene, V = S.viewer;
  V.setGraphics({raytrace: 'progressive', rtSamples: n}); await S.settle(60000);
  const t0 = performance.now(); const url = await S.snapshot({scale}); const t1 = performance.now();
  return {url, ms: t1 - t0, target: V.raytrace.target, lost: window.__lost || 0}; }"""
LOST = """() => { window.__lost = 0; for (const c of document.querySelectorAll('canvas'))
  c.addEventListener('webglcontextlost', () => { window.__lost++; }); }"""
KEYS = """() => { const S = window.celerisScene; return {types: S.scene.types.map(t => t.key), segs: (S.scene.segments || []).map(g => g.key),
  units: S.scene.units.map(u => u.name)}; }"""
SHOW = """([keys, on]) => { const S = window.celerisScene; for (const k of keys) S.setVisible(k, on); }"""
REPLICATE = """(k) => { const P = window.celerisScene.placeScene, st = P.state; let n = 0;
  let s = 7; const R = () => (s = (s * 1103515245 + 12345) % 2147483648) / 2147483648;
  const hd = window.celerisScene.viewer.head, kA = window.CelerisPlaceGeom.boxPerA(hd, st.unit)[0];
  for (const [key, T] of st.types) { if (T.segment || !T.n) continue;
    const m = T.n, buf = new Float32Array(12 * m * k), rgba = new Uint8Array(4 * m * k), index = [];
    for (let r = 0; r < k; r++) for (let i = 0; i < m; i++) { const j = r * m + i;
      buf.set(T.buf.subarray(12 * i, 12 * i + 12), 12 * j); rgba.set(T.rgba.subarray(4 * i, 4 * i + 4), 4 * j);
      if (r) for (let c = 0; c < 3; c++) buf[12 * j + c] += (R() - 0.5) * 800 * kA;
      if (T.index) index.push(T.index[i]); }
    P.setInstances(key, buf, rgba, T.index ? (T.index.constructor === Array ? index : new T.index.constructor(index)) : null); n += m * k; }
  return n; }"""


def timings(pg, res, tag, soft, shots, numbers):
    """BVH build / upload, ms per sample, samples to a clean image."""
    out = {}
    first = pg.evaluate(TRACED, [1, "shown"])
    out["first_sample_ms"] = first["ms"]
    out["stats"] = first["stats"]
    out["raytrace"] = {k: first["raytrace"].get(k) for k in ("active", "reason", "note", "target")}
    res.check(bool(first["raytrace"]["active"]), f"{tag}: ray tracing active ({first['raytrace'].get('reason') or 'ok'})")
    n_ms = 16 if soft else 64
    r = pg.evaluate(TRACED, [n_ms, "shown"])
    out["ms_per_sample"] = r["ms"] / n_ms
    print(f"  {tag}: BVH {first['stats']}  first sample {first['ms']:.0f} ms, {out['ms_per_sample']:.1f} ms per sample ({n_ms})")
    ladder = [1, 4, 8, 16] if soft else [4, 16, 64, 128, 256]
    ref_n = 16 if soft else 512
    ref = img(pg.evaluate(TRACED, [ref_n, "shown"])["url"])
    out["rmse"] = {}
    for n in ladder:
        if n >= ref_n:
            continue
        x = img(pg.evaluate(TRACED, [n, "shown"])["url"])
        out["rmse"][n] = float(np.sqrt(((x[..., :3] - ref[..., :3]) ** 2).mean()))
    clean = [n for n, e in sorted(out["rmse"].items()) if e < 2.55]
    out["clean_samples"] = clean[0] if clean else None
    out["ref_samples"] = ref_n
    print(f"  {tag}: RMSE to {ref_n} samples {out['rmse']}, clean (< 1 %) at {out['clean_samples']}")
    numbers[tag] = out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--unit", default="")
    ap.add_argument("--password-file", default="")
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--angle", default="gl-egl")
    ap.add_argument("--chrome", default="")
    ap.add_argument("--width", type=int, default=1259)
    ap.add_argument("--height", type=int, default=680)
    ap.add_argument("--shots", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--copies", type=int, default=0, help="also time a scene of every copy repeated this many times")
    ap.add_argument("--proxy", action="store_true", help="also time the voxel-proxy tracer on the same view")
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright
    shots = a.shots and os.path.join(a.shots, "soft" if a.soft else "gpu")
    if shots:
        os.makedirs(shots, exist_ok=True)
    sp = lambda name: shots and os.path.join(shots, name)          # noqa: E731
    flags = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] if a.soft else (
        ["--use-angle=vulkan", "--enable-features=Vulkan"] if a.angle == "vulkan" else ["--use-gl=angle", f"--use-angle={a.angle}"]) + [
        "--ignore-gpu-blocklist", "--enable-gpu"]
    res, errs, numbers = Result(), [], {}
    url = f"{a.url.rstrip('/')}/placemol?project={quote(a.project)}&job={quote(a.job)}&bare=1" + (f"&unit={quote(a.unit)}" if a.unit else "")
    with sync_playwright() as p:
        b = p.chromium.launch(args=flags, executable_path=a.chrome or None)
        ctx = b.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=1)
        ctx.add_init_script(browser_seen())   # the licence dialog would cover the page
        if a.password_file:
            pw = open(a.password_file).read().split("\n")[0].strip()
            r = ctx.request.post(a.url.rstrip("/") + "/login", form={"password": pw, "next": "/project"},
                                 headers={"X-Celeris-Client": "script"}, max_redirects=0)
            if r.status not in (200, 303):
                raise SystemExit(f"login refused: HTTP {r.status}")
        pg = ctx.new_page()
        pg.set_default_timeout(900_000)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" or "did not compile" in m.text or "could not be ray traced" in m.text else None)
        t0 = time.time()
        pg.goto(url)
        pg.wait_for_function("() => window.celerisScene", timeout=300_000)
        pg.evaluate("async () => { await window.celerisScene.ready; await window.celerisScene.settle(6000); }")
        numbers["load_s"] = time.time() - t0
        numbers["renderer"] = pg.evaluate("() => { const g = document.createElement('canvas').getContext('webgl2'), e = g.getExtension('WEBGL_debug_renderer_info'); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER); }")
        numbers["viewport"] = [a.width, a.height]
        pg.evaluate(LOST)
        print("renderer:", numbers["renderer"], f" page ready in {numbers['load_s']:.1f} s")
        K = pg.evaluate(KEYS)
        print("types:", K)
        # 1. the default view
        plain = pg.evaluate(PLAIN, ["shown"])
        save(plain, sp("1_interactive.png"))
        numbers["copies"] = pg.evaluate("() => { let n = 0; for (const T of window.celerisScene.placeScene.state.types.values()) if (!T.segment) n += T.n; return n; }")
        tm = timings(pg, res, "scene", a.soft, shots, numbers)
        tr = pg.evaluate(TRACED, [16 if a.soft else 256, "shown"])
        save(tr["url"], sp("1_traced.png"))
        x = img(tr["url"])
        res.check(np.isfinite(x).all() and x[..., :3].mean() > 3, "traced frame not black")
        # 7. the Image export takes the traced frame
        snap = img(pg.evaluate("async () => await window.celerisScene.snapshot({scale: 1})"))
        res.check(float(np.abs(snap[..., :3] - img(plain)[..., :3]).mean()) > 1.0 and float(np.abs(snap[..., :3] - x[..., :3]).mean()) < 12,
                  "Image export = the traced frame (not the interactive one)")
        # 8. Image export at scale 1 and 2 (the Image button's PNG is scale 2): wall time, size, no lost context (a
        # software renderer's GPU watchdog), not black
        numbers["export"] = {}
        for scale in (1, 2):
            e = pg.evaluate(EXPORT, [scale, 16 if a.soft else 128])
            x2 = img(e["url"])
            save(e["url"], sp(f"7_export_x{scale}.png"))
            numbers["export"][scale] = {"ms": e["ms"], "samples": e["target"], "size": [x2.shape[1], x2.shape[0]], "lost": e["lost"]}
            print(f"  Image export x{scale}: {x2.shape[1]} x {x2.shape[0]}, {e['target']} samples, {e['ms'] / 1000:.1f} s")
            res.check(e["lost"] == 0 and x2.shape[1] == scale * a.width and x2[..., :3].mean() > 3,
                      f"Image export x{scale}: {x2.shape[1]} x {x2.shape[0]} px, not black, context kept ({e['lost']} lost)")
        # 2. masks per type, the tomogram off
        pg.evaluate("async () => await window.celerisScene.setLook({tomo: 'off', box: false})")
        allk = K["types"] + K["segs"]
        masks, numbers["iou"], numbers["iou_own_lod"] = {}, {}, {}
        lods = pg.evaluate("() => ({view: window.celerisScene.placeScene.stats.lods, traced: window.celerisScene.traceStats().lods})")
        numbers["lods"] = lods
        print("  levels of detail:", lods)
        for k in allk:
            pg.evaluate(SHOW, [allk, False])
            pg.evaluate(SHOW, [[k], True])
            mi = img(pg.evaluate(PLAIN, ["transparent"]))[..., 3] > 127
            pg.evaluate("() => window.celerisScene.placeScene.set({traceView: true})")      # the view's levels of detail
            ti_url = pg.evaluate(TRACED, [8, "transparent"])["url"]
            pg.evaluate("() => window.celerisScene.placeScene.set({traceView: false})")
            mt = img(ti_url)[..., 3] > 127
            mo = img(pg.evaluate(TRACED, [8, "transparent"])["url"])[..., 3] > 127
            masks[k] = mi
            numbers["iou"][k] = v = iou(mi, mt)
            numbers["iou_own_lod"][k] = vo = iou(mi, mo)
            save(ti_url, sp(f"2_mask_{k}.png"))
            res.check(v > (0.95 if mi.sum() > 2000 else 0.8), f"mask IoU {k}: {v:.3f} at the view's level of detail "
                      f"({int(mi.sum())} px interactive, {int(mt.sum())} traced); at the traced level {vo:.3f}")
        # 3. shadows on the membranes: copies shown vs hidden
        pg.evaluate(SHOW, [allk, True])
        if K["segs"]:
            seg = np.zeros_like(next(iter(masks.values())))
            for k in K["segs"]:
                seg |= masks[k]
            cop = np.zeros_like(seg)
            for k in K["types"]:
                cop |= masks[k]
            free = seg & ~cop
            wc_url = pg.evaluate(TRACED, [16 if a.soft else 128, "shown"])["url"]
            with_c = img(wc_url)
            save(wc_url, sp("3_membranes_with_copies.png"))
            pg.evaluate(SHOW, [K["types"], False])
            no_c_url = pg.evaluate(TRACED, [16 if a.soft else 128, "shown"])["url"]
            save(no_c_url, sp("3_membranes_alone.png"))
            no_c = img(no_c_url)
            r_tr = float(lum(with_c)[free].mean() / max(lum(no_c)[free].mean(), 1e-6))
            pi_no = img(pg.evaluate(PLAIN, ["shown"]))
            pg.evaluate(SHOW, [K["types"], True])
            pi_with = img(pg.evaluate(PLAIN, ["shown"]))
            r_pl = float(lum(pi_with)[free].mean() / max(lum(pi_no)[free].mean(), 1e-6))
            numbers["membrane_ratio"] = {"traced": r_tr, "interactive": r_pl, "pixels": int(free.sum())}
            res.check(r_tr < 0.97, f"membranes darker beside the copies (traced {r_tr:.3f}, interactive {r_pl:.3f}, {int(free.sum())} px)")
            # 4. finite: black pixels on surfaces are noise (paths that found no light) only if they go with more samples -
            # a NaN, once in the accumulator, stays
            nb = 16 if a.soft else 128
            on_s = seg | cop
            share = lambda x: float(((x[..., :3].max(-1) < 1) & on_s).sum() / max(on_s.sum(), 1))   # noqa: E731
            b_lo, b_hi = share(img(pg.evaluate(TRACED, [nb // 4, "shown"])["url"])), share(with_c)
            numbers["black_share"] = {nb // 4: b_lo, nb: b_hi}
            res.check(b_hi < 0.0005 or b_hi < 0.6 * b_lo, f"black pixels on surfaces {b_lo:.3%} at {nb // 4} samples, {b_hi:.3%} at {nb} (noise, not NaN)")
        # the slice: copies shown vs hidden
        pg.evaluate("async () => await window.celerisScene.setLook({tomo: 'slice', box: true})")
        pg.evaluate(SHOW, [K["segs"], False])
        sw = img(pg.evaluate(TRACED, [16 if a.soft else 128, "shown"])["url"])
        pg.evaluate(SHOW, [K["types"], False])
        so = img(pg.evaluate(TRACED, [16 if a.soft else 128, "shown"])["url"])
        pg.evaluate(SHOW, [allk, True])
        cop = np.zeros(sw.shape[:2], bool)
        for k in K["types"]:
            cop |= masks[k]
        slice_px = (np.abs(so[..., :3] - so[2, 2, :3]).sum(-1) > 6) & ~cop     # (the slice: not the background)
        r_sl = float(lum(sw)[slice_px].mean() / max(lum(so)[slice_px].mean(), 1e-6))
        numbers["slice_ratio"] = r_sl
        res.check(r_sl < 0.99, f"the slice darker where the copies shadow it (ratio {r_sl:.3f})")
        # the slab view: the scene's voxel-proxy tracer (placescene vst.traceScene) instead
        pg.evaluate("async () => await window.celerisScene.setLook({tomo: 'slab'})")
        slab = pg.evaluate(TRACED, [8, "shown"])
        save(slab["url"], sp("4_slab_proxy.png"))
        vox = pg.evaluate("() => !!window.celerisScene.placeScene.state.vox")
        res.check(bool(slab["raytrace"]["active"]) and vox, f"slab view: traced by the voxel proxy ({slab['raytrace'].get('reason') or 'active'})")
        pg.evaluate("async () => await window.celerisScene.setLook({tomo: 'slice'})")
        # the voxel proxy on the same view, for comparison (ms per sample, its picture)
        if a.proxy:
            pg.evaluate("() => window.celerisScene.placeScene.set({traceProxy: true})")
            n_p = 16 if a.soft else 64
            pr = pg.evaluate(TRACED, [n_p, "shown"])
            save(pg.evaluate(TRACED, [16 if a.soft else 256, "shown"])["url"], sp("5_proxy_traced.png"))
            numbers["proxy"] = {"ms_per_sample": pr["ms"] / n_p, "voxels": pg.evaluate("() => window.celerisScene.placeScene.state.vox && window.celerisScene.placeScene.state.vox.dims"),
                                "voxel_ms": pg.evaluate("() => window.celerisScene.placeScene.state.vox && window.celerisScene.placeScene.state.vox.ms"),
                                "reason": pr["raytrace"].get("reason")}
            print("  voxel proxy:", numbers["proxy"])
            pg.evaluate("() => window.celerisScene.placeScene.set({traceProxy: false})")
        # 6. many copies
        if a.copies > 1:
            n = pg.evaluate(REPLICATE, a.copies)
            print(f"  {n} copies")
            numbers["many_copies"] = n
            tm2 = timings(pg, res, f"scene_x{a.copies}", a.soft, shots, numbers)
            save(pg.evaluate(TRACED, [16 if a.soft else 128, "shown"])["url"], sp(f"6_x{a.copies}.png"))
            del tm2
        del tm
        numbers["errors"] = errs
        b.close()
    for e in errs:
        print("page:", e[:300])
    res.check(not [e for e in errs if "did not compile" in e or "could not be ray traced" in e or "Error" in e], "no page errors")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(numbers, f, indent=1, default=float)
    print("FAILED: " + "; ".join(res.fails) if res.fails else "all checks passed")
    sys.exit(1 if res.fails else 0)


if __name__ == "__main__":
    main()
