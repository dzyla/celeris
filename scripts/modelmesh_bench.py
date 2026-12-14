# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Times of the model page's map parts (modelmaps.py, web/mapmesh.js): B filter of a whole map, a mesh sub-box, and the
isosurface extraction in node (the browser runs the same code).

    python scripts/modelmesh_bench.py MAP.mrc [--box 360] [--level-sigma 1.5] [--radii 15 25] [--b -80 120]
        [--samplings 1 1.5 2 3]

--box resamples the map first (exact Fourier crop / pad: voltools.resample) to that many voxels, so a 240 px map at
1.376 A/px becomes 360 px at 0.917 A/px. The sub-boxes are cut around the strongest-density half of the map's centre
region (several centres, median times). --samplings: the sub-box on a finer grid (modelmaps.SAMPLINGS, the menu's
"sampling x2"), its time, its extraction (step 1 / f) and its difference from the whole map's exact Fourier
interpolation at the same points (rms and largest, in the map's rmsd; `exact_at`).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def exact_at(v, pts):
    """The whole map's periodic Fourier interpolation (its spectrum zero-padded, the Nyquist term split between +-k:
    modelmaps.fourier_upsample's) at points pts = (z, y, x) arrays of voxel coordinates, separably: the exact values a
    whole fine map would hold there, without making it."""
    import torch
    t = torch.as_tensor(np.asarray(v, np.float64))
    for d in range(3):
        n = t.shape[d]
        X = torch.fft.rfft(t, dim=d)
        k = torch.arange(n // 2 + 1, dtype=torch.float64)
        w = torch.full_like(k, 2.0)
        w[0] = 1.0
        if n % 2 == 0:
            w[-1] = 1.0
        x = torch.as_tensor(np.asarray(pts[d], np.float64))
        E = torch.exp(2j * np.pi * x[:, None] * k[None, :] / n) * (w / n)[None, :]      # (points, frequencies)
        t = torch.tensordot(X.movedim(d, -1), E.T.to(X.dtype), dims=1).real.movedim(-1, d)
    return t.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("--box", type=int, default=0)
    ap.add_argument("--level-sigma", type=float, default=1.5)
    ap.add_argument("--radii", type=float, nargs="+", default=[15.0, 25.0])
    ap.add_argument("--b", type=float, nargs="*", default=[-80.0, 120.0])
    ap.add_argument("--samplings", type=float, nargs="+", default=[1.0])
    ap.add_argument("--res", type=float, default=3.3, help="the map's resolution (A): the sharpening's low-pass")
    a = ap.parse_args()
    from celeris import modelmaps
    from celeris.maputil import read_mrc, write_mrc
    v, apix = read_mrc(a.map)
    if a.box and a.box != v.shape[0]:
        from celeris.voltools import resample
        t0 = time.perf_counter()
        v, apix = resample(v, apix, apix * v.shape[0] / a.box, dev="cpu")
        v = np.ascontiguousarray(v.cpu().numpy() if hasattr(v, "cpu") else v, np.float32)
        print(f"resampled to {v.shape[0]}^3 at {apix:.3f} A/px in {time.perf_counter() - t0:.1f} s")
    tmp = tempfile.mkdtemp(prefix="mmbench_", dir=os.environ.get("TMPDIR_BENCH") or None)
    path = os.path.join(tmp, "map.mrc")
    write_mrc(path, v, apix)
    out = dict(box=int(v.shape[0]), apix=round(float(apix), 4))
    for b in a.b:                                   # the whole-map B filter (prepare's step; read and write apart)
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            w = modelmaps.bfactor(v, apix, b, a.res)
            ts.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        write_mrc(os.path.join(tmp, "b.mrc"), w, apix)
        tw = time.perf_counter() - t0
        t0 = time.perf_counter()
        read_mrc(path)
        tr = time.perf_counter() - t0
        out[f"b{b:+.0f}"] = dict(filter_s=round(min(ts), 3), filter_first_s=round(ts[0], 3), write_s=round(tw, 3), read_s=round(tr, 3))
        print(f"B {b:+.0f}: filter {min(ts):.2f} s (first {ts[0]:.2f}), read {tr:.2f} s, write {tw:.2f} s")
    rms = float(v.std())
    level = a.level_sigma * rms
    n = v.shape[0]
    rng = np.random.default_rng(0)
    centres = [np.array([n / 2, n / 2, n / 2]) + rng.uniform(-n / 8, n / 8, 3) for _ in range(5)]
    js = os.path.join(HERE, "celeris", "web", "mapmesh.js")
    for r in a.radii:
      for fs in a.samplings:
        sts, files, errs = [], [], []
        for k, c in enumerate(centres):
            modelmaps.subbox(path, c, r, sampling=fs)   # (opened once: the dashboard keeps it mapped)
            t0 = time.perf_counter()
            head, sub = modelmaps.subbox(path, c, r, sampling=fs)
            sts.append(time.perf_counter() - t0)
            step = head.get("step", 1.0)
            if fs > 1 and k < 2:                       # against the whole map's interpolation at the same points
                pts = [head["start"][d] + step * np.arange(head["size"][d]) for d in range(3)]
                e = sub - exact_at(v, pts)
                errs.append((float(e.std()) / rms, float(np.abs(e).max()) / rms))
            f = os.path.join(tmp, f"sub{k}.f32")
            sub.astype("<f4").tofile(f)
            files.append(dict(file=f, size=head["size"], start=head["start"], step=step, centre=[float(x) for x in c]))
        node = f"""
const M = require({json.dumps(js)}), fs = require('fs');
const L = {level}, R = {(r + modelmaps.MARGIN_A) / apix};
const out = [];
for (const s of {json.dumps(files)}) {{
  const b = fs.readFileSync(s.file), d = new Float32Array(b.buffer, b.byteOffset, b.length / 4);
  M.extract(d, s.size, s.start, L, {{centre: s.centre, radius: R, step: s.step}});
  const t = [];
  let m;
  for (let k = 0; k < 5; k++) {{ m = M.extract(d, s.size, s.start, L * (1 + 0.01 * k), {{centre: s.centre, radius: R, step: s.step}}); t.push(m.ms); }}
  t.sort((a, b) => a - b);
  out.push({{ms: t[2], n: m.n, tri: m.triangles}});
}}
console.log(JSON.stringify(out));"""
        res = json.loads(subprocess.run(["node", "-e", node], capture_output=True, text=True, check=True).stdout)
        med = lambda xs: float(np.median(xs))
        key = f"r{r:g}" + (f"_s{fs:g}" if fs != 1 else "")
        out[key] = dict(subbox_ms=round(1000 * med(sts), 2), sub=files[0]["size"], mb=round(4 * np.prod(files[0]["size"]) / 1e6, 1),
                        extract_ms=round(med([x["ms"] for x in res]), 1),
                        segments=int(med([x["n"] for x in res])), triangles=int(med([x["tri"] for x in res])))
        if errs:
            out[key].update(err_rms=round(max(x[0] for x in errs), 5), err_max=round(max(x[1] for x in errs), 4))
        print(f"radius {r:g} A, sampling x{fs:g}: sub-box {files[0]['size']} ({out[key]['mb']} MB) in {1000 * med(sts):.1f} ms, "
              f"extraction {out[key]['extract_ms']} ms, {out[key]['segments']} segments, {out[key]['triangles']} triangles "
              f"(level {a.level_sigma} rms)" + (f"; vs the whole map: rms {out[key]['err_rms']:.4f}, max {out[key]['err_max']:.3f} x rmsd" if errs else ""))
    print(json.dumps(out))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
