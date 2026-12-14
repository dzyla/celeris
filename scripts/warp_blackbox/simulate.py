# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Simulated tilt series of point markers for black-box measurement of WarpTools' geometry.

Writes one single-frame MRC "movie" per tilt and an IMOD-style .mdoc per series, so that WarpTools imports them like
data from a microscope (fs_motion_and_ctf / fs_ctf -> ts_import). Markers are 3D Gaussians; the projection of a 3D
Gaussian is a 2D Gaussian centred on the projected point, so every image is rendered analytically from the marker
list and a chosen ("rendering") geometry. The rendering geometry is recorded next to the images; the measured WarpTools
geometry is compared against it (validate_images.py), so nothing here assumes how WarpTools works.

Rendering geometry (all in this script's own convention):
  pixel (i, j) of an image = column i, row j of the MRC array, value at pixel centre (i, j)
  image centre c = (W / 2, H / 2) in those pixel units (W, H = image width, height)
  marker at (X, Y, Z) in Angstrom relative to the volume centre;
  tilt t: x' = cos(t) X + sin(t) Z (sign `tilt_sign` multiplies t), y' = Y   (rotation about the image Y axis)
  in-plane rotation by `axis_deg` (counter-clockwise, +x towards +y), then shift (sx, sy) Angstrom per tilt
  pixel = c + (x'', y'') / apix

Usage:
  python simulate.py --config CONFIG.json --out DIR
CONFIG keys: name, width, height, apix, tilts (list of deg, acquisition order), dose_per_tilt, markers (list of
[X, Y, Z] Angstrom) or a "marker_grid" spec, sigma_a (marker sigma, Angstrom), amplitude, background, noise,
tilt_sign (+1), axis_deg (0), shifts_a (per-tilt [sx, sy], default 0), seed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np


def write_mrc(path, data, apix):
    """Minimal MRC2014 writer, mode 2 (float32), data[z][y][x] (x fastest)."""
    data = np.ascontiguousarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data[None]
    nz, ny, nx = data.shape
    hdr = np.zeros(256, dtype=np.int32)
    hdr[0:3] = (nx, ny, nz)
    hdr[3] = 2
    hdr[7:10] = (nx, ny, nz)
    f = hdr.view(np.float32)
    f[10:13] = (nx * apix, ny * apix, nz * apix)
    f[13:16] = (90.0, 90.0, 90.0)
    hdr[16:19] = (1, 2, 3)
    f[19], f[20], f[21] = float(data.min()), float(data.max()), float(data.mean())
    hdr[23] = 0
    hdr[26] = 20140
    f[54] = float(data.std())
    raw = bytearray(hdr.tobytes())
    raw[208:212] = b"MAP "
    raw[212:216] = bytes([0x44, 0x44, 0, 0])
    with open(path, "wb") as fh:
        fh.write(bytes(raw))
        fh.write(data.tobytes())


def read_mrc(path):
    """Minimal MRC reader (modes 0, 1, 2, 12): returns (data[z][y][x], apix_x)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    hdr = np.frombuffer(raw[:1024], dtype=np.int32)
    nx, ny, nz, mode = hdr[0], hdr[1], hdr[2], hdr[3]
    next_ = hdr[23]
    cella = np.frombuffer(raw[40:52], dtype=np.float32)
    dt = {0: np.int8, 1: np.int16, 2: np.float32, 6: np.uint16, 12: np.float16}[int(mode)]
    data = np.frombuffer(raw[1024 + next_:], dtype=dt, count=int(nx) * int(ny) * int(nz)).reshape(nz, ny, nx)
    return data.astype(np.float32), float(cella[0] / nx) if nx else 0.0


def project(markers, tilt_deg, cfg, shift=(0.0, 0.0)):
    """Rendering geometry -> pixel positions (N x 2: column, row) in one tilt."""
    t = math.radians(cfg.get("tilt_sign", 1) * tilt_deg)
    X, Y, Z = markers[:, 0], markers[:, 1], markers[:, 2]
    x1 = math.cos(t) * X + math.sin(t) * Z
    y1 = Y
    a = math.radians(cfg.get("axis_deg", 0.0))
    x2 = math.cos(a) * x1 - math.sin(a) * y1 + shift[0]
    y2 = math.sin(a) * x1 + math.cos(a) * y1 + shift[1]
    c = np.array([cfg["width"] / 2.0, cfg["height"] / 2.0])
    return np.stack([x2, y2], 1) / cfg["apix"] + c


def render(pos, cfg, rng):
    W, H = cfg["width"], cfg["height"]
    s = cfg.get("sigma_a", 6.0) / cfg["apix"]
    img = np.full((H, W), float(cfg.get("background", 100.0)), np.float64)
    r = int(math.ceil(5 * s))
    for x0, y0 in pos:
        i0, i1 = max(0, int(x0) - r), min(W, int(x0) + r + 2)
        j0, j1 = max(0, int(y0) - r), min(H, int(y0) + r + 2)
        if i0 >= i1 or j0 >= j1:
            continue
        xi = np.arange(i0, i1)[None, :]
        yj = np.arange(j0, j1)[:, None]
        img[j0:j1, i0:i1] += cfg.get("amplitude", -50.0) * np.exp(-((xi - x0) ** 2 + (yj - y0) ** 2) / (2 * s * s))
    if cfg.get("noise", 0.0) > 0:
        img += rng.normal(0, cfg["noise"], img.shape)
    return img


def markers_of(cfg):
    if "markers" in cfg:
        return np.asarray(cfg["markers"], float)
    g = cfg["marker_grid"]           # {"nx":, "ny":, "step_a":, "z_a": [per column] or number}
    out = []
    for j in range(g["ny"]):
        for i in range(g["nx"]):
            x = (i - (g["nx"] - 1) / 2) * g["step_a"]
            y = (j - (g["ny"] - 1) / 2) * g["step_a"]
            z = g["z_a"][i % len(g["z_a"])] if isinstance(g.get("z_a"), list) else g.get("z_a", 0.0)
            out.append([x, y, z])
    return np.asarray(out, float)


def mdoc_text(name, cfg, files):
    lines = [f"PixelSpacing = {cfg['apix']}", f"ImageFile = {name}.mrc", f"ImageSize = {cfg['width']} {cfg['height']}",
             "DataMode = 2", "", f"[T = simulated markers]", ""]
    cum = 0.0
    for k, (t, fn) in enumerate(zip(cfg["tilts"], files)):
        lines += [f"[ZValue = {k}]", f"TiltAngle = {t:.2f}", f"ExposureDose = {cfg['dose_per_tilt']}",
                  f"PriorRecordDose = {cum:.2f}", f"PixelSpacing = {cfg['apix']}", "NumSubFrames = 1",
                  f"SubFramePath = X:\\frames\\{fn}", f"DateTime = 01-Jan-25  10:{k // 60:02d}:{k % 60:02d}", ""]
        cum += cfg["dose_per_tilt"]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "mdoc").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.get("seed", 0))
    m = markers_of(cfg)
    name = cfg["name"]
    files, truth = [], []
    shifts = cfg.get("shifts_a") or [[0.0, 0.0]] * len(cfg["tilts"])
    for k, t in enumerate(cfg["tilts"]):
        fn = f"{name}_{k + 1:03d}_{t:.1f}.mrc"
        pos = project(m, t, cfg, shifts[k])
        write_mrc(out / "frames" / fn, render(pos, cfg, rng), cfg["apix"])
        files.append(fn)
        truth.append({"tilt": t, "file": fn, "order": k, "positions_px": pos.tolist()})
    (out / "mdoc" / f"{name}.mrc.mdoc").write_text(mdoc_text(name, cfg, files))
    (out / f"{name}_truth.json").write_text(json.dumps({"config": cfg, "markers_a": m.tolist(), "tilts": truth},
                                                        indent=1))
    print(f"{name}: {len(files)} tilts, {len(m)} markers -> {out}")


if __name__ == "__main__":
    main()
