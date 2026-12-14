# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Black-box measurement of WarpTools' tilt-series geometry through ts_eval_model: every case edits a copy of an
imported tilt-series XML, maps a fixed set of 3D points and stores what the tool returns.

Usage:
  python run_experiments.py --work WORK --series g0 g1 --out raw.json
WORK/<series> are simulated series imported by prepare.sh. The raw file holds, per case: the series, the edits (in
forward_model.project's dictionary form), the points and the measured (x, y, rot, tilt, psi, defocusU) per point and
tilt. analyze.py compares them with the reference model and writes the fixture file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evalmodel import Series  # noqa: E402

GRID_TAGS = {"movement_x": "GridMovementX", "movement_y": "GridMovementY", "volume_x": "GridVolumeWarpX",
             "volume_y": "GridVolumeWarpY", "volume_z": "GridVolumeWarpZ", "angle_x": "GridAngleX",
             "angle_y": "GridAngleY", "angle_z": "GridAngleZ"}
TILT_TAGS = {"angles": "Angles", "dose": "Dose", "use": "UseTilt", "axis": "AxisAngle", "offset_x": "AxisOffsetX",
             "offset_y": "AxisOffsetY"}
ATTRS = {"level_x": "LevelAngleX", "level_y": "LevelAngleY"}


def apply(xml, edits):
    for k, v in edits.items():
        if k in GRID_TAGS:
            xml.set_grid(GRID_TAGS[k], np.asarray(v, float))
        elif k in TILT_TAGS:
            xml.set_tilts(TILT_TAGS[k], v)
        elif k in ATTRS:
            xml.set_attr(ATTRS[k], float(v))
        else:
            raise KeyError(k)
    return xml


def points_for(dims, rng, n_in=12, n_out=4):
    """Points inside the tomogram plus a few outside it (extrapolation), Angstrom from the centre."""
    VX, VY, VZ = dims
    inside = np.c_[rng.uniform(-0.45, 0.45, n_in) * VX, rng.uniform(-0.45, 0.45, n_in) * VY,
                   rng.uniform(-0.45, 0.45, n_in) * VZ]
    outside = np.c_[rng.choice([-1, 1], n_out) * rng.uniform(0.55, 0.75, n_out) * VX,
                    rng.choice([-1, 1], n_out) * rng.uniform(0.55, 0.75, n_out) * VY,
                    rng.choice([-1, 1], n_out) * rng.uniform(0.55, 0.8, n_out) * VZ]
    return np.round(np.r_[inside, outside], 3)


def cases(T, rng):
    """(group, name, edits) for one series with T tilts."""
    c = []
    r = lambda *shape, s=1.0: np.round(rng.normal(0, s, shape), 4).tolist()      # noqa: E731
    k = np.arange(T)
    c.append(("geometry", "baseline", {}))
    for v in (30.0, -85.6, 175.0):
        c.append(("geometry", f"axis_const_{v}", {"axis": [v] * T}))
    c.append(("geometry", "axis_per_tilt", {"axis": np.round(rng.uniform(-180, 180, T), 3).tolist()}))
    for ox, oy in ((100.0, 0.0), (0.0, 100.0), (-37.5, 250.0)):
        c.append(("geometry", f"offset_{ox}_{oy}", {"offset_x": [ox] * T, "offset_y": [oy] * T}))
    c.append(("geometry", "offset_per_tilt_axis", {"axis": np.round(rng.uniform(-100, 100, T), 3).tolist(),
                                                   "offset_x": r(T, s=80), "offset_y": r(T, s=80)}))
    for lx in (-10.0, 5.0, 20.0):
        c.append(("geometry", f"level_x_{lx}", {"level_x": lx}))
    for ly in (-10.0, 5.0, 20.0):
        c.append(("geometry", f"level_y_{ly}", {"level_y": ly}))
    c.append(("geometry", "level_xy_axis", {"level_x": 10.0, "level_y": 15.0, "axis": [30.0] * T}))
    c.append(("geometry", "level_xy_axis_offsets", {"level_x": -7.0, "level_y": 12.0,
                                                    "axis": np.round(rng.uniform(-95, -80, T), 3).tolist(),
                                                    "offset_x": r(T, s=50), "offset_y": r(T, s=50)}))
    c.append(("geometry", "angles_custom", {"angles": np.round(rng.uniform(-70, 70, T), 3).tolist()}))
    # movement grids (D, H, W)
    for (d, h, w), node in (((5, 3, 4), (2, 1, 1)), ((5, 3, 4), (0, 0, 0)), ((5, 3, 4), (4, 2, 3)),
                            ((1, 4, 6), (0, 1, 2))):
        g = np.zeros((d, h, w))
        g[node] = 100.0
        c.append(("movement", f"single_node_{d}x{h}x{w}_at_{node}", {"movement_x": g.tolist()}))
    c.append(("movement", "ramp_x", {"movement_x": [[[0.0, 100.0]]]}))
    c.append(("movement", "ramp_y", {"movement_y": [[[0.0], [100.0]]]}))
    c.append(("movement", "ramp_depth", {"movement_x": [[[0.0]], [[100.0]]]}))
    c.append(("movement", "depth_eq_tilts", {"movement_x": (k[:, None, None] * 2.0).tolist()}))
    for dims in ((1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 3, 5), (T, 2, 3), (7, 5, 6)):
        c.append(("movement", f"random_{'x'.join(map(str, dims))}",
                  {"movement_x": r(*dims, s=40), "movement_y": r(*dims, s=40)}))
    dose_nl = np.round(10 + np.sort(rng.uniform(0, 1, T)) ** 1.5 * 200, 3)
    rng.shuffle(dose_nl)
    c.append(("movement", "depth_with_custom_dose", {"movement_x": r(3, 2, 2, s=40), "dose": dose_nl.tolist()}))
    use = [True] * T
    for j in (0, 3, T - 1):
        use[j] = False
    c.append(("movement", "depth_with_unused_tilts", {"movement_x": r(3, 2, 2, s=40), "use": use}))
    # volume warp grids (Dt, D, H, W)
    for dims, node in (((3, 3, 3, 3), (1, 1, 1, 1)), ((3, 3, 3, 3), (0, 2, 0, 2)), ((2, 2, 3, 4), (1, 0, 2, 3))):
        g = np.zeros(dims)
        g[node] = 100.0
        c.append(("volume", f"single_node_{'x'.join(map(str, dims))}_at_{node}", {"volume_x": g.tolist()}))
    for ax, name in ((3, "x"), (2, "y"), (1, "z"), (0, "time")):
        shape = [1, 1, 1, 1]
        shape[ax] = 2
        c.append(("volume", f"ramp_{name}", {"volume_z" if name == "z" else "volume_x":
                                             np.array([0.0, 100.0]).reshape(shape).tolist()}))
    for dims in ((1, 1, 1, 1), (2, 2, 2, 2), (3, 3, 3, 3), (4, 3, 2, 5), (6, 4, 3, 3)):
        c.append(("volume", f"random_{'x'.join(map(str, dims))}",
                  {"volume_x": r(*dims, s=40), "volume_y": r(*dims, s=40), "volume_z": r(*dims, s=40)}))
    c.append(("volume", "time_with_custom_dose", {"volume_x": r(4, 2, 2, 2, s=40), "dose": dose_nl.tolist()}))
    c.append(("volume", "time_with_unused_tilts", {"volume_x": r(4, 2, 2, 2, s=40), "use": use}))
    # GridAngle grids (orientation only)
    for key in ("angle_x", "angle_y", "angle_z"):
        c.append(("angle", f"{key}_const", {key: [[[10.0]]]}))
    c.append(("angle", "all_const", {"angle_x": [[[6.0]]], "angle_y": [[[-9.0]]], "angle_z": [[[13.0]]],
                                     "axis": [-85.0] * T, "level_x": 4.0, "level_y": -6.0}))
    c.append(("angle", "random_3x3x4", {"angle_x": r(4, 3, 3, s=5), "angle_y": r(4, 3, 3, s=5),
                                        "angle_z": r(4, 3, 3, s=5)}))
    # everything at once
    for j in range(3):
        c.append(("combined", f"all_{j}", {
            "axis": np.round(rng.uniform(-95, -80, T), 3).tolist(), "offset_x": r(T, s=60), "offset_y": r(T, s=60),
            "level_x": float(np.round(rng.uniform(-12, 12), 3)), "level_y": float(np.round(rng.uniform(-12, 12), 3)),
            "movement_x": r(T, 3, 4, s=30), "movement_y": r(T, 3, 4, s=30),
            "volume_x": r(3, 2, 3, 3, s=30), "volume_y": r(3, 2, 3, 3, s=30), "volume_z": r(3, 2, 3, 3, s=30),
            "angle_x": r(2, 2, 2, s=4), "angle_y": r(2, 2, 2, s=4), "angle_z": r(2, 2, 2, s=4)}))
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--series", nargs="+", required=True)
    ap.add_argument("--dims", nargs="+", required=True,
                    help="per series: image W,H and volume X,Y,Z in Angstrom, e.g. 2048,2048,2048,2048,800")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    rec = {"tool": "WarpTools ts_eval_model", "records": []}
    t0 = time.time()
    for name, dims in zip(args.series, args.dims):
        d = [float(v) for v in dims.split(",")]
        s = Series(Path(args.work) / name, name)
        base = {"angles": s.base.tilts("Angles"), "dose": s.base.tilts("Dose")}
        pts = points_for(d[2:], rng)
        for group, cname, edits in cases(s.ntilts, rng):
            out = s.run(cname, apply(s.edit(), edits), pts)
            rec["records"].append({"series": name, "image_dims_a": d[:2], "volume_dims_a": d[2:], "group": group,
                                   "case": cname, "base": base, "edits": edits, "points_a": pts.tolist(),
                                   "measured": np.where(np.isnan(out), None, np.round(out, 4)).tolist()})
            print(f"{name} {group} {cname} done ({time.time() - t0:.0f} s)", flush=True)
    Path(args.out).write_text(json.dumps(rec))


if __name__ == "__main__":
    main()
