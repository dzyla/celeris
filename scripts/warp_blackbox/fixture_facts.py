# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Facts read from the fixture file alone (no WarpTools needed); quoted in records/benchmarks/warp-blackbox-spec.md.

Usage: python fixture_facts.py FIXTURES.json
  1. GridAngle evaluated at the 3D point P (the spec's rule) or at the volume-warped point P + w ("combined" cases,
     which hold both grids): largest rotation-matrix element residual of each.
  2. Which Euler triple ts_eval_model prints: ranges of rot / tilt / psi, and the values at tilt 0 and 180.
  3. Volume-warp time with disabled tilts: dose min / max over all tilts (the spec's rule) or over used tilts only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import forward_model as fm  # noqa: E402


def euler_rows(c):
    return np.array([[[np.nan] * 3 if t is None else t for t in p] for p in c["expected_euler_deg"]], float)


def matrices(e):
    E = np.full(e.shape[:2] + (3, 3), np.nan)
    for i in range(e.shape[0]):
        for k in range(e.shape[1]):
            if not np.isnan(e[i, k, 0]):
                E[i, k] = fm.euler_matrix(*e[i, k])
    return E


def gridangle_at_warped(c):
    xml, P = c["xml"], np.asarray(c["points_a"], float)
    T = len(xml["angles"])
    VX, VY, VZ = c["volume_dims_a"]
    tk = np.arange(T) / max(T - 1, 1)
    tdose = fm.time_of_dose(np.asarray(xml.get("dose", np.arange(T)), float))
    R = np.zeros((len(P), T, 3, 3))
    axis = xml.get("axis", [0.0] * T)
    for i in range(T):
        Q = P.copy()
        for ci, key in enumerate(("volume_x", "volume_y", "volume_z")):
            if xml.get(key) is not None:
                Q[:, ci] += fm.linear_grid4(np.asarray(xml[key], float), P[:, 0] / VX + .5, P[:, 1] / VY + .5,
                                            P[:, 2] / VZ + .5, np.full(len(P), tdose[i]))
        M = fm.tilt_matrix(xml["angles"][i], axis[i], xml.get("level_x", 0.0), xml.get("level_y", 0.0))
        g = [np.zeros(len(P)) if xml.get(k) is None else
             fm.cubic_grid(np.asarray(xml[k], float), (Q[:, 0] + VX / 2) / VX, (Q[:, 1] + VY / 2) / VX, np.full(len(P), tk[i]))
             for k in ("angle_x", "angle_y", "angle_z")]
        for p in range(len(P)):
            R[p, i] = fm.angle_matrix(g[0][p], g[1][p], g[2][p]) @ M
    return R


def main(argv=None):
    fx = json.loads(Path((argv or sys.argv[1:])[0]).read_text())
    print("1. GridAngle at P vs at P + w (combined cases)")
    for c in fx["cases"]:
        if c["group"] != "combined":
            continue
        E = matrices(euler_rows(c))
        _, R = fm.project(c["points_a"], c["xml"], c["image_dims_a"], c["volume_dims_a"], orientations=True)
        print(f"   {c['id']:24s} at P {np.nanmax(np.abs(E - R)):.1e}   at P + w {np.nanmax(np.abs(E - gridangle_at_warped(c))):.4f}")
    a = np.concatenate([euler_rows(c).reshape(-1, 3) for c in fx["cases"] if "expected_euler_deg" in c])
    a = a[~np.isnan(a[:, 0])]
    print(f"2. printed Euler triples: n {len(a)}; rot [{a[:, 0].min()}, {a[:, 0].max()}], tilt [{a[:, 1].min()}, "
          f"{a[:, 1].max()}], psi [{a[:, 2].min()}, {a[:, 2].max()}]; tilt > 90: {(a[:, 1] > 90).sum()}")
    for t in (0.0, 180.0):
        r = a[np.abs(a[:, 1] - t) < 1e-3]
        print(f"   tilt {t:.0f}: {len(r)} rows, rot values {sorted(set(r[:, 0].tolist()))[:4]}")
    print(f"   rot = +-180 printed as {sorted(set(a[np.abs(np.abs(a[:, 0]) - 180) < 1e-9, 0].tolist()))}, "
          f"psi = +-180 as {sorted(set(a[np.abs(np.abs(a[:, 2]) - 180) < 1e-9, 2].tolist()))}")
    print("3. volume time with disabled tilts: dose min / max over all tilts vs used tilts only")
    for c in fx["cases"]:
        xml = c["xml"]
        if c["group"] != "volume" or "use" not in xml:
            continue
        use, d = np.asarray(xml["use"]), np.asarray(xml["dose"], float)
        exp = np.array([[[np.nan] * 2 if t is None else t for t in p] for p in c["expected_xy_a"]], float)
        pa = fm.project(c["points_a"], xml, c["image_dims_a"], c["volume_dims_a"])
        lo, hi = d[use].min(), d[use].max()
        old = fm.time_of_dose
        fm.time_of_dose = lambda x: (np.asarray(x, float) - lo) / (hi - lo)       # noqa: E731
        pu = fm.project(c["points_a"], xml, c["image_dims_a"], c["volume_dims_a"])
        fm.time_of_dose = old
        dis = [("min" if d[j] == d.min() else "max" if d[j] == d.max() else "mid") for j in np.where(~use)[0]]
        print(f"   {c['id']:48s} disabled {dis}: all tilts {np.nanmax(np.abs(exp - pa)):.4f} A, "
              f"used only {np.nanmax(np.abs(exp - pu)):.4f} A")


if __name__ == "__main__":
    main()
