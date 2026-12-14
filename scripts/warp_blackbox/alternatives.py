# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""How well plausible alternative rules fit the same measurements: each variant changes one rule of the reference model
(forward_model.py) and is scored on the cases it concerns. Points: run_experiments.points_for (the
last 4 of each case lie outside the tomogram). A large residual for a variant is the evidence that the
measured rule, not the variant, is what WarpTools does.

Usage: python alternatives.py --raw raw.json [--out alternatives.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import forward_model as fm  # noqa: E402


def project(points, xml, image_dims_a, volume_dims_a, v):
    """forward_model.project positions with switches v (dict of the variant's changes)."""
    P = np.asarray(points, float)
    ang = np.asarray(xml["angles"], float)
    T = len(ang)
    g = lambda k: np.asarray(xml.get(k, np.zeros(T)), float)  # noqa: E731
    axis, ox, oy = g("axis"), g("offset_x"), g("offset_y")
    dose = np.asarray(xml["dose"], float)
    W, H = image_dims_a
    VX, VY, VZ = volume_dims_a
    tk = np.arange(T) / max(T - 1, 1)
    td = fm.time_of_dose(dose)
    mt = td if v.get("movement_time") == "dose" else tk
    vt = tk if v.get("volume_time") == "index" else (dose / dose.max() if v.get("volume_time") == "dose/max" else td)
    lin = v.get("volume_interp") != "cubic"
    out = np.zeros((len(P), T, 2))
    u3, v3, w3 = P[:, 0] / VX + 0.5, P[:, 1] / VY + 0.5, P[:, 2] / VZ + 0.5
    for i in range(T):
        Q = P.copy()
        for c, key in enumerate(("volume_x", "volume_y", "volume_z")):
            if key in xml:
                gv = np.asarray(xml[key], float)
                if not lin:
                    val = np.zeros(len(P))
                    dt, d, h, wd = gv.shape
                    Wt = fm.natural_cardinal(dt, np.full(len(P), vt[i]))
                    for tt in range(dt):
                        val += Wt[:, tt] * fm.cubic_grid(gv[tt], u3, v3, w3)
                elif v.get("volume_clamp") == "both":
                    val = fm.linear_grid4(gv, np.clip(u3, 0, 1), np.clip(v3, 0, 1), np.clip(w3, 0, 1),
                                          np.full(len(P), vt[i]))
                else:
                    val = fm.linear_grid4(gv, u3, v3, w3, np.full(len(P), vt[i]))
                Q[:, c] += val
        lx, ly = xml.get("level_x", 0.0), xml.get("level_y", 0.0)
        if v.get("level_order") == "x_after_y":
            M = fm.rot_z(axis[i]) @ fm.rot_y(ang[i]) @ fm.rot_x(lx) @ fm.rot_y(ly)
        elif v.get("level_order") == "after_tilt":
            M = fm.rot_z(axis[i]) @ fm.rot_x(lx) @ fm.rot_y(ly) @ fm.rot_y(ang[i])
        else:
            M = fm.tilt_matrix(ang[i], axis[i], lx, ly)
        q = (Q @ M.T)[:, :2]
        if v.get("offset_frame") == "before_axis":
            c, s = np.cos(np.radians(axis[i])), np.sin(np.radians(axis[i]))
            q += np.array([c * ox[i] - s * oy[i], s * ox[i] + c * oy[i]])
        else:
            q += np.array([ox[i], oy[i]])
        if v.get("movement_norm") == "volume":
            uu, vv = q[:, 0] / VX + 0.5, q[:, 1] / VY + 0.5
        else:
            uu, vv = q[:, 0] / W + 0.5, q[:, 1] / H + 0.5
        sign = 1.0 if v.get("movement_sign") == "add" else -1.0
        for c, key in enumerate(("movement_x", "movement_y")):
            if key in xml:
                gm = np.asarray(xml[key], float)
                if v.get("movement_interp") == "linear":
                    d, h, wd = gm.shape
                    val = np.einsum("zyx,px,py,pz->p", gm, fm.linear_weights(wd, uu), fm.linear_weights(h, vv),
                                    fm.linear_weights(d, np.full(len(P), mt[i])))
                elif v.get("movement_interp") == "clamped":
                    val = fm.cubic_grid(gm, np.clip(uu, 0, 1), np.clip(vv, 0, 1), np.full(len(P), mt[i]))
                else:
                    val = fm.cubic_grid(gm, uu, vv, np.full(len(P), mt[i]))
                q[:, c] += sign * val
        out[:, i] = q
    return out


VARIANTS = [
    ("reference model", {}, None),
    ("movement grid: third axis = dose time instead of tilt index", {"movement_time": "dose"}, "movement"),
    ("movement grid: linear interpolation instead of natural cubic", {"movement_interp": "linear"}, "movement"),
    ("movement grid: clamped at [0, 1] instead of extrapolated", {"movement_interp": "clamped"}, "movement"),
    ("movement grid: normalised by tomogram size instead of image size", {"movement_norm": "volume"}, "movement"),
    ("movement grid: added instead of subtracted", {"movement_sign": "add"}, "movement"),
    ("volume warp: natural cubic instead of linear", {"volume_interp": "cubic"}, "volume"),
    ("volume warp: time = tilt index instead of dose", {"volume_time": "index"}, "volume"),
    ("volume warp: time = dose / max instead of (dose - min) / (max - min)", {"volume_time": "dose/max"}, "volume"),
    ("volume warp: clamped on both sides", {"volume_clamp": "both"}, "volume"),
    ("level angles: Rx applied after Ry", {"level_order": "x_after_y"}, "geometry"),
    ("level angles: applied after the tilt", {"level_order": "after_tilt"}, "geometry"),
    ("axis offsets: in the frame before the axis rotation", {"offset_frame": "before_axis"}, "geometry"),
]


def measured(rec):
    return np.array([[[np.nan if v is None else v for v in t] for t in p] for p in rec["measured"]], float)[..., :2]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    raw = json.loads(Path(a.raw).read_text())
    rows = []
    for name, v, group in VARIANTS:
        worst, worst_in, cases = 0.0, 0.0, 0
        for rec in raw["records"]:
            if group is not None and rec["group"] not in (group, "combined"):
                continue
            xml = dict(rec["base"])
            xml.update(rec["edits"])
            if group == "geometry" and not any(k in rec["edits"] for k in ("level_x", "level_y", "offset_x")):
                continue
            pred = project(rec["points_a"], xml, rec["image_dims_a"], rec["volume_dims_a"], v)
            r = np.abs(measured(rec) - pred)
            worst = max(worst, float(np.nanmax(r)))
            worst_in = max(worst_in, float(np.nanmax(r[:-4])))          # points inside the tomogram
            cases += 1
        rows.append({"variant": name, "cases": cases, "max_abs_residual_A": round(worst, 4),
                     "max_abs_residual_inside_A": round(worst_in, 4)})
        print(f"{name:72s} cases {cases:3d}  max |residual| {worst:10.4f} A, points inside {worst_in:9.4f} A")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
