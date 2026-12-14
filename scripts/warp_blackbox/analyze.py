# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Compare the measured WarpTools mappings (run_experiments.py) with the reference forward model, report the residuals
per case and write the fixture file for implementers.

Usage:
  python analyze.py --raw raw.json --fixtures records/data/warp-blackbox-fixtures.json \
      [--points-per-case 5] [--extra validation.json ...] [--alternatives alt.json] [--import-rules imp.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import forward_model as fm  # noqa: E402
from public_record import public_arguments  # noqa: E402

POS_TOL_A = 0.005          # the tool prints 4 decimals; measured worst residual is reported in the summary
ROT_TOL = 1e-4             # rotation-matrix elements (Euler angles are printed with 4 decimals)


def merged(rec):
    x = dict(rec["base"])
    x.update(rec["edits"])
    return x


def predict(rec):
    xml = merged(rec)
    pts = np.asarray(rec["points_a"], float)
    pos, rots = fm.project(pts, xml, rec["image_dims_a"], rec["volume_dims_a"], orientations=True)
    return xml, pts, pos, rots


def evaluate(rec):
    xml, pts, pos, rots = predict(rec)
    meas = np.array([[[np.nan if v is None else v for v in t] for t in p] for p in rec["measured"]], float)
    use = np.asarray(xml.get("use", [True] * len(xml["angles"])), bool)
    ok = ~np.isnan(meas[..., 0])
    dpos = np.abs(meas[..., :2] - pos)[ok]
    drot = []
    for p in range(len(pts)):
        for i in range(len(xml["angles"])):
            if ok[p, i]:
                drot.append(np.abs(fm.euler_matrix(*meas[p, i, 2:5]) - rots[p, i]).max())
    # depth along the beam (z after the rotation, Angstrom) against the printed defocusU (zero base defocus)
    depth = np.zeros_like(pos[..., 0])
    for i, t in enumerate(xml["angles"]):
        M = fm.tilt_matrix(t, xml.get("axis", [0] * len(xml["angles"]))[i], xml.get("level_x", 0.0),
                           xml.get("level_y", 0.0))
        Q = pts.copy()
        for c, key in enumerate(("volume_x", "volume_y", "volume_z")):
            if key in xml:
                Q[:, c] += fm.linear_grid4(np.asarray(xml[key], float), pts[:, 0] / rec["volume_dims_a"][0] + 0.5,
                                           pts[:, 1] / rec["volume_dims_a"][1] + 0.5,
                                           pts[:, 2] / rec["volume_dims_a"][2] + 0.5,
                                           np.full(len(pts), fm.time_of_dose(xml["dose"])[i]))
        depth[:, i] = (Q @ M.T)[:, 2]
    ddef = np.abs(meas[..., 5] - depth)[ok]
    excluded_match = bool(np.all(ok[:, ~use] == False) and np.all(ok[:, use]))   # noqa: E712
    return {"max_pos_A": float(dpos.max()), "rms_pos_A": float(np.sqrt(np.mean(dpos ** 2))),
            "max_rot": float(max(drot)), "max_depth_vs_defocusU_A": float(ddef.max()),
            "n_values": int(dpos.size), "unused_tilts_absent": excluded_match}, meas, pos, rots, ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", nargs="+", required=True, help="raw files of run_experiments.py / run_extra.py, merged")
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--summary", default=None, help="optional JSON with the per-case residuals")
    ap.add_argument("--points-per-case", type=int, default=5)
    ap.add_argument("--extra", nargs="*", default=[], help="validation record lists to embed (validate_images.py)")
    ap.add_argument("--alternatives", default=None, help="alternatives.py output to embed")
    ap.add_argument("--import-rules", default=None, help="import_rules.py output to embed")
    ap.add_argument("--observation", nargs="*", default=[], metavar="NAME=FILE",
                    help="further JSON results embedded under 'observations' (run_ties.sh, probes)")
    args = ap.parse_args(argv)
    raw = {"records": [r for p in args.raw for r in json.loads(Path(p).read_text())["records"]]}
    rows, fixtures = [], []
    for rec in raw["records"]:
        st, meas, pos, rots, ok = evaluate(rec)
        rows.append({"series": rec["series"], "group": rec["group"], "case": rec["case"], **st})
        P = len(rec["points_a"])
        keep = list(range(min(args.points_per_case - 2, P - 4))) + [P - 2, P - 1]      # inside points + 2 outside
        fx = {"id": f"{rec['series']}:{rec['group']}:{rec['case']}", "group": rec["group"],
              "image_dims_a": rec["image_dims_a"], "volume_dims_a": rec["volume_dims_a"],
              "xml": merged(rec), "points_a": [rec["points_a"][k] for k in keep],
              "expected_xy_a": [[None if not ok[k, i] else [round(float(meas[k, i, 0]), 4), round(float(meas[k, i, 1]), 4)]
                                 for i in range(meas.shape[1])] for k in keep],
              "tolerance_a": POS_TOL_A}
        if rec.get("node_order"):
            fx["node_order_in_file"] = rec["node_order"]
        if rec["group"] in ("angle", "combined"):
            fx["expected_euler_deg"] = [[None if not ok[k, i] else [round(float(v), 4) for v in meas[k, i, 2:5]]
                                         for i in range(meas.shape[1])] for k in keep]
            fx["rotation_tolerance"] = ROT_TOL
        fixtures.append(fx)
    worst = {}
    for r in rows:
        g = worst.setdefault(r["group"], {"cases": 0, "max_pos_A": 0.0, "max_rot": 0.0, "max_depth_A": 0.0})
        g["cases"] += 1
        g["max_pos_A"] = max(g["max_pos_A"], r["max_pos_A"])
        g["max_rot"] = max(g["max_rot"], r["max_rot"])
        g["max_depth_A"] = max(g["max_depth_A"], r["max_depth_vs_defocusU_A"])
    for r in rows:
        print(f"{r['series']:4s} {r['group']:9s} {r['case']:40s} pos max {r['max_pos_A']:.5f} rms {r['rms_pos_A']:.5f} "
              f"rot {r['max_rot']:.2e} depth {r['max_depth_vs_defocusU_A']:.4f} unused-ok {r['unused_tilts_absent']}")
    print(json.dumps(worst, indent=1))
    extra = [r for p in args.extra for r in json.loads(Path(p).read_text())]
    out = {
        "what": "WarpTools tilt-series geometry measured as a black box: 3D point + tilt-series XML parameters -> "
                "2D position per tilt (Angstrom from the image centre) and particle orientation per tilt.",
        "warp_version": "WarpTools 2.0.0 (conda package warp 2.0.0dev41)",
        "arguments": public_arguments(vars(args)),
        "conventions": {
            "points_a": "Angstrom from the tomogram centre (ts_eval_model tomoCenteredCoordinate{X,Y,Z}Angst)",
            "expected_xy_a": "per point, per tilt in XML order: [x, y] Angstrom from the image centre "
                             "(centeredCoordinate{X,Y}Angst); null = tilt not used (UseTilt False)",
            "expected_euler_deg": "rot, tilt, psi (RELION ZYZ convention) of a particle with zero input angles",
            "xml": "per-tilt arrays angles, dose, use, axis, offset_x, offset_y (Angstrom); level_x, level_y (deg); "
                   "grids movement_x, movement_y, angle_x, angle_y, angle_z as [Depth][Height][Width], volume_x, volume_y, "
                   "volume_z as "
                   "[Duration][Depth][Height][Width] (the XML Node X index = Width, Y = Height, Z = Depth, W = "
                   "Duration); absent = zero",
            "image_dims_a": "image width, height in Angstrom (pixels x unbinned pixel size)",
            "volume_dims_a": "tomogram X, Y, Z in Angstrom (settings tomo_dimensions x unbinned pixel size)"},
        "summary_by_group": worst,
        "cases": fixtures,
        "image_validation": extra,
        "alternative_rules": json.loads(Path(args.alternatives).read_text()) if args.alternatives else None,
        "import_rules": json.loads(Path(args.import_rules).read_text())["results"] if args.import_rules else None,
        "observations": {o.split("=", 1)[0]: json.loads(Path(o.split("=", 1)[1]).read_text()) for o in args.observation},
    }
    Path(args.fixtures).write_text(json.dumps(out, separators=(",", ":")) + "\n")
    if args.summary:
        Path(args.summary).write_text(json.dumps(rows, indent=1))
    print(f"{len(fixtures)} cases -> {args.fixtures} ({Path(args.fixtures).stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
