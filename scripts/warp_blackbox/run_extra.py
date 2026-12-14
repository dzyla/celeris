# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Second round of ts_eval_model cases (spec gaps raised after the first round), in the raw format of run_experiments.py:
  volume warp time with the minimum-dose tilt disabled (is it in the min / max of the dose normalisation?);
  GridAngle values large enough that the printed Euler tilt exceeds 90 deg (which Euler triple is printed);
  grids written with their Node children in a shuffled order (are nodes read by their X / Y / Z / W indices?).

Usage:
  python run_extra.py --work WORK --series g0 g1 --dims W,H,X,Y,Z W,H,X,Y,Z --out raw_extra.json
Shuffled-order cases carry "node_order": "shuffled" in their record; their edits hold the values by index, so the
reference model is applied unchanged.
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
from run_experiments import GRID_TAGS, apply, points_for  # noqa: E402


def shuffle_nodes(xml, rng, tags):
    for tag in tags:
        el = xml.root.find(GRID_TAGS[tag])
        nodes = list(el)
        for n in nodes:
            el.remove(n)
        for i in rng.permutation(len(nodes)):
            el.append(nodes[i])
    return xml


def cases(T, dose, rng):
    r = lambda *shape, s=1.0: np.round(rng.normal(0, s, shape), 4).tolist()      # noqa: E731
    dose = np.asarray(dose, float)
    kmin, kmax = int(np.argmin(dose)), int(np.argmax(dose))
    c = []
    ramp_t = np.array([0.0, 100.0]).reshape(2, 1, 1, 1).tolist()
    for tag, off in (("min", [kmin]), ("min_and_max", [kmin, kmax]), ("second_lowest", [int(np.argsort(dose)[1])])):
        use = [True] * T
        for j in off:
            use[j] = False
        c.append(("volume", f"time_ramp_unused_{tag}_dose", {"volume_x": ramp_t, "use": use}, None))
    use = [True] * T
    use[kmin] = False
    c.append(("volume", "time_random_unused_min_dose", {"volume_x": r(4, 2, 2, 2, s=40), "use": use}, None))
    # large GridAngle values (printed Euler tilt > 90 deg)
    c.append(("angle", "large_const_x120", {"angle_x": [[[120.0]]]}, None))
    c.append(("angle", "large_const_y150", {"angle_y": [[[150.0]]]}, None))
    c.append(("angle", "large_const_xyz", {"angle_x": [[[100.0]]], "angle_y": [[[-140.0]]], "angle_z": [[[170.0]]],
                                           "axis": [-85.0] * T}, None))
    c.append(("angle", "large_random_2x2x3", {"angle_x": r(3, 2, 2, s=90), "angle_y": r(3, 2, 2, s=90),
                                              "angle_z": r(3, 2, 2, s=90)}, None))
    # shuffled node order
    c.append(("movement", "random_5x3x4_shuffled_nodes", {"movement_x": r(5, 3, 4, s=40),
                                                         "movement_y": r(5, 3, 4, s=40)}, ("movement_x", "movement_y")))
    c.append(("volume", "random_3x2x3x4_shuffled_nodes", {"volume_x": r(3, 2, 3, 4, s=40), "volume_y": r(3, 2, 3, 4, s=40),
                                                         "volume_z": r(3, 2, 3, 4, s=40)},
              ("volume_x", "volume_y", "volume_z")))
    c.append(("angle", "random_3x3x4_shuffled_nodes", {"angle_x": r(4, 3, 3, s=8), "angle_y": r(4, 3, 3, s=8),
                                                      "angle_z": r(4, 3, 3, s=8)}, ("angle_x", "angle_y", "angle_z")))
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--series", nargs="+", required=True)
    ap.add_argument("--dims", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=20261212)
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
        for group, cname, edits, shuffled in cases(s.ntilts, base["dose"], rng):
            x = apply(s.edit(), edits)
            if shuffled:
                shuffle_nodes(x, rng, shuffled)
            out = s.run(cname, x, pts)
            rr = {"series": name, "image_dims_a": d[:2], "volume_dims_a": d[2:], "group": group, "case": cname,
                  "base": base, "edits": edits, "points_a": pts.tolist(),
                  "measured": np.where(np.isnan(out), None, np.round(out, 4)).tolist()}
            if shuffled:
                rr["node_order"] = "shuffled"
            rec["records"].append(rr)
            print(f"{name} {group} {cname} done ({time.time() - t0:.0f} s)", flush=True)
    Path(args.out).write_text(json.dumps(rec))


if __name__ == "__main__":
    main()
