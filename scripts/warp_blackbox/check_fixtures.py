# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Test a forward model against the measured fixture file.

Usage: python check_fixtures.py records/data/warp-blackbox-fixtures.json [--model module:function]
The model is called as f(points_a, xml, image_dims_a, volume_dims_a, orientations=True) and returns positions
(P x T x 2, Angstrom from the image centre) and particle rotation matrices (P x T x 3 x 3); the default is this
folder's forward_model.project. Exit code 1 if any case exceeds its tolerance.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("fixtures")
    ap.add_argument("--model", default="forward_model:project")
    a = ap.parse_args(argv)
    mod, fn = a.model.split(":")
    project = getattr(importlib.import_module(mod), fn)
    from forward_model import euler_matrix
    data = json.loads(Path(a.fixtures).read_text())
    bad = 0
    for c in data["cases"]:
        pos, rots = project(np.asarray(c["points_a"]), c["xml"], c["image_dims_a"], c["volume_dims_a"],
                            orientations=True)
        worst, worst_rot = 0.0, 0.0
        for p, per_tilt in enumerate(c["expected_xy_a"]):
            for i, xy in enumerate(per_tilt):
                if xy is not None:
                    worst = max(worst, float(np.abs(pos[p, i] - xy).max()))
        for p, per_tilt in enumerate(c.get("expected_euler_deg", [])):
            for i, e in enumerate(per_tilt):
                if e is not None:
                    worst_rot = max(worst_rot, float(np.abs(rots[p, i] - euler_matrix(*e)).max()))
        ok = worst <= c["tolerance_a"] and worst_rot <= c.get("rotation_tolerance", 1.0)
        bad += not ok
        if not ok:
            print(f"FAIL {c['id']}: position {worst:.4f} A, rotation {worst_rot:.2e}")
    print(f"{len(data['cases']) - bad} / {len(data['cases'])} cases within tolerance")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
