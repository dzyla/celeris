# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p13_xml_dimension_attributes): do the XML attributes ImageDimensionsAngstrom /
VolumeDimensionsAngstrom change the grid normalisations of ts_eval_model? (ts_import_alignments writes them non-zero,
e.g. "2048, 1536" / "3000, 2400, 1"; every other XML seen had zeros.) Quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p13_xml_dimension_attributes.py [OUT.json]   (WarpTools on PATH; g1 imported by prepare.sh).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forward_model as fm  # noqa: E402
from evalmodel import Series  # noqa: E402

WORK = os.environ["WARPBB_WORK"]
s = Series(f"{WORK}/g1", "g1")
T = s.ntilts
base = {"angles": s.base.tilts("Angles"), "dose": s.base.tilts("Dose")}
IMG, VOL = (2048.0, 1536.0), (3000.0, 2400.0, 600.0)          # image and tomo_dimensions of the settings, Angstrom
rng = np.random.default_rng(13)
P = np.c_[rng.uniform(-1300, 1300, 12), rng.uniform(-1000, 1000, 12), rng.uniform(-280, 280, 12)]
grids = {"movement_x": np.array([[[0.0, 100.0]]]), "movement_y": np.array([[[0.0], [100.0]]]),
         "volume_x": np.array([0.0, 100.0]).reshape(1, 1, 1, 2), "volume_z": np.array([0.0, 100.0]).reshape(1, 2, 1, 1),
         "angle_z": np.array([[[0.0], [100.0]]])}
tags = {"movement_x": "GridMovementX", "movement_y": "GridMovementY", "volume_x": "GridVolumeWarpX",
        "volume_z": "GridVolumeWarpZ", "angle_z": "GridAngleZ"}
variants = {"zeros": ("0, 0", "0, 0, 0"), "as_ts_import_alignments_writes": ("2048, 1536", "3000, 2400, 1"),
            "other_values": ("1000, 800", "1000, 1000, 100")}
pred, R = fm.project(P, dict(base, **grids), IMG, VOL, orientations=True)
out = {}
for tag, (img, vol) in variants.items():
    x = s.edit()
    for k, v in grids.items():
        x.set_grid(tags[k], v)
    x.set_attr("ImageDimensionsAngstrom", img)
    x.set_attr("VolumeDimensionsAngstrom", vol)
    m = s.run(f"dims_{tag}", x, P)
    E = np.array([[fm.euler_matrix(*m[i, k, 2:5]) for k in range(T)] for i in range(len(P))])
    out[tag] = {"ImageDimensionsAngstrom": img, "VolumeDimensionsAngstrom": vol,
                "max_abs_position_residual_vs_settings_sizes_A": float(np.nanmax(np.abs(m[..., :2] - pred))),
                "max_abs_rotation_residual": float(np.nanmax(np.abs(E - R)))}
    print(tag, out[tag])
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
