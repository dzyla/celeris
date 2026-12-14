# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The 2D separation study's scripts: a prepared stack from a
RELION 3.0 star without an optics block, and the timing driver's idle rule (scripts/class2d_rows_timing.py)."""
import os
import sys
from types import SimpleNamespace

import mrcfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))


def test_prep_star_without_optics_block(tmp_path):
    """A star with the optics in the particle rows (RELION 3.0) gets an optics group of its own (voltage, Cs and
    amplitude contrast from the source's Optics, the binned pixel size and box) and its old per-particle optics
    columns dropped; the prepared star reads back with that pixel size and box."""
    import class2d_separation as cs
    from celeris.sources import open_source
    from celeris.star import read_star, write_star
    d = tmp_path / "in"
    os.makedirs(d / "Extract")
    rng = np.random.default_rng(0)
    with mrcfile.new(str(d / "Extract" / "s.mrcs")) as f:
        f.set_data(rng.normal(size=(12, 64, 64)).astype(np.float32))
        f.voxel_size = 1.25
    rows = [dict(rlnImageName=f"{i + 1:06d}@Extract/s.mrcs", rlnMicrographName="mic0.mrc", rlnCoordinateX=100.0 + i,
                 rlnCoordinateY=100.0, rlnDefocusU=15000.0, rlnDefocusV=14500.0, rlnDefocusAngle=30.0,
                 rlnVoltage=200.0, rlnSphericalAberration=2.7, rlnAmplitudeContrast=0.07, rlnMagnification=40000.0,
                 rlnDetectorPixelSize=5.0) for i in range(12)]
    write_star(str(d / "particles.star"), dict(particles=pd.DataFrame(rows)))
    out = str(tmp_path / "case")
    cs.prep_star(SimpleNamespace(dir=out, star=str(d / "particles.star"), project_dir=str(d), ref_star="",
                                 diameter=40.0, sym="C1", apix=2.5, case="t1"))
    b = read_star(os.path.join(out, "particles.star"))
    o = b["optics"]
    assert float(o["rlnVoltage"].iloc[0]) == 200.0 and abs(float(o["rlnAmplitudeContrast"].iloc[0]) - 0.07) < 1e-6
    assert int(o["rlnImageSize"].iloc[0]) == 32 and abs(float(o["rlnImagePixelSize"].iloc[0]) - 2.5) < 1e-4
    assert not {"rlnMagnification", "rlnDetectorPixelSize", "rlnVoltage"} & set(b["particles"].columns)
    src = open_source(os.path.join(out, "particles.star"))
    assert src.N == 12 and src.box == 32 and abs(src.apix - 2.5) < 1e-4 and abs(src.optics.voltage_kv - 200.0) < 1e-6
    t = np.load(os.path.join(out, "truth.npz"), allow_pickle=True)
    assert (t["label"] == 1).all() and str(t["key_orig"][0]) == "s.mrcs:0"


def test_timing_gate_rule():
    """The idle rule: a failed query, load >= 8 or another compute process on any GPU breaks it; the repeat's own
    process (or a child of it) on its GPU does not."""
    import class2d_rows_timing as rt
    ok = dict(t=0.0, ok=True, load1=1.0, gpus=[], apps=[])
    assert rt.breaks([ok] * 30) == []
    assert rt.breaks([ok, dict(ok, ok=False, load1=None)])
    assert any("load" in w for w in rt.breaks([ok, dict(ok, load1=8.0)]))
    other = dict(ok, apps=[dict(uuid="GPU-b", pid="77", up=["77", "1"])])
    assert any("other compute" in w for w in rt.breaks([ok, other]))
    mine = dict(ok, apps=[dict(uuid="GPU-a", pid="901", up=["901", "900"])])          # a child of the repeat (900)
    assert rt.breaks([mine], own={"900"}, uuid="GPU-a") == []
    assert rt.breaks([mine], own={"900"}, uuid="GPU-b")                                 # on another GPU: foreign
    assert rt.ancestry(str(os.getpid()))[0] == str(os.getpid())
