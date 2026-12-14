# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Detector MTF lookup (mtf.py) without bundled curves: the detector from the movies' frame size, RELION's file found in
a data folder ($RELION_MTF_DIR here), the physical pixel for super-resolution / EER upsampling, the ideal counting
curve, and Sharpen's "auto" on a stand-in project (CPU, < 1 s).

    pytest -q tests/test_wpc_mtf.py
"""
import types

import numpy as np
import pandas as pd

from celeris import mtf, sharpen


def _star(path, f, v):
    path.write_text("data_\nloop_\n_rlnResolutionInversePixel\n_rlnMtfValue\n" + "".join(f"{a} {b}\n" for a, b in zip(f, v)), encoding="utf-8")


def test_detector_from_frame_size():
    assert mtf.detector_of((3838, 3710)) == ("k2", 1)
    assert mtf.detector_of((7676, 7420)) == ("k2", 2)              # super-resolution
    assert mtf.detector_of((5760, 4092)) == ("k3", 1) and mtf.detector_of((11520, 8184)) == ("k3", 2)
    assert mtf.detector_of((4096, 4096)) == ("falcon4", 1)
    assert mtf.detector_of((1000, 1000)) == ("", 1) and mtf.detector_of(None) == ("", 1)


def test_ideal_counting_curve():
    c = mtf.ideal_counting(np.array([0.0, 0.25, 0.5]))
    assert abs(c[0] - 1) < 1e-9 and abs(c[2] - 2 / np.pi) < 1e-9 and c[1] > c[2]
    m = sharpen.mtf_curve("ideal", 1.0, np.array([0.0, 0.5, 0.8]))     # beyond Nyquist: the Nyquist value
    assert abs(m[1] - 2 / np.pi) < 1e-9 and abs(m[2] - m[1]) < 1e-9


def test_relion_file_lookup_and_auto(tmp_path, monkeypatch):
    d = tmp_path / "relion_data"
    d.mkdir()
    _star(d / "mtf_k2_300kV.star", np.linspace(0, 0.5, 11), np.linspace(1, 0.4, 11))
    monkeypatch.setenv("RELION_MTF_DIR", str(d))
    assert mtf.find_relion_mtf("k2", 300) == str(d / "mtf_k2_300kV.star")
    assert mtf.find_relion_mtf("k2", 200) == "" and mtf.find_relion_mtf("k3", 300) == ""   # none for K3, none made up

    # a stand-in project: Refine3D <- ... <- MotionCtf (super-resolution K2 movie, 0.5 A, 300 kV) <- Import
    import tifffile
    mov = tmp_path / "m.tif"
    tifffile.imwrite(str(mov), np.zeros((2, 7420, 7676), np.uint8))
    mc = types.SimpleNamespace(name="002_motionctf", type="MotionCtf", params=dict(apix=0.5, kv=300.0, bin=2))
    imp = types.SimpleNamespace(name="001_import", type="Import", params={})
    proj = types.SimpleNamespace(ancestor=lambda j, t: {"MotionCtf": mc, "Import": imp}[t],
                                 movies=lambda j=None: pd.DataFrame(dict(path=[str(mov)])), abs=lambda p: p)
    path, apix, note = mtf.auto_mtf(proj, object())
    assert path == str(d / "mtf_k2_300kV.star") and abs(apix - 1.0) < 1e-9, note     # physical pixel: 2 x 0.5 A
    mc.params["kv"] = 200.0
    path, apix, note = mtf.auto_mtf(proj, object())
    assert path == "" and "no MTF curve" in note                     # no K2 200 kV curve: no correction, said so
    _star(tmp_path / "mtf_k2_200kV.star", [0, 0.5], [1, 0.3])        # a dataset's own curve next to its movies
    assert mtf.auto_mtf(proj, object())[0] == str(tmp_path / "mtf_k2_200kV.star")
    proj.ancestor = lambda j, t: None
    assert mtf.auto_mtf(proj, object())[0] == ""                     # imported particles: no movies to tell
