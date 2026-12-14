# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Filament segments imported from a RELION 5 particles.star (TomoPick mode "star" with rlnHelicalTubeID: picks from
another program - Amira / Dynamo traces, RELION's helical picking) are trusted filaments for a filament_net network:
one polyline per tube, accepted as positives (and as their TomoExtract's), the width given in the job; a star without
tube ids is refused by name. CPU-capable (CELERIS_DEVICE=cpu)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from filament_sim import dense, match, simulate_images  # noqa: E402

from celeris import tomo_filnet as tfn  # noqa: E402
from celeris import tomo_pick as tk  # noqa: E402
from celeris import tomonet as tn  # noqa: E402
from celeris.star import write_star  # noqa: E402


def _segments_star(path, name, paths, centre, apix, step_px, tube_ids=True):
    rows = []
    for f, p in enumerate(paths):
        q = dense(p)
        q = q[:: max(1, int(round(step_px / 0.25)))]             # (dense: every 0.25 voxel)
        X = (q - centre) * apix
        for x in X:
            r = dict(rlnTomoName=name, rlnCenteredCoordinateXAngst=x[0], rlnCenteredCoordinateYAngst=x[1],
                     rlnCenteredCoordinateZAngst=x[2], rlnTomoSubtomogramRot=0.0, rlnTomoSubtomogramTilt=0.0,
                     rlnTomoSubtomogramPsi=0.0, rlnAngleRot=0.0, rlnAngleTilt=90.0, rlnAnglePsi=0.0,
                     rlnRandomSubset=1 + f % 2)
            if tube_ids:
                r["rlnHelicalTubeID"] = f + 1
            rows.append(r)
    write_star(path, {"particles": pd.DataFrame(rows)})
    return path


def test_star_filaments_train_filament_net(tmp_path, monkeypatch):
    from celeris import tomojobs
    from celeris.project import Project
    from test_tomo_pick_extract import write_relion_series
    from filament_sim import TILTS
    monkeypatch.setattr(tfn, "CROP", 24)
    monkeypatch.setattr(tfn, "BATCH", 3)
    monkeypatch.setattr(tn, "WIDTHS", (6, 12, 24))
    monkeypatch.setattr(tn, "WINDOW", 48)
    apix, width, shape = 10.0, 80.0, (32, 96, 96)
    ims, A, shifts, paths, _ = simulate_images(shape, apix, width, noise=3.0, seed=2)
    star = write_relion_series(str(tmp_path / "rel"), "TS_f", ims, TILTS, shifts, 25000.0, apix,
                               (shape[2], shape[1], shape[0]))
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id),
                          dict(apix=apix, thickness_a=shape[0] * apix, halves=False,
                               size_a=(shape[2] * apix, shape[1] * apix)))
    reg["TomoReconstruct"].run(P, j2)
    centre = np.array([shape[2], shape[1], shape[0]]) // 2
    # segments of every true filament but the last, from "another program", with tube ids
    seg = _segments_star(str(tmp_path / "segments.star"), "TS_f", paths[:-1], centre, apix, step_px=3.0)
    js = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="star", star=seg))
    assert tfn.is_filament_job(P, js.id)                          # (before it has run: from the star's columns)
    reg["TomoPick"].run(P, js)
    assert P.summary_of(js.id)["filaments"] == len(paths) - 1
    assert tfn.is_filament_job(P, js.id)
    lines = tfn.job_lines(P, js.id, 3 * width)["TS_f"]
    assert len(lines) == len(paths) - 1
    from scipy.spatial import cKDTree
    for ln in lines:                                              # each line on one true filament
        d = [np.median(cKDTree(dense(p)).query(ln["pts"] / apix + centre)[0]) for p in paths]
        assert min(d) < 1.0, d
    ext = P.new_job("TomoExtract", dict(picks=js.id))
    assert tfn.is_filament_job(P, ext.id)
    # the width is not in a star: the job says so; given, it trains, and finds the filament left out of its labels
    with pytest.raises(ValueError, match="filament_width_a"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="filament_net", positives=str(js.id)))
    jn = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                          dict(mode="filament_net", positives=str(js.id), filament_width_a=width, steps=200,
                               threshold_rule="heldout"))
    sn = reg["TomoPick"].run(P, jn)
    assert sn["mode"] == "filament_net" and sn["training"]["left_out_jobs"] == []
    pk = tk.load_picks(P, jn)[0]
    X = np.c_[pk["x_a"], pk["y_a"], pk["z_a"]] / apix + centre
    recall, precision, per = match(X, np.asarray(pk["sphere"]), paths, 3.0)
    assert recall > 0.5 and precision > 0.7, (recall, precision, per)
    # a star without tube ids: points, not filaments - refused by name
    pts = _segments_star(str(tmp_path / "points.star"), "TS_f", paths[:1], centre, apix, step_px=3.0, tube_ids=False)
    jp = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="star", star=pts))
    assert not tfn.is_filament_job(P, jp.id)
    reg["TomoPick"].run(P, jp)
    why = tfn.filament_refusal(P, jp.id)
    assert why and "rlnHelicalTubeID" in why, why
    with pytest.raises(ValueError, match="rlnHelicalTubeID"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                         dict(mode="filament_net", positives=str(jp.id), filament_width_a=width))
