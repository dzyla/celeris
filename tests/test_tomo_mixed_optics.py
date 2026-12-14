# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt series of one particle set at different optics: TomoSet must not build every image's CTF and dose weight with
the first particle's series' voltage / Cs / amplitude contrast - the particles are sorted by half set, so which series
that is would change with the half order. Two simulated series at 300 and 200 kV:

- every image's weight (CTF x dose weight) equals its own series' (it was 91-97 % off in relative L2 for the other
  series), the same with the half sets swapped;
- a reconstruction at the true poses agrees with the particle at least as well as with one series' optics for all;
- the RELION export writes one optics group per voltage;
- series at different pixel sizes are refused by TomoExtract (one particle set, one pixel size).
"""

import numpy as np
import pandas as pd
import pytest
import torch

from celeris import tomo_extract as te
from celeris import tomo_refine as tf
from celeris import tomojobs
from celeris.engine import Optics, ctf_2d, freqs
from celeris.project import Project
from celeris.star import read_star, write_star
from celeris.tomo_extract import dose_weight
from test_tomo_refine import map_cc, simulate


def _two_series(tmp_path, apix_b=None):
    sa = simulate(tmp_path, seed=0, noise=0.5, name="TS_a", kv=300.0, folder="ra")
    sb = simulate(tmp_path, seed=1, noise=0.5, name="TS_b", kv=200.0, folder="rb")
    gb = read_star(sb[0])["global"]
    if apix_b:
        gb["rlnTomoTiltSeriesPixelSize"] = apix_b
        gb["rlnMicrographOriginalPixelSize"] = apix_b
    star = str(tmp_path / "all.star")
    write_star(star, {"global": pd.concat([read_star(sa[0])["global"], gb], ignore_index=True)})
    X, sub, part = (np.r_[sa[i], sb[i]] for i in (1, 2, 3))
    names = ["TS_a"] * len(sa[1]) + ["TS_b"] * len(sb[1])
    df = pd.DataFrame(dict(rlnTomoName=names, rlnCenteredCoordinateXAngst=X[:, 0], rlnCenteredCoordinateYAngst=X[:, 1],
                           rlnCenteredCoordinateZAngst=X[:, 2], rlnTomoSubtomogramRot=sub[:, 0],
                           rlnTomoSubtomogramTilt=sub[:, 1], rlnTomoSubtomogramPsi=sub[:, 2], rlnAngleRot=part[:, 0],
                           rlnAngleTilt=part[:, 1], rlnAnglePsi=part[:, 2],
                           rlnRandomSubset=np.where(np.array(names) == "TS_a", 1, 2)))   # (the half order picks a series)
    ps = str(tmp_path / "parts.star")
    write_star(ps, {"particles": df})
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j1.id), dict(mode="star", star=ps))
    reg["TomoPick"].run(P, j2)
    j3 = tomojobs.new_job(P, "TomoExtract", dict(picks=j2.id), dict(bin=1.0, box=48, crop=28, max_dose=0.0,
                                                                    layout="series", dtype="float32"))
    return P, reg, j3, sa[4]


def _truth(S, b):
    """Every image's weight with its own series' optics (n, b, b // 2 + 1)."""
    fy, fx = freqs(b, "cpu")
    k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / S.box_a
    out = torch.empty((S.m, b, b // 2 + 1))
    its = S.ts[S.pid.numpy()]
    for t in np.unique(its):
        ser = S.tp.ts_set.series[int(t)]
        o = Optics(float(ser["kv"]), float(ser["cs_mm"]), float(ser["amp_contrast"]))
        m = torch.as_tensor(its == t)
        out[m] = ctf_2d(S.ctfp[m], o, fy, fx, S.box_a, bfactor=S.has_b) * dose_weight(k, S.dose[m], o.voltage_kv)
    return out


def test_each_series_its_own_optics(tmp_path, monkeypatch):
    P, reg, j3, vmap = _two_series(tmp_path)
    reg["TomoExtract"].run(P, j3)
    S = tf.TomoSet.load(P, j3.id, dev="cpu")
    assert len(S.optics_list) == 2 and S.optics is None
    w = S.weights(0, S.m, "cpu", S.c)
    truth = _truth(S, S.c)
    its = S.ts[S.pid.numpy()]
    for t in np.unique(its):
        m = torch.as_tensor(its == t)
        assert float(torch.linalg.norm(w[m] - truth[m]) / torch.linalg.norm(truth[m])) < 1e-5
    # the half sets swapped: the same weight for every image (by particle and tilt)
    load = te.TomoParticles.load

    def swapped(project, job, **k):
        tp = load(project, job, **k)
        tp.particles["subset"] = 3 - np.asarray(tp.particles["subset"])
        return tp
    monkeypatch.setattr(te.TomoParticles, "load", staticmethod(swapped))
    S2 = tf.TomoSet.load(P, j3.id, dev="cpu")
    assert S2.ts[0] != S.ts[0]                                    # (the first particle's series changed)
    w2 = S2.weights(0, S2.m, "cpu", S2.c)
    key = {(int(u), int(t)): i for i, (u, t) in enumerate(zip(S.img_uid, S.img_tilt_uid))}
    j = np.array([key[(int(u), int(t))] for u, t in zip(S2.img_uid, S2.img_tilt_uid)])
    assert torch.allclose(w2, w[torch.as_tensor(j)])
    monkeypatch.undo()
    # a reconstruction at the true poses: each series' optics agree with the particle at least as well as one
    # series' optics for all
    good = tf.reconstruct_halves(S, S.c, "C1")
    S.optics_list = S.optics_list[:1]
    one = tf.reconstruct_halves(S, S.c, "C1")
    cc = [map_cc((0.5 * (h[0].real() + h[1].real())).cpu().numpy(), vmap, 13.0, 30.0) for h in (good, one)]
    assert cc[0] > 0.7 and cc[0] > cc[1] + 0.005, cc               # (0.739 vs 0.722 at 13-30 Å, 6 Å pixels)
    # RELION export (a series job: through export.export): an optics group per voltage
    from celeris.export import export
    parts = read_star(export(P, P.job(j3.id), "relion"))
    assert sorted(parts["optics"]["rlnVoltage"].astype(float)) == [200.0, 300.0]
    assert set(parts["particles"]["rlnOpticsGroup"].astype(int)) == {1, 2}


def test_mixed_pixel_sizes_refused(tmp_path):
    P, reg, j3, _ = _two_series(tmp_path, apix_b=6.5)
    with pytest.raises(ValueError, match="different pixel sizes"):
        reg["TomoExtract"].run(P, j3)
