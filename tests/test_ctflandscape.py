# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine's per-particle defocus landscapes (ctflandscape.py) on synthetic landscapes (CPU, a few seconds): the
judge's split-band agreement tells real per-particle offsets from noise, the micrograph change from its error, the
gain at the applied offsets; the figure (+ its plot.json), the CSV and the examples."""
import os

import numpy as np
import pytest

from celeris import ctflandscape as cl


def _landscapes(tau, n=3000, n_mov=10, seed=0, mic_sd=150.0):
    """Particles on n_mov micrographs (each moved by a common offset), real per-particle offsets about the micrograph
    plane (sd tau), measurement noise per particle; the landscape is a parabola about the measured offset, the two
    band halves' offsets carry twice the noise variance each."""
    rng = np.random.default_rng(seed)
    grid = np.arange(-1500, 1501, 25, dtype=np.float32)
    mov = np.repeat(np.arange(n_mov), n // n_mov)
    n = len(mov)
    mic = rng.normal(0, mic_sd, n_mov)[mov]
    x, y = rng.uniform(0, 4000, n), rng.uniform(0, 4000, n)
    plane = mic + 0.02 * (x - 2000)                       # an ice tilt of 200 A per micrometre
    true = plane + (rng.normal(0, tau, n) if tau else 0)
    sig = rng.uniform(20, 150, n)
    na, nb = rng.normal(0, np.sqrt(2) * sig), rng.normal(0, np.sqrt(2) * sig)
    da, db = true + na, true + nb
    delta = (da + db) / 2
    curv = 1.0 / sig ** 2
    scores = (-0.5e-6 * (grid[None] - delta[:, None]) ** 2 / (sig[:, None] / 50) ** 2 + 0.2).astype(np.float16)
    w = tau ** 2 / (tau ** 2 + sig ** 2) if tau else np.zeros(n)
    use = plane + w * (delta - plane)
    return dict(uid=np.arange(n, dtype=np.int64) + 1000, movie=mov.astype(np.int32), x_a=x.astype(np.float32),
                y_a=y.astype(np.float32), offsets=grid, scores=scores, delta=delta.astype(np.float32),
                plane=plane.astype(np.float32), use=use.astype(np.float32), curv=curv.astype(np.float32),
                at_edge=np.zeros(n, bool), cc0=np.zeros(n, np.float32), cc1=np.zeros(n, np.float32),
                noise_a=sig.astype(np.float32), weight=np.asarray(w, np.float32), tau_a=np.float32(tau),
                da=da.astype(np.float32), db=db.astype(np.float32))


def test_judge_tells_real_offsets_from_noise():
    real, noise = cl.judge(_landscapes(120.0)), cl.judge(_landscapes(0.0))
    assert real["split_r"] > 0.3, real
    assert abs(noise["split_r"]) < 0.08, noise
    assert "measured" in real["verdict"] and "noise" in noise["verdict"], (real["verdict"], noise["verdict"])
    assert real["sharp_share"] > 0.3 and real["tau_a"] == pytest.approx(120.0)
    # the micrographs moved 150 A rms: well above their error
    assert 80 < real["mic_change_a"] < 250 and real["mic_error_a"] < 30, real
    assert "well above" in real["verdict"]
    # applied offsets nearer each particle's peak than 0: a gain
    assert real["gain_applied"] > 0 and real["improved_share"] > 0.5, real


def test_examples_figure_and_csv(tmp_path):
    d = _landscapes(120.0, n=600)
    ex = cl.examples(d)
    nz = d["noise_a"]
    assert nz[ex["sharp"][0]] < np.median(nz) < nz[ex["flat"][0]]
    pull = np.abs(d["delta"] - d["use"])
    assert pull[ex["shrunk"][0]] >= np.percentile(pull, 90)

    class Job:                                            # what save / load / figure ask of a job
        name, prefix = "007_ctfrefine_t", "j007_"

        def out(self, name):
            p = os.path.join(tmp_path, "data" if name.endswith((".npz", ".csv")) else "figures", self.prefix + name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            return p

        def find(self, name):
            for sub in ("data", "figures"):
                p = os.path.join(tmp_path, sub, self.prefix + name)
                if os.path.exists(p):
                    return p
    j = Job()
    cl.save(j, **d)
    back = cl.load(j)
    assert back["scores"].dtype == np.float16 and back["scores"].shape == (600, len(d["offsets"]))
    jd = cl.judge(back)
    cl.figure(j.out(cl.FIGURE), back, jd, "test")
    assert os.path.exists(j.out(cl.FIGURE)) and os.path.exists(j.out(cl.FIGURE).replace(".png", ".plot.json"))
    txt = cl.csv_text(back, {0: "mic_a"})
    rows = txt.strip().split("\n")
    assert len(rows) == 601 and rows[0].startswith("uid,micrograph,") and rows[0].endswith("score_+1500")
    assert rows[1].split(",")[1] == "mic_a" and len(rows[1].split(",")) == 10 + len(d["offsets"])
    with pytest.raises(ValueError):
        cl.load(type("J", (), dict(name="x", find=lambda self, n: None))())
