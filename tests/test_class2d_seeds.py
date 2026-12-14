# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class2D starting classes (init_refs, init_hold_iter; celeris/class2d_seeds.py; docs/guide-spa.md
"Starting classes").

Off by default: a job made without them gives the engine exactly the Params it got before, and the engine's own
starts are unchanged. Given, the images are read from a job's class averages or a file, resampled to the particles'
sampling, the first classes start from them (the rest as before), and with init_hold_iter they stay as given for that
many iterations (the seed image, scaled shell by shell to what its particles support). CPU only:

    CELERIS_DEVICE=cpu pytest -q tests/test_class2d_seeds.py
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

from celeris import class2d_seeds as seeds
from celeris import gpu, jobs, jobspec
from celeris.engine import Classifier2D, Params
from celeris.maputil import write_mrc

OLD_DEFAULT_PARAMS = dict(polarity=0, particle_scale=False, preserve_rare=False, align_cap=True)


def _blob(n, apix, sigma_a, dx_a=0.0):
    r = (np.arange(n) - n // 2) * apix
    y, x = np.meshgrid(r, r, indexing="ij")
    return np.exp(-((x - dx_a) ** 2 + y ** 2) / (2 * sigma_a ** 2)).astype(np.float32)


def test_defaults_change_nothing():
    s = jobs.Class2DSettings()
    assert (s.init_refs, s.init_hold_iter) == ("", 0)
    assert (Params().init_hold_iter, Params().init_classes, Params().init_match) == (0, "", False)
    assert jobs.class2d_params(s) == OLD_DEFAULT_PARAMS            # nothing reaches the engine's Params
    assert jobs.class2d_init_refs(s) == []


def test_parse():
    assert seeds.parse("119") == [("119", None)]
    assert seeds.parse("119:10 119:9,3; 089_class2d:2-4") == [("119", [10]), ("119", [9, 3]),
                                                               ("089_class2d", [2, 3, 4])]
    assert seeds.parse("/d/refs.mrcs:44,38") == [("/d/refs.mrcs", [44, 38])]
    assert seeds.parse("C:\\d\\refs.mrcs") == [("C:\\d\\refs.mrcs", None)]
    assert seeds.parse("  ") == []
    with pytest.raises(ValueError, match="count from 1"):
        seeds.parse("119:0")


def test_resample_keeps_size_and_centre():
    # 64 px at 4 A -> 128 px at 2 A (same field of view): the blob keeps its size in A and its centre
    a = seeds.resample(_blob(64, 4.0, 12.0, dx_a=16.0), 4.0, 128, 2.0)
    want = _blob(128, 2.0, 12.0, dx_a=16.0)
    assert a.shape == (128, 128)
    assert np.abs(a - want).max() < 0.02 * want.max()
    # a smaller field of view: padded about the centre pixel (b // 2)
    b = seeds.resample(_blob(40, 2.0, 8.0), 2.0, 64, 2.0)
    assert b.shape == (64, 64) and np.unravel_index(b.argmax(), b.shape) == (32, 32)
    assert seeds.contrast(b, 20) > 0 and seeds.contrast(-b, 20) < 0


def test_load_from_files_and_refusals(tmp_path):
    p = str(tmp_path / "refs.mrcs")
    write_mrc(p, np.stack([_blob(32, 3.0, 6.0 + i) for i in range(4)]), 3.0)
    refs = seeds.load(f"{p}:2,4 {p}")
    assert [r["number"] for r in refs] == [2, 4, 1, 2, 3, 4] and refs[0]["apix"] == pytest.approx(3.0)
    imgs = seeds.prepare(refs, 48, 2.0, diameter_a=60)
    assert imgs.shape == (6, 48, 48)
    line = seeds.describe(refs[:2], 10, 48, 2.0, hold=3)
    assert "class 1 <- refs.mrcs image 2 (32 px at 3.000 A/px)" in line and "classes 3-10 from random" in line
    assert "held for the first 3 iterations" in line
    with pytest.raises(ValueError, match="no image 5"):
        seeds.load(f"{p}:5")
    with pytest.raises(ValueError, match="no file"):
        seeds.load(str(tmp_path / "missing.mrcs"))
    with pytest.raises(ValueError, match="starting classes for 3 classes"):
        jobs.class2d_init_refs(jobs.Class2DSettings(n_classes=3, init_refs=p))
    with pytest.raises(ValueError, match="stream"):
        jobs.class2d_init_refs(jobs.Class2DSettings(init_refs=p, stream=True))
    with pytest.raises(ValueError, match="negative"):
        jobs.class2d_init_refs(jobs.Class2DSettings(init_hold_iter=-1))


def test_job_references_and_seed_files(tmp_path):
    """A job number with class numbers (a Class2D's classes.mrcs), refused at make when it cannot be read; at run the
    images go to init_refs.mrcs on the particles' sampling, the log and the summary name them."""
    from types import SimpleNamespace
    sys.path.insert(0, os.path.dirname(__file__))
    from fidelity_project import build
    P = build(tmp_path)
    prj, c2 = P["prj"], P["c2"]
    prj.write_mrc(c2.out("classes.mrcs"), np.stack([_blob(16, 4.0, 5.0 + i) for i in range(5)]), 4.0)
    refs = jobs.class2d_init_refs(jobs.Class2DSettings(init_refs=f"{c2.id}:2,5"), prj)
    assert [(r["source"], r["kind"], r["number"]) for r in refs] == [(c2.name, "class", 2), (c2.name, "class", 5)]
    with pytest.raises(ValueError, match="no class 7"):
        jobs.new_job(prj, "Class2D", {"particles": P["ex"].id}, {"init_refs": f"{c2.id}:7"})
    with pytest.raises(ValueError, match="no job"):
        jobs.new_job(prj, "Class2D", {"particles": P["ex"].id}, {"init_refs": "987:1"})
    with pytest.raises(ValueError, match="no 2D class averages"):
        jobs.new_job(prj, "Class2D", {"particles": P["ex"].id}, {"init_refs": f"{P['r3'].id}"})
    j = jobs.new_job(prj, "Class2D", {"particles": P["ex"].id}, {"init_refs": f"{c2.id}:2,5", "init_hold_iter": "3"})
    s = jobspec.settings_of(prj.job(j.id), jobs.Class2DSettings)
    assert (s.init_refs, s.init_hold_iter) == (f"{c2.id}:2,5", 3)
    assert jobs.class2d_params(s) == OLD_DEFAULT_PARAMS
    lines = []
    src = SimpleNamespace(box=24, apix=2.0, N=500)
    got = jobs.class2d_seed_files(prj, prj.job(j.id), s, src, 40.0, 10, lines.append)
    assert got["init_hold_iter"] == 3 and got["init_match"] is True and os.path.exists(got["init_classes"])
    from celeris.maputil import read_mrc
    imgs, apix = read_mrc(got["init_classes"])
    assert imgs.shape == (2, 24, 24) and apix == pytest.approx(2.0)
    assert any(x.startswith("[init] starting classes on 24 px") and f"{c2.name} class 5" in x for x in lines), lines
    rec = json.load(open(prj.job(j.id).out("init_refs.json"), encoding="utf-8"))
    assert [c["number"] for c in rec["classes"]] == [2, 5] and rec["hold_iter"] == 3
    with pytest.raises(ValueError, match="2 starting classes for 1 classes"):
        jobs.class2d_seed_files(prj, prj.job(j.id), s, src, 40.0, 1, lines.append)
    j0 = jobs.new_job(prj, "Class2D", {"particles": P["ex"].id}, {})
    s0 = jobspec.settings_of(prj.job(j0.id), jobs.Class2DSettings)
    assert jobs.class2d_seed_files(prj, prj.job(j0.id), s0, src, 40.0, 10) == {}


def _src(n=1200, b=48, apix=4.0, seed=3):
    """Two synthetic particle types (no CTF, random in-plane angles, centred)."""
    import torch.nn.functional as F
    from celeris import engine
    g = torch.Generator().manual_seed(seed)
    r = torch.arange(b, dtype=torch.float32) - b // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    specs = [[(-6, 0, 2.5, 1), (6, 0, 2.5, 1), (0, 6, 2.5, 1)], [(-5, -5, 3, 1), (5, 5, 3, 1)]]
    bases = torch.stack([sum(a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)) for cx, cy, s, a in sp)
                         for sp in specs])
    labels = np.arange(n) % 2
    ang = torch.rand(n, generator=g) * 360
    rot = F.grid_sample(bases[labels, None], engine.rot_grid(ang, b, b), align_corners=False)[:, 0]
    images = (rot + 1.2 * torch.randn(rot.shape, generator=g)).numpy()

    class Source:
        N, box, polarity_hint = n, b, "white"

        def chunks(self, **kwargs):
            for s in range(0, n, 512):
                yield np.arange(s, min(n, s + 512)), images[s:s + 512]

    src = Source()
    src.apix, src.optics = apix, engine.Optics(300., 2.7, .1, no_ctf=True)
    src.ctf = np.tile(np.array([0, 0, 0, 0, 0, 1], np.float32), (n, 1))
    return src, bases.numpy()


@pytest.mark.parametrize("hold", [0, 3])
def test_engine_starts_from_and_holds_the_seeds(tmp_path, hold):
    src, bases = _src()
    p = str(tmp_path / "seed.mrcs")
    write_mrc(p, seeds.prepare([dict(image=bases[0], apix=4.0, source="t", kind="image", number=1)], 48, 4.0), 4.0)
    lines = []
    prm = Params(diameter_a=120, max_res_a=10, seed=0, n_iter=6, n_full_iter=1, polarity=1, init_classes=p,
                 init_match=True, init_hold_iter=hold)
    clf = Classifier2D(src, prm, devices=[gpu.default()], log=lines.append)
    seen = []
    it0 = clf.iterate

    def iterate(it):
        it0(it)
        seen.append(clf.classes[0].clone())
    clf.iterate = iterate
    clf.run(n_classes=4, seed=0)
    assert any(x.startswith("[init] 1 of 4 starting classes from templates, low-passed and power-matched")
               for x in lines), lines
    if hold:
        assert clf._held == 1 and any("held for 3 iterations" in x for x in lines)
        sd = clf._seed_ft[0]
        for s_ in seen[:hold]:          # while held: the seed scaled per shell, by a factor >= 0 (its phases kept)
            x = s_ * sd.conj()
            assert x.real.min() >= -1e-6 * x.abs().max() and x.imag.abs().max() <= 1e-4 * x.abs().max()
            assert float(x.abs().sum()) > 0
        x = seen[-1] * sd.conj()        # then rebuilt from its particles
        assert x.imag.abs().max() > 1e-2 * x.abs().max()
    else:
        assert clf._held == 0 and not torch.equal(seen[0], seen[1])


def test_engine_matches_each_seed_to_the_random_starts(tmp_path):
    """init_match: every seed low-passed and scaled to the random starts' mean power on its own (one scale for all,
    the --init-classes way, let a seed 100 x brighter dominate)."""
    src, bases = _src(n=600)
    p = str(tmp_path / "seeds.mrcs")
    write_mrc(p, np.stack([bases[0], 100 * bases[1]]), 4.0)

    def powers(match):
        prm = Params(diameter_a=120, max_res_a=10, seed=0, n_iter=1, n_full_iter=1, polarity=1, init_classes=p,
                     init_match=match)
        clf = Classifier2D(src, prm, devices=[gpu.default()], log=lambda *a: None)
        clf.iterate = lambda it: None
        clf.run(n_classes=4, seed=0)
        return (clf.classes.abs() ** 2).flatten(1).sum(1).cpu().numpy()

    pw = powers(True)
    assert 0.5 < pw[1] / pw[0] < 2 and 0.2 < pw[0] / pw[2:].mean() < 5, pw
    pw = powers(False)
    assert pw[1] / pw[0] > 100, pw
