# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Masks from the local resolution (MaskCreate local_res_mask, masking.local_values / prepare_local / local_select /
whole_score, the mask editor): on a synthetic refinement with a well-resolved domain, a poorly resolved one and a weak,
blurred appendage, `core` takes the first, `variable` the second (no overlap), `whole` keeps the appendage a single
low-pass drops, a Modes3D job's variance stands in for the local resolution, the editor's preview is the saved job's
mask, and a map with neither a local-resolution map nor half maps is refused. CPU, seconds.

    pytest -q tests/test_localres_mask.py
"""
import json

import numpy as np
import pytest
import torch
from scipy import ndimage

from celeris import jobs, maskedit, masking as mk
from celeris.jobinputs import local_resolution_path
from celeris.maputil import read_mrc
from celeris.project import Project


@pytest.fixture(autouse=True)
def _host_memory_steady(monkeypatch):
    """On the CPU the working-memory budget of local resolution is min(memory_mb, 0.4 x the host's free memory less its
    headroom of 10 % of the total, at least 1.5 GB): on a small shared runner (a GitHub macOS runner with several test
    workers) that reading fell below the headroom and a window of 11 MiB was refused. These tests measure the estimate,
    not the host: on the CPU the free-memory reading is fixed at 8 GiB, so the budgets follow memory_mb."""
    from celeris import engine, gpu as _gpu
    real = engine.gpu_free
    monkeypatch.setattr(engine, "gpu_free", lambda dev: real(dev) if _gpu.is_gpu(dev) else 8 << 30)

N, APIX = 64, 2.0
C = N * APIX / 2
GOOD, BAD, WEAK = (-16.0, 0.0, 0.0), (16.0, 0.0, 0.0), (0.0, 38.0, 0.0)     # domain centres (x, y, z) from the centre


def _grid():
    r = (np.arange(N) + 0.5) * APIX
    return np.meshgrid(r, r, r, indexing="ij")                             # z, y, x


def _blob(c, s):
    z, y, x = _grid()
    return np.exp(-((x - C - c[0]) ** 2 + (y - C - c[1]) ** 2 + (z - C - c[2]) ** 2) / (2 * s * s))


def _maps(seed=0):
    """Half maps (two domains joined by a bridge, a weak broad appendage) and their local resolution: 4 A on the good
    domain, 9 A on the bad one, 14 A on the appendage (smooth in between)."""
    rng = np.random.default_rng(seed)
    v = _blob(GOOD, 6) + _blob(BAD, 6) + 0.6 * _blob((0, 0, 0), 4) + 0.02 * _blob(WEAK, 9)
    v = v.astype(np.float32)
    h1, h2 = (v + 0.03 * rng.standard_normal(v.shape).astype(np.float32) for _ in range(2))
    z, y, x = _grid()
    lr = np.where(x < C, 4.0, 9.0)
    lr = np.where(y - C > 22, 14.0, lr)
    lr = ndimage.gaussian_filter(lr, 2.0).astype(np.float32)                # smooth: no ties at the cut
    return h1, h2, lr


def _refinement(p, localres=True, halves=True):
    h1, h2, lr = _maps()
    j = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    if halves:
        p.write_mrc(j.out("half1_unfil.mrc"), h1, APIX)
        p.write_mrc(j.out("half2_unfil.mrc"), h2, APIX)
    p.write_mrc(j.out("map.mrc"), 0.5 * (h1 + h2), APIX)
    if localres:
        p.write_mrc(j.out("localres.mrc"), lr, APIX)
    p.set_status(j, "finished", dict(resolution_a=6.0, sym="C1"))
    return j


@pytest.fixture
def prj(tmp_path):
    maskedit._editors.clear()
    p = Project(str(tmp_path / "prj"))
    return p, _refinement(p)


def _at(m, c):
    """The mask's value at a point (A from the box centre)."""
    i = [int((C + c[k]) / APIX) for k in (2, 1, 0)]
    return float(m[i[0], i[1], i[2]])


def _run(p, src, var=None, **kw):
    j = mk.mask_job(p, src.id, var, mk.MaskCreateSettings(**kw))
    jobs.registry()["MaskCreate"].run(p, j, log=lambda *a: None)
    j = p.job(j.id)
    return j, read_mrc(j.find("mask.mrc"))[0], p.summary_of(j)


def test_core_variable_whole_pick_their_parts(prj):
    p, src = prj
    _, plain, _ = _run(p, src)
    _, core, sc = _run(p, src, local_res_mask="core")
    _, var, sv = _run(p, src, local_res_mask="variable", local_res_percent=40)
    _, whole, sw = _run(p, src, local_res_mask="whole")
    # core: the good domain in, the bad one out; variable: the opposite
    assert _at(core, GOOD) > 0.99 and _at(core, BAD) < 0.01
    assert _at(var, BAD) > 0.99 and _at(var, GOOD) < 0.01
    lc, lv = sc["local_res"], sv["local_res"]
    assert lc["purpose"] == "core" and lc["kind"] == "local resolution" and lc["unit"] == "Å"
    assert 45 <= lc["percent"] <= 55 and lc["mean_inside"] < lc["mean_outside"]
    assert 35 <= lv["percent"] <= 45 and lv["mean_inside"] > lv["mean_outside"]
    assert lv["cut"] > lc["cut"]                    # core <= its cut, variable >= its cut: disjoint cores
    assert len(lc["hist"]) == 40 and lc["volume_a3"] < lc["plain_volume_a3"]
    # whole: the weak appendage the plain mask drops is in, everything the plain mask holds stays in
    assert _at(plain, WEAK) < 0.05 and _at(whole, WEAK) > 0.5
    assert float((plain - whole).max()) < 1e-5
    lw = sw["local_res"]
    assert lw["added_a3"] > 0 and lw["whole_levels"] >= 2 and lw["mean_added"] > lw["mean_plain"]
    assert lw["whole_lowpass_max_a"] <= mk.WHOLE_MAX * sw["lowpass_a"] + 1e-6
    assert not any("outside the mask" in w for w in sc["warnings"])         # a part on purpose: no warning


def test_cut_in_angstrom_and_min_size(prj):
    p, src = prj
    _, core, s = _run(p, src, local_res_mask="core", local_res_cut=6.0)
    assert s["local_res"]["cut"] == pytest.approx(6.0) and _at(core, GOOD) > 0.99
    _, empty, s2 = _run(p, src, local_res_mask="core", local_res_min_a3=1e9)
    assert float(empty.max()) == 0.0 and any("empty" in w for w in s2["warnings"])


def test_editor_preview_is_the_saved_mask(prj):
    p, src = prj
    ed = maskedit.editor(p, src.id)
    for purpose in ("core", "variable", "whole"):
        s = dict(ed.suggest()["settings"], local_res_mask=purpose)
        out = ed.preview(s, level=0.3)
        assert out["local"]["purpose"] == purpose and out["local"]["volume_a3"] > 0
        job = maskedit.save(p, src.id, s, label=purpose)
        assert job.params["local_res_mask"] == purpose
        jobs.registry()["MaskCreate"].run(p, job, log=lambda *a: None)
        saved, _ = read_mrc(p.job(job.id).find("mask.mrc"))
        assert np.abs(saved - ed.full(s).numpy()).max() < 1e-5, purpose
        back = maskedit.settings_of_params(p.job(job.id).params)
        assert back["local_res_mask"] == purpose
        assert np.abs(ed.full(back).numpy() - saved).max() < 1e-5


def test_computed_when_missing_and_refused_without_halves(tmp_path):
    p = Project(str(tmp_path / "prj"))
    src = _refinement(p, localres=False)
    _, m, s = _run(p, src, local_res_mask="core")
    assert s["local_res"]["source"].startswith("computed") and p.job(s and src.id) is not None
    assert float(m.max()) > 0.99
    bare = _refinement(p, localres=False, halves=False)
    with pytest.raises(Exception, match="Sharpen"):
        _run(p, bare, local_res_mask="whole")


def test_sharpen_job_local_resolution_is_found(tmp_path):
    p = Project(str(tmp_path / "prj"))
    src = _refinement(p, localres=False)
    assert local_resolution_path(src, 0, p) is None
    sh = p.new_job("Sharpen", dict(refine=src.id, cls=0), [src], "s")
    p.write_mrc(sh.out("localres.mrc"), _maps()[2], APIX)
    p.set_status(sh, "finished", {})
    assert local_resolution_path(src, 0, p) == sh.find("localres.mrc")
    _, _, s = _run(p, src, local_res_mask="core")
    assert "localres.mrc" in s["local_res"]["source"] and not s["local_res"]["source"].startswith("computed")


def _modes3d(p, src, cc=(0.8, 0.1)):
    """A finished Modes3D job: mode 1 (reproducible) moves the bad domain, mode 2 (noise) the good one."""
    j = p.new_job("Modes3D", dict(method="covariance", particles=src.id, poses=src.id), [src], "m")
    for k, c in ((1, BAD), (2, GOOD)):
        u = _blob(c, 6).astype(np.float32)
        p.write_mrc(j.out(f"mode_{k:02d}.mrc"), u / np.linalg.norm(u), APIX)
    p.set_status(j, "finished", dict(modes=[dict(mode=1, sd=2.0, half_cc=cc[0]), dict(mode=2, sd=2.0, half_cc=cc[1])]))
    return j


def test_modes3d_variance(prj):
    p, src = prj
    mj = _modes3d(p, src)
    j, var, s = _run(p, src, mj.id, local_res_mask="variable")
    assert s["local_res"]["kind"] == "variance" and "modes 1" in s["local_res"]["source"].replace("modes 1", "modes 1")
    assert _at(var, BAD) > 0.99 and _at(var, GOOD) < 0.01         # mode 2 (not reproducible) is left out
    assert j.params["variability"] == mj.id
    bad = _modes3d(p, src, cc=(0.2, 0.1))
    with pytest.raises(Exception, match="reproduces"):
        _run(p, src, bad.id, local_res_mask="variable")
    with pytest.raises(ValueError, match="core or variable"):
        mk.mask_job(p, src.id, mj.id, mk.MaskCreateSettings(local_res_mask="whole"))
    ed = maskedit.editor(p, src.id)                              # the editor takes the Modes3D job too
    out = ed.preview(dict(ed.suggest()["settings"], local_res_mask="variable", variability=str(mj.id)), level=0.3)
    assert out["local"]["kind"] == "variance"


def test_ladder_weights_sum_to_one():
    from celeris.localres import ladder_weight
    levels = np.geomspace(8, 24, 5)
    lr = torch.log(torch.linspace(5, 30, 200))
    w = sum(ladder_weight(lr, levels, i) for i in range(len(levels)))
    assert float((w - 1).abs().max()) < 1e-6
