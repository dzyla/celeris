# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The headline FSC stays leakage-corrected (abinitio.LEAK_TH's second correction); jobs of the current version also
report RELION's correction alone beside it, labelled; jobs of earlier versions read as they were made (CPU, seconds):

  - a new job stores fsc_leakage 2 (maputil.FSC_LEAKAGE) and fsc_relion 1 (maputil.RELION_CURVE); a job made 11-28 -
    12-03 (fsc_leakage 2, no fsc_relion) has no second curve; a job made again from another keeps the other's pair;
  - on halves that share only a 15 A low-pass under noise (unmasked FSC below 0.8 everywhere: the case the second
    correction changes, tests/test_fsc_leakage.py), a new job's FSC set has corrected = the leakage-corrected curve
    (unchanged) and corrected_relion = RELION's correction alone, resolution_relion_a / _interp_a from it, the
    resolution_relion_apart flag (finer by > fscset.RELION_APART_A), both curves in fsc.json with the definition;
  - outside a job (scripts, api): the leakage-corrected curve and nothing beside it, as before.

    pytest -q tests/test_fsc_headline.py
"""
import json

import numpy as np
import torch

from celeris import abinitio as ab, fscset, maputil
from celeris.maputil import kgrid3, resolution_from_fsc


def _shared_lowpass(n=64, apix=2.5):
    rng = np.random.default_rng(0)
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((n, n, n))
    for _ in range(200):
        c = rng.normal(0, 5.5, 3)
        vol += np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * 1.5 ** 2))
    s = torch.as_tensor(vol / vol.std(), dtype=torch.float32)
    low = torch.fft.irfftn(torch.fft.rfftn(s) * (kgrid3(n, torch.device("cpu")) <= n * apix / 15.0), s=s.shape)
    r = torch.sqrt(torch.as_tensor(x ** 2 + y ** 2 + z ** 2, dtype=torch.float32))
    mask = (1 / (1 + torch.exp(r - n * (0.03 * 3 / (4 * np.pi)) ** (1 / 3)))).float()
    gen = torch.Generator().manual_seed(1)
    h1, h2 = (low + 2.0 * float(low.std()) * torch.randn(s.shape, generator=gen) for _ in range(2))
    return h1, h2, mask, apix


def test_new_jobs_report_the_relion_curve_beside_the_leakage_headline(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_FSC_LEAKAGE", raising=False)
    from celeris import scheduler
    from celeris.project import Project, logged
    prj = Project(str(tmp_path / "p"))
    new = prj.new_job("Refine3D", dict(anneal_iters=0))
    old = prj.new_job("Refine3D", dict(anneal_iters=0))
    with prj._db() as c:                                # (as a job of the previous version stored it)
        c.execute("UPDATE jobs SET params=json_remove(params, '$.fsc_relion') WHERE id=?", (old.id,))
    assert prj.job(new.id).params["fsc_leakage"] == maputil.FSC_LEAKAGE == 2
    assert prj.job(new.id).params["fsc_relion"] == maputil.RELION_CURVE == 1
    assert "fsc_relion" not in prj.job(old.id).params and prj.job(old.id).params["fsc_leakage"] == 2
    h1, h2, mask, apix = _shared_lowpass()
    n = h1.shape[0]
    relion = ab.corrected_masked_fsc(h1, h2, mask, leakage=0, relion=True)     # (fscset.relion_curve)
    leak = ab.corrected_masked_fsc(h1, h2, mask, leakage=2)
    assert resolution_from_fsc(leak, n * apix) > resolution_from_fsc(relion, n * apix) + 1.0   # (the case differs)
    got = {}

    @logged
    def run(project, job, log=print):
        cv = fscset.fsc_set(h1, h2, mask, apix, diameter_a=80.0)
        rep = fscset.report_halves(str(tmp_path / f"j{job.id}"), "", h1, h2, mask, apix, "t", 80.0, directional=False,
                                   regularised=False, band_edge=False, mask_edge=False, log=lambda *a: None)
        got[job.id] = (maputil.fsc_leakage_version(), maputil.fsc_relion(), cv, rep,
                       maputil.resolution_info(cv["corrected"], n * apix))

    for j in (new, old):
        (tmp_path / f"j{j.id}").mkdir()
        run(prj, j.id, log=lambda *a: None)
    v, rel, cv, rep, ri = got[new.id]
    assert (v, rel) == (2, 1) and ri["fsc_leakage"] == 2 and ri["fsc_relion"] == 1
    assert np.allclose(cv["corrected"], leak.numpy(), atol=1e-6, equal_nan=True)          # the headline: unchanged
    assert np.allclose(cv["corrected_relion"], relion.numpy(), atol=1e-6, equal_nan=True)
    assert rep["resolution_corrected_a"] == round(resolution_from_fsc(leak, n * apix), 3)
    assert rep["resolution_relion_a"] == round(resolution_from_fsc(relion, n * apix), 3)
    assert rep["resolution_relion_interp_a"] < rep["resolution_corrected_a"] and rep["resolution_relion_apart"] is True
    d = json.load(open(tmp_path / f"j{new.id}" / "fsc.json", encoding="utf-8"))
    assert "corrected_relion" in d["curves"] and "relion_postprocess" in d["masks"]["corrected_relion"]
    v, rel, cv, rep, ri = got[old.id]                  # the old job: its headline as made, nothing beside it
    assert (v, rel) == (2, 0) and ri["fsc_relion"] == 0
    assert np.allclose(cv["corrected"], leak.numpy(), atol=1e-6, equal_nan=True) and "corrected_relion" not in cv
    assert "resolution_relion_a" not in rep
    assert "corrected_relion" not in json.load(open(tmp_path / f"j{old.id}" / "fsc.json", encoding="utf-8"))["curves"]
    # a job made again from another keeps the other's pair (scheduler._keep_fsc_leakage, jobs.rerun's copy)
    again = prj.new_job("Refine3D", dict(anneal_iters=0))
    scheduler._keep_fsc_leakage(prj, again, prj.job(old.id).params)
    assert prj.job(again.id).params["fsc_leakage"] == 2 and prj.job(again.id).params["fsc_relion"] == 0
    scheduler._keep_fsc_leakage(prj, again, prj.job(new.id).params)
    assert prj.job(again.id).params["fsc_leakage"] == 2 and prj.job(again.id).params["fsc_relion"] == 1


def test_environment_and_calls_outside_jobs(monkeypatch):
    # outside any job: the leakage-corrected curve, nothing beside it (as before 12-04); a new job made with
    # CELERIS_FSC_LEAKAGE=0 has RELION's correction as its headline and so no second curve
    monkeypatch.delenv("CELERIS_FSC_LEAKAGE", raising=False)
    assert maputil.fsc_leakage_version() == maputil.FSC_LEAKAGE and maputil.fsc_relion() == 0
    assert maputil.new_job_fsc_leakage() == 2 and maputil.new_job_fsc_relion() == 1
    h1, h2, mask, apix = _shared_lowpass()
    assert "corrected_relion" not in fscset.fsc_set(h1, h2, mask, apix, diameter_a=80.0)
    with maputil.bridge_rule_scope(2, leak=2, relion=1):
        assert "corrected_relion" in fscset.fsc_set(h1, h2, mask, apix, diameter_a=80.0)
    monkeypatch.setenv("CELERIS_FSC_LEAKAGE", "0")
    assert maputil.fsc_leakage_version() == 0 and maputil.new_job_fsc_relion() == 0
    with maputil.bridge_rule_scope(2, leak=2, relion=1):        # (the environment wins over a scope: as before)
        assert maputil.fsc_leakage_version() == 0
        assert "corrected_relion" not in fscset.fsc_set(h1, h2, mask, apix, diameter_a=80.0)
