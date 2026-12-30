# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Physical settings outside what any data set has are refused when the job is made, with the setting's name and its
unit - not failed in every micrograph's CTF fit or run with every Thon ring in the wrong place. CPU, seconds.

    pytest -q tests/test_physical_bounds.py
"""
import math

import pytest
import torch

from celeris import jobspec, pipeline as pl, preprocess as pp
from celeris.engine import Optics
from celeris.importmics import ImportMicrographsSettings, import_micrographs_job
from celeris.pipeline import MotionSettings


@pytest.mark.parametrize("name,value,unit", [
    ("amp_contrast", 1.0, "fraction"),        # atan(q0 / sqrt(1 - q0^2)): a division by zero in every CTF
    ("amp_contrast", 7.0, "fraction"),        # percent instead of a fraction: math domain error
    ("kv", 300000.0, "kV"),                   # volts instead of kV: a wavelength of 0.0006 A
    ("cs_mm", 2700.0, "mm"),                  # um instead of mm
])
def test_unit_mistakes_are_refused_with_the_unit(name, value, unit):
    with pytest.raises(ValueError, match=unit):
        jobspec.coerce(MotionSettings, {"apix": 1.0, name: value})


@pytest.mark.parametrize("name,value", [("amp_contrast", 0.0), ("amp_contrast", 0.35), ("kv", 100.0),
                                        ("kv", 1250.0), ("cs_mm", 0.0), ("cs_mm", 0.01), ("cs_mm", 6.3)])
def test_real_microscopes_pass(name, value):
    assert jobspec.coerce(MotionSettings, {"apix": 1.0, name: value})[name] == value


@pytest.mark.parametrize("name", ["defocus_min_a", "defocus_max_a"])
def test_a_defocus_search_from_zero_is_refused(name):
    for v in (0.0, -500.0):
        with pytest.raises(ValueError, match=name):
            jobspec.coerce(MotionSettings, {"apix": 1.0, name: v})


def test_reversed_or_empty_search_range_is_refused():
    for rng in ((50000.0, 1000.0), (20000.0, 20000.0), (0.0, 50000.0), (1000.0, float("inf"))):
        with pytest.raises(ValueError, match="defocus search range"):
            pp.check_ctf_search(rng, 30.0, 4.2)
    with pytest.raises(ValueError, match="fit band"):
        pp.check_ctf_search((1000.0, 50000.0), 4.2, 30.0)
    pp.check_ctf_search((1000.0, 50000.0), 30.0, 4.2)


def test_estimate_ctf_says_what_is_wrong():
    # before: (0, 50000) failed with "math domain error" in the log-spaced scan; (50000, 1000) ran and flagged the
    # right fit "at a bound of the search range", so Curate left out every micrograph
    mic = torch.randn(1024, 1024)
    for rng in ((0.0, 50000.0), (50000.0, 1000.0)):
        with pytest.raises(ValueError, match="defocus search range"):
            pp.estimate_ctf(mic, 1.0, Optics(300.0, 2.7, 0.1), df_range=rng)


def test_motion_job_refuses_a_reversed_range_before_it_runs():
    s = MotionSettings(apix=1.0, dose_total=40.0, defocus_min_a=50000.0, defocus_max_a=1000.0)
    with pytest.raises(ValueError, match="defocus search range"):
        pl.motion_job(None, None, s)            # (refused before the project is touched)
    s = MotionSettings(apix=1.0, dose_total=40.0, ctf_res_lo_a=4.0, ctf_res_hi_a=30.0)
    with pytest.raises(ValueError, match="fit band"):
        pl.motion_job(None, None, s)


def test_import_micrographs_refuses_a_reversed_range(tmp_path):
    (tmp_path / "a.mrc").write_bytes(b"")
    s = ImportMicrographsSettings(micrographs=str(tmp_path / "*.mrc"), apix=1.0, defocus_min_a=60000.0)
    with pytest.raises(ValueError, match="defocus search range"):
        import_micrographs_job(None, s)


def test_wavelength_stays_physical_at_the_bounds():
    assert math.isclose(Optics(300.0, 2.7, 0.1).wavelength, 0.019687, rel_tol=1e-4)
    assert 0 < Optics(3000.0, 20.0, 0.99).wavelength < Optics(100.0, 0.0, 0.0).wavelength


@pytest.mark.parametrize("job, values, want", [
    ("Reconstruct", dict(classes=3), dict(classes=(3,))),                  # one number for a list: a list of one
    ("Reconstruct", dict(classes="1,2"), dict(classes=(1, 2))),
    ("Refine3D", dict(gpus=[0, 2]), dict(gpus="0,2")),                     # GPU numbers as a list: the stored text
    ("Refine3D", dict(n_iter=0, wiener=0), dict(n_iter=0, wiener=0.0)),    # (0 stays possible)
    ("LocalRefine", dict(fulcrum=[120, 120, 96]), dict(fulcrum="120,120,96")),   # a point as a list: its text
])
def test_coerce_takes_a_number_for_a_list_and_a_gpu_list(job, values, want):
    from celeris import jobs, jobspec
    assert jobspec.coerce(jobs.registry()[job].settings, values) == want


@pytest.mark.parametrize("job, values", [
    ("Reconstruct", dict(classes=True)), ("Reconstruct", dict(classes={"a": 1})),
    ("Refine3D", dict(mask=[["a"]])), ("Refine3D", dict(gpus={"a": 1})),   # (was stored as its repr)
    ("Refine3D", dict(n_iter=-5)), ("Refine3D", dict(n_local=-1)), ("Refine3D", dict(soft_max=-1)),
    ("Refine3D", dict(wiener=-1)), ("Refine3D", dict(local_reg_window=-1)), ("Refine3D", dict(global_res_a=-1)),
])
def test_coerce_refuses_by_name_what_no_job_runs_with(job, values):
    from celeris import jobs, jobspec
    with pytest.raises(ValueError, match=next(iter(values))):
        jobspec.coerce(jobs.registry()[job].settings, values)


def test_a_fulcrum_given_as_a_list_is_the_point():
    from celeris import jobs, jobspec
    from celeris.subtract import parse_fulcrum
    v = jobspec.coerce(jobs.registry()["LocalRefine"].settings, dict(fulcrum=[120, 120.5, 96]))["fulcrum"]
    assert parse_fulcrum(v) == ("point", (120.0, 120.5, 96.0), "A")
