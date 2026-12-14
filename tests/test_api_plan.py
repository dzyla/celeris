# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Python API's planning calls (api.py): check (would this job be made? nothing written), candidates (what an
input can take), prefill, next / run_next (the dashboard's Next), and a result's resolution / holds / numbers. They are
the dashboard's own rules (jobs.check_job = new_job without the make, jobinputs.candidates / prefill / suggest_next).
CPU is enough.

    CELERIS_DEVICE=cpu pytest -q tests/test_api_plan.py
"""
import numpy as np
import pytest

import celeris as cel

N, APIX = 64, 2.0


def _refinement(store):
    """A finished Refine3D job with half maps, a map and an FSC file, as the refinement writes them (test_api)."""
    from celeris import diagnostics as dg
    rng = np.random.default_rng(0)
    z, y, x = np.meshgrid(*(np.arange(N) - N / 2,) * 3, indexing="ij")
    truth = np.exp(-(z ** 2 + y ** 2 + x ** 2) / (2 * 6.0 ** 2)).astype(np.float32)
    h1, h2 = (truth + 0.05 * rng.standard_normal(truth.shape).astype(np.float32) for _ in range(2))
    j = store.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    for name, v in (("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("map.mrc", 0.5 * (h1 + h2)),
                    ("map_nomask.mrc", 0.5 * (h1 + h2))):
        store.write_mrc(j.out(name), v, APIX)
    f = cel.fsc(h1, h2, APIX)
    dg.write_fsc(j.out("fsc.json")[:-5], dict(unmasked=f.curves["unmasked"].to_numpy()), N * APIX,
                 resolution_a=f.resolution_a)
    store.set_status(j, "finished", dict(resolution_a=round(f.resolution_a, 2), sym="C1"))
    return j


@pytest.fixture()
def prj(tmp_path):
    p = cel.open(str(tmp_path / "prj"), create=True)
    return p, p.job(_refinement(p.store).id)


def test_check_says_what_run_would_do_and_makes_nothing(prj):
    p, r = prj
    before = len(p.jobs())
    c = p.check("Sharpen", map=r, b_factor=-50)
    assert c["ok"] and c["error"] == "" and c["type"] == "Sharpen", c
    assert int(c["inputs"]["refine"]) == r.id and c["settings"]["b_factor"] == -50
    assert "fit_from_a" in c["settings"]                    # every value the job would run with, defaults included
    assert p.check("sharpen", inputs={"refine": "latest"})["ok"]       # a method name, "latest"
    assert len(p.jobs()) == before                          # nothing made


def test_check_refuses_in_the_words_of_run(prj):
    p, r = prj
    before = len(p.jobs())
    c = p.check("Sharpen", map=r, no_such_setting=1)
    assert not c["ok"] and "no_such_setting" in c["error"]
    c = p.check("Sharpen")                                  # the required input is missing
    assert not c["ok"] and c["error"]
    with pytest.raises(Exception) as e:
        p.queue("Sharpen")
    assert str(e.value) == c["error"]
    c = p.check("Refine3D", particles=r, sym="C1")          # a refinement without particle images
    assert not c["ok"] and c["error"]
    with pytest.raises(Exception) as e:
        p.queue("Refine3D", particles=r, sym="C1")
    assert str(e.value) == c["error"]
    assert not p.check("NoSuchJob")["ok"]
    assert len(p.jobs()) == before


@pytest.mark.parametrize("spelling, canonical", [("C01", "C1"), ("D1", "D1"), ("C4h", None)])
def test_structor_symmetry_preflight_matches_creation(tmp_path, spelling, canonical):
    from celeris import jobs
    from celeris.project import Project
    from celeris.structor import StructorSettings, structor_job

    p = Project(str(tmp_path / "prj"))
    path = str(tmp_path / "map.mrc")
    p.write_mrc(path, np.zeros((8, 8, 8), np.float32), 1.0)
    settings = dict(map_path=path, resolution_a=3.0, sequences="none", symmetry=spelling)
    check = jobs.check_job(p, "Structor", {}, settings)
    if canonical is None:
        with pytest.raises(ValueError, match="symmetry") as err:
            structor_job(p, None, s=StructorSettings(**settings))
        assert not check["ok"] and check["error"] == str(err.value)
        with pytest.raises(ValueError) as queued_err:
            jobs.new_job(p, "Structor", {}, settings)
        assert str(queued_err.value) == check["error"]
    else:
        assert check["ok"], check["error"]
        job = jobs.new_job(p, "Structor", {}, settings)
        assert check["settings"]["symmetry"] == job.params["symmetry"] == canonical


def test_candidates_prefill_and_next(prj):
    p, r = prj
    c = p.candidates("Sharpen", "refine")
    assert len(c) == 1 and int(c["id"].iloc[0]) == r.id
    assert len(p.candidates("Refine3D", "particles")) == 0  # (no particle images in this project)
    with pytest.raises(ValueError):
        p.candidates("Sharpen", "no_such_input")
    f = p.prefill("Sharpen", from_job=r)
    assert set(f) >= {"inputs", "notes"}
    nx = r.next()
    assert isinstance(nx, list) and all({"type", "inputs", "why"} <= set(s) for s in nx)
    for s in nx:                                            # what is suggested can be made
        assert p.check(s["type"], s["inputs"], s.get("settings") or {})["ok"], s
    with pytest.raises(LookupError):
        r.run_next("Class2D")                               # not among the suggestions


def test_result_resolution_holds_and_numbers(prj):
    _, r = prj
    assert r.resolution == pytest.approx(r.summary["resolution_a"])
    assert "map" in r.holds and "halves" in r.holds
    assert r.numbers["sym"] == "C1" and all(isinstance(v, (int, float, str, bool)) for v in r.numbers.values())
