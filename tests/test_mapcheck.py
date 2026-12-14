# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""mapcheck: a map explains the 2D class averages made from its particles; a wrong map or a ball does not (CPU)."""
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import classviews, mapcheck


def _blobs(b, seed, n=30):
    g = np.random.default_rng(seed)
    c = np.arange(b) - b // 2
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    v = np.zeros((b, b, b), np.float32)
    for _ in range(n):
        p = g.normal(size=3) * b / 9
        s = g.uniform(1.5, 3.5)
        v += np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    return v


@pytest.fixture(scope="module")
def case():
    b, apix = 32, 5.0
    v = _blobs(b, 1)
    V = ab.Volume(b, torch.device("cpu"))
    V.set_real(torch.as_tensor(v))
    g = np.random.default_rng(5)
    n = 24
    i = np.arange(n) + 0.5                                      # views spread evenly over the sphere
    A = ab.euler_to_matrix(torch.as_tensor(np.degrees(np.pi * (3 - np.sqrt(5)) * i) % 360, dtype=torch.float32),
                           torch.as_tensor(np.degrees(np.arccos(1 - 2 * i / n)), dtype=torch.float32),
                           torch.as_tensor(g.uniform(0, 360, n), dtype=torch.float32))
    P = torch.fft.irfft2(V.project(A), s=(b, b), norm="forward").numpy()
    P += g.normal(size=P.shape).astype(np.float32) * P.std() * 0.3
    return v, apix, P


def test_spherical_average_is_radial():
    v = torch.as_tensor(_blobs(24, 3))
    s = mapcheck.spherical_average(v)
    assert torch.allclose(s[1:], s.flip(0)[:-1], atol=1e-5) and torch.allclose(s, s.transpose(0, 2), atol=1e-5)
    assert abs(float(s.sum() - v.sum())) / float(v.sum()) < 0.05


def test_without_radial_removes_a_disc():
    b = 32
    c = torch.arange(b, dtype=torch.float32) - b // 2
    disc = torch.exp(-(c[:, None] ** 2 + c[None] ** 2) / 50.0)[None]
    out = classviews._without_radial(disc)
    assert float(out.norm()) < 0.5        # (a radial image: its residual is below the normalisation floor)


def test_right_map_explains_its_classes(case):
    v, apix, P = case
    w = np.full(len(P), 100)
    right = mapcheck.explain_classes(v, apix, P, apix, w, None, dev="cpu", step_deg=8.0, psi_step_deg=8.0)
    wrong = mapcheck.explain_classes(_blobs(32, 2), apix, P, apix, w, None, dev="cpu", step_deg=8.0, psi_step_deg=8.0)
    ball = mapcheck.explain_classes(mapcheck.spherical_average(torch.as_tensor(v)).numpy(), apix, P, apix, w, None,
                                    dev="cpu", step_deg=8.0, psi_step_deg=8.0)
    assert right["kept_cc_nonradial"] > wrong["kept_cc_nonradial"] + 0.1
    assert right["kept_cc_nonradial"] > ball["kept_cc_nonradial"] + 0.2
    assert mapcheck.verdict(right) is None
    assert mapcheck.verdict(ball) is not None



def test_kept_weights_only_the_kept_classes(case):
    v, apix, P = case
    kept = np.zeros(len(P), bool)
    kept[:3] = True
    out = mapcheck.explain_classes(v, apix, P, apix, np.arange(1, len(P) + 1) * 10, kept, dev="cpu", step_deg=8.0,
                                   psi_step_deg=8.0)
    cc = np.asarray(out["cc_nonradial"])
    w = np.array([10, 20, 30])
    assert abs(out["kept_cc_nonradial"] - float((cc[:3] * w).sum() / w.sum())) < 1e-3



def test_kept_only_check_matches_the_full_one(case):
    """explain_kept compares only the kept classes: every kept_* number, the per-class values of the kept classes and
    the verdict equal the full check's (each class is matched on its own)."""
    v, apix, P = case
    pops = np.arange(1, len(P) + 1) * 10
    for kept_idx, vol in (([0, 3, 7, 11, 19], v), (list(range(0, 24, 2)), _blobs(32, 2))):   # right map, wrong map
        kept = np.zeros(len(P), bool)
        kept[kept_idx] = True
        full = mapcheck.explain_classes(vol, apix, P, apix, pops, kept, dev="cpu", step_deg=8.0, psi_step_deg=8.0)
        part = mapcheck.explain_kept(vol, apix, P, apix, pops, kept, dev="cpu", step_deg=8.0, psi_step_deg=8.0)
        assert part["classes"] == [i + 1 for i in kept_idx]
        for k in ("kept_cc", "kept_cc_sphere", "kept_cc_nonradial", "kept_gain", "poor_share_nonradial"):
            assert abs(part[k] - full[k]) < 1e-4, k
        # the stored record keeps the full check's layout: one entry per class, None where a class was not matched
        assert part["kept"] == full["kept"] and part["particles"] == full["particles"]
        for k in ("cc", "cc_nonradial", "cc_sphere", "gain", "rot", "tilt"):
            assert len(part[k]) == len(P), k
            assert all(part[k][i] is None for i in range(len(P)) if not kept[i]), k
            assert np.allclose([part[k][i] for i in kept_idx], np.asarray(full[k])[kept], atol=1e-4), k
        assert mapcheck.verdict(part) == mapcheck.verdict(full)


def test_for_job_checks_only_the_kept_classes(case, monkeypatch):
    """A job's check (for_job) matches the kept classes only, not every class of the Class2D."""
    from celeris import maputil
    v, apix, P = case
    seen = []
    real = mapcheck.explain_classes
    monkeypatch.setattr(mapcheck, "explain_classes", lambda vol, a, imgs, *x, **k: seen.append(len(imgs)) or
                        real(vol, a, imgs, *x, **dict(k, step_deg=20.0, psi_step_deg=30.0)))      # (coarse: fast)

    class C2:
        id, name = 5, "005_class2d"

        def find(self, name):
            return "classes.mrcs"

    class Table:
        def read(self, cols):
            return {"cls": np.repeat(np.arange(len(P)), 10)}

    class Prj:
        def table(self, job, name):
            return Table()

        def summary_of(self, job):
            return {"sym": "C1"}

    monkeypatch.setattr(mapcheck, "classes_of", lambda project, job: (C2(), [2, 5, 9]))
    monkeypatch.setattr(maputil, "read_mrc", lambda path: (P, apix))
    out = mapcheck.for_job(Prj(), object(), v, apix, log=lambda *a: None, dev="cpu", sym="C1")
    assert seen == [3] and out["classes"] == [2, 5, 9] and out["class2d"] == 5


def test_crowded_classes_are_measured_and_named(case):
    """Classes with neighbouring particles in the box (EMPIAR-10216's apoferritin in Live: a right map, map-model FSC
    0.5 2.06 A, read angular cc 0.43 and was called "may be wrong"): the share of the classes' angular structure
    outside the particle's radius is measured (kept_outside), the classes above OUTSIDE_NOTE are listed, and the
    warning says that this lowers the score of right and wrong maps alike, with that share; the verdict itself does
    not change."""
    v, apix, P = case
    b0, b = P.shape[-1], 2 * P.shape[-1]                       # the case's particle fills its box: boxes twice as big
    o = (b - b0) // 2
    v = np.pad(v, o)
    P = np.pad(P, ((0, 0), (o, o), (o, o)))
    w = np.full(len(P), 100)
    r = mapcheck.particle_radius_px(torch.as_tensor(v))
    assert 3 < r < 0.3 * b
    crowd = P + 0.8 * np.roll(P[::-1], int(round(0.4 * b)), -1)   # a neighbour beside each particle
    clean = mapcheck.explain_classes(v, apix, P, apix, w, None, dev="cpu", step_deg=8.0, psi_step_deg=8.0)
    busy = mapcheck.explain_classes(v, apix, crowd, apix, w, None, dev="cpu", step_deg=8.0, psi_step_deg=8.0)
    assert clean["kept_outside"] < mapcheck.OUTSIDE_NOTE < busy["kept_outside"]
    ball = mapcheck.explain_classes(mapcheck.spherical_average(torch.as_tensor(v)).numpy(), apix, crowd, apix, w,
                                    None, dev="cpu", step_deg=8.0, psi_step_deg=8.0)
    msg = mapcheck.verdict(ball)
    assert busy["crowded_classes"] and len(clean["crowded_classes"]) < len(busy["crowded_classes"]), (clean, busy)
    assert msg is not None and f"Here {100 * ball['kept_outside']:.0f} %" in msg and "right and wrong maps alike" in msg
    assert "most in classes " + ", ".join(str(c) for c in ball["crowded_classes"][:3]) in msg, msg
    assert "a wrong map reads low" in msg                      # (no reading is called fine for a right map)
    msg0 = mapcheck.verdict(dict(ball, kept_outside=0.05))
    assert msg0 is not None and "Here" not in msg0 and "alike" not in msg0 and "compares the shapes" in msg0


def _near_spherical(b=32, seed=5, n=12, bump=1.5):
    """A shell with weak angular structure (8 small bumps: its projections' angular part is 2.5 % of their power, 1.7 %
    above the 0.8 % its spherical average's projections show), its
    projections as clean classes, and the same classes crowded with two touching neighbours each plus noise - what a
    right map of a near-spherical particle meets in Live 2D classes (EMPIAR-10216 / 13508)."""
    c = np.arange(b) - b // 2
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    v = np.exp(-(r - 6.0) ** 2 / 2.0).astype(np.float32)
    for d in np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) / np.sqrt(3):
        p = 6.0 * d
        v += bump * np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * 1.2 ** 2)).astype(np.float32)
    V = ab.Volume(b, torch.device("cpu"))
    V.set_real(torch.as_tensor(v))
    g = np.random.default_rng(seed)
    i = np.arange(n) + 0.5
    A = ab.euler_to_matrix(torch.as_tensor(np.degrees(np.pi * (3 - np.sqrt(5)) * i) % 360, dtype=torch.float32),
                           torch.as_tensor(np.degrees(np.arccos(1 - 2 * i / n)), dtype=torch.float32),
                           torch.as_tensor(g.uniform(0, 360, n), dtype=torch.float32))
    P = torch.fft.irfft2(V.project(A), s=(b, b), norm="forward").numpy()
    disc = P.mean(0)
    C = P.copy()
    for k in range(n):
        for _ in range(2):
            a = g.uniform(0, 2 * np.pi)
            C[k] += np.roll(np.roll(disc, int(round(13 * np.sin(a))), 0), int(round(13 * np.cos(a))), 1)
    C += g.normal(size=C.shape).astype(np.float32) * P.std() * 0.3
    return v, P, C


def test_near_spherical_crowded_classes_are_not_measurable():
    """A right map of a near-spherical particle against crowded classes reads a low angular cc, as a wrong map would:
    the classes carry far more angular structure than any projection of the map, so even a right map is expected
    below CC_MIN (cc_expected = sqrt(ang_proj / ang_class)) - the check abstains instead of warning. Against clean
    classes the same map is measured and passes."""
    v, P, C = _near_spherical()
    w = np.full(len(P), 100)
    clean = mapcheck.explain_classes(v, 5.0, P, 5.0, w, None, dev="cpu", step_deg=10.0, psi_step_deg=10.0)
    assert clean["measurable"] and mapcheck.verdict(clean) is None and mapcheck.not_measurable(clean) is None
    crowded = mapcheck.explain_classes(v, 5.0, C, 5.0, w, None, dev="cpu", step_deg=10.0, psi_step_deg=10.0)
    assert crowded["kept_cc_nonradial"] < mapcheck.CC_MIN           # (the reading that warned before)
    assert crowded["kept_cc_expected"] < mapcheck.CC_MIN and crowded["measurable"] is False
    assert mapcheck.verdict(crowded) is None
    assert 0.004 < crowded["ang_floor"] < 0.012                        # (the grid's floor: a radial map's projections)
    assert crowded["ang_floor"] < crowded["ang_proj_median"] - crowded["ang_floor"] < 0.05   # little, above the floor
    assert not mapcheck.ball_like(crowded)
    assert mapcheck.not_measurable(crowded).startswith("the class check could not judge this map")


def test_expected_cc_and_the_abstain_rule():
    """cc_expected per class, its particle-weighted mean, and the verdict: a map whose projections have no angular
    structure beyond the grid's floor (a ball) is still judged; one with weak structure against much richer classes
    abstains."""
    e = mapcheck.expected_cc([0.02, 0.3, 0.2, 0.01], [0.5, 0.3, 0.1, 0.001])
    assert np.allclose(e, [0.2, 1.0, 1.0, 0.0])                     # (a class with no angular structure: 0)
    base = dict(cc=[0.3, 0.3], cc_sphere=[0.9, 0.9], cc_nonradial=[0.3, 0.3], cc_expected=[0.2, 0.25],
                ang_class=[0.5, 0.4], ang_proj=[0.02, 0.025])
    weak = mapcheck.summarise(dict(base, ang_proj_median=0.02), [10, 10])
    assert weak["measurable"] is False and abs(weak["kept_cc_expected"] - 0.225) < 1e-6
    assert mapcheck.verdict(weak) is None and "could not judge" in mapcheck.not_measurable(weak)
    ball = mapcheck.summarise(dict(base, ang_proj_median=0.0001), [10, 10])
    assert ball["measurable"] is True and mapcheck.verdict(ball) is not None
    floor = mapcheck.summarise(dict(base, ang_proj_median=0.009, ang_floor=0.008), [10, 10])   # at the grid's floor
    assert floor["measurable"] is True and mapcheck.verdict(floor) is not None
    # the margin is relative to the floor: structure no larger than the floor itself cannot be told from the grid's
    near = mapcheck.summarise(dict(base, ang_proj_median=0.015, ang_floor=0.008), [10, 10])
    assert mapcheck.ball_like(near) and near["measurable"] is True and mapcheck.verdict(near) is not None
    above = mapcheck.summarise(dict(base, ang_proj_median=0.02, ang_floor=0.008), [10, 10])
    assert above["measurable"] is False and mapcheck.verdict(above) is None
    rich = mapcheck.summarise(dict(base, cc_expected=[0.8, 0.7], ang_proj_median=0.2), [10, 10])
    assert rich["measurable"] is True and mapcheck.verdict(rich) is not None
    old = mapcheck.summarise({k: base[k] for k in ("cc", "cc_sphere", "cc_nonradial")}, [10, 10])
    assert "measurable" not in old and mapcheck.verdict(old) is not None    # records without the shares: as before


def test_featureless_classes_are_left_out_of_the_expectation():
    """A kept class with no angular structure (expected 0) says nothing about the map: it does not pull the
    particle-weighted expectation towards abstaining."""
    out = dict(cc=[0.8, 0.8], cc_sphere=[0.7, 0.7], cc_nonradial=[0.7, 0.0], cc_expected=[0.8, 0.0],
               ang_class=[0.2, 0.001], ang_proj=[0.13, 0.13], ang_proj_median=0.13, ang_floor=0.005)
    s = mapcheck.summarise(out, [10, 30])
    assert abs(s["kept_cc_expected"] - 0.8) < 1e-6 and s["measurable"] is True


def test_an_abstaining_check_is_a_note_on_the_job(monkeypatch):
    """jobs.class_check: a wrong-map verdict goes first in the warnings; an abstention goes in as a note
    (diagnostics.NOTE, shown at lower severity), never silent."""
    from celeris import diagnostics as dg
    from celeris import jobs

    class J:
        params = {}

        def find(self, name):
            return "map.mrc"
    from celeris import jobs_sources, jobs_class2d, jobs_initial, jobs_refine3d  # (split: patched where used)
    for _mod in (jobs, jobs_sources, jobs_class2d, jobs_initial, jobs_refine3d):
        monkeypatch.setattr(_mod, "read_mrc", lambda f: (np.zeros((4, 4, 4), np.float32), 1.0))
    monkeypatch.setattr(mapcheck, "for_job", lambda *a, **k: dict(measurable=False, not_measurable="the class check "
                                                                  "could not judge this map (x)"))
    summ = dict(warnings=["w1"])
    jobs.class_check(None, J(), summ, "map.mrc", log=lambda *a: None)
    assert summ["warnings"] == ["w1", dg.NOTE + "the class check could not judge this map (x)"]
    monkeypatch.setattr(mapcheck, "for_job", lambda *a, **k: dict(warning="the map may be wrong: x"))
    summ = dict(warnings=["w1"])
    jobs.class_check(None, J(), summ, "map.mrc", log=lambda *a: None)
    assert summ["warnings"] == ["the map may be wrong: x", "w1"] and not any(dg.is_note(w) for w in summ["warnings"])
