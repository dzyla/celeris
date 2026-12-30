# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HelicalScan (helscan.py, helscanjob.py), "Helical symmetry scan": candidate helical symmetries over a rise / twist /
point-group range, ranked by a leave-one-view-out score of the filament's 2D class averages. Synthetic helices of
Gaussian blobs (tests/test_helindex.py's projections, 12 noisy side views at random azimuths as the class averages,
48 px at 4 A): a C1 helix (12 A / 77.7 deg) and a C3 helix (12 A / 30 deg) rank first or tie with the best with the
ambiguity stated; the job on a filament Class2D's stored spectra holds "helix" only after the user chooses, and a
Refine3D made with it gets the chosen symmetry. CPU, ~1-2 min.

    pytest -q tests/test_helscan.py
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import fidelity_project as fp                      # noqa: E402
from test_helindex import _segments                 # noqa: E402

from celeris import helindexjob as hj               # noqa: E402
from celeris import helscan as hsc                  # noqa: E402
from celeris import helspectra as hs                # noqa: E402
from celeris import jobinputs, jobs, jobspec        # noqa: E402

UNIT = [(38, 0, 0), (30, 12, 6), (44, -8, -5), (24, -10, 3), (35, 5, -9)]   # (radius A, phi deg, z A)
BOX, APIX = 48, 4.0


def _classes(rise, twist, cn, n=12, noise=0.3, seed=1):
    a = _segments(rise, twist, cn, UNIT, n, BOX, APIX, 5.0, noise, seed=seed)
    r = np.hypot(*np.meshgrid(np.arange(BOX) - BOX // 2, np.arange(BOX) - BOX // 2))
    return a * np.clip((0.45 * BOX - r) / 3, 0, 1)


def _near(c, rise, twist, cn, dt=2.5):
    """Within about one step of the scan's grid: rise res / L (L = the ~150 A of the class averages left whole by the
    circular mask: 5 %), twist a few degrees."""
    return c["cn"] == cn and abs(c["rise_a"] - rise) <= 0.06 * rise and \
        abs(abs(c["twist_in_range"]) - abs(twist)) <= dt


def _truth_ok(cands, rise, twist, cn):
    """The truth ranks first, or ties with the best (paired over the classes) and the tie is stated."""
    hit = next((c for c in cands if _near(c, rise, twist, cn)), None)
    assert hit is not None, [(c["rank"], c["sym"], c["rise_a"], c["twist_deg"], c["score"]) for c in cands[:8]]
    assert hit["rank"] == 1 or hit["tie_with_best"], (hit, cands[0])
    return hit


def test_scan_c1():
    prep = hsc.prepare(_classes(12.0, 77.7, 1), np.arange(12, 0, -1) * 100.0, APIX, res_a=8.0)
    s = hsc.ScanSettings(rise_min_a=9, rise_max_a=15, twist_min_deg=60, twist_max_deg=100, point_group="C1")
    out = hsc.scan(prep, s, log=lambda *a: None)
    hit = _truth_ok(out["candidates"], 12.0, 77.7, 1)
    assert hit["rank"] == 1
    assert any("hand" in w for w in out["warnings"])
    # the hand: the score of twist and -twist is the same by construction
    sc = hsc.Scorer(prep)
    q = sc.score(np.array([12.0, 12.0]), np.array([77.7, -77.7]), 1)
    assert abs(q["score"][0] - q["score"][1]) < 1e-5


def test_the_score_does_not_depend_on_the_images_scale():
    """The correlation's denominator is sqrt(p1) sqrt(p2): images of a large scale (powers whose product is past
    float32) score as the same images at unit scale. sqrt(p1 p2) overflowed there and every score was 0."""
    prep = hsc.prepare(_classes(12.0, 77.7, 1, n=4), np.arange(4, 0, -1) * 100.0, APIX, res_a=8.0)
    rise, twist = np.array([12.0, 11.0, 13.5]), np.array([77.7, 70.0, 95.0])
    q = hsc.Scorer(prep).score(rise, twist, 1)
    big = hsc.Scorer(dict(prep, img=prep["img"] * np.float32(1e11))).score(rise, twist, 1)
    assert np.isfinite(big["score"]).all() and q["score"][0] > 0.2
    assert np.allclose(big["score"], q["score"], atol=2e-3)


def test_scan_c3_stated_point_group():
    prep = hsc.prepare(_classes(12.0, 30.0, 3), np.arange(12, 0, -1) * 100.0, APIX, res_a=8.0)
    s = hsc.ScanSettings(rise_min_a=9, rise_max_a=15, twist_min_deg=20, twist_max_deg=45, point_group="C3")
    out = hsc.scan(prep, s, log=lambda *a: None)
    assert {c["cn"] for c in out["candidates"]} == {3}        # the stated group alone
    with pytest.raises(ValueError, match="not searched"):
        hsc.scan(prep, hsc.ScanSettings(rise_min_a=9, rise_max_a=15, point_group="search"), log=lambda *a: None)
    _truth_ok(out["candidates"], 12.0, 30.0, 3)
    sc = hsc.Scorer(prep)                 # Cn against C1 at the truth: the point group is seen
    c3, c1 = sc.score(np.array([12.0]), np.array([30.0]), 3), sc.score(np.array([12.0]), np.array([30.0]), 1)
    assert c3["score"][0] > c1["score"][0] + 2 * c3["se"][0]


def test_order_shift_and_mask_rows():
    a = dict(cn=1, rise_a=12.0, pitch_a=55.6)
    b = dict(cn=1, rise_a=1.0 / (1.0 / 12.0 + 1.0 / 55.6), pitch_a=55.6)     # one Bessel order more per line
    assert hsc.order_shift(b, a) == 1 and hsc.order_shift(a, dict(a, cn=3)) == 0
    # the rows a circular mask leaves whole: every column inside the mask's spread over the classes
    cl = _classes(12.0, 77.7, 1, n=6, noise=0.5)
    held = hsc.rows_held(cl[:, :, BOX // 2 - 10: BOX // 2 + 11], 2.0)
    assert held is not None and 12 <= held <= 20, held


# ----------------------------------------------------------------------------------------------------- the job
RISE, TWIST = 12.0, 77.7


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    P = fp.build(tmp_path_factory.mktemp("hscan") / "prj")
    prj = P["prj"]
    n, k = 60, 12
    ex = prj.new_job("Extract", dict(picks=P["ex"].params["picks"], micrographs=P["ex"].params["micrographs"],
                                     box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=100.0, dark=True),
                     [P["ex"]], "fil")
    prj.table(ex, "particles").write(dict(uid=np.arange(n, dtype=np.int64), x_a=np.arange(n, dtype=np.float32) * 300,
                                          y_a=np.zeros(n, np.float32), psi_prior_deg=np.zeros(n, np.float32),
                                          filament_id=1 + np.arange(n) // 10), np.ones(n, np.uint32))
    prj.set_status(ex, "finished", dict(particles=n, box=BOX, apix=APIX, box_a=BOX * APIX))
    c2 = prj.new_job("Class2D", jobspec.params_of(jobs.Class2DSettings()) | dict(particles=ex.id, n_classes=k), [ex],
                     "fil")
    prj.table(c2, "particles").write(dict(uid=np.arange(n, dtype=np.int64), cls=(np.arange(n) % k).astype(np.int16)),
                                     np.ones(n, np.uint32))
    avg = _classes(RISE, TWIST, 1, n=k)
    ps = hs.spectra_of_images(avg, BOX, hs.PAD)
    res = hs._result("class2d", np.concatenate([ps.mean(0)[None], ps]), np.concatenate([ps.mean(0)[None], ps]),
                     np.concatenate([avg.mean(0)[None], avg]), [n] + [n // k] * k, APIX, BOX, hs.PAD,
                     list(range(k + 1)), [0.0] * (k + 1), job=c2.name)
    hs.save(c2.out(hs.FILE), res)
    prj.write_mrc(c2.out("classes.mrcs"), avg.astype(np.float32), APIX)
    prj.set_status(c2, "finished", dict(particles=n, classes=k))
    P.update(fex=ex, fc2=c2)
    return P


def test_job_proposes_then_the_user_chooses(P):
    prj = P["prj"]
    with pytest.raises(ValueError, match="Class2D/Select"):
        jobs.new_job(prj, "HelicalScan", {"segments": P["fex"].id}, {})
    j = jobs.new_job(prj, "HelicalScan", {"segments": P["fc2"].id},
                     dict(rise_min_a=9.0, rise_max_a=15.0, twist_min_deg=60.0, twist_max_deg=100.0, point_group="C1"))
    assert "helix" not in jobinputs.holds(prj, j)
    s = jobs.registry()["HelicalScan"].run(prj, j, log=lambda *a: None)
    j = prj.job(j.id)
    assert j.status == "finished" and s["classes"] == 12
    with open(j.find("helscan_candidates.json"), encoding="utf-8") as fh:
        doc = json.load(fh)
    hit = _truth_ok(doc["candidates"], RISE, TWIST, 1)
    assert hit["rank"] == 1 and s["candidates"][0]["rank"] == 1
    assert j.find("helscan_landscape.npz") and j.find(hs.FILE) and j.find("helscan_landscape.png")
    assert "not chosen" in jobs.registry()["HelicalScan"].key(prj.summary_of(j))
    assert "helix" not in jobinputs.holds(prj, j)                # nothing chosen: no symmetry held
    with pytest.raises(ValueError, match="choose a symmetry on"):
        jobs.new_job(prj, "Refine3D", {"particles": P["fex"].id, "helix": j.id})
    best = doc["candidates"][0]
    out = hj.choose(prj, j.id, best["rise_a"], best["twist_deg"], best["sym"], source=f"scan #{best['rank']}")
    assert not out["copied"] and "helix" in jobinputs.holds(prj, prj.job(j.id))
    assert hj.segment_particles(prj, prj.job(j.id)) == P["fex"].id
    assert jobs.registry()["HelicalScan"].key(prj.summary_of(j)).startswith("chosen")
    r = jobs.new_job(prj, "Refine3D", {"particles": P["fex"].id, "poses": "none", "helix": j.id},
                     dict(helical_start="lattice"))                 # (the page's "Refine3D (lattice start)")
    assert r.params["helical_rise_a"] == best["rise_a"] and r.params["helical_twist_deg"] == best["twist_deg"]
    prj.set_status(r, "cancelled")


def test_edge_settings_are_refused_before_the_scan_and_many_classes_prepare(tmp_path):
    """More than 100 classes of one size: none holds 1 % of the segments, the largest are scored (prepare failed on
    an empty set, 'cannot convert float NaN to integer'). n_keep 0 / max_scored 0 / a negative radius are refused
    when the job is made and before the scan scores (n_keep 0 failed in the last step, after the whole scan)."""
    a = _classes(12.0, 77.7, 1, n=2)
    big = np.concatenate([a] * 64)
    prep = hsc.prepare(big, np.full(128, 100.0), APIX, res_a=8.0, max_classes=4)
    assert prep["img"].shape[0] == 4
    prep = hsc.prepare(a, np.array([5.0, 3.0]), APIX, res_a=8.0)
    base = dict(rise_min_a=11, rise_max_a=13, twist_min_deg=70, twist_max_deg=85, point_group="C1")
    for bad in (dict(n_keep=0), dict(max_scored=0)):
        with pytest.raises(ValueError, match="at least 1"):
            hsc.scan(prep, hsc.ScanSettings(**base, **bad), log=lambda *x: None)
    with pytest.raises(ValueError, match="radius_a"):
        hsc.check_counts(20, 20000, -5.0)
    for bad in (-5.0, float("nan")):                 # where the scan is prepared: the value was clamped there
        with pytest.raises(ValueError, match="radius_a"):
            hsc.prepare(a, np.array([5.0, 3.0]), APIX, res_a=8.0, radius_a=bad)
    from celeris.helscanjob import HelicalScanSettings, helical_scan_job
    for bad, word in ((dict(n_keep=0), "n_keep"), (dict(max_scored=0), "max_scored"), (dict(radius_a=-1.0), "radius_a")):
        with pytest.raises(ValueError, match=word):
            helical_scan_job(None, 5, HelicalScanSettings(**bad))


def test_every_setting_of_the_index_and_the_scan_is_read():
    """A field of helindex.IndexSettings / helscan.ScanSettings that nothing reads never takes effect (res_a and
    n_train were such; Scorer took a cn_max it did not use): each is read as an attribute in its module."""
    import dataclasses
    import inspect
    import re
    from celeris import helindex as hi
    for mod, cls in ((hi, hi.IndexSettings), (hsc, hsc.ScanSettings)):
        src = inspect.getsource(mod)
        for f in dataclasses.fields(cls):
            assert re.search(rf"\bs\.{f.name}\b|getattr\(s, \"{f.name}\"", src), f"{cls.__name__}.{f.name} is never read"
    assert "cn_max" not in inspect.signature(hsc.Scorer.__init__).parameters
