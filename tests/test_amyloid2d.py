# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Amyloid initial model from 2D class averages (amyloid2d.py, AmyloidInitialModel). CPU, a few min.

    - a helix of a known asymmetric cross-section (an L of two ridges and a blob) is projected by abinitio's projector
      (the particle images' convention) at random azimuths, the projections taken as class averages: the cross-section
      comes back (best over in-plane rotations, shifts and the mirror image: the filament upside down), and the map's
      side views through that projector reproduce the class averages (side views cannot show the hand: the twist's
      sign is given, and helix_map's is checked below);
    - helix_map's twist has helical.py's sign (symmetry_cc at the twist it was made with vs the other sign);
    - the crossover, when not given, is found by the held-out score near the true one on classes made apart
      from the model's projector (discrete layers of atoms, each class a mean over +-4 deg of azimuth); the
      held-out half takes no part in the cross-section it is scored against;
    - the job on a synthetic Class2D (classes.mrcs + its particle table): map.mrc, cross_section.mrc, figures, the
      summary's crossover / twist / pseudo-2_1, the map a Refine3D reference input takes; a Select of classes, a
      Select by values (classes from its particles), the same class count at make and at run.

    pytest -q tests/test_amyloid2d.py
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from celeris import amyloid2d as am
from celeris import helical as hx
from celeris.engine import rot_grid

APIX, BOX = 8.0, 64
RISE, TWIST = 4.75, -1.1                      # crossover 777 A: classes of 512 A span 0.66 of it


def _section(n=BOX, apix=APIX):
    r = (np.arange(n) - n // 2) * apix
    y, x = np.meshgrid(r, r, indexing="ij")
    S = np.exp(-((y - 10) ** 2) / (2 * 7 ** 2)) * (np.abs(x) < 50)
    S += np.exp(-((x - 45) ** 2) / (2 * 7 ** 2)) * ((y > 10) & (y < 45))
    S += 1.5 * np.exp(-((x + 30) ** 2 + (y + 20) ** 2) / (2 * 8 ** 2))
    return S.astype(np.float32)


def _classes(K=10, noise=0.3, seed=1):
    from celeris.volproj import project_map
    S = _section()
    V = am.helix_map(S, APIX, TWIST, RISE, BOX, APIX, dev="cpu")
    rng = np.random.default_rng(seed)
    eul = np.stack([rng.uniform(0, 360, K), np.full(K, 90.0), rng.uniform(-2, 2, K) + 180.0 * rng.integers(0, 2, K)], 1)
    ims = project_map(V, eul, APIX, dev="cpu")
    ims = ims + rng.normal(0, noise * float(ims.std()), ims.shape).astype(np.float32)
    return S, ims


def _match(a, b):
    """max over in-plane rotations and shifts of the normalised correlation of a turned with b."""
    A = torch.as_tensor(np.ascontiguousarray(a))
    n = A.shape[-1]
    ang = torch.arange(0, 360, 1.0)
    r = F.grid_sample(A[None, None].expand(len(ang), 1, n, n), rot_grid(ang, n, n), align_corners=False)[:, 0]
    B = torch.as_tensor(np.ascontiguousarray(b))
    r = r - r.mean((1, 2), keepdim=True)
    B = B - B.mean()
    c = torch.fft.irfft2(torch.fft.rfft2(r) * torch.fft.rfft2(B).conj()[None], s=(n, n))
    return float((c.flatten(1).max(1).values / (r.flatten(1).norm(dim=1) * B.norm())).max())


def _crop(S, n_s, res):
    t = am._lowpass2(torch.as_tensor(S), APIX, res).numpy()
    c = S.shape[0] // 2
    return t[c - n_s // 2:c - n_s // 2 + n_s, c - n_s // 2:c - n_s // 2 + n_s]


SETTINGS = dict(diameter_a=140.0, seeds=3, n_iter=14, res_a=16.0, res_start_a=24.0, shift_a=16.0)


@pytest.fixture(scope="module")
def data():
    return _classes()


def _discrete_classes(K=10, noise=0.4, seed=3):
    """Class averages made apart from the model: a filament of discrete layers (Gaussian atoms along the L and the
    blob of _section, one layer per rise, turned by the twist: helical.helix_points / points_to_map, not helix_map),
    each class the mean of 5 side views over +-4 deg of azimuth (a class mixes neighbouring views), with noise."""
    from celeris.volproj import project_map
    t = np.arange(-50.0, 50.1, 3.5)
    unit = [(x, 10.0, 0.0) for x in t] + [(45.0, y, 0.0) for y in np.arange(13.5, 45.0, 3.5)]
    unit += [(-30.0 + dx, -20.0 + dy, 0.0) for dx in (-3.0, 0.0, 3.0) for dy in (-3.0, 0.0, 3.0)]
    half = 0.5 * BOX * APIX
    pts = hx.helix_points(RISE, TWIST, np.asarray(unit), (-half, half))
    V = hx.points_to_map(pts, BOX, APIX, sigma_a=5.0, dev="cpu").numpy()
    rng = np.random.default_rng(seed)
    ims = []
    for _ in range(K):
        r0, psi = rng.uniform(0, 360), rng.uniform(-2, 2) + 180.0 * rng.integers(0, 2)
        eul = np.stack([r0 + np.linspace(-4, 4, 5), np.full(5, 90.0), np.full(5, psi)], 1)
        ims.append(project_map(V, eul, APIX, dev="cpu").mean(0))
    ims = np.stack(ims)
    return ims + rng.normal(0, noise * float(ims.std()), ims.shape).astype(np.float32)


def test_cross_section_back_and_the_map_explains_the_classes(data):
    from celeris.volproj import project_map
    S, ims = data
    turned, _ = am.straighten(ims, np.ones(len(ims)))
    r = am.initial_model(turned, np.ones(len(ims)), APIX,
                         am.AmyloidSettings(crossover_a=180 * RISE / abs(TWIST), **SETTINGS), dev="cpu", log=None)
    t = _crop(S, r["n_s"], 16.0)
    # (S, twist) and (S mirrored, twist) are one filament turned upside down: either may come back
    assert max(_match(r["section"], t), _match(r["section"], t[::-1])) > 0.85
    assert r["twist_deg"] == pytest.approx(TWIST, abs=1e-3) and r["score"] > 0.8
    # the map through the particles' projector: every class average is one of its side views
    V = am.helix_map(r["section"], APIX, r["twist_deg"], RISE, BOX, APIX, dev="cpu")
    rot = np.arange(0, 360, 4.0)
    eul = np.concatenate([np.stack([rot, np.full_like(rot, 90.0), np.full_like(rot, p)], 1) for p in (0.0, 180.0)])
    P = torch.as_tensor(project_map(V, eul, APIX, lowpass_a=16.0, dev="cpu"))
    X = am._lowpass2(torch.as_tensor(ims), APIX, 16.0)
    P, X = P - P.mean((1, 2), keepdim=True), X - X.mean((1, 2), keepdim=True)
    c = torch.fft.irfft2(torch.fft.rfft2(X)[:, None] * torch.fft.rfft2(P).conj()[None], s=(BOX, BOX))
    cc = c.flatten(2).max(2).values / (X.flatten(1).norm(dim=1)[:, None] * P.flatten(1).norm(dim=1)[None])
    assert float(cc.max(1).values.median()) > 0.85, cc.max(1).values
    # and at the poses the fit gave each class (azimuth, way round, shift): the predicted crossover image is the class
    pred = am.predicted_images(r["section"], r, r["rows"].shape[1])
    c = r["rows"].shape[-1] // 2
    cls = torch.as_tensor(r["rows"][:, :, c - r["n_s"] // 2:c - r["n_s"] // 2 + r["n_s"]].copy())
    cls = am._lowpass2(cls, APIX, 16.0)
    pr = torch.as_tensor(pred)
    m = cls.var(-1) > 0.1 * cls.var(-1).median()                 # rows inside the class mask
    a = (cls - cls.mean(-1, keepdim=True)) * m[..., None]
    b = (pr - pr.mean(-1, keepdim=True)) * m[..., None]
    fit = (a * b).sum((1, 2)) / (a.flatten(1).norm(dim=1) * b.flatten(1).norm(dim=1))
    assert float(fit.median()) > 0.8, fit


def test_turn_shift_and_empty_rows():
    x = torch.arange(6 * 8, dtype=torch.float32).view(6, 8)
    t = am.turn180(x)
    assert t[3, 4] == x[3, 4] and t[3 + 1, 4 + 2] == x[3 - 1, 4 - 2]      # about (L // 2, n // 2)
    assert torch.equal(am.turn180(t), x)
    # a shift wider than half the crop is clamped, and a negative shift decodes as negative
    # (two columns, not one: a single column matches the 180-degree turn equally well - way 1, shift +5 - and which of
    # the two exact ties won depended on the FFT's rounding: way 1 on a 64-bit ARM CPU)
    rows = np.zeros((1, 8, 16), np.float32)
    rows[0, :, 3], rows[0, :, 4] = 1.0, 0.5                       # 5 px left of the centre column (8)
    cl = am.Classes(rows, 1.0, np.ones(1), 16, 0.0, torch.device("cpu"))
    cl.at(0.0)
    Tab = torch.zeros(360, 16)
    Tab[:, 8], Tab[:, 9] = 1.0, 0.5
    out = am._align(cl, Tab, 0.0, 1.0, 40)
    assert out["shift"][0] == -5 and out["way"][0] == 0
    # no row with any weight: an empty cross-section, not a crash
    S = am.reconstruct(torch.zeros(360, 16), torch.zeros(360), 1.0, torch.ones(16, 16), 0.02)
    assert S.shape == (16, 16) and float(S.abs().sum()) == 0.0


def test_twist_sign_is_helical_py_s():
    V = am.helix_map(_section(48, 4.0), 4.0, -3.0, RISE, 48, 4.0, dev="cpu")
    right, other = hx.symmetry_cc(V, 4.0, RISE, -3.0), hx.symmetry_cc(V, 4.0, RISE, 3.0)
    assert right > 0.98 and right > other + 0.2, (right, other)
    assert am.pseudo_21(4.74, -1.1) == dict(rise_a=2.37, twist_deg=179.45)


def test_crossover_searched_on_independent_classes():
    """The held-out search on classes the model's own projector did not make (discrete layers, azimuth-averaged):
    each half of the classes fitted alone, the other half scored against it, with the same random starts at every
    crossover; the spread over starts is reported."""
    ims = _discrete_classes()
    turned, _ = am.straighten(ims, np.ones(len(ims)))
    s = am.AmyloidSettings(crossover_min_a=550, crossover_max_a=1050, crossover_step_a=125, search_seeds=2,
                           **dict(SETTINGS, seeds=2, n_iter=10))
    r = am.initial_model(turned, np.ones(len(ims)), APIX, s, dev="cpu", log=None)
    true = 180 * RISE / abs(TWIST)
    assert abs(r["crossover_a"] - true) < 0.12 * true, (r["crossover_a"], r["search"])
    assert r["twist_deg"] < 0 and r["search_sd"] is not None
    assert all(len(q["per_seed"]) == 2 for q in r["search"])


def test_figure_shows_each_class_at_its_fitted_tilt(data):
    """The class shown beside the model's image (crossover.png, classes_vs_model.npz "observed") is the class in the
    frame the fit compared it in: turned by its fitted tilt as Classes.at turns it (way 0, before the crop and the
    row normalisation)."""
    turned, _ = am.straighten(data[1][:3], np.ones(3))
    rows = am.class_rows(turned)
    cl = am.Classes(rows, APIX, np.ones(3), rows.shape[-1], 3.0, torch.device("cpu"))
    cl.at(0.0)
    for t in (-3.0, 2.0):
        ti = int(np.flatnonzero(cl.tilts.numpy() == t)[0])
        obs = am.fitted_rows(rows, [t] * 3)
        for k in range(3):
            v, rw = cl.v[k, 0, ti].numpy(), cl.rw[k, 0, ti].numpy() > 0
            o = obs[k][rw] - obs[k][rw].mean(-1, keepdims=True)
            assert np.corrcoef(o.ravel(), v[rw].ravel())[0, 1] > 0.999
            plain = rows[k][rw] - rows[k][rw].mean(-1, keepdims=True)
            assert np.corrcoef(plain.ravel(), v[rw].ravel())[0, 1] < np.corrcoef(o.ravel(), v[rw].ravel())[0, 1]


def test_held_out_is_held_out():
    """A held-out half's own classes never enter the cross-section it is scored against: changing them changes
    nothing in the other half's fit, and the same starts give the same score (common random numbers)."""
    ims = _classes(K=8, seed=5)[1]
    turned, _ = am.straighten(ims, np.ones(len(ims)))
    rows = am.class_rows(turned)
    s = am.AmyloidSettings(diameter_a=140.0, n_iter=6, res_a=16.0, res_start_a=24.0, shift_a=16.0)
    om = am.omega_of(777.0, -1.0)
    cl = am.Classes(rows, APIX, np.ones(len(rows)), 22, 0.0, torch.device("cpu"))
    a = am.held_out_score(cl, om, s, 16.0, seeds=2, n_iter=6)
    assert am.held_out_score(cl, om, s, 16.0, seeds=2, n_iter=6) == a      # same starts, same score
    h0, h1 = am.halves_of(np.ones(len(rows)))
    fit1 = am.fit_model(cl, om, s, np.random.default_rng([0, 0]), 16.0, 6, ks=h1)
    rows2 = rows.copy()
    rows2[h0] = np.random.default_rng(9).normal(size=rows2[h0].shape)     # the other half replaced by noise
    cl2 = am.Classes(rows2, APIX, np.ones(len(rows)), 22, 0.0, torch.device("cpu"))
    fit2 = am.fit_model(cl2, om, s, np.random.default_rng([0, 0]), 16.0, 6, ks=h1)
    assert torch.allclose(fit1["section"], fit2["section"], atol=1e-5)


def _class2d(prj, ims, pops):
    K = len(ims)
    cj = prj.new_job("Class2D", dict(n_classes=K, helical_tube_a=140.0), [], "fil")
    lab = np.repeat(np.arange(K), pops)
    prj.table(cj, "particles").write(dict(uid=np.arange(len(lab)), cls=lab.astype(np.int16),
                                          psi=np.zeros(len(lab), np.float32)), np.zeros(len(lab), int))
    prj.write_mrc(cj.out("classes.mrcs"), ims.astype(np.float32), APIX)
    prj.set_status(cj, "finished", dict(particles=len(lab), classes=K))
    return cj


def test_job_writes_the_map_a_refinement_takes(data, tmp_path):
    from celeris import jobinputs as ji
    from celeris import jobs
    from celeris.project import Project
    S, ims = data
    prj = Project(str(tmp_path / "p"))
    pops = np.array([40, 35, 30, 30, 25, 25, 20, 20, 15, 3])
    cj = _class2d(prj, ims, pops)
    j = jobs.new_job(prj, "AmyloidInitialModel", {"class2d": cj.id},
                     dict(crossover_a=777.0, map_box=48, map_apix=10.0, **dict(SETTINGS, seeds=2, n_iter=10)))
    am.run_amyloid(prj, j, log=lambda *a: None)
    j = prj.job(j.id)
    s = prj.summary_of(j)
    assert s["classes_used"] == 8                       # the classes of 15 and 3 particles left out (min_particles 20)
    assert s["twist_deg"] == pytest.approx(-180 * 4.75 / 777.0, abs=1e-3)
    assert s["pseudo_21"]["twist_deg"] == pytest.approx(180 + 0.5 * s["twist_deg"], abs=1e-3)
    assert s["refine"]["helical_rise_a"] == 4.75 and s["score"] > 0.7
    from celeris.maputil import read_mrc
    v, a = read_mrc(j.find("map.mrc"))
    assert v.shape == (48, 48, 48) and a == pytest.approx(10.0)
    assert hx.symmetry_cc(v, a, 4.75, s["twist_deg"]) > hx.symmetry_cc(v, a, 4.75, -s["twist_deg"])
    assert j.find("crossover.png") and j.find("cross_section.mrc")
    cvm = np.load(j.find("classes_vs_model.npz"))
    assert cvm["observed"].shape == cvm["rows"].shape and cvm["predicted"].shape[:2] == cvm["rows"].shape[:2]
    assert "map" in ji.holds(prj, j)
    # the fitted 2D classes are not output maps: one row in the report's final results, no class table
    from celeris import report
    from celeris.project import class_table
    md = report.methods_markdown(prj, [j], [j.id], {}, [], report.table1(prj, [j.id], {}))
    rows = [x for x in md.splitlines() if x.startswith(f"| {j.name}")]
    assert len(rows) == 1 and " class " not in rows[0], rows
    assert class_table(s) == [] and len(s["class_fits"]) == 8
    assert class_table(dict(classes=s["class_fits"])) == []              # (a job made before class_fits)
    # a Select of some classes: only those
    uid = np.arange(int(pops.sum()))
    lab = np.repeat(np.arange(len(pops)), pops)

    def select(label, uids, **params):
        sj = prj.new_job("Select", dict(source=cj.id, **params), [cj], label)
        prj.table(sj, "particles").write(dict(uid=uids), np.zeros(len(uids), int))
        prj.set_status(sj, "finished", dict(particles=len(uids)))
        return sj
    sel = select("sel4", uid[lab < 4], classes=[1, 2, 3, 4])
    j2 = jobs.new_job(prj, "AmyloidInitialModel", {"class2d": sel.id},
                      dict(crossover_a=777.0, **dict(SETTINGS, seeds=1, n_iter=6)))
    am.run_amyloid(prj, j2, log=lambda *a: None)
    assert prj.summary_of(prj.job(j2.id))["classes_used"] == 4
    # a Select that names no classes (by values, a MapScore keep): the classes its particles fall in, counted over
    # them - 30 of class 3's particles and all of classes 1, 2, 4 and 5; class 3 left out (< min_particles 20 of them)
    byval = select("byvalue", uid[(lab < 5) & ~((lab == 2) & (np.arange(len(lab)) % 3 != 0))])
    _, chosen, _, pv, _, note = am._classes_of(prj, byval.id)
    assert chosen == [] and "names no classes" in note and pv[2] == 10 and pv[0] == 40 and pv[5:].sum() == 0
    assert am.classes_used(chosen, pv, 20) == [0, 1, 3, 4]
    with pytest.raises(ValueError, match="4 classes, 3 here"):      # make counts as the run does: 3 classes > 20 ...
        jobs.new_job(prj, "AmyloidInitialModel", {"class2d": select("byvalue3", uid[lab < 3]).id}, {})
    with pytest.raises(ValueError, match="none of"):                # ... and particles outside the classification
        jobs.new_job(prj, "AmyloidInitialModel", {"class2d": select("outside", np.array([10 ** 9])).id},
                     dict(crossover_a=777.0))
    # chosen classes are honoured whatever their size (class 10 holds 3): four classes, so the search may run
    j4 = jobs.new_job(prj, "AmyloidInitialModel", {"class2d": cj.id}, dict(use_classes=(1, 2, 3, 10)))
    assert list(prj.job(j4.id).params["use_classes"]) == [1, 2, 3, 10]
    with pytest.raises(ValueError):
        jobs.new_job(prj, "AmyloidInitialModel", {"class2d": cj.id}, dict(use_classes=(12,)))
    j3 = jobs.new_job(prj, "AmyloidInitialModel", {"class2d": cj.id}, dict(use_classes=(2, 5), crossover_a=777.0))
    assert list(prj.job(j3.id).params["use_classes"]) == [2, 5]          # (kept: not a poses input's class setting)
    with pytest.raises(ValueError):                      # a search needs >= 4 classes for its two halves
        jobs.new_job(prj, "AmyloidInitialModel", {"class2d": cj.id}, dict(use_classes=(2, 5)))
