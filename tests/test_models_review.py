# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Model jobs (FitModel, RefineModel, ModelValidate, ModelMap, ModelFromSequence, PlaceMolecules): regression
checks - a crash or a silent result where the job now refuses with a reason or says what happened. Small
synthetic models and maps on the CPU (a few seconds each).

    pytest -q tests/test_models_review.py
"""
import os

import numpy as np
import pytest
import torch

from celeris import modelfit as mf
from celeris import modelval as mv


def _globule(n_res=120, seed=0, rad=14.0, chain="A"):
    """A compact random C-alpha walk with backbone atoms around each C-alpha (as tests/test_modelfit.py's)."""
    rng = np.random.default_rng(seed)
    ca, fails = [np.zeros(3)], 0
    while len(ca) < n_res:
        d = rng.normal(size=3)
        p = ca[-1] + 3.8 * d / np.linalg.norm(d)
        if np.linalg.norm(p) < rad and (len(ca) < 2 or np.min(np.linalg.norm(np.array(ca[:-1]) - p, axis=1)) > 4.0):
            ca.append(p)
            fails = 0
        else:
            fails += 1
            if fails > 200:
                del ca[-5:]
                ca, fails = ca or [np.zeros(3)], 0
    xyz, el, nm, rs = [], [], [], []
    for i, p in enumerate(ca):
        for a, e in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C")):
            off = np.zeros(3) if a == "CA" else rng.normal(size=3)
            if a != "CA":
                off = 1.5 * off / np.linalg.norm(off)
            xyz += [p + off]
            el.append(e)
            nm.append(a)
            rs.append(str(i + 1))
    n = len(xyz)
    return mv.Model(xyz=np.array(xyz), element=np.array(el), b=np.full(n, 30.0, np.float32), occ=np.ones(n, np.float32),
                    name=np.array(nm), resname=np.array(["ALA"] * n), chain=np.array([chain] * n),
                    resseq=np.array(rs), het=np.zeros(n, bool))


N, APIX, RES = 56, 2.0, 6.0


@pytest.fixture(scope="module")
def small():
    m = _globule()
    c = m.xyz.mean(0)
    truth = mv.moved(m, np.eye(3), (N // 2) * APIX - c)
    v = mf.lowpass(mv.model_map(truth, N, APIX), APIX, RES)
    g = torch.Generator(device=v.device).manual_seed(1)
    vol = (v + 0.3 * v.std() * torch.randn(v.shape, generator=g, device=v.device)).cpu().numpy()
    return dict(m=m, vol=vol)


def test_fit_with_an_empty_region_mask_is_refused(small):
    """FitModel `region` = a mask with no voxel above 0.5 (an empty Create mask job, or one on another grid): every
    position is masked out of the search. It ended in numpy's 'need at least one array to stack'; now the job says
    the region keeps nothing to search."""
    with pytest.raises(ValueError, match="region mask keeps no voxel"):
        mf.fit_model(small["m"], small["vol"], APIX, resolution_a=RES, region=np.zeros_like(small["vol"]),
                     log=lambda *a: None)


def test_fit_without_a_positive_placement_is_refused(small, monkeypatch):
    """When no placement of either hand keeps a correlation that FINAL_RANGE x its hand's best can keep (a negative
    best: 0.9 x -0.2 = -0.18 > -0.2 drops the best itself), the final list was empty and finals[0] raised IndexError;
    now the job refuses with the reason."""
    real = mf.refine

    def negative(L, R, T, *a, **k):
        R2, T2, cc, s = real(L, R, T, *a, **k)
        return R2, T2, -np.abs(np.asarray(cc)) - 0.1, s
    monkeypatch.setattr(mf, "refine", negative)
    with pytest.raises(ValueError, match="no placement correlates positively"):
        mf.fit_model(small["m"], small["vol"], APIX, resolution_a=RES, log=lambda *a: None)


def test_fit_refusal_does_not_blame_a_full_region_mask(small):
    """A constant map with an all-ones region mask gives no search peak: the refusal said the mask keeps no
    voxel and told the user to replace it. It now says no candidate was found inside the mask."""
    flat = np.ones_like(small["vol"])
    with pytest.raises(ValueError) as e:
        mf.fit_model(small["m"], flat, APIX, resolution_a=RES, region=np.ones_like(flat), log=lambda *a: None)
    assert "keeps no voxel" not in str(e.value) and "no candidate placement inside the region mask" in str(e.value)


def test_local_fit_refusal_names_the_one_hand_it_scored(small, monkeypatch):
    """Search local with no positive placement scores only the map's hand: the refusal said "in either
    hand"."""
    real = mf.refine

    def negative(L, R, T, *a, **k):
        R2, T2, cc, s = real(L, R, T, *a, **k)
        return R2, T2, -np.abs(np.asarray(cc)) - 0.1, s
    monkeypatch.setattr(mf, "refine", negative)
    c = small["m"].xyz.mean(0)
    placed = mv.moved(small["m"], np.eye(3), (N // 2) * APIX - c)
    with pytest.raises(ValueError, match="no placement correlates positively") as e:
        mf.fit_model(placed, small["vol"], APIX, resolution_a=RES, search="local", log=lambda *a: None)
    assert "either hand" not in str(e.value) and "in the map's hand" in str(e.value), str(e.value)


# --------------------------------------------------------------------------------------------- ModelValidate / RefineModel
def _model_project(tmp_path):
    """A project with a protein fragment, its map with two half maps (a finished Refine3D) and the model file in the
    map's frame: (project, map job, model path, map)."""
    from celeris.maputil import write_mrc
    from celeris.project import Project
    from test_modelrefine import APIX as A, RES as R, frag, synth
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    mv.write_cif(p.abs("start.cif"), y)
    g = np.random.default_rng(5)
    hj = p.new_job("Refine3D", dict(sym="C1"), [], "halves")
    for nm, a in (("map.mrc", v), ("map_nomask.mrc", v),
                  ("half1_unfil.mrc", (v + 0.3 * v.std() * g.normal(size=v.shape)).astype(np.float32)),
                  ("half2_unfil.mrc", (v + 0.3 * v.std() * g.normal(size=v.shape)).astype(np.float32))):
        write_mrc(hj.out(nm), a, A)
    p.set_status(hj, "finished", dict(resolution_a=R, box=v.shape[0], apix=A))
    return p, hj, p.abs("start.cif"), v


def test_validate_compare_with_a_job_without_a_report_says_so(tmp_path):
    """ModelValidate `compare` = a finished fit made with Full report off (fitted.cif, no report.json): the input is
    accepted, and the comparison was skipped without a word. Now the summary's warnings and its compare entry say
    there was nothing to compare with."""
    import shutil
    from celeris import jobs
    from test_modelrefine import SILENT
    p, hj, start, _ = _model_project(tmp_path)
    fit = p.new_job("FitModel", dict(map=hj.id), [hj], "fit_noreport")
    shutil.copyfile(start, fit.out("fitted.cif"))
    p.set_status(fit, "finished", dict(atoms=1))
    vj = jobs.new_job(p, "ModelValidate", {"map": hj.id, "compare": fit.id}, dict(model="start.cif", q_scores=False,
                                                                                  geometry=False))
    s = jobs.registry()["ModelValidate"].run(p, vj, log=SILENT)
    assert s["compare"] == dict(job=fit.name, missing="report.json"), s.get("compare")
    assert any("has no model report" in w and fit.name in w for w in s["warnings"]), s["warnings"]
    assert not os.path.exists(os.path.join(p.job(vj.id).path, "compare.json"))


def test_model_map_without_a_filter_says_its_resolution_is_stated(tmp_path):
    """ModelMap filter none: the map is not low-passed (5 A and 9 A give the same voxels), but the summary named its
    resolution's source "model map (low-pass)". The resolution stays recorded (jobs taking the map read it); its
    source now says it was stated and not applied. The cosine filter's summary is unchanged."""
    from celeris import jobs
    from celeris.maputil import read_mrc
    from celeris.project import Project
    from test_modelrefine import SILENT, frag
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    mv.write_cif(p.abs("m.cif"), mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D"))))
    out = {}
    for f, r in (("none", 5.0), ("none", 9.0), ("cosine", 5.0)):
        j = jobs.new_job(p, "ModelMap", {}, dict(model="m.cif", filter=f, resolution_a=r, apix=1.5, box=48))
        s = jobs.registry()["ModelMap"].run(p, j, log=SILENT)
        out[(f, r)] = (s, read_mrc(p.job(j.id).find("map.mrc"))[0])
    (s5, v5), (s9, v9), (sc, _) = out[("none", 5.0)], out[("none", 9.0)], out[("cosine", 5.0)]
    assert np.allclose(v5, v9, rtol=1e-5, atol=1e-6 * float(np.abs(v5).max()))   # (GPU sums: same map, not same bits)
    assert s5["resolution_a"] == 5.0 and s9["resolution_a"] == 9.0
    assert "not low-passed" in s5["resolution_source"] and "not low-passed" in s9["resolution_source"]
    assert sc["resolution_source"] == "model map (low-pass)"


# --------------------------------------------------------------------------------------------- FitModel: Fit ticked
# --------------------------------------------------------------------------------------------- Next after a model job
def test_next_after_a_model_job_keeps_the_map_class(tmp_path):
    """A fit / refinement in class 2 of a classification whose largest class is 1 (params map = the job, cls = 2): the
    Next suggestions (Refine model in map, Map vs model) named the map job alone, so the job made from them took the
    largest class's map. They now carry cls; a model job in the largest class (cls 0) suggests as before."""
    from celeris import jobs
    from celeris.jobinputs import suggest_next
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    c3 = p.new_job("Class3D", dict(sym="C1"), [], "c3")
    p.set_status(c3, "finished", dict(classes=2, class_table=[dict(cls=1, particles=900), dict(cls=2, particles=100)]))
    for t in ("FitModel", "ModelFromSequence", "RefineModel"):
        mj = p.new_job(t, dict(map=c3.id, cls=2, model="m.cif"), [c3], f"{t.lower()}_cls2")
        with open(mj.out("fitted.cif"), "w", encoding="utf-8") as f:
            f.write("data_x\n")
        p.set_status(mj, "finished", dict(atoms=1))
        got = {x["type"]: x for x in suggest_next(p, mj.id, limit=20)}
        for nt in (("ModelValidate",) if t == "RefineModel" else ("RefineModel", "ModelValidate")):
            assert got[nt]["settings"].get("cls") == 2, (t, nt, got[nt])
        made = jobs.new_job(p, "ModelValidate", got["ModelValidate"]["inputs"], got["ModelValidate"]["settings"])
        assert int(made.params["cls"]) == 2 and int(made.params["map"]) == c3.id
    plain = p.new_job("FitModel", dict(map=c3.id, cls=0, model="m.cif"), [c3], "fit_largest")
    p.set_status(plain, "finished", dict(atoms=1))
    got = {x["type"]: x for x in suggest_next(p, plain.id, limit=20)}
    assert "cls" not in got["RefineModel"]["settings"] and "cls" not in got["ModelValidate"]["settings"]


def test_the_search_max_filter_equals_max_pool3d():
    """The global search's local maxima: the CPU's separable max filter gives max_pool3d's values bit for bit (ties,
    kernels wider than the map, negative floors)."""
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(0)
    for n, k in ((17, 3), (16, 5), (9, 7), (3, 7), (2, 5), (12, 1)):
        x = torch.round(4 * torch.randn(2, n, n, n, generator=g)) / 4          # many ties
        x[0, 0, 0, 0] = -2.0
        want = F.max_pool3d(x[:, None], k, 1, k // 2)[:, 0]
        got = mf._max_filter3(x, k)
        assert torch.equal(got, want), (n, k)


def test_helical_operators_start_with_the_identity_and_the_point_group():
    """A helical map's operators: fit_model reads the first as the placement itself and the next n - 1 as the point
    group's mates. They were ordered from the lowest screw copy, so the best placement was labelled a symmetry mate of
    itself (one mate too many in the summary) and the "mates" refined were screw copies outside the box."""
    n, apix = 128, 1.5
    for sym in ("C1", "C2", "D2"):
        pg = mf._symmetry(sym, None, n, apix)
        ops = mf._symmetry(sym, (4.8, -1.2), n, apix)
        assert np.allclose(ops[0][0], np.eye(3)) and np.allclose(ops[0][1], 0)
        assert sum(np.allclose(S, np.eye(3)) and np.allclose(t, 0) for S, t in ops) == 1
        for (S, t), (S0, _) in zip(ops[:len(pg)], pg):
            assert np.allclose(t, 0) and np.allclose(S, S0)
        kmax = int(np.ceil(n * apix / 4.8))
        assert len(ops) == len(pg) * (2 * kmax + 1)
        assert all(abs(t[2]) > 0 for _, t in ops[len(pg):])


def test_copies_on_a_related_chains_density_are_named_and_the_fit_is_not_unique():
    """A complex of two chains of the same fold (two copies each): copies auto with one of them as the model also takes
    the other chain's sites, well above the noise. Those copies are kept and named in a warning with their scores,
    and the fit is not read "unique"; the two true copies are not named."""
    from dataclasses import replace

    def rot(seed):
        q = np.random.default_rng(seed).normal(size=4)
        return mf.quat_to_matrix(torch.as_tensor(q[None])).numpy()[0]

    m = mv.read_pdb(os.path.join(os.path.dirname(__file__), "data", "frag_protein.pdb"))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    m = replace(m, xyz=m.xyz - m.xyz.mean(0))
    v = mv.subset(m, np.isin(m.name.astype(str), ("N", "CA", "C", "O", "CB")))      # the related chain: the fold,
    v = replace(v, xyz=v.xyz + 1.5 * np.sin(v.xyz[:, [1, 2, 0]] / 6.0))             # distorted, side chains cut
    sites = [(rot(1), (-20, -14, -8)), (rot(2), (18, 15, 6)), (rot(3), (16, -18, 12)), (rot(4), (-17, 17, -12))]
    parts = [replace(q, xyz=q.xyz @ R.T + np.array(t, float), chain=np.full(len(q.xyz), c).astype(q.chain.dtype))
             for (R, t), q, c in zip(sites, (m, m, v, v), "ABCD")]
    n, apix, res = 56, 1.6, 4.0
    origin = (-(n // 2) * apix,) * 3
    # (model_map / lowpass give the map on the GPU when there is one; the noise is drawn on the CPU)
    vol = mf.lowpass(mv.model_map(mf._concat(parts), n, apix, origin_a=origin), apix, res).cpu()
    vol = (vol + 0.3 * vol.std() * torch.randn(vol.shape, generator=torch.Generator().manual_seed(1))).numpy()
    r = mf.fit_model(replace(m, xyz=m.xyz @ rot(9).T + 40.0), vol, apix, res, origin_a=origin, check_hand=False,
                     copies="auto", log=lambda s: None)
    cps = r["copies"]
    assert len(cps) == 4                                      # the placements are kept
    own = [int(np.argmin([np.linalg.norm(c["model"].xyz.mean(0) - np.array(t)) for _, t in sites])) < 2 for c in cps]
    assert own == [True, True, False, False]
    assert r["confidence"]["copies_weaker"] == [3, 4] and r["confidence"]["level"] != "unique"
    w = [x for x in r["warnings"] if "less well than copy 1" in x]
    assert len(w) == 1 and "copies 3, 4" in w[0] and "copies = 2" in w[0]
    # copies that score alike are not named
    assert mf.weaker_copies([dict(copy=1, cc_search=0.85), dict(copy=2, cc_search=0.83)], 0.01) == []
    assert mf.weaker_copies([dict(copy=1, cc_search=0.85), dict(copy=2, cc_search=0.70)], 0.2) == []
