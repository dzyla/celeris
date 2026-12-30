# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The evidence rule of the automatic 2D selection (autoselect.class_scores rule="evidence"): a class is proposed when
the sum of its terms reaches a fixed floor, each term is returned with the class, the default rule is unchanged, and
a made-up Class2D keeps its views where the split would drop the lower-resolution ones (CPU, instant)."""
import numpy as np
import pytest

from celeris import autoselect as au


def _images(K=24, b=48, seed=0):
    """K class images: particle-like discs (a bright blob inside the particle) for the first 10, noise for the rest."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:b, :b] - b // 2
    disc = np.exp(-(x ** 2 + y ** 2) / (2 * 6.0 ** 2))
    ims = rng.normal(0, 0.05, (K, b, b))
    ims[:10] += disc * (1.0 + 0.1 * rng.random((10, 1, 1)))
    return ims


def _run(rule, **kw):
    K = 24
    ims = _images(K)
    n = np.r_[np.full(10, 500.0), np.full(14, 400.0)]
    res = np.r_[np.linspace(8, 12, 10), np.full(14, 18.0)]
    return au.class_scores(ims, 4.0, 100.0, n, res, rule=rule, **kw)


def test_evidence_keeps_the_views_and_names_the_terms():
    signal = np.r_[np.linspace(120, 80, 10), np.full(14, 25.0)]
    near = np.r_[np.full(10, 0.05), np.full(14, 0.6)]
    sc = _run("evidence", signal=signal, near=near)
    assert sc["keep"][:10].all() and not sc["keep"][10:].any(), sc["keep"]
    assert set(sc["terms"]) == set(au.EVIDENCE_TERMS)
    assert all(r.startswith("evidence ") for r in sc["reason"][10:]), sc["reason"][10:]
    assert not sc["split"] and sc["separation"] >= au.EVIDENCE_MIN_SEP


def test_evidence_without_signal_or_positions_still_scores():
    sc = _run("evidence")                      # an imported stack: no positions, no signal
    assert (sc["terms"]["signal"] == 0).all() and (sc["terms"]["neighbours"] == 0).all()
    assert sc["keep"][:10].sum() >= 3


def test_split_rule_is_the_default_and_unchanged():
    a = _run("split")
    b = au.class_scores(_images(), 4.0, 100.0, np.r_[np.full(10, 500.0), np.full(14, 400.0)],
                        np.r_[np.linspace(8, 12, 10), np.full(14, 18.0)])
    assert a["terms"] is None and (a["keep"] == b["keep"]).all()


def test_evidence_minimum_classes():
    """No class reaches the floor: the best three are proposed, as the Live rule relaxes to three classes."""
    ims = _images()
    n = np.full(24, 500.0)
    sc = au.class_scores(ims, 4.0, 100.0, n, np.full(24, 12.0), rule="evidence")
    assert sc["terms"] is not None and sc["keep"].sum() >= 3


def test_flat_column_and_missing_signal_do_not_swamp_the_score():
    """Neighbour share 0 for all but one class, and a class without a signal: z stays within +-5 and 0."""
    n = np.full(24, 500.0)
    near = np.zeros(24)
    near[3] = 0.01
    signal = np.r_[np.linspace(120, 80, 10), np.full(14, 25.0)]
    signal[5] = np.nan
    sc = _run("evidence", signal=signal, near=near)
    for t, v in sc["terms"].items():
        assert np.abs(v).max() <= 5.0 + 1e-9, t
    assert sc["terms"]["signal"][5] == 0.0
    assert sc["keep"][:10].sum() >= 8 and not sc["keep"][10:].any()


def test_filament_classes_fall_back_to_split():
    sc = _run("evidence", filament=True) if False else au.class_scores(_images(), 4.0, 100.0, np.full(24, 500.0),
                                                                       np.full(24, 12.0), filament=True, rule="evidence")
    assert sc["terms"] is None


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError):
        au.auto_classes(None, 1, rule="best")


def _class2d(tmp_path, K=12, N=200, b=48):
    """A finished Class2D with class images, a class table (the last class without a signal, as a class with too few
    particles for the noise null has none) and a particle table."""
    import celeris as cel
    from celeris.jobs import Class2DSettings
    from celeris.jobspec import params_of
    s = cel.open(str(tmp_path / "prj"), create=True).store
    ims = _images(K, b)
    ims[6:10] = np.random.default_rng(1).normal(0, 0.05, (4, b, b))          # (6 particle classes, 6 of noise)
    cls = np.repeat(np.arange(K), N).astype(np.int32)
    c2 = s.new_job("Class2D", params_of(Class2DSettings()), [], "sim")
    s.table(c2, "particles").write(dict(uid=np.arange(len(cls), dtype=np.int64), cls=cls), np.zeros(len(cls), np.int64))
    s.write_mrc(c2.out("classes.mrcs"), ims.astype(np.float32), 4.0)
    table = [dict(cls=k + 1, particles=N, conf=0.9, res_a=9.0 if k < 6 else 18.0,
                  **({} if k == K - 1 else dict(signal_nats=100.0 if k < 6 else 20.0))) for k in range(K)]
    s.set_status(c2, "finished", dict(particles=len(cls), classes=K, mask_a=100.0, table=table))
    return s, s.job(c2.id)


def test_facts_of_a_class_without_a_signal_are_json(tmp_path):
    """A class too small for Class2D's noise null has no signal_nats: its fact is None (NaN made the answer of
    /api/project/autoselect?rule=evidence fail to encode)."""
    import json
    s, c2 = _class2d(tmp_path)
    a = au.auto_classes(s, c2.id, rule="evidence")
    assert a["classes"] == [1, 2, 3, 4, 5, 6]
    assert a["facts"]["12"]["signal_nats"] is None and a["facts"]["1"]["signal_nats"] == 100.0
    json.dumps(a, allow_nan=False)


def test_the_rule_sentence_says_how_the_classes_were_chosen():
    """No class under the floor stands apart (here none reaches it) with one class too small to judge: every eligible
    class is kept and the sentence says so (it said 'at least 1' whenever a class was not eligible)."""
    ims = _images()
    ims[10:] = ims[:14]
    n = np.full(24, 500.0)
    n[23] = 3
    sc = au.class_scores(ims, 4.0, 100.0, n, np.full(24, 12.0), rule="evidence")
    assert sc["evidence"] == "all" and sc["keep"].sum() == sc["eligible"].sum() == 23
    assert _run("evidence", signal=np.r_[np.linspace(120, 80, 10), np.full(14, 25.0)])["evidence"] == "floor"
    assert _run("split")["evidence"] == ""


def test_the_route_answers_and_a_select_lists_the_terms(tmp_path):
    """/api/project/autoselect?rule=evidence answers for a class without a signal, and a Select of mode auto with
    auto_rule evidence writes each class's terms to its log (the guide says the terms of every class are listed)."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from celeris import jobs, webapp
    s, c2 = _class2d(tmp_path)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=s.root))
    r = c.get("/api/project/autoselect", params={"job": c2.name, "rule": "evidence"})
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.json()["classes"] == [1, 2, 3, 4, 5, 6] and r.json()["facts"]["12"]["signal_nats"] is None
    assert c.get("/api/project/autoselect", params={"job": c2.name, "rule": "best"}).status_code == 400
    sel = jobs.new_job(s, "Select", {"source": c2.id}, dict(mode="auto", auto_rule="evidence"))
    lines = []
    jobs.run_select(s, sel.id, log=lines.append)
    assert s.job(sel.id).params["classes"] == [1, 2, 3, 4, 5, 6]
    terms = [x for x in lines if "evidence terms" in x]
    assert len(terms) == 12 and "class 1 kept: evidence terms signal +" in terms[0], terms[:2]
    assert "class 12 left out" in terms[-1] and all(t in terms[-1] for t in au.EVIDENCE_TERMS)


def test_one_neighbour_overlap():
    """The gallery's facts and the evidence rule share one neighbour_overlap and one NEAR_PICK (two branches each
    added them at different places of the module and merged without a conflict)."""
    import inspect
    src = inspect.getsource(au)
    assert src.count("\ndef neighbour_overlap(") == 1 and src.count("\nNEAR_PICK = ") == 1


def test_a_split_rule_select_keeps_its_margins(tmp_path):
    """A Select of mode auto (rule split) keeps the numbers the rule decided on in its summary (selection_margins:
    separation reached and needed, the score cut and the classes nearest it), so a choice that flips between two runs
    can be read as one near its limit."""
    from celeris import jobs
    s, c2 = _class2d(tmp_path)
    sel = jobs.new_job(s, "Select", {"source": c2.id}, dict(mode="auto", auto_rule="split"))
    jobs.run_select(s, sel.id, log=lambda *a: None)
    m = s.summary_of(sel.id)["selection_margins"]
    assert {"separation", "separation_needed"} <= set(m), m
    if "score_cut" in m:
        assert 1 <= m["above"] <= 12 and 1 <= m["below"] <= 12 and m["score_gap"] > 0
