# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The 2D gallery's predicted class quality (classquality.py): features of a synthetic class stack, the shipped model,
the gallery's sort, the API / MCP field, and an older Class2D without stored scores (computed on first use, then
kept). CPU only, a few seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_class_quality.py
"""
import json
import os

import numpy as np
import pytest

import celeris as cel
from celeris import classquality as cq

B, APIX, MASK = 64, 4.0, 200.0
GOOD, JUNK = 5, 3


def _stack(rng):
    """GOOD particle-like classes (two blobs about the mask's size, sharp) and JUNK ones: noise, a straight edge,
    one small spot off centre."""
    y, x = np.mgrid[:B, :B] - B // 2
    ims = []
    for k in range(GOOD):
        t = np.deg2rad(25 * k)
        u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
        im = np.exp(-((u - 6) ** 2 / 60 + v ** 2 / 25)) + 0.8 * np.exp(-((u + 7) ** 2 / 40 + v ** 2 / 20))
        ims.append(im + 0.03 * rng.standard_normal((B, B)))
    ims.append(0.3 * rng.standard_normal((B, B)))                                  # noise
    ims.append((x > 4).astype(float) + 0.05 * rng.standard_normal((B, B)))        # a straight edge
    ims.append(np.exp(-((x - 14) ** 2 + (y + 10) ** 2) / 3.0) + 0.02 * rng.standard_normal((B, B)))   # a spot
    return np.stack(ims).astype(np.float32)


def _particles(rng, n_per=400):
    K = GOOD + JUNK
    cls = np.repeat(np.arange(K), n_per).astype(np.int32)
    good = cls < GOOD
    maxprob = np.where(good, rng.uniform(0.9, 1.0, len(cls)), rng.uniform(0.2, 0.6, len(cls))).astype(np.float32)
    psi = rng.uniform(0, 360, len(cls)).astype(np.float32)
    off = np.where(good[:, None], rng.normal(0, 3, (len(cls), 2)), rng.normal(0, 30, (len(cls), 2))).astype(np.float32)
    return cls, maxprob, psi, off


def _table():
    return [dict(cls=k + 1, particles=400, conf=0.98 if k < GOOD else 0.5, res_a=12.0 if k < GOOD else 30.0)
            for k in range(GOOD + JUNK)]


def test_features_and_score_rank_particles_first():
    rng = np.random.default_rng(0)
    imgs = _stack(rng)
    cls, mp, psi, off = _particles(rng)
    t = _table()
    F, el = cq.class_features(imgs, APIX, MASK, cls, res=[r["res_a"] for r in t], conf=[r["conf"] for r in t],
                              maxprob=mp, psi_deg=psi, offsets_a=off)
    model = cq.load_model()
    assert set(model["features"]) <= set(F) and el.all()
    for k in model["features"]:
        if k not in ("signal_nats", "loglik_z", "post_entropy"):      # not given here: NaN, scored as the median
            assert np.isfinite(F[k]).all(), k
    s = cq.score(F, el, model)
    assert s["score"].shape == (GOOD + JUNK,) and ((s["score"] >= 0) & (s["score"] <= 1)).all()
    assert s["score"][:GOOD].min() > s["score"][GOOD:].max(), s["score"]
    assert all(isinstance(w, str) and w for w in s["why"][:GOOD])


def test_model_file():
    m = cq.load_model()
    assert m["version"] >= 1 and len(m["features"]) == len(m["weights"]) and np.isfinite(m["intercept"])
    assert all(np.isfinite(v) for v in m["weights"].values())
    assert {"reference_labels", "expert_labels"} <= set(m["trained"])
    words = json.dumps(m)
    assert "/" not in words                                          # numbers, no paths
    grouped = {f for fs, _ in cq.REASONS.values() for f in fs}
    assert set(m["features"]) <= grouped                               # every feature has a reason phrase


@pytest.fixture()
def class2d(tmp_path):
    """A finished Class2D made directly (no engine): classes.mrcs, the particles table, the summary's class table."""
    from celeris.jobs import Class2DSettings
    from celeris.jobspec import params_of
    rng = np.random.default_rng(1)
    p = cel.open(str(tmp_path / "prj"), create=True)
    s = p.store
    imgs = _stack(rng)
    cls, mp, psi, off = _particles(rng)
    c2 = s.new_job("Class2D", params_of(Class2DSettings()), [], "sim")
    s.table(c2, "particles").write(dict(uid=np.arange(len(cls), dtype=np.int64), cls=cls, psi=psi,
                                        shift_x_a=off[:, 0], shift_y_a=off[:, 1], maxprob=mp),
                                   np.ones(len(cls), np.int64))
    s.write_mrc(c2.out("classes.mrcs"), imgs, APIX)
    s.set_status(c2, "finished", dict(particles=len(cls), classes=GOOD + JUNK, mask_a=MASK, table=_table()))
    return p, s.job(c2.id)


def test_session_order_not_the_tables(class2d):
    """The particle table is stored sorted by micrograph; the session result keeps the classification's order. With a
    session result every per-particle array comes from it (labels from the table and posteriors from the session
    would put one class's loglik / entropy on another)."""
    p, c2 = class2d
    rng = np.random.default_rng(5)
    t = p.store.table(c2, "particles").read(["cls", "psi", "shift_x_a", "shift_y_a", "maxprob"])
    n = len(t["cls"])
    perm = rng.permutation(n)                                  # the session's own order: not the table's
    lab = np.asarray(t["cls"])[perm].astype(np.int64)
    K = GOOD + JUNK
    loglik = np.where(lab < GOOD, 5.0, -5.0) + rng.normal(0, 0.1, n)
    cpost = np.full((n, K), 0.01, np.float16)
    cpost[np.arange(n), lab] = np.where(lab < GOOD, 0.95, 0.4)
    os.makedirs(os.path.join(c2.path, "session"), exist_ok=True)
    np.savez(os.path.join(c2.path, "session", "2d.result.npz"), labels=lab,
             maxprob=np.asarray(t["maxprob"])[perm], psi=np.asarray(t["psi"])[perm],
             offsets=np.stack([t["shift_x_a"], t["shift_y_a"]], 1)[perm], loglik=loglik, cpost0=cpost)
    rec = cq.from_folder(c2.path)
    from celeris.maputil import read_mrc
    imgs, apix = read_mrc(c2.find("classes.mrcs"))
    F, el = cq.class_features(imgs, apix, MASK, lab, res=[r["res_a"] for r in _table()],
                              conf=[r["conf"] for r in _table()], maxprob=np.asarray(t["maxprob"])[perm],
                              psi_deg=np.asarray(t["psi"])[perm],
                              offsets_a=np.stack([t["shift_x_a"], t["shift_y_a"]], 1)[perm], loglik=loglik, cpost=cpost)
    want = cq.score(F, el)["score"]
    got = np.array([r["score"] for r in sorted(rec["classes"], key=lambda r: r["cls"])])
    assert np.allclose(got, want, atol=1e-4)
    good = np.array([F["loglik_z"][k] for k in range(K)])
    assert good[:GOOD].min() > good[GOOD:].max()               # each class's own particles' loglik


def test_old_job_scored_on_first_use_then_kept(class2d, monkeypatch):
    p, c2 = class2d
    assert c2.find(cq.RESULT) is None                                  # an older job: no scores stored
    rec = cq.for_job(p.store, c2)
    assert len(rec["classes"]) == GOOD + JUNK and c2.find(cq.RESULT)
    monkeypatch.setattr(cq, "from_folder", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recomputed")))
    assert cq.for_job(p.store, c2) == rec                              # kept: read, not computed again


def test_gallery_sort_and_api_field(class2d):
    from celeris.gallery import class_gallery
    p, c2 = class2d
    g = class_gallery(p.store, c2.name)
    assert g["sort"] == "size" and all(c.get("quality") is not None for c in g["classes"])
    q = class_gallery(p.store, c2.name, sort="quality")
    vals = [c["quality"] for c in q["classes"]]
    assert vals == sorted(vals, reverse=True) and {c["cls"] for c in q["classes"][:GOOD]} == set(range(1, GOOD + 1))
    assert [c["cls"] for c in class_gallery(p.store, c2.name, sort="number")["classes"]] == list(range(1, GOOD + JUNK + 1))
    with pytest.raises(ValueError):
        class_gallery(p.store, c2.name, sort="colour")
    k = p.job(c2.id).classes()
    assert {"quality", "quality_judged", "quality_why"} <= set(k.table) and k.table["quality"].notna().all()
    t = p.job(c2.id).classes(sort="quality").table
    assert list(t["quality"]) == sorted(t["quality"], reverse=True)


def test_mcp_job_data_classes_by_quality(class2d):
    from celeris import mcp_server as ms
    p, c2 = class2d
    r = p.job(c2.id)
    v = ms._job_value(r, "classes_by_quality", 0)
    assert list(v["quality"]) == sorted(v["quality"], reverse=True)
    assert "classes_by_quality" in ms._DATA_CALLS
