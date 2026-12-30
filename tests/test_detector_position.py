# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Classes whose particles sit at one micrograph position across micrographs (autoselect.fixed_position /
detector_classes): a detector or gain defect the picker picked along, not a particle. EMPIAR-10345's panel run put
2,357 of 2,362 particles of three 9-10 A classes on one micrograph row in all 99 micrographs; the Live rule kept only
them. The automatic Live rule leaves such a class out; elsewhere the check only proposes."""
import numpy as np

import test_live_control as tlc
from celeris import autoselect as au
from celeris import livesession as L


def test_fixed_position_row_column_spot_and_spread():
    rng = np.random.default_rng(0)
    movie = np.repeat(np.arange(40), 20)
    spread = rng.uniform(100, 4000, (len(movie), 2))
    r = au.fixed_position(spread, movie, 40.0)
    assert not r["flag"] and r["share"] < 0.1
    row = spread.copy()
    row[:, 1] = 4290 + rng.normal(0, 8, len(movie))
    r = au.fixed_position(row, movie, 40.0)
    assert r["flag"] and r["kind"] == "row" and r["mics_in"] == r["mics"] == 40
    assert r["message"].startswith("particles lie on one detector row in 40 of 40 micrographs (800 of 800 within 40 Å")
    col = spread.copy()
    col[:, 0] = 1500 + rng.normal(0, 8, len(movie))
    assert au.fixed_position(col, movie, 40.0)["kind"] == "column"
    spot = row.copy()
    spot[:, 0] = 1500 + rng.normal(0, 8, len(movie))
    r = au.fixed_position(spot, movie, 40.0)
    assert r["flag"] and r["kind"] == "spot" and "one detector spot" in r["message"]
    part = spread.copy()                           # 60 % on the row but from 15 of the 40 micrographs: not flagged
    on = movie < 15
    part[on, 1] = 4290.0
    part = np.r_[part, part[on]]
    r = au.fixed_position(part, np.r_[movie, movie[on]], 40.0)
    assert r["share"] > 0.5 and r["mics_in"] == 15 and not r["flag"]
    assert au.fixed_position(row[:100], movie[:100], 40.0) is None           # 5 micrographs: not judged


def test_a_spot_in_few_micrographs_does_not_hide_the_row():
    """1,110 particles on one row in 30 micrographs, 900 of them at one spot in 9: the row is flagged (a spot only
    when it passes the micrograph test itself)."""
    rng = np.random.default_rng(1)
    spot_m = np.repeat(np.arange(9), 100)
    row_m = np.repeat(np.arange(9, 30), 10)
    xy = np.r_[np.c_[1500 + rng.normal(0, 5, 900), 4290 + rng.normal(0, 5, 900)],
               np.c_[rng.uniform(100, 4000, 210), 4290 + rng.normal(0, 5, 210)]]
    r = au.fixed_position(xy, np.r_[spot_m, row_m], 40.0)
    assert r["flag"] and r["kind"] == "row" and r["n_in"] == 1110 and r["mics_in"] == r["mics"] == 30


def test_band_keeps_its_densest_window():
    """half 40: 310 particles at y 0, 290 at y 70, 400 elsewhere - the window holding both (60 %) is the band; its
    median (0) as the centre kept 31 %."""
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(310), np.full(290, 70.0), rng.uniform(500, 4000, 400)]
    xy = np.c_[rng.uniform(100, 4000, len(y)), y]
    movie = np.arange(len(y)) % 20
    r = au.fixed_position(xy, movie, 40.0)
    assert r["kind"] == "row" and r["n_in"] == 600 and r["flag"]


def _session(tmp_path, monkeypatch, place, n_movies=12, **params):
    """test_live_control's live chain with particle positions place(n, rng) per micrograph; then a finished 2D round:
    class 1 = the particles within 30 A of y 4290 (9.5 A), class 2 the others (res2)."""
    def extract(p, mc, pk, ex, m, n, rng):
        path = mc.per_movie("Micrographs", p.movie(m), ".mrc")
        p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
        p.add_micrograph(mc, m, path, 1.0, (64, 64))
        xy = place(n, rng)
        score = rng.uniform(0, 1, n)
        p.add_picks(pk, m, dict(xy_a=xy, score=score), np.ones(n, bool), 0.1)
        p.add_particles(ex, m, xy, rng.standard_normal((n, 8, 8)).astype(np.float32), 4.0,
                        columns=dict(score=score.astype(np.float32)))
    monkeypatch.setattr(tlc, "_extract", extract)
    tmp_path.mkdir(parents=True, exist_ok=True)
    p, imp, mc, pk, ex, folder = tlc._session(tmp_path, n_movies=n_movies)
    if params:
        p.update_params(p.job(ex.id), **params)
    return p, ex


def _round(p, ex, res=(9.5, 9.8)):
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=12.0, relax=False))   # (the limit as set)
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    z = p.table(ex, "particles").read(["uid", "y_a"])
    cls = (np.abs(z["y_a"] - 4290.0) > 30).astype(np.int32)
    p.table(c2, "particles").write(dict(uid=z["uid"], cls=cls), z["movie"].astype(np.uint32))
    p.set_status(c2, "finished", dict(particles=len(cls), table=[
        dict(cls="1", particles=int((cls == 0).sum()), res_a=res[0]),
        dict(cls="2", particles=int((cls == 1).sum()), res_a=res[1])]))
    return c2


def _on_a_row(n, rng):                             # every other particle of a micrograph on one row
    xy = rng.uniform(100, 4000, (n, 2))
    xy[::2, 1] = 4290.0 + rng.normal(0, 5, (n + 1) // 2)
    return xy


def test_live_rule_leaves_out_a_class_on_one_detector_row(tmp_path, monkeypatch):
    p, ex = _session(tmp_path, monkeypatch, _on_a_row)
    c2 = _round(p, ex)
    det = au.detector_classes(p, c2)
    assert list(det) == [1] and det[1]["mics_in"] == det[1]["mics"] == 12 and det[1]["n_in"] == det[1]["n"] == 240
    assert au.detector_classes(p, c2, every=True)[2]["share"] < 0.1
    did = L.tick(p)
    assert [t for t in did if "class 1 of" in t
            and "particles lie on one detector row in 12 of 12 micrographs" in t], did
    assert [t for t in did if t.startswith("Select classes: 1 of 2 classes")], did
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.params["classes"] == [2]


def test_live_message_when_only_detector_classes_passed(tmp_path, monkeypatch):
    """The detector check took out every class that passed: the message gives the best of the others (15 A, not the
    artefact's 9.5 A) and says that a class was left out as a detector artefact."""
    p, ex = _session(tmp_path, monkeypatch, _on_a_row)
    _round(p, ex, res=(9.5, 15.0))
    did = L.tick(p)
    msg = [t for t in did if "no class of" in t]
    assert msg and "best 15.0" in msg[0] and "best 9.5" not in msg[0], did
    assert "1 class that passed (1) left out as detector artefacts" in msg[0], did


def _stand_in_grid(n, rng, step=2 * 64 * 4.0):     # importparticles._stack_micrographs: (k + 0.5) x step
    j = np.arange(n)
    return np.c_[(j % 512 + 0.5) * step, (j // 512 + 0.5) * step]


def test_imported_stand_in_positions_are_not_judged(tmp_path, monkeypatch):
    """An import without micrograph coordinates: each stack a stand-in micrograph, its particles on a made-up grid -
    40 per stack all on its first row. Not positions on a detector: no class is flagged, whether the Extract
    recorded it (stand_in_positions, new imports) or not (older imports: the grid is recognised)."""
    assert au._stand_in(*_stand_in_grid(5, None).T, np.zeros(5)).all()
    assert not au._stand_in(np.array([100.0, 333.3]), np.array([50.0, 777.0]), np.zeros(2)).any()
    p, ex = _session(tmp_path, monkeypatch, lambda n, rng: _stand_in_grid(n, rng) + [0, 4290 - 256])
    c2 = _round(p, ex)                              # (shifted so the grid's row is at y 4290: not a stand-in grid)
    assert list(au.detector_classes(p, c2)) == [1]  # the same layout at real positions is flagged
    p2, ex2 = _session(tmp_path / "b", monkeypatch, _stand_in_grid)
    z = p2.table(ex2, "particles").read(["y_a"])
    assert np.allclose(z["y_a"], 256.0)
    c2 = _round(p2, ex2)
    assert au.detector_classes(p2, c2, every=True) == {}
    p3, ex3 = _session(tmp_path / "c", monkeypatch, lambda n, rng: _stand_in_grid(n, rng) + [0, 4290 - 256],
                       stand_in_positions=True)
    c2 = _round(p3, ex3)
    assert au.detector_classes(p3, c2, every=True) == {}
