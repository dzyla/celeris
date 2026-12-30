# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The live session (livesession.py) while movies keep arriving (CPU, instant): a 2D round starts on the particles
extracted so far although the Extract job is queued again for new movies, and a stage changed during a tick stays
changed.

    pytest -q tests/test_wpd_live.py
"""
import numpy as np

from celeris import livesession as L
from celeris import scheduler
from celeris.project import Project


def _session(tmp_path, n_movies=3, per_movie=40):
    """Import -> MotionCtf -> Pick -> Extract with per_movie particles on each movie, as a live chain leaves them."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n_movies):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    for m in p.movies()["id"]:
        _extract(p, mc, pk, ex, int(m), per_movie, rng)
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    return p, imp, mc, pk, ex, folder


def _extract(p, mc, pk, ex, m, n, rng):
    path = mc.per_movie("Micrographs", p.movie(m), ".mrc")
    p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
    p.add_micrograph(mc, m, path, 1.0, (64, 64))
    xy = rng.uniform(100, 4000, (n, 2))
    p.add_picks(pk, m, dict(xy_a=xy, score=np.ones(n)), np.ones(n, bool), 0.1)
    p.add_particles(ex, m, xy, rng.standard_normal((n, 8, 8)).astype(np.float32), 4.0)


def test_2d_round_while_the_extraction_is_queued_again(tmp_path):
    """tick started a 2D round only when the Extract job had finished: while the microscope collects, every tick
    queues it again for the new movies, so the first round only came after the collection ended."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    for j in (mc, pk, ex):                                  # the chain queued again for the next movies
        p.set_status(p.job(j.id), "queued")
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=100, grow=1.5, continuous=False, settings=dict(n_classes=5)))
    did = L.tick(p)
    assert any(t.startswith("2D classes") for t in did), did
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    assert c2.type == "Class2D" and c2.params["live_extracted"] == 120 and c2.params["n_classes"] == 5
    src = p.job(c2.params["particles"])                     # the particles so far: a finished Select job
    assert src.type == "Select" and src.status == "finished" and p.summary_of(src)["particles"] == 120
    assert all(p.job(i).status == "finished" for i in c2.inputs)       # so it does not wait for the Extract job
    ext = next(s for s in L.status(p)["stages"] if s["stage"] == "extract")    # (by name: "micgate" came before it)
    assert ext["particles"] == 120                          # the extract stage's count: from the catalog
    # the next round: only once the extraction has grown x1.5 past the last round's
    p.set_status(p.job(c2.id), "finished", dict(particles=120, table=[]))
    rng = np.random.default_rng(1)
    for name in ("m3.tif", "m4.tif"):
        (folder / name).write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m3.tif"), str(folder / "m4.tif")], job=imp, live=True)
    _extract(p, mc, pk, ex, 4, 40, rng)
    assert not [t for t in L.tick(p) if t.startswith("2D")]   # 160 < 1.5 x 120
    _extract(p, mc, pk, ex, 5, 40, rng)
    assert [t for t in L.tick(p) if t.startswith("2D")]       # 200 >= 180
    c3 = p.job(L.load(p)["stages"]["class2d"]["job"])
    assert c3.id != c2.id and c3.params["live_extracted"] == 200 and c3.params["n_classes"] == 5


def test_stage_changed_during_a_tick_stays_changed(tmp_path, monkeypatch):
    """tick wrote back the live.json it had read at its start: a stage paused (or stopped) on the page while it ran
    was running again afterwards."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=100))
    L.set_stage(p, "abinitio", state="running")
    real = L._new_movies

    def user_pauses(*a, **k):                               # the user, on the page, while the tick works
        L.set_stage(p, "abinitio", state="paused")
        return real(*a, **k)
    monkeypatch.setattr(L.ticker, "_new_movies", user_pauses)
    did = L.tick(p)
    assert did                                              # it did something (and saved live.json)
    d = L.load(p)
    assert d["stages"]["abinitio"]["state"] == "paused"
    assert d["stages"]["class2d"]["job"] is not None        # and what the tick did is there too
    assert any("Ab initio paused" in e["text"] for e in d["events"]) and any(e["text"] in did for e in d["events"])
