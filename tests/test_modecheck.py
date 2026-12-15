# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The artefact check of modes (modecheck.py), CPU only, ~5 s: the statistics on arrays with known links (a mode that
follows defocus between micrographs, one that follows the viewing direction, one with no link), the micrograph-level
permutation that keeps a mode's own micrograph structure from reading as a defocus link, false positives on scrambled
metadata, the combination of modes that recovers an artefact mixed over two modes, and the whole route on a small
project (gather from the particles' micrographs and poses, the summary rows, the cached on-request check, the
endpoint, the job list's flag). Simulated particles through modes.solve: scripts/modecheck_eval.py."""
import os

import numpy as np
import pytest

from celeris import modecheck as mc

N_MIC, PER = 40, 50
N = N_MIC * PER


def _meta(seed=0):
    rng = np.random.default_rng(seed)
    mic = np.repeat(np.arange(N_MIC), PER)
    df = rng.uniform(10000, 25000, N_MIC)[mic] + rng.normal(0, 100, N)
    tilt = np.rad2deg(np.arccos(rng.uniform(-1, 1, N)))
    rot = rng.uniform(-180, 180, N)
    cov = dict(defocus=dict(values=df, kind="continuous", label="defocus"),
               micrograph=dict(values=mic.astype(float), kind="category", label="the micrograph", level="particle"),
               view=dict(values=np.stack([rot, tilt], 1), kind="direction", label="the viewing direction", sym="C1"),
               tilt=dict(values=tilt, kind="continuous", label="the tilt angle"),
               score=dict(values=rng.normal(size=N), kind="continuous", label="the pick score"),
               half=dict(values=(np.arange(N) % 2).astype(float), kind="category", label="the half set"))
    return rng, mic, df, tilt, cov


def test_links_found_and_not_invented():
    rng, mic, df, tilt, cov = _meta()
    z_df = (df - df.mean()) / df.std() + 0.8 * rng.normal(size=N)            # follows defocus (between micrographs)
    z_view = np.clip((np.abs(np.cos(np.deg2rad(tilt))) - 0.5) / 0.5, 0, 1) * 2 + 0.5 * rng.normal(size=N)
    z_free = rng.normal(size=N)                                               # a real motion: no link
    res = mc.check(np.stack([z_df, z_view, z_free], 1), cov, mic, n_perm=199)
    m1, m2, m3 = res["modes"]
    assert m1["level"] == "artefact" and m1["strongest"]["key"] == "defocus" and m1["strongest"]["r"] > 0.6, m1
    assert "likely an artefact" in m1["verdict"]
    t = next(t for t in res["tests"] if t["column"] == 0 and t["key"] == "defocus")
    assert t["level"] == "micrograph" and t["micrographs"] == N_MIC and t["r_lo"] < t["r"] < t["r_hi"]
    assert m2["level"] == "artefact" and m2["strongest"]["key"] in ("view", "tilt"), m2
    assert m3["level"] == "clear" and m3["verdict"].startswith("no association found"), m3
    assert {t["column"] for t in res["tests"] if t["p_adj"] < mc.ALPHA} <= {0, 1}


def test_micrograph_structure_is_not_a_defocus_link():
    """A mode that varies between micrographs for a reason of its own: defocus permuted among the micrographs must not
    be found to explain it; tested at the particle level it would be."""
    rng, mic, df, tilt, cov = _meta(1)
    z = rng.normal(size=N_MIC)[mic] * 1.2 + rng.normal(size=N)
    cv = {"defocus": cov["defocus"]}
    hits = naive = 0
    for r in range(40):
        perm = np.random.default_rng(100 + r).permutation(N_MIC)
        per = np.full(N_MIC, np.nan)
        per[mic] = df
        d = dict(cv["defocus"], values=per[perm][mic])
        hits += mc.check(z, {"defocus": d}, mic, n_perm=199, seed=r)["modes"][0]["level"] != "clear"
        naive += mc.check(z, {"defocus": dict(d, level="particle")}, mic, n_perm=199, seed=r)["modes"][0]["level"] != "clear"
    assert hits <= 2 and naive >= 10, (hits, naive)


def test_scrambled_metadata_false_positives():
    rng, mic, df, tilt, cov = _meta(2)
    z = rng.normal(size=(N, 3))
    flagged = sig = 0
    for r in range(30):
        p = np.random.default_rng(r).permutation(N)
        cv = {k: dict(c, values=np.asarray(c["values"])[p]) for k, c in cov.items()}
        res = mc.check(z, cv, mic[p], n_perm=99, seed=r)
        flagged += sum(m["level"] in ("artefact", "check") for m in res["modes"])
        sig += min(t["p_adj"] for t in res["tests"]) < mc.ALPHA
    assert flagged == 0 and sig <= 2, (flagged, sig)


def test_combined_direction_of_mixed_modes():
    """An artefact and a motion of similar size come out mixed over two modes: the combination recovers the artefact."""
    rng, mic, df, tilt, cov = _meta(3)
    art = np.clip((np.abs(np.cos(np.deg2rad(tilt))) - 0.5) / 0.5, 0, 1) * 3
    art = (art - art.mean()) / art.std()
    mot = rng.normal(size=N)
    c, s = np.cos(np.pi / 5), np.sin(np.pi / 5)
    z = np.stack([c * art + s * mot, -s * art + c * mot], 1) + 0.3 * rng.normal(size=(N, 2))
    res = mc.check(z, {k: cov[k] for k in ("view", "score")}, mic, n_perm=99)
    comb = res["combined"][0]
    assert comb["key"] == "view" and comb["eps2"] > comb["best_single"] + 0.1
    assert abs(abs(comb["weights"][0]) - c) < 0.1 and abs(abs(comb["weights"][1]) - s) < 0.1, comb


def test_symmetry_copies_take_their_own_pose_values():
    """Symmetry-expanded rows (uid, copy) have a view, tilt and fit per copy: joined by uid alone, every copy got the
    first copy's values. _by_row joins by (uid, copy) when both sides have copies, by uid otherwise."""
    uid_p, copy_p = np.array([7, 7, 9, 9]), np.array([0, 1, 0, 1])
    tilt = np.array([10.0, 80.0, 30.0, 150.0])
    uid_z, copy_z = np.array([9, 7, 7, 9]), np.array([1, 1, 0, 0])
    assert mc._by_row(uid_p, copy_p, tilt, uid_z, copy_z).tolist() == [150.0, 80.0, 10.0, 30.0]
    assert mc._by_row(uid_p, None, tilt, uid_z, copy_z).tolist() == [30.0, 10.0, 10.0, 30.0]      # whole particles
    assert np.isnan(mc._by_row(uid_p, copy_p, tilt, np.array([7]), np.array([2]))).all()           # no such copy


def test_holm_and_scores():
    p = np.array([0.01, 0.04, np.nan, 0.03, 0.5])
    q = mc.holm(p)
    assert q[0] == pytest.approx(0.04) and q[3] == pytest.approx(0.09) and q[1] == pytest.approx(0.09) and np.isnan(q[2])
    s = mc.normal_scores(np.array([[1.0], [100.0], [2.0], [np.nan]]))
    assert s[1, 0] > s[2, 0] > s[0, 0] and np.isnan(s[3, 0]) and abs(s[1, 0]) < 1.0


# --------------------------------------------------------------------------------------------- a project
@pytest.fixture(scope="module")
def project(tmp_path_factory):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("modecheck")
    prj = Project(str(tmp / "p"))
    rng = np.random.default_rng(5)
    nm, per = 30, 12
    files = []
    for i in range(nm):
        f = tmp / "mov" / f"m_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 512 + bytes([i]) * 64)
        files.append(str(f))
    imp = prj.import_movies(files)
    mcj = pl.motion_job(prj, imp, pl.MotionSettings(apix=2.0, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies().set_index("path").loc[files]["id"]]
    dfs = rng.uniform(10000, 25000, nm)
    for i, mid in enumerate(mids):
        prj.add_micrograph(mcj, mid, mcj.per_movie("Micrographs", prj.movie(mid), ".mrc"), 2.0, (1024, 1024),
                           pp.CTFFit(dfs[i] + 50, dfs[i] - 50, 30.0, 4.0, 1.0, {}))
    prj.set_status(mcj, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mcj.id, box=16, out_apix=2.0, box_a_used=32.0, particle_a=20.0,
                                     dark=False, picks=0), [mcj], "ex")
    uids, movie = [], []
    for k, mid in enumerate(mids):
        xy = np.stack([np.arange(per) * 30.0 + 50, np.full(per, 400.0)], 1)
        uids.append(prj.add_particles(ex, mid, xy, rng.normal(size=(per, 16, 16)).astype(np.float32), 2.0,
                                      columns=dict(score=rng.normal(size=per))))
        movie += [mid] * per
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=nm * per, box=16))
    uid, movie = np.concatenate(uids), np.asarray(movie)
    n = len(uid)
    tilt = np.rad2deg(np.arccos(rng.uniform(-1, 1, n)))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "poses")
    prj.table(ref, "particles").write(dict(uid=uid, rot=rng.uniform(-180, 180, n).astype(np.float32),
                                           tilt=tilt.astype(np.float32), psi=np.zeros(n, np.float32),
                                           shift_x_a=np.zeros(n, np.float32), shift_y_a=np.zeros(n, np.float32),
                                           half=(np.arange(n) % 2).astype(np.uint8), fit=rng.normal(size=n).astype(np.float32)),
                                      movie)
    prj.set_status(ref, "finished", dict(particles=n))
    df = dfs[np.searchsorted(mids, movie)]
    z1 = (df - df.mean()) / df.std() + 0.5 * rng.normal(size=n)
    z2 = rng.normal(size=n)
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=2, filter_res_a=12.0, sym="C1", particles=ex.id, poses=ref.id, mask=None),
                     [ex, ref], "K2")
    prj.table(mj, "particles").write(dict(uid=uid, mode_1=z1.astype(np.float32), mode_2=z2.astype(np.float32),
                                          scale=(1 + 0.1 * rng.normal(size=n)).astype(np.float32)), movie)
    from celeris.maputil import write_mrc
    write_mrc(mj.out("mean.mrc"), np.zeros((8, 8, 8), np.float32), 4.0)
    prj.set_status(mj, "finished", dict(particles=n, n_modes=2, modes=[dict(mode=1, sd=1.0, half_cc=0.9),
                                                                        dict(mode=2, sd=1.0, half_cc=0.8)]))
    return prj, mj


def test_project_route(project):
    prj, mj = project
    g = mc.gather(prj, mj)
    assert {"defocus", "micrograph", "order", "view", "tilt", "fit", "half", "scale", "score"} <= set(g["covariates"])
    assert any("2D class" in s for s in g["skipped"])
    out = mc.run(prj, mj, out=mj.out, log=lambda *a: None)
    assert out["rows"][0]["level"] == "artefact" and out["rows"][0]["strongest"]["key"] == "defocus", out
    assert out["rows"][1]["level"] == "clear" and out["flagged"] == 1
    assert os.path.exists(mj.out("artefact_check.json"))
    assert "mode 1 tracks defocus" in mc.mark(dict(artefact_check=out))
    # an older job (no summary key): computed on request, cached in data/NNN/modecheck/, then read back
    got = mc.cached(prj, mj)
    assert got["source"] == "request" and got["rows"][0]["level"] == "artefact"
    assert os.path.exists(os.path.join(prj.root, "data", f"{mj.id:03d}", "modecheck", "summary.json"))
    assert mc.cached(prj, mj)["source"] == "request" and mc.full_result(prj, mj)["modes"]["modes"][0]["level"] == "artefact"


def test_endpoint(project):
    from fastapi import FastAPI
    from fastapi.responses import Response
    from fastapi.testclient import TestClient

    from celeris.latent_api import router
    prj, mj = project
    app = FastAPI()
    app.include_router(router(lambda: prj, lambda p, fulls, opts, prefix, build: build(),
                              lambda data, ae: Response(data, media_type="application/octet-stream")))
    c = TestClient(app)
    r0 = c.get("/api/project/latent", params=dict(job=mj.name))
    assert r0.status_code == 200, r0.text
    d = c.get("/api/project/latent/check", params=dict(job=mj.name)).json()
    assert d["rows"][0]["level"] == "artefact" and d["tests_table"]
    info = c.get("/api/project/latent", params=dict(job=mj.name)).json()
    assert info["axes"][0]["artefact"]["level"] == "artefact" and info["axes"][1]["artefact"]["level"] == "clear"


def test_concurrent_requests_compute_once_and_never_share_a_staging_file(project, monkeypatch):
    """Two requests for the same job's check at once: both wrote data/NNN/modecheck/summary.json.tmp and one renamed it
    away under the other (FileNotFoundError), or a reader saw half a file. Now one computes, the other reads it."""
    import threading
    import time as _t
    import shutil
    prj, mj = project
    shutil.rmtree(os.path.join(prj.root, "data", f"{mj.id:03d}", "modecheck"), ignore_errors=True)   # (a cache of earlier tests)
    real, calls, errors = mc.run, [], []

    def slow(*a, **k):
        calls.append(1)
        _t.sleep(0.3)
        return real(*a, **k)
    monkeypatch.setattr(mc, "run", slow)

    def ask():
        try:
            assert mc.cached(prj, mj)["source"] == "request"
        except Exception as e:      # noqa: BLE001
            errors.append(e)
    th = [threading.Thread(target=ask) for _ in range(3)]
    for t_ in th:
        t_.start()
    for t_ in th:
        t_.join()
    assert not errors and len(calls) == 1, (errors, calls)
    d = os.path.join(prj.root, "data", f"{mj.id:03d}", "modecheck")
    assert sorted(os.listdir(d)) == ["artefact_check.json", "summary.json"]
