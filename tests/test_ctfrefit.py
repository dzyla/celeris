# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refit CTF only (ctfrefit.py, RefitCtf -> a MotionCtf job with params refit_from; pipeline.process_movie_refit): on
synthetic movies with Thon rings, a refit with the source's settings gives the source's defocus, keeps its motion
values, movie ids and micrograph files (nothing written again); other settings change the fit (a defocus range without
the true defocus: fits flagged at the bound; a narrower band: fewer Thon rings fitted); a Pick -> Extract chain on the
refit takes its CTF; the form starts from the source's settings; a refit beside a running source follows it; refused:
a source that is not a MotionCtf job, a purged one, one with phase shifts from a file. The source's files are kept
while a refit reads them (purge, clear, clear_run, delete refused); run again, new settings, new inputs and a workflow
of a refit keep it a refit. Seconds on the CPU.

    CELERIS_DEVICE=cpu pytest -q tests/test_ctfrefit.py
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import pipeline as pl
from celeris import scheduler
from celeris.engine import Optics, ctf_2d, freqs
from celeris.jobs import new_job
from celeris.project import Project

APIX, N, DIAM = 1.5, 768, 120.0
DFS = (12000.0, 18000.0)
needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


def _signal(rng, df):
    """White noise through a CTF at defocus df (Thon rings), with a few dark blobs to pick, as counts."""
    o = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(N, "cpu")
    p = torch.zeros(1, 6)
    p[0, 0], p[0, 1], p[0, 5] = df, df * 0.97, 1.0
    c = ctf_2d(p, o, fy, fx, N * APIX, bfactor=False)[0]
    k = torch.sqrt((fy[:, None] / (N * APIX)) ** 2 + (fx[None, :] / (N * APIX)) ** 2)
    noise = torch.fft.rfft2(torch.as_tensor(rng.standard_normal((N, N)).astype(np.float32)))
    img = torch.fft.irfft2(noise * c * torch.exp(-60 * k ** 2), s=(N, N)).numpy()
    img = img / img.std()
    yy, xx = np.mgrid[:N, :N]
    s = DIAM / APIX / 4
    for x, y in rng.uniform(DIAM / APIX, N - DIAM / APIX, (6, 2)):
        img -= 2.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return img


def _movies(root, dfs=DFS, frames=4, seed=0):
    import mrcfile
    rng = np.random.default_rng(seed)
    out = []
    for i, df in enumerate(dfs):
        sig = _signal(rng, df)
        fr = np.stack([25 + 2.0 * sig + 1.5 * rng.standard_normal((N, N)) for _ in range(frames)]).astype(np.float32)
        f = os.path.join(root, "raw", f"mov{i}.mrcs")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with mrcfile.new(f, overwrite=True) as m:
            m.set_data(fr)
            m.voxel_size = APIX
        out.append(f)
    return out


def _source(tmp_path, dfs=DFS, **kw):
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(_movies(str(tmp_path), dfs))
    s = dict(apix=APIX, dose_total=8, patches=0, figures="none", defocus_min_a=5000.0, defocus_max_a=30000.0,
             ctf_res_lo_a=30.0, ctf_res_hi_a=5.0, patch_ctf="off")
    s.update(kw)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(**s))
    pl.run(prj, [mc], log=lambda *a: None)
    return prj, imp, prj.job(mc.id)


def _mean_df(mi):
    return dict(zip(mi["movie_id"].astype(int), 0.5 * (mi["defocus_u"] + mi["defocus_v"])))


def _stats(prj, j, mv):
    with open(os.path.join(j.data_path, "Stats", mv["subdir"] or "", mv["stem"] + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


@needs_device
def test_refit_reproduces_the_fit_and_keeps_the_motion(tmp_path):
    prj, imp, mc = _source(tmp_path)
    src = prj.micrographs(mc)
    assert len(src) == 2 and all(abs(_mean_df(src)[int(m)] - 0.985 * d) < 400 for m, d in
                                 zip(prj.movies()["id"], DFS)), src[["defocus_u", "defocus_v"]]
    rj = new_job(prj, "RefitCtf", {"micrographs": mc.id}, {})
    assert rj.type == "MotionCtf" and rj.params["refit_from"] == mc.id and rj.inputs == [mc.id]
    assert prj.ancestor(rj, "Import").id == imp.id and "given_ctf" not in rj.params
    for k in ("ctf_res_lo_a", "ctf_res_hi_a", "defocus_min_a", "defocus_max_a", "apix", "dose_total", "patches"):
        assert rj.params[k] == mc.params[k]                    # the source's settings where none were given
    out = pl.run(prj, [rj], log=lambda *a: None)
    assert out["processed"] == 2
    rj = prj.job(rj.id)
    new = prj.micrographs(rj)
    a, b = _mean_df(src), _mean_df(new)
    assert set(a) == set(b)
    for m in a:                                                # the fit of the dose-weighted sum: the same defocus
        assert abs(a[m] - b[m]) < 0.01 * a[m], (a, b)
    s0, s1 = src.set_index("movie_id"), new.set_index("movie_id")
    assert (s0["path"] == s1["path"]).all()                    # the source's files, read in place
    assert not os.path.isdir(os.path.join(rj.data_path, "Micrographs"))
    assert (s0[["apix", "ny", "nx"]] == s1[["apix", "ny", "nx"]]).all().all()
    for m in a:
        mv = prj.movie(int(m))
        st0, st1 = _stats(prj, mc, mv), _stats(prj, rj, mv)
        for k in ("frames", "motion_path_a", "shifts", "movie", "micrograph", "apix", "shape", "local"):
            assert st0.get(k) == st1.get(k), k                  # motion values kept
        assert st1["refit_from"] == mc.name and st1["defocus_u"] == pytest.approx(s1.loc[m, "defocus_u"])
        meta = json.loads(s1.loc[m, "meta"])
        assert meta["frames"] == 4 and meta["refit_from"] == mc.name and "ice_share" in meta
        assert os.path.exists(os.path.join(rj.data_path, "Regions", mv["subdir"] or "", mv["stem"] + ".npz"))
    summ = prj.summary_of(rj)
    assert summ["refit_of"] == mc.name and summ["micrographs"] == 2
    assert summ["refit_compare"]["defocus_change_abs_median_a"] < 0.01 * min(DFS)
    assert rj.status == "finished"
    assert pl.run(prj, [rj], log=lambda *a: None)["processed"] == 0   # done: nothing again


@needs_device
def test_other_settings_change_the_fit(tmp_path):
    prj, imp, mc = _source(tmp_path)
    # a range without the true defocus (12,000 A) but with twice it: CTF^2 at 2 x the defocus is zero at every zero of
    # the true one, so the fit (envelope kept positive) is ~24,000 A, in range; no decoy-tested ring window holds it,
    # so it is flagged "no_window" (with the envelope free in sign it was an anti-correlated fit at the lower bound)
    near = new_job(prj, "RefitCtf", {"micrographs": mc.id}, dict(defocus_min_a=20000, defocus_max_a=40000,
                                                                  junk_mask="off"))
    assert near.params["defocus_min_a"] == 20000 and near.params["ctf_res_hi_a"] == mc.params["ctf_res_hi_a"]
    pl.run(prj, [near], log=lambda *a: None)
    mi = prj.micrographs(near).set_index("movie_id")
    m12 = int(prj.movies()["id"].iloc[0])                     # true defocus 12,000 A: outside 20,000-40,000
    meta = json.loads(mi.loc[m12, "meta"])
    assert meta.get("ctf_failed_code") in ("bound", "no_window"), meta   # untrusted: a bound or no ring window holds
    assert "ice_share" not in meta and not os.path.isdir(os.path.join(near.data_path, "Regions"))   # junk_mask off
    s = prj.summary_of(prj.job(near.id))
    assert s["refit_compare"]["defocus_change_abs_median_a"] > 1000
    far = new_job(prj, "RefitCtf", {"micrographs": mc.id}, dict(defocus_min_a=25000, defocus_max_a=34000,
                                                                 junk_mask="off"), label="far")
    pl.run(prj, [far], log=lambda *a: None)           # neither defocus nor a multiple of it in range: at the bound
    meta = json.loads(prj.micrographs(far).set_index("movie_id").loc[m12, "meta"])
    assert "at a bound" in (meta.get("ctf_failed") or ""), meta
    band = new_job(prj, "RefitCtf", {"micrographs": mc.id}, dict(ctf_res_hi_a=9.0), label="band")
    pl.run(prj, [band], log=lambda *a: None)
    rings = {j.id: dict(zip(prj.micrographs(j)["movie_id"].astype(int),
                            [json.loads(m)["ctf_rings"] for m in prj.micrographs(j)["meta"]])) for j in (mc, band)}
    for m, r in rings[mc.id].items():                         # Thon rings in the fit band: 30-9 A holds fewer than
        assert rings[band.id][m] < 0.75 * r, rings            # the source's 30-5 A


@needs_device
def test_pick_and_extract_on_a_refit(tmp_path):
    prj, imp, mc = _source(tmp_path)
    rj = new_job(prj, "RefitCtf", {"micrographs": mc.id}, dict(cs_mm=2.0))
    pk = pl.pick_job(prj, rj, pl.PickSettings(diameter_a=DIAM, figures="none", blob_shape="disk"))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, box_px=64))
    pl.run(prj, [rj, pk, ex], log=lambda *a: None)             # one chain: the micrograph stays in memory
    assert prj.job(rj.id).params["cs_mm"] == 2.0 and pl.optics_of(prj, ex).cs_mm == 2.0
    parts = prj.particles(ex)
    assert len(parts) > 0
    df = _mean_df(prj.micrographs(rj))
    got = parts.groupby("movie_id")[["defocus_u", "defocus_v"]].mean()
    for m, r in got.iterrows():                                # the particles' CTF: the refit's
        assert abs(0.5 * (r["defocus_u"] + r["defocus_v"]) - df[int(m)]) < 1.0
    pk2 = pl.pick_job(prj, rj, pl.PickSettings(diameter_a=DIAM, figures="none", blob_shape="disk"), label="again")
    pl.run(prj, [pk2], log=lambda *a: None)                    # a Pick alone reads the source's files
    assert len(prj.pick_table(pk2)) == 2
    from celeris import micview
    assert micview._mc_job(prj, pk2).id == rj.id


@needs_device
def test_refit_beside_a_running_source(tmp_path, monkeypatch):
    """Queued with follow on a MotionCtf running elsewhere: it starts once the source has a micrograph, refits what
    is there, then what comes, and ends after the source."""
    monkeypatch.setattr(pl, "FOLLOW_POLL_S", 0.2)
    prj, imp, mc = _source(tmp_path)
    ids = sorted(int(m) for m in prj.movies()["id"])
    with prj._db() as c:                                       # the second micrograph not made yet
        row = c.execute("SELECT * FROM micrographs WHERE job_id=? AND movie_id=?", (mc.id, ids[1])).fetchone()
        c.execute("DELETE FROM micrographs WHERE job_id=? AND movie_id=?", (mc.id, ids[1]))
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    try:
        prj.set_status(prj.job(mc.id), "running")
        prj.update_params(prj.job(mc.id), run_pid=p.pid, run_host=socket.gethostname(), run_started=time.time())
        rj = scheduler.queue_job(prj, "RefitCtf", {"micrographs": mc.id}, {}, params=dict(follow=True))
        rj = prj.job(rj.id)
        assert rj.type == "MotionCtf" and rj.params["follow"] is True and rj.status == "queued"
        assert scheduler.beside(prj, rj).id == mc.id
        assert pl.followed(prj, [rj]).id == mc.id
        out, err = {}, []

        def work():
            try:
                out.update(pl.run(prj, [rj], log=lambda *a: None))
            except Exception as e:                   # noqa: BLE001
                err.append(e)
        th = threading.Thread(target=work, daemon=True)
        th.start()
        t0 = time.time()
        while len(prj.micrographs(rj)) < 1 and time.time() - t0 < 60:
            time.sleep(0.1)
        assert len(prj.micrographs(rj)) == 1 and th.is_alive()
        with prj._db() as c:
            c.execute(f"INSERT INTO micrographs VALUES ({','.join('?' * len(row))})", tuple(row))
        prj.set_status(prj.job(mc.id), "finished")
        th.join(60)
        assert not th.is_alive() and not err, err
        assert out["status"] == "finished" and sorted(prj.micrographs(rj)["movie_id"].astype(int)) == ids
    finally:
        p.kill()
        p.wait()


def test_form_starts_from_the_source_and_refusals(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "m0.tif").write_bytes(b"x" * 64)
    imp = prj.import_movies([str(raw / "m0.tif")])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none", cs_mm=0.01,
                                                   ctf_res_hi_a=6.0))
    from celeris.jobworkflows import context
    c = context(prj, "RefitCtf", {"micrographs": mc.id})
    assert c["settings"]["cs_mm"] == 0.01 and c["settings"]["ctf_res_hi_a"] == 6.0 and c["job_source"] == mc.name
    assert "cs_mm" in c["from_job"] and c["why"]["cs_mm"] == mc.name
    assert context(prj, "RefitCtf", {})["settings"] == {}
    with pytest.raises(ValueError, match="MotionCtf"):
        new_job(prj, "RefitCtf", {"micrographs": imp.id}, {})
    with pytest.raises(ValueError, match="low-resolution end"):
        new_job(prj, "RefitCtf", {"micrographs": mc.id}, dict(ctf_res_lo_a=4.0))
    with pytest.raises(ValueError, match="ctf"):
        new_job(prj, "RefitCtf", {"micrographs": mc.id}, dict(ctf="maybe"))
    prj.update_params(mc, phase_shift=True)
    with pytest.raises(ValueError, match="phase shifts"):
        new_job(prj, "RefitCtf", {"micrographs": mc.id}, {})
    prj.update_params(mc, phase_shift=False, purged=True)
    with pytest.raises(ValueError, match="purged"):
        new_job(prj, "RefitCtf", {"micrographs": mc.id}, {})
    prj.update_params(mc, purged=False, given_ctf="x.json", live=True, unreadable={"m0": 2})
    rj = new_job(prj, "RefitCtf", {"micrographs": mc.id}, dict(junk_mask="on"))
    assert rj.params["junk_mask"] == "on" and rj.params["cs_mm"] == 0.01
    assert not {"given_ctf", "live", "unreadable"} & set(rj.params) and rj.params["run_pid"] == os.getpid()
    from celeris.jobinputs import suggest_next
    assert any(s["type"] == "RefitCtf" and s["inputs"] == {"micrographs": mc.id} for s in suggest_next(prj, mc.id))


@needs_device
def test_refit_of_a_refit_and_an_estimated_gain(tmp_path, monkeypatch):
    """A source with gain "estimate": the refit estimates nothing (no movie is read) and readers of its movies take
    the estimate of the job that corrected their motion; a refit of a refit reads the first job's files."""
    from celeris import ctfrefit, gainest
    prj, imp, mc = _source(tmp_path)
    prj.update_params(mc, gain=gainest.ESTIMATE)
    called = []
    monkeypatch.setattr(gainest, "ensure", lambda *a, **k: called.append(a) or {})
    r1 = new_job(prj, "RefitCtf", {"micrographs": mc.id}, {})
    assert pl.run(prj, [r1], log=lambda *a: None)["processed"] == 2 and not called
    r2 = new_job(prj, "RefitCtf", {"micrographs": r1.id}, dict(cs_mm=2.0))
    assert ctfrefit.source_of(prj, r2).id == r1.id and ctfrefit.motion_source(prj, r2).id == mc.id
    assert pl.run(prj, [r2], log=lambda *a: None)["processed"] == 2
    p0, p2 = (prj.micrographs(j).set_index("movie_id")["path"] for j in (mc, r2))
    assert (p0 == p2).all()
    seen = []
    monkeypatch.setattr(gainest, "movie_gain", lambda project, job, *a, **k: seen.append(job.id) or (None, "", {}))
    mv = prj.movie(int(prj.movies()["id"].iloc[0]))
    pl.movie_gain(prj, prj.job(r2.id), mv, np.zeros((2, 8, 8), np.float32))
    assert seen == [mc.id]


@needs_device
def test_the_source_of_a_refit_keeps_its_micrographs(tmp_path):
    """A refit reads its source's micrograph files in place: clearing, purging, clearing a run of and force-deleting the
    source are refused while the refit is there (and purging the refit itself: it has no micrographs of its own); the
    storage page says so; deleted together (delete_tree) or after the refit, the source goes as any job."""
    from celeris import clearing, ctfrefit, storage
    prj, imp, mc = _source(tmp_path)
    rj = new_job(prj, "RefitCtf", {"micrographs": mc.id}, {})
    pl.run(prj, [rj], log=lambda *a: None)
    r2 = new_job(prj, "RefitCtf", {"micrographs": rj.id}, dict(cs_mm=2.0))     # a refit of the refit: mc's files too
    pl.run(prj, [r2], log=lambda *a: None)
    rj, r2 = prj.job(rj.id), prj.job(r2.id)
    files = list(prj.micrographs(mc)["path"].map(prj.abs))
    assert ctfrefit.readers(prj) == {mc.id: sorted([rj.name, r2.name]), rj.id: [r2.name]}
    for f in (lambda: prj.purge(mc), lambda: prj.clear_run(mc), lambda: prj.delete_job(mc, force=True)):
        with pytest.raises(ValueError, match="in place"):
            f()
    with pytest.raises(ValueError, match="CTF refit"):
        prj.purge(rj)
    p = clearing.plan(prj, [mc.name])
    assert not p["jobs"] and rj.name in p["refused"][0]["why"] and "in place" in p["refused"][0]["why"]
    row = next(x for x in storage._measure(prj, {})["jobs"] if x["id"] == mc.id)
    assert not row["purge_ok"] and "in place" in row["purge_why"] and "in place" in row["clear_why"], row
    assert all(os.path.isfile(f) for f in files)               # nothing moved
    assert prj.job(mc.id).status == "finished" and not prj.job(mc.id).params.get("purged")
    prj.delete_job(r2)                                          # the refits gone: the source is an ordinary job again
    prj.delete_job(rj)
    assert ctfrefit.readers(prj) == {}
    assert prj.purge(mc) > 0 and not any(os.path.isfile(f) for f in files)


@needs_device
def test_delete_tree_takes_the_refit_first(tmp_path):
    prj, imp, mc = _source(tmp_path)
    rj = new_job(prj, "RefitCtf", {"micrographs": mc.id}, {})
    pl.run(prj, [rj], log=lambda *a: None)
    prj.delete_tree(mc, confirm=2)
    assert prj.job(mc.id).status == "deleted" and prj.job(rj.id).status == "deleted"


@needs_device
def test_a_refit_run_again_or_changed_fits_the_ctf_again(tmp_path):
    """Run again, new settings, new inputs and a workflow of a refit keep it a refit (params refit_from, the source's
    motion settings): it fits the CTF of the micrographs again, it never corrects the movies' motion again."""
    from celeris import jobworkflows
    prj, imp, mc = _source(tmp_path)
    rj = new_job(prj, "RefitCtf", {"micrographs": mc.id}, dict(cs_mm=2.0))
    pl.run(prj, [rj], log=lambda *a: None)
    again = scheduler.queue_rerun(prj, rj.id)                  # finished: the same job, queued as itself
    assert again.id == rj.id and again.params["refit_from"] == mc.id and again.status == "queued"
    assert pl.run(prj, [again], log=lambda *a: None)["processed"] == 0
    prj.set_status(prj.job(rj.id), "finished")
    q = scheduler.queue_job(prj, "RefitCtf", {"micrographs": mc.id}, dict(ctf_res_hi_a=6.0), label="q")
    assert prj.job(q.id).status == "queued"
    q = scheduler.change_settings(prj, q, {"cs_mm": 2.5, "defocus_max_a": None})
    assert q.type == "MotionCtf" and q.params["refit_from"] == mc.id and q.params["cs_mm"] == 2.5
    assert q.params["ctf_res_hi_a"] == 6.0 and q.params["defocus_max_a"] == mc.params["defocus_max_a"]
    assert q.params["keep_halves"] == 0 and q.params["movies"] == imp.id
    n = scheduler.change_inputs(prj, q, {"micrographs": rj.id})   # on the first refit: made again by its form
    assert n.id != q.id and n.type == "MotionCtf" and n.params["refit_from"] == rj.id and n.inputs == [rj.id]
    assert n.params["cs_mm"] == 2.5 and n.params["ctf_res_hi_a"] == 6.0 and prj.job(q.id).status == "deleted"
    out = pl.run(prj, [prj.job(n.id)], log=lambda *a: None)
    assert out["processed"] == 2 and not os.path.isdir(os.path.join(prj.job(n.id).data_path, "Micrographs"))
    assert (prj.micrographs(n).set_index("movie_id")["path"] == prj.micrographs(mc).set_index("movie_id")["path"]).all()
    w = jobworkflows.capture(prj, [mc.id, rj.id])["workflow"]
    row = next(x for x in w["jobs"] if x["from"] == rj.name)
    assert row["type"] == "RefitCtf" and row["inputs"] == {"micrographs": {"job": "motionctf"}}
    assert row["values"].get("cs_mm") == 2.0


def test_a_queued_source_replaced_takes_its_refit_along(tmp_path):
    """New inputs for a queued MotionCtf with a refit queued on it: the refit follows the new job (inputs, refit_from,
    the motion settings it takes from it), and the old one goes to the Trash."""
    prj = Project(str(tmp_path / "prj"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k in ("a", "b"):
        (raw / f"{k}.tif").write_bytes(k.encode() * 64)
    i1 = prj.import_movies([str(raw / "a.tif")], label="one")
    i2 = prj.import_movies([str(raw / "b.tif")], label="two")
    mc = scheduler.queue_job(prj, "MotionCtf", {"movies": i1.id}, dict(apix=APIX, dose_total=40, figures="none"))
    rq = scheduler.queue_job(prj, "RefitCtf", {"micrographs": mc.id}, dict(cs_mm=2.0))
    n = scheduler.change_inputs(prj, mc, {"movies": i2.id})
    rq = prj.job(rq.id)
    assert rq.params["refit_from"] == n.id and rq.inputs == [n.id] and rq.params["movies"] == i2.id
    assert rq.params["cs_mm"] == 2.0 and prj.job(mc.id).status == "deleted"


@needs_device
def test_readers_of_a_refits_movies_take_the_sources_settings(tmp_path):
    """A refit made before its source ran, the source's motion settings changed after it (scheduler.change_settings
    works in place on a queued job): a reader of the refit's movies (Polish) reads them as the source corrected them -
    its flip_y and frame window at read time, not the copy made with the refit - and positions on the refit's
    micrographs are positions on the source's."""
    from celeris import ctfrefit, polish
    from celeris.deeppick import frame_mismatch
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(_movies(str(tmp_path)))
    s = dict(apix=APIX, dose_total=8, patches=0, figures="none", defocus_min_a=5000.0, defocus_max_a=30000.0,
             ctf_res_lo_a=30.0, ctf_res_hi_a=5.0, patch_ctf="off")
    mc = pl.motion_job(prj, imp, pl.MotionSettings(**s))
    rj = new_job(prj, "RefitCtf", {"micrographs": mc.id}, {})
    assert "movie_frames" not in rj.params and not rj.params.get("flip_y")
    prj.update_params(prj.job(mc.id), flip_y=True, first_frame=1)
    pl.run(prj, [prj.job(mc.id)], log=lambda *a: None)
    assert pl.run(prj, [prj.job(rj.id)], log=lambda *a: None)["processed"] == 2
    mc, rj = prj.job(mc.id), prj.job(rj.id)
    assert ctfrefit.motion_source(prj, rj).id == mc.id
    m = int(prj.movies()["id"].iloc[0])
    a, b = polish._movie_frames(prj, mc, m), polish._movie_frames(prj, rj, m)
    assert a.shape[0] == 3 and a.shape == b.shape                # frames 1..3 of 4, as the source kept them
    assert torch.equal(torch.as_tensor(a.real), torch.as_tensor(b.real))
    assert frame_mismatch(prj, rj, mc) == "" and frame_mismatch(prj, mc, rj) == ""


def test_a_refits_gain_is_read_with_its_sources_rule_and_orientation(tmp_path, monkeypatch):
    """A refit made before its source oriented its first movie: Polish and pipeline.movie_gain take the gain file,
    the orientation rule (gain_orient_model) and the recorded orientation from the source when they read the movies;
    a reader with no orientation recorded anywhere finds it on the frames with the source's rule and records it in
    its own params only."""
    from celeris import polish
    from celeris import preprocess as pp
    prj = Project(str(tmp_path / "prj"))
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "m0.tif").write_bytes(b"x" * 64)
    (tmp_path / "gain.mrc").write_bytes(b"\0")            # (made: a missing gain is refused on movies that are there)
    imp = prj.import_movies([str(raw / "m0.tif")])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none",
                                                   gain=str(tmp_path / "gain.mrc")))
    rj = new_job(prj, "RefitCtf", {"micrographs": mc.id}, {})
    assert pp.gain_orient_model(mc.params) == 2 and "gain_orientation" not in rj.params
    real_gain_for = pl.gain_for
    calls = []

    def fake(path, fr, orientation=None, log=print, model=1, refind=False, flip=None, owner=None):
        calls.append((path, orientation, model))
        return None, "flip x"
    from celeris import pipeline_movie  # (split: patched where used)
    for _mod in (pl, pipeline_movie):
        monkeypatch.setattr(_mod, "gain_for", fake)
    fr = np.zeros((3, 8, 8), np.float32)
    r1 = prj.new_job("Polish", {}, [rj], "p1")
    assert polish.gain_orientation(prj, r1, prj.job(rj.id), fr) == "flip x"
    assert calls == [(str(tmp_path / "gain.mrc"), None, 2)]     # the source's rule (the refit's copy: rule 1)
    assert prj.job(r1.id).params["gain_orientation"] == "flip x" and "gain_orientation" not in prj.job(mc.id).params
    prj.update_params(prj.job(mc.id), gain_orientation="rotate 90", gain=str(tmp_path / "other.mrc"))
    r2 = prj.new_job("Polish", {}, [rj], "p2")                  # the source has run since: its orientation
    assert polish.gain_orientation(prj, r2, prj.job(rj.id), fr) == "rotate 90" and len(calls) == 1
    mv = prj.movie(int(prj.movies()["id"].iloc[0]))
    pl.movie_gain(prj, prj.job(rj.id), mv, fr, "rotate 90")
    assert calls[-1] == (str(tmp_path / "other.mrc"), "rotate 90", 2)   # the gain the source has now
    # a reader passing "" (none recorded: Denoise) gets the orientation found on the frames, not a KeyError
    monkeypatch.setattr(pp, "read_gain", lambda path: np.ones((8, 8), np.float32))
    monkeypatch.setattr(pp, "orient_gain", lambda g, f, log=print, return_name=False, model=1: (g, f"found by {model}"))
    pl._gain_cache.clear()
    assert real_gain_for("g.mrc", fr, "", model=2)[1] == "found by 2"
