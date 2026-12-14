# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Extract form's indices (particleindex.py) and its preview: an alignment's index and a pick job's kept uids agree
with joins of the whole tables, a table written again makes its index again, the re-centring sources and the cut
particles are those the whole-table code gives, and a synthetic project of 2 M picks answers the form within seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_particle_index.py
"""
import os
import time

import numpy as np
import pytest

from celeris import particleindex as pix
from celeris import pipeline as pl
from celeris.project import Project, particle_uids

APIX, NY, NX = 2.0, 600, 800


def _project(tmp_path, n_mics=6, per_mic=40, kept=30, mic_file=True, seed=0):
    """Import -> MotionCtf -> Pick -> Extract (of the kept picks), made through the catalog and the tables: n_mics
    micrographs (all one micrograph file when mic_file: the preview cuts from it), per_mic candidates, the first
    `kept` of each kept."""
    g = np.random.default_rng(seed)
    p = Project(str(tmp_path / "p"))
    imp = p.new_job("Import", {}, [], "i")
    with p._db() as c:
        c.executemany("INSERT INTO movies VALUES (?,?,?,?,?,?,?)",
                      [(i, f"/m/m{i}.tif", f"m{i}", "", f"fp{i}", imp.id, 1.0) for i in range(1, n_mics + 1)])
    p.set_status(imp, "finished", {})
    mc = p.new_job("MotionCtf", dict(apix=APIX, bin=1, kv=300, cs_mm=2.7, amp_contrast=0.1), [imp], "mc")
    rel = f"data/{mc.id:03d}/Micrographs/m.mrc"
    if mic_file:
        os.makedirs(os.path.dirname(p.abs(rel)), exist_ok=True)
        img = g.standard_normal((NY, NX)).astype(np.float32)
        p.write_mrc(p.abs(rel), img, APIX, "float16")
    with p._db() as c:
        c.executemany("INSERT INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      [(mc.id, i, rel, APIX, NY, NX, 2e4 + 10 * i, 2.1e4, 0.0, 3.0, "{}", 1.0)
                       for i in range(1, n_mics + 1)])
    p.set_status(mc, "finished", {})
    pick = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=100.0), [mc], "pk")
    mv = np.repeat(np.arange(1, n_mics + 1), per_mic).astype(np.uint32)
    x = np.round(g.uniform(0, NX * APIX, len(mv)), 1).astype(np.float32)
    y = np.round(g.uniform(0, NY * APIX, len(mv)), 1).astype(np.float32)
    keep = np.tile(np.arange(per_mic) < kept, n_mics)
    p.table(pick, "picks").write(dict(x_a=x, y_a=y, keep=keep, score=g.random(len(mv)).astype(np.float32)), mv)
    with p._db() as c:
        c.executemany("INSERT INTO picks VALUES (?,?,?,?,?,?,?)",
                      [(pick.id, i, "picks", per_mic, kept, 0.5, 1.0) for i in range(1, n_mics + 1)])
    p.set_status(pick, "finished", {})
    ex = p.new_job("Extract", dict(micrographs=mc.id, picks=pick.id, src_box=64, box=32, out_apix=4.0, recenter=0,
                                   select=0), [pick], "ex")
    xy = np.stack([x, y], 1)[keep].astype(np.float64)
    uid = np.concatenate([particle_uids(f"fp{m}", xy[mv[keep] == m]) for m in range(1, n_mics + 1)])
    p.table(ex, "particles").write(dict(uid=uid, x_a=xy[:, 0].astype(np.float32), y_a=xy[:, 1].astype(np.float32),
                                        slice=np.arange(len(uid), dtype=np.uint32),
                                        score=g.random(len(uid)).astype(np.float32)), mv[keep])
    p.set_status(ex, "finished", dict(particles=len(uid)))
    return p, mc, pick, ex


def _alignment(p, ex, kind="Class2D", frac=1.0, shift=(6.0, -4.0), seed=1, label="al", used=True):
    """A finished alignment of a share of an extraction's particles with random shifts about `shift`."""
    g = np.random.default_rng(seed)
    e = p.table(ex, "particles").read(["uid"])
    take = np.sort(g.permutation(len(e["uid"]))[:int(frac * len(e["uid"]))])
    n = len(take)
    j = p.new_job(kind, dict(particles=ex.id), [ex], label)
    cols = dict(uid=e["uid"][take], shift_x_a=(shift[0] + g.standard_normal(n)).astype(np.float32),
                shift_y_a=(shift[1] + g.standard_normal(n)).astype(np.float32),
                maxprob=g.random(n).astype(np.float32))
    if used:
        cols["used"] = g.random(n) < 0.9
    p.table(j, "particles").write(cols, e["movie"][take])
    p.set_status(j, "finished", {})
    return j


def _reference_centres(p, rj):
    """The whole-table join (the code before the indices: every column of both tables read)."""
    al = p.table(rj, "particles").read()
    if "used" in al:
        al = {k: v[np.asarray(al["used"], bool)] for k, v in al.items()}
    ex0 = p.aligned_particles(rj)
    e = p.table(ex0, "particles").read()
    o = np.argsort(e["uid"])
    pos = np.searchsorted(e["uid"][o], al["uid"])
    ok = pos < len(o)
    ok[ok] = e["uid"][o[pos[ok]]] == al["uid"][ok]
    r = o[pos[ok]]
    cx, cy = e["x_a"][r].astype(np.float64), e["y_a"][r].astype(np.float64)
    px = cx - (e["dx_a"][r] if "dx_a" in e else 0)
    py = cy - (e["dy_a"][r] if "dy_a" in e else 0)
    centre = np.stack([cx + al["shift_x_a"][ok], cy + al["shift_y_a"][ok]], 1)
    score = al["maxprob"][ok] if "maxprob" in al else (e["score"][r] if "score" in e else np.zeros(len(r)))
    return al["uid"][ok], centre, np.stack([px, py], 1), score, np.asarray(e["movie"])[r], ex0.id


def _reference_sources(p, pj):
    """recenter_sources as the whole-table code made it."""
    pj = p.job(pj)
    jt = p.jobs()
    fin = jt[(jt["status"] == "finished") & jt["type"].isin(pl.ALIGN_TYPES)]
    pt = p.pick_table(pj)
    n_picks = int(pt["n_kept"].sum()) if len(pt) else 0
    z = p.table(pj, "picks").read(["x_a", "y_a", "keep"])
    keep = np.asarray(z["keep"], bool)
    mv, xy = np.asarray(z["movie"])[keep], np.stack([z["x_a"], z["y_a"]], 1)[keep]
    fp = p.movies().set_index("id")["fingerprint"]
    uids = np.sort(np.concatenate([particle_uids(fp.loc[int(m)], xy[mv == m]) for m in np.unique(mv)]))
    out = []
    for r in fin.sort_values("id", ascending=False).itertuples():
        rj = p.job(int(r.id))
        try:
            uid, centre, pick, _s, _m, ex0 = _reference_centres(p, rj)
        except (ValueError, KeyError):
            continue
        if not len(uid) or len(np.unique(uid)) < len(uid):
            continue
        inside = (np.ones(len(uid), bool) if int(p.job(ex0).params.get("picks") or -1) == pj.id
                  else np.isin(uid, uids))
        if inside.sum() < 0.9 * len(uid):
            continue
        d = np.linalg.norm(centre[inside] - pick[inside], axis=1)
        out.append(dict(id=rj.id, name=rj.name, type=rj.type, label=rj.label, particles=int(inside.sum()),
                        picks=n_picks, extraction=p.job(ex0).name,
                        shift_median_a=round(float(np.median(d)), 1), shift_p95_a=round(float(np.percentile(d, 95)), 1)))
    return out


def test_indices_match_the_whole_tables(tmp_path):
    p, mc, pick, ex = _project(tmp_path)
    a1 = _alignment(p, ex, "Class2D", 1.0, (6.0, -4.0), label="a1")
    a2 = _alignment(p, ex, "Refine3D", 0.5, (-3.0, 9.0), label="a2", used=False)
    nosh = p.new_job("Class2D", dict(particles=ex.id), [ex], "noshifts")     # a table without shifts: not offered
    p.table(nosh, "particles").write(dict(uid=np.arange(3, dtype=np.int64)), np.ones(3, np.uint32))
    p.set_status(nosh, "finished", {})
    # a pick job at the same positions (a copy) and one at other positions
    same = p.new_job("ReviewPicks", dict(micrographs=mc.id), [pick], "same")
    z = p.table(pick, "picks").read()
    p.table(same, "picks").write({k: v for k, v in z.items() if k != "movie"}, z["movie"])
    with p._db() as c:
        c.execute("INSERT INTO picks SELECT ?, movie_id, path, n_candidates, n_kept, threshold, created FROM picks "
                  "WHERE job_id=?", (same.id, pick.id))
    p.set_status(same, "finished", {})
    other = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=100.0), [mc], "other")
    p.table(other, "picks").write(dict(x_a=z["x_a"] + 50, y_a=z["y_a"], keep=z["keep"]), z["movie"])
    p.set_status(other, "finished", {})

    z = p.table(pick, "picks").read(["x_a", "y_a", "keep"])
    k = np.asarray(z["keep"], bool)
    want = np.sort(np.concatenate([particle_uids(f"fp{m}", np.stack([z["x_a"], z["y_a"]], 1)[k][z["movie"][k] == m])
                                   for m in np.unique(z["movie"][k])]))
    assert np.array_equal(pix.pick_uids(p, pick), want) and np.array_equal(pl.pick_uids(p, pick), want)
    assert os.path.isfile(pix.index_path(pick, "pick_uids.npz"))
    for rj in (a1, a2):
        m = pix.align_meta(p, rj)
        uid, centre, pk, *_ = _reference_centres(p, rj)
        d = np.linalg.norm(centre - pk, axis=1)
        assert m["ok"] and m["n"] == len(uid) and m["unique"] and m["extraction"] == ex.id
        assert m["extraction_picks"] == pick.id
        assert m["shift_median_a"] == round(float(np.median(d)), 1) and m["shift_p95_a"] == round(float(np.percentile(d, 95)), 1)
        got = pl._aligned_centres(p, rj)                     # (only the columns used: the same arrays)
        ref = _reference_centres(p, rj)
        for a, b in zip(got[:4] + got[5:], ref):
            assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not pix.align_meta(p, nosh)["ok"]
    for pj in (pick, same, other):
        assert pl.recenter_sources(p, pj) == _reference_sources(p, pj), pj.name
    assert [d["id"] for d in pl.recenter_sources(p, same)] == [a2.id, a1.id] and pl.recenter_sources(p, other) == []
    assert pl.recenter_source(p, pick, a1.id) == pl.recenter_sources(p, pick)[1]
    assert pl.recenter_source(p, other, a1.id) is None and pl.recenter_source(p, pick, nosh.id) is None
    # the index is the folder's hidden cache: the Files list and the integrity walk skip it
    assert os.path.isfile(pix.index_path(a1, "align.json"))
    from celeris import integrity
    assert integrity.output_files(p, a1) and not any(".index" in f for f in integrity.output_files(p, a1))
    # the movie subset the preview reads: the same rows as the whole-table answer restricted to those micrographs
    full = pl.recentred_positions(p, pick, a1.id)
    part = pl.recentred_positions(p, pick, a1.id, movies=[2, 5])
    assert sorted(part) == [2, 5]
    for m in (2, 5):
        for a, b in zip(part[m][:4], full[m][:4]):
            assert np.array_equal(a, b)
    part = pl.recentred_positions(p, same, a1.id, movies=[3])        # another pick job: its own picks' uids there
    assert np.array_equal(part[3][0], full[3][0])


def test_stale_indices_are_made_again(tmp_path):
    p, mc, pick, ex = _project(tmp_path)
    a = _alignment(p, ex, "Class2D", 1.0, (6.0, -4.0))
    m0 = pl.recenter_sources(p, pick)[0]
    assert m0["shift_median_a"] == pytest.approx(np.hypot(6, 4), abs=1.0)
    stamp = pix.align_meta(p, a)["stamps"]
    # the job run again: new shifts in its table -> its index is made again at the next read
    e = p.table(a, "particles").read()
    p.table(a, "particles").write(dict({k: v for k, v in e.items() if k != "movie"},
                                       shift_x_a=np.full(len(e["uid"]), 30.0, np.float32),
                                       shift_y_a=np.zeros(len(e["uid"]), np.float32)), e["movie"])
    m1 = pl.recenter_sources(p, pick)[0]
    assert m1["shift_median_a"] == 30.0 and pix.align_meta(p, a)["stamps"] != stamp
    assert m1 == _reference_sources(p, pick)[0]
    # picks re-thresholded (the table rewritten): the kept uids follow
    u0 = pix.pick_uids(p, pick)
    p.table(pick, "picks").rewrite(lambda cols, mv: dict(cols, keep=np.zeros(len(mv), bool)))
    assert len(u0) and len(pix.pick_uids(p, pick)) == 0
    # a pick job's index made at the end of its run (scheduler.run_job -> after_run), and an alignment's
    for f in (pix.index_path(pick, "pick_uids.npz"), pix.index_path(a, "align.json")):
        os.remove(f)
    pix.after_run(p, pick)
    pix.after_run(p, a)
    assert os.path.isfile(pix.index_path(pick, "pick_uids.npz")) and os.path.isfile(pix.index_path(a, "align.json"))


def test_preview_cuts_as_the_whole_micrograph(tmp_path):
    """The preview reads only the rows its crops need (_cuts): the crops are those of the whole micrograph (_cut),
    at the edges too; the box-only answer has the box's pictures of the same particles."""
    import mrcfile
    from celeris import jobview as jv
    p, mc, pick, ex = _project(tmp_path)
    path = p.abs(p.micrographs(mc)["path"].iloc[0])
    with mrcfile.open(path, permissive=True) as f:
        mic = np.array(f.data)
    pts = [np.array([[10.0, 10.0]]), np.array([[NX * APIX - 3, 600.0], [NX * APIX - 40, 640.0]]),
           np.array([[800.0, NY * APIX + 50]]), np.array([[-500.0, 300.0]]), np.array([[300.0, -400.0]]),
           np.array([[NX * APIX + 400, 300.0]]), np.array([[700.0, NY * APIX + 400]])]
    got = jv._cuts(path, pts, APIX, 60)
    for g, crops in zip(pts, got):
        for (x, y), c in zip(g, crops):
            assert np.array_equal(c, jv._cut(mic, x, y, APIX, 60))
    a = _alignment(p, ex, "Class2D", 1.0, (6.0, -4.0))
    jv._prev_cache.clear()
    s = pl.ExtractSettings(particle_a=120.0, raw_box=128, box_px=64)
    full = pl.extract_preview(p, a, s)
    assert full["recenter"]["id"] == a.id and len(full["crops"]) == 12 and full["average"]["n"] == 6 * jv.PREVIEW_PER_MIC
    box = pl.extract_preview(p, a, pl.ExtractSettings(particle_a=120.0, raw_box=128, box_px=32), fov_a=full["fov_a"],
                             part="box")
    assert "crops" not in box and "average" not in box and box["box"] == 32 and box["saved"]["box"] == 32
    again = pl.extract_preview(p, a, pl.ExtractSettings(particle_a=120.0, raw_box=128, box_px=32), fov_a=full["fov_a"])
    assert again["crops"] == full["crops"] and again["average"] == full["average"]       # the same particles
    assert again["saved"] == box["saved"] and again["strip"] == box["strip"] and again["psf"] == box["psf"]
    plain = pl.extract_preview(p, pick, s)
    assert plain["recenter"] is None and plain["average"]["centred"] == "picks"


def test_extract_form_speed_on_two_million_picks(tmp_path):
    """2,000 micrographs x 1,000 candidates (2 M picks, 1.2 M kept and extracted), three 2D / 3D alignments of the
    extraction and one of another pick job: with the indices written at the ends of the jobs, the form's steps
    (re-centring sources, preview, the preview again on another box, making the job) each take seconds."""
    p, mc, pick, ex = _project(tmp_path, n_mics=2000, per_mic=1000, kept=600)
    jobs = [_alignment(p, ex, "Class2D", 1.0, label="c1"), _alignment(p, ex, "Class2D", 0.5, seed=2, label="c2"),
            _alignment(p, ex, "Refine3D", 0.1, seed=3, label="r3")]
    other = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=100.0), [mc], "other")
    z = p.table(pick, "picks").read(["x_a", "y_a", "keep"])
    p.table(other, "picks").write(dict(x_a=z["x_a"] + 50, y_a=z["y_a"], keep=z["keep"]), z["movie"])
    p.set_status(other, "finished", {})
    t = {}
    t0 = time.perf_counter()
    for j in (pick, other, *jobs):
        pix.after_run(p, j)                               # (the end of each job's run)
    t["indices"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    src = pl.recenter_sources(p, pl.extract_input(p, jobs[-1], pl.ExtractSettings())[0])   # (as the form asks)
    t["sources"] = time.perf_counter() - t0
    assert [d["id"] for d in src] == [j.id for j in jobs[::-1]] and src[0]["picks"] == 2000 * 600
    t0 = time.perf_counter()
    pv = pl.extract_preview(p, jobs[-1], pl.ExtractSettings(particle_a=120.0, raw_box=128, box_px=64))
    t["preview"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    pl.extract_preview(p, jobs[-1], pl.ExtractSettings(particle_a=120.0, raw_box=160, box_px=80), fov_a=pv["fov_a"],
                       part="box")
    t["box"] = time.perf_counter() - t0
    from celeris import jobs as jb
    t0 = time.perf_counter()
    j = jb.new_job(p, "Extract", dict(picks=jobs[-1].id), dict(particle_a=120.0, raw_box=128, box_px=64))
    t["make"] = time.perf_counter() - t0
    assert j.params["recenter"] == jobs[-1].id
    print("extract form, 2 M picks:", {k: round(v, 2) for k, v in t.items()})
    # loose bounds (a shared runner): the whole-table code took minutes here
    assert t["sources"] < 20 and t["preview"] < 30 and t["box"] < 15 and t["make"] < 30 and t["indices"] < 300, t


def test_cover_is_exact_and_old_jobs_without_an_extraction(tmp_path, monkeypatch):
    """A pick job that leaves out the first micrographs still holds 95 % of an alignment's particles: offered (a
    sample of the first micrographs alone would have ruled it out). An alignment with no extraction behind it (no
    particle job: tomography's 2D classes) is left out, not an error."""
    p, mc, pick, ex = _project(tmp_path, n_mics=20, per_mic=400, kept=380)   # (the first micrograph: 342 particles)
    a = _alignment(p, ex, "Class2D", 1.0, (6.0, -4.0))
    rev = p.new_job("ReviewPicks", dict(micrographs=mc.id), [pick], "rev")
    z = p.table(pick, "picks").read()
    keep = np.asarray(z["keep"], bool) & (np.asarray(z["movie"]) != 1)          # micrograph 1 judged bad
    p.table(rev, "picks").write(dict({k: v for k, v in z.items() if k != "movie"}, keep=keep), z["movie"])
    p.set_status(rev, "finished", {})
    got = pl.recenter_sources(p, rev)
    assert [d["id"] for d in got] == [a.id] and got == _reference_sources(p, rev)
    assert got[0]["particles"] < pix.align_meta(p, a)["n"]
    real = p.aligned_particles
    monkeypatch.setattr(p, "aligned_particles", lambda j: None if p.job(j).id == a.id else real(j))
    os.remove(pix.index_path(a, "align.json"))
    assert pl.recenter_sources(p, pick) == [] and not pix.align_meta(p, a)["ok"]


def test_unwritable_project_keeps_indices_in_memory(tmp_path, monkeypatch):
    """Where the index cannot be written (another user's project), it is kept in memory and read from there, also
    over an older file on disk; the answers are those of the tables."""
    p, mc, pick, ex = _project(tmp_path)
    a = _alignment(p, ex, "Class2D", 1.0, (6.0, -4.0))
    want = _reference_sources(p, pick)
    assert pl.recenter_sources(p, pick) == want and os.path.isfile(pix.index_path(a, "align.json"))
    monkeypatch.setattr(pix, "_write", lambda path, write: False)
    e = p.table(a, "particles").read()                                      # the job run again: new shifts
    p.table(a, "particles").write(dict({k: v for k, v in e.items() if k != "movie"},
                                       shift_x_a=np.full(len(e["uid"]), 20.0, np.float32)), e["movie"])
    calls = []
    build = pix.build_align_meta
    monkeypatch.setattr(pix, "build_align_meta", lambda *x, **k: calls.append(1) or build(*x, **k))
    got = pl.recenter_sources(p, pick)
    assert got == _reference_sources(p, pick) and got != want
    assert pl.recenter_sources(p, pick) == got and len(calls) == 1          # (the second read: from memory)
    u = pix.pick_uids(p, pick)
    assert np.array_equal(pix.pick_uids(p, pick), u) and pix.index_path(pick, "pick_uids.npz") in pix._mem


def test_preview_sample_follows_its_tables(tmp_path):
    """The kept sample is the tables': picks re-thresholded give another one."""
    from celeris import jobview as jv
    p, mc, pick, ex = _project(tmp_path)
    s = pl.ExtractSettings(particle_a=120.0, raw_box=128, box_px=64, dark=False)
    one = jv._sample(p, p.job(pick.id), s, 100, 4, 2, 0)
    assert jv._sample(p, p.job(pick.id), s, 100, 4, 2, 0) is one
    p.table(pick, "picks").rewrite(lambda cols, mv: dict(cols, keep=np.asarray(cols["keep"], bool) & (mv == 2)))
    two = jv._sample(p, p.job(pick.id), s, 100, 4, 2, 0)
    assert two is not one and two["n"] == 2 and {st for _, st in two["tiles"]} == {"m2"}
