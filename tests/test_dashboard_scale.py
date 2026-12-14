# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's handlers at 5-10k movies do not read what they do not need - and answer what the whole-table versions
answered: each fast path against a reference copy of the whole-table version, on a small project with the awkward cases (micrographs in
sub-folders, rows without a chunk, staged and flushed micrographs, a Select of a classification, per-particle CTF).
scripts/dashboard_scale_bench.py has the numbers at 10,000 movies.

    pytest -q tests/test_dashboard_scale.py
"""
import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from celeris import filtersel, jobview, micview
from celeris.project import PARTICLE_JOBS, Project
from celeris.tables import ShardedTable


# --------------------------------------------------------------------------------------------------- a small project
def _stats_doc(i):
    """As pipeline.process_movie_motion writes them: the numbers, then the motion paths."""
    return dict(frames=40, motion_path_a=1.5 + i, local_rms_a=0.3, ctf_score=0.5, ctf_patch=None, ctf_tilt_deg=None,
                ice_ring=0.1 * i, exposure_e_a2=40.0 - i, seconds=dict(total=1.0), movie=f"/m/m{i}.tif",
                micrograph=f"data/002/Micrographs/m{i}.mrc", apix=1.0, shape=[64, 64],
                defocus_u=10000.0 + 100 * i, defocus_v=10100.0 + 100 * i, angle=5.0, fit_res_a=3.0 + i / 10, ctf="fit",
                shifts=[[0.0, 0.0]] * 40, local=dict(centres=[[1.0, 1.0]], rms_a=0.3, measured=[[[1.0, 2.0]] * 40] * 30, model=[[[1.0, 2.0]] * 40] * 30))


@pytest.fixture
def chain(tmp_path):
    """Import -> MotionCtf (stats in a sub-folder) -> Pick -> Extract with 12 movies; 2 rows of movie 12 have no chunk
    yet; movie 11 has no micrograph row."""
    p = Project(str(tmp_path / "p"))
    g = np.random.default_rng(1)
    imp = p.new_job("Import", {}, [], "i")
    n = 12
    with p._db() as c:
        c.executemany("INSERT INTO movies VALUES (?,?,?,?,?,?,?)",
                      [(i + 1, f"/m/m{i}.tif", f"m{i}", "sub", f"fp{i}", imp.id, 1.0) for i in range(n)])
    p.set_status(imp, "finished", {})
    mc = p.new_job("MotionCtf", dict(apix=1.0, ice_mfp_a=3900.0), [imp], "mc")
    d = os.path.join(mc.data_path, "Stats", "sub")
    os.makedirs(d)
    for i in range(n):
        f = os.path.join(d, f"m{i}.json")
        with open(f, "w", encoding="utf-8") as fh:
            json.dump(_stats_doc(i), fh)
        os.utime(f, (1000 + i, 1000 + i))
    with p._db() as c:
        c.executemany("INSERT INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      [(mc.id, i + 1, f"data/{mc.id:03d}/Micrographs/m{i}.mrc", 1.0, 64, 64, 1e4 + 100 * i, 1.01e4 + 100 * i, 5.0,
                        None if i == 3 else 3.0 + i / 10,
                        json.dumps(dict(motion_path_a=1.5 + i, local_rms_a=0.3, ctf_score=0.5 if i else None,
                                        ice_ring=0.1 * i, exposure_e_a2=40.0 - i, ctf_tilt_deg=None)), 1.0)
                       for i in range(n) if i != 10])
    p.set_status(mc, "finished", {})
    pick = p.new_job("Pick", dict(micrographs=mc.id, max_std=2.0, max_mean=3.0, diameter_a=100.0), [mc], "pk")
    tp = p.table(pick, "picks")
    for i in range(n):
        k = 20 + i
        tp.append(i + 1, dict(x_a=g.random(k, np.float32), y_a=g.random(k, np.float32), keep=g.random(k) > 0.4,
                              score=g.random(k, np.float32), local_std=g.random(k, np.float32) * 3,
                              local_mean=g.random(k, np.float32) * 4, inside=np.ones(k, np.float32),
                              region=g.random(k, np.float32)), flush=False)
        if i == 6:
            tp.flush(final=True)                 # some flushed, some staged
    with p._db() as c:
        c.executemany("INSERT INTO picks VALUES (?,?,?,?,?,?,?)",
                      [(pick.id, i + 1, "picks", 20 + i, 10 + i // 2, 0.5, 1.0) for i in range(n)])
    p.set_status(pick, "finished", {})
    ex = p.new_job("Extract", dict(micrographs=mc.id, picks=pick.id), [pick], "ex")
    t = p.table(ex, "particles")
    uid, next_uid = {}, 1000
    import mrcfile
    for i in range(n):
        k = 10 + i
        uid[i] = np.arange(next_uid, next_uid + k, dtype=np.int64)
        next_uid += k
        t.append(i + 1, dict(uid=uid[i], x_a=g.random(k, np.float32), y_a=g.random(k, np.float32),
                             slice=np.arange(k, dtype=np.uint32), score=g.random(k, np.float32),
                             flag=np.full(k, 7.0, np.float32)), flush=False)
        if i == 7:
            t.flush(final=True)
        stack = os.path.join(ex.data_path, "Particles", f"m{i}.mrcs")
        os.makedirs(os.path.dirname(stack), exist_ok=True)
        with mrcfile.new(stack, overwrite=True) as f:
            f.set_data(g.normal(0, 1, (k, 16, 16)).astype(np.float32))
    with p._db() as c:
        c.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                      [(ex.id, i + 1, "particles", p.rel(os.path.join(ex.data_path, "Particles", f"m{i}.mrcs")), 10 + i, 16, 1.0, 1.0)
                       for i in range(n - 1)])      # movie 12: rows appended, chunk not written yet
    p.set_status(ex, "finished", {})
    return dict(p=p, imp=imp, mc=mc, pick=pick, ex=ex, uid=np.concatenate([uid[i] for i in range(n - 1)]), g=g)


def _legacy_with_mic(project, ex, df):
    mc = ex.params.get("micrographs")
    if mc is None or "movie_id" not in df:
        return df
    m = project.micrographs(mc)[["movie_id", "meta", "defocus_u", "defocus_v"]]
    rows = []
    for mid, meta in zip(m["movie_id"], m["meta"]):
        d = json.loads(meta) if isinstance(meta, str) else (meta or {})
        rows.append(dict(movie_id=int(mid), **{k: d.get(k) for k in filtersel.MIC_META}))
    mm = pd.DataFrame(rows).astype({k: float for k in filtersel.MIC_META})
    from celeris.preprocess import ICE_MFP_A, relative_thickness
    mm["ice_a"] = relative_thickness(mm["exposure_e_a2"].to_numpy(), project.job(mc).params.get("ice_mfp_a", ICE_MFP_A))
    mm["_mic_defocus"] = 0.5 * (m["defocus_u"].to_numpy(np.float64) + m["defocus_v"].to_numpy(np.float64))
    return df.merge(mm, on="movie_id", how="left")


def legacy_values(project, source):
    """filtersel.values as it was: the whole join, then the columns."""
    src = project.job(source)
    ex = src if src.type in PARTICLE_JOBS + ("ImportParticles",) else project.ancestor(src, PARTICLE_JOBS + ("ImportParticles",))
    df = project.particles(ex)
    df = _legacy_with_mic(project, ex, df)
    if "defocus_u" in df and "defocus_v" in df:
        df["defocus"] = 0.5 * (df["defocus_u"] + df["defocus_v"])
        df["astigmatism"] = (df["defocus_u"] - df["defocus_v"]).abs()
        if "defocus_u" in project.table(ex, "particles").columns:      # a defocus of its own: relative to the micrograph's
            off = df["defocus"] - df["_mic_defocus"]
            if np.nanmax(np.abs(off.to_numpy(np.float64)), initial=0.0) > 1.0:
                df["defocus_offset_a"] = off
    df = df.drop(columns=[c for c in ("_mic_defocus",) if c in df])
    own_of = src
    if src.type == "Select":
        df = df[df["uid"].isin(project.selected_uids(src))]
        s0 = project.job(src.params["source"]) if src.params.get("source") not in (None, "") else None
        own_of = s0 if s0 is not None and s0.id != ex.id and s0.type not in PARTICLE_JOBS else None
    if own_of is not None and own_of.id != ex.id and own_of.type != "Select":
        own = project.table(own_of, "particles")
        cols = [c for c in own.columns if c not in df.columns or c == "uid"]
        if "uid" in cols and len(cols) > 1:
            t = own.read(cols)
            o = pd.DataFrame({k: v for k, v in t.items() if k != "movie"}).drop_duplicates("uid")
            df = df.merge(o, on="uid", how="inner" if own_of is src else "left")
    if "movie_id" in df:                         # how crowded its micrograph is, among these particles
        df.insert(list(df.columns).index("movie_id") + 1, "mic_particles",
                  df.groupby("movie_id")["uid"].transform("size").astype(np.float64))
    keep = ["uid"] + [c for c in df.columns if c not in filtersel.SKIP and pd.api.types.is_numeric_dtype(df[c])
                      and df[c].notna().any() and df[c].nunique() > 1]
    return df[keep].reset_index(drop=True)


def _same_frame(a, b):
    assert list(a.columns) == list(b.columns)
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True)


def _class_job(p, ex, uid, keep_every=1, dup=False):
    """A classification's table: its own numbers, in another order, for every (keep_every-th) particle."""
    j = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2")
    u = uid[::keep_every][::-1]
    if dup:
        u = np.r_[u, u[:3]]                      # a symmetry-expanded table: the first row of each uid counts
    n = len(u)
    p.table(j, "particles").write(dict(uid=u, cls=(np.arange(n) % 3).astype(np.int32), maxprob=np.arange(n, dtype=np.float32) / n,
                                       constant=np.ones(n, np.float32)), np.ones(n, np.uint32))
    p.set_status(j, "finished", {})
    return j


# --------------------------------------------------------------------------------------------------- filtersel
def test_values_same_as_whole_join(chain):
    p, ex, uid = chain["p"], chain["ex"], chain["uid"]
    _same_frame(filtersel.values(p, ex), legacy_values(p, ex))
    assert "flag" not in filtersel.values(p, ex)         # constant: left out
    sel = p.select(ex, uid[::3], label="a", note="", rejected=uid[1::3])
    _same_frame(filtersel.values(p, sel), legacy_values(p, sel))
    sel2 = p.select(sel, uid[::6], label="b", note="")
    _same_frame(filtersel.values(p, sel2), legacy_values(p, sel2))


def test_values_with_own_numbers(chain):
    p, ex, uid = chain["p"], chain["ex"], chain["uid"]
    all_ = _class_job(p, ex, uid)
    _same_frame(filtersel.values(p, all_), legacy_values(p, all_))
    part = _class_job(p, ex, uid, keep_every=2, dup=True)    # inner: only its particles, the extraction's order
    v = filtersel.values(p, part)
    _same_frame(v, legacy_values(p, part))
    assert len(v) < len(uid)
    sel = p.select(part, uid[::4], label="s", note="")       # left: a Select of it, NaN where it has none
    _same_frame(filtersel.values(p, sel), legacy_values(p, sel))
    sel3 = p.select(part, uid[1::4], label="s3", note="")    # (none of these in the classification)
    _same_frame(filtersel.values(p, sel3), legacy_values(p, sel3))


def test_values_per_particle_ctf(chain):
    p, ex, uid = chain["p"], chain["ex"], chain["uid"]
    j = p.new_job("Extract", dict(micrographs=chain["mc"].id, picks=chain["pick"].id), [chain["pick"]], "ctf")
    t = p.table(j, "particles")
    g = chain["g"]
    for m in range(1, 4):
        k = 8
        t.append(m, dict(uid=np.arange(k, dtype=np.int64) + 100 * m, x_a=g.random(k, np.float32), y_a=g.random(k, np.float32),
                         slice=np.arange(k, dtype=np.uint32), defocus_u=g.random(k, np.float32) * 1e4,
                         defocus_v=g.random(k, np.float32) * 1e4, defocus_angle=g.random(k, np.float32)))
    with p._db() as c:
        c.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                      [(j.id, m, "particles", "s.mrcs", 8, 16, 1.0, 1.0) for m in range(1, 4)])
    p.set_status(j, "finished", {})
    _same_frame(filtersel.values(p, j), legacy_values(p, j))


def test_histograms_exact_below_the_sample(chain, monkeypatch):
    """Up to HIST_SAMPLE particles the same numbers as before; past it sampled, and the handler says so."""
    p, ex = chain["p"], chain["ex"]
    df = legacy_values(p, ex)
    a, b = filtersel.histograms(df), filtersel.histograms(filtersel.Values(p, ex))
    assert a == b
    for c, h in zip(df.columns[1:], a):
        v = df[c].to_numpy(np.float64)
        v = v[np.isfinite(v)]
        lo, hi = np.percentile(v, [0.1, 99.9])
        if hi <= lo:
            lo, hi = v.min(), v.max()
        assert h["counts"] == np.histogram(np.clip(v, lo, hi), bins=40, range=(lo, hi))[0].tolist()
        assert (h["lo"], h["hi"], h["min"], h["max"]) == (float(lo), float(hi), float(v.min()), float(v.max()))


def test_histograms_sampled_close_to_all():
    g = np.random.default_rng(0)
    n = 3 * filtersel.HIST_SAMPLE
    df = pd.DataFrame(dict(uid=np.arange(n), a=g.normal(5, 2, n), b=g.exponential(1.0, n)))
    h = {c["name"]: c for c in filtersel.histograms(df)}
    for name in ("a", "b"):
        v = df[name].to_numpy()
        assert h[name]["min"] == v.min() and h[name]["max"] == v.max()     # every particle's
        lo, hi = np.percentile(v, [0.1, 99.9])
        full = np.histogram(np.clip(v, lo, hi), bins=40, range=(lo, hi))[0] / n
        got = np.asarray(h[name]["counts"]) / filtersel.HIST_SAMPLE
        assert abs(h[name]["lo"] - lo) < 0.05 and abs(h[name]["hi"] - hi) < 0.2
        assert np.abs(got - full).max() < 0.003


def test_values_reads_only_what_it_needs(chain, monkeypatch):
    """Selecting by one value reads uid and that column of the table, not every column; the catalog's micrograph
    text never comes per particle."""
    p, ex, uid = chain["p"], chain["ex"], chain["uid"]
    seen = []
    real = ShardedTable._read

    def spy(self, columns, movies):
        seen.append((os.path.basename(self.path), tuple(columns or ())))
        return real(self, columns, movies)
    monkeypatch.setattr(ShardedTable, "_read", spy)
    calls = []
    monkeypatch.setattr(Project, "particles", lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(AssertionError("whole join")))
    j = filtersel.select_by_values(p, ex, [dict(col="score", min=0.5, max=None)], label="gate")
    read = {c for name, cols in seen if name == "particles" for c in cols}
    assert read == {"uid", "score"} and not calls
    monkeypatch.undo()
    v = legacy_values(p, ex)
    want = np.sort(v["uid"].to_numpy()[v["score"].to_numpy() >= 0.5])
    assert np.array_equal(p.selected_uids(j), want)
    assert np.array_equal(np.sort(p.selected_uids(j, rejected=True)), np.sort(v["uid"].to_numpy()[v["score"].to_numpy() < 0.5]))


def test_values_handler_says_sampled(chain, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    p, ex = chain["p"], chain["ex"]
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root), follow_redirects=False)
    a = c.get(f"/api/project/values?job={ex.name}").json()
    assert a["sampled"] is None and a["n"] == len(chain["uid"])
    monkeypatch.setattr(filtersel, "HIST_SAMPLE", 20)
    p.update_params(ex, touched=1)                       # (a new job.json: _values reads again)
    b = c.get(f"/api/project/values?job={ex.name}").json()
    assert b["sampled"] == 20 and sum(b["columns"][0]["counts"]) == 20
    r = c.post("/api/project/filter", json=dict(job=ex.name, rules=[dict(col="score", min=0.5), dict(col="nothing", min=1)])).json()
    v = legacy_values(p, ex)
    # saving refuses a rule the source cannot apply (it was dropped and the broader selection saved)
    n_jobs = len(p.jobs())
    s = c.post("/api/project/filter", json=dict(job=ex.name, rules=[dict(col="score", min=0.5),
                                                                    dict(col="nothing", min=1)], save=True))
    assert s.status_code == 400 and "nothing" in s.text, (s.status_code, s.text)
    assert len(p.jobs()) == n_jobs
    assert r == dict(kept=int((v["score"] >= 0.5).sum()), total=len(v), missing=["nothing"])   # (the preview says so)
    # a rule with neither bound is inactive (saving ignores it): the preview names no missing column for it
    q = c.post("/api/project/filter", json=dict(job=ex.name, rules=[dict(col="score", min=0.5), dict(col="nothing")])).json()
    assert "missing" not in q, q


# --------------------------------------------------------------------------------------------------- ShardedTable
def test_table_parts_take_segments(tmp_path):
    g = np.random.default_rng(0)
    t = ShardedTable(str(tmp_path / "t"), shard_size=3)
    for m in range(1, 9):                                # 2 full shards, 2 staged
        k = 0 if m == 5 else 3 + m
        t.append(m, dict(a=g.random(k, np.float32), b=np.arange(k, dtype=np.int64) + 100 * m))
    t.append(2, dict(a=g.random(4, np.float32), b=np.arange(4, dtype=np.int64) + 900))     # staged again: replaces
    z = t.read()
    ids, counts = t.segments()
    assert ids.tolist() == t.movies() and int(counts.sum()) == len(z["a"]) == len(t)
    assert np.array_equal(np.repeat(ids, counts), z["movie"])
    parts = t.map_parts(lambda c, m: (c["a"].copy(), c["b"].copy(), m.copy()), ["a", "b"])
    assert np.array_equal(np.concatenate([x[0] for x in parts]), z["a"])
    assert np.array_equal(np.concatenate([x[2] for x in parts]), z["movie"])
    idx = g.permutation(len(z["a"]))[:9]
    got = t.take(["a", "b", "movie"], idx)
    for k in ("a", "b", "movie"):
        assert np.array_equal(got[k], z[k][idx]) and got[k].dtype == z[k].dtype
    with pytest.raises(IndexError):
        t.take(["a"], [len(z["a"])])
    sub = t.read(["b"], movies=[7, 2, 3])                # in the table's order
    assert np.array_equal(sub["b"], np.concatenate([z["b"][z["movie"] == m] for m in t.movies() if m in (7, 2, 3)]))
    assert t.read(["b"], movies=[99])["b"].shape == (0,)
    # gaps inside a shard (a micrograph dropped)
    t.drop([1])
    z2 = t.read()
    assert 1 not in z2["movie"] and np.array_equal(z2["b"], np.concatenate([z["b"][z["movie"] == m] for m in t.movies()]))


# --------------------------------------------------------------------------------------------------- the panel
def legacy_mic_rows(project, job):
    """micview.mic_rows as it was: every stats file parsed and joined on every call."""
    from celeris.preprocess import ICE_MFP_A, relative_thickness
    fam = micview.family(project, job)
    mc = fam["mc"]
    rows = {}
    for p in micview._stats_files(project, mc):
        st = os.stat(p)
        with open(p, encoding="utf-8") as fh:
            s = json.load(fh)
        stem = os.path.splitext(os.path.basename(p))[0]
        rows[stem] = dict(stem=stem, t=st.st_mtime, **micview._ctf_row(s))
    if fam["pick"] is not None:
        tab = project.pick_table(fam["pick"])
        for r in tab.itertuples():
            if r.stem in rows:
                rows[r.stem].update(candidates=int(r.n_candidates), picks=int(r.n_kept))
    if fam["extract"] is not None:
        with project._db() as c:
            got = c.execute("SELECT v.stem, k.n FROM chunks k JOIN movies v ON v.id = k.movie_id WHERE k.job_id=?",
                            (fam["extract"].id,)).fetchall()
        for stem, n in got:
            if stem in rows:
                rows[stem]["particles"] = int(n)
    out = sorted(rows.values(), key=lambda r: r["t"])
    ice = relative_thickness([np.nan if r.get("exposure_e_a2") is None else r["exposure_e_a2"] for r in out],
                             mc.params.get("ice_mfp_a", ICE_MFP_A))
    for i, r in enumerate(out):
        r["ice_a"] = None if not np.isfinite(ice[i]) else round(float(ice[i]), 1)
        r["i"] = i + 1
        r["t"] = round(r["t"], 1)
    return out


def _merge(known, d):
    """As web/dash.js micsOf: merge by stem, then every row's ice_a from the reference."""
    if not d["partial"]:
        return {r["stem"]: r for r in d["rows"]}
    out = {**known, **{r["stem"]: r for r in d["rows"]}}
    ic = d["ice"]
    for r in out.values():
        e = r.get("exposure_e_a2")
        r["ice_a"] = np.floor(10 * ic["mfp"] * np.log(ic["ref"] / e) + 0.5) / 10 if ic["ref"] and ic["mfp"] and e and e > 0 else None
    return out


def _ordered(by):
    return sorted(by.values(), key=lambda r: r["i"])


def _same_rows(got, want):
    """Equal, ice_a within the page's rounding (Math.round against Python's)."""
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert {k: v for k, v in a.items() if k != "ice_a"} == {k: v for k, v in b.items() if k != "ice_a"}
        assert (a["ice_a"] is None) == (b["ice_a"] is None)
        assert a["ice_a"] is None or abs(a["ice_a"] - b["ice_a"]) < 0.11


def _settled(mc):
    """Its Stats folders changed long ago (a poll then makes no file-system calls per file)."""
    top = os.path.join(mc.data_path, "Stats")
    for d, _, _ in os.walk(top):
        os.utime(d, (1000, 1000))


def test_mic_rows_same_as_before(chain):
    p, ex, mc, pick = chain["p"], chain["ex"], chain["mc"], chain["pick"]
    for j in (ex, mc, pick):
        assert micview.mic_rows(p, j) == legacy_mic_rows(p, j)


def test_head_of_stats_is_enough(tmp_path):
    """A MotionCtf file's head gives the same row; other files (keys after the paths, no paths) are read whole."""
    d = _stats_doc(3)
    d["ctf_failed"] = "no rings"
    a = tmp_path / "a.json"
    a.write_text(json.dumps(dict(sorted(d.items(), key=lambda kv: kv[0] in ("shifts", "local")))), encoding="utf-8")
    assert micview._stats_row(str(a)) == micview._ctf_row(d)
    big = dict(d, ctf_patch=dict(x=[1.0] * 9000))        # numbers past _HEAD: the file is read on
    a.write_text(json.dumps(big), encoding="utf-8")
    assert micview._stats_row(str(a)) == micview._ctf_row(big)
    for doc in (dict(shifts=[[0, 0]], frames=3, defocus_u=1.0, defocus_v=2.0, fit_res_a=3.0),   # paths first
                dict(frames=3, shifts=[[0, 0]], defocus_u=1.0, defocus_v=2.0),                  # numbers after them
                dict(frames=3, defocus_u=1.0, defocus_v=2.0)):
        a.write_text(json.dumps(doc), encoding="utf-8")
        assert micview._stats_row(str(a)) == micview._ctf_row(doc)
    a.write_text('{"frames": 3, "ctf": "fit", "fit_res_a": 3.0, "shifts": [[0, 0]', encoding="utf-8")       # being written: its numbers
    assert micview._stats_row(str(a))["frames"] == 3


def test_since_gives_only_what_changed(chain):
    p, ex, mc, pick = chain["p"], chain["ex"], chain["mc"], chain["pick"]
    _settled(mc)
    d = micview.mic_rows_since(p, ex)
    assert not d["partial"] and len(d["rows"]) == d["n"] == 12
    known = _merge({}, d)
    # nothing changed: nothing sent
    e = micview.mic_rows_since(p, ex, d["rev"])
    assert e["partial"] and e["rows"] == [] and e["n"] == 12 and e["rev"] == d["rev"]
    # a new micrograph (latest of all, so no other row moves)
    sdir = os.path.join(mc.data_path, "Stats", "sub")
    with open(os.path.join(sdir, "new.json.t"), "w", encoding="utf-8") as fh:
        json.dump(_stats_doc(4), fh)
    os.replace(os.path.join(sdir, "new.json.t"), os.path.join(sdir, "new.json"))
    e = micview.mic_rows_since(p, ex, d["rev"])
    assert e["partial"] and [r["stem"] for r in e["rows"]] == ["new"] and e["n"] == 13
    known = _merge(known, e)
    _same_rows(_ordered(known), legacy_mic_rows(p, ex))
    # picks of a micrograph changed in the catalog (a job's re-threshold, a live chain catching up)
    with p._db() as c:
        c.execute("UPDATE picks SET n_kept=3, created=2 WHERE job_id=? AND movie_id=2", (pick.id,))
    f = micview.mic_rows_since(p, ex, e["rev"])
    assert [r["stem"] for r in f["rows"]] == ["m1"] and f["rows"][0]["picks"] == 3
    known = _merge(known, f)
    _same_rows(_ordered(known), legacy_mic_rows(p, ex))
    # a chunk added
    with p._db() as c:
        c.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)", (ex.id, 12, "particles", "s", 21, 16, 1.0, 3.0))
    g = micview.mic_rows_since(p, ex, f["rev"])
    assert [r["stem"] for r in g["rows"]] == ["m11"] and g["rows"][0]["particles"] == 21
    known = _merge(known, g)
    _same_rows(_ordered(known), legacy_mic_rows(p, ex))
    # a row gone: everything again; an unknown rev too
    os.remove(os.path.join(sdir, "new.json"))
    h = micview.mic_rows_since(p, ex, g["rev"])
    assert not h["partial"] and h["rows"] == legacy_mic_rows(p, ex)
    for bad in ("nonsense", "1-1.0", h["rev"] + "0", "", None):
        assert not micview.mic_rows_since(p, ex, bad)["partial"]


def test_poll_with_nothing_new_touches_no_file(chain, monkeypatch):
    """Folders unchanged: one stat per folder, no stats file looked at, no rows made."""
    p, ex, mc = chain["p"], chain["ex"], chain["mc"]
    _settled(mc)
    micview.mic_rows_since(p, ex)
    stats, builds = [], []
    real = os.stat
    monkeypatch.setattr(os, "stat", lambda f, *a, **k: stats.append(str(f)) or real(f, *a, **k))
    build = micview._build_rows
    monkeypatch.setattr(micview, "_build_rows", lambda *a: builds.append(1) or build(*a))
    micview.mic_rows_since(p, ex)
    assert not builds and not [f for f in stats if f.endswith(".json") and "Stats" in f]


def test_file_written_in_place_is_seen(chain, monkeypatch):
    """Files written in place do not change the folder: seen at the next look at every file (_FULL_S)."""
    p, ex, mc = chain["p"], chain["ex"], chain["mc"]
    _settled(mc)
    micview.mic_rows(p, ex)
    f = os.path.join(mc.data_path, "Stats", "sub", "m2.json")
    d = _stats_doc(2)
    d["defocus_u"] = d["defocus_v"] = 44444.0
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    assert {r["stem"]: r for r in micview.mic_rows(p, ex)}["m2"]["defocus_a"] != 44444     # not looked at yet
    monkeypatch.setattr(micview, "_FULL_S", -1.0)
    assert {r["stem"]: r for r in micview.mic_rows(p, ex)}["m2"]["defocus_a"] == 44444
    assert micview.mic_rows(p, ex) == legacy_mic_rows(p, ex)


def test_sidecar_saves_the_parsing(chain, monkeypatch):
    """A restarted dashboard parses only files that changed since."""
    p, ex, mc = chain["p"], chain["ex"], chain["mc"]
    a = micview.mic_rows(p, ex)
    assert os.path.exists(os.path.join(mc.data_path, "mic_rows.json"))
    micview._STATS.clear()
    micview._CHAINS.clear()
    f = os.path.join(mc.data_path, "Stats", "sub", "m2.json")
    d = _stats_doc(2)
    d["defocus_u"] = d["defocus_v"] = 44444.0
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    os.utime(f, (1002.5, 1002.5))
    parsed = []
    real = micview._stats_row
    monkeypatch.setattr(micview, "_stats_row", lambda q: parsed.append(os.path.basename(q)) or real(q))
    b = micview.mic_rows(p, ex)
    assert parsed == ["m2.json"]
    assert b == legacy_mic_rows(p, ex) and [r["stem"] for r in a] == [r["stem"] for r in b]
    # another version of the rows: not trusted
    micview._STATS.clear()
    micview._CHAINS.clear()
    parsed.clear()
    monkeypatch.setattr(micview, "_ROWS_VERSION", micview._ROWS_VERSION + 1)
    assert micview.mic_rows(p, ex) == b and len(parsed) == 12


def test_mics_handler_since_and_gzip(chain, tmp_path):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    p, ex, mc = chain["p"], chain["ex"], chain["mc"]
    _settled(mc)
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root), follow_redirects=False)
    a = c.get(f"/api/project/mics?job={ex.name}").json()
    assert a["rows"] == legacy_mic_rows(p, ex) and a["total"] == 12 and not a["partial"]
    assert a["family"]["pick"]["name"] == chain["pick"].name and a["n"] == 12
    b = c.get(f"/api/project/mics?job={ex.name}&since={a['rev']}")
    assert b.json()["rows"] == [] and b.json()["partial"] and len(b.content) < 600


def test_load_mic_reads_one_row(chain, monkeypatch):
    """pipeline._load_mic did a whole-table read per micrograph (10,000 x 24 ms) - one row now, the same numbers."""
    import mrcfile
    from celeris import pipeline
    p, mc = chain["p"], chain["mc"]
    mi = p.micrographs(mc).set_index("movie_id")
    os.makedirs(os.path.join(mc.data_path, "Micrographs"))
    for mid in (1, 4):
        with mrcfile.new(p.abs(mi.loc[mid]["path"]), overwrite=True) as f:
            f.set_data(np.ones((8, 8), np.float32))
    monkeypatch.setattr(Project, "micrographs", lambda *a, **k: (_ for _ in ()).throw(AssertionError("all of them")))
    img, apix, ctf = pipeline._load_mic(p, mc, 1)
    assert apix == 1.0 and ctf.defocus_u == mi.loc[1]["defocus_u"] and ctf.fit_res_a == mi.loc[1]["ctf_fit_res"]
    assert img.shape == (8, 8)
    _, _, ctf = pipeline._load_mic(p, mc, 4)
    assert np.isnan(ctf.fit_res_a)                       # NULL, as in the DataFrame
    with pytest.raises(KeyError):
        pipeline._load_mic(p, mc, 11)                    # no micrograph row
    monkeypatch.undo()
    r = p.micrograph(mc, stem="m4")
    assert r["movie_id"] == 5 and r["defocus_v"] == mi.loc[5]["defocus_v"] and r["stem"] == "m4"
    assert p.movie_by_stem("m4")["id"] == 5 and p.movie_by_stem("nope") is None
    assert p.movie_count() == 12 == p.movie_count(chain["imp"])


# --------------------------------------------------------------------------------------------------- the job pages
def test_gallery_same_tiles_without_the_whole_table(chain, monkeypatch):
    p, ex = chain["p"], chain["ex"]
    with p._db() as c:                                   # (a particle on a micrograph without a row: no CTF for its tile)
        c.execute("INSERT INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                  (chain["mc"].id, 11, "x.mrc", 1.0, 64, 64, 1e4, 1e4, 5.0, 3.0, "{}", 1.0))
    want = p.particles(ex, ["uid", "slice", "score"])
    seen = []
    real = Project.particles

    def spy(self, job, columns=None, movies=None):
        seen.append((movies, columns))
        return real(self, job, columns, movies)
    monkeypatch.setattr(Project, "particles", spy)
    for seed, n in ((0, 5), (3, 12), (7, 5000)):
        g = np.random.default_rng(seed)
        pick = want.iloc[np.sort(g.permutation(len(want))[:n])]
        out = jobview.particle_gallery(p, ex, n, seed)
        # (tiles come grouped by stack, as before)
        by_stack = [r.uid for _, grp in pick.groupby("stack") for r in grp.itertuples()]
        assert [t["uid"] for t in out["tiles"]] == by_stack and out["total"] == len(want)
        assert {t["uid"]: t["stem"] for t in out["tiles"]} == {r.uid: r.stem for r in pick.itertuples()}
    assert seen[0][0] is not None and len(seen[0][0]) <= 5    # only the tiles' micrographs


def test_extract_stats_sample_same_as_whole_table(chain, monkeypatch):
    p, ex = chain["p"], chain["ex"]
    z = p.table(ex, "particles").read(["score"])
    n = len(z["score"])
    idx = np.random.default_rng(0).permutation(n)[:40000]
    out = jobview.extract_stats(p, ex)
    assert out["score"] == np.round(z["score"][idx], 4).tolist()
    assert out["particles"] == int(sum(r["particles"] for r in out["rows"]))


def test_review_candidates_same_as_whole_read(chain):
    from celeris.regions import MIN_ICE
    from celeris.reviewpicks import _Cands
    p, pick = chain["p"], chain["pick"]
    c = _Cands(p, pick)
    z = p.table(pick, "picks").read()
    n = len(z["movie"])
    ids, start = np.unique(z["movie"], return_index=True)
    o = np.argsort(start)
    assert c.n == n and np.array_equal(c.ids, ids[o]) and np.array_equal(c.start, start[o])
    assert np.array_equal(c.xy, np.stack([z["x_a"], z["y_a"]], 1)) and np.array_equal(c.score, z["score"])
    assert np.array_equal(c.keep0, z["keep"]) and c.manual is None
    ok = (z["inside"] > 0) & (z["region"] >= MIN_ICE) & (z["local_std"] <= 2.0) & (np.abs(z["local_mean"]) <= 3.0)
    assert np.array_equal(c.elig, ok | z["keep"])
    assert c.seg[int(ids[0])][1] - c.seg[int(ids[0])][0] == int((z["movie"] == ids[0]).sum())


def test_mapscore_reads_only_its_columns(chain, monkeypatch):
    from celeris import mapscore
    p, ex = chain["p"], chain["ex"]
    j = p.new_job("MapScore", dict(particles=ex.id, map=ex.id, keep_fpr=0.05), [ex], "ms")
    n = 50
    g = chain["g"]
    p.table(j, "particles").write(dict(uid=np.arange(n, dtype=np.int64), score=g.random(n, np.float32), decoy=g.random(n, np.float32),
                                       control=g.random(n, np.float32), z=g.random(n, np.float32), control_z=g.random(n, np.float32),
                                       p_real=g.random(n, np.float32), cls=np.zeros(n, np.int32)), np.ones(n, np.uint32))
    p.set_status(j, "finished", dict(threshold_z=0.5, pi0=0.4))
    seen = []
    real = ShardedTable._read
    monkeypatch.setattr(ShardedTable, "_read", lambda self, c, m: seen.append(tuple(c or ())) or real(self, c, m))
    mapscore._CACHE.clear()
    d = mapscore.scores(p, j)
    assert seen == [("uid", "z", "control_z", "p_real", "cls")]
    t = p.table(j, "particles").read()
    assert np.array_equal(d["z"], t["z"]) and np.array_equal(d["movie"], t["movie"]) and d["threshold"] == 0.5


def test_only_gpu_names_cuda():
    src = open(os.path.join(os.path.dirname(micview.__file__), "cluster.py"), encoding="utf-8").read()
    assert "torch.cuda" not in src
