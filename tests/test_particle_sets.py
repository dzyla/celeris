# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The ParticleSets job ("Join, split or filter particles") on a small synthetic project, on the CPU: joins with
overlapping uids, poses kept or dropped (and the half-set record that goes with them), filter rules, a seeded random
subset, splits k ways (by count, by micrograph, by time, filaments whole), a downstream job taking "job:k", new image
files (n stacks / m per stack) that hold exactly the images, sign applied, and a join of two MotionCtf jobs' particles.

    pytest -q tests/test_particle_sets.py
"""
import os

import mrcfile
import numpy as np
import pytest
from celeris import particlestore

from celeris import jobinputs, jobs
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.jobs import particle_source
from celeris.particlesets import parse_rules, rule_text
from celeris.project import Project

BOX, APIX, MICS, PER = 16, 2.0, 3, 10
N = MICS * PER


def _movies(prj, tmp, name, n, apix=APIX):
    files = []
    for i in range(n):
        f = tmp / name / f"{name}_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(name.encode() * 512 + bytes([i]) * 64)
        files.append(str(f))
    imp = prj.import_movies(files)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies().set_index("path").loc[files]["id"]]
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), apix, (2048, 2048),
                           pp.CTFFit(15000.0 + 100 * i, 14000.0 + 100 * i, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    return mc, mids


def _extract(prj, mc, mids, label, xs, rng, columns=None):
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=20.0,
                                     dark=False, picks=0), [mc], label)
    uids, imgs = [], []
    for k, mid in enumerate(mids):
        xy = np.stack([np.asarray(xs, np.float64), np.full(len(xs), 400.0 + 10 * k)], 1)
        im = rng.normal(size=(len(xs), BOX, BOX)).astype(np.float32)
        col = {c: v(k, len(xs)) for c, v in (columns or {}).items()}
        uids.append(prj.add_particles(ex, mid, xy, im, APIX, columns=dict(dict(score=np.arange(len(xs)) + 10.0 * k), **col)))
        imgs.append(im)
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=sum(map(len, uids)), box=BOX))
    return ex, np.concatenate(uids), np.concatenate(imgs)


def _poses(prj, ex, uid, movie, type_, label, rng, extra=None):
    n = len(uid)
    j = prj.new_job(type_, dict(particles=ex.id, sym="C1"), [ex], label)
    cols = dict(uid=uid, rot=rng.uniform(-180, 180, n), tilt=rng.uniform(5, 175, n), psi=rng.uniform(-180, 180, n),
                shift_x_a=rng.uniform(-2, 2, n), shift_y_a=rng.uniform(-2, 2, n), half=np.arange(n) % 2,
                fit=np.ones(n, np.float32), used=np.ones(n, bool), **(extra or {}))
    prj.table(j, "particles").write(cols, movie)
    prj.consolidate(j)
    prj.set_status(j, "finished", dict(particles=n))
    return j


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ps")
    prj = Project(str(tmp / "prj"))
    particlestore.set_project_format(prj, "mrcs")          # (the joined stacks are compared exactly: compact stacks re-quantise)
    rng = np.random.default_rng(0)
    mc, mids = _movies(prj, tmp, "a", MICS)
    xs = 200.0 + 60 * np.arange(PER)
    ex, uid, img = _extract(prj, mc, mids, "a", xs, rng)
    movie = np.repeat(mids, PER)
    # the same picks extracted again, plus 4 more per micrograph: same uids for the shared ones
    xs2 = np.concatenate([xs[:6], 900.0 + 60 * np.arange(4)])
    ex2, uid2, _ = _extract(prj, mc, mids, "b", xs2, rng)
    r3 = _poses(prj, ex, uid, movie, "Refine3D", "r", rng)
    c3 = _poses(prj, ex, uid, movie, "Class3D", "c", rng, dict(cls=np.arange(N) % 3))

    def select(src, u, label):
        s = prj.new_job("Select", dict(source=src.id), [src], label)
        t = prj.table(ex, "particles").read(["uid"])
        o = np.argsort(t["uid"])
        mv = t["movie"][o][np.searchsorted(t["uid"][o], u)]
        prj.table(s, "particles").write(dict(uid=u), mv)
        prj.consolidate(s)
        prj.set_status(s, "finished", dict(particles=len(u)))
        return s
    sa = select(r3, uid[:12], "ra")
    sb = select(r3, uid[8:20], "rb")
    sc = select(c3, uid[20:], "cc")
    # filament segments: 3 filaments of 5 per micrograph (2 micrographs of another extraction)
    fex, fuid, _ = _extract(prj, mc, mids[:2], "fil", 200.0 + 40 * np.arange(15), rng,
                            columns=dict(filament_id=lambda k, n: np.repeat([1, 2, 3], 5).astype(np.float32),
                                         track_len_a=lambda k, n: np.tile(np.arange(5) * 40.0, 3).astype(np.float32)))
    return dict(prj=prj, tmp=tmp, rng=rng, mc=mc, mids=mids, ex=ex, uid=uid, img=img, movie=movie, ex2=ex2, uid2=uid2,
                r3=r3, c3=c3, sa=sa, sb=sb, sc=sc, fex=fex, fuid=fuid)


def run(prj, settings, label=""):
    j = jobs.new_job(prj, "ParticleSets", {"particles": settings.pop("particles")}, settings, label)
    jobs.registry()["ParticleSets"].run(prj, j, log=lambda *a: None)
    return prj.job(j.id)


def uids_of(prj, j):
    return np.sort(np.asarray(prj.table(j, "particles").read(["uid"])["uid"], np.int64))


def test_rules_text():
    r = parse_rules(["score >= 0.2", "defocus 5000..25000", {"col": "ctf_fit_res", "max": 6}, "x_a -5..5"])
    assert r == [dict(col="score", min=0.2, max=None), dict(col="defocus", min=5000.0, max=25000.0),
                 dict(col="ctf_fit_res", min=None, max=6.0), dict(col="x_a", min=-5.0, max=5.0)]
    assert [rule_text(x) for x in r] == ["score >= 0.2", "defocus 5000..25000", "ctf_fit_res <= 6", "x_a -5..5"]
    with pytest.raises(ValueError):
        parse_rules(["score is big"])


def test_join_overlap(P):
    prj = P["prj"]
    j = run(prj, dict(particles=[str(P["ex"].id), str(P["ex2"].id)]))
    s = prj.summary_of(j)
    assert s["particles"] == len(np.union1d(P["uid"], P["uid2"])) == N + 4 * MICS
    assert s["overlap"] == 6 * MICS
    assert j.params["poses"] is None
    np.testing.assert_array_equal(uids_of(prj, j), np.union1d(P["uid"], P["uid2"]))
    # two extractions: an Extract of its own, its images read in place; the shared particles from the first input
    out = prj.job(j.params["source"])
    assert out.type == "Extract" and out.params["in_place"] and prj.ancestor(j, jobs.PARTICLE_JOBS).id == out.id
    p = prj.particles(out).set_index("uid")
    a = prj.particles(P["ex"]).set_index("uid")
    shared = np.intersect1d(P["uid"], P["uid2"])
    assert all(os.path.samefile(p.loc[u, "stack"], prj.abs(a.loc[u, "stack"])) for u in shared[:3])
    assert particle_source(prj, j).N == s["particles"]
    assert jobinputs.holds(prj, j) == {"images"} and jobinputs.poses_of(prj, j) is None
    # one extraction, a subset of it: no Extract of its own
    one = run(prj, dict(particles=[str(P["ex"].id)], max_particles=5))
    assert one.params["source"] == P["ex"].id and prj.ancestor(one, jobs.PARTICLE_JOBS).id == P["ex"].id


def test_duplicates(P):
    prj = P["prj"]
    j = run(prj, dict(particles=[str(P["ex"].id)], remove_duplicates=True, duplicate_a=70.0))
    s = prj.summary_of(j)                    # centres 60 A apart in a row: every other one stays, the best-scoring
    assert s["duplicates_removed"] == N // 2 and s["particles"] == N // 2


def test_join_removes_duplicates_across_inputs(P):
    """A join dedupes across its inputs by default (strict duplicate rule): ex's last pick (740 A) and ex2's first extra
    one (900 A) are 160 A apart - one of each pair goes at 200 A, none at 100 A."""
    prj = P["prj"]
    s = prj.summary_of(run(prj, dict(particles=[str(P["ex"].id), str(P["ex2"].id)], duplicate_a=200.0)))
    far = prj.summary_of(run(prj, dict(particles=[str(P["ex"].id), str(P["ex2"].id)], duplicate_a=100.0)))
    assert s["duplicates_removed"] - far["duplicates_removed"] >= MICS and s["particles"] < far["particles"]
    assert "near_duplicates" not in s and "near_duplicates" not in far


def test_join_warns_on_near_duplicates_across_inputs(P):
    """remove_duplicates off (the expert override): a join whose inputs have picks within the duplicate distance of
    each other on one micrograph warns."""
    prj = P["prj"]
    j = run(prj, dict(particles=[str(P["ex"].id), str(P["ex2"].id)], duplicate_a=200.0, remove_duplicates=False))
    s = prj.summary_of(j)
    assert s["near_duplicates"] == 2 * MICS and any("remove_duplicates is off" in w for w in s["warnings"])
    far = prj.summary_of(run(prj, dict(particles=[str(P["ex"].id), str(P["ex2"].id)], duplicate_a=100.0,
                                       remove_duplicates=False)))
    assert "near_duplicates" not in far


def test_join_different_extractions_box_refused(P):
    prj, rng = P["prj"], P["rng"]
    other = prj.new_job("Extract", dict(micrographs=P["mc"].id, box=BOX * 2, out_apix=APIX, box_a_used=2 * BOX * APIX,
                                        particle_a=20.0, dark=False, picks=0), [P["mc"]], "big")
    prj.add_particles(other, P["mids"][0], np.array([[1500.0, 1500.0]]), rng.normal(size=(1, 2 * BOX, 2 * BOX)).astype(np.float32),
                      APIX, columns=dict(score=np.ones(1)))
    prj.consolidate(other)
    prj.set_status(other, "finished", dict(particles=1))
    with pytest.raises(ValueError, match="box sizes"):
        run(prj, dict(particles=[str(P["ex"].id), str(other.id)]))


def test_poses_kept_and_dropped(P):
    prj = P["prj"]
    kept = run(prj, dict(particles=[str(P["sa"].id), str(P["sb"].id)]))      # two selections of one refinement
    s = prj.summary_of(kept)
    assert s["particles"] == 20 and s["overlap"] == 4
    assert kept.params["poses"] == P["r3"].id and "poses" in jobinputs.holds(prj, kept)
    assert jobinputs.poses_of(prj, kept).id == P["r3"].id
    assert "validation" not in s or s["validation"].get("status") != "unknown"   # the refinement's own (none here)
    # a downstream refinement takes the kept poses (and their half sets) like a Select's
    ins, st = jobinputs.apply(prj, jobs.registry()["Refine3D"], {"particles": str(kept.id)}, {})
    assert ins["particles"] == kept.id and ins["poses"] == P["r3"].id
    # exported with the poses: only its particles, half sets from the refinement
    from celeris.export import aligned_rows
    pj, t, kind = aligned_rows(prj, kept)
    assert kind == "3d" and len(t["uid"]) == 20 and pj.id == P["ex"].id and "half" in t
    dropped = run(prj, dict(particles=[str(P["sa"].id), str(P["sc"].id)]))   # a refinement's and a classification's
    s = prj.summary_of(dropped)
    assert dropped.params["poses"] is None and jobinputs.holds(prj, dropped) == {"images"}
    assert s["poses"].startswith("dropped") and s["validation"]["status"] == "unknown"
    from celeris.validation import carried
    assert carried(prj, dropped) is None            # no claim downstream: no poses to carry
    # one class of a classification: its particles, poses kept with the class
    one = run(prj, dict(particles=[f"{P['c3'].id}:2"]))
    assert prj.summary_of(one)["particles"] == N // 3 and one.params["poses_classes"] == [2]


def test_filter_rules(P):
    prj = P["prj"]
    j = run(prj, dict(particles=[str(P["ex"].id)], rules=["score >= 5", "defocus_u <= 15150"]))
    s = prj.summary_of(j)
    # score = index + 10 x micrograph: micrograph 0 keeps 5 (5..9), micrographs 1, 2 all; defocus_u: micrographs 0, 1
    assert s["particles"] == 5 + PER
    assert s["filtered"] == {"score >= 5": 5, "defocus_u <= 15150": PER}
    assert s["filtered_out"] == N - (5 + PER)
    with pytest.raises(ValueError, match="no value"):
        run(prj, dict(particles=[str(P["ex"].id)], rules=["no_such_value >= 1"]))


def test_random_subset_by_seed(P):
    prj = P["prj"]
    a = run(prj, dict(particles=[str(P["ex"].id)], max_particles=11, seed=3))
    b = run(prj, dict(particles=[str(P["ex"].id)], max_particles=11, seed=3))
    c = run(prj, dict(particles=[str(P["ex"].id)], max_particles=11, seed=4))
    assert len(uids_of(prj, a)) == 11
    np.testing.assert_array_equal(uids_of(prj, a), uids_of(prj, b))
    assert not np.array_equal(uids_of(prj, a), uids_of(prj, c))
    d = run(prj, dict(particles=[str(P["ex"].id)], per_micrograph=4, fraction=0.5))
    assert prj.summary_of(d)["particles"] == 6
    t = prj.table(d, "particles").read(["uid"])
    assert t["uid"].size == 6


def test_split_by_count_and_micrograph_and_time(P):
    prj = P["prj"]
    j = run(prj, dict(particles=[str(P["ex"].id)], split="random", set_size=7))
    s = prj.summary_of(j)
    assert s["subsets"] == 5 and [r["particles"] for r in s["subset_table"]] == [7, 7, 7, 7, 2]
    subs = [prj.job(x) for x in j.params["subsets"]]
    allu = np.concatenate([uids_of(prj, x) for x in subs])
    np.testing.assert_array_equal(np.sort(allu), np.sort(P["uid"]))       # every particle once
    assert all(x.params["subset_of"] == j.id and x.status == "finished" for x in subs)
    t = prj.table(j, "particles").read(["uid", "subset"])
    assert sorted(np.unique(t["subset"])) == [1, 2, 3, 4, 5]
    m = run(prj, dict(particles=[str(P["ex"].id)], split="micrograph", n_sets=3))
    for x in m.params["subsets"]:
        mv = prj.table(prj.job(x), "particles").read(["uid"])["movie"]
        assert len(np.unique(mv)) == 1 and len(mv) == PER                 # whole micrographs
    t = run(prj, dict(particles=[str(P["ex"].id)], split="time", n_sets=3))
    first = [int(np.unique(prj.table(prj.job(x), "particles").read(["uid"])["movie"])[0]) for x in t.params["subsets"]]
    assert first == sorted(P["mids"])                                    # in movie order
    with pytest.raises(ValueError):
        run(prj, dict(particles=[str(P["ex"].id)], split="micrograph", n_sets=4))   # 3 micrographs: not 4 subsets


def test_split_keeps_filaments(P):
    prj = P["prj"]
    j = run(prj, dict(particles=[str(P["fex"].id)], split="random", n_sets=3, seed=2))
    t = prj.particles(P["fex"])
    key = dict(zip(t["uid"], zip(t["movie_id"], t["filament_id"])))
    seen = {}
    for k, x in enumerate(j.params["subsets"]):
        for u in uids_of(prj, prj.job(x)):
            assert seen.setdefault(key[u], k) == k                       # a filament in one subset
    assert len(seen) == 6
    with pytest.raises(ValueError, match="filament"):
        run(prj, dict(particles=[str(P["ex"].id)], split="filament", n_sets=2))


def test_downstream_takes_subset(P):
    prj = P["prj"]
    j = run(prj, dict(particles=[str(P["sa"].id), str(P["sb"].id)], split="random", n_sets=2))
    k2 = prj.job(j.params["subsets"][1])
    ins, st = jobinputs.apply(prj, jobs.registry()["Class2D"], {"particles": f"{j.id}:2"}, {})
    assert ins["particles"] == k2.id
    c = jobs.new_job(prj, "Class2D", {"particles": f"{j.id}:2"}, {"n_classes": 2})
    assert c.params["particles"] == k2.id
    assert particle_source(prj, k2).N == prj.summary_of(j)["subset_table"][1]["particles"]
    ins, _ = jobinputs.apply(prj, jobs.registry()["Refine3D"], {"particles": f"{j.id}:1"}, {})
    assert ins["poses"] == P["r3"].id                                     # the subset keeps the poses
    with pytest.raises(ValueError, match="no subset 3"):
        jobinputs.resolve_particles(prj, f"{j.id}:3")
    # exported: the subset's particles only, and the parent's subsets as classes
    from celeris import exportjob as xj
    e = jobs.new_job(prj, "ExportParticles", {"particles": f"{j.id}:1"}, {"format": "relion"})
    xj.run_exportparticles(prj, e, log=lambda *a: None)
    from celeris.star import read_star
    star = [os.path.join(dp, f) for dp, _, fs in os.walk(prj.job(e.id).path) for f in fs if f == "particles.star"][0]
    assert len(read_star(star)["particles"]) == prj.summary_of(j)["subset_table"][0]["particles"]


def test_refused_until_finished(P):
    """A job on a ParticleSets that has not run is refused (its poses are decided when it runs: a Refine3D made on
    it before then searched from scratch); once it has finished, the same job is made with the poses."""
    prj = P["prj"]
    j = jobs.new_job(prj, "ParticleSets", {"particles": [str(P["sa"].id), str(P["sb"].id)]}, {}, "not_yet")
    with pytest.raises(ValueError, match="has not finished"):
        jobs.new_job(prj, "Refine3D", {"particles": j.id}, {})
    jobs.registry()["ParticleSets"].run(prj, j, log=lambda *a: None)
    ins, _ = jobinputs.apply(prj, jobs.registry()["Refine3D"], {"particles": j.id}, {})
    assert ins["poses"] == P["r3"].id


def _images(prj, job):
    """Images of a particle job by uid (sign applied), read from the files Project.particles names."""
    p = prj.particles(job)
    out = {}
    for f in p["stack"].unique():
        rows = p[p["stack"] == f]
        d = particlestore.read_images(prj.abs(f))               # (any format: MRC or compact)
        for u, sl, sg in zip(rows["uid"], rows["slice"], rows["sign"] if "sign" in rows else np.ones(len(rows))):
            out[int(u)] = np.asarray(d[int(sl)], np.float32) * float(sg)
    return out


def test_write_stacks_round_trip_with_sign(P):
    prj, tmp, rng = P["prj"], P["tmp"], P["rng"]
    # particles read in place with dark protein (an import: sign -1), on a second set of micrographs
    mc2, mids2 = _movies(prj, tmp, "d", 2)
    raw = rng.normal(size=(8, BOX, BOX)).astype(np.float32)
    f = str(tmp / "dark.mrcs")
    with mrcfile.new(f, overwrite=True) as m:
        m.set_data(raw)
    dk = prj.new_job("Extract", dict(micrographs=mc2.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=20.0,
                                     dark=True, picks=0, imported=True), [mc2], "dark")
    from celeris.project import particle_uids
    fps = [prj.movie(m)["fingerprint"] for m in mids2]
    xy = np.stack([300.0 + 50 * np.arange(4), np.full(4, 300.0)], 1)
    uid = np.concatenate([particle_uids(fp, xy) for fp in fps])
    movie = np.repeat(mids2, 4)
    prj.write_particles(dk, movie, dict(uid=uid, x_a=np.tile(xy[:, 0], 2).astype(np.float32),
                                        y_a=np.tile(xy[:, 1], 2).astype(np.float32), score=np.ones(8, np.float32),
                                        slice=np.arange(8), stack_id=np.zeros(8)), BOX, APIX, stacks=[f], sign=-1.0)
    prj.consolidate(dk)
    prj.set_status(dk, "finished", dict(particles=8))
    want = {**_images(prj, P["ex"]), **_images(prj, dk)}
    assert np.allclose(want[int(uid[0])], -raw[0])
    for n_stacks, per_stack, files in ((3, 0, 3), (0, 7, 6)):
        j = run(prj, dict(particles=[str(P["ex"].id), str(dk.id)], stacks="write", n_stacks=n_stacks,
                          per_stack=per_stack, dtype="float32"))
        s = prj.summary_of(j)
        assert s["particles"] == N + 8 and s["stacks_written"] == files
        out = prj.job(j.params["source"])
        assert out.type == "Extract" and out.params["joined"] == j.id and out.params["imported"]
        assert prj.job(out.params["micrographs"]).type == "MotionCtf" and prj.job(out.params["micrographs"]).params["joined"] == j.id
        p = prj.particles(out)
        assert (p["sign"] == 1).all() and p["stack"].nunique() == files
        got = _images(prj, out)
        assert set(got) == set(want)
        for u, im in want.items():
            np.testing.assert_array_equal(got[u], im)                     # exactly, white protein
        # the defocus of each micrograph set goes with its particles
        d = p.set_index("uid")["defocus_u"]
        assert d[int(uid[0])] == pytest.approx(15000.0) and d[int(P["uid"][-1])] == pytest.approx(15200.0)
        assert particle_source(prj, j).N == N + 8
        with pytest.raises(ValueError):
            prj.purge(out)                                                # not rebuilt from parameters
    # joined in place (no copy): a sign per file, the images as they were
    j = run(prj, dict(particles=[str(P["ex"].id), str(dk.id)]))
    out = prj.job(j.params["source"])
    assert out.params["in_place"] and prj.summary_of(j)["images"] == "read in place"
    got = _images(prj, out)
    for u, im in want.items():
        np.testing.assert_array_equal(got[u], im)
    src = particle_source(prj, j)
    assert src.N == N + 8


def test_reextract_after_join_reads_phase_from_catalog(tmp_path):
    from celeris.particlesets import _joined_micrographs
    from celeris.pipeline_movie import _phase_columns
    prj = Project(str(tmp_path / "prj"))
    a, (m1,) = _movies(prj, tmp_path, "a", 1)
    b, (m2,) = _movies(prj, tmp_path, "b", 1)
    prj.add_micrograph(b, m2, b.per_movie("Micrographs", prj.movie(m2), ".mrc"), APIX, (2048, 2048),
                       pp.CTFFit(15000., 14000., 30., 4., 1., {}), dict(phase_shift_deg=78.25))
    j = prj.new_job("ParticleSets", {}, [a, b], "join")
    mc = _joined_micrographs(prj, j, [a, b], lambda *args: None)
    assert _phase_columns(prj, mc, m1, 2)["phase_shift"].tolist() == [0., 0.]
    assert _phase_columns(prj, mc, m2, 2)["phase_shift"].tolist() == [78.25, 78.25]
    from celeris import micview
    stem = prj.movie(m2)["stem"]

    def panel():
        return next(r for r in micview.mic_rows(prj, mc) if r["stem"] == stem)

    assert panel()["phase_shift_deg"] == 78.25
    prj.add_micrograph(mc, m2, b.per_movie("Micrographs", prj.movie(m2), ".mrc"), APIX, (2048, 2048),
                       pp.CTFFit(8500., 8300., 20., 4., 1., {}), dict(phase_shift_deg=65.))
    assert (panel()["phase_shift_deg"], panel()["defocus_a"]) == (65., 8400.)


def test_optics_groups_judged_per_input(monkeypatch):
    """An imported set (its own optics_group column) joined with a plain extraction: the plain one's rows take their
    movies' beam-tilt groups - the joined column's NaN made them all group 1."""
    from types import SimpleNamespace
    import pandas as pd
    from celeris import export, particlesets as ps
    rows = pd.DataFrame(dict(_src=[0, 0, 1, 1, 1, 1], optics_group=[1.0, 2.0, np.nan, np.nan, np.nan, np.nan],
                             movie_id=[1, 1, 10, 10, 11, 11]))
    stacks = [SimpleNamespace(type="Extract", params=dict(micrographs=5)),
              SimpleNamespace(type="Extract", params=dict(micrographs=7))]
    monkeypatch.setattr(export, "movie_optics_groups",
                        lambda project, mids: (np.where(np.asarray(mids) == 10, 1, 2), ["a", "b"], [{}, {}]))
    og = ps._optics_groups(None, rows, stacks)
    assert og[0] != og[1]                                        # the import's two groups
    assert og[2] == og[3] and og[4] == og[5] and og[2] != og[4]  # the plain set's two beam-tilt groups
    assert len(set(og)) == 4


def test_registry_wiring():
    from celeris import citations, mdpage, uimeta
    from celeris.scheduler import CPU_JOBS, LIGHT_JOBS
    assert "ParticleSets" in jobs.registry() and "ParticleSets" in CPU_JOBS and "ParticleSets" in LIGHT_JOBS
    assert citations.JOB_REFS["ParticleSets"] == () and "ParticleSets" in mdpage.GUIDE_FOR
    assert uimeta.TYPES["ParticleSets"]["name"] == "Join, split or filter particles"
    from celeris.api import method_name
    assert method_name("ParticleSets") == "particle_sets"


def test_strict_duplicates_before_the_half_split(P, monkeypatch):
    """jobs._posed_particles (every 3D job at poses) and unique_source (Class2D, Refine3D from a map) leave out
    particles picked twice before any half split: centres 60 A apart at a duplicate distance of 70 A keep every
    other one, the best fit / pick score; keep_duplicates (expert) keeps them, counts them, and the half-set record
    notes it and judges the pairs in different halves (compromised: far above 2 %)."""
    from types import SimpleNamespace
    from celeris import validation as vl
    prj = P["prj"]
    from celeris import jobs_sources, jobs_initial, jobs_refine3d  # (split: patched where used)
    for _mod in (jobs, jobs_sources, jobs_initial, jobs_refine3d):
        monkeypatch.setattr(_mod, "duplicate_distance", lambda project, pj: 70.0)
    out = {}
    for keep in (False, True):
        job = SimpleNamespace(type="Reconstruct", name="probe", id=0, params=dict(keep_duplicates=keep))
        src, poses, t0, half, n_dup, dist, img = jobs._posed_particles(prj, job, P["ex"], P["r3"], (), lambda *a: None,
                                                                       with_img=True)
        out[keep] = (src.N, dict(jobs._posed_particles.duplicates), half)
        if not keep:                # (fits tie: by uid; the kept ones none closer than 70 A on one micrograph)
            c = jobs._centres(prj, P["ex"], np.asarray(poses["uid"], np.int64))
            mv = src.parts["celMovie"].to_numpy(np.int64)
            for m in np.unique(mv):
                x = np.sort(c[mv == m, 0])
                assert (np.diff(x) > 70).all()
    nd = out[False][1]["duplicates_removed"]
    assert N // 3 <= out[False][0] <= N // 2 and out[False][0] + nd == N and out[False][1]["duplicate_distance_a"] == 70
    assert out[True][0] == N and out[True][1]["duplicates_kept"] == nd and out[True][1]["duplicates_removed"] == 0
    # the record of a job that kept them (halves alternate in the poses: every pair is in both halves)
    src = particle_source(prj, P["ex"])
    job = prj.new_job("Reconstruct", dict(keep_duplicates=True), [P["ex"]], "probe_keep")
    ev = vl.evidence(prj, job, 4.0, 32.0, P["r3"], P["ex"], src, np.arange(src.N), out[True][2])
    r = vl.decide(ev)
    assert r["status"] == "compromised" and {"duplicates_kept", "near_duplicates_in_both_halves"} <= {
        x["code"] for x in r["reasons"]}
    # a source without poses: picked centres, the better pick score (score = position along the row)
    src = particle_source(prj, P["ex"])
    info = jobs.unique_source(prj, SimpleNamespace(params={}), P["ex"], src, log=lambda *a: None)
    assert info["duplicates_removed"] == N // 2 and src.N == N // 2
    sc = jobs._pick_scores(prj, P["ex"], src.parts["celUid"].to_numpy(np.int64))
    assert (np.asarray(sc) % 2 == 1).all()          # 1, 3, 5 ...: of each pair the higher score


def _subset_per_group_oracle(rows, og, s, rng):
    """The per-group limits as they were written (one pass over every row per group): what a seed must still give."""
    from celeris.particlesets import _choose
    keep = np.ones(len(rows), bool)
    for lim, grp in ((s.per_optics_group, og), (s.per_micrograph, rows["movie_id"].to_numpy(np.int64))):
        if lim > 0:
            for g in np.unique(grp[keep]):
                i = np.flatnonzero(keep & (grp == g))
                if len(i) > lim:
                    keep[np.setdiff1d(i, _choose(rng, i, lim))] = False
    return keep


def test_per_group_limits_are_one_pass_with_the_same_draws():
    """per_micrograph / per_optics_group: the rows a seed keeps are the ones the per-group loop kept, and the limit
    over many micrographs is one sorted pass (it compared every row once per micrograph: minutes at millions)."""
    import time
    import pandas as pd
    from celeris.particlesets import ParticleSetsSettings, _subset
    for seed in range(6):
        r0 = np.random.default_rng(100 + seed)
        n = int(r0.integers(0, 3000))
        rows = pd.DataFrame(dict(movie_id=r0.integers(-3, 60, n) * 10 ** int(r0.integers(0, 10))))
        og = r0.integers(0, 4, n)
        s = ParticleSetsSettings(particles=("1",), per_micrograph=int(r0.integers(0, 40)),
                                 per_optics_group=int(r0.integers(0, 2)) * int(r0.integers(1, 900)))
        keep, out = _subset(rows, og, s, np.random.default_rng(seed))
        want = _subset_per_group_oracle(rows, og, s, np.random.default_rng(seed))
        assert np.array_equal(keep, want), seed
        assert sum(out.values()) == n - int(keep.sum())
    r0 = np.random.default_rng(0)
    n, n_mic = 600_000, 60_000
    rows = pd.DataFrame(dict(movie_id=r0.integers(0, n_mic, n)))
    s = ParticleSetsSettings(particles=("1",), per_micrograph=8)
    t0 = time.perf_counter()
    keep, out = _subset(rows, np.zeros(n, np.int64), s, np.random.default_rng(1))
    dt = time.perf_counter() - t0
    assert int(np.bincount(rows["movie_id"].to_numpy()[keep]).max()) == 8 and out["per_micrograph"] == n - keep.sum()
    assert dt < 10, f"{dt:.1f} s"            # (the loop over micrographs: about 60,000 x 0.4 ms)
