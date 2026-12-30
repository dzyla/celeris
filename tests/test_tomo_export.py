# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The RELION 5 files of the subtomogram jobs (relion/particles.star, motion.star, optimisation_set.star) on simulated
tilt series (CPU-capable): only the particles a refinement keeps, and every per-image displacement the stacks were cut
at or the job refined (carried and own per-image shifts; the tilt series' warp: tests/test_tomo_warp.py) as RELION
trajectories (tomo_trajectory.py; its format and gauges: tests/test_tomo_trajectory.py)."""

import os

import numpy as np
import pytest

import test_tomo_refine as tr
from celeris import tomojobs
from celeris.star import read_star
from celeris import tomo_trajectory as tt
from celeris.tomo_extract import TomoParticles
from celeris.tomo_io import tilt_matrices


def _names(path):
    return list(read_star(path)["particles"]["rlnTomoParticleName"])


def _motion(folder):
    """{particle name: (F, 3)} of relion/motion.star, read as RELION does (the general block, then one table each)."""
    b = read_star(os.path.join(folder, "motion.star"))
    n = int(np.asarray(b["general"]["rlnParticleNumber"])[0])
    out = {k: np.c_[v["rlnOriginXAngst"], v["rlnOriginYAngst"], v["rlnOriginZAngst"]].astype(np.float64)
           for k, v in b.items() if k != "general"}
    assert len(out) == n
    return out


def _frames(folder, name="TS_sim"):
    return len(read_star(os.path.join(folder, "tilt_series", f"{name}.star"))[name])


def _opt(folder):
    b = read_star(os.path.join(folder, "optimisation_set.star"))["optimisation_set"]
    return {c: str(b[c].iloc[0]) for c in b.columns}


def test_trajectories_move_the_images_by_the_shifts():
    """lift: a 2D image shift d becomes A^T (d, 0) - RELION's projection [A (x + row)]_xy moves the image by d and
    leaves the depth - and a fitted 3D motion D is written as it is."""
    rng = np.random.default_rng(0)
    F = 7
    A = tilt_matrices(rng.normal(0, 2, F), np.linspace(-60, 60, F), np.full(F, 85.0))
    d = rng.normal(0, 3, (F, 2))
    proj = np.einsum("fij,fj->fi", A, tt.lift(A, d))
    np.testing.assert_allclose(proj[:, :2], d, atol=1e-12)
    np.testing.assert_allclose(proj[:, 2], 0, atol=1e-12)
    D = rng.normal(0, 2, (F, 3))
    AD = np.einsum("fij,fj->fi", A, D)
    np.testing.assert_allclose(tt.lift(A, AD[:, :2], D), D, atol=1e-12)


@pytest.fixture
def stacks(tmp_path):
    """A relion-layout extraction (its jobs write their RELION 5 files themselves)."""
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=3, noise=0.5)
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1), layout="relion")
    return P, reg, j3, n


@pytest.fixture
def series_stacks(tmp_path):
    """A series-layout extraction (one stack per tilt series: RELION 5 files only through the export)."""
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=3, noise=0.5)
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1), layout="series")
    return P, reg, j3, n


def test_refinement_exports_only_the_particles_it_keeps(stacks):
    """drop_frac leaves the worst-fitting quarter out of the poses (used False, picks keep False): RELION's particles
    star holds the same particles (not all n, which would put the left-out ones back in RELION's refinement)."""
    P, reg, j3, n = stacks
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", n_iter=1, res_start_a=25.0,
                                                                     diameter_a=150.0, sharpen=False, mask="none",
                                                                     drop_frac=0.25))
    s = reg["TomoRefine3D"].run(P, j)
    jj = P.job(j.id)
    poses = P.table(jj, "poses").read()
    used = np.asarray(poses["used"], bool)
    assert 0 < used.sum() < n, used.sum()
    names = _names(os.path.join(jj.path, "relion", "particles.star"))
    assert len(names) == int(used.sum()) == s["relion_export"]["particles"]
    assert s["relion_export"]["left_out"] == n - int(used.sum())
    picks = P.table(jj, "picks").read()
    tp = TomoParticles.load(P, j3.id)
    num = {int(u): int(v) for u, v in zip(tp.particles["uid"], tp.particles["number"])}
    kept = {f"TS_sim/{num[int(u)]}" for u, k in zip(picks["uid"], picks["keep"]) if k}
    assert set(names) == kept
    assert "rlnTomoTrajectoriesFile" not in _opt(os.path.join(jj.path, "relion"))    # (nothing moved)


def test_local_shifts_are_exported_as_trajectories(stacks):
    """A pose job whose images carry per-image shifts (ishifts/, here +2 / -4 / +2 Å in x, 1.5 Å in y in three tilts):
    the next job's relion/motion.star puts each image there - [A_f traj_f]_xy = the shift, depth 0, zero in the other
    tilts it has an image in, one row per frame of the tilt-series star - and the optimisation set names it. A
    TomoExtract cut at those shifts writes the same trajectories (its stacks hold them), and a job on those stacks
    carries them."""
    P, reg, j3, n = stacks
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    tp3 = TomoParticles.load(P, j3.id)
    rows, A, _ = tp3.ts_set.geometry(0)
    tu = np.asarray(tp3.ts_set.tilts["tilt_uid"])[rows]
    moved = {3: (2.0, 1.5), 9: (-4.0, 1.5), 15: (2.0, 1.5)}                 # frame -> (dx, dy) Å
    d = np.zeros((len(tp3.tilts["uid"]), 2))
    fr = np.array([int(np.flatnonzero(tu == u)[0]) for u in tp3.tilts["tilt_uid"]])
    for f, v in moved.items():
        d[fr == f] = v
    P.table(P.job(j4.id), "ishifts").write(dict(uid=np.asarray(tp3.tilts["uid"], np.int64),
                                                tilt_uid=np.asarray(tp3.tilts["tilt_uid"], np.int64),
                                                dx_a=d[:, 0].astype(np.float32), dy_a=d[:, 1].astype(np.float32)),
                                           np.asarray(tp3.tilts["ts"], np.int32))
    def frames_seen(tp):                                         # particle name -> frames with an image
        num = {int(u): int(v) for u, v in zip(tp.particles["uid"], tp.particles["number"])}
        out = {}
        for u, f in zip(tp.tilts["uid"], tp.tilts["row"]):
            out.setdefault(f"TS_sim/{num[int(u)]}", set()).add(int(f))
        return out

    def check(folder, names, seen):
        assert _opt(folder)["rlnTomoTrajectoriesFile"] == os.path.join(os.path.abspath(folder), "motion.star")
        m = _motion(folder)
        assert set(m) == set(names) and len(m) == n
        F = _frames(folder)
        assert F == len(rows)
        for nm, t in m.items():
            assert t.shape == (F, 3)
            f_in = sorted(seen[nm])                              # (tilts without its image: any value)
            img = np.einsum("fij,fj->fi", A[f_in], t[f_in])
            np.testing.assert_allclose(img[:, 2], 0, atol=1e-5)
            want = np.array([moved.get(f, (0.0, 0.0)) for f in f_in])
            np.testing.assert_allclose(img[:, :2], want, atol=1e-5)
    j5 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j4.id), dict(sym="C1", diameter_a=150.0))
    s5 = reg["TomoReconstructParticle"].run(P, j5)
    f5 = os.path.join(P.job(j5.id).path, "relion")
    check(f5, _names(os.path.join(f5, "particles.star")), frames_seen(tp3))
    assert "re-extract" in s5["relion_export"]["note"]
    # cut again at the shifts: the extraction's own RELION files carry them, and so does a job on its stacks
    j6 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id), dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0,
                                                                    layout="relion", dtype="float32"))
    reg["TomoExtract"].run(P, j6)
    f6 = os.path.join(P.job(j6.id).path, "relion")
    check(f6, _names(os.path.join(f6, "particles.star")), frames_seen(tp3))
    j7 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j6.id), dict(sym="C1", diameter_a=150.0))
    s7 = reg["TomoReconstructParticle"].run(P, j7)
    f7 = os.path.join(P.job(j7.id).path, "relion")
    check(f7, _names(os.path.join(f7, "particles.star")), frames_seen(TomoParticles.load(P, j6.id)))
    assert "note" not in s7["relion_export"]                    # (its stacks hold the shifts)


def _poses_by_name(P, job_id, tp):
    """{particle name: (rot, tilt, psi, ox, oy, oz)} of a pose job's used particles (poses/)."""
    q = P.table(P.job(job_id), "poses").read()
    num = {(int(t), int(u)): int(n) for t, u, n in zip(tp.particles["ts"], tp.particles["uid"], tp.particles["number"])}
    out = {}
    for t, u, a, b, c, x, y, z, used in zip(q["movie"], q["uid"], q["rot"], q["tilt"], q["psi"], q["origin_x_a"],
                                            q["origin_y_a"], q["origin_z_a"], q["used"]):
        if used:
            out[f"{tp.ts_set.series[int(t)]['name']}/{num[(int(t), int(u))]}"] = (a, b, c, x, y, z)
    return out


def _check_posed_star(path, want, names_ok):
    """A pose job's exported particles.star: exactly the used particles, their angles and origins, images among
    names_ok."""
    rs = read_star(path)["particles"]
    got = {str(n): r for n, r in zip(rs["rlnTomoParticleName"], rs[["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
                                                                      "rlnOriginXAngst", "rlnOriginYAngst",
                                                                      "rlnOriginZAngst"]].to_numpy(float))}
    assert set(got) == set(want), (len(got), len(want))
    for nm, v in want.items():
        np.testing.assert_allclose(got[nm], np.asarray(v, float), atol=1e-4, err_msg=nm)
    assert set(str(x) for x in rs["rlnImageName"]) <= set(names_ok)


def test_series_jobs_export_to_relion5_with_per_particle_stacks(series_stacks, monkeypatch):
    """A series-layout extraction and the pose jobs on it write no RELION star of their own (it would name stacks that
    do not exist): their summary says how to export and how much disk it takes. The export (API JobResult.export,
    MCP export_job -> export.export) holds the stacks, writes the per-particle stacks after the disk check (in the
    series stack's precision, budgeted at what is written), then the RELION 5 files from one snapshot of the tables;
    each particle's stack holds exactly its own frames, its visible frames come from the committed ptilts, and a pose
    job's star holds exactly its used particles with their angles and origins.
    RELION 5 reads a 2D-stack particle's whole file; "index@stack" would read one image. Without room nothing is
    written; exporting deletes nothing of the job's."""
    import json as _json
    import mrcfile
    import celeris as cel
    from celeris import mcp_server, scratch, tomo_extract as te
    P, reg, j3, n = series_stacks
    job = P.job(j3.id)
    assert job.params["layout"] == "series"
    assert not os.path.exists(os.path.join(job.path, "relion", "particles.star"))
    note = P.summary_of(job)["relion_export"]
    assert note.startswith("For RELION 5, export these particles with an Export particles job") and " GB)." in note
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", n_iter=1, res_start_a=25.0,
                                                                     diameter_a=150.0, sharpen=False, mask="none",
                                                                     drop_frac=0.25))
    s = reg["TomoRefine3D"].run(P, j)
    assert s["relion_export"]["note"] == note and not os.path.exists(os.path.join(P.job(j.id).path, "relion"))
    tp = TomoParticles.load(P, j3.id)
    assert len(set(np.asarray(tp.particles["first"]).tolist())) > 1          # (the test means something)
    # visible frames from the committed tables = what the extraction wrote beside them
    vis = te.visible_frames(tp)
    for t, ser in enumerate(tp.ts_set.series):
        with open(os.path.join(job.data_path, "visible", f"{ser['name']}.json"), encoding="utf-8") as f:
            assert _json.load(f) == vis[t]
    # no room: nothing written, one sentence with the size
    monkeypatch.setattr(scratch, "room", lambda path: 100.0)
    prj = cel.open(P.root)
    with pytest.raises(te.NoRoom, match=r"^Not enough disk space for the RELION 5 stacks of .*: they need [0-9.]+ GB"):
        prj.job(j3.id).export("relion")
    assert not os.path.isdir(os.path.join(job.data_path, "Subtomograms"))
    monkeypatch.undo()
    # the stacks are held for the whole export: a clean-up of old generations meanwhile removes nothing
    os.makedirs(os.path.join(job.path, "relion"), exist_ok=True)
    with open(os.path.join(job.path, "relion", "keep_me.txt"), "w", encoding="utf-8") as f:
        f.write("x")
    from celeris import maputil
    drops, real = [], maputil.write_mrc

    def write_during_cleanup(*a, **kw):                # (a Live round ending meanwhile: its clean-up of generations)
        with te.job_lock(P.job(j3.id), "stacks", exclusive=True, blocking=False) as held:
            drops.append(held)                         # False: the export holds the stacks (shared)
        drops.append(te.drop_old_generations(P, P.job(j3.id), log=lambda *x: None))
        return real(*a, **kw)
    monkeypatch.setattr(maputil, "write_mrc", write_during_cleanup)
    before = {os.path.join(d, x) for root in (job.path, job.data_path) for d, _, fs in os.walk(root) for x in fs}
    out = te.export_relion(P, job, log=lambda *a: None)
    monkeypatch.undo()
    assert drops and all(d is False for d in drops[::2])        # the stacks lock: never acquired exclusively
    assert all(d == 0 for d in drops[1::2])                       # the clean-up: nothing removed
    after = {os.path.join(d, x) for root in (job.path, job.data_path) for d, _, fs in os.walk(root) for x in fs}
    assert before <= after and os.path.exists(os.path.join(job.path, "relion", "keep_me.txt"))   # nothing deleted
    assert out == os.path.join(job.path, "relion", "particles.star")
    star = read_star(out)
    names = [str(x) for x in star["particles"]["rlnImageName"]]
    assert len(set(names)) == len(names) == tp.n and not any("@" in x for x in names)
    assert all(os.path.exists(x) and x.endswith("_stack2d.mrcs") for x in names)
    assert list(star["particles"]["rlnTomoVisibleFrames"]) == [v for t in sorted(vis) for v in vis[t]]
    series = {s_["name"]: k for k, s_ in enumerate(tp.ts_set.series)}
    key = {(int(t), int(m)): i for i, (t, m) in enumerate(zip(tp.particles["ts"], tp.particles["number"]))}
    for pname, path in zip(star["particles"]["rlnTomoParticleName"], names):  # the particle - image correspondence
        ts, num = str(pname).rsplit("/", 1)
        with mrcfile.open(path, permissive=True) as m:
            got = np.asarray(m.data, np.float32)
        want = tp.images(key[(series[ts], int(num))])
        assert got.shape == want.shape and np.array_equal(got, want), (pname, path)
    by_name = dict(zip((str(x) for x in star["particles"]["rlnTomoParticleName"]), names))
    nm = lambda i: f"{tp.ts_set.series[int(tp.particles['ts'][i])]['name']}/{int(tp.particles['number'][i])}"
    i1 = next(i for i in range(1, tp.n) if tp.particles["ts"][i] == tp.particles["ts"][0])
    with mrcfile.open(by_name[nm(0)], permissive=True) as a, mrcfile.open(by_name[nm(i1)], permissive=True) as b:
        assert not np.array_equal(np.asarray(a.data), np.asarray(b.data))   # offsets 0 and first[i1]: different images
    assert te.write_relion_stacks(P, job, log=lambda *a: None)["written"] == 0   # nothing written twice
    # the refinement through MCP: exactly its used particles with their angles and origins (one stack rewritten after
    # it went missing)
    os.remove(by_name[nm(i1)])
    q = P.table(P.job(j.id), "poses").read()                      # a saved pose a rotation matrix would turn into
    u0 = int(np.flatnonzero(np.asarray(q["used"], bool))[0])     # (0, 180, -180): written as saved
    for c, v in (("rot", 0.0), ("tilt", 180.0), ("psi", 0.0)):
        q[c] = np.asarray(q[c]).copy()
        q[c][u0] = v
    mv = np.asarray(q.pop("movie"))
    P.table(P.job(j.id), "poses").write(q, mv)
    monkeypatch.setattr(mcp_server, "_p", lambda: P)
    tool = getattr(mcp_server.export_job, "fn", mcp_server.export_job)
    r = _json.loads(tool(str(j.id), "relion"))
    f = os.path.join(P.job(j.id).path, "relion", "particles.star")
    assert os.path.samefile(P.abs(r["written"]), f) and os.path.exists(by_name[nm(i1)])
    want = _poses_by_name(P, j.id, tp)
    assert 0 < len(want) < tp.n                                               # (drop_frac: a used subset)
    assert (0.0, 180.0, 0.0) in {tuple(float(x) for x in v[:3]) for v in want.values()}
    _check_posed_star(f, want, names)
    assert _opt(os.path.dirname(f))["rlnTomoParticlesFile"] == os.path.abspath(f)
    own = read_star(os.path.join(os.path.dirname(f), "tomograms.star"))["global"]   # its own tilt STAR copies
    for x in own["rlnTomoTiltSeriesStarFile"]:
        assert str(x).startswith(os.path.join(os.path.abspath(os.path.dirname(f)), "tilt_series")) and os.path.exists(x)
    assert "rlnTomoTrajectoriesFile" not in _opt(os.path.dirname(f))       # (no motion: none named, none picked up)
    # a TomoReconstructParticle on the series stacks, through the API
    j5 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    s5 = reg["TomoReconstructParticle"].run(P, j5)
    assert s5["relion_export"]["note"] == note
    f5 = prj.job(j5.id).export("relion")
    _check_posed_star(f5, _poses_by_name(P, j5.id, tp), names)
    with pytest.raises(ValueError, match="RELION"):
        prj.job(j.id).export("cryosparc")


def test_series_export_precision_hand_and_ctf_refusal(series_stacks):
    """A float16 series extraction's per-particle stacks are float16, budgeted at the bytes written; a hand override
    reaches rlnTomoHand; stacks weighted by sign(CTF) or the dose weight alone (ctf flip / none) are refused for RELION
    5 with one sentence (its summary says so; the job writes no star)."""
    import mrcfile
    import celeris as cel
    from celeris import tomo_extract as te
    P, reg, j3, n = series_stacks
    picks = P.job(j3.id).params["picks"]
    base = dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0, layout="series")
    jh = tomojobs.new_job(P, "TomoExtract", dict(picks=picks), dict(base, dtype="float16", hand="+1"))
    reg["TomoExtract"].run(P, jh)
    r = te.write_relion_stacks(P, P.job(jh.id), log=lambda *a: None)
    assert r["written"] > 0 and r["bytes"] == r["budget"]
    out = cel.open(P.root).job(jh.id).export("relion")
    first = str(read_star(out)["particles"]["rlnImageName"].iloc[0])
    with mrcfile.open(first, permissive=True, header_only=True) as m:
        assert int(m.header.mode) == 12
    tomos = read_star(os.path.join(os.path.dirname(out), "tomograms.star"))["global"]
    assert set(tomos["rlnTomoHand"].astype(float)) == {1.0}
    assert not os.path.exists(os.path.join(os.path.dirname(out), ".tomograms.tmp.star"))
    jn = tomojobs.new_job(P, "TomoExtract", dict(picks=picks), dict(base, dtype="float32", ctf="none"))
    reg["TomoExtract"].run(P, jn)
    why = P.summary_of(P.job(jn.id))["relion_export"]
    assert why.startswith("RELION 5 cannot read the stacks of") and "ctf none" in why
    with pytest.raises(ValueError, match="RELION 5 cannot read the stacks"):
        cel.open(P.root).job(jn.id).export("relion")
    assert not os.path.isdir(os.path.join(P.job(jn.id).data_path, "Subtomograms"))


def test_series_export_round_two(series_stacks, monkeypatch):
    """A float16 stack with a constant frame is written float16 at the bytes budgeted; TomoCtfRefine's
    B per tilt goes into the tilt star (rlnCtfBfactor, applied in the stacks' CTF weights); an export that fails
    before the job's first commit gives its stacks lock back; concurrent exports use temp names of their own."""
    import threading
    import mrcfile
    from celeris import tomo_extract as te, tomo_io
    from celeris.tomo_io import TiltSeriesSet, write_relion_tilt_series
    P, reg, j3, n = series_stacks
    picks = P.job(j3.id).params["picks"]
    jh = tomojobs.new_job(P, "TomoExtract", dict(picks=picks), dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0,
                                                                     layout="series", dtype="float16"))
    reg["TomoExtract"].run(P, jh)
    job = P.job(jh.id)
    tp = te.TomoParticles.load(P, job)
    with mrcfile.mmap(tp.stack_path(0), mode="r+") as m:         # a constant nonzero frame
        a = int(tp.particles["first"][0])
        m.data[a] = np.float16(3.0)
    r = te.write_relion_stacks(P, job, log=lambda *x: None)
    assert r["written"] == tp.n and r["bytes"] == r["budget"]
    out0 = te._relion_stack_paths(job, tp)[0]
    with mrcfile.open(out0, permissive=True) as m:
        assert int(m.header.mode) == 12 and np.all(np.asarray(m.data[0]) == np.float16(3.0))
    # B per tilt in the tilt star
    ts = TiltSeriesSet.load(P, job)
    B = np.linspace(0.0, 120.0, len(ts.tilts["tilt_uid"])).astype(np.float32)
    ts.set_column("ctf_bfactor", B)
    folder = os.path.join(str(P.root), "bstar")
    write_relion_tilt_series(P, ts, folder)
    one = read_star(os.path.join(folder, "tilt_series", f"{ts.series[0]['name']}.star"))
    tab = next(iter(one.values()))
    assert "rlnCtfBfactor" in tab and float(np.asarray(tab["rlnCtfBfactor"], float).max()) > 0
    # an export of a job not run yet: refused, and its stacks lock given back
    jq = tomojobs.new_job(P, "TomoExtract", dict(picks=picks), dict(bin=1.0, box=48, crop=tr.BOX, layout="series"))
    with pytest.raises(Exception):
        te.export_relion(P, P.job(jq.id), log=lambda *x: None)
    with te.job_lock(P.job(jq.id), "stacks", exclusive=True, blocking=False) as held:
        assert held is True
    # concurrent exports: temp names of their own, none left behind
    names, real = [], tomo_io.write_relion_tilt_series

    def spy(*a, **kw):
        names.append(kw.get("name"))
        with te.job_lock(job, "export", exclusive=True, blocking=False) as other:
            busy.append(other)                                     # False: one export of a job at a time
        return real(*a, **kw)
    busy = []
    monkeypatch.setattr(tomo_io, "write_relion_tilt_series", spy)
    errs = []

    def run():
        try:
            te.export_relion(P, job, log=lambda *x: None)
        except Exception as e:                                     # noqa: BLE001
            errs.append(e)
    th = [threading.Thread(target=run) for _ in range(2)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert not errs and len(names) == 2 and len(set(names)) == 2 and all(x.startswith(".tomograms.") for x in names)
    assert busy == [False, False]
    assert not [f for f in os.listdir(os.path.join(job.path, "relion")) if f.endswith(".tmp.star")]


def test_defocus_with_a_tomogram_offset_and_the_export_notes(series_stacks, tmp_path):
    """With the tomogram centred at z0 (z_offset_a), RELION's depth is ours minus A[2,2] z0, so the
    exported tilt defocus carries hand x A[2,2] x z0 and RELION's defocus of a particle (U + hand x depth) equals the
    one the images were cut with; the export says in plain sentences what RELION 5 will not reproduce (a per-tilt B,
    dose weighting below 300 kV)."""
    import types
    from celeris import tomo_extract as te
    from celeris.tomo_io import TiltSeriesSet, tilt_matrices, write_relion_tilt_series
    P, reg, j3, n = series_stacks
    ts = TiltSeriesSet.load(P, P.job(j3.id))
    ser = ts.series[0]
    assert ser.get("ctf") and ser.get("aligned")
    z0, hand = 150.0, float(ser["hand"])
    ser["tomogram"] = dict(ser.get("tomogram") or {}, z_offset_a=z0)
    write_relion_tilt_series(P, ts, str(tmp_path / "rel"))
    tab = next(iter(read_star(str(tmp_path / "rel" / "tilt_series" / f"{ser['name']}.star")).values()))
    df = ts.table(0)
    df = df[df["enabled"].astype(bool)]
    A = tilt_matrices(df["x_tilt"].to_numpy(), df["y_tilt"].to_numpy(), df["z_rot"].to_numpy())
    X = np.array([40.0, -25.0, 60.0])                              # a particle, our frame (Å)
    ours = df["defocus_u"].to_numpy() + hand * (A @ X)[:, 2]
    xr = X - np.array([0.0, 0.0, z0])                              # RELION's frame: from the tomogram's centre
    relion = np.asarray(tab["rlnDefocusU"], float) + hand * (A @ xr)[:, 2]
    np.testing.assert_allclose(relion, ours, atol=1e-2)
    tp = types.SimpleNamespace(premultiplied=True, n=3, tilts={"ctf_bfactor": np.array([0.0, 12.0])},
                               ts_set=types.SimpleNamespace(series=[dict(kv=200.0)]))
    notes = te.export_notes(tp)
    assert len(notes) == 2 and "B-factor per tilt" in notes[0] and "200 kV" in notes[1]
    tp300 = types.SimpleNamespace(premultiplied=True, n=3, tilts={"ctf_bfactor": np.zeros(2)},
                                  ts_set=types.SimpleNamespace(series=[dict(kv=300.0)]))
    assert te.export_notes(tp300) == []


def _settled(P, jid, timeout=60.0):
    """Wait for the dashboard queue to finish an export, including time spent queued."""
    import time
    deadline = time.monotonic() + timeout
    while True:
        job = P.job(jid)
        if job.status not in ("queued", "running"):
            assert job.status == "finished", (job.status, P.summary_of(job))
            return job
        if time.monotonic() >= deadline:
            pytest.fail(f"Export {jid} still {job.status} after {timeout}s: {P.summary_of(job)}")
        time.sleep(0.1)


def test_export_particles_job_writes_relion5_for_tomography(series_stacks):
    """The dashboard's Export particles job takes tomography particles (made through /api/project/new, run by the
    scheduler): RELION 5 files by the same writer as the API / MCP export, the per-particle stacks of a series
    extraction, IMPORT.txt with the RELION 5 commands; cryoSPARC and the single-particle settings are refused; it is a
    Next of a subtomogram refinement; stacks RELION would misread are refused at the input."""
    from fastapi.testclient import TestClient
    from celeris import exportjob, jobinputs, webapp, tomo_extract as te
    P, reg, j3, n = series_stacks
    tp = TomoParticles.load(P, j3.id)
    c = TestClient(webapp.create(str(P.root) + "_web", project_dir=P.root))
    H = {"x-celeris-project": P.root}
    r = c.post("/api/project/new", headers=H, json=dict(type="ExportParticles", inputs={"particles": j3.id},
                                                          settings={"format": "cryosparc"}))
    assert r.status_code == 400 and "RELION 5 only" in r.text
    for bad, words in ((dict(stacks="copy"), "set stacks to link"), (dict(out_dir="x"), "clear the output folder"),
                       (dict(rejected=True), "turn rejected off"), (dict(classes=[1]), "clear the classes"),
                       (dict(relion_optics="corrected"), "set relion_optics to columns"),
                       (dict(precision="float32"), "leave precision and keep_mrc"),
                       (dict(keep_mrc=True), "leave precision and keep_mrc")):
        r = c.post("/api/project/new", headers=H, json=dict(type="ExportParticles", inputs={"particles": j3.id},
                                                              settings=dict(format="relion", **bad)))
        assert r.status_code == 400 and words in r.text, (bad, r.text)
    assert "clear the poses input" in exportjob.tomo_refusal(P.job(j3.id), exportjob.ExportParticlesSettings(), True)
    r = c.post("/api/project/new", headers=H, json=dict(type="ExportParticles", inputs={"particles": j3.id},
                                                          settings={}))           # (the default "both": RELION 5)
    assert r.status_code == 200, r.text
    jid = int(r.json()["job"][:3])
    assert P.job(jid).params["format"] == "relion"
    job = _settled(P, jid)
    s = P.summary_of(job)
    star = P.abs(s["files"]["relion"])
    assert s["particles"] == tp.n and os.path.exists(star) and os.path.exists(P.abs(s["files"]["relion_optimisation_set"]))
    names = [str(x) for x in read_star(star)["particles"]["rlnImageName"]]
    assert len(set(names)) == tp.n and all(os.path.exists(x) for x in names)          # the per-particle stacks
    with open(os.path.join(job.path, "export", "IMPORT.txt"), encoding="utf-8") as f:
        txt = f.read()
    assert "relion_tomo_reconstruct_particle --i" in txt and "optimisation_set.star" in txt
    assert exportjob.key(s).endswith("relion")
    # a subtomogram refinement: Export particles is among its Next suggestions, and its export runs as a job too
    jr = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", n_iter=1, res_start_a=25.0,
                                                                      diameter_a=150.0, sharpen=False, mask="none"))
    reg["TomoRefine3D"].run(P, jr)
    nxt = jobinputs.suggest_next(P, jr.id, None, 10)
    assert any(x.get("type") == "ExportParticles" for x in nxt), nxt
    r = c.post("/api/project/new", headers=H, json=dict(type="ExportParticles", inputs={"particles": jr.id},
                                                          settings={"format": "relion"}))
    assert r.status_code == 200, r.text
    jid2 = int(r.json()["job"][:3])
    job2 = _settled(P, jid2)
    s2 = P.summary_of(job2)
    rs = read_star(P.abs(s2["files"]["relion"]))["particles"]
    assert "rlnAngleRot" in rs and set(str(x) for x in rs["rlnImageName"]) <= set(names)
    with open(os.path.join(job2.path, "export", "IMPORT.txt"), encoding="utf-8") as f:
        txt2 = f.read()                                    # the commands with this export's values
    assert f"--b 48 --crop {tr.BOX} --bin 1 --sym C1" in txt2 and "--particle_diameter 150" in txt2
    assert "mpirun -n 3 relion_refine_mpi --ios" in txt2 and "relion_refine --" not in txt2
    assert P.summary_of(job2)["images_of"] == P.job(j3.id).name           # the extraction holds the images
    assert "--healpix_order 4 --auto_local_healpix_order 4" in txt2 and "--ini_high" in txt2
    # a particle reconstruction of the series stacks, exported through the job too
    j5 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j5)
    r = c.post("/api/project/new", headers=H, json=dict(type="ExportParticles", inputs={"particles": j5.id},
                                                          settings={"format": "relion"}))
    assert r.status_code == 200, r.text
    jid5 = int(r.json()["job"][:3])
    job5 = _settled(P, jid5)
    s5 = P.summary_of(job5)
    assert "rlnAngleRot" in read_star(P.abs(s5["files"]["relion"]))["particles"]
    # the New job form never fills the poses input of tomography particles with a single-particle alignment
    spa = P.new_job("Refine3D", dict(sym="C1"), ())
    P.set_status(spa, "finished", dict(resolution_a=4.0))
    pre = jobinputs.prefill(P, "ExportParticles", {"particles": jr.id})["inputs"]
    assert pre.get("poses") in (None, "", 0), pre
    used = int(np.asarray(P.table(P.job(jr.id), "poses").read(["used"])["used"], bool).sum())
    txt_in = jobinputs.resolve_text(P, "ExportParticles", {"particles": jr.id})["particles"]
    assert txt_in.startswith(f"{used:,} particles") and f"poses from TomoRefine3D {jr.id:03d}" in txt_in, txt_in
    r = c.post("/api/project/new", headers=H, json=dict(type="ExportParticles", settings={"format": "relion"},
                                                          inputs={"particles": jr.id, "poses": spa.id}))
    assert r.status_code == 400 and "clear the poses input" in r.text, r.text
    # stacks RELION 5 would misread: refused at the input, also through /api/project/new
    picks = P.job(j3.id).params["picks"]
    jn = tomojobs.new_job(P, "TomoExtract", dict(picks=picks), dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0,
                                                                     layout="series", ctf="none"))
    reg["TomoExtract"].run(P, jn)
    spec = exportjob.spec()
    why = jobinputs.input_refusal(P, spec, spec.inputs[0], P.job(jn.id))
    assert why and "RELION 5 cannot read the stacks" in why
    r = c.post("/api/project/new", headers=H, json=dict(type="ExportParticles", inputs={"particles": jn.id},
                                                          settings={"format": "relion"}))
    assert r.status_code == 400 and "RELION 5 cannot read the stacks" in r.text
    note = P.summary_of(P.job(j3.id))["relion_export"]
    assert note == te.series_export_note(P, P.job(j3.id))


def test_an_extraction_export_marks_the_angles_its_stacks_were_cut_with(series_stacks, monkeypatch):
    """export_relion of an extraction writes tomograms.star with each
    series' astigmatism angles as the stacks were cut (as_read), so tilts whose stored angle is in a CTF strip's
    frame (strip_frame_turns, stood in for here) are marked strip with their turn in the star's row order, not turned
    and marked image; TomoImport auto then reads them in the image frame."""
    from celeris import tomo_extract as te, tomo_io, tomo_io_star
    from celeris.tomo_io import TiltSeriesSet, TomoImportSettings, star_angle_mark, tomo_import_job
    P, reg, j3, n = series_stacks
    job = P.job(j3.id)
    tp = TomoParticles.load(P, j3.id)
    s = tp.ts_set
    assert all(x.get("ctf") for x in s.series)
    uid = tomo_io._row_uids(s)
    tilt = np.asarray(s.tilts["tilt_deg"], np.float64)
    fake = {int(u): (40.0, "000_tomomotionctf_old") for u, t in zip(uid.tolist(), tilt) if abs(t) >= 30}
    assert fake
    for m in (tomo_io, tomo_io_star):                                   # (moved: each module reading it)
        monkeypatch.setattr(m, "strip_frame_turns", lambda project, j, ts=None, report=None, _depth=0: dict(fake))
    out = te.export_relion(P, job, log=lambda *a: None)
    folder = os.path.dirname(out)
    tomos = read_star(os.path.join(folder, "tomograms.star"))["global"]
    for name in tomos["rlnTomoName"]:
        path = os.path.join(folder, "tilt_series", f"{name}.star")
        if not os.path.exists(path):
            path = str(tomos[tomos["rlnTomoName"] == name]["rlnTomoTiltSeriesStarFile"].iloc[0])
        m = star_angle_mark(path)
        assert m and m["frame"] == "strip"
        d = read_star(path)[name]
        want = np.where(np.abs(d["rlnTomoNominalStageTiltAngle"].astype(float)) >= 30, 40.0, 0.0)
        assert np.allclose(m["turns"], want)
    monkeypatch.undo()


def test_tomography_export_refusal_on_check_edit_and_run(series_stacks):
    """The RELION-5-only refusal of tomography particles was made in make alone: check_job (api / MCP) said ok to a
    cryoSPARC export, a queued export edited to format cryosparc was accepted and the run wrote RELION files anyway."""
    from celeris import exportjob, jobs, scheduler
    P, reg, j3, n = series_stacks
    r = jobs.check_job(P, "ExportParticles", {"particles": j3.id}, dict(format="cryosparc"))
    assert not r["ok"] and "RELION 5 only" in r["error"], r
    j = scheduler.queue_job(P, "ExportParticles", {"particles": j3.id}, dict(format="relion"), "tomo")
    with pytest.raises(ValueError, match="RELION 5 only"):
        scheduler.change_settings(P, j, dict(format="cryosparc"))
    assert P.job(j.id).params["format"] == "relion"
    P.update_params(j, format="cryosparc")                       # (a job edited before this check)
    with pytest.raises(ValueError, match="RELION 5 only"):
        exportjob.run_exportparticles(P, P.job(j.id), log=lambda *a: None)
