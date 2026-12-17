# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Python API (api.py): a method per registered job type with the job's inputs and settings, jobs queued (their own
process, as from the dashboard) or inline, their results read back (maps, FSC, masks, particles, picks, exports), and
the array functions on synthetic volumes. CPU is enough (CELERIS_DEVICE=cpu), ~1-2 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_api.py
"""
import dataclasses
import importlib
import inspect
import os

import numpy as np
import pytest

import celeris as cel

PKG = cel.__name__
api = importlib.import_module(f"{PKG}.api")
gpu = importlib.import_module(f"{PKG}.gpu")
pl = importlib.import_module(f"{PKG}.pipeline")
pp = importlib.import_module(f"{PKG}.preprocess")
Store = importlib.import_module(f"{PKG}.project").Project

needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
N, APIX = 64, 2.0


def _registry():
    jobs = importlib.import_module(f"{PKG}.jobs")
    movie = importlib.import_module(f"{PKG}.moviejobs")
    r = dict(movie.movie_registry())
    r.update(jobs.registry())
    return r


# ------------------------------------------------------------------------------------------- generated methods
def test_a_method_for_every_job_type():
    reg = _registry()
    assert len(reg) >= 30
    names = set()
    for t, spec in reg.items():
        name = api.method_name(t)
        assert name.isidentifier() and name not in names, name
        names.add(name)
        fn = getattr(api.Project, name)
        sig = inspect.signature(fn)
        ps = sig.parameters
        ins = [i.name for i in spec.inputs]
        assert list(ps)[1:1 + len(ins)] == ins, (t, list(ps))
        for i in spec.inputs:                                   # required inputs have no default
            opt = i.optional or getattr(i, "kind", "") == "poses"         # poses: from the particles when empty
            assert (ps[i.name].default is inspect.Parameter.empty) != bool(opt), (t, i.name)
        for f in dataclasses.fields(spec.settings):
            if f.name in ins:                                   # an input kept as its settings field (Input.setting)
                continue
            p = ps[f.name]
            assert p.kind is inspect.Parameter.KEYWORD_ONLY
            if f.default is not dataclasses.MISSING:
                assert p.default == f.default, (t, f.name)
        for k in ("wait", "inline", "label", "log", "timeout", "gpus"):
            assert k in ps, (t, k)
        assert t in fn.__doc__ and "Settings" in fn.__doc__
    assert api.method_name("Refine3D") == "refine3d" and api.method_name("MotionCtf") == "motion_ctf"
    assert api.method_name("Import") == "import_movies" and api.method_name("CtfRefine") == "ctf_refine"
    with pytest.raises(TypeError):                              # an unknown setting is an error, not ignored
        api.Project.sharpen(None, refine=1, bogus=3)


# ------------------------------------------------------------------------------------------- array functions
def _maps(seed=0, n=N, apix=APIX):
    rng = np.random.default_rng(seed)
    r = (np.arange(n) + 0.5) * apix
    z, y, x = np.meshgrid(r, r, r, indexing="ij")
    c = n * apix / 2
    blob = lambda cx, cy, cz, s: np.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    v = (blob(c - 14, c, c, 7) + blob(c + 14, c + 4, c, 7)).astype(np.float32)
    h1, h2 = (v + 0.05 * rng.standard_normal(v.shape).astype(np.float32) for _ in range(2))
    return v, h1, h2


@needs_device
def test_array_functions(tmp_path):
    v, h1, h2 = _maps()
    avg = 0.5 * (h1 + h2)
    m = cel.mask(avg, APIX, res_a=8.0, halves=(h1, h2))
    dens = v > 0.1 * v.max()
    assert m.shape == v.shape and m.dtype == np.float32 and m[dens].min() > 0.99 and m.mean() < 0.3
    m2, info = cel.mask(avg, APIX, lowpass_a=10.0, threshold=0.2, invert=True, info=True)
    assert np.allclose(m2, 1 - cel.mask(avg, APIX, lowpass_a=10.0, threshold=0.2), atol=1e-5) and info["invert"]

    f = cel.fsc(h1, h2, APIX)
    assert list(f.curves.columns[:3]) == ["shell", "frequency_inv_a", "resolution_a"] and "unmasked" in f.curves
    fm = cel.fsc(h1, h2, APIX, mask=m)
    assert {"masked", "randomised", "corrected"} <= set(fm.curves) and fm.resolution_a >= 2 * APIX - 1e-6
    curves, res = fm                                            # unpacks
    assert res == fm.resolution_a and len(curves) == N // 2 + 1

    s = cel.sharpen_maps(h1, h2, APIX)                               # automatic mask
    assert s["map"].shape == v.shape and s["resolution_a"] > 0 and s["fsc"].resolution_a == s["resolution_a"]
    s2 = cel.sharpen_maps(h1, h2, APIX, m, b_factor=-20.0, local_res=True)
    assert s2["b_factor"] == -20.0 and s2["local_resolution"].shape == v.shape
    lr, st = cel.local_resolution(h1, h2, APIX, m)
    # This smooth, small-box phantom cannot fit six resolution wavelengths in its
    # default local window. The API must expose insufficient evidence explicitly.
    assert lr.shape == v.shape and st["assessed"] is False
    assert st["median_a"] is None and np.isnan(lr).all() and st["warnings"]

    r, ap = cel.resample(v, APIX, 2 * APIX)
    assert r.shape == (N // 2,) * 3 and abs(ap - 2 * APIX) < 1e-6
    assert np.allclose(cel.flip_hand(cel.flip_hand(v)), v)

    p = cel.projections(v, [[0, 0, 0], [0, 90, 0]], APIX)       # RELION Euler: rot, tilt, psi
    assert p.shape == (2, N, N) and np.allclose(p[0], v.sum(0), atol=1e-3 * v.sum(0).max())
    sh = cel.projections(v, [0, 0, 0], APIX, shifts_a=[[4 * APIX, 0]])[0]
    assert np.allclose(sh, np.roll(p[0], 4, axis=1), atol=1e-3 * p[0].max())    # +x shift: content moves right
    c = cel.ctf(N, APIX, 15000.0, amp_contrast=0.1)
    assert c.shape == (N, N) and abs(c[N // 2, N // 2] - 0.1) < 1e-3          # the amplitude contrast at zero frequency
    assert cel.ctf(N, APIX, 15000.0, half=True).shape == (N, N // 2 + 1)

    path = cel.write_mrc(str(tmp_path / "v.mrc"), v, APIX)
    w, a2 = cel.read_mrc(path)
    assert np.allclose(w, v) and abs(a2 - APIX) < 1e-5

    moved = np.roll(v, 2, axis=2)                               # 2 voxels along x
    al = cel.align_maps(moved, v, APIX, local=True, check_hand=False, max_angle_deg=4.0)
    assert al["aligned"].shape == v.shape and abs(abs(al["t_a"][0]) - 2 * APIX) < 1.0


# ------------------------------------------------------------------------------------------- map jobs
def _refinement(store, seed=0):
    """A finished Refine3D job with half maps, a map and an FSC file, as the refinement writes them."""
    from importlib import import_module
    dg = import_module(f"{PKG}.diagnostics")
    _, h1, h2 = _maps(seed)
    j = store.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    for name, x in (("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("map.mrc", 0.5 * (h1 + h2)),
                    ("map_nomask.mrc", 0.5 * (h1 + h2))):
        store.write_mrc(j.out(name), x, APIX)
    f = cel.fsc(h1, h2, APIX)
    dg.write_fsc(j.out("fsc.json")[:-5], dict(unmasked=f.curves["unmasked"].to_numpy()), N * APIX,
                 resolution_a=f.resolution_a)
    store.set_status(j, "finished", dict(resolution_a=round(f.resolution_a, 2), sym="C1"))
    return j


def test_particles_of_a_tilt_stack_classification(tmp_path):
    """A Class2D of a TomoExtract's tilt stacks has no single-particle image job: particles() says so (NotAvailable,
    naming the table to read) - it raised AttributeError on None."""
    prj = cel.open(str(tmp_path / "prj"), create=True)
    st = prj.store
    tx = st.new_job("TomoExtract", {}, [], "tilts")
    st.set_status(tx, "finished", dict(particles=3))
    c = st.new_job("Class2D", dict(particles=tx.id), [tx], "tomo2d")
    st.table(c, "particles").write(dict(uid=np.arange(3, dtype=np.int64), cls=np.zeros(3, np.int16),
                                        psi=np.zeros(3, np.float32), shift_x_a=np.zeros(3, np.float32),
                                        shift_y_a=np.zeros(3, np.float32)), np.zeros(3, np.int64))
    st.consolidate(c)
    st.set_status(c, "finished", dict(particles=3, classes=1))
    with pytest.raises(cel.NotAvailable, match="table"):
        prj.job(c.id).particles()


@needs_device
def test_map_alias_for_the_one_map_input(tmp_path):
    """map= reaches the one map input of a type whatever it is named (Sharpen "refine", DensityModify "maps")."""
    prj = cel.open(str(tmp_path / "prj"), create=True)
    r = prj.job(_refinement(prj.store).id)
    s = prj.queue("Sharpen", map=r, local_res=False, label="alias")
    d = prj.queue("DensityModify", inputs={"map": r}, label="alias")
    assert s.inputs["refine"] == r and d.inputs["maps"] == r
    with pytest.raises(TypeError):                              # two inputs, neither "map": still refused
        prj.queue("Class2D", map=r)


@needs_device
def test_latest_mask_finds_a_refinements_mask(tmp_path):
    """latest("mask"): MaskCreate, or a job that wrote the mask it used (a refinement's mask.mrc) - not one that did
    not."""
    prj = cel.open(str(tmp_path / "prj"), create=True)
    rj = _refinement(prj.store)
    with pytest.raises(LookupError):                            # no mask file: not a mask job
        prj.latest("mask")
    prj.store.write_mrc(rj.out("mask.mrc"), np.ones((N,) * 3, np.float32), APIX)
    r = prj.latest("mask")
    assert r == prj.job(rj.id) and r.mask()[0].shape == (N,) * 3


@needs_device
def test_map_jobs_queued_and_inline(tmp_path):
    root = str(tmp_path / "prj")
    with pytest.raises(FileNotFoundError):
        cel.open(root)
    prj = cel.open(root, create=True)
    rj = _refinement(prj.store)
    r = prj.job(rj.id)
    assert prj.best_map() == r and prj.latest("map") == r and prj.latest("Refine3D") == r
    with pytest.raises(LookupError):
        prj.latest("MaskCreate")
    vol, apix = r.map()
    h1, h2, _ = r.half_maps()
    assert vol.shape == (N,) * 3 and apix == pytest.approx(APIX) and h1.shape == vol.shape
    curves, res = r.fsc()
    assert res == pytest.approx(r.summary["resolution_a"], abs=0.01) and "unmasked" in curves
    with pytest.raises(api.NotAvailable):
        r.picks()
    with pytest.raises(api.NotAvailable):
        r.mask()

    # queued: its own process (scheduler.start), started by the waiting script itself (no dashboard)
    lines = []
    m = prj.mask_create(map=r, log=lines.append)
    assert m.status == "finished" and m.type == "MaskCreate" and m.inputs["map"] == r
    mk, ap = m.mask()
    assert mk.shape == vol.shape and 0.01 < mk.mean() < 0.5
    assert "mask.mrc" in m.files() and any(p.endswith("mask.png") for p in m.figures())
    assert m.params["run_pid"] != os.getpid()                    # it ran in a process of its own
    assert os.path.exists(os.path.join(m.path, f"j{m.id:03d}_process.log"))

    # inline: in this process, with a JobResult as a setting (the mask) and "latest" as the input
    s = prj.sharpen(refine="latest", mask=m, local_res=False, inline=True, log=False)
    assert s.status == "finished" and s.inputs["refine"] == r and s.settings["mask"] == str(m.id)
    sm, _ = s.map()                                              # a Sharpen job's map: its sharpened map
    assert sm.shape == vol.shape and s.fsc().resolution_a == pytest.approx(s.summary["resolution_a"], abs=0.01)
    assert s.half_maps()[0].shape == vol.shape                  # its refinement's half maps
    assert s.mask()[0].shape == vol.shape and "sharpened.mrc" in s.files("*.mrc")

    # not waiting: a handle; then wait() for it
    h = prj.queue("Sharpen", refine=r, local_res=False, label="later")
    assert h.status == "queued" and h.name.endswith("_later")
    assert h.wait(log=False) is h and h.status == "finished"
    df = prj.jobs(type="Sharpen")
    assert list(df["id"]) == [s.id, h.id] and all(df["status"] == "finished") and df["key"].str.contains("Å").all()
    assert set(prj.jobs(status="finished")["type"]) == {"Refine3D", "MaskCreate", "Sharpen"}

    # a job that fails in its process: JobFailed, with the job's error
    with pytest.raises(api.JobFailed) as e:
        prj.sharpen(refine=r, mask="no_such_mask.mrc", local_res=False, log=False)
    assert e.value.job.status == "failed" and e.value.error
    with pytest.raises(TypeError):
        prj.sharpen(refine=r, no_such_setting=1)
    with pytest.raises(ValueError):                            # inputs checked by job type (jobs.new_job)
        prj.sharpen(refine=m, wait=False)


# ------------------------------------------------------------------------------------------- movie jobs
DIAM, MAPIX = 120.0, 2.0


def _micrograph(rng, n=30, size=1024):
    yy, xx = np.mgrid[:size, :size]
    pos = []
    while len(pos) < n:
        p = rng.uniform(DIAM / MAPIX, size - DIAM / MAPIX, 2)
        if all(np.hypot(*(p - q)) > 1.3 * DIAM / MAPIX for q in pos):
            pos.append(p)
    img = np.zeros((size, size), np.float32)
    s = DIAM / MAPIX / 4
    for x, y in pos:
        img -= np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return img + 1.5 * rng.standard_normal(img.shape).astype(np.float32)


@needs_device
def test_movie_chain_particles_and_export(tmp_path):
    """Import (finished when made) -> MotionCtf (its micrographs written here: synthetic) -> Pick -> Extract queued
    through the API and run as one chain by the waiting script; picks, particles (with the poses of an alignment job),
    micrographs and RELION export read back."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "raw"
    folder.mkdir()
    for i in range(2):
        (folder / f"mov_{i:03d}.tif").write_bytes(rng.bytes(4096))
    prj = cel.open(str(tmp_path / "prj"), create=True)
    imp = prj.import_movies(movies=str(folder), log=False)
    assert imp.status == "finished" and imp.summary["movies"] == 2
    st = prj.store
    mc = pl.motion_job(st, st.job(imp.id), pl.MotionSettings(apix=MAPIX, dose_total=40, figures="none"))
    fit = pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {})
    for mid in st.movies()["id"]:
        img = _micrograph(rng)
        path = mc.per_movie("Micrographs", st.movie(mid), ".mrc")
        st.write_mrc(path, img, MAPIX, "float16")
        st.add_micrograph(mc, mid, path, MAPIX, img.shape, fit)
    pl.finish(st, mc)
    mc = prj.job(mc.id)
    assert len(mc.micrographs()) == 2 and mc.micrographs()["defocus_u"].iloc[0] == 15000.0

    pk = prj.pick(micrographs=mc, diameter_a=DIAM, figures="none", region_filter=False, wait=False)
    ex = prj.extract(picks=pk, particle_a=DIAM, raw_box=90, box_px=48, log=False)
    assert pk.status == ex.status == "finished"
    picks = pk.picks()
    assert len(picks) > 20 and {"movie_id", "stem", "x_a", "y_a", "keep"} <= set(picks) and picks["keep"].all()
    assert len(pk.picks(kept=False)) >= len(picks)
    p = ex.particles()
    assert len(p) == ex.summary["particles"] and {"uid", "image", "stack_path", "defocus_u", "apix", "box"} <= set(p)
    assert os.path.exists(p["stack_path"].iloc[0]) and p["image"].iloc[0].startswith("000001@")
    assert len(ex.micrographs()) == 2

    # an alignment job (3D poses on these particles): its particles carry the poses and the images
    al = st.new_job("Refine3D", dict(particles=ex.id), [st.job(ex.id)], "poses")
    n = len(p)
    st.table(al, "particles").write(dict(uid=p["uid"].to_numpy(), rot=np.zeros(n, np.float32),
                                         tilt=np.full(n, 90, np.float32), psi=np.zeros(n, np.float32),
                                         shift_x_a=np.ones(n, np.float32), shift_y_a=np.zeros(n, np.float32),
                                         half=(np.arange(n) % 2).astype(np.int8)), p["movie_id"].to_numpy())
    st.set_status(al, "finished", {})
    q = prj.job(al.id).particles()
    assert len(q) == n and {"rot", "tilt", "psi", "shift_x_a", "half", "image", "defocus_u"} <= set(q)
    assert (q["tilt"] == 90).all() and q.attrs["poses"] == "3d"
    star = prj.job(al.id).export("relion")
    assert os.path.exists(star) and "rlnAngleTilt" in open(star, encoding="utf-8").read()
    assert prj.latest("particles") == ex and prj.latest("poses").id == al.id


@pytest.mark.parametrize("typ", ["Extract", "Class2D", "Refine3D"])
def test_temporary_release_is_not_terminal(tmp_path, monkeypatch, typ):
    from celeris import scheduler
    p = Store(str(tmp_path / "p"))
    j = p.new_job(typ, dict(live=True, live_yield=True), [])
    p.set_status(j, "cancelled")
    result = api.Project(p.root).job(j.id)
    assert not result.done
    assert scheduler.input_status(p)[j.id] == result.status == "suspended"
    with pytest.raises(TimeoutError):
        result.wait(timeout=-1, drive=False, log=False)
    p.set_params(j, live_yield=False)
    assert result.done
    with pytest.raises(api.JobFailed):
        result.wait(timeout=-1, drive=False, log=False)


@pytest.mark.parametrize("stage", ["stopped", "replaced", "running"])
def test_standalone_api_resolves_legacy_spa_release(tmp_path, stage):
    from celeris import livesession, scheduler

    p = Store(str(tmp_path / "p"))
    old = p.new_job("Class2D", dict(live=True, live_yield=True), [])
    p.set_status(old, "cancelled")
    d = livesession.load(p)
    d["stages"]["class2d"].update(job=None if stage == "replaced" else old.id,
                                  state="stopped" if stage == "stopped" else "running")
    livesession.save(p, d)
    child = p.new_job("Select", dict(source=old.id), [old])
    p.set_status(child, "queued")

    project = api.Project(p.root)  # no dashboard or Live tick
    result = project.job(old.id)
    active = stage == "running"
    expected = "suspended" if active else "cancelled"
    assert result.status == scheduler.input_status(p)[old.id] == expected
    assert project.jobs(status=expected)["id"].tolist() == [old.id]
    with pytest.raises(TimeoutError if active else api.JobFailed):
        result.wait(timeout=-1, log=False)
    scheduler.next_job(p)
    assert p.job(child.id).status == ("queued" if active else "failed")


def test_wait_through_release(tmp_path, monkeypatch):
    p = Store(str(tmp_path / "p"))
    j = p.new_job("Extract", dict(live=True, live_yield=3), [])
    p.set_status(j, "cancelled")
    result = api.Project(p.root).job(j.id)

    def finish(_):
        p.set_params(j, live_yield=False)
        p.set_status(j, "finished")

    monkeypatch.setattr(api.time, "sleep", finish)
    assert result.wait(timeout=5, drive=False, log=False) is result


def test_suspended_job_is_listed_as_unfinished(tmp_path):
    p = Store(str(tmp_path / "p"))
    j = p.new_job("Extract", dict(live=True, live_yield=3), [])
    p.set_status(j, "cancelled")
    project = api.Project(p.root)
    assert project.jobs(status="suspended")["id"].tolist() == [j.id]
    assert project.latest("Extract", finished=False).id == j.id
    p.set_params(j, live_yield=False)
    assert project.jobs(status="cancelled")["id"].tolist() == [j.id]
    with pytest.raises(LookupError):
        project.latest("Extract", finished=False)
