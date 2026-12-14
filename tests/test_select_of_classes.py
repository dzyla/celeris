# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A Select of one class of a 3D classification (HeteroRefine, Class3D) is a particle input like a Select of 2D
classes: it resolves to the extraction behind the classification - followed along the particles' own chain (Select
-> its source -> that job's particles ...), not the nearest particle job anywhere in the lineage, which may be another
extraction's CtfRefine reached through a reference map's inputs - and a Refine3D on it starts from the poses of the
classification it was made from.

    pytest -q tests/test_select_of_classes.py
"""
import numpy as np
import pytest

from celeris import jobinputs, jobs
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import PARTICLE_JOBS, Project

BOX, APIX, MICS, PER = 16, 2.0, 2, 12


def _movies(prj, tmp, n):
    files = []
    for i in range(n):
        f = tmp / "mov" / f"m_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"m" * 512 + bytes([i]) * 64)
        files.append(str(f))
    imp = prj.import_movies(files)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies().set_index("path").loc[files]["id"]]
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (2048, 2048),
                           pp.CTFFit(15000.0 + 100 * i, 14000.0 + 100 * i, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    return mc, mids


def _extract(prj, mc, mids, label, xs, rng):
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=20.0,
                                     dark=False, picks=0), [mc], label)
    uids = []
    for k, mid in enumerate(mids):
        xy = np.stack([np.asarray(xs, np.float64), np.full(len(xs), 400.0 + 10 * k)], 1)
        uids.append(prj.add_particles(ex, mid, xy, rng.normal(size=(len(xs), BOX, BOX)).astype(np.float32), APIX,
                                      columns=dict(score=np.arange(len(xs)) + 10.0 * k)))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=sum(map(len, uids)), box=BOX))
    return ex, np.concatenate(uids)


def _table(prj, j, cols, movie, **summary):
    prj.table(j, "particles").write(cols, movie)
    prj.consolidate(j)
    prj.set_status(j, "finished", dict(particles=len(cols["uid"]), **summary))
    return prj.job(j.id)


def _poses(uid, rng, **extra):
    n = len(uid)
    return dict(uid=uid, rot=rng.uniform(-180, 180, n), tilt=rng.uniform(5, 175, n), psi=rng.uniform(-180, 180, n),
                shift_x_a=rng.uniform(-2, 2, n), shift_y_a=rng.uniform(-2, 2, n), half=np.arange(n) % 2,
                fit=np.ones(n, np.float32), used=np.ones(n, bool), **extra)


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    """ex -> Class2D -> Select -> Class2D -> Select `sel` -> Refine3D `r3` (its reference: a LocalRefine of ANOTHER
    extraction's CtfRefine) -> HeteroRefine / Class3D on sel at r3's poses. Breadth-first through every input, the
    CtfRefine is nearer the classifications than ex (the real case: 2D rounds deep, a reference map from an older
    chain)."""
    tmp = tmp_path_factory.mktemp("selcls")
    prj = Project(str(tmp / "prj"))
    rng = np.random.default_rng(0)
    mc, mids = _movies(prj, tmp, MICS)
    ex, uid = _extract(prj, mc, mids, "a", 200.0 + 60 * np.arange(PER), rng)
    movie = np.repeat(mids, PER)
    exb, uidb = _extract(prj, mc, mids, "b", 1500.0 + 60 * np.arange(PER), rng)      # another extraction
    ct = _table(prj, prj.new_job("CtfRefine", dict(particles=exb.id, micrographs=mc.id), [exb], "other"), dict(uid=uidb), movie)
    lr = _table(prj, prj.new_job("LocalRefine", dict(particles=ct.id), [ct], "other"), _poses(uidb, rng), movie)
    c2a = _table(prj, prj.new_job("Class2D", dict(particles=ex.id, n_classes=2), [ex], "a"),
                 dict(uid=uid, cls=(np.arange(len(uid)) % 2).astype(np.int16)), movie, classes=2)
    sela = jobs.select_classes(prj, c2a, [1, 2])
    c2 = _table(prj, prj.new_job("Class2D", dict(particles=sela.id, n_classes=2), [sela], "b"),
                dict(uid=uid, cls=(np.arange(len(uid)) % 2).astype(np.int16)), movie, classes=2)
    sel = jobs.select_classes(prj, c2, [1, 2])
    r3 = _table(prj, prj.new_job("Refine3D", dict(particles=sel.id, sym="C1", reference_map=lr.id), [sel, lr], "r"),
                _poses(uid, rng), movie)
    cls = (np.arange(len(uid)) % 3).astype(np.int16)
    het = _table(prj, prj.new_job("HeteroRefine", dict(particles=sel.id, poses=r3.id, references=[str(r3.id)] * 3),
                                  [sel, r3], "het"), _poses(uid, rng, cls=cls), movie, classes=3)
    c3 = _table(prj, prj.new_job("Class3D", dict(particles=sel.id, poses=r3.id, n_classes=3), [sel, r3], "c3"),
                _poses(uid, rng, cls=cls), movie, classes=3)
    return dict(prj=prj, ex=ex, uid=uid, cls=cls, ct=ct, sel=sel, r3=r3, het=het, c3=c3)


@pytest.mark.parametrize("which", ["het", "c3"])
def test_select_of_a_3d_class_resolves_to_its_extraction(P, which):
    prj, ex = P["prj"], P["ex"]
    s = jobs.select_classes(prj, P[which], [2])
    n = int((P["cls"] == 1).sum())
    assert prj.ancestor(s, PARTICLE_JOBS).id == ex.id                # not the other extraction's CtfRefine
    assert jobs.particle_source(prj, s).N == n
    t = prj.table(s, "particles").read(["uid"])                      # its rows carry their micrographs
    m = prj.table(ex, "particles").read(["uid"])
    o = np.argsort(m["uid"])
    np.testing.assert_array_equal(t["movie"], m["movie"][o][np.searchsorted(m["uid"][o], t["uid"])])


@pytest.mark.parametrize("which", ["het", "c3"])
def test_refine3d_on_a_select_of_a_3d_class(P, which):
    prj = P["prj"]
    s = jobs.select_classes(prj, P[which], [3])
    pre = jobinputs.prefill(prj, "Refine3D", {"particles": s.id}, from_ref=s.id)
    assert int(pre["inputs"]["particles"]) == s.id
    assert int(pre["inputs"].get("poses") or P[which].id) == P[which].id
    j = jobs.new_job(prj, "Refine3D", {"particles": s.id}, {"reference_map": str(P["r3"].id)})
    assert j.params["particles"] == s.id and j.params["poses"] == P[which].id, j.params
    assert not j.params.get("classes")
    src, poses, *_ = jobs._posed_particles(prj, j, prj.job(s.id), P[which], (), lambda *a: None)
    n = int((P["cls"] == 2).sum())
    assert src.N == n and len(poses["uid"]) == n
    want = prj.table(P[which], "particles").read()
    o = np.argsort(want["uid"])
    k = o[np.searchsorted(want["uid"][o], poses["uid"])]
    np.testing.assert_allclose(poses["rot"], want["rot"][k])        # the classification's poses, particle for particle
    assert np.all(want["cls"][k] == 2)


def test_the_dashboards_cached_lookups_agree(P):
    """jobinputs.Cached (the dashboard's one catalog read: job pages, input cards, next steps, prefill) finds the same
    extraction as Project: its own breadth-first ancestor found the other extraction's CtfRefine, and the input card
    had no box / pixel size."""
    prj, ex = P["prj"], P["ex"]
    s = jobs.select_classes(prj, P["het"], [1])
    c = jobinputs.Cached(prj)
    assert c.ancestor(s, PARTICLE_JOBS).id == ex.id and c.ancestor(s, "Extract").id == ex.id
    assert jobinputs._geometry(c, c.job(s.id), {}, jobinputs._reg()) == (BOX, APIX)


def test_ctfrefine_on_a_select_resolves_to_its_extraction(P):
    """A CtfRefine / Polish made on a Select stores particles = the extraction, which is no direct input of it (its
    inputs are the refinement and the Select): the chain goes on through its lineage, not breadth-first into the
    reference map's other extraction. A type the particles' chain does not hold is looked for in the history of the
    extraction it ends at, not in other inputs' lineages."""
    prj, ex, sel, r3 = P["prj"], P["ex"], P["sel"], P["r3"]
    ctf = prj.new_job("CtfRefine", dict(refine=r3.id, particles=ex.id, select=sel.id, micrographs=ex.params["micrographs"],
                                        box=BOX, out_apix=APIX), [r3, sel], "ctf")
    prj.set_status(ctf, "finished", {})
    r = prj.new_job("Refine3D", dict(particles=ctf.id, sym="C1"), [ctf], "onctf")
    for c in (prj, jobinputs.Cached(prj)):
        assert c.ancestor(ctf, "Extract").id == ex.id and c.ancestor(r, "Extract").id == ex.id
        assert c.ancestor(r, PARTICLE_JOBS).id == ctf.id
        s = jobs.select_classes(prj, P["het"], [1]) if c is prj else s
        assert c.ancestor(s, "CtfRefine") is None                    # (only the other extraction's has one)


PICKERS = ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "TemplateMatch", "FilamentPick", "FilamentNet", "ImportPicks")


@pytest.fixture
def two_chains(tmp_path):
    """Two movie chains (Import -> MotionCtf -> Pick -> Extract), their Pick diameters 100 / 300 A; chain A's 2D rounds
    -> Refine3D whose reference map is a LocalRefine of chain B's CtfRefine -> HeteroRefine -> a Select of one class.
    Only catalog rows: the lookups read parameters and inputs."""
    prj = Project(str(tmp_path / "prj"))
    ch = {}
    for k, d in (("a", 100.0), ("b", 300.0)):
        imp = prj.new_job("Import", dict(pattern=f"/x/{k}/*.tif"), [], k)
        mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], k)
        pk = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=d), [mc], k)
        ex = prj.new_job("Extract", dict(picks=pk.id, micrographs=mc.id, box=BOX, out_apix=APIX, particle_a=d),
                         [pk], k)
        ch[k] = dict(imp=imp, mc=mc, pk=pk, ex=ex)
    exb = ch["b"]["ex"]
    ct = prj.new_job("CtfRefine", dict(particles=exb.id, micrographs=ch["b"]["mc"].id), [exb], "other")
    lr = prj.new_job("LocalRefine", dict(particles=ct.id), [ct], "other")
    j = ch["a"]["ex"]
    for r in range(2):
        c2 = prj.new_job("Class2D", dict(particles=j.id, n_classes=2), [j], f"r{r}")
        j = prj.new_job("Select", dict(source=c2.id, selected_classes=[1]), [c2], f"r{r}")
    r3 = prj.new_job("Refine3D", dict(particles=j.id, sym="C1", reference_map=lr.id), [j, lr], "r")
    het = prj.new_job("HeteroRefine", dict(particles=j.id, poses=r3.id, references=[str(r3.id)] * 2), [j, r3], "het")
    sel = prj.new_job("Select", dict(source=het.id, selected_classes=[1]), [het], "one")
    on = prj.new_job("Refine3D", dict(particles=sel.id, poses=het.id, sym="C1"), [sel, het], "on")
    return dict(prj=prj, sel=sel, on=on, **{f"{n}_{k}": v for k, c in ch.items() for n, v in c.items()})


def test_movie_chain_lookups_follow_the_particles(two_chains):
    """The picks, micrographs and movies of a Select of a 3D class (and of a refinement on it) are its own chain's:
    breadth-first, the reference map's lineage reached the other chain's Pick (duplicate distance, the helical width,
    the background ring), MotionCtf and Import first."""
    T = two_chains
    prj = T["prj"]
    for c in (prj, jobinputs.Cached(prj)):
        for ref in (T["sel"], T["on"]):
            assert c.ancestor(ref, PICKERS).id == T["pk_a"].id
            assert c.ancestor(ref, "MotionCtf").id == T["mc_a"].id
            assert c.ancestor(ref, "Import").id == T["imp_a"].id
    assert jobs.duplicate_distance(prj, T["sel"]) == jobs.pick_duplicate_distance("Pick", T["pk_a"].params)
    assert pl.mic_job_of(prj, T["on"]).id == T["mc_a"].id


@pytest.mark.parametrize("fit", ["CtfRefine", "Polish"])
def test_classes_behind_a_ctfrefine_on_a_select(tmp_path, fit):
    """A CtfRefine / Polish on a Select names the extraction (particles) and the Select (select): the classes behind it
    are the Select's 2D classification, not the 2D classes the extraction's template Pick took its templates from (the
    picker's history: only movie-chain types are looked for there)."""
    prj = Project(str(tmp_path / "prj"))
    imp = prj.new_job("Import", dict(pattern="/x/*.tif"), [], "i")
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "m")
    pk1 = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=100.0), [mc], "blob")
    ex1 = prj.new_job("Extract", dict(picks=pk1.id, micrographs=mc.id, box=BOX, out_apix=APIX), [pk1], "e1")
    r1 = prj.new_job("Class2D", dict(particles=ex1.id, n_classes=2), [ex1], "r1")
    pk2 = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=100.0, templates=r1.id), [mc, r1], "tmpl")
    ex2 = prj.new_job("Extract", dict(picks=pk2.id, micrographs=mc.id, box=BOX, out_apix=APIX), [pk2], "e2")
    r2 = prj.new_job("Class2D", dict(particles=ex2.id, n_classes=2), [ex2], "r2")
    sel2 = prj.new_job("Select", dict(source=r2.id, selected_classes=[1], particles=40), [r2], "s2")
    r3 = prj.new_job("Refine3D", dict(particles=sel2.id, sym="C1"), [sel2], "r3")
    ct = prj.new_job(fit, dict(refine=r3.id, particles=ex2.id, select=sel2.id, picks=pk2.id, micrographs=mc.id),
                     [r3, sel2], "fit")
    r4 = prj.new_job("Refine3D", dict(particles=ct.id, sym="C1"), [ct], "r4")
    for c in (prj, jobinputs.Cached(prj)):
        for ref in (ct, r4):
            assert c.ancestor(ref, "Class2D").id == r2.id
            assert c.ancestor(ref, "Select").id == sel2.id
            assert c.ancestor(ref, PARTICLE_JOBS).id == ct.id                 # (a job is its own ancestor)
            assert c.ancestor(ref, "Extract").id == ex2.id and c.ancestor(ref, "Pick").id == pk2.id


def test_particle_lookups_end_at_the_chains_extraction(tmp_path):
    """Particle jobs are looked for on the particles' chain only: a SubParticles / CtfRefine in the history of a
    DeepPick's positives (behind the extraction's picks) is not behind these particles (duplicate_distance read 0);
    a CtfRefine reports the images it names (particles), whatever its Select's own chain holds (a CtfRefine made when
    the old search stored another extraction)."""
    prj = Project(str(tmp_path / "prj"))
    imp = prj.new_job("Import", dict(pattern="/x/*.tif"), [], "i")
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "m")
    pk = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=100.0), [mc], "p")
    ex1 = prj.new_job("Extract", dict(picks=pk.id, micrographs=mc.id, box=BOX, out_apix=APIX), [pk], "e1")
    sub = prj.new_job("SubParticles", dict(particles=ex1.id), [ex1], "sub")
    ctp = prj.new_job("CtfRefine", dict(particles=sub.id, micrographs=mc.id), [sub], "pos")
    dp = prj.new_job("DeepPick", dict(micrographs=mc.id, positives=ctp.id, diameter_a=100.0), [mc, ctp], "dp")
    ex2 = prj.new_job("Extract", dict(picks=dp.id, micrographs=mc.id, box=BOX, out_apix=APIX), [dp], "e2")
    r = prj.new_job("Refine3D", dict(particles=ex2.id, sym="C1"), [ex2], "r")
    for c in (prj, jobinputs.Cached(prj)):
        assert c.ancestor(r, "SubParticles") is None and c.ancestor(r, "CtfRefine") is None
        assert c.ancestor(r, "DeepPick").id == dp.id                 # (the movie chain: from the extraction's picks)
    assert jobs.duplicate_distance(prj, r) > 0
    c2 = prj.new_job("Class2D", dict(particles=ex2.id, n_classes=2), [ex2], "c")
    sel = prj.new_job("Select", dict(source=c2.id, selected_classes=[1]), [c2], "s")
    rf = prj.new_job("Refine3D", dict(particles=sel.id, sym="C1"), [sel], "rf")
    old = prj.new_job("CtfRefine", dict(refine=rf.id, particles=ex1.id, select=sel.id), [rf, sel], "old")
    for c in (prj, jobinputs.Cached(prj)):
        assert c.ancestor(old, "Extract").id == ex1.id               # (the images it used)
        assert c.ancestor(old, "Class2D").id == c2.id                # (its Select's classes)
