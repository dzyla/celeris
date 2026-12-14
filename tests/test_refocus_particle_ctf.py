# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Extract refocus (2 / 3) from the particles of a refinement takes their own CTF (pipeline.ctf_source, _own_ctf,
_refocus_ctf): a CtfRefine's per-particle defocus, astigmatism and phase shift multiply the re-cut window, and the
table gets the same values; particles without their own (picks, a plain extraction of the same micrographs, a
non-finite refined value) take the MotionCtf job's. Particles whose images get CtfRefine optics corrections are
refused, and the refusal of refocused particles names the order that works.

    CELERIS_DEVICE=cpu pytest -q tests/test_refocus_particle_ctf.py
"""
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import picking as pk
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import Project
from celeris.sources import open_source

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

APIX, DIAM, MIC_DF = 2.0, 120.0, 15000.0
RAW = pk.suggest_box(1.5 * DIAM, APIX)


def _micrograph(rng, n=20, size=1024):
    yy, xx = np.mgrid[:size, :size]
    pos = []
    while len(pos) < n:
        p = rng.uniform(1.5 * DIAM / APIX, size - 1.5 * DIAM / APIX, 2)
        if all(np.hypot(*(p - q)) > 1.4 * DIAM / APIX for q in pos):
            pos.append(p)
    img = np.zeros((size, size), np.float32)
    s = DIAM / APIX / 4
    for x, y in pos:
        img -= np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return img + 1.0 * rng.standard_normal(img.shape).astype(np.float32)


@pytest.fixture
def chain(tmp_path):
    """MotionCtf (defocus 15,000 A everywhere) -> Pick -> Extract (refocus 0) -> a CtfRefine holding other per-particle
    CTFs (defocus 21,000-27,000 A, astigmatism, phase shift, B-factor) -> a Refine3D of those particles with shifts."""
    rng = np.random.default_rng(5)
    movies = []
    for i in range(2):
        f = tmp_path / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rng.bytes(4096))
        movies.append(str(f))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    for mid in prj.movies()["id"]:
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, _micrograph(rng), APIX, "float32")
        prj.add_micrograph(mc, mid, path, APIX, (1024, 1024), pp.CTFFit(MIC_DF, MIC_DF, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    pj = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, junk_mask="off"))
    pl.run(prj, [pj, ex])
    e = prj.particles(ex)
    n = len(e)
    assert n > 10
    uid, mv = e["uid"].to_numpy(np.int64), e["movie_id"].to_numpy(np.int64)
    cr = prj.new_job("CtfRefine", dict(refine=0, particles=ex.id, **{k: ex.params[k] for k in (
        "picks", "micrographs", "box", "out_apix", "box_a_used", "particle_a", "dark")}), [ex], "cr")
    du = rng.uniform(21000, 27000, n).astype(np.float32)
    du[0] = np.nan                                   # not refined: its micrograph's defocus
    cols = dict(uid=uid, x_a=e["x_a"].to_numpy(np.float32), y_a=e["y_a"].to_numpy(np.float32),
                slice=e["slice"].to_numpy(np.uint32), defocus_u=du, defocus_v=du - 400,
                defocus_angle=np.full(n, 35.0, np.float32), phase_shift=np.full(n, 20.0, np.float32),
                ctf_bfactor=np.full(n, -15.0, np.float32))
    prj.table(cr, "particles").write(cols, mv)
    with prj._db() as c:                             # the same stacks as the refined job (as CtfRefine writes it)
        c.execute("INSERT OR REPLACE INTO chunks SELECT ?, movie_id, table_path, stack_path, n, box, apix, ? FROM "
                  "chunks WHERE job_id=?", (cr.id, 0.0, ex.id))
    prj.set_status(cr, "finished", {})
    r3 = prj.new_job("Refine3D", dict(particles=cr.id), [cr], "r3")
    z = np.zeros(n, np.float32)
    prj.table(r3, "particles").write(dict(uid=uid, rot=z, tilt=z, psi=z, shift_x_a=np.full(n, 6.0, np.float32),
                                          shift_y_a=np.full(n, -4.0, np.float32),
                                          half=(np.arange(n) % 2 + 1).astype(np.int8)), mv)
    prj.set_status(r3, "finished", {})
    own = dict(zip(uid.tolist(), zip(du.tolist(), (du - 400).tolist())))
    return prj, mc, pj, ex, cr, r3, own


def _reference(prj, mc, job, df_rows):
    """The job's particles cut again here from its micrographs: window x the CTF rows given, the box kept."""
    p = prj.particles(job)
    out = {}
    opt = pl.optics_of(prj, job)
    for m in np.unique(p["movie_id"]):
        q = p[p["movie_id"] == m]
        img, apix, _ = pl._load_mic(prj, mc, int(m))
        xy = q[["x_a", "y_a"]].to_numpy(np.float64)
        ims = pk.extract(img, apix, xy, job.params["box"], dark=job.params["dark"],
                         diameter_a=prj.job(job.params["picks"]).params["diameter_a"],
                         refocus=(int(job.params["refocus"]), df_rows(q), opt))
        out.update(zip(q["uid"].tolist(), ims))
    pl._mem.clear()
    return out


def _rows(q, du, dv, an, ph):
    r = np.zeros((len(q), 6), np.float32)
    r[:, 0], r[:, 1], r[:, 2], r[:, 3], r[:, 5] = du, dv, an, ph, 1.0
    return r


def test_refocus_from_refined_particles_uses_their_ctf(chain):
    prj, mc, pj, ex, cr, r3, own = chain
    rc = pl.extract_job(prj, r3, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, refocus=2, dtype="float32",
                                                    particle_format="mrcs", junk_mask="off", dedup_a=0.0))
    assert rc.params["recenter"] == r3.id and rc.params["ctf_from"] == cr.id
    pl.run(prj, [prj.job(rc.id)])
    rc = prj.job(rc.id)
    t = prj.particles(rc)
    assert len(t) == len(own)
    # the table: each particle's own CTF (the one not refined: its micrograph's), phase shift and B-factor carried
    for u, d_u, d_v in zip(t["uid"], t["defocus_u"], t["defocus_v"]):
        ref_u, ref_v = own[int(u)]
        if np.isfinite(ref_u):
            assert d_u == pytest.approx(ref_u, abs=0.01) and d_v == pytest.approx(ref_v, abs=0.01)
        else:
            assert d_u == pytest.approx(MIC_DF) and d_v == pytest.approx(MIC_DF)
    assert np.allclose(t["defocus_angle"], np.where(np.isfinite([own[int(u)][0] for u in t["uid"]]), 35.0, 0.0))
    assert np.allclose(t["phase_shift"], np.where(np.isfinite([own[int(u)][0] for u in t["uid"]]), 20.0, 0.0))
    assert np.allclose(t["ctf_bfactor"], np.where(np.isfinite([own[int(u)][0] for u in t["uid"]]), -15.0, 0.0))
    # the pixels: cut with the table's CTF (one CTF for both), not the micrograph's
    src = open_source(rc.path)
    assert src.refocused
    stored = dict(zip(src.parts["celUid"].tolist(), src.read_all()))
    assert np.allclose(src.ctf[:, 0], t.set_index("uid").loc[src.parts["celUid"], "defocus_u"], atol=0.01)
    table = _reference(prj, mc, rc, lambda q: _rows(q, q["defocus_u"], q["defocus_v"], q["defocus_angle"],
                                                    q["phase_shift"]))
    mic = _reference(prj, mc, rc, lambda q: _rows(q, MIC_DF, MIC_DF, 0.0, 0.0))
    refined = [u for u in stored if np.isfinite(own[u][0])]
    err_table = max(float(np.abs(stored[u] - table[u]).max()) for u in stored)
    err_mic = min(float(np.abs(stored[u] - mic[u]).max()) for u in refined)
    assert err_table < 1e-3 < 0.1 < err_mic
    u0 = next(u for u in stored if not np.isfinite(own[u][0]))          # the fallback particle: the micrograph's CTF
    assert float(np.abs(stored[u0] - mic[u0]).max()) < 1e-3


def test_without_own_ctf_the_micrographs(chain):
    """From picks, and re-centred on an alignment of a plain extraction of the same micrographs: the MotionCtf job's
    CTF and no ctf_from (as before)."""
    prj, mc, pj, ex, cr, r3, own = chain
    e = prj.particles(ex)
    c2 = prj.new_job("Class2D", dict(particles=ex.id), [ex], "c2")
    n = len(e)
    z = np.zeros(n, np.float32)
    prj.table(c2, "particles").write(dict(uid=e["uid"].to_numpy(np.int64), psi=z, shift_x_a=z, shift_y_a=z,
                                          cls=np.zeros(n, np.int16)), e["movie_id"].to_numpy(np.int64))
    prj.set_status(c2, "finished", {})
    for inp in (pj, c2):
        j = pl.extract_job(prj, inp, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, refocus=2, dtype="float32",
                                                        particle_format="mrcs", junk_mask="off", dedup_a=0.0))
        assert "ctf_from" not in j.params
        pl.run(prj, [prj.job(j.id)])
        j = prj.job(j.id)
        t = prj.particles(j)
        assert np.allclose(t["defocus_u"], MIC_DF)
        stored = dict(zip(open_source(j.path).parts["celUid"].tolist(), open_source(j.path).read_all()))
        mic = _reference(prj, mc, j, lambda q: _rows(q, MIC_DF, MIC_DF, 0.0, 0.0))
        assert max(float(np.abs(stored[u] - mic[u]).max()) for u in stored) < 1e-3


def test_optics_corrections_refused_and_refusal_text(chain):
    prj, mc, pj, ex, cr, r3, own = chain
    from celeris import jobs
    fit = dict(mag=[[1.002, 0.0], [0.0, 0.998]], odd=[[0.0] * 6], even=[0.0] * 8, s_max=0.25)
    prj.set_status(cr, "finished", dict(optics=dict(fit, corrected=True, images="on_the_fly", even_applied=False)))
    with pytest.raises(ValueError, match="optics corrections from .*cr.*refocus 0"):
        pl.extract_job(prj, r3, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, refocus=2))
    j = pl.extract_job(prj, r3, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW))          # refocus 0: as before
    assert "ctf_from" not in j.params
    # an Extract made before the CtfRefine applied its optics is refused when it runs
    prj.set_status(cr, "finished", {})
    rc = pl.extract_job(prj, r3, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, refocus=2, junk_mask="off"))
    prj.set_status(cr, "finished", dict(optics=dict(fit, corrected=True, images="stacks", even_applied=False)))
    pl._own_ctf_cache.clear()
    with pytest.raises(ValueError, match="optics corrections"):
        pl._own_ctf(prj, prj.job(rc.id))
    # a job that refuses refocused particles says why and in which order it works
    prj.set_status(cr, "finished", {})
    pl._own_ctf_cache.clear()
    pl.run(prj, [prj.job(rc.id)])
    with pytest.raises(ValueError, match="already multiplied by the CTF.*refocus 0.*refined CTF"):
        jobs.refuse_refocused(prj, "CtfRefine", [rc.id])


def test_ctf_rows_match_table_columns(chain, monkeypatch):
    """The rows picking.extract gets are, particle by particle, the columns the table gets (_refocus_ctf)."""
    prj, mc, pj, ex, cr, r3, own = chain
    rc = pl.extract_job(prj, r3, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, refocus=3, junk_mask="off",
                                                    dedup_a=0.0))
    got = []
    real = pk.extract

    def spy(*a, **k):
        got.append((np.asarray(a[2]).copy(), np.asarray(k["refocus"][1]).copy()))
        return real(*a, **k)
    monkeypatch.setattr(pk, "extract", spy)
    pl.run(prj, [prj.job(rc.id)])
    t = prj.particles(prj.job(rc.id))
    rows = np.concatenate([r for _, r in got])
    xy = np.concatenate([x for x, _ in got])
    key = {(round(float(x), 2), round(float(y), 2)): i for i, (x, y) in enumerate(xy)}
    i = np.array([key[(round(float(x), 2), round(float(y), 2))] for x, y in zip(t["x_a"], t["y_a"])])
    assert np.array_equal(rows[i, 0], t["defocus_u"].to_numpy(np.float32))
    assert np.array_equal(rows[i, 1], t["defocus_v"].to_numpy(np.float32))
    assert np.array_equal(rows[i, 2], t["defocus_angle"].to_numpy(np.float32))
    assert np.array_equal(rows[i, 3], t["phase_shift"].to_numpy(np.float32))


def test_change_settings_keeps_the_ctf_source(chain):
    """Change settings on an Extract: ctf_from follows the new settings (refocus on / off), refused optics too."""
    prj, mc, pj, ex, cr, r3, own = chain
    from celeris.scheduler import change_settings
    rc = pl.extract_job(prj, r3, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, junk_mask="off"))
    assert "ctf_from" not in rc.params
    prj.set_status(rc, "queued")                     # (a queued job's settings change)
    rc = change_settings(prj, rc.id, {"refocus": "2"})
    assert rc.params["ctf_from"] == cr.id and rc.params["settings_version"] == pl.ExtractSettings.VERSION
    rc = change_settings(prj, rc.id, {"refocus": "0"})
    assert not rc.params["ctf_from"]
    fit = dict(mag=[[1.0, 0.0], [0.0, 1.0]], odd=[[0.0] * 6], even=[0.0] * 8, s_max=0.25)
    prj.set_status(cr, "finished", dict(optics=dict(fit, corrected=True, images="on_the_fly", even_applied=False)))
    with pytest.raises(ValueError, match="optics corrections"):
        change_settings(prj, rc.id, {"refocus": "3"})
    assert not prj.job(rc.id).params["ctf_from"] and not prj.job(rc.id).params.get("refocus")


def test_refocused_particles_are_not_exported_as_plain_images(chain):
    """Refocused images are multiplied by their CTF; RELION / cryoSPARC files would name them as plain images
    (rlnCtfDataAreCtfPremultiplied 0) and the receiving program would apply the CTF again. Extract's own export
    setting is refused with refocus, and export() refuses such particles (and the jobs aligning them), as the
    ExportParticles job does."""
    prj, mc, pj, ex, cr, r3, own = chain
    from celeris.export import export
    with pytest.raises(ValueError, match="refocus"):
        pl.extract_job(prj, r3, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, refocus=2, junk_mask="off",
                                                   export=("relion",)))
    rc = pl.extract_job(prj, r3, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, refocus=2, junk_mask="off"))
    pl.run(prj, [prj.job(rc.id)])
    assert prj.job(rc.id).status == "finished"
    for fmt in ("relion", "cryosparc"):
        with pytest.raises(ValueError, match="already multiplied by the CTF"):
            export(prj, prj.job(rc.id), fmt)
    export(prj, prj.job(ex.id), "relion")            # a plain extraction exports as before
