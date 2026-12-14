# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The anisotropy warning against noise (diagnostics.isotropic_null): isotropic half maps at a low crossing read
sphericity < 0.9 / cFAR < 0.5 from the cones' noise alone and must not be called preferred orientation; a missing cone
at the same noise must still be (CPU, a few seconds)."""
import numpy as np

from celeris.diagnostics import (ANISO_NOISE_RATIO, anisotropy_candidate, directional_fsc_3d, directional_summary,
                                   isotropic_null, write_directional_fsc)


def _halves(cone_deg=0.0, noise=2.0, seed=0, n=64, apix=4.0, b=1000.0):
    rng = np.random.default_rng(seed)
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    k = np.fft.fftfreq(n)
    kz, ky, kx = np.meshgrid(k, k, k, indexing="ij")
    kr = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    F = np.fft.fftn(rng.normal(size=(n,) * 3) * (r < 20)) * np.exp(-b * (kr / apix) ** 2 / 4)
    if cone_deg:
        F[(np.abs(kz) / np.maximum(kr, 1e-9) > np.cos(np.radians(cone_deg))) & (kr > apix / 40)] = 0
    s = np.real(np.fft.ifftn(F))
    s /= s[r < 20].std()
    mask = (0.5 - 0.5 * np.cos(np.pi * np.clip((26 - r) / 5, 0, 1))).astype(np.float32)
    h = [(s + noise * rng.normal(size=s.shape)).astype(np.float32) for _ in range(2)]
    return h[0], h[1], apix, mask


def test_isotropic_noise_does_not_warn(tmp_path):
    for seed in (0, 1):
        h1, h2, apix, m = _halves(seed=seed)
        d = directional_fsc_3d(h1, h2, apix, m, n_cones=150)
        # a plain cFAR < 0.5 rule calls this anisotropic; at noise 2 each cone's FSC near the crossing is noise of
        # ~+-0.1 (diagnostics.cone_noise), so there is no cFAR to call it by
        assert d["status"] == "not measured" and d["cfar"] is None and not anisotropy_candidate(d)
        nn = isotropic_null(d, m, draws=3)
        assert nn["ratio"] < ANISO_NOISE_RATIO, nn
        s = write_directional_fsc(str(tmp_path), h1, h2, apix, m, name=f"iso{seed}", n_cones=150, volume_size=0,
                                  log=lambda *a: None)
        assert "noise_null" in s and not any(w.startswith("anisotropic") for w in s["warnings"]), s
        assert any(w.startswith("directional FSC not measured") for w in s["warnings"]), s["warnings"]


def test_measured_at_lower_noise(tmp_path):
    """At noise 0.5 the cones are measured: isotropic maps keep cFAR >= 0.5 with no warning, a 30 deg missing cone
    reads cFAR < 0.5 and is warned with its numbers."""
    h1, h2, apix, m = _halves(noise=0.5)
    s = write_directional_fsc(str(tmp_path), h1, h2, apix, m, name="iso", n_cones=150, volume_size=0, log=lambda *a: None)
    assert s["status"] == "measured" and s["cfar"] >= 0.5 and not s["warnings"], s
    h1, h2, apix, m = _halves(cone_deg=30, noise=0.5)
    s = write_directional_fsc(str(tmp_path), h1, h2, apix, m, name="cone", n_cones=150, volume_size=0, log=lambda *a: None)
    assert s["status"] == "measured" and s["cfar"] < 0.5
    assert any(w.startswith("anisotropic resolution (sphericity") for w in s["warnings"]), s["warnings"]


def test_missing_cone_still_warns(tmp_path):
    """At noise 2 the cones are not measured one by one, but their band-mean FSC is still spread beyond noise: the
    missing cone is warned without a size, along its axis."""
    h1, h2, apix, m = _halves(cone_deg=30)
    s = write_directional_fsc(str(tmp_path), h1, h2, apix, m, name="cone", n_cones=150, volume_size=0,
                              log=lambda *a: None)
    assert s["status"] == "not measured" and s["cfar"] is None
    assert s["noise_null"]["ratio"] >= ANISO_NOISE_RATIO, s["noise_null"]
    w = [x for x in s["warnings"] if x.startswith("anisotropic") and "noise alone" in x]
    assert w, s["warnings"]
    z = abs(float(w[0].split("along (")[1].split(")")[0].split(", ")[2]))
    assert z > 0.8, w                                                # the weakest cone is about z


def test_without_halves_the_thresholds_decide():
    """DensityModify's cross-validated cones have no halves for a null: the plain thresholds on measured cones, as
    before; cones that are noise get no call."""
    h1, h2, apix, m = _halves(cone_deg=30, noise=0.5)
    d = directional_fsc_3d(h1, h2, apix, m, n_cones=150)
    assert any(w.startswith("anisotropic") for w in directional_summary(d)["warnings"])
    h1, h2, apix, m = _halves()
    d = directional_fsc_3d(h1, h2, apix, m, n_cones=150)
    assert not any(w.startswith("anisotropic") for w in directional_summary(d)["warnings"])


def test_wrong_map_clause_above_aniso_wrong():
    """Measured cones whose resolutions differ by more than ANISO_WRONG get the wrong-map clause, in the one
    preferred-orientation warning (a 30 deg missing cone reads ~3.6 here); isotropic halves (~1.2) do not."""
    from celeris.diagnostics import ANISO_WRONG
    h1, h2, apix, m = _halves(noise=0.5)
    d = directional_fsc_3d(h1, h2, apix, m, n_cones=150)
    assert d["status"] == "measured" and d["anisotropy"] < ANISO_WRONG
    assert not any("may be wrong" in w for w in directional_summary(d)["warnings"])
    h1, h2, apix, m = _halves(cone_deg=30, noise=0.5)
    d = directional_fsc_3d(h1, h2, apix, m, n_cones=150)
    w = directional_summary(d)["warnings"]
    assert d["anisotropy"] > ANISO_WRONG
    aniso = [x for x in w if x.startswith("anisotropic resolution")]
    assert len(aniso) == 1 and "the map may be wrong" in aniso[0] and aniso[0].startswith("anisotropic resolution ("), w


def _tilted_project(tilt_deg=42.0, n=20):
    """A stand-in project: one MotionCtf job whose n micrographs carry local-defocus planes tilted tilt_deg about
    one axis (well measured: 9 regions, slope / se ~ 50), and a Refine3D below it."""
    import json
    import math

    import pandas as pd
    rng = np.random.default_rng(3)
    meta = []
    for _ in range(n):
        t = math.tan(math.radians(tilt_deg + rng.normal(0, 1)))
        a = math.radians(-93 + rng.normal(0, 3))
        meta.append(json.dumps(dict(ctf_patch=dict(plane=[15000.0, t * math.cos(a), t * math.sin(a)],
                                                   plane_se=[10.0, t / 50, t / 50], offsets_a=[0.0] * 9))))

    class J:
        def __init__(self, id_, type_):
            self.id, self.type = id_, type_

    class P:
        jobs = {2: J(2, "MotionCtf"), 9: J(9, "Refine3D")}

        def job(self, j):
            return self.jobs[j.id if hasattr(j, "id") else int(j)]

        def ancestor(self, j, t):
            return self.jobs[2] if t == "MotionCtf" else None

        def micrographs(self, j):
            return pd.DataFrame(dict(meta=meta))
    return P()


def test_collection_tilt_from_the_micrographs_planes():
    """pipeline.collection_tilt reads the micrographs' stored planes behind a job, whatever the MotionCtf job's
    steep_planes setting: a 42 deg collection is tilted, a 4 deg one is not."""
    from celeris.pipeline import collection_tilt
    v = collection_tilt(_tilted_project(42.0), 9)
    assert v is not None and abs(v["tilt_deg"] - 42.0) < 2 and v["motionctf"] == 2, v
    assert collection_tilt(_tilted_project(4.0), 9) is None


def test_wrong_map_clause_is_a_note_on_a_tilted_collection():
    """On a tilted collection (grids tilted for a sample with preferred views) anisotropy above ANISO_WRONG cannot
    tell the views the tilt did not fill from a wrong start: no "map may be wrong" verdict, but a note (lower severity,
    diagnostics.NOTE) saying so and how to check the map; d["tilted"], or the job inside diagnostics.collection; an
    untilted collection keeps the verdict."""
    from celeris import diagnostics as dg
    h1, h2, apix, m = _halves(cone_deg=30, noise=0.5)
    d = directional_fsc_3d(h1, h2, apix, m, n_cones=150)
    assert d["anisotropy"] > dg.ANISO_WRONG
    s = directional_summary(dict(d, tilted=dict(tilt_deg=42.0)))
    assert not any("may be wrong" in w for w in s["warnings"]), s["warnings"]
    notes = [x for x in s["warnings"] if dg.is_note(x)]
    assert len(notes) == 1 and "collected tilted (42 deg" in notes[0] and "cannot tell" in notes[0], s["warnings"]
    assert "independent start" in notes[0] and "not a sign" not in notes[0]
    assert s["wrong_map_clause"] == "note: tilted collection" and s["tilted_collection"]["tilt_deg"] == 42.0
    with dg.collection(_tilted_project(42.0), 9):
        s = directional_summary(d)
    assert s["wrong_map_clause"] == "note: tilted collection", s["warnings"]
    assert not any("may be wrong" in w for w in s["warnings"])
    with dg.collection(_tilted_project(4.0), 9):
        s = directional_summary(d)
    assert s["wrong_map_clause"] == "applied" and any("may be wrong" in w for w in s["warnings"])
    assert not any(dg.is_note(w) for w in s["warnings"])
    s = directional_summary(d)                       # no job: as before
    assert s["wrong_map_clause"] == "applied" and "tilted_collection" not in s


def test_collection_prefers_the_particles_lineage():
    """A refinement whose reference map comes from another (untilted) collection: the particles' MotionCtf decides."""
    from celeris.pipeline import collection_tilt
    p = _tilted_project(42.0)
    flat = _tilted_project(4.0)

    class J:
        def __init__(self, id_, type_, params=None):
            self.id, self.type, self.params = id_, type_, params or {}
    p.jobs = {**p.jobs, 9: J(9, "Refine3D", dict(particles=5)), 5: J(5, "Extract"), 7: J(7, "MotionCtf")}
    tilted_meta = p.micrographs(None)
    p.micrographs = lambda j: tilted_meta if j.id == 2 else flat.micrographs(None)
    p.ancestor = lambda j, t: p.jobs[2] if j.id == 5 else p.jobs[7]     # the job's own nearest: the reference's chain
    v = collection_tilt(p, 9)
    assert v is not None and v["motionctf"] == 2, v


def test_collection_is_per_context():
    """Two jobs inline on two threads each see their own collection; a worker thread without the context sees the
    one open collection, and none when several are open."""
    import threading
    from celeris import diagnostics as dg
    got = {}
    gate = threading.Barrier(2)

    def run(name, tilt):
        with dg.collection(_tilted_project(tilt), 9):
            gate.wait()
            got[name] = dg.collection_tilted()
            gate.wait()
    ts = [threading.Thread(target=run, args=("a", 42.0)), threading.Thread(target=run, args=("b", 4.0))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert got["a"] is not None and got["b"] is None
    with dg.collection(_tilted_project(42.0), 9):
        out = []
        t = threading.Thread(target=lambda: out.append(dg.collection_tilted()))
        t.start()
        t.join()
    assert out[0] is not None and dg.collection_tilted() is None


def test_unsized_anisotropy_far_beyond_noise_is_a_wrong_map_clause(tmp_path):
    """Cones too sparse to size (status "not measured") whose band FSC is ANISO_UNSIZED_WRONG x as spread as noise get
    the wrong-map clause (a review reason); below it only the preferred-orientation warning; on a tilted collection a
    note instead."""
    from celeris import review
    from celeris.diagnostics import ANISO_UNSIZED_WRONG
    h1, h2, apix, m = _halves(cone_deg=30)
    d = directional_fsc_3d(h1, h2, apix, m, n_cones=150)
    assert d["status"] == "not measured"
    for ratio, wrong in ((ANISO_UNSIZED_WRONG - 0.5, False), (ANISO_UNSIZED_WRONG + 0.4, True)):
        dd = dict(d, noise_null=dict(ratio=ratio, band_a=(12.0, 6.0)), band_shells=(2, 6), tilted=None)
        s = directional_summary(dd)
        w = s["warnings"]
        assert s.get("wrong_map_clause") == ("applied" if wrong else None) and "tilted_collection" not in s
        assert any("its size not measured" in x for x in w), w
        clause = [x for x in w if x.startswith("the map may be wrong - its directions disagree")]
        assert bool(clause) == wrong, w
        rs = review.reasons("Refine3D", dict(warnings=w))
        assert ([r["code"] for r in rs] == ["anisotropy_unsized"]) == wrong, rs
        if wrong:
            assert f"{ratio:.1f} x as spread as noise" in rs[0]["text"]
    dd = dict(d, noise_null=dict(ratio=ANISO_UNSIZED_WRONG + 3, band_a=(12.0, 6.0)), band_shells=(2, 6),
              tilted=dict(tilt_deg=40.0))
    s = directional_summary(dd)
    w = s["warnings"]
    assert not any(x.startswith("the map may be wrong") for x in w) and any("collected tilted" in x for x in w), w
    assert s["wrong_map_clause"] == "note: tilted collection" and s["tilted_collection"]["tilt_deg"] == 40.0
    assert not review.reasons("Refine3D", dict(warnings=w))
    # no noise null (no halves to draw it from): the not-measured line only, no clause, no reason
    s = directional_summary(dict(d, tilted=None))
    assert "noise_null" not in d and "wrong_map_clause" not in s and not review.reasons("Refine3D", s)
