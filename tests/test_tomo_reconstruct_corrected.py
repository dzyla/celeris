# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoReconstruct from a corrected tilt series (TomoCtfRefine / TomoPolish): the tilts input takes every job holding a
tilt series; the tomogram uses the corrected per-tilt shifts, image warp, defocus and the tilts the series leaves out,
and a TomoAlign input reconstructs exactly as before. Synthetic, CPU, a few seconds.

    pytest -q tests/test_tomo_reconstruct_corrected.py
"""
import os

import mrcfile
import numpy as np
import pytest

from celeris import jobinputs as ji
from celeris import tomo_reconstruct as tr
from celeris import tomojobs
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet, tilt_matrices, tilt_uids
from celeris.tomo_warp import evaluate, write_warp

from test_tomo_reconstruct import cc, lowpass
from tomo_sim import phantom, tilt_series, warp_image

APIX = 10.0
TILTS = np.arange(-60, 61, 3.0)
PSI = 80.0
SHAPE = (160, 160)


def _write_tilts(folder, ims, apix=APIX):
    os.makedirs(folder, exist_ok=True)
    out = []
    for i, im in enumerate(ims):
        p = os.path.join(folder, f"tilt_{i:03d}.mrc")
        with mrcfile.new(p, overwrite=True) as m:
            m.set_data(np.asarray(im, np.float32))
            m.voxel_size = apix
        out.append(p)
    return out


def _cols(name, k, files, shifts, defocus=None, enabled=None, tilts=None, shape=None, hand=-1.0, record=None,
          apix=APIX):
    """One aligned series' record and tilt columns (series index k), as TiltSeriesSet keeps them."""
    tl = TILTS if tilts is None else tilts
    n = len(tl)
    ser = dict(name=name, aligned=True, files=dict(micrograph=list(files)), mic_apix=apix, apix=apix,
               shape=list(shape or SHAPE), kv=300.0, cs_mm=2.7, amp_contrast=0.1, hand=hand, ctf=defocus is not None,
               **(record or {}))
    cols = dict(ts=np.full(n, k, np.int32), tilt_uid=tilt_uids(name, np.arange(n), tl),
                tilt_deg=tl.astype(np.float32), enabled=np.ones(n, bool) if enabled is None else enabled,
                x_tilt=np.zeros(n, np.float32), y_tilt=tl.astype(np.float32), z_rot=np.full(n, PSI, np.float32),
                x_shift_a=shifts[:, 0].astype(np.float32), y_shift_a=shifts[:, 1].astype(np.float32),
                order=np.argsort(np.argsort(np.abs(tl), kind="stable")).astype(np.int16),
                z_value=np.arange(n, dtype=np.int16), axis_deg=np.full(n, PSI, np.float32),
                dose=np.full(n, 3.0, np.float32), frames=np.ones(n, np.int16),
                defocus_nominal_um=np.full(n, 3.0, np.float32), has_movie=np.zeros(n, bool))
    cols["pre_exposure"] = (3.0 * cols["order"]).astype(np.float32)
    if defocus is not None:
        cols.update(defocus_u=defocus[:, 0].astype(np.float32), defocus_v=defocus[:, 1].astype(np.float32),
                    defocus_angle=defocus[:, 2].astype(np.float32), ctf_fit_res_a=np.full(n, 8.0, np.float32))
    return ser, cols


def _series_job(P, typ, files, shifts, inputs=(), params=None, defocus=None, enabled=None, warps=None, label="",
                hand=-1.0, extra=None):
    """A finished job of type typ holding one aligned tilt series (the RELION geometry of tomo_sim.tilt_series);
    extra: more tilt columns (a correction's records: polish_dx_a, ctf_refine_delta_a ...)."""
    ser, cols = _cols("TS_sim", 0, files, shifts, defocus, enabled, hand=hand)
    cols.update({k: np.asarray(v, np.float32) for k, v in (extra or {}).items()})
    ts = TiltSeriesSet([ser], cols)
    if warps is not None:
        write_warp(ts, {r: f for r, f in enumerate(warps)})
    j = P.new_job(typ, dict(params or {}), list(inputs), label or typ.lower())
    ts.save(j)
    P.set_status(j, "finished", {})
    return P.job(j.id)


def _reconstruct(P, tilts_job, **settings):
    s = dict(apix=APIX, thickness_a=400.0, halves=False, dtype="float32") | settings
    j = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=tilts_job.id), s)
    summ = tomojobs.tomo_registry()["TomoReconstruct"].run(P, j, log=lambda m: None)
    info = TiltSeriesSet.load(P, j).series[0]["tomogram"]
    with mrcfile.open(P.abs(info["path"]), permissive=True) as m:
        return P.job(j.id), summ, np.asarray(m.data, np.float32)


@pytest.fixture(scope="module")
def sim():
    """A phantom seen in 41 tilts with known shifts and a known image warp per tilt."""
    vol, _ = phantom((40, 128, 128), n_beads=12, n_blobs=80, seed=2)
    rng = np.random.default_rng(5)
    sh = rng.normal(0, 30.0, (len(TILTS), 2))
    ims, A = tilt_series(vol, APIX, TILTS, PSI, sh, SHAPE)
    warps, out = [], []
    for t in range(len(TILTS)):
        V = rng.normal(0, 40.0, (4, 2))                     # 2 x 2 control values (Å) about the tilt's shift
        V -= V.mean(0)
        f = (2, V)
        warps.append(f)
        field = lambda x, y, f=f: tuple(np.moveaxis(evaluate(f, np.c_[x.ravel(), y.ravel()], SHAPE).reshape(*x.shape, 2),
                                                    -1, 0))
        out.append(warp_image(ims[t], APIX, field))
    ref = np.zeros((40,) + SHAPE, np.float32)
    ref[:, 16:144, 16:144] = vol                            # the phantom in the tomogram's frame (centres agree)
    return dict(vol=vol, ref=ref, sh=sh, ims=out, warps=warps, err=rng.normal(0, 30.0, sh.shape))


def test_polished_series_reconstructs_the_phantom_better(tmp_path, sim):
    """The base series (TomoAlign) has shifts 30 Å rms off and no warp; the TomoPolish series holds the true shifts and
    warp: its tomogram is much closer to the phantom, and the job lists the corrections the series records."""
    P = Project(str(tmp_path / "prj"))
    files = _write_tilts(str(tmp_path / "tilts"), sim["ims"])
    base = _series_job(P, "TomoAlign", files, sim["sh"] + sim["err"])
    fix = dict(polish_dx_a=-sim["err"][:, 0], polish_dy_a=-sim["err"][:, 1])     # (TomoPolish's record of its change)
    pol = _series_job(P, "TomoPolish", files, sim["sh"], inputs=[base], params=dict(tilts=base.id), warps=sim["warps"],
                      extra=fix)
    c = (slice(8, 32), slice(30, 130), slice(30, 130))
    ref = lowpass(sim["ref"], 25)[c]
    _, s0, rec0 = _reconstruct(P, base)
    jp, s1, rec1 = _reconstruct(P, pol)
    shift_only = _series_job(P, "TomoPolish", files, sim["sh"], inputs=[base], params=dict(tilts=base.id),
                             label="noshift", extra=fix)
    _, s2, rec2 = _reconstruct(P, shift_only)
    c0, c1, c2 = (cc(lowpass(-r, 25)[c], ref) for r in (rec0, rec1, rec2))
    assert c1 > 0.75 and c1 > c0 + 0.15 and c1 > c2 + 0.03, (c0, c1, c2)    # shifts and warp both count
    assert "tilt_corrections" not in s0
    corr = s1["tilt_corrections"]
    assert corr["type"] == "TomoPolish" and corr["not_applied"] == []          # (no refined defocus: nothing about it)
    assert corr["applied"][0] == "per-tilt shift corrections on 41 tilts" and "image warp on 41 tilts" in corr["applied"][1]
    assert len(s2["tilt_corrections"]["applied"]) == 1                         # shifts only: no warp claimed
    out = TiltSeriesSet.load(P, jp)                         # the tomogram's series carries the polished geometry on
    assert np.allclose(out.column("x_shift_a"), sim["sh"][:, 0], atol=1e-3) and int(out.column("warp_n")[0]) == 2


def test_refined_defocus_hand_and_left_out_tilts_reach_the_ctf_step(tmp_path, sim, monkeypatch):
    """A TomoCtfRefine series' defocus and astigmatism are what the CTF flip gets, with its hand (+1, the extraction's
    override it carries): each tilted image's defocus changes across it with that hand's sign (defocus_slope), the
    other hand's slope the opposite; a tilt it leaves out is not back-projected. Its base series: its own defocus,
    hand -1."""
    P = Project(str(tmp_path / "prj"))
    files = _write_tilts(str(tmp_path / "tilts"), sim["ims"])
    n = len(TILTS)
    df0 = np.c_[np.full(n, 30000.0), np.full(n, 29500.0), np.full(n, 40.0)]
    dz = np.linspace(-800, 800, n)
    df1 = df0 + np.c_[dz, dz + np.linspace(100, -100, n), np.linspace(-5, 5, n)]
    en = np.ones(n, bool)
    en[7] = False
    base = _series_job(P, "TomoAlign", files, sim["sh"], defocus=df0)
    cr = _series_job(P, "TomoCtfRefine", files, sim["sh"], inputs=[base], defocus=df1, enabled=en, hand=1.0,
                     extra=dict(ctf_refine_delta_a=dz, ctf_refine_astig_a=np.linspace(100, -100, n)))
    seen, slopes = [], []
    real, real_filter = tr.reconstruct, tr.filter_tilt

    def spy(images, apix_img, A, shifts_a, *a, **k):
        seen.append(dict(A=np.asarray(A), ctfs=np.asarray(a[4]), n=len(images), hand=k["hand"]))
        slopes.append([])
        return real(images, apix_img, A, shifts_a, *a, **k)

    def spy_filter(img, apix, apix_out, z_rot_deg, f, ctf=None, optics=None, slope=None, *a, **k):
        slopes[-1].append(np.array(slope))                  # the per-position defocus change the CTF filter used
        return real_filter(img, apix, apix_out, z_rot_deg, f, ctf, optics, slope, *a, **k)
    monkeypatch.setattr(tr, "reconstruct", spy)
    monkeypatch.setattr(tr, "filter_tilt", spy_filter)
    _, s0, _ = _reconstruct(P, base, ctf="flip", apix=20.0)
    _, s1, _ = _reconstruct(P, cr, ctf="flip", apix=20.0)
    assert np.allclose(seen[0]["ctfs"], df0) and seen[0]["n"] == n and seen[0]["hand"] == -1.0
    assert seen[1]["n"] == n - 1 and np.allclose(seen[1]["ctfs"], df1[en]) and seen[1]["hand"] == 1.0
    A = tilt_matrices(np.zeros(n), TILTS, np.full(n, PSI))[en]
    assert np.allclose(seen[1]["A"], A)
    got = np.array(slopes[1])
    assert np.allclose(got, tr.defocus_slope(A, 1.0)) and np.allclose(got, -tr.defocus_slope(A, -1.0))
    assert np.linalg.norm(got[np.abs(TILTS[en]) > 30], axis=1).min() > 0.5   # (tilted: the other hand, another CTF)
    assert np.allclose(np.array(slopes[0]), tr.defocus_slope(tilt_matrices(np.zeros(n), TILTS, np.full(n, PSI)), -1.0))
    assert s1["tilt_corrections"]["applied"] == ["1 tilts the series leaves out",
                                                 f"refined defocus and astigmatism on {n - 2} tilts (ctf flip)"]
    assert "tilt_corrections" not in s0


def test_corrections_listed_are_the_ones_the_series_made(tmp_path):
    """tilt_corrections reads the series' records, not its job type: a TomoCtfRefine that changed no defocus claims
    none (and no alignment change); a TomoPolish without a defocus record claims no refined defocus with ctf flip;
    ctf none lists the refined defocus as not applied; scales different from 1 are listed as not applied."""
    P = Project(str(tmp_path / "prj"))
    n = len(TILTS)
    sh = np.zeros((n, 2))
    df = np.c_[np.full(n, 30000.0), np.full(n, 29500.0), np.full(n, 40.0)]
    al = _series_job(P, "TomoAlign", [""] * n, sh, defocus=df)
    flip = tr.TomoReconstructSettings(ctf="flip")
    none = tr.TomoReconstructSettings()

    def corr(j, s):
        return tr.tilt_corrections(P, j, TiltSeriesSet.load(P, j), s)
    cr0 = _series_job(P, "TomoCtfRefine", [""] * n, sh, inputs=[al], defocus=df, extra=dict(ctf_refine_delta_a=np.zeros(n)))
    assert corr(cr0, flip)["applied"] == ["no per-tilt correction recorded in the series: reconstructed as its alignment"]
    pol = _series_job(P, "TomoPolish", [""] * n, sh, inputs=[al], defocus=df, extra=dict(polish_dx_a=np.full(n, 2.0)))
    c = corr(pol, flip)
    assert c["applied"] == [f"per-tilt shift corrections on {n} tilts"] and c["not_applied"] == []
    cr1 = _series_job(P, "TomoCtfRefine", [""] * n, sh, inputs=[al], defocus=df,
                      extra=dict(ctf_refine_delta_a=np.r_[np.zeros(n - 3), 50.0, 60.0, 70.0], ctf_scale=np.full(n, 0.9)))
    c = corr(cr1, none)
    assert c["applied"] == ["no per-tilt correction recorded in the series: reconstructed as its alignment"]
    assert c["not_applied"][0] == "refined defocus on 3 tilts: ctf is none (flip or deconv uses it)"
    assert "ctf_scale" in c["not_applied"][1]
    assert corr(al, flip) is None                                     # an alignment: no note


def test_excluded_series_keeps_no_tomogram_of_the_input(tmp_path, sim):
    """A corrected series descends from the tomograms its particles were picked in, so its records name them. A
    series left out (exclude_series) has no tomogram, tomogram_stats or gold record in the new job, and a TomoPick on
    the new job does not pick it (not in the old tomogram)."""
    P = Project(str(tmp_path / "prj"))
    files = _write_tilts(str(tmp_path / "tilts"), sim["ims"])
    old = dict(tomogram=dict(path="jobs/OLD/TS.mrc", apix=10.0, shape=[20, 6, 6], ctf="none", z_offset_a=0.0,
                             binning=1.0, size_px=[6, 6, 20], half1=None, half2=None),
               tomogram_stats=dict(name="old"), gold=dict(beads=3, erase=False, marks=0))
    recs, cols = zip(*(_cols(nm, k, files, sim["sh"], record=old) for k, nm in enumerate(("TS_A", "TS_B"))))
    al = P.new_job("TomoAlign", {}, [], "al")
    TiltSeriesSet(list(recs), {c: np.concatenate([x[c] for x in cols]) for c in cols[0]}).save(al)
    P.set_status(al, "finished", {})
    pol = P.new_job("TomoPolish", dict(tilts=al.id), [al], "pol")
    TiltSeriesSet.load(P, al).save(pol)
    P.set_status(pol, "finished", {})
    j = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=pol.id), dict(apix=20.0, thickness_a=400.0, halves=False,
                                                                       exclude_series="TS_B"))
    tomojobs.tomo_registry()["TomoReconstruct"].run(P, j, log=lambda m: None)
    a, b = TiltSeriesSet.load(P, j).series
    assert a["tomogram"]["path"].endswith("Tomograms/TS_A.mrc") and a["tomogram_stats"]["name"] == "TS_A"
    assert "gold" not in a
    assert not b["aligned"] and not any(k in b for k in ("tomogram", "tomogram_stats", "gold")), b
    pk = tomojobs.new_job(P, "TomoPick", dict(tomograms=j.id), dict(mode="blob", diameter_a=80.0, ctf=False,
                                                                  threshold=0.3))
    lines = []
    tomojobs.tomo_registry()["TomoPick"].run(P, pk, log=lines.append)
    assert any("without a tomogram, left out: TS_B" in m for m in lines), lines
    picked = TiltSeriesSet.load(P, pk).series
    assert not any(ser.get("tomogram") for ser in picked if ser["name"] == "TS_B")
    from celeris.tomo_pick import load_picks
    assert set(load_picks(P, pk, keep_only=False)) <= {0}                # series 0 = TS_A only


# ------------------------------------------------------------------------- old inputs: the same as before the correction
REFERENCE = os.path.join(os.path.dirname(__file__), "data", "tomo_reconstruct_reference.npy.gz")
REF_TILTS = np.arange(-60, 61, 6.0)
REF_KEYS = ("flip", "flip_half1", "deconv")
REF_APIX = 5.0
REF_SHAPE = (200, 200)
REF_STORE = (slice(None, None, 2), slice(None, None, 5), slice(None, None, 5))   # (every 2nd / 5th voxel: a small file)


def reference_outputs(folder: str, ddf: float = 0.0, hand: float = -1.0, types=("TomoAlign", "TomoMotionCtf",
                                                                                 "TomoImport")) -> dict:
    """Tomograms of a TomoAlign series (one tilt left out, dose weights, hand -1) with CTF flip (and its tilt half)
    and CTF deconv at 5 Å voxels. The defocus, 40,000 - 44,000 Å, puts the CTF's first zero at 28 - 29 Å, inside the
    band (Nyquist 10 Å); the field, 1,000 Å, spans more than one local-defocus node in the tilts beyond ~50 deg, so the
    filters depend on defocus and on the hand. ddf / hand: a changed series (the test that the comparison sees it).
    tests/data/tomo_reconstruct_reference.npy.gz holds them (every REF_STORE voxel) as origin/main f6a6368a made them
    (python -c "import test_tomo_reconstruct_corrected as t; t.write_reference()" with that tree first on the path),
    before TomoReconstruct took corrected tilt series."""
    vol, _ = phantom((16, 160, 160), n_beads=8, n_blobs=60, seed=7)
    rng = np.random.default_rng(8)
    sh = rng.normal(0, 20.0, (len(REF_TILTS), 2))
    ims, _ = tilt_series(vol, REF_APIX, REF_TILTS, PSI, sh, REF_SHAPE, noise=0.3, seed=9)
    files = _write_tilts(os.path.join(folder, "tilts"), ims, apix=REF_APIX)
    n = len(REF_TILTS)
    df = np.c_[np.linspace(41000, 44000, n), np.linspace(40000, 43000, n), np.full(n, 30.0)] + [ddf, ddf, 0.0]
    en = np.ones(n, bool)
    en[4] = False
    P = Project(os.path.join(folder, "prj"))
    out = {}
    for typ in types:
        ser, cols = _cols("TS_ref", 0, files, sh, df, en, tilts=REF_TILTS, shape=REF_SHAPE, hand=hand, apix=REF_APIX)
        # (a TomoMotionCtf's angles here are the image's: recorded so - one without the record is a job made before
        # tomo_io.CTF_ANGLE_MODEL 2, whose strip fits' angles a new TomoReconstruct turns by the axis)
        al = P.new_job(typ, dict(ctf_angle_model=2) if typ == "TomoMotionCtf" else {}, [], typ.lower())
        TiltSeriesSet([ser], cols).save(al)
        P.set_status(al, "finished", {})
        for ctf in ("flip", "deconv") if typ == "TomoAlign" else ("flip",):
            j = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=al.id),
                                 dict(apix=REF_APIX, thickness_a=80.0, ctf=ctf, half_split="tilts", dtype="float32",
                                      weighting="ramp"))      # (the reference was made with the ramp, then the default)
            tomojobs.tomo_registry()["TomoReconstruct"].run(P, j, log=lambda m: None)
            info = TiltSeriesSet.load(P, j).series[0]["tomogram"]
            out[f"{typ}_{ctf}"] = mrcfile.read(P.abs(info["path"])).astype(np.float32)[REF_STORE]
            if ctf == "flip":
                out[f"{typ}_flip_half1"] = mrcfile.read(P.abs(info["half1"])).astype(np.float32)[REF_STORE]
    return out


def write_reference(folder=None):
    import gzip
    import tempfile
    out = reference_outputs(folder or tempfile.mkdtemp())
    with gzip.open(REFERENCE, "wb") as f:           # (a gzipped .npy: the repository keeps no .npz)
        np.save(f, np.stack([out[f"TomoAlign_{k}"] for k in REF_KEYS]).astype(np.float32))


def _reference():
    import gzip
    with gzip.open(REFERENCE, "rb") as f:
        return dict(zip(REF_KEYS, np.load(f)))


def _differs(got, want):
    """Largest difference relative to the reference's largest value."""
    return float(np.abs(got - want).max() / np.abs(want).max())


def test_aligned_inputs_reconstruct_as_main_did(tmp_path):
    """TomoAlign, TomoMotionCtf and TomoImport inputs give the tomograms (CTF flip and its tilt half; TomoAlign also
    CTF deconv) that origin/main made before corrected series were taken (tests/data/tomo_reconstruct_reference.npy.gz:
    reference_outputs on that tree), to float precision."""
    ref = _reference()
    out = reference_outputs(str(tmp_path))
    for typ in ("TomoAlign", "TomoMotionCtf", "TomoImport"):
        for k in REF_KEYS if typ == "TomoAlign" else ("flip", "flip_half1"):
            got = out[f"{typ}_{k}"]
            assert got.shape == ref[k].shape and _differs(got, ref[k]) <= 1e-5, (typ, k, _differs(got, ref[k]))


@pytest.mark.parametrize("change", [dict(ddf=2000.0), dict(hand=1.0)], ids=["defocus+2000", "other_hand"])
def test_reference_sees_a_changed_ctf(tmp_path, change):
    """The comparison above fails for a series whose defocus is 2,000 Å higher or whose hand is the other one: the
    reference exercises the CTF step (each tomogram differs by > 20 x the tolerance; measured: defocus 1.8 - 4.1e-2,
    hand 0.6 - 5.2e-3)."""
    ref = _reference()
    out = reference_outputs(str(tmp_path), types=("TomoAlign",), **change)
    for k in REF_KEYS:
        assert _differs(out[f"TomoAlign_{k}"], ref[k]) > 2e-4, (change, k, _differs(out[f"TomoAlign_{k}"], ref[k]))


def test_tilts_input_takes_every_tilt_series_holder(tmp_path):
    """The form offers TomoCtfRefine / TomoPolish for TomoReconstruct's tilts (through holds, kind tilts), the
    corrected jobs suggest a TomoReconstruct (after TomoCtfRefine with ctf flip), a job holding no tilt series is
    refused in words; the default (prefill, api "latest", latest("tilt_series")) is the newest FINISHED tilt series,
    never a queued correction; tomojobs.new_job keeps other inputs to their types."""
    from celeris import api
    from celeris.jobs import registry
    sp = registry()["TomoReconstruct"]
    (i,) = sp.inputs
    assert i.kind == "tilts" and set(i.types) == {"TomoImport", "TomoMotionCtf", "TomoAlign", "TomoCtfRefine",
                                                  "TomoPolish"}
    P = Project(str(tmp_path / "prj"))
    sh = np.zeros((len(TILTS), 2))
    al = _series_job(P, "TomoAlign", [""] * len(TILTS), sh)
    pol = _series_job(P, "TomoPolish", [""] * len(TILTS), sh, inputs=[al], params=dict(tilts=al.id))
    cr = _series_job(P, "TomoCtfRefine", [""] * len(TILTS), sh, inputs=[al])
    offered = {c["id"] for c in ji.candidates(P, "TomoReconstruct", "tilts")}
    assert {al.id, pol.id, cr.id} <= offered
    for j in (pol, cr):
        nx = [x for x in ji.suggest_next(P, j.id) if x["type"] == "TomoReconstruct"]
        assert nx and nx[0]["inputs"] == {"tilts": j.id}
        assert nx[0]["settings"] == ({"ctf": "flip"} if j is cr else {})
    rec = P.new_job("TomoReconstruct", dict(tilts=al.id), [al], "rec")
    P.set_status(rec, "finished", {})
    why = ji.input_refusal(P, sp, i, P.job(rec.id))
    assert why and "takes a tilt series" in why, why
    with pytest.raises(ValueError, match="takes a tilt series"):
        tomojobs.new_job(P, "TomoReconstruct", dict(tilts=rec.id), dict(apix=APIX))
    # the default: the newest finished tilt series (cr), not a newer queued TomoPolish
    q = P.new_job("TomoPolish", dict(tilts=cr.id), [cr], "queued")
    assert ji.prefill(P, "TomoReconstruct")["inputs"]["tilts"] == cr.id
    assert ji.prefill(P, "TomoReconstruct", from_ref=q.id)["inputs"]["tilts"] == q.id      # (came from it: its choice)
    prj = api.Project(P.root)
    assert prj._resolve_input(sp, i, "latest") == cr.id and prj.latest("tilt_series").id == cr.id
    assert {"TomoCtfRefine", "TomoPolish"} <= set(api._kinds()["tilt_series"])
    P2 = Project(str(tmp_path / "prj2"))
    a2 = _series_job(P2, "TomoAlign", [""] * len(TILTS), sh)
    P2.set_status(a2, "queued", {})
    with pytest.raises(LookupError, match="no finished tilt series"):
        api.Project(P2.root)._resolve_input(sp, i, "latest")
    # tomojobs.new_job: other inputs keep their own types (a single-particle map is no TomoRefine3D reference here)
    r3 = P.new_job("Refine3D", {}, [], "r3")
    P.set_status(r3, "finished", {})
    rf = tomojobs.tomo_registry()["TomoRefine3D"]
    assert "Refine3D" not in next(x for x in rf.inputs if x.name == "reference").types


def test_default_field_follows_the_tilt_axis():
    """The tomogram's default extent is the tilt images' field in the tomogram's frame (tilt axis along y): a
    rectangular detector (K3, 5760 x 4092) with the axis at 86.9 deg in the images got a 1440 x 1024 tomogram at
    10.3 A where the data cover 1024 x 1440 - the field along the axis cut by 29 %, empty wings across it."""
    apix = 2.576
    wide, high = 5760 * apix, 4092 * apix
    for psi in (86.9, -93.1, 87.7, 95.0, 270.0):
        assert tr.field_of_view(5760, 4092, apix, np.full(59, psi)) == (high, wide)
    for psi in (0.0, 3.0, -5.6, 178.0, -176.4):
        assert tr.field_of_view(5760, 4092, apix, np.full(41, psi)) == (wide, high)
    # the corners of the image at tilt 0 in the tomogram's frame lie inside the box, and fill it
    for psi in (86.9, -5.6):
        a = np.radians(psi)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])        # x_image = R x_tomogram
        corners = np.array([[sx * wide / 2, sy * high / 2] for sx in (-1, 1) for sy in (-1, 1)]) @ R   # R^T x_image
        fx, fy = tr.field_of_view(5760, 4092, apix, np.full(10, psi))
        ext = np.abs(corners).max(0)
        assert ext[0] <= 0.5 * fx * 1.15 and ext[1] <= 0.5 * fy * 1.15      # (the turned corners stick out a little)
        assert ext[0] >= 0.5 * fx * 0.92 and ext[1] >= 0.5 * fy * 0.92
    assert tr.field_of_view(4096, 4096, 2.404, np.full(50, -95.0)) == (4096 * 2.404, 4096 * 2.404)   # square: the same
    assert tr.field_of_view(5760, 4092, apix, np.full(59, 86.9), "image") == (wide, high)             # as before
    assert tr.field_of_view(5760, 4092, apix, np.array([np.nan])) == (wide, high)                     # no angles


def test_reconstruct_jobs_before_field_keep_their_box():
    from celeris.jobspec import settings_of

    class J:
        def __init__(self, params):
            self.params = params
    assert settings_of(J(dict(apix=10.0)), tr.TomoReconstructSettings).field == "image"
    assert settings_of(J(dict(apix=10.0, settings_version=1)), tr.TomoReconstructSettings).field == "image"
    assert settings_of(J(dict(apix=10.0, settings_version=2)), tr.TomoReconstructSettings).field == "axis"
    assert tr.TomoReconstructSettings().field == "axis"
