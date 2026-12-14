# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tomography jobs that share their tilt series among GPUs (scheduler.TOMO_SHARED; multigpu.map_devices: one series per
GPU at a time, tables / figures / the job page's live file on the calling thread), on the CPU with
CELERIS_FAKE_DEVICES=3 standing in for three GPUs: TomoMotionCtf, TomoAlign, TomoReconstruct and TomoExtract on three
simulated tilt series with gpus "all" write the same bytes (tilt images, alignments, tomograms, particle stacks and
tables) as with one,
TomoCtfRefine / TomoPolish the same per-tilt fits, and the queue gives them as many GPUs as their gpus setting asks for
(auto: one). CPU, ~3 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_tomo_multigpu.py
"""
import hashlib
import os
import threading

import mrcfile
import numpy as np
import pytest

from celeris import gpu, scheduler, tomojobs
from celeris.engine import Optics
from celeris.project import Job, Project
from celeris.tomo_io import TiltSeriesSet

from tomo_sim import ctf_gradient_series, phantom, tilt_series

APIX = 10.0
TILTS = np.arange(-45, 46, 5.0)
NAMES = ("TS_a", "TS_b", "TS_c")
CTF = (40000.0, 39000.0, 30.0)                  # defocus u, v (Å), angle (deg) of the frames
cpu_only = pytest.mark.skipif(gpu.available(), reason="the fake devices stand in on the CPU (CELERIS_DEVICE=cpu)")


def _write_series(root, name, seed):
    vol, _ = phantom((40, 160, 160), n_beads=16, n_blobs=100, seed=seed)
    order = np.argsort(np.abs(TILTS), kind="stable")
    tilts = TILTS[order]
    ims, A = tilt_series(vol, APIX, tilts, 85.0, np.zeros((len(tilts), 2)), (180, 180))
    # the CTF the per-tilt fits test states (4 / 3.9 um at 30 deg): images without it give those fits no defocus to find
    ims = ctf_gradient_series(ims, APIX, A, np.zeros((len(tilts), 2)), [CTF] * len(tilts), Optics(300.0, 2.7, 0.1), 0.0)
    rng = np.random.default_rng(1)
    ims = ims + rng.normal(0, 0.5 * ims.std(), ims.shape).astype(np.float32)
    names = []
    for i, (a, im) in enumerate(zip(tilts, ims)):
        f = root / "frames" / f"{name}_{i:03d}_{a:.1f}.mrc"
        with mrcfile.new(str(f)) as m:
            m.set_data(im[None].astype(np.float32))
            m.voxel_size = APIX
        names.append(str(f))
    lines = ["PixelSpacing = 10.0", "", "[T =     Tilt axis angle = 85.0, binning = 1]", ""]
    for z, (a, f) in enumerate(zip(tilts, names)):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", "ExposureDose = 3.0", f"SubFramePath = {f}",
                  "NumSubFrames = 1", ""]
    (root / "mdoc" / f"{name}.mdoc").write_text("\n".join(lines), encoding="utf-8")


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Three tilt series imported, motion-corrected and aligned (one device)."""
    root = tmp_path_factory.mktemp("tomo_multigpu")
    (root / "frames").mkdir()
    (root / "mdoc").mkdir()
    for k, n in enumerate(NAMES):
        _write_series(root, n, k)
    P = Project(str(root / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(root / "mdoc") + "/", apix=APIX))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", measure_gradient=False))
    reg["TomoMotionCtf"].run(P, j2)
    j3 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0))
    reg["TomoAlign"].run(P, j3)
    return P, reg, j1, j2, j3


def _digest(path):
    with mrcfile.open(path, permissive=True) as m:
        return hashlib.sha256(np.ascontiguousarray(m.data).tobytes()).hexdigest()


def _no_seconds(rows):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


def _workers(monkeypatch, module, name, seen: dict, mode: list):
    """Record the threads that run module.name (the per-series work) in seen[mode[0]]."""
    real = getattr(module, name)

    def spy(*a, **k):
        seen.setdefault((name, mode[0]), set()).add(threading.get_ident())
        return real(*a, **k)
    monkeypatch.setattr(module, name, spy)


@cpu_only
def test_reconstruct_and_extract_shared_the_same_bytes(chain, monkeypatch):
    from celeris import tomo_extract as te
    from celeris import tomo_reconstruct as tr
    P, reg, j1, j2, j3 = chain
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "3")
    out, seen, mode = {}, {}, [None]
    _workers(monkeypatch, tr, "_reconstruct_series", seen, mode)
    _workers(monkeypatch, te, "_extract_one", seen, mode)
    for g in ("auto", "all"):
        mode[0] = g
        j4 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j3.id), dict(apix=APIX, thickness_a=500.0, halves=False,
                                                                                   gpus=g))
        s4 = reg["TomoReconstruct"].run(P, j4)
        ts4 = TiltSeriesSet.load(P, j4)
        tomos = [_digest(P.abs(ser["tomogram"]["path"])) for ser in ts4.series]
        jp = tomojobs.new_job(P, "TomoPick", dict(tomograms=j4.id), dict(mode="blob", diameter_a=100.0,
                                                                        threshold=-1e9, max_candidates=20))
        reg["TomoPick"].run(P, jp)
        j6 = tomojobs.new_job(P, "TomoExtract", dict(picks=jp.id), dict(bin=1.0, box=24, crop=0, max_dose=1000.0,
                                                                        premultiply_ctf=False, circle_crop=False,
                                                                        gpus=g))
        s6 = reg["TomoExtract"].run(P, j6)
        tables = {n: P.table(P.job(j6.id), n).read() for n in ("particles", "ptilts")}
        digs = []
        for dp, _, fs in os.walk(P.job(j6.id).data_path):
            for f in sorted(fs):
                if f.endswith(".mrcs") or f.endswith(".mrc"):
                    digs.append((os.path.relpath(os.path.join(dp, f), P.job(j6.id).data_path),
                                 _digest(os.path.join(dp, f))))
        out[g] = dict(tomos=tomos, series4=_no_seconds(s4["series"]), s6=_no_seconds(s6["series"]),
                      particles=s6["particles"], tables=tables, stacks=sorted(digs),
                      rec_threads=len(seen[("_reconstruct_series", g)]), ext_threads=len(seen[("_extract_one", g)]))
        assert not os.path.exists(os.path.join(P.job(j4.id).path, "live", "tilt_series_live.npz"))
    a, b = out["auto"], out["all"]
    assert a["rec_threads"] == 1 and b["rec_threads"] == 3          # three workers, each a series
    assert a["ext_threads"] == 1 and b["ext_threads"] == 3
    assert a["tomos"] == b["tomos"] and a["series4"] == b["series4"]
    assert a["particles"] == b["particles"] > 0 and a["s6"] == b["s6"]
    assert a["stacks"] == b["stacks"] and len(a["stacks"]) >= len(NAMES)
    for n in ("particles", "ptilts"):
        assert set(a["tables"][n]) == set(b["tables"][n])
        for k in a["tables"][n]:
            assert np.array_equal(np.asarray(a["tables"][n][k]), np.asarray(b["tables"][n][k]), equal_nan=True), (n, k)


@cpu_only
def test_motion_shared_the_same_bytes(chain, monkeypatch):
    """TomoMotionCtf with gpus all: every series motion-corrected on its own worker, joined in series order (the
    set's tilt-axis decision as on one GPU): the same tilt images, tilt table and series records."""
    from celeris import tomo_preprocess as tp
    P, reg, j1, j2, j3 = chain
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "3")
    seen, mode, out = {}, [None], {}
    _workers(monkeypatch, tp, "_motion_series", seen, mode)
    for g in ("auto", "all"):
        mode[0] = g
        j = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", measure_gradient=False, gpus=g))
        summ = reg["TomoMotionCtf"].run(P, j)
        ts = TiltSeriesSet.load(P, j)
        imgs = [_digest(P.abs(f)) for ser in ts.series for f in ser["files"]["micrograph"] if f]
        recs = [{k: v for k, v in ser.items() if k != "files"} for ser in ts.series]
        out[g] = dict(imgs=imgs, recs=recs, tilts={k: np.asarray(v) for k, v in ts.tilts.items()},
                      warnings=summ.get("warnings"), axis=summ.get("axis"), threads=len(seen[("_motion_series", g)]))
    a, b = out["auto"], out["all"]
    assert a["threads"] == 1 and b["threads"] == 3
    assert a["imgs"] == b["imgs"] and len(a["imgs"]) == len(NAMES) * len(TILTS)
    assert a["recs"] == b["recs"] and a["warnings"] == b["warnings"] and a["axis"] == b["axis"]
    assert set(a["tilts"]) == set(b["tilts"])
    for k in a["tilts"]:
        assert np.array_equal(a["tilts"][k], b["tilts"][k], equal_nan=a["tilts"][k].dtype.kind == "f"), k


def _strip_seconds(x):
    if isinstance(x, dict):
        return {k: _strip_seconds(v) for k, v in x.items() if k != "seconds"}
    if isinstance(x, list):
        return [_strip_seconds(v) for v in x]
    return x


@cpu_only
def test_align_shared_the_same_alignments(chain, monkeypatch):
    """TomoAlign with gpus all: each series aligned on its own worker (its tilt-rejection rounds inside it), the
    records, landmarks and figures written in series order on the calling thread: the same tilt table, series records,
    landmarks and summary as on one device; a series left out by hand keeps its place."""
    from celeris import tomo_align as ta
    P, reg, j1, j2, j3 = chain
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "3")
    seen, mode, out = {}, [None], {}
    _workers(monkeypatch, ta, "_mic_loader", seen, mode)
    for g in ("auto", "all"):
        mode[0] = g
        j = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0, gpus=g,
                                                                     exclude_series="TS_b"))
        summ = reg["TomoAlign"].run(P, j)
        ts = TiltSeriesSet.load(P, j)
        lm = {}
        for n in NAMES:
            f = P.job(j.id).find(f"landmarks_{n}.npz")
            if f and os.path.exists(f):
                with np.load(f) as z:
                    lm[n] = {k: z[k] for k in z.files}
        out[g] = dict(summ=_strip_seconds(summ), recs=_strip_seconds(ts.series), lm=lm,
                      tilts={k: np.asarray(v) for k, v in ts.tilts.items()}, threads=len(seen[("_mic_loader", g)]))
    a, b = out["auto"], out["all"]
    assert a["threads"] == 1 and b["threads"] == 2                  # TS_b left out: two series, two workers
    assert a["summ"]["aligned"] == 2 and [x["name"] for x in a["summ"]["not_aligned"]] == ["TS_b"]
    assert str(a["summ"]) == str(b["summ"]) and str(a["recs"]) == str(b["recs"])
    assert set(a["lm"]) == set(b["lm"]) == {"TS_a", "TS_c"}
    for n in a["lm"]:
        for k in a["lm"][n]:
            assert np.array_equal(a["lm"][n][k], b["lm"][n][k], equal_nan=a["lm"][n][k].dtype.kind == "f"), (n, k)
    assert set(a["tilts"]) == set(b["tilts"])
    for k in a["tilts"]:
        assert np.array_equal(a["tilts"][k], b["tilts"][k], equal_nan=a["tilts"][k].dtype.kind == "f"), k


@cpu_only
def test_per_tilt_fits_shared_the_same_numbers(chain, monkeypatch):
    """TomoCtfRefine / TomoPolish with gpus all: each worker fits whole tilt series with its own copy of the half-map
    references; the per-tilt defocus offsets, scales and shifts are the one-device ones. TomoCtfRefine shares its
    tilt series twice since settings version 5 (each tilt's own shift searched first, shift_range_a,
    then the defocus fit), each time on three workers; TomoPolish once."""
    from celeris import tomo_ctfrefine as tc
    P, reg, j1, j2, j3 = chain
    ja = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0))
    reg["TomoAlign"].run(P, ja)
    t = TiltSeriesSet.load(P, ja)                    # a stated CTF (the 3D jobs take premultiplied stacks only)
    n = len(t.tilts["ts"])
    t.set_column("defocus_u", np.full(n, CTF[0]))     # (first zero ~28 Å: the 25 Å fit band passes it)
    t.set_column("defocus_v", np.full(n, CTF[1]))
    t.set_column("defocus_angle", np.full(n, CTF[2]))
    for ser in t.series:
        ser["ctf"] = True
    t.save(P.job(ja.id))
    j4 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=ja.id), dict(apix=APIX, thickness_a=500.0, halves=False))
    reg["TomoReconstruct"].run(P, j4)
    jp = tomojobs.new_job(P, "TomoPick", dict(tomograms=j4.id), dict(mode="blob", diameter_a=100.0, threshold=-1e9,
                                                                    max_candidates=30))
    reg["TomoPick"].run(P, jp)
    je = tomojobs.new_job(P, "TomoExtract", dict(picks=jp.id), dict(bin=1.0, box=32, crop=0, max_dose=1000.0))
    reg["TomoExtract"].run(P, je)
    jr = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=je.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, jr)
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "3")
    seen, mode, out = {}, [None], {}
    from celeris import tomo_ctfrefine_core, tomo_ctfrefine_polish
    for m in (tc, tomo_ctfrefine_core, tomo_ctfrefine_polish):       # (moved: each module reading it)
        _workers(monkeypatch, m, "tilt_particles", seen, mode)
    calls, real_per_tilt = {}, tc.per_tilt

    def per_tilt(*a, **k):                                           # (each sharing of the tilt series: its own workers)
        key = mode[0]
        calls[key] = calls.get(key, 0) + 1
        mode[0] = key + (calls[key],)
        try:
            return real_per_tilt(*a, **k)
        finally:
            mode[0] = key
    for m in (tc, tomo_ctfrefine_core, tomo_ctfrefine_polish):
        monkeypatch.setattr(m, "per_tilt", per_tilt)
    for g in ("auto", "all"):
        res = {}
        for typ, st in (("TomoCtfRefine", dict(min_res_a=60.0, max_res_a=25.0, defocus_step_a=200.0, min_particles=3)),
                        ("TomoPolish", dict(max_res_a=25.0, min_particles=3, motion=False))):
            mode[0] = (g, typ)
            j = tomojobs.new_job(P, typ, dict(stacks=jr.id), dict(st, gpus=g))
            summ = reg[typ].run(P, j)
            t = TiltSeriesSet.load(P, j.id)
            res[typ] = ({k: np.asarray(v) for k, v in t.tilts.items()},
                        {k: v for k, v in summ.items() if k != "seconds"})
        out[g] = res
    for typ, n in (("TomoCtfRefine", 2), ("TomoPolish", 1)):         # three workers, each a series, per sharing
        assert calls[("auto", typ)] == calls[("all", typ)] == n, calls
        for k in range(1, n + 1):
            assert len(seen[("tilt_particles", ("auto", typ, k))]) == 1, (typ, k, seen)
            assert len(seen[("tilt_particles", ("all", typ, k))]) == 3, (typ, k, seen)
    for typ in ("TomoCtfRefine", "TomoPolish"):
        (ta, sa), (tb, sb) = out["auto"][typ], out["all"][typ]
        assert sa.get("tilts_fitted", 1) > 0 and str(sa) == str(sb), typ
        assert set(ta) == set(tb)
        for k in ta:
            assert np.array_equal(ta[k], tb[k], equal_nan=ta[k].dtype.kind == "f"), (typ, k)


@cpu_only
def test_queue_gives_tomography_jobs_their_gpus():
    for typ in scheduler.TOMO_SHARED:
        assert typ in scheduler.SHARED_GPU and typ not in scheduler.ONE_GPU
        for g, k in (("auto", 1), ("any:2", 2), ("all", None)):
            assert scheduler.job_count(_job(typ, g)) == k


def _job(typ, g):
    j = Job.__new__(Job)
    j.type, j.params = typ, dict(gpus=g)
    return j
