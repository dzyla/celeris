# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class3D / HeteroRefine fixes, CPU only: the HeteroRefine iteration record, the
dashboard's shared-start diagnostic, and HeteroRefine on particles without poses (simulated, known classes and
shifts)."""
import numpy as np
import pytest


def test_dashboard_shows_the_shared_start_diagnostic_it_measured():
    """An unfocused HeteroRefine with final_classes stores reproducibility role 'diagnostic' with
    its pairs and shared_to_a but no split_reproduced (that verdict is focused mode's): the key number read 'not
    measured'. It shows the pairs with their band and the shared assignment now; focused results are as before."""
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    src = (Path(__file__).parents[1] / "celeris/web/dash.js").read_text(encoding="utf-8")
    fn = src[src.index("function diagnosticSplit("):src.index("const CHECK_RANK =")]
    subprocess.run([node, "-e", fn + r"""
const assert = require('node:assert/strict');
const pairs = [{cls: 1, r: 0.4}, {cls: 2, r: 0.05}];
let [v, c] = diagnosticSplit({reproducibility: {role: 'diagnostic', pairs, reproduced: 1, band_a: [8, 5.2],
  shared_to_a: 8}});
assert.equal(v, '1 of 2'); assert.match(c, /shared references to 8 Å/); assert.match(c, /8 - 5.2 Å/);
[v, c] = diagnosticSplit({split_reproduced: null, reproducibility: {role: 'diagnostic', mask: 'focus', pairs,
  reproduced: 1, note: 'not measured: the split collapsed'}});
assert.equal(v, 'not measured');
[v, c] = diagnosticSplit({reproducibility: {role: 'diagnostic', pairs: [], reproduced: 0, shared_to_a: 8,
  note: 'not measured: no band beyond 8.0 A'}});
assert.equal(v, 'not measured');
"""], check=True, capture_output=True, text=True, timeout=15, encoding="utf-8")


def test_hetero_refine_keeps_the_iteration_record_of_its_classes_run(tmp_path, monkeypatch):
    """save_iterations with class_refine_iters: the per-class runs have iter_stats off and reset
    refine_particles.last_iters, which the writer read afterwards - no iterations.json, no per-iteration columns.
    The classes' run's record is kept before the per-class runs and handed to the writer."""
    import inspect
    import json
    from types import SimpleNamespace
    import numpy as np
    from celeris import abinitio as ab
    from celeris import jobs_hetero
    from celeris.jobs_sources import iteration_columns
    rec = dict(fsc=[[np.array([1.0, 0.9, 0.5])]], angle=[np.array([1.5, 2.0])], shift=[np.array([0.3, 0.1])],
               fit=[np.array([10.0, 11.0])])
    monkeypatch.setattr(ab.refine_particles, "last_iters", None, raising=False)   # (as after a per-class run)
    job = SimpleNamespace(out=lambda name: str(tmp_path / name))
    cols = iteration_columns(job, 100.0, rec)
    assert list(cols) == ["d_angle_it01", "d_shift_it01", "fit_it01"]
    assert json.load(open(tmp_path / "iterations.json", encoding="utf-8"))["fsc"] == [[[1.0, 0.9, 0.5]]]
    src = inspect.getsource(jobs_hetero.run_hetero_refine)
    assert src.index("iters_main = ") < src.index("iter_stats=False"), "the record is kept before the per-class runs"
    assert "iteration_columns(job, box_a, iters_main)" in src


# Two objects (one with an extra domain), particles at random orientations and known nonzero shifts, no poses in the
# star: HeteroRefine without poses (CPU, ~15 s a run with 2 threads).
_BOX, _APIX, _N_MIC, _PER, _NOISE, _SHIFT_A = 48, 3.0, 3, 100, 1.0, 10.0


def _blobs(seed, n=14):
    r = np.random.default_rng(seed)
    return [tuple(r.uniform(-12, 12, 3)) + (r.uniform(2.0, 3.0), r.uniform(0.6, 1.2)) for _ in range(n)]


_DOMAIN = [(17.0, 4.0, 2.0, 2.5, 1.0), (19.0, -1.0, -2.0, 2.2, 0.9), (15.0, 8.0, -3.0, 2.0, 0.8)]   # px (test_class3d)


def _blob_map(blobs):
    import torch
    r = torch.arange(_BOX, dtype=torch.float32) - _BOX // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(_BOX, _BOX, _BOX)
    for cx, cy, cz, s_, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s_ * s_))
    return v


def _write_mrc(path, a, apix=_APIX):
    import mrcfile
    with mrcfile.new(str(path), overwrite=True) as f:
        f.set_data(np.ascontiguousarray(np.asarray(a, np.float32)))
        f.voxel_size = apix
    return str(path)


@pytest.fixture(scope="module")
def two_objects(tmp_path_factory):
    """Two objects (their maps written as .mrc; the second = the first + a domain), _N_MIC x _PER particles (~40 % of
    the second) at random orientations with shifts of 3 - _SHIFT_A A (image = the projection moved by t, the model's
    t), white protein, no CTF, written as a RELION star without poses. Returns (folder, star, map paths, labels, shifts (n, 2) A, rotations (n, 3, 3))."""
    import os
    import pandas as pd
    import torch
    from celeris import abinitio as ab
    from celeris.engine import TWO_PI, freqs
    from celeris.star import write_star
    d = tmp_path_factory.mktemp("two_objects")
    vols = [_blob_map(_blobs(1)), _blob_map(_blobs(1) + _DOMAIN)]
    maps = [_write_mrc(d / f"object{k + 1}.mrc", v.numpy()) for k, v in enumerate(vols)]
    n = _N_MIC * _PER
    g = torch.Generator().manual_seed(5)
    labels = (torch.rand(n, generator=g) < 0.4).long()
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    ang = torch.rand(n, generator=g) * TWO_PI
    rad = _SHIFT_A * torch.sqrt(0.25 + 0.75 * torch.rand(n, generator=g))       # 3 - 6 A: none near zero
    t = torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], 1)
    fy, fx = freqs(_BOX, torch.device("cpu"))
    img = torch.zeros(n, _BOX, _BOX)
    for k, v in enumerate(vols):
        V = ab.Volume(_BOX, torch.device("cpu"))
        V.set_real(v)
        sel = torch.nonzero(labels == k).squeeze(1)
        P = V.project(A[sel])
        e = torch.exp(-1j * TWO_PI / (_BOX * _APIX) * (fx[None, None, :] * t[sel, 0, None, None]
                                                       + fy[None, :, None] * t[sel, 1, None, None]))
        img[sel] = torch.fft.irfft2(P * e, s=(_BOX, _BOX), norm="forward")
    img = img / img.std() + _NOISE * torch.randn(img.shape, generator=g)
    img = img.numpy().astype(np.float32)
    os.makedirs(d / "Extract", exist_ok=True)
    rows = []
    for m in range(_N_MIC):
        stack = f"Extract/mic{m}.mrcs"
        _write_mrc(d / stack, img[m * _PER:(m + 1) * _PER])
        for i in range(_PER):
            rows.append(dict(rlnImageName=f"{i + 1:06d}@{stack}", rlnMicrographName=f"MotionCorr/mic{m}.mrc",
                             rlnCoordinateX=100.0 + 90 * (i % 10), rlnCoordinateY=100.0 + 90 * (i // 10),
                             rlnOpticsGroup=1))
    optics = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1], rlnImagePixelSize=[_APIX],
                               rlnImageSize=[_BOX], rlnImageDimensionality=[2], rlnMicrographPixelSize=[1.0]))
    star = str(d / "particles.star")
    write_star(star, dict(optics=optics, particles=pd.DataFrame(rows)))
    return d, star, maps, labels.numpy(), t.numpy(), A.numpy()


def _two_object_project(tmp_path, two_objects, name):
    from celeris.importmap import ImportMapSettings, import_map_job, run_import_map
    from celeris.importparticles import ImportParticlesSettings, import_job, run_import
    from celeris.project import Project
    _, star, maps, labels, t, _ = two_objects
    prj = Project(str(tmp_path / name))
    j = import_job(prj, ImportParticlesSettings(path=star, particle_a=120, invert="no", ctf="none", sym="C1"))
    run_import(prj, j, log=lambda *a, **k: None)
    ex = prj.job(prj.job(j.id).params["particles"])
    refs = []
    for p in maps:
        mj = import_map_job(prj, ImportMapSettings(path=p, apix=_APIX, resolution_a=8.0))
        run_import_map(prj, mj, log=lambda *a, **k: None)
        refs.append(str(mj.id))
    return prj, ex, refs


def _truth_rows(prj, job, ex, labels, t, A):
    """Per row of the job's particles table: its true object, shift (A) and rotation, by the particle's place in the
    star."""
    from celeris.jobs import particle_source
    p = prj.table(job, "particles").read()
    src = particle_source(prj, ex)
    uid = src.parts["celUid"].to_numpy(np.int64)
    name = [s_.replace("\\", "/") for s_ in src.parts["rlnImageName"].astype(str)]    # (Windows: \ in the paths)
    star_i = np.array([int(s_.rsplit("/mic", 1)[1].split(".")[0]) * _PER + int(s_.split("@")[0]) - 1 for s_ in name])
    order = np.argsort(uid)
    i = star_i[order[np.searchsorted(uid[order], np.asarray(p["uid"], np.int64))]]
    return p, labels[i], t[i], A[i]


def test_hetero_refine_runs_without_poses(tmp_path, two_objects, monkeypatch):
    """A HeteroRefine on particles without poses (as after a 2D selection): every particle's orientation, shift and
    class come from the global search against the references, then local refinement. Two different references (an
    object and the object with a domain), every particle shifted 5 - 10 A from the box centre (the search's grid: 0,
    8 and 11.3 A): the classes are the objects, the shifts and orientations come back. Measured (2 threads, ~25 s):
    class accuracy 0.993 (all in one class 0.58), shift error median / 90 % 1.38 / 2.38 A (true shifts' median 7.9 A),
    orientation error 3.3 / 5.8 deg; with the shift search taken out (CELERIS_HETERO_NOPOSE_SHIFT_STEP_A=100: the
    centre only) 0.857, 1.55 / 5.94 A, 5.5 / 133 deg. Halves split as Refine3D's from a map alone, the start is
    "references", and the half-set record counts the global search as shared with the references; the first
    references' scales are fitted on every particle of theirs the subset's searches aligned (not a 500-particle draw)."""
    import torch
    from celeris import abinitio as ab
    from celeris import jobs_report
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    _, _, _, labels, t, A = two_objects
    fits = []
    real = jobs_report._scale_to_data

    def spy(clf, idx, *a, **k):
        fits.append((len(idx), k.get("n") or jobs_report.SCALE_FIT_N))
        return real(clf, idx, *a, **k)
    monkeypatch.setattr(jobs_report, "_scale_to_data", spy)
    # (the default draw cut below the fixture's 300 particles: a fit that left n at its default drew 50 of them, while
    # the default 500 would have hidden it here)
    monkeypatch.setattr(jobs_report, "SCALE_FIT_N", 50)
    prj, ex, refs = _two_object_project(tmp_path, two_objects, "hp")
    st = HeteroRefineSettings(references=tuple(refs), n_iter=5, sharpen=False, local_res=False, diameter_a=120,
                              scratch="off", global_res_a=16.0, res_start_a=12.0)
    job = hetero_refine_job(prj, ex, "none", st)
    assert job.params["poses"] is None
    summ = run_hetero_refine(prj, job, log=lambda *a, **k: None)
    assert summ["start"] == "references" and summ["start_poses"] == "global search (no poses)"
    # (scale_without_poses: 3 fits; scales_by_members: at least one per round, 2 rounds - so 5 fail without it)
    assert len(fits) >= 5 and all(n_ >= m for m, n_ in fits), fits
    p, lab, tt, At = _truth_rows(prj, prj.job(job.id), ex, labels, t, A)
    n = len(p["uid"])
    assert n == summ["particles"] == len(labels)
    for k in ("rot", "tilt", "psi", "shift_x_a", "shift_y_a"):
        assert np.isfinite(np.asarray(p[k], float)).all()
    acc = float((np.asarray(p["cls"], np.int64) == lab).mean())
    est = np.stack([np.asarray(p["shift_x_a"], float), np.asarray(p["shift_y_a"], float)], 1)
    err = np.linalg.norm(est - tt, axis=1)
    Ae = ab.euler_to_matrix(*(torch.as_tensor(np.asarray(p[k], float)) for k in ("rot", "tilt", "psi"))).numpy()
    tr = np.trace(np.einsum("nij,nkj->nik", Ae, At), axis1=1, axis2=2)
    ang = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
    q_err, q_ang = np.quantile(err, [0.5, 0.9]), np.quantile(ang, [0.5, 0.9])
    print(f"\n[hetero no poses] class accuracy {acc:.3f}, shift error median / 90 % {q_err[0]:.2f} / {q_err[1]:.2f} A "
          f"(true {np.median(np.linalg.norm(tt, axis=1)):.2f} A), orientation error {q_ang[0]:.1f} / {q_ang[1]:.1f} deg")
    assert acc > 0.93, acc
    assert q_err[1] < 3.0 and q_ang[1] < 15.0, (q_err, q_ang)
    h = np.asarray(p["half"])
    assert min((h == 0).sum(), (h == 1).sum()) > 0.3 * n
    rec = summ["validation"]
    assert "record_failed" not in {x["code"] for x in rec["reasons"]}
    assert any("global search" in str(x) for x in rec["shared"])
    with pytest.raises(ValueError, match="global_search on"):
        hetero_refine_job(prj, ex, "none", HeteroRefineSettings(references=tuple(refs), global_search=False))


def test_hetero_refine_without_poses_keeps_both_classes_from_a_fine_start(tmp_path, two_objects):
    """Without poses the global search scores at unit scale, so the references' scales decide who wins. With
    the second reference matched to the first's amplitudes between 2 and 1 x res_start_a only, res_start_a 8 A gave
    the object with the domain too little power at 16 A: class 2 emptied (share 0.00, accuracy 0.580 here; every one
    of 6 data seeds 0.58 - 0.65). Each reference is now scaled on the particles it wins (scales_by_members): both
    classes kept, measured 0.993 / share 0.42 (truth 0.42)."""
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    _, _, _, labels, t, A = two_objects
    prj, ex, refs = _two_object_project(tmp_path, two_objects, "hp8")
    st = HeteroRefineSettings(references=tuple(refs), n_iter=5, sharpen=False, local_res=False, diameter_a=120,
                              scratch="off", global_res_a=16.0, res_start_a=8.0)
    job = hetero_refine_job(prj, ex, "none", st)
    run_hetero_refine(prj, job, log=lambda *a, **k: None)
    p, lab, _, _ = _truth_rows(prj, prj.job(job.id), ex, labels, t, A)
    z = np.asarray(p["cls"], np.int64)
    share2, acc = float((z == 1).mean()), float((z == lab).mean())
    assert abs(share2 - float((lab == 1).mean())) < 0.05 and acc > 0.95, (share2, acc)


@pytest.mark.parametrize("fit_zero", [False, True])
def test_hetero_refine_without_poses_scales_with_the_search_band(tmp_path, two_objects, monkeypatch, fit_zero):
    """A global search whose band is shell 1 only (box 144 A, search at 100 A: box / res = 1.44) - the scale
    fit started at shell 2, found no frequency and returned 0: every reference zeroed, every class score tied. The
    first reference's scale is fitted on the search's shells and is positive. A fit that still gives 0 (fit_zero):
    the map as it is (scale 1), said in the log - never 0."""
    from celeris import jobs_hetero, jobs_report
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    seen, lines = [], []
    real = jobs_hetero.scale_without_poses

    def spy(*a, **k):
        seen.append(real(*a, **k))
        return seen[-1]
    monkeypatch.setattr(jobs_hetero, "scale_without_poses", spy)
    if fit_zero:
        monkeypatch.setattr(jobs_report, "_scale_to_data", lambda *a, **k: 0.0)
    prj, ex, refs = _two_object_project(tmp_path, two_objects, "hpres")
    st = HeteroRefineSettings(references=tuple(refs), n_iter=1, sharpen=False, local_res=False, diameter_a=120,
                              scratch="off", global_res_a=100.0)
    run_hetero_refine(prj, hetero_refine_job(prj, ex, "none", st),
                      log=lambda *a, **k: lines.append(" ".join(map(str, a))))
    assert len(seen) == 1 and np.isfinite(seen[0]) and seen[0] > 0, seen
    note = [x for x in lines if "gave no positive scale" in x]
    if not fit_zero:
        assert seen[0] != 1.0 and not note, (seen, note)
    else:
        assert seen[0] == 1.0 and note and "3 of 3" in note[0], (seen, note)


def test_a_global_search_coarser_than_the_box_is_refused(tmp_path, two_objects):
    """A global search at a resolution coarser than the particles' box (144 A here) reads no Fourier shell:
    refused when the job is made, the message naming the setting and the coarsest value it can take. HeteroRefine
    searches at max(global_res_a, 0.75 res_start_a) (with poses too when global_search is on); Refine3D at
    global_res_a, and a Refine3D from a map alone at res_start_a."""
    from celeris.jobs import HeteroRefineSettings, Refine3DSettings, hetero_refine_job, refine3d_job
    prj, ex, refs = _two_object_project(tmp_path, two_objects, "refuse")
    with pytest.raises(ValueError, match=r"global_res_a 200 A.*144 A box.*at most 144 A"):
        hetero_refine_job(prj, ex, "none", HeteroRefineSettings(references=tuple(refs), global_res_a=200.0))
    with pytest.raises(ValueError, match=r"res_start_a 300 A.*at most 192 A"):
        hetero_refine_job(prj, ex, "none", HeteroRefineSettings(references=tuple(refs), res_start_a=300.0))
    with pytest.raises(ValueError, match=r"global_res_a 200 A.*at most 144 A"):
        refine3d_job(prj, ex, "none", refs[0], Refine3DSettings(global_res_a=200.0))
    with pytest.raises(ValueError, match=r"res_start_a 200 A.*at most 144 A"):
        refine3d_job(prj, ex, "none", refs[0], Refine3DSettings(res_start_a=200.0))
    hetero_refine_job(prj, ex, "none", HeteroRefineSettings(references=tuple(refs), global_res_a=144.0))
    refine3d_job(prj, ex, "none", refs[0], Refine3DSettings(res_start_a=144.0, global_res_a=144.0))


def test_refine3d_from_a_map_scales_with_the_search_band(tmp_path, two_objects, monkeypatch):
    """A Refine3D from a map alone searches at res_start_a; at 100 A in the 144 A box its band is shell 1 only
    and the scale fit (shell 2 on) found no frequency: the start map came back multiplied by 0. The scale is fitted on
    the search's shells and is positive."""
    import torch
    from celeris import jobs_refine3d
    from celeris.jobs import Refine3DSettings, refine3d_job, run_refine3d
    maps = []
    real = jobs_refine3d._search_from_map

    def spy(*a, **k):
        out = real(*a, **k)
        maps.append(float(torch.as_tensor(out[2]).abs().max()))
        return out
    monkeypatch.setattr(jobs_refine3d, "_search_from_map", spy)
    prj, ex, refs = _two_object_project(tmp_path, two_objects, "r3")
    st = Refine3DSettings(n_iter=1, res_start_a=100.0, sharpen=False, local_res=False, diameter_a=120, scratch="off")
    run_refine3d(prj, refine3d_job(prj, ex, "none", refs[0], st), log=lambda *a, **k: None)
    assert len(maps) == 1 and maps[0] > 0, maps


def _posed_project(tmp_path, two_objects, name):
    """_two_object_project with the particles' true poses in the star (ImportParticles holds them: a poses job)."""
    import pandas as pd
    import torch
    from celeris import abinitio as ab
    from celeris.importmap import ImportMapSettings, import_map_job, run_import_map
    from celeris.importparticles import ImportParticlesSettings, import_job, run_import
    from celeris.project import Project
    from celeris.star import read_star, write_star
    d, star, maps, labels, t, A = two_objects
    blocks = read_star(star)
    parts = blocks["particles"].copy()
    rot, tilt, psi = (x.numpy() for x in ab.matrix_to_euler(torch.as_tensor(A)))
    parts["rlnAngleRot"], parts["rlnAngleTilt"], parts["rlnAnglePsi"] = rot, tilt, psi
    parts["rlnOriginXAngst"], parts["rlnOriginYAngst"] = -t[:, 0], -t[:, 1]
    posed = str(d / f"particles_posed_{name}.star")
    write_star(posed, dict(optics=blocks["optics"], particles=pd.DataFrame(parts)))
    prj = Project(str(tmp_path / name))
    j = import_job(prj, ImportParticlesSettings(path=posed, particle_a=120, invert="no", ctf="none", sym="C1"))
    run_import(prj, j, log=lambda *a, **k: None)
    ex = prj.job(prj.job(j.id).params["particles"])
    refs = []
    for p in maps:
        mj = import_map_job(prj, ImportMapSettings(path=p, apix=_APIX, resolution_a=8.0))
        run_import_map(prj, mj, log=lambda *a, **k: None)
        refs.append(str(mj.id))
    return prj, j, ex, refs


@pytest.mark.parametrize("n", [60, 300])
def test_hetero_refine_reports_final_classes_check(tmp_path, two_objects, n):
    """Test the stored verdict and class table at the input poses, including an undersized half set."""
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    from celeris.star import read_star, write_star

    d, star, maps, labels, t, A = two_objects
    blocks = read_star(star)
    blocks["particles"] = blocks["particles"].iloc[:n].copy()
    path = str(d / f"particles_{n}.star")
    write_star(path, blocks)
    subset = d, path, maps, labels[:n], t[:n], A[:n]
    prj, pj, ex, refs = _posed_project(tmp_path, subset, f"final_{n}")
    st = HeteroRefineSettings(references=(refs[0], refs[0]), start="classes", start_res_a=12., n_iter=1,
                              diameter_a=120, sharpen=False, local_res=False, scratch="off")
    job = hetero_refine_job(prj, ex, pj.id, st)
    run_hetero_refine(prj, job, log=lambda *a, **kw: None)
    s = prj.summary_of(job.id)
    assert s["final_classes"]["poses"] == "input" and s["particles"] == n
    check = s["reproducibility"]
    assert check["res_a"] == 12. and "split_reproduced" not in s
    assert not any("split is not in the data" in w for w in s["warnings"])
    if n == 60:
        assert check["reproduced"] is None and check["note"] in s["warnings"]
        assert all("reproducibility_r" not in r for r in s["class_table"])
    else:
        assert check["reproduced"] == 2, check
        assert {r["cls"]: r["reproducibility_r"] for r in s["class_table"]} == {
            p["cls"]: p["r"] for p in check["pairs"]}


def test_hetero_refine_keeps_maps_after_half_check_oom(tmp_path, two_objects, monkeypatch):
    """The final-class check is optional, even after the class maps and assignments are written."""
    from celeris import gpu, jobs_hetero as h

    def no_memory(*a, **kw):
        raise gpu.OutOfMemoryError("simulated half-set allocation failure")

    monkeypatch.setattr(h, "final_classes_check", no_memory)
    prj, pj, ex, refs = _posed_project(tmp_path, two_objects, "check_oom")
    st = h.HeteroRefineSettings(references=(refs[0], refs[0]), start="classes", start_res_a=12., n_iter=1,
                               diameter_a=120, sharpen=False, local_res=False, scratch="off")
    job = h.hetero_refine_job(prj, ex, pj.id, st)
    h.run_hetero_refine(prj, job, log=lambda *a, **kw: None)
    saved = prj.job(job.id)
    assert saved.status == "finished" and all(saved.find(f"class{k:02d}_map.mrc") for k in (1, 2))
    s = prj.summary_of(job.id)
    check = s["reproducibility"]
    assert check["reproduced"] is None and not check["pairs"]
    assert "GPU memory" in check["note"] and check["note"] in s["warnings"]
    assert not any("split is not in the data" in w for w in s["warnings"])


def test_the_box_refusal_applies_only_when_a_global_search_runs(tmp_path, two_objects):
    """The coarse-search refusal is for searches that run: a posed Refine3D with global_iters 0 and
    search_new off (a stale global_res_a 200 A on the 144 A box), a posed HeteroRefine whose classes start from a 3D
    classification (no global search: start classes, and auto with one reference twice), and a posed HeteroRefine with
    global_search off are made; the same settings with the search on are refused."""
    from celeris.jobs import HeteroRefineSettings, Refine3DSettings, hetero_refine_job, refine3d_job
    prj, pj, ex, refs = _posed_project(tmp_path, two_objects, "refuse_posed")
    refine3d_job(prj, ex, pj.id, refs[0], Refine3DSettings(global_res_a=200.0))
    with pytest.raises(ValueError, match=r"global_res_a 200 A"):
        refine3d_job(prj, ex, pj.id, refs[0], Refine3DSettings(global_res_a=200.0, global_iters=2))
    with pytest.raises(ValueError, match=r"global_res_a 200 A"):
        refine3d_job(prj, ex, pj.id, refs[0], Refine3DSettings(global_res_a=200.0, search_new=True))
    hetero_refine_job(prj, ex, pj.id, HeteroRefineSettings(references=(refs[0], refs[0]), start="classes",
                                                           global_res_a=200.0))
    hetero_refine_job(prj, ex, pj.id, HeteroRefineSettings(references=(refs[0], refs[0]), global_res_a=200.0))
    hetero_refine_job(prj, ex, pj.id, HeteroRefineSettings(references=tuple(refs), global_search=False,
                                                           global_res_a=200.0))
    with pytest.raises(ValueError, match=r"global_res_a 200 A"):
        hetero_refine_job(prj, ex, pj.id, HeteroRefineSettings(references=tuple(refs), global_res_a=200.0))
    with pytest.raises(ValueError, match=r"global_res_a 200 A"):      # (auto: the search finds the new particles)
        hetero_refine_job(prj, ex, pj.id, HeteroRefineSettings(references=(refs[0], refs[0]), global_res_a=200.0,
                                                               search_new=True))


@pytest.mark.parametrize("res_start", [100.0, 150.0])
def test_posed_hetero_refine_scales_with_the_search_band(tmp_path, two_objects, monkeypatch, res_start):
    """A posed HeteroRefine fitted its first reference's scale from shell 2 on: at res_start_a 100 A
    in the 144 A box (box / res = 1.44) that band holds no frequency and the fit gave 0 - every reference zeroed. It is
    fitted again from shell 1 (as Refine3D's start, refinecore.scale_start; never 0). At 150 A no shell is in either band
    (the scale fit's nor the amplitude match's, 0.48 - 0.96): the scales are kept and the log says so - no NaN."""
    from celeris import jobs_hetero
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    seen, lines = [], []
    real = jobs_hetero._amplitude

    def spy(vol, *a, **k):
        seen.append(float(vol.abs().max()))
        return real(vol, *a, **k)
    monkeypatch.setattr(jobs_hetero, "_amplitude", spy)
    prj, pj, ex, refs = _posed_project(tmp_path, two_objects, f"hposed{res_start:g}")
    st = HeteroRefineSettings(references=tuple(refs), n_iter=1, sharpen=False, local_res=False, diameter_a=120,
                              scratch="off", global_search=False, res_start_a=res_start)
    run_hetero_refine(prj, hetero_refine_job(prj, ex, pj.id, st), log=lambda *a, **k: lines.append(" ".join(map(str, a))))
    assert seen and np.isfinite(seen[0]) and seen[0] > 0, seen
    if res_start == 150.0:
        assert any("had no frequency" in x and "scale kept" in x for x in lines), lines
        assert any("amplitude" in x and "kept" in x for x in lines), lines


def test_amplitude_match_keeps_the_scale_without_a_band_or_power():
    """The start maps' amplitude match between 2 and 1 x res_start_a: a band holding no voxel (a
    16 A box at res_start_a 20) or a first reference with no power there kept nothing finite - NaN or 0 references.
    The maps are then left as they are, and the log says so."""
    import torch
    from celeris.jobs_hetero import match_amplitudes
    g = torch.Generator().manual_seed(0)
    v = [torch.randn(16, 16, 16, generator=g), 3.0 * torch.randn(16, 16, 16, generator=g)]
    lines = []
    out = match_amplitudes([x.clone() for x in v], 0, 16.0, 20.0, lines.append)      # (band 0.4 - 0.8: no voxel)
    assert all(torch.equal(a, b) for a, b in zip(out, v)) and lines and "kept" in lines[0], lines
    lines.clear()
    out = match_amplitudes([torch.zeros(16, 16, 16), v[1].clone()], 0, 48.0, 12.0, lines.append)
    assert torch.equal(out[1], v[1]) and lines and "kept" in lines[0], lines
    lines.clear()
    out = match_amplitudes([x.clone() for x in v], 0, 48.0, 12.0, lines.append)      # (an ordinary band: matched)
    assert not lines and torch.isfinite(out[1]).all() and 0.2 < float(out[1].std() / v[1].std()) < 0.5


def test_a_search_coarser_than_the_box_runs_at_half_the_box(tmp_path, two_objects, monkeypatch):
    """What only the run knows is not refused when the job is made: a search setting of a job made before
    its particles' box was known (a workflow, a Live round; here particles_box_a None), or a start resolution taken
    from the reference (30 A for a map alone, in a box under 30 A). Such a search read no Fourier shell. At run time a
    search coarser than the box (144 A here) runs at box / 2 (72 A: shells 1 - 2), said in the log and the job's
    warnings: Refine3D from a map alone (its start search at res_start_a), posed Refine3D with global_iters,
    HeteroRefine without poses."""
    from celeris import abinitio as ab
    from celeris import jobs_hetero, jobs_refine3d, refinecore
    from celeris.jobs import (HeteroRefineSettings, Refine3DSettings, hetero_refine_job, refine3d_job,
                              run_hetero_refine, run_refine3d)
    res = {}
    real_map, real_rp, real_gs = jobs_refine3d._search_from_map, ab.refine_particles, ab.global_search

    def spy_map(clf, idx, t, vol, b, res0, *a, **k):
        res.setdefault("map", []).append(float(res0))
        return real_map(clf, idx, t, vol, b, res0, *a, **k)

    def spy_rp(*a, **k):
        res.setdefault("rp", []).append(float(k.get("global_res", 0.0)))
        return real_rp(*a, **k)

    def spy_gs(*a, **k):
        res.setdefault("gs", []).append(float(a[6] if len(a) > 6 else k["res_a"]))
        return real_gs(*a, **k)
    monkeypatch.setattr(jobs_refine3d, "_search_from_map", spy_map)
    monkeypatch.setattr(ab, "refine_particles", spy_rp)
    monkeypatch.setattr(ab, "global_search", spy_gs)
    quiet = dict(sharpen=False, local_res=False, diameter_a=120, scratch="off")
    monkeypatch.setattr(refinecore, "particles_box_a", lambda *a, **k: None)     # (the box not known when made)
    prj, ex, refs = _two_object_project(tmp_path, two_objects, "runtime")
    summ = run_refine3d(prj, refine3d_job(prj, ex, "none", refs[0], Refine3DSettings(n_iter=1, res_start_a=200.0,
                                                                                    **quiet)),
                        log=lambda *a, **k: None)
    assert res["map"] and max(res["map"]) <= 72.0 + 1e-6, res
    assert any("coarser than the particles' 144 A box" in w for w in summ.get("warnings", [])), summ.get("warnings")
    prj2, q, ex2, refs2 = _posed_project(tmp_path, two_objects, "runtime_posed")
    res.clear()
    summ = run_refine3d(prj2, refine3d_job(prj2, ex2, q, refs2[0], Refine3DSettings(n_iter=1, global_iters=1,
                                                                                   global_res_a=200.0, **quiet)),
                        log=lambda *a, **k: None)
    assert res["rp"] and max(res["rp"]) <= 72.0 + 1e-6, res
    assert any("global_res_a 200 A is coarser" in w for w in summ.get("warnings", [])), summ.get("warnings")
    res.clear()
    summ = run_hetero_refine(prj, hetero_refine_job(prj, ex, "none", HeteroRefineSettings(
        references=tuple(refs), n_iter=1, global_res_a=200.0, **quiet)), log=lambda *a, **k: None)
    assert res["gs"] and max(res["gs"]) <= 72.0 + 1e-6, res
    assert any("global_res_a 200 A is coarser" in w for w in summ.get("warnings", [])), summ.get("warnings")


def test_posed_refine3d_start_scale_reads_shell_one(tmp_path, two_objects, monkeypatch):
    """A posed Refine3D scales its start map to the particles at their poses to max(res0, 10) A
    (refinecore.scale_start). From shell 2 that band holds nothing once res0 passes half the box (a 30 A start from an
    external map in a box under 60 A; here res_start_a 100 in the 144 A box): scale 0, the start map zeroed. Such a fit
    is made again from shell 1 (jobs_report.search_scale, sign kept), else the map keeps its scale."""
    from celeris import refinecore
    from celeris.jobs import Refine3DSettings, refine3d_job, run_refine3d
    seen = []
    real = refinecore.scale_start

    def spy(*a, **k):
        out = real(*a, **k)
        seen.append(out[2])
        return out
    monkeypatch.setattr(refinecore, "scale_start", spy)
    prj, q, ex, refs = _posed_project(tmp_path, two_objects, "posed_scale3d")
    run_refine3d(prj, refine3d_job(prj, ex, q, refs[0], Refine3DSettings(n_iter=1, res_start_a=100.0, sharpen=False,
                                                                        local_res=False, diameter_a=120, scratch="off")),
                 log=lambda *a, **k: None)
    assert seen and all(np.isfinite(x) and x > 0 for x in seen), seen


@pytest.mark.parametrize("second", ["copy", "decoy"])
def test_no_pose_references_that_follow_another_keep_its_scale(tmp_path, two_objects, monkeypatch, second):
    """Without poses each reference is rescaled on the particles it wins (scales_by_members). Two copies of
    one map tie on every particle: all went to the first, the second kept its scale, and in round 2 the two - now
    differing by scale only - split the particles by contrast, their scales moving apart. A copy takes its map's
    shared fit, and a decoy (made from the first map, matched to its amplitude) its parent's factor."""
    from celeris import jobs_hetero
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    totals = []
    real = jobs_hetero.scales_by_members

    def spy(*a, **k):
        totals.append(real(*a, **k))
        return totals[-1]
    monkeypatch.setattr(jobs_hetero, "scales_by_members", spy)
    prj, ex, refs = _two_object_project(tmp_path, two_objects, f"follow_{second}")
    st = HeteroRefineSettings(references=(refs[0], refs[0] if second == "copy" else "decoy"), n_iter=1, sharpen=False,
                              local_res=False, diameter_a=120, scratch="off", global_res_a=16.0, res_start_a=12.0)
    run_hetero_refine(prj, hetero_refine_job(prj, ex, "none", st), log=lambda *a, **k: None)
    assert len(totals) == 1 and totals[0][0] != 1.0 and totals[0][1] == totals[0][0], totals


@pytest.fixture
def small_class_reference(tmp_path):
    import pandas as pd
    import torch
    from celeris import abinitio as ab
    from celeris.importparticles import ImportParticlesSettings, import_job, run_import
    from celeris.project import Project
    from celeris.star import write_star

    b, apix, n = 20, 2.0, 40
    r = torch.arange(b) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    density = torch.exp(-(x.square() + y.square() + z.square()) / 12)
    density += 0.7 * torch.exp(-((x - 4).square() + (y + 1).square() + z.square()) / 6)
    v = ab.Volume(b, torch.device("cpu"))
    v.set_real(density)
    g = torch.Generator().manual_seed(1)
    angles = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rand(n, generator=g) * 180,
                                torch.rand(n, generator=g) * 360)
    img = torch.fft.irfft2(v.project(angles), s=(b, b), norm="forward")
    img[n // 2:] *= 3
    img += 0.03 * img.std() * torch.randn(img.shape, generator=g)
    _write_mrc(tmp_path / "particles.mrcs", img, apix)
    particles = pd.DataFrame(dict(rlnImageName=[f"{i + 1:06d}@particles.mrcs" for i in range(n)],
                                  rlnMicrographName="mic.mrc", rlnOpticsGroup=1,
                                  rlnCoordinateX=100.0 + 50.0 * np.arange(n), rlnCoordinateY=100.0))
    optics = pd.DataFrame([dict(rlnOpticsGroupName="opticsGroup1", rlnOpticsGroup=1, rlnVoltage=300.0,
                               rlnSphericalAberration=2.7, rlnAmplitudeContrast=0.1, rlnImagePixelSize=apix,
                               rlnImageSize=b, rlnImageDimensionality=2, rlnMicrographPixelSize=1.0)])
    star = str(tmp_path / "particles.star")
    write_star(star, dict(optics=optics, particles=particles))
    prj = Project(str(tmp_path / "project"))
    job = import_job(prj, ImportParticlesSettings(path=star, particle_a=30, invert="no", ctf="none"))
    run_import(prj, job, log=lambda *a, **k: None)
    ex = prj.job(prj.job(job.id).params["particles"])
    ref = prj.new_job("Class3D", dict(n_classes=2), [ex], "classes")
    _write_mrc(ref.out("class01_map_nomask.mrc"), density, apix)
    _write_mrc(ref.out("class02_map_nomask.mrc"), density.flip((2,)), apix)
    return prj, ex, ref


def test_no_pose_class_reference_aliases_share_fit_and_get_independent_starts(small_class_reference, monkeypatch):
    import torch
    from celeris import abinitio as ab, jobs_hetero as hetero

    class Initialised(Exception):
        pass

    fitted, starts = [], []
    fit = hetero.scales_by_members

    def observe_fit(*args, **kwargs):
        factors = fit(*args, **kwargs)
        fitted.extend(factors)
        return factors

    def stop_at_refinement(clf, idx, orientations, shifts, refs, **kwargs):
        starts.extend(refs)
        raise Initialised

    monkeypatch.setattr(hetero, "scales_by_members", observe_fit)
    monkeypatch.setattr(ab, "refine_particles", stop_at_refinement)
    prj, ex, ref = small_class_reference
    s = hetero.HeteroRefineSettings(references=(str(ref.id), f"{ref.name}:1"), diameter_a=30,
                                    res_start_a=24, global_res_a=20, scratch="off")
    with pytest.raises(Initialised):
        hetero.run_hetero_refine(prj, hetero.hetero_refine_job(prj, ex, "none", s), log=lambda *a, **k: None)
    assert fitted[0] == fitted[1]
    assert not torch.allclose(starts[0], starts[1])


def test_no_pose_hetero_focus_uses_one_frame_for_mixed_references(small_class_reference, tmp_path, monkeypatch):
    import torch
    from celeris import abinitio as ab, jobs_hetero as hetero

    prj, ex, _ = small_class_reference
    n, apix = 20, 2.0
    axis = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    region = torch.exp(-(z.square() + y.square() + x.square()) / 8)
    consensus = torch.exp(-(z.square() + y.square() + (x - 4).square()) / 8)
    full = prj.new_job("Refine3D", {}, [ex], "consensus")
    prj.write_mrc(full.out("map_nomask.mrc"), consensus.numpy(), apix)
    prj.set_status(full, "finished", {})
    crop = prj.new_job("Refine3D", {}, [ex], "region")
    prj.write_mrc(crop.out("map_nomask.mrc"), region[4:-4, 4:-4, 4:-4].numpy(), apix, origin_a=(16, 8, 8))
    prj.set_status(crop, "finished", dict(frame=dict(kind="region", centre_a=[8, 0, 0],
                                                    world_centre_a=[28, 20, 20], of=full.name)))
    focus = str(tmp_path / "focus.mrc")
    _write_mrc(focus, consensus, apix)

    class Started(Exception):
        pass

    def check_masks(clf, idx, orientations, shifts, refs, **kwargs):
        mask = kwargs["focus"]
        peak = mask.shape[-1] // 2 + 4
        assert int(mask.amax(dim=(0, 1)).argmax()) == peak
        for start in refs:
            assert int(start.abs().amax(dim=(0, 1)).argmax()) == pytest.approx(peak, abs=1)
        raise Started

    monkeypatch.setattr(ab, "refine_particles", check_masks)
    s = hetero.HeteroRefineSettings(references=(str(crop.id), str(full.id)), focus_mask=focus, diameter_a=30,
                                    res_start_a=24, global_res_a=20, scratch="off")
    with pytest.raises(Started):
        hetero.run_hetero_refine(prj, hetero.hetero_refine_job(prj, ex, "none", s), log=lambda *a: None)


def test_no_pose_symmetry_centring_updates_the_written_region_origin(small_class_reference, monkeypatch):
    import torch
    from celeris import jobs_refine3d as refine, symalign

    prj, ex, _ = small_class_reference
    n, apix = 20, 2.0
    axis = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    density = torch.exp(-((x - 3).square() + (y - 2).square() + z.square()) / 5)
    density += torch.exp(-((x - 3).square() + (y + 2).square() + z.square()) / 5)
    crop = prj.new_job("Refine3D", {}, [ex], "region")
    prj.write_mrc(crop.out("map_nomask.mrc"), density.numpy(), apix, origin_a=(8, 0, 0))
    prj.set_status(crop, "finished", dict(frame=dict(kind="region", centre_a=[8, 0, 0], world_centre_a=[28, 20, 20])))
    # Isolate the file-origin update from estimation error in the symmetry search.
    monkeypatch.setattr(symalign, "symmetry_centre", lambda *a, **k: (torch.tensor([6., 0., 0.]), {"moved": True}))
    s = refine.Refine3DSettings(n_iter=1, sym="C2", res_start_a=20, global_iters=1, sharpen=False,
                                  local_res=False, diameter_a=30, scratch="off")
    job = refine.refine3d_job(prj, ex, "none", crop, s)
    summary = refine.run_refine3d(prj, job, log=lambda *a: None)
    assert refine.map_centre_a(job.find("map.mrc")) == pytest.approx([34, 20, 20])
    assert summary["frame"]["centre_a"] == pytest.approx([14, 0, 0])


def test_no_pose_first_fit_reaches_followers_when_amplitude_band_is_empty(small_class_reference, monkeypatch):
    import torch
    from celeris import jobs_hetero as hetero

    class Matched(Exception):
        pass

    decoys, fits, matched = [], [], []
    make_decoy, scale, match = hetero.decoy_map, hetero.scale_without_poses, hetero.match_amplitudes

    def observe_decoy(*args, **kwargs):
        decoys.append(make_decoy(*args, **kwargs))
        return decoys[-1]

    def observe_scale(*args, **kwargs):
        fits.append(scale(*args, **kwargs))
        return fits[-1]

    def stop_after_matching(*args, **kwargs):
        matched.extend(match(*args, **kwargs))
        raise Matched

    monkeypatch.setattr(hetero, "decoy_map", observe_decoy)
    monkeypatch.setattr(hetero, "scale_without_poses", observe_scale)
    monkeypatch.setattr(hetero, "match_amplitudes", stop_after_matching)
    prj, ex, ref = small_class_reference
    refs = ("decoy", str(ref.id), str(ref.id), f"{ref.id}:2")
    s = hetero.HeteroRefineSettings(references=refs, diameter_a=30, res_start_a=48, scratch="off")
    with pytest.raises(Matched):
        hetero.run_hetero_refine(prj, hetero.hetero_refine_job(prj, ex, "none", s), log=lambda *a, **k: None)
    assert fits[0] != pytest.approx(1)
    torch.testing.assert_close(matched[0], decoys[0] * fits[0])
    torch.testing.assert_close(matched[2], matched[1])
    torch.testing.assert_close(matched[3], matched[1].flip((2,)) / fits[0])


def test_posed_hetero_refine_fits_its_start_scale_as_refine3d(tmp_path, two_objects, monkeypatch):
    """A posed HeteroRefine scales its first reference as Refine3D's start (refinecore.scale_start): from
    shell 2 to max(res_start_a, 10) A, from shell 1 only when that band holds nothing."""
    from celeris import jobs as J
    from celeris import jobs_report
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    k_lo = []
    real = jobs_report._scale_to_data

    def spy(*a, **k):
        k_lo.append(k.get("k_lo", 2.0))
        return real(*a, **k)
    for mod_ in (J, jobs_report):
        monkeypatch.setattr(mod_, "_scale_to_data", spy)
    prj, q, ex, refs = _posed_project(tmp_path, two_objects, "posed_k2")
    st = HeteroRefineSettings(references=tuple(refs), n_iter=1, sharpen=False, local_res=False, diameter_a=120,
                              scratch="off", global_search=False, res_start_a=12.0)
    run_hetero_refine(prj, hetero_refine_job(prj, ex, q, st), log=lambda *a, **k: None)
    assert k_lo and k_lo[0] == 2.0, k_lo


def test_search_new_and_helical_trials_search_no_coarser_than_the_box(tmp_path, two_objects, monkeypatch):
    """The particles without a pose (search_new) are searched at max(res0, global_res_a): with res_start_a
    200 A on the 144 A box (not refused with poses) that search read no shell; and a helical Refine3D's candidate
    trials took global_res_a as set. Both run at box / 2 (72 A) at most."""
    import numpy as _np
    from celeris import jobs_refine3d, refinecore
    from celeris.jobs import Refine3DSettings, refine3d_job, run_refine3d
    res = []
    real_map, real_load = jobs_refine3d._search_from_map, refinecore.load

    def spy_map(clf, idx, t, vol, b, res0, *a, **k):
        res.append(float(res0))
        return real_map(clf, idx, t, vol, b, res0, *a, **k)

    def load_some_new(*a, **k):
        L = real_load(*a, **k)
        if k.get("search_new"):
            L.new = _np.zeros(len(L.img), bool)
            L.new[::5] = True          # (a fifth of the particles as if selected since)
        return L
    monkeypatch.setattr(jobs_refine3d, "_search_from_map", spy_map)
    monkeypatch.setattr(refinecore, "load", load_some_new)
    quiet = dict(sharpen=False, local_res=False, diameter_a=120, scratch="off")
    prj, q, ex, refs = _posed_project(tmp_path, two_objects, "search_new_box")
    summ = run_refine3d(prj, refine3d_job(prj, ex, q, refs[0], Refine3DSettings(n_iter=1, search_new=True,
                                                                               res_start_a=200.0, **quiet)),
                        log=lambda *a, **k: None)
    assert res and max(res) <= 72.0 + 1e-6, res
    assert any("coarser than the particles' 144 A box" in w for w in summ.get("warnings", [])), summ.get("warnings")

    class Stop(Exception):
        pass
    seen = []

    def trials(project, pj, src, img, clf, s, *a, **k):
        seen.append(float(s.global_res_a))
        raise Stop
    monkeypatch.setattr(jobs_refine3d, "_helical_trials", trials)
    monkeypatch.setattr(refinecore, "particles_box_a", lambda *a, **k: None)     # (the box not known when made)
    prj2, ex2, _ = _two_object_project(tmp_path, two_objects, "helical_trials_box")
    st = Refine3DSettings(n_iter=10, helical_rise_a=4.75, helical_twist_deg=-1.1, helical_start="cylinder",
                          helical_candidates="4.75 / -1.1; 9.5 / -2.2", global_res_a=200.0, **quiet)
    with pytest.raises(Stop):
        run_refine3d(prj2, refine3d_job(prj2, ex2, "none", "none", st), log=lambda *a, **k: None)
    assert seen and seen[0] <= 72.0 + 1e-6, seen


@pytest.mark.parametrize("init", ["random", "variability"])
def test_class3d_places_focus_on_pose_grid_when_reference_is_unused(tmp_path, monkeypatch, init):
    from types import SimpleNamespace

    import torch

    from celeris import abinitio as ab, class3d as c3, jobs
    from celeris.project import Project

    project = Project(str(tmp_path / "project"))
    poses_job = project.new_job("ImportMap", {}, [], "poses")
    reference = project.new_job("ImportMap", {}, [], "reference")
    box = 32
    mask = np.zeros((box,) * 3, dtype=np.float32)
    mask[16, 16, 16] = 1
    project.write_mrc(poses_job.out("map.mrc"), mask, 1.0, origin_a=(-16, -16, -16))
    project.write_mrc(reference.out("map.mrc"), mask, 1.0, origin_a=(-8, -16, -16))
    path = str(tmp_path / "focus.mrc")
    project.write_mrc(path, mask, 1.0, origin_a=(-16, -16, -16))
    settings = c3.Class3DSettings(init=init, subtract=False, mask=path)
    job = c3.class3d_job(project, poses_job, poses_job, reference, settings)
    poses = {k: np.zeros(2, np.float32) for k in ("rot", "tilt", "psi")}
    source = SimpleNamespace(N=2, apix=1.0, parts={})
    loaded = (source, poses, np.zeros((2, 2)), None, 0, None, np.arange(2))

    def posed_particles(*args, **kwargs):
        return loaded

    posed_particles.half_history = None
    monkeypatch.setattr(jobs, "_posed_particles", posed_particles)
    clf = SimpleNamespace(dev=torch.device("cpu"), box_a=float(box), N=2)
    monkeypatch.setattr(jobs, "session_3d", lambda *a, **kw: (None, clf, None))
    monkeypatch.setattr(ab, "working_box", lambda *a, **kw: box)

    class FocusLoaded(Exception):
        pass

    def classify(*args, focus, **kwargs):
        assert np.unravel_index(int(focus.argmax()), focus.shape) == (16, 16, 16)
        raise FocusLoaded

    monkeypatch.setattr(c3, "classify", classify)
    with pytest.raises(FocusLoaded):
        c3.run_class3d(project, job, log=lambda _: None)


def _recentred_case(small_class_reference, tmp_path, monkeypatch, c_a=20.0):
    """No poses on a re-centring Subtract's images (40 A box, region c_a A along x from the consensus centre), two
    starts cropped in region frames at c_a and c_a + 2 A, a fixed solvent mask made on the consensus grid."""
    import torch
    from celeris import jobs_hetero as hetero

    prj, ex, _ = small_class_reference
    n, apix = 20, 2.0
    axis = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    blob = torch.exp(-(z.square() + y.square() + x.square()) / 6)
    sub = prj.new_job("Subtract", {}, [ex], "region")
    prj.set_status(sub, "finished", dict(recentred=True, mask_centre_a=[c_a, 0.0, 0.0]))
    refs = []
    for k, dc in enumerate((0.0, 2.0)):
        j = prj.new_job("Refine3D", {}, [ex], f"crop{k}")
        prj.write_mrc(j.out("map_nomask.mrc"), blob.numpy(), apix, origin_a=(c_a + dc, 0, 0))
        prj.set_status(j, "finished", dict(frame=dict(kind="region", centre_a=[c_a + dc, 0, 0],
                                                      world_centre_a=[c_a + dc + 20, 20, 20])))
        refs.append(j)
    N = 2 * n
    ax2 = torch.arange(N) - N // 2
    Z, Y, X = torch.meshgrid(ax2, ax2, ax2, indexing="ij")
    mask = ((Z.square() + Y.square() + (X - round(c_a / apix)).square()) <= 36).float()
    mpath = str(tmp_path / "solvent.mrc")
    _write_mrc(mpath, mask, apix)
    monkeypatch.setattr(hetero, "_image_source", lambda project, pj: sub)
    s = hetero.HeteroRefineSettings(references=tuple(str(j.id) for j in refs), mask=mpath, diameter_a=30,
                                    res_start_a=24, global_res_a=20, scratch="off")
    return prj, ex, s


def test_no_pose_hetero_on_recentred_images_places_starts_and_mask_in_their_region(small_class_reference, tmp_path,
                                                                                    monkeypatch):
    """The re-centred images hold the region at their box centre: both starts (cropped at +20 / +22 A) and the
    solvent mask go there - cut about the consensus centre both starts were zero."""
    import torch
    from celeris import abinitio as ab, jobs_hetero as hetero

    prj, ex, s = _recentred_case(small_class_reference, tmp_path, monkeypatch)

    class Started(Exception):
        pass

    def check(clf, idx, orientations, shifts, refs, **kwargs):
        mask = kwargs["solvent_mask"]
        c = mask.shape[-1] // 2
        prof_m = mask.sum(dim=(0, 1))
        assert float(mask.sum()) > 0
        assert float((prof_m * torch.arange(len(prof_m))).sum() / prof_m.sum()) == pytest.approx(c, abs=0.6)
        for k, start in enumerate(refs):
            prof = start.abs().amax(dim=(0, 1))
            assert float(prof.max()) > 0
            assert int(prof.argmax()) == pytest.approx(c + k, abs=1)
        raise Started

    monkeypatch.setattr(ab, "refine_particles", check)
    with pytest.raises(Started):
        hetero.run_hetero_refine(prj, hetero.hetero_refine_job(prj, ex, "none", s), log=lambda *a: None)


def test_no_pose_hetero_on_recentred_images_runs_with_a_focus_mask(small_class_reference, tmp_path, monkeypatch):
    """A focus mask on re-centred images without poses is placed in their region (not refused as with poses)."""
    import torch
    from celeris import abinitio as ab, jobs_hetero as hetero

    prj, ex, s = _recentred_case(small_class_reference, tmp_path, monkeypatch)
    s.focus_mask, s.mask = s.mask, "auto"

    class Started(Exception):
        pass

    def check(clf, idx, orientations, shifts, refs, **kwargs):
        fm = kwargs["focus"]
        prof = fm.sum(dim=(0, 1))
        assert float(fm.sum()) > 0
        assert float((prof * torch.arange(len(prof))).sum() / prof.sum()) == pytest.approx(fm.shape[-1] // 2, abs=0.6)
        raise Started

    monkeypatch.setattr(ab, "refine_particles", check)
    with pytest.raises(Started):
        hetero.run_hetero_refine(prj, hetero.hetero_refine_job(prj, ex, "none", s), log=lambda *a: None)


def test_region_record_puts_class_maps_back_in_their_region(small_class_reference, tmp_path):
    """The job's summary records the images' region and a class map written about the box centre is then read with
    that frame: placed again in the same region it comes back at the box centre."""
    import torch
    from celeris import frames, jobs_hetero as hetero
    from celeris.subtract import RecentredFrame

    prj, ex, _ = small_class_reference
    n, apix = 20, 2.0
    axis = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    blob = torch.exp(-(z.square() + y.square() + x.square()) / 6)
    job = prj.new_job("HeteroRefine", {}, [ex], "region")
    prj.write_mrc(job.out("class01_map_nomask.mrc"), blob.numpy(), apix)
    rf = RecentredFrame((22.0, 0.0, 0.0), apix, n)
    rf.consensus_job = None
    summ = {}
    hetero.region_record(prj, job, summ, rf, log=lambda *a: None)
    prj.set_status(job, "finished", summ)
    fr = frames.frame_of(prj, job)
    assert fr and fr["centre_a"] == pytest.approx([22.0, 0.0, 0.0])
    back = rf.map(blob, apix, frame=fr)
    assert int(back.abs().amax(dim=(0, 1)).argmax()) == n // 2 and float(back.max()) > 0.9


def test_blank_start_refuses_only_an_unusable_start():
    """Refused: a placed start that is all zero, constant or non-finite. Only warned: one whose RMS is under 1e-6 of
    its map's (a compact negative feature at -2e-6 in a crop whose map is strong elsewhere). Not refused: a crop whose
    map has one strong voxel outside it, a small signed map."""
    import torch
    from celeris import jobs_hetero as hetero
    full = torch.zeros(40, 40, 40)
    full[15:25, 15:25, 15:25] = 1.0
    for bad_ in (torch.zeros(20, 20, 20), torch.full((20, 20, 20), 0.3)):
        with pytest.raises(ValueError, match="holds none of its density"):
            hetero.blank_start(bad_, full, "map", 20, 2.0)
    bad = full[10:30, 10:30, 10:30].clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        hetero.blank_start(bad, full, "map", 20, 2.0)
    spiked = full.clone()
    spiked[0, 0, 0] = 1e3                                    # one strong voxel outside the crop
    hetero.blank_start(spiked[10:30, 10:30, 10:30], spiked, "map", 20, 2.0)
    signed = 1e-4 * torch.randn(20, 20, 20, generator=torch.Generator().manual_seed(0))
    hetero.blank_start(signed, signed, "map", 20, 2.0)
    weak = torch.zeros(20, 20, 20)
    weak[9:11, 9:11, 9:11] = -2e-6                           # a compact negative feature, strong density outside
    lines = []
    hetero.blank_start(weak, full * 1e3, "map", 20, 2.0, log=lines.append)
    assert lines and "warning" in lines[0]


def test_a_fixed_mask_with_no_overlap_is_refused():
    """A fixed solvent / focus mask whose weights are zero over every voxel with start density is refused; a soft
    mask with tiny weights there is not."""
    import torch
    from celeris import jobs_hetero as hetero
    st = torch.zeros(20, 20, 20)
    st[8:12, 8:12, 8:12] = 1.0
    with pytest.raises(ValueError, match="covers none"):
        hetero.mask_overlap_refusal([st, st], torch.zeros(20, 20, 20), ["a", "b"])
    off = torch.zeros(20, 20, 20)
    off[0:3, 0:3, 0:3] = 1.0
    with pytest.raises(ValueError, match="covers none"):
        hetero.mask_overlap_refusal([st], [off], ["a"])
    hetero.mask_overlap_refusal([st], torch.full((20, 20, 20), 1e-9), ["a"])
    hetero.mask_overlap_refusal([st], None, ["a"])
    hetero.mask_overlap_refusal([st], "auto", ["a"])


def test_region_maps_are_stamped_against_the_map_subtract_used(small_class_reference, monkeypatch):
    """Subtract at a LocalRefine's poses subtracts the whole particle's map (60^3 at 2 A/px here), not the LocalRefine's
    100^3 region map: the class maps' header origin is measured on the 60^3 map (on the 100^3 map it was 40 A off)."""
    import mrcfile
    import torch
    from celeris import jobs_hetero as hetero

    prj, ex, _ = small_class_reference
    apix, c_a = 2.0, 22.0
    cons = prj.new_job("Refine3D", {}, [ex], "consensus")
    prj.write_mrc(cons.out("map.mrc"), np.zeros((60,) * 3, np.float32), apix)
    prj.set_status(cons, "finished", {})
    lr = prj.new_job("LocalRefine", dict(poses=cons.id), [ex], "local")
    prj.write_mrc(lr.out("map.mrc"), np.zeros((100,) * 3, np.float32), apix)
    prj.set_status(lr, "finished", {})
    sub = prj.new_job("Subtract", dict(poses=lr.id), [ex], "region")
    prj.set_status(sub, "finished", dict(recentred=True, mask_centre_a=[c_a, 0.0, 0.0], map=cons.name))
    monkeypatch.setattr(hetero, "_image_source", lambda project, pj: sub)
    rf = hetero.images_region(prj, ex, apix, 20)
    assert rf.consensus_job.id == cons.id
    job = prj.new_job("HeteroRefine", {}, [ex], "classes")
    prj.write_mrc(job.out("class01_map_nomask.mrc"), torch.zeros(20, 20, 20).numpy(), apix)
    summ = {}
    hetero.region_record(prj, job, summ, rf, log=lambda *a: None)
    with mrcfile.open(job.find("class01_map_nomask.mrc"), header_only=True) as m:
        o = (float(m.header.origin.x), float(m.header.origin.y), float(m.header.origin.z))
    assert o == pytest.approx((30 * apix + c_a - 10 * apix, 30 * apix - 10 * apix, 30 * apix - 10 * apix))
    prj.set_status(sub, "finished", dict(recentred=True, mask_centre_a=[c_a, 0.0, 0.0]))     # (no map recorded:
    assert hetero.images_region(prj, ex, apix, 20).consensus_job.id == cons.id               # whole_map_job)


def test_hetero_refine_records_ref_denmod_of_its_class_refinements(tmp_path, two_objects, monkeypatch):
    """ref_denmod in HeteroRefine's per-class refinements (class_refine_iters): every application goes into the summary
    labelled by its class, and a job made before the within-half estimator (settings version 6) says so in its summary
    (refdenmod.old_job_note)."""
    from celeris import jobs_hetero
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    monkeypatch.setattr(jobs_hetero, "CLASS_REFINE_MIN", 40)
    prj, ex, refs = _two_object_project(tmp_path, two_objects, "hr")
    st = HeteroRefineSettings(references=tuple(refs), n_iter=3, sharpen=False, local_res=False, diameter_a=120,
                              scratch="off", global_res_a=16.0, res_start_a=12.0, class_refine_iters=2,
                              ref_denmod=True, ref_denmod_from_a=30.0)
    job = hetero_refine_job(prj, ex, "none", st)
    prj.update_params(job, settings_version=6)              # (made before the within-half estimator)
    summ = run_hetero_refine(prj, prj.job(job.id), log=lambda *a, **k: None)
    assert summ.get("class_refinement"), summ.get("class_refinement")
    recs = summ.get("ref_denmod") or []
    assert recs and all(r.get("cls") in (1, 2) and r["estimator"] == "within-half (fscadd)" for r in recs), recs
    assert any(h.get("applied") for r in recs for h in r["halves"]), recs      # (a record is not a modification)
    assert "within-half" in (summ.get("ref_denmod_note") or ""), summ.get("ref_denmod_note")
