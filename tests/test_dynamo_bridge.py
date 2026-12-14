# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""From a Dynamo table to the tilt images (CPU): 3D subtomogram averaging (SubtomoRefine), then the same
particles cut from the tilt images as 2D stacks (TomoExtract) and refined there (TomoRefine3D).

A tilt series is simulated (tests/test_tomo_refine.simulate: an asymmetric particle at known positions and orientations,
RELION 5 geometry, per-tilt CTF and dose damage, noise), imported, and reconstructed at twice the tilt images' pixel
size. A Dynamo table of the particles - in the tomogram's voxels, with Dynamo's angles - is imported linked to that
tilt-series set (TomoImportDynamo `series`), so its positions are in the series' alignment frame.

- the conversion itself: TomoExtract of the import at the true poses holds the true orientation (Ms Mp) and position
  of every particle, and a reconstruction from the tilt images at those poses is the particle (not its mirror);
- the chain: subtomograms cut from the tomogram, SubtomoRefine from poses 8 deg and up to half a voxel off, TomoExtract
  of its refined picks at the tilt images' pixel size, TomoRefine3D from those poses: the refined poses agree with the
  truth after the 3D step, and the 2D-stack map's FSC to the truth at 0.5 is finer than the 3D map's;
- tomograms linked to no tilt series are refused, and so is a multireference SubtomoRefine (one model, several classes);
- what the link checks: a TomoReconstruct tomogram of the series at another voxel size and z offset is read in that
  job's own frame (positions exact; corner to corner would be wrong), a file from outside is compared with the series'
  tomogram by content (a copy linked, its z mirror refused), and without the series' tomogram file the job warns that
  the link rests on the header.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_tomo_refine import APIX, BOX, angle_deg, map_cc, simulate, small_rotations  # noqa: E402

from celeris import abinitio as ab  # noqa: E402
from celeris import dynamo_io as dio  # noqa: E402
from celeris import jobs  # noqa: E402
from celeris.maputil import fsc_crossing, read_mrc  # noqa: E402
from celeris.project import Project  # noqa: E402
from celeris.tomo_io import TiltSeriesSet  # noqa: E402
from celeris.tomo_pick import matrices  # noqa: E402

TOMO_APIX = 2 * APIX                  # the tomogram's voxel: the tilt images binned 2 (the 3D step's pixel size)
SUB_BOX = 16                          # subtomogram box at TOMO_APIX (192 Å; the particle is 168 Å across)
ROUNDS = [dict(cone_range=20, cone_sampling=10, inplane_range=20, inplane_sampling=10, refine=0, iterations=1,
               shift_limit_px=2, shift_modus=2),
          dict(cone_range=10, cone_sampling=5, inplane_range=10, inplane_sampling=5, refine=1, refine_factor=1,
               iterations=2, shift_limit_px=2, shift_modus=2)]
LINK_MESSAGE = "link the tomograms to a tilt-series set (setting series) to refine from the tilt images"


def _poses(P, job, X):
    """(composite Ms Mp, centres X Å, index of the true particle) of the particles / picks table of a job: matched to
    the truth by position (uids are made from positions)."""
    p = P.table(job, "particles" if job.type == "TomoExtract" else "picks").read()
    Me = matrices(np.stack([p["sub_rot"], p["sub_tilt"], p["sub_psi"]], 1)) @ \
        matrices(np.stack([p["rot"], p["tilt"], p["psi"]], 1))
    Xe = np.stack([p["x_a"], p["y_a"], p["z_a"]], 1).astype(np.float64)
    k = np.array([int(np.argmin(np.linalg.norm(X - x, axis=1))) for x in Xe])
    assert len(np.unique(k)) == len(k)
    return Me, Xe, k, p


def _run(P, job_type, inputs, settings):
    j = jobs.new_job(P, job_type, inputs, settings)
    out = jobs.registry()[job_type].run(P, j, log=lambda m: None)
    return P.job(j.id), out


def _table(folder, name, M, vox, tomo_path):
    """A Dynamo table (tag, angles, centres x = voxel + 0.5 with dx = 0, single-axis wedge) and its .doc."""
    n = len(M)
    tdrot, tilt, narot = dio.dynamo_angles(M)
    cols = np.zeros((n, 41))
    cols[:, 0] = np.arange(1, n + 1)
    cols[:, 1] = cols[:, 2] = 1
    cols[:, 6], cols[:, 7], cols[:, 8] = tdrot, tilt, narot
    cols[:, 12] = 1
    cols[:, 13], cols[:, 14], cols[:, 15], cols[:, 16] = -60, 60, -60, 60
    cols[:, 19] = 1
    cols[:, 23:26] = vox + 0.5
    os.makedirs(folder, exist_ok=True)
    tbl = os.path.join(folder, f"{name}.tbl")
    dio.write_tbl(pd.DataFrame(cols, columns=dio._names(cols.shape[1])), tbl)
    doc = os.path.join(folder, f"{name}.doc")
    dio.write_doc(doc, {1: tomo_path})
    return tbl, doc


def _sphere(b, apix, radius_a):
    r = (torch.arange(b) - b // 2).float() * apix
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    return torch.clamp((radius_a + 2 * apix - rr) / (2 * apix), 0, 1)


def fsc_to_truth(job, vmap):
    """(resolution (Å) where the FSC of the job's half-map average to the truth falls below 0.5, the curve): both in
    the same soft sphere on the job's grid, the truth resampled to it."""
    h1, a = read_mrc(job.find("half1_unfil.mrc"))
    h2, _ = read_mrc(job.find("half2_unfil.mrc"))
    m = torch.as_tensor(0.5 * (h1 + h2)).float()
    b = m.shape[0]
    t = jobs.map_to_box(vmap, APIX, b, a).float()
    s = _sphere(b, a, 0.45 * BOX * APIX)
    f = ab.fsc_maps(m * s, t * s).cpu().numpy()
    return b * a / fsc_crossing(f, 0.5), f


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    d = tmp_path_factory.mktemp("bridge")
    star, X, sub, part, vmap = simulate(d, seed=2, noise=1.0)
    M = matrices(sub) @ matrices(part)
    P = Project(str(d / "proj"))
    imp, _ = _run(P, "TomoImport", {}, dict(star=star))
    rec, _ = _run(P, "TomoReconstruct", dict(tilts=imp.id), dict(apix=TOMO_APIX, thickness_a=480.0, halves=False))
    ti = TiltSeriesSet.load(P, rec).series[0]["tomogram"]
    nz, ny, nx = ti["shape"]
    z0 = float(ti.get("z_offset_a") or 0.0)
    vox = (X - [0.0, 0.0, z0]) / TOMO_APIX + [nx // 2, ny // 2, nz // 2]       # 0-based voxels, x y z
    return dict(d=d, P=P, X=X, M=M, vmap=vmap, rec=rec, vox=vox, tomo=P.abs(ti["path"]))


def test_true_poses_carry_over(sim):
    """The import at the true poses, linked: TomoExtract's particles hold the true Ms Mp and centres (the conversion,
    no estimation in it), and the reconstruction from the tilt images at them is the particle and not its mirror."""
    P, X, M = sim["P"], sim["X"], sim["M"]
    tbl, doc = _table(str(sim["d"] / "dyn_true"), "TS_sim_true", M, sim["vox"], sim["tomo"])
    imp, out = _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=sim["rec"].id))
    assert out["linked"] == 1
    te, out = _run(P, "TomoExtract", dict(picks=imp.id), dict(bin=1.0, box=48, crop=BOX, max_dose=0.0,
                                                              layout="series", dtype="float32"))
    assert out["particles"] == len(X), out
    Me, Xe, k, _ = _poses(P, te, X)
    da, dx = angle_deg(Me, M[k]).max(), np.abs(Xe - X[k]).max()
    print(f"converted poses: max angle {da:.4f} deg, max centre {dx:.4f} A")
    assert da < 0.05 and dx < 0.05
    rj, out = _run(P, "TomoReconstructParticle", dict(stacks=te.id), {})
    m, a = read_mrc(rj.find("map_nomask.mrc"))
    assert m.shape[0] == BOX and a == pytest.approx(APIX, rel=1e-3)
    mirror = np.roll(m[::-1], 1, 0)                                  # z mirrored about voxel BOX // 2: the other hand
    c20, cb, cb_mirror = map_cc(m, sim["vmap"], 20.0), map_cc(m, sim["vmap"], 13.0, 30.0), \
        map_cc(mirror, sim["vmap"], 13.0, 30.0)
    print(f"reconstruction at the converted poses: cc to the truth {c20:.3f} (20 A), band 30-13 A {cb:.3f}, the "
          f"mirrored map's {cb_mirror:.3f}")
    assert c20 > 0.9 and cb > 0.6 and cb_mirror < 0.3


def test_3d_then_2d(sim):
    """Dynamo table (poses 8 deg and centres up to half a voxel off) -> subtomograms at 12 Å -> SubtomoRefine ->
    TomoExtract at 6 Å -> TomoRefine3D: the 3D step's poses, carried into the tilt stacks, are nearer the truth than the
    start, and the 2D-stack refinement's map is finer (FSC to the truth at 0.5) than the 3D one."""
    P, X, M = sim["P"], sim["X"], sim["M"]
    rng = np.random.default_rng(5)
    Mt = M @ small_rotations(len(M), 8.0, rng)
    vox = sim["vox"] + rng.uniform(-0.5, 0.5, sim["vox"].shape)
    tbl, doc = _table(str(sim["d"] / "dyn_start"), "TS_sim_start", Mt, vox, sim["tomo"])
    imp, _ = _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=sim["rec"].id))
    crop, out = _run(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=SUB_BOX, invert=True))
    assert out["particles"] == len(X), out
    sr, out3 = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(ROUNDS)))
    res3, _ = fsc_to_truth(sr, sim["vmap"])
    # its refined picks, cut from the tilt images at their own pixel size
    te, out = _run(P, "TomoExtract", dict(picks=sr.id), dict(bin=1.0, box=48, crop=BOX, max_dose=0.0,
                                                             layout="series", dtype="float32"))
    assert out["particles"] == len(X), out
    Me, Xe, k, p = _poses(P, te, X)
    err_a, err_x = angle_deg(Me, M[k]), np.linalg.norm(Xe - X[k], axis=1)
    err_a0, err_x0 = angle_deg(Mt, M), np.linalg.norm((vox - sim["vox"]) * TOMO_APIX, axis=1)
    # SubtomoRefine's half sets go on unchanged (the picks' subsets)
    sp = P.table(sr, "picks").read()
    sub_sr = dict(zip(np.asarray(sp["uid"], np.int64).tolist(), np.asarray(sp["subset"]).tolist()))
    assert [sub_sr[int(u)] for u in p["uid"]] == np.asarray(p["subset"]).tolist()
    # each half reconstructed from its own particles at those poses (no reference map), then refined
    t2, out2 = _run(P, "TomoRefine3D", dict(stacks=te.id), dict(n_iter=4, res_start_a=24.0, ref_denmod=False,
                                                                sharpen=False))
    res2, _ = fsc_to_truth(t2, sim["vmap"])
    M2, X2, k2, _ = _poses(P, t2, X)
    err_a2 = angle_deg(M2, M[k2])
    print(f"start: {np.median(err_a0):.2f} deg, {np.median(err_x0):.2f} A median; 3D: {np.median(err_a):.2f} deg, "
          f"{np.median(err_x):.2f} A, map FSC 0.5 to the truth {res3:.1f} A (half maps {out3.get('resolution_a')} A, "
          f"record {out3['validation']['status']}); 2D stacks: {np.median(err_a2):.2f} deg, map FSC 0.5 to the truth "
          f"{res2:.1f} A (half maps {out2.get('resolution_a')} A)")
    assert np.median(err_a) < 0.6 * np.median(err_a0) and np.median(err_x) < 0.5 * np.median(err_x0)
    assert res2 < res3 and res2 < 2 * TOMO_APIX            # finer than the 3D step's Nyquist
    # the record: SubtomoRefine's own (imported poses: not verified); the tilt-stack map says it is not assessed
    assert out3["validation"]["status"] != "verified"
    assert out2["validation_scope"]["status"] == "not_assessed"


def test_unlinked_tomograms_are_refused(sim):
    """A Dynamo import whose tomograms belong to no tilt series (no `series`): TomoExtract refuses it with what to do,
    and so it does a SubtomoRefine of its subtomograms."""
    P = sim["P"]
    tbl, doc = _table(str(sim["d"] / "dyn_free"), "TS_sim_free", sim["M"], sim["vox"], sim["tomo"])
    imp, _ = _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc))
    with pytest.raises(ValueError) as e:
        jobs.new_job(P, "TomoExtract", dict(picks=imp.id), dict(bin=1.0, box=48, crop=BOX))
    assert LINK_MESSAGE in str(e.value)
    crop, _ = _run(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=SUB_BOX, invert=True))
    one = [dict(ROUNDS[1], iterations=1)]
    sr, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(one)))
    with pytest.raises(ValueError) as e:
        jobs.new_job(P, "TomoExtract", dict(picks=sr.id), dict(bin=1.0, box=48, crop=BOX))
    assert LINK_MESSAGE in str(e.value) and imp.name in str(e.value)
    # a multireference alignment: several classes, one model in TomoRefine3D - refused (made, not run)
    sr2 = jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(one), nref=2))
    with pytest.raises(ValueError) as e:
        jobs.new_job(P, "TomoExtract", dict(picks=sr2.id), dict(bin=1.0, box=48, crop=BOX))
    assert "multireference" in str(e.value) and "nref 2" in str(e.value)


# ---- what the link checks: a TomoReconstruct job's own frame, else the content against the series' tomogram

BINNED_Z0 = 36.0                      # the binned reconstruction's z offset (Å): not a multiple of its voxel


@pytest.fixture(scope="module")
def binned(sim):
    """The same series reconstructed at 2x the tomogram's voxel (24 Å) with a z offset: another TomoReconstruct job."""
    rec, _ = _run(sim["P"], "TomoReconstruct", dict(tilts=sim["rec"].params["tilts"]),
                  dict(apix=2 * TOMO_APIX, thickness_a=480.0, halves=False, z_offset_a=BINNED_Z0))
    ti = TiltSeriesSet.load(sim["P"], rec).series[0]["tomogram"]
    return rec, ti


def _voxels(X, shape, apix, z0):
    nz, ny, nx = shape
    return (X - [0.0, 0.0, z0]) / apix + [nx // 2, ny // 2, nz // 2]


def _write(path, vol, apix):
    import mrcfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.ascontiguousarray(vol, np.float32))
        m.voxel_size = apix


def test_binned_reconstruction_own_frame(sim, binned):
    """A table on a TomoReconstruct tomogram of the series at another voxel size and z offset, linked to the 12 Å
    series set: positions in that job's own frame are the true ones (corner to corner would be off by half a voxel
    in x / y and by the z offset in z), and the crop finds the table's voxels again."""
    from celeris import dynamo_import as dim
    from celeris import subvol_job
    P, X, M = sim["P"], sim["X"], sim["M"]
    rec, ti = binned
    vox = _voxels(X, ti["shape"], 2 * TOMO_APIX, BINNED_Z0)
    tbl, doc = _table(str(sim["d"] / "dyn_bin"), "TS_sim_bin", M, vox, P.abs(ti["path"]))
    imp, out = _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=sim["rec"].id))
    t = dim.tomograms_of(P, imp)[1]
    assert out["linked"] == 1 and t["frame"] == "own" and t["frame_job"] == rec.id
    _, Xe, k, _ = _poses(P, imp, X)
    assert np.abs(Xe - X[k]).max() < 1e-3
    # what corner to corner on the 12 Å tomogram would have given: the error this frame removes
    s0 = sim["P"].abs(TiltSeriesSet.load(P, sim["rec"]).series[0]["tomogram"]["path"])
    from celeris.subvol_job import open_tomogram
    vol, fh = open_tomogram(s0)
    shape0 = vol.shape
    del vol
    if fh is not None:
        fh.close()
    u = (vox + 0.5) * 2 - 0.5
    Xc = (u - [shape0[2] // 2, shape0[1] // 2, shape0[0] // 2]) * TOMO_APIX + [0.0, 0.0, z0_of(P, sim["rec"])]
    assert np.abs(Xc - X).max() > 5.0
    g, missing, _ = subvol_job._groups(P, imp, warn=lambda m: None)
    assert missing == 0 and np.abs(g[0]["centres"] - vox[k]).max() < 1e-3


def z0_of(P, rec):
    return float(TiltSeriesSet.load(P, rec).series[0]["tomogram"].get("z_offset_a") or 0.0)


def test_linked_copy_checked_by_content(sim):
    """A tomogram from outside the project named after the series: a plain copy of the series' tomogram is linked
    (corner to corner, positions exact); the same copy mirrored in z is refused, naming the mirror."""
    from celeris import dynamo_import as dim
    import mrcfile
    P, X, M = sim["P"], sim["X"], sim["M"]
    vol = mrcfile.read(sim["tomo"])
    name = os.path.basename(sim["tomo"])
    straight = str(sim["d"] / "foreign" / name)
    _write(straight, vol, TOMO_APIX)
    tbl, doc = _table(str(sim["d"] / "dyn_copy"), "TS_sim_copy", M, sim["vox"], straight)
    imp, out = _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=sim["rec"].id))
    t = dim.tomograms_of(P, imp)[1]
    assert out["linked"] == 1 and t["frame"] == "corner" and t["content_check"]["readings"]["linked"]["peak"] > 0.95
    _, Xe, k, _ = _poses(P, imp, X)
    assert np.abs(Xe - X[k]).max() < 1e-3
    assert out["link_check"] == "content" and np.abs(out["per_tomogram"][0]["link_offset_a"]).max() < 1.0
    mirrored = str(sim["d"] / "foreign_mirror" / name)
    _write(mirrored, vol[::-1], TOMO_APIX)
    vm = sim["vox"].copy()
    vm[:, 2] = vol.shape[0] - 1 - vm[:, 2]
    tbl, doc = _table(str(sim["d"] / "dyn_mirror"), "TS_sim_mirror", M, vm, mirrored)
    with pytest.raises(ValueError, match="mirrored in z"):
        _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=sim["rec"].id))


def test_header_only_link_warns(sim, binned):
    """When the series' tomogram file is gone, a linked file from outside is checked by its header only: the job
    says so."""
    import mrcfile
    P, X, M = sim["P"], sim["X"], sim["M"]
    rec, ti = binned
    src = P.abs(ti["path"])
    vol = mrcfile.read(src)
    copy = str(sim["d"] / "foreign_bin" / os.path.basename(src))
    _write(copy, vol, 2 * TOMO_APIX)
    vox = _voxels(X, ti["shape"], 2 * TOMO_APIX, BINNED_Z0)
    tbl, doc = _table(str(sim["d"] / "dyn_hdr"), "TS_sim_hdr", M, vox, copy)
    os.replace(src, src + ".away")
    try:
        imp, out = _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=rec.id))
    finally:
        os.replace(src + ".away", src)
    assert out["linked"] == 1
    assert any("by its header only" in w for w in out.get("warnings") or []), out.get("warnings")


def test_link_offset_warned_refused_and_header_mode(sim):
    """The content check's offset (sub-voxel, reported per tomogram): a copy moved 30 Å (2.5 voxels) in x is linked
    with a warning and its positions are not corrected; a copy moved 60 Å in x, and the series reconstructed 60 Å
    higher in z (a centring / gauge offset), are refused (bounds 24 / 36 Å here). link_check header turns a refusal
    (here the z mirror) into a warning and the summary says which check was used."""
    import mrcfile
    from scipy.ndimage import fourier_shift
    from celeris import dynamo_import as dim
    P, X, M = sim["P"], sim["X"], sim["M"]
    vol = mrcfile.read(sim["tomo"])
    name = os.path.basename(sim["tomo"])
    moved = str(sim["d"] / "foreign_x30" / name)
    _write(moved, np.fft.ifftn(fourier_shift(np.fft.fftn(vol), (0.0, 0.0, 30.0 / TOMO_APIX))).real, TOMO_APIX)
    tbl, doc = _table(str(sim["d"] / "dyn_x30"), "TS_sim_x30", M, sim["vox"], moved)
    imp, out = _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=sim["rec"].id))
    off = out["per_tomogram"][0]["link_offset_a"]
    bounds = dim.link_bounds(dim.tomograms_of(P, imp)[1]["content_check"])
    print(f"30 A in x: offset {off} A; bounds {bounds}")
    assert bounds == (2 * TOMO_APIX, 3 * TOMO_APIX)
    assert abs(off[0] - 30.0) < 4.0 and abs(off[1]) < 4.0 and abs(off[2]) < 4.0
    assert any("offset from the series' tomogram" in w and "not corrected" in w for w in out["warnings"])
    _, Xe, k, _ = _poses(P, imp, X)
    assert np.abs(Xe - X[k]).max() < 1e-3                         # the table's positions, as given
    far = str(sim["d"] / "foreign_x60" / name)
    _write(far, np.roll(vol, 5, axis=2), TOMO_APIX)
    tbl, doc = _table(str(sim["d"] / "dyn_x60"), "TS_sim_x60", M, sim["vox"], far)
    with pytest.raises(ValueError, match="offset from the series' tomogram") as e:
        _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=sim["rec"].id))
    assert "link_check" in str(e.value)
    # the series reconstructed 60 Å higher (z offset), as a file from outside the project: the same size, 60 Å off
    rz, _ = _run(P, "TomoReconstruct", dict(tilts=sim["rec"].params["tilts"]),
                 dict(apix=TOMO_APIX, thickness_a=480.0, halves=False, z_offset_a=60.0))
    zfile = str(sim["d"] / "foreign_z60" / name)
    _write(zfile, mrcfile.read(P.abs(TiltSeriesSet.load(P, rz).series[0]["tomogram"]["path"])), TOMO_APIX)
    tbl, doc = _table(str(sim["d"] / "dyn_z60"), "TS_sim_z60", M, sim["vox"], zfile)
    with pytest.raises(ValueError, match=r"offset from the series' tomogram by \(.*, .*, -?5\d\.\d\) Å"):
        _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=sim["rec"].id))
    mirrored = str(sim["d"] / "foreign_mirror_hdr" / name)
    _write(mirrored, vol[::-1], TOMO_APIX)
    vm = sim["vox"].copy()
    vm[:, 2] = vol.shape[0] - 1 - vm[:, 2]
    tbl, doc = _table(str(sim["d"] / "dyn_mirror_hdr"), "TS_sim_mirror_hdr", M, vm, mirrored)
    imp, out = _run(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=sim["rec"].id,
                                                    link_check="header"))
    assert out["linked"] == 1 and out["link_check"] == "header"
    assert any("link_check header" in w and "mirrored in z" in w for w in out["warnings"])
    with pytest.raises(ValueError, match="link_check"):
        jobs.new_job(P, "TomoImportDynamo", {}, dict(table=tbl, tomograms=doc, series=sim["rec"].id,
                                                     link_check="none"))


def test_binned_read_slab_by_slab(tmp_path):
    """_binned (the content check's single read of a file) equals the block average of the whole array, with slabs
    smaller than a block (LINK_SLAB_BYTES lowered) and remainders at the far ends left out."""
    from celeris import dynamo_import as dim
    rng = np.random.default_rng(1)
    v = rng.standard_normal((23, 30, 37)).astype(np.float32)
    p = str(tmp_path / "t.mrc")
    _write(p, v, 10.0)
    f = 4
    want = v[:20, :28, :36].reshape(5, 4, 7, 4, 9, 4).mean((1, 3, 5))
    old = dim.LINK_SLAB_BYTES
    try:
        dim.LINK_SLAB_BYTES = 30 * 37 * 4 * 2                     # two planes a slab
        got = dim._binned(p, f)
    finally:
        dim.LINK_SLAB_BYTES = old
    assert got.shape == want.shape and np.abs(got - want).max() < 1e-5
