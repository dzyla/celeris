# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""VolumeTools map utilities on synthetic maps with known answers (CPU, ~30 s; CELERIS_DEVICE=cpu or a GPU):

    - shift: a blob moved by a sub-voxel shift lands where expected (centroid within 0.01 voxel), in A or px, Fourier or
      roll; box, pixel size and the header origin kept; half maps moved alike; density pushed over the edge warns;
      centre_on com / point / mask put that point at the box centre;
    - the pose rule: projections of the moved map at the moved poses equal the original projections (shift, rotation +
      shift as align writes it, and the hand-flipped case) - the sign convention of poses_for;
    - crop_pad keeps a point's density at the new centre; filter low-passes / blurs; invert; arithmetic subtract of a
      scaled copy leaves ~0; symmetrize with the true group keeps a symmetric map and reports r ~ 1, a wrong group r < 1;
      stats: the volume enclosed at a level and the level for a given mass;
    - align with more maps: each further map aligned into a job of its own (rotation recovered);
    - local_scale / amplify / attenuate as jobs: the scale map in [0, 1], the amplified / attenuated map, no half maps
      written though the input has them, the summary and key marked "for display", settings refused at make.

    pytest -q tests/test_voltools_utils.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import voltools as vt
from celeris.engine import TWO_PI, freqs

Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log


def _blobs(b, pts, sig=1.6):
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for p in pts:
        s = p[3] if len(p) > 3 else sig
        a = p[4] if len(p) > 4 else 1.0
        v += a * torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    return v


def _object(b=48, n=30, rad=11.0, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = rng.uniform(-rad, rad, 3)
        if np.linalg.norm(p) < rad:
            pts.append(tuple(p) + (rng.uniform(1.2, 2.2), rng.uniform(0.6, 1.2)))
    return _blobs(b, pts)


def _centroid(v):
    b = v.shape[0]
    c = torch.arange(b, dtype=torch.float64) - b // 2
    w = v.double().clamp_min(0)
    w = w * (w > 0.05 * w.max())
    s = w.sum()
    return [float((w.sum((0, 1)) * c).sum() / s), float((w.sum((0, 2)) * c).sum() / s), float((w.sum((1, 2)) * c).sum() / s)]


def test_shift_subvoxel_exact_and_roll():
    v = _blobs(40, [(1.0, -2.0, 3.0, 2.0)])
    d = (2.3, -1.7, 4.6)
    out = vt.shift_map(v, d).cpu()
    got = _centroid(out)
    want = [1.0 + d[0], -2.0 + d[1], 3.0 + d[2]]
    assert np.allclose(got, want, atol=0.01), (got, want)
    # every value: the same blob drawn at the shifted centre (a smooth map: no damping); back again is the identity
    assert float((out - _blobs(40, [tuple(want) + (2.0,)])).abs().max()) < 1e-4
    assert torch.allclose(vt.shift_map(out, [-x for x in d]).cpu(), v, atol=1e-4)
    r = vt.shift_map(v, (2.4, -1.6, 4.5), "roll").cpu()          # whole voxels: 2, -2, 4 (round half to even)
    assert torch.allclose(r, torch.roll(v, (4, -2, 2), (0, 1, 2)))
    # wraps: a blob pushed out of one face comes in at the other
    w = vt.shift_map(_blobs(32, [(12.0, 0.0, 0.0, 1.0)]), (8.0, 0, 0)).cpu()
    ix = int(w.sum((0, 1)).argmax()) - 16
    assert ix == -12, ix
    body = vt.body_mask(_blobs(32, [(12.0, 0.0, 0.0, 1.0)]))
    rep = vt.edge_report(body, (8.0, 0, 0), 2.0)
    assert rep["wrapped"] > 0.4
    assert vt.edge_report(body, (2.0, 0, 0), 3.0)["near_edge"] > 0.3


def _proj(vol, A, t, box, apix):
    dev = torch.device("cpu")
    V = ab.Volume(box, dev)
    V.set_real(vol.float())
    fy, fx = freqs(box, dev)
    ph = TWO_PI / (box * apix)
    e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
    return torch.fft.irfft2(V.project(A) * e, s=(box, box), norm="forward")


def _corr(a, b):
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))


def test_pose_rule_shift_rotation_and_hand():
    box, apix = 48, 2.0
    v = _object(box)
    g = torch.Generator().manual_seed(2)
    n = 12
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                           torch.rand(n, generator=g) * 360)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 6
    p0 = _proj(v, A, t, box, apix)
    # a shift of the density by d (A): poses A, t - (A d)_xy
    d_a = torch.tensor([3.4, -5.0, 6.2])
    moved = vt.shift_map(v, (d_a / apix).tolist()).cpu()
    A2, t2 = vt.poses_for(A, t, torch.eye(3), -d_a)
    assert torch.allclose(A2, A) and torch.allclose(t2, t - (A @ d_a)[:, :2], atol=1e-5)
    assert float(_corr(_proj(moved, A2, t2, box, apix), p0).min()) > 0.999
    assert float(_corr(_proj(moved, A, t, box, apix), p0).min()) < 0.99         # the poses do need it
    # align's transform: aligned(x) = mov(R (x - t_a)) -> R, c = -R t_a
    R = ab.euler_to_matrix(torch.tensor([31.0]), torch.tensor([47.0]), torch.tensor([-12.0]))[0]
    ta = torch.tensor([4.0, -2.0, 3.0])
    al = vt.transform_map(v, R, ta / apix).cpu()
    A3, t3 = vt.poses_for(A, t, R, -(R @ ta))
    assert float(_corr(_proj(al, A3, t3, box, apix), p0).min()) > 0.99
    # and with the hand flipped first (poses against the original map, the aligned map made from its mirror)
    alf = vt.transform_map(vt.flip_hand(v), R, ta / apix).cpu()
    A4, t4 = vt.poses_for(A, t, R, -(R @ ta), flipped=True)
    assert float(_corr(_proj(alf, A4, t4, box, apix), p0).min()) > 0.99


def test_crop_pad_filter_invert_arith_stats():
    v = _blobs(48, [(5.0, -4.0, 3.0, 2.0)])
    c = torch.tensor([5.0, -4.0, 3.0])
    for b in (32, 64):
        out = vt.crop_pad(v, b, c).cpu()
        assert out.shape == (b, b, b)
        assert np.allclose(_centroid(out), [0, 0, 0], atol=0.02), (b, _centroid(out))
    lp = vt.filter_map(_object(), 2.0, res_a=12.0).cpu()
    k = torch.fft.fftn(lp).abs()
    f = torch.fft.fftfreq(48, d=2.0)
    s = torch.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2)
    assert float(k[s > 1 / 10.0].max()) < 1e-3 * float(k.max())
    bl = vt.filter_map(v, 2.0, bfactor=200.0).cpu()
    assert float(bl.max()) < float(v.max()) and abs(float(bl.sum() - v.sum())) < 1e-2 * float(v.sum())
    sh = vt.filter_map(v, 2.0, bfactor=-50.0).cpu()
    assert float(sh.max()) > float(v.max())
    # arithmetic: the map minus a scaled, offset copy (least squares) is ~0
    a = _object()
    sc, off = vt.fit_scale(a, 0.5 * a + 0.2)
    assert abs(sc - 2.0) < 1e-4 and abs(off + 0.4) < 1e-4
    # stats: 1 voxel = 8 A^3 at 2 A/px; a filled ball of known volume
    cc = torch.arange(48, dtype=torch.float32) - 24
    z, y, x = torch.meshgrid(cc, cc, cc, indexing="ij")
    ball = ((x ** 2 + y ** 2 + z ** 2) <= 10 ** 2).float()
    st = vt.map_statistics(ball, 2.0, contour=0.5, mass_kda=float(ball.sum()) * 8 / vt.PROTEIN_A3_PER_DA / 1000)
    assert st["contour"]["volume_a3"] == pytest.approx(float(ball.sum()) * 8)
    assert st["mass_level"]["level"] == pytest.approx(1.0)
    assert len(st["sigma_levels"]) == 6


def test_symmetrize_given_group():
    pts = []
    for k in range(4):                                     # C4 about z: four copies of an off-axis blob pair
        a = math.radians(90 * k)
        for (x, y, z) in ((8.0, 2.0, 3.0), (5.0, -3.0, -4.0)):
            pts.append((x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z, 1.8))
    v = _blobs(48, pts)
    s4, cc4 = vt.symmetrize_map(v, "C4")
    assert min(cc4) > 0.98 and float(_corr(s4.cpu()[None], v[None])) > 0.99
    _, cc3 = vt.symmetrize_map(v, "C3")
    assert min(cc3) < 0.6
    with pytest.raises(ValueError):
        vt.symmetrize_map(v, "C1")


# ------------------------------------------------------------------------------------------- the job, in a project
@pytest.fixture()
def prj(tmp_path):
    from celeris.project import Project
    return Project(str(tmp_path / "prj"))


def _map_job(prj, v, apix, halves=None, label="m"):
    j = prj.new_job("Refine3D", dict(particles=0, sym="C1"), [], label)
    ab._save_mrc(j.out("map_nomask.mrc"), v, apix)
    if halves is not None:
        for h, x in zip((1, 2), halves):
            ab._save_mrc(j.out(f"half{h}_unfil.mrc"), x, apix)
    prj.set_status(j, "finished", dict(resolution_a=8.0, sym="C1"))
    return prj.job(j.id)


def _run(prj, inputs, settings):
    from celeris import jobs
    j = jobs.new_job(prj, "VolumeTools", inputs, settings)
    vt.run_volume_tools(prj, j, log=Q)
    return prj.job(j.id), prj.summary_of(j)


def test_shift_job_angstrom_halves_and_header(prj):
    import mrcfile
    from celeris.maputil import read_mrc
    apix = 1.5
    v = _blobs(48, [(0.0, 0.0, 0.0, 2.5)])
    g = torch.Generator().manual_seed(1)
    h1, h2 = (v + 0.05 * torch.randn(v.shape, generator=g) for _ in range(2))
    src = _map_job(prj, v, apix, (h1, h2))
    j, s = _run(prj, {"map": src.id}, dict(operation="shift", shift_z=-20.0, shift_units="A"))
    m, ap = read_mrc(j.find("map.mrc"))
    assert m.shape == (48,) * 3 and ap == pytest.approx(apix)
    assert np.allclose(_centroid(torch.as_tensor(m)), [0, 0, -20.0 / apix], atol=0.02)
    assert s["shift_a"] == [0.0, 0.0, -20.0] and s["shift_px"][2] == pytest.approx(-20.0 / apix, abs=1e-3)
    for h, x in ((1, h1), (2, h2)):                         # half maps moved alike
        hm, _ = read_mrc(j.find(f"half{h}_unfil.mrc"))
        assert np.allclose(hm, vt.shift_map(x, [0, 0, -20.0 / apix]).cpu().numpy(), atol=1e-4)
    with mrcfile.open(j.find("map.mrc"), permissive=True, header_only=True) as f:
        assert (float(f.header.origin.x), float(f.header.origin.y), float(f.header.origin.z)) == (0.0, 0.0, 0.0)
    assert "pose_rule" in s and not s["warnings"]
    # px, roll; and a shift that pushes it to the edge warns
    j2, s2 = _run(prj, {"map": src.id}, dict(operation="shift", shift_x=3.0, shift_units="px", shift_mode="roll"))
    m2, _ = read_mrc(j2.find("map.mrc"))
    assert np.allclose(m2, torch.roll(v, 3, 2).numpy(), atol=1e-6)
    _, s3 = _run(prj, {"map": src.id}, dict(operation="shift", shift_x=30.0, shift_units="A"))
    assert s3["warnings"] and s3["edge"]["near_edge"] + s3["edge"]["wrapped"] > 0


def test_centre_on(prj):
    from celeris.maputil import read_mrc
    apix = 2.0
    v = _blobs(48, [(6.0, -5.0, 4.0, 2.0)])
    src = _map_job(prj, v, apix)
    j, s = _run(prj, {"map": src.id}, dict(operation="shift", centre_on="com"))
    m, _ = read_mrc(j.find("map.mrc"))
    assert np.allclose(_centroid(torch.as_tensor(m)), [0, 0, 0], atol=0.05), _centroid(torch.as_tensor(m))
    # a point from the map's corner (voxel i at i x apix): centre then 10 A down
    p = ", ".join(str((24 + q) * apix) for q in (6.0, -5.0, 4.0))
    j, s = _run(prj, {"map": src.id}, dict(operation="shift", centre_on="point", centre_point=p, shift_z=-10.0))
    m, _ = read_mrc(j.find("map.mrc"))
    assert np.allclose(_centroid(torch.as_tensor(m)), [0, 0, -5.0], atol=0.05)
    j, s = _run(prj, {"map": src.id}, dict(operation="crop_pad", box=32, centre_on="com"))
    m, _ = read_mrc(j.find("map.mrc"))
    assert m.shape == (32,) * 3 and np.allclose(_centroid(torch.as_tensor(m)), [0, 0, 0], atol=0.05)


def test_other_operations_as_jobs(prj):
    from celeris.maputil import read_mrc
    apix = 2.0
    a = _object()
    src = _map_job(prj, a, apix, label="a")
    ref = _map_job(prj, 0.5 * a + 0.1, apix, label="b")
    _, s = _run(prj, {"map": src.id, "reference": ref.id}, dict(operation="arithmetic", arith="subtract"))
    assert s["scale"] == pytest.approx(2.0, rel=1e-3) and s["residual_rms_in_mask"] < 1e-4
    j, _ = _run(prj, {"map": src.id}, dict(operation="invert"))
    assert np.allclose(read_mrc(j.find("map.mrc"))[0], -a.numpy(), atol=1e-6)
    _, s = _run(prj, {"map": src.id}, dict(operation="stats", mass_kda=20.0))
    assert s["stats"]["mass_level"]["level"] is not None and "contour_volume_a3" in s
    _, s = _run(prj, {"map": src.id}, dict(operation="symmetrize", sym="C2"))
    assert s["sym"] == "C2" and len(s["operator_cc"]) == 2 and s["warnings"]        # a C1 object: does not hold C2
    j, s = _run(prj, {"map": src.id}, dict(operation="filter", filter_res_a=10.0))
    assert s["filter_res_a"] == 10.0 and read_mrc(j.find("map.mrc"))[0].shape == (48,) * 3
    with pytest.raises(ValueError):
        _run(prj, {"map": src.id}, dict(operation="symmetrize", sym="C1"))
    j, s = _run(prj, {"map": src.id}, dict(operation="filter", move_poses=True, filter_res_a=8.0))
    assert j.params["move_poses"] is False and "poses_moved" not in s      # not a rigid move: the map only
    j, s = _run(prj, {"map": src.id}, dict(operation="shift", shift_x=2.0))
    assert j.params["move_poses"] is False and "poses_moved" not in s      # default on, but no particles behind it


def test_local_scale_operations_as_jobs(prj):
    from celeris import localscale as ls
    from celeris.maputil import read_mrc
    apix = 2.0
    c = 24
    pts = [(-9.0 + dx, dy, dz, 1.4, 1.0) for dx, dy, dz in [(0, 0, 0), (2, 1, 0), (-1, 2, 1), (1, -2, -1), (0, 1, 2)]]
    pts += [(9.0 + dx, dy, dz, 1.4, 0.4) for dx, dy, dz in [(0, 0, 0), (2, 1, 0), (-1, 2, 1), (1, -2, -1), (0, 1, 2)]]
    v = _blobs(48, pts)
    g = torch.Generator().manual_seed(3)
    v = v + 0.01 * torch.randn(v.shape, generator=g)
    h1, h2 = (v + 0.02 * torch.randn(v.shape, generator=g) for _ in range(2))
    src = _map_job(prj, v, apix, (h1, h2))
    j, s = _run(prj, {"map": src.id}, dict(operation="local_scale", scale_lowpass_a=6.0))
    m, ap = read_mrc(j.find("map.mrc"))
    assert ap == pytest.approx(apix) and m.min() >= 0 and m.max() <= 1
    assert m[c, c, c - 9] > 0.9 and m[c, c, c + 9] < 0.6                  # x = last axis: full left, 40 % right
    assert j.find("local_scale_confidence.mrc") and s["display_only"] and s["modified_for"] == "display"
    for op in ("amplify", "attenuate"):
        j, s = _run(prj, {"map": src.id}, dict(operation=op, scale_lowpass_a=6.0))
        assert s["display_only"] and not s["half_maps"] and j.params["halves"] is False
        assert all(j.find(f"half{h}_unfil.mrc") is None for h in (1, 2))
        assert "for display" in vt.key(s) and any("Modified for display" in w for w in s["warnings"])
        out, _ = read_mrc(j.find("map.mrc"))
        ref, _ = ls.modify(v, apix, op, gamma=2.0, lp_a=6.0)
        assert np.allclose(out, ref.numpy(), atol=1e-5)
    with pytest.raises(ValueError):
        _run(prj, {"map": src.id}, dict(operation="amplify", scale_gamma=0.5))
    with pytest.raises(ValueError):
        _run(prj, {"map": src.id}, dict(operation="local_scale", scale_lowpass_a=0.0))


def test_align_several_maps(prj):
    from celeris.maputil import read_mrc
    apix = 2.0
    ref = _object(48, n=40, seed=4)
    ra = _map_job(prj, ref, apix, label="ref")
    movs = []
    for k, (rot, sh) in enumerate((((20.0, 5.0, -18.0), (2.0, -3.0, 1.0)), ((-30.0, 6.0, 26.0), (-2.0, 1.0, 3.0)))):
        R = ab.euler_to_matrix(*(torch.tensor([x]) for x in rot))[0]
        movs.append(_map_job(prj, vt.transform_map(ref, R, torch.tensor(sh)).cpu(), apix, label=f"mov{k}"))
    j, s = _run(prj, {"map": movs[0].id, "reference": ra.id, "maps": [str(movs[1].id)]},
                dict(operation="align", local=True, max_angle_deg=12.0))
    assert s["fsc_05_a"] < 6.0, s
    assert len(s["children"]) == 1
    kid = prj.job(j.params["children"][0])
    ks = prj.summary_of(kid)
    assert kid.status == "finished" and ks["fsc_05_a"] < 6.0 and kid.params["child_of"] == j.id
    m, ap = read_mrc(kid.find("map.mrc"))
    assert float(_corr(torch.as_tensor(m)[None], ref[None])) > 0.98


def test_align_warns_once(prj):
    """A map aligned onto a reference of another pixel size is resampled, and the job says so once (the align branch
    put its warning list into the summary before adding it to itself: every warning came twice)."""
    ref = _object(48, n=40, seed=4)
    ra = _map_job(prj, ref, 2.2, label="ref22")
    mv = _map_job(prj, ref, 2.0, label="mov20")
    _, s = _run(prj, {"map": mv.id, "reference": ra.id}, dict(operation="align", local=True, max_angle_deg=6.0))
    assert sum("resampled" in w for w in s["warnings"]) == 1, s["warnings"]


def test_align_several_maps_on_a_cluster_node(prj, monkeypatch):
    """On a cluster node (a catalog copy: Project.remote) no job can be made: the other maps are aligned inside the
    job, files alignedNNN_*, numbers in summary aligned_here (EMPIAR-13411: an align of 6 maps on a lane failed after
    the first, at its first child job)."""
    from celeris import jobs
    from celeris.maputil import read_mrc
    apix = 2.0
    ref = _object(48, n=40, seed=4)
    ra = _map_job(prj, ref, apix, label="ref")
    movs = []
    for k, (rot, sh) in enumerate((((20.0, 5.0, -18.0), (2.0, -3.0, 1.0)), ((-30.0, 6.0, 26.0), (-2.0, 1.0, 3.0)))):
        R = ab.euler_to_matrix(*(torch.tensor([x]) for x in rot))[0]
        movs.append(_map_job(prj, vt.transform_map(ref, R, torch.tensor(sh)).cpu(), apix, label=f"mov{k}"))
    j = jobs.new_job(prj, "VolumeTools", {"map": movs[0].id, "reference": ra.id, "maps": [str(movs[1].id)]},
                     dict(operation="align", local=True, max_angle_deg=12.0))
    n_jobs = len(prj.jobs())
    monkeypatch.setattr(prj, "remote", True)
    vt.run_volume_tools(prj, j, log=Q)
    monkeypatch.setattr(prj, "remote", False)
    j, s = prj.job(j.id), prj.summary_of(j)
    assert len(prj.jobs()) == n_jobs and not j.params.get("children") and "children" not in s
    (a,) = s["aligned_here"]
    assert a["map"] == str(movs[1].id) and a["fsc_05_a"] < 6.0 and not a["hand_flipped"], a
    m, _ = read_mrc(j.find(a["file"]))
    assert float(_corr(torch.as_tensor(m)[None], ref[None])) > 0.98
    assert j.find(f"aligned{movs[1].id:03d}_fsc.json") and j.find("fsc.json")      # its own FSC files beside the job's


# ------------------------------------------------------------------- the moved poses, through Reconstruct (~1 min)
from test_reconstruct import sim  # noqa: E402,F401 - the simulated particles at known poses (a module fixture)


def _rec(sim, poses, compare):
    from celeris import jobs
    from celeris.reconstruct import run_reconstruct
    prj = sim["prj"]
    j = jobs.new_job(prj, "Reconstruct", {"particles": sim["ex"].id, "poses": poses, "compare": compare},
                     dict(sharpen=False))
    run_reconstruct(prj, j, log=Q)
    return prj.summary_of(j)["compare"]


def test_moved_poses_reconstruct_the_moved_map(sim):
    """A map moved by shift (or turned and moved by align) with move_poses: Reconstruct at the moved poses remakes the
    moved map; at the original poses it does not."""
    from celeris import jobinputs as ji
    from celeris.maputil import read_mrc
    prj, truth = sim["prj"], sim["truth"]
    j, s = _run(prj, {"map": truth.id}, dict(operation="shift", shift_x=6.0, shift_z=-12.0, move_poses=True))
    assert s["poses_moved"] == len(sim["uid"]) and s["poses_from"] == truth.name
    assert "poses" in ji.holds(prj, j) and ji.poses_of(prj, j).id == j.id
    tab = prj.table(j, "particles").read()
    o = np.argsort(sim["uid"])
    assert (np.asarray(tab["half"]) == sim["half"][o[np.searchsorted(sim["uid"][o], tab["uid"])]]).all()
    moved = _rec(sim, j.id, j.id)
    base = _rec(sim, truth.id, j.id)
    assert moved["corr_in_mask"] > 0.9 and moved["fsc05_a"] < 12.0, moved
    assert base["corr_in_mask"] < moved["corr_in_mask"] - 0.2, (base, moved)
    # align (rotation + shift) of the truth map onto a turned copy of itself, the poses moved with it
    m0, ap = read_mrc(truth.find("map_nomask.mrc"))
    R = ab.euler_to_matrix(torch.tensor([14.0]), torch.tensor([7.0]), torch.tensor([-5.0]))[0]
    ref = _map_job(prj, vt.transform_map(torch.as_tensor(m0), R, torch.tensor([1.5, -2.0, 1.0])).cpu(), ap, label="turned")
    ja, sa = _run(prj, {"map": truth.id, "reference": ref.id},
                  dict(operation="align", local=True, max_angle_deg=12.0, move_poses=True))
    assert sa["poses_moved"] == len(sim["uid"])
    al = _rec(sim, ja.id, ref.id)
    assert al["corr_in_mask"] > 0.9 and al["fsc05_a"] < 12.0, al


def test_moved_poses_of_a_class_job_without_a_class_chosen(sim):
    """A shift with move_poses on a job with classes and no class chosen (cls 0) moves the map of the class with most
    particles and the poses of that same class - it used to move the map and then refuse the poses ("has classes:
    choose one (cls)"); the job says which class it used and warns that none was chosen. A chosen class is used as is."""
    prj, cj = sim["prj"], sim["cls"]
    n = {int(c["cls"]): int(c["particles"]) for c in prj.summary_of(cj)["class_table"]}
    big = max(n, key=n.get)
    j, s = _run(prj, {"map": cj.id}, dict(operation="shift", shift_z=-6.0, move_poses=True))
    assert s["map_class"] == big and s["poses_moved"] == n[big], s
    assert any("none was chosen" in w for w in s["warnings"]), s["warnings"]
    other = 3 - big
    j, s = _run(prj, {"map": cj.id}, dict(operation="shift", shift_z=-6.0, move_poses=True, cls=other))
    assert s["map_class"] == other and s["poses_moved"] == n[other], s
    assert not any("none was chosen" in w for w in s["warnings"]), s["warnings"]


def test_global_alignment_of_an_odd_box_runs():
    """The shortlist's FFT grid is rounded to an even 2-3-5 size (15 -> 16, 47 -> 48) but its normalising sphere was
    made on the map's own box: the unmasked global search failed on the product's shape."""
    import torch

    from celeris import voltools as vt
    b = 15
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    ref = torch.exp(-((x - 2) ** 2 + y ** 2 + z ** 2) / 4) + 0.6 * torch.exp(-(x ** 2 + (y - 3) ** 2 + (z + 1) ** 2) / 3)
    mov = vt.transform_map(ref, torch.eye(3), torch.tensor([1.0, 0.0, 0.0])).cpu()
    res = vt.align_maps(mov, ref, 2.0, check_hand=False, log=lambda *a: None)
    assert res["score"] > 0.9, res["score"]


def test_whole_box_payload_of_an_odd_box_keeps_every_plane(tmp_path):
    """crop=False (the whole box: mask editor, shift preview) cut 65^3 to [0:64] on every axis, dropping three faces."""
    import numpy as np

    from celeris import gallery
    from celeris.maputil import write_mrc
    n = 33
    r = np.arange(n) - n // 2
    z, y, x = np.meshgrid(r, r, r, indexing="ij")
    v = np.exp(-(x ** 2 + y ** 2 + z ** 2) / 20.0).astype(np.float32)
    path = str(tmp_path / "odd.mrc")
    write_mrc(path, v, 1.0)
    import json
    import struct
    raw = gallery.volume_payload(path, size=64, crop=False)
    k = struct.unpack("<I", raw[:4])[0]
    head = json.loads(raw[4:4 + k])
    assert head["crop_start"] == [0, 0, 0] and head["crop_size"] == [n, n, n], head


def test_the_input_maps_header_origin_is_kept(prj):
    """Every VolumeTools map was written with header origin 0: a map of an imported map (origin kept there for its
    model) or of a region frame left the frame its model and masks are in. The density's place in the file's
    coordinates (origin + voxel x pixel size) is the input's after filter, crop_pad and resample; shift keeps the
    origin and moves the density."""
    from celeris.maputil import mrc_origin, read_mrc, write_mrc
    apix, og, at = 1.5, (30.0, -12.0, 6.0), (3.0, -4.0, 5.0)
    v = _blobs(48, [(*at, 2.5)])
    src = prj.new_job("Refine3D", dict(particles=0, sym="C1"), [], "m")
    write_mrc(src.out("map_nomask.mrc"), v, apix, origin_a=og)
    prj.set_status(src, "finished", dict(resolution_a=8.0, sym="C1"))
    world = np.asarray(og) + (24 + np.asarray(at)) * apix

    def where(j):
        m, ap = read_mrc(j.find("map.mrc"))
        o = np.asarray(mrc_origin(j.find("map.mrc"), ap))
        return o, o + (m.shape[0] // 2 + np.asarray(_centroid(torch.as_tensor(m)))) * ap

    j, _ = _run(prj, {"map": src.id}, dict(operation="filter", filter_res_a=8.0))
    o, w = where(j)
    assert np.allclose(o, og) and np.allclose(w, world, atol=0.05)
    j, s = _run(prj, {"map": src.id}, dict(operation="shift", shift_z=-6.0, shift_units="A"))
    o, w = where(j)
    assert np.allclose(o, og) and np.allclose(w, world + [0, 0, -6.0], atol=0.05) and "(0, 0, 0)" not in s["origin"]
    j, _ = _run(prj, {"map": src.id}, dict(operation="crop_pad", box=32, centre_on="point",
                                            centre_point="39,31.5,42"))
    assert np.allclose(where(j)[1], world, atol=0.05)
    j, _ = _run(prj, {"map": src.id}, dict(operation="resample", apix=3.0))
    assert np.allclose(where(j)[1], world, atol=0.1)


def test_region_frame_is_followed_by_the_operations_that_keep_it(prj):
    """A map made in a re-centred region's frame (summary `frame`, frames.frame_of) keeps that frame through the
    VolumeTools operations that leave it on its box centre (filter, invert, resample, a crop / pad about the centre):
    frame_of of the VolumeTools job, and of a MaskCreate made on it, is the input's - before, they were read as
    consensus-frame maps, the region's offset away. A shifted map, a box cut about another point and a flipped map are
    not in the input's frame (no frame claimed); an aligned map is on its reference's grid: the reference's frame."""
    from celeris.frames import frame_of, origin_for
    from celeris.maputil import mrc_origin, write_mrc
    apix, n = 1.5, 48
    fr = dict(kind="region", centre_a=[12.0, -30.0, 45.0], world_centre_a=[112.0, 70.0, 145.0], of="consensus")
    v = _blobs(n, [(3.0, -4.0, 5.0, 2.5), (-6.0, 2.0, 1.0, 3.0), (2.0, 7.0, -5.0, 2.0)])
    src = prj.new_job("Refine3D", dict(particles=0, sym="C1"), [], "region")
    write_mrc(src.out("map_nomask.mrc"), v, apix, origin_a=origin_for(fr, n, apix))
    prj.set_status(src, "finished", dict(resolution_a=8.0, sym="C1", frame=fr))
    plain = _map_job(prj, v, apix, label="consensus")
    assert frame_of(prj, src) == fr and frame_of(prj, plain) is None
    for st in (dict(operation="filter", filter_res_a=8.0), dict(operation="invert"), dict(operation="resample", apix=3.0),
               dict(operation="crop_pad", box=32)):
        j, s = _run(prj, {"map": src.id}, st)
        assert frame_of(prj, j) == fr and s["frame"] == fr, st
        m = j.find("map.mrc")                               # (and its header puts it there, on any box / pixel size)
        import mrcfile
        with mrcfile.open(m, header_only=True) as f:
            nb, ap = int(f.header.nx), float(f.voxel_size.x)
        assert np.allclose(mrc_origin(m, ap), origin_for(fr, nb, ap), atol=1e-3), st
    mk = prj.new_job("MaskCreate", dict(map=str(j.id)), [j], "on it")
    assert frame_of(prj, mk) == fr
    assert frame_of(prj, _run(prj, {"map": plain.id}, dict(operation="filter", filter_res_a=8.0))[0]) is None
    for st in (dict(operation="shift", shift_z=-6.0, shift_units="A"), dict(operation="flip_hand"),
               dict(operation="crop_pad", box=32, centre_on="point", centre_point="30,24,24")):
        j, s = _run(prj, {"map": src.id}, st)
        assert frame_of(prj, j) is None and "frame" not in s, st
    j, s = _run(prj, {"map": src.id, "reference": plain.id}, dict(operation="align", local=True, max_angle_deg=6.0))
    assert frame_of(prj, j) is None and "frame" not in s
    j, s = _run(prj, {"map": plain.id, "reference": src.id}, dict(operation="align", local=True, max_angle_deg=6.0))
    assert frame_of(prj, j) == fr
    j, s = _run(prj, {"map": plain.id}, dict(operation="align", local=True, max_angle_deg=6.0,   # the same map
                                            reference_path=prj.rel(src.find("map_nomask.mrc"))))       # as a file
    assert frame_of(prj, j) == fr


def test_symmetrize_upsamples_the_map_once(monkeypatch):
    """symmetrize_map reads every operator's copy from one 2x Fourier-upsampled map (it made that copy again for each
    operator: 23 times for O), and the result is the one transform_map gives operator by operator."""
    import torch
    from celeris import voltools as vt
    from celeris.abinitio import symmetry_ops
    v = torch.randn(40, 40, 40, generator=torch.Generator().manual_seed(0))
    calls = []
    real = vt.fourier_resize
    monkeypatch.setattr(vt, "fourier_resize", lambda a, m: (calls.append(m), real(a, m))[1])
    out, ccs = vt.symmetrize_map(v, "O")
    assert calls == [80], calls
    ops = symmetry_ops("O")
    ref = sum(v if torch.allclose(g, torch.eye(3)) else vt.transform_map(v, g).cpu() for g in ops) / len(ops)
    # (on a GPU machine the maps are made on the GPU and the sum there adds in another order: the same within rounding)
    same = torch.equal(out, ref) if out.device.type == "cpu" else torch.allclose(out.cpu(), ref, rtol=0, atol=1e-5)
    assert same and len(ccs) == len(ops)


def test_regrid_nearest_is_the_three_index_selects():
    import torch
    from celeris.masking import nearest_index, regrid_nearest
    import numpy as np
    lab = torch.randint(0, 13, (24, 24, 24), generator=torch.Generator().manual_seed(1), dtype=torch.int32)
    for size in (48, 31, 17):
        idx = torch.as_tensor(nearest_index(np.arange(size), size, 24))
        assert torch.equal(regrid_nearest(lab, size), lab.index_select(0, idx).index_select(1, idx).index_select(2, idx))
