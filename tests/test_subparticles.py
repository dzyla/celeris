# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Localized reconstruction (SubParticles) on a simulated icosahedral particle with one unique vertex (a GPU: ~20 s;
CELERIS_DEVICE=cpu runs it on the CPU, slower; test_geometry_counts_and_positions alone is CPU-only and fast).

The phantom: an icosahedral capsid (60 copies of a few blobs, 12 penton blobs on the 5-fold axes) with a "portal" -
an extra knob outside ONE of the 12 vertices. Particles at random poses, shifts and defocus are pasted into micrographs
(dark protein, white noise), extracted, and given the poses an icosahedral refinement would find: the true pose times
a random symmetry operator per particle (any copy fits the symmetric map; the I map smears the portal over all 12
vertices). Then:
  - geometry: the 5-fold vertex vector gives 12 unique sub-particles per particle (60 operators), 3-fold 20, 2-fold
    30, a general point 60; positions, orientations and heights follow (A S v);
  - SubParticles from the micrographs (and from the particle images) of the 5-fold vertex: uids / halves of the
    particles kept, the vertex at the box centre, the subtraction removes the rest of the capsid;
  - For Class3D in C1 without alignment, the test compares vertex assignments with the simulated portal positions
    and checks the density of the knob in each class map.

    pytest -q tests/test_subparticles.py
"""

import math

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE = 96, 4.0, 1200, 1.2
R_CAPSID, R_VERTEX = 112.0, 124.0          # A
MIC, STEP = 1024, 112                      # micrograph size, particle spacing (px)
DEFOCUS = (11000.0, 15000.0, 19000.0, 23000.0)
U5 = None                                  # the portal's vertex direction (a 5-fold axis of RELION's I)


def _axes(order):
    from celeris.subparticles import symmetry_axes
    return [a for a, n in symmetry_axes("I") if n == order]


def _blobs():
    """(centres (m, 3) A, sigma A, amplitude) of the capsid and of the portal (in the map frame)."""
    ops = ab.symmetry_ops("I").double().numpy()
    rng = np.random.default_rng(7)
    base = []
    for _ in range(4):                     # an asymmetric unit's blobs, general positions on the shell
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        base.append(d * (R_CAPSID + rng.uniform(-6, 6)))
    cap = np.concatenate([ops @ p for p in base])
    u5 = _axes(5)[0]
    if u5[2] < 0:
        u5 = -u5
    pent = np.unique(np.round(ops @ (u5 * R_VERTEX), 4), axis=0)
    portal = np.stack([u5 * (R_VERTEX + 22.0), u5 * (R_VERTEX + 34.0), u5 * (R_VERTEX + 22.0) + 9.0 * _perp(u5)])
    return cap, pent, portal, u5


def _perp(u):
    p = np.cross(u, [1.0, 0, 0])
    return p / np.linalg.norm(p)


def _volume(groups, b=BOX):
    r = (torch.arange(b, dtype=torch.float32) - b // 2) * APIX
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cen, sig, amp in groups:
        for c in cen:
            v += amp * torch.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * sig * sig))
    return v


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    import mrcfile
    from celeris import pipeline as pl
    from celeris import picking as pk
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("subparticles")
    cap, pent, portal, u5 = _blobs()
    vol_sym = _volume([(cap, 7.0, 1.0), (pent, 6.0, 1.2)])
    vol_true = vol_sym + _volume([(portal, 5.0, 1.6)])
    V = ab.Volume(BOX, dev)
    V.set_real(vol_true.to(dev))
    g = torch.Generator().manual_seed(11)
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A_true = ab.euler_to_matrix(rot, tilt, psi).float()
    t = (torch.rand(N, 2, generator=g) - 0.5) * 8.0
    per = (MIC // STEP) ** 2
    n_mic = math.ceil(N / per)
    mic_of = np.arange(N) // per
    dfz = np.array([DEFOCUS[m % len(DEFOCUS)] for m in range(n_mic)])
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.as_tensor(dfz[mic_of], dtype=torch.float32)
    ctf_p[:, 5] = 1
    ctf_p[:, 4] = 150.0
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)
    imgs = []
    for i in range(0, N, 200):
        c = ctf_2d(ctf_p[i:i + 200].to(dev), optics, fy, fx, BOX * APIX)
        tt = t[i:i + 200].to(dev)
        e = torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        imgs.append(torch.fft.irfft2(V.project(A_true[i:i + 200].to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu())
    imgs = torch.cat(imgs)
    imgs = imgs / imgs.std()
    # micrographs: dark protein, particles on a grid
    prj = Project(str(tmp / "prj"))
    movies = []
    for m in range(n_mic):
        f = tmp / "raw" / f"mov_{m:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(m).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, bin=1, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    rng = np.random.default_rng(3)
    pick = np.zeros((N, 2))
    for m, mid in enumerate(mids):
        mic = np.zeros((MIC, MIC), np.float32)
        sel = np.flatnonzero(mic_of == m)
        for q, i in enumerate(sel):
            cx, cy = 60 + STEP * (q % (MIC // STEP)), 60 + STEP * (q // (MIC // STEP))
            mic[cy - BOX // 2:cy + BOX // 2, cx - BOX // 2:cx + BOX // 2] -= imgs[i].numpy()
            pick[i] = (cx * APIX, cy * APIX)
        mic += NOISE * rng.standard_normal(mic.shape).astype(np.float32)
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        with mrcfile.new(path, overwrite=True) as f:
            f.set_data(mic)
            f.voxel_size = APIX
        prj.add_micrograph(mc, mid, path, APIX, (MIC, MIC), pp.CTFFit(dfz[m], dfz[m], 0.0, 8.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX,
                                     particle_a=2 * (R_VERTEX + 40), dark=True), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for m, mid in enumerate(mids):
        sel = np.flatnonzero(mic_of == m)
        with mrcfile.open(prj.abs(prj.micrographs(mc).set_index("movie_id").loc[mid, "path"])) as f:
            mic_t = torch.as_tensor(np.asarray(f.data, np.float32), device=dev)
        x = pk.extract(mic_t, APIX, pick[sel], BOX, dark=True, diameter_a=2 * (R_VERTEX + 40))
        uid[sel] = prj.add_particles(ex, mid, pick[sel], x, APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    # the icosahedral refinement: true pose x a random operator, the I-averaged map (portal at 1/12 everywhere)
    ops = ab.symmetry_ops("I").float()
    j_op = torch.randint(0, 60, (N,), generator=g)
    A_ref = A_true @ ops[j_op]
    half = (torch.randperm(N, generator=g) % 2).numpy()
    rf = prj.new_job("Refine3D", dict(particles=ex.id, sym="I"), [ex], "icos")
    rr, tt_, pp_ = (v.numpy() for v in ab.matrix_to_euler(A_ref))
    prj.table(rf, "particles").write(dict(uid=uid, rot=rr, tilt=tt_, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic_of + mids[0])
    smear = vol_sym + _volume([(np.concatenate([ab.symmetry_ops("I").double().numpy() @ p for p in portal]), 5.0,
                                1.6 / 60 * 5)])         # the portal averaged over the 60 operators (12 vertices x 5)
    rr_ = (torch.arange(BOX) - BOX // 2).float()
    zz, yy, xx = torch.meshgrid(rr_, rr_, rr_, indexing="ij")
    sph = (torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2) * APIX < R_VERTEX + 50).float()
    for nm, v in (("map_nomask", smear), ("map", smear * sph), ("half1_unfil", smear), ("half2_unfil", smear),
                  ("mask", sph)):
        ab._save_mrc(rf.out(f"{nm}.mrc"), v, APIX)
    prj.set_status(rf, "finished", dict(resolution_a=10.0, resolution_solvent_mask_a=10.0, sym="I", box=BOX,
                                        apix=APIX))
    return dict(prj=prj, ex=ex, rf=rf, uid=uid, A_true=A_true, A_ref=A_ref, t=t, half=half, u5=u5,
                vol_true=vol_true, portal=portal)


def test_geometry_counts_and_positions():
    from celeris.subparticles import geometry, rotation_to_z, snap_vector, symmetry_axes
    ax = symmetry_axes("I")
    assert sorted(n for _, n in ax) == [2] * 15 + [3] * 10 + [5] * 6
    g = torch.Generator().manual_seed(1)
    A0 = ab.euler_to_matrix(torch.rand(5, generator=g) * 360, torch.rand(5, generator=g) * 180,
                            torch.rand(5, generator=g) * 360).float()
    t = np.zeros((5, 2))
    for order, per in ((5, 12), (3, 20), (2, 30)):
        a = next(a for a, n in ax if n == order)
        G = geometry(A0, t, [a * 100.0], "I")
        assert len(G["i"]) == 5 * per, (order, len(G["i"]))
    v = np.array([30.0, -50.0, 70.0])
    G = geometry(A0, t, [v], "I", unique=True)
    assert len(G["i"]) == 5 * 60
    # position / height = (A S v), orientation A S R^T: the vector seen along the sub-particle's own z
    ops = ab.symmetry_ops("I").double()
    R = torch.as_tensor(rotation_to_z(v))
    for r in (0, 77, 299):
        i, k = G["i"][r], G["k"][r]
        p = (A0[i].double() @ ops[k] @ torch.as_tensor(v)).numpy()
        assert np.allclose(G["offset"][r], p[:2], atol=1e-3) and abs(G["height"][r] - p[2]) < 1e-3
        Ap = G["A"][r].double()
        assert torch.allclose(Ap, A0[i].double() @ ops[k] @ R.T, atol=1e-5)
        assert torch.allclose(Ap @ torch.tensor([0, 0, np.linalg.norm(v)]).double(), torch.as_tensor(p), atol=1e-3)
    # snapping: a point 3 deg off a 5-fold axis moves onto it
    a5 = next(a for a, n in ax if n == 5)
    off = a5 * 100.0 + _perp(a5) * 100.0 * math.tan(math.radians(3))
    s_, n_ = snap_vector(off, "I", 5.0)
    assert n_ == 5 and np.allclose(s_ / np.linalg.norm(s_), a5, atol=1e-6)
    assert snap_vector(off, "I", 1.0)[1] == 1
    # random copies: poses all in one asymmetric unit (identity) still give each vertex its 5 turns about the axis
    a5 = next(a for a, n in ax if n == 5)
    Gr = geometry(torch.eye(3).repeat(200, 1, 1), np.zeros((200, 2)), [a5 * 100.0], "I", rng=np.random.default_rng(0))
    assert len(Gr["i"]) == 200 * 12 and len(np.unique(Gr["k"])) == 60
    # overlap: rows of one particle closer than the distance in projection are both dropped, other particles' not
    from celeris.subparticles import overlapping
    i = np.array([0, 0, 0, 1, 1])
    off2 = np.array([[0, 0], [5, 0], [50, 0], [0, 0], [5, 50.0]])
    assert overlapping(i, off2, 10.0).tolist() == [True, True, False, False, False]
    # beam angle: a vector along the beam is 0 deg (and its height |v|), one across it 90 deg
    G2 = geometry(torch.eye(3)[None], np.zeros((1, 2)), [np.array([0, 0, 50.0]), np.array([50.0, 0, 0])], "C1")
    assert np.allclose(sorted(G2["angle"]), [0, 90]) and np.allclose(sorted(G2["height"]), [0, 50])


def _truth_portal(sim, t, s_rows):
    """Per sub-particle row: is it the portal vertex? Its 3D position A_ref S_k v vs the portal's A_true u5 r."""
    uid = sim["uid"]
    o = np.argsort(uid)
    i = o[np.searchsorted(uid[o], t["uid"])]
    A = ab.euler_to_matrix(torch.tensor(t["rot"]), torch.tensor(t["tilt"]), torch.tensor(t["psi"])).double()
    zaxis = A[:, :, 2].numpy()                                      # A' e_z = A S v / |v| (align_z)
    true = (sim["A_true"][i].double() @ torch.as_tensor(sim["u5"])).numpy()
    return (zaxis * true).sum(1) > math.cos(math.radians(5))


def test_windows_outside_the_parent_box_are_zero():
    """subparticles._windows: a window that reaches past the parent image is zero there, also when it lies wholly
    outside (offsets beyond the box read a neighbouring image's pixels, or raised past the last image); windows that
    overlap the image are as before."""
    from celeris.subparticles import _windows
    b, nb, m = 32, 16, 3
    X = torch.arange(1, m * b * b + 1, dtype=torch.float32).reshape(m, b, b)       # (no zero inside an image)
    P = torch.zeros(m, 5 * b, 5 * b)
    P[:, 2 * b:3 * b, 2 * b:3 * b] = X                                            # the oracle: far zero padding

    def want(i, oy, ox):
        y0, x0 = 2 * b + b // 2 + oy - nb // 2, 2 * b + b // 2 + ox - nb // 2
        return P[i, y0:y0 + nb, x0:x0 + nb]

    offs = [0, 8, -8, 16, 17, -17, 18, -18, 20, -20, 23, -23, 24, -24, 25, 30, -30, b, -b, 60, -60]
    for i in range(m):
        for oy in offs:
            for ox in (0, 5, -19, 30, -30, 60):
                got = _windows(X, torch.tensor([i]), np.array([oy]), np.array([ox]), nb)[0]
                assert torch.equal(got, want(i, oy, ox)), (i, oy, ox)
    src = torch.tensor([0, 1, 2, 1])
    got = _windows(X, src, np.array([b, -30, 60, 3]), np.array([0, 30, -60, -4]), nb)
    assert not got[:3].any() and torch.equal(got[3], want(1, 3, -4))


def test_subparticles_from_micrographs_and_class3d(sim):
    import mrcfile
    from celeris import jobs
    from celeris.class3d import Class3DSettings, class3d_job, run_class3d
    prj, rf = sim["prj"], sim["rf"]
    u5 = sim["u5"]
    v_corner = u5 * (R_VERTEX + 14.0) + _perp(u5) * 4.0 + (BOX // 2) * APIX     # picked 2 deg off the axis
    j = jobs.new_job(prj, "SubParticles", {"poses": rf.id},
                     dict(vectors=", ".join(f"{x:.2f}" for x in v_corner), diameter_a=110.0, box=40,
                          source="micrographs", sharpen=False))
    assert j.params["group"] == "I" and j.params["sym"] == "C1" and j.params["particles"] == sim["ex"].id
    summ = jobs.registry()["SubParticles"].run(prj, j, log=lambda *a: None)
    assert summ["vectors"][0]["axis_order"] == 5 and summ["source"] == "micrographs", summ
    assert summ["rows"] == 12 * N - summ["dropped"]["outside"], summ
    P = prj.particles(j)
    assert {"uid", "copy", "rot", "tilt", "psi", "shift_x_a", "half", "height_a", "defocus_u"} <= set(P.columns)
    assert int(P["box"].iloc[0]) == 40
    o = np.argsort(sim["uid"])
    i = o[np.searchsorted(sim["uid"][o], P["uid"].to_numpy())]
    assert np.array_equal(P["half"].to_numpy().astype(int), sim["half"][i])          # each particle's half kept
    assert P.groupby("uid")["copy"].nunique().max() == 12
    # defocus per row: the particle's plus the height (height_sign +1)
    dz = P["defocus_u"].to_numpy() - prj.particles(sim["ex"]).set_index("uid").loc[P["uid"], "defocus_u"].to_numpy()
    assert np.allclose(dz, P["height_a"].to_numpy(), atol=0.5)
    # the vertex is at each box's centre: the box centre + shift = the particle centre + (A S v)_xy
    E = prj.particles(sim["ex"]).set_index("uid").loc[P["uid"]]
    c = E[["x_a", "y_a"]].to_numpy() + sim["t"][i].numpy()
    A = ab.euler_to_matrix(torch.tensor(P["rot"].to_numpy()), torch.tensor(P["tilt"].to_numpy()),
                           torch.tensor(P["psi"].to_numpy())).double()
    vv = np.linalg.norm(u5 * (R_VERTEX + 14.0))
    want = c + (A @ torch.tensor([0, 0, vv]).double())[:, :2].numpy()
    got = P[["x_a", "y_a"]].to_numpy() + P[["shift_x_a", "shift_y_a"]].to_numpy()
    assert np.abs(got - want).max() < 0.15, np.abs(got - want).max()     # (float32 tables)
    # the localized reconstruction: a map job, with the FSC set and a half-set record (no uid in both halves)
    assert j.find("map.mrc") and j.find("half1_unfil.mrc") and j.find("fsc.json") and j.find("mask.mrc")
    assert summ["resolution_solvent_mask_a"] < 14.0, summ["resolution_solvent_mask_a"]
    assert summ.get("fsc_set") and summ["validation"]["status"] in ("verified", "unknown"), summ.get("validation")
    assert not {r["code"] for r in summ["validation"]["reasons"]} & {"image_in_both_halves", "near_duplicates_in_both_halves"}
    from celeris import jobinputs as ji
    assert {"images", "poses", "map", "halves", "mask"} <= ji.holds(prj, prj.job(j.id))
    assert jobs.duplicate_distance(prj, j) == 0.0 and prj.aligned_particles(j).id == j.id
    portal = _truth_portal(sim, prj.table(j, "particles").read(), None)
    assert abs(portal.mean() - 1 / 12) < 0.01, portal.mean()
    # Compare the smaller Class3D class with the simulated portal vertices.
    cj = class3d_job(prj, j, j, j, Class3DSettings(n_classes=2, res_a=12.0, n_iter=15, sharpen=False))
    run_class3d(prj, cj, log=lambda *a: None)
    ct = prj.table(cj, "particles").read()
    pt = _truth_portal(sim, ct, None)
    cls = np.asarray(ct["cls"]).astype(int)
    k = int(np.argmin(np.bincount(cls, minlength=2)))
    acc = float(((cls == k) == pt).mean())
    recall = float((cls[pt] == k).mean())
    prec = float(pt[cls == k].mean())
    # the knob: density above the vertex (sub-particle frame: along +z) in that class's map vs the other's
    maps = []
    for c_ in (k, 1 - k):
        with mrcfile.open(cj.find(f"class{c_ + 1:02d}_map_nomask.mrc"), permissive=True) as f:
            maps.append(np.asarray(f.data, np.float32))
    nb = maps[0].shape[0]
    ap_c = 40 * APIX / nb
    zc = nb // 2 + int(round(14.0 / ap_c))
    knob = [float(m[zc - 1:zc + 2, nb // 2 - 1:nb // 2 + 2, nb // 2 - 1:nb // 2 + 2].mean() / m.std()) for m in maps]
    print(f"\n[test] sub-particles {summ['rows']:,} ({summ['seconds']} s), localized reconstruction "
          f"{summ['resolution_solvent_mask_a']} A; Class3D portal class {np.bincount(cls)[k]:,} rows "
          f"(truth {int(pt.sum()):,}): accuracy {acc:.3f}, recall {recall:.3f}, precision {prec:.3f}; knob "
          f"{knob[0]:.2f} vs {knob[1]:.2f} sd")
    assert acc > 0.95 and recall > 0.85 and prec > 0.85, (acc, recall, prec)
    assert knob[0] > knob[1] + 1.0, knob
    sim["sub"] = j
    sim["class3d"] = cj


def test_subparticles_from_particle_images_subtracted(sim):
    """source particles: the vertex windows cut from the extracted particle images, the rest of the capsid subtracted
    - against the truth's vertex region alone (the portal-free I-symmetric part within the kept sphere, projected
    with each row's pose and CTF), the subtracted images correlate better than the unsubtracted ones."""
    from celeris import jobs, particlestore
    from celeris.subparticles import local_map, rotation_to_z
    prj, rf = sim["prj"], sim["rf"]
    u5 = sim["u5"]
    vv = u5 * (R_VERTEX + 14.0)
    out = {}
    for sub in (False, True):
        j = jobs.new_job(prj, "SubParticles", {"poses": rf.id},
                         dict(vectors=", ".join(f"{x:.2f}" for x in vv), origin="centre", diameter_a=110.0, box=40,
                              source="particles", subtract=sub, reconstruct=False, max_particles=300,
                              height_defocus=False))
        summ = jobs.registry()["SubParticles"].run(prj, j, log=lambda *a: None)
        assert summ["source"] == "particles" and summ["subtracted"] == sub, summ
        from celeris import jobinputs as ji
        assert "map" not in ji.holds(prj, prj.job(j.id)) and "images" in ji.holds(prj, prj.job(j.id))   # no reconstruct
        P = prj.particles(j)
        y = particlestore.read_rows(P["stack"].to_numpy(), P["slice"].to_numpy(), where=prj.abs)   # any stack format
        out[sub] = (P, y, summ)
    P, y0, _ = out[False]
    _, y1, summ = out[True]
    # truth: the true map within the kept sphere about v, in the sub-particle frame, at each row's pose / CTF / shift
    dev = gpu.default()
    vt = sim["vol_true"].to(dev)
    from celeris.subparticles import _sphere
    keep = _sphere(BOX, APIX, vv, 55.0, 5.5, dev)
    L = local_map(vt * keep, APIX, vv, rotation_to_z(vv), 40, APIX)
    VL = ab.Volume(40, dev)
    VL.set_real(L)
    A = ab.euler_to_matrix(torch.tensor(P["rot"].to_numpy()), torch.tensor(P["tilt"].to_numpy()),
                           torch.tensor(P["psi"].to_numpy())).float().to(dev)
    c = torch.zeros(len(P), 6)
    c[:, 0] = c[:, 1] = torch.as_tensor(P["defocus_u"].to_numpy())
    c[:, 5] = 1
    fy, fx = freqs(40, dev)
    tt = torch.as_tensor(P[["shift_x_a", "shift_y_a"]].to_numpy(), dtype=torch.float32, device=dev)
    e = torch.exp(-1j * TWO_PI / (40 * APIX) * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
    truth = torch.fft.irfft2(VL.project(A) * ctf_2d(c.to(dev), Optics(300.0, 2.7, 0.1), fy, fx, 40 * APIX) * e,
                             s=(40, 40), norm="forward").cpu().numpy()

    def corr(a, b):
        a = a - a.mean((1, 2), keepdims=True)
        b = b - b.mean((1, 2), keepdims=True)
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    c0, c1 = corr(y0, truth), corr(y1, truth)
    print(f"\n[test] from the particle images: corr with the vertex alone {c0:.3f} unsubtracted, {c1:.3f} subtracted "
          f"(scale {summ.get('scale_median')}), {summ['rows']:,} rows")
    assert summ["rows"] == 12 * 300 - summ["dropped"]["outside"] and summ["rows"] > 0.5 * 12 * 300   # (boxes past the
                                                                    # particle box: side views of the vertex)
    # (0.109 -> 0.159 on an RTX PRO 6000, with this port and with the code before it alike)
    assert c1 > 1.3 * c0 and c1 > c0 + 0.03 and 0.6 < summ["scale_median"] < 1.6, (c0, c1, summ.get("scale_median"))


def test_refine_subparticles_downstream(sim):
    """Refine3D takes the SubParticles job as particles, poses and reference (C1, local; its own half maps start each
    half)."""
    from celeris import jobs
    if "class3d" not in sim:
        pytest.skip("needs the Class3D test's job")
    prj, cj = sim["prj"], sim["class3d"]
    j = sim["sub"]
    rj = jobs.new_job(prj, "Refine3D", {"particles": j.id, "poses": j.id, "reference": j.id},
                      dict(sym="C1", n_iter=2, sharpen=False, rescue_frac=0.0))
    summ = jobs.registry()["Refine3D"].run(prj, rj, log=lambda *a: None)
    print(f"\n[test] Refine3D of the sub-particles: {summ['resolution_solvent_mask_a']} A (start "
          f"{prj.summary_of(j)['resolution_solvent_mask_a']} A), median turn {summ.get('orientation_change_deg_median')}")
    assert summ["particles"] == prj.summary_of(j)["rows"]
    assert summ["resolution_solvent_mask_a"] < 15.0
    assert summ["start"] == "half maps", summ.get("start")              # each half set from its own half map
    assert summ["validation"]["parent"]["job"] == j.name, summ["validation"]
