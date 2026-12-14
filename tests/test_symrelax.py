# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D symmetry relaxation (sym_relax) on a simulated pseudo-C4 particle: four copies of a subunit about z and a
small protein bound to one of them. The start poses are the truth's, each turned by a random one of the four C4
copies (what a C4 refinement leaves: it cannot tell the copies apart), the start map the C4 average. Refined with C4
imposed, then relaxed to C1 in the same job, the particles must take the copy that puts the bound protein where it is
(scored as test_abinitio's consistency: the share within 10 deg of the truth up to one common rotation; a refinement
that does not break the symmetry stays near 1/4). The copies and refusals are checked on the CPU.

    pytest -q tests/test_symrelax.py
"""
import os
import sys

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu, particlestore
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

sys.path.insert(0, os.path.dirname(__file__))

BOX, APIX, N, NOISE = 64, 3.0, 2400, 1.4
DEFOCUS = (9000.0, 14000.0, 19000.0, 24000.0)
_r = np.random.default_rng(5)
SUBUNIT = [tuple(np.array([10.0, 0, 0]) + _r.uniform(-4.5, 4.5, 3)) + (_r.uniform(1.0, 1.5), _r.uniform(0.7, 1.1))
           for _ in range(10)]
BOUND = [(17.5, 3.0, 6.0, 2.2, 1.0), (19.0, -1.5, 9.0, 2.0, 0.9)]     # next to subunit 0 only


def _volume(blobs, b=BOX):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _c4(blobs):
    out = []
    for R in ab.symmetry_ops("C4"):
        for x, y, z, s, a in blobs:
            p = R @ torch.tensor([x, y, z], dtype=torch.float32)
            out.append((float(p[0]), float(p[1]), float(p[2]), s, a))
    return out


def _consistency(A_est, A_true):
    best = 0.0
    Q = A_est.transpose(1, 2) @ A_true
    for G in Q[torch.randperm(len(Q), generator=torch.Generator().manual_seed(0))[:200]]:
        tr = (G.T[None] @ Q).diagonal(dim1=-2, dim2=-1).sum(-1)
        d = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
        best = max(best, float((d < 10).float().mean()))
    return best


def test_relax_copies_are_cosets_and_refusals():
    from celeris.jobs import Refine3DSettings, check_refine3d, relax_copies
    assert len(relax_copies("D2", "C1")) == 4 and len(relax_copies("C4", "C2")) == 2 and len(relax_copies("O", "C4")) == 6
    assert len(relax_copies("I", "C1")) == 60 and len(relax_copies("D7", "C7")) == 2
    ops = relax_copies("D2", "C2").double()
    assert torch.allclose(ops[0], torch.eye(3, dtype=ops.dtype))           # the pose itself first
    H = ab.symmetry_ops("C2").double()                                    # the other copy is not in the kept group
    assert float((H - ops[1][None]).abs().amax((1, 2)).min()) > 0.5
    with pytest.raises(ValueError, match="not a subgroup"):
        relax_copies("D2", "C3")
    for bad, why in ((dict(sym="C1"), "nothing to relax"), (dict(sym="C4", relax_to="C4"), "sym itself"),
                     (dict(sym="C4", relax_to="C3"), "not a subgroup"), (dict(sym="C4", relax_iters=0), "at least 1")):
        with pytest.raises(ValueError, match=why):
            check_refine3d(Refine3DSettings(sym_relax=True, **bad))
    check_refine3d(Refine3DSettings(sym="D2", sym_relax=True, relax_to="C2"))
    from celeris.refinecore import engine_args, unsupported
    assert "relax_sym" in unsupported(Refine3DSettings)                   # Refine3D relaxes its own sym
    assert "relax_ops" not in engine_args(Refine3DSettings(sym="C4", sym_relax=True), log=lambda *a: None)


def test_relax_to_an_axis_off_z_turns_the_frame():
    """relax_to Cn for an n-fold of sym that is not on z (I -> C5, I / O -> C3): the n-fold nearest z, the rotation R
    that puts it on z, and sym's operators in that frame hold Cn about z - 60 / 5 = 12 copies, 60 / 3 = 20, 24 / 3 = 8;
    in a frame that has the axis on z already (I3: a 5-fold on z) no turn."""
    from celeris.jobs import relax_copies, relax_frame
    assert relax_frame("I3", "C5") is None and len(relax_copies("I3", "C5")) == 12
    assert relax_frame("I", "C2") is None                                  # (I2: 2-folds on x, y, z)
    for sym, to, k in (("I", "C5", 12), ("I1", "C5", 12), ("I", "C3", 20), ("O", "C3", 8), ("T", "C2", 6)):
        fr = relax_frame(sym, to)
        if fr is None:
            assert len(relax_copies(sym, to)) == k
            continue
        R, w = fr
        assert np.allclose(R.numpy() @ w, [0, 0, 1], atol=1e-6) and w[2] >= 0
        ops = relax_copies(sym, to, R)
        assert len(ops) == k and torch.allclose(ops[0], torch.eye(3), atol=1e-5)
        G = R @ ab.symmetry_ops(sym).double() @ R.T                        # Cn about z is in the turned group
        for h in ab.symmetry_ops(to).double():
            assert float((G - h[None]).abs().amax((1, 2)).min()) < 1e-4
    with pytest.raises(ValueError, match="not a subgroup"):
        relax_frame("D2", "C3")
    with pytest.raises(ValueError, match="not a subgroup"):
        relax_frame("O", "D3")


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    if not gpu.count():
        pytest.skip("needs a GPU (or CELERIS_DEVICE=cpu)")
    from celeris import jobs
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("symrelax")
    g = torch.Generator().manual_seed(3)
    V = ab.Volume(BOX, dev)
    V.set_real(_volume(_c4(SUBUNIT) + BOUND).to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A_true = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 6.0
    mic = torch.arange(N) % len(DEFOCUS)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 4], ctf_p[:, 5] = 150.0, 1
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)
    c = ctf_2d(ctf_p.to(dev), optics, fy, fx, BOX * APIX)
    e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None].to(dev) + fy[None, :, None] * t[:, 1, None, None].to(dev)))
    x = torch.fft.irfft2(V.project(A_true.to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu()
    x = x / float(x.std())
    x = (x + NOISE * torch.randn(x.shape, generator=g)).numpy()

    prj = Project(str(tmp / "prj"))
    particlestore.set_project_format(prj, "mrcs")
    movies = []
    for i in range(len(DEFOCUS)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=110.0,
                                     dark=True), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 300.0 * (k % 40), 300.0 + 300.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    # the symmetric consensus as a start: each particle at a random C4 copy of its pose, the C4 average as the map
    S = ab.symmetry_ops("C4")
    A_start = A_true @ S[torch.randint(0, 4, (N,), generator=g)]
    half = (torch.randperm(N, generator=g) % 2).numpy()
    st = prj.new_job("Refine3D", dict(particles=ex.id, sym="C4"), [ex], "c4_start")
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A_start))
    prj.table(st, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic.numpy() + mids[0])
    avg = _volume(_c4(SUBUNIT) + _c4(BOUND)) * 1.0
    avg = avg - 0.75 * _volume(_c4(BOUND))                  # the bound protein at a quarter of its weight on each copy
    ab._save_mrc(st.out("map_nomask.mrc"), avg, APIX)
    prj.set_status(st, "finished", dict(resolution_a=12.0, sym="C4"))
    return dict(prj=prj, ex=ex, st=st, uid=uid, A_true=A_true, jobs=jobs)


def _final_poses(prj, j, uid, A_true):
    P = prj.table(j, "particles").read(["uid", "rot", "tilt", "psi"])
    o = np.argsort(uid)
    i = o[np.searchsorted(uid[o], np.asarray(P["uid"]))]
    A = ab.euler_to_matrix(torch.tensor(np.asarray(P["rot"])), torch.tensor(np.asarray(P["tilt"])),
                           torch.tensor(np.asarray(P["psi"])))
    return A.float(), A_true[torch.as_tensor(i)].float()


def test_refine3d_relaxes_c4_in_the_same_job(sim):
    jobs, prj = sim["jobs"], sim["prj"]
    common = dict(sym="C4", n_iter=3, res_start_a=12.0, drop_frac=0.0, local_reg=False, sharpen=False)
    out = {}
    for tag, extra in (("c4", {}), ("relaxed", dict(sym_relax=True, relax_iters=6))):
        j = jobs.refine3d_job(prj, sim["ex"], sim["st"], sim["st"], jobs.Refine3DSettings(**common, **extra), label=tag)
        summ = jobs.run_refine3d(prj, j, log=lambda *a: None)
        out[tag] = (_consistency(*_final_poses(prj, j, sim["uid"], sim["A_true"])), summ)
        print(tag, round(out[tag][0], 3), summ.get("sym_relax"))
    assert out["c4"][0] < 0.45, out["c4"][0]                              # C4 cannot tell the copies apart
    assert out["relaxed"][0] >= 0.8, out["relaxed"][0]        # (5 runs, cluster A5000 / RTX 4500: 0.84, 0.87, 1.00 x 3)
    rec = out["relaxed"][1]["sym_relax"]
    assert out["relaxed"][1]["sym"] == "C1" and out["relaxed"][1]["sym_requested"] == "C4"
    assert rec["sym_from"] == "C4" and rec["copies"] == 4 and rec["iterations"] == 6
    ag = rec["asymmetry"]                       # the halves put the bound protein in the same copy (noise: ~0)
    assert ag is not None and ag["r"] > 0.3, ag
    assert out["c4"][1].get("sym_relax") is None


def test_align_classes_finds_the_turn():
    """Reconstruct align_classes: a class map that is another class's turned by a C4 operator is brought back by the
    operator class_operators picks (correlation ~1, identity lower)."""
    import torch
    from celeris import abinitio as ab
    from celeris.reconstruct import class_operators
    n = 32
    g = torch.arange(n, dtype=torch.float32) - n // 2
    z, y, x = torch.meshgrid(g, g, g, indexing="ij")
    v = torch.exp(-((x - 7) ** 2 + (y - 2) ** 2 + (z - 3) ** 2) / 8) + 0.6 * torch.exp(-((x + 2) ** 2 + (y + 8) ** 2 + z ** 2) / 6)
    ops = ab.symmetry_ops("C4").double()
    for k_true in (1, 2, 3):
        V = ab.Volume(n, torch.device("cpu"))
        V.set_real(v)
        V.rotate(ops[k_true].float())
        res = class_operators([v, V.real()], ops, 0)
        k, cc, ccs = res[1]
        assert res[0][0] == 0 and cc > 0.95 and ccs[0] < cc - 0.2, (k_true, k, cc, ccs)
        W = ab.Volume(n, torch.device("cpu"))               # the chosen turn undoes the known one
        W.set_real(V.real())
        W.rotate(ops[k].float())
        assert float(((W.real() - v) ** 2).sum() / (v ** 2).sum()) < 0.1
    # in a mask, on a map with an offset: each map centred inside the mask (a whole-box mean would leave the offset)
    m = ((x - 7) ** 2 + (y - 2) ** 2 + (z - 3) ** 2 < 36).float()
    for k_true in (1, 3):
        V = ab.Volume(n, torch.device("cpu"))
        V.set_real(v)
        V.rotate(ops[k_true].float())
        res = class_operators([v + 5.0, V.real() + 5.0], ops, 0, mask=m)
        assert res[0] == (0, res[0][2][0], res[0][2])       # the reference keeps the identity
        assert res[1][0] == (4 - k_true) % 4 and res[1][1] > 0.95 and res[1][2][0] < 0.5, (k_true, res[1])
    from celeris.reconstruct import ReconstructSettings, align_classes_refusal, check_reconstruct
    assert align_classes_refusal("") is None and align_classes_refusal("c4") is None and align_classes_refusal("I3") is None
    for bad in ("C1", "X2", "C0"):
        assert align_classes_refusal(bad)
        with pytest.raises(ValueError, match="align_classes"):
            check_reconstruct(ReconstructSettings(align_classes=bad))
