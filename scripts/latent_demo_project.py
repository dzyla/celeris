# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A small project with a Modes3D job of KNOWN motion, to look at the volume explorer (web/latent.js) by eye.

    python scripts/latent_demo_project.py ROOT [--n 3000] [--iters 12] [--clusters] [--states]

Simulates particles (box 64, 4 A/px, CTF, noise SNR ~0.4; the blob particle of tests/test_modes.py) where
  - domain A (three blobs on one side) slides along y by u x 24 A, u uniform in [-1, 1] (continuous motion), and
  - domain B (two blobs on the other side) is either present or absent (two discrete states, 60 / 40 %),
solves the modes (modes.solve, 3 modes, 12 A, and both half sets for the reproducibility), and writes ROOT as a
project: an Extract-like particle job (uids only, no images), a Refine3D-like poses job (true poses, half sets), the
Modes3D job (mean, modes, mask, coordinates, summary as modes3d() writes them) and, with --clusters, a ModeMaps job's
summary and table (a two-cluster mixture; no reconstructions). Each particle's truth is in the Modes3D table as
true_u (domain A's shift) and true_b (domain B present: 1): colour the scatter by them. Runs on the CPU with
CELERIS_DEVICE=cpu or on a GPU.

--states (StatePathway's test): domain A sits in three states of KNOWN populations instead of sliding uniformly -
u = 0 (60 %), -0.6 (30 %) and +0.6 (10 %), each with sd 0.12 (true Delta G 0.69 and 1.79 kT, order -0.6 - 0 - +0.6:
B - A - C) - and domain B is always absent; true_state (0 / 1 / 2 = A / B / C) is in the table. The Modes3D table also
gets each coordinate's posterior sd (mode_k_sd) as modes3d() writes it.
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from celeris import abinitio as ab  # noqa: E402
from celeris import gpu  # noqa: E402
from celeris import modes as md  # noqa: E402
from celeris.engine import Optics, ctf_2d, freqs, ft_resize  # noqa: E402
from celeris.project import Project  # noqa: E402

BOX, APIX, NOISE = 64, 4.0, 1.5
_r = np.random.default_rng(7)
BASE = [tuple(_r.uniform(-13, 13, 3)) + (_r.uniform(1.8, 3.5), _r.uniform(0.6, 1.2)) for _ in range(14)]
DOMAIN_A = [(17.0, 2.0, 0.0, 3.0, 1.2), (15.0, -4.0, 3.0, 2.6, 1.0), (19.0, -1.0, -4.0, 2.6, 1.0)]
MOVE_A = torch.tensor([0.0, 6.0, 0.0])            # px at u = 1 (24 A)
DOMAIN_B = [(-16.0, 4.0, 6.0, 3.0, 1.3), (-18.0, -3.0, 2.0, 2.8, 1.1)]


def _volume(blobs, b=BOX):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


STATES = ((0.0, 0.12, 0.6), (-0.6, 0.12, 0.3), (0.6, 0.12, 0.1))     # (u, sd, population): --states


def simulate(n: int, seed: int = 4, states=None):
    dev = gpu.default()
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(n, generator=g) * 2 - 1
    b = (torch.rand(n, generator=g) < 0.4).float()
    state = None
    if states:
        pops = torch.tensor([s[2] for s in states], dtype=torch.float64)
        state = torch.multinomial(pops / pops.sum(), n, replacement=True, generator=g)
        mu = torch.tensor([s[0] for s in states], dtype=torch.float32)[state]
        sd = torch.tensor([s[1] for s in states], dtype=torch.float32)[state]
        u = mu + sd * torch.randn(n, generator=g)
        b = torch.zeros(n)
    vols = []
    for blobs in (BASE, DOMAIN_A, DOMAIN_B):
        V = ab.Volume(BOX, dev)
        V.set_real(_volume(blobs).to(dev))
        vols.append(V)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 8.0
    df = 10000 + 15000 * torch.rand(n, generator=g)
    ctf_p = torch.stack([df, df * 1.02, torch.rand(n, generator=g) * 180, torch.zeros(n), torch.zeros(n), torch.ones(n)], 1)
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    data = torch.empty((n, BOX, BOX // 2 + 1), dtype=torch.complex64, device=dev)
    for i in range(0, n, 500):
        s = slice(i, i + 500)
        AA, tt = A[s].to(dev), t[s].to(dev)
        e_t = torch.exp(-2j * np.pi / box_a * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        ctf = ctf_2d(ctf_p[s].to(dev), optics, fy, fx, box_a)
        dd = ((A[s] @ MOVE_A)[:, :2] * u[s, None]).to(dev)
        ramp = torch.exp(-2j * np.pi / BOX * (fx[None, None, :] * dd[:, 0, None, None] + fy[None, :, None] * dd[:, 1, None, None]))
        proj = vols[0].project(AA) + vols[1].project(AA) * ramp + vols[2].project(AA) * b[s].to(dev)[:, None, None]
        data[s] = proj * ctf * e_t
    img = torch.fft.irfft2(data, s=(BOX, BOX), norm="forward")
    img = img / img.std() + NOISE * torch.randn(img.shape, generator=g).to(dev)
    data = torch.fft.rfft2(img, norm="forward")
    clf = SimpleNamespace(dev=torch.device(dev), box_a=box_a, optics=optics, ctf_p=ctf_p, bmax=BOX, N=n,
                          p=SimpleNamespace(diameter_a=240.0))
    clf._fetch = lambda j, dv, bb: ft_resize(data[j.to(dv)], bb)
    clf.true_state = None if state is None else state.numpy()
    return clf, A, t, u.numpy(), b.numpy(), dict(rot=rot.numpy(), tilt=tilt.numpy(), psi=psi.numpy())


def build(root: str, n: int = 3000, iters: int = 12, clusters: bool = False, log=print, states: bool = False,
          keep: dict | None = None) -> dict:
    """keep: a dict that receives the simulation (clf with the images, A, t) for a job run on these particles."""
    t0 = time.time()
    clf, A, t, u, bstate, eul = simulate(n, states=STATES if states else None)
    if keep is not None:
        keep.update(clf=clf, A=A, t=t)
    kw = dict(n_comp=3, filter_res_a=12.0, n_iter=iters, log=lambda *a: None)
    res = md.solve(clf, torch.arange(n), A, t, **kw)
    half = np.arange(n) % 2
    hb = []
    for h in (0, 1):
        sel = torch.as_tensor(np.flatnonzero(half == h))
        hb.append(md.solve(clf, sel, A[sel], t[sel], mask=res["mask"], **kw)["basis"])
    rep = md.half_reproducibility(res["basis"], hb[0], hb[1], res["box_a"])
    z = res["z"].numpy()
    log(f"solved in {time.time() - t0:.0f} s: halves |cc| {rep['cc']}, r(z, u) "
        f"{[round(float(np.corrcoef(z[:, k], u)[0, 1]), 2) for k in range(3)]}, r(z, b) "
        f"{[round(float(np.corrcoef(z[:, k], bstate)[0, 1]), 2) for k in range(3)]}")
    prj = Project(root)
    uid = np.arange(1, n + 1, dtype=np.int64) * 7919 + 13
    movie = (np.arange(n) // 100).astype(np.int64) + 1
    ex = prj.new_job("Extract", dict(note="latent demo: uids only, no images", box_px=BOX, apix=APIX), [], "demo")
    prj.table(ex, "particles").write(dict(uid=uid), movie)
    prj.set_status(ex, "finished", dict(particles=n, note="synthetic (no images)"))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth_poses")
    prj.table(ref, "particles").write(dict(uid=uid, rot=eul["rot"].astype(np.float32), tilt=eul["tilt"].astype(np.float32),
                                          psi=eul["psi"].astype(np.float32), shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8)), movie)
    mean_r = res["mean"].cpu().numpy()
    prj.write_mrc(ref.out("map.mrc"), mean_r, APIX)
    prj.set_status(ref, "finished", dict(particles=n, resolution_a=12.0, sym="C1", note="the true poses"))
    K = 3
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=K, filter_res_a=12.0, n_iter=iters, sym="C1", particles=ex.id,
                                     poses=ref.id, mask=None, half_check=True), [ex, ref], "K3_demo")
    basis = res["basis"].cpu().numpy()
    sd = res["sd"].numpy()
    mask = res["mask"].cpu().numpy()
    prj.write_mrc(mj.out("mean.mrc"), mean_r, APIX)
    prj.write_mrc(mj.out("mask.mrc"), mask, APIX)
    for k in range(K):
        prj.write_mrc(mj.out(f"mode_{k + 1:02d}.mrc"), basis[k], APIX)
    extra = {}
    if res.get("z_var") is not None:                 # as modes3d() writes it: each coordinate's posterior sd
        extra = {f"mode_{k + 1}_sd": np.sqrt(np.maximum(res["z_var"][:, k].numpy(), 0)).astype(np.float32)
                 for k in range(K)}
    if clf.true_state is not None:
        extra["true_state"] = clf.true_state.astype(np.float32)
    prj.table(mj, "particles").write(dict(uid=uid, **{f"mode_{k + 1}": z[:, k].astype(np.float32) for k in range(K)},
                                          scale=res["scale"].numpy().astype(np.float32),
                                          true_u=u.astype(np.float32), true_b=bstate.astype(np.float32), **extra), movie)
    mnorm = float(np.sqrt(((mean_r * mask) ** 2).sum()))
    shown = md.display_res(rep["cc"], rep["res_a"], 12.0)
    modes_ = [dict(mode=k + 1, sd=round(float(sd[k]), 6), sd_rel_mean=round(float(sd[k]) / mnorm, 5),
                   z_sd=round(float(z[:, k].std()), 4), half_cc=rep["cc"][k], status=md.status(rep["cc"][k]),
                   display_res_a=shown[k]) for k in range(K)]
    tag = f"{mj.name} · {n:,} particles · {K} modes · 12 Å · C1 (synthetic)"
    md.variance_figure(mj.out("variance.png"), [m["sd_rel_mean"] for m in modes_], rep["cc"], res["history"], tag)
    md.latent_figure(mj.out("latent.png"), z, tag)
    summ = dict(particles=n, n_modes=K, modes=modes_, filter_res_a=12.0,
                reproducible=sum(m["status"] == "reproducible" for m in modes_), band_a=list(res["band_a"]), sym="C1",
                mask="automatic (from the mean)", box=BOX, apix=APIX, map_box=BOX, map_apix=APIX, iterations=iters,
                half_check=rep, seconds=round(time.time() - t0, 1), mean=prj.rel(mj.find("mean.mrc")),
                note="synthetic: domain A slides with true_u, domain B present when true_b = 1")
    prj.set_status(mj, "finished", summ)
    out = dict(root=prj.root, extract=ex.name, poses=ref.name, modes3d=mj.name, half_cc=rep["cc"])
    if clusters:
        g = md.gmm(z[:, :2], 2, seed=0)
        mm = prj.new_job("ModeMaps", dict(kind="clusters", n_clusters=2, modes3d=mj.id, particles=ex.id, poses=ref.id),
                         [mj], "clusters2_demo")
        prj.table(mm, "particles").write(dict(uid=uid, cls=(g["labels"] + 1).astype(np.int16), half=half.astype(np.uint8),
                                              **{f"mode_{k + 1}": z[:, k].astype(np.float32) for k in range(K)},
                                              **{f"prob_{k + 1}": g["probs"][:, k].astype(np.float32) for k in range(2)}),
                                         movie)
        tab = [dict(cls=k + 1, particles=int((g["labels"] == k).sum()), share=round(float((g["labels"] == k).mean()), 4),
                    resolution_a=None, coordinates_mean=[round(float(x), 3) for x in z[g["labels"] == k].mean(0)])
               for k in range(2)]
        prj.set_status(mm, "finished", dict(kind="clusters", modes3d=mj.name, particles=n, modes=[1, 2, 3], classes=2,
                                            class_table=tab, sym="C1", note="synthetic: no reconstructions"))
        out["modemaps"] = mm.name
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--clusters", action="store_true")
    ap.add_argument("--states", action="store_true", help="domain A in three states of known populations")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.root, a.n, a.iters, a.clusters, states=a.states), indent=1))


if __name__ == "__main__":
    main()
