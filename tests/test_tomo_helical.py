# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical subtomogram averaging on simulated tilt series (CPU-capable; tomo_refine.refine(helical=...),
TomoRefine3D / TomoReconstructParticle helical_*).

Phantoms: tubes of 300 Å outer diameter lying in the specimen plane, each subunit two beads (outer layer at r 140 Å
and an inner, z-offset bead at r 105 Å: a polar unit, so the tube has a direction and a hand), placed by a known screw
- a 1-start helix of 12 subunits per turn and 85 Å pitch (rise 7.083 Å, twist 30°) or one of 20 subunits per turn of
the same pitch (rise 4.25 Å, twist 18°). The tomogram is projected over +-60° (RELION 5 geometry), given each tilt's CTF and
dose damage and noise; segments every 10 rises along each tube are picked as TomoPick's filament mode makes them
(subtomogram z along the tube with a random angle about it, particle pose (0, 90, 0), priors tilt 90 / psi 0, one
tube per half set), extracted as premultiplied stacks and refined. The truth is the phantom map in the helical frame;
a screw-symmetric map is compared with it as it is (a screw of the lattice maps the truth onto itself)."""

import math
import os

import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch

from celeris import helical as hx
from celeris import tomo_pick as tk
from celeris import tomo_refine as tf
from celeris import tomojobs
from celeris.engine import Optics
from celeris.project import Project
from celeris.star import write_star
from celeris.tomo_extract import dose_weight
from celeris.tomo_io import tilt_matrices
from celeris.tomo_reconstruct import project_volume
from test_tomo_pick_extract import HAND, PSI, write_relion_series
from tomo_sim import ctf_gradient_series

APIX = 10.0
TILTS = np.arange(-60, 61, 6.0)
SHAPE = (40, 224, 224)                     # tomogram (z, y, x) voxels
DEFOCUS = 20000.0
CROP, BOX = 36, 48                         # extracted box (px): 360 Å, the tube's 300 Å inside
OUTER_D = 300.0
PITCH = 85.0
ONE_START = (PITCH / 12, 30.0)             # rise Å, twist deg: 12 subunits per turn, pitch 85 Å
MANY = (PITCH / 20, 18.0)                  # 20 subunits per turn, the same pitch
UNIT = np.array([[140.0, 0.0, 0.0], [105.0, 25.0, 18.0]])     # outer bead, inner bead up and to one side
SIGMA_A = 11.0


def _frame(d):
    """A rotation R (3, 3) with R e_z = d."""
    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    x = np.cross([0.0, 0.0, 1.0], d) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = x - d * (x @ d)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(d, x), d], 1)


def _render(points_a, shape):
    """Gaussians (SIGMA_A) at points (x, y, z) Å from the tomogram centre: (z, y, x) volume."""
    nz, ny, nx = shape
    v = np.zeros(shape, np.float32)
    s = SIGMA_A / APIX
    r = int(math.ceil(3.5 * s))
    c = np.asarray(points_a) / APIX + np.array([nx // 2, ny // 2, nz // 2])
    g = np.arange(-r, r + 2)
    for x, y, z in c:
        i = np.floor([z, y, x]).astype(int)
        zz, yy, xx = i[0] + g, i[1] + g, i[2] + g
        kz, ky, kx = (zz >= 0) & (zz < nz), (yy >= 0) & (yy < ny), (xx >= 0) & (xx < nx)
        if not (kz.any() and ky.any() and kx.any()):
            continue
        ez = np.exp(-0.5 * ((zz[kz] - z) / s) ** 2)
        ey = np.exp(-0.5 * ((yy[ky] - y) / s) ** 2)
        ex = np.exp(-0.5 * ((xx[kx] - x) / s) ** 2)
        v[np.ix_(zz[kz], yy[ky], xx[kx])] += (ez[:, None, None] * ey[None, :, None] * ex[None, None, :]).astype(np.float32)
    return v


def truth_map(rise, twist, b=CROP, apix=APIX):
    pts = hx.helix_points(rise, twist, UNIT, (-0.7 * b * apix, 0.7 * b * apix))
    return hx.points_to_map(pts, b, apix, SIGMA_A, dev="cpu").numpy()


def simulate(folder, rise, twist, seed=0, noise=2.0, n_fil=4, length_a=1700.0, step_rises=10):
    """Tilt series star and the segments: X (n, 3) Å, subtomogram angles, the true particle angles, the start
    particle angles (0, 90, 0), filament id, half (1 / 2)."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = SHAPE
    pts, segs = [], []
    ys = (np.arange(n_fil) - (n_fil - 1) / 2) * 480.0
    for f, y0 in enumerate(ys):
        ang = math.radians(rng.uniform(-12, 12) + (90 if f % 2 else 0) * 0)
        d = np.array([math.cos(ang), math.sin(ang), 0.0])
        Rf = _frame(d)
        c = np.array([rng.uniform(-60, 60), y0, rng.uniform(-20, 20)])
        p = hx.helix_points(rise, twist, UNIT, (-length_a / 2 - 200, length_a / 2 + 200))
        if f % 2:                                   # every other tube the other way round (polarity)
            Rf = Rf @ np.diag([1.0, -1.0, -1.0])
            d = -d
        pts.append(p @ Rf.T + c)
        ks = np.arange(-int(length_a / 2 / rise / step_rises), int(length_a / 2 / rise / step_rises) + 1) * step_rises
        for k in ks:
            segs.append((f, c + k * rise * d, Rf, k))
    vol = _render(np.concatenate(pts), SHAPE)
    n = len(segs)
    X = np.array([s_[1] for s_ in segs])
    fil = np.array([s_[0] for s_ in segs])
    dirs = np.array([s_[2][:, 2] for s_ in segs])
    from celeris.tomogeom import oriented_poses
    sub = oriented_poses(dirs, rng.uniform(0, 360, n))
    Ms = tk.matrices(sub)
    Mp = np.stack([Ms[i].T @ s_[2] @ hx._rz(torch.tensor([s_[3] * twist]))[0].double().numpy()
                   for i, s_ in enumerate(segs)])
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    shifts = rng.normal(0, 10, (len(TILTS), 2))
    im = SHAPE[1] + 32
    ims = -project_volume(vol, APIX, A, shifts, (im, im), device="cpu")
    ims = ctf_gradient_series(ims, APIX, A, shifts, [(DEFOCUS + 150, DEFOCUS - 150, 30.0)] * len(TILTS),
                              Optics(300.0, 2.7, 0.1), HAND, levels=12)
    order = np.argsort(np.abs(TILTS), kind="stable")
    pre = np.empty(len(TILTS))
    pre[order] = 3.0 * np.arange(len(TILTS))
    k = torch.sqrt(torch.fft.fftfreq(im, APIX)[:, None] ** 2 + torch.fft.rfftfreq(im, APIX)[None] ** 2)
    for t in range(len(TILTS)):
        f = torch.fft.rfft2(torch.as_tensor(ims[t])) * dose_weight(k, torch.tensor([pre[t]]), 300.0)[0]
        ims[t] = torch.fft.irfft2(f, s=(im, im)).numpy()
    ims += rng.normal(0, noise * ims.std(), ims.shape).astype(np.float32)
    write_relion_series(str(folder / "rel"), "TS_hel", ims, TILTS, shifts, np.full(len(TILTS), DEFOCUS), APIX,
                        (nx, ny, nz))
    half = np.where(fil % 2 == 0, 1, 2)            # one tube per half set, two each
    return dict(X=X, sub=sub, part=tk.euler(Mp), fil=fil, half=half, n=n)


def _star(path, sim, part):
    n = sim["n"]
    X, sub = sim["X"], sim["sub"]
    df = pd.DataFrame(dict(rlnTomoName=["TS_hel"] * n, rlnCenteredCoordinateXAngst=X[:, 0],
                           rlnCenteredCoordinateYAngst=X[:, 1], rlnCenteredCoordinateZAngst=X[:, 2],
                           rlnTomoSubtomogramRot=sub[:, 0], rlnTomoSubtomogramTilt=sub[:, 1],
                           rlnTomoSubtomogramPsi=sub[:, 2], rlnAngleRot=part[:, 0], rlnAngleTilt=part[:, 1],
                           rlnAnglePsi=part[:, 2], rlnAngleTiltPrior=np.full(n, 90.0), rlnAnglePsiPrior=np.zeros(n),
                           rlnHelicalTubeID=sim["fil"] + 1, rlnRandomSubset=sim["half"]))
    write_star(path, {"particles": df})


def _project(folder, sim, part, name="p"):
    P = Project(str(folder / name))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=str(folder / "rel" / "tilt_series.star")))
    star = str(folder / f"parts_{name}.star")
    _star(star, sim, part)
    j2 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j1.id), dict(mode="star", star=star))
    reg["TomoPick"].run(P, j2)
    j3 = tomojobs.new_job(P, "TomoExtract", dict(picks=j2.id), dict(bin=1.0, box=BOX, crop=CROP, max_dose=0.0,
                                                                    layout="series", dtype="float32"))
    reg["TomoExtract"].run(P, j3)
    return P, reg, j3


def _map(P, j, name="map_nomask.mrc"):
    with mrcfile.open(P.job(j.id).find(name)) as m:
        return np.array(m.data)


def fsc_truth(v, truth, lo_a=60.0, hi_a=25.0):
    """Mean FSC of a map against the truth over lo_a - hi_a, both in the truth's cylinder of 0.6 of the box."""
    b = v.shape[0]
    m = hx.cylinder_mask((b, b, b), APIX, 165.0, 0.0, 10.0, "cpu").numpy()
    a, t = np.fft.rfftn(v * m), np.fft.rfftn(truth * m)
    k = np.fft.fftfreq(b)
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + np.fft.rfftfreq(b)[None, None] ** 2) * b
    sh = np.round(kk).astype(int)
    num = np.bincount(sh.ravel(), (a * t.conj()).real.ravel())
    den = np.sqrt(np.bincount(sh.ravel(), (np.abs(a) ** 2).ravel()) * np.bincount(sh.ravel(), (np.abs(t) ** 2).ravel()))
    f = num / np.maximum(den, 1e-30)
    lo, hi = int(round(b * APIX / lo_a)), int(round(b * APIX / hi_a))
    return float(f[lo:hi + 1].mean())


def _turned(src, ph_deg, dz_a):
    """src (z, y, x) turned by ph about z and moved by dz along it (trilinear)."""
    import torch.nn.functional as F_
    b = src.shape[0]
    c = torch.arange(b, dtype=torch.float32) - b // 2
    zz, yy, xx = torch.meshgrid(c, c, c, indexing="ij")
    a = math.radians(ph_deg)
    xs, ys = math.cos(a) * xx + math.sin(a) * yy, -math.sin(a) * xx + math.cos(a) * yy
    g = torch.stack([(xs + b // 2 + 0.5) / b * 2 - 1, (ys + b // 2 + 0.5) / b * 2 - 1,
                     (zz - dz_a / APIX + b // 2 + 0.5) / b * 2 - 1], -1)
    return F_.grid_sample(src[None, None], g[None], align_corners=False)[0, 0]


def gauge_aligned(v, truth, rise):
    """A map from a start without poses sits in a frame of its own: turned about its axis by any angle, moved along it
    and maybe turned end over end (a 180° turn about x). The copy of v best correlated with the truth over those: all
    turns and shifts at once by a correlation over (angle, z) of both maps on cylinders (1° steps), shifts within
    +-rise / 2 (any other is a screw step away), both ends, then refined on the 3D maps."""
    import torch.nn.functional as F_
    b = v.shape[0]
    vt = torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32)
    t = torch.as_tensor(np.ascontiguousarray(truth), dtype=torch.float32)
    r = torch.arange(3.0, 0.45 * b)
    ph = torch.arange(360) * math.pi / 180
    z = torch.arange(b, dtype=torch.float32) - b // 2
    X = (r[:, None, None] * ph.cos()[None, :, None]).expand(-1, -1, b)
    Y = (r[:, None, None] * ph.sin()[None, :, None]).expand(-1, -1, b)
    Z = z[None, None].expand(len(r), 360, -1)
    g = torch.stack([(X + b // 2 + 0.5) / b * 2 - 1, (Y + b // 2 + 0.5) / b * 2 - 1, (Z + b // 2 + 0.5) / b * 2 - 1], -1)

    def cyl(m):
        return F_.grid_sample(m[None, None], g[None], align_corners=False)[0, 0] * torch.sqrt(r)[:, None, None]
    ct = torch.fft.fft2(cyl(t))
    best = (-np.inf, None)
    lim = int(math.floor(rise / 2 / APIX))
    for src in (vt, torch.roll(torch.flip(vt, (0, 1)), (1, 1), (0, 1))):     # (x, y, z) -> (x, -y, -z)
        cc = torch.fft.ifft2(ct * torch.fft.fft2(cyl(src)).conj()).real.sum(0)     # (angle, z lag)
        lag = torch.fft.fftfreq(b) * b
        cc[:, lag.abs() > max(lim, 1)] = -np.inf
        i = int(cc.argmax())
        p0, l0 = i // b, float(lag[i % b])
        for dp in (-0.5, 0.0, 0.5):
            for dzz in np.linspace(-0.5, 0.5, 3) * APIX:
                w = _turned(src, p0 + dp, l0 * APIX + dzz)
                c = float((w * t).sum() / (w.norm() * t.norm() + 1e-12))
                if c > best[0]:
                    best = (c, w)
    return best[1].numpy()


# ------------------------------------------------------------------------------------------------ geometry
def test_axial_wrap_is_a_symmetry():
    """(Mp, o) and helical_wrap's (Mp Rz(k twist), o - k rise Mp e_z) project a screw-symmetric map alike; the
    other sign of the twist does not."""
    from celeris import abinitio as ab
    from celeris.engine import freqs, TWO_PI
    b, apix = 40, 10.0
    rise, twist = ONE_START
    v = torch.as_tensor(truth_map(rise, twist, b))
    V = ab.Volume(b, "cpu", pad=2)
    V.set_real(v)
    fy, fx = freqs(b, "cpu")
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= 14)
    fxb, fyb = fx[None, :].expand(b, b // 2 + 1)[band], fy[:, None].expand(b, b // 2 + 1)[band]
    ph = TWO_PI / (b * apix)

    def img(M, o):
        t = -o[:, :2]
        return V.project(M, band) * torch.exp(-1j * ph * (fxb[None] * t[:, 0, None] + fyb[None] * t[:, 1, None]))

    def cc(a, c):
        return float((a.conj() * c).real.sum() / (a.abs().pow(2).sum() * c.abs().pow(2).sum()).sqrt())
    Mp = torch.as_tensor(tk.matrices(np.array([[33.0, 80.0, 20.0], [100.0, 95.0, -40.0]])), dtype=torch.float32)
    o = torch.tensor([[3.0, -2.0, 1.5], [0.0, 0.0, 0.0]])
    a = Mp[:, :, 2]
    o_far = o + 2 * rise * a                                         # two subunits along the axis
    Mw, ow, k = tf.helical_wrap(Mp, o_far, torch.zeros(2, 3), torch.zeros(2, dtype=torch.long), [ONE_START] * 2)
    assert k.tolist() == [2.0, 2.0]
    assert torch.allclose(((ow - o) * a).sum(1), torch.zeros(2), atol=1e-4)
    I0 = img(Mp, o_far)
    good = cc(I0, img(Mw, ow))
    bad = cc(I0, img(Mp @ hx._rz(torch.tensor([-2 * twist] * 2)), ow))
    assert good > 0.95 and bad < 0.5, (good, bad)


def test_move_poses_follows_the_moved_map():
    """A map moved as out(r) = vol(R r + c) (helical.moved_map: a tilted, shifted axis) projects at move_poses'
    (Mp R, o - Mp c) as the map did at (Mp, o); the other sign of c does not."""
    from celeris import abinitio as ab
    from celeris.engine import freqs, TWO_PI
    b, apix = 40, 10.0
    v = torch.as_tensor(truth_map(*ONE_START, b))
    a_ = math.radians(4.0)
    R = torch.tensor([[1.0, 0, 0], [0, math.cos(a_), -math.sin(a_)], [0, math.sin(a_), math.cos(a_)]])
    R = R @ hx._rz(torch.tensor([15.0]))[0].float()
    c_px = torch.tensor([1.5, -2.0, 0.7])
    V, W = ab.Volume(b, "cpu", pad=2), ab.Volume(b, "cpu", pad=2)
    V.set_real(v)
    W.set_real(hx.moved_map(v, R, c_px))
    fy, fx = freqs(b, "cpu")
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= 12)
    fxb, fyb = fx[None, :].expand(b, b // 2 + 1)[band], fy[:, None].expand(b, b // 2 + 1)[band]
    ph = TWO_PI / (b * apix)

    def img(Vol, M, o):
        t = -o[:, :2]
        return Vol.project(M, band) * torch.exp(-1j * ph * (fxb[None] * t[:, 0, None] + fyb[None] * t[:, 1, None]))

    def cc(a, c):
        return float((a.conj() * c).real.sum() / (a.abs().pow(2).sum() * c.abs().pow(2).sum()).sqrt())
    Mp = torch.as_tensor(tk.matrices(np.array([[33.0, 80.0, 20.0], [100.0, 95.0, -40.0], [-60.0, 40.0, 75.0]])),
                         dtype=torch.float32)
    o = torch.tensor([[3.0, -2.0, 1.5], [0.0, 0.0, 0.0], [-5.0, 4.0, 2.0]])
    c_a = c_px * apix
    M2, o2 = tf.move_poses(Mp, o, R, c_a)
    I0 = img(V, Mp, o)
    good = cc(I0, img(W, M2, o2))
    bad = cc(I0, img(W, M2, o + Mp @ c_a))
    assert good > 0.95 and bad < good - 0.1, (good, bad)


# ------------------------------------------------------------------------------------------------ simulated data
@pytest.fixture(scope="module")
def one_start(tmp_path_factory):
    folder = tmp_path_factory.mktemp("hel1")
    sim = simulate(folder, *ONE_START, seed=0, noise=2.5)
    return folder, sim


def _perturbed(sim, deg=4.0, seed=1):
    from test_tomo_refine import small_rotations
    rng = np.random.default_rng(seed)
    Mp = tk.matrices(sim["part"])
    return tk.euler(small_rotations(sim["n"], deg, rng) @ Mp)


def _ref(folder, truth, res_a=40.0):
    from test_tomo_refine import _lp
    import test_tomo_refine as ttr
    old = ttr.APIX
    ttr.APIX = APIX
    try:
        v = _lp(truth, res_a)
    finally:
        ttr.APIX = old
    p = str(folder / f"ref{res_a:g}.mrc")
    with mrcfile.new(p, overwrite=True) as m:
        m.set_data(v.astype(np.float32))
        m.voxel_size = APIX
    return p


def _lattice(u):
    """(rise, twist) of u subunits per turn on the PITCH groove."""
    return PITCH / u, 360.0 / u


def test_reconstruct_helical_at_true_poses_hand_and_search(one_start):
    """At the true poses: the screw imposed brings the map closer to the truth than C1; the other hand is worse than
    C1; a rise / twist 2-3 % off comes back to the truth by the per-half search; the FSC is in the helical mask; and
    a scan of lattices on the same 85 Å groove (u = 11.4 - 12.6 subunits per turn, both hands, and the groove alone)
    has its best cross-validated FSC at the truth, the other hand and u +- 0.3 lower."""
    folder, sim = one_start
    P, reg, j3 = _project(folder, sim, sim["part"], "rec")
    rise, twist = ONE_START
    truth = truth_map(rise, twist)
    us = [11.4, 11.7, 12.0, 12.3, 12.6]
    sub = (2 * rise, 2 * twist)                 # every second subunit: a subgroup (it holds the true map too)
    hyp = "; ".join(f"{r:.5f} / {w:.5f}" for r, w in map(_lattice, us)) + f"; {PITCH:g} / 0; {sub[0]:.5f} / {sub[1]:.5f}"
    out = {}
    for tag, st in (("c1", {}), ("hel", dict(helical_rise_a=rise, helical_twist_deg=twist, helical_outer_a=OUTER_D,
                                             helical_hypotheses=hyp, helical_scan_hands="both")),
                    ("hand", dict(helical_rise_a=rise, helical_twist_deg=-twist, helical_outer_a=OUTER_D)),
                    ("search", dict(helical_rise_a=rise * 1.025, helical_twist_deg=twist * 0.98, helical_search=True,
                                    helical_outer_a=OUTER_D))):
        j = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(diameter_a=OUTER_D, **st))
        s = reg["TomoReconstructParticle"].run(P, j)
        out[tag] = (fsc_truth(_map(P, j), truth), s, j)
    print({k: round(v[0], 3) for k, v in out.items()})
    assert out["hel"][0] > out["c1"][0] + 0.05, out
    assert out["hand"][0] < out["c1"][0], out
    h = out["search"][1]["helical"]
    for r_, w_ in h["halves_sym"]:              # (the rise is the less sharply defined: lags reach ~80 Å in this box)
        assert abs(r_ - rise) < 0.6 * 0.025 * rise and abs(w_ - twist) < 0.1, h
    assert out["search"][0] > out["c1"][0] + 0.05, out
    s, j = out["hel"][1], out["hel"][2]
    assert s["symmetry"].startswith("helical 7.08")
    with mrcfile.open(j.find("mask.mrc")) as m:                 # the helical FSC mask
        mk = np.array(m.data)
    b = mk.shape[0]
    assert mk[b // 2, b // 2, b // 2 + 12] > 0.9 and mk[2, b // 2, b // 2 + 12] < 0.1    # cylinder x z taper
    # the scan
    hy = s["helical_hypotheses"]
    rows = hy["rows"][1:]
    for q in hy["rows"]:
        print(q)

    def cv(r_, w_):
        return next(q["fsc_cv_band"] for q in rows if abs(q["rise_a"] - r_) < 1e-3 and abs(q["twist_deg"] - w_) < 1e-3)
    assert len(rows) == 2 * len(us) + 3                          # (the job's own = u 12, listed once)
    best = cv(rise, twist)
    top = sorted(rows, key=lambda q: -q["fsc_cv_band"])[:2]
    assert {(round(q["rise_a"], 3), round(q["twist_deg"], 3)) for q in top} == \
        {(round(rise, 3), round(twist, 3)), (round(sub[0], 3), round(sub[1], 3))}, top     # truth and its subgroup
    if abs(hy["best_rise_a"] - rise) < 1e-3:                       # the truth first: the subgroup named as one
        assert abs(hy["best_twist_deg"] - twist) < 1e-3 and hy["runner_up_relation"] == "subgroup x2", hy
    else:                                                          # the subgroup first: only within the noise
        assert hy["runner_up_relation"] == "supergroup x2" and hy["within_noise"] and "supergroup" in hy["note"], hy
    assert hy["margin_unrelated"] > hy["margin_unrelated_noise"] and not hy["unrelated_within_noise"], hy
    assert cv(rise, -twist) < best - 0.2
    for u in (11.7, 12.3):
        assert cv(*_lattice(u)) < best - 0.1
    assert cv(PITCH, 0.0) < best
    assert not hy["flat"] and hy["halves_agree"], hy
    assert not hy["axis"]["applied"] and "not fitted" in hy["axis"]["placement"], hy["axis"]       # (axis not fitted)
    assert any("helical_axis_screw" in w for w in s["warnings"]), s["warnings"]
    assert j.find("helical_hypotheses.png") and j.find("helical_hypotheses.csv")


def test_axis_placed_once_for_both_halves():
    """Half maps whose own axes lie 2° and 12° off z (the second beyond AXIS_MAX_DEG, refused alone): one move - the
    fit of their mean - goes to both halves or to neither, so the half sets stay in one frame; the per-half fits are
    kept in the record and their disagreement is warned about."""
    from types import SimpleNamespace
    b, apix = 40, 10.0
    v = torch.as_tensor(truth_map(*ONE_START, b))

    def tilted(deg):
        a_ = math.radians(deg)
        R = torch.tensor([[1.0, 0, 0], [0, math.cos(a_), -math.sin(a_)], [0, math.sin(a_), math.cos(a_)]])
        return hx.moved_map(v, R, torch.zeros(3))
    hel = hx.HelicalRefine(*ONE_START, outer_a=0.5 * OUTER_D)
    hel.axis_screw, hel.axis_fit = None, True
    com, rec, ws = tf.place_axis([tilted(2.0), tilted(12.0)], hel, apix, 30.0, log=None)
    print(rec, ws)
    assert len(rec["per_half"]) == 2 and not rec["per_half"][1]["applied"], rec
    assert any("differ" in w for w in ws), ws
    n = 6
    Mp = torch.as_tensor(tk.matrices(np.random.default_rng(0).uniform(-180, 180, (n, 3))), dtype=torch.float32)
    S = SimpleNamespace(Mp=Mp.clone(), off=torch.zeros(n, 3), half=torch.tensor([0, 1] * (n // 2)))
    if com is not None:
        tf.apply_axis(S, com)
    rel = Mp.transpose(1, 2) @ S.Mp                                   # each particle's move in its own frame
    assert torch.allclose(rel, rel[:1].expand_as(rel), atol=1e-5)      # the same for every particle of both halves
    assert rec["applied"] == (com is not None)


AXIS_TILT_DEG = float(os.environ.get("CELERIS_TEST_AXIS_TILT", "2.0"))


def test_axis_fit_on_a_tilted_axis(one_start):
    """Segments whose poses put the map's axis 2° off z (the true screw otherwise): imposed on that axis the screw's
    cross-validated FSC falls below C1's; with helical_axis_fit and the groove alone as the placing screw (a scan may
    not be placed by the job's own) the axis is found (~2°, each half and their mean), both halves' poses move by the
    mean's fit and the screw beats C1 again, and the map is closer to the truth. (Measured: cross-validated FSC 0.678 on the
    tilted axis vs C1 0.681; 0.783 on the fitted axis vs 0.684; both halves' fits 2.00°.)"""
    folder, sim = one_start
    a_ = math.radians(AXIS_TILT_DEG)
    R2 = np.array([[1.0, 0, 0], [0, math.cos(a_), -math.sin(a_)], [0, math.sin(a_), math.cos(a_)]])
    P, reg, j3 = _project(folder, sim, tk.euler(tk.matrices(sim["part"]) @ R2), "tilt")
    rise, twist = ONE_START
    truth = truth_map(rise, twist)
    out = {}
    for fit in (False, True):
        j = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id),
                             dict(diameter_a=OUTER_D, helical_rise_a=rise, helical_twist_deg=twist,
                                  helical_outer_a=OUTER_D, helical_hypotheses=f"{PITCH:g} / 0",
                                  helical_axis_fit=fit, helical_axis_screw=f"{PITCH:g} / 0" if fit else ""))
        s = reg["TomoReconstructParticle"].run(P, j)
        rows = s["helical_hypotheses"]["rows"]
        cv = next(q["fsc_cv_band"] for q in rows if abs(q["rise_a"] - rise) < 1e-3 and abs(q["twist_deg"] - twist) < 1e-3)
        out[fit] = (cv, rows[0]["fsc_cv_band"], fsc_truth(_map(P, j), truth), s["helical"].get("axis"))
    print({k: (round(v[0], 4), round(v[1], 4), round(v[2], 3)) for k, v in out.items()}, out[True][3])
    assert out[False][0] < out[False][1], out[False]                  # on the tilted axis: below C1
    assert out[True][0] > out[True][1] + 0.03, out[True]               # on the fitted axis: above it
    ax = out[True][3]                                                  # placed by the groove alone, once for both
    assert ax["applied"] and abs(ax["shared"]["tilt_deg"] - AXIS_TILT_DEG) < 0.6 and "85" in ax["placement"], ax
    for q in ax["per_half"]:
        assert abs(q["tilt_deg"] - AXIS_TILT_DEG) < 0.6, q
    assert out[True][2] > out[False][2], (out[True][2], out[False][2])


def test_refine_helical_beats_c1(one_start):
    """From poses 4° off the truth and the truth low-passed to 40 Å: helical refinement ends closer to the truth
    than the same C1 refinement; origins stay within +-rise / 2 of their start along the axis."""
    folder, sim = one_start
    P, reg, j3 = _project(folder, sim, _perturbed(sim), "ref")
    truth = truth_map(*ONE_START)
    ref = _ref(folder, truth)
    base = dict(n_iter=4, res_start_a=40.0, reference_map=ref, diameter_a=OUTER_D, sharpen=False, mask="none",
                sigma_tilt_deg=5.0, sigma_psi_deg=5.0, ref_denmod=False)
    jc = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), base)
    sc = reg["TomoRefine3D"].run(P, jc)
    jh = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id),
                          dict(base, helical_rise_a=ONE_START[0], helical_twist_deg=ONE_START[1], helical_outer_a=OUTER_D))
    sh = reg["TomoRefine3D"].run(P, jh)
    fc, fh = fsc_truth(_map(P, jc), truth), fsc_truth(_map(P, jh), truth)
    print("C1", round(fc, 3), sc["resolution_a"], "helical", round(fh, 3), sh["resolution_a"])
    assert fh > fc + 0.05, (fc, fh)
    q = tf.read_poses(P, jh.id)
    o = np.c_[q["origin_x_a"], q["origin_y_a"], q["origin_z_a"]]
    a = tk.matrices(np.c_[q["rot"], q["tilt"], q["psi"]])[:, :, 2]
    assert np.abs((o * a).sum(1)).max() <= ONE_START[0] / 2 + 1e-3
    assert sh["helical"]["iterations"] and "wrapped" in sh["helical"]["iterations"][0]
    wb = sh.get("working_box") or {}    # the automatic box: at 40 Å on these 36 px stacks it is the stacks' box
    assert wb.get("mode") == "auto" and max(wb["boxes"]) <= sh["box"] == wb["rec_boxes"][-1], (wb, sh["box"])
    # on the C1 refinement's poses, without a reference: the halves start apart (no lock), the density-modified
    # references, the solvent mask and the rot prior are left out with a warning, and the stacks' segments are known
    # as filaments
    jp = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=jc.id),
                          dict(base, n_iter=2, reference_map="", ref_denmod=True, mask="auto", sigma_rot_deg=3.0,
                               helical_rise_a=ONE_START[0], helical_twist_deg=ONE_START[1], helical_outer_a=OUTER_D))
    sp = reg["TomoRefine3D"].run(P, jp)
    assert not sp["helical"].get("lock"), sp["helical"]
    assert "ref_denmod" not in sp and any("ref_denmod" in w for w in sp["warnings"]), sp.get("warnings")
    assert any("sigma_rot_deg is not used" in w for w in sp["warnings"]), sp.get("warnings")
    assert tf.filament_lineage(P, jc.id) and tf.refined_pose_job(P, jc.id).id == jc.id
    assert tf.refined_pose_job(P, j3.id) is None


def test_lock_never_ends_a_run(one_start):
    """A start without the segments' phases (poses of picks, no reference) joins the halves for helical_lock_iters;
    with fewer iterations than that the lock is cut to n_iter - 2 (warned), so the last two iterations run apart and
    the half maps and their resolution are measured, never one map twice."""
    folder, sim = one_start
    P, reg, j3 = _project(folder, sim, sim["part"], "lock")
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id),
                         dict(n_iter=3, res_start_a=40.0, diameter_a=OUTER_D, sharpen=False, mask="none",
                              sigma_tilt_deg=5.0, sigma_psi_deg=5.0, ref_denmod=False, helical_rise_a=ONE_START[0],
                              helical_twist_deg=ONE_START[1], helical_outer_a=OUTER_D, helical_lock_iters=8,
                              helical_lock_res_a=40.0))
    s = reg["TomoRefine3D"].run(P, j)
    lk = s["helical"]["lock"]
    assert lk["iters"] == 1 and not lk["final_joined"], lk
    assert any("helical_lock_iters 8 with n_iter 3" in w for w in s["warnings"]), s["warnings"]
    assert s["resolution_a"] is not None and s["resolution_a"] > 0
    h1, h2 = (_map(P, j, n) for n in ("half1_unfil.mrc", "half2_unfil.mrc"))
    assert np.abs(h1 - h2).max() > 1e-3 * np.abs(h1).max()


@pytest.mark.skipif(os.environ.get("CELERIS_DEVICE") == "cpu" and os.environ.get("CELERIS_SLOW_TESTS") != "1",
                    reason="several minutes on a CPU: CELERIS_SLOW_TESTS=1, or a GPU")
def test_refine_helical_from_random_phases(tmp_path):
    """Segments as TomoPick's filament mode gives them (random angle about the axis, origin 0), half maps at those
    poses as the start (a cylinder with the data's radial profile), the halves joined for the first iterations, global
    searches about the axis with both polarities: the map comes out like the truth (one-start, 20 subunits per turn
    too), every tube's polarity right."""
    for rise, twist in (ONE_START, MANY):
        folder = tmp_path / f"r{rise:g}"
        folder.mkdir()
        sim = simulate(folder, rise, twist, seed=2, noise=1.5)
        start = np.tile([0.0, 90.0, 0.0], (sim["n"], 1))
        P, reg, j3 = _project(folder, sim, start, "rnd")
        j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id),
                             dict(n_iter=6, res_start_a=40.0, diameter_a=OUTER_D, sharpen=False, global_iters=3,
                                  global_step_deg=10.0, global_cone_deg=8.0, global_offset_a=10.0,
                                  sigma_tilt_deg=5.0, sigma_psi_deg=5.0, ref_denmod=False, helical_rise_a=rise,
                                  helical_twist_deg=twist, helical_outer_a=OUTER_D, helical_lock_iters=2,
                                  helical_lock_res_a=40.0))
        s = reg["TomoRefine3D"].run(P, j)
        truth = truth_map(rise, twist)
        f = fsc_truth(gauge_aligned(_map(P, j), truth, rise), truth)
        print(rise, twist, round(f, 3), s["resolution_a"], s["helical"]["iterations"])
        assert f > 0.5, f


def test_record_states_the_twist_between_halves_on_the_circle():
    """The record's twist beside the halves' own: refine_symmetry returns twists in (-180, 180], so the halves of a
    2_1-like screw can come back 179.95 and -179.75 deg - their plain mean, 0.1 deg, was written as the refinement's
    twist (summary helical.twist_deg, the symmetry string, what deposition and model fitting read)."""
    from celeris import tomo_refine_terms as tt
    r, w = tt.record_symmetry([(12.0, 179.95), (12.02, -179.75)])
    assert abs(r - 12.01) < 1e-9 and abs(abs(w) - 179.9) < 1e-6, (r, w)
    assert tt.record_symmetry([(7.0, 30.0), (7.2, 30.4)]) == pytest.approx((7.1, 30.2))
    assert tt.record_symmetry([(7.0, 30.0)]) == (7.0, 30.0)
    # helical_wrap with each half's own screw: the per-half lookup gives what a loop over the particles gave
    g = torch.Generator().manual_seed(0)
    n = 50
    Mp = torch.as_tensor(tk.matrices(np.random.default_rng(0).uniform(-180, 180, (n, 3))), dtype=torch.float32)
    off, half = torch.randn(n, 3, generator=g) * 30, torch.randint(0, 2, (n,), generator=g)
    hs = [(7.0, 30.0), (7.2, -179.75)]
    Mw, ow, k = tt.helical_wrap(Mp, off, torch.zeros(n, 3), half, hs)
    rise = torch.tensor([hs[int(h)][0] for h in half])
    twist = torch.tensor([hs[int(h)][1] for h in half])
    k0 = torch.round((off * Mp[:, :, 2]).sum(1) / rise)
    assert torch.equal(k, k0) and bool((k != 0).any())
    assert torch.equal(Mw, Mp @ hx._rz(k0 * twist)) and torch.equal(ow, off - (k0 * rise)[:, None] * Mp[:, :, 2])
